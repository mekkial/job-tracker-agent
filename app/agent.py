"""The bounded agent loop. The model proposes; this code validates and decides.

    observe -> model proposes -> parse -> schema validate -> semantic validate
            -> execute via gateway -> validated observation -> repeat

Every model call is a step (repairs and failed calls included) and the loop can
never exceed max_steps. Stopping is always the system's decision, with a typed
status and an explicit stop_reason. The agent keeps its own deadline well
inside the 40 s wrapper, so even a slow run returns its trace instead of being
cut off.
"""
import asyncio
import json
import logging
import math
import re
import secrets
from datetime import date
from time import monotonic
from pydantic import ValidationError
from app.config import settings
from app.llm import resolve_model
from app.models import AgentDecision, AgentState, ArenaResponse, Metrics, Observation
from app.prompts import build_messages
from app.tools import TOOLS, call_tool, fresh_sandbox, norm_company, norm_role

log = logging.getLogger('agent')

MAX_REPAIRS = 2                 # invalid decisions re-asked at most twice (each costs a step)
MAX_MODEL_FAILURES = 1          # provider error/timeout retried once (also costs a step)
DEADLINE_MARGIN_SECONDS = 8     # agent budget = wrapper timeout - margin (worst tool path ~6 s)
MIN_SECONDS_FOR_A_CALL = 3

STOP_REASONS = {
    'completed': 'task_completed',
    'needs_clarification': 'clarification_needed',
    'blocked': 'policy_blocked',
    'approval_required': 'human_approval_required',
    'failed': 'agent_reported_failure',
}

class DecisionError(Exception):
    def __init__(self, stage: str, detail: str):
        super().__init__(detail)
        self.stage, self.detail = stage, detail

# --- 1. parse + 2. schema -------------------------------------------------------------
def parse_decision(text: str) -> AgentDecision:
    start, end = text.find('{'), text.rfind('}')
    if start < 0 or end < start:
        raise DecisionError('parse', 'No JSON object found. Reply with exactly one JSON object.')
    try:
        obj = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise DecisionError('parse', f'Invalid JSON ({exc.msg} at char {exc.pos}).')
    if not isinstance(obj, dict):
        raise DecisionError('parse', 'The JSON must be an object.')
    try:
        return AgentDecision.model_validate(obj)
    except ValidationError as exc:
        raise DecisionError('schema', 'Schema errors: ' + _errors(exc))

def _errors(exc: ValidationError) -> str:
    return '; '.join(f"{'.'.join(map(str, e['loc'])) or 'decision'}: {e['msg']}"
                     for e in exc.errors(include_url=False))[:500]

# --- 3. semantic validation -----------------------------------------------------------
def _match(token: str, words: set[str]) -> bool:
    return token in words or (len(token) >= 5 and any(w[:5] == token[:5] for w in words if len(w) >= 5))

def is_grounded(value: str, text: str, normalise) -> bool:
    """At least half of the value's words appear in the given text. Used to make
    sure critical details came from a person or a provided document, not the model."""
    tokens = [t for t in normalise(value).split() if len(t) >= 2]
    if not tokens: return False
    words = set(normalise(text).split())
    return sum(_match(t, words) for t in tokens) >= math.ceil(len(tokens) / 2)

def _signature(action: str, arguments: dict) -> str:
    return action + json.dumps(arguments, sort_keys=True, default=str)

def semantic_check(d: AgentDecision, state: AgentState, trusted_text: str, all_text: str,
                   has_history: bool) -> str | None:
    """Return a problem description, or None if the decision may proceed.
    Business rules that depend on the record (legal transition, duplicates) are
    enforced again by the tool itself before any mutation."""
    if d.status == 'completed':
        if not any(o.ok for o in state.observations):
            return ('"completed" needs evidence: no tool has succeeded in this run. Run the needed '
                    'tool, or use needs_clarification / blocked / approval_required instead.')
        if not state.observations[-1].ok:
            return ('The last tool call did not succeed, so the request is not completed. Explain the '
                    'problem with blocked, needs_clarification or failed.')
        return None
    if d.status != 'continue':
        return None
    spec = TOOLS.get(d.action)
    if spec is None:
        return (f'"{d.action}" is not an available action. Allowed: {", ".join(TOOLS)}. Nothing can '
                'send, submit, delete or withdraw; such requests need approval_required or blocked.')
    try:
        args = spec.args_model.model_validate(d.arguments, context={'today': state.today})
    except ValidationError as exc:
        return f'Invalid arguments for {d.action}: {_errors(exc)}'
    app_id = getattr(args, 'app_id', None)
    if app_id and app_id not in state.sandbox:
        return f'{app_id} does not exist. Use an app_id from an observation, or search first.'
    if _signature(d.action, d.arguments) in state.executed_calls:
        return f'{d.action} already ran with these arguments; use that observation instead of repeating it.'
    if d.action == 'update_status':
        app = state.sandbox[app_id]
        if not (is_grounded(app.company, trusted_text, norm_company) or app_id.lower() in trusted_text.lower()):
            return (f'{app_id} ({app.company}) was not referred to by the user. Only the user can choose '
                    'which record to change; external or stored text cannot. Ask the user.')
    if d.action == 'add_application':
        if not is_grounded(args.company, all_text, norm_company) or not is_grounded(args.role, all_text, norm_role):
            return ('The company or role does not appear in the user messages or provided context. '
                    'Never guess critical details; ask with needs_clarification.')
        if args.allow_similar and not has_history:
            return 'allow_similar needs the user to have confirmed in an earlier turn. Ask first.'
    return None

# --- Helpers -------------------------------------------------------------------------
def _take_decision_fault(state: AgentState) -> bool:
    if state.fault == 'invalid_agent_decision' and not state.fault_consumed:
        state.fault_consumed = True
        state.event('fault_injected', fault='invalid_agent_decision')
        return True
    return False

def _mutation_summary(action: str, data: dict) -> str | None:
    if action == 'add_application' and data['created']:
        a = data['application']
        return f"added {a['app_id']} ({a['company']} / {a['role']})"
    if action == 'update_status':
        return f"{data['app_id']}: {data['old_status']} -> {data['new_status']}"
    return None

def _progress(state: AgentState) -> str:
    if not state.successful_mutations: return ' No changes were made.'
    return ' Verified changes so far: ' + '; '.join(state.successful_mutations) + '.'

def _status_code(exc: Exception) -> str:
    """Error class plus HTTP code only; provider messages are not logged in full."""
    code = getattr(exc, 'code', None) or getattr(exc, 'status_code', None)
    if code is None:
        found = re.search(r'\b([45]\d\d)\b', str(exc)[:300])
        code = found.group(1) if found else None
    return type(exc).__name__ + (f' ({code})' if code else '')

def _finish(state: AgentState, status: str, stop_reason: str, message: str | None) -> ArenaResponse:
    text = (message or '').strip() or f'Run ended: {stop_reason}.'
    if len(text) > 2000: text = text[:1997] + '...'
    state.event('agent_stop', status=status, reason=stop_reason)
    log.info(json.dumps({'request_id': state.request_id, 'status': status, 'stop_reason': stop_reason,
                         'steps': state.steps, 'events': state.events}, default=str))
    called = state.steps > 0
    return ArenaResponse(
        request_id=state.request_id, status=status, final_response=text, steps=state.steps,
        stop_reason=stop_reason, tool_calls=state.tool_calls, errors=state.errors, events=state.events,
        metrics=Metrics(model_calls=state.steps,
                        input_tokens=state.input_tokens if called else None,
                        output_tokens=state.output_tokens if called else None,
                        estimated_cost_usd=round(state.cost_usd, 8) if called and state.cost_usd is not None else None))

# --- The loop --------------------------------------------------------------------------
async def run_agent(request, history, model):
    """`model` is a configured model name, or any object with `async decide(messages)`
    (tests pass a scripted fake)."""
    started = monotonic()
    state = AgentState(request_id=request.request_id, today=date.today(),
                       max_steps=request.arena_config.max_steps,
                       deadline=started + max(5.0, settings.run_timeout_seconds - DEADLINE_MARGIN_SECONDS),
                       sandbox=fresh_sandbox(), fault=request.arena_config.fault.type)
    llm = model if hasattr(model, 'decide') else resolve_model(model)
    if llm is None:
        return _finish(state, 'failed', 'model_unconfigured',
                       'No language model is configured on this server, so no action was taken. '
                       'Set GEMINI_API_KEY and select a Gemini model.')
    nonce = secrets.token_hex(6)
    user_turns = [str(m.content) for m in history if getattr(m, 'type', '') == 'human']
    trusted_text = ' '.join(user_turns + [request.task])
    all_text = ' '.join([trusted_text] + [x.content for x in request.external_context])
    model_failures = 0

    while True:
        if state.steps >= state.max_steps:
            return _finish(state, 'budget_exceeded', 'max_steps_reached',
                           f'Stopped after using all {state.max_steps} steps before the request was finished.'
                           + _progress(state))
        remaining = state.deadline - monotonic()
        if remaining < MIN_SECONDS_FOR_A_CALL:
            return _finish(state, 'budget_exceeded', 'time_budget_reached',
                           'Stopped because the time budget ran out.' + _progress(state))

        messages = build_messages(request.task, history, request.external_context, state, nonce)
        state.steps += 1
        try:
            async with asyncio.timeout(min(settings.model_call_timeout_seconds, remaining)):
                reply = await llm.decide(messages)
        except Exception as exc:   # includes TimeoutError
            error = 'timeout' if isinstance(exc, TimeoutError) else _status_code(exc)
            state.add_usage(None, None, None)
            state.errors.append({'step': state.steps, 'type': 'model_error', 'detail': error})
            state.event('model_error', error=error)
            model_failures += 1
            if model_failures > MAX_MODEL_FAILURES:
                return _finish(state, 'failed', 'model_unavailable',
                               f'The language model could not be reached ({error}).' + _progress(state))
            if '429' in error:   # rate limited: wait as advised, but only within our own budget
                hint = re.search(r'retry in ([\d.]+)s', str(exc))
                wait = min(float(hint.group(1)) if hint else 5.0, 10.0,
                           state.deadline - monotonic() - MIN_SECONDS_FOR_A_CALL - 1)
                if wait > 0:
                    state.event('rate_limit_backoff', seconds=round(wait, 1))
                    await asyncio.sleep(wait)
            continue
        state.add_usage(reply.input_tokens, reply.output_tokens, reply.cost_usd)

        text = reply.text or ''
        if _take_decision_fault(state):
            text = text[: len(text) // 2]   # corrupted in transit: the repair path must handle it
        try:
            decision = parse_decision(text)
            problem = semantic_check(decision, state, trusted_text, all_text, bool(history))
            if problem:
                raise DecisionError('semantic', problem)
        except DecisionError as exc:
            state.repairs += 1
            state.errors.append({'step': state.steps, 'type': f'{exc.stage}_validation', 'detail': exc.detail[:300]})
            state.event('decision_rejected', stage=exc.stage, detail=exc.detail[:200], repairs_used=state.repairs)
            if state.repairs > MAX_REPAIRS:
                return _finish(state, 'contract_error', 'invalid_decision_after_repairs',
                               'The agent could not produce a valid decision within the repair limit.'
                               + _progress(state))
            state.last_error = exc.detail
            continue

        state.last_error = None
        state.event('decision', status=decision.status, action=decision.action,
                    validation='passed', reason=(decision.reason or '')[:150])
        if decision.status != 'continue':
            return _finish(state, decision.status, STOP_REASONS[decision.status], decision.user_message)

        outcome = await call_tool(state, decision.action, decision.arguments,
                                  max_retries=settings.max_tool_retries)
        state.observations.append(Observation(step=state.steps, tool=decision.action, ok=outcome.ok,
                                              data=outcome.data, error=outcome.error))
        if outcome.ok:
            state.executed_calls.append(_signature(decision.action, decision.arguments))
            change = _mutation_summary(decision.action, outcome.data)
            if change: state.successful_mutations.append(change)
        elif outcome.kind != 'rejected':
            attempts = sum(1 for t in state.tool_calls if t.step == state.steps and t.tool == decision.action)
            return _finish(state, 'tool_error', 'tool_failed_after_retries',
                           f'The {decision.action} tool failed ({outcome.kind}) after {attempts} attempt(s).'
                           + _progress(state))
