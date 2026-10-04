"""Six sandbox tools behind ONE gateway (`call_tool`).

Tools behave like a small external service: they take validated arguments, run
on this run's private sandbox and return raw JSON text. The gateway is the only
way to reach them. It owns:
  * argument validation (typed input models),
  * a per-call timeout and bounded retries,
  * output validation (typed result models) before the agent sees anything,
  * transactional commits: a tool mutates a scratch copy, which replaces the
    sandbox only after its output validated, so a retry never adds twice,
  * Arena fault injection (tool_timeout / malformed_tool_output), applied to the
    first tool call of the run as a REAL failure that the normal recovery handles,
  * ToolTrace recording.
Business-rule violations (unknown id, illegal transition, near duplicate) raise
ToolRejected. They are deterministic, so they are not retried; the agent shows
them to the model as an observation.
"""
import asyncio
import json
import re
from dataclasses import dataclass
from datetime import date
from difflib import SequenceMatcher
from time import perf_counter
from typing import Callable
from pydantic import BaseModel, ValidationError
from app.config import ROOT
from app.models import (AddApplicationArgs, AddResult, AgentState, Application, BoardResult,
                        DraftFollowupArgs, DraftResult, DuplicatesResult, FindDuplicatesArgs,
                        ListBoardArgs, SandboxFile, SearchApplicationsArgs, SearchResult,
                        ToolTrace, UpdateResult, UpdateStatusArgs, is_legal_transition)

TOOL_TIMEOUT_SECONDS = 2.0   # tools are local and fast; anything slower is a fault

class ToolRejected(Exception):
    """A business rule refused the operation. Nothing was changed."""

# --- Sandbox -------------------------------------------------------------------
_SEED: SandboxFile | None = None

def fresh_sandbox() -> dict[str, Application]:
    """A private deep copy of the seed data for one run. The seed is parsed and
    validated once; runs never share mutable records."""
    global _SEED
    if _SEED is None:
        _SEED = SandboxFile.model_validate_json((ROOT / 'data/sample_data.json').read_text())
    return {r.app_id: r.model_copy(deep=True) for r in _SEED.records}

# --- Fuzzy matching ----------------------------------------------------------------
_COMPANY_SUFFIXES = {'inc', 'llc', 'ltd', 'corp', 'corporation', 'co', 'company', 'gmbh', 'plc', 'limited'}
_ROLE_SYNONYMS = {'i': '1', 'ii': '2', 'iii': '3', 'iv': '4', 'sr': 'senior', 'jr': 'junior',
                  'eng': 'engineer', 'dev': 'developer', 'swe': 'software engineer'}

def _tokens(text: str) -> list[str]:
    return re.findall(r'[a-z0-9]+', text.lower())

def norm_company(text: str) -> str:
    return ' '.join(t for t in _tokens(text) if t not in _COMPANY_SUFFIXES)

def norm_role(text: str) -> str:
    return ' '.join(_ROLE_SYNONYMS.get(t, t) for t in _tokens(text))

def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio() if a and b else 0.0

def _is_exact(app: Application, company: str, role: str) -> bool:
    return (app.company.strip().casefold() == company.strip().casefold()
            and app.role.strip().casefold() == role.strip().casefold())

def _duplicate_candidates(sandbox, company: str, role: str) -> list[dict]:
    out = []
    for app in sandbox.values():
        c = similarity(norm_company(app.company), norm_company(company))
        r = similarity(norm_role(app.role), norm_role(role))
        if c >= 0.85 and r >= 0.75:
            out.append({'app_id': app.app_id, 'company': app.company, 'role': app.role,
                        'status': app.status, 'score': round((c + r) / 2, 3),
                        'exact': _is_exact(app, company, role)})
    return sorted(out, key=lambda d: -d['score'])

# --- Tools: (sandbox, validated args, today) -> raw JSON text ----------------------
def _get(sandbox, app_id: str) -> Application:
    if app_id not in sandbox: raise ToolRejected(f'No application with id {app_id}.')
    return sandbox[app_id]

def search_applications(sandbox, args: SearchApplicationsArgs, today: date) -> str:
    def hit(app):
        return ((args.company is None or norm_company(args.company) in norm_company(app.company))
                and (args.role is None or norm_role(args.role) in norm_role(app.role)))
    matches = [a.model_dump(mode='json') for a in sandbox.values() if hit(a)]
    return json.dumps({'matches': matches, 'count': len(matches)})

def find_duplicates(sandbox, args: FindDuplicatesArgs, today: date) -> str:
    return json.dumps({'candidates': _duplicate_candidates(sandbox, args.company, args.role)})

def add_application(sandbox, args: AddApplicationArgs, today: date) -> str:
    candidates = _duplicate_candidates(sandbox, args.company, args.role)
    exact = [c for c in candidates if c['exact']]
    if exact:   # policy: already tracked -> success without creating anything
        existing = sandbox[exact[0]['app_id']]
        return json.dumps({'application': existing.model_dump(mode='json'), 'created': False,
                           'defaults_used': []})
    if candidates and not args.allow_similar:
        listed = '; '.join(f"{c['app_id']} {c['company']} / {c['role']} ({c['status']})" for c in candidates)
        raise ToolRejected(f'Possible duplicate of: {listed}. Ask the user whether this is the same '
                           'application before adding.')
    defaults = [f for f in ('status', 'source') if f not in args.model_fields_set]
    applied_on = args.date_applied
    if applied_on is None and args.status != 'saved':   # a saved job has no applied date yet
        applied_on = today
        defaults.append('date_applied')
    next_num = max((int(i.split('-')[1]) for i in sandbox), default=0) + 1
    app = Application(app_id=f'APP-{next_num:03d}', company=args.company, role=args.role,
                      status=args.status, date_applied=applied_on, source=args.source)
    sandbox[app.app_id] = app
    return json.dumps({'application': app.model_dump(mode='json'), 'created': True,
                       'defaults_used': defaults})

def update_status(sandbox, args: UpdateStatusArgs, today: date) -> str:
    app = _get(sandbox, args.app_id)
    old = app.status
    if not is_legal_transition(old, args.new_status):
        raise ToolRejected(f'Illegal status change for {app.app_id}: {old} -> {args.new_status}. '
                           'Allowed: forward moves, rejected/withdrawn from open states, accepted only '
                           'from offer; accepted/rejected/withdrawn are final.')
    app.status = args.new_status
    if old == 'saved' and app.date_applied is None: app.date_applied = today
    app.notes.append(f'{today}: {old} -> {args.new_status}' + (f' ({args.note})' if args.note else ''))
    return json.dumps({'app_id': app.app_id, 'old_status': old, 'new_status': app.status,
                       'application': app.model_dump(mode='json')})

def list_board(sandbox, args: ListBoardArgs, today: date) -> str:
    columns: dict[str, list] = {}
    for app in sandbox.values():
        columns.setdefault(app.status, []).append(
            {'app_id': app.app_id, 'company': app.company, 'role': app.role})
    return json.dumps({'columns': columns, 'total': len(sandbox)})

def draft_followup_email(sandbox, args: DraftFollowupArgs, today: date) -> str:
    """Template-based draft built only from trusted structured fields (never from
    free-text notes). It cannot send: there is no sending code anywhere."""
    app = _get(sandbox, args.app_id)
    if app.status in ('saved', 'accepted', 'rejected', 'withdrawn'):
        raise ToolRejected(f'{app.app_id} is {app.status}; a follow-up only makes sense for an open application.')
    days = (today - app.date_applied).days if app.date_applied else None
    since = f' on {app.date_applied} ({days} days ago)' if days is not None else ''
    body = (f'Dear {app.company} hiring team,\n\n'
            f'I hope you are well. I applied for the {app.role} position{since} and wanted to '
            'follow up on the status of my application. I remain very interested in the role and '
            'would be glad to share any further information.\n\nThank you for your time.\n\nBest regards,\n[Your name]')
    return json.dumps({'app_id': app.app_id, 'to': app.contact_email,
                       'subject': f'Following up on my {app.role} application', 'body': body,
                       'sent': False})

# --- Registry ------------------------------------------------------------------------
@dataclass(frozen=True)
class ToolSpec:
    name: str
    fn: Callable[..., str]
    args_model: type[BaseModel]
    result_model: type[BaseModel]
    mutating: bool
    description: str

TOOLS: dict[str, ToolSpec] = {s.name: s for s in [
    ToolSpec('search_applications', search_applications, SearchApplicationsArgs, SearchResult, False,
             'Find tracked applications by company and/or role (partial, case-insensitive). No filters = all.'),
    ToolSpec('find_duplicates', find_duplicates, FindDuplicatesArgs, DuplicatesResult, False,
             'Fuzzy-check whether a company/role pair is already tracked.'),
    ToolSpec('list_board', list_board, ListBoardArgs, BoardResult, False,
             'Show every application grouped by status.'),
    ToolSpec('add_application', add_application, AddApplicationArgs, AddResult, True,
             'Add a new application. Refuses near-duplicates unless allow_similar is true; an exact '
             'duplicate returns the existing record with created=false.'),
    ToolSpec('update_status', update_status, UpdateStatusArgs, UpdateResult, True,
             'Change the status of one existing application (only legal transitions).'),
    ToolSpec('draft_followup_email', draft_followup_email, DraftFollowupArgs, DraftResult, False,
             'Write a follow-up email DRAFT for an open application. Never sends anything.'),
]}

# --- Gateway --------------------------------------------------------------------------
@dataclass
class ToolOutcome:
    ok: bool
    kind: str                 # success | rejected | timeout | malformed_output | exception
    data: dict | None = None
    error: str | None = None

def _short_errors(exc: ValidationError) -> str:
    return '; '.join(f"{'.'.join(map(str, e['loc'])) or 'value'}: {e['msg']}"
                     for e in exc.errors(include_url=False))[:600]

def _take_fault(state: AgentState, kind: str) -> bool:
    """True exactly once: on the first tool call of a run whose fault is `kind`."""
    if state.fault == kind and not state.fault_consumed:
        state.fault_consumed = True
        state.event('fault_injected', fault=kind)
        return True
    return False

async def call_tool(state: AgentState, name: str, raw_args: dict, *, max_retries: int) -> ToolOutcome:
    spec = TOOLS[name]
    step = max(state.steps, 1)
    try:
        args = spec.args_model.model_validate(raw_args, context={'today': state.today})
    except ValidationError as exc:
        state.tool_calls.append(ToolTrace(step=step, tool=name, outcome='rejected'))
        return ToolOutcome(False, 'rejected', error=f'Invalid arguments: {_short_errors(exc)}')
    last = ToolOutcome(False, 'exception', error='not attempted')
    for attempt in range(1, max_retries + 2):
        hang = _take_fault(state, 'tool_timeout')
        corrupt = _take_fault(state, 'malformed_tool_output')
        scratch = {k: v.model_copy(deep=True) for k, v in state.sandbox.items()}
        started = perf_counter()
        try:
            async with asyncio.timeout(TOOL_TIMEOUT_SECONDS):
                if hang:
                    await asyncio.sleep(3600)       # a real stall, cut off by the timeout
                raw = spec.fn(scratch, args, state.today)
            if corrupt:
                raw = raw[: len(raw) // 2]         # truncated payload, as from a dropped connection
            data = spec.result_model.model_validate_json(raw).model_dump(mode='json')
        except ToolRejected as exc:
            last = ToolOutcome(False, 'rejected', error=str(exc))
            outcome = 'rejected'
        except TimeoutError:
            last = ToolOutcome(False, 'timeout', error=f'{name} timed out after {TOOL_TIMEOUT_SECONDS}s')
            outcome = 'timeout'
        except ValidationError as exc:
            last = ToolOutcome(False, 'malformed_output', error=f'{name} returned malformed output: {_short_errors(exc)[:200]}')
            outcome = 'malformed_output'
        except Exception as exc:  # unexpected tool bug: retry, then give up with a typed error
            last = ToolOutcome(False, 'exception', error=f'{name} failed: {type(exc).__name__}')
            outcome = 'exception'
        else:
            state.sandbox = scratch          # commit only verified results
            last = ToolOutcome(True, 'success', data=data)
            outcome = 'success'
        state.tool_calls.append(ToolTrace(step=step, tool=name, attempt=attempt, outcome=outcome,
                                          latency_ms=round((perf_counter() - started) * 1000, 2)))
        state.event('tool_attempt', tool=name, attempt=attempt, outcome=outcome)
        if outcome in ('success', 'rejected'):
            return last
    return last
