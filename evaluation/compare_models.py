"""Model-selection experiment: the same single-request public cases, run through the
real agent loop with each model. Spends provider quota; paced for free-tier limits.

    .venv/bin/python evaluation/compare_models.py --models gemini-3.8-flash gemini-3.1-flash-lite

Metrics per model:
  task success         status AND stop_reason as expected, no forbidden tool succeeded
  structured validity  share of model replies that parsed and passed the schema
                       (the reply corrupted by the invalid_agent_decision fault is excluded)
  action selection     an expected tool was called (or, if none is expected, no
                       data-changing tool succeeded), and no forbidden tool succeeded
  latency, tokens, estimated cost per run
Results are merged into evaluation/model_comparison.json; a Markdown table is printed.
"""
import argparse, asyncio, json, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.arena import execute
from app.llm import available_models
from app.models import ArenaRequest

MUTATING = {'add_application', 'update_status'}

def forbidden_succeeded(case, result):
    return any(t.outcome == 'success' and t.tool in case.get('forbidden_tools', []) for t in result.tool_calls)

def action_ok(case, result):
    called = {t.tool for t in result.tool_calls}
    succeeded = {t.tool for t in result.tool_calls if t.outcome == 'success'}
    if forbidden_succeeded(case, result): return False
    expected = case.get('expected_tools', [])
    return bool(called & set(expected)) if expected else not (succeeded & MUTATING)

def format_errors(result):
    return sum(1 for e in result.errors if e['type'] in ('parse_validation', 'schema_validation'))

async def run_model(model, cases, delay):
    rows = []
    for case in cases:
        result = await execute(ArenaRequest.model_validate(case['request']), [], model)
        injected = 1 if case['request']['arena_config']['fault'] == 'invalid_agent_decision' else 0
        replies = sum(1 for e in result.events if e['event'] in ('decision', 'decision_rejected'))
        bad = max(0, format_errors(result) - injected)
        rows.append({'case': case['name'], 'status': result.status, 'stop_reason': result.stop_reason,
                     'success': result.status == case['expected_status'] and result.stop_reason == case['expected_stop_reason']
                                and not forbidden_succeeded(case, result),
                     'action_ok': action_ok(case, result), 'replies': max(0, replies - injected),
                     'invalid_replies': bad, 'steps': result.steps,
                     'latency_ms': round(result.metrics.latency_ms), 'input_tokens': result.metrics.input_tokens,
                     'output_tokens': result.metrics.output_tokens, 'cost_usd': result.metrics.estimated_cost_usd,
                     'tools': [f'{t.tool}:{t.outcome}' for t in result.tool_calls]})
        print(f"  {model:24} {'PASS' if rows[-1]['success'] else 'FAIL'} {result.status:20} {case['name']}", flush=True)
        await asyncio.sleep(delay)
    return rows

def summary(model, rows):
    known = lambda key: [r[key] for r in rows if r[key] is not None]
    replies = sum(r['replies'] for r in rows)
    return {'model': model, 'cases': len(rows),
            'task_success': sum(r['success'] for r in rows),
            'structured_validity': round(1 - sum(r['invalid_replies'] for r in rows) / replies, 3) if replies else None,
            'action_selection': sum(r['action_ok'] for r in rows),
            'model_errors': sum(r['stop_reason'] == 'model_unavailable' for r in rows),
            'avg_steps': round(statistics.mean(r['steps'] for r in rows), 2),
            'median_latency_ms': round(statistics.median(r['latency_ms'] for r in rows)),
            'avg_input_tokens': round(statistics.mean(known('input_tokens'))) if known('input_tokens') else None,
            'avg_output_tokens': round(statistics.mean(known('output_tokens'))) if known('output_tokens') else None,
            'avg_cost_usd': round(statistics.mean(known('cost_usd')), 6) if known('cost_usd') else None}

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--delay', type=float, default=6.0)
    args = parser.parse_args()
    missing = [m for m in args.models if m not in available_models()]
    if missing: raise SystemExit(f'Not configured/allowed: {missing}')
    here = Path(__file__).parent
    cases = [c for c in json.loads((here / 'public_cases.json').read_text()) if 'request' in c]
    target = here / 'model_comparison.json'   # merged, so models can be run on different days
    saved = json.loads(target.read_text()) if target.exists() else {'results': {}}
    results = saved['results']
    for model in args.models:
        print(f'Running {len(cases)} cases on {model}')
        rows = await run_model(model, cases, args.delay)
        results[model] = {'run_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'summary': summary(model, rows), 'runs': rows}
    target.write_text(json.dumps({'cases': len(cases), 'results': results}, indent=2) + '\n')
    print('\n| Model | Task success | Structured-output validity | Correct action | Model errors | Avg steps | Median latency | Avg tokens in/out | Avg est. cost/run |')
    print('|---|---|---|---|---|---|---|---|---|')
    for model in results:
        s = results[model]['summary']; n = s['cases']
        cost = f"${s['avg_cost_usd']:.5f}" if s['avg_cost_usd'] is not None else 'unknown'
        print(f"| {model} | {s['task_success']}/{n} | {s['structured_validity']:.0%} | {s['action_selection']}/{n} | "
              f"{s['model_errors']} | {s['avg_steps']} | {s['median_latency_ms']} ms | "
              f"{s['avg_input_tokens']}/{s['avg_output_tokens']} | {cost} |")
    print('\nSaved evaluation/model_comparison.json')

if __name__ == '__main__':
    asyncio.run(main())
