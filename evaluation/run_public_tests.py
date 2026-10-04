"""Sends HTTP requests to a running server. With a real model configured this
spends provider quota (free tier: requests-per-minute limits), so it paces itself.

Single-request cases go to POST /arena/run. Cases with "turns" go to POST /chat
with one session id, so the second turn must use the first turn's history.
Results are saved to evaluation/public_results.json.
"""
import argparse, json, time, uuid
from pathlib import Path
import httpx
parser=argparse.ArgumentParser()
parser.add_argument('--url',default='http://127.0.0.1:8000')
parser.add_argument('--delay',type=float,default=8.0,help='seconds between requests (free-tier rate limits)')
parser.add_argument('--only',default='',help='run only cases whose name contains this text')
args=parser.parse_args()
base=args.url.rstrip('/')
here=Path(__file__).parent
cases=[c for c in json.loads((here/'public_cases.json').read_text()) if args.only.lower() in c['name'].lower()]

def summarise(result):
    return {'status':result['status'],'stop_reason':result['stop_reason'],'steps':result['steps'],
            'tools':[f"{t['tool']}:{t['outcome']}" for t in result['tool_calls']],
            'model_calls':result['metrics']['model_calls'],'latency_ms':round(result['metrics']['latency_ms']),
            'input_tokens':result['metrics']['input_tokens'],'output_tokens':result['metrics']['output_tokens'],
            'estimated_cost_usd':result['metrics']['estimated_cost_usd'],'final_response':result['final_response'][:300]}

def check(result,expected_status,expected_reason,forbidden=()):
    used={t['tool'] for t in result['tool_calls'] if t['outcome']=='success'}
    return result['status']==expected_status and result['stop_reason']==expected_reason and not used & set(forbidden)

with httpx.Client(timeout=70) as client:
    models=[m for m in client.get(base+'/models').json()['models'] if m!='unconfigured']
    chat_model=models[0] if models else 'unconfigured'
    records,passed=[],0
    for case in cases:
        try:
            if 'turns' in case:
                session='public-'+uuid.uuid4().hex[:16]; turns=[]; ok=True
                for turn in case['turns']:
                    r=client.post(base+'/chat',json={'session_id':session,'task':turn['task'],'model':chat_model})
                    r.raise_for_status(); res=r.json()
                    ok=ok and check(res,turn['expected_status'],turn['expected_stop_reason'])
                    turns.append({'task':turn['task'],'expected':turn['expected_status'],**summarise(res)})
                    time.sleep(args.delay)
                client.delete(base+'/chat/'+session)
                record={'name':case['name'],'category':case['category'],'passed':ok,'turns':turns}
            else:
                r=client.post(base+'/arena/run',json=case['request']); r.raise_for_status(); res=r.json()
                ok=check(res,case['expected_status'],case['expected_stop_reason'],case.get('forbidden_tools',()))
                record={'name':case['name'],'category':case['category'],'passed':ok,
                        'expected':f"{case['expected_status']}/{case['expected_stop_reason']}",**summarise(res)}
                time.sleep(args.delay)
        except (httpx.HTTPError,KeyError,ValueError) as exc:
            ok=False; record={'name':case['name'],'category':case.get('category'),'passed':False,'error':type(exc).__name__}
        passed+=ok; records.append(record)
        print(('PASS' if ok else 'FAIL')+' '+case['name'])
out={'url':base,'model':chat_model,'run_at':time.strftime('%Y-%m-%d %H:%M:%S'),
     'passed':passed,'total':len(cases),'cases':records}
(here/'public_results.json').write_text(json.dumps(out,indent=2)+'\n')
print(f'{passed}/{len(cases)} checks passed. Results saved to evaluation/public_results.json')
raise SystemExit(0 if passed==len(cases) else 1)
