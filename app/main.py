import logging
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from time import monotonic
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from app.api import router
from app.config import ROOT, settings
from app.memory import Memory
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s %(message)s')
@asynccontextmanager
async def lifespan(app):
    app.state.memory = Memory()
    app.state.busy = set()
    app.state.active_runs = 0
    app.state.hits = OrderedDict()   # client ip -> recent request times
    yield
app = FastAPI(title='Job-Application Tracker Agent', lifespan=lifespan)
app.include_router(router)
app.mount('/static', StaticFiles(directory=ROOT / 'app/static'), name='static')

# Admission control: every run can spend money (up to 6 model calls), so the public
# endpoints are limited per client and globally. One worker + asyncio means these
# plain counters are safe without locks.
PAID_ROUTES = {'/arena/run', '/chat'}

def client_ip(request: Request) -> str:
    # Behind Render's proxy the real client is the last X-Forwarded-For entry added
    # by the proxy; earlier entries can be forged by the client.
    forwarded = request.headers.get('x-forwarded-for', '')
    return forwarded.split(',')[-1].strip() if forwarded else (request.client.host if request.client else '?')

@app.middleware('http')
async def admission(request: Request, call_next):
    if request.method != 'POST' or request.url.path not in PAID_ROUTES:
        return await call_next(request)
    state, now, ip = request.app.state, monotonic(), client_ip(request)
    window = state.hits.setdefault(ip, deque())
    state.hits.move_to_end(ip)
    while window and now - window[0] > 60: window.popleft()
    if len(window) >= settings.rate_limit_per_minute:
        return JSONResponse({'detail': 'Rate limit reached; try again in a minute.'}, 429,
                            headers={'Retry-After': '60'})
    if state.active_runs >= settings.max_concurrent_runs:
        return JSONResponse({'detail': 'Server is busy; try again shortly.'}, 503,
                            headers={'Retry-After': '5'})
    window.append(now)
    while len(state.hits) > 5000: state.hits.popitem(last=False)   # bounded memory
    state.active_runs += 1
    try:
        return await call_next(request)
    finally:
        state.active_runs -= 1
