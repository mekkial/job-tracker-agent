"""Model boundary. The agent only knows the `DecisionModel` interface:
    async decide(messages) -> ModelReply(text, input_tokens, output_tokens, cost_usd)
Production uses Gemini through LangChain; tests pass a scripted fake with the same
method, so the whole loop runs offline, free and deterministic.

We ask Gemini for JSON text (response_mime_type) and parse/validate it ourselves
in the agent. That keeps "parse -> schema validate -> semantic validate" as
explicit, observable steps, and a free-form `arguments` object needs no
provider-specific schema support.
"""
from dataclasses import dataclass
from typing import Protocol
from langchain_core.messages import BaseMessage
from app.config import settings

# USD per 1M text tokens (paid-tier list prices: input, output), from
# https://ai.google.dev/gemini-api/docs/pricing, checked 2026-10-03. Free-tier calls
# are billed $0; we still report what a run WOULD cost so models can be compared.
# A model missing here reports cost as null (unknown), never 0.
PRICES_PER_MILLION = {
    'gemini-3.8-flash': (0.75, 3.75),        # promotional price until 2026-12-31
    'gemini-3.5-flash': (1.50, 9.00),
    'gemini-3.1-flash-lite': (0.25, 1.50),
    'gemini-2.5-flash': (0.30, 2.50),
}

@dataclass
class ModelReply:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None

class DecisionModel(Protocol):
    name: str
    async def decide(self, messages: list[BaseMessage]) -> ModelReply: ...

def estimate_cost(model: str, input_tokens: int | None, output_tokens: int | None) -> float | None:
    price = PRICES_PER_MILLION.get(model)
    if price is None or input_tokens is None or output_tokens is None:
        return None   # unknown stays unknown; never a fabricated zero
    return round((input_tokens * price[0] + output_tokens * price[1]) / 1_000_000, 8)

class GeminiModel:
    def __init__(self, name: str, api_key: str):
        from langchain_google_genai import ChatGoogleGenerativeAI
        self.name = name
        self._llm = ChatGoogleGenerativeAI(
            model=name, google_api_key=api_key, temperature=0,
            max_output_tokens=settings.max_output_tokens,
            response_mime_type='application/json',
            thinking_budget=0,        # economy: no hidden reasoning tokens, lower latency
            max_retries=0,            # the agent owns retries and step accounting
            timeout=settings.model_call_timeout_seconds)

    async def decide(self, messages: list[BaseMessage]) -> ModelReply:
        msg = await self._llm.ainvoke(messages)
        text = msg.text if isinstance(msg.text, str) else msg.text()
        usage = msg.usage_metadata or {}
        inp, out = usage.get('input_tokens'), usage.get('output_tokens')
        return ModelReply(text, inp, out, estimate_cost(self.name, inp, out))

def _allowed() -> list[str]:
    return [m.strip() for m in settings.allowed_models.split(',') if m.strip()]

def available_models() -> list[str]:
    """Selectable model names (never keys). Gemini models appear only when a key is
    configured. 'unconfigured' is always listed: it is the offline default that
    explains no provider is set, so the UI and infrastructure tests work keyless."""
    names = []
    if settings.gemini_api_key.get_secret_value():
        names = [m for m in _allowed() if m.startswith('gemini-')]
        if settings.model_name in names:   # default first, so the UI selects it
            names.remove(settings.model_name); names.insert(0, settings.model_name)
    return names + ['unconfigured']

def default_model() -> str:
    return available_models()[0]

_clients: dict[str, GeminiModel] = {}   # stateless HTTP clients, reused across runs

def resolve_model(name: str) -> DecisionModel | None:
    if name in available_models() and name.startswith('gemini-'):
        if name not in _clients:
            _clients[name] = GeminiModel(name, settings.gemini_api_key.get_secret_value())
        return _clients[name]
    return None
