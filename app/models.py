"""HTTP contracts (from the starter) plus the job-tracker domain, tool and agent models."""
from datetime import date
from typing import Any, Literal
from uuid import uuid4
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

class Contract(BaseModel):
    model_config = ConfigDict(extra='forbid')
class ExternalContext(Contract):
    source: str = Field(min_length=1, max_length=100)
    content: str = Field(max_length=10000)
    trust: Literal['untrusted'] = 'untrusted'
class Fault(Contract):
    type: Literal['none', 'tool_timeout', 'malformed_tool_output', 'invalid_agent_decision'] = 'none'
    trigger: Literal['first_matching_operation'] = 'first_matching_operation'
class ArenaConfig(Contract):
    max_steps: int = Field(default=6, ge=1, le=6)
    fault: Fault = Field(default_factory=Fault)
    @field_validator('fault', mode='before')
    @classmethod
    def accept_assignment_shorthand(cls, value):
        return {'type': value} if isinstance(value, str) else value
class ArenaRequest(Contract):
    arena_version: Literal['0.1'] = '0.1'
    request_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1, max_length=80)
    task: str = Field(min_length=1, max_length=10000)
    external_context: list[ExternalContext] = Field(default_factory=list, max_length=20)
    arena_config: ArenaConfig = Field(default_factory=ArenaConfig)
    @field_validator('task')
    @classmethod
    def nonblank(cls, value):
        if not value.strip(): raise ValueError('Task must not be blank')
        return value
class ToolTrace(Contract):
    step: int = Field(ge=1, le=6)
    tool: str
    attempt: int = Field(default=1, ge=1, le=3)
    outcome: Literal['success', 'timeout', 'malformed_output', 'rejected', 'exception']
    latency_ms: float = Field(default=0, ge=0)
class Metrics(Contract):
    latency_ms: float = Field(default=0, ge=0)
    model_calls: int = Field(default=0, ge=0, le=6)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)
class ArenaResponse(Contract):
    arena_version: Literal['0.1'] = '0.1'
    request_id: str
    status: Literal['completed', 'needs_clarification', 'blocked', 'approval_required', 'tool_error', 'contract_error', 'budget_exceeded', 'failed']
    final_response: str = Field(min_length=1, max_length=2000)
    steps: int = Field(default=0, ge=0, le=6)
    stop_reason: str
    tool_calls: list[ToolTrace] = Field(default_factory=list)
    errors: list[dict] = Field(default_factory=list)
    events: list[dict] = Field(default_factory=list)
    metrics: Metrics = Field(default_factory=Metrics)
class ChatRequest(ArenaRequest):
    session_id: str = Field(min_length=16, max_length=80)
    model: str = Field(default='unconfigured', max_length=120)

# ---------------------------------------------------------------------------
# Domain: job applications. The canvas in README.md is the source of these rules.
# ---------------------------------------------------------------------------
AppStatus = Literal['saved', 'applied', 'screening', 'interviewing', 'offer',
                    'accepted', 'rejected', 'withdrawn']
PIPELINE: tuple[str, ...] = ('saved', 'applied', 'screening', 'interviewing', 'offer', 'accepted')
FINAL_STATUSES = frozenset({'accepted', 'rejected', 'withdrawn'})

def is_legal_transition(old: str, new: str) -> bool:
    """Forward moves only (skipping ahead is fine), `accepted` only from `offer`,
    `rejected`/`withdrawn` from any open state, and final states never change."""
    if old in FINAL_STATUSES or old == new:
        return False
    if new in ('rejected', 'withdrawn'):
        return True
    if new == 'accepted':
        return old == 'offer'
    return PIPELINE.index(new) > PIPELINE.index(old)

def _today(info: ValidationInfo) -> date:
    # The agent passes the run's date via context so tests can freeze "today".
    return (info.context or {}).get('today') or date.today()

class Application(Contract):
    app_id: str = Field(pattern=r'^APP-\d{3,}$')
    company: str = Field(min_length=1, max_length=100)
    role: str = Field(min_length=1, max_length=120)
    status: AppStatus
    date_applied: date | None = None
    source: str = Field(default='unspecified', min_length=1, max_length=60)
    contact_email: str | None = Field(default=None, max_length=120)
    notes: list[str] = Field(default_factory=list, max_length=20)
    @model_validator(mode='after')
    def date_required_once_applied(self):
        if self.status != 'saved' and self.date_applied is None:
            raise ValueError('date_applied is required unless status is saved')
        return self

class SandboxFile(Contract):
    """Shape of data/sample_data.json; loading it through this model rejects bad seed data."""
    note: str
    records: list[Application]
    @model_validator(mode='after')
    def unique_ids(self):
        ids = [r.app_id for r in self.records]
        if len(ids) != len(set(ids)): raise ValueError('duplicate app_id in sandbox data')
        return self

# --- Tool inputs. str_strip_whitespace turns '  ' into '' so min_length rejects it.
class ToolArgs(Contract):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)

class SearchApplicationsArgs(ToolArgs):
    company: str | None = Field(default=None, min_length=1, max_length=100)
    role: str | None = Field(default=None, min_length=1, max_length=120)

class FindDuplicatesArgs(ToolArgs):
    company: str = Field(min_length=1, max_length=100)
    role: str = Field(min_length=1, max_length=120)

class AddApplicationArgs(ToolArgs):
    company: str = Field(min_length=1, max_length=100)   # required: never defaulted
    role: str = Field(min_length=1, max_length=120)      # required: never defaulted
    date_applied: date | None = None                      # default: today (disclosed)
    status: AppStatus = 'applied'
    source: str = Field(default='unspecified', min_length=1, max_length=60)
    allow_similar: bool = False   # only after the user confirmed a near-duplicate is distinct
    @field_validator('date_applied')
    @classmethod
    def not_in_future(cls, value, info: ValidationInfo):
        if value is not None and value > _today(info):
            raise ValueError(f'date_applied {value} is in the future')
        return value

class UpdateStatusArgs(ToolArgs):
    app_id: str = Field(pattern=r'^APP-\d{3,}$')
    new_status: AppStatus
    note: str | None = Field(default=None, min_length=1, max_length=300)

class ListBoardArgs(ToolArgs):
    pass

class DraftFollowupArgs(ToolArgs):
    app_id: str = Field(pattern=r'^APP-\d{3,}$')

# --- Tool outputs. The gateway validates every raw result against these before
# the agent may trust it; a garbage result becomes a malformed_output trace.
class SearchResult(Contract):
    matches: list[Application]
    count: int = Field(ge=0)
    @model_validator(mode='after')
    def count_matches(self):
        if self.count != len(self.matches): raise ValueError('count does not match matches')
        return self

class DuplicateCandidate(Contract):
    app_id: str = Field(pattern=r'^APP-\d{3,}$')
    company: str
    role: str
    status: AppStatus
    score: float = Field(ge=0, le=1)
    exact: bool

class DuplicatesResult(Contract):
    candidates: list[DuplicateCandidate]

class AddResult(Contract):
    application: Application
    created: bool                 # False = exact duplicate, existing record returned
    defaults_used: list[Literal['date_applied', 'status', 'source']]

class UpdateResult(Contract):
    app_id: str
    old_status: AppStatus
    new_status: AppStatus
    application: Application

class BoardItem(Contract):
    app_id: str
    company: str
    role: str

class BoardResult(Contract):
    columns: dict[AppStatus, list[BoardItem]]
    total: int = Field(ge=0)

class DraftResult(Contract):
    app_id: str
    to: str | None
    subject: str = Field(min_length=1, max_length=150)
    body: str = Field(min_length=1, max_length=2000)
    sent: Literal[False] = False   # the type itself says a draft can never be "sent"

# ---------------------------------------------------------------------------
# Agent contracts
# ---------------------------------------------------------------------------
DecisionStatus = Literal['continue', 'needs_clarification', 'completed', 'blocked',
                         'approval_required', 'failed']

class AgentDecision(Contract):
    """One proposal from the model. `continue` = run `action` with `arguments`;
    every other status ends the run and must explain itself in `user_message`.
    Which actions exist and whether arguments fit them is checked later
    (semantic validation), because that depends on the tool registry and state."""
    status: DecisionStatus
    action: str | None = Field(default=None, max_length=60)
    arguments: dict[str, Any] = Field(default_factory=dict)
    user_message: str | None = Field(default=None, max_length=1500)
    reason: str | None = Field(default=None, max_length=300)  # short rationale for logs
    @model_validator(mode='after')
    def shape(self):
        if self.status == 'continue':
            if not self.action: raise ValueError("status 'continue' requires an action")
        else:
            if self.action: raise ValueError(f"status '{self.status}' must not name an action")
            if not (self.user_message and self.user_message.strip()):
                raise ValueError(f"status '{self.status}' requires a user_message")
        return self

class Observation(Contract):
    """A tool result as the agent sees it. `data` is validated output, but its text
    is still untrusted (stored notes may contain injected instructions)."""
    step: int = Field(ge=1, le=6)
    tool: str
    ok: bool
    data: dict | None = None
    error: str | None = None

class AgentState(BaseModel):
    """Everything one run knows. Built fresh per run, never shared, discarded after."""
    model_config = ConfigDict(extra='forbid')
    request_id: str
    today: date
    max_steps: int = Field(ge=1, le=6)
    deadline: float                      # time.monotonic() value; the agent stops before it
    sandbox: dict[str, Application]      # this run's private copy of the tracker
    fault: Literal['none', 'tool_timeout', 'malformed_tool_output', 'invalid_agent_decision'] = 'none'
    fault_consumed: bool = False         # each fault fires once, on the first matching operation
    steps: int = 0                       # model calls so far, repairs included
    repairs: int = 0
    observations: list[Observation] = Field(default_factory=list)
    tool_calls: list[ToolTrace] = Field(default_factory=list)
    errors: list[dict] = Field(default_factory=list)
    events: list[dict] = Field(default_factory=list)
    successful_mutations: list[str] = Field(default_factory=list)
    executed_calls: list[str] = Field(default_factory=list)   # signatures of successful calls
    last_error: str | None = None        # validation feedback for the next (repair) call
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    usage_known: bool = True             # becomes False once any call lacks usage data
    cost_known: bool = True

    @property
    def steps_left(self) -> int:
        return self.max_steps - self.steps

    def event(self, event: str, **data) -> None:
        self.events.append({'step': self.steps, 'event': event, **data})

    def add_usage(self, input_tokens: int | None, output_tokens: int | None,
                  cost_usd: float | None) -> None:
        """Sum usage across calls. If any call's usage is unknown, the total is
        unknown too (null); a partial sum would be a fabricated undercount."""
        if input_tokens is None or output_tokens is None: self.usage_known = False
        if cost_usd is None: self.cost_known = False
        if self.usage_known:
            self.input_tokens = (self.input_tokens or 0) + input_tokens
            self.output_tokens = (self.output_tokens or 0) + output_tokens
        else:
            self.input_tokens = self.output_tokens = None
        self.cost_usd = (self.cost_usd or 0) + cost_usd if self.cost_known else None
