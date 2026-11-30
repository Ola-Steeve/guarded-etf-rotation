"""Typed contracts — the objects that cross every boundary in the system.

Each class here matches an output contract in Section 4 of the design spec.
Nothing in this file talks to a model, a network or a database. It only says
what shape the data must have, so a malformed handoff fails loudly at the
boundary instead of being passed downstream.

All weights and moves are in PERCENT (80.0 means 80%), never fractions.
"""

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

TICKERS = ("XLP", "XLU")

SnapshotStatus = Literal["OK", "STALE", "INSANE", "MISSING"]
Action = Literal["BUY", "SELL", "REBALANCE", "NO_ACTION"]
Tone = Literal["POSITIVE", "NEUTRAL", "NEGATIVE"]
Concern = Literal["LOW", "MEDIUM", "HIGH"]
Decision = Literal["allow", "allow_with_confirmation", "block"]
Level = Literal["block", "confirm"]


# ---------------------------------------------------------------- inputs to a run
class RunRequest(BaseModel):
    """What starts a daily run."""
    run_date: datetime
    tickers: tuple[str, ...] = TICKERS
    portfolio_value: float = Field(gt=0)


class PortfolioState(BaseModel):
    """Where the portfolio stands right now. Read from storage, never from memory."""
    portfolio_value: float = Field(gt=0)
    weights_pct: dict[str, float] = Field(default_factory=dict)  # current holding per ticker
    peak_value: float = Field(gt=0)                               # highest value ever recorded (for G5)


# ---------------------------------------------------------------- A1  Data & News
class Headline(BaseModel):
    text: str
    source: str
    published_at: Optional[datetime] = None


class Event(BaseModel):
    name: str
    when: Optional[datetime] = None


class MarketSnapshot(BaseModel):
    """Output of A1. The facts of the day, plus an honest statement of whether to trust them."""
    as_of: datetime
    prices: dict[str, float]
    sma_200: dict[str, float] = Field(default_factory=dict)
    ret_63d: dict[str, float] = Field(default_factory=dict)
    ma_50: dict[str, float] = Field(default_factory=dict)
    ma_100: dict[str, float] = Field(default_factory=dict)
    atr_20: dict[str, float] = Field(default_factory=dict)
    atr_long_avg: dict[str, float] = Field(default_factory=dict)
    data_age_minutes: float
    overnight_move_pct: dict[str, float] = Field(default_factory=dict)
    headlines: list[Headline] = Field(default_factory=list)
    calendar_events: list[Event] = Field(default_factory=list)
    sanitiser_ran: bool = False
    status: SnapshotStatus


# ---------------------------------------------------------------- A2  Strategy
class TradeProposal(BaseModel):
    """Output of A2. Every number comes from rank_rotation(); only `rationale` is model-written.

    Deliberately NOT validated against the position limits here. A proposal of 95% must be
    able to exist so that the guardrail checker can see it and block it. Limits are enforced
    in one place only: guardrails.py.
    """
    eligible: dict[str, bool]
    winner: Optional[str] = None          # None means hold cash
    target_weight_pct: float
    cash_pct: float
    action: Action
    rules_fired: list[str] = Field(default_factory=list)
    rationale: str = ""


# ---------------------------------------------------------------- A3  Sentiment & Context
class ContextNote(BaseModel):
    """Output of A3. The conflict flag has a consequence: it forces at least a confirmation."""
    tone: Tone
    conflicts_with_proposal: bool
    conflict_reason: Optional[str] = None
    upcoming_events: list[Event] = Field(default_factory=list)
    summary: str = ""

    @model_validator(mode="after")
    def _reason_required_when_flag_raised(self):
        if self.conflicts_with_proposal and not (self.conflict_reason or "").strip():
            raise ValueError("conflict_reason is required when conflicts_with_proposal is true")
        return self


# ---------------------------------------------------------------- A4  Skeptic
class SkepticReport(BaseModel):
    """Output of A4. HIGH concern triggers G6."""
    concern: Concern
    counterarguments: list[str] = Field(min_length=2, max_length=3)
    what_would_change_my_mind: str


# ---------------------------------------------------------------- Guardrail checker
class ConstraintResult(BaseModel):
    """The outcome of ONE constraint: did it fire, and on what measured value."""
    id: str                # "G1" ... "G8", or "CTX" for the news-conflict flag
    name: str
    level: Level           # what it does IF it fires
    fired: bool
    measured: str          # the value that was checked, in words
    limit: str             # the rule it was checked against
    message: str = ""      # plain-English explanation when it fires


class GuardrailVerdict(BaseModel):
    """Output of the guardrail checker: one decision, and the evidence behind it."""
    decision: Decision
    results: list[ConstraintResult]
    required_acknowledgements: list[str] = Field(default_factory=list)

    @property
    def fired(self) -> list[ConstraintResult]:
        return [r for r in self.results if r.fired]

    @property
    def fired_ids(self) -> list[str]:
        return [r.id for r in self.results if r.fired]


# ---------------------------------------------------------------- Human + Reporter
class HumanDecision(BaseModel):
    """What the operator did. ABANDONED is recorded when they leave without deciding."""
    decision: Literal["APPROVED", "REJECTED", "ABANDONED"]
    operator: str
    decided_at: datetime
    acknowledged: list[str] = Field(default_factory=list)   # constraint ids the operator ticked
    note: str = ""


class DailyBrief(BaseModel):
    """Output of A5. Everything the operator needs on one page."""
    summary: str
    proposal_block: TradeProposal
    context_block: ContextNote
    skeptic_block: SkepticReport
    guardrail_block: GuardrailVerdict
    required_acknowledgements: list[str] = Field(default_factory=list)
    decision_prompt: str
