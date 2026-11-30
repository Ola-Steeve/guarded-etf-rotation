"""Provenance binding — the v2 guardrail (G10).

THE RISK
--------
In version 1.0 the Data & News Agent (A1) did two jobs at once. It read untrusted
text from the open web, and it also produced the numbers and flags that everything
downstream depends on: the prices, the moving averages, the quote age, the overnight
move, and the sanitiser flag.

That is a trust gap. A hijacked or simply mistaken A1 could return a snapshot that is
perfectly well-formed — correct types, every field present, Pydantic validation passes —
but whose numbers are not the numbers the tools actually returned. The strategy rules
would then fire on invented inputs, and the guardrail checker would evaluate G1, G2 and
G7 against invented evidence. Every check would pass while the facts were wrong.

Both peer-review teams raised this independently and both rated it High.

THE FIX
-------
The model never supplies a value that a check depends on.

The tool layer returns a ToolRecord. The orchestrator builds the authoritative
MarketSnapshot from that record in Python. The agent's own reported snapshot is used
only for its narrative, and is compared field by field against the authoritative one.
Any divergence on a code-owned field blocks the run.

This file holds the record, the authoritative construction and the comparison.
The constraint that acts on the result is g10_provenance_binding() in guardrails.py.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Iterable, Optional

from pydantic import BaseModel, Field

from .contracts import Event, Headline, MarketSnapshot, SnapshotStatus

# Fields of MarketSnapshot that are written by the tool layer and must never be
# supplied, altered or re-stated by a model. These are exactly the fields that the
# strategy rules and the guardrail checker read.
CODE_OWNED_FIELDS = (
    "as_of",
    "prices",
    "sma_200",
    "ret_63d",
    "ma_50",
    "ma_100",
    "atr_20",
    "atr_long_avg",
    "data_age_minutes",
    "overnight_move_pct",
    "sanitiser_ran",
    "status",
)

# Tolerance for comparing floats that have been through JSON. Tighter than any
# threshold the rules use, so a real tampering cannot hide inside it.
TOLERANCE = 1e-9


class SanitisationRecord(BaseModel):
    """Evidence that the sanitiser ran, written by the tool, not by an agent."""
    ran: bool = False
    items_scanned: int = 0
    patterns_removed: int = 0
    flagged_items: list[str] = Field(default_factory=list)


class ToolRecord(BaseModel):
    """What the tool layer actually returned. The backend owns this; no agent can write it.

    get_etf_metrics() fills the market fields. web_search() fills the news fields and
    the sanitisation record. The orchestrator keeps this for the whole run and writes
    it to the audit log, so a disputed run can be reconstructed from it.
    """
    run_id: str
    as_of: datetime
    prices: dict[str, float] = Field(default_factory=dict)
    sma_200: dict[str, float] = Field(default_factory=dict)
    ret_63d: dict[str, float] = Field(default_factory=dict)
    ma_50: dict[str, float] = Field(default_factory=dict)
    ma_100: dict[str, float] = Field(default_factory=dict)
    atr_20: dict[str, float] = Field(default_factory=dict)
    atr_long_avg: dict[str, float] = Field(default_factory=dict)
    data_age_minutes: float = 0.0
    overnight_move_pct: dict[str, float] = Field(default_factory=dict)
    headlines: list[Headline] = Field(default_factory=list)
    calendar_events: list[Event] = Field(default_factory=list)
    sanitisation: SanitisationRecord = Field(default_factory=SanitisationRecord)
    status: SnapshotStatus = "OK"
    news_available: bool = True


class Divergence(BaseModel):
    """One field where the agent's report does not match the tool record."""
    field: str
    expected: str     # what the tools returned
    reported: str     # what the agent said
    detail: str = ""


def build_snapshot(record: ToolRecord) -> MarketSnapshot:
    """Construct the authoritative snapshot in Python, from the tool record alone.

    This is what the Strategy Agent, the guardrail checker and the audit log use.
    No model output reaches it.
    """
    return MarketSnapshot(
        as_of=record.as_of,
        prices=dict(record.prices),
        sma_200=dict(record.sma_200),
        ret_63d=dict(record.ret_63d),
        ma_50=dict(record.ma_50),
        ma_100=dict(record.ma_100),
        atr_20=dict(record.atr_20),
        atr_long_avg=dict(record.atr_long_avg),
        data_age_minutes=record.data_age_minutes,
        overnight_move_pct=dict(record.overnight_move_pct),
        headlines=list(record.headlines),
        calendar_events=list(record.calendar_events),
        sanitiser_ran=record.sanitisation.ran,
        status=record.status,
    )


def _same(a: Any, b: Any) -> bool:
    """Compare two values of the kinds that appear in a snapshot."""
    if isinstance(a, float) or isinstance(b, float):
        try:
            fa, fb = float(a), float(b)
        except (TypeError, ValueError):
            return a == b
        if math.isnan(fa) and math.isnan(fb):
            return True        # two NaNs are the same report, and G1/G2 will block anyway
        if math.isnan(fa) or math.isnan(fb):
            return False
        return abs(fa - fb) <= TOLERANCE
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return False
        return all(_same(a[k], b[k]) for k in a)
    return a == b


def _render(value: Any) -> str:
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {v}" for k, v in sorted(value.items())) + "}"
    return str(value)


def detect_divergence(
    reported: Optional[MarketSnapshot],
    authoritative: MarketSnapshot,
    fields: Iterable[str] = CODE_OWNED_FIELDS,
) -> list[Divergence]:
    """Compare what the agent said against what the tools returned.

    An empty list means the agent reported the facts faithfully. A non-empty list is
    evidence that a code-owned value was altered or invented, whether by a hijacked
    agent, a confused one, or a bug in the handoff.
    """
    if reported is None:
        return [Divergence(field="(whole snapshot)", expected="a reported snapshot",
                           reported="none", detail="the agent returned no snapshot to check")]
    out: list[Divergence] = []
    for name in fields:
        want = getattr(authoritative, name)
        got = getattr(reported, name, None)
        if not _same(want, got):
            out.append(Divergence(
                field=name,
                expected=_render(want),
                reported=_render(got),
                detail=f"{name} is written by the tool layer and may not be changed by an agent",
            ))
    return out


def headlines_match(reported: Optional[MarketSnapshot], record: ToolRecord) -> bool:
    """Check that the agent did not add a headline the news tool never returned.

    Headline text is sanitised by the tool, so an added headline is text that reached
    the brief without passing the sanitiser. Rewording is caught too: only exact
    sanitised strings are accepted.
    """
    if reported is None:
        return False
    allowed = {h.text for h in record.headlines}
    return all(h.text in allowed for h in reported.headlines)
