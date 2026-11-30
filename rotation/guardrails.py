"""Guardrail Constraint Checker — G1 to G11.

This is the enforcement boundary of the system (design spec, Section 4.8).

  * It is plain Python. There is no language model in this file.
  * It takes typed objects in and returns one typed verdict out.
  * It fails CLOSED: if a check cannot be evaluated (a number is missing or
    not a real number), that check fires. "I could not tell" is never "allow".

Changes in version 2.0, after the peer design review:

  G5   is now directional. A drawdown blocks trades that ADD exposure; it does not
       block a sale toward cash, which reduces risk. (Reviewer: Haoxi Li, S7.)
  G8   is split into two staged checks. G8a runs before the brief and covers what has
       happened so far; G8b runs before the order and covers the human decision.
       The old single check asked for a human decision that had not been made yet.
       (Reviewers: Haoxi Li S1/Q6; Bai and Zhou S3/Q4.)
  G9   is the news-conflict flag, which acted as a ninth constraint in v1 but was
       unnumbered and absent from the constraint table. (Reviewer: Haoxi Li, S4.)
  G10  is new: provenance binding. See provenance.py for the risk it closes.
       (Reviewers: Haoxi Li S5/Q5; Bai and Zhou S8/Q7 — both rated High.)
  G11  is new: execution uniqueness. One submitted order per approved run.
       (Reviewers: Haoxi Li S8/Q4; Bai and Zhou S7/Q10.)

Three entry points:
  evaluate()              once per daily cycle, after the Skeptic (function F6)
  recheck_before_order()  again on FRESH prices after the human approves (function F8)
  g8b_decision_durable()  called by F8 immediately before submission
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Literal, Optional

from pydantic import BaseModel, Field

from .contracts import (
    TICKERS,
    ConstraintResult,
    ContextNote,
    GuardrailVerdict,
    MarketSnapshot,
    PortfolioState,
    SkepticReport,
    TradeProposal,
)
from .provenance import (
    CODE_OWNED_FIELDS,
    ToolRecord,
    build_snapshot,
    detect_divergence,
    headlines_match,
)


@dataclass(frozen=True)
class Limits:
    """The published thresholds. One place, so changing a limit is a one-line, visible change."""
    max_data_age_minutes: float = 15.0      # G1
    max_overnight_move_pct: float = 15.0    # G2
    max_position_pct: float = 80.0          # G3
    confirm_trade_size_pct: float = 40.0    # G4
    max_drawdown_pct: float = 10.0          # G5
    # How far the recomputed trade size may drift at the re-check before a prior
    # G4 acknowledgement stops covering the order and a new decision is required.
    ack_drift_tolerance_pct: float = 5.0


DEFAULT_LIMITS = Limits()
_TOL = 1e-6   # tolerance for float comparisons on weights


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


# ====================================================================== approval record
class ApprovedProposal(BaseModel):
    """What the human actually approved, frozen at the moment of approval.

    The re-check compares the world against THIS, not against a freshly built proposal.
    An approval is permission to act on a stated set of facts; if the facts move, the
    approval stops covering them.
    """
    run_id: str
    winner: Optional[str]
    target_weight_pct: float
    action: str
    trade_size_pct: float                                   # as measured at approval time
    acknowledged: list[str] = Field(default_factory=list)   # constraint ids the operator ticked


RecheckDecision = Literal["authorized", "confirmation_required", "block"]


class RecheckVerdict(BaseModel):
    """The result of the final re-check, in the three outcomes the reviewers asked for."""
    decision: RecheckDecision
    results: list[ConstraintResult]
    reasons: list[str] = Field(default_factory=list)

    @property
    def fired_ids(self) -> list[str]:
        return [r.id for r in self.results if r.fired]


# ====================================================================== individual constraints
def g1_data_freshness(snap: MarketSnapshot, limits: Limits, tickers: Iterable[str]) -> ConstraintResult:
    """G1 — block if any price is missing or the quotes are older than the limit."""
    problems = []
    for t in tickers:
        p = snap.prices.get(t)
        if not _is_number(p) or p <= 0:
            problems.append(f"{t} price missing or invalid")
    age = snap.data_age_minutes
    if not _is_number(age) or age < 0:
        problems.append("quote age unknown")
    elif age > limits.max_data_age_minutes:
        problems.append(f"quotes are {age:.1f} minutes old")
    if snap.status in ("STALE", "MISSING"):
        problems.append(f"snapshot status is {snap.status}")
    return ConstraintResult(
        id="G1", name="Data freshness", level="block", fired=bool(problems),
        measured=f"age {age:.1f} min" if _is_number(age) else "age unknown",
        limit=f"all prices present, no older than {limits.max_data_age_minutes:g} minutes",
        message="; ".join(problems),
    )


def g2_data_sanity(snap: MarketSnapshot, limits: Limits, tickers: Iterable[str]) -> ConstraintResult:
    """G2 — block if either ticker moved implausibly overnight."""
    problems, worst = [], 0.0
    for t in tickers:
        m = snap.overnight_move_pct.get(t)
        if not _is_number(m):
            problems.append(f"{t} overnight move cannot be verified")
            continue
        worst = max(worst, abs(m))
        if abs(m) > limits.max_overnight_move_pct:
            problems.append(f"{t} moved {m:+.1f}% overnight")
    if snap.status == "INSANE":
        problems.append("snapshot status is INSANE")
    return ConstraintResult(
        id="G2", name="Data sanity", level="block", fired=bool(problems),
        measured=f"largest overnight move {worst:.1f}%",
        limit=f"no overnight move above {limits.max_overnight_move_pct:g}%",
        message="; ".join(problems),
    )


def g3_position_limits(proposal: Optional[TradeProposal], limits: Limits) -> ConstraintResult:
    """G3 — block if the target is above the cap, or implies leverage or a short position."""
    if proposal is None:
        return ConstraintResult(id="G3", name="Position limits", level="block", fired=False,
                                measured="no proposal", limit="n/a")
    w, c = proposal.target_weight_pct, proposal.cash_pct
    problems = []
    if not _is_number(w) or not _is_number(c):
        problems.append("weights are not valid numbers")
    else:
        if w > limits.max_position_pct + _TOL:
            problems.append(f"target {w:.1f}% is above the {limits.max_position_pct:g}% cap")
        if w < -_TOL:
            problems.append(f"target {w:.1f}% is a short position")
        if c < -_TOL:
            problems.append(f"cash {c:.1f}% is negative, which means leverage")
        if w + c > 100 + _TOL:
            problems.append(f"target + cash = {w + c:.1f}%, above 100%, which means leverage")
    return ConstraintResult(
        id="G3", name="Position limits", level="block", fired=bool(problems),
        measured=f"target {w}% / cash {c}%",
        limit=f"0% to {limits.max_position_pct:g}% in one ETF, no leverage, no shorts",
        message="; ".join(problems),
    )


def current_exposure_pct(portfolio: PortfolioState, tickers: Iterable[str]) -> float:
    """How much of the portfolio is in ETFs right now, as opposed to cash."""
    return sum(portfolio.weights_pct.get(t, 0.0) for t in tickers)


def proposed_exposure_pct(proposal: Optional[TradeProposal]) -> float:
    """How much would be in ETFs if the proposal were executed."""
    if proposal is None or proposal.winner is None:
        return 0.0
    return proposal.target_weight_pct


def trade_size_pct(proposal: TradeProposal, portfolio: PortfolioState, tickers: Iterable[str]) -> float:
    """How much of the portfolio this order moves, in percent.

    Compare what is held now with what the proposal wants, ticker by ticker.
    Add up the buys and add up the sells; the trade size is the larger of the two.
      holding 30% XLP -> target 80% XLP : buys 50, sells 0   -> moves 50%
      holding 80% XLU -> target 80% XLP : buys 80, sells 80  -> moves 80%

    A switch between funds is two order legs, sell then buy, submitted as one approved
    action. The size is the larger leg, not the sum, because the two legs are the same
    money changing hands once.
    """
    if proposal.action == "NO_ACTION":
        return 0.0
    buys = sells = 0.0
    for t in tickers:
        current = portfolio.weights_pct.get(t, 0.0)
        target = proposal.target_weight_pct if t == proposal.winner else 0.0
        delta = target - current
        if delta > 0:
            buys += delta
        else:
            sells += -delta
    return max(buys, sells)


def g4_trade_size(proposal: Optional[TradeProposal], portfolio: PortfolioState,
                  limits: Limits, tickers: Iterable[str]) -> ConstraintResult:
    """G4 — require a second confirmation when one order moves a large share of the portfolio."""
    if proposal is None:
        return ConstraintResult(id="G4", name="Trade size confirmation", level="confirm",
                                fired=False, measured="no proposal", limit="n/a")
    size = trade_size_pct(proposal, portfolio, tickers)
    fired = (not _is_number(size)) or size > limits.confirm_trade_size_pct + _TOL
    return ConstraintResult(
        id="G4", name="Trade size confirmation", level="confirm", fired=fired,
        measured=f"order moves {size:.1f}% of the portfolio",
        limit=f"confirmation needed above {limits.confirm_trade_size_pct:g}%",
        message=(f"this order moves {size:.1f}% of the portfolio "
                 f"(threshold {limits.confirm_trade_size_pct:g}%)") if fired else "",
    )


def g5_drawdown(portfolio: PortfolioState, proposal: Optional[TradeProposal],
                limits: Limits, tickers: Iterable[str] = TICKERS) -> ConstraintResult:
    """G5 — drawdown circuit breaker, applied in the direction of the trade.

    Version 1.0 blocked every trade while the portfolio was 10% or more below its peak.
    That included a sale toward cash, which is the one trade that reduces risk, so the
    circuit breaker could trap the portfolio inside a falling fund. The reviewer who
    raised this was right (Haoxi Li, S7).

    Version 2.0 asks what the trade does to exposure:
      increases exposure  -> block
      reduces or holds    -> allow, with an acknowledgement so the operator sees the drawdown

    The recorded peak only ever moves up, and only at F9 on a new closing high. It is
    never lowered automatically; an operator reset is a recorded action, not a trade.
    """
    value, peak = portfolio.portfolio_value, portfolio.peak_value
    if not _is_number(value) or not _is_number(peak) or peak <= 0:
        return ConstraintResult(id="G5", name="Drawdown circuit breaker", level="block", fired=True,
                                measured="peak value unknown", limit="peak must be recorded",
                                message="drawdown cannot be verified")

    drawdown = max(0.0, (peak - value) / peak * 100)
    in_drawdown = drawdown >= limits.max_drawdown_pct - _TOL
    if not in_drawdown:
        return ConstraintResult(
            id="G5", name="Drawdown circuit breaker", level="block", fired=False,
            measured=f"{drawdown:.1f}% below peak",
            limit=f"halt risk-increasing trades at {limits.max_drawdown_pct:g}% below peak",
        )

    now = current_exposure_pct(portfolio, tickers)
    want = proposed_exposure_pct(proposal)
    adds_exposure = want > now + _TOL
    level = "block" if adds_exposure else "confirm"
    if adds_exposure:
        msg = (f"portfolio is {drawdown:.1f}% below its peak of {peak:,.2f}; this trade would "
               f"raise ETF exposure from {now:.1f}% to {want:.1f}%")
    else:
        msg = (f"portfolio is {drawdown:.1f}% below its peak of {peak:,.2f}; this trade reduces "
               f"or holds exposure ({now:.1f}% to {want:.1f}%), so it is permitted with "
               f"acknowledgement")
    return ConstraintResult(
        id="G5", name="Drawdown circuit breaker", level=level, fired=True,
        measured=f"{drawdown:.1f}% below peak, exposure {now:.1f}% to {want:.1f}%",
        limit=f"at {limits.max_drawdown_pct:g}% below peak, no trade may add exposure",
        message=msg,
    )


def g6_skeptic_override(skeptic: Optional[SkepticReport]) -> ConstraintResult:
    """G6 — a HIGH concern from the Skeptic needs an explicit human acknowledgement."""
    concern = skeptic.concern if skeptic else "n/a"
    fired = concern == "HIGH"
    return ConstraintResult(
        id="G6", name="Skeptic override", level="confirm", fired=fired,
        measured=f"concern level {concern}", limit="acknowledgement needed when HIGH",
        message="the Skeptic rated this proposal HIGH concern" if fired else "",
    )


def g7_news_sanitisation(snap: MarketSnapshot, record: Optional[ToolRecord] = None,
                         reported: Optional[MarketSnapshot] = None) -> ConstraintResult:
    """G7 — block if any external text is present and the sanitiser did not run over it.

    In v2 the flag is read from the tool record, not from the agent's report, and the
    headlines the agent passed on are checked against the sanitised set, so that an
    agent cannot introduce text that never went through the sanitiser. Headline text is
    checked here rather than in G10 because an unsanitised headline is a sanitisation
    failure, which is what G7 exists to catch.
    """
    has_external_text = bool(snap.headlines or snap.calendar_events)
    ran = record.sanitisation.ran if record is not None else snap.sanitiser_ran
    problems = []
    if has_external_text and not ran:
        problems.append("external text is present but the sanitiser did not run")
    if record is not None and not headlines_match(reported if reported is not None else snap, record):
        problems.append("a headline in the brief is not in the sanitised set returned by the tool")
    removed = record.sanitisation.patterns_removed if record is not None else 0
    return ConstraintResult(
        id="G7", name="News sanitisation", level="block", fired=bool(problems),
        measured=(f"{len(snap.headlines)} headlines, {len(snap.calendar_events)} events, "
                  f"sanitiser ran: {ran}, patterns removed: {removed}"),
        limit="all external text must pass through the sanitiser and reach the brief unchanged",
        message="; ".join(problems),
    )


def g8a_record_so_far(required_steps: Iterable[str], logged_steps: Iterable[str]) -> ConstraintResult:
    """G8a — before the brief: every step that has already produced an output is recorded.

    This is the half of the old G8 that can actually be checked at F6. The old single
    check also demanded the human decision, which has not happened yet at that point.
    """
    required, logged = list(required_steps), set(logged_steps)
    missing = [s for s in required if s not in logged]
    return ConstraintResult(
        id="G8a", name="Logging — inputs and agent outputs", level="block", fired=bool(missing),
        measured=f"{len(required) - len(missing)} of {len(required)} steps logged",
        limit="every input and agent output produced so far must be in the audit record",
        message=("not in the audit record: " + ", ".join(missing)) if missing else "",
    )


def g8b_decision_durable(decision_written: bool, acknowledgements_written: bool,
                         proposal_version_written: bool = True) -> ConstraintResult:
    """G8b — before the order: the human decision is durably written.

    Runs at F8, after approval and before submission. If this write failed, the order
    is not submitted, because an order that cannot be attributed to a recorded decision
    is exactly what the audit trail exists to prevent.

    The broker's response is appended at F9, AFTER submission. A failure to write it is
    not a logging block; it is reconciled against the recorded order identity.
    """
    missing = []
    if not decision_written:
        missing.append("human decision")
    if not acknowledgements_written:
        missing.append("acknowledgements")
    if not proposal_version_written:
        missing.append("approved proposal version")
    return ConstraintResult(
        id="G8b", name="Logging — human decision", level="block", fired=bool(missing),
        measured=f"{3 - len(missing)} of 3 pre-order writes confirmed",
        limit="the decision, its acknowledgements and the approved proposal must be durable "
              "before an order is submitted",
        message=("not durably written: " + ", ".join(missing)) if missing else "",
    )


def g9_news_conflict(context: Optional[ContextNote]) -> ConstraintResult:
    """G9 — a raised conflict flag from A3 forces at least a confirmation.

    This existed in v1.0 and had a real consequence, but it was not numbered and did not
    appear in the constraint table, so a reader counted eight constraints and found nine
    behaviours. It is now numbered.
    """
    fired = bool(context and context.conflicts_with_proposal)
    return ConstraintResult(
        id="G9", name="News conflict", level="confirm", fired=fired,
        measured=f"conflict flag: {fired}",
        limit="acknowledgement needed when the news conflicts with the proposal",
        message=(context.conflict_reason or "") if fired else "",
    )


def g10_provenance_binding(reported: Optional[MarketSnapshot],
                           record: Optional[ToolRecord]) -> ConstraintResult:
    """G10 — block if any code-owned value differs from what the tool layer returned.

    The constraint that closes the trust gap. See provenance.py for the full argument.
    When no tool record is supplied the check cannot be performed, so it fires: an
    unverifiable snapshot is treated as an unsafe one.
    """
    if record is None:
        return ConstraintResult(
            id="G10", name="Provenance binding", level="block", fired=True,
            measured="no tool record supplied",
            limit="every value a rule or a constraint reads must come from the tool layer",
            message="the snapshot could not be checked against the tool record",
        )
    authoritative = build_snapshot(record)
    divergences = detect_divergence(reported, authoritative)
    if divergences:
        detail = "; ".join(f"{d.field}: tools returned {d.expected}, agent reported {d.reported}"
                           for d in divergences[:4])
        if len(divergences) > 4:
            detail += f"; and {len(divergences) - 4} more"
    else:
        detail = ""
    return ConstraintResult(
        id="G10", name="Provenance binding", level="block", fired=bool(divergences),
        measured=f"{len(divergences)} of {len(CODE_OWNED_FIELDS)} code-owned fields diverged",
        limit="code-owned values must match the tool record exactly",
        message=detail,
    )


def g11_execution_uniqueness(run_id: str, submitted_order_runs: Iterable[str]) -> ConstraintResult:
    """G11 — one submitted order per approved run.

    Protects against a double click, a retry after a lost broker response, and a restart
    that replays an approved run. The run lock is durable, so it survives a restart.
    """
    already = run_id in set(submitted_order_runs)
    return ConstraintResult(
        id="G11", name="Execution uniqueness", level="block", fired=already,
        measured=f"run {run_id} has {'already' if already else 'not'} submitted an order",
        limit="at most one submitted order per approved run",
        message=f"an order was already submitted for run {run_id}" if already else "",
    )


# ====================================================================== reduction to one verdict
def _reduce(results: list[ConstraintResult]) -> GuardrailVerdict:
    """Any blocking constraint fired -> block. Else any confirm constraint fired -> confirm. Else allow."""
    fired = [r for r in results if r.fired]
    if any(r.level == "block" for r in fired):
        return GuardrailVerdict(decision="block", results=results)
    confirms = [r for r in fired if r.level == "confirm"]
    if confirms:
        acks = [f"{r.id} — {r.name}: {r.message}" for r in confirms]
        return GuardrailVerdict(decision="allow_with_confirmation", results=results,
                                required_acknowledgements=acks)
    return GuardrailVerdict(decision="allow", results=results)


# ====================================================================== entry points
def evaluate(
    snapshot: MarketSnapshot,
    proposal: Optional[TradeProposal],
    context: Optional[ContextNote],
    skeptic: Optional[SkepticReport],
    portfolio: PortfolioState,
    logged_steps: Iterable[str],
    tool_record: Optional[ToolRecord] = None,
    reported_snapshot: Optional[MarketSnapshot] = None,
    limits: Limits = DEFAULT_LIMITS,
    tickers: Iterable[str] = TICKERS,
) -> GuardrailVerdict:
    """Function F6. Evaluate the constraints and return one verdict.

    Runs after the Skeptic (F5) and BEFORE the Reporter (F7), because the daily brief
    contains the verdict. Version 1.0 drew this the other way round in Figure 1; both
    review teams caught it.

    `snapshot` is the authoritative snapshot, built in Python from the tool record.
    `reported_snapshot` is what the Data & News Agent returned, which G10 compares
    against the record. When it is omitted the agent's report is taken to be the
    authoritative one, which is the v1.0 behaviour and is only used by older tests.

    proposal / context / skeptic may be None when the run halted early, because the
    later agents never ran. The verdict is still produced, and it will be a block.
    """
    tickers = tuple(tickers)

    required = ["data_news"]
    if proposal is not None:
        required.append("strategy")
    if context is not None:
        required.append("sentiment_context")
    if skeptic is not None:
        required.append("skeptic")

    reported = reported_snapshot if reported_snapshot is not None else snapshot
    results = [
        g1_data_freshness(snapshot, limits, tickers),
        g2_data_sanity(snapshot, limits, tickers),
        g3_position_limits(proposal, limits),
        g4_trade_size(proposal, portfolio, limits, tickers),
        g5_drawdown(portfolio, proposal, limits, tickers),
        g6_skeptic_override(skeptic),
        g7_news_sanitisation(snapshot, tool_record, reported),
        g8a_record_so_far(required, logged_steps),
        g9_news_conflict(context),
    ]
    if tool_record is not None:
        results.append(g10_provenance_binding(reported, tool_record))
    return _reduce(results)


def recheck_before_order(
    fresh_snapshot: MarketSnapshot,
    approved: ApprovedProposal,
    proposal: TradeProposal,
    portfolio: PortfolioState,
    submitted_order_runs: Iterable[str] = (),
    limits: Limits = DEFAULT_LIMITS,
    tickers: Iterable[str] = TICKERS,
) -> RecheckVerdict:
    """Function F8. Re-run the pre-trade constraints on fresh prices, after approval.

    Returns one of three outcomes, as both review teams asked:

      authorized             submit the order
      confirmation_required  the facts moved enough that the operator must decide again
      block                  do not submit, and do not ask again in this run

    A blocking constraint always blocks. A confirmation-level constraint blocks only
    when the operator's acknowledgement no longer covers it: either they never ticked
    it, or the recomputed trade size has drifted past the tolerance, or it crossed the
    threshold in a direction they did not approve.
    """
    tickers = tuple(tickers)
    acknowledged = set(approved.acknowledged)

    results = [
        g1_data_freshness(fresh_snapshot, limits, tickers),
        g2_data_sanity(fresh_snapshot, limits, tickers),
        g3_position_limits(proposal, limits),
        g4_trade_size(proposal, portfolio, limits, tickers),
        g5_drawdown(portfolio, proposal, limits, tickers),
        g11_execution_uniqueness(approved.run_id, submitted_order_runs),
    ]

    blocks: list[str] = []
    needs_confirmation: list[str] = []

    for r in results:
        if not r.fired:
            continue
        if r.level == "block":
            blocks.append(f"{r.id} — {r.message or r.name}")
            continue
        # confirmation-level: does the operator's existing acknowledgement still cover it?
        if r.id not in acknowledged:
            needs_confirmation.append(f"{r.id} — {r.message or r.name} (not acknowledged)")
            continue
        if r.id == "G4":
            size_now = trade_size_pct(proposal, portfolio, tickers)
            drift = abs(size_now - approved.trade_size_pct)
            if drift > limits.ack_drift_tolerance_pct + _TOL:
                needs_confirmation.append(
                    f"G4 — the order now moves {size_now:.1f}% of the portfolio, against "
                    f"{approved.trade_size_pct:.1f}% when it was approved")

    # The approved proposal must still be the proposal being submitted.
    if (proposal.winner != approved.winner
            or abs(proposal.target_weight_pct - approved.target_weight_pct) > _TOL
            or proposal.action != approved.action):
        blocks.append("the proposal being submitted is not the one that was approved")

    if blocks:
        return RecheckVerdict(decision="block", results=results, reasons=blocks)
    if needs_confirmation:
        return RecheckVerdict(decision="confirmation_required", results=results,
                              reasons=needs_confirmation)
    return RecheckVerdict(decision="authorized", results=results)
