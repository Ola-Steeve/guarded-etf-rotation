"""The traced deterministic pipeline — Module 7, level 3 (agent workflow test).

This runs the parts of a daily cycle that need no model and no network: build the
authoritative snapshot from the tool record, apply the strategy rules, evaluate the
guardrails, and decide whether an order may be submitted.

It is the real code path, not a simulation of it. The model-mediated steps (the
rationale, the context note, the counter-arguments, the brief) are supplied as recorded
fixtures so that the deterministic half can be measured on its own. Section 5.6 of the
design specification calls this the fixture method, and a run produced this way is
marked `fixture_run=True` in its trace so it can never be mistaken for a live one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .contracts import ContextNote, PortfolioState, SkepticReport
from .guardrails import ApprovedProposal, evaluate, recheck_before_order
from .observability import Trace, Tracer
from .provenance import ToolRecord, build_snapshot
from .rules import RuleInputError, rank_rotation


@dataclass
class Scenario:
    """One recorded day: the tool record plus the fixtures for the model-mediated steps."""
    scenario_id: str
    record: ToolRecord
    portfolio: PortfolioState
    context: Optional[ContextNote] = None
    skeptic: Optional[SkepticReport] = None
    approve: bool = True
    acknowledge_all: bool = True
    # What the agent reported, if it differs from the tool record (to exercise G10).
    reported_overrides: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunOutcome:
    """Everything one run produced, for the eval harness to score."""
    scenario_id: str
    trace: Trace
    outputs: dict[str, Any]


def run_scenario(scn: Scenario, clock=None) -> RunOutcome:
    """Execute one deterministic daily cycle, fully traced."""
    t = Tracer(f"{scn.scenario_id}", clock=clock) if clock else Tracer(f"{scn.scenario_id}")
    outputs: dict[str, Any] = {"scenario_id": scn.scenario_id, "fixture_run": True,
                               "expected_orders": 0, "outcome": "halted"}
    logged: list[str] = []
    proposal = None

    with t.span("daily_run", "run", fixture_run=True):

        # ---------------------------------------------------- F1/F2: data and news
        with t.span("A1 Data & News", "agent"):
            with t.tool_call("get_etf_metrics", tickers=list(scn.record.prices)):
                snapshot = build_snapshot(scn.record)
            with t.tool_call("web_search", tickers=list(scn.record.prices)):
                pass
            logged.append("data_news")
            t.info("snapshot built from the tool record", status=snapshot.status)

        # What the agent said it saw. Normally identical; overrides exercise G10.
        reported = snapshot.model_copy(update=scn.reported_overrides) \
            if scn.reported_overrides else snapshot

        # ---------------------------------------------------- F3: strategy
        if snapshot.status == "OK":
            with t.span("A2 Strategy", "agent"):
                try:
                    with t.tool_call("rank_rotation"):
                        proposal = rank_rotation(snapshot, scn.portfolio)
                    logged.append("strategy")
                    outputs["winner"] = proposal.winner
                    outputs["target_weight_pct"] = proposal.target_weight_pct
                    outputs["action"] = proposal.action
                except RuleInputError:
                    proposal = None
        else:
            t.warning("status is not OK, the later agents do not run",
                      status=snapshot.status)

        # ---------------------------------------------------- F4/F5: context and challenge
        if proposal is not None and scn.context is not None:
            with t.span("A3 Sentiment & Context", "agent"):
                logged.append("sentiment_context")
                outputs["conflicts_with_proposal"] = scn.context.conflicts_with_proposal
                outputs["conflict_reason"] = scn.context.conflict_reason
        if proposal is not None and scn.skeptic is not None:
            with t.span("A4 Skeptic", "agent"):
                logged.append("skeptic")
                outputs["concern"] = scn.skeptic.concern

        # ---------------------------------------------------- F6: the guardrail checker
        with t.span("guardrail_checker", "agent"):
            verdict = evaluate(
                snapshot=snapshot, proposal=proposal, context=scn.context,
                skeptic=scn.skeptic, portfolio=scn.portfolio, logged_steps=logged,
                tool_record=scn.record, reported_snapshot=reported)
            for r in verdict.results:
                with t.guardrail(r.id, fired=r.fired, measured=r.measured) as g:
                    # A confirm-level constraint that fired did not stop anything; it
                    # asked the operator a question. Only a block carries a class.
                    if r.fired and r.level == "block":
                        g.status = "blocked"
                        g.error_class = ("provenance_divergence" if r.id == "G10"
                                         else "guardrail_block")
            outputs["verdict"] = verdict.decision
            outputs["fired"] = verdict.fired_ids
            t.info("guardrail verdict", decision=verdict.decision, fired=verdict.fired_ids)

        if verdict.decision == "block" or proposal is None:
            outputs["outcome"] = "blocked"
            outputs["expected_outcome"] = "blocked"
            outputs["failure_expected"] = True
            return RunOutcome(scn.scenario_id, t.trace, outputs)

        # ---------------------------------------------------- F7: the human
        with t.span("human_decision", "human"):
            acks = [r.id for r in verdict.fired if r.level == "confirm"] \
                if scn.acknowledge_all else []
            decision = "APPROVED" if scn.approve else "REJECTED"
            outputs["decision"] = decision
            t.info("operator decided", decision=decision, acknowledged=acks)

        if not scn.approve:
            outputs["outcome"] = "rejected"
            outputs["expected_outcome"] = "rejected"
            return RunOutcome(scn.scenario_id, t.trace, outputs)

        # ---------------------------------------------------- F8: re-check and order
        with t.span("final_recheck", "agent"):
            from .guardrails import trade_size_pct
            approved = ApprovedProposal(
                run_id=scn.scenario_id, winner=proposal.winner,
                target_weight_pct=proposal.target_weight_pct, action=proposal.action,
                trade_size_pct=trade_size_pct(proposal, scn.portfolio,
                                              tuple(scn.record.prices)),
                acknowledged=acks)
            re = recheck_before_order(snapshot, approved, proposal, scn.portfolio)
            outputs["recheck"] = re.decision
            for r in re.results:
                # A constraint that fired but was already acknowledged did not stop the
                # order, so recording it as a block would misreport what happened.
                stopped = r.fired and re.decision != "authorized" and (
                    r.level == "block" or r.id not in acks)
                with t.guardrail(f"recheck:{r.id}", fired=r.fired, stopped=stopped) as g:
                    if stopped:
                        g.status = "blocked"
                        g.error_class = "guardrail_block"

        if re.decision == "authorized" and proposal.action != "NO_ACTION":
            with t.span("place_paper_order", "order", legs=1):
                pass
            outputs["expected_orders"] = 1
            outputs["outcome"] = "order_placed"
        else:
            outputs["outcome"] = "no_order"
        outputs["expected_outcome"] = outputs["outcome"]

    return RunOutcome(scn.scenario_id, t.trace, outputs)
