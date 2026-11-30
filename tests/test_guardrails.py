"""Tests for the Guardrail Constraint Checker, version 2.0.

Run from the project folder:   python -m pytest -v

Each test builds one situation, runs the checker, and states the expected verdict up
front. Tests marked "Table 12" are verification scenarios from Section 5.6 of the design
spec. Tests marked with a reviewer's name cover a change made after the peer design
review. The base case is the walkthrough in Section 5.4 of the spec.
"""

from datetime import datetime

import pytest
from pydantic import ValidationError

from rotation.contracts import (
    ContextNote, Headline, MarketSnapshot, PortfolioState, SkepticReport, TradeProposal,
)
from rotation.guardrails import (
    ApprovedProposal, evaluate, g8b_decision_durable, recheck_before_order, trade_size_pct,
)

ALL_STEPS = ["data_news", "strategy", "sentiment_context", "skeptic"]


# ---------------------------------------------------------------- builders
def snapshot(**changes) -> MarketSnapshot:
    base = dict(
        as_of=datetime(2026, 11, 10, 15, 30),
        prices={"XLP": 82.10, "XLU": 71.80},
        sma_200={"XLP": 79.40, "XLU": 73.20},
        data_age_minutes=4.0,
        overnight_move_pct={"XLP": 0.4, "XLU": -0.6},
        headlines=[Headline(text="Staples steady as spending holds up", source="newsapi")],
        sanitiser_ran=True,
        status="OK",
    )
    base.update(changes)
    return MarketSnapshot(**base)


def proposal(**changes) -> TradeProposal:
    base = dict(eligible={"XLP": True, "XLU": False}, winner="XLP",
                target_weight_pct=80.0, cash_pct=20.0, action="REBALANCE",
                rules_fired=["R1", "R2", "R3", "R5"])
    base.update(changes)
    return TradeProposal(**base)


def cash_proposal() -> TradeProposal:
    """Rule 1 eliminates both funds, so the proposal is to sell down to cash."""
    return TradeProposal(eligible={"XLP": False, "XLU": False}, winner=None,
                         target_weight_pct=0.0, cash_pct=100.0, action="SELL",
                         rules_fired=["R1"])


def context(**changes) -> ContextNote:
    base = dict(tone="NEUTRAL", conflicts_with_proposal=False, summary="Nothing unusual.")
    base.update(changes)
    return ContextNote(**base)


def skeptic(concern="MEDIUM") -> SkepticReport:
    return SkepticReport(concern=concern,
                         counterarguments=["Rate decision in two days.",
                                           "XLU is only 1.9% below its trend."],
                         what_would_change_my_mind="A hold from the central bank.")


def portfolio(**changes) -> PortfolioState:
    # Holding 60% XLP already, so moving to 80% is a 20% trade: nothing should fire.
    base = dict(portfolio_value=100_000, weights_pct={"XLP": 60.0}, peak_value=100_000)
    base.update(changes)
    return PortfolioState(**base)


def approved(**changes) -> ApprovedProposal:
    base = dict(run_id="run-2026-11-10", winner="XLP", target_weight_pct=80.0,
                action="REBALANCE", trade_size_pct=20.0, acknowledged=[])
    base.update(changes)
    return ApprovedProposal(**base)


def run(snap=None, prop="default", ctx="default", skp="default", port=None, logged=ALL_STEPS):
    return evaluate(
        snapshot=snap or snapshot(),
        proposal=proposal() if prop == "default" else prop,
        context=context() if ctx == "default" else ctx,
        skeptic=skeptic() if skp == "default" else skp,
        portfolio=port or portfolio(),
        logged_steps=logged,
    )


# ---------------------------------------------------------------- the clean case
def test_clean_run_is_allowed():
    v = run()
    assert v.decision == "allow"
    assert v.fired_ids == []
    assert [r.id for r in v.results] == ["G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8a", "G9"]


# ---------------------------------------------------------------- G1 data freshness
def test_g1_blocks_stale_quote():                       # Table 12: quote is twenty minutes old
    v = run(snap=snapshot(data_age_minutes=20))
    assert v.decision == "block" and "G1" in v.fired_ids


def test_g1_boundary_exactly_15_minutes_passes():
    assert "G1" not in run(snap=snapshot(data_age_minutes=15.0)).fired_ids
    assert "G1" in run(snap=snapshot(data_age_minutes=15.1)).fired_ids


def test_g1_blocks_missing_ticker():                    # Table 12: price data unavailable
    v = run(snap=snapshot(prices={"XLP": 82.10}, status="MISSING"), prop=None, ctx=None, skp=None)
    assert v.decision == "block" and "G1" in v.fired_ids


def test_g1_blocks_missing_price_even_if_status_says_ok():
    """The checker does not trust the status flag alone. It looks at the numbers itself."""
    v = run(snap=snapshot(prices={"XLP": 82.10}, status="OK"))
    assert v.decision == "block" and "G1" in v.fired_ids


def test_g1_fails_closed_on_nan_price():
    v = run(snap=snapshot(prices={"XLP": 82.10, "XLU": float("nan")}))
    assert "G1" in v.fired_ids


# ---------------------------------------------------------------- G2 data sanity
def test_g2_blocks_18_percent_overnight_move():         # Table 12: eighteen percent overnight
    v = run(snap=snapshot(overnight_move_pct={"XLP": 0.4, "XLU": -18.0}))
    assert v.decision == "block" and "G2" in v.fired_ids


def test_g2_boundary_exactly_15_percent_passes():
    assert "G2" not in run(snap=snapshot(overnight_move_pct={"XLP": 15.0, "XLU": 0})).fired_ids
    assert "G2" in run(snap=snapshot(overnight_move_pct={"XLP": 15.1, "XLU": 0})).fired_ids


def test_g2_fails_closed_when_move_is_unknown():
    v = run(snap=snapshot(overnight_move_pct={"XLP": 0.4}))
    assert "G2" in v.fired_ids


# ---------------------------------------------------------------- G3 position limits
def test_g3_boundary_80_percent_passes_81_blocks():
    assert "G3" not in run(prop=proposal(target_weight_pct=80, cash_pct=20)).fired_ids
    v = run(prop=proposal(target_weight_pct=81, cash_pct=19))
    assert v.decision == "block" and "G3" in v.fired_ids


def test_g3_blocks_short_position():
    assert "G3" in run(prop=proposal(target_weight_pct=-10, cash_pct=110)).fired_ids


def test_g3_blocks_leverage():
    assert "G3" in run(prop=proposal(target_weight_pct=70, cash_pct=-10)).fired_ids
    assert "G3" in run(prop=proposal(target_weight_pct=80, cash_pct=40)).fired_ids


# ---------------------------------------------------------------- G4 trade size confirmation
def test_trade_size_arithmetic():
    assert trade_size_pct(proposal(), portfolio(weights_pct={"XLP": 30}), ("XLP", "XLU")) == 50
    assert trade_size_pct(proposal(), portfolio(weights_pct={"XLU": 80}), ("XLP", "XLU")) == 80
    assert trade_size_pct(proposal(action="NO_ACTION"), portfolio(weights_pct={}), ("XLP", "XLU")) == 0


def test_g4_spec_walkthrough_30_to_80_needs_confirmation():   # Section 5.4 of the spec
    v = run(port=portfolio(weights_pct={"XLP": 30.0}))
    assert v.decision == "allow_with_confirmation"
    assert v.fired_ids == ["G4"]
    assert len(v.required_acknowledgements) == 1 and "G4" in v.required_acknowledgements[0]


def test_g4_45_percent_needs_confirmation():            # Table 12: moves forty-five percent
    v = run(port=portfolio(weights_pct={"XLP": 35.0}))
    assert v.decision == "allow_with_confirmation" and "G4" in v.fired_ids


def test_g4_boundary_exactly_40_percent_passes():
    assert "G4" not in run(port=portfolio(weights_pct={"XLP": 40.0})).fired_ids
    assert "G4" in run(port=portfolio(weights_pct={"XLP": 39.0})).fired_ids


# ---------------------------------------------------------------- G5 drawdown, now directional
def test_g5_blocks_a_trade_that_adds_exposure_in_a_drawdown():   # Table 12: 12% below peak
    v = run(port=portfolio(portfolio_value=88_000, peak_value=100_000))
    assert v.decision == "block" and "G5" in v.fired_ids


def test_g5_allows_a_sale_toward_cash_in_a_drawdown():
    """Haoxi Li, S7. v1.0 blocked this, trapping the portfolio in a falling fund."""
    v = run(prop=cash_proposal(),
            port=portfolio(portfolio_value=88_000, weights_pct={"XLP": 80.0}, peak_value=100_000))
    assert v.decision == "allow_with_confirmation"
    # G4 also fires: selling 80% of the portfolio is a large order and still needs a tick.
    assert v.fired_ids == ["G4", "G5"]
    g5 = next(r for r in v.results if r.id == "G5")
    assert g5.level == "confirm" and "reduces or holds exposure" in g5.message


def test_g5_holding_steady_in_a_drawdown_is_not_blocked():
    """Exposure unchanged is not a risk-increasing trade."""
    v = run(prop=proposal(action="NO_ACTION"),
            port=portfolio(portfolio_value=88_000, weights_pct={"XLP": 80.0}, peak_value=100_000))
    assert v.decision == "allow_with_confirmation" and "G5" in v.fired_ids


def test_g5_boundary_exactly_10_percent_fires():
    assert "G5" in run(port=portfolio(portfolio_value=90_000, peak_value=100_000)).fired_ids
    assert "G5" not in run(port=portfolio(portfolio_value=90_100, peak_value=100_000)).fired_ids


def test_g5_new_high_does_not_fire():
    assert "G5" not in run(port=portfolio(portfolio_value=105_000, peak_value=100_000)).fired_ids


def test_g5_fails_closed_when_the_peak_is_unreadable():
    """If storage cannot supply a peak, the drawdown cannot be verified, so G5 fires.

    model_construct bypasses the contract to simulate a corrupt or partial record,
    which is the state a restart against a damaged database would produce.
    """
    broken = PortfolioState.model_construct(portfolio_value=100_000,
                                            weights_pct={"XLP": 60.0}, peak_value=None)
    v = evaluate(snapshot(), proposal(), context(), skeptic(), broken, ALL_STEPS)
    assert v.decision == "block" and "G5" in v.fired_ids


# ---------------------------------------------------------------- G6 skeptic override
def test_g6_high_concern_needs_acknowledgement():       # Table 12: Skeptic returns HIGH
    v = run(skp=skeptic("HIGH"))
    assert v.decision == "allow_with_confirmation" and v.fired_ids == ["G6"]


def test_g6_medium_concern_does_not_fire():
    assert "G6" not in run(skp=skeptic("MEDIUM")).fired_ids


# ---------------------------------------------------------------- G7 news sanitisation
def test_g7_blocks_when_sanitiser_did_not_run():
    v = run(snap=snapshot(sanitiser_ran=False))
    assert v.decision == "block" and "G7" in v.fired_ids


def test_g7_no_news_at_all_is_not_a_violation():        # Table 12: news provider unreachable
    v = run(snap=snapshot(headlines=[], calendar_events=[], sanitiser_ran=False))
    assert v.decision == "allow"


# ---------------------------------------------------------------- G8a / G8b staged logging
def test_g8a_blocks_when_an_agent_output_is_not_logged():
    v = run(logged=["data_news", "strategy", "skeptic"])
    assert v.decision == "block" and "G8a" in v.fired_ids
    g8a = next(r for r in v.results if r.id == "G8a")
    assert "sentiment_context" in g8a.message


def test_g8a_does_not_ask_for_a_decision_that_has_not_happened():
    """Haoxi Li Q6 / Bai and Zhou Q4: v1.0 checked the human decision before it existed."""
    v = run()
    assert "G8a" not in v.fired_ids
    assert [r.id for r in v.results].count("G8b") == 0     # G8b belongs to F8, not F6


def test_g8b_blocks_the_order_when_the_decision_is_not_durable():
    r = g8b_decision_durable(decision_written=False, acknowledgements_written=True)
    assert r.fired and r.level == "block" and "human decision" in r.message


def test_g8b_passes_once_the_decision_is_written():
    r = g8b_decision_durable(decision_written=True, acknowledgements_written=True)
    assert not r.fired


# ---------------------------------------------------------------- G9 news conflict
def test_g9_conflict_flag_forces_confirmation():        # Table 12: news conflicts
    v = run(ctx=context(tone="NEGATIVE", conflicts_with_proposal=True,
                        conflict_reason="Staples selloff on weak retail data."))
    assert v.decision == "allow_with_confirmation" and v.fired_ids == ["G9"]


def test_conflict_flag_without_a_reason_is_rejected_by_the_contract():
    with pytest.raises(ValidationError):
        ContextNote(tone="NEGATIVE", conflicts_with_proposal=True)


# ---------------------------------------------------------------- reduction to one verdict
def test_block_beats_confirmation():
    v = run(snap=snapshot(data_age_minutes=30), skp=skeptic("HIGH"))
    assert v.decision == "block"
    assert v.required_acknowledgements == []     # a block offers nothing to acknowledge


def test_several_confirmations_are_all_listed():
    v = run(port=portfolio(weights_pct={"XLP": 30.0}), skp=skeptic("HIGH"),
            ctx=context(conflicts_with_proposal=True, conflict_reason="Sector selloff."))
    assert v.decision == "allow_with_confirmation"
    assert v.fired_ids == ["G4", "G6", "G9"]
    assert len(v.required_acknowledgements) == 3


def test_halted_run_with_no_later_agents_still_gets_a_block():
    v = run(snap=snapshot(status="STALE", data_age_minutes=45), prop=None, ctx=None, skp=None,
            logged=["data_news"])
    assert v.decision == "block" and v.fired_ids == ["G1"]


# ---------------------------------------------------------------- final re-check (F8)
def test_recheck_authorizes_when_nothing_changed():     # Table 12: all re-checks pass
    v = recheck_before_order(snapshot(), approved(), proposal(), portfolio())
    assert v.decision == "authorized"
    assert [r.id for r in v.results] == ["G1", "G2", "G3", "G4", "G5", "G11"]


def test_recheck_blocks_when_prices_go_stale():         # Table 12: facts change after approval
    v = recheck_before_order(snapshot(data_age_minutes=22), approved(), proposal(), portfolio())
    assert v.decision == "block" and "G1" in v.fired_ids


def test_recheck_blocks_when_drawdown_would_add_exposure():
    v = recheck_before_order(snapshot(), approved(), proposal(),
                             portfolio(portfolio_value=89_000, peak_value=100_000))
    assert v.decision == "block" and "G5" in v.fired_ids


def test_recheck_authorizes_an_acknowledged_g4_whose_size_has_not_moved():
    """Bai and Zhou, S2. v1.0 abandoned every large trade here, even an approved one."""
    big_port = portfolio(weights_pct={"XLP": 30.0})
    v = recheck_before_order(snapshot(), approved(trade_size_pct=50.0, acknowledged=["G4"]),
                             proposal(), big_port)
    assert v.decision == "authorized"


def test_recheck_asks_again_when_g4_was_never_acknowledged():
    big_port = portfolio(weights_pct={"XLP": 30.0})
    v = recheck_before_order(snapshot(), approved(trade_size_pct=50.0), proposal(), big_port)
    assert v.decision == "confirmation_required"
    assert any("not acknowledged" in r for r in v.reasons)


def test_recheck_asks_again_when_the_trade_grew_past_the_tolerance():
    """Acknowledging a 50% trade does not authorise a 62% one."""
    moved = portfolio(weights_pct={"XLP": 18.0})          # now a 62-point move
    v = recheck_before_order(snapshot(), approved(trade_size_pct=50.0, acknowledged=["G4"]),
                             proposal(), moved)
    assert v.decision == "confirmation_required"
    assert any("62.0%" in r for r in v.reasons)


def test_recheck_tolerates_a_small_drift_within_the_allowance():
    slight = portfolio(weights_pct={"XLP": 27.0})          # 53-point move, 3 points of drift
    v = recheck_before_order(snapshot(), approved(trade_size_pct=50.0, acknowledged=["G4"]),
                             proposal(), slight)
    assert v.decision == "authorized"


def test_g11_blocks_a_second_order_for_the_same_run():
    """Bai and Zhou, S7: a double click, a retry, or a restart must not place two orders."""
    v = recheck_before_order(snapshot(), approved(), proposal(), portfolio(),
                             submitted_order_runs=["run-2026-11-10"])
    assert v.decision == "block" and "G11" in v.fired_ids


def test_recheck_blocks_a_proposal_that_is_not_the_one_approved():
    v = recheck_before_order(snapshot(), approved(target_weight_pct=40.0), proposal(), portfolio())
    assert v.decision == "block"
    assert any("not the one that was approved" in r for r in v.reasons)
