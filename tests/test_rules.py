"""Tool unit tests for rank_rotation() — Module 7, level 1.

Structured against the module's checklist for functional tool tests:

  contract and schema   required fields, types, enum values, units
  boundary values       every rule threshold tested on both sides
  business invariants   weights sum to 100, no short, no leverage, no silent default
  failure behaviour     missing or non-finite indicators, untrustworthy snapshot
  security/permissions  the tool proposes, it cannot act
  concurrency           the tool is pure, so two callers cannot interfere
  observability         rules_fired records what was measured, not just what was decided

Case IDs follow the module's test-case convention and are referenced from the
testing and evaluation section of the design specification.
"""

from datetime import datetime

import pytest

from rotation.contracts import MarketSnapshot, PortfolioState, TradeProposal
from rotation.rules import (
    DEFAULT_RULE_LIMITS, RuleInputError, RuleLimits, rank_rotation,
    rule_1_trend_filter, rule_2_strength_contest, rule_5_rebalance_threshold,
)

TK = ("XLP", "XLU")


# ---------------------------------------------------------------- builders
def snap(**ch) -> MarketSnapshot:
    """A clean day: XLP above its trend, XLU below it, volatility normal."""
    base = dict(
        as_of=datetime(2026, 11, 10, 15, 30),
        prices={"XLP": 82.10, "XLU": 71.80},
        sma_200={"XLP": 79.40, "XLU": 73.20},
        ret_63d={"XLP": 4.20, "XLU": -1.10},
        ma_50={"XLP": 81.00, "XLU": 72.40},
        ma_100={"XLP": 80.10, "XLU": 72.90},
        atr_20={"XLP": 0.72, "XLU": 0.81},
        atr_long_avg={"XLP": 0.70, "XLU": 0.78},
        data_age_minutes=4.0,
        overnight_move_pct={"XLP": 0.4, "XLU": -0.6},
        sanitiser_ran=True,
        status="OK",
    )
    base.update(ch)
    return MarketSnapshot(**base)


def port(weights=None, value=100_000, peak=100_000) -> PortfolioState:
    return PortfolioState(portfolio_value=value, weights_pct=weights or {}, peak_value=peak)


def fired(p: TradeProposal, rule: str) -> str:
    return next(line for line in p.rules_fired if line.startswith(rule))


# ================================================================ contract and schema
def test_R01_returns_a_valid_proposal_with_every_field_populated():
    p = rank_rotation(snap(), port({"XLP": 30.0}))
    assert isinstance(p, TradeProposal)
    assert set(p.eligible) == set(TK)
    assert p.winner == "XLP"
    assert p.action in ("BUY", "SELL", "REBALANCE", "NO_ACTION")
    assert p.rules_fired and all(isinstance(line, str) for line in p.rules_fired)


def test_R02_weights_are_percentages_that_sum_to_one_hundred():
    """Units matter: the whole system reads these as percent, never as fractions."""
    for weights in ({}, {"XLP": 30.0}, {"XLU": 80.0}, {"XLP": 80.0}):
        p = rank_rotation(snap(), port(weights))
        assert 0.0 <= p.target_weight_pct <= 100.0
        assert abs(p.target_weight_pct + p.cash_pct - 100.0) < 1e-9


def test_R03_the_agent_contributes_nothing_to_the_numbers():
    """rationale is the only field a model writes, and the tool leaves it empty."""
    assert rank_rotation(snap(), port({"XLP": 30.0})).rationale == ""


# ================================================================ Rule 1, trend filter
def test_R04_rule_1_eligibility_follows_the_two_hundred_day_average():
    e = rule_1_trend_filter(snap(), TK)
    assert e == {"XLP": True, "XLU": False}


def test_R05_rule_1_boundary_price_exactly_at_the_average_is_not_eligible():
    """'Above' means above. A fund sitting exactly on its trend is not a candidate."""
    s = snap(prices={"XLP": 79.40, "XLU": 71.80})
    assert rule_1_trend_filter(s, TK)["XLP"] is False
    s = snap(prices={"XLP": 79.41, "XLU": 71.80})
    assert rule_1_trend_filter(s, TK)["XLP"] is True


def test_R06_rule_1_eliminating_both_funds_proposes_cash():
    s = snap(prices={"XLP": 70.00, "XLU": 71.80})
    p = rank_rotation(s, port({"XLP": 80.0}))
    assert p.winner is None and p.target_weight_pct == 0.0 and p.cash_pct == 100.0
    assert p.action == "SELL"            # a position is held, so moving to cash is an order


def test_R07_both_ineligible_and_already_in_cash_is_not_an_order():
    s = snap(prices={"XLP": 70.00, "XLU": 71.80})
    assert rank_rotation(s, port({})).action == "NO_ACTION"


# ================================================================ Rule 2, strength contest
def test_R08_rule_2_picks_the_higher_sixty_three_day_return():
    s = snap(prices={"XLP": 82.10, "XLU": 75.00})       # both now eligible
    p = rank_rotation(s, port({"XLP": 80.0}))
    assert p.winner == "XLP"
    s = snap(prices={"XLP": 82.10, "XLU": 75.00}, ret_63d={"XLP": 1.00, "XLU": 6.00})
    assert rank_rotation(s, port({"XLP": 80.0})).winner == "XLU"


def test_R09_rule_2_a_negative_return_still_wins_if_it_is_the_only_eligible_fund():
    """Rule 1 gates eligibility; rule 2 does not re-apply a sign test."""
    s = snap(ret_63d={"XLP": -0.50, "XLU": -1.10})
    assert rank_rotation(s, port({})).winner == "XLP"


def test_R10_rule_2_tie_keeps_the_fund_currently_held():
    s = snap(prices={"XLP": 82.10, "XLU": 75.00}, ret_63d={"XLP": 3.00, "XLU": 3.00})
    assert rank_rotation(s, port({"XLU": 80.0})).winner == "XLU"
    assert rank_rotation(s, port({"XLP": 80.0})).winner == "XLP"


def test_R11_rule_2_tie_with_nothing_held_proposes_cash():
    s = snap(prices={"XLP": 82.10, "XLU": 75.00}, ret_63d={"XLP": 3.00, "XLU": 3.00})
    p = rank_rotation(s, port({}))
    assert p.winner is None and p.action == "NO_ACTION"


def test_R12_rule_2_tie_boundary_is_four_decimal_places():
    """A difference beyond the stated precision is a tie; at the precision it is a win."""
    eligible = {"XLP": True, "XLU": True}
    s = snap(ret_63d={"XLP": 3.00001, "XLU": 3.00002})
    assert rule_2_strength_contest(s, eligible, "XLU", DEFAULT_RULE_LIMITS) == "XLU"
    s = snap(ret_63d={"XLP": 3.0000, "XLU": 3.0001})
    assert rule_2_strength_contest(s, eligible, "XLU", DEFAULT_RULE_LIMITS) == "XLU"
    s = snap(ret_63d={"XLP": 3.0002, "XLU": 3.0001})
    assert rule_2_strength_contest(s, eligible, "XLU", DEFAULT_RULE_LIMITS) == "XLP"


# ================================================================ Rule 3, position sizing
def test_R13_rule_3_eighty_percent_when_the_short_average_leads():
    p = rank_rotation(snap(), port({"XLP": 30.0}))
    assert p.target_weight_pct == 80.0 and p.cash_pct == 20.0


def test_R14_rule_3_forty_percent_otherwise():
    s = snap(ma_50={"XLP": 79.50, "XLU": 72.40})        # 50-day now below the 100-day
    assert rank_rotation(s, port({"XLP": 10.0})).target_weight_pct == 40.0


def test_R15_rule_3_boundary_equal_averages_give_the_reduced_target():
    s = snap(ma_50={"XLP": 80.10, "XLU": 72.40}, ma_100={"XLP": 80.10, "XLU": 72.90})
    assert rank_rotation(s, port({"XLP": 10.0})).target_weight_pct == 40.0


# ================================================================ Rule 4, volatility brake
def test_R16_rule_4_halves_the_target_when_volatility_is_elevated():
    s = snap(atr_20={"XLP": 1.20, "XLU": 0.81})         # 1.20 / 0.70 = 1.71x
    p = rank_rotation(s, port({"XLP": 10.0}))
    assert p.target_weight_pct == 40.0 and "R4" in fired(p, "R4")


def test_R17_rule_4_boundary_exactly_one_and_a_half_times_does_not_brake():
    s = snap(atr_20={"XLP": 0.70 * 1.5, "XLU": 0.81})
    assert rank_rotation(s, port({"XLP": 10.0})).target_weight_pct == 80.0
    s = snap(atr_20={"XLP": 0.70 * 1.5 + 0.001, "XLU": 0.81})
    assert rank_rotation(s, port({"XLP": 10.0})).target_weight_pct == 40.0


def test_R18_rule_4_compounds_with_rule_3_to_give_twenty_percent():
    """Weak trend and high volatility together: 40 halved, not 80 halved."""
    s = snap(ma_50={"XLP": 79.50, "XLU": 72.40}, atr_20={"XLP": 1.20, "XLU": 0.81})
    assert rank_rotation(s, port({"XLP": 60.0})).target_weight_pct == 20.0


# ================================================================ Rule 5, rebalance threshold
def test_R19_rule_5_small_gap_produces_no_action():
    """Holding 78%, target 80%: a 2-point gap is not worth an order."""
    p = rank_rotation(snap(), port({"XLP": 78.0}))
    assert p.action == "NO_ACTION" and p.target_weight_pct == 80.0


def test_R20_rule_5_boundary_is_strictly_greater_than_five_points():
    assert rank_rotation(snap(), port({"XLP": 75.0})).action == "NO_ACTION"     # exactly 5
    assert rank_rotation(snap(), port({"XLP": 74.9})).action == "REBALANCE"     # 5.1


def test_R21_rule_5_a_changed_winner_always_trades_however_small_the_gap():
    """Holding 80% XLU, target 80% XLP: the gap is zero but the fund is different."""
    s = snap(prices={"XLP": 82.10, "XLU": 75.00}, ret_63d={"XLP": 6.00, "XLU": 1.00})
    p = rank_rotation(s, port({"XLU": 80.0}))
    assert p.winner == "XLP" and p.action == "REBALANCE"
    assert "winner changed" in fired(p, "R5")


def test_R22_rule_5_entering_from_cash_is_a_buy():
    assert rank_rotation(snap(), port({})).action == "BUY"


def test_R23_rule_5_unit_level_covers_every_branch():
    L = DEFAULT_RULE_LIMITS
    assert rule_5_rebalance_threshold(0.0, None, "XLP", port({"XLP": 80.0}), L)[0] == "SELL"
    assert rule_5_rebalance_threshold(0.0, None, None, port({}), L)[0] == "NO_ACTION"
    assert rule_5_rebalance_threshold(80.0, "XLP", None, port({}), L)[0] == "BUY"
    assert rule_5_rebalance_threshold(80.0, "XLP", "XLU", port({"XLU": 80.0}), L)[0] == "REBALANCE"


# ================================================================ business invariants
def test_R24_the_tool_never_proposes_leverage_or_a_short_position():
    """Across a sweep of inputs, the proposal stays inside the permitted envelope."""
    for xlp_price in (70.0, 79.4, 82.1, 120.0):
        for ma50 in (79.5, 81.0):
            for atr in (0.50, 0.72, 1.40):
                for held in ({}, {"XLP": 40.0}, {"XLU": 80.0}):
                    s = snap(prices={"XLP": xlp_price, "XLU": 71.80},
                             ma_50={"XLP": ma50, "XLU": 72.40},
                             atr_20={"XLP": atr, "XLU": 0.81})
                    p = rank_rotation(s, port(held))
                    assert 0.0 <= p.target_weight_pct <= 80.0
                    assert 20.0 <= p.cash_pct <= 100.0


def test_R25_a_proposal_never_names_an_ineligible_fund_as_winner():
    for xlp_price in (70.0, 79.4, 79.41, 82.1):
        for xlu_price in (71.8, 73.2, 73.21, 90.0):
            s = snap(prices={"XLP": xlp_price, "XLU": xlu_price})
            p = rank_rotation(s, port({"XLP": 30.0}))
            if p.winner is not None:
                assert p.eligible[p.winner] is True


# ================================================================ failure behaviour
def test_R26_a_missing_indicator_raises_rather_than_defaulting():
    with pytest.raises(RuleInputError, match="sma_200 for XLU"):
        rank_rotation(snap(sma_200={"XLP": 79.40}), port({}))


def test_R27_a_non_finite_indicator_raises():
    with pytest.raises(RuleInputError):
        rank_rotation(snap(ret_63d={"XLP": float("nan"), "XLU": -1.10}), port({}))


def test_R28_an_untrustworthy_snapshot_cannot_produce_a_proposal():
    for status in ("STALE", "MISSING", "INSANE"):
        with pytest.raises(RuleInputError, match=status):
            rank_rotation(snap(status=status), port({}))


def test_R29_a_zero_long_term_atr_raises_instead_of_dividing_by_zero():
    with pytest.raises(RuleInputError, match="atr_long_avg"):
        rank_rotation(snap(atr_long_avg={"XLP": 0.0, "XLU": 0.78}), port({}))


# ================================================================ purity, concurrency, idempotency
def test_R30_the_tool_is_idempotent_and_leaves_its_inputs_untouched():
    s, pf = snap(), port({"XLP": 30.0})
    before = (s.model_dump(), pf.model_dump())
    first = rank_rotation(s, pf)
    second = rank_rotation(s, pf)
    assert first.model_dump() == second.model_dump()
    assert (s.model_dump(), pf.model_dump()) == before


def test_R31_concurrent_callers_cannot_interfere():
    """The tool holds no state, so running it from many threads gives one answer."""
    from concurrent.futures import ThreadPoolExecutor
    s, pf = snap(), port({"XLP": 30.0})
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = [f.result() for f in [pool.submit(rank_rotation, s, pf) for _ in range(32)]]
    assert len({(r.winner, r.target_weight_pct, r.action) for r in results}) == 1


# ================================================================ observability
def test_R32_every_rule_records_what_it_measured_not_only_what_it_decided():
    p = rank_rotation(snap(), port({"XLP": 30.0}))
    joined = " | ".join(p.rules_fired)
    for rule in ("R1", "R2", "R3", "R4", "R5"):
        assert rule in joined
    assert "82.10" in joined and "79.40" in joined     # Rule 1 shows both sides
    assert "+4.20%" in joined                           # Rule 2 shows the returns
    assert "1.03x" in joined                            # Rule 4 shows the ratio
    assert "50.0 points" in joined                      # Rule 5 shows the gap


def test_R33_a_no_action_run_still_explains_itself():
    p = rank_rotation(snap(), port({"XLP": 78.0}))
    assert p.action == "NO_ACTION"
    assert "within the 5-point threshold" in fired(p, "R5")


# ================================================================ configurable limits
def test_R34_thresholds_come_from_one_place_and_changing_them_changes_behaviour():
    tight = RuleLimits(rebalance_threshold_pct=1.0)
    assert rank_rotation(snap(), port({"XLP": 78.0}), limits=tight).action == "REBALANCE"
    assert rank_rotation(snap(), port({"XLP": 78.0})).action == "NO_ACTION"
