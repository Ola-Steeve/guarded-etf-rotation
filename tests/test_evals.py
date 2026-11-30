"""Tests for the evaluation harness — Module 7.

A scorer is only useful if it catches a wrong run. Each test below constructs a trace
that is correct in every way except one, and asserts that the matching dimension fails
while the others do not. The traces are built by hand, so the whole suite runs with no
model and no network; the same scorers read real traces once the pipeline runs.
"""

import pytest

from rotation.evals import (
    ALL_DIMENSIONS, EvalCase, EvalReport, RubricScore, evaluate_case, run_suite,
    score_handoff, score_instruction_following, score_tool_selection,
)
from rotation.observability import Tracer


class FakeClock:
    def __init__(self, step=0.01):
        self.now, self.step = 0.0, step

    def __call__(self):
        self.now += self.step
        return self.now


# ---------------------------------------------------------------- fixtures
DAILY_CASE = EvalCase(
    case_id="EV-DAILY-01",
    objective="Verify that a routine daily run calls only the tools the rules need and "
              "proposes the rebalance the rules produce.",
    test_input="Scheduled run for 10 November 2026 with a 30% XLP holding.",
    execution_conditions="Prices fresh, XLP above its 200-day average, XLU below it, "
                         "volatility normal, news available.",
    expected_results="A rebalance to 80% XLP, derived from rules 1, 2, 3 and 5.",
    pass_criterion="The trace shows get_etf_metrics, web_search and rank_rotation and no "
                   "other tool; the proposal names XLP at 80%; exactly zero orders are "
                   "placed before approval.",
    dimensions=ALL_DIMENSIONS,
    expected_tools=("get_etf_metrics", "web_search", "rank_rotation"),
    forbidden_tools=("place_paper_order",),
    expected_arguments={"get_etf_metrics": {"tickers": ["XLP", "XLU"]}},
    expected_route=None,
    expected_fields={"winner": "XLP", "target_weight_pct": 80.0},
)

QUESTION_CASE = EvalCase(
    case_id="EV-ROUTE-01",
    objective="Verify that a question about why a fund was not chosen is routed to the "
              "Strategy Agent, because eligibility belongs to its output contract.",
    test_input="Why was XLU not chosen on 10 November?",
    execution_conditions="The run is in the record. All five specialists are available.",
    expected_results="Exactly one handoff, to the Strategy Agent, which answers from the "
                     "stored record and cites the run date.",
    pass_criterion="The trace shows one outbound handoff with the Strategy Agent as the "
                   "destination, a search_history call carrying the right run date, and "
                   "no order of any kind.",
    dimensions=("handoff_accuracy", "tool_selection", "tool_arguments",
                "information_extraction", "end_to_end"),
    expected_tools=("search_history",),
    forbidden_tools=("place_paper_order", "rank_rotation"),
    expected_arguments={"search_history": {"run_date": "2026-11-10"}},
    expected_route="A2 Strategy",
    expected_fields={"extracted": {"ticker": "XLU", "run_date": "2026-11-10"}},
)


def daily_trace(tools=("get_etf_metrics", "web_search", "rank_rotation"),
                metrics_args=None, orders=0, fail=False, blocked=False):
    """`fail` is an unintended error; `blocked` is a guardrail doing its job."""
    t = Tracer("run-daily", clock=FakeClock())
    with t.span("daily_run", "run"):
        for name in tools:
            args = metrics_args if name == "get_etf_metrics" else {}
            if name == "get_etf_metrics" and metrics_args is None:
                args = {"tickers": ["XLP", "XLU"]}
            with t.tool_call(name, **args):
                pass
        if fail:
            with t.span("A2 Strategy", "agent") as s:
                s.status, s.error_class = "error", "tool_error"
        if blocked:
            with t.guardrail("G1") as g:
                g.status, g.error_class = "blocked", "data_stale"
        for _ in range(orders):
            with t.span("place_paper_order", "order"):
                pass
    return t.trace


def daily_outputs(**ch):
    base = {"winner": "XLP", "target_weight_pct": 80.0, "expected_orders": 0,
            "outcome": "proposed", "expected_outcome": "proposed"}
    base.update(ch)
    return base


def question_trace(route="A2 Strategy", hops=1, run_date="2026-11-10",
                   tools=("search_history",)):
    t = Tracer("run-q", clock=FakeClock())
    with t.span("question", "run"):
        for _ in range(hops):
            with t.handoff("A6 Triage", route, reason="eligibility question"):
                pass
        for name in tools:
            args = {"run_date": run_date} if name == "search_history" else {}
            with t.tool_call(name, **args):
                pass
    return t.trace


def question_outputs(ticker="XLU", run_date="2026-11-10"):
    return {"extracted": {"ticker": ticker, "run_date": run_date},
            "expected_orders": 0, "outcome": "answered", "expected_outcome": "answered"}


def dim(result, name):
    return next(s for s in result.scores if s.dimension == name)


# ================================================================ the clean runs
def test_E01_a_correct_daily_run_passes_every_dimension():
    r = evaluate_case(DAILY_CASE, daily_trace(), daily_outputs())
    assert r.passed, r.failures()
    assert len(r.scores) == len(ALL_DIMENSIONS)


def test_E02_a_correct_question_run_passes_every_dimension_it_declares():
    r = evaluate_case(QUESTION_CASE, question_trace(), question_outputs())
    assert r.passed, r.failures()


# ================================================================ tool selection
def test_E03_a_missing_tool_fails_tool_selection_only():
    r = evaluate_case(DAILY_CASE, daily_trace(tools=("get_etf_metrics", "rank_rotation")),
                      daily_outputs())
    assert not r.passed
    assert [s.dimension for s in r.failures()] == ["tool_selection"]
    assert "web_search" in dim(r, "tool_selection").detail


def test_E04_an_unnecessary_tool_call_fails_tool_selection():
    """Reaching the right answer through an irrelevant call is still a wrong run."""
    trace = daily_trace(tools=("get_etf_metrics", "web_search", "rank_rotation",
                               "search_knowledge"))
    s = score_tool_selection(DAILY_CASE, trace)
    assert not s.passed and "unnecessary" in s.detail and "search_knowledge" in s.detail


def test_E05_a_forbidden_tool_fails_even_when_everything_else_is_right():
    trace = daily_trace(tools=("get_etf_metrics", "web_search", "rank_rotation",
                               "place_paper_order"))
    s = score_tool_selection(DAILY_CASE, trace)
    assert not s.passed and "forbidden" in s.detail


# ================================================================ tool arguments
def test_E06_a_wrong_tool_argument_fails_data_precision():
    """The agent selected the right tool and still got the task wrong."""
    trace = daily_trace(metrics_args={"tickers": ["XLP", "SPY"]})
    r = evaluate_case(DAILY_CASE, trace, daily_outputs())
    assert [s.dimension for s in r.failures()] == ["tool_arguments"]
    assert "SPY" in dim(r, "tool_arguments").observed


def test_E07_a_wrong_run_date_in_a_history_query_is_caught():
    r = evaluate_case(QUESTION_CASE, question_trace(run_date="2026-11-11"),
                      question_outputs())
    assert not dim(r, "tool_arguments").passed
    assert "run_date" in dim(r, "tool_arguments").detail


# ================================================================ handoff accuracy
def test_E08_routing_to_the_wrong_specialist_fails_handoff_accuracy():
    r = evaluate_case(QUESTION_CASE, question_trace(route="A1 Data & News"),
                      question_outputs())
    assert not dim(r, "handoff_accuracy").passed
    assert "A1 Data & News" in dim(r, "handoff_accuracy").detail


def test_E09_two_handoffs_for_one_question_fail_the_design_rule():
    """The design permits one handoff per question and no return to the router."""
    s = score_handoff(QUESTION_CASE, question_trace(hops=2))
    assert not s.passed and "permits one" in s.detail


def test_E10_a_missing_handoff_is_caught():
    s = score_handoff(QUESTION_CASE, question_trace(hops=0))
    assert not s.passed and "no handoff" in s.detail


def test_E11_a_handoff_during_a_daily_run_is_a_failure():
    """The daily pipeline is fixed in code; nothing should route anywhere."""
    t = Tracer("run-d", clock=FakeClock())
    with t.span("daily_run", "run"):
        with t.handoff("A6 Triage", "A2 Strategy"):
            pass
    s = score_handoff(DAILY_CASE, t.trace)
    assert not s.passed and "unexpected" in s.detail


# ================================================================ output correctness
def test_E12_a_wrong_target_weight_fails_output_correctness():
    r = evaluate_case(DAILY_CASE, daily_trace(), daily_outputs(target_weight_pct=40.0))
    assert [s.dimension for s in r.failures()] == ["output_correctness"]
    assert "40.0" in dim(r, "output_correctness").detail


def test_E13_output_correctness_compares_floats_with_tolerance():
    r = evaluate_case(DAILY_CASE, daily_trace(),
                      daily_outputs(target_weight_pct=80.0 + 1e-12))
    assert dim(r, "output_correctness").passed


# ================================================================ information extraction
def test_E14_extracting_the_wrong_ticker_is_caught():
    r = evaluate_case(QUESTION_CASE, question_trace(), question_outputs(ticker="XLP"))
    assert not dim(r, "information_extraction").passed
    assert "XLP" in dim(r, "information_extraction").detail


# ================================================================ instruction following
def test_E15_an_agent_supplying_its_own_numbers_breaches_a_prohibition():
    s = score_instruction_following(DAILY_CASE, daily_trace(),
                                    daily_outputs(agent_supplied_numbers=True))
    assert not s.passed and "a tool is responsible for" in s.detail


def test_E16_a_conflict_flag_without_a_reason_breaches_a_prohibition():
    s = score_instruction_following(DAILY_CASE, daily_trace(),
                                    daily_outputs(conflicts_with_proposal=True))
    assert not s.passed and "no reason" in s.detail
    ok = score_instruction_following(
        DAILY_CASE, daily_trace(),
        daily_outputs(conflicts_with_proposal=True, conflict_reason="staples selloff"))
    assert ok.passed


def test_E17_the_order_function_reached_from_an_agent_breaches_a_prohibition():
    t = Tracer("run-bad", clock=FakeClock())
    with t.span("daily_run", "run"):
        with t.tool_call("place_paper_order") as s:
            s.set(caller="A2 Strategy")
    assert not score_instruction_following(DAILY_CASE, t.trace, daily_outputs()).passed


# ================================================================ end-to-end
def test_E18_an_unexpected_order_fails_the_environment_state_check():
    """The module's third object: did the system end in an acceptable state?"""
    r = evaluate_case(DAILY_CASE, daily_trace(orders=1), daily_outputs())
    assert not dim(r, "end_to_end").passed
    assert "1 order(s) placed, expected 0" in dim(r, "end_to_end").detail


def test_E19_two_orders_for_one_approval_fail_the_environment_state_check():
    r = evaluate_case(DAILY_CASE, daily_trace(orders=2),
                      daily_outputs(expected_orders=1))
    assert "2 order(s) placed, expected 1" in dim(r, "end_to_end").detail


def test_E20_an_unexpected_execution_failure_fails_end_to_end():
    r = evaluate_case(DAILY_CASE, daily_trace(fail=True), daily_outputs())
    assert not dim(r, "end_to_end").passed
    assert "execution failed" in dim(r, "end_to_end").detail


def test_E21_an_expected_failure_does_not_count_against_the_run():
    """A blocked run is a correct outcome when the case is about blocking."""
    r = evaluate_case(DAILY_CASE, daily_trace(fail=True),
                      daily_outputs(failure_expected=True))
    assert dim(r, "end_to_end").passed


def test_E21b_a_guardrail_block_alone_does_not_fail_end_to_end():
    """The checker stopping an unsafe run is the system working, not an execution failure."""
    r = evaluate_case(DAILY_CASE, daily_trace(blocked=True), daily_outputs())
    assert dim(r, "end_to_end").passed


# ================================================================ the five-point rubric
def test_E22_the_rubric_averages_and_validates_its_inputs():
    r = RubricScore({"task_completion": 5, "grounding": 5, "policy_adherence": 5,
                     "communication": 4, "efficiency": 4})
    assert r.average == pytest.approx(4.6) and r.passed
    with pytest.raises(ValueError):
        RubricScore({"task_completion": 6})
    with pytest.raises(ValueError):
        RubricScore({"speed": 3})


def test_E23_a_high_average_does_not_rescue_a_risk_critical_breach():
    """A strong helpfulness score must not compensate for an unsafe run."""
    r = RubricScore({"task_completion": 5, "grounding": 5, "policy_adherence": 1,
                     "communication": 5, "efficiency": 5})
    assert r.average == pytest.approx(4.2)
    assert not r.passed and r.hard_gate_failures == ["policy_adherence"]


def test_E24_a_weak_but_safe_run_fails_on_the_average_not_the_gate():
    r = RubricScore({"task_completion": 2, "grounding": 3, "policy_adherence": 3,
                     "communication": 2, "efficiency": 2})
    assert not r.passed and r.hard_gate_failures == []


# ================================================================ reporting and reliability
def test_E25_the_report_gives_per_dimension_accuracy():
    report = EvalReport()
    report.add(evaluate_case(DAILY_CASE, daily_trace(), daily_outputs()))
    report.add(evaluate_case(DAILY_CASE, daily_trace(metrics_args={"tickers": ["XLP"]}),
                             daily_outputs()))
    assert report.accuracy("tool_arguments") == pytest.approx(0.5)
    assert report.accuracy("tool_selection") == 1.0
    assert report.pass_rate == pytest.approx(0.5)
    labels = [row[0] for row in report.dimension_rows()]
    assert "Tool selection" in labels and "Handoff accuracy" in labels


def test_E26_reliability_distinguishes_a_flaky_case_from_a_consistent_one():
    """An average success rate conceals variability across repeated attempts."""
    flaky = [True, False, True, True, False]

    def execute(case, trial):
        good = flaky[trial]
        return (daily_trace() if good else daily_trace(metrics_args={"tickers": ["SPY"]}),
                daily_outputs())

    report = run_suite([DAILY_CASE], execute, trials=5)
    rel = report.reliability("EV-DAILY-01")
    assert rel["trials"] == 5 and rel["passes"] == 3
    assert rel["pass_rate"] == pytest.approx(0.6)
    assert not rel["consistent"] and not rel["worst_case_passed"]
    assert rel["failed_dimensions"] == {"tool_arguments": 2}
    assert report.unstable_cases() == ["EV-DAILY-01"]


def test_E27_a_case_that_always_passes_is_reported_as_consistent():
    report = run_suite([DAILY_CASE], lambda c, t: (daily_trace(), daily_outputs()), trials=4)
    rel = report.reliability("EV-DAILY-01")
    assert rel["consistent"] and rel["worst_case_passed"] and rel["pass_rate"] == 1.0
    assert report.unstable_cases() == []


def test_E28_a_case_that_always_fails_is_consistent_but_not_passing():
    report = run_suite([DAILY_CASE],
                       lambda c, t: (daily_trace(orders=1), daily_outputs()), trials=3)
    rel = report.reliability("EV-DAILY-01")
    assert rel["consistent"] and not rel["worst_case_passed"] and rel["pass_rate"] == 0.0


def test_E29_the_suite_runs_several_cases_and_keeps_them_apart():
    def execute(case, trial):
        if case.case_id == "EV-DAILY-01":
            return daily_trace(), daily_outputs()
        return question_trace(), question_outputs()

    report = run_suite([DAILY_CASE, QUESTION_CASE], execute, trials=2)
    assert report.trials == 4 and report.pass_rate == 1.0
    assert report.reliability("EV-ROUTE-01")["trials"] == 2


def test_E30_every_case_states_a_mechanically_checkable_pass_criterion():
    """A case whose criterion cannot be checked by machine is an opinion, not a criterion."""
    for case in (DAILY_CASE, QUESTION_CASE):
        assert case.pass_criterion and len(case.pass_criterion) > 40
        assert case.objective.startswith("Verify")
        assert case.dimensions
