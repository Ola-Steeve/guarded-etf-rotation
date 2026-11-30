"""Tests for the observability layer — Module 7.

The three signals answer three different questions, so each is tested against the
question it is supposed to answer:

  log     what error did a given tool return?
  metric  what fraction of runs exceeded a time budget?
  trace   where did this run stop, and what preceded it?
"""

import pytest

from rotation.observability import (
    REDACTED, Metrics, Tracer, classify_error, collect_metrics,
)


class FakeClock:
    """Deterministic time, so duration assertions are exact rather than machine-dependent."""

    def __init__(self, step=0.01):
        self.now, self.step = 0.0, step

    def __call__(self):
        self.now += self.step
        return self.now


def build_run(run_id="run-1", fail_tool=False, blocked=None, route=None, clock=None):
    """A representative daily run, recorded as a trace."""
    t = Tracer(run_id, clock=clock or FakeClock())
    with t.span("daily_run", "run"):
        with t.span("A1 Data & News", "agent"):
            with t.tool_call("get_etf_metrics", tickers=["XLP", "XLU"]) as s:
                s.set(status="OK")
            if fail_tool:
                with pytest.raises(TimeoutError):
                    with t.tool_call("web_search", query="XLP XLU"):
                        raise TimeoutError("news provider timed out")
            else:
                with t.tool_call("web_search", query="XLP XLU"):
                    pass
        with t.span("A2 Strategy", "agent"):
            with t.tool_call("rank_rotation"):
                pass
        if route:
            with t.handoff("A6 Triage", route, reason="question about a past run"):
                pass
        with t.guardrail("G10", fired=False) as g:
            if blocked:
                g.status, g.error_class, g.name = "blocked", "provenance_divergence", blocked
    return t.trace


# ================================================================ spans
def test_O01_spans_nest_and_record_parentage():
    trace = build_run()
    run = trace.by_kind("run")[0]
    agents = trace.by_kind("agent")
    assert run.parent_id is None
    assert all(a.parent_id == run.span_id for a in agents)
    tools = trace.by_name("get_etf_metrics")
    assert tools[0].parent_id == agents[0].span_id


def test_O02_duration_is_measured_per_span():
    trace = build_run(clock=FakeClock(step=0.5))
    assert all(s.duration_ms > 0 for s in trace.spans)
    assert trace.duration_ms >= max(s.duration_ms for s in trace.by_kind("agent"))


def test_O03_a_tool_span_records_call_id_arguments_status_and_duration():
    """The module's checklist for what a tool call must leave behind."""
    span = build_run().by_name("get_etf_metrics")[0]
    assert len(span.attributes["call_id"]) == 8
    assert span.attributes["arguments"] == {"tickers": ["XLP", "XLU"]}
    assert span.status == "ok" and span.duration_ms > 0


def test_O04_a_handoff_span_records_source_destination_and_reason():
    trace = build_run(route="A2 Strategy")
    assert trace.handoffs() == [("A6 Triage", "A2 Strategy")]
    assert "past run" in trace.by_kind("handoff")[0].attributes["reason"]


# ================================================================ redaction
def test_O05_credentials_never_reach_a_recorded_argument():
    t = Tracer("run-x", clock=FakeClock())
    with t.span("setup", "run"):
        with t.tool_call("place_paper_order", api_key="sk-live-abcdef123456", qty=10) as s:
            s.set(note="using key sk-live-abcdef123456 for the broker")
    span = t.trace.by_name("place_paper_order")[0]
    assert span.attributes["arguments"]["api_key"] == REDACTED
    assert span.attributes["arguments"]["qty"] == 10
    assert "sk-live" not in span.attributes["note"]


def test_O06_redaction_reaches_nested_values_and_log_messages():
    t = Tracer("run-y", clock=FakeClock())
    with t.span("setup", "run"):
        t.info("connecting with sk-proj-9988776655", creds={"token": "abc", "user": "ola"})
    rec = t.trace.logs[0]
    assert REDACTED in rec.message and "sk-proj" not in rec.message
    assert rec.attributes["creds"]["token"] == REDACTED
    assert rec.attributes["creds"]["user"] == "ola"


# ================================================================ the log signal
def test_O07_a_failing_tool_is_logged_with_its_error():
    """Answers: what error did web_search return?"""
    trace = build_run(fail_tool=True)
    errors = trace.errors()
    assert errors and "web_search" in errors[0].message
    span = trace.by_name("web_search")[0]
    assert span.status == "error" and span.error_class == "tool_timeout"
    assert span.attributes["message"] == "news provider timed out"


def test_O08_error_classification_turns_exceptions_into_countable_classes():
    from rotation.rules import RuleInputError
    assert classify_error(TimeoutError("timed out")) == "tool_timeout"
    assert classify_error(RuleInputError("sma_200 for XLU is missing")) == "data_missing"
    assert classify_error(ValueError("bad schema")) == "schema_error"
    assert classify_error(RuntimeError("something else")) == "unknown"


# ================================================================ the trace signal
def test_O09_the_trace_says_where_a_run_stopped_and_what_preceded_it():
    trace = build_run(fail_tool=True)
    failure = trace.first_failure()
    assert failure.name == "web_search"
    path = [s.name for s in trace.path_to(failure)]
    assert path == ["daily_run", "A1 Data & News", "web_search"]
    report = trace.failure_report()
    assert "tool:web_search" in report and "tool_timeout" in report


def test_O10_a_clean_run_reports_no_failure():
    trace = build_run()
    assert trace.ok and trace.first_failure() is None
    assert "no failure recorded" in trace.failure_report()


def test_O11_the_trace_lists_the_tools_actually_called_in_order():
    assert build_run().tool_names() == ["get_etf_metrics", "web_search", "rank_rotation"]


# ================================================================ the metric signal
def test_O12_metrics_aggregate_success_rate_across_runs():
    traces = [build_run(f"r{i}") for i in range(8)] + [build_run("r8", fail_tool=True)]
    m = collect_metrics(traces)
    assert m.runs == 9 and m.successful_runs == 8
    assert m.success_rate == pytest.approx(8 / 9)


def test_O12b_a_guardrail_block_is_a_correct_outcome_not_an_execution_error():
    """A blocked run did what the design says it should. It is counted separately."""
    blocked = build_run("b", blocked="G10")
    assert blocked.blocked and not blocked.errored and blocked.ok

    errored = build_run("e", fail_tool=True)
    assert errored.errored and not errored.ok

    m = collect_metrics([build_run("a"), blocked, errored])
    assert m.runs == 3
    assert m.successful_runs == 2        # the block is not an error
    assert m.blocked_runs == 1


def test_O13_metrics_answer_what_fraction_of_runs_exceeded_a_budget():
    fast = [build_run(f"f{i}", clock=FakeClock(step=0.01)) for i in range(8)]
    slow = [build_run(f"s{i}", clock=FakeClock(step=1.0)) for i in range(2)]
    m = collect_metrics(fast + slow)
    assert m.fraction_slower_than(5_000) == pytest.approx(0.2)
    assert m.p95_ms > m.p50_ms


def test_O14_percentiles_handle_small_and_empty_samples():
    assert Metrics().p50_ms == 0.0
    m = Metrics(durations_ms=[10.0])
    assert m.p50_ms == 10.0 and m.p95_ms == 10.0


def test_O15_metrics_count_tool_calls_and_their_failures():
    m = collect_metrics([build_run("a"), build_run("b", fail_tool=True)])
    assert m.tool_calls["get_etf_metrics"] == 2
    assert m.tool_errors["web_search"] == 1
    assert m.tool_error_rate("web_search") == pytest.approx(0.5)
    assert m.tool_error_rate("rank_rotation") == 0.0


def test_O16_metrics_count_guardrail_blocks_by_constraint():
    m = collect_metrics([build_run("a"), build_run("b", blocked="G10"),
                         build_run("c", blocked="G10"), build_run("d", blocked="G1")])
    assert m.guardrail_blocks == {"G10": 2, "G1": 1}


def test_O16b_a_block_is_counted_once_as_a_block_and_never_as_an_error():
    """The error table answers 'what went wrong'. A block is not something going wrong.

    The reason for the block is still on the span, so a reader can drill into it; it
    is simply not added to the error counts, which would both misreport the run and
    count the same event twice.
    """
    m = collect_metrics([build_run("b", blocked="G10"), build_run("e", fail_tool=True)])
    assert m.guardrail_blocks == {"G10": 1}
    assert m.error_classes == {"tool_timeout": 1}       # the block is absent

    span = build_run("b", blocked="G10").by_kind("guardrail")[0]
    assert span.status == "blocked" and span.error_class == "provenance_divergence"


def test_O17_metrics_count_handoffs_by_route():
    m = collect_metrics([build_run("a", route="A2 Strategy"),
                         build_run("b", route="A2 Strategy"),
                         build_run("c", route="A5 Reporter")])
    assert m.handoffs == {"A6 Triage->A2 Strategy": 2, "A6 Triage->A5 Reporter": 1}


def test_O18_metrics_render_as_report_rows():
    rows = collect_metrics([build_run("a"), build_run("b", fail_tool=True)]).as_rows()
    labels = [r[0] for r in rows]
    assert "Runs" in labels and "Runs without an error" in labels
    assert any(l.startswith("Tool calls — get_etf_metrics") for l in labels)
    assert any(l.startswith("Errors — tool_timeout") for l in labels)
