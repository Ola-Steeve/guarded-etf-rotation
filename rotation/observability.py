"""Observability — logs, metrics and traces. Module 7.

Observability means inferring internal behaviour from recorded evidence. The three
signals answer three different questions:

  log     one event        "what error did place_paper_order return?"
  metric  many events      "what fraction of runs took longer than ten seconds?"
  trace   one run, linked  "where did this run stop, and what preceded it?"

A trace is a tree of spans. Agent tracing records the four things that can go wrong in
a multi-agent system, and each gets its own span kind: model generations, tool calls,
guardrail checks and agent handoffs.

Nothing here touches a network or a model. A trace is an ordinary object that can be
asserted against in a test, which is what makes the behavioural assertions in
test_evals.py possible without running a model at all.
"""

from __future__ import annotations

import math
import re
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Literal, Optional

SpanKind = Literal["run", "agent", "model", "tool", "guardrail", "handoff", "human", "order"]
SpanStatus = Literal["ok", "error", "blocked"]
LogLevel = Literal["debug", "info", "warning", "error"]

# Error classes, so that a failure can be counted rather than only read.
ErrorClass = Literal[
    "none", "tool_error", "tool_timeout", "schema_error", "guardrail_block",
    "provenance_divergence", "model_error", "data_missing", "data_stale",
    "handoff_error", "budget_exceeded", "unknown",
]

# Attribute keys whose values must never reach a log, and patterns that look like secrets.
_REDACT_KEYS = {"api_key", "apikey", "token", "secret", "password", "authorization",
                "alpaca_key", "alpaca_secret", "openai_api_key"}
_SECRET_PATTERN = re.compile(r"\b(sk-[A-Za-z0-9_\-]{8,}|PK[A-Z0-9]{10,})\b")
REDACTED = "[redacted]"


def _sanitise(value: Any) -> Any:
    """Strip anything that looks like a credential out of a recorded value."""
    if isinstance(value, str):
        return _SECRET_PATTERN.sub(REDACTED, value)
    if isinstance(value, dict):
        return {k: (REDACTED if str(k).lower() in _REDACT_KEYS else _sanitise(v))
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitise(v) for v in value]
    return value


@dataclass
class LogRecord:
    """One event. The unit of observation for the log signal."""
    timestamp: float
    level: LogLevel
    message: str
    span_id: Optional[str] = None
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class Span:
    """One step of a run: an agent turn, a model call, a tool call, a check, a handoff."""
    span_id: str
    name: str
    kind: SpanKind
    parent_id: Optional[str] = None
    start: float = 0.0
    end: Optional[float] = None
    status: SpanStatus = "ok"
    error_class: ErrorClass = "none"
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        return 0.0 if self.end is None else (self.end - self.start) * 1000.0

    def set(self, **attrs: Any) -> "Span":
        self.attributes.update(_sanitise(attrs))
        return self


class Trace:
    """Everything recorded for one run, in one object."""

    def __init__(self, run_id: str):
        self.run_id = run_id
        self.spans: list[Span] = []
        self.logs: list[LogRecord] = []

    # ---------------------------------------------------------------- queries
    def by_kind(self, kind: SpanKind) -> list[Span]:
        return [s for s in self.spans if s.kind == kind]

    def by_name(self, name: str) -> list[Span]:
        return [s for s in self.spans if s.name == name]

    def tool_calls(self) -> list[Span]:
        return self.by_kind("tool")

    def tool_names(self) -> list[str]:
        """The tools actually called, in order. The evidence for tool-selection accuracy."""
        return [s.name for s in self.by_kind("tool")]

    def handoffs(self) -> list[tuple[str, str]]:
        """(from, to) for each handoff. The evidence for handoff accuracy."""
        return [(s.attributes.get("from", ""), s.attributes.get("to", ""))
                for s in self.by_kind("handoff")]

    def children(self, span: Span) -> list[Span]:
        return [s for s in self.spans if s.parent_id == span.span_id]

    def path_to(self, span: Span) -> list[Span]:
        """The chain of spans from the root down to this one: what preceded a failure."""
        index = {s.span_id: s for s in self.spans}
        chain, cur = [span], span
        while cur.parent_id and cur.parent_id in index:
            cur = index[cur.parent_id]
            chain.append(cur)
        return list(reversed(chain))

    def first_failure(self) -> Optional[Span]:
        """The earliest span that did not succeed. Where the run went wrong."""
        bad = [s for s in self.spans if s.status != "ok"]
        return min(bad, key=lambda s: s.start) if bad else None

    def failure_report(self) -> str:
        """Answers the trace question: where did this run stop, and what preceded it?"""
        failed = self.first_failure()
        if failed is None:
            return f"run {self.run_id}: no failure recorded"
        steps = " -> ".join(f"{s.kind}:{s.name}" for s in self.path_to(failed))
        return (f"run {self.run_id}: {failed.kind}:{failed.name} ended {failed.status} "
                f"({failed.error_class}); path was {steps}")

    @property
    def duration_ms(self) -> float:
        roots = [s for s in self.spans if s.parent_id is None]
        return max((s.duration_ms for s in roots), default=0.0)

    @property
    def errored(self) -> bool:
        """Something went wrong that the design did not intend."""
        return any(s.status == "error" for s in self.spans)

    @property
    def blocked(self) -> bool:
        """A guardrail stopped the run. That is the safety design working, not a fault."""
        return any(s.status == "blocked" for s in self.spans)

    @property
    def ok(self) -> bool:
        """True when nothing errored. A blocked run is ok: it ended the way it should."""
        return not self.errored

    def errors(self) -> list[LogRecord]:
        return [r for r in self.logs if r.level == "error"]


class Tracer:
    """Records spans and logs for one run.

    `clock` is injectable so that duration assertions in tests are exact rather than
    dependent on how fast the machine happens to be.
    """

    def __init__(self, run_id: Optional[str] = None, clock=time.monotonic):
        self.trace = Trace(run_id or uuid.uuid4().hex[:12])
        self._clock = clock
        self._stack: list[Span] = []

    # ---------------------------------------------------------------- spans
    @contextmanager
    def span(self, name: str, kind: SpanKind, **attrs: Any) -> Iterator[Span]:
        s = Span(span_id=uuid.uuid4().hex[:12], name=name, kind=kind,
                 parent_id=self._stack[-1].span_id if self._stack else None,
                 start=self._clock(), attributes=_sanitise(attrs))
        self.trace.spans.append(s)
        self._stack.append(s)
        try:
            yield s
        except Exception as exc:
            s.status = "error"
            if s.error_class == "none":
                s.error_class = classify_error(exc)
            s.set(exception=type(exc).__name__, message=str(exc))
            self.error(f"{kind}:{name} raised {type(exc).__name__}", span=s)
            raise
        finally:
            s.end = self._clock()
            self._stack.pop()

    def tool_call(self, name: str, **arguments: Any):
        """A tool span records the call id, sanitised arguments, status and duration."""
        return self.span(name, "tool", call_id=uuid.uuid4().hex[:8], arguments=arguments)

    def handoff(self, source: str, target: str, reason: str = "", runner_up: str = ""):
        """A handoff span records who routed to whom, and the runner-up if one was named."""
        return self.span(f"{source}->{target}", "handoff",
                         **{"from": source, "to": target, "reason": reason,
                            "runner_up": runner_up})

    def guardrail(self, constraint_id: str, **attrs: Any):
        return self.span(constraint_id, "guardrail", **attrs)

    # ---------------------------------------------------------------- logs
    def log(self, level: LogLevel, message: str, span: Optional[Span] = None, **attrs: Any):
        target = span or (self._stack[-1] if self._stack else None)
        self.trace.logs.append(LogRecord(
            timestamp=self._clock(), level=level, message=_sanitise(message),
            span_id=target.span_id if target else None, attributes=_sanitise(attrs)))

    def info(self, message: str, **attrs: Any):
        self.log("info", message, **attrs)

    def warning(self, message: str, **attrs: Any):
        self.log("warning", message, **attrs)

    def error(self, message: str, span: Optional[Span] = None, **attrs: Any):
        self.log("error", message, span=span, **attrs)


def classify_error(exc: BaseException) -> ErrorClass:
    """Turn an exception into a countable class, so failures can be aggregated."""
    name = type(exc).__name__
    text = f"{name}: {exc}".lower()
    if "timeout" in text:
        return "tool_timeout"
    if "ruleinputerror" in name.lower():
        return "data_missing" if "missing" in text or "finite" in text else "data_stale"
    if "validation" in name.lower() or "schema" in text:
        return "schema_error"
    if "budget" in text or "cap" in text:
        return "budget_exceeded"
    return "unknown"


# ====================================================================== metrics
def _percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile. Small sample sizes make interpolation misleading."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100.0 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


@dataclass
class Metrics:
    """Behaviour summarised across many runs. The metric signal."""
    runs: int = 0
    successful_runs: int = 0      # completed without an unintended error
    blocked_runs: int = 0         # stopped by a guardrail, which is a correct outcome
    durations_ms: list[float] = field(default_factory=list)
    tool_calls: dict[str, int] = field(default_factory=dict)
    tool_errors: dict[str, int] = field(default_factory=dict)
    error_classes: dict[str, int] = field(default_factory=dict)
    guardrail_blocks: dict[str, int] = field(default_factory=dict)
    handoffs: dict[str, int] = field(default_factory=dict)

    @property
    def success_rate(self) -> float:
        return self.successful_runs / self.runs if self.runs else 0.0

    @property
    def p50_ms(self) -> float:
        return _percentile(self.durations_ms, 50)

    @property
    def p95_ms(self) -> float:
        return _percentile(self.durations_ms, 95)

    def fraction_slower_than(self, ms: float) -> float:
        """Answers the metric question: what fraction of runs exceeded N seconds?"""
        if not self.durations_ms:
            return 0.0
        return sum(1 for d in self.durations_ms if d > ms) / len(self.durations_ms)

    def tool_error_rate(self, tool: str) -> float:
        calls = self.tool_calls.get(tool, 0)
        return self.tool_errors.get(tool, 0) / calls if calls else 0.0

    def as_rows(self) -> list[tuple[str, str]]:
        """Flat rows, for putting the numbers into a report table."""
        rows = [
            ("Runs", str(self.runs)),
            ("Runs without an error", f"{self.successful_runs} ({self.success_rate:.0%})"),
            ("Runs stopped by a guardrail", str(self.blocked_runs)),
            ("Median duration", f"{self.p50_ms:.2f} ms"),
            ("95th percentile duration", f"{self.p95_ms:.2f} ms"),
        ]
        for tool, n in sorted(self.tool_calls.items()):
            rows.append((f"Tool calls — {tool}",
                         f"{n} ({self.tool_errors.get(tool, 0)} failed)"))
        for cls, n in sorted(self.error_classes.items()):
            rows.append((f"Errors — {cls}", str(n)))
        for gid, n in sorted(self.guardrail_blocks.items()):
            rows.append((f"Guardrail blocks — {gid}", str(n)))
        return rows


def collect_metrics(traces: Iterable[Trace]) -> Metrics:
    """Aggregate many traces into one set of numbers."""
    m = Metrics()
    for t in traces:
        m.runs += 1
        if t.ok:
            m.successful_runs += 1
        if t.blocked:
            m.blocked_runs += 1
        m.durations_ms.append(t.duration_ms)
        for s in t.spans:
            if s.kind == "tool":
                m.tool_calls[s.name] = m.tool_calls.get(s.name, 0) + 1
                if s.status != "ok":
                    m.tool_errors[s.name] = m.tool_errors.get(s.name, 0) + 1
            if s.kind == "handoff":
                key = f"{s.attributes.get('from', '?')}->{s.attributes.get('to', '?')}"
                m.handoffs[key] = m.handoffs.get(key, 0) + 1
            if s.kind == "guardrail" and s.status == "blocked":
                m.guardrail_blocks[s.name] = m.guardrail_blocks.get(s.name, 0) + 1
            # Only a span that actually errored counts as an error. A guardrail that
            # blocked carries a class too, saying why it blocked, but it is reported
            # under guardrail_blocks: counting it here would report the safety design
            # working as a fault, and would double-count the same event.
            if s.status == "error" and s.error_class != "none":
                m.error_classes[s.error_class] = m.error_classes.get(s.error_class, 0) + 1
    return m
