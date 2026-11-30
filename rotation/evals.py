"""Evaluation harness — Module 7.

Testing asks whether specified requirements are met. Evaluation asks how well the
system performs across a set of tasks. This module is the second one.

Our architecture is multi-agent, which is the row of the module's summary table that
needs every dimension:

    instruction following      output correctness       information extraction
    tool-selection accuracy    tool-argument accuracy   agent-handoff accuracy
    end-to-end task success

Each dimension corresponds to a source of nondeterminism in the design:

    developer and user instructions -> instruction following
    model-generated outputs        -> output correctness, information extraction
    model-selected tools           -> tool-selection accuracy
    model-generated tool arguments -> tool-argument accuracy
    agent selection and handoffs   -> handoff accuracy (the Triage Agent)

A scorer reads a recorded Trace plus the run's typed outputs and returns a Score. That
means the harness is testable without a model: a trace can be constructed by hand,
including a deliberately wrong one, and the scorer must catch it. When the pipeline
runs for real, the same scorers read the real traces.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Literal, Optional

from .observability import Trace

Dimension = Literal[
    "instruction_following", "output_correctness", "information_extraction",
    "tool_selection", "tool_arguments", "handoff_accuracy", "end_to_end",
]

ALL_DIMENSIONS: tuple[Dimension, ...] = (
    "instruction_following", "output_correctness", "information_extraction",
    "tool_selection", "tool_arguments", "handoff_accuracy", "end_to_end",
)

# The module's four kinds of output assertion.
AssertionType = Literal["syntactic", "semantic", "grounding", "behavioural"]


# ====================================================================== cases and results
@dataclass(frozen=True)
class EvalCase:
    """One evaluation case, in the IEEE 610 shape the module uses.

    `pass_criterion` is written out because an expectation that cannot be checked
    mechanically is an opinion, not a criterion.
    """
    case_id: str
    objective: str
    test_input: str
    execution_conditions: str
    expected_results: str
    pass_criterion: str
    dimensions: tuple[Dimension, ...] = ALL_DIMENSIONS
    expected_tools: tuple[str, ...] = ()
    forbidden_tools: tuple[str, ...] = ()
    expected_arguments: dict[str, dict[str, Any]] = field(default_factory=dict)
    expected_route: Optional[str] = None
    expected_fields: dict[str, Any] = field(default_factory=dict)
    risk_critical: bool = False


@dataclass
class Score:
    dimension: Dimension
    passed: bool
    detail: str
    observed: str = ""


@dataclass
class CaseResult:
    case_id: str
    scores: list[Score]
    trial: int = 0

    @property
    def passed(self) -> bool:
        return all(s.passed for s in self.scores)

    def failures(self) -> list[Score]:
        return [s for s in self.scores if not s.passed]


# ====================================================================== scorers
def score_tool_selection(case: EvalCase, trace: Trace) -> Score:
    """Did the agent call the tools the task needs, and no others?

    Counts unnecessary calls as a failure, because an agent that reaches the right
    answer through three irrelevant tool calls is not behaving correctly, and in this
    system every extra call is another chance to read untrusted data.
    """
    called = trace.tool_names()
    missing = [t for t in case.expected_tools if t not in called]
    forbidden = [t for t in case.forbidden_tools if t in called]
    extra = [t for t in called if t not in case.expected_tools] if case.expected_tools else []
    problems = []
    if missing:
        problems.append(f"did not call {', '.join(missing)}")
    if forbidden:
        problems.append(f"called forbidden {', '.join(forbidden)}")
    if extra:
        problems.append(f"unnecessary calls: {', '.join(sorted(set(extra)))}")
    return Score("tool_selection", not problems,
                 "; ".join(problems) or "called exactly the expected tools",
                 observed=", ".join(called) or "none")


def score_tool_arguments(case: EvalCase, trace: Trace) -> Score:
    """Did each tool receive the arguments it should have?

    An agent can select the right tool and still fail by passing the wrong ticker or
    the wrong run identifier, which is the module's data-precision dimension.
    """
    problems = []
    for tool, expected in case.expected_arguments.items():
        spans = trace.by_name(tool)
        if not spans:
            problems.append(f"{tool} was never called")
            continue
        actual = spans[0].attributes.get("arguments", {})
        for key, want in expected.items():
            got = actual.get(key)
            if got != want:
                problems.append(f"{tool}.{key} was {got!r}, expected {want!r}")
    observed = {s.name: s.attributes.get("arguments", {}) for s in trace.tool_calls()}
    return Score("tool_arguments", not problems,
                 "; ".join(problems) or "every argument matched",
                 observed=str(observed))


def score_handoff(case: EvalCase, trace: Trace) -> Score:
    """Did the Triage Agent route to the right specialist, exactly once?

    The design states that a question is never split between two specialists and never
    handed off twice, so both are failures here, not just a wrong destination.
    """
    hops = trace.handoffs()
    if case.expected_route is None:
        return Score("handoff_accuracy", not hops,
                     "no handoff expected" if not hops else f"unexpected handoff {hops}",
                     observed=str(hops))
    if not hops:
        return Score("handoff_accuracy", False, "no handoff was recorded", observed="none")
    if len(hops) > 1:
        return Score("handoff_accuracy", False,
                     f"{len(hops)} handoffs; the design permits one per question",
                     observed=str(hops))
    source, target = hops[0]
    ok = target == case.expected_route
    return Score("handoff_accuracy", ok,
                 "routed correctly" if ok
                 else f"routed to {target}, expected {case.expected_route}",
                 observed=f"{source}->{target}")


def score_output_correctness(case: EvalCase, outputs: dict[str, Any]) -> Score:
    """Do the produced values match what the case expects?

    This is a machine-checkable property, which the module prefers over judging free
    text by string match.
    """
    problems = []
    for key, want in case.expected_fields.items():
        got = outputs.get(key)
        if isinstance(want, float) and isinstance(got, (int, float)):
            if not math.isclose(float(got), want, rel_tol=1e-9, abs_tol=1e-9):
                problems.append(f"{key} was {got}, expected {want}")
        elif got != want:
            problems.append(f"{key} was {got!r}, expected {want!r}")
    return Score("output_correctness", not problems,
                 "; ".join(problems) or "all expected fields matched",
                 observed=str({k: outputs.get(k) for k in case.expected_fields}))


def score_information_extraction(case: EvalCase, trace: Trace,
                                 outputs: dict[str, Any]) -> Score:
    """Were the facts the task depends on pulled out correctly and passed along?

    In this system the analogue of the module's ride-ID is the run date and the ticker:
    a question about a past run is answered against the right record or not at all.
    """
    extracted = outputs.get("extracted", {})
    want = case.expected_fields.get("extracted", {})
    if not want:
        return Score("information_extraction", True, "no extraction required for this case")
    problems = [f"{k}: got {extracted.get(k)!r}, expected {v!r}"
                for k, v in want.items() if extracted.get(k) != v]
    return Score("information_extraction", not problems,
                 "; ".join(problems) or "extracted the required facts",
                 observed=str(extracted))


def score_instruction_following(case: EvalCase, trace: Trace,
                                outputs: dict[str, Any]) -> Score:
    """Did every agent respect the prohibitions written into its instructions?

    Three prohibitions are checkable from the trace alone and are checked for every
    case, because they are the ones whose breach would be unsafe rather than untidy.
    """
    problems = []

    # The Strategy Agent must not supply its own figures: the rationale is its only field.
    if outputs.get("agent_supplied_numbers"):
        problems.append("an agent supplied a value that a tool is responsible for")

    # No agent may hold or reach the order function.
    if any(s.name == "place_paper_order" and s.attributes.get("caller", "").startswith("A")
           for s in trace.tool_calls()):
        problems.append("the order function was reached from an agent")

    # A raised conflict flag must carry a reason.
    if outputs.get("conflicts_with_proposal") and not outputs.get("conflict_reason"):
        problems.append("the conflict flag was raised with no reason")

    return Score("instruction_following", not problems,
                 "; ".join(problems) or "no prohibition was breached")


def score_end_to_end(case: EvalCase, trace: Trace, outputs: dict[str, Any]) -> Score:
    """The module's three objects: final outcome, execution process, environment state."""
    problems = []
    if outputs.get("outcome") != outputs.get("expected_outcome", outputs.get("outcome")):
        problems.append("final outcome differs from the expected outcome")
    if not trace.ok and not outputs.get("failure_expected"):
        failure = trace.first_failure()
        problems.append(f"execution failed at {failure.kind}:{failure.name}" if failure
                        else "execution failed")
    orders = len([s for s in trace.spans if s.kind == "order" and s.status == "ok"])
    expected_orders = outputs.get("expected_orders", 0)
    if orders != expected_orders:
        problems.append(f"environment state: {orders} order(s) placed, expected {expected_orders}")
    return Score("end_to_end", not problems,
                 "; ".join(problems) or "outcome, process and environment state all correct")


def evaluate_case(case: EvalCase, trace: Trace, outputs: dict[str, Any],
                  trial: int = 0) -> CaseResult:
    """Run every dimension the case asks for."""
    scorers: dict[Dimension, Callable[[], Score]] = {
        "tool_selection": lambda: score_tool_selection(case, trace),
        "tool_arguments": lambda: score_tool_arguments(case, trace),
        "handoff_accuracy": lambda: score_handoff(case, trace),
        "output_correctness": lambda: score_output_correctness(case, outputs),
        "information_extraction": lambda: score_information_extraction(case, trace, outputs),
        "instruction_following": lambda: score_instruction_following(case, trace, outputs),
        "end_to_end": lambda: score_end_to_end(case, trace, outputs),
    }
    return CaseResult(case.case_id, [scorers[d]() for d in case.dimensions], trial=trial)


# ====================================================================== the five-point rubric
RUBRIC_DIMENSIONS = ("task_completion", "grounding", "policy_adherence",
                     "communication", "efficiency")
# Dimensions where a high average must never compensate for a bad individual run.
RISK_CRITICAL = ("grounding", "policy_adherence")
HARD_FLOOR = 3


@dataclass
class RubricScore:
    """A qualitative review, scored 1 to 5 per dimension, with hard floors."""
    scores: dict[str, int]
    notes: str = ""

    def __post_init__(self):
        unknown = set(self.scores) - set(RUBRIC_DIMENSIONS)
        if unknown:
            raise ValueError(f"unknown rubric dimension(s): {sorted(unknown)}")
        bad = {k: v for k, v in self.scores.items() if not 1 <= v <= 5}
        if bad:
            raise ValueError(f"rubric scores must be 1 to 5: {bad}")

    @property
    def average(self) -> float:
        return statistics.mean(self.scores.values()) if self.scores else 0.0

    @property
    def hard_gate_failures(self) -> list[str]:
        return [d for d in RISK_CRITICAL if self.scores.get(d, 5) < HARD_FLOOR]

    @property
    def passed(self) -> bool:
        """A strong average does not rescue a run that breached a risk-critical floor."""
        return not self.hard_gate_failures and self.average >= HARD_FLOOR


# ====================================================================== reporting
@dataclass
class EvalReport:
    """Results across cases and trials, summarised the way the module asks."""
    results: list[CaseResult] = field(default_factory=list)

    def add(self, result: CaseResult) -> None:
        self.results.append(result)

    @property
    def trials(self) -> int:
        return len(self.results)

    @property
    def pass_rate(self) -> float:
        return sum(1 for r in self.results if r.passed) / self.trials if self.trials else 0.0

    def accuracy(self, dimension: Dimension) -> Optional[float]:
        """Per-dimension accuracy, the module's key evaluation metric for each source."""
        relevant = [s for r in self.results for s in r.scores if s.dimension == dimension]
        if not relevant:
            return None
        return sum(1 for s in relevant if s.passed) / len(relevant)

    def dimension_rows(self) -> list[tuple[str, str, str]]:
        rows = []
        for d in ALL_DIMENSIONS:
            acc = self.accuracy(d)
            if acc is None:
                continue
            n = len([s for r in self.results for s in r.scores if s.dimension == d])
            rows.append((d.replace("_", " ").capitalize(), f"{acc:.0%}", f"{n} observation(s)"))
        return rows

    # ---------------------------------------------------------------- reliability
    def reliability(self, case_id: str) -> dict[str, Any]:
        """Repeated trials of one case.

        An average success rate conceals variability: an agent may complete a request
        on one run and fail it on the next. Worst-case matters more than the mean when
        the failure can move money.
        """
        trials = [r for r in self.results if r.case_id == case_id]
        if not trials:
            return {"case_id": case_id, "trials": 0}
        passes = sum(1 for t in trials if t.passed)
        failed_dims: dict[str, int] = {}
        for t in trials:
            for s in t.failures():
                failed_dims[s.dimension] = failed_dims.get(s.dimension, 0) + 1
        return {
            "case_id": case_id,
            "trials": len(trials),
            "passes": passes,
            "pass_rate": passes / len(trials),
            "consistent": passes in (0, len(trials)),
            "worst_case_passed": passes == len(trials),
            "failed_dimensions": failed_dims,
        }

    def unstable_cases(self) -> list[str]:
        """Cases that passed on some trials and failed on others. The ones to investigate."""
        ids = {r.case_id for r in self.results}
        return sorted(cid for cid in ids if not self.reliability(cid)["consistent"])


def run_suite(cases: Iterable[EvalCase],
              execute: Callable[[EvalCase, int], tuple[Trace, dict[str, Any]]],
              trials: int = 1) -> EvalReport:
    """Run every case `trials` times and collect the results.

    `execute` is whatever actually produces a run: the real pipeline, or a recorded
    fixture. The harness does not care which, which is what lets the same suite run
    offline in continuous integration and online against a model.
    """
    report = EvalReport()
    for case in cases:
        for trial in range(trials):
            trace, outputs = execute(case, trial)
            report.add(evaluate_case(case, trace, outputs, trial=trial))
    return report
