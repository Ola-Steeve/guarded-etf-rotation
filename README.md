# Guarded ETF Rotation

INSE 691, Group 4. Olaoluwa Stephen Ekundayo (40322849), Azad Derakhshan (40270379).

The deterministic core of the system, with the Module 7 testing, evaluation and
observability layers. Everything here runs offline: no API key, no network, no broker.

## Layout

| File | What it is |
|---|---|
| `rotation/contracts.py` | The typed objects of Section 4 of the design spec |
| `rotation/rules.py` | `rank_rotation()` — strategy rules 1–5, with a stated tool contract |
| `rotation/guardrails.py` | The constraint checker, G1–G11 |
| `rotation/provenance.py` | The tool record and the comparison behind G10 |
| `rotation/observability.py` | Logs, metrics and traces |
| `rotation/evals.py` | The evaluation harness: seven dimensions, rubric, reliability |
| `rotation/pipeline.py` | The traced deterministic daily cycle |
| `scripts/run_evals.py` | Runs 15 recorded scenarios and prints measured results |

## Run it

```
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS or Linux
source .venv/bin/activate

pip install -r requirements.txt

python -m pytest -q                     # 147 tests, all offline, under a second
python scripts/run_evals.py --trials 5  # the measured evaluation run
```

## Module 7 coverage

| Level | Status | Where |
|---|---|---|
| Tool unit test | 34 tests | `tests/test_rules.py` |
| Tool integration test | Not built — tools need a live provider | — |
| Agent workflow test | 82 tests + 15 traced scenarios | `tests/test_guardrails.py`, `tests/test_provenance.py`, `scripts/run_evals.py` |
| Model behaviour evaluation | Harness built, awaiting the ported agents | `rotation/evals.py` |
| End-to-end / field evaluation | Deterministic half measured | `rotation/pipeline.py` |

The three observability signals each answer the question they are meant to:
a **log** says what error a tool returned, a **metric** says what fraction of runs
exceeded a budget, a **trace** says where a run stopped and what preceded it.

## Test counts

| File | Tests |
|---|---|
| `test_rules.py` | 34 |
| `test_guardrails.py` | 44 |
| `test_provenance.py` | 18 |
| `test_observability.py` | 20 |
| `test_evals.py` | 31 |
| **Total** | **147** |

## Requirements

Python 3.11 or newer. Two packages, listed in `requirements.txt`. No API key, no network,
no market data subscription, no broker account. Developed and measured on Python 3.13.17
with Pydantic 2.13.5 and pytest 9.2.0.

## Running one component, or one case

```
python -m pytest tests/test_guardrails.py -v
python -m pytest "tests/test_rules.py::test_R12_rule_2_tie_boundary_is_four_decimal_places" -v
```

Every case named in the Testing and Evaluation Report exists as a named test function
here, so any row of any table in that report can be run on its own.

## Reading a failure

`run_evals.py` exits 0 when every scenario matched its expected verdict and outcome, and
1 after printing a mismatch table when any did not. For a failing run, the trace is the
instrument: `Trace.first_failure()` gives the span where the run stopped,
`Trace.path_to()` the chain of parents that led to it, and `Trace.failure_report()`
prints both as one line.

## Adding a scenario

Add one `Scenario` entry and one `EXPECTED` entry at the top of `scripts/run_evals.py`.
Nothing else in the harness needs to change.
