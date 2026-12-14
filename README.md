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
git clone https://github.com/Ola-Steeve/guarded-etf-rotation.git
cd guarded-etf-rotation
python -m venv .venv
```

Then install and run. Note that the interpreter is called **by path** rather than
activating the virtual environment first:

```
# Windows - PowerShell or cmd
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\run_evals.py --trials 5

# Windows - Git Bash
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe scripts/run_evals.py --trials 5

# macOS or Linux
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python scripts/run_evals.py --trials 5
```

`activate` is deliberately not used. Activation edits the shell's PATH, so it follows the
terminal rather than the folder: if another project's environment is already active, or a
new terminal is opened, `python -m pytest` silently runs against the wrong interpreter —
or reports `pytest: command not found`. Calling the interpreter by path removes the
question entirely, and is the same command in every shell.

## The operator console

```
.venv/Scripts/python.exe -m streamlit run app.py     # Windows
.venv/bin/python -m streamlit run app.py             # macOS or Linux
```

Opens at http://localhost:8501. Pick a recorded trading day in the sidebar and the console
runs that morning's cycle: the proposal, the market snapshot, every constraint with the
value it measured and the limit it was measured against, and the operator's decision.

Where the verdict is `allow_with_confirmation`, each fired constraint has to be
acknowledged separately before Approve becomes available — there is no single control
that clears them all. Where it is `block`, no approval control is offered at all.
Approving runs the constraints a second time before the order is recorded.

The console decides nothing itself. It calls `build_snapshot()`, `rank_rotation()`,
`evaluate()` and `recheck_before_order()` — the same functions the test suite covers —
and renders what they return. No order is sent to any broker.

## Expected output

```
147 passed in 0.16s
```

and, from the evaluation run:

```
All scenarios matched their expected verdict and outcome.
```

`run_evals.py` exits 0 on success and 1 after printing a mismatch table, so it can be run
in an automated check without reading its output.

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
no market data subscription, no broker account. Developed and measured on Python 3.13.17 with
Pydantic 2.13.5 and pytest 9.2.0, and independently reproduced on Windows with Python
3.14.6, Pydantic 2.14.4 and pytest 9.2.0.

## Running one component, or one case

```
.venv/Scripts/python.exe -m pytest tests/test_guardrails.py -v
.venv/Scripts/python.exe -m pytest "tests/test_rules.py::test_R12_rule_2_tie_boundary_is_four_decimal_places" -v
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
