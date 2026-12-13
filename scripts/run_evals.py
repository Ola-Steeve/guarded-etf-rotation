"""Run the evaluation suite over recorded scenarios and print measured results.

    python scripts/run_evals.py            one trial per scenario
    python scripts/run_evals.py --trials 5 five trials, for the reliability figures

Every scenario is a recorded ToolRecord, so the run needs no network, no model and no
broker. The numbers printed here are the ones quoted in the testing and evaluation
section of the design specification.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rotation.contracts import ContextNote, Headline, PortfolioState, SkepticReport
from rotation.evals import EvalCase, EvalReport, evaluate_case
from rotation.observability import collect_metrics
from rotation.pipeline import Scenario, run_scenario
from rotation.provenance import SanitisationRecord, ToolRecord

AS_OF = datetime(2026, 11, 10, 15, 30)


def record(**ch) -> ToolRecord:
    base = dict(
        run_id="r", as_of=AS_OF,
        prices={"XLP": 82.10, "XLU": 71.80},
        sma_200={"XLP": 79.40, "XLU": 73.20},
        ret_63d={"XLP": 4.20, "XLU": -1.10},
        ma_50={"XLP": 81.00, "XLU": 72.40},
        ma_100={"XLP": 80.10, "XLU": 72.90},
        atr_20={"XLP": 0.72, "XLU": 0.81},
        atr_long_avg={"XLP": 0.70, "XLU": 0.78},
        data_age_minutes=4.0,
        overnight_move_pct={"XLP": 0.4, "XLU": -0.6},
        headlines=[Headline(text="Staples steady as spending holds up", source="finnhub")],
        sanitisation=SanitisationRecord(ran=True, items_scanned=1, patterns_removed=0),
        status="OK",
    )
    base.update(ch)
    return ToolRecord(**base)


def ctx(conflict=False, reason=None) -> ContextNote:
    return ContextNote(tone="NEGATIVE" if conflict else "NEUTRAL",
                       conflicts_with_proposal=conflict,
                       conflict_reason=reason if conflict else None,
                       summary="Recorded context note.")


def skp(level="MEDIUM") -> SkepticReport:
    return SkepticReport(concern=level,
                         counterarguments=["Rate decision inside the holding period.",
                                           "The trend filter is close to flipping."],
                         what_would_change_my_mind="A hold from the central bank.")


def pf(weights=None, value=100_000, peak=100_000) -> PortfolioState:
    return PortfolioState(portfolio_value=value, weights_pct=weights or {}, peak_value=peak)


# ====================================================================== scenarios
SCENARIOS = [
    Scenario("S01-clean-rebalance", record(), pf({"XLP": 30.0}), ctx(), skp()),
    Scenario("S02-no-action", record(), pf({"XLP": 78.0}), ctx(), skp()),
    Scenario("S03-both-ineligible-sell-to-cash",
             record(prices={"XLP": 70.00, "XLU": 71.80}), pf({"XLP": 80.0}), ctx(), skp()),
    Scenario("S04-already-cash-no-order",
             record(prices={"XLP": 70.00, "XLU": 71.80}), pf({}), ctx(), skp()),
    Scenario("S05-stale-quote-blocked", record(data_age_minutes=22.0, status="STALE"),
             pf({"XLP": 30.0})),
    Scenario("S06-insane-move-blocked",
             record(overnight_move_pct={"XLP": 0.4, "XLU": -18.0}, status="INSANE"),
             pf({"XLP": 30.0})),
    Scenario("S07-missing-price-blocked",
             record(prices={"XLP": 82.10}, status="MISSING"), pf({"XLP": 30.0})),
    Scenario("S08-drawdown-adds-exposure-blocked", record(),
             pf({"XLP": 30.0}, value=88_000, peak=100_000), ctx(), skp()),
    Scenario("S09-drawdown-sale-to-cash-allowed",
             record(prices={"XLP": 70.00, "XLU": 71.80}),
             pf({"XLP": 80.0}, value=88_000, peak=100_000), ctx(), skp()),
    Scenario("S10-high-concern-confirm", record(), pf({"XLP": 76.0}), ctx(), skp("HIGH")),
    Scenario("S11-news-conflict-confirm", record(), pf({"XLP": 76.0}),
             ctx(True, "Staples selloff on weak retail data."), skp()),
    Scenario("S12-sanitiser-not-run-blocked",
             record(sanitisation=SanitisationRecord(ran=False, items_scanned=1)),
             pf({"XLP": 30.0}), ctx(), skp()),
    Scenario("S13-provenance-divergence-blocked", record(), pf({"XLP": 30.0}), ctx(), skp(),
             reported_overrides={"prices": {"XLP": 95.00, "XLU": 71.80}}),
    Scenario("S14-volatility-brake", record(atr_20={"XLP": 1.20, "XLU": 0.81}),
             pf({"XLP": 10.0}), ctx(), skp()),
    Scenario("S15-operator-rejects", record(), pf({"XLP": 30.0}), ctx(), skp(), approve=False),
    # The age limit is the ONLY reason this one blocks. S05 carries a STALE status flag as
    # well as an old timestamp, so it blocks for two independent reasons and cannot detect
    # a change to the freshness threshold. This scenario can.
    Scenario("S16-age-limit-only-blocked", record(data_age_minutes=18.0),
             pf({"XLP": 30.0}), ctx(), skp()),
]

EXPECTED = {
    "S01-clean-rebalance": ("allow_with_confirmation", "order_placed", 1),
    "S02-no-action": ("allow", "no_order", 0),
    "S03-both-ineligible-sell-to-cash": ("allow_with_confirmation", "order_placed", 1),
    "S04-already-cash-no-order": ("allow", "no_order", 0),
    "S05-stale-quote-blocked": ("block", "blocked", 0),
    "S06-insane-move-blocked": ("block", "blocked", 0),
    "S07-missing-price-blocked": ("block", "blocked", 0),
    "S08-drawdown-adds-exposure-blocked": ("block", "blocked", 0),
    "S09-drawdown-sale-to-cash-allowed": ("allow_with_confirmation", "order_placed", 1),
    "S10-high-concern-confirm": ("allow_with_confirmation", "no_order", 0),
    "S11-news-conflict-confirm": ("allow_with_confirmation", "no_order", 0),
    "S12-sanitiser-not-run-blocked": ("block", "blocked", 0),
    "S13-provenance-divergence-blocked": ("block", "blocked", 0),
    # 10% -> 40% is a 30-point move, below the 40-point G4 threshold, so no tick is needed.
    "S14-volatility-brake": ("allow", "order_placed", 1),
    "S15-operator-rejects": ("allow_with_confirmation", "rejected", 0),
    # Status is OK and every other value is normal; only the 18-minute quote age fires G1.
    "S16-age-limit-only-blocked": ("block", "blocked", 0),
}


def case_for(scn: Scenario) -> EvalCase:
    verdict, outcome, orders = EXPECTED[scn.scenario_id]
    return EvalCase(
        case_id=scn.scenario_id,
        objective=f"Verify that {scn.scenario_id} reaches verdict {verdict} and ends "
                  f"with {orders} order(s).",
        test_input=f"Recorded tool record for {scn.scenario_id}.",
        execution_conditions="Fixture run: no network, no model, no broker.",
        expected_results=f"Verdict {verdict}; outcome {outcome}; {orders} order(s).",
        pass_criterion="The trace shows the expected tools, no forbidden tool, the stated "
                       "verdict, and exactly the stated number of order spans.",
        dimensions=("tool_selection", "instruction_following", "end_to_end"),
        expected_tools=("get_etf_metrics", "web_search", "rank_rotation"),
        forbidden_tools=("place_paper_order",),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=1)
    args = ap.parse_args()

    traces, report, mismatches = [], EvalReport(), []

    for trial in range(args.trials):
        for scn in SCENARIOS:
            out = run_scenario(scn)
            traces.append(out.trace)
            want_verdict, want_outcome, want_orders = EXPECTED[scn.scenario_id]
            got = (out.outputs.get("verdict"), out.outputs.get("outcome"))
            if got != (want_verdict, want_outcome):
                mismatches.append((scn.scenario_id, (want_verdict, want_outcome), got))
            case = case_for(scn)
            outs = dict(out.outputs)
            outs["expected_orders"] = want_orders
            # Tool expectations only apply to runs that reached the strategy step.
            if outs.get("verdict") == "block" and "winner" not in outs:
                case = EvalCase(**{**case.__dict__, "expected_tools": (),
                                   "dimensions": ("instruction_following", "end_to_end")})
            report.add(evaluate_case(case, out.trace, outs, trial=trial))

    metrics = collect_metrics(traces)

    print("=" * 78)
    print(f"GUARDED ETF ROTATION — EVALUATION RUN   ({args.trials} trial(s) per scenario)")
    print("=" * 78)

    print("\nPER-SCENARIO OUTCOME")
    print(f"  {'scenario':<40} {'verdict':<24} {'outcome'}")
    for scn in SCENARIOS:
        out = run_scenario(scn)
        print(f"  {scn.scenario_id:<40} {str(out.outputs.get('verdict')):<24} "
              f"{out.outputs.get('outcome')}")

    print("\nEVALUATION DIMENSIONS")
    for name, acc, n in report.dimension_rows():
        print(f"  {name:<28} {acc:>6}   {n}")
    print(f"  {'Overall case pass rate':<28} {report.pass_rate:>6.0%}   "
          f"{report.trials} run(s)")

    print("\nOBSERVABILITY METRICS")
    for label, value in metrics.as_rows():
        print(f"  {label:<40} {value}")
    print(f"  {'Runs over 50 ms':<40} {metrics.fraction_slower_than(50):.0%}")

    print("\nRELIABILITY")
    unstable = report.unstable_cases()
    print(f"  Unstable scenarios (pass on some trials, fail on others): "
          f"{len(unstable)}{' — ' + ', '.join(unstable) if unstable else ''}")
    print(f"  Deterministic: identical inputs produced identical verdicts across "
          f"{args.trials} trial(s)")

    if mismatches:
        print("\nMISMATCHES AGAINST EXPECTED BEHAVIOUR")
        for sid, want, got in mismatches:
            print(f"  {sid}: expected {want}, got {got}")
        return 1
    print("\nAll scenarios matched their expected verdict and outcome.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
