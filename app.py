"""Operator console — the human-in-the-loop screen for Guarded ETF Rotation.

This is the interface drawn as Figure 2 of the design specification. It is a thin shell:
every decision shown here is produced by the same functions the test suite covers —
build_snapshot(), rank_rotation(), evaluate() and recheck_before_order(). The console
renders their output and collects the operator's answer. It decides nothing itself.

    streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from rotation.guardrails import (                                    # noqa: E402
    ApprovedProposal, evaluate, recheck_before_order, trade_size_pct,
)
from rotation.provenance import build_snapshot                       # noqa: E402
from rotation.rules import RuleInputError, rank_rotation             # noqa: E402
import run_evals as scen                                             # noqa: E402

st.set_page_config(page_title="Guarded ETF Rotation — Operator Console",
                   page_icon="▣", layout="wide")

# ────────────────────────────────────────────────────────────────────── styling
st.markdown("""
<style>
#MainMenu, footer, header {visibility: hidden;}
.block-container {padding: 1.4rem 2.2rem 3rem; max-width: 1280px;}
html, body, [class*="css"] {
  font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  color: #141414;
}
.masthead {border-bottom: 2px solid #141414; padding-bottom: .7rem; margin-bottom: 1.1rem;
  display: flex; justify-content: space-between; align-items: flex-end;}
.masthead .name {font-size: 1.32rem; font-weight: 700; letter-spacing: -.01em;}
.masthead .sub {font-size: .76rem; color: #6e6e6e; letter-spacing: .13em;
  text-transform: uppercase; margin-top: .18rem;}
.masthead .run {font-family: ui-monospace, Consolas, monospace; font-size: .78rem; color: #6e6e6e;
  text-align: right; line-height: 1.5;}

.verdict {padding: .85rem 1.15rem; margin: 0 0 1.1rem; border: 1.5px solid #141414;
  display: flex; align-items: baseline; gap: 1rem;}
.verdict .tag {font-size: 1.05rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase;}
.verdict .why {font-size: .87rem;}
.v-block {background: #141414; color: #fff; border-color: #141414;}
.v-block .why {color: #c9c9c9;}
.v-confirm {background: #ededed;}
.v-allow {background: #fff;}

.panel {border: 1px solid #d6d6d6; padding: .9rem 1.05rem; height: 100%;}
.panel h4 {font-size: .68rem; letter-spacing: .14em; text-transform: uppercase;
  color: #6e6e6e; margin: 0 0 .6rem; font-weight: 700;}
.kv {display: flex; justify-content: space-between; padding: .26rem 0;
  border-bottom: 1px solid #f0f0f0; font-size: .87rem;}
.kv:last-child {border-bottom: 0;}
.kv .k {color: #4a4a4a;}
.kv .v {font-family: ui-monospace, Consolas, monospace; font-weight: 600;}
.big {font-size: 1.6rem; font-weight: 700; letter-spacing: -.02em; margin: .1rem 0 .15rem;}
.muted {color: #6e6e6e; font-size: .82rem;}

.strip {display: flex; gap: .3rem; margin: 0 0 1.1rem; flex-wrap: wrap;}
.step {flex: 1; min-width: 92px; border: 1px solid #d6d6d6; padding: .4rem .5rem; font-size: .7rem;}
.step .n {font-family: ui-monospace, Consolas, monospace; color: #9a9a9a; font-size: .62rem;}
.step .l {font-weight: 600; margin-top: .1rem;}
.step.done {background: #141414; color: #fff; border-color: #141414;}
.step.done .n {color: #9a9a9a;}
.step.skip {background: #fafafa; color: #b0b0b0;}

table.cons {width: 100%; border-collapse: collapse; font-size: .84rem;}
table.cons th {text-align: left; font-size: .66rem; letter-spacing: .12em; text-transform: uppercase;
  color: #6e6e6e; border-bottom: 1.5px solid #141414; padding: .4rem .5rem;}
table.cons td {padding: .42rem .5rem; border-bottom: 1px solid #f0f0f0;}
table.cons td.id, table.cons td.num {font-family: ui-monospace, Consolas, monospace;}
table.cons tr.fired td {background: #f5f5f5; font-weight: 600;}
table.cons tr.blocked td {background: #141414; color: #fff;}
.sechead {font-size: .68rem; letter-spacing: .14em; text-transform: uppercase;
  color: #6e6e6e; font-weight: 700; border-top: 1.5px solid #141414; padding-top: .7rem;
  margin: .4rem 0 .6rem;}
.pill {display: inline-block; border: 1px solid currentColor; padding: 0 .4rem;
  font-size: .64rem; letter-spacing: .08em; text-transform: uppercase;}
.stButton > button {border-radius: 0; border: 1.5px solid #141414; font-weight: 600;
  letter-spacing: .03em; padding: .45rem 1.3rem; background: #fff; color: #141414;}
.stButton > button[kind="primary"] {background: #141414; color: #fff; border-color: #141414;}
.stButton > button[kind="primary"]:hover {background: #000; color: #fff;}
.stButton > button:hover {border-color: #000; color: #000;}
.stButton > button:disabled {border-color: #c9c9c9; color: #b0b0b0; background: #fafafa;}
</style>
""", unsafe_allow_html=True)


# ────────────────────────────────────────────────────────────────────── helpers
def panel(title, rows_html):
    st.markdown(f'<div class="panel"><h4>{title}</h4>{rows_html}</div>', unsafe_allow_html=True)


def kv(k, v):
    return f'<div class="kv"><span class="k">{k}</span><span class="v">{v}</span></div>'


def run_cycle(s):
    """Run the deterministic half of one daily cycle, stopping at the human step."""
    snapshot = build_snapshot(s.record)
    reported = snapshot.model_copy(update=s.reported_overrides) if s.reported_overrides else snapshot
    logged = ["data_news"]
    proposal = None
    if snapshot.status == "OK":
        try:
            proposal = rank_rotation(snapshot, s.portfolio)
            logged.append("strategy")
        except RuleInputError:
            proposal = None
    if proposal is not None and s.context is not None:
        logged.append("sentiment_context")
    if proposal is not None and s.skeptic is not None:
        logged.append("skeptic")
    verdict = evaluate(
        snapshot=snapshot, proposal=proposal,
        context=s.context if proposal is not None else None,
        skeptic=s.skeptic if proposal is not None else None,
        portfolio=s.portfolio, logged_steps=logged,
        tool_record=s.record, reported_snapshot=reported)
    return snapshot, proposal, verdict, logged


# ────────────────────────────────────────────────────────────────────── sidebar
st.sidebar.markdown("### Recorded trading days")
st.sidebar.caption("Each one is a complete morning, replayed through the real rule and "
                   "constraint code.")
names = [s.scenario_id for s in scen.SCENARIOS]
choice = st.sidebar.selectbox("Scenario", names, label_visibility="collapsed")
if st.sidebar.button("Run the morning cycle", type="primary", use_container_width=True):
    st.session_state.clear()
    st.session_state.ran = choice
if st.session_state.get("ran") and st.session_state.ran != choice:
    st.session_state.clear()

st.sidebar.markdown("---")
st.sidebar.caption("Nothing here reaches a market. The order step is recorded, never sent.")

scenario = next(s for s in scen.SCENARIOS if s.scenario_id == choice)
snapshot, proposal, verdict, logged = run_cycle(scenario)
decided = st.session_state.get("decided")

# ────────────────────────────────────────────────────────────────────── masthead
st.markdown(f"""
<div class="masthead">
  <div><div class="name">Guarded ETF Rotation</div>
       <div class="sub">Operator console</div></div>
  <div class="run">{scenario.scenario_id}<br>as of {snapshot.as_of:%Y-%m-%d %H:%M} &middot; status {snapshot.status}</div>
</div>""", unsafe_allow_html=True)

# ────────────────────────────────────────────────────────────────────── pipeline strip
order_placed = decided == "APPROVED" and st.session_state.get("recheck") == "authorized" \
    and proposal is not None and proposal.action != "NO_ACTION"
steps = [
    ("F1·F2", "Data & news", True),
    ("F3", "Strategy", proposal is not None),
    ("F4·F5", "Context & skeptic", proposal is not None and scenario.context is not None),
    ("F6", "Constraints", True),
    ("F7", "Human", decided is not None),
    ("F8", "Re-check", st.session_state.get("recheck") is not None),
    ("—", "Order", order_placed),
]
strip = "".join(
    f'<div class="step {"done" if ok else "skip"}"><div class="n">{n}</div>'
    f'<div class="l">{label}</div></div>' for n, label, ok in steps)
st.markdown(f'<div class="strip">{strip}</div>', unsafe_allow_html=True)

# ────────────────────────────────────────────────────────────────────── verdict
blocking = [r for r in verdict.fired if r.level == "block"]
to_ack = [r for r in verdict.fired if r.level == "confirm"]
if verdict.decision == "block":
    cls, tag = "v-block", "Blocked"
    why = "The run is refused. " + "; ".join(r.message or r.name for r in blocking[:2]) + "."
elif verdict.decision == "allow_with_confirmation":
    cls, tag = "v-confirm", "Confirmation required"
    why = f"{len(to_ack)} constraint(s) fired and must be acknowledged individually before this can proceed."
else:
    cls, tag = "v-allow", "Authorised"
    why = "No constraint fired. The proposal may be approved."
st.markdown(f'<div class="verdict {cls}"><span class="tag">{tag}</span>'
            f'<span class="why">{why}</span></div>', unsafe_allow_html=True)

# ────────────────────────────────────────────────────────────────────── proposal + market
c1, c2, c3 = st.columns([1.15, 1, 1])
with c1:
    if proposal is None:
        body = ('<div class="big">No proposal</div><div class="muted">The snapshot did not '
                'pass validation, so the strategy step never ran.</div>')
    else:
        verb = {"BUY": "Rotate into", "SELL": "Reduce", "NO_ACTION": "Hold"}.get(
            proposal.action, proposal.action)
        body = (f'<div class="big">{verb} {proposal.winner or "cash"}</div>'
                + kv("Action", proposal.action)
                + kv("Target weight", f"{proposal.target_weight_pct:.0f}%")
                + kv("Trade size", f"{trade_size_pct(proposal, scenario.portfolio, tuple(scenario.record.prices)):.0f} pts"))
    panel("Proposal", body)
with c2:
    rows = "".join(kv(t, f"{p:,.2f}") for t, p in snapshot.prices.items())
    rows += kv("Quote age", f"{snapshot.data_age_minutes:.1f} min")
    rows += kv("Status", snapshot.status)
    panel("Market snapshot", rows)
with c3:
    held = ", ".join(f"{t} {w:.0f}%" for t, w in scenario.portfolio.weights_pct.items()) or "cash"
    rows = kv("Held", held) + kv("Value", f"{scenario.portfolio.portfolio_value:,.0f}")
    if scenario.portfolio.peak_value:
        dd = (1 - scenario.portfolio.portfolio_value / scenario.portfolio.peak_value) * 100
        rows += kv("Drawdown", f"{dd:.1f}%")
    panel("Portfolio", rows)

st.write("")

# ────────────────────────────────────────────────────────────────────── constraints
st.markdown('<div class="panel"><h4>Constraint check — F6</h4>', unsafe_allow_html=True)
rows = []
for r in verdict.results:
    cls = "blocked" if (r.fired and r.level == "block") else ("fired" if r.fired else "")
    state = "FIRED" if r.fired else "pass"
    rows.append(f'<tr class="{cls}"><td class="id">{r.id}</td><td>{r.name}</td>'
                f'<td><span class="pill">{r.level}</span></td><td>{state}</td>'
                f'<td class="num">{r.measured}</td><td class="num">{r.limit}</td></tr>')
st.markdown('<table class="cons"><tr><th>ID</th><th>Constraint</th><th>Level</th>'
            '<th>Result</th><th>Measured</th><th>Limit</th></tr>'
            + "".join(rows) + "</table></div>", unsafe_allow_html=True)
st.write("")

# ────────────────────────────────────────────────────────────────────── judgement
if proposal is not None and scenario.context is not None:
    c1, c2 = st.columns(2)
    with c1:
        n = scenario.context
        panel("Sentiment &amp; context — A3",
              kv("Tone", n.tone) + kv("Conflicts", "yes" if n.conflicts_with_proposal else "no")
              + (f'<div class="muted" style="margin-top:.5rem">{n.conflict_reason or n.summary}</div>'))
    with c2:
        k = scenario.skeptic
        if k:
            args = "".join(f'<div class="muted" style="margin-top:.35rem">— {a}</div>'
                           for a in k.counterarguments[:2])
            panel("Skeptic — A4", kv("Concern", k.concern) + args)
    st.write("")

# ────────────────────────────────────────────────────────────────────── decision
if verdict.decision == "block":
    st.markdown('<div class="panel"><h4>Decision</h4>'
                '<div class="muted">No action is available. A block cannot be acknowledged '
                'or overridden, and no order control is offered.</div></div>',
                unsafe_allow_html=True)

elif decided is None:
    st.markdown('<div class="sechead">Decision — F7</div>', unsafe_allow_html=True)
    acked = []
    if to_ack:
        st.caption("Each constraint is acknowledged separately. There is no single control "
                   "that clears them all.")
        for r in to_ack:
            if st.checkbox(f"**{r.id} — {r.name}.** {r.measured}; {r.limit}.",
                           key=f"ack_{r.id}"):
                acked.append(r.id)
    ready = len(acked) == len(to_ack)
    b1, b2, _ = st.columns([1, 1, 4])
    if b1.button("Approve", type="primary", disabled=not ready, use_container_width=True):
        st.session_state.decided = "APPROVED"
        st.session_state.acks = acked
        st.rerun()
    if b2.button("Reject", use_container_width=True):
        st.session_state.decided = "REJECTED"
        st.rerun()
    if to_ack and not ready:
        st.caption(f"{len(to_ack) - len(acked)} acknowledgement(s) outstanding.")

else:
    if decided == "REJECTED":
        st.markdown('<div class="panel"><h4>Outcome</h4><div class="big">Rejected</div>'
                    '<div class="muted">The operator declined. The decision is recorded and '
                    'no order was prepared.</div></div>', unsafe_allow_html=True)
    else:
        tickers = tuple(scenario.record.prices)
        approved = ApprovedProposal(
            run_id=scenario.scenario_id, winner=proposal.winner,
            target_weight_pct=proposal.target_weight_pct, action=proposal.action,
            trade_size_pct=trade_size_pct(proposal, scenario.portfolio, tickers),
            acknowledged=st.session_state.get("acks", []))
        re_v = recheck_before_order(snapshot, approved, proposal, scenario.portfolio)
        st.session_state.recheck = re_v.decision
        placed = re_v.decision == "authorized" and proposal.action != "NO_ACTION"
        if placed:
            head, note = "Order placed", (
                "The constraints were evaluated a second time against current facts and "
                "nothing had changed. One order was recorded — no broker was contacted.")
        elif re_v.decision == "authorized":
            head, note = "No order", ("Authorised, but the proposal was NO_ACTION — the "
                                      "target is already within the rebalance threshold.")
        else:
            head, note = "Held at re-check", (
                f"The second evaluation returned {re_v.decision}. Something changed between "
                "approval and submission, so the order was not sent.")
        st.markdown(f'<div class="panel"><h4>Outcome — F8</h4><div class="big">{head}</div>'
                    f'<div class="muted">{note}</div>'
                    + kv("Approval", "APPROVED")
                    + kv("Acknowledged", ", ".join(st.session_state.get("acks", [])) or "none")
                    + kv("Re-check", re_v.decision)
                    + kv("Orders recorded", "1" if placed else "0")
                    + "</div>", unsafe_allow_html=True)
    if st.button("Start another day"):
        st.session_state.clear()
        st.rerun()
