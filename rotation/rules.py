"""rank_rotation() — the strategy tool. Module 7, level 1: a tool unit under test.

This is the tool the Strategy Agent (A2) calls. Every number in a trade proposal is
produced here, in Python. The agent receives the finished numbers and writes the
rationale; it never computes one itself.

TOOL CONTRACT
-------------
Accepted arguments  snapshot: MarketSnapshot (authoritative, built from the tool record)
                    portfolio: PortfolioState (read from storage, never from a model)
                    tickers:   the instruments to consider, default ("XLP", "XLU")
                    limits:    RuleLimits, the published thresholds

Preconditions       snapshot.status == "OK". A snapshot in any other status means the
                    facts are not trustworthy and no proposal may be derived from it;
                    the function raises rather than returning a proposal.

Response schema     TradeProposal (see contracts.py). Always fully populated.

Side effects        None. The function is pure: it reads its arguments and returns a
                    value. It touches no database, no network and no global state.

Error semantics     RuleInputError for a precondition violation or an indicator that is
                    missing or not a finite number. The function never substitutes a
                    default for a missing input, because a silently defaulted indicator
                    is how a wrong trade gets proposed with full confidence.

Authorization       None required. The function proposes; it cannot act. Permission to
                    act is decided by the guardrail checker and the human operator.

Idempotency         Total. The same arguments always produce the same proposal, which is
                    what makes a past run reconstructable (NFR8).

THE FIVE RULES
--------------
1  Trend filter        a fund is eligible only if price > its 200-day SMA
2  Strength contest    among eligible funds, the higher 63-day return wins
3  Position sizing     MA50 > MA100 -> 80% target, otherwise 40%
4  Volatility brake    ATR20 > 1.5 x the 100-day average of ATR20 -> halve the target
5  Rebalance threshold trade only if the target moves > 5 points or the winner changes
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional

from .contracts import TICKERS, MarketSnapshot, PortfolioState, TradeProposal


class RuleInputError(ValueError):
    """An input the rules depend on is missing, non-finite, or not trustworthy."""


@dataclass(frozen=True)
class RuleLimits:
    """The published thresholds for rules 1 to 5. One place, so a change is visible."""
    full_position_pct: float = 80.0      # Rule 3, when MA50 > MA100
    reduced_position_pct: float = 40.0   # Rule 3, otherwise
    volatility_multiple: float = 1.5     # Rule 4
    volatility_brake_factor: float = 0.5  # Rule 4, halve
    rebalance_threshold_pct: float = 5.0  # Rule 5
    tie_decimals: int = 4                 # Rule 2, equality precision for the tie rule


DEFAULT_RULE_LIMITS = RuleLimits()
_EPS = 1e-9


def _finite(value, field: str, ticker: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise RuleInputError(f"{field} for {ticker} is missing or not a finite number: {value!r}")
    return float(value)


def _current_winner(portfolio: PortfolioState, tickers: Iterable[str]) -> Optional[str]:
    """Which fund is currently held, if any. The largest non-zero weight wins."""
    held = [(portfolio.weights_pct.get(t, 0.0), t) for t in tickers]
    held = [(w, t) for w, t in held if w > _EPS]
    if not held:
        return None
    return max(held)[1]


# ====================================================================== the rules
def rule_1_trend_filter(snapshot: MarketSnapshot, tickers: Iterable[str]) -> dict[str, bool]:
    """A fund below its long-term trend is not a candidate, whatever else is true about it."""
    out = {}
    for t in tickers:
        price = _finite(snapshot.prices.get(t), "price", t)
        sma = _finite(snapshot.sma_200.get(t), "sma_200", t)
        out[t] = price > sma
    return out


def rule_2_strength_contest(snapshot: MarketSnapshot, eligible: dict[str, bool],
                            current: Optional[str], limits: RuleLimits) -> Optional[str]:
    """Among eligible funds, the higher 63-day return wins.

    A tie at the stated precision keeps the fund currently held, and holds cash if
    nothing is held. Without this rule a dead heat would flip the position on noise.
    """
    runners = [t for t, ok in eligible.items() if ok]
    if not runners:
        return None
    returns = {t: round(_finite(snapshot.ret_63d.get(t), "ret_63d", t), limits.tie_decimals)
               for t in runners}
    best = max(returns.values())
    leaders = [t for t, r in returns.items() if r == best]
    if len(leaders) == 1:
        return leaders[0]
    return current if current in leaders else None


def rule_3_position_sizing(snapshot: MarketSnapshot, winner: str,
                           limits: RuleLimits) -> tuple[float, bool]:
    """Returns (target weight, whether the short average is above the long one)."""
    ma50 = _finite(snapshot.ma_50.get(winner), "ma_50", winner)
    ma100 = _finite(snapshot.ma_100.get(winner), "ma_100", winner)
    strong = ma50 > ma100
    return (limits.full_position_pct if strong else limits.reduced_position_pct), strong


def rule_4_volatility_brake(snapshot: MarketSnapshot, winner: str, target: float,
                            limits: RuleLimits) -> tuple[float, bool]:
    """A fund moving unusually violently gets a smaller position, not a larger one."""
    atr = _finite(snapshot.atr_20.get(winner), "atr_20", winner)
    long_avg = _finite(snapshot.atr_long_avg.get(winner), "atr_long_avg", winner)
    if long_avg <= 0:
        raise RuleInputError(f"atr_long_avg for {winner} must be positive, got {long_avg}")
    braked = atr > limits.volatility_multiple * long_avg
    return (target * limits.volatility_brake_factor if braked else target), braked


def rule_5_rebalance_threshold(target: float, winner: Optional[str], current: Optional[str],
                               portfolio: PortfolioState, limits: RuleLimits) -> tuple[str, float]:
    """Decide whether the move is worth making. Returns (action, measured gap in points)."""
    current_weight = portfolio.weights_pct.get(winner, 0.0) if winner else 0.0
    gap = abs(target - current_weight)
    winner_changed = winner != current

    if winner is None:
        # The proposal is to hold cash. Selling an existing position is a real order;
        # holding cash when already in cash is not.
        return ("SELL" if current is not None else "NO_ACTION"), gap
    if winner_changed:
        return "BUY" if current is None else "REBALANCE", gap
    if gap > limits.rebalance_threshold_pct + _EPS:
        return "REBALANCE", gap
    return "NO_ACTION", gap


# ====================================================================== the tool
def rank_rotation(
    snapshot: MarketSnapshot,
    portfolio: PortfolioState,
    tickers: Iterable[str] = TICKERS,
    limits: RuleLimits = DEFAULT_RULE_LIMITS,
) -> TradeProposal:
    """Apply rules 1 to 5 and return a fully populated trade proposal.

    `rules_fired` records what each rule did with the value it measured, so the brief
    can show the reasoning and a past run can be explained without re-deriving it.
    """
    tickers = tuple(tickers)
    if snapshot.status != "OK":
        raise RuleInputError(
            f"cannot derive a proposal from a snapshot with status {snapshot.status}; "
            "the run halts at the guardrail checker instead")

    fired: list[str] = []
    current = _current_winner(portfolio, tickers)

    eligible = rule_1_trend_filter(snapshot, tickers)
    for t in tickers:
        fired.append(
            f"R1 {t}: price {snapshot.prices[t]:.2f} "
            f"{'above' if eligible[t] else 'below'} 200-day SMA {snapshot.sma_200[t]:.2f} "
            f"-> {'eligible' if eligible[t] else 'not eligible'}")

    winner = rule_2_strength_contest(snapshot, eligible, current, limits)
    runners = [t for t, ok in eligible.items() if ok]
    if not runners:
        fired.append("R2: no fund is eligible -> hold cash")
    elif winner is None:
        fired.append("R2: eligible funds tied on 63-day return and nothing is held -> hold cash")
    else:
        fired.append(
            "R2: " + ", ".join(f"{t} {snapshot.ret_63d[t]:+.2f}%" for t in runners)
            + f" -> winner {winner}")

    if winner is None:
        target, cash = 0.0, 100.0
        action, gap = rule_5_rebalance_threshold(target, None, current, portfolio, limits)
        fired.append(f"R3/R4: not applied, no winner")
        fired.append(f"R5: {'selling to cash' if action == 'SELL' else 'already in cash'} "
                     f"-> {action}")
        return TradeProposal(eligible=eligible, winner=None, target_weight_pct=target,
                             cash_pct=cash, action=action, rules_fired=fired, rationale="")

    target, strong = rule_3_position_sizing(snapshot, winner, limits)
    fired.append(
        f"R3 {winner}: 50-day MA {snapshot.ma_50[winner]:.2f} "
        f"{'above' if strong else 'not above'} 100-day MA {snapshot.ma_100[winner]:.2f} "
        f"-> target {target:.0f}%")

    target, braked = rule_4_volatility_brake(snapshot, winner, target, limits)
    ratio = snapshot.atr_20[winner] / snapshot.atr_long_avg[winner]
    fired.append(
        f"R4 {winner}: 20-day ATR is {ratio:.2f}x its 100-day average "
        f"({'above' if braked else 'at or below'} the {limits.volatility_multiple:g}x brake) "
        f"-> target {target:.0f}%")

    action, gap = rule_5_rebalance_threshold(target, winner, current, portfolio, limits)
    held = portfolio.weights_pct.get(winner, 0.0)
    if action == "NO_ACTION":
        fired.append(f"R5: target {target:.0f}% is {gap:.1f} points from the current "
                     f"{held:.0f}%, within the {limits.rebalance_threshold_pct:g}-point "
                     f"threshold -> no action")
    elif winner != current:
        fired.append(f"R5: winner changed from {current or 'cash'} to {winner} -> {action}")
    else:
        fired.append(f"R5: target {target:.0f}% is {gap:.1f} points from the current "
                     f"{held:.0f}%, beyond the {limits.rebalance_threshold_pct:g}-point "
                     f"threshold -> {action}")

    return TradeProposal(eligible=eligible, winner=winner, target_weight_pct=target,
                         cash_pct=100.0 - target, action=action, rules_fired=fired,
                         rationale="")
