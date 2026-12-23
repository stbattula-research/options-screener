"""Backtest engine for the premium-selling strategy (research only).

Simulates the screener's cash-secured-put strategy over historical daily
closes: weekly ~30-delta short puts, 30-45 DTE, exits at 50% of max profit,
21 DTE, or 2x-premium loss. Output: per-trade log + aggregate stats +
Markdown/JSON report.

Model-based, NOT historical-chain data: free sources do not publish
historical option chains, so every premium is priced with Black-Scholes
against an IV proxy (trailing realized vol x multiplier). Treat results as
illustrative research, never as expected returns. The README and every
report carry this caveat.

Signals only. This module never places orders and holds no broker
credentials.
"""

import math

from .vol import (bs_put_delta, bs_put_value, bs_put_value_skewed,
                   realized_vol, skewed_iv)


def strike_for_delta(price, years_to_expiry, risk_free_rate, sigma,
                     target_delta, tol=1e-4):
    """Find the put strike whose Black-Scholes delta ~= target_delta.

    Put delta is monotonically decreasing in strike (higher strike -> deeper
    in the money -> closer to -1), so bisection on [0.5*S, 1.5*S] converges.
    """
    lo, hi = price * 0.5, price * 1.5
    d_lo = bs_put_delta(price, lo, years_to_expiry, risk_free_rate, sigma)
    d_hi = bs_put_delta(price, hi, years_to_expiry, risk_free_rate, sigma)
    if not (d_lo >= target_delta >= d_hi):
        raise ValueError(f"target delta {target_delta} outside bracket "
                         f"[{d_hi:.3f}, {d_lo:.3f}]")
    for _ in range(100):
        mid = (lo + hi) / 2.0
        d = bs_put_delta(price, mid, years_to_expiry, risk_free_rate, sigma)
        if abs(d - target_delta) < tol:
            return mid
        if d < target_delta:   # too negative -> strike too high
            hi = mid
        else:                  # not negative enough -> strike too low
            lo = mid
    return (lo + hi) / 2.0


def estimate_iv(prices, day, window, multiplier, fallback):
    """IV proxy for simulation: trailing realized vol x multiplier.

    Realized vol systematically understates implied vol (the variance risk
    premium), hence the configurable multiplier. `fallback` covers the first
    `window` days where trailing history is too short.
    """
    seg = prices[max(0, day - window):day + 1]
    rv = realized_vol(seg, window) if len(seg) >= window + 1 else None
    if rv is None or rv <= 0:
        return fallback
    return rv * multiplier


def simulate_trade(prices, entry_day, dte, sigma, cfg, exits=None,
                   target_delta=None):
    """Simulate one short-put trade from entry through its first exit.

    Requires entry_day + dte < len(prices). Returns a trade dict; per-share
    premiums are scaled to a 1-contract position in `pnl_per_contract`.
    `exits` optionally overrides cfg["exits"] (used by the sensitivity
    sweep); the caller's cfg dict is never mutated. `target_delta`
    optionally overrides cfg["strategy"]["target_delta"] (used by the
    v25 delta sweep); the caller's cfg dict is never mutated either.
    """
    r = cfg["risk_free_rate"]
    strat = cfg["strategy"]
    ex = dict(cfg["exits"])
    if exits:
        ex.update(exits)
    expiry_day = entry_day + dte

    S = prices[entry_day]
    T = dte / 365.0
    delta = target_delta if target_delta is not None else strat["target_delta"]
    K = strike_for_delta(S, T, r, sigma, delta)
    premium = bs_put_value(S, K, T, r, sigma)  # per share received
    entry_delta = bs_put_delta(S, K, T, r, sigma)

    profit_trigger = premium * (1 - ex["profit_target_pct"])
    loss_trigger = premium * (1 + ex["loss_manage_multiple"])

    reason, exit_day, exit_value = "expired", expiry_day, None
    for j in range(entry_day + 1, expiry_day + 1):
        t_rem = (expiry_day - j) / 365.0
        V = bs_put_value(prices[j], K, t_rem, r, sigma)
        if V <= profit_trigger:
            reason, exit_day, exit_value = "profit", j, V
            break
        if j < expiry_day and (expiry_day - j) <= ex["manage_dte"]:
            reason, exit_day, exit_value = "time", j, V
            break
        if j < expiry_day and V >= loss_trigger:
            reason, exit_day, exit_value = "loss", j, V
            break
    if exit_value is None:  # held to expiry: value = intrinsic
        exit_value = max(K - prices[expiry_day], 0.0)

    pnl_per_share = premium - exit_value
    return {
        "entry_day": entry_day,
        "exit_day": exit_day,
        "days_held": exit_day - entry_day,
        "entry_price": round(S, 2),
        "strike": round(K, 2),
        "dte": dte,
        "iv": round(sigma, 4),
        "delta": round(entry_delta, 3),
        "premium_per_share": round(premium, 3),
        "exit_reason": reason,
        "exit_value_per_share": round(exit_value, 3),
        "pnl_per_contract": round(pnl_per_share * 100, 2),
        # per-contract return on cash-secured capital (strike x 100)
        "return_on_risk": round(pnl_per_share / K, 4),
        "assigned": bool(reason == "expired" and exit_value > 0),
    }


def _run_simulation(prices, cfg, exits=None, earnings_gate=None,
                    start_day=None, target_delta=None, entry_dte=None):
    """Shared simulation loop. Returns (trades, skipped_entries).

    `earnings_gate`, when given, is a callable (entry_day, dte) -> an
    earnings `date` inside that entry's option window, or None. A gated
    entry is never opened: it is recorded in `skipped_entries` and the
    next attempt moves up by `entry_interval_days` only (no position was
    opened, so there is no exit day to advance past). Without a gate the
    skipped list is always empty and behavior is exactly `simulate`'s.

    `start_day` is the first entry-attempt day; it defaults to
    `iv_window` (the first day with trailing history for the IV proxy).
    Callers that need a later universe — the v16 regime filter, whose
    trailing-median threshold needs a warmup — pass a later start so the
    plain and filtered runs attempt entries over the same days.

    `target_delta` overrides cfg["strategy"]["target_delta"] for every
    trade in the run (v25 delta sweep); the caller's cfg dict is never
    mutated. `entry_dte` likewise overrides cfg["backtest"]["entry_dte"]
    for every trade (v31 DTE sweep).
    """
    bt = cfg["backtest"]
    dte = entry_dte or bt.get("entry_dte") or (
        cfg["strategy"]["dte_min"] + cfg["strategy"]["dte_max"]) // 2
    window, interval = bt["iv_window"], bt["entry_interval_days"]
    n = len(prices)

    trades, skipped = [], []
    day = window if start_day is None else start_day
    while day + dte < n:
        if earnings_gate is not None:
            hit = earnings_gate(day, dte)
            if hit is not None:
                skipped.append({"entry_day": day, "dte": dte,
                                "earnings_date": hit.isoformat()})
                day += interval
                continue
        sigma = estimate_iv(prices, day, window,
                            bt["iv_multiplier"], bt["iv_fallback"])
        trade = simulate_trade(prices, day, dte, sigma, cfg, exits=exits,
                               target_delta=target_delta)
        trades.append(trade)
        day = max(trade["exit_day"] + 1, day + interval)
    return trades, skipped


def simulate(prices, cfg, exits=None, start_day=None, target_delta=None,
             entry_dte=None):
    """Run the strategy over a price series. Returns a list of trade dicts.

    Entries are attempted every `entry_interval_days` trading days (one
    position at a time), each needing `entry_dte` of future data to resolve.
    Trades that cannot complete are never opened. `exits` overrides the exit
    rules from config (sensitivity sweep), without mutating cfg.
    `start_day` overrides the first entry-attempt day (default: the first
    day with trailing history for the IV proxy); the v16 regime filter
    passes its warmup day so plain and filtered runs share one universe.
    `target_delta` overrides cfg["strategy"]["target_delta"] (v25 delta
    sweep), without mutating cfg. `entry_dte` overrides
    cfg["backtest"]["entry_dte"] (v31 DTE sweep), also without
    mutating cfg.
    """
    trades, _ = _run_simulation(prices, cfg, exits=exits,
                                start_day=start_day,
                                target_delta=target_delta,
                                entry_dte=entry_dte)
    return trades


def summarize(trades):
    """Aggregate stats over a trade list. Returns a JSON-serializable dict."""
    n = len(trades)
    pnls = [t["pnl_per_contract"] for t in trades]
    total = sum(pnls)
    wins = sum(1 for p in pnls if p > 0)

    # equity curve + max drawdown (per-contract cumulative P&L)
    equity, peak, max_dd = 0.0, 0.0, 0.0
    for p in pnls:
        equity += p
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)

    exits = {}
    for t in trades:
        exits[t["exit_reason"]] = exits.get(t["exit_reason"], 0) + 1

    return {
        "trades": n,
        "wins": wins,
        "win_rate": round(wins / n, 4) if n else None,
        "total_pnl": round(total, 2),
        "avg_pnl_per_trade": round(total / n, 2) if n else None,
        "avg_return_on_risk": (round(sum(t["return_on_risk"] for t in trades) / n, 4)
                               if n else None),
        "best_trade": round(max(pnls), 2) if n else None,
        "worst_trade": round(min(pnls), 2) if n else None,
        "avg_days_held": (round(sum(t["days_held"] for t in trades) / n, 1)
                          if n else None),
        "max_drawdown": round(max_dd, 2),
        "exits": exits,
    }


ASSUMPTIONS = [
    "Model-based backtest: premiums priced with Black-Scholes, not from "
    "historical option chains (no free source publishes them).",
    "IV held constant per trade: entry IV proxy = trailing 20-day realized "
    "vol x 1.15; no volatility shocks mid-trade.",
    "European exercise, no early assignment; no dividends.",
    "No commissions, fees, or slippage; fills at model mid.",
    "One position at a time per ticker; entries every 5 trading days.",
    "Incomplete trades (not enough future data) are never opened.",
]


def build_backtest_payload(results, cfg):
    """results: {ticker: {'trades': [...], 'summary': {...}}} -> report payload."""
    return {
        "strategy": "cash-secured puts: ~30 delta, "
                    f"{cfg['backtest'].get('entry_dte') or 'mid-band'} DTE",
        "assumptions": ASSUMPTIONS,
        "tickers": results,
    }


def render_backtest_markdown(payload):
    """Human-readable backtest report."""
    lines = ["# Options Screener — Strategy Backtest (research only)",
             "",
             "> **Model-based simulation.** Premiums are priced with "
             "Black-Scholes against an IV proxy (trailing realized vol x "
             "1.15) — this is NOT historical option-chain data. Results are "
             "illustrative research, not expected returns. See Assumptions.",
             ""]
    lines.append(f"**Strategy:** {payload['strategy']}")
    lines.append("")
    lines.append("## Results by ticker")
    lines.append("")
    lines.append("| Ticker | Trades | Win rate | Total P&L | Avg/trade | "
                 "Avg RoR | Max DD | Avg days |")
    lines.append("|--------|--------|----------|-----------|-----------|---------|"
                 "--------|----------|")
    for ticker, res in payload["tickers"].items():
        s = res["summary"]
        if s["trades"] == 0:
            lines.append(f"| {ticker} | 0 | — | — | — | — | — | — |")
            continue
        lines.append(
            f"| {ticker} | {s['trades']} | {s['win_rate']:.1%} | "
            f"${s['total_pnl']:,.2f} | ${s['avg_pnl_per_trade']:,.2f} | "
            f"{s['avg_return_on_risk']:.2%} | ${s['max_drawdown']:,.2f} | "
            f"{s['avg_days_held']:.0f} |")
    for ticker, res in payload["tickers"].items():
        s = res["summary"]
        if s["trades"] == 0:
            continue
        lines.append("")
        lines.append(f"## {ticker} — trade log")
        lines.append("")
        lines.append("| # | Entry | Strike | Δ | Prem | Exit | Days | P&L | RoR |")
        lines.append("|---|-------|--------|---|------|------|------|-----|-----|")
        for i, t in enumerate(res["trades"], 1):
            lines.append(
                f"| {i} | day {t['entry_day']} @ ${t['entry_price']:.2f} | "
                f"${t['strike']:.2f} | {t['delta']:.2f} | "
                f"${t['premium_per_share']:.2f} | {t['exit_reason']} | "
                f"{t['days_held']} | ${t['pnl_per_contract']:+.2f} | "
                f"{t['return_on_risk']:+.2%} |")
        lines.append("")
        exits = ", ".join(f"{k}: {v}" for k, v in s["exits"].items())
        lines.append(f"Exits — {exits}. "
                     f"Best ${s['best_trade']:+.2f}, worst ${s['worst_trade']:+.2f}.")
    lines.append("")
    lines.append("## Assumptions & limitations")
    lines.append("")
    for a in payload["assumptions"]:
        lines.append(f"- {a}")
    lines.append("")
    lines.append("_Educational research tool, not financial advice. Options "
                 "involve substantial risk of loss; paper-trade before "
                 "risking capital._")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# IV-regime split (v6)
#
# The headline backtest averages over every market mood. This split asks a
# narrower question: does the strategy behave differently when it enters
# in a high-volatility regime vs a low-volatility one? Regimes are defined
# per ticker by the MEDIAN entry IV of that ticker's own trades (low =
# entry IV <= median, high = entry IV > median), so the split is always
# roughly even and never cherry-picks a threshold after seeing results.
# The cost of that honesty: medians differ per ticker, so regimes are NOT
# comparable across tickers, and "high IV" here means the trailing-realized
# IV proxy, not traded implied vol.
#
# Model-based like the rest of the backtester: Black-Scholes premiums
# against the trailing-realized-vol IV proxy, no commissions/slippage.
# Signals only — never places orders, holds no broker credentials.
# ---------------------------------------------------------------------------

def median_iv(trades):
    """Median of the trades' entry-IV values; None when there are none."""
    if not trades:
        return None
    ivs = sorted(t["iv"] for t in trades)
    n = len(ivs)
    mid = n // 2
    if n % 2:
        return ivs[mid]
    return (ivs[mid - 1] + ivs[mid]) / 2.0


def split_by_iv_regime(trades):
    """Split trades into low/high entry-IV regimes at their median.

    Returns {"median_iv": float|None, "low": {"trades", "summary"},
    "high": {"trades", "summary"}}. When every trade shares one IV the
    high regime is legitimately empty (its summary reports 0 trades,
    not zeros dressed up as results).
    """
    med = median_iv(trades)
    if med is None:
        empty = {"trades": [], "summary": summarize([])}
        return {"median_iv": None, "low": empty, "high": empty}
    low = [t for t in trades if t["iv"] <= med]
    high = [t for t in trades if t["iv"] > med]
    return {"median_iv": med,
            "low": {"trades": low, "summary": summarize(low)},
            "high": {"trades": high, "summary": summarize(high)}}


def build_regime_payload(results, cfg):
    """results: {ticker: {'trades': [...], 'summary': {...}}} -> payload."""
    return {
        "mode": "IV-regime split",
        "strategy": "cash-secured puts: ~30 delta, "
                    f"{cfg['backtest'].get('entry_dte') or 'mid-band'} DTE",
        "assumptions": ASSUMPTIONS + [
            "Regimes are split per ticker at the median entry IV of that "
            "ticker's own trades (low: IV <= median, high: IV > median); "
            "medians differ per ticker, so regimes are not comparable "
            "across tickers.",
            "Entry IV is the trailing-realized-vol proxy (x 1.15), not "
            "traded implied vol; a high-IV regime also means larger "
            "premiums AND larger moves — the split shows whether the "
            "extra premium compensated for the extra risk.",
            "This is a description of past model trades, not a rule for "
            "skipping low- or high-IV entries: the median is only known "
            "after the whole period, so it cannot be traded in real time.",
        ],
        "tickers": {ticker: split_by_iv_regime(res["trades"])
                    for ticker, res in results.items()},
    }


def _regime_row_md(label, iv_note, res):
    s = res["summary"]
    if s["trades"] == 0:
        return f"| {label} | {iv_note} | 0 | — | — | — | — | — | — |"
    return (f"| {label} | {iv_note} | {s['trades']} | {s['win_rate']:.1%} | "
            f"${s['total_pnl']:+,.2f} | ${s['avg_pnl_per_trade']:+,.2f} | "
            f"{s['avg_return_on_risk']:+.2%} | ${s['max_drawdown']:,.2f} | "
            f"{s['avg_days_held']:.0f} |")


def render_regime_markdown(payload):
    """Human-readable regime-split report."""
    lines = ["# Options Screener — IV-Regime Split (research only)",
             "",
             "> **Model-based simulation.** Premiums are priced with "
             "Black-Scholes against an IV proxy (trailing realized vol x "
             "1.15) — this is NOT historical option-chain data. The split "
             "describes past model trades; the median is only known after "
             "the whole period, so it is not a live entry filter.",
             "",
             f"**Strategy:** {payload['strategy']}",
             ""]
    for ticker, split in payload["tickers"].items():
        med = split["median_iv"]
        lines.append(f"## {ticker}")
        lines.append("")
        if med is None:
            lines.append("No completed trades — nothing to split.")
            lines.append("")
            continue
        lines.append(f"Median entry IV: {med:.4f} "
                     f"(low: IV <= median, high: IV > median).")
        lines.append("")
        lines.append("| Regime | Entry IV | Trades | Win rate | Total P&L | "
                     "Avg/trade | Avg RoR | Max DD | Avg days |")
        lines.append("|--------|----------|--------|----------|-----------|"
                     "-----------|---------|--------|----------|")
        lines.append(_regime_row_md("Low IV", f"<= {med:.4f}", split["low"]))
        lines.append(_regime_row_md("High IV", f"> {med:.4f}", split["high"]))
        lo, hi = split["low"]["summary"], split["high"]["summary"]
        if lo["trades"] and hi["trades"]:
            gap = hi["total_pnl"] - lo["total_pnl"]
            lines.append("")
            lines.append(f"High-IV minus low-IV total P&L: ${gap:+,.2f} "
                         f"(low {lo['win_rate']:.0%} win, high "
                         f"{hi['win_rate']:.0%} win). A positive gap means "
                         "the extra premium collected in high-IV entries "
                         "more than paid for the extra risk on this period "
                         "— it does not promise the next period behaves "
                         "the same.")
        lines.append("")
    lines.append("## How to read this")
    lines.append("")
    lines.append("- Compare win rate AND worst trade AND max drawdown, not "
                 "just total P&L: high-IV regimes usually win more often "
                 "but lose bigger when they lose.")
    lines.append("- A regime with very few trades says little; treat small "
                 "gaps as noise.")
    lines.append("- Never turn the median into a live rule (\"only trade "
                 "above X\") without re-testing it as a forward rule on "
                 "unseen data — this split is descriptive, not a strategy.")
    lines.append("")
    lines.append("## Assumptions & limitations")
    lines.append("")
    for a in payload["assumptions"]:
        lines.append(f"- {a}")
    lines.append("")
    lines.append("_Educational research tool, not financial advice. Options "
                 "involve substantial risk of loss; paper-trade before "
                 "risking capital._")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Multi-ticker regime comparison (v15)
#
# v6 answered the regime question for one ticker at a time: on SPY the
# high-IV regime won more often and made more, at the cost of a bigger
# drawdown. v15 asks whether that pattern generalizes: run the same
# per-ticker median split across the watchlist and compare the GAPS
# (high minus low) — win-rate gap, P&L gap, drawdown gap — ticker by
# ticker, ranked by P&L gap.
#
# The honest limit, carried in the payload and the report: each ticker's
# regimes are defined by THAT ticker's median entry IV, and medians
# differ wildly per ticker (a "high" IV for SPY can be a "low" IV for
# NVDA). So absolute IV levels are NOT comparable across tickers, and
# this report never compares them. What it compares is the pattern:
# within each ticker, did high-IV entries beat low-IV entries, and by
# how much? The median-IV column is printed per ticker so the reader
# can see how different "high" is from one row to the next.
#
# Same honesty rules as v6: entry IV is the trailing-realized-vol
# proxy, not traded implied vol; the median is only known after the
# whole period, so the split is descriptive, never a live entry filter.
# ---------------------------------------------------------------------------

MIN_REGIME_TRADES = 10  # a regime with fewer trades is flagged "thin"


def _median(values):
    """Median of a non-empty list of numbers; None when empty."""
    if not values:
        return None
    vals = sorted(values)
    n = len(vals)
    mid = n // 2
    if n % 2:
        return vals[mid]
    return (vals[mid - 1] + vals[mid]) / 2.0


def compare_regime_splits(splits):
    """Compare per-ticker IV-regime splits by their high-minus-low gaps.

    `splits`: {ticker: split_by_iv_regime(trades)} -> {"rows": [...],
    "summary": {...}}. Rows are ranked by P&L gap, highest first; rows
    with no measurable gap (an empty regime) sort last. A row is
    "thin" when either regime has fewer than MIN_REGIME_TRADES trades
    — its gaps are printed but must be read as noise, not signal.
    """
    rows = []
    for ticker, split in splits.items():
        lo, hi = split["low"]["summary"], split["high"]["summary"]
        measurable = lo["trades"] > 0 and hi["trades"] > 0
        rows.append({
            "ticker": ticker,
            "median_iv": split["median_iv"],
            "low_trades": lo["trades"],
            "high_trades": hi["trades"],
            "low_win_rate": lo["win_rate"],
            "high_win_rate": hi["win_rate"],
            "low_total_pnl": lo["total_pnl"],
            "high_total_pnl": hi["total_pnl"],
            "low_max_drawdown": lo["max_drawdown"],
            "high_max_drawdown": hi["max_drawdown"],
            "pnl_gap": (round(hi["total_pnl"] - lo["total_pnl"], 2)
                        if measurable else None),
            "win_gap": (round(hi["win_rate"] - lo["win_rate"], 4)
                        if measurable and hi["win_rate"] is not None
                        and lo["win_rate"] is not None else None),
            "dd_gap": (round(hi["max_drawdown"] - lo["max_drawdown"], 2)
                       if measurable else None),
            "thin": (not measurable
                     or min(lo["trades"], hi["trades"]) < MIN_REGIME_TRADES),
        })
    rows.sort(key=lambda r: (r["pnl_gap"] is None,
                             -(r["pnl_gap"] or 0)))
    readable = [r for r in rows if not r["thin"]]
    summary = {
        "tickers_compared": len(rows),
        "readable_tickers": len(readable),
        "high_wins_pnl": sum(1 for r in readable
                             if r["pnl_gap"] is not None
                             and r["pnl_gap"] > 0),
        "high_wins_win_rate": sum(1 for r in readable
                                  if r["win_gap"] is not None
                                  and r["win_gap"] > 0),
        "median_pnl_gap": _median([r["pnl_gap"] for r in readable
                                   if r["pnl_gap"] is not None]),
        "median_win_gap": _median([r["win_gap"] for r in readable
                                   if r["win_gap"] is not None]),
        "median_dd_gap": _median([r["dd_gap"] for r in readable
                                  if r["dd_gap"] is not None]),
    }
    return {"rows": rows, "summary": summary}


def build_regime_compare_payload(splits, cfg):
    """splits: {ticker: split_by_iv_regime(trades)} -> payload."""
    compared = compare_regime_splits(splits)
    return {
        "mode": "Multi-ticker IV-regime comparison",
        "strategy": "cash-secured puts: ~30 delta, "
                    f"{cfg['backtest'].get('entry_dte') or 'mid-band'} DTE",
        "assumptions": ASSUMPTIONS + [
            "Each ticker's regimes are split at that ticker's own median "
            "entry IV (low: IV <= median, high: IV > median); medians "
            "differ per ticker, so absolute IV levels are NOT comparable "
            "across tickers. Only the within-ticker gaps (high minus low) "
            "are compared — the median-IV column is printed per ticker so "
            "the reader can see how different 'high' is from row to row.",
            "Entry IV is the trailing-realized-vol proxy (x 1.15), not "
            "traded implied vol; a high-IV regime also means larger "
            "premiums AND larger moves — the gaps show whether the extra "
            "premium compensated for the extra risk, per ticker.",
            "This is a description of past model trades, not a rule for "
            "skipping low- or high-IV entries: the median is only known "
            "after the whole period, so it cannot be traded in real time.",
            "A row is flagged thin when either regime has fewer than "
            f"{MIN_REGIME_TRADES} trades; thin gaps are printed but must "
            "be read as noise, and thin rows never count toward the "
            "cross-ticker summary.",
        ],
        "rows": compared["rows"],
        "summary": compared["summary"],
    }


def _compare_cell(value, fmt):
    return "—" if value is None else fmt.format(value)


def render_regime_compare_markdown(payload):
    """Human-readable multi-ticker regime comparison."""
    lines = ["# Options Screener — Multi-Ticker IV-Regime Comparison "
             "(research only)",
             "",
             "> **Model-based simulation.** Premiums are priced with "
             "Black-Scholes against an IV proxy (trailing realized vol x "
             "1.15) — this is NOT historical option-chain data. Each "
             "ticker's regimes are split at that ticker's own median "
             "entry IV, so absolute IV levels are NOT comparable across "
             "tickers: what is compared here is the *pattern* — within "
             "each ticker, did high-IV entries beat low-IV entries, and "
             "by how much?",
             "",
             f"**Strategy:** {payload['strategy']}",
             ""]
    s = payload["summary"]
    lines.append("## Cross-ticker summary")
    lines.append("")
    lines.append(f"- {s['tickers_compared']} tickers compared, "
                 f"{s['readable_tickers']} with enough trades in both "
                 "regimes to read.")
    if s["readable_tickers"]:
        lines.append(f"- High-IV entries made more than low-IV entries on "
                     f"{s['high_wins_pnl']} of {s['readable_tickers']} "
                     "readable tickers, and won more often on "
                     f"{s['high_wins_win_rate']} of "
                     f"{s['readable_tickers']}.")
        lines.append(f"- Median P&L gap (high minus low): "
                     f"${s['median_pnl_gap']:+,.2f} per contract; median "
                     f"win-rate gap: {s['median_win_gap']:+.1%}; median "
                     f"max-drawdown gap: ${s['median_dd_gap']:+,.2f} "
                     "(positive means the high-IV regime drew down "
                     "further).")
    else:
        lines.append("- No ticker has enough trades in both regimes to "
                     "summarize — every row is thin. Run more years or "
                     "more tickers before reading anything into this.")
    lines.append("")
    lines.append("## Per-ticker gaps (ranked by P&L gap)")
    lines.append("")
    lines.append("| Ticker | Median IV | Low trades | Low win | Low P&L | "
                 "High trades | High win | High P&L | P&L gap | Win gap | "
                 "Max-DD gap | Read |")
    lines.append("|--------|-----------|------------|---------|---------|"
                 "-------------|----------|----------|---------|---------|"
                 "------------|------|")
    for r in payload["rows"]:
        lines.append(
            f"| {r['ticker']} | "
            f"{_compare_cell(r['median_iv'], '{:.4f}')} | "
            f"{r['low_trades']} | "
            f"{_compare_cell(r['low_win_rate'], '{:.1%}')} | "
            f"${r['low_total_pnl']:+,.2f} | "
            f"{r['high_trades']} | "
            f"{_compare_cell(r['high_win_rate'], '{:.1%}')} | "
            f"${r['high_total_pnl']:+,.2f} | "
            f"{_compare_cell(r['pnl_gap'], '${:+,.2f}')} | "
            f"{_compare_cell(r['win_gap'], '{:+.1%}')} | "
            f"{_compare_cell(r['dd_gap'], '${:+,.2f}')} | "
            f"{'thin ⚠' if r['thin'] else 'readable'} |")
    lines.append("")
    lines.append("## How to read this")
    lines.append("")
    lines.append("- Read the gaps, not the levels: a $500 P&L gap on a "
                 "ticker whose median IV is 0.45 and a $500 gap on one "
                 "whose median is 0.15 are the same pattern at very "
                 "different volatilities — the median-IV column is there "
                 "so the difference is visible, not hidden.")
    lines.append("- A positive P&L gap with a positive drawdown gap is the "
                 "usual trade: extra premium paid for extra risk. A "
                 "positive P&L gap with a *negative* drawdown gap would "
                 "be the interesting row — more money for less pain — "
                 "and deserves a second look, not a rule change.")
    lines.append("- Thin rows (⚠) say nothing. A 3-trade regime can show "
                 "any gap by luck; the summary counts only readable rows.")
    lines.append("- Never turn any of this into a live rule (\"only trade "
                 "high-IV tickers\") without re-testing it as a forward "
                 "rule on unseen data — this comparison is descriptive, "
                 "not a strategy.")
    lines.append("")
    lines.append("## Assumptions & limitations")
    lines.append("")
    for a in payload["assumptions"]:
        lines.append(f"- {a}")
    lines.append("")
    lines.append("_Educational research tool, not financial advice. Options "
                 "involve substantial risk of loss; paper-trade before "
                 "risking capital._")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Exit-rule sensitivity sweep (v5)
#
# The screener's mechanical exit rules (profit target / loss multiple /
# manage-DTE) are config values, not validated truths. The sweep re-runs the
# same simulation over a grid of those rules and ranks the outcomes, so the
# report can answer: is the default combo near the top (robust), or does
# performance collapse one notch away (fragile/overfit)?
#
# Model-based like the rest of the backtester: Black-Scholes premiums
# against the trailing-realized-vol IV proxy, no commissions/slippage.
# Signals only — never places orders, holds no broker credentials.
# ---------------------------------------------------------------------------

DEFAULT_SWEEP_GRID = {
    "profit_targets": [0.25, 0.50, 0.75],   # close at this fraction of max profit
    "loss_multiples": [1.5, 2.0, 3.0],      # manage when cost-to-close hits this x premium
    "manage_dtes": [14, 21],                # exit/roll at this DTE
}


def sweep_key(pt, lm, md):
    """Human + JSON-friendly key for one exit-rule combo."""
    return f"profit={pt:.2f},loss={lm:.1f}x,dte={md}"


def default_sweep_key(cfg):
    """The combo matching the config's current exit rules."""
    ex = cfg["exits"]
    return sweep_key(ex["profit_target_pct"], ex["loss_manage_multiple"],
                     ex["manage_dte"])


def sweep_exit_rules(prices, cfg, grid):
    """Run the simulation over every exit-rule combo in `grid`.

    Returns {sweep_key: {"trades": [...], "summary": {...}}}. The config's
    own exits dict is never mutated by overrides.
    """
    out = {}
    for pt in grid["profit_targets"]:
        for lm in grid["loss_multiples"]:
            for md in grid["manage_dtes"]:
                ov = {"profit_target_pct": pt, "loss_manage_multiple": lm,
                      "manage_dte": md}
                trades = simulate(prices, cfg, exits=ov)
                out[sweep_key(pt, lm, md)] = {
                    "trades": trades,
                    "summary": summarize(trades),
                    "rules": {"profit_target_pct": pt,
                              "loss_manage_multiple": lm, "manage_dte": md},
                }
    return out


def rank_sweep(sweep_results, default_key):
    """Rank combos by total P&L, flagging the config default.

    Returns a list of rows sorted by total_pnl desc, each with
    `delta_vs_default` (combo P&L minus default-combo P&L).
    """
    default_total = sweep_results[default_key]["summary"]["total_pnl"]
    rows = []
    for key, res in sweep_results.items():
        s = res["summary"]
        rows.append({
            "key": key,
            "rules": res["rules"],
            "summary": s,
            "is_default": key == default_key,
            "delta_vs_default": round(s["total_pnl"] - default_total, 2),
        })
    rows.sort(key=lambda r: r["summary"]["total_pnl"], reverse=True)
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


def build_sweep_payload(sweeps, cfg, grid):
    """sweeps: {ticker: ranked rows} -> JSON-serializable report payload."""
    return {
        "mode": "exit-rule sensitivity sweep",
        "grid": grid,
        "strategy": "cash-secured puts: ~30 delta, "
                    f"{cfg['backtest'].get('entry_dte') or 'mid-band'} DTE",
        "assumptions": ASSUMPTIONS + [
            "Sweep varies ONLY the exit rules (profit target, loss "
            "multiple, manage DTE); entries, strikes, IV proxy and all "
            "other mechanics are identical across combos.",
            "Rankings are by model total P&L and are not expected returns; "
            "use them to check robustness (default near the top, smooth "
            "neighbors), not to pick a 'winner'.",
        ],
        "tickers": sweeps,
    }


def _sweep_row_md(row):
    s = row["summary"]
    mark = " ★ default" if row["is_default"] else ""
    if s["trades"] == 0:
        return (f"| {row['rank']} | `{row['key']}` | 0 | — | — | — | — | — |"
                f"{mark} |")
    return (f"| {row['rank']} | `{row['key']}` | {s['trades']} | "
            f"{s['win_rate']:.1%} | ${s['total_pnl']:+,.2f} | "
            f"${row['delta_vs_default']:+,.2f} | ${s['worst_trade']:+,.2f} | "
            f"${s['max_drawdown']:,.2f} | {s['avg_days_held']:.0f}{mark} |")


def render_sweep_markdown(payload):
    """Human-readable sweep report."""
    lines = ["# Options Screener — Exit-Rule Sensitivity Sweep (research only)",
             "",
             "> **Model-based simulation.** Premiums are priced with "
             "Black-Scholes against an IV proxy (trailing realized vol x "
             "1.15) — this is NOT historical option-chain data. The sweep "
             "answers one question: are the config's exit rules robust, or "
             "does performance hinge on them?",
             "",
             f"**Strategy:** {payload['strategy']}",
             ""]
    for ticker, rows in payload["tickers"].items():
        lines.append(f"## {ticker}")
        lines.append("")
        lines.append("| Rank | Exit rules | Trades | Win rate | Total P&L | "
                     "Δ vs default | Worst | Max DD | Avg days |")
        lines.append("|------|------------|--------|----------|-----------|"
                     "--------------|-------|--------|----------|")
        for row in rows:
            lines.append(_sweep_row_md(row))
        best, default_rows = rows[0], [r for r in rows if r["is_default"]]
        lines.append("")
        lines.append(f"Best: `{best['key']}` at "
                     f"${best['summary']['total_pnl']:+,.2f} total. "
                     f"Default (`{default_rows[0]['key']}`) ranks "
                     f"#{default_rows[0]['rank']} of {len(rows)} "
                     f"(${default_rows[0]['summary']['total_pnl']:+,.2f}).")
        lines.append("")
    lines.append("## How to read this")
    lines.append("")
    lines.append("- Default near the top with smooth neighbors → the rules "
                 "are robust, not overfit to one setting.")
    lines.append("- Default far from the top, or a lone spike combo → treat "
                 "the settings as fragile; re-test on a different period "
                 "before trusting them.")
    lines.append("")
    lines.append("## Assumptions & limitations")
    lines.append("")
    for a in payload["assumptions"]:
        lines.append(f"- {a}")
    lines.append("")
    lines.append("_Educational research tool, not financial advice. Options "
                 "involve substantial risk of loss; paper-trade before "
                 "risking capital._")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Skew-aware bull-put-spread backtest (v7)
#
# This closes the question deferred in v5 (2026-10-21): under flat
# Black-Scholes, NO width in the live spread range (2-6% of the short
# strike) passes the live screener's "collect at least 1/3 of the width"
# entry rule (measured 0/147 combos). The hope was that downside skew
# would rescue it. It does not — and the model shows why, plainly:
#
# Skew raises the LONG leg's IV more than the short leg's (the long
# strike sits further below spot), so the long leg costs MORE, net
# credit FALLS as skew rises, and the credit-to-width ratio falls with
# it. The earlier note's direction was backwards; this section corrects
# it with a test that asserts the direction.
#
# So what DOES pass the rule? Narrower widths (around 1% of the short
# strike, i.e. a $5-6 wing on a $600 underlying) and higher vol — the
# ratio climbs toward 0.30-0.33 there even at skew 0. The live 2-6%
# width band is therefore the binding constraint, not the vol model.
# That is a screener-design finding, not a trading recommendation:
# narrowing the band would also shrink max loss per trade and raise
# the number of wings that qualify, which the live screener should
# weigh before changing anything.
#
# Mechanics: the short leg is the same ~30-delta CSP strike as the plain
# backtest (found at the ATM IV proxy); the long leg sits width_pct
# below it. Both legs are priced at their own skewed IVs, and the
# spread is marked the same way every day. Exits mirror the CSP rules:
# close at profit_target_pct of max profit (spread value falls to
# (1 - target) x net credit), manage at manage_dte, manage when the
# cost to close reaches (1 + loss_manage_multiple) x net credit.
# At expiry the spread settles at its intrinsic value, capped at the
# width. Model-based like the rest of the backtester; signals only.
# ---------------------------------------------------------------------------

DEFAULT_SPREAD_BACKTEST = {
    "skews": [0.0, 1.0, 2.0, 4.0],
    "width_pct": 0.02,  # narrow end of the live 2-6% band: gives the
    # 1/3-width credit rule its best chance inside the live rules
}


def spread_value_at(price, short_strike, long_strike, years_to_expiry,
                    risk_free_rate, atm_iv, skew):
    """Model value of one bull-put-spread unit (short minus long, per share)."""
    short_v = bs_put_value_skewed(price, short_strike, years_to_expiry,
                                  risk_free_rate, atm_iv, skew)
    long_v = bs_put_value_skewed(price, long_strike, years_to_expiry,
                                 risk_free_rate, atm_iv, skew)
    return short_v - long_v


def simulate_spread_trade(prices, entry_day, dte, sigma_atm, cfg, skew,
                          width_pct, exits=None):
    """Simulate one bull-put-spread trade from entry through its first exit.

    Returns a trade dict in the same shape as simulate_trade (so
    summarize() works unchanged), plus spread fields: long_strike,
    width, net_credit_per_share, credit_fraction (net credit / width),
    passes_credit_rule (credit_fraction >= spread.min_credit_fraction),
    and max_loss_per_contract. Trades are recorded even when the credit
    rule fails — that is the point: the report counts how often the
    rule passes, rather than hiding the failures by never opening.

    v30 adds the gross leg values (short/long premium at entry, short/
    long value at exit): a spread crosses TWO bid-ask spreads and pays
    two commissions per side, so costing it on the net credit alone
    would understate the drag. Net fields are unchanged.
    """
    r = cfg["risk_free_rate"]
    strat = cfg["strategy"]
    ex = dict(cfg["exits"])
    if exits:
        ex.update(exits)
    expiry_day = entry_day + dte

    S = prices[entry_day]
    T = dte / 365.0
    short_strike = strike_for_delta(S, T, r, sigma_atm, strat["target_delta"])
    long_strike = short_strike * (1.0 - width_pct)
    width = short_strike - long_strike
    short_premium = bs_put_value_skewed(S, short_strike, T, r,
                                        sigma_atm, skew)
    long_premium = bs_put_value_skewed(S, long_strike, T, r,
                                       sigma_atm, skew)
    net_credit = short_premium - long_premium
    entry_delta = bs_put_delta(S, short_strike, T, r, sigma_atm)
    min_credit_fraction = cfg.get("spread", {}).get("min_credit_fraction", 0.33)

    profit_trigger = net_credit * (1 - ex["profit_target_pct"])
    loss_trigger = net_credit * (1 + ex["loss_manage_multiple"])

    reason, exit_day, exit_value = "expired", expiry_day, None
    exit_short_value = exit_long_value = None
    for j in range(entry_day + 1, expiry_day + 1):
        t_rem = (expiry_day - j) / 365.0
        if t_rem <= 0:
            leg_short = max(short_strike - prices[j], 0.0)
            leg_long = max(long_strike - prices[j], 0.0)
        else:
            leg_short = bs_put_value_skewed(prices[j], short_strike,
                                            t_rem, r, sigma_atm, skew)
            leg_long = bs_put_value_skewed(prices[j], long_strike,
                                           t_rem, r, sigma_atm, skew)
        v = leg_short - leg_long
        if v <= profit_trigger:
            reason, exit_day, exit_value = "profit", j, v
            exit_short_value, exit_long_value = leg_short, leg_long
            break
        if j < expiry_day and (expiry_day - j) <= ex["manage_dte"]:
            reason, exit_day, exit_value = "time", j, v
            exit_short_value, exit_long_value = leg_short, leg_long
            break
        if j < expiry_day and v >= loss_trigger:
            reason, exit_day, exit_value = "loss", j, v
            exit_short_value, exit_long_value = leg_short, leg_long
            break
    if exit_value is None:  # held to expiry: intrinsic leg values
        exit_short_value = max(short_strike - prices[expiry_day], 0.0)
        exit_long_value = max(long_strike - prices[expiry_day], 0.0)
        exit_value = exit_short_value - exit_long_value

    pnl_per_share = net_credit - exit_value
    return {
        "entry_day": entry_day,
        "exit_day": exit_day,
        "days_held": exit_day - entry_day,
        "entry_price": round(S, 2),
        "strike": round(short_strike, 2),
        "long_strike": round(long_strike, 2),
        "width": round(width, 2),
        "dte": dte,
        "iv": round(sigma_atm, 4),
        "skew": skew,
        "delta": round(entry_delta, 3),
        "premium_per_share": round(net_credit, 3),
        "net_credit_per_share": round(net_credit, 3),
        "short_premium_per_share": round(short_premium, 3),
        "long_premium_per_share": round(long_premium, 3),
        "credit_fraction": round(net_credit / width, 4) if width > 0 else None,
        "passes_credit_rule": bool(width > 0 and net_credit / width >= min_credit_fraction),
        "max_loss_per_contract": round(max(width - net_credit, 0.0) * 100, 2),
        "exit_reason": reason,
        "exit_value_per_share": round(exit_value, 3),
        "exit_short_value_per_share": round(exit_short_value, 3),
        "exit_long_value_per_share": round(exit_long_value, 3),
        "pnl_per_contract": round(pnl_per_share * 100, 2),
        # return on the defined-risk capital actually at stake
        "return_on_risk": round(pnl_per_share / max(width - net_credit, 1e-9), 4),
        "assigned": bool(reason == "expired" and exit_value > 0),
    }


def simulate_spreads(prices, cfg, skew, width_pct):
    """Run the spread strategy over a price series at one skew value."""
    bt = cfg["backtest"]
    dte = bt.get("entry_dte") or (cfg["strategy"]["dte_min"]
                                  + cfg["strategy"]["dte_max"]) // 2
    window, interval = bt["iv_window"], bt["entry_interval_days"]
    n = len(prices)

    trades = []
    day = window
    while day + dte < n:
        sigma = estimate_iv(prices, day, window,
                            bt["iv_multiplier"], bt["iv_fallback"])
        trade = simulate_spread_trade(prices, day, dte, sigma, cfg, skew,
                                      width_pct)
        trades.append(trade)
        day = max(trade["exit_day"] + 1, day + interval)
    return trades


def summarize_spreads(trades):
    """summarize() plus the spread-specific credit-rule stats."""
    s = summarize(trades)
    if trades:
        fracs = [t["credit_fraction"] for t in trades
                 if t["credit_fraction"] is not None]
        s["avg_credit_fraction"] = round(sum(fracs) / len(fracs), 4) if fracs else None
        s["credit_rule_pass_rate"] = round(
            sum(1 for t in trades if t["passes_credit_rule"]) / len(trades), 4)
    else:
        s["avg_credit_fraction"] = None
        s["credit_rule_pass_rate"] = None
    return s


def sweep_skew_spreads(prices, cfg, skews, width_pct):
    """Run the spread simulation once per skew value.

    Returns {skew: {"trades": [...], "summary": {...}}}. The entry rule,
    strike rule and exit rules are identical across skews — only the leg
    pricing changes. Later entries may shift a day or two because exit
    timing differs by skew, so per-skew trade counts can differ slightly;
    the credit-fraction comparison is per trade, which is what isolates
    the pricing effect.
    """
    out = {}
    for skew in skews:
        trades = simulate_spreads(prices, cfg, skew, width_pct)
        out[skew] = {"trades": trades, "summary": summarize_spreads(trades)}
    return out


def build_spread_payload(sweeps, cfg, skews, width_pct):
    """sweeps: {ticker: {skew: {...}}} -> JSON-serializable report payload."""
    return {
        "mode": "skew-aware bull-put-spread backtest",
        "skews": skews,
        "width_pct": width_pct,
        "strategy": "bull put spreads over ~30-delta CSP strikes, "
                    f"{cfg['backtest'].get('entry_dte') or 'mid-band'} DTE",
        "assumptions": ASSUMPTIONS + [
            "Both spread legs are priced with Black-Scholes at their own "
            "skewed IVs: iv(K) = atm_iv * (1 + skew * max(0, log(S/K))). "
            "Skew is a shape parameter, not a fitted smile — no "
            "term-structure, no upside wing, no calibration to a real chain.",
            "The short strike is found at the ATM IV proxy (same as the "
            "plain CSP backtest); skew changes leg pricing only. Later "
            "entries may shift because exit timing differs by skew, so "
            "the clean comparison is the per-trade credit fraction, not "
            "the trade count.",
            f"Spread width is fixed at {width_pct:.0%} of the short strike "
            "(the narrow end of the live screener's 2-6% band) and the "
            "credit rule is the live one (net credit >= "
            f"{cfg.get('spread', {}).get('min_credit_fraction', 0.33):.0%} "
            "of width). Trades are recorded even when the rule fails, so "
            "the pass rate is measured, not assumed.",
            "A spread's max loss is capped at (width - net credit) by "
            "construction; return on risk is P&L over that capped capital, "
            "not over the full strike as in the CSP backtest.",
        ],
        "tickers": sweeps,
    }


def _spread_row_md(skew, res):
    s = res["summary"]
    if s["trades"] == 0:
        return f"| {skew} | 0 | — | — | — | — | — |"
    return (f"| {skew} | {s['trades']} | {s['win_rate']:.1%} | "
            f"${s['total_pnl']:+,.2f} | {s['avg_credit_fraction']:.3f} | "
            f"{s['credit_rule_pass_rate']:.0%} | ${s['max_drawdown']:,.2f} |")


def render_spread_markdown(payload):
    """Human-readable skew-aware spread backtest report."""
    lines = ["# Options Screener — Skew-Aware Spread Backtest (research only)",
             "",
             "> **Model-based simulation.** Premiums are priced with "
             "Black-Scholes against an IV proxy — this is NOT historical "
             "option-chain data. Skew here is a one-parameter shape: "
             "iv(K) = atm_iv x (1 + skew x max(0, log(S/K))), not a "
             "fitted market smile. Results are illustrative research, not "
             "expected returns.",
             "",
             f"**Strategy:** {payload['strategy']}",
             f"**Spread width:** {payload['width_pct']:.0%} of the short "
             "strike. **Skews swept:** "
             + ", ".join(str(s) for s in payload["skews"]) + ".",
             ""]
    for ticker, per_skew in payload["tickers"].items():
        lines.append(f"## {ticker}")
        lines.append("")
        lines.append("| Skew | Trades | Win rate | Total P&L | Avg credit/width | "
                     "Credit-rule pass | Max DD |")
        lines.append("|------|--------|----------|-----------|------------------|"
                     "-------------------|--------|")
        for skew in payload["skews"]:
            lines.append(_spread_row_md(skew, per_skew[skew]))
        lines.append("")
        flat = per_skew[payload["skews"][0]]["summary"]
        steep = per_skew[payload["skews"][-1]]["summary"]
        if flat["trades"] and steep["trades"]:
            lines.append(
                "Reading: if avg credit/width FALLS as skew rises, skew is "
                "hurting the credit rule, not helping it — the long leg's "
                "IV rises faster than the short leg's, so it costs more "
                "and net credit shrinks. That is what the model shows at "
                f"this width: {flat['avg_credit_fraction']:.3f} at skew "
                f"{payload['skews'][0]} vs {steep['avg_credit_fraction']:.3f} "
                f"at skew {payload['skews'][-1]}. Narrower widths, not "
                "steeper skew, are what move the ratio toward the 1/3 rule.")
        lines.append("")
    lines.append("## Assumptions & limitations")
    lines.append("")
    for a in payload["assumptions"]:
        lines.append(f"- {a}")
    lines.append("")
    lines.append("_Educational research tool, not financial advice. Options "
                 "involve substantial risk of loss; paper-trade before "
                 "risking capital._")
    lines.append("")
    return "\n".join(lines)


# Spread-width sweep (v8)
#
# v7 fixed the width at 2% and swept skew; its note claimed narrower
# widths move the credit/width ratio toward the live 1/3 rule, but that
# was a single-width observation plus a directional argument, not a
# measurement. This sweep measures it: same skew, same entries/strikes/
# exits, only the wing width changes (1% up through the live 2-6%
# band). Two things are reported per width, because they pull opposite
# ways: the credit fraction (which should rise as the wing narrows)
# and the total P&L per contract (which should fall, because a
# narrower wing collects less absolute credit and caps max loss lower).
# The sweep therefore answers "where does the rule start passing?" and
# "what does passing cost?" together — it does NOT change the live
# screener's width band, which stays a decision for the owner.
# ---------------------------------------------------------------------------

DEFAULT_SPREAD_WIDTH_SWEEP = {
    "widths": [0.01, 0.02, 0.03, 0.04, 0.06],
    "skew": 2.0,  # ~= observed SPY put skew; the realistic case, not flat
}


def sweep_width_spreads(prices, cfg, widths, skew):
    """Run the spread simulation once per wing width at one skew value.

    Returns {width: {"trades": [...], "summary": {...}}}. Only the long
    leg moves (long strike = short strike x (1 - width)); entries,
    short strikes and exit rules are identical across widths, though
    later entries may shift a day or two because exit timing differs
    by width — the same caveat as the skew sweep.
    """
    out = {}
    for width in widths:
        trades = simulate_spreads(prices, cfg, skew, width)
        out[width] = {"trades": trades, "summary": summarize_spreads(trades)}
    return out


def _first_width_meeting(widths, sweeps, key, threshold):
    """First width (narrowest first) whose summary[key] meets threshold."""
    for w in sorted(widths):
        s = sweeps[w]["summary"]
        if s["trades"] and s[key] is not None and s[key] >= threshold:
            return w
    return None


def build_width_payload(sweeps, cfg, widths, skew):
    """sweeps: {ticker: {width: {...}}} -> JSON-serializable report payload."""
    min_frac = cfg.get("spread", {}).get("min_credit_fraction", 0.33)
    per_ticker = {}
    for ticker, per_width in sweeps.items():
        best_pnl = max(per_width, key=lambda w: (
            per_width[w]["summary"]["total_pnl"]
            if per_width[w]["summary"]["trades"] else float("-inf")))
        per_ticker[ticker] = {
            "sweep": per_width,
            "first_width_avg_credit_meets_rule": _first_width_meeting(
                widths, per_width, "avg_credit_fraction", min_frac),
            "first_width_pass_rate_meets_rule": _first_width_meeting(
                widths, per_width, "credit_rule_pass_rate", 0.5),
            "best_pnl_width": best_pnl,
        }
    return {
        "mode": "spread-width sweep backtest",
        "widths": widths,
        "skew": skew,
        "min_credit_fraction": min_frac,
        "strategy": "bull put spreads over ~30-delta CSP strikes, "
                    f"{cfg['backtest'].get('entry_dte') or 'mid-band'} DTE",
        "assumptions": ASSUMPTIONS + [
            "Both spread legs are priced with Black-Scholes at their own "
            "skewed IVs: iv(K) = atm_iv * (1 + skew * max(0, log(S/K))). "
            f"Skew is held fixed at {skew} across the whole sweep, so "
            "width is the only thing varying.",
            "The short strike is found at the ATM IV proxy (same as the "
            "plain CSP backtest); only the long leg moves with width. "
            "Later entries may shift because exit timing differs by "
            "width, so the clean comparison is the per-trade credit "
            "fraction, not the trade count.",
            "Trades are recorded even when the credit rule fails, so "
            "the pass rate is measured, not assumed. A narrower wing "
            "raises the credit fraction but collects less absolute "
            "credit and caps max loss lower — the P&L column shows "
            "what that tradeoff costs on this period.",
        ],
        "tickers": per_ticker,
    }


def _width_row_md(width, res):
    s = res["summary"]
    if s["trades"] == 0:
        return f"| {width:.0%} | 0 | — | — | — | — | — |"
    return (f"| {width:.0%} | {s['trades']} | {s['win_rate']:.1%} | "
            f"${s['total_pnl']:+,.2f} | {s['avg_credit_fraction']:.3f} | "
            f"{s['credit_rule_pass_rate']:.0%} | ${s['max_drawdown']:,.2f} |")


def render_width_markdown(payload):
    """Human-readable spread-width sweep report."""
    lines = ["# Options Screener — Spread-Width Sweep Backtest (research only)",
             "",
             "> **Model-based simulation.** Premiums are priced with "
             "Black-Scholes against an IV proxy — this is NOT historical "
             "option-chain data. Results are illustrative research, not "
             "expected returns.",
             "",
             f"**Strategy:** {payload['strategy']}",
             f"**Skew held fixed:** {payload['skew']}. "
             f"**Widths swept:** "
             + ", ".join(f"{w:.0%}" for w in payload["widths"])
             + f". **Credit rule:** net credit >= "
             f"{payload['min_credit_fraction']:.0%} of width.",
             ""]
    for ticker, info in payload["tickers"].items():
        per_width = info["sweep"]
        lines.append(f"## {ticker}")
        lines.append("")
        lines.append("| Width | Trades | Win rate | Total P&L | Avg credit/width | "
                     "Credit-rule pass | Max DD |")
        lines.append("|-------|--------|----------|-----------|------------------|"
                     "-------------------|--------|")
        for width in payload["widths"]:
            lines.append(_width_row_md(width, per_width[width]))
        lines.append("")
        first_avg = info["first_width_avg_credit_meets_rule"]
        best = info["best_pnl_width"]
        if first_avg is not None:
            lines.append(
                f"Reading: the average credit/width first reaches the "
                f"{payload['min_credit_fraction']:.0%} rule at a "
                f"{first_avg:.0%} wing (narrowest width meeting it on "
                f"average). Narrower wings raise the ratio but collect "
                f"less absolute credit — the best total P&L on this "
                f"period came from the {best:.0%} wing, which is the "
                f"tradeoff to weigh before touching the live 2-6% band.")
        else:
            lines.append(
                "Reading: no swept width averages the "
                f"{payload['min_credit_fraction']:.0%} credit rule on "
                "this period — even the narrowest wing falls short on "
                "average, so narrowing the live band alone would not "
                "make the rule pass here.")
        lines.append("")
    lines.append("## Assumptions & limitations")
    lines.append("")
    for a in payload["assumptions"]:
        lines.append(f"- {a}")
    lines.append("")
    lines.append("_Educational research tool, not financial advice. Options "
                 "involve substantial risk of loss; paper-trade before "
                 "risking capital._")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Earnings-aware backtest filter (v10)
#
# The live screener (v9) skips any signal whose option window contains a
# known earnings date, but the plain backtest traded straight through
# earnings windows — so its P&L described a strategy the screener would
# never actually run. This mode closes that gap: it re-runs the same
# simulation with the same gate and reports plain vs filtered side by
# side, so the cost (or saving) of skipping earnings windows is measured
# rather than assumed.
#
# Honest limitation, stated in the report: no free source publishes
# historical earnings calendars, so the backtester cannot fetch them.
# Earnings dates come from a caller-supplied calendar (a JSON file of
# ticker -> [ISO dates] for the CLI, or date lists in code). A ticker
# with no calendar dates runs unfiltered and says so — an empty calendar
# is a data gap, never evidence of no earnings. The window rule is the
# same as the live gate: entry date through entry date + DTE calendar
# days, inclusive on both ends (earnings_status from earnings.py).
#
# The gate is also config-gated like the live one: with earnings.enabled
# false or earnings.exclude false the filtered run equals the plain run
# (flag-only mode trades through, same as the live screener) and the
# report says the gate was inactive.
# ---------------------------------------------------------------------------

import json as _json
from datetime import timedelta as _timedelta

from .earnings import earnings_status as _earnings_status
from .earnings import parse_earnings_date as _parse_earnings_date
from .dividends import dividend_status as _dividend_status
from .dividends import parse_dividend_date as _parse_dividend_date


def make_earnings_gate(entry_dates, earnings_dates):
    """Build a gate callable for `_run_simulation`.

    `entry_dates`: one `date` per price index (trading-day dates, in
    order). `earnings_dates`: iterable of `date` (known announcement
    dates). Returns gate(entry_day, dte) -> the first earnings date
    inside [entry_date, entry_date + dte calendar days], or None.

    Raises ValueError if `entry_dates` is empty or its length differs
    from the price series it will gate — a misaligned calendar must fail
    loudly, not silently skip the wrong entries.
    """
    if not entry_dates:
        raise ValueError("entry_dates must not be empty")
    earn = sorted(d for d in earnings_dates if d is not None)

    def gate(entry_day, dte):
        if entry_day >= len(entry_dates):
            raise ValueError(
                f"entry_day {entry_day} beyond entry_dates "
                f"({len(entry_dates)} entries)")
        start = entry_dates[entry_day]
        end = start + _timedelta(days=dte)
        for e in earn:
            status, _ = _earnings_status(e, start, end)
            if status == "inside":
                return e
        return None

    return gate


def load_earnings_calendar(path):
    """Load a JSON earnings calendar: {ticker: ["YYYY-MM-DD", ...]}.

    Unparseable dates are dropped (a garbage calendar entry is an
    "unknown", same as the live gate's rule), and tickers with no usable
    dates map to an empty list. Raises on a missing file or non-object
    JSON — a calendar that cannot be read must not silently mean "no
    earnings anywhere".
    """
    with open(path) as f:
        raw = _json.load(f)
    if not isinstance(raw, dict):
        raise ValueError("earnings calendar must be a JSON object "
                         "{ticker: [dates]}")
    calendar = {}
    for ticker, dates in raw.items():
        parsed = []
        if isinstance(dates, (list, tuple)):
            for d in dates:
                got = _parse_earnings_date(d)
                if got is not None:
                    parsed.append(got)
        calendar[ticker] = sorted(set(parsed))
    return calendar


def simulate_earnings_aware(prices, cfg, entry_dates, earnings_dates,
                            exits=None):
    """Run the simulation with the earnings gate applied.

    Returns {"trades", "skipped", "summary", "gate_active"} where
    "skipped" lists each gated entry (entry_day, dte, earnings_date).
    When the config gate is inactive (earnings.enabled false or
    earnings.exclude false) the run equals the plain simulation and
    "gate_active" is False. `entry_dates` must align with `prices`
    (same length); a mismatch raises ValueError.
    """
    ecfg = cfg.get("earnings", {}) or {}
    gate_active = bool(ecfg.get("enabled", True)
                       and ecfg.get("exclude", True))
    if not prices:
        return {"trades": [], "skipped": [], "summary": summarize([]),
                "gate_active": gate_active}
    if len(entry_dates) != len(prices):
        raise ValueError(
            f"entry_dates ({len(entry_dates)}) must align with prices "
            f"({len(prices)})")
    gate = (make_earnings_gate(entry_dates, earnings_dates)
            if gate_active else None)
    trades, skipped = _run_simulation(prices, cfg, exits=exits,
                                      earnings_gate=gate)
    return {"trades": trades, "skipped": skipped,
            "summary": summarize(trades), "gate_active": gate_active}


def build_earnings_payload(results, cfg):
    """results: {ticker: {"plain": {"trades", "summary"},
    "filtered": simulate_earnings_aware result}} -> report payload."""
    return {
        "mode": "Earnings-aware backtest",
        "strategy": "cash-secured puts: ~30 delta, "
                    f"{cfg['backtest'].get('entry_dte') or 'mid-band'} DTE",
        "assumptions": ASSUMPTIONS + [
            "Earnings gate mirrors the live screener (v9): an entry is "
            "skipped when a KNOWN earnings date falls inside its option "
            "window (entry date through entry date + DTE calendar days, "
            "inclusive). A skipped entry is never opened; the next "
            "attempt moves up by entry_interval_days.",
            "Historical earnings dates are caller-supplied (no free "
            "source publishes them). A ticker with no calendar dates "
            "runs unfiltered and is flagged as such — an empty calendar "
            "is a data gap, never evidence of no earnings.",
            "This comparison is descriptive: the filtered run shows what "
            "the live gate would have done to past model trades. It does "
            "not prove skipping earnings helps or hurts next period.",
        ],
        "tickers": results,
    }


def render_earnings_markdown(payload):
    """Human-readable plain-vs-filtered earnings report."""
    lines = ["# Options Screener — Earnings-Aware Backtest (research only)",
             "",
             "> **Model-based simulation.** Premiums are priced with "
             "Black-Scholes against an IV proxy (trailing realized vol x "
             "1.15) — this is NOT historical option-chain data. The "
             "filtered run applies the live screener's earnings gate; "
             "the plain run does not. Results are illustrative research, "
             "not expected returns. See Assumptions.",
             "",
             f"**Strategy:** {payload['strategy']}",
             ""]
    lines.append("| Ticker | Plain trades | Plain P&L | Filtered trades | "
                 "Filtered P&L | Skipped entries | Gate |")
    lines.append("|--------|--------------|-----------|-----------------|"
                 "--------------|-----------------|------|")
    for ticker, res in payload["tickers"].items():
        plain, filt = res["plain"]["summary"], res["filtered"]["summary"]
        gate = "active" if res["filtered"]["gate_active"] else "inactive"
        if not res["filtered"]["gate_active"]:
            skipped_note = "0 (gate off)"
        elif not res.get("calendar_dates"):
            skipped_note = f"{len(res['filtered']['skipped'])} (no calendar)"
        else:
            skipped_note = str(len(res["filtered"]["skipped"]))
        lines.append(
            f"| {ticker} | {plain['trades']} | "
            f"${plain['total_pnl']:+,.2f} | {filt['trades']} | "
            f"${filt['total_pnl']:+,.2f} | {skipped_note} | {gate} |")
    for ticker, res in payload["tickers"].items():
        filt = res["filtered"]
        if not filt["skipped"]:
            continue
        lines.append("")
        lines.append(f"## {ticker} — skipped entries")
        lines.append("")
        lines.append("| Entry day | DTE | Earnings date |")
        lines.append("|-----------|-----|---------------|")
        for s in filt["skipped"]:
            lines.append(f"| day {s['entry_day']} | {s['dte']} | "
                         f"{s['earnings_date']} |")
        plain, fsum = res["plain"]["summary"], filt["summary"]
        lines.append("")
        lines.append(f"Skipping those {len(filt['skipped'])} entries moved "
                     f"model P&L from ${plain['total_pnl']:+,.2f} "
                     f"({plain['trades']} trades) to "
                     f"${fsum['total_pnl']:+,.2f} ({fsum['trades']} "
                     f"trades) on this period — a description of the "
                     f"past, not a promise about the next earnings season.")
    lines.append("")
    lines.append("## Assumptions & limitations")
    lines.append("")
    for a in payload["assumptions"]:
        lines.append(f"- {a}")
    lines.append("")
    lines.append("_Educational research tool, not financial advice. Options "
                 "involve substantial risk of loss; paper-trade before "
                 "risking capital._")
    lines.append("")
    return "\n".join(lines)


# Earnings-aware spread backtest (v11)
#
# v9's live gate already covers spreads (the spread shares the short
# leg's expiry, so an excluded CSP signal never produces a spread),
# but the v7/v8 spread backtests kept trading straight through
# earnings windows — their P&L described spread trades the live
# screener would never have opened. This mode closes that gap the
# same way v10 did for plain CSPs: run the spread simulation twice
# per skew (plain, then with the v9 gate applied) and report both
# side by side. Per-skew entry timing can still shift after a skip
# (exit timing differs by skew, as in v7), so the clean comparison
# is the per-skew plain-vs-filtered pair, not across skews.
# ---------------------------------------------------------------------------

def simulate_spreads_earnings_aware(prices, cfg, skew, width_pct,
                                    entry_dates, earnings_dates):
    """Run the spread simulation with the earnings gate applied.

    Mirrors `simulate_earnings_aware` for spreads: returns {"trades",
    "skipped", "summary", "gate_active"} where "summary" is
    `summarize_spreads` (so avg credit/width and the credit-rule pass
    rate are reported for the filtered run too). A gated entry is
    never opened; the next attempt moves up by entry_interval_days.
    When the config gate is inactive the run equals the plain spread
    simulation and "gate_active" is False. `entry_dates` must align
    with `prices` (same length); a mismatch raises ValueError.
    """
    ecfg = cfg.get("earnings", {}) or {}
    gate_active = bool(ecfg.get("enabled", True)
                       and ecfg.get("exclude", True))
    if not prices:
        return {"trades": [], "skipped": [],
                "summary": summarize_spreads([]),
                "gate_active": gate_active}
    if len(entry_dates) != len(prices):
        raise ValueError(
            f"entry_dates ({len(entry_dates)}) must align with prices "
            f"({len(prices)})")
    gate = (make_earnings_gate(entry_dates, earnings_dates)
            if gate_active else None)

    bt = cfg["backtest"]
    dte = bt.get("entry_dte") or (cfg["strategy"]["dte_min"]
                                  + cfg["strategy"]["dte_max"]) // 2
    window, interval = bt["iv_window"], bt["entry_interval_days"]
    n = len(prices)

    trades, skipped = [], []
    day = window
    while day + dte < n:
        if gate is not None:
            hit = gate(day, dte)
            if hit is not None:
                skipped.append({"entry_day": day, "dte": dte,
                                "earnings_date": hit.isoformat()})
                day += interval
                continue
        sigma = estimate_iv(prices, day, window,
                            bt["iv_multiplier"], bt["iv_fallback"])
        trade = simulate_spread_trade(prices, day, dte, sigma, cfg, skew,
                                      width_pct)
        trades.append(trade)
        day = max(trade["exit_day"] + 1, day + interval)
    return {"trades": trades, "skipped": skipped,
            "summary": summarize_spreads(trades),
            "gate_active": gate_active}


def build_spread_earnings_payload(results, cfg, skews, width_pct):
    """results: {ticker: {"skews": {skew: {"plain": {"trades", "summary"},
    "filtered": simulate_spreads_earnings_aware result}},
    "calendar_dates": int}} -> report payload."""
    return {
        "mode": "Earnings-aware spread backtest",
        "skews": skews,
        "width_pct": width_pct,
        "strategy": "bull put spreads over ~30-delta CSP strikes, "
                    f"{cfg['backtest'].get('entry_dte') or 'mid-band'} DTE",
        "assumptions": ASSUMPTIONS + [
            "Earnings gate mirrors the live screener (v9): an entry is "
            "skipped when a KNOWN earnings date falls inside its option "
            "window (entry date through entry date + DTE calendar days, "
            "inclusive). A skipped spread entry is never opened; the "
            "next attempt moves up by entry_interval_days.",
            "Historical earnings dates are caller-supplied (no free "
            "source publishes them). A ticker with no calendar dates "
            "runs unfiltered and is flagged as such — an empty calendar "
            "is a data gap, never evidence of no earnings.",
            "This comparison is descriptive: the filtered run shows what "
            "the live gate would have done to past model spread trades. "
            "It does not prove skipping earnings helps or hurts next "
            "period, and per-skew entry timing may shift after a skip, "
            "so compare plain vs filtered within one skew.",
        ],
        "tickers": results,
    }


def render_spread_earnings_markdown(payload):
    """Human-readable plain-vs-filtered spread report, one table per ticker."""
    lines = ["# Options Screener — Earnings-Aware Spread Backtest "
             "(research only)",
             "",
             "> **Model-based simulation.** Premiums are priced with "
             "Black-Scholes against an IV proxy — this is NOT historical "
             "option-chain data. The filtered run applies the live "
             "screener's earnings gate to spread entries; the plain run "
             "does not. Results are illustrative research, not expected "
             "returns. See Assumptions.",
             "",
             f"**Strategy:** {payload['strategy']}",
             f"**Spread width:** {payload['width_pct']:.0%} of the short "
             "strike. **Skews:** "
             + ", ".join(str(s) for s in payload["skews"]) + ".",
             ""]
    for ticker, res in payload["tickers"].items():
        lines.append(f"## {ticker}")
        lines.append("")
        lines.append("| Skew | Plain trades | Plain P&L | Filtered trades | "
                     "Filtered P&L | Skipped | Credit/width (plain) | Gate |")
        lines.append("|------|--------------|-----------|-----------------|"
                     "--------------|---------|----------------------|------|")
        for skew in payload["skews"]:
            pair = res["skews"][skew]
            plain, filt = pair["plain"]["summary"], pair["filtered"]["summary"]
            gate = "active" if pair["filtered"]["gate_active"] else "inactive"
            if not pair["filtered"]["gate_active"]:
                skipped_note = "0 (gate off)"
            elif not res.get("calendar_dates"):
                skipped_note = (f"{len(pair['filtered']['skipped'])} "
                                "(no calendar)")
            else:
                skipped_note = str(len(pair["filtered"]["skipped"]))
            cf = plain["avg_credit_fraction"]
            cf_cell = f"{cf:.3f}" if cf is not None else "—"
            lines.append(
                f"| {skew} | {plain['trades']} | "
                f"${plain['total_pnl']:+,.2f} | {filt['trades']} | "
                f"${filt['total_pnl']:+,.2f} | {skipped_note} | "
                f"{cf_cell} | {gate} |")
        for skew in payload["skews"]:
            filt = res["skews"][skew]["filtered"]
            if not filt["skipped"]:
                continue
            lines.append("")
            lines.append(f"### {ticker} — skipped spread entries (skew {skew})")
            lines.append("")
            lines.append("| Entry day | DTE | Earnings date |")
            lines.append("|-----------|-----|---------------|")
            for s in filt["skipped"]:
                lines.append(f"| day {s['entry_day']} | {s['dte']} | "
                             f"{s['earnings_date']} |")
        lines.append("")
    lines.append("## Assumptions & limitations")
    lines.append("")
    for a in payload["assumptions"]:
        lines.append(f"- {a}")
    lines.append("")
    lines.append("_Educational research tool, not financial advice. Options "
                 "involve substantial risk of loss; paper-trade before "
                 "risking capital._")
    lines.append("")
    return "\n".join(lines)

# ---------------------------------------------------------------------------
# Regime-aware forward entry filter (v16)
#
# v6 split past trades at the median entry IV and v15 showed the
# high-IV regime made more on 13 of 15 tickers — but both reports
# carried the same warning: the median is only known AFTER the whole
# period, so neither split is a rule anyone could have traded. This
# mode tests the tradable version of the idea, and says plainly
# whether it survives contact with causality.
#
# The rule: at each entry attempt, compare today's entry IV (the
# same trailing-realized-vol proxy the rest of the backtester uses)
# with the MEDIAN of that same proxy over the trailing lookback_days
# trading days (default 252, about one year), computed only from data
# available at entry time — the threshold day range ends the day
# BEFORE the entry, so today's IV never leaks into its own threshold.
# Enter only when entry IV is strictly ABOVE the trailing median.
# The first iv_window + lookback_days days are warmup and never trade,
# so the threshold is always defined and always causal.
#
# Two things the report does NOT do: it does not grid-search the
# lookback (one rule, chosen once, tested once — a sweep would turn
# this into an optimizer, and v5 already showed why that matters),
# and it does not recommend the filter. The plain run shares the
# filtered run's warmup start, so the P&L delta isolates the filter
# itself — not the later start — and the report prints the skipped
# count and the trade share alongside the delta, because a filter
# that earns more by trading half as often is a different claim from
# one that earns more by trading better.
#
# Honest limits, carried in the payload and the report: entry IV is
# the trailing-realized-vol proxy, not traded implied vol; in a
# stationary market the filter passes about half of all attempts by
# construction (a median splits attempts in half), so a positive P&L
# delta with a ~50% trade share means the skipped half lost money
# on this period — it does not promise the next period's low-IV
# entries lose. A sustained high-vol regime adapts the threshold
# upward until entries stop passing, which is the correct behavior
# of a trailing median and also its weakness: the filter chases
# relative richness, not absolute richness.
# ---------------------------------------------------------------------------

DEFAULT_REGIME_FILTER = {
    "lookback_days": 252,  # trailing trading days for the entry-IV median
    "mode": "above",       # v16 tests only "above": enter when entry IV is
    # above its trailing median. "below" is an untested variant, not a rule.
}

MIN_FILTER_TRADES = 5   # filtered side needs this many trades to be readable
MIN_PLAIN_TRADES = 10   # plain side needs this many trades to be readable


def trailing_iv_median(prices, day, lookback_days, window, multiplier,
                       fallback):
    """Median of the daily IV proxy over the trailing `lookback_days` days.

    The window is [day - lookback_days, day): it ends the day BEFORE the
    entry, so today's IV never leaks into its own threshold. Returns
    None when there is not enough history (day < lookback_days).
    Raises ValueError when lookback_days < 1.
    """
    if lookback_days < 1:
        raise ValueError("lookback_days must be >= 1")
    if day < lookback_days:
        return None
    ivs = [estimate_iv(prices, d, window, multiplier, fallback)
           for d in range(day - lookback_days, day)]
    return _median(ivs)


def simulate_regime_filtered(prices, cfg, lookback_days=None, exits=None):
    """Run the simulation entering only above the trailing IV median.

    Returns {"trades", "skipped", "summary", "lookback_days",
    "warmup_days", "mode"}. A skipped entry is recorded with its entry
    IV and the threshold it failed, and the next attempt moves up by
    `entry_interval_days` only. No trade is ever opened before
    warmup (iv_window + lookback_days), so the threshold is always
    defined and always causal. `lookback_days` overrides
    cfg["regime_filter"]["lookback_days"]; raises ValueError for a
    lookback below 1. An empty or too-short series returns zero trades
    and zero skips, never an error.
    """
    rf = cfg.get("regime_filter") or DEFAULT_REGIME_FILTER
    lookback = (lookback_days if lookback_days is not None
                else rf.get("lookback_days",
                            DEFAULT_REGIME_FILTER["lookback_days"]))
    if lookback < 1:
        raise ValueError("lookback_days must be >= 1")
    bt = cfg["backtest"]
    dte = bt.get("entry_dte") or (cfg["strategy"]["dte_min"]
                                  + cfg["strategy"]["dte_max"]) // 2
    window, interval = bt["iv_window"], bt["entry_interval_days"]
    n = len(prices)

    warmup = window + lookback
    trades, skipped = [], []
    day = warmup
    while day + dte < n:
        sigma = estimate_iv(prices, day, window,
                            bt["iv_multiplier"], bt["iv_fallback"])
        threshold = trailing_iv_median(prices, day, lookback, window,
                                       bt["iv_multiplier"],
                                       bt["iv_fallback"])
        if threshold is None or sigma <= threshold:
            skipped.append({"entry_day": day, "dte": dte,
                            "entry_iv": round(sigma, 4),
                            "threshold_iv": (round(threshold, 4)
                                             if threshold is not None
                                             else None)})
            day += interval
            continue
        trade = simulate_trade(prices, day, dte, sigma, cfg, exits=exits)
        trades.append(trade)
        day = max(trade["exit_day"] + 1, day + interval)
    return {"trades": trades, "skipped": skipped,
            "summary": summarize(trades), "lookback_days": lookback,
            "warmup_days": warmup, "mode": "above"}


def compare_regime_filter(results):
    """Compare plain vs regime-filtered runs, per ticker + cross-ticker.

    `results`: {ticker: {"plain": {"trades", "summary"},
    "filtered": simulate_regime_filtered result}} -> {"rows": [...],
    "summary": {...}}. Rows are ranked by P&L delta (filtered minus
    plain), highest first. A row is "readable" when the plain side has
    at least MIN_PLAIN_TRADES trades and the filtered side at least
    MIN_FILTER_TRADES; thin rows are printed but never count toward
    the summary. A filtered run with zero trades still reports its
    P&L delta (0 minus the plain total) — the filter skipped
    everything, which the skipped count makes visible — but its
    win-rate and drawdown gaps are None, never fake zeros.
    """
    rows = []
    for ticker, res in results.items():
        plain, filt = res["plain"]["summary"], res["filtered"]["summary"]
        p_trades, f_trades = plain["trades"], filt["trades"]
        readable = (p_trades >= MIN_PLAIN_TRADES
                    and f_trades >= MIN_FILTER_TRADES)
        win_gap = (round(filt["win_rate"] - plain["win_rate"], 4)
                   if p_trades and f_trades
                   and filt["win_rate"] is not None
                   and plain["win_rate"] is not None else None)
        dd_gap = (round(filt["max_drawdown"] - plain["max_drawdown"], 2)
                  if p_trades and f_trades else None)
        rows.append({
            "ticker": ticker,
            "plain_trades": p_trades,
            "plain_win_rate": plain["win_rate"],
            "plain_total_pnl": plain["total_pnl"],
            "plain_max_drawdown": plain["max_drawdown"],
            "filtered_trades": f_trades,
            "filtered_win_rate": filt["win_rate"],
            "filtered_total_pnl": filt["total_pnl"],
            "filtered_max_drawdown": filt["max_drawdown"],
            "skipped_entries": len(res["filtered"]["skipped"]),
            "trade_share": (round(f_trades / p_trades, 4)
                            if p_trades else None),
            "pnl_delta": (round(filt["total_pnl"] - plain["total_pnl"], 2)
                          if p_trades else None),
            "win_gap": win_gap,
            "dd_gap": dd_gap,
            "thin": not readable,
        })
    rows.sort(key=lambda r: (r["pnl_delta"] is None,
                             -(r["pnl_delta"] or 0)))
    readable_rows = [r for r in rows if not r["thin"]]
    summary = {
        "tickers_compared": len(rows),
        "readable_tickers": len(readable_rows),
        "filtered_wins_pnl": sum(1 for r in readable_rows
                                 if r["pnl_delta"] is not None
                                 and r["pnl_delta"] > 0),
        "filtered_wins_win_rate": sum(1 for r in readable_rows
                                      if r["win_gap"] is not None
                                      and r["win_gap"] > 0),
        "median_pnl_delta": _median([r["pnl_delta"] for r in readable_rows
                                     if r["pnl_delta"] is not None]),
        "median_win_gap": _median([r["win_gap"] for r in readable_rows
                                   if r["win_gap"] is not None]),
        "median_dd_gap": _median([r["dd_gap"] for r in readable_rows
                                  if r["dd_gap"] is not None]),
        "median_trade_share": _median([r["trade_share"] for r in readable_rows
                                       if r["trade_share"] is not None]),
    }
    return {"rows": rows, "summary": summary}


def build_regime_filter_payload(results, cfg, lookback_days, window=None):
    """results: {ticker: {"plain": {...}, "filtered": {...}}} -> payload.

    `window` is the optional {"start", "end", "years", "offset_years"}
    dict of a v17 re-test window; when present the payload records it
    and the re-test assumption replaces the "re-test before trusting"
    line, since this run IS that re-test.
    """
    compared = compare_regime_filter(results)
    retest_note = (
        "Re-test on a different period before trusting any delta here."
    )
    if window is not None:
        retest_note = (
            f"This run IS that re-test: the same rule, same lookback "
            f"({lookback_days}d), on the {window['years']}-year window "
            f"{window['start']} to {window['end']}, ending "
            f"{window['offset_years']} year(s) ago. Compare its median "
            "P&L delta against the v16 run on the recent window before "
            "trusting either — one period agreeing is still not a rule."
        )
    payload = {
        "mode": "Regime-aware forward entry filter",
        "lookback_days": lookback_days,
        "strategy": "cash-secured puts: ~30 delta, "
                    f"{cfg['backtest'].get('entry_dte') or 'mid-band'} DTE",
        "assumptions": ASSUMPTIONS + [
            "The filter enters only when the entry IV is strictly above "
            f"the median of the same IV proxy over the trailing "
            f"{lookback_days} trading days, computed only from data "
            "available at entry time (the threshold window ends the day "
            "before the entry). The first iv_window + lookback_days days "
            "are warmup and never trade.",
            "The plain run shares the filtered run's warmup start, so "
            "both runs attempt entries over the same days and the P&L "
            "delta isolates the filter itself, not the later start.",
            "Entry IV is the trailing-realized-vol proxy (x 1.15), not "
            "traded implied vol; a high-IV entry also means larger "
            "premiums AND larger moves. In a stationary market the "
            "filter passes about half of all attempts by construction "
            "(a median splits attempts in half).",
            "One rule, chosen once, tested once: the lookback was not "
            "grid-searched, so this is a forward test of a hypothesis, "
            "not an optimizer result. " + retest_note,
            "A row is readable when the plain side has at least "
            f"{MIN_PLAIN_TRADES} trades and the filtered side at least "
            f"{MIN_FILTER_TRADES}; thin rows are printed but never "
            "count toward the cross-ticker summary.",
        ],
        "rows": compared["rows"],
        "summary": compared["summary"],
    }
    if window is not None:
        payload["window"] = window
    return payload


def render_regime_filter_markdown(payload):
    """Human-readable plain-vs-filtered regime-filter report."""
    lines = ["# Options Screener — Regime-Aware Forward Entry Filter "
             "(research only)",
             "",
             "> **Model-based simulation.** Premiums are priced with "
             "Black-Scholes against an IV proxy (trailing realized vol x "
             "1.15) — this is NOT historical option-chain data. v6/v15 "
             "showed high-IV entries beat low-IV entries *descriptively*, "
             "but their median is only known after the whole period. "
             "This mode tests the tradable version: enter only when "
             "today's entry IV is above the median of the same proxy "
             "over the trailing "
             f"{payload['lookback_days']} trading days, computed only "
             "from data available at entry time. No look-ahead: the "
             "first warmup days never trade.",
             "",
             f"**Strategy:** {payload['strategy']}",
             f"**Filter:** enter only when entry IV > trailing "
             f"{payload['lookback_days']}-day median of the entry-IV "
             "proxy. **Plain run:** same warmup start, no filter — the "
             "P&L delta isolates the filter, not the later start.",
             ""]
    if payload.get("window"):
        w = payload["window"]
        lines.append(f"**Window:** {w['start']} to {w['end']} — a "
                     f"{w['years']}-year window ending "
                     f"{w['offset_years']} year(s) ago. Same rule, same "
                     "lookback as the v16 run on the recent window: "
                     "this is the re-test, not a new rule.")
        lines.append("")
    s = payload["summary"]
    lines.append("## Cross-ticker summary")
    lines.append("")
    lines.append(f"- {s['tickers_compared']} tickers compared, "
                 f"{s['readable_tickers']} with enough trades on both "
                 "sides to read.")
    if s["readable_tickers"]:
        lines.append(f"- The filtered run made more than the plain run on "
                     f"{s['filtered_wins_pnl']} of {s['readable_tickers']} "
                     "readable tickers, and won more often on "
                     f"{s['filtered_wins_win_rate']} of "
                     f"{s['readable_tickers']}.")
        lines.append(f"- Median P&L delta (filtered minus plain): "
                     f"${s['median_pnl_delta']:+,.2f} per contract; "
                     f"median win-rate gap: {s['median_win_gap']:+.1%}; "
                     f"median max-drawdown gap: "
                     f"${s['median_dd_gap']:+,.2f} (positive means the "
                     "filtered run drew down further).")
        lines.append(f"- Median trade share: {s['median_trade_share']:.0%} "
                     "of the plain run's trades — in a stationary market "
                     "the filter passes about half of all attempts by "
                     "construction, so a positive delta with a ~50% share "
                     "means the skipped half lost money on this period.")
    else:
        lines.append("- No ticker has enough trades on both sides to "
                     "summarize — every row is thin. Run more years or "
                     "more tickers before reading anything into this.")
    lines.append("")
    lines.append("## Per-ticker results (ranked by P&L delta)")
    lines.append("")
    lines.append("| Ticker | Plain trades | Plain P&L | Filtered trades | "
                 "Filtered P&L | Skipped | Trade share | P&L Δ | Win Δ | "
                 "Max-DD Δ | Read |")
    lines.append("|--------|--------------|-----------|-----------------|"
                 "--------------|---------|-------------|-------|-------|"
                 "----------|------|")
    for r in payload["rows"]:
        lines.append(
            f"| {r['ticker']} | {r['plain_trades']} | "
            f"${r['plain_total_pnl']:+,.2f} | {r['filtered_trades']} | "
            f"${r['filtered_total_pnl']:+,.2f} | {r['skipped_entries']} | "
            f"{_compare_cell(r['trade_share'], '{:.0%}')} | "
            f"{_compare_cell(r['pnl_delta'], '${:+,.2f}')} | "
            f"{_compare_cell(r['win_gap'], '{:+.1%}')} | "
            f"{_compare_cell(r['dd_gap'], '${:+,.2f}')} | "
            f"{'thin ⚠' if r['thin'] else 'readable'} |")
    lines.append("")
    lines.append("## How to read this")
    lines.append("")
    lines.append("- Read the trade share with the delta: a positive delta "
                 "at a 50% share means the filter earned more while "
                 "trading half as often — the skipped entries were the "
                 "losers on this period. A negative delta at a low share "
                 "means it skipped winners too, and sat out while the "
                 "plain run worked.")
    lines.append("- A sustained high-vol regime adapts the threshold "
                 "upward until entries stop passing: that is the filter "
                 "working as designed (relative richness, not absolute), "
                 "and also its weakness — check the skipped count before "
                 "concluding anything from a 0-trade filtered row.")
    lines.append("- One period, one lookback, no grid search: a positive "
                 "median delta is a hypothesis that survived one forward "
                 "test, not a rule. Re-test on a different period before "
                 "touching the live screener — and the live screener "
                 "takes no entry filter from this mode until that "
                 "re-test happens.")
    if payload.get("window"):
        lines.append("- This run is that re-test. Compare its median "
                     "delta with the v16 recent-window run before "
                     "concluding anything: agreement across two windows "
                     "is evidence the filter is not a one-period "
                     "artifact; disagreement means the v16 delta was "
                     "period-specific.")
    lines.append("")
    lines.append("## Assumptions & limitations")
    lines.append("")
    for a in payload["assumptions"]:
        lines.append(f"- {a}")
    lines.append("")
    lines.append("_Educational research tool, not financial advice. Options "
                 "involve substantial risk of loss; paper-trade before "
                 "risking capital._")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# v18: multi-window regime-filter comparison — the same rule, same
# lookback, on several non-overlapping windows at once.
#
# v16 tested the filter on the recent window and v17 re-tested it once,
# two years earlier — and the two runs disagreed (median P&L delta
# +$355.29 vs -$261.44). Two windows cannot settle whether the first
# was a coin flip that landed heads: one more window is still one
# anecdote, but three windows let a per-ticker pattern be counted —
# how many windows the filter won, whether the drawdown reduction
# shows up every time, whether any ticker's loser-avoidance repeats.
# This mode runs the comparison across the given offsets in one
# command and aggregates per ticker, so the question gets a table
# instead of three separate reports to eyeball.
#
# Honest limits, carried in the payload and the report: each window
# is sliced from the same fetched series, but the filter's warmup and
# trailing medians are computed only from within-window closes — the
# first entries of an earlier window never see the data just before
# that window, so a window's first ~year is a cold start, not a
# continuation. Windows are calendar spans, so a 2-year window holds
# however many trading days the market produced (typically 500-506).
# Three windows agreeing is still not a rule: it is three forward
# tests of one hypothesis, and the live screener takes no entry
# filter from this mode.
# ---------------------------------------------------------------------------

def parse_regime_windows(value):
    """Parse a "--regime-windows 0,2,4" value into a sorted offset list.

    Raises ValueError on an empty value, a non-integer, a negative
    offset, a duplicate, or fewer than two offsets — one window is
    what --offset-years already does.
    """
    if value is None or not str(value).strip():
        raise ValueError(
            "regime windows must list at least two offsets, e.g. '0,2,4'")
    try:
        offsets = [int(part) for part in str(value).split(",")]
    except ValueError:
        raise ValueError(
            f"regime windows must be comma-separated years, got {value!r}")
    if any(off < 0 for off in offsets):
        raise ValueError("regime window offsets must be >= 0")
    if len(set(offsets)) != len(offsets):
        raise ValueError("regime window offsets must be unique")
    if len(offsets) < 2:
        raise ValueError(
            "at least two windows are needed; one window is --offset-years")
    return sorted(offsets)


def compare_regime_filter_windows(windowed):
    """Aggregate per-window regime-filter comparisons across windows.

    `windowed`: {offset_years: {"rows": compare_regime_filter rows,
    "summary": compare_regime_filter summary, "window": {...}}}.
    Returns {"windows": [...], "rows": [...], "summary": {...}}.

    A per-ticker row carries the P&L delta, win gap, drawdown gap and
    trade share for each window (None when the ticker is absent from
    that window), plus the median of each across its READABLE windows
    only — thin rows are printed but never counted, the same rule the
    single-window summary uses. `wins_pnl` counts readable windows
    where the filtered run made more; `dd_always_lower` is True only
    when the drawdown gap is negative in every readable window. The
    verdict is "filter won every readable window", "filter lost every
    readable window", "mixed", or "thin everywhere" (no readable
    window). Rows rank by median P&L delta, highest first, None last.
    """
    offsets = sorted(windowed)
    by_ticker = {}
    for off in offsets:
        for row in windowed[off]["rows"]:
            by_ticker.setdefault(row["ticker"], {})[off] = row
    rows = []
    for ticker, per_off in by_ticker.items():
        cells = {}
        for off in offsets:
            row = per_off.get(off)
            if row is None:
                cells[off] = None
            else:
                cells[off] = {
                    "pnl_delta": row["pnl_delta"],
                    "win_gap": row["win_gap"],
                    "dd_gap": row["dd_gap"],
                    "trade_share": row["trade_share"],
                    "thin": row["thin"],
                }
        readable = [c for c in cells.values()
                    if c is not None and not c["thin"]]
        wins = sum(1 for c in readable
                   if c["pnl_delta"] is not None and c["pnl_delta"] > 0)
        median_pnl = _median([c["pnl_delta"] for c in readable
                              if c["pnl_delta"] is not None])
        median_win = _median([c["win_gap"] for c in readable
                              if c["win_gap"] is not None])
        median_dd = _median([c["dd_gap"] for c in readable
                             if c["dd_gap"] is not None])
        median_share = _median([c["trade_share"] for c in readable
                                if c["trade_share"] is not None])
        dd_gaps = [c["dd_gap"] for c in readable
                   if c["dd_gap"] is not None]
        dd_always_lower = bool(dd_gaps) and all(g < 0 for g in dd_gaps)
        if not readable:
            verdict = "thin everywhere"
        elif wins == len(readable):
            verdict = "filter won every readable window"
        elif wins == 0:
            verdict = "filter lost every readable window"
        else:
            verdict = "mixed"
        rows.append({
            "ticker": ticker,
            "per_window": {off: cells[off] for off in offsets},
            "windows_readable": len(readable),
            "wins_pnl": wins,
            "median_pnl_delta": median_pnl,
            "median_win_gap": median_win,
            "median_dd_gap": median_dd,
            "median_trade_share": median_share,
            "dd_always_lower": dd_always_lower,
            "verdict": verdict,
        })
    rows.sort(key=lambda r: (r["median_pnl_delta"] is None,
                             -(r["median_pnl_delta"] or 0)))
    multi = [r for r in rows if r["windows_readable"] >= 2]
    summary = {
        "windows_compared": len(offsets),
        "tickers_compared": len(rows),
        "tickers_in_all_windows": sum(
            1 for r in rows
            if all(r["per_window"][off] is not None for off in offsets)),
        "consistent_winners": sum(
            1 for r in multi
            if r["verdict"] == "filter won every readable window"),
        "consistent_losers": sum(
            1 for r in multi
            if r["verdict"] == "filter lost every readable window"),
        "mixed": sum(1 for r in multi if r["verdict"] == "mixed"),
        "median_of_median_pnl_delta": _median(
            [r["median_pnl_delta"] for r in rows
             if r["median_pnl_delta"] is not None]),
        "median_of_median_dd_gap": _median(
            [r["median_dd_gap"] for r in rows
             if r["median_dd_gap"] is not None]),
        "dd_always_lower_count": sum(1 for r in rows if r["dd_always_lower"]),
    }
    windows = [{"offset_years": off,
                "window": windowed[off].get("window"),
                "summary": windowed[off]["summary"]}
               for off in offsets]
    return {"windows": windows, "rows": rows, "summary": summary}


def build_regime_filter_multiwindow_payload(windowed, cfg, lookback_days):
    """windowed: {offset: {"rows", "summary", "window"}} -> payload."""
    compared = compare_regime_filter_windows(windowed)
    offsets = [w["offset_years"] for w in compared["windows"]]
    payload = {
        "mode": "Regime-aware forward entry filter, multi-window",
        "lookback_days": lookback_days,
        "offsets_years": offsets,
        "strategy": "cash-secured puts: ~30 delta, "
                    f"{cfg['backtest'].get('entry_dte') or 'mid-band'} DTE",
        "assumptions": ASSUMPTIONS + [
            "The filter enters only when the entry IV is strictly above "
            f"the median of the same IV proxy over the trailing "
            f"{lookback_days} trading days, computed only from data "
            "available at entry time (the threshold window ends the day "
            "before the entry). The first iv_window + lookback_days days "
            "of each window are warmup and never trade.",
            "The plain run shares the filtered run's warmup start in "
            "every window, so each window's P&L delta isolates the "
            "filter itself, not the later start.",
            "Entry IV is the trailing-realized-vol proxy (x 1.15), not "
            "traded implied vol; a high-IV entry also means larger "
            "premiums AND larger moves. In a stationary market the "
            "filter passes about half of all attempts by construction "
            "(a median splits attempts in half).",
            "Each window is a non-overlapping calendar span of the same "
            "length, sliced from one fetched series per ticker; the "
            "same rule and lookback run in every window, so the only "
            "thing that changes between windows is the period.",
            "Each window's warmup and trailing medians are computed "
            "only from closes inside that window — the first entries "
            "of an earlier window never see the data just before it, "
            "so a window's first ~year is a cold start, not a "
            "continuation of the previous window.",
            "A per-ticker median counts only its READABLE windows "
            f"(plain >= {MIN_PLAIN_TRADES} trades, filtered >= "
            f"{MIN_FILTER_TRADES}); thin windows are printed but never "
            "counted. A verdict needs at least two readable windows — "
            "one window agreeing is an anecdote, not a pattern.",
            "One rule, chosen once, tested once per window: the "
            "lookback was not grid-searched, so this is a forward test "
            "of a hypothesis, not an optimizer result. Three windows "
            "agreeing is still not a rule — the live screener takes no "
            "entry filter from this mode.",
        ],
        "windows": compared["windows"],
        "rows": compared["rows"],
        "summary": compared["summary"],
    }
    return payload


def render_regime_filter_multiwindow_markdown(payload):
    """Human-readable multi-window regime-filter report."""
    n = len(payload["windows"])
    offsets = [w["offset_years"] for w in payload["windows"]]
    lines = ["# Options Screener — Regime Filter Across "
             f"{n} Windows (research only)",
             "",
             "> **Model-based simulation.** Premiums are priced with "
             "Black-Scholes against an IV proxy (trailing realized vol x "
             "1.15) — this is NOT historical option-chain data. v16 "
             "tested the filter on the recent window and v17 re-tested "
             "it once, two years earlier, and the two runs disagreed "
             "(median P&L delta +$355.29 vs -$261.44). Two windows "
             "cannot settle whether the first was a coin flip that "
             "landed heads. This mode runs the same rule, same "
             f"lookback ({payload['lookback_days']}d), on {n} "
             "non-overlapping windows at once and counts, per ticker, "
             "how many windows the filter won — so the question gets a "
             "table instead of three separate reports to eyeball.",
             "",
             f"**Strategy:** {payload['strategy']}",
             f"**Filter:** enter only when entry IV > trailing "
             f"{payload['lookback_days']}-day median of the entry-IV "
             "proxy. **Plain run:** same warmup start, no filter — the "
             "P&L delta isolates the filter, not the later start.",
             ""]
    lines.append("## Per-window summaries")
    lines.append("")
    lines.append("| Window | Dates | Readable | Filter won (P&L) | "
                 "Median P&L Δ | Median win Δ | Median max-DD Δ | "
                 "Median trade share |")
    lines.append("|--------|-------|----------|------------------|----------------"
                 "|----------------|-----------------|--------------------|")
    for w in payload["windows"]:
        s = w["summary"]
        win = w["window"]
        dates = (f"{win['start']} to {win['end']}"
                 if win is not None else "recent period")
        label = ("recent" if w["offset_years"] == 0
                 else f"{w['offset_years']}y ago")
        lines.append(
            f"| {label} | {dates} | {s['readable_tickers']} of "
            f"{s['tickers_compared']} | {s['filtered_wins_pnl']} of "
            f"{s['readable_tickers']} | "
            f"{_compare_cell(s['median_pnl_delta'], '${:+,.2f}')} | "
            f"{_compare_cell(s['median_win_gap'], '{:+.1%}')} | "
            f"{_compare_cell(s['median_dd_gap'], '${:+,.2f}')} | "
            f"{_compare_cell(s['median_trade_share'], '{:.0%}')} |")
    lines.append("")
    lines.append("## Per-ticker results (ranked by median P&L delta)")
    lines.append("")
    header = "| Ticker |" + "".join(
        f" Δ {'recent' if off == 0 else f'-{off}y'} |" for off in offsets)
    header += " Median Δ | Won | DD always lower | Verdict |"
    lines.append(header)
    lines.append("|--------|" + "----------|" * len(offsets)
                 + "----------|-----|---------------|---------|")
    for r in payload["rows"]:
        cells = []
        for off in offsets:
            cell = r["per_window"][off]
            if cell is None:
                cells.append("—")
            elif cell["pnl_delta"] is None:
                cells.append("—")
            else:
                text = f"${cell['pnl_delta']:+,.2f}"
                if cell["thin"]:
                    text += " †"
                cells.append(text)
        lines.append(
            f"| {r['ticker']} | " + " | ".join(cells) + " | "
            f"{_compare_cell(r['median_pnl_delta'], '${:+,.2f}')} | "
            f"{r['wins_pnl']} of {r['windows_readable']} | "
            f"{'yes' if r['dd_always_lower'] else 'no'} | "
            f"{r['verdict']} |")
    lines.append("")
    lines.append("† = thin window (plain < "
                 f"{MIN_PLAIN_TRADES} trades or filtered < "
                 f"{MIN_FILTER_TRADES}): printed, never counted in the "
                 "median or the wins. — = ticker absent from that window.")
    lines.append("")
    s = payload["summary"]
    lines.append("## Cross-window summary")
    lines.append("")
    lines.append(f"- {s['windows_compared']} windows compared, "
                 f"{s['tickers_compared']} tickers, "
                 f"{s['tickers_in_all_windows']} present in every window.")
    lines.append(f"- Consistent winners (filter won every readable "
                 f"window, at least two): {s['consistent_winners']}; "
                 f"consistent losers: {s['consistent_losers']}; mixed: "
                 f"{s['mixed']}.")
    lines.append(f"- Median of the per-ticker median P&L deltas: "
                 f"{_compare_cell(s['median_of_median_pnl_delta'], '${:+,.2f}')} "
                 "per contract; median of the per-ticker median "
                 "max-drawdown gaps: "
                 f"{_compare_cell(s['median_of_median_dd_gap'], '${:+,.2f}')}.")
    lines.append(f"- The filtered run drew down less in every readable "
                 f"window on {s['dd_always_lower_count']} tickers — the "
                 "one sub-pattern v16 and v17 agreed on, counted here "
                 "rather than asserted.")
    lines.append("")
    lines.append("## How to read this")
    lines.append("")
    lines.append("- Count windows won per ticker, not one window's delta: "
                 "a ticker the filter won in 3 of 3 windows is a pattern "
                 "worth naming; a ticker it won in 1 of 3 is noise with a "
                 "good day in it.")
    lines.append("- The drawdown column is the cheap win to check first: "
                 "the filter trades about half as often, so it should "
                 "draw down less almost everywhere — if it does not, "
                 "something about that ticker's entries is different, "
                 "and the P&L delta deserves a second look before the "
                 "drawdown gap does.")
    lines.append("- Three windows agreeing is still not a rule. This is "
                 "three forward tests of one hypothesis, on three "
                 "periods, with the same lookback chosen once and never "
                 "grid-searched. The live screener takes no entry filter "
                 "from this mode.")
    lines.append("")
    lines.append("## Assumptions & limitations")
    lines.append("")
    for a in payload["assumptions"]:
        lines.append(f"- {a}")
    lines.append("")
    lines.append("_Educational research tool, not financial advice. Options "
                 "involve substantial risk of loss; paper-trade before "
                 "risking capital._")
    lines.append("")
    return "\n".join(lines)

# ---------------------------------------------------------------------------
# Dividend-aware spread backtest (v19)
#
# v12's live dividend handling is FLAG, don't exclude: a known ex-date
# inside the option window prints in the report's Dividend column, and
# the signal still goes out — the ex-date effect on a ~30-delta OTM put
# is a nudge toward the short strike (plus higher early-assignment odds
# if ITM near the date), not an overnight gap like earnings. But the
# v7/v8 spread backtests never saw a dividend date at all, so this mode
# asks the what-if question v11 asked for earnings: what would the
# spread simulation have done if the OPT-IN exclusion
# (dividends.exclude: true) had been on? Run the spread simulation
# twice per skew (plain, then with the exclusion applied) and report
# both side by side, with every skipped spread entry listed per skew.
#
# The gate is active only when dividends.enabled AND dividends.exclude
# are both true — with the shipped default (exclude: false) the
# filtered run equals the plain run and the report says the gate is
# inactive, exactly like v10/v11 do for a disabled earnings gate. The
# mode therefore never changes the live screener's behavior; it only
# measures the exclusion rule the config already offers, so Sai can
# decide whether flag-only is still the right default. Descriptive,
# not a rule change — and per-skew entry timing may shift after a skip,
# so compare plain vs filtered within one skew, as in v11.
# ---------------------------------------------------------------------------

def make_dividend_gate(entry_dates, dividend_dates):
    """Build a gate callable for spread entries.

    `entry_dates`: one `date` per price index (trading-day dates, in
    order). `dividend_dates`: iterable of `date` (known ex-dividend
    dates). Returns gate(entry_day, dte) -> the first ex-date inside
    [entry_date, entry_date + dte calendar days], or None.

    Raises ValueError if `entry_dates` is empty or its length differs
    from the price series it will gate — a misaligned calendar must fail
    loudly, not silently skip the wrong entries.
    """
    if not entry_dates:
        raise ValueError("entry_dates must not be empty")
    divs = sorted(d for d in dividend_dates if d is not None)

    def gate(entry_day, dte):
        if entry_day >= len(entry_dates):
            raise ValueError(
                f"entry_day {entry_day} beyond entry_dates "
                f"({len(entry_dates)} entries)")
        start = entry_dates[entry_day]
        end = start + _timedelta(days=dte)
        for d in divs:
            status, _ = _dividend_status(d, start, end)
            if status == "inside":
                return d
        return None

    return gate


def load_dividend_calendar(path):
    """Load a JSON dividend calendar: {ticker: ["YYYY-MM-DD", ...]}.

    Unparseable dates are dropped (a garbage calendar entry is an
    "unknown", same as the live gate's rule), and tickers with no usable
    dates map to an empty list. Raises on a missing file or non-object
    JSON — a calendar that cannot be read must not silently mean "no
    dividends anywhere".
    """
    with open(path) as f:
        raw = _json.load(f)
    if not isinstance(raw, dict):
        raise ValueError("dividend calendar must be a JSON object "
                         "{ticker: [dates]}")
    calendar = {}
    for ticker, dates in raw.items():
        parsed = []
        if isinstance(dates, (list, tuple)):
            for d in dates:
                got = _parse_dividend_date(d)
                if got is not None:
                    parsed.append(got)
        calendar[ticker] = sorted(set(parsed))
    return calendar


def simulate_spreads_dividend_aware(prices, cfg, skew, width_pct,
                                    entry_dates, dividend_dates):
    """Run the spread simulation with the dividend exclusion applied.

    Mirrors `simulate_spreads_earnings_aware` for dividends: returns
    {"trades", "skipped", "summary", "gate_active"} where "summary" is
    `summarize_spreads` (so avg credit/width and the credit-rule pass
    rate are reported for the filtered run too). A gated entry is
    never opened; the next attempt moves up by entry_interval_days.
    The gate is active only when dividends.enabled AND
    dividends.exclude are both true (the shipped default is flag-only,
    so a default-config run reports gate inactive and filtered ==
    plain). `entry_dates` must align with `prices` (same length); a
    mismatch raises ValueError.
    """
    dcfg = cfg.get("dividends", {}) or {}
    gate_active = bool(dcfg.get("enabled", True)
                       and dcfg.get("exclude", False))
    if not prices:
        return {"trades": [], "skipped": [],
                "summary": summarize_spreads([]),
                "gate_active": gate_active}
    if len(entry_dates) != len(prices):
        raise ValueError(
            f"entry_dates ({len(entry_dates)}) must align with prices "
            f"({len(prices)})")
    gate = (make_dividend_gate(entry_dates, dividend_dates)
            if gate_active else None)

    bt = cfg["backtest"]
    dte = bt.get("entry_dte") or (cfg["strategy"]["dte_min"]
                                  + cfg["strategy"]["dte_max"]) // 2
    window, interval = bt["iv_window"], bt["entry_interval_days"]
    n = len(prices)

    trades, skipped = [], []
    day = window
    while day + dte < n:
        if gate is not None:
            hit = gate(day, dte)
            if hit is not None:
                skipped.append({"entry_day": day, "dte": dte,
                                "dividend_date": hit.isoformat()})
                day += interval
                continue
        sigma = estimate_iv(prices, day, window,
                            bt["iv_multiplier"], bt["iv_fallback"])
        trade = simulate_spread_trade(prices, day, dte, sigma, cfg, skew,
                                      width_pct)
        trades.append(trade)
        day = max(trade["exit_day"] + 1, day + interval)
    return {"trades": trades, "skipped": skipped,
            "summary": summarize_spreads(trades),
            "gate_active": gate_active}


def build_spread_dividend_payload(results, cfg, skews, width_pct):
    """results: {ticker: {"skews": {skew: {"plain": {"trades", "summary"},
    "filtered": simulate_spreads_dividend_aware result}},
    "calendar_dates": int}} -> report payload."""
    return {
        "mode": "Dividend-aware spread backtest",
        "skews": skews,
        "width_pct": width_pct,
        "strategy": "bull put spreads over ~30-delta CSP strikes, "
                    f"{cfg['backtest'].get('entry_dte') or 'mid-band'} DTE",
        "assumptions": ASSUMPTIONS + [
            "Dividend gate tests the OPT-IN exclusion "
            "(dividends.exclude: true): an entry is skipped when a "
            "KNOWN ex-dividend date falls inside its option window "
            "(entry date through entry date + DTE calendar days, "
            "inclusive). A skipped spread entry is never opened; the "
            "next attempt moves up by entry_interval_days. With the "
            "shipped default (exclude: false) the gate is inactive and "
            "the filtered run equals the plain run — the live screener "
            "still flags, doesn't exclude.",
            "Historical ex-dividend dates are caller-supplied (no free "
            "source publishes them in a backtestable calendar). A ticker "
            "with no calendar dates runs unfiltered and is flagged as "
            "such — an empty calendar is a data gap, never evidence of "
            "no dividend.",
            "This comparison is descriptive: the filtered run shows what "
            "the opt-in exclusion would have done to past model spread "
            "trades. It does not prove excluding ex-dates helps or hurts "
            "next period, and per-skew entry timing may shift after a "
            "skip, so compare plain vs filtered within one skew.",
        ],
        "tickers": results,
    }


def render_spread_dividend_markdown(payload):
    """Human-readable plain-vs-filtered spread report, one table per ticker."""
    lines = ["# Options Screener — Dividend-Aware Spread Backtest "
             "(research only)",
             "",
             "> **Model-based simulation.** Premiums are priced with "
             "Black-Scholes against an IV proxy — this is NOT historical "
             "option-chain data. The filtered run applies the opt-in "
             "dividend exclusion (dividends.exclude: true) to spread "
             "entries; the plain run does not. The live screener flags "
             "ex-dates by default and does not exclude — this mode only "
             "measures what exclusion would have done. Results are "
             "illustrative research, not expected returns. See "
             "Assumptions.",
             "",
             f"**Strategy:** {payload['strategy']}",
             f"**Spread width:** {payload['width_pct']:.0%} of the short "
             "strike. **Skews:** "
             + ", ".join(str(s) for s in payload["skews"]) + ".",
             ""]
    for ticker, res in payload["tickers"].items():
        lines.append(f"## {ticker}")
        lines.append("")
        lines.append("| Skew | Plain trades | Plain P&L | Filtered trades | "
                     "Filtered P&L | Skipped | Credit/width (plain) | Gate |")
        lines.append("|------|--------------|-----------|-----------------|"
                     "--------------|---------|----------------------|------|")
        for skew in payload["skews"]:
            pair = res["skews"][skew]
            plain, filt = pair["plain"]["summary"], pair["filtered"]["summary"]
            gate = "active" if pair["filtered"]["gate_active"] else "inactive"
            if not pair["filtered"]["gate_active"]:
                skipped_note = "0 (gate off)"
            elif not res.get("calendar_dates"):
                skipped_note = (f"{len(pair['filtered']['skipped'])} "
                                "(no calendar)")
            else:
                skipped_note = str(len(pair["filtered"]["skipped"]))
            cf = plain["avg_credit_fraction"]
            cf_cell = f"{cf:.3f}" if cf is not None else "—"
            lines.append(
                f"| {skew} | {plain['trades']} | "
                f"${plain['total_pnl']:+,.2f} | {filt['trades']} | "
                f"${filt['total_pnl']:+,.2f} | {skipped_note} | "
                f"{cf_cell} | {gate} |")
        for skew in payload["skews"]:
            filt = res["skews"][skew]["filtered"]
            if not filt["skipped"]:
                continue
            lines.append("")
            lines.append(f"### {ticker} — skipped spread entries (skew {skew})")
            lines.append("")
            lines.append("| Entry day | DTE | Ex-dividend date |")
            lines.append("|-----------|-----|------------------|")
            for s in filt["skipped"]:
                lines.append(f"| day {s['entry_day']} | {s['dte']} | "
                             f"{s['dividend_date']} |")
        lines.append("")
    lines.append("## Assumptions & limitations")
    lines.append("")
    for a in payload["assumptions"]:
        lines.append(f"- {a}")
    lines.append("")
    lines.append("_Educational research tool, not financial advice. Options "
                 "involve substantial risk of loss; paper-trade before "
                 "risking capital._")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Structure comparison (v20)
#
# The two live structures — the v1 cash-secured put and the v2 bull-put
# spread built over the same ~30-delta short strike — have only ever been
# backtested separately, each advancing past its OWN exits. Their entry
# cadences therefore drift apart, so "which structure earned more" was
# never answered on equal footing. This mode fixes one attempt schedule
# (every entry_interval_days from the IV window, one position at a time
# per structure; an attempt that lands while a position is still open is
# skipped and counted) and runs BOTH structures over it, same strikes,
# same DTE, same exit rules. The only difference is the structure itself.
#
# Read the numbers with the capital bases in mind: per-contract P&L is
# the like-for-like dollar number, but avg return on risk is NOT
# comparable across structures — the CSP risks roughly the strike (cash
# secured), the spread risks only width minus credit, by construction.
# The report prints avg max loss per contract next to avg P&L per trade
# so the trade-off is visible instead of hidden inside one ratio.
# Model-based like the rest of the backtester; signals only.
# ---------------------------------------------------------------------------

DEFAULT_STRUCTURE_COMPARE = {
    "skew": 2.0,       # middle of the spread_backtest sweep; ~= observed
    # SPY put skew (see spread_backtest: comment)
    "width_pct": 0.02,  # narrow end of the live 2-6% band, as in v7/v8
}


def attempt_days(n, window, interval, dte):
    """Entry-attempt days: every `interval` days from `window`, each with
    a full `dte` of future data ahead of it (day + dte < n). The last
    attempts that cannot resolve are never attempted."""
    days = []
    day = window
    while day + dte < n:
        days.append(day)
        day += interval
    return days


def simulate_structure_on_schedule(prices, cfg, days, structure, skew=None,
                                   width_pct=None):
    """Run one structure over a fixed attempt schedule.

    `days` is the attempt schedule (see attempt_days). One position at a
    time: an attempt that lands on or before the open trade's exit day
    is skipped and counted, never opened alongside it. Returns (trades,
    skipped): the trades plus the number of attempts skipped because a
    position was still open. `structure` is "csp" or "spread"; anything
    else raises ValueError instead of silently simulating the wrong thing.
    """
    if structure not in ("csp", "spread"):
        raise ValueError(f"unknown structure {structure!r}: want 'csp' "
                         "or 'spread'")
    bt = cfg["backtest"]
    dte = bt.get("entry_dte") or (cfg["strategy"]["dte_min"]
                                  + cfg["strategy"]["dte_max"]) // 2
    window = bt["iv_window"]
    trades, skipped, busy_until = [], 0, -1
    for day in days:
        if day <= busy_until:
            skipped += 1
            continue
        sigma = estimate_iv(prices, day, window,
                            bt["iv_multiplier"], bt["iv_fallback"])
        if structure == "csp":
            trade = simulate_trade(prices, day, dte, sigma, cfg)
        else:
            trade = simulate_spread_trade(prices, day, dte, sigma, cfg,
                                          skew, width_pct)
        trades.append(trade)
        busy_until = trade["exit_day"]
    return trades, skipped


def avg_max_loss_per_contract(trades, structure):
    """Mean capital at risk per trade, in dollars per contract.

    CSP: (strike - premium received) x 100 — the cash-secured loss if the
    underlying went to zero. Spread: the trade's own max_loss_per_contract
    (width - net credit, capped by construction). None when there are no
    trades. This is the number the avg return on risk divides by, printed
    next to avg P&L so the two structures' risk is compared in dollars,
    not hidden inside one ratio.
    """
    if not trades:
        return None
    if structure == "csp":
        losses = [(t["strike"] - t["premium_per_share"]) * 100
                  for t in trades]
    elif structure == "spread":
        losses = [t["max_loss_per_contract"] for t in trades]
    else:
        raise ValueError(f"unknown structure {structure!r}: want 'csp' "
                         "or 'spread'")
    return round(sum(losses) / len(losses), 2)


def compare_structures(prices, cfg, skew, width_pct):
    """Run the CSP and the bull-put spread over one shared attempt schedule.

    Returns {"attempts", "skew", "width_pct", "csp": {...}, "spread":
    {...}} where each side holds {"trades", "summary",
    "avg_max_loss_per_contract", "skipped"}. The spread summary is the
    spread-aware one (avg credit/width + credit-rule pass rate included),
    so the report can say how often the spread even met the live entry
    rule on this schedule. Trades are recorded even when the credit rule
    fails — the pass rate is measured, not assumed.
    """
    bt = cfg["backtest"]
    dte = bt.get("entry_dte") or (cfg["strategy"]["dte_min"]
                                  + cfg["strategy"]["dte_max"]) // 2
    days = attempt_days(len(prices), bt["iv_window"],
                        bt["entry_interval_days"], dte)
    csp_trades, csp_skipped = simulate_structure_on_schedule(
        prices, cfg, days, "csp")
    spread_trades, spread_skipped = simulate_structure_on_schedule(
        prices, cfg, days, "spread", skew=skew, width_pct=width_pct)
    return {
        "attempts": len(days),
        "skew": skew,
        "width_pct": width_pct,
        "csp": {"trades": csp_trades,
                "summary": summarize(csp_trades),
                "avg_max_loss_per_contract":
                    avg_max_loss_per_contract(csp_trades, "csp"),
                "skipped": csp_skipped},
        "spread": {"trades": spread_trades,
                   "summary": summarize_spreads(spread_trades),
                   "avg_max_loss_per_contract":
                       avg_max_loss_per_contract(spread_trades, "spread"),
                   "skipped": spread_skipped},
    }


def build_structure_compare_payload(results, cfg, skew, width_pct):
    """results: {ticker: compare_structures(...)} -> JSON-serializable
    report payload."""
    return {
        "mode": "CSP vs bull-put-spread head-to-head",
        "skew": skew,
        "width_pct": width_pct,
        "strategy": "same ~30-delta short put, "
                    f"{cfg['backtest'].get('entry_dte') or 'mid-band'} DTE, "
                    "same attempt schedule, same exit rules — the only "
                    "difference is the structure",
        "assumptions": ASSUMPTIONS + [
            "Both structures attempt entries on the SAME schedule: every "
            "entry_interval_days trading days from the IV window, one "
            "position at a time per structure. An attempt that lands while "
            "a position is still open is skipped and counted, so the two "
            "sides never hold overlapping positions and never trade on "
            "different calendars.",
            "The spread is priced at one skew value (see skew) and one "
            "width (see width_pct); the skew is a shape parameter, not a "
            "fitted smile, and the short strike is found at the ATM IV "
            "proxy exactly as in the plain CSP backtest.",
            "Per-contract P&L is the like-for-like dollar number. Avg "
            "return on risk is NOT comparable across structures: the CSP "
            "divides by roughly the strike (cash-secured capital), the "
            "spread divides by width minus credit (defined-risk capital). "
            "Avg max loss per contract is printed next to avg P&L per "
            "trade so the capital each structure put at risk is visible.",
            "Spread trades are recorded even when the live 1/3-width "
            "credit rule fails, so the credit-rule pass rate is measured, "
            "not assumed.",
        ],
        "tickers": results,
    }


def _structure_row_md(label, res):
    s = res["summary"]
    if s["trades"] == 0:
        return f"| {label} | 0 | — | — | — | — | — | — | — | — |"
    max_loss = res["avg_max_loss_per_contract"]
    max_loss_cell = f"${max_loss:,.2f}" if max_loss is not None else "—"
    cf = s.get("avg_credit_fraction")
    cf_cell = f"{cf:.3f}" if cf is not None else "—"
    return (f"| {label} | {s['trades']} | {s['win_rate']:.1%} | "
            f"${s['total_pnl']:+,.2f} | ${s['avg_pnl_per_trade']:+,.2f} | "
            f"{s['avg_return_on_risk']:.2%} | {max_loss_cell} | "
            f"${s['max_drawdown']:,.2f} | {s['avg_days_held']:.0f} | "
            f"{res['skipped']} | {cf_cell} |")


def _structure_reading(ticker, res):
    """One plain reading line per ticker, or None when a side never traded.

    Names which structure made more per contract and how much less
    capital the spread put at risk — the defined-risk trade in one
    sentence. It never compares the two avg return-on-risk percentages,
    because they divide by different capital bases.
    """
    csp, spr = res["csp"]["summary"], res["spread"]["summary"]
    if not csp["trades"] or not spr["trades"]:
        return None
    csp_pnl, spr_pnl = csp["total_pnl"], spr["total_pnl"]
    if spr_pnl > csp_pnl:
        pnl_line = (f"the spread made ${spr_pnl - csp_pnl:+,.2f} more per "
                    "contract")
    elif csp_pnl > spr_pnl:
        pnl_line = (f"the CSP made ${csp_pnl - spr_pnl:+,.2f} more per "
                    "contract")
    else:
        pnl_line = "both structures made the same per contract"
    csp_risk = res["csp"]["avg_max_loss_per_contract"]
    spr_risk = res["spread"]["avg_max_loss_per_contract"]
    return (f"Reading for {ticker}: {pnl_line}, and the spread risked "
            f"${csp_risk - spr_risk:,.2f} less capital per trade "
            f"(${spr_risk:,.2f} vs ${csp_risk:,.2f}). The spread's return "
            "on risk divides by width minus credit, the CSP's by roughly "
            "the strike — compare the dollar columns, not the percentages.")


def render_structure_compare_markdown(payload):
    """Human-readable CSP-vs-spread head-to-head report, one table per ticker."""
    lines = ["# Options Screener — CSP vs Bull-Put-Spread Head-to-Head "
             "(research only)",
             "",
             "> **Model-based simulation.** Premiums are priced with "
             "Black-Scholes against an IV proxy — this is NOT historical "
             "option-chain data. Both structures run over the SAME entry "
             "schedule, so the comparison isolates the structure, not the "
             "calendar. Results are illustrative research, not expected "
             "returns. See Assumptions.",
             "",
             f"**Strategy:** {payload['strategy']}",
             f"**Spread skew:** {payload['skew']}. **Spread width:** "
             f"{payload['width_pct']:.0%} of the short strike.",
             ""]
    for ticker, res in payload["tickers"].items():
        lines.append(f"## {ticker} — {res['attempts']} entry attempts")
        lines.append("")
        lines.append("| Structure | Trades | Win rate | Total P&L | "
                     "Avg/trade | Avg RoR | Avg max loss | Max DD | "
                     "Avg days | Skipped | Credit/width |")
        lines.append("|-----------|--------|----------|-----------|-----------|"
                     "---------|--------|--------------|--------|----------|"
                     "---------|--------------|")
        lines.append(_structure_row_md("Cash-secured put", res["csp"]))
        lines.append(_structure_row_md("Bull put spread", res["spread"]))
        lines.append("")
        reading = _structure_reading(ticker, res)
        if reading:
            lines.append(reading)
            lines.append("")
    lines.append("## Assumptions & limitations")
    lines.append("")
    for a in payload["assumptions"]:
        lines.append(f"- {a}")
    lines.append("")
    lines.append("_Educational research tool, not financial advice. Options "
                 "involve substantial risk of loss; paper-trade before "
                 "risking capital._")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Delta-target sensitivity sweep (v25)
#
# The screener's entry rule is a ~30-delta short put, but -0.30 is a
# convention, not a validated truth. The sweep re-runs the same CSP
# simulation over a grid of target deltas and ranks the outcomes, so
# the report can answer: is the default near the top (robust), or does
# performance move sharply with the strike choice?
#
# A delta target changes three things at once, and the report shows
# all three, because ranking on total P&L alone would mislead:
#   1. Premium: a deeper delta (more negative, strike closer to spot)
#      collects more premium per trade.
#   2. Capital at risk: the same deeper strike ties up more cash
#      (strike x 100 per contract) — so avg return on risk is printed
#      next to total P&L, and a deeper delta has to earn its extra
#      premium on extra capital.
#   3. Assignment: a deeper strike is breached more often — the
#      assigned count per delta is printed, from the trade log's
#      "assigned" flag (expired in the money).
# Entry days can shift across deltas because exit timing differs (the
# same caveat as the v7 spread sweep), so per-delta trade counts can
# differ slightly; the clean comparison is per-trade (avg P&L, avg
# RoR, assignment share), not the count.
#
# Honest limit, carried in the payload and the report: the model prices
# every strike at the SAME flat IV (the trailing-realized-vol proxy).
# Real markets do not — downside skew raises the IV of far-OTM puts,
# so the flat model UNDERSTATES shallow-delta premiums relative to
# deep ones (v7 measured the skew direction on spreads). The shallow
# end of this sweep is therefore the most model-sensitive, and the
# ranking describes the model, not a market. Nothing here changes the
# live screener's -0.30 target; any change is Sai's call, not a cron
# decision.
#
# Model-based like the rest of the backtester: Black-Scholes premiums
# against the trailing-realized-vol IV proxy, no commissions/slippage.
# Signals only — never places orders, holds no broker credentials.
# ---------------------------------------------------------------------------

DEFAULT_DELTA_GRID = {
    "deltas": [-0.20, -0.25, -0.30, -0.35, -0.40],
}


def delta_key(target_delta):
    """Human + JSON-friendly key for one delta target."""
    return f"delta={target_delta:.2f}"


def default_delta_key(cfg):
    """The delta key matching the config's current target delta."""
    return delta_key(cfg["strategy"]["target_delta"])


def sweep_deltas(prices, cfg, deltas):
    """Run the simulation once per target delta in `deltas`.

    Returns {delta_key: {"trades": [...], "summary": {...},
    "target_delta": float}}. The config's own strategy dict is never
    mutated by the overrides; entries, DTE, IV proxy and exit rules
    are identical across deltas — only the strike rule changes.
    """
    out = {}
    for d in deltas:
        trades = simulate(prices, cfg, target_delta=d)
        out[delta_key(d)] = {
            "trades": trades,
            "summary": summarize(trades),
            "target_delta": d,
        }
    return out


def rank_delta_sweep(sweep_results, default_key):
    """Rank delta targets by total P&L, flagging the config default.

    Returns a list of rows sorted by total_pnl desc, each with
    `delta_vs_default` (target P&L minus default-target P&L) and
    `assigned` (trades that expired in the money). Rows carry their
    rank, like rank_sweep.
    """
    default_total = sweep_results[default_key]["summary"]["total_pnl"]
    rows = []
    for key, res in sweep_results.items():
        s = res["summary"]
        rows.append({
            "key": key,
            "target_delta": res["target_delta"],
            "summary": s,
            "assigned": sum(1 for t in res["trades"] if t["assigned"]),
            "is_default": key == default_key,
            "delta_vs_default": round(s["total_pnl"] - default_total, 2),
        })
    rows.sort(key=lambda r: r["summary"]["total_pnl"], reverse=True)
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


def build_delta_sweep_payload(sweeps, cfg, deltas):
    """sweeps: {ticker: ranked rows} -> JSON-serializable report payload."""
    return {
        "mode": "delta-target sensitivity sweep",
        "deltas": deltas,
        "strategy": "cash-secured puts, "
                    f"{cfg['backtest'].get('entry_dte') or 'mid-band'} DTE",
        "assumptions": ASSUMPTIONS + [
            "Sweep varies ONLY the short-put target delta; entries, DTE, "
            "IV proxy and exit rules are identical across deltas.",
            "A deeper (more negative) delta collects more premium per "
            "trade but ties up more cash-secured capital (strike x 100) "
            "and is assigned more often — read avg return on risk and "
            "the assigned count next to total P&L, not P&L alone.",
            "Rankings are by model total P&L per contract and are not "
            "expected returns; use them to check robustness (default "
            "near the top, smooth neighbors), not to pick a 'winner'.",
            "The model prices every strike at the SAME flat IV proxy. "
            "Real downside skew raises far-OTM put IV, so the flat "
            "model understates shallow-delta premiums relative to deep "
            "ones (v7 measured the skew direction on spreads) — the "
            "shallow end of this sweep is the most model-sensitive.",
            "Entry days can shift across deltas because exit timing "
            "differs; compare per-trade figures (avg P&L, avg RoR, "
            "assignment share), not trade counts.",
        ],
        "tickers": sweeps,
    }


def _delta_row_md(row):
    s = row["summary"]
    mark = " ★ default" if row["is_default"] else ""
    assigned = (f"{row['assigned']}/{s['trades']}"
                if s["trades"] else "—")
    if s["trades"] == 0:
        return (f"| {row['rank']} | `{row['key']}`{mark} | 0 | — | — | — |"
                f" — | — | — | — |")
    return (f"| {row['rank']} | `{row['key']}`{mark} | {s['trades']} | "
            f"{s['win_rate']:.1%} | ${s['total_pnl']:+,.2f} | "
            f"${row['delta_vs_default']:+,.2f} | "
            f"{s['avg_return_on_risk']:+.2%} | ${s['worst_trade']:+,.2f} | "
            f"${s['max_drawdown']:,.2f} | {assigned} |")


def render_delta_sweep_markdown(payload):
    """Human-readable delta-target sweep report."""
    lines = ["# Options Screener — Delta-Target Sensitivity Sweep "
             "(research only)",
             "",
             "> **Model-based simulation.** Premiums are priced with "
             "Black-Scholes against an IV proxy (trailing realized vol x "
             "1.15) — this is NOT historical option-chain data. The sweep "
             "answers one question: is the screener's −0.30-delta entry "
             "rule robust, or does performance hinge on the strike "
             "choice? A deeper delta collects more premium on more "
             "capital at risk — read avg return on risk and the "
             "assigned count next to total P&L.",
             "",
             f"**Strategy:** {payload['strategy']}",
             f"**Deltas swept:** "
             + ", ".join(f"{d:.2f}" for d in payload["deltas"]) + ".",
             ""]
    for ticker, rows in payload["tickers"].items():
        lines.append(f"## {ticker}")
        lines.append("")
        lines.append("| Rank | Target delta | Trades | Win rate | Total P&L | "
                     "Δ vs default | Avg RoR | Worst | Max DD | Assigned |")
        lines.append("|------|--------------|--------|----------|-----------|"
                     "--------------|---------|-------|--------|----------|")
        for row in rows:
            lines.append(_delta_row_md(row))
        best, default_rows = rows[0], [r for r in rows if r["is_default"]]
        lines.append("")
        lines.append(f"Best: `{best['key']}` at "
                     f"${best['summary']['total_pnl']:+,.2f} total "
                     f"(avg RoR {best['summary']['avg_return_on_risk']:+.2%}). "
                     f"Default (`{default_rows[0]['key']}`) ranks "
                     f"#{default_rows[0]['rank']} of {len(rows)} "
                     f"(${default_rows[0]['summary']['total_pnl']:+,.2f}, "
                     f"avg RoR "
                     f"{default_rows[0]['summary']['avg_return_on_risk']:+.2%}).")
        lines.append("")
    lines.append("## How to read this")
    lines.append("")
    lines.append("- Default near the top with smooth neighbors → the "
                 "−0.30 target is robust, not overfit to one strike.")
    lines.append("- A deeper delta winning on total P&L but losing on avg "
                 "return on risk is not a win — it bought the extra "
                 "premium with extra capital at risk. A shallower delta "
                 "winning on RoR but losing on total P&L collected less "
                 "per trade on less capital.")
    lines.append("- Watch the Assigned column: a deeper delta's premium "
                 "is partly payment for taking the shares more often. "
                 "The backtest settles assignment at intrinsic with no "
                 "follow-on trade, so frequent assignment is a cost "
                 "this table shows but does not price.")
    lines.append("- The flat-IV model understates shallow-delta premiums "
                 "(real skew lifts far-OTM put IV), so treat the "
                 "shallow end as the model's floor, not the market's.")
    lines.append("")
    lines.append("## Assumptions & limitations")
    lines.append("")
    for a in payload["assumptions"]:
        lines.append(f"- {a}")
    lines.append("")
    lines.append("_Educational research tool, not financial advice. Options "
                 "involve substantial risk of loss; paper-trade before "
                 "risking capital._")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# v26: multi-ticker delta-target comparison.
#
# v25 asked, for ONE ticker, whether the config default (-0.30) is a
# robust strike rule or an overfit one. On SPY it ranked #4 of 5 — but one
# ticker and one window cannot say whether that is the rule or the ticker.
# v26 runs the same v25 sweep for every ticker in the watchlist and
# compares the *pattern*: where does the default land on each ticker, how
# much model P&L does the best delta beat it by, and does any one delta
# win everywhere? Only within-ticker ranks and gaps are compared —
# absolute P&L levels differ across tickers (different prices,
# volatilities and trade counts), so the cross-ticker summary counts
# ranks and medians of gaps, never pooled P&L. Same flat-IV caveat as
# v25; descriptive only, the live -0.30 target is unchanged.
# ---------------------------------------------------------------------------

def compare_delta_sweeps(sweeps):
    """Compare per-ticker delta-target sweeps by where the default lands.

    `sweeps`: {ticker: ranked rows from rank_delta_sweep} -> {"rows":
    [...], "summary": {...}}. Rows are ranked by the P&L gap (best
    delta minus default), largest first — the gap is what the default
    "leaves on the table" on that ticker, in model terms. A row is
    "thin" when the default ran fewer than MIN_REGIME_TRADES trades —
    its gaps are printed but must be read as noise, and thin rows never
    count toward the cross-ticker summary.
    """
    rows = []
    for ticker, ranked in sweeps.items():
        defaults = [r for r in ranked if r["is_default"]]
        default = defaults[0] if defaults else None
        best = ranked[0] if ranked else None
        d_sum = default["summary"] if default else None
        b_sum = best["summary"] if best else None
        measurable = (default is not None and best is not None
                      and d_sum["trades"] > 0 and b_sum["trades"] > 0)
        if measurable:
            pnl_gap = round(b_sum["total_pnl"] - d_sum["total_pnl"], 2)
            ror_gap = (round(b_sum["avg_return_on_risk"]
                             - d_sum["avg_return_on_risk"], 4)
                       if b_sum["avg_return_on_risk"] is not None
                       and d_sum["avg_return_on_risk"] is not None else None)
            assigned_gap = best["assigned"] - default["assigned"]
        else:
            pnl_gap = ror_gap = assigned_gap = None
        rows.append({
            "ticker": ticker,
            "default_rank": default["rank"] if default else None,
            "deltas_ranked": len(ranked),
            "default_key": default["key"] if default else None,
            "default_trades": d_sum["trades"] if d_sum else 0,
            "default_total_pnl": d_sum["total_pnl"] if d_sum else None,
            "default_avg_ror": (d_sum["avg_return_on_risk"]
                                if d_sum else None),
            "default_assigned": default["assigned"] if default else None,
            "best_key": best["key"] if best else None,
            "best_target_delta": best["target_delta"] if best else None,
            "best_total_pnl": b_sum["total_pnl"] if b_sum else None,
            "best_avg_ror": (b_sum["avg_return_on_risk"]
                             if b_sum else None),
            "best_assigned": best["assigned"] if best else None,
            "pnl_gap": pnl_gap,
            "ror_gap": ror_gap,
            "assigned_gap": assigned_gap,
            "thin": (not measurable
                     or min(d_sum["trades"], b_sum["trades"])
                     < MIN_REGIME_TRADES),
        })
    rows.sort(key=lambda r: (r["pnl_gap"] is None, -(r["pnl_gap"] or 0)))
    readable = [r for r in rows if not r["thin"]]
    best_tally = {}
    for r in readable:
        if r["best_key"] is not None:
            best_tally[r["best_key"]] = best_tally.get(r["best_key"], 0) + 1
    most_common_best = None
    if best_tally:
        most_common_best = max(best_tally.items(),
                               key=lambda kv: kv[1])[0]
    summary = {
        "tickers_compared": len(rows),
        "readable_tickers": len(readable),
        "default_first": sum(1 for r in readable
                             if r["default_rank"] == 1),
        "default_top_two": sum(1 for r in readable
                               if r["default_rank"] is not None
                               and r["default_rank"] <= 2),
        "median_default_rank": _median([r["default_rank"] for r in readable
                                        if r["default_rank"] is not None]),
        "median_pnl_gap": _median([r["pnl_gap"] for r in readable
                                   if r["pnl_gap"] is not None]),
        "median_ror_gap": _median([r["ror_gap"] for r in readable
                                   if r["ror_gap"] is not None]),
        "median_assigned_gap": _median([r["assigned_gap"] for r in readable
                                        if r["assigned_gap"] is not None]),
        "most_common_best": most_common_best,
        "best_tally": best_tally,
    }
    return {"rows": rows, "summary": summary}


# ---------------------------------------------------------------------------
# v27: delta-comparison re-test on an earlier window.
#
# v26 found a consistent pattern on the recent window — the default
# ranks #1 on 1 of 15 tickers (median rank #3.0) and the deepest delta
# is best on 11 of 15 — but one period's reading is not a rule, and
# v26 ended by asking for exactly this re-test. v27 is the v17 move
# applied to the v26 comparison: the same grid, same rule, on the
# years-long window ending offset_years calendar years ago (slice_window
# from data.py, the same calendar-span carving v17 uses). The payload
# records the window and the re-test assumption replaces the
# "re-test before trusting" line, since this run IS that re-test. The
# comparison is still descriptive only: compare this run's summary
# against v26's before trusting either — one period agreeing is still
# not a rule, and the live -0.30 target is unchanged.
# ---------------------------------------------------------------------------

def build_delta_compare_payload(sweeps, cfg, deltas, window=None):
    """sweeps: {ticker: ranked rows} -> JSON-serializable report payload.

    `window` is the optional {"start", "end", "years", "offset_years"}
    dict of a v27 re-test window; when present the payload records it
    and the re-test assumption replaces the "re-test before trusting"
    line, since this run IS that re-test.
    """
    compared = compare_delta_sweeps(sweeps)
    retest_note = (
        "Re-test the comparison on a different window before trusting "
        "any pattern here — the v26 pattern (default mediocre "
        "everywhere, the deepest delta best most often) is one "
        "period's reading, not a rule."
    )
    if window is not None:
        retest_note = (
            f"This run IS that re-test: the same grid, same rule, on "
            f"the {window['years']}-year window {window['start']} to "
            f"{window['end']}, ending {window['offset_years']} year(s) "
            "ago. Compare its summary against the v26 comparison on "
            "the recent window before trusting either — one period "
            "agreeing is still not a rule."
        )
    payload = {
        "mode": "Multi-ticker delta-target comparison",
        "deltas": deltas,
        "strategy": "cash-secured puts, "
                    f"{cfg['backtest'].get('entry_dte') or 'mid-band'} DTE",
        "assumptions": ASSUMPTIONS + [
            "Each ticker runs the v25 sweep over the same delta grid; "
            "only the within-ticker ranks and gaps (best minus default) "
            "are compared across tickers. Absolute P&L levels are NOT "
            "comparable across tickers — prices, volatilities and trade "
            "counts differ — so the summary counts ranks and medians of "
            "gaps, never pooled P&L.",
            "A deeper (more negative) delta collects more premium per "
            "trade but ties up more cash-secured capital (strike x 100) "
            "and is assigned more often — read avg return on risk and "
            "the assigned gap next to the P&L gap, not the P&L gap alone.",
            "Rankings are by model total P&L per contract and are not "
            "expected returns; use them to check robustness (default "
            "near the top on most tickers, no single delta winning "
            "everywhere), not to pick a 'winner'. " + retest_note,
            "The model prices every strike at the SAME flat IV proxy. "
            "Real downside skew raises far-OTM put IV, so the flat "
            "model understates shallow-delta premiums relative to deep "
            "ones (v7 measured the skew direction on spreads) — the "
            "shallow end of each sweep is the most model-sensitive.",
            "Entry days can shift across deltas because exit timing "
            "differs; compare per-trade figures (avg P&L, avg RoR, "
            "assignment share), not trade counts.",
            "A row is flagged thin when the default ran fewer than "
            f"{MIN_REGIME_TRADES} trades; thin gaps are printed but must "
            "be read as noise, and thin rows never count toward the "
            "cross-ticker summary.",
        ],
        "rows": compared["rows"],
        "summary": compared["summary"],
    }
    if window is not None:
        payload["window"] = window
    return payload


def render_delta_compare_markdown(payload):
    """Human-readable multi-ticker delta-target comparison."""
    lines = ["# Options Screener — Multi-Ticker Delta-Target Comparison "
             "(research only)",
             "",
             "> **Model-based simulation.** Premiums are priced with "
             "Black-Scholes against an IV proxy (trailing realized vol x "
             "1.15) — this is NOT historical option-chain data. v25 "
             "asked whether the screener's −0.30-delta entry rule is "
             "robust on one ticker; this comparison asks whether that "
             "answer generalizes across the watchlist. Only the "
             "*pattern* is compared — where the default ranks on each "
             "ticker and how much the best delta beats it by — never "
             "absolute P&L across tickers.",
             "",
             f"**Strategy:** {payload['strategy']}",
             f"**Deltas swept:** "
             + ", ".join(f"{d:.2f}" for d in payload["deltas"]) + ".",
             ""]
    if payload.get("window"):
        w = payload["window"]
        lines.append(f"**Window:** {w['start']} to {w['end']} — a "
                     f"{w['years']}-year window ending "
                     f"{w['offset_years']} year(s) ago. Same grid, same "
                     "rule as the v26 comparison on the recent window: "
                     "this is the re-test, not a new rule.")
        lines.append("")
    s = payload["summary"]
    lines.append("## Cross-ticker summary")
    lines.append("")
    lines.append(f"- {s['tickers_compared']} tickers compared, "
                 f"{s['readable_tickers']} with enough trades to read.")
    if s["readable_tickers"]:
        default_label = next((r["default_key"] for r in payload["rows"]
                              if r["default_key"]), "—")
        lines.append(f"- The default (`{default_label}`) ranks #1 on "
                     f"{s['default_first']} of {s['readable_tickers']} "
                     f"readable tickers and top-2 on "
                     f"{s['default_top_two']} of "
                     f"{s['readable_tickers']}; median default rank "
                     f"#{s['median_default_rank']:.1f}.")
        lines.append(f"- Median P&L gap (best delta minus default): "
                     f"${s['median_pnl_gap']:+,.2f} per contract; median "
                     f"RoR gap: {s['median_ror_gap']:+.2%} per trade; "
                     f"median assigned gap: "
                     f"{s['median_assigned_gap']:+.0f} assignments.")
        if s["most_common_best"] is not None:
            tally = s["best_tally"][s["most_common_best"]]
            lines.append(f"- Most common best delta: "
                         f"`{s['most_common_best']}` on {tally} of "
                         f"{s['readable_tickers']} readable tickers"
                         + (" — it wins most often, not everywhere."
                            if tally < s["readable_tickers"] else "."))
    else:
        lines.append("- No ticker has enough trades to summarize — every "
                     "row is thin. Run more years or more tickers before "
                     "reading anything into this.")
    lines.append("")
    lines.append("## Per-ticker default standing (ranked by P&L gap)")
    lines.append("")
    lines.append("| Ticker | Default rank | Default P&L | Best delta | "
                 "Best P&L | P&L gap | RoR gap | Assigned gap | Read |")
    lines.append("|--------|--------------|-------------|------------|"
                 "----------|---------|---------|--------------|------|")
    for r in payload["rows"]:
        rank = (f"#{r['default_rank']}/{r['deltas_ranked']}"
                if r["default_rank"] is not None else "—")
        lines.append(
            f"| {r['ticker']} | {rank} | "
            f"{_compare_cell(r['default_total_pnl'], '${:+,.2f}')} | "
            f"{r['best_key'] or '—'} | "
            f"{_compare_cell(r['best_total_pnl'], '${:+,.2f}')} | "
            f"{_compare_cell(r['pnl_gap'], '${:+,.2f}')} | "
            f"{_compare_cell(r['ror_gap'], '{:+.2%}')} | "
            f"{_compare_cell(r['assigned_gap'], '{:+.0f}')} | "
            f"{'thin ⚠' if r['thin'] else 'readable'} |")
    lines.append("")
    lines.append("## How to read this")
    lines.append("")
    lines.append("- Read the ranks and the gaps, not the levels: a $2,000 "
                 "gap on a ticker that trades 40 times is a different "
                 "pattern from a $2,000 gap on one that trades 12 times "
                 "— the default rank and the RoR gap are the "
                 "per-trade view; the P&L gap is the per-contract total.")
    lines.append("- A default that ranks top-2 on most tickers with a "
                 "small median P&L gap is a robust convention; a "
                 "default that ranks #4 or #5 almost everywhere is a "
                 "rule worth re-examining — but only as a robustness "
                 "question, never as an instruction to move the live "
                 "target.")
    lines.append("- A large P&L gap with a near-zero or negative RoR gap "
                 "is not a win for the best delta — it bought the extra "
                 "premium with extra capital at risk. A large assigned "
                 "gap says the same thing in a different currency: the "
                 "deeper delta took the shares more often.")
    lines.append("- If no single delta wins most tickers, the sweep is "
                 "measuring ticker noise, not a better strike rule — "
                 "that is itself the finding.")
    lines.append("- Thin rows (⚠) say nothing. A default that ran 3 "
                 "trades can rank anywhere by luck; the summary counts "
                 "only readable rows.")
    lines.append("")
    lines.append("## Assumptions & limitations")
    lines.append("")
    for a in payload["assumptions"]:
        lines.append(f"- {a}")
    lines.append("")
    lines.append("_Educational research tool, not financial advice. Options "
                 "involve substantial risk of loss; paper-trade before "
                 "risking capital._")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# v28: delta comparison across several windows at once.
#
# v26 read the pattern on the recent window and v27 re-tested it once,
# two years earlier — and the two agreed in shape (median default rank
# #3.0 both times, deepest delta best most often both times). Two
# agreeing windows are still two anecdotes: v18's lesson from the
# regime filter was that a third window turns eyeballing two reports
# into a count. This mode runs the v26 comparison on several windows
# in one command (one fetch per ticker, windows sliced from the same
# series) and aggregates per ticker: median default rank and gaps
# across readable windows, how often the default was first / top-2,
# and which delta was best in each window.
#
# Honest limits, carried in the payload and the report: windows are
# calendar spans sliced from one series, so offsets closer together
# than --years overlap and are not independent periods — space them
# at least --years apart (0,2,4 with --years 2). Each window's IV
# proxy warms up from within-window closes only. Thin cells print but
# never count. Three windows agreeing is still not a rule, and the
# live -0.30 target is unchanged.
# ---------------------------------------------------------------------------

def parse_delta_windows(value):
    """Parse a "--delta-windows 0,2,4" value into a sorted offset list.

    Same contract as parse_regime_windows: raises ValueError on an
    empty value, a non-integer, a negative offset, a duplicate, or
    fewer than two offsets — one window is what --offset-years does.
    """
    if value is None or not str(value).strip():
        raise ValueError(
            "delta windows must list at least two offsets, e.g. '0,2,4'")
    try:
        offsets = [int(part) for part in str(value).split(",")]
    except ValueError:
        raise ValueError(
            f"delta windows must be comma-separated years, got {value!r}")
    if any(off < 0 for off in offsets):
        raise ValueError("delta window offsets must be >= 0")
    if len(set(offsets)) != len(offsets):
        raise ValueError("delta window offsets must be unique")
    if len(offsets) < 2:
        raise ValueError(
            "at least two windows are needed; one window is --offset-years")
    return sorted(offsets)


def compare_delta_compare_windows(windowed):
    """Aggregate per-window delta comparisons across windows.

    `windowed`: {offset_years: {"rows": compare_delta_sweeps rows,
    "summary": compare_delta_sweeps summary, "window": {...} or None}}.
    Returns {"windows": [...], "rows": [...], "summary": {...}}.

    A per-ticker row carries the default rank, best key and gaps for
    each window (None when absent), plus medians across its READABLE
    windows only — thin cells are printed but never counted, the same
    rule the single-window summary uses. `default_first_windows` /
    `default_top_two_windows` count readable windows; `best_tally`
    counts best keys across readable windows. The verdict is "default
    first in every readable window", "default never top-2", "mixed",
    or "thin everywhere". Rows rank by median default rank, best
    (lowest) first, None last, then median P&L gap ascending — the
    tickers where the default held up best across periods first.
    """
    offsets = sorted(windowed)
    by_ticker = {}
    for off in offsets:
        for row in windowed[off]["rows"]:
            by_ticker.setdefault(row["ticker"], {})[off] = row
    rows = []
    for ticker, per_off in by_ticker.items():
        cells = {}
        for off in offsets:
            row = per_off.get(off)
            if row is None:
                cells[off] = None
            else:
                cells[off] = {
                    "default_rank": row["default_rank"],
                    "deltas_ranked": row["deltas_ranked"],
                    "best_key": row["best_key"],
                    "pnl_gap": row["pnl_gap"],
                    "ror_gap": row["ror_gap"],
                    "assigned_gap": row["assigned_gap"],
                    "thin": row["thin"],
                }
        readable = [cells[off] for off in offsets
                    if cells[off] is not None and not cells[off]["thin"]]
        best_tally = {}
        for cell in readable:
            if cell["best_key"] is not None:
                best_tally[cell["best_key"]] = \
                    best_tally.get(cell["best_key"], 0) + 1
        first = sum(1 for c in readable if c["default_rank"] == 1)
        top_two = sum(1 for c in readable
                      if c["default_rank"] is not None
                      and c["default_rank"] <= 2)
        if not readable:
            verdict = "thin everywhere"
        elif first == len(readable):
            verdict = "default first in every readable window"
        elif top_two == 0:
            verdict = "default never top-2"
        else:
            verdict = "mixed"
        rows.append({
            "ticker": ticker,
            "per_window": cells,
            "readable_windows": len(readable),
            "median_default_rank": _median(
                [c["default_rank"] for c in readable
                 if c["default_rank"] is not None]),
            "median_pnl_gap": _median(
                [c["pnl_gap"] for c in readable
                 if c["pnl_gap"] is not None]),
            "median_ror_gap": _median(
                [c["ror_gap"] for c in readable
                 if c["ror_gap"] is not None]),
            "median_assigned_gap": _median(
                [c["assigned_gap"] for c in readable
                 if c["assigned_gap"] is not None]),
            "default_first_windows": first,
            "default_top_two_windows": top_two,
            "best_tally": best_tally,
            "verdict": verdict,
        })
    rows.sort(key=lambda r: (r["median_default_rank"] is None,
                             r["median_default_rank"] or 0,
                             r["median_pnl_gap"] is None,
                             r["median_pnl_gap"] or 0))
    readable_rows = [r for r in rows if r["readable_windows"]]
    overall_tally = {}
    for r in readable_rows:
        for key, n in r["best_tally"].items():
            overall_tally[key] = overall_tally.get(key, 0) + n
    most_common_best = None
    if overall_tally:
        most_common_best = max(overall_tally.items(),
                               key=lambda kv: kv[1])[0]
    windows = [{"offset_years": off,
                "window": windowed[off].get("window"),
                "summary": windowed[off]["summary"]}
               for off in offsets]
    summary = {
        "tickers_compared": len(rows),
        "readable_tickers": len(readable_rows),
        "windows_compared": len(offsets),
        "readable_cells": sum(r["readable_windows"] for r in rows),
        "default_first_everywhere": sum(
            1 for r in readable_rows
            if r["verdict"] == "default first in every readable window"),
        "default_never_top_two": sum(
            1 for r in readable_rows
            if r["verdict"] == "default never top-2"),
        "mixed": sum(1 for r in readable_rows if r["verdict"] == "mixed"),
        "median_of_median_default_ranks": _median(
            [r["median_default_rank"] for r in readable_rows
             if r["median_default_rank"] is not None]),
        "median_of_median_pnl_gaps": _median(
            [r["median_pnl_gap"] for r in readable_rows
             if r["median_pnl_gap"] is not None]),
        "median_of_median_ror_gaps": _median(
            [r["median_ror_gap"] for r in readable_rows
             if r["median_ror_gap"] is not None]),
        "most_common_best": most_common_best,
        "best_tally": overall_tally,
    }
    return {"windows": windows, "rows": rows, "summary": summary}


def build_delta_compare_multiwindow_payload(windowed, cfg, deltas):
    """windowed: {offset: {"rows", "summary", "window"}} -> payload."""
    compared = compare_delta_compare_windows(windowed)
    # per_window keys are ints; JSON object keys must be strings, and
    # the renderer reads them back as strings too — normalize once.
    for row in compared["rows"]:
        row["per_window"] = {str(off): cell
                             for off, cell in row["per_window"].items()}
    return {
        "mode": "Multi-ticker delta-target comparison across windows",
        "deltas": deltas,
        "strategy": "cash-secured puts, "
                    f"{cfg['backtest'].get('entry_dte') or 'mid-band'} DTE",
        "assumptions": ASSUMPTIONS + [
            "Each window runs the v26 comparison unchanged (same grid, "
            "same rule); only within-ticker ranks and gaps are compared "
            "— across tickers and across windows. Absolute P&L is "
            "never pooled.",
            "Windows are calendar spans sliced from one fetched series "
            "per ticker. Offsets closer together than --years overlap "
            "and are not independent periods — space them at least "
            "--years apart (0,2,4 with --years 2). Each window's IV "
            "proxy warms up from within-window closes only.",
            "Per-ticker medians and counts use READABLE windows only "
            f"(default ran at least {MIN_REGIME_TRADES} trades); thin "
            "cells print but never count, the same rule the "
            "single-window summary uses.",
            "The model prices every strike at the SAME flat IV proxy; "
            "real downside skew understates shallow-delta premiums "
            "relative to deep ones (v7), so the shallow end of each "
            "sweep is the most model-sensitive in every window.",
            "Several windows agreeing is still not a rule — it is "
            "several forward tests of one convention. This mode never "
            "changes the live -0.30 target; any change is the owner's "
            "call, not a cron decision.",
        ],
        "windows": compared["windows"],
        "rows": compared["rows"],
        "summary": compared["summary"],
    }


def render_delta_compare_multiwindow_markdown(payload):
    """Human-readable delta comparison across windows."""
    offsets = [w["offset_years"] for w in payload["windows"]]
    lines = ["# Options Screener — Delta-Target Comparison Across "
             "Windows (research only)",
             "",
             "> **Model-based simulation.** Premiums are priced with "
             "Black-Scholes against an IV proxy (trailing realized vol "
             "x 1.15) — this is NOT historical option-chain data. v26 "
             "read the delta pattern on the recent window and v27 "
             "re-tested it once, two years earlier; this report runs "
             "the same comparison on several windows at once and "
             "counts the pattern per ticker instead of eyeballing "
             "separate reports.",
             "",
             f"**Strategy:** {payload['strategy']}",
             "**Deltas swept:** "
             + ", ".join(f"{d:.2f}" for d in payload["deltas"]) + ".",
             ""]
    for w in payload["windows"]:
        label = ("recent" if w["offset_years"] == 0
                 else f"{w['offset_years']}y ago")
        span = (f"{w['window']['start']} to {w['window']['end']}"
                if w.get("window") else "recent period")
        s = w["summary"]
        lines.append(f"- **Window {label}** ({span}): default ranks "
                     f"#1 on {s['default_first']} of "
                     f"{s['readable_tickers']} readable tickers, "
                     f"median rank "
                     + (f"#{s['median_default_rank']:.1f}"
                        if s["median_default_rank"] is not None else "—")
                     + f", most common best `{s['most_common_best']}`.")
    lines.append("")
    s = payload["summary"]
    lines.append("## Across-window summary")
    lines.append("")
    lines.append(f"- {s['tickers_compared']} tickers compared across "
                 f"{s['windows_compared']} windows "
                 f"({s['readable_cells']} readable ticker-windows).")
    if s["readable_tickers"]:
        lines.append(f"- Default first in every readable window: "
                     f"{s['default_first_everywhere']} tickers; never "
                     f"top-2: {s['default_never_top_two']}; mixed: "
                     f"{s['mixed']}.")
        lines.append(f"- Median of per-ticker median default ranks: "
                     f"#{s['median_of_median_default_ranks']:.1f}; "
                     f"median of median P&L gaps: "
                     f"${s['median_of_median_pnl_gaps']:+,.2f} per "
                     f"contract; median of median RoR gaps: "
                     f"{s['median_of_median_ror_gaps']:+.2%} per trade.")
        if s["most_common_best"] is not None:
            tally = s["best_tally"][s["most_common_best"]]
            lines.append(f"- Most common best delta across readable "
                         f"ticker-windows: `{s['most_common_best']}` "
                         f"on {tally} of {s['readable_cells']} — it "
                         "wins most often, not everywhere.")
    else:
        lines.append("- No ticker had a readable window; nothing to "
                     "read here.")
    lines.append("")
    lines.append("## Per ticker")
    lines.append("")
    header = "| Ticker |" + "".join(
        f" Rank {'recent' if off == 0 else f'-{off}y'} |"
        for off in offsets)
    header += " Median rank | Median P&L gap | Best tally | Verdict |"
    lines.append(header)
    lines.append("|--------|" + "----------|" * len(offsets)
                 + "-------------|---------------|------------|---------|")
    for row in payload["rows"]:
        cells = []
        for off in offsets:
            cell = row["per_window"].get(str(off))
            if cell is None:
                cells.append(" — ")
            elif cell["default_rank"] is None:
                cells.append(" — ")
            else:
                mark = " ⚠" if cell["thin"] else ""
                cells.append(f" #{cell['default_rank']}/"
                             f"{cell['deltas_ranked']}{mark} ")
        med_rank = (f"#{row['median_default_rank']:.1f}"
                    if row["median_default_rank"] is not None else "—")
        med_gap = (f"${row['median_pnl_gap']:+,.2f}"
                   if row["median_pnl_gap"] is not None else "—")
        tally = ", ".join(f"{k}×{n}" for k, n in
                          sorted(row["best_tally"].items())) or "—"
        lines.append(f"| {row['ticker']} |" + "|".join(cells)
                     + f"| {med_rank} | {med_gap} | {tally} | "
                     f"{row['verdict']} |")
    lines.append("")
    lines.append("⚠ = thin cell (default ran fewer than "
                 f"{MIN_REGIME_TRADES} trades); printed, never counted "
                 "in the medians or the summary.")
    lines.append("")
    lines.append("## How to read this")
    lines.append("")
    lines.append("- A default that is first or top-2 in every readable "
                 "window on most tickers is a robust convention; a "
                 "default that is never top-2 almost everywhere is a "
                 "rule worth re-examining — as a robustness question, "
                 "never as an instruction to move the live target.")
    lines.append("- Read the median RoR gap next to the median P&L "
                 "gap: a deeper delta winning on P&L in every window "
                 "while the RoR gap stays near zero bought the extra "
                 "premium with extra capital, in every period.")
    lines.append("- If the best delta changes from window to window "
                 "on the same ticker, the sweep is measuring period "
                 "noise, not a better strike rule — that is itself "
                 "the finding.")
    lines.append("- Windows spaced closer than --years overlap; "
                 "overlapping windows agreeing proves less than "
                 "independent ones agreeing.")
    lines.append("")
    lines.append("## Assumptions & limitations")
    lines.append("")
    for a in payload["assumptions"]:
        lines.append(f"- {a}")
    lines.append("")
    lines.append("_Educational research tool, not financial advice. "
                 "Options involve substantial risk of loss; "
                 "paper-trade before risking capital._")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# v29: transaction-cost sensitivity.
#
# Every backtest above assumes fills at model mid with no commissions
# (see ASSUMPTIONS). Premium selling lives or dies on exactly that
# assumption: the edge per trade is a fraction of the premium, and
# crossing a bid-ask spread takes a slice of the premium on entry and
# again on the buy-back. v29 re-prices the SAME simulated trades under
# a grid of slippage levels (a fraction of premium given up on each
# side) plus a per-contract commission, and solves for the breakeven
# slippage at which total model P&L reaches zero.
#
# The comparison that matters is against the live liquidity gate:
# config liquidity.max_spread_pct (10%) caps (ask-bid)/mid, so selling
# at the bid and buying back at the ask gives up at most ~5% of mid
# per side on a contract that just passes the gate. If breakeven
# slippage sits well above that half-spread, costs alone do not erase
# the model edge; if it sits below, the edge only exists at mid.
# Descriptive only — it changes no live gate.
# ---------------------------------------------------------------------------

DEFAULT_COST_SWEEP = {
    "slippage_pcts": [0.0, 0.05, 0.10, 0.15, 0.20],
    "commission_per_contract": 0.65,
}


def _trade_cost(trade, slippage_pct, commission_per_contract):
    """Dollar cost of one trade at a slippage level (per contract).

    Entry: the short put is sold below mid, giving up
    slippage_pct x premium. Exit: a trade closed early is bought back
    above mid, giving up slippage_pct x exit value, and pays a second
    commission. A trade held to expiry settles at intrinsic — no
    buy-back, so no exit slippage and no closing commission (any
    assignment fee is broker-specific and deliberately not modeled).
    """
    cost = 100 * slippage_pct * trade["premium_per_share"]
    cost += commission_per_contract
    if trade["exit_reason"] != "expired":
        cost += 100 * slippage_pct * trade["exit_value_per_share"]
        cost += commission_per_contract
    return cost


def apply_costs(trades, slippage_pct, commission_per_contract):
    """Copies of `trades` with P&L and return on risk net of costs.

    The input trades are never mutated. Each copy gains `cost_per_contract`
    so the drag is auditable trade by trade.
    """
    out = []
    for t in trades:
        cost = _trade_cost(t, slippage_pct, commission_per_contract)
        pnl = t["pnl_per_contract"] - cost
        adj = dict(t)
        adj["cost_per_contract"] = round(cost, 2)
        adj["pnl_per_contract"] = round(pnl, 2)
        adj["return_on_risk"] = round(pnl / (t["strike"] * 100), 4)
        out.append(adj)
    return out


def breakeven_slippage(trades, commission_per_contract):
    """Slippage fraction at which total net P&L reaches zero.

    Total cost is linear in slippage, so this is exact, not searched:
    breakeven = (gross P&L - total commissions) / slippage base, where
    the base is 100 x sum(premium + exit value of early-closed trades).
    Returns None when there is nothing to solve: no trades, a zero
    base, or gross P&L already at/below commissions alone (the model
    loses money before any slippage — breakeven is not a positive
    number worth printing).
    """
    if not trades:
        return None
    gross = sum(t["pnl_per_contract"] for t in trades)
    commissions = sum(
        commission_per_contract * (1 if t["exit_reason"] == "expired" else 2)
        for t in trades)
    base = 100 * sum(
        t["premium_per_share"]
        + (t["exit_value_per_share"] if t["exit_reason"] != "expired" else 0.0)
        for t in trades)
    if base <= 0 or gross - commissions <= 0:
        return None
    return round((gross - commissions) / base, 4)


def sweep_costs(trades, slippage_pcts, commission_per_contract):
    """Re-price one trade list at each slippage level.

    Returns {"rows": [...], "breakeven_slippage": float|None,
    "gross_premium": float}. Each row carries the net summary plus
    total/avg cost and `pnl_retained` — net total P&L as a fraction
    of the zero-slippage, zero-commission total (None when that total
    is not positive, where a retained fraction would mislead).
    """
    gross_total = sum(t["pnl_per_contract"] for t in trades)
    rows = []
    for slip in slippage_pcts:
        adj = apply_costs(trades, slip, commission_per_contract)
        total_cost = sum(t["cost_per_contract"] for t in adj)
        summary = summarize(adj)
        rows.append({
            "slippage_pct": slip,
            "summary": summary,
            "total_cost": round(total_cost, 2),
            "avg_cost_per_trade": (round(total_cost / len(adj), 2)
                                   if adj else None),
            "pnl_retained": (round(summary["total_pnl"] / gross_total, 4)
                             if gross_total > 0 else None),
        })
    return {
        "rows": rows,
        "breakeven_slippage": breakeven_slippage(
            trades, commission_per_contract),
        "gross_premium": round(
            100 * sum(t["premium_per_share"] for t in trades), 2),
    }


def build_cost_sweep_payload(results, cfg, slippage_pcts,
                             commission_per_contract):
    """results: {ticker: sweep_costs(...)} -> JSON report payload."""
    max_spread = cfg.get("liquidity", {}).get("max_spread_pct")
    return {
        "mode": "transaction-cost sensitivity sweep",
        "slippage_pcts": slippage_pcts,
        "commission_per_contract": commission_per_contract,
        "liquidity_max_spread_pct": max_spread,
        "half_spread_pct": (round(max_spread / 2, 4)
                            if max_spread is not None else None),
        "strategy": "cash-secured puts: ~30 delta, "
                    f"{cfg['backtest'].get('entry_dte') or 'mid-band'} DTE",
        "assumptions": ASSUMPTIONS + [
            "Costs are applied to the SAME simulated trades at every "
            "level — entries, strikes and exits do not change; only "
            "the fills get worse. In reality worse fills can also "
            "change which exit triggers first; that second-order "
            "effect is not modeled.",
            "Slippage is a fraction of premium given up per side: "
            "sell at premium x (1 - s), buy back at exit value x "
            "(1 + s). Trades held to expiry settle at intrinsic and "
            "pay no exit slippage or closing commission; assignment "
            "fees are broker-specific and not modeled.",
            "The live liquidity gate caps (ask-bid)/mid at "
            "liquidity.max_spread_pct, so crossing the full spread "
            "on a just-passing contract costs about half that per "
            "side — compare breakeven slippage against that "
            "half-spread, not against zero.",
            "Breakeven slippage is exact arithmetic on model P&L, "
            "not a forecast: a high breakeven means costs alone do "
            "not erase the MODEL edge, which itself rests on the "
            "flat-IV proxy above.",
        ],
        "tickers": results,
    }


def _cost_row_md(row):
    s = row["summary"]
    if s["trades"] == 0:
        return f"| {row['slippage_pct']:.0%} | 0 | — | — | — | — | — |"
    retained = (f"{row['pnl_retained']:.0%}"
                if row["pnl_retained"] is not None else "—")
    return (f"| {row['slippage_pct']:.0%} | {s['trades']} | "
            f"{s['win_rate']:.1%} | ${s['total_pnl']:+,.2f} | "
            f"${row['total_cost']:,.2f} | "
            f"${row['avg_cost_per_trade']:,.2f} | {retained} |")


def render_cost_sweep_markdown(payload):
    """Human-readable transaction-cost sweep report."""
    lines = ["# Options Screener — Transaction-Cost Sensitivity "
             "(research only)",
             "",
             "> **Model-based simulation.** Every other backtest in "
             "this repo fills at model mid with no commissions. This "
             "one re-prices the same trades giving up a slice of "
             "premium on each side, plus commission, and solves for "
             "the slippage at which the model edge reaches zero.",
             "",
             f"**Strategy:** {payload['strategy']}",
             f"**Commission:** ${payload['commission_per_contract']:.2f} "
             "per contract per side (closing commission only when a "
             "trade is bought back early).",
             ""]
    if payload["half_spread_pct"] is not None:
        lines.append(
            f"**Live-gate yardstick:** the liquidity gate allows a "
            f"spread up to {payload['liquidity_max_spread_pct']:.0%} "
            f"of mid, so crossing it costs about "
            f"{payload['half_spread_pct']:.1%} of premium per side. "
            "Breakeven slippage above that means costs alone do not "
            "erase the model edge; below it, the edge exists only "
            "near mid.")
        lines.append("")
    for ticker, res in payload["tickers"].items():
        lines.append(f"## {ticker}")
        lines.append("")
        lines.append("| Slippage/side | Trades | Win rate | Net P&L | "
                     "Total cost | Avg cost/trade | P&L retained |")
        lines.append("|---------------|--------|----------|---------|"
                     "------------|----------------|--------------|")
        for row in res["rows"]:
            lines.append(_cost_row_md(row))
        lines.append("")
        be = res["breakeven_slippage"]
        if be is None:
            lines.append(
                "Breakeven slippage: **none** — gross model P&L does "
                "not clear commissions alone on this window, so there "
                "is no positive slippage level to solve for.")
        else:
            lines.append(
                f"Breakeven slippage: **{be:.1%} of premium per side** "
                f"(gross premium collected ${res['gross_premium']:,.2f} "
                "per contract across all trades).")
        lines.append("")
    lines.append("## How to read this")
    lines.append("")
    lines.append("- Read the row nearest the live-gate half-spread "
                 "first: that is roughly the worst fill the screener's "
                 "own liquidity filter allows, on both sides.")
    lines.append("- P&L retained falls faster than slippage rises "
                 "because the buy-back side is charged on the exit "
                 "value too — a trade closed at a loss pays slippage "
                 "on a larger number than it collected.")
    lines.append("- A breakeven far above the half-spread does not "
                 "make the strategy good; it only removes one "
                 "objection (costs) from a model whose IV proxy and "
                 "flat-IV pricing carry their own error.")
    lines.append("")
    lines.append("## Assumptions & limitations")
    lines.append("")
    for a in payload["assumptions"]:
        lines.append(f"- {a}")
    lines.append("")
    lines.append("_Educational research tool, not financial advice. "
                 "Options involve substantial risk of loss; "
                 "paper-trade before risking capital._")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# v30: cost-adjusted CSP vs bull-put-spread head-to-head.
#
# v20 compared the two structures gross (mid fills, no commissions) and
# v29 priced transaction costs on the CSP alone. Neither answers the
# question the pair leaves open: does the v20 winner still win once
# fills cost money? The structures do not pay the same toll. A CSP
# crosses ONE bid-ask spread and pays one commission per side; a bull
# put spread crosses TWO (sell the short leg below mid, buy the long
# leg above mid, and reverse both on an early close) and pays two
# commissions per side. Costing the spread on its NET credit — the
# only premium field it carried before v30 — would understate that
# toll, because slippage is charged on each leg's gross value, and
# the legs are each larger than the net. simulate_spread_trade now
# records the gross leg values so this mode can charge them honestly.
#
# v30 re-prices the SAME v20 trades (same schedule, strikes, exits)
# under the v29 slippage grid, per structure, and reports: net P&L per
# structure at each level, each structure's exact breakeven slippage,
# the winner gross vs at the live-gate half-spread yardstick, and the
# flip slippage — the exact level at which the gross ranking reverses,
# solved in closed form because both net P&Ls are linear in slippage.
# Descriptive only: it changes no live gate and picks no structure;
# which structure to run is the owner's call.
# ---------------------------------------------------------------------------


def _structure_cost_components(trade, structure):
    """(slippage base in dollars, commission count) for one trade.

    The slippage base is what a 100%-of-premium slippage would cost:
    100 x the gross per-share values crossed. CSP: the premium, plus
    the exit value on an early close. Spread: BOTH legs at entry
    (short premium + long premium), plus both legs at exit on an
    early close. A trade held to expiry settles at intrinsic — no
    exit crossing, no closing commission(s). Spread trades without
    the v30 leg fields raise instead of silently costing on the net
    credit, which would understate the drag.
    """
    if structure == "csp":
        base = 100 * trade["premium_per_share"]
        commissions = 1
        if trade["exit_reason"] != "expired":
            base += 100 * trade["exit_value_per_share"]
            commissions += 1
        return base, commissions
    if structure == "spread":
        leg_fields = ("short_premium_per_share", "long_premium_per_share",
                      "exit_short_value_per_share",
                      "exit_long_value_per_share")
        missing = [f for f in leg_fields if f not in trade]
        if missing:
            raise ValueError(
                "spread trade is missing gross leg fields "
                f"{missing}: costing on the net credit would understate "
                "the two-leg drag (re-simulate with the current "
                "simulate_spread_trade)")
        base = 100 * (trade["short_premium_per_share"]
                      + trade["long_premium_per_share"])
        commissions = 2
        if trade["exit_reason"] != "expired":
            base += 100 * (trade["exit_short_value_per_share"]
                           + trade["exit_long_value_per_share"])
            commissions += 2
        return base, commissions
    raise ValueError(f"unknown structure {structure!r}: want 'csp' "
                     "or 'spread'")


def apply_structure_costs(trades, structure, slippage_pct,
                          commission_per_contract):
    """Copies of `trades` with P&L net of structure-aware costs.

    Input trades are never mutated. Each copy gains
    `cost_per_contract`. Return on risk is recomputed on the same
    capital base the gross trade used: strike x 100 for the CSP,
    max loss per contract for the spread.
    """
    out = []
    for t in trades:
        base, n_commissions = _structure_cost_components(t, structure)
        cost = slippage_pct * base + n_commissions * commission_per_contract
        pnl = t["pnl_per_contract"] - cost
        adj = dict(t)
        adj["cost_per_contract"] = round(cost, 2)
        adj["pnl_per_contract"] = round(pnl, 2)
        capital = (t["strike"] * 100 if structure == "csp"
                   else t["max_loss_per_contract"])
        adj["return_on_risk"] = (round(pnl / capital, 4)
                                 if capital > 0 else None)
        out.append(adj)
    return out


def _net_pnl_line(trades, structure, commission_per_contract):
    """(intercept, slope) of total net P&L as a function of slippage.

    Net(s) = gross - commissions - s x slippage base. Both structures
    are lines in s, which is what makes breakeven and flip exact.
    """
    gross = sum(t["pnl_per_contract"] for t in trades)
    base = 0.0
    commissions = 0.0
    for t in trades:
        b, n = _structure_cost_components(t, structure)
        base += b
        commissions += n * commission_per_contract
    return gross - commissions, -base


def structure_breakeven_slippage(trades, structure,
                                 commission_per_contract):
    """Slippage fraction at which this structure's net P&L hits zero.

    Same contract as v29's breakeven_slippage: None when there are no
    trades, the slippage base is zero, or gross P&L does not clear
    commissions alone.
    """
    if not trades:
        return None
    intercept, slope = _net_pnl_line(trades, structure,
                                     commission_per_contract)
    if slope >= 0 or intercept <= 0:
        return None
    return round(intercept / -slope, 4)


def flip_slippage(csp_trades, spread_trades, commission_per_contract):
    """Slippage at which the CSP-vs-spread net ranking reverses.

    Solves net_csp(s) == net_spread(s) exactly. Returns the crossing
    when it sits at a non-negative slippage (below it one structure
    leads, above it the other does); None when the lines are parallel
    (equal slippage bases — costs can never flip the ranking) or the
    crossing is negative (the gross leader also has the smaller cost
    slope, so costs only widen its lead).
    """
    if not csp_trades or not spread_trades:
        return None
    c_int, c_slope = _net_pnl_line(csp_trades, "csp",
                                   commission_per_contract)
    s_int, s_slope = _net_pnl_line(spread_trades, "spread",
                                   commission_per_contract)
    if math.isclose(c_slope, s_slope, rel_tol=1e-9, abs_tol=1e-9):
        return None
    crossing = (s_int - c_int) / (c_slope - s_slope)
    if crossing < 0:
        return None
    return round(crossing, 4)


def _winner(csp_total, spread_total):
    if csp_total > spread_total:
        return "csp"
    if spread_total > csp_total:
        return "spread"
    return "tie"


def sweep_structure_costs(comparison, slippage_pcts,
                          commission_per_contract, yardstick_slippage=None):
    """Re-price one v20 comparison under the slippage grid.

    `comparison` is a compare_structures() result. Returns per-level
    rows (net summary + total/avg cost per structure, winner, gap),
    each structure's breakeven, the flip slippage, and — when a
    yardstick slippage is given (half the live liquidity gate) — the
    winner and net P&Ls at exactly that level, solved from the lines
    rather than read off the nearest grid row.
    """
    sides = {}
    for structure in ("csp", "spread"):
        trades = comparison[structure]["trades"]
        rows = []
        for slip in slippage_pcts:
            adj = apply_structure_costs(trades, structure, slip,
                                        commission_per_contract)
            total_cost = sum(t["cost_per_contract"] for t in adj)
            summary = (summarize(adj) if structure == "csp"
                       else summarize_spreads(adj))
            rows.append({
                "slippage_pct": slip,
                "summary": summary,
                "total_cost": round(total_cost, 2),
                "avg_cost_per_trade": (round(total_cost / len(adj), 2)
                                       if adj else None),
            })
        sides[structure] = {
            "trades": len(trades),
            "gross_total_pnl": comparison[structure]["summary"]["total_pnl"],
            "avg_max_loss_per_contract":
                comparison[structure]["avg_max_loss_per_contract"],
            "skipped": comparison[structure]["skipped"],
            "breakeven_slippage": structure_breakeven_slippage(
                trades, structure, commission_per_contract),
            "rows": rows,
        }
    levels = []
    for i, slip in enumerate(slippage_pcts):
        c_total = sides["csp"]["rows"][i]["summary"]["total_pnl"]
        s_total = sides["spread"]["rows"][i]["summary"]["total_pnl"]
        levels.append({
            "slippage_pct": slip,
            "csp_net_total_pnl": c_total,
            "spread_net_total_pnl": s_total,
            "gap_csp_minus_spread": round(c_total - s_total, 2),
            "winner": _winner(c_total, s_total),
        })
    yardstick = None
    if yardstick_slippage is not None:
        nets = {}
        for structure in ("csp", "spread"):
            intercept, slope = _net_pnl_line(
                comparison[structure]["trades"], structure,
                commission_per_contract)
            nets[structure] = round(intercept
                                    + slope * yardstick_slippage, 2)
        yardstick = {
            "slippage_pct": yardstick_slippage,
            "csp_net_total_pnl": nets["csp"],
            "spread_net_total_pnl": nets["spread"],
            "gap_csp_minus_spread": round(nets["csp"] - nets["spread"], 2),
            "winner": _winner(nets["csp"], nets["spread"]),
        }
    return {
        "attempts": comparison["attempts"],
        "skew": comparison["skew"],
        "width_pct": comparison["width_pct"],
        "gross_winner": _winner(sides["csp"]["gross_total_pnl"],
                                sides["spread"]["gross_total_pnl"]),
        "flip_slippage": flip_slippage(comparison["csp"]["trades"],
                                       comparison["spread"]["trades"],
                                       commission_per_contract),
        "yardstick": yardstick,
        "levels": levels,
        "csp": sides["csp"],
        "spread": sides["spread"],
    }


def build_structure_cost_payload(results, cfg, skew, width_pct,
                                 slippage_pcts, commission_per_contract):
    """results: {ticker: sweep_structure_costs(...)} -> JSON payload."""
    max_spread = cfg.get("liquidity", {}).get("max_spread_pct")
    half_spread = (round(max_spread / 2, 4)
                   if max_spread is not None else None)
    readable = [r for r in results.values()
                if r["csp"]["trades"] and r["spread"]["trades"]]
    summary = {
        "tickers": len(results),
        "readable_tickers": len(readable),
        "gross_winner_counts": {
            w: sum(1 for r in readable if r["gross_winner"] == w)
            for w in ("csp", "spread", "tie")},
        "yardstick_winner_counts": (
            {w: sum(1 for r in readable
                    if r["yardstick"] and r["yardstick"]["winner"] == w)
             for w in ("csp", "spread", "tie")}
            if half_spread is not None else None),
        "flips_at_or_below_yardstick": (
            sum(1 for r in readable
                if r["flip_slippage"] is not None
                and r["flip_slippage"] <= half_spread)
            if half_spread is not None else None),
    }
    return {
        "mode": "cost-adjusted CSP vs bull-put-spread head-to-head",
        "skew": skew,
        "width_pct": width_pct,
        "slippage_pcts": slippage_pcts,
        "commission_per_contract": commission_per_contract,
        "liquidity_max_spread_pct": max_spread,
        "half_spread_pct": half_spread,
        "strategy": "same ~30-delta short put, "
                    f"{cfg['backtest'].get('entry_dte') or 'mid-band'} DTE, "
                    "same attempt schedule, same exit rules — v20's "
                    "trades re-priced under v29's cost grid, charged "
                    "per leg",
        "summary": summary,
        "assumptions": ASSUMPTIONS + [
            "Costs are applied to the SAME v20 trades at every level — "
            "entries, strikes and exits do not change; only the fills "
            "get worse. In reality worse fills can also change which "
            "exit triggers first; that second-order effect is not "
            "modeled (same caveat as v29).",
            "The CSP crosses one bid-ask spread per side and pays one "
            "commission per side. The spread crosses TWO — short leg "
            "and long leg, each charged slippage on its own gross "
            "value, not on the net credit — and pays two commissions "
            "per side. Trades held to expiry settle at intrinsic and "
            "pay no exit crossing or closing commission(s).",
            "Slippage is a fraction of each crossed leg's value given "
            "up per side. The live liquidity gate caps (ask-bid)/mid "
            "at liquidity.max_spread_pct, so crossing the full spread "
            "on a just-passing contract costs about half that per "
            "side — the yardstick row. Real fills on liquid names "
            "often land nearer mid, and multi-leg orders can price "
            "better than leg-by-leg crossing; this mode charges the "
            "pessimistic leg-by-leg toll on purpose.",
            "Flip slippage is exact arithmetic on model P&L (both net "
            "P&Ls are linear in slippage), not a forecast. A flip "
            "below the yardstick means the gross ranking does not "
            "survive gate-worst fills; no flip means costs alone never "
            "reverse it. Neither picks a structure — capital at risk "
            "still differs by construction (avg max loss is printed), "
            "and avg return on risk is still not comparable across "
            "structures.",
        ],
        "tickers": results,
    }


def _structure_cost_level_md(level, res):
    i = res["levels"].index(level)
    c_cost = res["csp"]["rows"][i]["total_cost"]
    s_cost = res["spread"]["rows"][i]["total_cost"]
    winner = {"csp": "CSP", "spread": "spread", "tie": "tie"}[level["winner"]]
    return (f"| {level['slippage_pct']:.0%} | "
            f"${level['csp_net_total_pnl']:+,.2f} | "
            f"${level['spread_net_total_pnl']:+,.2f} | "
            f"${level['gap_csp_minus_spread']:+,.2f} | {winner} | "
            f"${c_cost:,.2f} | ${s_cost:,.2f} |")


def render_structure_cost_markdown(payload):
    """Human-readable cost-adjusted head-to-head report."""
    lines = ["# Options Screener — CSP vs Spread, Net of Costs "
             "(research only)",
             "",
             "> **Model-based simulation.** v20 compared the structures "
             "gross and v29 priced costs on the CSP alone. This mode "
             "re-prices the same head-to-head trades under the cost "
             "grid, charging the spread for both legs it crosses — "
             "the toll is not the same, so the gross winner is not "
             "automatically the net winner.",
             "",
             f"**Strategy:** {payload['strategy']}",
             f"**Spread skew:** {payload['skew']}. **Spread width:** "
             f"{payload['width_pct']:.0%} of the short strike. "
             f"**Commission:** ${payload['commission_per_contract']:.2f} "
             "per contract per leg per side.",
             ""]
    if payload["half_spread_pct"] is not None:
        lines.append(
            f"**Live-gate yardstick:** the liquidity gate allows a "
            f"spread up to {payload['liquidity_max_spread_pct']:.0%} "
            f"of mid, so crossing it costs about "
            f"{payload['half_spread_pct']:.1%} per side per leg. The "
            "yardstick winner below is solved at exactly that level, "
            "not read off the nearest grid row.")
        lines.append("")
    s = payload["summary"]
    if s["readable_tickers"]:
        lines.append(
            f"**Across {s['readable_tickers']} readable tickers:** "
            f"gross winner CSP {s['gross_winner_counts']['csp']}, "
            f"spread {s['gross_winner_counts']['spread']}, "
            f"tie {s['gross_winner_counts']['tie']}.")
        if s["yardstick_winner_counts"] is not None:
            lines.append(
                f"At the yardstick: CSP "
                f"{s['yardstick_winner_counts']['csp']}, spread "
                f"{s['yardstick_winner_counts']['spread']}, tie "
                f"{s['yardstick_winner_counts']['tie']}; "
                f"{s['flips_at_or_below_yardstick']} ranking(s) flip "
                "at or below the yardstick.")
        lines.append("")
    for ticker, res in payload["tickers"].items():
        lines.append(f"## {ticker} — {res['attempts']} entry attempts")
        lines.append("")
        for label, key in (("Cash-secured put", "csp"),
                           ("Bull put spread", "spread")):
            side = res[key]
            be = side["breakeven_slippage"]
            be_txt = (f"{be:.1%}/side" if be is not None
                      else "none (gross P&L under commissions)")
            max_loss = side["avg_max_loss_per_contract"]
            max_loss_txt = (f"${max_loss:,.2f}" if max_loss is not None
                            else "—")
            lines.append(
                f"- {label}: {side['trades']} trades, gross "
                f"${side['gross_total_pnl']:+,.2f}, avg max loss "
                f"{max_loss_txt}, breakeven slippage {be_txt}.")
        lines.append("")
        lines.append("| Slippage/side/leg | CSP net P&L | Spread net P&L "
                     "| Gap (CSP − spread) | Winner | CSP cost | "
                     "Spread cost |")
        lines.append("|-------------------|-------------|----------------"
                     "|--------------------|--------|----------|"
                     "-------------|")
        for level in res["levels"]:
            lines.append(_structure_cost_level_md(level, res))
        lines.append("")
        gross = {"csp": "CSP", "spread": "spread",
                 "tie": "neither (tie)"}[res["gross_winner"]]
        flip = res["flip_slippage"]
        if flip is None:
            lines.append(
                f"Reading for {ticker}: gross winner {gross}; no flip — "
                "costs alone never reverse the ranking on these trades "
                "(the gross leader's cost slope is not steeper).")
        else:
            lines.append(
                f"Reading for {ticker}: gross winner {gross}; the "
                f"ranking flips at {flip:.1%} slippage per side per "
                "leg — below that the gross winner still leads net, "
                "above it the other structure does.")
        if res["yardstick"] is not None:
            y = res["yardstick"]
            yw = {"csp": "CSP", "spread": "spread",
                  "tie": "tie"}[y["winner"]]
            lines.append(
                f"At the {y['slippage_pct']:.1%} yardstick: CSP "
                f"${y['csp_net_total_pnl']:+,.2f} vs spread "
                f"${y['spread_net_total_pnl']:+,.2f} — {yw} leads by "
                f"${abs(y['gap_csp_minus_spread']):,.2f} per contract. "
                "Capital at risk still differs by construction; "
                "compare the dollar columns and avg max loss, not "
                "return-on-risk percentages.")
        lines.append("")
    lines.append("## How to read this")
    lines.append("")
    lines.append("- The spread's cost column grows faster than the "
                 "CSP's because it crosses two spreads and pays two "
                 "commissions per side — that asymmetry, not the "
                 "strategy, is what a flip measures.")
    lines.append("- A flip far above the yardstick means the gross "
                 "ranking is cost-robust; a flip below it means the "
                 "gross winner only wins at fills better than the "
                 "live gate guarantees.")
    lines.append("- Net winner is still not a recommendation: the "
                 "spread risks width minus credit, the CSP roughly "
                 "the strike. Which trade-off to run is the owner's "
                 "call, and this mode changes no live gate.")
    lines.append("")
    lines.append("## Assumptions & limitations")
    lines.append("")
    for a in payload["assumptions"]:
        lines.append(f"- {a}")
    lines.append("")
    lines.append("_Educational research tool, not financial advice. "
                 "Options involve substantial risk of loss; "
                 "paper-trade before risking capital._")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry-DTE sensitivity sweep (v31)
#
# The live screener accepts expiries 30-45 DTE and the backtester enters
# at a fixed 35, but that band has never been tested the way the exit
# rules (v5) and the delta target (v25) have. Entry DTE changes three
# things at once, and the report shows all three because ranking on
# total P&L alone would mislead:
#   1. Premium: a longer-dated ~30-delta put collects more premium.
#   2. Time in trade: the 21-DTE manage rule means a 30-DTE entry is
#      force-managed after ~9 trading days, a 45-DTE entry after ~24
#      (unless the 50% profit target fires first), so longer entries
#      run fewer trades and tie cash-secured capital up longer.
#   3. Capital efficiency: total P&L per unit of capital-time. Each
#      trade occupies strike x 100 of cash for days_held trading days;
#      annualized return on capital divides total P&L by those
#      capital-days (252 trading days per year). A DTE can win on
#      total P&L only by occupying capital longer -- the efficiency
#      column is what exposes that.
# Entry days shift across DTEs because exit timing differs (same caveat
# as v7/v25), so trade counts differ by construction here, not by
# accident: that difference IS part of the DTE effect.
#
# Honest limits: DTEs at or below the manage-DTE exit are rejected --
# the time exit would fire on the first mark, so the row would measure
# the exit rule, not the entry. The flat-IV model also prices every
# expiry at the same IV proxy, so it cannot see a real term structure
# (v24 measures that live); if front expiries are systematically richer
# in the market, this sweep understates the short end. Descriptive
# only -- it never changes the live 30-45 band or the 35 default.
#
# Model-based like the rest of the backtester: Black-Scholes premiums
# against the trailing-realized-vol IV proxy, no commissions/slippage.
# Signals only -- never places orders, holds no broker credentials.
# ---------------------------------------------------------------------------

DEFAULT_DTE_GRID = {
    "dtes": [30, 35, 40, 45],
}

TRADING_DAYS_PER_YEAR = 252


def dte_key(entry_dte):
    """Human + JSON-friendly key for one entry DTE."""
    return f"dte={int(entry_dte)}"


def default_entry_dte(cfg):
    """The backtester's configured entry DTE (mid-band if unset)."""
    bt = cfg["backtest"]
    return bt.get("entry_dte") or (cfg["strategy"]["dte_min"]
                                   + cfg["strategy"]["dte_max"]) // 2


def default_dte_key(cfg):
    """The DTE key matching the config's current entry DTE."""
    return dte_key(default_entry_dte(cfg))


def capital_efficiency(trades):
    """P&L per unit of cash-secured capital-time for a trade list.

    Returns {"capital_days": ..., "annualized_return_on_capital": ...}.
    Capital per trade is strike x 100 (the cash a CSP sets aside),
    occupied for days_held trading days. Annualizing divides total P&L
    by capital-days / 252. None when no capital was ever occupied --
    never a fake zero.
    """
    capital_days = sum(t["strike"] * 100 * t["days_held"] for t in trades)
    if capital_days <= 0:
        return {"capital_days": 0.0,
                "annualized_return_on_capital": None}
    total = sum(t["pnl_per_contract"] for t in trades)
    return {
        "capital_days": round(capital_days, 2),
        "annualized_return_on_capital": round(
            total / (capital_days / TRADING_DAYS_PER_YEAR), 4),
    }


def sweep_dtes(prices, cfg, dtes):
    """Run the simulation once per entry DTE in `dtes`.

    Returns {dte_key: {"trades", "summary", "entry_dte", "efficiency"}}.
    Raises ValueError for a DTE at or below the manage-DTE exit: the
    time exit would fire on the first mark, so that row would measure
    the exit rule, not the entry. The config is never mutated; delta,
    IV proxy and exit rules are identical across DTEs.
    """
    manage_dte = cfg["exits"]["manage_dte"]
    out = {}
    for d in dtes:
        d = int(d)
        if d <= manage_dte:
            raise ValueError(
                f"entry DTE {d} is at or below the manage-DTE exit "
                f"({manage_dte}); the time exit would fire on the "
                f"first mark, so the row would measure the exit "
                f"rule, not the entry")
        trades = simulate(prices, cfg, entry_dte=d)
        out[dte_key(d)] = {
            "trades": trades,
            "summary": summarize(trades),
            "entry_dte": d,
            "efficiency": capital_efficiency(trades),
        }
    return out


def rank_dte_sweep(sweep_results, default_key):
    """Rank entry DTEs by total P&L, flagging the config default.

    Rows also carry `efficiency_rank` (by annualized return on
    capital, None-efficiency rows last) so a DTE that wins on total
    P&L only by occupying capital longer is visible as such, plus
    `delta_vs_default` and the assigned count.
    """
    default_total = sweep_results[default_key]["summary"]["total_pnl"]
    rows = []
    for key, res in sweep_results.items():
        s = res["summary"]
        rows.append({
            "key": key,
            "entry_dte": res["entry_dte"],
            "summary": s,
            "efficiency": res["efficiency"],
            "assigned": sum(1 for t in res["trades"] if t["assigned"]),
            "is_default": key == default_key,
            "delta_vs_default": round(s["total_pnl"] - default_total, 2),
        })
    by_efficiency = sorted(
        rows,
        key=lambda r: (r["efficiency"]["annualized_return_on_capital"]
                       is not None,
                       r["efficiency"]["annualized_return_on_capital"]
                       or 0.0),
        reverse=True)
    for i, r in enumerate(by_efficiency, 1):
        r["efficiency_rank"] = i
    rows.sort(key=lambda r: r["summary"]["total_pnl"], reverse=True)
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


def build_dte_sweep_payload(sweeps, cfg, dtes, window=None):
    """sweeps: {ticker: ranked rows} -> JSON-serializable report payload.

    `window` is the optional {"start", "end", "years", "offset_years"}
    dict of a v32 re-test window; when present the payload records it
    and the re-test assumption replaces the "re-test before trusting"
    line, since this run IS that re-test (the v27 pattern, applied to
    the v31 entry-DTE sweep).
    """
    retest_note = (
        "Re-test the sweep on a different window before trusting any "
        "pattern here -- the v31 reading (the long end winning most "
        "often, the 35 default last on a third of tickers) is one "
        "period's result, not a rule."
    )
    if window is not None:
        retest_note = (
            f"This run IS that re-test: the same grid, same rule, on "
            f"the {window['years']}-year window {window['start']} to "
            f"{window['end']}, ending {window['offset_years']} year(s) "
            "ago. Compare its rankings against the v31 sweep on the "
            "recent window before trusting either -- one period "
            "agreeing is still not a rule, and the flat-IV model "
            "still cannot see term structure in either window."
        )
    payload = {
        "mode": "entry-DTE sensitivity sweep",
        "dtes": [int(d) for d in dtes],
        "strategy": "cash-secured puts, "
                    f"{cfg['strategy']['target_delta']:.2f} delta",
        "assumptions": ASSUMPTIONS + [
            "Sweep varies ONLY the entry DTE; delta target, IV proxy "
            "and exit rules (50% profit / manage-DTE / loss multiple) "
            "are identical across DTEs.",
            "A longer entry collects more premium but is managed "
            "later, so it runs fewer trades and occupies "
            "cash-secured capital (strike x 100) for more trading "
            "days. Read annualized return on capital (total P&L per "
            "capital-day, 252 trading days/year) next to total P&L: "
            "a DTE that wins on P&L only by occupying capital longer "
            "loses on efficiency.",
            "Trade counts differ across DTEs by construction -- "
            "exit timing sets the next entry -- and that difference "
            "is part of the DTE effect, not noise to normalize away.",
            "The model prices every expiry at the SAME flat IV proxy, "
            "so it cannot see a real IV term structure (v24 measures "
            "that live). If front expiries are systematically richer "
            "in the market, this sweep understates the short end.",
            "Rankings describe the model on this period, not "
            "expected returns; use them to check robustness (default "
            "near the top on both rankings, smooth neighbors), not "
            "to pick a 'winner'. " + retest_note,
        ],
        "tickers": sweeps,
    }
    if window is not None:
        payload["window"] = window
    return payload


def _dte_row_md(row):
    s = row["summary"]
    mark = " ★ default" if row["is_default"] else ""
    assigned = (f"{row['assigned']}/{s['trades']}"
                if s["trades"] else "—")
    eff = row["efficiency"]["annualized_return_on_capital"]
    eff_cell = f"{eff:+.2%}" if eff is not None else "—"
    if s["trades"] == 0:
        return (f"| {row['rank']} | `{row['key']}`{mark} | 0 | — | — |"
                f" — | — | — | {eff_cell} | — | — | {assigned} |")
    return (f"| {row['rank']} | `{row['key']}`{mark} | {s['trades']} | "
            f"{s['win_rate']:.1%} | ${s['total_pnl']:+,.2f} | "
            f"${row['delta_vs_default']:+,.2f} | "
            f"{s['avg_return_on_risk']:+.2%} | {s['avg_days_held']:.0f} | "
            f"{eff_cell} (#{row['efficiency_rank']}) | "
            f"${s['worst_trade']:+,.2f} | ${s['max_drawdown']:,.2f} | "
            f"{assigned} |")


def render_dte_sweep_markdown(payload):
    """Human-readable entry-DTE sweep report."""
    lines = ["# Options Screener — Entry-DTE Sensitivity Sweep "
             "(research only)",
             "",
             "> **Model-based simulation.** Premiums are priced with "
             "Black-Scholes against an IV proxy (trailing realized "
             "vol x 1.15) — this is NOT historical option-chain "
             "data. The sweep answers one question: is the "
             "backtester's fixed entry DTE (inside the live 30–45 "
             "band) robust, or does performance hinge on where in "
             "the band entries land? A longer entry collects more "
             "premium but occupies cash-secured capital longer — "
             "read annualized return on capital next to total P&L.",
             "",
             f"**Strategy:** {payload['strategy']}",
             "**Entry DTEs swept:** "
             + ", ".join(str(d) for d in payload["dtes"]) + ".",
             ""]
    if payload.get("window"):
        w = payload["window"]
        lines.append(f"**Window:** {w['start']} to {w['end']} -- a "
                     f"{w['years']}-year window ending "
                     f"{w['offset_years']} year(s) ago. Same grid, same "
                     "rule as the v31 sweep on the recent window: "
                     "this is the re-test, not a new rule.")
        lines.append("")
    for ticker, rows in payload["tickers"].items():
        lines.append(f"## {ticker}")
        lines.append("")
        lines.append("| Rank | Entry DTE | Trades | Win rate | "
                     "Total P&L | Δ vs default | Avg RoR | "
                     "Avg days | Ann. return on capital | Worst | "
                     "Max DD | Assigned |")
        lines.append("|------|-----------|--------|----------|"
                     "-----------|--------------|---------|----------|"
                     "------------------------|-------|--------|"
                     "----------|")
        for row in rows:
            lines.append(_dte_row_md(row))
        best = rows[0]
        default = next(r for r in rows if r["is_default"])
        eff_best = min(rows, key=lambda r: r["efficiency_rank"])
        lines.append("")
        lines.append(
            f"Best total P&L: `{best['key']}` at "
            f"${best['summary']['total_pnl']:+,.2f} "
            f"({best['summary']['trades']} trades). "
            f"Best capital efficiency: `{eff_best['key']}`"
            + (f" at {eff_best['efficiency']['annualized_return_on_capital']:+.2%} "
               f"annualized on capital-days. "
               if eff_best["efficiency"]["annualized_return_on_capital"]
               is not None else " (no capital occupied). ")
            + f"Default (`{default['key']}`) ranks "
              f"#{default['rank']} of {len(rows)} on total P&L "
              f"(${default['summary']['total_pnl']:+,.2f}) and "
              f"#{default['efficiency_rank']} on efficiency.")
        lines.append("")
    lines.append("## How to read this")
    lines.append("")
    lines.append("- Default near the top on BOTH rankings with smooth "
                 "neighbors → the fixed entry DTE is robust, not "
                 "overfit to one expiry.")
    lines.append("- A longer DTE winning on total P&L but losing on "
                 "annualized return on capital bought its P&L with "
                 "capital-time: fewer, longer trades. A shorter DTE "
                 "winning on efficiency but losing on total P&L "
                 "recycled capital faster but collected less per "
                 "cycle — and pays the bid-ask spread more often, "
                 "which this gross model does not charge (v29 "
                 "prices that).")
    lines.append("- Avg days held shows the manage-DTE rule at work: "
                 "entries are force-managed at the manage DTE "
                 "unless the profit target fires first, so days "
                 "held grows with entry DTE but by less than the "
                 "DTE gap.")
    lines.append("- The flat-IV model cannot see a real term "
                 "structure; if front expiries trade richer (v24 "
                 "measures the live slope), the short end here is "
                 "the model's floor, not the market's.")
    lines.append("")
    lines.append("## Assumptions & limitations")
    lines.append("")
    for a in payload["assumptions"]:
        lines.append(f"- {a}")
    lines.append("")
    lines.append("_Educational research tool, not financial advice. "
                 "Options involve substantial risk of loss; "
                 "paper-trade before risking capital._")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# v33: entry-DTE sweep across windows (multi-window aggregate).
#
# v31 read the entry-DTE pattern on the recent window (long end best
# most often, the 35 default last on a third of tickers) and v32
# re-tested it once, two years earlier (the pattern did NOT repeat
# cleanly: default #1 on 5, last on 5). Two windows, two answers.
# v33 is the v18/v28 move for the DTE sweep: run the same sweep on
# several windows at once (e.g. 0,2,4 with --years 2 — three
# non-overlapping 2-year periods) and count the pattern per ticker
# instead of eyeballing separate reports. compare_dte_sweeps first
# reduces one window's per-ticker sweeps to the cross-ticker pattern
# (where the default ranks on P&L and on capital efficiency, which
# DTE wins each ranking, whether the two rankings agree); the
# multi-window aggregate then medians those per ticker across
# READABLE windows only — thin cells print but never count, the same
# rule every comparison since v15 uses.
#
# Honest limits, carried in the payload and the report: windows are
# calendar spans sliced from one series, so offsets closer together
# than --years overlap and are not independent periods. Each
# window's IV proxy warms up from within-window closes only. The
# flat-IV model still cannot see term structure in any window.
# Several windows agreeing is still not a rule, and the live 30-45
# band and 35 default are unchanged — any change is the owner's
# call, not a cron decision.
# ---------------------------------------------------------------------------

def parse_dte_windows(value):
    """Parse a "--dte-windows 0,2,4" value into a sorted offset list.

    Same contract as parse_regime_windows / parse_delta_windows:
    raises ValueError on an empty value, a non-integer, a negative
    offset, a duplicate, or fewer than two offsets — one window is
    what --offset-years does.
    """
    if value is None or not str(value).strip():
        raise ValueError(
            "dte windows must list at least two offsets, e.g. '0,2,4'")
    try:
        offsets = [int(part) for part in str(value).split(",")]
    except ValueError:
        raise ValueError(
            f"dte windows must be comma-separated years, got {value!r}")
    if any(off < 0 for off in offsets):
        raise ValueError("dte window offsets must be >= 0")
    if len(set(offsets)) != len(offsets):
        raise ValueError("dte window offsets must be unique")
    if len(offsets) < 2:
        raise ValueError(
            "at least two windows are needed; one window is --offset-years")
    return sorted(offsets)


def compare_dte_sweeps(sweeps):
    """Compare per-ticker entry-DTE sweeps by where the default lands.

    `sweeps`: {ticker: ranked rows from rank_dte_sweep} -> {"rows":
    [...], "summary": {...}}. Rows rank by the P&L gap (best DTE
    minus default), largest first. A row is "thin" when the default
    or the best ran fewer than MIN_REGIME_TRADES trades — printed,
    never counted toward the summary. Both rankings are carried:
    `best_key` (total P&L) and `efficiency_best_key` (annualized
    return on capital-days), plus `rankings_agree` — v31's two
    rankings agreed on every ticker, v32's on only 11 of 15, so
    agreement itself is part of the pattern being counted.
    """
    rows = []
    for ticker, ranked in sweeps.items():
        defaults = [r for r in ranked if r["is_default"]]
        default = defaults[0] if defaults else None
        best = ranked[0] if ranked else None
        eff_best = (min(ranked, key=lambda r: r["efficiency_rank"])
                    if ranked else None)
        d_sum = default["summary"] if default else None
        b_sum = best["summary"] if best else None
        measurable = (default is not None and best is not None
                      and d_sum["trades"] > 0 and b_sum["trades"] > 0)
        if measurable:
            pnl_gap = round(b_sum["total_pnl"] - d_sum["total_pnl"], 2)
            d_eff = default["efficiency"]["annualized_return_on_capital"]
            b_eff = eff_best["efficiency"]["annualized_return_on_capital"]
            efficiency_gap = (round(b_eff - d_eff, 4)
                              if b_eff is not None and d_eff is not None
                              else None)
            assigned_gap = best["assigned"] - default["assigned"]
        else:
            pnl_gap = efficiency_gap = assigned_gap = None
        rows.append({
            "ticker": ticker,
            "default_rank": default["rank"] if default else None,
            "default_efficiency_rank": (default["efficiency_rank"]
                                        if default else None),
            "dtes_ranked": len(ranked),
            "default_key": default["key"] if default else None,
            "default_trades": d_sum["trades"] if d_sum else 0,
            "default_total_pnl": d_sum["total_pnl"] if d_sum else None,
            "best_key": best["key"] if best else None,
            "best_entry_dte": best["entry_dte"] if best else None,
            "best_total_pnl": b_sum["total_pnl"] if b_sum else None,
            "efficiency_best_key": (eff_best["key"] if eff_best
                                    else None),
            "rankings_agree": (best is not None and eff_best is not None
                               and best["key"] == eff_best["key"]),
            "pnl_gap": pnl_gap,
            "efficiency_gap": efficiency_gap,
            "assigned_gap": assigned_gap,
            "thin": (not measurable
                     or min(d_sum["trades"], b_sum["trades"])
                     < MIN_REGIME_TRADES),
        })
    rows.sort(key=lambda r: (r["pnl_gap"] is None, -(r["pnl_gap"] or 0)))
    readable = [r for r in rows if not r["thin"]]

    def _tally(field):
        tally = {}
        for r in readable:
            if r[field] is not None:
                tally[r[field]] = tally.get(r[field], 0) + 1
        most = (max(tally.items(), key=lambda kv: kv[1])[0]
                if tally else None)
        return tally, most

    best_tally, most_common_best = _tally("best_key")
    eff_tally, most_common_eff_best = _tally("efficiency_best_key")
    summary = {
        "tickers_compared": len(rows),
        "readable_tickers": len(readable),
        "default_first": sum(1 for r in readable
                             if r["default_rank"] == 1),
        "default_last": sum(
            1 for r in readable
            if r["default_rank"] is not None
            and r["default_rank"] == r["dtes_ranked"]),
        "default_top_two": sum(1 for r in readable
                               if r["default_rank"] is not None
                               and r["default_rank"] <= 2),
        "median_default_rank": _median(
            [r["default_rank"] for r in readable
             if r["default_rank"] is not None]),
        "median_default_efficiency_rank": _median(
            [r["default_efficiency_rank"] for r in readable
             if r["default_efficiency_rank"] is not None]),
        "median_pnl_gap": _median([r["pnl_gap"] for r in readable
                                   if r["pnl_gap"] is not None]),
        "median_efficiency_gap": _median(
            [r["efficiency_gap"] for r in readable
             if r["efficiency_gap"] is not None]),
        "rankings_agree": sum(1 for r in readable if r["rankings_agree"]),
        "most_common_best": most_common_best,
        "best_tally": best_tally,
        "most_common_efficiency_best": most_common_eff_best,
        "efficiency_best_tally": eff_tally,
    }
    return {"rows": rows, "summary": summary}


def compare_dte_sweep_windows(windowed):
    """Aggregate per-window DTE comparisons across windows.

    `windowed`: {offset_years: {"rows": compare_dte_sweeps rows,
    "summary": compare_dte_sweeps summary, "window": {...} or None}}.
    Returns {"windows": [...], "rows": [...], "summary": {...}}.

    A per-ticker row carries the default's P&L rank, efficiency
    rank, both winning keys, gaps and ranking agreement for each
    window (None when absent), plus medians across its READABLE
    windows only — thin cells print but never count. The verdict is
    "default first in every readable window", "default last in
    every readable window", "mixed", or "thin everywhere". Rows
    rank by median default rank, best (lowest) first, None last,
    then median P&L gap ascending.
    """
    offsets = sorted(windowed)
    by_ticker = {}
    for off in offsets:
        for row in windowed[off]["rows"]:
            by_ticker.setdefault(row["ticker"], {})[off] = row
    rows = []
    for ticker, per_off in by_ticker.items():
        cells = {}
        for off in offsets:
            row = per_off.get(off)
            if row is None:
                cells[off] = None
            else:
                cells[off] = {
                    "default_rank": row["default_rank"],
                    "default_efficiency_rank":
                        row["default_efficiency_rank"],
                    "dtes_ranked": row["dtes_ranked"],
                    "best_key": row["best_key"],
                    "efficiency_best_key": row["efficiency_best_key"],
                    "rankings_agree": row["rankings_agree"],
                    "pnl_gap": row["pnl_gap"],
                    "efficiency_gap": row["efficiency_gap"],
                    "assigned_gap": row["assigned_gap"],
                    "thin": row["thin"],
                }
        readable = [cells[off] for off in offsets
                    if cells[off] is not None and not cells[off]["thin"]]

        def _tally(field):
            tally = {}
            for cell in readable:
                if cell[field] is not None:
                    tally[cell[field]] = tally.get(cell[field], 0) + 1
            return tally

        first = sum(1 for c in readable if c["default_rank"] == 1)
        last = sum(1 for c in readable
                   if c["default_rank"] is not None
                   and c["default_rank"] == c["dtes_ranked"])
        top_two = sum(1 for c in readable
                      if c["default_rank"] is not None
                      and c["default_rank"] <= 2)
        if not readable:
            verdict = "thin everywhere"
        elif first == len(readable):
            verdict = "default first in every readable window"
        elif last == len(readable):
            verdict = "default last in every readable window"
        else:
            verdict = "mixed"
        rows.append({
            "ticker": ticker,
            "per_window": cells,
            "readable_windows": len(readable),
            "median_default_rank": _median(
                [c["default_rank"] for c in readable
                 if c["default_rank"] is not None]),
            "median_default_efficiency_rank": _median(
                [c["default_efficiency_rank"] for c in readable
                 if c["default_efficiency_rank"] is not None]),
            "median_pnl_gap": _median(
                [c["pnl_gap"] for c in readable
                 if c["pnl_gap"] is not None]),
            "median_efficiency_gap": _median(
                [c["efficiency_gap"] for c in readable
                 if c["efficiency_gap"] is not None]),
            "default_first_windows": first,
            "default_last_windows": last,
            "default_top_two_windows": top_two,
            "rankings_agree_windows": sum(
                1 for c in readable if c["rankings_agree"]),
            "best_tally": _tally("best_key"),
            "efficiency_best_tally": _tally("efficiency_best_key"),
            "verdict": verdict,
        })
    rows.sort(key=lambda r: (r["median_default_rank"] is None,
                             r["median_default_rank"] or 0,
                             r["median_pnl_gap"] is None,
                             r["median_pnl_gap"] or 0))
    readable_rows = [r for r in rows if r["readable_windows"]]

    def _overall(field):
        tally = {}
        for r in readable_rows:
            for key, n in r[field].items():
                tally[key] = tally.get(key, 0) + n
        most = (max(tally.items(), key=lambda kv: kv[1])[0]
                if tally else None)
        return tally, most

    best_tally, most_common_best = _overall("best_tally")
    eff_tally, most_common_eff_best = _overall("efficiency_best_tally")
    windows = [{"offset_years": off,
                "window": windowed[off].get("window"),
                "summary": windowed[off]["summary"]}
               for off in offsets]
    summary = {
        "tickers_compared": len(rows),
        "readable_tickers": len(readable_rows),
        "windows_compared": len(offsets),
        "readable_cells": sum(r["readable_windows"] for r in rows),
        "default_first_everywhere": sum(
            1 for r in readable_rows
            if r["verdict"] == "default first in every readable window"),
        "default_last_everywhere": sum(
            1 for r in readable_rows
            if r["verdict"] == "default last in every readable window"),
        "mixed": sum(1 for r in readable_rows if r["verdict"] == "mixed"),
        "median_of_median_default_ranks": _median(
            [r["median_default_rank"] for r in readable_rows
             if r["median_default_rank"] is not None]),
        "median_of_median_pnl_gaps": _median(
            [r["median_pnl_gap"] for r in readable_rows
             if r["median_pnl_gap"] is not None]),
        "median_of_median_efficiency_gaps": _median(
            [r["median_efficiency_gap"] for r in readable_rows
             if r["median_efficiency_gap"] is not None]),
        "rankings_agree_cells": sum(r["rankings_agree_windows"]
                                    for r in readable_rows),
        "most_common_best": most_common_best,
        "best_tally": best_tally,
        "most_common_efficiency_best": most_common_eff_best,
        "efficiency_best_tally": eff_tally,
    }
    return {"windows": windows, "rows": rows, "summary": summary}


def build_dte_sweep_multiwindow_payload(windowed, cfg, dtes):
    """windowed: {offset: {"rows", "summary", "window"}} -> payload."""
    compared = compare_dte_sweep_windows(windowed)
    # per_window keys are ints; JSON object keys must be strings, and
    # the renderer reads them back as strings too — normalize once.
    for row in compared["rows"]:
        row["per_window"] = {str(off): cell
                             for off, cell in row["per_window"].items()}
    return {
        "mode": "Entry-DTE sweep across windows",
        "dtes": [int(d) for d in dtes],
        "strategy": "cash-secured puts, "
                    f"{cfg['strategy']['target_delta']:.2f} delta",
        "assumptions": ASSUMPTIONS + [
            "Each window runs the v31 sweep unchanged (same grid, "
            "same rule); only within-ticker ranks and gaps are "
            "compared — across tickers and across windows. Absolute "
            "P&L is never pooled.",
            "Windows are calendar spans sliced from one fetched "
            "series per ticker. Offsets closer together than "
            "--years overlap and are not independent periods — "
            "space them at least --years apart (0,2,4 with "
            "--years 2). Each window's IV proxy warms up from "
            "within-window closes only.",
            "Per-ticker medians and counts use READABLE windows "
            f"only (default and best each ran at least "
            f"{MIN_REGIME_TRADES} trades); thin cells print but "
            "never count, the same rule the single-window summary "
            "uses.",
            "Both rankings are counted: total P&L and annualized "
            "return on cash-secured capital-days. Where they "
            "disagree, the P&L winner bought its P&L with "
            "capital-time (or the efficiency winner recycled "
            "capital faster and pays the spread more often, which "
            "this gross model does not charge — v29 prices that).",
            "The model prices every expiry at the SAME flat IV "
            "proxy, so it cannot see a real IV term structure "
            "(v24 measures that live) in any window; if front "
            "expiries are systematically richer, every window "
            "understates the short end the same way.",
            "Several windows agreeing is still not a rule — it is "
            "several forward tests of one convention. v31 and v32 "
            "disagreed; this mode counts the pattern instead of "
            "eyeballing two reports. It never changes the live "
            "30-45 band or the 35 default; any change is the "
            "owner's call, not a cron decision.",
        ],
        "windows": compared["windows"],
        "rows": compared["rows"],
        "summary": compared["summary"],
    }


def render_dte_sweep_multiwindow_markdown(payload):
    """Human-readable entry-DTE sweep across windows."""
    offsets = [w["offset_years"] for w in payload["windows"]]
    lines = ["# Options Screener — Entry-DTE Sweep Across Windows "
             "(research only)",
             "",
             "> **Model-based simulation.** Premiums are priced with "
             "Black-Scholes against an IV proxy (trailing realized "
             "vol x 1.15) — this is NOT historical option-chain "
             "data. v31 read the entry-DTE pattern on the recent "
             "window and v32 re-tested it once, two years earlier, "
             "and the two disagreed; this report runs the same "
             "sweep on several windows at once and counts the "
             "pattern per ticker instead of eyeballing separate "
             "reports.",
             "",
             f"**Strategy:** {payload['strategy']}",
             "**Entry DTEs swept:** "
             + ", ".join(str(d) for d in payload["dtes"]) + ".",
             ""]
    for w in payload["windows"]:
        label = ("recent" if w["offset_years"] == 0
                 else f"{w['offset_years']}y ago")
        span = (f"{w['window']['start']} to {w['window']['end']}"
                if w.get("window") else "recent period")
        s = w["summary"]
        lines.append(
            f"- **Window {label}** ({span}): default ranks #1 on "
            f"{s['default_first']} of {s['readable_tickers']} "
            f"readable tickers, last on {s['default_last']}, "
            f"median rank "
            + (f"#{s['median_default_rank']:.1f}"
               if s["median_default_rank"] is not None else "—")
            + f", most common best `{s['most_common_best']}`, "
              f"P&L/efficiency rankings agree on "
              f"{s['rankings_agree']} of {s['readable_tickers']}.")
    lines.append("")
    s = payload["summary"]
    lines.append("## Across-window summary")
    lines.append("")
    lines.append(f"- {s['tickers_compared']} tickers compared across "
                 f"{s['windows_compared']} windows "
                 f"({s['readable_cells']} readable ticker-windows).")
    if s["readable_tickers"]:
        lines.append(
            f"- Default first in every readable window: "
            f"{s['default_first_everywhere']} tickers; last in "
            f"every readable window: "
            f"{s['default_last_everywhere']}; mixed: {s['mixed']}.")
        lines.append(
            f"- Median of per-ticker median default ranks: "
            f"#{s['median_of_median_default_ranks']:.1f}; median "
            f"of median P&L gaps: "
            f"${s['median_of_median_pnl_gaps']:+,.2f} per contract"
            + (f"; median of median efficiency gaps: "
               f"{s['median_of_median_efficiency_gaps']:+.2%} "
               "annualized on capital-days."
               if s["median_of_median_efficiency_gaps"] is not None
               else "."))
        if s["most_common_best"] is not None:
            tally = s["best_tally"][s["most_common_best"]]
            lines.append(
                f"- Most common best DTE across readable "
                f"ticker-windows: `{s['most_common_best']}` on "
                f"{tally} of {s['readable_cells']} — it wins most "
                "often, not everywhere.")
        lines.append(
            f"- P&L and efficiency rankings named the same winner "
            f"in {s['rankings_agree_cells']} of "
            f"{s['readable_cells']} readable ticker-windows.")
    else:
        lines.append("- No ticker had a readable window; nothing "
                     "to read here.")
    lines.append("")
    lines.append("## Per ticker")
    lines.append("")
    header = "| Ticker |" + "".join(
        f" Rank {'recent' if off == 0 else f'-{off}y'} |"
        for off in offsets)
    header += " Median rank | Median P&L gap | Best tally | Verdict |"
    lines.append(header)
    lines.append("|--------|" + "----------|" * len(offsets)
                 + "-------------|---------------|------------|---------|")
    for row in payload["rows"]:
        cells = []
        for off in offsets:
            cell = row["per_window"].get(str(off))
            if cell is None or cell["default_rank"] is None:
                cells.append(" — ")
            else:
                mark = " ⚠" if cell["thin"] else ""
                cells.append(f" #{cell['default_rank']}/"
                             f"{cell['dtes_ranked']}{mark} ")
        median_rank = (f"#{row['median_default_rank']:.1f}"
                       if row["median_default_rank"] is not None
                       else "—")
        median_gap = (f"${row['median_pnl_gap']:+,.2f}"
                      if row["median_pnl_gap"] is not None else "—")
        tally = ", ".join(f"{k}×{n}" for k, n in
                          sorted(row["best_tally"].items())) or "—"
        lines.append(f"| {row['ticker']} |" + "|".join(cells)
                     + f"| {median_rank} | {median_gap} | {tally} | "
                       f"{row['verdict']} |")
    lines.append("")
    lines.append("⚠ = thin cell (default or best ran fewer than "
                 f"{MIN_REGIME_TRADES} trades); printed, never "
                 "counted in medians, tallies or verdicts.")
    lines.append("")
    lines.append("## How to read this")
    lines.append("")
    lines.append("- Default near the top in most windows on most "
                 "tickers → the fixed entry DTE is robust across "
                 "periods, not overfit to one. Default last in "
                 "every readable window on many tickers → the "
                 "convention itself is the problem, in every period "
                 "tested. Mixed verdicts dominating → where entries "
                 "land inside the band is period-dependent, and no "
                 "window count turns that into a rule.")
    lines.append("- The best-DTE tally says which end of the band "
                 "won most often; read it with the efficiency "
                 "agreement count — a long-end winner that also "
                 "wins on capital efficiency is not just occupying "
                 "capital longer.")
    lines.append("- The flat-IV model cannot see term structure "
                 "in any window, so a short-end reading here is "
                 "the model's floor, not the market's, in every "
                 "period alike.")
    lines.append("")
    lines.append("## Assumptions & limitations")
    lines.append("")
    for a in payload["assumptions"]:
        lines.append(f"- {a}")
    lines.append("")
    lines.append("_Educational research tool, not financial advice. "
                 "Options involve substantial risk of loss; "
                 "paper-trade before risking capital._")
    lines.append("")
    return "\n".join(lines)
