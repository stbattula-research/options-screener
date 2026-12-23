#!/usr/bin/env python3
"""Backtest the options-screener premium-selling strategy (research only).

Simulates ~30-delta cash-secured puts over historical daily closes and
writes a Markdown + JSON report. Model-based: premiums are priced with
Black-Scholes against an IV proxy, NOT from historical option chains —
results are illustrative research, not expected returns.

Signals only. This tool never places orders and holds no broker credentials.

Usage:
    python backtest.py [--config config.yaml] [--out-dir reports]
                       [--ticker SPY | --all] [--years 3] [--sweep]
                       [--delta-sweep] [--regimes] [--regime-compare]
                       [--spreads] [--spread-widths]
                       [--earnings-calendar calendar.json]
    Combine --spreads with --earnings-calendar for the v11
    earnings-aware spread backtest (plain vs gated per skew).
    Combine --spreads with --dividend-calendar for the v19
    dividend-aware spread backtest: same shape, but it tests the
    opt-in dividend exclusion (dividends.exclude: true) — with the
    shipped flag-only default the gate is inactive and the filtered
    run equals the plain run.
    --regime-compare runs the v6 split per ticker and compares the
    high-minus-low gaps across tickers (v15).
    --regime-filter runs the v16 forward entry filter: enter only when
    today's entry IV is above its trailing 252-day median, plain vs
    filtered side by side over the same warmup start.
    --offset-years N (with --regime-filter only) re-runs that same
    filter on an earlier window: the N-year window ending N calendar
    years ago (v17 re-test of the v16 hypothesis on a different period).
    --regime-windows 0,2,4 (with --regime-filter only) runs the filter
    on several non-overlapping windows at once and aggregates per
    ticker (v18: the third window v16/v17 left open, counted rather
    than eyeballed). One fetch per ticker; windows are sliced from the
    same series.
    --structure-compare runs the v1 CSP and the v2 bull-put spread over
    the SAME entry-attempt schedule (v20: same strikes, same DTE, same
    exits — the only difference is the structure) and reports both side
    by side, with avg max loss per contract next to avg P&L per trade.
    --delta-sweep runs the v25 delta-target sensitivity sweep: one CSP
    simulation per target delta in delta_sweep: (-0.20 to -0.40),
    ranked by model total P&L with the config default flagged, avg
    return on risk and assigned count next to P&L (a deeper delta
    collects more premium on more capital at risk).
    --delta-compare runs the v26 multi-ticker delta-target comparison:
    the same v25 sweep per ticker across the watchlist, comparing
    where the config default ranks on each ticker and how much the
    best delta beats it by (descriptive only — ranks and gaps are
    compared, never absolute P&L across tickers).
    --offset-years N (with --delta-compare) re-runs that same
    comparison on an earlier window: the N-year window ending N calendar
    years ago (v27 re-test of the v26 pattern on a different period).
    --delta-windows 0,2,4 (with --delta-compare only) runs the
    comparison on several windows at once and aggregates per ticker
    (v28: the third window v26/v27 left open, counted rather than
    eyeballed). One fetch per ticker; windows sliced from one series.
    Space offsets at least --years apart or the windows overlap.
    --cost-sweep runs the v29 transaction-cost sensitivity: the same
    simulated trades re-priced under a grid of per-side slippage
    (fraction of premium) plus commission, with the exact breakeven
    slippage solved per ticker. Compare it against half the live
    liquidity gate's max spread — the worst fill the gate allows.
    --structure-cost-compare re-prices the v20 CSP-vs-spread trades
    under that same cost grid, charged per leg (v30: the spread
    crosses two bid-ask spreads and pays two commissions per side),
    and solves the exact flip slippage where the gross ranking
    reverses. Descriptive only — it picks no structure.
    --dte-sweep runs the v31 entry-DTE sensitivity sweep: one CSP
    simulation per entry DTE in dte_sweep: (30-45, the live band),
    ranked by model total P&L and by annualized return on
    cash-secured capital-days, with the config default (35) flagged.
    A longer entry collects more premium but occupies capital longer
    and runs fewer trades. Descriptive only — it changes no live band.
    --offset-years N (with --dte-sweep) re-runs that same sweep on an
    earlier window: the N-year window ending N calendar years ago
    (v32 re-test of the v31 pattern on a different period).
    --dte-windows 0,2,4 (with --dte-sweep only) runs the sweep on
    several windows at once and aggregates per ticker (v33: v31 and
    v32 disagreed, so the third window is counted, not eyeballed).
    One fetch per ticker; windows sliced from one series. Space
    offsets at least --years apart or the windows overlap.
"""

import argparse
import json
import sys
import traceback
from datetime import date

import yaml

from options_screener.backtest import (DEFAULT_COST_SWEEP,
                                       DEFAULT_DELTA_GRID,
                                       DEFAULT_DTE_GRID,
                                       DEFAULT_REGIME_FILTER,
                                       DEFAULT_SPREAD_BACKTEST,
                                       DEFAULT_SPREAD_WIDTH_SWEEP,
                                       DEFAULT_STRUCTURE_COMPARE,
                                       DEFAULT_SWEEP_GRID,
                                       build_backtest_payload,
                                       build_cost_sweep_payload,
                                       build_delta_compare_multiwindow_payload,
                                       build_delta_compare_payload,
                                       build_delta_sweep_payload,
                                       build_dte_sweep_multiwindow_payload,
                                       build_dte_sweep_payload,
                                       build_earnings_payload,
                                       build_regime_compare_payload,
                                       build_regime_filter_multiwindow_payload,
                                       build_regime_filter_payload,
                                       build_regime_payload,
                                       build_spread_dividend_payload,
                                       build_spread_earnings_payload,
                                       build_spread_payload,
                                       build_structure_compare_payload,
                                       build_structure_cost_payload,
                                       build_sweep_payload,
                                       build_width_payload,
                                       compare_delta_sweeps,
                                       compare_dte_sweeps,
                                       compare_regime_filter,
                                       compare_regime_splits,
                                       compare_structures,
                                       default_delta_key, default_dte_key,
                                       default_sweep_key,
                                       rank_delta_sweep, rank_dte_sweep,
                                       rank_sweep,
                                       parse_delta_windows,
                                       parse_dte_windows,
                                       parse_regime_windows,
                                       render_backtest_markdown,
                                       render_cost_sweep_markdown,
                                       render_delta_compare_markdown,
                                       render_delta_compare_multiwindow_markdown,
                                       render_delta_sweep_markdown,
                                       render_dte_sweep_markdown,
                                       render_dte_sweep_multiwindow_markdown,
                                       render_earnings_markdown,
                                       render_regime_compare_markdown,
                                       render_regime_filter_markdown,
                                       render_regime_filter_multiwindow_markdown,
                                       render_regime_markdown,
                                       render_spread_dividend_markdown,
                                       render_spread_earnings_markdown,
                                       render_spread_markdown,
                                       render_structure_compare_markdown,
                                       render_structure_cost_markdown,
                                       render_sweep_markdown,
                                       render_width_markdown,
                                       simulate, simulate_earnings_aware,
                                       simulate_regime_filtered,
                                       simulate_spreads,
                                       simulate_spreads_dividend_aware,
                                       simulate_spreads_earnings_aware,
                                       split_by_iv_regime,
                                       summarize, summarize_spreads,
                                       sweep_costs, sweep_structure_costs,
                                       sweep_deltas, sweep_dtes,
                                       sweep_exit_rules,
                                       sweep_skew_spreads,
                                       sweep_width_spreads)
from options_screener.data import (DataError, get_closes,
                                   get_closes_with_dates,
                                   get_closes_window, slice_window)


def _regime_filter_on_closes(closes, cfg):
    """Plain vs regime-filtered run over one closes series.

    The plain run shares the filtered run's warmup start, so the P&L
    delta isolates the filter itself, not the later start. Shared by
    the single-window branch and the multi-window mode.
    """
    rf = cfg.get("regime_filter") or DEFAULT_REGIME_FILTER
    lookback = rf.get("lookback_days",
                      DEFAULT_REGIME_FILTER["lookback_days"])
    # plain run shares the filtered run's warmup start, so the P&L
    # delta isolates the filter itself, not the later start
    warmup = cfg["backtest"]["iv_window"] + lookback
    plain_trades = simulate(closes, cfg, start_day=warmup)
    filt = simulate_regime_filtered(closes, cfg)
    return {"plain": {"trades": plain_trades,
                      "summary": summarize(plain_trades)},
            "filtered": filt}


def backtest_ticker_multiwindow(ticker, cfg, years, offsets):
    """Run the regime filter in several non-overlapping windows at once.

    Fetches the ticker once over years + max(offsets) years and slices
    each window out of the same series (slice_window), so the windows
    share identical underlying data and the fetch count stays one per
    ticker instead of one per window. Returns ({offset: result},
    [errors]): a window that fails its floor check is skipped for that
    ticker (the error is recorded) instead of killing the other
    windows; a failed fetch raises DataError and kills the ticker.
    """
    closes, dates = get_closes_with_dates(
        ticker, period=f"{years + max(offsets)}y")
    out, errors = {}, []
    for off in offsets:
        try:
            window_closes, w_start, w_end = slice_window(
                closes, dates, years, off, date.today())
        except DataError as exc:
            errors.append(str(exc))
            continue
        res = _regime_filter_on_closes(window_closes, cfg)
        res["window"] = {"start": w_start.isoformat(),
                         "end": w_end.isoformat(),
                         "years": years, "offset_years": off}
        out[off] = res
    return out, errors


def backtest_delta_compare_window(ticker, cfg, years, offset_years):
    """Run the v25 delta sweep on an earlier window for one ticker.

    The v27 re-test of the v26 comparison: fetches the `years`-long
    window ending `offset_years` calendar years ago (get_closes_window,
    the same calendar-span carving v17 uses for the regime filter) and
    runs the same sweep on it. Returns (ranked_rows, window_dict). The
    window is the same calendar span for every ticker, so the caller
    keeps the first one for the report.
    """
    closes, w_start, w_end = get_closes_window(ticker, years, offset_years)
    grid = cfg.get("delta_sweep") or DEFAULT_DELTA_GRID
    results = sweep_deltas(closes, cfg, grid["deltas"])
    ranked = rank_delta_sweep(results, default_delta_key(cfg))
    window = {"start": w_start.isoformat(), "end": w_end.isoformat(),
              "years": years, "offset_years": offset_years}
    return ranked, window


def backtest_delta_compare_multiwindow(ticker, cfg, years, offsets):
    """Run the v25 delta sweep in several windows at once (v28).

    Fetches the ticker once over years + max(offsets) years and slices
    each window out of the same series (slice_window), mirroring
    backtest_ticker_multiwindow. Returns ({offset: {"ranked", "window"}},
    [errors]): a window that fails its floor check is skipped for that
    ticker (error recorded) instead of killing the other windows; a
    failed fetch raises DataError and kills the ticker.
    """
    closes, dates = get_closes_with_dates(
        ticker, period=f"{years + max(offsets)}y")
    grid = cfg.get("delta_sweep") or DEFAULT_DELTA_GRID
    out, errors = {}, []
    for off in offsets:
        try:
            window_closes, w_start, w_end = slice_window(
                closes, dates, years, off, date.today())
        except DataError as exc:
            errors.append(str(exc))
            continue
        ranked = rank_delta_sweep(
            sweep_deltas(window_closes, cfg, grid["deltas"]),
            default_delta_key(cfg))
        out[off] = {"ranked": ranked,
                    "window": {"start": w_start.isoformat(),
                               "end": w_end.isoformat(),
                               "years": years, "offset_years": off}}
    return out, errors


def backtest_dte_sweep_window(ticker, cfg, years, offset_years):
    """Run the v31 entry-DTE sweep on an earlier window for one ticker.

    The v32 re-test of the v31 sweep: fetches the `years`-long window
    ending `offset_years` calendar years ago (get_closes_window, the
    same calendar-span carving v17/v27 use) and runs the same sweep
    on it. Returns (ranked_rows, window_dict). The window is the same
    calendar span for every ticker, so the caller keeps the first
    one for the report.
    """
    closes, w_start, w_end = get_closes_window(ticker, years, offset_years)
    grid = cfg.get("dte_sweep") or DEFAULT_DTE_GRID
    results = sweep_dtes(closes, cfg, grid["dtes"])
    ranked = rank_dte_sweep(results, default_dte_key(cfg))
    window = {"start": w_start.isoformat(), "end": w_end.isoformat(),
              "years": years, "offset_years": offset_years}
    return ranked, window


def backtest_dte_sweep_multiwindow(ticker, cfg, years, offsets):
    """Run the v31 entry-DTE sweep in several windows at once (v33).

    Fetches the ticker once over years + max(offsets) years and slices
    each window out of the same series (slice_window), mirroring
    backtest_delta_compare_multiwindow. Returns ({offset: {"ranked",
    "window"}}, [errors]): a window that fails its floor check is
    skipped for that ticker (error recorded) instead of killing the
    other windows; a failed fetch raises DataError and kills the
    ticker.
    """
    closes, dates = get_closes_with_dates(
        ticker, period=f"{years + max(offsets)}y")
    grid = cfg.get("dte_sweep") or DEFAULT_DTE_GRID
    out, errors = {}, []
    for off in offsets:
        try:
            window_closes, w_start, w_end = slice_window(
                closes, dates, years, off, date.today())
        except DataError as exc:
            errors.append(str(exc))
            continue
        ranked = rank_dte_sweep(
            sweep_dtes(window_closes, cfg, grid["dtes"]),
            default_dte_key(cfg))
        out[off] = {"ranked": ranked,
                    "window": {"start": w_start.isoformat(),
                               "end": w_end.isoformat(),
                               "years": years, "offset_years": off}}
    return out, errors


def backtest_ticker(ticker, cfg, years, sweep=False, regimes=False,
                    spreads=False, spread_widths=False,
                    earnings_calendar=None, dividend_calendar=None,
                    regime_filter=False, offset_years=0,
                    structure_compare=False, delta_sweep=False,
                    delta_compare=False, cost_sweep=False,
                    structure_cost_compare=False, dte_sweep=False):
    if structure_cost_compare:
        closes = get_closes(ticker, period=f"{years}y")
        sc = cfg.get("structure_compare") or DEFAULT_STRUCTURE_COMPARE
        comparison = compare_structures(
            closes, cfg,
            sc.get("skew", DEFAULT_STRUCTURE_COMPARE["skew"]),
            sc.get("width_pct", DEFAULT_STRUCTURE_COMPARE["width_pct"]))
        cs = cfg.get("cost_sweep") or DEFAULT_COST_SWEEP
        max_spread = cfg.get("liquidity", {}).get("max_spread_pct")
        return sweep_structure_costs(
            comparison,
            cs.get("slippage_pcts",
                   DEFAULT_COST_SWEEP["slippage_pcts"]),
            cs.get("commission_per_contract",
                   DEFAULT_COST_SWEEP["commission_per_contract"]),
            yardstick_slippage=(round(max_spread / 2, 4)
                                if max_spread is not None else None))
    if structure_compare:
        closes = get_closes(ticker, period=f"{years}y")
        sc = cfg.get("structure_compare") or DEFAULT_STRUCTURE_COMPARE
        return compare_structures(
            closes, cfg,
            sc.get("skew", DEFAULT_STRUCTURE_COMPARE["skew"]),
            sc.get("width_pct", DEFAULT_STRUCTURE_COMPARE["width_pct"]))
    if regime_filter:
        window = None
        if offset_years:
            closes, w_start, w_end = get_closes_window(
                ticker, years, offset_years)
            window = {"start": w_start.isoformat(),
                      "end": w_end.isoformat(),
                      "years": years, "offset_years": offset_years}
        else:
            closes = get_closes(ticker, period=f"{years}y")
        res = _regime_filter_on_closes(closes, cfg)
        res["window"] = window
        return res
    if dividend_calendar is not None:
        closes, dates = get_closes_with_dates(ticker, period=f"{years}y")
        sb = cfg.get("spread_backtest") or DEFAULT_SPREAD_BACKTEST
        per_skew = {}
        for skew in sb["skews"]:
            plain_trades = simulate_spreads(closes, cfg, skew,
                                            sb["width_pct"])
            filt = simulate_spreads_dividend_aware(
                closes, cfg, skew, sb["width_pct"], dates,
                dividend_calendar.get(ticker, []))
            per_skew[skew] = {
                "plain": {"trades": plain_trades,
                          "summary": summarize_spreads(plain_trades)},
                "filtered": filt}
        return {"skews": per_skew,
                "calendar_dates": len(dividend_calendar.get(ticker, []))}
    if earnings_calendar is not None:
        closes, dates = get_closes_with_dates(ticker, period=f"{years}y")
        if spreads:
            sb = cfg.get("spread_backtest") or DEFAULT_SPREAD_BACKTEST
            per_skew = {}
            for skew in sb["skews"]:
                plain_trades = simulate_spreads(closes, cfg, skew,
                                                sb["width_pct"])
                filt = simulate_spreads_earnings_aware(
                    closes, cfg, skew, sb["width_pct"], dates,
                    earnings_calendar.get(ticker, []))
                per_skew[skew] = {
                    "plain": {"trades": plain_trades,
                              "summary": summarize_spreads(plain_trades)},
                    "filtered": filt}
            return {"skews": per_skew,
                    "calendar_dates": len(earnings_calendar.get(ticker, []))}
        plain_trades = simulate(closes, cfg)
        filt = simulate_earnings_aware(
            closes, cfg, dates,
            earnings_calendar.get(ticker, []))
        return {"plain": {"trades": plain_trades,
                          "summary": summarize(plain_trades)},
                "filtered": filt,
                "calendar_dates": len(earnings_calendar.get(ticker, []))}
    closes = get_closes(ticker, period=f"{years}y")
    if cost_sweep:
        cs = cfg.get("cost_sweep") or DEFAULT_COST_SWEEP
        trades = simulate(closes, cfg)
        return sweep_costs(
            trades,
            cs.get("slippage_pcts",
                   DEFAULT_COST_SWEEP["slippage_pcts"]),
            cs.get("commission_per_contract",
                   DEFAULT_COST_SWEEP["commission_per_contract"]))
    if dte_sweep:
        grid = cfg.get("dte_sweep") or DEFAULT_DTE_GRID
        results = sweep_dtes(closes, cfg, grid["dtes"])
        return rank_dte_sweep(results, default_dte_key(cfg))
    if delta_sweep or delta_compare:
        grid = cfg.get("delta_sweep") or DEFAULT_DELTA_GRID
        results = sweep_deltas(closes, cfg, grid["deltas"])
        return rank_delta_sweep(results, default_delta_key(cfg))
    if spread_widths:
        sw = cfg.get("spread_width_sweep") or DEFAULT_SPREAD_WIDTH_SWEEP
        return sweep_width_spreads(closes, cfg, sw["widths"], sw["skew"])
    if spreads:
        sb = cfg.get("spread_backtest") or DEFAULT_SPREAD_BACKTEST
        return sweep_skew_spreads(closes, cfg, sb["skews"], sb["width_pct"])
    if regimes:
        trades = simulate(closes, cfg)
        return split_by_iv_regime(trades)
    if not sweep:
        trades = simulate(closes, cfg)
        return {"trades": trades, "summary": summarize(trades)}
    grid = cfg.get("backtest_sweep") or DEFAULT_SWEEP_GRID
    results = sweep_exit_rules(closes, cfg, grid)
    return rank_sweep(results, default_sweep_key(cfg))


def write_reports(payload, out_dir, prefix, render):
    import os
    os.makedirs(out_dir, exist_ok=True)
    stamp = date.today().isoformat()
    md_path = os.path.join(out_dir, f"{prefix}-{stamp}.md")
    json_path = os.path.join(out_dir, f"{prefix}-{stamp}.json")
    with open(md_path, "w") as f:
        f.write(render(payload))
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    return md_path, json_path


def write_backtest_reports(payload, out_dir):
    return write_reports(payload, out_dir, "backtest", render_backtest_markdown)


def main() -> int:
    ap = argparse.ArgumentParser(description="Backtest the premium-selling strategy")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out-dir", default="reports")
    ap.add_argument("--ticker", default=None)
    ap.add_argument("--all", action="store_true",
                    help="backtest every ticker in the config watchlist")
    ap.add_argument("--years", type=int, default=3)
    ap.add_argument("--sweep", action="store_true",
                    help="run the exit-rule sensitivity sweep instead of the "
                         "plain backtest (grid from backtest_sweep: in config)")
    ap.add_argument("--delta-sweep", action="store_true",
                    help="run the delta-target sensitivity sweep instead of "
                         "the plain backtest (grid from delta_sweep: in "
                         "config; v25)")
    ap.add_argument("--delta-compare", action="store_true",
                    help="run the v25 delta-target sweep per ticker across "
                         "the watchlist and compare where the config "
                         "default ranks on each ticker (v26; descriptive "
                         "only — ranks and gaps are compared, never "
                         "absolute P&L across tickers)")
    ap.add_argument("--dte-sweep", action="store_true",
                    help="run the entry-DTE sensitivity sweep instead of "
                         "the plain backtest (grid from dte_sweep: in "
                         "config; v31). Ranked by total P&L and by "
                         "annualized return on capital-days; "
                         "descriptive only")
    ap.add_argument("--cost-sweep", action="store_true",
                    help="run the v29 transaction-cost sensitivity "
                         "instead of the plain backtest (grid from "
                         "cost_sweep: in config)")
    ap.add_argument("--regimes", action="store_true",
                    help="split the plain backtest into low/high entry-IV "
                         "regimes at each ticker's median entry IV "
                         "(descriptive only, not a live entry filter)")
    ap.add_argument("--regime-compare", action="store_true",
                    help="run the v6 regime split per ticker and compare "
                         "the high-minus-low gaps across tickers, ranked "
                         "by P&L gap (v15; descriptive only — medians "
                         "differ per ticker, so only the within-ticker "
                         "gaps are compared, never absolute IV levels)")
    ap.add_argument("--spreads", action="store_true",
                    help="run the skew-aware bull-put-spread backtest: one "
                         "spread simulation per skew value in "
                         "spread_backtest: (same entries, only leg pricing "
                         "changes), to test whether skew rescues the "
                         "1/3-width credit rule")
    ap.add_argument("--spread-widths", action="store_true",
                    help="run the spread-width sweep: one spread simulation "
                         "per wing width in spread_width_sweep: at a fixed "
                         "skew, to measure where the 1/3-width credit rule "
                         "starts passing and what passing costs in P&L")
    ap.add_argument("--regime-filter", action="store_true",
                    help="run the v16 forward entry filter: enter only when "
                         "today's entry IV is above the trailing median of "
                         "the same IV proxy over regime_filter.lookback_days "
                         "trading days (default 252), computed only from "
                         "data available at entry time. Reports plain vs "
                         "filtered P&L side by side over the same warmup "
                         "start, with skipped counts and trade share.")
    ap.add_argument("--offset-years", type=int, default=0,
                    help="with --regime-filter, --delta-compare or "
                         "--dte-sweep: re-test on an earlier window — "
                         "the --years-long window ending this many "
                         "calendar years ago (v17 for the regime filter, "
                         "v27 for the delta comparison, v32 for the "
                         "entry-DTE sweep: same rule, different period). "
                         "Must be >= 0.")
    ap.add_argument("--regime-windows", default=None, metavar="0,2,4",
                    help="with --regime-filter only: run the filter on "
                         "several non-overlapping windows at once — "
                         "comma-separated offsets in years, at least two, "
                         "e.g. 0,2,4 (v18: the same rule on the recent "
                         "window plus the windows ending 2 and 4 years "
                         "ago, aggregated per ticker). Cannot be combined "
                         "with --offset-years.")
    ap.add_argument("--delta-windows", default=None, metavar="0,2,4",
                    help="with --delta-compare only: run the comparison "
                         "on several windows at once — comma-separated "
                         "offsets in years, at least two, e.g. 0,2,4 "
                         "(v28: the recent window plus the windows "
                         "ending 2 and 4 years ago, aggregated per "
                         "ticker). Space offsets at least --years apart "
                         "or the windows overlap. Cannot be combined "
                         "with --offset-years.")
    ap.add_argument("--dte-windows", default=None, metavar="0,2,4",
                    help="with --dte-sweep only: run the sweep on "
                         "several windows at once — comma-separated "
                         "offsets in years, at least two, e.g. 0,2,4 "
                         "(v33: the recent window plus the windows "
                         "ending 2 and 4 years ago, aggregated per "
                         "ticker). Space offsets at least --years apart "
                         "or the windows overlap. Cannot be combined "
                         "with --offset-years.")
    ap.add_argument("--structure-compare", action="store_true",
                    help="run the v20 head-to-head: the v1 CSP and the v2 "
                         "bull-put spread over the SAME entry-attempt "
                         "schedule (same strikes, same DTE, same exits), "
                         "reported side by side with avg max loss per "
                         "contract next to avg P&L per trade. Spread skew "
                         "and width come from structure_compare: in config.")
    ap.add_argument("--structure-cost-compare", action="store_true",
                    help="run the v30 cost-adjusted head-to-head: v20's "
                         "CSP-vs-spread trades re-priced under the v29 "
                         "cost grid (cost_sweep: in config), charged per "
                         "leg — the spread crosses two bid-ask spreads "
                         "and pays two commissions per side. Reports "
                         "net winner per level, each structure's "
                         "breakeven, and the exact flip slippage where "
                         "the gross ranking reverses. Descriptive only.")
    ap.add_argument("--earnings-calendar", default=None, metavar="FILE",
                    help="JSON file {ticker: [\"YYYY-MM-DD\", ...]} of known "
                         "earnings dates: re-run the simulation with the "
                         "live earnings gate applied and report plain vs "
                         "filtered side by side (no free source publishes "
                         "historical earnings calendars, so the dates are "
                         "caller-supplied; a ticker absent from the file "
                         "runs unfiltered and is flagged as such). "
                         "Combine with --spreads for the earnings-aware "
                         "spread backtest (plain vs gated per skew).")
    ap.add_argument("--dividend-calendar", default=None, metavar="FILE",
                    help="JSON file {ticker: [\"YYYY-MM-DD\", ...]} of known "
                         "ex-dividend dates: with --spreads, re-run the "
                         "spread simulation with the opt-in dividend "
                         "exclusion applied and report plain vs filtered "
                         "side by side per skew (v19; no free source "
                         "publishes historical ex-dividend calendars, so "
                         "the dates are caller-supplied; a ticker absent "
                         "from the file runs unfiltered and is flagged as "
                         "such). Requires --spreads; cannot be combined "
                         "with --earnings-calendar.")
    args = ap.parse_args()

    if args.dividend_calendar and not args.spreads:
        ap.error("--dividend-calendar only applies with --spreads")
    if args.dividend_calendar and args.earnings_calendar:
        ap.error("--dividend-calendar and --earnings-calendar cannot be "
                 "combined; run one comparison at a time")

    if args.offset_years and not (args.regime_filter
                                 or args.delta_compare
                                 or args.dte_sweep):
        ap.error("--offset-years only applies with --regime-filter, "
                 "--delta-compare or --dte-sweep")
    if args.offset_years < 0:
        ap.error("--offset-years must be >= 0")
    if args.regime_windows is not None and not args.regime_filter:
        ap.error("--regime-windows only applies with --regime-filter")
    if args.regime_windows is not None and args.offset_years:
        ap.error("--regime-windows and --offset-years cannot be combined; "
                 "use --regime-windows for several windows at once")
    offsets = None
    if args.regime_windows is not None:
        try:
            offsets = parse_regime_windows(args.regime_windows)
        except ValueError as exc:
            ap.error(str(exc))
    multiwindow = args.regime_filter and offsets is not None
    if args.delta_windows is not None and not args.delta_compare:
        ap.error("--delta-windows only applies with --delta-compare")
    if args.delta_windows is not None and args.offset_years:
        ap.error("--delta-windows and --offset-years cannot be combined; "
                 "use --delta-windows for several windows at once")
    if args.delta_windows is not None and args.regime_windows is not None:
        ap.error("--delta-windows and --regime-windows cannot be "
                 "combined; run one comparison at a time")
    delta_offsets = None
    if args.delta_windows is not None:
        try:
            delta_offsets = parse_delta_windows(args.delta_windows)
        except ValueError as exc:
            ap.error(str(exc))
    delta_multiwindow = args.delta_compare and delta_offsets is not None
    if args.dte_windows is not None and not args.dte_sweep:
        ap.error("--dte-windows only applies with --dte-sweep")
    if args.dte_windows is not None and args.offset_years:
        ap.error("--dte-windows and --offset-years cannot be combined; "
                 "use --dte-windows for several windows at once")
    if args.dte_windows is not None and (args.delta_windows is not None
                                         or args.regime_windows is not None):
        ap.error("--dte-windows cannot be combined with --delta-windows "
                 "or --regime-windows; run one comparison at a time")
    dte_offsets = None
    if args.dte_windows is not None:
        try:
            dte_offsets = parse_dte_windows(args.dte_windows)
        except ValueError as exc:
            ap.error(str(exc))
    dte_multiwindow = args.dte_sweep and dte_offsets is not None

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.all:
        tickers = cfg["watchlist"]
    elif args.ticker:
        tickers = [args.ticker]
    else:
        tickers = [cfg["watchlist"][0]]

    earnings_calendar = None
    if args.earnings_calendar:
        from options_screener.backtest import load_earnings_calendar
        earnings_calendar = load_earnings_calendar(args.earnings_calendar)

    dividend_calendar = None
    if args.dividend_calendar:
        from options_screener.backtest import load_dividend_calendar
        dividend_calendar = load_dividend_calendar(args.dividend_calendar)

    results, errors, windows = {}, [], {}
    for ticker in tickers:
        try:
            if multiwindow:
                res, werrs = backtest_ticker_multiwindow(
                    ticker, cfg, args.years, offsets)
                errors.extend(werrs)
                results[ticker] = res
                for off in offsets:
                    r = res.get(off)
                    if r is None:
                        print(f"[{ticker}] window -{off}y: no data",
                              file=sys.stderr)
                        continue
                    p = r["plain"]["summary"]
                    f = r["filtered"]["summary"]
                    print(f"[{ticker}] window -{off}y "
                          f"({r['window']['start']} to "
                          f"{r['window']['end']}): plain {p['trades']} "
                          f"trades ${p['total_pnl']:+,.2f}; filtered "
                          f"{f['trades']} trades "
                          f"${f['total_pnl']:+,.2f} "
                          f"({len(r['filtered']['skipped'])} skipped, "
                          f"lookback {r['filtered']['lookback_days']}d)")
                continue
            if delta_multiwindow:
                res, werrs = backtest_delta_compare_multiwindow(
                    ticker, cfg, args.years, delta_offsets)
                errors.extend(werrs)
                results[ticker] = res
                for off in delta_offsets:
                    r = res.get(off)
                    if r is None:
                        print(f"[{ticker}] window -{off}y: no data",
                              file=sys.stderr)
                        continue
                    row = compare_delta_sweeps(
                        {ticker: r["ranked"]})["rows"][0]
                    gap = (f"${row['pnl_gap']:+,.2f}"
                           if row["pnl_gap"] is not None else "no gap")
                    print(f"[{ticker}] window -{off}y "
                          f"({r['window']['start']} to "
                          f"{r['window']['end']}): best "
                          f"{row['best_key']}; default ranks "
                          f"#{row['default_rank']}/"
                          f"{row['deltas_ranked']}, P&L gap {gap}"
                          + (" (thin)" if row["thin"] else ""))
                continue
            if dte_multiwindow:
                res, werrs = backtest_dte_sweep_multiwindow(
                    ticker, cfg, args.years, dte_offsets)
                errors.extend(werrs)
                results[ticker] = res
                for off in dte_offsets:
                    r = res.get(off)
                    if r is None:
                        print(f"[{ticker}] window -{off}y: no data",
                              file=sys.stderr)
                        continue
                    row = compare_dte_sweeps(
                        {ticker: r["ranked"]})["rows"][0]
                    gap = (f"${row['pnl_gap']:+,.2f}"
                           if row["pnl_gap"] is not None else "no gap")
                    print(f"[{ticker}] window -{off}y "
                          f"({r['window']['start']} to "
                          f"{r['window']['end']}): best "
                          f"{row['best_key']}; default ranks "
                          f"#{row['default_rank']}/"
                          f"{row['dtes_ranked']}, P&L gap {gap}"
                          + (" (thin)" if row["thin"] else ""))
                continue
            if args.delta_compare and args.offset_years:
                res, window = backtest_delta_compare_window(
                    ticker, cfg, args.years, args.offset_years)
                results[ticker] = res
                windows[ticker] = window
                row = compare_delta_sweeps({ticker: res})["rows"][0]
                gap = (f"${row['pnl_gap']:+,.2f}"
                       if row["pnl_gap"] is not None else "no gap")
                print(f"[{ticker}] window {window['start']} to "
                      f"{window['end']}: best {row['best_key']} "
                      f"${row['best_total_pnl']:+,.2f}; default ranks "
                      f"#{row['default_rank']}/{row['deltas_ranked']} "
                      f"(${row['default_total_pnl']:+,.2f}), P&L gap {gap}"
                      + (" (thin)" if row["thin"] else ""))
                continue
            if args.dte_sweep and args.offset_years:
                res, window = backtest_dte_sweep_window(
                    ticker, cfg, args.years, args.offset_years)
                results[ticker] = res
                windows[ticker] = window
                best = res[0]
                default = next(r for r in res if r["is_default"])
                eff_best = min(res, key=lambda r: r["efficiency_rank"])
                print(f"[{ticker}] window {window['start']} to "
                      f"{window['end']}: best {best['key']} "
                      f"${best['summary']['total_pnl']:+,.2f} "
                      f"({best['summary']['trades']} trades); best "
                      f"efficiency {eff_best['key']}; default ranks "
                      f"#{default['rank']}/{len(res)} on P&L, "
                      f"#{default['efficiency_rank']} on efficiency")
                continue
            res = backtest_ticker(ticker, cfg, args.years, sweep=args.sweep,
                                  regimes=args.regimes or args.regime_compare,
                                  spreads=args.spreads,
                                  spread_widths=args.spread_widths,
                                  earnings_calendar=earnings_calendar,
                                  dividend_calendar=dividend_calendar,
                                  regime_filter=args.regime_filter,
                                  offset_years=args.offset_years,
                                  structure_compare=args.structure_compare,
                                  delta_sweep=args.delta_sweep,
                                  delta_compare=args.delta_compare,
                                  cost_sweep=args.cost_sweep,
                                  structure_cost_compare=(
                                      args.structure_cost_compare),
                                  dte_sweep=args.dte_sweep)
            results[ticker] = res
            if args.structure_cost_compare:
                flip = res["flip_slippage"]
                flip_txt = (f"{flip:.1%}/side/leg" if flip is not None
                            else "none")
                y = res["yardstick"]
                y_txt = (f"; at {y['slippage_pct']:.1%} yardstick "
                         f"{y['winner']} leads "
                         f"(CSP ${y['csp_net_total_pnl']:+,.2f} vs spread "
                         f"${y['spread_net_total_pnl']:+,.2f})"
                         if y is not None else "")
                print(f"[{ticker}] gross winner {res['gross_winner']} "
                      f"(CSP ${res['csp']['gross_total_pnl']:+,.2f} vs "
                      f"spread ${res['spread']['gross_total_pnl']:+,.2f}); "
                      f"flip slippage {flip_txt}{y_txt}")
            elif args.structure_compare:
                c, s = res["csp"]["summary"], res["spread"]["summary"]
                cml = res["csp"]["avg_max_loss_per_contract"]
                sml = res["spread"]["avg_max_loss_per_contract"]
                cml_cell = f"${cml:,.2f}" if cml is not None else "—"
                sml_cell = f"${sml:,.2f}" if sml is not None else "—"
                print(f"[{ticker}] CSP {c['trades']} trades "
                      f"${c['total_pnl']:+,.2f} (avg max loss {cml_cell}); "
                      f"spread {s['trades']} trades "
                      f"${s['total_pnl']:+,.2f} (avg max loss {sml_cell}); "
                      f"{res['attempts']} attempts")
            elif args.regime_filter:
                p, f = res["plain"]["summary"], res["filtered"]["summary"]
                print(f"[{ticker}] regime filter: plain {p['trades']} trades "
                      f"${p['total_pnl']:+,.2f}; filtered {f['trades']} trades "
                      f"${f['total_pnl']:+,.2f} "
                      f"({len(res['filtered']['skipped'])} skipped, "
                      f"lookback {res['filtered']['lookback_days']}d)")
            elif dividend_calendar is not None and args.spreads:
                sb = (cfg.get("spread_backtest")
                      or DEFAULT_SPREAD_BACKTEST)
                first = sb["skews"][0]
                pair = res["skews"][first]
                p, f = pair["plain"]["summary"], pair["filtered"]["summary"]
                print(f"[{ticker}] spreads skew {first}: plain "
                      f"{p['trades']} trades ${p['total_pnl']:+,.2f}; "
                      f"dividend-filtered {f['trades']} trades "
                      f"${f['total_pnl']:+,.2f} "
                      f"({len(pair['filtered']['skipped'])} entries skipped, "
                      f"{res['calendar_dates']} calendar dates)")
            elif earnings_calendar is not None and args.spreads:
                sb = (cfg.get("spread_backtest")
                      or DEFAULT_SPREAD_BACKTEST)
                first = sb["skews"][0]
                pair = res["skews"][first]
                p, f = pair["plain"]["summary"], pair["filtered"]["summary"]
                print(f"[{ticker}] spreads skew {first}: plain "
                      f"{p['trades']} trades ${p['total_pnl']:+,.2f}; "
                      f"earnings-filtered {f['trades']} trades "
                      f"${f['total_pnl']:+,.2f} "
                      f"({len(pair['filtered']['skipped'])} entries skipped, "
                      f"{res['calendar_dates']} calendar dates)")
            elif earnings_calendar is not None:
                p, f = res["plain"]["summary"], res["filtered"]["summary"]
                print(f"[{ticker}] plain {p['trades']} trades "
                      f"${p['total_pnl']:+,.2f}; earnings-filtered "
                      f"{f['trades']} trades ${f['total_pnl']:+,.2f} "
                      f"({len(res['filtered']['skipped'])} entries skipped, "
                      f"{res['calendar_dates']} calendar dates)")
            elif args.spread_widths:
                sw = (cfg.get("spread_width_sweep")
                      or DEFAULT_SPREAD_WIDTH_SWEEP)
                narrow = res[sw["widths"][0]]["summary"]
                wide = res[sw["widths"][-1]]["summary"]
                print(f"[{ticker}] spread widths: {sw['widths'][0]:.0%} "
                      f"avg credit/width {narrow['avg_credit_fraction']} "
                      f"vs {sw['widths'][-1]:.0%} "
                      f"{wide['avg_credit_fraction']}")
            elif args.spreads:
                flat_skew = (cfg.get("spread_backtest")
                             or DEFAULT_SPREAD_BACKTEST)["skews"][0]
                flat = res[flat_skew]["summary"]
                print(f"[{ticker}] spreads: {flat['trades']} trades at skew "
                      f"{flat_skew}, avg credit/width "
                      f"{flat['avg_credit_fraction']}, pass rate "
                      f"{flat['credit_rule_pass_rate']}")
            elif args.regime_compare:
                row = compare_regime_splits({ticker: res})["rows"][0]
                gap = (f"${row['pnl_gap']:+,.2f}" if row["pnl_gap"] is not None
                       else "no gap")
                print(f"[{ticker}] median IV {res['median_iv']}, "
                      f"low: {row['low_trades']} trades "
                      f"${row['low_total_pnl']:+,.2f}, high: "
                      f"{row['high_trades']} trades "
                      f"${row['high_total_pnl']:+,.2f}, P&L gap {gap}"
                      + (" (thin)" if row["thin"] else ""))
            elif args.regimes:
                med = res["median_iv"]
                lo, hi = res["low"]["summary"], res["high"]["summary"]
                print(f"[{ticker}] median IV {med}, low: {lo['trades']} trades "
                      f"${lo['total_pnl']:+,.2f}, high: {hi['trades']} trades "
                      f"${hi['total_pnl']:+,.2f}")
            elif args.sweep:
                best = res[0]
                default = next(r for r in res if r["is_default"])
                print(f"[{ticker}] best {best['key']} "
                      f"${best['summary']['total_pnl']:+,.2f}; default ranks "
                      f"#{default['rank']}/{len(res)} "
                      f"(${default['summary']['total_pnl']:+,.2f})")
            elif args.delta_compare:
                row = compare_delta_sweeps({ticker: res})["rows"][0]
                gap = (f"${row['pnl_gap']:+,.2f}" if row["pnl_gap"] is not None
                       else "no gap")
                print(f"[{ticker}] best {row['best_key']} "
                      f"${row['best_total_pnl']:+,.2f}; default ranks "
                      f"#{row['default_rank']}/{row['deltas_ranked']} "
                      f"(${row['default_total_pnl']:+,.2f}), P&L gap {gap}"
                      + (" (thin)" if row["thin"] else ""))
            elif args.cost_sweep:
                be = res["breakeven_slippage"]
                be_txt = (f"{be:.1%}" if be is not None
                          else "none (gross P&L under commissions)")
                worst = res["rows"][-1]
                print(f"[{ticker}] breakeven slippage {be_txt}/side; "
                      f"net P&L at {worst['slippage_pct']:.0%} "
                      f"${worst['summary']['total_pnl']:+,.2f}")
            elif args.dte_sweep:
                best = res[0]
                default = next(r for r in res if r["is_default"])
                eff_best = min(res, key=lambda r: r["efficiency_rank"])
                eff = eff_best["efficiency"][
                    "annualized_return_on_capital"]
                eff_txt = f"{eff:+.2%}" if eff is not None else "—"
                print(f"[{ticker}] best {best['key']} "
                      f"${best['summary']['total_pnl']:+,.2f} "
                      f"({best['summary']['trades']} trades); best "
                      f"efficiency {eff_best['key']} {eff_txt} "
                      f"annualized; default ranks "
                      f"#{default['rank']}/{len(res)} on P&L, "
                      f"#{default['efficiency_rank']} on efficiency")
            elif args.delta_sweep:
                best = res[0]
                default = next(r for r in res if r["is_default"])
                print(f"[{ticker}] best {best['key']} "
                      f"${best['summary']['total_pnl']:+,.2f} "
                      f"(avg RoR "
                      f"{best['summary']['avg_return_on_risk']:+.2%}); "
                      f"default ranks #{default['rank']}/{len(res)} "
                      f"(${default['summary']['total_pnl']:+,.2f}, "
                      f"{default['assigned']} assigned)")
            else:
                s = res["summary"]
                print(f"[{ticker}] {s['trades']} trades, win {s['win_rate']}, "
                      f"P&L ${s['total_pnl']:,.2f}, max DD ${s['max_drawdown']:,.2f}")
        except DataError as exc:
            errors.append(str(exc))
            print(f"[error] {exc}", file=sys.stderr)
        except Exception:  # never let one ticker kill the run
            errors.append(f"{ticker}: unexpected error\n{traceback.format_exc(limit=3)}")

    if multiwindow:
        rf = cfg.get("regime_filter") or DEFAULT_REGIME_FILTER
        lookback = rf.get("lookback_days",
                          DEFAULT_REGIME_FILTER["lookback_days"])
        windowed = {}
        for off in offsets:
            per = {t: results[t][off] for t in results
                   if off in results[t]}
            compared = compare_regime_filter(per)
            window = next((results[t][off]["window"] for t in results
                           if off in results[t]), None)
            windowed[off] = {"rows": compared["rows"],
                             "summary": compared["summary"],
                             "window": window}
        payload = build_regime_filter_multiwindow_payload(
            windowed, cfg, lookback)
        md_path, json_path = write_reports(
            payload, args.out_dir, "backtest-regime-filter-multiwindow",
            render_regime_filter_multiwindow_markdown)
    elif args.structure_compare:
        sc = cfg.get("structure_compare") or DEFAULT_STRUCTURE_COMPARE
        payload = build_structure_compare_payload(
            results, cfg,
            sc.get("skew", DEFAULT_STRUCTURE_COMPARE["skew"]),
            sc.get("width_pct", DEFAULT_STRUCTURE_COMPARE["width_pct"]))
        md_path, json_path = write_reports(
            payload, args.out_dir, "backtest-structure-compare",
            render_structure_compare_markdown)
    elif dividend_calendar is not None and args.spreads:
        sb = cfg.get("spread_backtest") or DEFAULT_SPREAD_BACKTEST
        payload = build_spread_dividend_payload(results, cfg, sb["skews"],
                                                sb["width_pct"])
        md_path, json_path = write_reports(payload, args.out_dir,
                                           "backtest-spread-dividends",
                                           render_spread_dividend_markdown)
    elif args.regime_filter:
        rf = cfg.get("regime_filter") or DEFAULT_REGIME_FILTER
        lookback = rf.get("lookback_days",
                          DEFAULT_REGIME_FILTER["lookback_days"])
        # every ticker shares the same window (same trading calendar),
        # so take the first recorded one; a run with no window ran on
        # the recent period, which the payload renders as before
        window = next((r.get("window") for r in results.values()
                       if r.get("window")), None)
        payload = build_regime_filter_payload(results, cfg, lookback,
                                              window=window)
        md_path, json_path = write_reports(payload, args.out_dir,
                                           "backtest-regime-filter",
                                           render_regime_filter_markdown)
    elif earnings_calendar is not None and args.spreads:
        sb = cfg.get("spread_backtest") or DEFAULT_SPREAD_BACKTEST
        payload = build_spread_earnings_payload(results, cfg, sb["skews"],
                                                sb["width_pct"])
        md_path, json_path = write_reports(payload, args.out_dir,
                                           "backtest-spread-earnings",
                                           render_spread_earnings_markdown)
    elif earnings_calendar is not None:
        payload = build_earnings_payload(results, cfg)
        md_path, json_path = write_reports(payload, args.out_dir,
                                           "backtest-earnings",
                                           render_earnings_markdown)
    elif args.spread_widths:
        sw = cfg.get("spread_width_sweep") or DEFAULT_SPREAD_WIDTH_SWEEP
        payload = build_width_payload(results, cfg, sw["widths"], sw["skew"])
        md_path, json_path = write_reports(payload, args.out_dir,
                                           "backtest-spread-widths",
                                           render_width_markdown)
    elif args.spreads:
        sb = cfg.get("spread_backtest") or DEFAULT_SPREAD_BACKTEST
        payload = build_spread_payload(results, cfg, sb["skews"],
                                       sb["width_pct"])
        md_path, json_path = write_reports(payload, args.out_dir,
                                           "backtest-spreads",
                                           render_spread_markdown)
    elif args.regime_compare:
        payload = build_regime_compare_payload(results, cfg)
        md_path, json_path = write_reports(payload, args.out_dir,
                                           "backtest-regime-compare",
                                           render_regime_compare_markdown)
    elif args.regimes:
        # results here are per-ticker splits; rebuild plain trade lists for
        # the payload builder (it splits them itself, identically).
        plain = {t: {"trades": sorted(
                                [tr for r in (res["low"], res["high"])
                                 for tr in r["trades"]],
                                key=lambda tr: tr["entry_day"]),
                      "summary": None}
                 for t, res in results.items()}
        # summaries are recomputed inside the split; the None above is unused
        for t, res in results.items():
            plain[t]["summary"] = summarize(plain[t]["trades"])
        payload = build_regime_payload(plain, cfg)
        md_path, json_path = write_reports(payload, args.out_dir, "backtest-regimes",
                                           render_regime_markdown)
    elif args.sweep:
        grid = cfg.get("backtest_sweep") or DEFAULT_SWEEP_GRID
        payload = build_sweep_payload(results, cfg, grid)
        md_path, json_path = write_reports(payload, args.out_dir, "backtest-sweep",
                                           render_sweep_markdown)
    elif delta_multiwindow:
        grid = cfg.get("delta_sweep") or DEFAULT_DELTA_GRID
        windowed = {}
        for off in delta_offsets:
            per = {t: results[t][off]["ranked"] for t in results
                   if off in results[t]}
            compared = compare_delta_sweeps(per)
            window = next((results[t][off]["window"] for t in results
                           if off in results[t]), None)
            windowed[off] = {"rows": compared["rows"],
                             "summary": compared["summary"],
                             "window": window}
        payload = build_delta_compare_multiwindow_payload(
            windowed, cfg, grid["deltas"])
        md_path, json_path = write_reports(
            payload, args.out_dir, "backtest-delta-compare-multiwindow",
            render_delta_compare_multiwindow_markdown)
    elif args.delta_compare:
        grid = cfg.get("delta_sweep") or DEFAULT_DELTA_GRID
        # every ticker shares the same window (same trading calendar),
        # so take the first recorded one; a run with no window ran on
        # the recent period, which the payload renders as before
        window = next(iter(windows.values()), None) if windows else None
        payload = build_delta_compare_payload(results, cfg, grid["deltas"],
                                              window=window)
        md_path, json_path = write_reports(payload, args.out_dir,
                                           "backtest-delta-compare",
                                           render_delta_compare_markdown)
    elif args.structure_cost_compare:
        sc = cfg.get("structure_compare") or DEFAULT_STRUCTURE_COMPARE
        cs = cfg.get("cost_sweep") or DEFAULT_COST_SWEEP
        payload = build_structure_cost_payload(
            results, cfg,
            sc.get("skew", DEFAULT_STRUCTURE_COMPARE["skew"]),
            sc.get("width_pct", DEFAULT_STRUCTURE_COMPARE["width_pct"]),
            cs.get("slippage_pcts",
                   DEFAULT_COST_SWEEP["slippage_pcts"]),
            cs.get("commission_per_contract",
                   DEFAULT_COST_SWEEP["commission_per_contract"]))
        md_path, json_path = write_reports(
            payload, args.out_dir, "backtest-structure-cost-compare",
            render_structure_cost_markdown)
    elif args.cost_sweep:
        cs = cfg.get("cost_sweep") or DEFAULT_COST_SWEEP
        payload = build_cost_sweep_payload(
            results, cfg,
            cs.get("slippage_pcts",
                   DEFAULT_COST_SWEEP["slippage_pcts"]),
            cs.get("commission_per_contract",
                   DEFAULT_COST_SWEEP["commission_per_contract"]))
        md_path, json_path = write_reports(payload, args.out_dir,
                                           "backtest-cost-sweep",
                                           render_cost_sweep_markdown)
    elif dte_multiwindow:
        grid = cfg.get("dte_sweep") or DEFAULT_DTE_GRID
        windowed = {}
        for off in dte_offsets:
            per = {t: results[t][off]["ranked"] for t in results
                   if off in results[t]}
            compared = compare_dte_sweeps(per)
            window = next((results[t][off]["window"] for t in results
                           if off in results[t]), None)
            windowed[off] = {"rows": compared["rows"],
                             "summary": compared["summary"],
                             "window": window}
        payload = build_dte_sweep_multiwindow_payload(
            windowed, cfg, grid["dtes"])
        md_path, json_path = write_reports(
            payload, args.out_dir, "backtest-dte-sweep-multiwindow",
            render_dte_sweep_multiwindow_markdown)
    elif args.dte_sweep:
        grid = cfg.get("dte_sweep") or DEFAULT_DTE_GRID
        # every ticker shares the same window (same trading calendar),
        # so take the first recorded one; a run with no window ran on
        # the recent period, which the payload renders as before
        window = next(iter(windows.values()), None) if windows else None
        payload = build_dte_sweep_payload(results, cfg, grid["dtes"],
                                          window=window)
        md_path, json_path = write_reports(
            payload, args.out_dir, "backtest-dte-sweep",
            render_dte_sweep_markdown)
    elif args.delta_sweep:
        grid = cfg.get("delta_sweep") or DEFAULT_DELTA_GRID
        payload = build_delta_sweep_payload(results, cfg, grid["deltas"])
        md_path, json_path = write_reports(payload, args.out_dir,
                                           "backtest-delta-sweep",
                                           render_delta_sweep_markdown)
    else:
        payload = build_backtest_payload(results, cfg)
        md_path, json_path = write_backtest_reports(payload, args.out_dir)
    print(f"\nwrote {md_path}\nwrote {json_path}")
    if errors:
        print(f"{len(errors)} error(s)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
