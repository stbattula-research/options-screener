"""Tests for the v27 delta-comparison re-test window (research only).

`backtest_delta_compare_window` is tested with a stubbed
`get_closes_window` (no network); the window slicing and the
payload/report window handling are pure and tested with synthetic
business-day series. The thin yfinance fetch inside
`get_closes_window` is covered by the live smoke run, not by unit
tests.
"""

import json
import math
import os
import random
import subprocess
import sys
from datetime import date, timedelta

import yaml

from options_screener.backtest import (DEFAULT_DELTA_GRID,
                                       build_delta_compare_payload,
                                       compare_delta_sweeps, delta_key,
                                       rank_delta_sweep,
                                       render_delta_compare_markdown,
                                       sweep_deltas)
from options_screener.data import slice_window

import backtest as backtest_cli

CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "config.yaml")
TODAY = date(2026, 12, 8)


def load_cfg():
    with open(CFG_PATH) as f:
        return yaml.safe_load(f)


def business_days(n, start=date(2020, 1, 6)):
    """`n` weekday dates starting on a Monday, oldest first."""
    days, d = [], start
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def gbmm_walk(n, start=100.0, mu=0.0003, sigma=0.011, seed=7):
    rng = random.Random(seed)
    prices = [start]
    for _ in range(1, n):
        prices.append(prices[-1] * math.exp(
            mu - 0.5 * sigma ** 2 + sigma * rng.gauss(0, 1)))
    return prices


def ranked_row(delta, pnl, trades=20, win_rate=0.7, ror=0.0010,
               assigned=1, rank=1, is_default=False):
    """One rank_delta_sweep-shaped row, hand-built (v26 test shape)."""
    return {"key": delta_key(delta), "target_delta": delta,
            "summary": {"trades": trades,
                        "wins": (int(trades * win_rate)
                                 if win_rate is not None else 0),
                        "win_rate": win_rate,
                        "total_pnl": pnl,
                        "avg_pnl_per_trade": (round(pnl / trades, 2)
                                              if trades else None),
                        "avg_return_on_risk": ror,
                        "best_trade": 200.0, "worst_trade": -100.0,
                        "avg_days_held": 20.0, "max_drawdown": 500.0,
                        "exits": {}},
            "assigned": assigned, "is_default": is_default,
            "delta_vs_default": 0.0, "rank": rank}


WINDOW = {"start": "2022-12-08", "end": "2024-12-08",
          "years": 2, "offset_years": 2}


def sweeps_two_tickers():
    return {
        "SPY": [ranked_row(-0.40, 5000.0, ror=0.0018, assigned=3, rank=1),
                ranked_row(-0.30, 1000.0, ror=0.0005, assigned=1, rank=4,
                           is_default=True)],
        "QQQ": [ranked_row(-0.30, 4000.0, ror=0.0012, assigned=1, rank=1,
                           is_default=True),
                ranked_row(-0.40, 2000.0, ror=0.0008, assigned=1, rank=2)],
    }


# ------------------------------------------------- windowed sweep function

def test_delta_compare_window_returns_ranked_rows_and_window(monkeypatch):
    closes = gbmm_walk(504, seed=7)
    w_start, w_end = date(2022, 12, 8), date(2024, 12, 8)
    monkeypatch.setattr(backtest_cli, "get_closes_window",
                        lambda t, y, o: (closes, w_start, w_end))
    cfg = load_cfg()
    ranked, window = backtest_cli.backtest_delta_compare_window(
        "SPY", cfg, 2, 2)
    assert window == WINDOW
    assert len(ranked) == len(DEFAULT_DELTA_GRID["deltas"])
    assert [r["rank"] for r in ranked] == list(range(1, len(ranked) + 1))
    defaults = [r for r in ranked if r["is_default"]]
    assert len(defaults) == 1 and defaults[0]["key"] == "delta=-0.30"
    # the sweep actually traded on the synthetic window, not zero rows
    assert all(r["summary"]["trades"] > 0 for r in ranked)


def test_delta_compare_window_passes_years_and_offset(monkeypatch):
    seen = {}

    def fake(ticker, years, offset):
        seen["ticker"], seen["years"], seen["offset"] = ticker, years, offset
        return gbmm_walk(504, seed=7), date(2022, 12, 8), date(2024, 12, 8)
    monkeypatch.setattr(backtest_cli, "get_closes_window", fake)
    backtest_cli.backtest_delta_compare_window("QQQ", load_cfg(), 2, 2)
    assert seen == {"ticker": "QQQ", "years": 2, "offset": 2}


# ------------------------------------------------------------- slice_window

def test_windows_do_not_overlap():
    closes = gbmm_walk(1800, seed=7)
    dates = business_days(1800)
    recent, _, _ = slice_window(closes, dates, 2, 0, TODAY)
    earlier, _, _ = slice_window(closes, dates, 2, 2, TODAY)
    assert abs(len(recent) - len(earlier)) <= 5
    assert not set(earlier) & set(recent)
    assert len(earlier) >= 480  # the floor check, not a silent short window


# ------------------------------------------------------- payload + markdown

def test_payload_with_window_records_it_and_says_retest():
    cfg = load_cfg()
    payload = build_delta_compare_payload(
        sweeps_two_tickers(), cfg, DEFAULT_DELTA_GRID["deltas"],
        window=WINDOW)
    assert payload["window"] == WINDOW
    json.dumps(payload)  # must not raise
    md = render_delta_compare_markdown(payload)
    assert "**Window:** 2022-12-08 to 2024-12-08" in md
    assert "re-test" in md
    assert "This run IS that re-test" in " ".join(payload["assumptions"])


def test_payload_without_window_is_unchanged():
    cfg = load_cfg()
    payload = build_delta_compare_payload(
        sweeps_two_tickers(), cfg, DEFAULT_DELTA_GRID["deltas"])
    assert "window" not in payload
    md = render_delta_compare_markdown(payload)
    assert "**Window:**" not in md
    assert "Re-test the comparison on a different window" in " ".join(
        payload["assumptions"])


# ------------------------------------------------------- CLI validation

def test_offset_years_without_a_mode_is_rejected():
    cli = os.path.join(os.path.dirname(__file__), "..", "backtest.py")
    proc = subprocess.run(
        [sys.executable, cli, "--offset-years", "2"],
        capture_output=True, text=True, timeout=60)
    assert proc.returncode == 2
    assert "--offset-years only applies with --regime-filter, " \
        "--delta-compare or --dte-sweep" in proc.stderr


# ------------------------------------------------- end to end (synthetic)

def test_end_to_end_synthetic_recent_vs_earlier_window():
    cfg = load_cfg()
    dates = business_days(1800)
    sweeps = {0: {}, 2: {}}
    windows = {}
    for ticker, seed, start in (("SPY", 7, 100.0), ("QQQ", 11, 200.0)):
        closes = gbmm_walk(1800, start=start, seed=seed)
        for off in (0, 2):
            window_closes, w_start, w_end = slice_window(
                closes, dates, 2, off, TODAY)
            results = sweep_deltas(window_closes, cfg,
                                   DEFAULT_DELTA_GRID["deltas"])
            sweeps[off][ticker] = rank_delta_sweep(results, "delta=-0.30")
            windows[off] = {"start": w_start.isoformat(),
                            "end": w_end.isoformat(),
                            "years": 2, "offset_years": off}
    recent = build_delta_compare_payload(
        sweeps[0], cfg, DEFAULT_DELTA_GRID["deltas"])
    earlier = build_delta_compare_payload(
        sweeps[2], cfg, DEFAULT_DELTA_GRID["deltas"], window=windows[2])
    for payload in (recent, earlier):
        json.dumps(payload)
        assert payload["summary"]["tickers_compared"] == 2
        assert all(r["default_rank"] is not None
                   for r in payload["rows"])
        md = render_delta_compare_markdown(payload)
        assert "How to read this" in md
    assert "window" not in recent
    assert earlier["window"] == windows[2]
    assert "**Window:**" in render_delta_compare_markdown(earlier)
    # the two windows are different periods, so the summaries are
    # computed independently — the re-test is a different read, not a
    # re-print of the recent window
    assert windows[0]["start"] != windows[2]["start"]
