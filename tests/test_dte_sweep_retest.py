"""Tests for the v32 entry-DTE sweep re-test window (research only).

`backtest_dte_sweep_window` is tested with a stubbed
`get_closes_window` (no network); the payload/report window handling
is pure and tested with synthetic series. The thin yfinance fetch
inside `get_closes_window` is covered by the live smoke run, not by
unit tests.
"""

import json
import math
import os
import random
import subprocess
import sys
from datetime import date, timedelta

import yaml

from options_screener.backtest import (DEFAULT_DTE_GRID,
                                       build_dte_sweep_payload, dte_key,
                                       rank_dte_sweep,
                                       render_dte_sweep_markdown,
                                       sweep_dtes)
from options_screener.data import slice_window

import backtest as backtest_cli

CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "config.yaml")
TODAY = date(2026, 12, 21)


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


def ranked_row(entry_dte, pnl, trades=20, win_rate=0.7, eff=0.05,
               eff_rank=1, assigned=1, rank=1, is_default=False):
    """One rank_dte_sweep-shaped row, hand-built (v31 shape)."""
    return {"key": dte_key(entry_dte), "entry_dte": entry_dte,
            "summary": {"trades": trades,
                        "wins": (int(trades * win_rate)
                                 if win_rate is not None else 0),
                        "win_rate": win_rate,
                        "total_pnl": pnl,
                        "avg_pnl_per_trade": (round(pnl / trades, 2)
                                              if trades else None),
                        "avg_return_on_risk": 0.0010,
                        "best_trade": 200.0, "worst_trade": -100.0,
                        "avg_days_held": 14.0, "max_drawdown": 500.0,
                        "exits": {}},
            "efficiency": {"capital_days": 100000.0,
                           "annualized_return_on_capital": eff},
            "efficiency_rank": eff_rank,
            "assigned": assigned, "is_default": is_default,
            "delta_vs_default": 0.0, "rank": rank}


WINDOW = {"start": "2022-12-21", "end": "2024-12-21",
          "years": 2, "offset_years": 2}


def sweeps_two_tickers():
    return {
        "SPY": [ranked_row(45, 5000.0, eff=0.08, eff_rank=1, rank=1),
                ranked_row(35, 1000.0, eff=0.02, eff_rank=4, rank=4,
                           is_default=True)],
        "QQQ": [ranked_row(35, 4000.0, eff=0.06, eff_rank=1, rank=1,
                           is_default=True),
                ranked_row(45, 2000.0, eff=0.03, eff_rank=2, rank=2)],
    }


# ------------------------------------------------- windowed sweep function

def test_dte_sweep_window_returns_ranked_rows_and_window(monkeypatch):
    closes = gbmm_walk(504, seed=7)
    w_start, w_end = date(2022, 12, 21), date(2024, 12, 21)
    monkeypatch.setattr(backtest_cli, "get_closes_window",
                        lambda t, y, o: (closes, w_start, w_end))
    cfg = load_cfg()
    ranked, window = backtest_cli.backtest_dte_sweep_window(
        "SPY", cfg, 2, 2)
    assert window == WINDOW
    assert len(ranked) == len(DEFAULT_DTE_GRID["dtes"])
    assert [r["rank"] for r in ranked] == list(range(1, len(ranked) + 1))
    assert sorted(r["efficiency_rank"] for r in ranked) == \
        list(range(1, len(ranked) + 1))
    defaults = [r for r in ranked if r["is_default"]]
    assert len(defaults) == 1 and defaults[0]["key"] == "dte=35"
    # the sweep actually traded on the synthetic window, not zero rows
    assert all(r["summary"]["trades"] > 0 for r in ranked)


def test_dte_sweep_window_passes_years_and_offset(monkeypatch):
    seen = {}

    def fake(ticker, years, offset):
        seen["ticker"], seen["years"], seen["offset"] = ticker, years, offset
        return gbmm_walk(504, seed=7), date(2022, 12, 21), date(2024, 12, 21)
    monkeypatch.setattr(backtest_cli, "get_closes_window", fake)
    backtest_cli.backtest_dte_sweep_window("QQQ", load_cfg(), 2, 2)
    assert seen == {"ticker": "QQQ", "years": 2, "offset": 2}


# ------------------------------------------------------- payload + markdown

def test_payload_with_window_records_it_and_says_retest():
    cfg = load_cfg()
    payload = build_dte_sweep_payload(
        sweeps_two_tickers(), cfg, DEFAULT_DTE_GRID["dtes"],
        window=WINDOW)
    assert payload["window"] == WINDOW
    json.dumps(payload)  # must not raise
    md = render_dte_sweep_markdown(payload)
    assert "**Window:** 2022-12-21 to 2024-12-21" in md
    assert "re-test" in md
    assert "This run IS that re-test" in " ".join(payload["assumptions"])


def test_payload_without_window_is_unchanged():
    cfg = load_cfg()
    payload = build_dte_sweep_payload(
        sweeps_two_tickers(), cfg, DEFAULT_DTE_GRID["dtes"])
    assert "window" not in payload
    md = render_dte_sweep_markdown(payload)
    assert "**Window:**" not in md
    assert "Re-test the sweep on a different window" in " ".join(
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


def test_offset_years_with_dte_sweep_is_accepted(monkeypatch, tmp_path):
    """The flag combination parses and runs end to end (stubbed fetch)."""
    closes = gbmm_walk(504, seed=7)
    monkeypatch.setattr(
        backtest_cli, "get_closes_window",
        lambda t, y, o: (closes, date(2022, 12, 21), date(2024, 12, 21)))
    cfg_path = os.path.join(os.path.dirname(__file__), "..", "config.yaml")
    monkeypatch.setattr(sys, "argv", [
        "backtest.py", "--config", cfg_path, "--ticker", "SPY",
        "--years", "2", "--dte-sweep", "--offset-years", "2",
        "--out-dir", str(tmp_path)])
    assert backtest_cli.main() == 0
    reports = list(tmp_path.glob("backtest-dte-sweep-*.json"))
    assert len(reports) == 1
    payload = json.loads(reports[0].read_text())
    assert payload["window"] == WINDOW
    assert set(payload["tickers"]) == {"SPY"}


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
            results = sweep_dtes(window_closes, cfg,
                                 DEFAULT_DTE_GRID["dtes"])
            sweeps[off][ticker] = rank_dte_sweep(results, "dte=35")
            windows[off] = {"start": w_start.isoformat(),
                            "end": w_end.isoformat(),
                            "years": 2, "offset_years": off}
    recent = build_dte_sweep_payload(
        sweeps[0], cfg, DEFAULT_DTE_GRID["dtes"])
    earlier = build_dte_sweep_payload(
        sweeps[2], cfg, DEFAULT_DTE_GRID["dtes"], window=windows[2])
    for payload in (recent, earlier):
        json.dumps(payload)
        assert set(payload["tickers"]) == {"SPY", "QQQ"}
        for rows in payload["tickers"].values():
            assert len(rows) == len(DEFAULT_DTE_GRID["dtes"])
            assert sum(1 for r in rows if r["is_default"]) == 1
        assert "How to read this" in render_dte_sweep_markdown(payload)
    assert "window" not in recent
    assert earlier["window"] == windows[2]
    assert "**Window:**" in render_dte_sweep_markdown(earlier)
    # different periods, computed independently — not a re-print
    assert windows[0]["start"] != windows[2]["start"]
