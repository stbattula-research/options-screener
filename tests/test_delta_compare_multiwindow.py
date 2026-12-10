"""Tests for the v28 delta comparison across windows (research only).

The aggregation, payload and renderer are pure and tested with
hand-built compare_delta_sweeps-shaped rows; the multi-window fetcher
is tested with a stubbed get_closes_with_dates (no network) over a
synthetic business-day series. The thin yfinance fetch is covered by
the live smoke run, not by unit tests.
"""

import json
import math
import os
import random
import subprocess
import sys
from datetime import date, timedelta

import pytest
import yaml

from options_screener.backtest import (
    build_delta_compare_multiwindow_payload,
    compare_delta_compare_windows, parse_delta_windows,
    render_delta_compare_multiwindow_markdown)

import backtest as backtest_cli

CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "config.yaml")


def load_cfg():
    with open(CFG_PATH) as f:
        return yaml.safe_load(f)


def row(ticker, rank, best="-0.40", pnl_gap=100.0, ror_gap=0.001,
        assigned_gap=0, thin=False):
    """One compare_delta_sweeps-shaped row, hand-built."""
    return {"ticker": ticker, "default_rank": rank, "deltas_ranked": 5,
            "default_key": "-0.30", "default_trades": 20,
            "default_total_pnl": 0.0, "default_avg_ror": 0.001,
            "default_assigned": 1, "best_key": best,
            "best_target_delta": -0.40, "best_total_pnl": pnl_gap,
            "best_avg_ror": 0.001 + ror_gap, "best_assigned": 1,
            "pnl_gap": pnl_gap, "ror_gap": ror_gap,
            "assigned_gap": assigned_gap, "thin": thin}


def summary(rows):
    readable = [r for r in rows if not r["thin"]]
    return {"tickers_compared": len(rows),
            "readable_tickers": len(readable),
            "default_first": sum(1 for r in readable
                                 if r["default_rank"] == 1),
            "default_top_two": sum(1 for r in readable
                                   if r["default_rank"] <= 2),
            "median_default_rank": 3.0, "median_pnl_gap": 100.0,
            "median_ror_gap": 0.001, "median_assigned_gap": 0,
            "most_common_best": "-0.40", "best_tally": {"-0.40": 2}}


def windowed():
    w0 = [row("AAA", 1, best="-0.30", pnl_gap=0.0),
          row("BBB", 4, pnl_gap=300.0),
          row("CCC", 2, best="-0.35", pnl_gap=50.0)]
    w2 = [row("AAA", 1, best="-0.30", pnl_gap=0.0),
          row("BBB", 5, pnl_gap=500.0),
          row("CCC", 3, pnl_gap=150.0, thin=True)]
    w4 = [row("AAA", 2, best="-0.35", pnl_gap=80.0),
          row("BBB", 3, pnl_gap=200.0)]
    return {0: {"rows": w0, "summary": summary(w0),
                "window": {"start": "2024-12-10", "end": "2026-12-10",
                           "years": 2, "offset_years": 0}},
            2: {"rows": w2, "summary": summary(w2),
                "window": {"start": "2022-12-10", "end": "2024-12-10",
                           "years": 2, "offset_years": 2}},
            4: {"rows": w4, "summary": summary(w4),
                "window": {"start": "2020-12-10", "end": "2022-12-10",
                           "years": 2, "offset_years": 4}}}


def test_parse_delta_windows():
    assert parse_delta_windows("0,2,4") == [0, 2, 4]
    assert parse_delta_windows("4,0") == [0, 4]
    for bad in ("", "2", "0,0", "-1,2", "a,b", None):
        with pytest.raises(ValueError):
            parse_delta_windows(bad)


def test_aggregation_medians_and_verdicts():
    compared = compare_delta_compare_windows(windowed())
    by = {r["ticker"]: r for r in compared["rows"]}
    # AAA ranks 1,1,2 -> median 1, first in 2, top-2 in 3, mixed
    # (not first everywhere), best tally counts readable windows
    assert by["AAA"]["median_default_rank"] == 1
    assert by["AAA"]["default_first_windows"] == 2
    assert by["AAA"]["default_top_two_windows"] == 3
    assert by["AAA"]["best_tally"] == {"-0.30": 2, "-0.35": 1}
    assert by["AAA"]["verdict"] == "mixed"
    # BBB ranks 4,5,3 -> median 4, never top-2, median gap 300
    assert by["BBB"]["median_default_rank"] == 4
    assert by["BBB"]["median_pnl_gap"] == 300.0
    assert by["BBB"]["verdict"] == "default never top-2"
    # CCC: thin in w2, absent in w4 -> only w0 counts
    assert by["CCC"]["readable_windows"] == 1
    assert by["CCC"]["median_default_rank"] == 2
    assert by["CCC"]["per_window"][4] is None
    assert by["CCC"]["per_window"][2]["thin"] is True
    # rows rank by median default rank, best first
    assert [r["ticker"] for r in compared["rows"]] == ["AAA", "CCC", "BBB"]


def test_summary_counts():
    s = compare_delta_compare_windows(windowed())["summary"]
    assert s["tickers_compared"] == 3
    assert s["windows_compared"] == 3
    assert s["readable_cells"] == 7  # 3 + 3 + 1 (CCC thin/absent)
    assert s["default_never_top_two"] == 1
    assert s["default_first_everywhere"] == 0
    assert s["mixed"] == 2
    assert s["most_common_best"] == "-0.40"
    assert s["best_tally"]["-0.40"] == 3  # BBB x3 readable windows


def test_thin_everywhere_and_empty():
    thin = {0: {"rows": [row("AAA", 1, thin=True)],
                "summary": summary([row("AAA", 1, thin=True)]),
                "window": None},
            2: {"rows": [], "summary": summary([]), "window": None}}
    compared = compare_delta_compare_windows(thin)
    assert compared["rows"][0]["verdict"] == "thin everywhere"
    assert compared["rows"][0]["median_default_rank"] is None
    assert compared["summary"]["readable_tickers"] == 0
    assert compared["summary"]["most_common_best"] is None


def test_payload_json_and_markdown():
    cfg = load_cfg()
    payload = build_delta_compare_multiwindow_payload(
        windowed(), cfg, [-0.20, -0.25, -0.30, -0.35, -0.40])
    json.dumps(payload)  # must be JSON-serializable (string keys)
    assert payload["summary"]["windows_compared"] == 3
    assert set(payload["rows"][0]["per_window"]) == {"0", "2", "4"}
    md = render_delta_compare_multiwindow_markdown(payload)
    assert "Across Windows" in md
    assert "Window recent" in md and "Window 4y ago" in md
    assert "| AAA |" in md and "default never top-2" in md
    assert "not financial advice" in md
    assert "overlap" in md  # the spacing caveat is printed


def business_days(n, start=date(2019, 1, 7)):
    days, d = [], start
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def test_multiwindow_fetcher_slices_one_series(monkeypatch):
    cfg = load_cfg()
    dates = business_days(1600)
    rng = random.Random(11)
    closes = [100.0]
    for _ in range(len(dates) - 1):
        closes.append(closes[-1] * math.exp(0.0003 + 0.011 * rng.gauss(0, 1)))
    calls = []

    def fake_fetch(ticker, period):
        calls.append(period)
        return closes, dates

    monkeypatch.setattr(backtest_cli, "get_closes_with_dates", fake_fetch)
    out, errors = backtest_cli.backtest_delta_compare_multiwindow(
        "SPY", cfg, 2, [0, 2, 4])
    assert calls == ["6y"]  # one fetch: years + max offset
    assert sorted(out) == [0, 2, 4] or errors  # windows may floor-fail
    for off, res in out.items():
        assert res["window"]["offset_years"] == off
        assert len(res["ranked"]) == 5
        assert sum(1 for r in res["ranked"] if r["is_default"]) == 1


def test_cli_rejects_delta_windows_misuse():
    base = [sys.executable, "backtest.py"]
    cwd = os.path.join(os.path.dirname(__file__), "..")
    for argv in (["--delta-windows", "0,2"],
                 ["--delta-compare", "--delta-windows", "0,2",
                  "--offset-years", "2"],
                 ["--delta-compare", "--delta-windows", "2"]):
        proc = subprocess.run(base + argv, cwd=cwd,
                              capture_output=True, text=True)
        assert proc.returncode != 0
