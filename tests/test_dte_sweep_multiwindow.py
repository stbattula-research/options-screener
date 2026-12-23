"""Tests for the v33 entry-DTE sweep across windows (research only).

`backtest_dte_sweep_multiwindow` is tested with a stubbed
`get_closes_with_dates` (no network); the comparison/aggregate/
payload/report layers are pure and tested with hand-built ranked
rows in the v31 shape. The thin yfinance fetch is covered by the
live smoke run, not by unit tests.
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

from options_screener.backtest import (build_dte_sweep_multiwindow_payload,
                                       compare_dte_sweep_windows,
                                       compare_dte_sweeps, dte_key,
                                       parse_dte_windows,
                                       render_dte_sweep_multiwindow_markdown)

import backtest as backtest_cli

CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "config.yaml")


def load_cfg():
    with open(CFG_PATH) as f:
        return yaml.safe_load(f)


def ranked_row(entry_dte, pnl, trades=20, eff=0.05, eff_rank=1,
               assigned=1, rank=1, is_default=False):
    """One rank_dte_sweep-shaped row, hand-built (v31 shape)."""
    return {"key": dte_key(entry_dte), "entry_dte": entry_dte,
            "summary": {"trades": trades, "win_rate": 0.7,
                        "total_pnl": pnl, "avg_return_on_risk": 0.01,
                        "avg_days_held": 10.0, "worst_trade": -100.0,
                        "max_drawdown": 200.0},
            "efficiency": {"capital_days": 100000.0,
                           "annualized_return_on_capital": eff},
            "assigned": assigned, "is_default": is_default,
            "delta_vs_default": 0.0, "rank": rank,
            "efficiency_rank": eff_rank}


def sweep(best_dte=45, default_rank=4, default_pnl=100.0,
          best_pnl=300.0, trades=20, eff_best_dte=None):
    """A 4-DTE ranked sweep; default is 35 at `default_rank`."""
    eff_best_dte = eff_best_dte or best_dte
    rows = []
    others = [d for d in (30, 35, 40, 45) if d not in (best_dte, 35)]
    rank = 1
    for d in [best_dte] + others + [35]:
        is_def = d == 35
        rows.append(ranked_row(
            d, default_pnl if is_def else best_pnl - rank * 10,
            trades=trades,
            eff=0.09 if d == eff_best_dte else 0.05,
            eff_rank=1 if d == eff_best_dte else 2,
            rank=default_rank if is_def else rank,
            is_default=is_def))
        rank += 1
    rows.sort(key=lambda r: r["rank"])
    if rows[0]["entry_dte"] != best_dte:  # default_rank=1 case
        rows[0]["summary"]["total_pnl"] = best_pnl
    return rows


def windowed(per_offset):
    """{offset: {ticker: ranked}} -> compare-ready windowed dict."""
    out = {}
    for off, sweeps in per_offset.items():
        compared = compare_dte_sweeps(sweeps)
        out[off] = {"rows": compared["rows"],
                    "summary": compared["summary"],
                    "window": {"start": f"{2026 - off - 2}-01-01",
                               "end": f"{2026 - off}-01-01",
                               "years": 2, "offset_years": off}}
    return out


# --- parse_dte_windows -------------------------------------------------

def test_parse_dte_windows_sorts_and_accepts():
    assert parse_dte_windows("4,0,2") == [0, 2, 4]
    assert parse_dte_windows("0,2") == [0, 2]


@pytest.mark.parametrize("bad", ["", "  ", None, "0", "0,0", "-1,2",
                                 "a,b", "0,x"])
def test_parse_dte_windows_rejects(bad):
    with pytest.raises(ValueError):
        parse_dte_windows(bad)


# --- compare_dte_sweeps ------------------------------------------------

def test_compare_gap_and_agreement_math():
    compared = compare_dte_sweeps({"SPY": sweep()})
    row = compared["rows"][0]
    assert row["default_rank"] == 4
    assert row["best_key"] == "dte=45"
    assert row["pnl_gap"] == pytest.approx(300.0 - 10 - 100.0)
    assert row["rankings_agree"] is True
    assert row["efficiency_gap"] == pytest.approx(0.09 - 0.05)
    assert row["thin"] is False
    s = compared["summary"]
    assert s["default_last"] == 1 and s["default_first"] == 0
    assert s["most_common_best"] == "dte=45"
    assert s["rankings_agree"] == 1


def test_compare_rankings_can_disagree():
    compared = compare_dte_sweeps(
        {"SPY": sweep(best_dte=45, eff_best_dte=30)})
    row = compared["rows"][0]
    assert row["best_key"] == "dte=45"
    assert row["efficiency_best_key"] == "dte=30"
    assert row["rankings_agree"] is False
    assert compared["summary"]["rankings_agree"] == 0


def test_compare_thin_rows_never_count():
    compared = compare_dte_sweeps({
        "SPY": sweep(trades=20),
        "THIN": sweep(best_dte=30, trades=5),
    })
    s = compared["summary"]
    assert s["tickers_compared"] == 2
    assert s["readable_tickers"] == 1
    assert s["best_tally"] == {"dte=45": 1}


def test_compare_empty_and_zero_trade():
    assert compare_dte_sweeps({})["summary"]["readable_tickers"] == 0
    rows = [ranked_row(35, 0.0, trades=0, is_default=True, rank=1)]
    compared = compare_dte_sweeps({"SPY": rows})
    assert compared["rows"][0]["pnl_gap"] is None
    assert compared["rows"][0]["thin"] is True


# --- compare_dte_sweep_windows -----------------------------------------

def test_aggregate_verdicts_and_medians():
    w = windowed({
        0: {"AAA": sweep(default_rank=1, best_dte=35),
            "BBB": sweep(default_rank=4),
            "CCC": sweep(default_rank=2, best_dte=40)},
        2: {"AAA": sweep(default_rank=1, best_dte=35),
            "BBB": sweep(default_rank=4),
            "CCC": sweep(default_rank=4)},
        4: {"AAA": sweep(default_rank=1, best_dte=35),
            "BBB": sweep(default_rank=4),
            "CCC": sweep(default_rank=3, best_dte=30)},
    })
    compared = compare_dte_sweep_windows(w)
    by = {r["ticker"]: r for r in compared["rows"]}
    assert by["AAA"]["verdict"] == \
        "default first in every readable window"
    assert by["BBB"]["verdict"] == \
        "default last in every readable window"
    assert by["CCC"]["verdict"] == "mixed"
    assert by["CCC"]["median_default_rank"] == 3
    assert by["BBB"]["default_last_windows"] == 3
    s = compared["summary"]
    assert s["windows_compared"] == 3
    assert s["readable_cells"] == 9
    assert s["default_first_everywhere"] == 1
    assert s["default_last_everywhere"] == 1
    assert s["mixed"] == 1
    # rows rank by median default rank: AAA first, BBB last
    assert [r["ticker"] for r in compared["rows"]] == \
        ["AAA", "CCC", "BBB"]


def test_aggregate_thin_cells_print_but_never_count():
    w = windowed({
        0: {"SPY": sweep(default_rank=4)},
        2: {"SPY": sweep(default_rank=1, best_dte=35, trades=4)},
    })
    compared = compare_dte_sweep_windows(w)
    row = compared["rows"][0]
    assert row["per_window"][2]["thin"] is True
    assert row["readable_windows"] == 1
    assert row["median_default_rank"] == 4
    assert row["verdict"] == "default last in every readable window"


def test_aggregate_missing_ticker_window_is_none_cell():
    w = windowed({0: {"SPY": sweep()}, 2: {"QQQ": sweep()}})
    compared = compare_dte_sweep_windows(w)
    by = {r["ticker"]: r for r in compared["rows"]}
    assert by["SPY"]["per_window"][2] is None
    assert by["SPY"]["readable_windows"] == 1


# --- payload + render ----------------------------------------------------

def test_payload_json_and_markdown():
    cfg = load_cfg()
    w = windowed({0: {"SPY": sweep()}, 2: {"SPY": sweep(
        default_rank=1, best_dte=35)}})
    payload = build_dte_sweep_multiwindow_payload(w, cfg, [30, 35, 40, 45])
    json.dumps(payload)  # must be JSON-serializable as built
    assert payload["rows"][0]["per_window"].keys() == {"0", "2"}
    md = render_dte_sweep_multiwindow_markdown(payload)
    assert "Entry-DTE Sweep Across Windows" in md
    assert "Window recent" in md and "Window 2y ago" in md
    assert "mixed" in md
    assert "not financial advice" in md


def test_render_no_readable_windows():
    cfg = load_cfg()
    w = windowed({0: {"SPY": sweep(trades=3)},
                  2: {"SPY": sweep(trades=3)}})
    payload = build_dte_sweep_multiwindow_payload(w, cfg, [30, 35, 40, 45])
    md = render_dte_sweep_multiwindow_markdown(payload)
    assert "No ticker had a readable window" in md
    assert "thin everywhere" in md


# --- CLI wiring ----------------------------------------------------------

def business_days(n, start=date(2019, 1, 7)):
    days, d = [], start
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def test_multiwindow_fetch_slices_one_series(monkeypatch):
    cfg = load_cfg()
    # series must end near today: slice_window carves relative to it
    days = business_days(1900, start=date.today() - timedelta(days=2700))
    rng = random.Random(3)
    prices = [100.0]
    for _ in range(len(days) - 1):
        prices.append(prices[-1] * math.exp(
            0.0003 - 0.5 * 0.011 ** 2 + 0.011 * rng.gauss(0, 1)))
    calls = []

    def fake_fetch(ticker, period):
        calls.append((ticker, period))
        return prices, days

    monkeypatch.setattr(backtest_cli, "get_closes_with_dates", fake_fetch)
    out, errors = backtest_cli.backtest_dte_sweep_multiwindow(
        "SPY", cfg, 2, [0, 2, 4])
    assert calls == [("SPY", "6y")]  # one fetch, years + max offset
    assert errors == []
    assert sorted(out) == [0, 2, 4]
    for off in (0, 2, 4):
        assert len(out[off]["ranked"]) == 4
        assert out[off]["window"]["offset_years"] == off


def test_cli_rejects_dte_windows_without_sweep():
    proc = subprocess.run(
        [sys.executable, "backtest.py", "--dte-windows", "0,2"],
        cwd=os.path.join(os.path.dirname(__file__), ".."),
        capture_output=True, text=True)
    assert proc.returncode == 2
    assert "--dte-windows only applies with --dte-sweep" in proc.stderr


def test_cli_rejects_dte_windows_with_offset_years():
    proc = subprocess.run(
        [sys.executable, "backtest.py", "--dte-sweep",
         "--dte-windows", "0,2", "--offset-years", "2"],
        cwd=os.path.join(os.path.dirname(__file__), ".."),
        capture_output=True, text=True)
    assert proc.returncode == 2
    assert "cannot be combined" in proc.stderr
