"""Tests for the v26 multi-ticker delta-target comparison (research only).

All tests use hand-built ranked rows or fixed-seed synthetic price
series — no network, no fixtures.
"""

import json
import math
import os
import random

import yaml

import pytest

from options_screener.backtest import (DEFAULT_DELTA_GRID,
                                       build_delta_compare_payload,
                                       compare_delta_sweeps, delta_key,
                                       rank_delta_sweep,
                                       render_delta_compare_markdown,
                                       sweep_deltas)

CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "config.yaml")


def load_cfg():
    with open(CFG_PATH) as f:
        return yaml.safe_load(f)


def ranked_row(delta, pnl, trades=20, win_rate=0.7, ror=0.0010,
               assigned=1, rank=1, is_default=False):
    """One rank_delta_sweep-shaped row, hand-built."""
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


def sweep_for(rows):
    """{ticker: [ranked rows]} -> {ticker: ranked rows} (already ranked)."""
    return rows


# ---------------------------------------------------------------- gaps

def test_gap_math_best_minus_default():
    compared = compare_delta_sweeps(sweep_for({
        "SPY": [ranked_row(-0.40, 5000.0, ror=0.0018, assigned=3, rank=1),
                ranked_row(-0.30, 1000.0, ror=0.0005, assigned=1, rank=4,
                           is_default=True)],
    }))
    row = compared["rows"][0]
    assert row["ticker"] == "SPY"
    assert row["default_rank"] == 4
    assert row["best_key"] == "delta=-0.40"
    assert row["pnl_gap"] == 4000.0
    assert row["ror_gap"] == pytest.approx(0.0013)
    assert row["assigned_gap"] == 2
    assert row["thin"] is False


def test_default_first_has_zero_gap():
    compared = compare_delta_sweeps(sweep_for({
        "SPY": [ranked_row(-0.30, 3000.0, ror=0.0012, assigned=1, rank=1,
                           is_default=True),
                ranked_row(-0.40, 1000.0, ror=0.0004, assigned=2, rank=2)],
    }))
    row = compared["rows"][0]
    assert row["default_rank"] == 1
    assert row["pnl_gap"] == 0.0
    assert row["ror_gap"] == 0.0
    # best IS the default, so every gap is zero even though the runner-up
    # was assigned more often
    assert row["assigned_gap"] == 0


def test_rows_ranked_by_pnl_gap_desc():
    compared = compare_delta_sweeps(sweep_for({
        "A": [ranked_row(-0.40, 2000.0, rank=1),
              ranked_row(-0.30, 1500.0, rank=2, is_default=True)],
        "B": [ranked_row(-0.40, 9000.0, rank=1),
              ranked_row(-0.30, 1000.0, rank=5, is_default=True)],
    }))
    assert [r["ticker"] for r in compared["rows"]] == ["B", "A"]
    assert compared["rows"][0]["pnl_gap"] == 8000.0
    assert compared["rows"][1]["pnl_gap"] == 500.0


# ---------------------------------------------------------------- summary

def test_summary_counts_and_medians():
    compared = compare_delta_sweeps(sweep_for({
        "A": [ranked_row(-0.40, 3000.0, ror=0.0015, assigned=2, rank=1),
              ranked_row(-0.30, 1000.0, ror=0.0005, assigned=0, rank=3,
                         is_default=True)],
        "B": [ranked_row(-0.30, 4000.0, ror=0.0012, assigned=1, rank=1,
                         is_default=True),
              ranked_row(-0.40, 2000.0, ror=0.0008, assigned=1, rank=2)],
        "C": [ranked_row(-0.35, 2500.0, ror=0.0010, assigned=1, rank=1),
              ranked_row(-0.30, 2000.0, ror=0.0009, assigned=0, rank=2,
                         is_default=True)],
    }))
    s = compared["summary"]
    assert s["tickers_compared"] == 3
    assert s["readable_tickers"] == 3
    assert s["default_first"] == 1
    assert s["default_top_two"] == 2
    assert s["median_default_rank"] == 2
    # gaps: A 2000, B 0, C 500 -> median 500
    assert s["median_pnl_gap"] == 500.0
    # ror gaps: A 0.0010, B 0.0, C 0.0001 -> median 0.0001
    assert s["median_ror_gap"] == pytest.approx(0.0001)
    # assigned gaps: A 2, B 0, C 1 -> median 1
    assert s["median_assigned_gap"] == 1
    # best deltas: -0.40, -0.30, -0.35 -> no repeat; max() picks first max
    assert s["most_common_best"] in ("delta=-0.40", "delta=-0.30",
                                     "delta=-0.35")
    assert s["best_tally"][s["most_common_best"]] == 1


def test_most_common_best_tally():
    compared = compare_delta_sweeps(sweep_for({
        "A": [ranked_row(-0.40, 3000.0, rank=1),
              ranked_row(-0.30, 1000.0, rank=3, is_default=True)],
        "B": [ranked_row(-0.40, 5000.0, rank=1),
              ranked_row(-0.30, 2000.0, rank=2, is_default=True)],
        "C": [ranked_row(-0.25, 2500.0, rank=1),
              ranked_row(-0.30, 2000.0, rank=2, is_default=True)],
    }))
    s = compared["summary"]
    assert s["most_common_best"] == "delta=-0.40"
    assert s["best_tally"] == {"delta=-0.40": 2, "delta=-0.25": 1}


# ---------------------------------------------------------------- thin / empty

def test_thin_when_default_has_few_trades():
    compared = compare_delta_sweeps(sweep_for({
        "SPY": [ranked_row(-0.40, 5000.0, trades=20, rank=1),
                ranked_row(-0.30, 1000.0, trades=4, rank=2,
                           is_default=True)],
    }))
    row = compared["rows"][0]
    assert row["thin"] is True
    assert compared["summary"]["readable_tickers"] == 0
    assert compared["summary"]["median_pnl_gap"] is None
    assert compared["summary"]["most_common_best"] is None


def test_zero_trade_default_has_no_gap_and_sorts_last():
    compared = compare_delta_sweeps(sweep_for({
        "A": [ranked_row(-0.40, 3000.0, rank=1),
              ranked_row(-0.30, 1000.0, rank=2, is_default=True)],
        "B": [ranked_row(-0.40, 0.0, trades=0, ror=None, assigned=0,
                         rank=1),
              ranked_row(-0.30, 0.0, trades=0, win_rate=None, ror=None,
                         assigned=0, rank=2, is_default=True)],
    }))
    rows = compared["rows"]
    assert rows[0]["ticker"] == "A"
    assert rows[1]["ticker"] == "B"
    assert rows[1]["pnl_gap"] is None
    assert rows[1]["ror_gap"] is None
    assert rows[1]["thin"] is True


def test_empty_sweeps():
    compared = compare_delta_sweeps({})
    assert compared["rows"] == []
    assert compared["summary"]["tickers_compared"] == 0
    assert compared["summary"]["readable_tickers"] == 0


# ---------------------------------------------------------------- payload / render

def test_payload_json_serializable_and_render():
    payload = build_delta_compare_payload(sweep_for({
        "SPY": [ranked_row(-0.40, 5000.0, ror=0.0018, assigned=3, rank=1),
                ranked_row(-0.30, 1000.0, ror=0.0005, assigned=1, rank=4,
                           is_default=True)],
        "QQQ": [ranked_row(-0.30, 4000.0, ror=0.0012, assigned=1, rank=1,
                           is_default=True),
                ranked_row(-0.40, 2000.0, ror=0.0008, assigned=1, rank=2)],
    }), load_cfg(), DEFAULT_DELTA_GRID["deltas"])
    json.dumps(payload)  # must not raise
    assert payload["mode"] == "Multi-ticker delta-target comparison"
    assert payload["summary"]["tickers_compared"] == 2
    md = render_delta_compare_markdown(payload)
    assert "Multi-Ticker Delta-Target Comparison" in md
    assert "default (`delta=-0.30`) ranks #1 on 1 of 2" in md
    assert "Most common best delta" in md
    assert "| SPY | #4/2 |" in md
    assert "| QQQ | #1/2 |" in md
    assert "Educational research tool, not financial advice" in md


def test_render_with_no_readable_rows():
    payload = build_delta_compare_payload(sweep_for({
        "SPY": [ranked_row(-0.40, 5000.0, trades=3, rank=1),
                ranked_row(-0.30, 1000.0, trades=3, rank=2,
                           is_default=True)],
    }), load_cfg(), DEFAULT_DELTA_GRID["deltas"])
    md = render_delta_compare_markdown(payload)
    assert "No ticker has enough trades to summarize" in md
    assert "thin ⚠" in md


# ---------------------------------------------------------------- end to end (synthetic)

def gbmm_walk(n, start=100.0, mu=0.0003, sigma=0.011, seed=7):
    rng = random.Random(seed)
    prices = [start]
    for _ in range(1, n):
        prices.append(prices[-1] * math.exp(
            mu - 0.5 * sigma ** 2 + sigma * rng.gauss(0, 1)))
    return prices


def test_end_to_end_synthetic_two_tickers():
    cfg = load_cfg()
    sweeps = {}
    for ticker, seed, start in (("SPY", 7, 100.0), ("QQQ", 11, 200.0)):
        prices = gbmm_walk(504, start=start, seed=seed)
        results = sweep_deltas(prices, cfg,
                               DEFAULT_DELTA_GRID["deltas"])
        sweeps[ticker] = rank_delta_sweep(
            results, "delta=-0.30")
    payload = build_delta_compare_payload(
        sweeps, cfg, DEFAULT_DELTA_GRID["deltas"])
    json.dumps(payload)
    assert payload["summary"]["tickers_compared"] == 2
    assert len(payload["rows"]) == 2
    assert all(r["default_rank"] is not None for r in payload["rows"])
    md = render_delta_compare_markdown(payload)
    assert "SPY" in md and "QQQ" in md
    assert "How to read this" in md
