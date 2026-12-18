"""Tests for the v31 entry-DTE sensitivity sweep (research only).

All tests use a fixed-seed synthetic price series — no network, no fixtures.
"""

import json
import math
import os
import random

import yaml

import pytest

from options_screener.backtest import (DEFAULT_DTE_GRID,
                                       build_dte_sweep_payload,
                                       capital_efficiency,
                                       default_dte_key, default_entry_dte,
                                       dte_key, rank_dte_sweep,
                                       render_dte_sweep_markdown,
                                       simulate, sweep_dtes)

CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "config.yaml")


def gbmm_walk(n, start=100.0, mu=0.0003, sigma=0.011, seed=7):
    """Deterministic daily closes: GBM with a fixed seed."""
    rng = random.Random(seed)
    prices = [start]
    for _ in range(1, n):
        prices.append(prices[-1] * math.exp(
            mu - 0.5 * sigma ** 2 + sigma * rng.gauss(0, 1)))
    return prices


@pytest.fixture(scope="module")
def cfg():
    with open(CFG_PATH) as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def prices():
    return gbmm_walk(504)  # ~2 trading years


# ---------------------------------------------------------------- DTE override

def test_entry_dte_override_sets_trade_dte(prices, cfg):
    trades = simulate(prices, cfg, entry_dte=45)
    assert trades
    assert all(t["dte"] == 45 for t in trades)


def test_no_override_matches_default(prices, cfg):
    plain = simulate(prices, cfg)
    explicit = simulate(prices, cfg, entry_dte=default_entry_dte(cfg))
    assert [t["pnl_per_contract"] for t in plain] == [
        t["pnl_per_contract"] for t in explicit]
    assert default_entry_dte(cfg) == cfg["backtest"]["entry_dte"]


def test_entry_dte_override_does_not_mutate_cfg(prices, cfg):
    before = dict(cfg["backtest"])
    simulate(prices, cfg, entry_dte=30)
    sweep_dtes(prices, cfg, [30, 45])
    assert cfg["backtest"] == before


def test_longer_dte_holds_longer_on_average(prices, cfg):
    # the manage-DTE exit is fixed, so the longest entry is managed
    # much later than the shortest. (Not strictly monotonic in between:
    # entry days shift as exit timing differs, and profit exits can
    # make a 40-DTE run hold slightly longer than a 45-DTE run.)
    out = sweep_dtes(prices, cfg, DEFAULT_DTE_GRID["dtes"])
    held = {d: out[dte_key(d)]["summary"]["avg_days_held"]
            for d in DEFAULT_DTE_GRID["dtes"]}
    assert held[45] > held[30]


def test_longer_dte_collects_more_premium_per_trade(prices, cfg):
    out = sweep_dtes(prices, cfg, [30, 45])
    def avg_premium(res):
        ts = res["trades"]
        return sum(t["premium_per_share"] for t in ts) / len(ts)
    assert avg_premium(out[dte_key(45)]) > avg_premium(out[dte_key(30)])


# ---------------------------------------------------------------- sweep engine

def test_sweep_covers_full_grid(prices, cfg):
    out = sweep_dtes(prices, cfg, DEFAULT_DTE_GRID["dtes"])
    assert set(out) == {dte_key(d) for d in DEFAULT_DTE_GRID["dtes"]}
    for d, res in out.items():
        assert res["entry_dte"] == int(d.split("=")[1])
        assert "trades" in res and "summary" in res
        assert "efficiency" in res


def test_sweep_default_dte_present(prices, cfg):
    out = sweep_dtes(prices, cfg, DEFAULT_DTE_GRID["dtes"])
    assert default_dte_key(cfg) in out
    assert default_dte_key(cfg) == "dte=35"


def test_dte_key_format():
    assert dte_key(35) == "dte=35"
    assert dte_key(30.0) == "dte=30"


def test_sweep_rejects_dte_at_or_below_manage_dte(prices, cfg):
    manage = cfg["exits"]["manage_dte"]
    with pytest.raises(ValueError, match="manage-DTE"):
        sweep_dtes(prices, cfg, [manage])
    with pytest.raises(ValueError, match="manage-DTE"):
        sweep_dtes(prices, cfg, [35, manage - 7])


def test_rank_orders_by_pnl_and_flags_default(prices, cfg):
    out = sweep_dtes(prices, cfg, DEFAULT_DTE_GRID["dtes"])
    rows = rank_dte_sweep(out, default_dte_key(cfg))
    pnls = [r["summary"]["total_pnl"] for r in rows]
    assert pnls == sorted(pnls, reverse=True)
    assert [r["rank"] for r in rows] == list(range(1, len(rows) + 1))
    defaults = [r for r in rows if r["is_default"]]
    assert len(defaults) == 1
    assert defaults[0]["delta_vs_default"] == 0.0
    assert all(r["delta_vs_default"] == round(
        r["summary"]["total_pnl"]
        - out[default_dte_key(cfg)]["summary"]["total_pnl"], 2)
        for r in rows)


def test_efficiency_rank_is_a_permutation(prices, cfg):
    out = sweep_dtes(prices, cfg, DEFAULT_DTE_GRID["dtes"])
    rows = rank_dte_sweep(out, default_dte_key(cfg))
    assert sorted(r["efficiency_rank"] for r in rows) == list(
        range(1, len(rows) + 1))
    best = min(rows, key=lambda r: r["efficiency_rank"])
    effs = [r["efficiency"]["annualized_return_on_capital"]
            for r in rows]
    assert best["efficiency"]["annualized_return_on_capital"] == max(effs)


def test_rank_counts_assigned(prices, cfg):
    out = sweep_dtes(prices, cfg, DEFAULT_DTE_GRID["dtes"])
    rows = rank_dte_sweep(out, default_dte_key(cfg))
    for r in rows:
        expected = sum(1 for t in out[r["key"]]["trades"] if t["assigned"])
        assert r["assigned"] == expected


# ---------------------------------------------------------------- efficiency

def test_capital_efficiency_math():
    trades = [
        {"strike": 100.0, "days_held": 10, "pnl_per_contract": 252.0},
        {"strike": 50.0, "days_held": 20, "pnl_per_contract": -100.0},
    ]
    eff = capital_efficiency(trades)
    # capital-days = 100*100*10 + 50*100*20 = 200,000
    assert eff["capital_days"] == 200000.0
    # annualized = 152 / (200000/252)
    assert eff["annualized_return_on_capital"] == round(
        152.0 / (200000.0 / 252), 4)


def test_capital_efficiency_empty_is_none_not_zero():
    eff = capital_efficiency([])
    assert eff["capital_days"] == 0.0
    assert eff["annualized_return_on_capital"] is None


def test_sweep_on_empty_series(cfg):
    out = sweep_dtes([100.0] * 10, cfg, [35])
    res = out[dte_key(35)]
    assert res["summary"]["trades"] == 0
    assert res["efficiency"]["annualized_return_on_capital"] is None
    rows = rank_dte_sweep(out, default_dte_key(cfg))
    assert len(rows) == 1
    assert rows[0]["efficiency_rank"] == 1


# ---------------------------------------------------------------- payload/report

def test_payload_and_markdown(prices, cfg):
    out = sweep_dtes(prices, cfg, DEFAULT_DTE_GRID["dtes"])
    rows = rank_dte_sweep(out, default_dte_key(cfg))
    payload = build_dte_sweep_payload(
        {"SPY": rows}, cfg, DEFAULT_DTE_GRID["dtes"])
    json.dumps(payload)  # JSON-serializable
    assert payload["dtes"] == [30, 35, 40, 45]
    md = render_dte_sweep_markdown(payload)
    assert "Entry-DTE Sensitivity Sweep" in md
    assert "★ default" in md
    assert "Ann. return on capital" in md
    assert "Best capital efficiency" in md
    assert "not financial advice" in md


def test_config_grid_matches_default(cfg):
    assert cfg["dte_sweep"]["dtes"] == DEFAULT_DTE_GRID["dtes"]
    # the grid spans the live band and contains the backtest default
    assert cfg["dte_sweep"]["dtes"][0] == cfg["strategy"]["dte_min"]
    assert cfg["dte_sweep"]["dtes"][-1] == cfg["strategy"]["dte_max"]
    assert default_entry_dte(cfg) in cfg["dte_sweep"]["dtes"]
