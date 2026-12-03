"""Tests for the v25 delta-target sensitivity sweep (research only).

All tests use a fixed-seed synthetic price series — no network, no fixtures.
"""

import json
import math
import os
import random

import yaml

import pytest

from options_screener.backtest import (DEFAULT_DELTA_GRID,
                                       build_delta_sweep_payload,
                                       default_delta_key, delta_key,
                                       rank_delta_sweep,
                                       render_delta_sweep_markdown,
                                       simulate, simulate_trade,
                                       sweep_deltas)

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


# ---------------------------------------------------------------- delta override

def test_delta_override_changes_strike_and_premium(prices, cfg):
    shallow = simulate_trade(prices, 21, 35, 0.20, cfg, target_delta=-0.20)
    deep = simulate_trade(prices, 21, 35, 0.20, cfg, target_delta=-0.40)
    # deeper delta = strike closer to spot = more premium
    assert deep["strike"] > shallow["strike"]
    assert deep["premium_per_share"] > shallow["premium_per_share"]
    assert deep["delta"] < shallow["delta"]
    assert abs(deep["delta"] - (-0.40)) < 0.01
    assert abs(shallow["delta"] - (-0.20)) < 0.01


def test_no_override_matches_default(prices, cfg):
    plain = simulate(prices, cfg)
    explicit = simulate(prices, cfg,
                        target_delta=cfg["strategy"]["target_delta"])
    assert [t["pnl_per_contract"] for t in plain] == [
        t["pnl_per_contract"] for t in explicit]


def test_delta_override_does_not_mutate_cfg(prices, cfg):
    before = dict(cfg["strategy"])
    simulate(prices, cfg, target_delta=-0.20)
    simulate_trade(prices, 21, 35, 0.2, cfg, target_delta=-0.40)
    assert cfg["strategy"] == before


def test_delta_monotonic_premium(prices, cfg):
    # premium rises monotonically as the target delta deepens
    premiums = []
    for d in [-0.20, -0.25, -0.30, -0.35, -0.40]:
        t = simulate_trade(prices, 21, 35, 0.20, cfg, target_delta=d)
        premiums.append(t["premium_per_share"])
    assert premiums == sorted(premiums)


# ---------------------------------------------------------------- sweep engine

def test_sweep_covers_full_grid(prices, cfg):
    out = sweep_deltas(prices, cfg, [-0.20, -0.40])
    assert len(out) == 2
    assert set(out) == {delta_key(-0.20), delta_key(-0.40)}
    for res in out.values():
        assert "trades" in res and "summary" in res and "target_delta" in res


def test_sweep_default_delta_present(prices, cfg):
    out = sweep_deltas(prices, cfg, DEFAULT_DELTA_GRID["deltas"])
    assert default_delta_key(cfg) in out
    assert default_delta_key(cfg) == delta_key(
        cfg["strategy"]["target_delta"])
    assert default_delta_key(cfg) == "delta=-0.30"


def test_delta_key_format():
    assert delta_key(-0.30) == "delta=-0.30"
    assert delta_key(-0.2) == "delta=-0.20"


def test_rank_delta_sweep_orders_by_pnl(prices, cfg):
    out = sweep_deltas(prices, cfg, DEFAULT_DELTA_GRID["deltas"])
    rows = rank_delta_sweep(out, default_delta_key(cfg))
    assert len(rows) == len(out)
    pnls = [r["summary"]["total_pnl"] for r in rows]
    assert pnls == sorted(pnls, reverse=True)
    assert [r["rank"] for r in rows] == list(range(1, len(rows) + 1))


def test_rank_delta_sweep_flags_default_and_deltas(prices, cfg):
    out = sweep_deltas(prices, cfg, DEFAULT_DELTA_GRID["deltas"])
    default_key = default_delta_key(cfg)
    rows = rank_delta_sweep(out, default_key)
    defaults = [r for r in rows if r["is_default"]]
    assert len(defaults) == 1
    d = defaults[0]
    assert d["delta_vs_default"] == 0.0
    assert all(r["delta_vs_default"] == round(
        r["summary"]["total_pnl"] - out[default_key]["summary"]["total_pnl"], 2)
               for r in rows)


def test_rank_delta_sweep_counts_assigned(prices, cfg):
    out = sweep_deltas(prices, cfg, DEFAULT_DELTA_GRID["deltas"])
    rows = rank_delta_sweep(out, default_delta_key(cfg))
    for r in rows:
        expected = sum(1 for t in out[r["key"]]["trades"] if t["assigned"])
        assert r["assigned"] == expected
        assert 0 <= r["assigned"] <= r["summary"]["trades"]


def test_assigned_share_rises_with_deeper_delta(prices, cfg):
    # deeper strikes are breached more often: assignment share should not
    # fall as the target delta deepens (on a fixed series, weak form)
    out = sweep_deltas(prices, cfg, DEFAULT_DELTA_GRID["deltas"])
    shares = []
    for d in DEFAULT_DELTA_GRID["deltas"]:
        res = out[delta_key(d)]
        n = res["summary"]["trades"]
        shares.append(sum(1 for t in res["trades"] if t["assigned"]) / n
                      if n else 0)
    assert shares[-1] >= shares[0]


def test_sweep_on_empty_series(cfg):
    out = sweep_deltas([100.0] * 10, cfg, [-0.30])
    s = list(out.values())[0]["summary"]
    assert s["trades"] == 0
    assert s["win_rate"] is None
    ranked = rank_delta_sweep(out, default_delta_key(cfg))
    assert len(ranked) == 1  # zero-trade delta still ranks cleanly
    assert ranked[0]["assigned"] == 0


# ---------------------------------------------------------------- payload/report

def test_delta_sweep_payload_json_serializable(prices, cfg):
    out = sweep_deltas(prices, cfg, DEFAULT_DELTA_GRID["deltas"])
    rows = rank_delta_sweep(out, default_delta_key(cfg))
    payload = build_delta_sweep_payload({"SPY": rows}, cfg,
                                        DEFAULT_DELTA_GRID["deltas"])
    json.dumps(payload)  # must not raise
    assert payload["tickers"]["SPY"][0]["rank"] == 1
    assert any("skew" in a for a in payload["assumptions"])
    assert payload["deltas"] == DEFAULT_DELTA_GRID["deltas"]


def test_delta_sweep_markdown_marks_default_and_ranks(prices, cfg):
    out = sweep_deltas(prices, cfg, DEFAULT_DELTA_GRID["deltas"])
    rows = rank_delta_sweep(out, default_delta_key(cfg))
    md = render_delta_sweep_markdown(build_delta_sweep_payload(
        {"SPY": rows}, cfg, DEFAULT_DELTA_GRID["deltas"]))
    assert "★ default" in md
    assert "| 1 |" in md  # rank column present
    assert "Assigned" in md
    assert "How to read this" in md
    assert "paper-trade before" in md  # risk disclaimer footer
