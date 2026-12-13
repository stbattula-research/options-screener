"""Tests for the v29 transaction-cost sensitivity sweep (research only).

Hand-built trade dicts for the exact arithmetic, plus one synthetic
price series end-to-end. No network.
"""

import json
import math
import os
import random

import yaml

import pytest

from options_screener.backtest import (DEFAULT_COST_SWEEP, apply_costs,
                                       breakeven_slippage,
                                       build_cost_sweep_payload,
                                       render_cost_sweep_markdown, simulate,
                                       sweep_costs)

CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "config.yaml")


def trade(pnl, premium=2.0, exit_value=1.0, reason="profit", strike=100.0):
    return {
        "entry_day": 0, "exit_day": 10, "days_held": 10,
        "entry_price": 110.0, "strike": strike, "dte": 35, "iv": 0.2,
        "delta": -0.30, "premium_per_share": premium,
        "exit_reason": reason, "exit_value_per_share": exit_value,
        "pnl_per_contract": pnl,
        "return_on_risk": round(pnl / (strike * 100), 4),
        "assigned": reason == "expired" and exit_value > 0,
    }


@pytest.fixture(scope="module")
def cfg():
    with open(CFG_PATH) as f:
        return yaml.safe_load(f)


def test_zero_costs_leave_pnl_untouched():
    trades = [trade(100.0), trade(-50.0, reason="loss", exit_value=2.5)]
    adj = apply_costs(trades, 0.0, 0.0)
    assert [t["pnl_per_contract"] for t in adj] == [100.0, -50.0]
    assert all(t["cost_per_contract"] == 0.0 for t in adj)


def test_early_close_pays_both_sides():
    # 10% of $2.00 premium + 10% of $1.00 exit, x100, + 2 x $0.65
    adj = apply_costs([trade(100.0)], 0.10, 0.65)[0]
    assert adj["cost_per_contract"] == pytest.approx(31.30)
    assert adj["pnl_per_contract"] == pytest.approx(68.70)
    assert adj["return_on_risk"] == pytest.approx(68.70 / 10000, abs=1e-4)


def test_expiry_settlement_pays_no_exit_cost():
    # expired ITM: entry slippage + one commission only
    adj = apply_costs(
        [trade(-300.0, exit_value=5.0, reason="expired")], 0.10, 0.65)[0]
    assert adj["cost_per_contract"] == pytest.approx(20.65)


def test_input_trades_not_mutated():
    trades = [trade(100.0)]
    apply_costs(trades, 0.20, 0.65)
    assert trades[0]["pnl_per_contract"] == 100.0
    assert "cost_per_contract" not in trades[0]


def test_breakeven_is_exact():
    trades = [trade(100.0), trade(60.0, premium=1.0, exit_value=0.4)]
    be = breakeven_slippage(trades, 0.65)
    # at breakeven, net total P&L is zero (to rounding of be to 4dp)
    net = sum(t["pnl_per_contract"]
              for t in apply_costs(trades, be, 0.65))
    assert net == pytest.approx(0.0, abs=0.05)
    # and it is the closed form: (160 - 2.60) / (100 * (3.0 + 1.4))
    assert be == pytest.approx(157.40 / 440, abs=1e-4)


def test_breakeven_none_when_gross_under_commissions():
    assert breakeven_slippage([trade(0.50)], 0.65) is None
    assert breakeven_slippage([trade(-10.0)], 0.65) is None
    assert breakeven_slippage([], 0.65) is None


def test_sweep_rows_monotonic_and_retained():
    trades = [trade(100.0), trade(60.0, premium=1.0, exit_value=0.4)]
    res = sweep_costs(trades, [0.0, 0.05, 0.20], 0.65)
    totals = [r["summary"]["total_pnl"] for r in res["rows"]]
    assert totals[0] > totals[1] > totals[2]
    # zero slippage still pays commissions, so retained < 100%
    assert res["rows"][0]["pnl_retained"] == pytest.approx(
        (160 - 2.60) / 160, abs=1e-4)
    assert res["gross_premium"] == 300.0
    assert res["breakeven_slippage"] is not None


def test_retained_none_when_gross_not_positive():
    res = sweep_costs([trade(-10.0)], [0.0, 0.10], 0.65)
    assert all(r["pnl_retained"] is None for r in res["rows"])
    assert res["breakeven_slippage"] is None


def test_payload_and_markdown(cfg):
    trades = [trade(100.0), trade(60.0, premium=1.0, exit_value=0.4)]
    results = {"SPY": sweep_costs(trades, [0.0, 0.05], 0.65),
               "QQQ": sweep_costs([trade(-10.0)], [0.0, 0.05], 0.65)}
    payload = build_cost_sweep_payload(results, cfg, [0.0, 0.05], 0.65)
    json.dumps(payload)  # JSON-serializable
    # yardstick comes from the live liquidity gate in config
    assert payload["liquidity_max_spread_pct"] == \
        cfg["liquidity"]["max_spread_pct"]
    assert payload["half_spread_pct"] == pytest.approx(
        cfg["liquidity"]["max_spread_pct"] / 2)
    md = render_cost_sweep_markdown(payload)
    assert "Breakeven slippage: **" in md          # SPY solves
    assert "Breakeven slippage: **none**" in md    # QQQ does not
    assert "not financial advice" in md


def test_config_grid_matches_default(cfg):
    assert cfg["cost_sweep"]["slippage_pcts"] == \
        DEFAULT_COST_SWEEP["slippage_pcts"]
    assert cfg["cost_sweep"]["commission_per_contract"] == \
        DEFAULT_COST_SWEEP["commission_per_contract"]


def test_end_to_end_on_synthetic_series(cfg):
    rng = random.Random(11)
    prices = [100.0]
    for _ in range(503):
        prices.append(prices[-1] * math.exp(
            0.0003 - 0.5 * 0.011 ** 2 + 0.011 * rng.gauss(0, 1)))
    trades = simulate(prices, cfg)
    assert trades
    res = sweep_costs(trades, DEFAULT_COST_SWEEP["slippage_pcts"],
                      DEFAULT_COST_SWEEP["commission_per_contract"])
    totals = [r["summary"]["total_pnl"] for r in res["rows"]]
    assert totals == sorted(totals, reverse=True)
    # same trades at every level — costs never change the trade count
    assert len({r["summary"]["trades"] for r in res["rows"]}) == 1
