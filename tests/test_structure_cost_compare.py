"""Tests for the v30 cost-adjusted CSP vs spread head-to-head.

Hand-built trade dicts for the exact arithmetic, plus one synthetic
price series end-to-end. No network.
"""

import json
import math
import os
import random

import yaml

import pytest

from options_screener.backtest import (apply_costs, apply_structure_costs,
                                       build_structure_cost_payload,
                                       compare_structures, flip_slippage,
                                       render_structure_cost_markdown,
                                       simulate_spread_trade,
                                       structure_breakeven_slippage,
                                       sweep_structure_costs)

CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "config.yaml")


def csp_trade(pnl, premium=2.0, exit_value=1.0, reason="profit",
              strike=100.0):
    return {
        "entry_day": 0, "exit_day": 10, "days_held": 10,
        "entry_price": 110.0, "strike": strike, "dte": 35, "iv": 0.2,
        "delta": -0.30, "premium_per_share": premium,
        "exit_reason": reason, "exit_value_per_share": exit_value,
        "pnl_per_contract": pnl,
        "return_on_risk": round(pnl / (strike * 100), 4),
        "assigned": reason == "expired" and exit_value > 0,
    }


def spread_trade(pnl, short_premium=2.0, long_premium=1.2,
                 exit_short=0.9, exit_long=0.5, reason="profit",
                 width=2.0):
    net_credit = short_premium - long_premium
    exit_value = exit_short - exit_long
    return {
        "entry_day": 0, "exit_day": 10, "days_held": 10,
        "entry_price": 110.0, "strike": 100.0, "long_strike": 98.0,
        "width": width, "dte": 35, "iv": 0.2, "skew": 2.0,
        "delta": -0.30, "premium_per_share": net_credit,
        "net_credit_per_share": net_credit,
        "short_premium_per_share": short_premium,
        "long_premium_per_share": long_premium,
        "credit_fraction": round(net_credit / width, 4),
        "passes_credit_rule": net_credit / width >= 0.33,
        "max_loss_per_contract": round((width - net_credit) * 100, 2),
        "exit_reason": reason, "exit_value_per_share": exit_value,
        "exit_short_value_per_share": exit_short,
        "exit_long_value_per_share": exit_long,
        "pnl_per_contract": pnl,
        "return_on_risk": round(pnl / ((width - net_credit) * 100), 4),
        "assigned": reason == "expired" and exit_value > 0,
    }


@pytest.fixture(scope="module")
def cfg():
    with open(CFG_PATH) as f:
        return yaml.safe_load(f)


def test_csp_costs_match_v29_apply_costs():
    trades = [csp_trade(100.0),
              csp_trade(-300.0, exit_value=5.0, reason="expired")]
    v29 = apply_costs(trades, 0.10, 0.65)
    v30 = apply_structure_costs(trades, "csp", 0.10, 0.65)
    assert [t["cost_per_contract"] for t in v30] == \
        [t["cost_per_contract"] for t in v29]
    assert [t["pnl_per_contract"] for t in v30] == \
        [t["pnl_per_contract"] for t in v29]


def test_spread_charged_on_gross_legs_not_net_credit():
    # entry legs 2.00 + 1.20, exit legs 0.90 + 0.50: 10% of 4.60 x100
    # = $46.00 slippage + 4 x $0.65 commissions. Costing on the net
    # credit (0.80) and net exit (0.40) would give only $13.30.
    adj = apply_structure_costs([spread_trade(40.0)], "spread",
                                0.10, 0.65)[0]
    assert adj["cost_per_contract"] == pytest.approx(48.60)
    assert adj["pnl_per_contract"] == pytest.approx(-8.60)
    # return on risk divides by max loss (width - credit) x100 = $120
    assert adj["return_on_risk"] == pytest.approx(-8.60 / 120, abs=1e-4)


def test_spread_expiry_pays_no_exit_crossing():
    adj = apply_structure_costs(
        [spread_trade(-100.0, exit_short=1.8, exit_long=0.0,
                      reason="expired")], "spread", 0.10, 0.65)[0]
    # entry legs only: 10% of (2.00 + 1.20) x100 + 2 x $0.65
    assert adj["cost_per_contract"] == pytest.approx(33.30)


def test_spread_without_leg_fields_raises_not_understates():
    trade = spread_trade(40.0)
    del trade["long_premium_per_share"]
    with pytest.raises(ValueError, match="gross leg fields"):
        apply_structure_costs([trade], "spread", 0.05, 0.65)


def test_unknown_structure_raises():
    with pytest.raises(ValueError, match="unknown structure"):
        apply_structure_costs([csp_trade(100.0)], "iron-condor",
                              0.05, 0.65)


def test_input_trades_not_mutated():
    trades = [spread_trade(40.0)]
    apply_structure_costs(trades, "spread", 0.20, 0.65)
    assert trades[0]["pnl_per_contract"] == 40.0
    assert "cost_per_contract" not in trades[0]


def test_structure_breakeven_is_exact():
    trades = [spread_trade(40.0), spread_trade(40.0)]
    be = structure_breakeven_slippage(trades, "spread", 0.65)
    # gross 80, commissions 8 x 0.65 = 5.20, base 2 x 460 = 920
    assert be == pytest.approx(74.80 / 920, abs=1e-4)
    net = sum(t["pnl_per_contract"] for t in
              apply_structure_costs(trades, "spread", be, 0.65))
    assert net == pytest.approx(0.0, abs=0.05)


def test_breakeven_none_cases():
    assert structure_breakeven_slippage([], "csp", 0.65) is None
    # gross P&L does not clear commissions alone
    assert structure_breakeven_slippage(
        [spread_trade(1.0)], "spread", 0.65) is None


def test_flip_slippage_solves_the_crossing():
    # CSP: gross 100, base 300, commissions 1.30 -> net 98.70 - 300s
    # spread: gross 120, base 460, commissions 2.60 -> net 117.40 - 460s
    # crossing: 18.70 / 160 = 0.116875
    flip = flip_slippage([csp_trade(100.0)], [spread_trade(120.0)], 0.65)
    assert flip == pytest.approx(0.1169, abs=1e-4)
    c_net = apply_structure_costs([csp_trade(100.0)], "csp",
                                  flip, 0.65)[0]["pnl_per_contract"]
    s_net = apply_structure_costs([spread_trade(120.0)], "spread",
                                  flip, 0.65)[0]["pnl_per_contract"]
    assert c_net == pytest.approx(s_net, abs=0.05)


def test_no_flip_when_gross_leader_has_smaller_slope():
    # CSP leads gross AND pays less per slippage point: lead only grows
    assert flip_slippage([csp_trade(200.0)], [spread_trade(120.0)],
                         0.65) is None
    # parallel lines: identical bases
    csp = [csp_trade(100.0, premium=2.3, exit_value=2.3)]
    spr = [spread_trade(120.0)]  # base 460; CSP base 100*(2.3+2.3)=460
    assert flip_slippage(csp, spr, 0.65) is None
    assert flip_slippage([], [spread_trade(120.0)], 0.65) is None


def _comparison(csp_trades, spread_trades):
    from options_screener.backtest import summarize, summarize_spreads
    return {
        "attempts": 10, "skew": 2.0, "width_pct": 0.02,
        "csp": {"trades": csp_trades, "summary": summarize(csp_trades),
                "avg_max_loss_per_contract": 9800.0, "skipped": 3},
        "spread": {"trades": spread_trades,
                   "summary": summarize_spreads(spread_trades),
                   "avg_max_loss_per_contract": 120.0, "skipped": 3},
    }


def test_sweep_levels_winner_and_yardstick():
    res = sweep_structure_costs(
        _comparison([csp_trade(100.0)], [spread_trade(120.0)]),
        [0.0, 0.05, 0.20], 0.65, yardstick_slippage=0.05)
    assert res["gross_winner"] == "spread"
    assert [lvl["winner"] for lvl in res["levels"]] == \
        ["spread", "spread", "csp"]
    # yardstick solved from the lines, equal to the 5% grid row here
    assert res["yardstick"]["winner"] == "spread"
    assert res["yardstick"]["csp_net_total_pnl"] == pytest.approx(
        res["levels"][1]["csp_net_total_pnl"], abs=0.01)
    assert res["flip_slippage"] == pytest.approx(0.1169, abs=1e-4)
    # spread cost grows faster: two legs, two commissions
    assert res["spread"]["rows"][2]["total_cost"] > \
        res["csp"]["rows"][2]["total_cost"]


def test_simulated_spread_trade_carries_leg_values(cfg):
    prices = [100.0] * 80
    trade = simulate_spread_trade(prices, 20, 35, 0.2, cfg, 2.0, 0.02)
    assert trade["short_premium_per_share"] > \
        trade["long_premium_per_share"] > 0
    assert trade["short_premium_per_share"] - \
        trade["long_premium_per_share"] == pytest.approx(
            trade["net_credit_per_share"], abs=0.002)
    assert trade["exit_short_value_per_share"] - \
        trade["exit_long_value_per_share"] == pytest.approx(
            trade["exit_value_per_share"], abs=0.002)


def test_payload_and_markdown(cfg):
    res = sweep_structure_costs(
        _comparison([csp_trade(100.0)], [spread_trade(120.0)]),
        cfg["cost_sweep"]["slippage_pcts"],
        cfg["cost_sweep"]["commission_per_contract"],
        yardstick_slippage=0.05)
    payload = build_structure_cost_payload(
        {"SPY": res}, cfg, 2.0, 0.02,
        cfg["cost_sweep"]["slippage_pcts"],
        cfg["cost_sweep"]["commission_per_contract"])
    json.dumps(payload)  # must be JSON-serializable
    assert payload["half_spread_pct"] == pytest.approx(0.05)
    assert payload["summary"]["gross_winner_counts"]["spread"] == 1
    assert payload["summary"]["yardstick_winner_counts"]["spread"] == 1
    assert payload["summary"]["flips_at_or_below_yardstick"] == 0
    md = render_structure_cost_markdown(payload)
    assert "flip" in md.lower()
    assert "not financial advice" in md
    assert "SPY" in md


def test_synthetic_end_to_end(cfg):
    rng = random.Random(7)
    prices = [100.0]
    for _ in range(600):
        prices.append(prices[-1] * math.exp(rng.gauss(0.0003, 0.011)))
    comparison = compare_structures(prices, cfg, 2.0, 0.02)
    res = sweep_structure_costs(
        comparison, cfg["cost_sweep"]["slippage_pcts"],
        cfg["cost_sweep"]["commission_per_contract"],
        yardstick_slippage=0.05)
    assert res["csp"]["trades"] > 0 and res["spread"]["trades"] > 0
    # net P&L falls monotonically as slippage rises, both structures
    for key in ("csp", "spread"):
        totals = [r["summary"]["total_pnl"] for r in res[key]["rows"]]
        assert totals == sorted(totals, reverse=True)
    payload = build_structure_cost_payload(
        {"SYN": res}, cfg, 2.0, 0.02,
        cfg["cost_sweep"]["slippage_pcts"],
        cfg["cost_sweep"]["commission_per_contract"])
    json.dumps(payload)
    assert "SYN" in render_structure_cost_markdown(payload)
