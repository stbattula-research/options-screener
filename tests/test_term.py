"""Unit tests for the v24 IV term structure module — no network access."""

import json

import pandas as pd
import pytest

from options_screener.term import (build_term_payload, build_term_row,
                                   iv_at_target_delta, render_term_markdown,
                                   slope_reading, term_slope)
from options_screener.vol import bs_put_delta

CFG = {
    "strategy": {"dte_min": 30, "dte_max": 45, "target_delta": -0.30,
                 "delta_tolerance": 0.07, "min_premium_pct": 0.01},
    "liquidity": {"min_open_interest": 500, "min_volume": 100,
                  "max_spread_pct": 0.10},
    "risk_free_rate": 0.04,
}

ROW = {"bid": 1.00, "ask": 1.10, "openInterest": 1000, "volume": 250}


def _chain(strikes, iv=0.20):
    return pd.DataFrame([{**ROW, "strike": s, "impliedVolatility": iv}
                         for s in strikes])


def test_term_slope_math():
    assert term_slope(0.20, 0.22) == pytest.approx(0.10)
    assert term_slope(0.20, 0.18) == pytest.approx(-0.10)
    assert term_slope(0.20, 0.20) == pytest.approx(0.0)
    assert term_slope(None, 0.22) is None
    assert term_slope(0.20, None) is None
    assert term_slope(0.0, 0.22) is None
    assert term_slope(-0.20, 0.22) is None


def test_slope_reading_labels():
    assert slope_reading(None) == "no reading"
    assert slope_reading(-0.10) == "front rich"
    assert slope_reading(-0.021) == "front rich"
    assert slope_reading(-0.02) == "flat"
    assert slope_reading(0.0) == "flat"
    assert slope_reading(0.02) == "flat"
    assert slope_reading(0.021) == "normal upward slope"
    assert slope_reading(0.10) == "normal upward slope"
    assert slope_reading(0.101) == "steep upward slope"
    assert slope_reading(0.30) == "steep upward slope"


def test_iv_at_target_delta_picks_closest():
    # Underlying 100, 75 DTE, IV 0.20: deltas run from deep OTM toward ATM
    # as the strike rises; the function must pick the closest to -0.30.
    chain = _chain([80, 85, 88, 90, 92, 95, 100])
    got = iv_at_target_delta(chain, 100.0, 75, cfg=CFG)
    assert got is not None
    deltas = {s: bs_put_delta(100.0, s, 75 / 365.0, 0.04, 0.20)
              for s in [80, 85, 88, 90, 92, 95, 100]}
    expected = min(deltas, key=lambda s: abs(deltas[s] + 0.30))
    assert got["strike"] == expected
    assert got["iv"] == pytest.approx(0.20)
    assert got["delta"] == pytest.approx(deltas[expected], abs=0.001)
    assert got["dte"] == 75


def test_iv_at_target_delta_rejects_illiquid_rows():
    # The closest-delta strike is illiquid; the next closest must win.
    # At S=100, 75 DTE, IV 0.20: 97 -> -0.318 (closest), 96 -> -0.279,
    # 95 -> -0.241.
    chain = _chain([95, 96, 97])
    rows = chain.to_dict("records")
    for r in rows:
        if r["strike"] == 97:
            r["openInterest"] = 10  # below the 500 minimum
    got = iv_at_target_delta(pd.DataFrame(rows), 100.0, 75, cfg=CFG)
    assert got is not None
    assert got["strike"] == 96


def test_iv_at_target_delta_none_when_nothing_in_tolerance():
    # All strikes far from -0.30 delta (deep ITM / far OTM at low IV).
    chain = _chain([60, 65, 70], iv=0.10)
    assert iv_at_target_delta(chain, 100.0, 75, cfg=CFG) is None


def test_iv_at_target_delta_skips_bad_rows():
    chain = pd.DataFrame([
        {**ROW, "strike": "n/a", "impliedVolatility": 0.20},
        {**ROW, "strike": 96, "impliedVolatility": None},
        {**ROW, "strike": 96, "impliedVolatility": -0.20},
        {**ROW, "strike": 96, "impliedVolatility": 0.20},
    ])
    got = iv_at_target_delta(chain, 100.0, 75, cfg=CFG)
    assert got is not None and got["strike"] == 96


def test_iv_at_target_delta_no_liquidity_cfg():
    # Without cfg the liquidity gate is off: a thin row still reads.
    chain = pd.DataFrame([{**ROW, "strike": 96, "impliedVolatility": 0.20,
                           "openInterest": 1, "volume": 0}])
    got = iv_at_target_delta(chain, 100.0, 75)
    assert got is not None and got["strike"] == 96


def test_build_term_row_ready():
    row = build_term_row("SPY", 0.18, 35, "2027-01-15", 75,
                         {"strike": 700.0, "delta": -0.29, "iv": 0.20,
                          "dte": 75})
    assert row["ticker"] == "SPY"
    assert row["short_iv"] == pytest.approx(0.18)
    assert row["long_iv"] == pytest.approx(0.20)
    assert row["slope"] == pytest.approx(round((0.20 - 0.18) / 0.18, 4))
    assert row["reading"] == "steep upward slope"
    assert row["status"] == "ready"
    assert row["long_strike"] == 700.0
    assert row["long_delta"] == pytest.approx(-0.29)
    json.dumps(row)  # must be JSON-serializable


def test_build_term_row_unavailable():
    row = build_term_row("SPY", 0.18, 35, None, None, None,
                         reason="no expiration inside 60-90 DTE")
    assert row["status"] == "unavailable"
    assert row["long_iv"] is None and row["slope"] is None
    assert row["reading"] == "no reading"
    assert row["reason"] == "no expiration inside 60-90 DTE"
    json.dumps(row)


def test_build_term_payload_and_markdown():
    rows = [
        build_term_row("SPY", 0.18, 35, "2027-01-15", 75,
                       {"strike": 700.0, "delta": -0.29, "iv": 0.20,
                        "dte": 75}),
        build_term_row("AAPL", 0.25, 35, None, None, None,
                       reason="no expiration inside 60-90 DTE"),
    ]
    payload = build_term_payload(rows, [60, 90])
    assert payload["long_dte_band"] == [60, 90]
    assert len(payload["rows"]) == 2
    json.dumps(payload)
    lines = render_term_markdown(payload)
    text = "\n".join(lines)
    assert "SPY" in text and "AAPL" in text
    assert "steep upward slope" in text
    assert "+11.1%" in text  # (0.20-0.18)/0.18
    assert "no expiration inside 60-90 DTE" in text
    assert "never changes the gates" in text
    assert "±2%" in text


def test_render_term_markdown_no_rows():
    payload = build_term_payload([], [60, 90])
    text = "\n".join(render_term_markdown(payload))
    assert "No signals today" in text
