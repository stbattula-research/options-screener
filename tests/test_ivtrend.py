"""Tests for the IV rank trend (v23)."""

import json
import os

import pytest

from options_screener.ivtrend import (build_iv_trend_payload,
                                      render_iv_trend_markdown, sparkline,
                                      summarize_trend, trend_window)
from options_screener.report import build_report_payload, render_markdown


def _seed(tmp_path, ticker, rows):
    """Write a JSONL history file: rows are (date, dte, iv)."""
    path = tmp_path / f"{ticker}.jsonl"
    with open(path, "w") as f:
        for d, dte, iv in rows:
            f.write(json.dumps({"date": d, "dte": dte, "iv": iv}) + "\n")
    return str(tmp_path)


def _obs(days, start_iv=0.20, step=0.01, dte=35):
    return [(f"2026-11-{i + 1:02d}", dte, round(start_iv + i * step, 4))
            for i in range(days)]


def test_window_takes_last_n(tmp_path):
    d = _seed(tmp_path, "SPY", _obs(20))
    win = trend_window(d, "SPY", 30, 45, days=14)
    assert len(win) == 14
    assert win[0][0] == "2026-11-07"
    assert win[-1][0] == "2026-11-20"


def test_window_dte_filter(tmp_path):
    rows = _obs(5) + [("2026-11-06", 60, 0.30)]
    d = _seed(tmp_path, "SPY", rows)
    win = trend_window(d, "SPY", 30, 45, days=14)
    assert len(win) == 5
    assert all(30 <= o[1] <= 45 for o in win)


def test_window_missing_history_is_empty(tmp_path):
    assert trend_window(str(tmp_path), "SPY", 30, 45) == []


def test_sparkline_rising_ends_highest():
    s = sparkline([0.10, 0.15, 0.20, 0.25])
    assert s[0] == "▁" and s[-1] == "█"
    assert len(s) == 4


def test_sparkline_flat_is_mid_block():
    assert sparkline([0.20, 0.20, 0.20]) == "▄▄▄"


def test_sparkline_empty():
    assert sparkline([]) == ""


def test_summarize_rising():
    s = summarize_trend("SPY", _obs(12, start_iv=0.15, step=0.01))
    assert s["direction"] == "rising"
    assert s["change"] == pytest.approx(0.11)
    assert s["change_pct"] == pytest.approx(0.11 / 0.15, rel=1e-3)
    assert s["status"] == "ready"
    assert s["rank"] == 1.0  # last IV is the window max
    assert s["sparkline"].endswith("█")
    assert s["n"] == 12


def test_summarize_falling():
    s = summarize_trend("SPY", _obs(12, start_iv=0.30, step=-0.01))
    assert s["direction"] == "falling"
    assert s["change"] == pytest.approx(-0.11)
    assert s["rank"] == 0.0  # last IV is the window min


def test_summarize_flat_within_deadband():
    # 1% relative move is inside the 2% deadband — noise, not a trend.
    s = summarize_trend("SPY", _obs(12, start_iv=0.20, step=0.0002))
    assert s["direction"] == "flat"
    assert s["status"] == "ready"  # direction is ready even when flat


def test_summarize_warming_up_rank_none_but_direction_set():
    s = summarize_trend("SPY", _obs(5, start_iv=0.15, step=0.01))
    assert s["status"] == "warming up"
    assert s["rank"] is None
    assert s["direction"] == "rising"


def test_summarize_flat_history_rank_none():
    s = summarize_trend("SPY", _obs(12, start_iv=0.20, step=0.0))
    assert s["rank"] is None  # no range to rank against
    assert s["direction"] == "flat"


def test_summarize_single_observation():
    s = summarize_trend("SPY", _obs(1))
    assert s["direction"] == "no data"
    assert s["change"] is None
    assert s["n"] == 1


def test_payload_json_serializable_and_watchlist_order(tmp_path):
    d = _seed(tmp_path, "SPY", _obs(12, start_iv=0.15, step=0.01))
    _seed(tmp_path, "QQQ", _obs(3, start_iv=0.25, step=-0.01))
    payload = build_iv_trend_payload(["QQQ", "SPY"], d, 30, 45)
    assert json.dumps(payload)  # must not raise
    assert [t["ticker"] for t in payload["tickers"]] == ["QQQ", "SPY"]
    assert payload["tickers"][0]["status"] == "warming up"
    assert payload["tickers"][1]["status"] == "ready"


def test_payload_missing_ticker_still_listed(tmp_path):
    payload = build_iv_trend_payload(["SPY"], str(tmp_path), 30, 45)
    t = payload["tickers"][0]
    assert t["n"] == 0 and t["status"] == "warming up"
    assert t["direction"] == "no data"


def test_render_flat_window_shows_no_range(tmp_path):
    d = _seed(tmp_path, "NVDA", _obs(12, start_iv=0.42, step=0.0))
    payload = build_iv_trend_payload(["NVDA"], d, 30, 45)
    text = "\n".join(render_iv_trend_markdown(payload))
    row = [ln for ln in text.splitlines() if ln.startswith("| NVDA |")][0]
    assert "no range (flat)" in row
    assert "warming up" not in row


def test_render_markdown_rows(tmp_path):
    d = _seed(tmp_path, "SPY", _obs(12, start_iv=0.15, step=0.01))
    _seed(tmp_path, "QQQ", _obs(3, start_iv=0.25, step=-0.01))
    payload = build_iv_trend_payload(["SPY", "QQQ"], d, 30, 45)
    text = "\n".join(render_iv_trend_markdown(payload))
    assert "## IV rank trend (last 14 snapshots)" in text
    assert "| SPY |" in text and "rising" in text
    assert "1.00 (12d)" in text
    assert "warming up (3/10)" in text
    assert "never changes the gates" in text


def test_render_markdown_no_snapshots(tmp_path):
    payload = build_iv_trend_payload(["SPY"], str(tmp_path), 30, 45)
    text = "\n".join(render_iv_trend_markdown(payload))
    assert "No IV snapshots recorded yet" in text


def test_report_payload_and_markdown_include_trend(tmp_path):
    d = _seed(tmp_path, "SPY", _obs(12, start_iv=0.15, step=0.01))
    trend = build_iv_trend_payload(["SPY"], d, 30, 45)
    cfg = {"strategy": {"dte_min": 30, "dte_max": 45, "target_delta": -0.30},
           "liquidity": {}, "spread": {}, "earnings": {}, "dividends": {}}
    payload = build_report_payload(
        {"signals": [], "spreads": [], "skipped": [], "errors": [],
         "iv_trend": trend}, cfg)
    assert payload["iv_trend"]["tickers"][0]["ticker"] == "SPY"
    md = render_markdown(payload)
    assert "## IV rank trend" in md
    assert "| SPY |" in md


def test_report_without_trend_renders_no_section():
    cfg = {"strategy": {"dte_min": 30, "dte_max": 45, "target_delta": -0.30},
           "liquidity": {}, "spread": {}, "earnings": {}, "dividends": {}}
    payload = build_report_payload(
        {"signals": [], "spreads": [], "skipped": [], "errors": []}, cfg)
    assert "iv_trend" not in payload
    assert "## IV rank trend" not in render_markdown(payload)


def test_corrupt_history_lines_tolerated(tmp_path):
    path = tmp_path / "SPY.jsonl"
    with open(path, "w") as f:
        f.write("not json\n")
        for d, dte, iv in _obs(12, start_iv=0.15, step=0.01):
            f.write(json.dumps({"date": d, "dte": dte, "iv": iv}) + "\n")
        f.write('{"date": "2026-11-13"}\n')  # missing fields
    s = summarize_trend("SPY", trend_window(str(tmp_path), "SPY", 30, 45))
    assert s["n"] == 12 and s["status"] == "ready"
