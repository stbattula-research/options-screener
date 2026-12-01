#!/usr/bin/env python3
"""Daily options premium-selling signal screener (research only).

Scans a watchlist of liquid underlyings, pulls put chains via yfinance,
and emits concrete cash-secured-put candidates: ~30 delta, 30-45 DTE,
passing liquidity filters. Output: Markdown + JSON daily report.

Signals only. This tool never places orders and holds no broker credentials.

Usage:
    python screener.py [--config config.yaml] [--out-dir reports/]
"""

import argparse
import sys
import traceback
from datetime import date

import yaml

from options_screener.alerts import (dividend_exposure_alert_items,
                                     exposure_alert_items, run_alerts,
                                     run_dividend_exposure_alerts,
                                     run_exposure_alerts, signal_key,
                                     spread_key)
from options_screener.data import (DataError, get_closes, get_expirations,
                                   get_next_dividend, get_next_earnings,
                                   get_put_chain, pick_expiry)
from options_screener import exits as exits_mod
from options_screener.dividends import apply_dividend_gate
from options_screener.earnings import apply_earnings_gate
from options_screener.ivhistory import (iv_rank, load_observations,
                                        record_observation)
from options_screener.ivtrend import build_iv_trend_payload
from options_screener.report import build_report_payload, write_reports
from options_screener.signals import exit_plan, find_candidates
from options_screener.spreads import find_spreads, spread_exit_plan
from options_screener.term import (build_term_payload, build_term_row,
                                   iv_at_target_delta)
from options_screener.vol import hv_range


def attach_iv_rank(ticker: str, best: dict, dte: int, cfg: dict) -> dict:
    """Snapshot today's IV and attach the true IV rank to a signal.

    Records the day's ~30-delta short-put IV into the ticker's observed-IV
    history, then computes the true IV rank (None until enough snapshots
    exist — the report falls back to the labeled IV-vs-HV proxy in that
    case). Returns the signal dict with `iv_rank_true`/`iv_rank_obs` set.
    """
    ivc = cfg.get("iv_rank", {})
    if not ivc.get("enabled", True):
        return best
    strat = cfg["strategy"]
    history_dir = ivc.get("history_dir", "iv_history")
    try:
        record_observation(history_dir, ticker, dte, best["iv"])
        obs = load_observations(history_dir, ticker,
                                strat["dte_min"], strat["dte_max"])
        rank, n = iv_rank(best["iv"], obs,
                          ivc.get("min_observations", 10))
    except OSError:
        return best
    best["iv_rank_true"] = round(rank, 3) if rank is not None else None
    best["iv_rank_obs"] = n
    return best


def screen_ticker(ticker: str, cfg: dict) -> dict:
    """Screen one ticker. Returns {'signal'|'skipped', ...}; raises DataError."""
    closes = get_closes(ticker)
    underlying = closes[-1]

    expirations = get_expirations(ticker)
    strat = cfg["strategy"]
    expiry, dte = pick_expiry(expirations, strat["dte_min"], strat["dte_max"])

    puts = get_put_chain(ticker, expiry)
    hv = hv_range(closes)
    marks = exits_mod.chain_index(puts)

    signals, rejected = find_candidates(puts, underlying, expiry, dte, hv, cfg)
    if not signals:
        why = "; ".join(f"${s:.0f}: {r}" for s, r in rejected) or "no strikes met all gates"
        return {"status": "skipped", "ticker": ticker,
                "reason": f"{expiry} ({dte} DTE): {why}",
                "marks": marks, "underlying": round(underlying, 2)}

    best = signals[0]
    best.update({"ticker": ticker, "underlying": round(underlying, 2),
                 "exit_plan": exit_plan(best, cfg)})
    attach_iv_rank(ticker, best, dte, cfg)

    # Earnings gate: a known earnings date inside the option window
    # excludes the signal (config-gated); an unknown date is flagged, not
    # treated as safe. The spread inherits the same gate — it shares the
    # short leg's expiry, so it never prints for an excluded signal.
    gate = apply_earnings_gate(best, get_next_earnings(ticker),
                               date.today(), cfg)
    if gate["excluded"]:
        return {"status": "skipped", "ticker": ticker,
                "reason": f"{expiry} ({dte} DTE): {gate['reason']}",
                "marks": marks, "underlying": round(underlying, 2)}

    # Dividend gate: a known ex-date inside the window is flagged in the
    # report by default (dividends.exclude is False unless the user opts
    # in — the effect on a ~30-delta OTM put is a nudge, not an earnings
    # gap). With exclude on, the signal is skipped like an earnings skip.
    # The spread inherits the same flag — it shares the short leg's expiry.
    dgate = apply_dividend_gate(best, get_next_dividend(ticker),
                                date.today(), cfg)
    if dgate["excluded"]:
        return {"status": "skipped", "ticker": ticker,
                "reason": f"{expiry} ({dte} DTE): {dgate['reason']}",
                "marks": marks, "underlying": round(underlying, 2)}

    spread = None
    if cfg.get("spread", {}).get("enabled", False):
        spreads, _ = find_spreads(puts, signals, underlying, expiry, dte, cfg)
        if spreads:
            spread = spreads[0]
            spread.update({"ticker": ticker,
                           "underlying": round(underlying, 2),
                           "exit_plan": spread_exit_plan(spread, cfg),
                           "earnings": best.get("earnings"),
                           "dividends": best.get("dividends")})
    return {"status": "signal", "signal": best, "spread": spread,
            "marks": marks, "underlying": round(underlying, 2),
            "expirations": expirations}


def term_structure_for(ticker: str, signal: dict, expirations: list,
                       cfg: dict) -> dict:
    """One ticker's term-structure row: the signal's short-dated IV vs the
    ~30-delta put IV at a longer expiry (config term_structure: band).

    Never raises: a missing long expiry or chain renders the row
    "unavailable" with its reason, and a long chain with no liquid
    ~30-delta put renders the same — a missing reading is never a
    guessed one, and one ticker's failure never kills the run.
    """
    tcfg = cfg.get("term_structure", {}) or {}
    lo, hi = tcfg.get("long_dte_min", 60), tcfg.get("long_dte_max", 90)
    try:
        long_expiry, long_dte = pick_expiry(expirations, lo, hi)
        puts = get_put_chain(ticker, long_expiry)
    except DataError as exc:
        return build_term_row(ticker, signal["iv"], signal["dte"],
                              None, None, None, reason=str(exc))
    strat = cfg["strategy"]
    long_iv = iv_at_target_delta(
        puts, signal["underlying"], long_dte,
        target_delta=strat["target_delta"],
        delta_tolerance=strat["delta_tolerance"],
        risk_free_rate=cfg["risk_free_rate"], cfg=cfg)
    if long_iv is None:
        return build_term_row(ticker, signal["iv"], signal["dte"],
                              long_expiry, long_dte, None,
                              reason="no liquid ~30-delta put at the "
                                     "long expiry")
    return build_term_row(ticker, signal["iv"], signal["dte"],
                          long_expiry, long_dte, long_iv)


def run_paper_tracking(payload: dict, cfg: dict, market: dict,
                       alerts_result: dict | None,
                       dry_run: bool = False) -> dict:
    """Open paper positions from newly fired alerts; mark and exit-check all
    open positions against today's chains. Returns a report-ready dict."""
    pcfg = cfg.get("paper", {}) or {}
    as_of = payload["as_of"]
    state_dir = pcfg.get("state_dir", "positions")
    store = exits_mod.load_store(state_dir)

    # Open: only from NEWLY fired alerts (dedupe in alerts.py already
    # prevents re-fire), and never re-open a closed position's key.
    fired = (alerts_result or {}).get("fired", [])
    opened = []
    if pcfg.get("open_from_alerts", True) and fired:
        by_key = {signal_key(s): s for s in payload["signals"]}
        by_key.update({spread_key(sp): sp for sp in payload["spreads"]})
        contracts = pcfg.get("contracts", 1)
        candidates = []
        for it in fired:
            cand = by_key.get(it["key"])
            if cand is None:
                continue
            candidates.append({**cand, "contracts": contracts})
        opened = exits_mod.open_positions(candidates, store,
                                          pcfg.get("max_open", 10))

    # Mark + exit-check every open position against today's chains.
    # Earnings exposure is re-checked at each mark: a position can become
    # exposed after it opens (date announced later, or unknown at entry).
    # get_next_earnings never raises — unknown stays unknown, never "safe".
    earnings_map = None
    if pcfg.get("earnings_check", True) and store["open"]:
        earnings_map = {}
        for ticker in {p["ticker"] for p in store["open"]}:
            earnings_map[ticker] = get_next_earnings(ticker)
    # v21: same re-check for the next ex-dividend date. A position can
    # become dividend-exposed after it opens (ex-date announced later,
    # or unknown at entry); get_next_dividend never raises either.
    dividends_map = None
    if pcfg.get("dividend_check", True) and store["open"]:
        dividends_map = {}
        for ticker in {p["ticker"] for p in store["open"]}:
            dividends_map[ticker] = get_next_dividend(ticker)
    snapshots = {}
    for pos in store["open"]:
        mkt = market.get(pos["ticker"])
        if mkt is None:
            continue
        snap = exits_mod.build_snapshot(pos, mkt, as_of)
        if snap is not None:
            snapshots[pos["key"]] = snap
    result = exits_mod.update_positions(store, snapshots, cfg["exits"],
                                        as_of=as_of,
                                        earnings_map=earnings_map,
                                        dividends_map=dividends_map)
    exits_mod.save_store(state_dir, store)

    # v14: a position that became earnings-exposed at this mark gets an
    # alert on the same email/webhook channels as signal alerts — once per
    # position+date, informational only (it never exits a position).
    # Exposure alerts only send on runs invoked with --alerts (or
    # --alerts-dry-run): a --paper-track-only run records the exposure in
    # the report but sends nothing, so a quiet daily mark never surprises
    # anyone with mail. alerts_result is None exactly when no alert run
    # was requested (or alerts.enabled is off).
    newly_exposed = result["newly_exposed"]
    exposure_alerts = None
    if newly_exposed and pcfg.get("exposure_alerts", True):
        if (alerts_result is None
                or not cfg.get("alerts", {}).get("enabled", False)):
            exposure_alerts = {
                "status": "skipped",
                "reason": ("exposure alerts need a run with --alerts "
                           "(alerts.enabled must be on)")}
            print("[paper-alert] newly exposed position(s) recorded in "
                  "the report but not sent — run with --alerts to send "
                  "exposure alerts")
        else:
            exposure_alerts = run_exposure_alerts(
                exposure_alert_items(newly_exposed), cfg,
                as_of=as_of, dry_run=dry_run)
            for it in (exposure_alerts["fired"]
                       or exposure_alerts["would_fire"]):
                print(f"[paper-alert] {it['ticker']} [{it['kind']}] "
                      f"{it['reason']}")
            for ch, err in exposure_alerts["channel_errors"].items():
                print(f"[paper-alert-error] {ch}: {err}", file=sys.stderr)

    # v22: the dividend twin of v14 — a position that became
    # dividend-exposed at this mark gets an alert on the same channels,
    # once per position+ex-date, informational only (it never exits a
    # position). Same send rules as v14: only on runs invoked with
    # --alerts (or --alerts-dry-run); a --paper-track-only run records
    # the exposure in the report but sends nothing.
    newly_dividend_exposed = result["newly_dividend_exposed"]
    dividend_exposure_alerts = None
    if newly_dividend_exposed and pcfg.get("dividend_exposure_alerts", True):
        if (alerts_result is None
                or not cfg.get("alerts", {}).get("enabled", False)):
            dividend_exposure_alerts = {
                "status": "skipped",
                "reason": ("dividend exposure alerts need a run with "
                           "--alerts (alerts.enabled must be on)")}
            print("[paper-alert] newly dividend-exposed position(s) "
                  "recorded in the report but not sent — run with "
                  "--alerts to send dividend exposure alerts")
        else:
            dividend_exposure_alerts = run_dividend_exposure_alerts(
                dividend_exposure_alert_items(newly_dividend_exposed),
                cfg, as_of=as_of, dry_run=dry_run)
            for it in (dividend_exposure_alerts["fired"]
                       or dividend_exposure_alerts["would_fire"]):
                print(f"[paper-alert] {it['ticker']} [{it['kind']}] "
                      f"{it['reason']}")
            for ch, err in dividend_exposure_alerts["channel_errors"].items():
                print(f"[paper-alert-error] {ch}: {err}", file=sys.stderr)

    for p in opened:
        print(f"[paper] opened {p['ticker']} {p['key'].split('|')[-1]} "
              f"({p['kind']}) @ ${p['entry_credit']:.2f}/share credit")
    for c in result["closed_today"]:
        print(f"[paper] closed {c['ticker']} ({c['exit_reason']}): "
              f"${c['realized']:+.2f} per contract")
    return {"opened": opened, "open": store["open"],
            "closed_today": result["closed_today"],
            "newly_exposed": newly_exposed,
            "exposure_alerts": exposure_alerts,
            "newly_dividend_exposed": newly_dividend_exposed,
            "dividend_exposure_alerts": dividend_exposure_alerts,
            "state_dir": state_dir}


def main() -> int:
    ap = argparse.ArgumentParser(description="Daily options signal screener")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out-dir", default="reports")
    ap.add_argument("--alerts", action="store_true",
                    help="run v3 alerting after the report (email/webhook, "
                         "config alerts: section; off by default)")
    ap.add_argument("--alerts-dry-run", action="store_true",
                    help="evaluate alert rules and print what would fire, "
                         "without sending or marking state")
    ap.add_argument("--paper-track", action="store_true",
                    help="paper position tracking: open paper positions from "
                         "newly fired alerts and mark/exit-check all open "
                         "positions (config paper: section; off by default; "
                         "research only, never places orders)")
    ap.add_argument("--iv-trend", action="store_true",
                    help="append the IV rank trend section to the report: "
                         "the last N snapshots per ticker (config "
                         "iv_rank.trend_days), direction, sparkline, and "
                         "today's rank inside that window (descriptive "
                         "only; never changes the gates)")
    ap.add_argument("--term-structure", action="store_true",
                    help="append the IV term structure section: each "
                         "signal's ~30-delta IV at 30-45 DTE vs the same "
                         "delta at a longer expiry (config "
                         "term_structure: band), with the slope and a "
                         "plain-words reading (descriptive only; never "
                         "changes the gates)")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    signals, spreads, skipped, errors = [], [], [], []
    market = {}
    for ticker in cfg["watchlist"]:
        try:
            res = screen_ticker(ticker, cfg)
        except DataError as exc:
            errors.append(str(exc))
            print(f"[error] {exc}", file=sys.stderr)
            continue
        except Exception:  # never let one ticker kill the run
            errors.append(f"{ticker}: unexpected error\n{traceback.format_exc(limit=3)}")
            continue
        if res["status"] == "signal":
            signals.append(res["signal"])
            print(f"[signal] {ticker}: ${res['signal']['strike']:.0f} put "
                  f"{res['signal']['expiry']} Δ={res['signal']['delta']:.2f}")
            if res.get("spread"):
                spreads.append(res["spread"])
                print(f"[spread] {ticker}: ${res['spread']['short_strike']:.0f}/"
                      f"${res['spread']['long_strike']:.0f} "
                      f"credit ${res['spread']['net_credit']:.2f} "
                      f"ROI {res['spread']['roi']:.0%}")
        else:
            skipped.append({"ticker": res["ticker"], "reason": res["reason"]})
            print(f"[skip] {ticker}: {res['reason'][:90]}")
        market[ticker] = {"marks": res["marks"],
                          "underlying": res["underlying"],
                          "expirations": res.get("expirations")}

    signals.sort(key=lambda s: s["annualized_yield"] or 0, reverse=True)
    spreads.sort(key=lambda s: s["roi"], reverse=True)

    alerts_result = None
    if args.alerts or args.alerts_dry_run:
        if not cfg.get("alerts", {}).get("enabled", False):
            print("[alerts] alerts.enabled is false in config — nothing sent "
                  "(see config.yaml; credentials come from env vars only)")
        else:
            alerts_result = run_alerts(
                build_report_payload(
                    {"signals": signals, "spreads": spreads,
                     "skipped": skipped, "errors": errors}, cfg),
                cfg, dry_run=args.alerts_dry_run)
            res = alerts_result
            for it in (res["fired"] or res["would_fire"]):
                print(f"[alert] {it['ticker']} [{it['kind']}] {it['reason']}")
            for ch, err in res["channel_errors"].items():
                print(f"[alert-error] {ch}: {err}", file=sys.stderr)
            if not res["fired"] and not res["would_fire"] and not res["channel_errors"]:
                print("[alerts] no new qualifying signals")

    paper = None
    if args.paper_track:
        if not cfg.get("paper", {}).get("enabled", False):
            print("[paper] paper.enabled is false in config — tracking "
                  "skipped (see config.yaml)")
        else:
            paper = run_paper_tracking(
                build_report_payload(
                    {"signals": signals, "spreads": spreads,
                     "skipped": skipped, "errors": errors}, cfg),
                cfg, market, alerts_result,
                dry_run=args.alerts_dry_run)

    # v23: IV rank trend — built after screening so today's snapshot
    # (recorded by attach_iv_rank during the run) is included. Runs on
    # the recorded history only; needs no network and never changes the
    # gates. Skipped when iv_rank is disabled in config.
    iv_trend = None
    if args.iv_trend:
        ivc = cfg.get("iv_rank", {})
        if not ivc.get("enabled", True):
            print("[iv-trend] iv_rank.enabled is false in config — "
                  "trend skipped")
        else:
            iv_trend = build_iv_trend_payload(
                cfg["watchlist"], ivc.get("history_dir", "iv_history"),
                cfg["strategy"]["dte_min"], cfg["strategy"]["dte_max"],
                days=ivc.get("trend_days", 14),
                min_observations=ivc.get("min_observations", 10))
            ready = sum(1 for t in iv_trend["tickers"]
                        if t["status"] == "ready")
            print(f"[iv-trend] {ready}/{len(iv_trend['tickers'])} tickers "
                  f"have a rankable trend window")

    # v24: IV term structure — built after screening, one extra chain
    # fetch per signal ticker (the long expiry). Only tickers with a
    # signal get a row: the slope needs a short-dated IV to compare
    # against, and a skipped ticker has none. A ticker whose long
    # expiry or chain is missing renders "unavailable" with its reason.
    term_structure = None
    if args.term_structure:
        tcfg = cfg.get("term_structure", {}) or {}
        band = [tcfg.get("long_dte_min", 60), tcfg.get("long_dte_max", 90)]
        rows = []
        for s in signals:
            exps = market[s["ticker"]].get("expirations")
            if not exps:
                rows.append(build_term_row(
                    s["ticker"], s["iv"], s["dte"], None, None, None,
                    reason="no expirations listed"))
                continue
            rows.append(term_structure_for(s["ticker"], s, exps, cfg))
        term_structure = build_term_payload(rows, band)
        ready = sum(1 for r in rows if r["status"] == "ready")
        print(f"[term] {ready}/{len(rows)} tickers have a long-expiry "
              f"IV reading")

    payload = build_report_payload(
        {"signals": signals, "spreads": spreads,
         "skipped": skipped, "errors": errors, "paper": paper,
         "iv_trend": iv_trend, "term_structure": term_structure}, cfg)
    md_path, json_path = write_reports(payload, args.out_dir)
    print(f"\nwrote {md_path}\nwrote {json_path}")
    print(f"{len(signals)} signal(s), {len(spreads)} spread(s), "
          f"{len(skipped)} skipped, {len(errors)} error(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
