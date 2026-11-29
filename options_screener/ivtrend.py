"""IV rank trend: is premium getting richer or cheaper?

The v14 true IV rank is a point-in-time number — where today's IV sits
inside the ticker's observed range. A premium seller also wants the
direction: an IV rank of 0.80 that fell from 0.95 last week is a different
situation from one that climbed from 0.50. This module reads the same
daily snapshots the screener already records (`iv_history/<TICKER>.jsonl`)
and summarizes the recent window per ticker: direction, change, a text
sparkline, and today's rank inside that window.

Honest limits, stated in the report too:
- Snapshots exist only on days the screener ran AND found a ~30-delta
  candidate for that ticker, so the window is the last N snapshots, not
  N calendar days — gaps in dates are normal, not missing data.
- The rank needs `min_observations` snapshots before it prints; until
  then the row says "warming up" and still shows the direction, which
  needs only two snapshots.
- The trend is descriptive. It never changes the live gates, never
  fires an alert, and a rising trend is not a signal to sell premium —
  IV can keep rising after you sell, and a falling IV can still be
  high in absolute terms.
"""

from options_screener.ivhistory import iv_rank, load_observations

_SPARK = "▁▂▃▄▅▆▇█"

# A move smaller than this fraction of the starting IV is noise, not a
# trend. IV prints are noisy day to day; a 2% relative move on a 0.20 IV
# is 0.004 — inside the bid/ask and chain-sampling noise.
_FLAT_DEADBAND = 0.02


def trend_window(history_dir: str, ticker: str, dte_min: int, dte_max: int,
                 days: int = 14) -> list:
    """Return the last `days` DTE-filtered observations for a ticker.

    Observations are (date, dte, iv) sorted by date. A missing history
    file (or a ticker with no snapshots yet) returns [] — never an error.
    """
    obs = load_observations(history_dir, ticker, dte_min, dte_max)
    return obs[-days:] if days > 0 else []


def sparkline(ivs: list) -> str:
    """Text sparkline over one character per observation.

    Maps each IV onto the 8 block levels by its position in the window's
    own range. A flat window (no range) prints the mid block for every
    observation — a flat line, not a fake slope.
    """
    if not ivs:
        return ""
    lo, hi = min(ivs), max(ivs)
    if hi <= lo:
        return "▄" * len(ivs)
    return "".join(
        _SPARK[min(7, int((iv - lo) / (hi - lo) * 8))] for iv in ivs)


def summarize_trend(ticker: str, obs: list,
                    min_observations: int = 10) -> dict:
    """Summarize one ticker's recent IV window.

    Returns a JSON-serializable dict. `rank` is today's IV ranked inside
    this window (None until `min_observations` snapshots exist, or the
    window is flat); `status` is "ready" or "warming up".
    """
    ivs = [o[2] for o in obs]
    summary = {
        "ticker": ticker,
        "n": len(obs),
        "first_date": obs[0][0] if obs else None,
        "last_date": obs[-1][0] if obs else None,
        "first_iv": round(obs[0][2], 4) if obs else None,
        "last_iv": round(obs[-1][2], 4) if obs else None,
        "min_iv": round(min(ivs), 4) if ivs else None,
        "max_iv": round(max(ivs), 4) if ivs else None,
        "change": None,
        "change_pct": None,
        "direction": "no data",
        "sparkline": sparkline(ivs),
        "rank": None,
        "status": "warming up",
    }
    if len(obs) < 2:
        return summary
    first, last = obs[0][2], obs[-1][2]
    summary["change"] = round(last - first, 4)
    summary["change_pct"] = round((last - first) / first, 4) if first else None
    rel = abs(last - first) / first if first else 0.0
    if rel < _FLAT_DEADBAND:
        summary["direction"] = "flat"
    elif last > first:
        summary["direction"] = "rising"
    else:
        summary["direction"] = "falling"
    if len(obs) >= min_observations:
        rank, _ = iv_rank(last, obs, min_observations)
        summary["rank"] = round(rank, 3) if rank is not None else None
        summary["status"] = "ready"
    return summary


def build_iv_trend_payload(tickers: list, history_dir: str,
                           dte_min: int, dte_max: int, days: int = 14,
                           min_observations: int = 10) -> dict:
    """Build the IV-trend payload for a watchlist.

    One summary per ticker, in watchlist order. Tickers with no snapshots
    at all still appear (status "warming up", n=0) so a missing history
    is visible, not silently dropped.
    """
    return {
        "days": days,
        "min_observations": min_observations,
        "tickers": [
            summarize_trend(
                t, trend_window(history_dir, t, dte_min, dte_max, days),
                min_observations)
            for t in tickers
        ],
    }


def _rank_cell(t: dict) -> str:
    """Render a trend row's rank cell: the rank when ready; "no range
    (flat)" when the window is deep enough but has no IV range to rank
    against; otherwise the warming-up count — a thin history is shown
    as thin, never hidden."""
    if t["rank"] is not None:
        return f"{t['rank']:.2f} ({t['n']}d)"
    if t["n"] >= t["min_observations"]:
        return "no range (flat)"
    return f"warming up ({t['n']}/{t['min_observations']})"


def render_iv_trend_markdown(payload: dict) -> list:
    """Markdown for the IV-rank-trend section of the daily report."""
    days = payload["days"]
    lines = [f"## IV rank trend (last {days} snapshots)", "",
             "Where each ticker's ~30-delta put IV has been heading. "
             "Rising IV means the premium on offer is getting richer; "
             "falling IV means it is getting cheaper. The trend is "
             "descriptive only — it never changes the gates above and "
             "never fires an alert.",
             ""]
    tickers = payload["tickers"]
    if not any(t["n"] for t in tickers):
        lines.append("No IV snapshots recorded yet — the trend appears once "
                     "the screener has run and found a candidate.")
        lines.append("")
        return lines
    lines.append("| Ticker | IV now | 14d range | Change | Direction | Trend | IV rank |")
    lines.append("|---|---|---|---|---|---|---|")
    for t in tickers:
        if t["n"] == 0:
            lines.append(f"| {t['ticker']} | — | — | — | no data |  | "
                         f"warming up (0/{payload['min_observations']}) |")
            continue
        change = (f"{t['change']:+.3f} IV ({t['change_pct']:+.1%})"
                  if t["change"] is not None else "—")
        lines.append(
            f"| {t['ticker']} | {t['last_iv']:.2%} | "
            f"{t['min_iv']:.2%}–{t['max_iv']:.2%} | {change} | "
            f"{t['direction']} | {t['sparkline']} | "
            f"{_rank_cell({**t, 'min_observations': payload['min_observations']})} |")
    lines.append("")
    lines.append(f"The window is the last {days} snapshots per ticker, "
                 "not 14 calendar days: a snapshot exists only on days the "
                 "screener ran and found a candidate, so gaps in dates are "
                 "normal. Only same-DTE-band snapshots are compared. A rank "
                 "prints once a ticker has "
                 f"{payload['min_observations']} snapshots; until then the "
                 "row says warming up and still shows the direction, which "
                 "needs only two snapshots. A rising trend is not a signal "
                 "to sell premium — IV can keep rising after a sale, and a "
                 "falling IV can still be high in absolute terms.")
    lines.append("")
    return lines
