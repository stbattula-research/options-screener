"""IV term structure: is the front of the curve rich or cheap?

The screener only reads the 30-45 DTE band. A premium seller also asks
whether the premium on offer there is expensive or cheap *relative to
longer-dated options on the same ticker*: equity/index IV term structure
normally slopes upward (longer-dated IV higher), so a flat or inverted
slope means the 30-45 DTE premium is relatively rich, and a steep slope
means the front is relatively cheap.

This module compares the ~30-delta put IV at the screened expiry
(30-45 DTE) with the ~30-delta put IV at a longer expiry (60-90 DTE
by default) — same delta, different expiry, so the comparison holds
moneyness constant and varies only the term. The long-leg IV is a
*reading*, not a tradable candidate: it must pass the same liquidity
filters as a signal, but no premium gate applies to it.

Honest limits, stated in the report too:
- Both IVs are the chain's own implied vols (yfinance), read at the
  strike whose Black-Scholes delta is closest to the target — not a
  fitted smile, and a thin long-dated chain can print a stale IV.
  A ticker with no liquid ~30-delta put at the long expiry gets no
  reading at all ("unavailable"), never a guessed one.
- The slope is descriptive. It never changes the gates, never fires
  an alert, and a "front rich" reading is not a signal to sell premium
  — the front can stay rich, and a cheap front can still be a bad
  trade on its own terms.
"""

import math

from options_screener.filters import liquidity_ok
from options_screener.vol import bs_put_delta

# A slope inside this band is flat: chain IVs are noisy day to day, and
# a 2% relative move on a 0.20 IV is 0.004 — inside bid/ask and
# chain-sampling noise. Same deadband size as the v23 trend module.
_FLAT_DEADBAND = 0.02

# Above this slope the curve is steep enough to call the front cheap
# relative to the back. Between the deadband and this line the slope is
# the normal upward shape. Both thresholds are stated in the report so
# the labels are checkable, not magic.
_STEEP_SLOPE = 0.10


def iv_at_target_delta(puts, underlying: float, dte: int,
                       target_delta: float = -0.30,
                       delta_tolerance: float = 0.07,
                       risk_free_rate: float = 0.04,
                       cfg: dict | None = None) -> dict | None:
    """IV of the liquid put whose delta is closest to `target_delta`.

    Scans a put chain (yfinance DataFrame) at one expiry. Each row must
    pass the liquidity filters (when `cfg` is given) and land within
    `delta_tolerance` of the target; the closest delta wins. No premium
    gate — this is an IV reading, not a tradable candidate. Returns
    {"strike", "delta", "iv", "dte"} or None when no row qualifies.
    Bad rows are skipped, never fatal.
    """
    years = dte / 365.0
    best = None
    for _, row in puts.iterrows():
        try:
            strike = float(row["strike"])
            iv = float(row["impliedVolatility"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(strike) and math.isfinite(iv)) or strike <= 0:
            continue
        if iv <= 0:
            continue
        if cfg is not None:
            ok, _ = liquidity_ok(row, cfg)
            if not ok:
                continue
        try:
            delta = bs_put_delta(underlying, strike, years,
                                 risk_free_rate, iv)
        except ValueError:
            continue
        if abs(delta - target_delta) > delta_tolerance:
            continue
        if best is None or abs(delta - target_delta) < best[0]:
            best = (abs(delta - target_delta), strike, delta, iv)
    if best is None:
        return None
    return {"strike": round(best[1], 2), "delta": round(best[2], 3),
            "iv": round(best[3], 4), "dte": dte}


def term_slope(short_iv: float | None, long_iv: float | None) -> float | None:
    """Relative slope of the IV curve: (long - short) / short.

    Positive means the curve slopes upward (the normal shape: longer-dated
    IV higher); negative means the front is richer than the back.
    None when either IV is missing or the short IV is not positive — a
    missing reading is a missing reading, never a zero slope.
    """
    if short_iv is None or long_iv is None:
        return None
    if short_iv <= 0:
        return None
    return round((long_iv - short_iv) / short_iv, 4)


def slope_reading(slope: float | None) -> str:
    """Plain-words reading of a term slope, with the thresholds stated.

    - slope < -2%: "front rich" — the 30-45 DTE premium is richer than
      the 60-90 DTE premium on the same ~30 delta.
    - |slope| <= 2%: "flat" — inside chain noise, no call either way.
    - 2% < slope <= 10%: "normal upward slope" — the usual shape.
    - slope > 10%: "steep upward slope" — the front is cheap relative
      to the back.
    """
    if slope is None:
        return "no reading"
    if slope < -_FLAT_DEADBAND:
        return "front rich"
    if slope <= _STEEP_SLOPE:
        return "flat" if abs(slope) <= _FLAT_DEADBAND else "normal upward slope"
    return "steep upward slope"


def build_term_row(ticker: str, short_iv: float, short_dte: int,
                   long_expiry: str | None, long_dte: int | None,
                   long_iv: dict | None, reason: str | None = None) -> dict:
    """One ticker's term-structure row, JSON-serializable.

    `long_iv` is the dict from `iv_at_target_delta` (or None when the
    long expiry had no qualifying put). A row with no long reading is
    status "unavailable" and carries its reason — visible, not dropped.
    """
    slope = term_slope(short_iv, long_iv["iv"] if long_iv else None)
    return {
        "ticker": ticker,
        "short_dte": short_dte,
        "short_iv": round(short_iv, 4),
        "long_expiry": long_expiry,
        "long_dte": long_dte,
        "long_iv": long_iv["iv"] if long_iv else None,
        "long_strike": long_iv["strike"] if long_iv else None,
        "long_delta": long_iv["delta"] if long_iv else None,
        "slope": slope,
        "reading": slope_reading(slope),
        "status": "ready" if long_iv else "unavailable",
        "reason": reason,
    }


def build_term_payload(rows: list, long_dte_band: list) -> dict:
    """Assemble the term-structure payload: rows in watchlist order."""
    return {"long_dte_band": long_dte_band, "rows": rows}


def render_term_markdown(payload: dict) -> list:
    """Markdown for the IV-term-structure section of the daily report."""
    lo, hi = payload["long_dte_band"]
    lines = [f"## IV term structure (short vs {lo}–{hi} DTE)", "",
             "Same ~30 delta, two expiries: the screened 30–45 DTE put "
             "against a longer-dated put on the same ticker. A positive "
             "slope is the normal upward shape (longer-dated IV higher); "
             "a negative slope means the front of the curve is richer "
             "than the back. Descriptive only — it never changes the "
             "gates above and never fires an alert.",
             ""]
    rows = payload["rows"]
    if not rows:
        lines.append("No signals today, so there is no short-dated IV to "
                     "compare against.")
        lines.append("")
        return lines
    lines.append("| Ticker | Short DTE | Short IV | Long expiry | Long DTE | "
                 "Long IV | Slope | Reading |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r["status"] != "ready":
            lines.append(f"| {r['ticker']} | {r['short_dte']} | "
                         f"{r['short_iv']:.2%} | — | — | — | — | "
                         f"{r['reason'] or 'unavailable'} |")
            continue
        lines.append(
            f"| {r['ticker']} | {r['short_dte']} | {r['short_iv']:.2%} | "
            f"{r['long_expiry']} | {r['long_dte']} | {r['long_iv']:.2%} | "
            f"{r['slope']:+.1%} | {r['reading']} |")
    lines.append("")
    lines.append("Both IVs are the chain's own implied vols at the strike "
                 "whose Black-Scholes delta is closest to −0.30, so "
                 "moneyness is held constant and only the term varies. "
                 "The long leg is a reading, not a tradable candidate — "
                 "it passes the same liquidity filters as a signal but "
                 "no premium gate. A slope inside ±2% reads as flat: "
                 "chain IVs are noisy, and a 2% relative move is inside "
                 "bid/ask and sampling noise. A 'front rich' reading is "
                 "not a signal to sell premium — the front can stay rich, "
                 "and a cheap front can still be a bad trade on its own "
                 "terms.")
    lines.append("")
    return lines
