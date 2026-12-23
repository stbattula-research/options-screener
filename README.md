# options-screener

A daily signal screener for **weekly options premium selling** — research only.
Each run scans a watchlist of liquid, optionable stocks/ETFs, pulls put chains,
and emits concrete cash-secured-put candidates: **~30 delta, 30–45 DTE**,
passing liquidity filters, with mechanical exit rules. Output is a readable
Markdown report plus machine-readable JSON.

> ⚠️ **Risk disclaimer — read first.** This is an educational research tool,
> **not financial advice**. Options involve substantial risk of loss, including
> losing the entire premium and, for cash-secured puts, being assigned the
> underlying at the strike price. Paper-trade every signal before risking real
> capital. No returns are guaranteed. Nothing in this repo places trades,
> connects to a broker, or should be interpreted as a recommendation to buy or
> sell any security.

## What it does

For each ticker in the watchlist (`config.yaml`):

1. Fetches 1 year of price history and the put chain for the expiration
   closest to the middle of the 30–45 DTE band.
2. Estimates put deltas with Black-Scholes (fixed risk-free-rate assumption).
3. Computes an **IV-vs-HV gauge**: current contract IV positioned inside the
   ticker's 1-year realized-volatility range. This is a *proxy*, not a true IV
   rank (see [data limitations](#data-limitations)).
4. Applies **liquidity filters**: minimum open interest, minimum daily option
   volume, maximum bid-ask spread width.
5. Keeps strikes near **−0.30 delta** with premium ≥ 1% of strike, ranked by
   annualized yield.
6. Builds **bull put spreads** (v2): for each CSP candidate, pairs it with a
   cheaper same-expiry long put 2–6% of the short strike lower, passing the
   same liquidity filters and collecting ≥ 1/3 of the spread width in credit.
   Max loss is capped at (width − credit); spreads are ranked by return on
   risk. This is the defined-risk version of the same trade.
7. Attaches a mechanical **exit plan** to every signal and spread: close at
   50% of max profit, exit/roll at 21 DTE, manage at 2× premium/credit.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python screener.py
# writes reports/report_YYYY-MM-DD.md and .json
```

Run with a custom config or output dir:

```bash
python screener.py --config config.yaml --out-dir reports/
```

Run the tests (no network needed):

```bash
pytest -q
```

## Backtesting the strategy

`backtest.py` simulates the CSP strategy over historical daily closes and
writes a Markdown + JSON report (trade log, win rate, P&L per contract,
max drawdown, exit breakdown):

```bash
python backtest.py --ticker SPY --years 2
python backtest.py --all --years 5   # whole watchlist
python backtest.py --sweep --ticker SPY --years 5  # exit-rule sensitivity sweep
# writes reports/backtest_YYYY-MM-DD.md and .json (or backtest-sweep-*)
```

How it works: every 5 trading days it sells a ~30-delta put (35 DTE by
default, `backtest.entry_dte` in `config.yaml`), prices premiums with
Black-Scholes against an IV proxy (trailing 20-day realized vol × 1.15),
and applies the same exit rules as the screener (50% of max profit,
21-DTE management, 2×-premium loss management).

> ⚠️ **Model-based, not historical-chain data.** No free source publishes
> historical option chains, so premiums are *simulated*, not observed. IV is
> held constant per trade, there are no commissions or slippage, and fills
> are at model mid. Treat results as illustrative research — a sanity check
> on the mechanics, never as expected returns.

## Configuration

Everything tunable lives in `config.yaml`: the watchlist, the DTE band,
delta target/tolerance, minimum premium, liquidity thresholds, the risk-free
rate assumption, and the exit rules. Edit it, re-run, done.

## Data limitations

- Quotes come from **yfinance**, an unofficial Yahoo Finance API: delayed
  ~15 minutes, and the endpoint can change or break without notice. The
  screener surfaces fetch failures instead of silently using stale data.
- **True IV rank, built not bought.** Free sources don't publish a historical
  IV series, so the screener builds its own: each run snapshots the day's
  ~30-delta short-put IV per ticker into `iv_history/<TICKER>.jsonl`
  (git-ignored). Once a ticker has 10 daily snapshots in the same DTE band
  (configurable), the report shows a true IV rank — today's IV inside the
  ticker's own observed range — with the snapshot count beside it, so a
  young rank is never mistaken for a 1-year one. Before that, the report
  shows the IV-vs-HV proxy and labels it `(proxy)`.
- Deltas are Black-Scholes estimates; your broker's greeks may differ
  slightly.

## Alerts (v3): email + webhook on new signals

Alerts are **opt-in** and fire only for *new* qualifying signals — a signal
re-runs never re-fires (deduped against `alert_state/alerts.json`, local and
git-ignored).

```bash
python screener.py --alerts            # send, per the alerts: config section
python screener.py --alerts-dry-run   # print what would fire, send nothing
```

Rules live in `config.yaml` under `alerts:` — fire when a cash-secured put's
annualized yield or true IV rank crosses a threshold, or a spread's return
on risk crosses one:

```yaml
alerts:
  enabled: true
  rules:
    min_annualized_yield: 0.12
    min_spread_roi: 0.30
    min_iv_rank_true: 0.75   # rich-IV regime
  email:   {enabled: true}   # SMTP config from env vars (see below)
  webhook: {enabled: true}   # URL from env var (Discord/Slack-style POST)
```

**Credentials are never in config.** Email needs `ALERT_EMAIL_TO`,
`ALERT_SMTP_HOST`, `ALERT_SMTP_USER`, `ALERT_SMTP_PASSWORD` (and optional
`ALERT_EMAIL_FROM`, `ALERT_SMTP_PORT`); the webhook needs
`ALERT_WEBHOOK_URL`. Every alert body carries the risk disclaimer. A failed
channel is reported and skipped — it never kills the run.

## Paper positions: signal → alert → exit tracking

Signals and alerts answer "what looks good today"; paper tracking answers
"what happened to the ones we tracked". It is **opt-in** (`paper: enabled:
true`) and **paper only** — nothing here ever places an order or holds
broker credentials.

```bash
python screener.py --alerts --paper-track
```

What a run does:

1. **Opens** one paper position per *newly fired alert* (never from plain
   signals; at most `max_open` positions at once, `contracts` per position
   for research sizing).
2. **Marks** every open position against that day's option chain
   (short-put mid, or short-minus-long for spreads) and records days held.
3. **Exit-checks** against the same mechanical rules as the exit plans —
   close at 50% of max profit, at 21 DTE, or when the loss reaches 2x the
   premium received (settled at intrinsic on expiry, with assignment
   flagged). A missing quote or an unparseable expiry holds the position
   as *stale* rather than guessing.
4. Prints a **Paper positions** section in the daily report with today's
   opens/closes plus every open position's unrealized P&L, DTE and days
   held.

Position keys reuse the alert dedupe keys (`ticker|expiry|strike`), so an
alert can only ever open one position and a closed position is never
silently re-opened. State lives in `positions/positions.json` (local,
git-ignored). Closed P&L is summed over contracts × 100 shares.

## Exit-rule sensitivity sweep

The mechanical exit rules in `config.yaml` (50% of max profit, 21-DTE
management, 2×-premium loss management) are config values, not validated
truths. The sweep re-runs the same simulation over a grid of those rules
and ranks the outcomes by model total P&L:

```bash
python backtest.py --sweep --ticker SPY --years 5
```

The report marks the config default (★) and shows each combo's Δ vs the
default. The question it answers: is the default combo near the top with
smooth neighbors (robust), or does performance collapse one notch away
(fragile/overfit)? The grid lives in `config.yaml` under `backtest_sweep:`
— deliberately coarse, because this is a robustness check, not an
optimizer. Everything else (entries, strikes, IV proxy) is identical across
combos.

## Skew-aware spread backtest (v7)

The v5 sweep deferred a question: under flat Black-Scholes, no width in
the live spread range (2–6% of the short strike) passes the live
screener's "collect at least 1/3 of the width" entry rule. The hope was
that downside skew would rescue it. It does not — and v7 shows why:

```bash
python backtest.py --spreads --ticker SPY --years 2
```

Each skew value re-runs the same spread simulation (same entry/strike/
exit rules, only leg pricing changes, with
`iv(K) = atm_iv x (1 + skew x max(0, log(S/K)))`). Skew raises the long
leg's IV more than the short leg's, so the long leg costs more and net
credit *falls* as skew rises. The earlier note's direction was backwards;
v7 corrects it with a test that asserts the direction.

Live smoke (SPY, 2y, 2% width): avg credit/width falls 0.244 at skew 0
to 0.200 at skew 4, and the credit-rule pass rate falls 5% to 0% — while
model total P&L flips from +$1,615 to −$1,299. What moves the ratio
toward the 1/3 rule is narrower widths (around 1% of the short strike)
and higher vol, not steeper skew. That is a screener-design finding, not
a recommendation: narrowing the live width band would also shrink max
loss per trade and change which wings qualify, so it needs weighing
before any change. The grid lives in `config.yaml` under
`spread_backtest:`.

## Spread-width sweep (v8)

v7 fixed the width at 2% and swept skew; its note claimed narrower
widths move the credit/width ratio toward the live 1/3 rule, but that
was never measured across widths. This sweep measures it:

```bash
python backtest.py --spread-widths --ticker SPY --years 2
```

Skew is held fixed at 2.0 (about the observed SPY put skew) while the
wing width runs 1% through the live 2–6% band. Two columns pull
opposite ways and are reported together: the credit fraction (which
rises as the wing narrows) and total P&L per contract (which falls,
because a narrower wing collects less absolute credit). The report
names the narrowest width whose *average* credit/width reaches the
1/3 rule, and the width with the best total P&L — the tradeoff to
weigh before touching the live band. It does not change the live
band: that stays the owner's decision.

## Earnings-aware filter (v9)

A signal whose option window contains a known earnings announcement is
skipped: an earnings gap can run through the short strike overnight, and
the extra premium rarely pays for that jump. The filter is on by default
(`earnings:` in `config.yaml`); set `exclude: false` to keep the signal
and flag it instead, or `enabled: false` to turn the feature off.

Honesty built in: the earnings date comes from yfinance's calendar data,
which is unofficial and sometimes missing (ETFs have no earnings at all).
A missing date renders as `unknown` in the report's Earnings column — a
gap in the data, never evidence that no earnings are coming. Only a
*known* date inside the window excludes a signal, and the skip reason
names the date. A spread shares its short leg's expiry, so an excluded
signal never produces a spread either.

## Earnings-aware backtest (v10)

The plain backtest traded straight through earnings windows, but the
live screener (v9) would never take those trades — so its P&L described
a strategy the screener doesn't run. `python backtest.py
--earnings-calendar calendar.json` closes the gap: it re-runs the same
simulation with the same gate (entry date through entry date + DTE
calendar days, inclusive) and reports plain vs filtered side by side,
with every skipped entry listed.

Honesty built in: no free source publishes historical earnings
calendars, so the dates are caller-supplied (`{ticker: ["YYYY-MM-DD",
...]}`; garbage dates are dropped, a missing file fails loudly). A
ticker with no calendar dates runs unfiltered and is flagged as such in
the report — an empty calendar is a data gap, never evidence of no
earnings. With `earnings.exclude: false` or `enabled: false` in config,
the filtered run equals the plain run and the report says the gate was
inactive, matching the live screener's flag-only behavior.

## Earnings-aware spread backtest (v11)

The v9 live gate already covers spreads — a spread shares the short
leg's expiry, so an excluded CSP signal never produces a spread — but
the v7/v8 spread backtests kept trading straight through earnings
windows, so their P&L described spread trades the screener would never
open. `python backtest.py --spreads --earnings-calendar calendar.json`
closes that gap: it runs the spread simulation twice per skew (plain,
then with the v9 gate applied) and reports plain vs filtered side by
side, with every skipped spread entry listed per skew.

The same honesty rules apply as v10: caller-supplied calendars, empty
calendar flagged as a data gap, gate-off runs equal the plain run.
One extra caveat, carried from v7: per-skew entry timing can shift
after a skip (exit timing differs by skew), so the clean comparison is
plain vs filtered *within* one skew, not across skews. Live smoke
(AAPL 1y, one calendar date 2026-05-05): 5 entries skipped at every
skew — the same 35-day-window / 5-day-cadence effect v10 measured —
and filtered P&L ran below plain on that period at all four skews.
Descriptive, not a reason to change the live gate.

## Dividend / ex-date awareness (v12)

A known ex-dividend date inside the option window is now shown in a
Dividend column on the signals table — and, unlike the v9 earnings
gate, the signal still prints. The reason is the size of the effect:
on the ex-date the stock drops by roughly the dividend, which nudges
the underlying toward the short strike and raises early-assignment
odds if the put is in the money near the date — a real but modest
effect on a ~30-delta OTM put, not an overnight gap. Exclusion is
opt-in (`dividends.exclude: true` in config.yaml); the default is flag,
don't exclude. Spreads inherit the flag via the shared expiry.

The same honesty rules apply as v9: the ex-date comes from yfinance's
calendar (with `Ticker.info["exDividendDate"]` as a fallback), a
missing date renders as `unknown` — a gap in the data, never evidence
of no dividend — and the dividend amount is not shown, because
yfinance does not publish it reliably. A stale amount would be worse
than none.

## Earnings-aware paper-position marking (v13)

The v9 gate only checks earnings at signal time — but a paper position
lives 30–45 days, and an earnings date can be announced *after* it
opens, or was simply unknown when it opened. Every `--paper-track`
mark now re-checks each open position's ticker against its *remaining*
window (today to expiry) and records the exposure on the position:
`inside` with the date (shown ⚠ in the Paper positions tables), `outside`,
or `unknown` when the calendar has nothing. Positions also carry what
was known at entry, copied from the signal's v9 gate result.

The flag is informational only, stated in the report itself: a position
never exits early on earnings — exits stay mechanical (50% profit /
21 DTE / 2x-premium loss). The same honesty rules apply as v9: an
`unknown` calendar is a data gap, never evidence of no earnings, and
the check is config-gated (`paper.earnings_check`, default on).

## Alerting on newly-exposed paper positions (v14)

v13 only *flagged* exposure in the report — a position that became
earnings-exposed after opening sat there silently until someone read
the daily report. v14 detects the flip at the mark (from outside or
unknown to inside, or inside to a *different* announced date) and
alerts on it through the same email/webhook channels as signal alerts,
with the same rules: credentials env-only, disclaimer in every alert,
dedupe so a re-run never re-fires, once per position+earnings-date, and
a failing channel is reported, never fatal. A position that closes at
the same mark is never alerted on — there is nothing left to warn
about.

Two deliberate limits: the alert is informational only (it never exits
a position — exits stay mechanical), and it only sends on runs invoked
with `--alerts` (or `--alerts-dry-run`). A `--paper-track`-only run
records the exposure in the report's new "Newly earnings-exposed
today" section but sends nothing, so a quiet daily mark never surprises
anyone with mail. Config-gated with `paper.exposure_alerts`
(default on).

## Multi-ticker regime comparison (v15)

v6 split one ticker at a time, and on SPY the high-IV regime won more
often and made more, at the cost of a bigger drawdown. v15 asks whether
that pattern generalizes: `python backtest.py --regime-compare --all
--years 2` runs the same per-ticker median split across the watchlist
and compares the *gaps* (high minus low — P&L, win rate, max drawdown)
ticker by ticker, ranked by P&L gap, with a cross-ticker summary
(how many tickers the high-IV regime won on, median gaps).

The honest limit is the one v6 already named, now load-bearing: each
ticker's regimes are defined by *that* ticker's median entry IV, and
medians differ wildly per ticker (SPY 0.15, NVDA 0.42, AMD 0.58 on the
2y smoke run), so absolute IV levels are never compared across
tickers — only the within-ticker gaps are, and the median-IV column is
printed per ticker so the difference is visible. A row is flagged
"thin" when either regime has fewer than 10 trades, and thin rows
never count toward the summary. Descriptive only, like v6: the median
is known only after the whole period, so nothing here is a live entry
filter.

## Regime-aware forward entry filter (v16)

v6 split past trades at the median entry IV, and v15 showed the high-IV
regime made more on 13 of 15 tickers — but both reports carried the same
warning: the median is only known *after* the whole period, so neither
split is a rule anyone could have traded. v16 tests the tradable version
of the idea: `python backtest.py --regime-filter --all --years 2` enters
only when today's entry IV is above the median of the same IV proxy over
the trailing 252 trading days (about one year), computed only from data
available at entry time — the threshold window ends the day before the
entry, so today's IV never leaks into its own threshold. The first
`iv_window + lookback` days are warmup and never trade, and the plain run
shares the filtered run's warmup start, so the P&L delta isolates the
filter itself rather than the later start.

The report prints the skipped count and the trade share next to the delta
for a reason: in a stationary market the filter passes about half of all
attempts by construction (a median splits attempts in half), so a positive
delta at a ~50% trade share means the skipped half lost money on this
period — it does not promise the next period's low-IV entries lose. The
lookback was chosen once and never grid-searched, and the report draws no
rule change from its result: a positive median delta is a hypothesis that
survived one forward test, not a live entry filter, and the live screener
takes no filter from this mode until the rule is re-tested on a different
period.

## Regime-filter re-test on an earlier window (v17)

v16 ended with an explicit instruction: re-test the filter on a different
period before trusting its delta. v17 is that re-test, with nothing else
changed — same rule (enter only above the trailing 252-day IV median),
same lookback, same warmup. `python backtest.py --regime-filter --all
--years 2 --offset-years 2` runs it on the 2-year window ending 2 years
ago. The window is defined by calendar dates, not by a fixed trading-day
count: a real 2-year span holds however many trading days the market
produced (503 here, not 2 × 252 — the first implementation assumed 504
and the live run failed on exactly that one missing close, which is why
the window is now a calendar span with a floor instead of a count).

The re-test disagrees with v16. On the earlier window (2022-11-18 to
2024-11-15, all 15 tickers readable) the filtered run made more than the
plain run on only 5 of 15 tickers, with a median P&L delta of −$261.44
per contract and a median win-rate gap of −3.7% — against v16's +$355.29
and 10 of 15 on the recent window. The loser-avoidance pattern still
showed up in places (TSLA flipped −$3,712 plain to −$300 filtered, a
+$3,412 delta; MSFT and AMD flipped the same way), but META went the
other direction by more (−$5,471: the filter skipped a +$5,287 plain run
down to −$184). The one consistently favorable number is the drawdown:
the filtered run drew down less on median (−$180.03 gap), as it did in
v16 — it trades half as often, so it sits out more of everything, good
and bad.

The conclusion is the one the report prints: the v16 delta was
period-specific, not a rule. The live screener takes no entry filter
from this mode, and the next question is no longer "does the filter
work" but whether any sub-pattern (the TSLA/MSFT/AMD loser-avoidance,
the drawdown reduction) survives a third window — or whether the whole
idea is a coin flip that happened to land heads once.

## Regime filter across three windows (v18)

v18 is the third window, run properly: `python backtest.py
--regime-filter --regime-windows 0,2,4 --all --years 2` runs the same
rule, same lookback, on the recent window and the windows ending 2 and
4 years ago, and aggregates per ticker instead of leaving three
separate reports to eyeball. Each ticker is fetched once over the full
span and the windows are sliced from that one series, so the windows
share identical underlying data and the fetch count stays one per
ticker. Per ticker the report prints the P&L delta in each window, the
median delta across its readable windows, how many windows the filter
won, and whether it drew down less in every readable window — the one
sub-pattern v16 and v17 agreed on, now counted rather than asserted.

The honest limits travel with it: each window's warmup and trailing
medians are computed only from closes inside that window, so a
window's first ~year is a cold start, and three windows agreeing is
still not a rule. The live screener takes no entry filter from this
mode either.

The third window answers the question — mostly no. On the 2026-11-18
smoke run (all 15 tickers, 2y windows) the filter won in 10 of 15
tickers on the recent window, 6 of 15 two years ago, and 11 of 15 four
years ago — but per ticker only 3 names won in every readable window
(NFLX, MSFT, IWM) and 2 lost in every one (AAPL, XOM); the other 10
are mixed. The median of the per-ticker median deltas is +$100.79 per
contract — slightly positive, but a coin flip with a good day in it
for most tickers, not a rule. The drawdown sub-pattern holds up
better: the filtered run drew down less in every readable window on 5
tickers, and the median max-drawdown gap is negative in all three
windows. One more honest wrinkle: the recent and 2y-ago medians here
(+$773.24 and −$134.94) differ from the v16/v17 reports (+$355.29 and
−$261.44) because the windows are calendar spans anchored to today,
so they moved a few days and the entry cadence shifted with them — the
disagreement pattern is the same, but the magnitudes moved, which is
itself evidence the deltas are period-sensitive. In the volatile
2020–22 window the filter barely filtered at all (median trade share
84% vs 50% two years ago), so its +$211.56 median there is mostly the
plain run wearing a filter's name.

## Dividend-aware spread backtest (v19)

The v12 live dividend handling is flag, don't exclude — but the v7/v8
spread backtests never saw a dividend date at all, so their P&L
described spread trades the opt-in exclusion would have skipped.
`python backtest.py --spreads --dividend-calendar calendar.json`
closes that gap the way v11 did for earnings: it runs the spread
simulation twice per skew (plain, then with the `dividends.exclude`
rule applied) and reports plain vs filtered side by side, with every
skipped spread entry listed per skew.

The one design point that matters: the gate is active only when
`dividends.enabled` AND `dividends.exclude` are both true. With the
shipped default (`exclude: false`) the filtered run equals the plain
run and the report says the gate is inactive — the mode measures the
exclusion rule, it never changes the live screener's flag-only
default. The same honesty rules apply as v10/v11: caller-supplied
calendars (no free source publishes historical ex-dividend dates in a
backtestable calendar), empty calendar flagged as a data gap, and
per-skew entry timing can shift after a skip, so the clean comparison
is plain vs filtered *within* one skew. Live smoke (AAPL 1y, 4
ex-dates 2026-02-09/05-11/08-10/11-12, exclusion on): 15 entries
skipped at skew 0 — the Feb/May/Aug dates each blocked several
successive attempts, the 35-day-window / 5-day-cadence effect v10
measured (the Nov 12 date had no entry attempt in its window, since
entries stop 35 trading days before the series end). Filtered ran
below plain at skew 0 (+$39.95 → −$30.20) but above plain at skew 4
(−$878.44 → −$283.61) — mixed, descriptive, no rule change. With the
shipped flag-only default the same run reports gate inactive and
filtered equals plain exactly.

## Dividend-aware paper-position marking (v21)

The v12 flag only checks the ex-date at signal time — but a paper
position lives 30–45 days, and an ex-date can be announced *after* it
opens, or was simply unknown when it opened. Every `--paper-track`
mark now re-checks each open position's ticker against its *remaining*
window (today to expiry) and records the exposure on the position:
`inside` with the ex-date (shown ⚠ in the Paper positions tables),
`outside`, or `unknown` when the calendar has nothing. Positions also
carry what was known at entry, copied from the signal's v12 flag
result. This is the dividend twin of v13's earnings check, and the
two columns sit side by side in the Paper positions tables.

The flag is informational only, stated in the report itself: a
position never exits early on a dividend — exits stay mechanical
(50% profit / 21 DTE / 2x-premium loss). The same honesty rules apply
as v12: an `unknown` calendar is a data gap, never evidence of no
dividend, and the check is config-gated (`paper.dividend_check`,
default on). The effect is a nudge, not a gap: the stock drops by
roughly the dividend on the ex-date, pulling the underlying toward
the short strike and raising early-assignment odds if the put is in
the money near the date — worth seeing on a live position, not worth
exiting on.

## Alerting on newly dividend-exposed paper positions (v22)

v21 only *flagged* dividend exposure in the report — a position that
becomes dividend-exposed after opening sat there silently until
someone read the daily report. v22 is the dividend twin of v14: at
each `--paper-track` mark, `update_positions` detects the flip
(outside/unknown → inside, or inside to a *different* announced
ex-date) and the report names the position in a "Newly
dividend-exposed today" section — and on runs invoked with `--alerts`
the same email/webhook channels send one alert per position+ex-date,
deduped so a re-run never re-fires. A `--paper-track`-only run
records the exposure but sends nothing, so a quiet daily mark never
surprises anyone with mail; a position that closes at the same mark
is never alerted on.

The alert is informational only, and it says so in its own body: an
ex-date nudges the underlying toward the short strike and raises
early-assignment odds if the put is in the money near the date — a
smaller, slower effect than an earnings gap, worth seeing on a live
position, not worth exiting on. Exits stay mechanical. Config-gated
by `paper.dividend_exposure_alerts` (default on), alongside v14's
`paper.exposure_alerts` for earnings.

## IV rank trend (v23)

The v14 true IV rank is a point-in-time number — where today's IV sits
inside the ticker's observed range. A premium seller also wants the
direction: an IV rank of 0.80 that fell from 0.95 last week is a
different situation from one that climbed from 0.50. `python
screener.py --iv-trend` appends an "IV rank trend" section to the daily
report: for each watchlist ticker, the last 14 snapshots (config
`iv_rank.trend_days`) with direction (rising / falling / flat, with a
2% relative deadband so chain noise is not called a trend), the change
in IV points and percent, a text sparkline, and today's IV ranked
inside that window.

The trend is descriptive only, and the report says so: it never changes
the gates, never fires an alert, and a rising trend is not a signal to
sell premium — IV can keep rising after a sale, and a falling IV can
still be high in absolute terms. The window is the last N snapshots,
not N calendar days — a snapshot exists only on days the screener ran
and found a candidate, so gaps in dates are normal. A rank prints once
a ticker has `min_observations` snapshots; until then the row says
"warming up" with its count, and still shows the direction, which needs
only two snapshots. A window with no IV range at all prints "no range
(flat)" instead of a fake rank. Tickers with no snapshots appear too —
a missing history is visible, not silently dropped.

## IV term structure (v24)

The screener only reads the 30–45 DTE band, and the v14/v23 rank and
trend only describe that band. A premium seller also wants to know
whether the premium on offer there is expensive or cheap *relative to
longer-dated options on the same ticker*: equity/index IV term
structure normally slopes upward (longer-dated IV higher), so a flat or
inverted slope means the front of the curve is relatively rich, and a
steep slope means the front is relatively cheap. `python screener.py
--term-structure` appends an "IV term structure" section to the daily
report: for each ticker with a signal, the ~30-delta put IV at 30–45
DTE against the ~30-delta put IV at a longer expiry (60–90 DTE by
default, config `term_structure:`), the slope in percent, and a
plain-words reading — "front rich" (slope below −2%), "flat" (inside
±2%, the chain-noise deadband), "normal upward slope" (up to +10%),
or "steep upward slope" (above +10%).

Both IVs are the chain's own implied vols at the strike whose
Black-Scholes delta is closest to −0.30, so moneyness is held constant
and only the term varies. The long leg is a reading, not a tradable
candidate — it passes the same liquidity filters as a signal but no
premium gate — and a ticker with no liquid ~30-delta put at the long
expiry gets no reading at all ("unavailable" with its reason), never a
guessed one. Only tickers with a signal get a row: the slope needs a
short-dated IV to compare against, and a skipped ticker has none. The
section is descriptive only, and the report says so: it never changes
the gates, never fires an alert, and a "front rich" reading is not a
signal to sell premium — the front can stay rich, and a cheap front
can still be a bad trade on its own terms.

## Delta-target sensitivity sweep (v25)

The screener sells a ~30-delta put because −0.30 is the standard
cash-secured-put target — but it is a convention, not a validated
truth. `python backtest.py --delta-sweep` re-runs the CSP simulation
once per target delta in the `delta_sweep:` grid (−0.20, −0.25, −0.30,
−0.35, −0.40 by default) and ranks the targets by model total P&L,
with the config default flagged — the same robustness question the v5
exit-rule sweep asks of the exits, applied to the strike rule.

A delta target changes three things at once, and the report shows all
three, because ranking on total P&L alone would mislead: a deeper
delta (strike closer to spot) collects more premium per trade; the
same strike ties up more cash-secured capital (strike × 100 per
contract), so avg return on risk is printed next to total P&L; and a
deeper strike is breached more often, so the assigned count (trades
that expired in the money) is printed per delta. A deeper delta
winning on total P&L but losing on avg return on risk bought its
extra premium with extra capital — not a win. Entry days can shift
across deltas because exit timing differs, so the clean comparison is
per-trade (avg P&L, avg RoR, assignment share), not the trade count.

The honest limit is the flat-IV model: every strike is priced at the
same IV proxy, but real downside skew raises far-OTM put IV, so the
model understates shallow-delta premiums relative to deep ones (v7
measured the skew direction on spreads). The shallow end of the sweep
is therefore the most model-sensitive, and the ranking describes the
model, not a market. The sweep is descriptive only: it never changes
the live screener's −0.30 target, and any change is the owner's call,
not a cron decision.

## Multi-ticker delta-target comparison (v26)

v25 asked whether −0.30 is a robust strike rule on one ticker, and on
SPY it ranked #4 of 5 — but one ticker and one window cannot say
whether that is the rule or the ticker. `python backtest.py
--delta-compare --all` runs the same v25 sweep for every ticker in the
watchlist and compares the *pattern*: where the default ranks on each
ticker, how much model P&L the best delta beats it by, and whether any
one delta wins everywhere. Only within-ticker ranks and gaps are
compared — absolute P&L levels differ across tickers (different
prices, volatilities and trade counts), so the cross-ticker summary
counts ranks and medians of gaps, never pooled P&L. A row is flagged
thin when the default ran fewer than 10 trades; thin rows print but
never count toward the summary.

The same flat-IV caveat as v25 applies to every sweep in the
comparison, and the comparison is descriptive only: a default that
ranks top-2 on most tickers with a small median P&L gap is a robust
convention; a default that ranks #4 or #5 almost everywhere is a rule
worth re-examining — as a robustness question, never as an instruction
to move the live target. If no single delta wins most tickers, the
sweep is measuring ticker noise, not a better strike rule — that is
itself the finding.

## Delta-comparison re-test on an earlier window (v27)

v26 found a consistent pattern on the recent window — the default
ranks #1 on 1 of 15 tickers (median rank #3.0) and the deepest delta
(−0.40) is best on 11 of 15 — but one period's reading is not a rule,
and v26 ended by asking for exactly this re-test. `python backtest.py
--delta-compare --all --years 2 --offset-years 2` re-runs the same
comparison on the 2-year window ending 2 years ago (the same
calendar-span carving v17 uses for the regime filter, via
`slice_window`): same grid, same rule, different period. The report
records the window and swaps the "re-test before trusting" line for
"this run IS that re-test" — compare its summary against v26's before
trusting either. The comparison is still descriptive only: it never
changes the live −0.30 target, and any change is the owner's call,
not a cron decision.

## Delta comparison across windows (v28)

v26 and v27 agreed in shape — median default rank #3.0 on both
windows, the deepest delta best most often on both — but two agreeing
windows are still two anecdotes. `python backtest.py --delta-compare
--delta-windows 0,2,4 --all --years 2` runs the same comparison on
the recent window plus the windows ending 2 and 4 years ago in one
command (one fetch per ticker, windows sliced from the same series)
and aggregates per ticker: median default rank and gaps across
readable windows, how often the default was first or top-2, and which
delta was best in each window — the third window v26/v27 left open,
counted rather than eyeballed, the same move v18 made for the regime
filter. Thin cells print but never count. Space the offsets at least
`--years` apart or the windows overlap and are not independent
periods. Several windows agreeing is still not a rule, and the mode
never changes the live −0.30 target.

## Transaction-cost sensitivity (v29)

Every backtest above fills at model mid with no commissions — the
assumption premium selling can least afford, since the edge per trade
is a fraction of the premium and crossing a bid-ask spread takes a
slice of that premium on entry and again on the buy-back.
`python backtest.py --cost-sweep --all` re-prices the same simulated
trades giving up 0–20% of premium per side (sell below mid, buy back
above mid; a trade held to expiry settles at intrinsic and pays no
exit cost) plus $0.65/contract commission per side, and solves the
exact breakeven slippage at which total model P&L reaches zero.

The yardstick is the live liquidity gate: it allows a spread up to
10% of mid, so crossing the full spread on a just-passing contract
costs about 5% of premium per side. On the 2026-12-12 two-year smoke
run, only 7 of 15 tickers had a breakeven above that 5% half-spread
(median of the solvable ones: 5.1%), 4 had no breakeven at all
(gross model P&L already negative before costs), and SPY's breakeven
was 1.5% — its model edge exists only with fills well inside the
spread. That does not make the screener wrong: real fills on liquid
names often land near mid, and the flat-IV model understates the
premium real skew pays. It does mean every P&L number in this repo
should be read as a mid-fill ceiling, and the cost row nearest 5% is
the honest planning number. Descriptive only — it changes no live
gate, and tightening the spread gate is the owner's call.

## CSP vs spread, net of costs (v30)

v20 compared the structures gross and v29 priced costs on the CSP
alone; neither says whether the v20 winner still wins once fills
cost money — and the toll is not the same. A CSP crosses one bid-ask
spread and pays one commission per side; a bull put spread crosses
two (each leg charged slippage on its own gross value, not on the
net credit) and pays two commissions per side. `python backtest.py
--structure-cost-compare --all` re-prices the same v20 trades under
the v29 grid, charged per leg, and reports the net winner at each
level, each structure's breakeven slippage, the winner at the 5%
live-gate yardstick, and the flip slippage — the exact level where
the gross ranking reverses, solved in closed form since both net
P&Ls are linear in slippage.

On the 2026-12-15 two-year smoke run, the CSP led gross on 12 of 15
tickers and the spread on 3 (AAPL, META, NFLX). At the 5% yardstick
the CSP led on 14 of 15: AAPL's spread lead flipped at 2.5%
slippage per side per leg and META's at 4.2% — both below the worst
fill the live gate allows — while NFLX's spread lead survived to an
11.0% flip. Read that with the mode's deliberate pessimism in mind:
it charges leg-by-leg crossing, while real multi-leg orders often
price nearer the net mid, and liquid names fill inside the spread.
What it establishes is narrower and still useful: a gross spread
lead built on small net credits is fragile to fill quality in a way
a gross CSP lead is not, because the spread pays the toll twice.
Descriptive only — it picks no structure and changes no live gate;
capital at risk still differs by construction, and which trade-off
to run is the owner's call.

## Roadmap

- v2: ✅ bull-put-spread signals (shipped 2026-10-10); ✅ model-based
  backtesting (shipped 2026-10-12: Black-Scholes premium simulation with an
  IV proxy — not historical chains, which no free source publishes); ✅ true
  IV rank (shipped 2026-10-14: observed-IV history built from the tool's own
  daily chain snapshots, no paid feed; IV-vs-HV proxy stays as the labeled
  cold-start fallback).
- v3: ✅ alerting (shipped 2026-10-16: email + webhook on new qualifying
  signals, deduped via local state; credentials env-only; disclaimer in every
  alert).
- v4: ✅ paper position tracking (shipped 2026-10-18: positions open from
  newly fired alerts, marked against each day's chain, exit-checked on the
  50%-profit / 21-DTE / 2x-premium rules; stale holds when quotes are
  missing; paper only, no orders, no broker credentials).
- v5: ✅ exit-rule sensitivity sweep (shipped 2026-10-21: `python backtest.py
  --sweep` re-runs the simulation over a grid of profit-target / loss-multiple
  / manage-DTE rules and ranks combos by model total P&L, marking the config
  default — a robustness check on the mechanical exit rules, not an optimizer).
- v7: ✅ skew-aware spread backtest (shipped 2026-10-26: `python backtest.py
  --spreads` prices both spread legs at their own skewed IVs and sweeps
  skew 0→4, closing the v5 deferred question — skew *lowers* net credit
  (long leg's IV rises faster), so it cannot rescue the 1/3-width credit
  rule; SPY 2y smoke: credit/width 0.244→0.200, pass rate 5%→0% as skew
  rises. Narrower widths, not steeper skew, move the ratio toward the rule).
- v8: ✅ spread-width sweep (shipped 2026-10-28: `python backtest.py
  --spread-widths` sweeps wing widths 1–6% at fixed skew 2.0 and reports
  where the 1/3-width credit rule starts passing on average and what
  passing costs in total P&L — measuring v7's narrower-width claim
  rather than changing the live 2–6% band).
- v9: ✅ earnings-aware filter (shipped 2026-10-31: signals whose option
  window contains a known earnings date are skipped, with the date named
  in the skip reason; unknown calendar dates render as `unknown`, never
  as safe; spreads inherit the gate via the shared expiry).
- v10: ✅ earnings-aware backtest (shipped 2026-11-02: `python backtest.py
  --earnings-calendar calendar.json` re-runs the simulation with the v9
  gate applied and reports plain vs filtered P&L side by side with every
  skipped entry listed; calendars are caller-supplied JSON because no
  free source publishes historical earnings dates, and a ticker with no
  calendar dates is flagged as unfiltered, not assumed earnings-free).
- v11: ✅ earnings-aware spread backtest (shipped 2026-11-04: `python
  backtest.py --spreads --earnings-calendar calendar.json` runs the
  spread simulation twice per skew — plain, then with the v9 gate
  applied — and reports plain vs filtered side by side with every
  skipped spread entry listed per skew; closes the gap the v7/v8 spread
  backtests left, since the live v9 gate already covers spreads).
- v12: ✅ dividend / ex-date awareness (shipped 2026-11-06: a known
  ex-dividend date inside the option window is flagged in a Dividend
  column — ⚠ when inside — and the signal still prints by default,
  because the effect on a ~30-delta OTM put is a nudge, not an earnings
  gap; exclusion is opt-in via `dividends.exclude`; unknown calendar
  dates render as `unknown`, and no dividend amount is shown since
  yfinance does not publish it reliably).
- v13: ✅ earnings-aware paper-position marking (shipped 2026-11-08: every
  `--paper-track` mark re-checks each open position's next earnings date
  against its remaining window and flags it in the Paper positions
  tables — informational only, exits stay mechanical; a position can
  become exposed after opening when the date is announced later or was
  unknown at entry).
- v14: ✅ alerting on newly-exposed paper positions (shipped 2026-11-10:
  when a still-open position becomes earnings-exposed at a mark, the
  report names it in a "Newly earnings-exposed today" section and — on
  runs invoked with `--alerts` — the same email/webhook channels send
  one alert per position+earnings-date, deduped so re-runs never re-fire;
  a `--paper-track`-only run records the exposure but sends nothing.
  Informational only, exits stay mechanical).
- v15: ✅ multi-ticker regime comparison (shipped 2026-11-12: `python
  backtest.py --regime-compare` runs the v6 median split per ticker and
  compares the high-minus-low gaps across the watchlist, ranked by P&L
  gap with a cross-ticker summary; medians differ per ticker so only
  the gaps are compared, never absolute IV levels; thin rows (<10
  trades per regime) never count toward the summary. On a 2y, 15-ticker
  smoke run the high-IV regime made more on 13 of 15 tickers (median
  gap +$2,547.74) and won more often on 10 of 15 — but the median
  max-drawdown gap was only +$7.66, so across the watchlist the extra
  premium did *not* come with systematically bigger drawdowns the way
  SPY alone suggested in v6. MSFT and NVDA were the exceptions:
  high-IV entries lost more and won less often there. AMD's +$18,280
  gap is an outlier row, not the story — the median gap is).
- v16: ✅ regime-aware forward entry filter (shipped 2026-11-14: `python
  backtest.py --regime-filter` tests the tradable version of the v6/v15
  high-IV finding — enter only when today's entry IV is above its trailing
  252-day median, computed only from data available at entry time, with the
  plain run sharing the filtered run's warmup start so the P&L delta
  isolates the filter; skipped counts and trade share printed alongside.
  One rule, chosen once, never grid-searched — a forward test of a
  hypothesis, not a live entry filter; re-test on a different period before
  trusting any delta).
- v17: ✅ regime-filter re-test on an earlier window (shipped 2026-11-16:
  `python backtest.py --regime-filter --all --years 2 --offset-years 2`
  re-runs the v16 rule unchanged on the 2-year window ending 2 years ago
  (2022-11-18 to 2024-11-15); the window is a calendar span, not a fixed
  252/year count — a real 2-year span holds 503 trading days here. The
  re-test DISAGREES with v16: median P&L delta −$261.44 (vs +$355.29) and
  the filter won on only 5 of 15 tickers (vs 10 of 15), median win-rate
  gap −3.7%; TSLA/MSFT/AMD still showed loser-avoidance, META went the
  other way by −$5,471. The v16 delta was period-specific — no entry
  filter goes into the live screener from this mode).
- v18: ✅ regime filter across three windows (shipped 2026-11-18:
  `python backtest.py --regime-filter --regime-windows 0,2,4 --all
  --years 2` runs the same rule, same lookback, on the recent window
  plus the windows ending 2 and 4 years ago, and aggregates per ticker
  (median P&L delta across readable windows, windows won, drawdown
  lower in every readable window) — the third window v16/v17 left
  open, counted rather than eyeballed. One fetch per ticker; windows
  sliced from the same series. Live smoke: only 3 of 15 tickers won in
  every window (NFLX, MSFT, IWM), 2 lost in every one (AAPL, XOM),
  10 mixed; median of median deltas +$100.79 — mostly a coin flip,
  not a rule. The drawdown sub-pattern held up better (median DD gap
  negative in all three windows). Three windows agreeing is still not
  a rule — the live screener takes no entry filter from this mode).
- v19: ✅ dividend-aware spread backtest (shipped 2026-11-20:
  `python backtest.py --spreads --dividend-calendar calendar.json`
  runs the spread simulation twice per skew — plain, then with the
  opt-in dividend exclusion (`dividends.exclude: true`) applied — and
  reports both side by side with every skipped spread entry listed
  per skew. With the shipped flag-only default the gate is inactive
  and filtered equals plain, exactly like v10/v11 for a disabled
  earnings gate; the mode only measures the exclusion rule, it never
  changes the live screener. Live smoke (AAPL 1y, 4 ex-dates, exclusion
  on): 15 entries skipped at skew 0 (Feb/May/Aug dates each blocking
  several attempts; Nov 12 had no attempt in its window); filtered
  below plain at skew 0 (+$39.95 → −$30.20) but above plain at skew 4
  (−$878.44 → −$283.61) — mixed, descriptive, no rule change.)
- v20: ✅ CSP vs bull-put-spread head-to-head (shipped 2026-11-22:
  `python backtest.py --structure-compare --all --years 2` runs the v1
  CSP and the v2 bull-put spread over the SAME entry-attempt schedule
  (every 5 trading days from the IV window, one position at a time per
  structure; attempts landing on an open position are skipped and
  counted) — same strikes, same DTE, same exit rules — and reports both
  side by side with avg max loss per contract next to avg P&L per trade,
  because avg return on risk divides by different capital bases (CSP:
  roughly the strike; spread: width minus credit) and is not comparable
  across structures. Live smoke (15 tickers, 2y, skew 2.0, width 2%):
  the CSP made more per contract than the spread on 13 of 15 tickers
  (exceptions: SPY and META, where the spread lost less); the spread
  risked roughly 65x less capital per trade (e.g. SPY $993 vs $64,114)
  — the defined-risk trade in one sentence. The report names the
  per-ticker winner in dollars, not percentages.)
- v21: ✅ dividend-aware paper-position marking (shipped 2026-11-24:
  every `--paper-track` mark re-checks each open position's next
  ex-dividend date against its remaining window and flags it in the
  Paper positions tables — the dividend twin of v13's earnings check.
  The v12 flag only checked the ex-date at signal time, but a paper
  position lives 30–45 days and an ex-date can be announced after
  entry, or was unknown at entry. Informational only, exits stay
  mechanical; a position never exits early on a dividend.)
- v22: ✅ alerting on newly dividend-exposed paper positions (shipped
  2026-11-27: the dividend twin of v14 — a still-open position whose
  ex-date flips to inside its remaining window at a mark is named in
  the report and, on runs invoked with `--alerts`, alerted once per
  position+ex-date on the same email/webhook channels, deduped so a
  re-run never re-fires. Informational only, exits stay mechanical; a
  `--paper-track`-only run records the exposure but sends nothing.)
- v23: ✅ IV rank trend (shipped 2026-11-29: `python screener.py
  --iv-trend` appends an "IV rank trend" section to the daily report —
  the last 14 snapshots per ticker with direction, change, a text
  sparkline, and today's IV ranked inside that window. Descriptive
  only: it never changes the gates or fires an alert. Live smoke
  (seeded 14-day histories): SPY rising 0.14 → 0.21, rank 1.00; AAPL
  falling 0.30 → 0.22, rank 0.00; a flat 14-snapshot window prints
  "no range (flat)", not a fake rank. A real yfinance run the same day
  showed SPY's own history at 2 snapshots — rising, warming up
  (2/10) — and honest warming-up rows for the rest.)
- v24: ✅ IV term structure (shipped 2026-12-01: `python screener.py
  --term-structure` appends an "IV term structure" section — each
  signal's ~30-delta put IV at 30-45 DTE vs the same delta at a longer
  expiry (60-90 DTE by default), with the slope in percent and a
  plain-words reading (front rich / flat / normal upward slope / steep
  upward slope, with a ±2% flat deadband). Descriptive only: it never
  changes the gates or fires an alert; a ticker with no liquid
  ~30-delta put at the long expiry renders "unavailable", never a
  guessed reading.)
- v25: ✅ delta-target sensitivity sweep (shipped 2026-12-03: `python
  backtest.py --delta-sweep` re-runs the CSP simulation once per target
  delta (−0.20 to −0.40) and ranks the targets by model total P&L,
  marking the config default (−0.30) — the same robustness check the
  v5 exit-rule sweep runs on the exits, applied to the strike rule.
  The report prints avg return on risk and the assigned count next to
  total P&L, because a deeper delta collects more premium on more
  cash-secured capital and is assigned more often; the flat-IV model
  understates shallow-delta premiums (real skew lifts far-OTM put
  IV), so the shallow end is the most model-sensitive. Descriptive
  only — it never changes the live −0.30 target.)
- v26: ✅ multi-ticker delta-target comparison (shipped 2026-12-05: `python
  backtest.py --delta-compare --all` runs the v25 sweep per ticker across
  the watchlist and compares where the default ranks on each ticker — how
  often it ranks #1 / top-2, the median default rank, and the median
  best-minus-default P&L / RoR / assigned gaps — to test whether v25's
  SPY #4-of-5 reading generalizes. Only ranks and gaps are compared,
  never absolute P&L across tickers; thin rows (<10 default trades) never
  count toward the summary. Descriptive only — it never changes the live
  −0.30 target.)
- v27: ✅ delta-comparison re-test on an earlier window (shipped 2026-12-08:
  `python backtest.py --delta-compare --all --years 2 --offset-years 2`
  re-runs the same v26 comparison on the 2-year window ending 2 years ago —
  the re-test v26 asked for, same grid, same rule, different period. The
  report records the window; compare its summary against v26's before
  trusting either. Descriptive only — it never changes the live −0.30
  target.)
- v28: ✅ delta comparison across windows (shipped 2026-12-10:
  `python backtest.py --delta-compare --delta-windows 0,2,4 --all
  --years 2` runs the v26 comparison on the recent window plus the
  windows ending 2 and 4 years ago in one command — one fetch per
  ticker, windows sliced from the same series — and aggregates per
  ticker: median default rank/gaps across readable windows, default
  first/top-2 counts, best-delta tally per window. The third window
  v26/v27 left open, counted rather than eyeballed (the v18 move).
  Thin cells never count; offsets spaced closer than --years overlap.
  Descriptive only — it never changes the live −0.30 target.)
- v6: ✅ IV-regime split (shipped 2026-10-24: `python backtest.py --regimes`
  splits each ticker's backtest trades into low/high entry-IV regimes at that
  ticker's median entry IV and reports win rate, P&L, and drawdown per regime
  — descriptive only, since the median is only known after the whole period;
  it is not a live entry filter. On a 2y SPY smoke run the high-IV regime
  won 86% vs 64% low-IV, but with the larger max drawdown — extra premium
  paid for extra risk on that period).
- v29: ✅ transaction-cost sensitivity (shipped 2026-12-12:
  `python backtest.py --cost-sweep --all` re-prices the same trades at
  0–20% of premium slippage per side plus $0.65 commission and solves
  the exact breakeven slippage per ticker. Two-year smoke: only 7 of
  15 tickers break even above the 5% half-spread the live liquidity
  gate allows, 4 have no breakeven (gross P&L already negative), SPY
  breaks even at 1.5% — repo P&L numbers are mid-fill ceilings.
  Descriptive only; no live gate changes.)
- v30: ✅ cost-adjusted structure head-to-head (shipped 2026-12-15:
  `python backtest.py --structure-cost-compare --all` re-prices v20's
  CSP-vs-spread trades under the v29 cost grid charged per leg — the
  spread crosses two bid-ask spreads and pays two commissions per
  side, on gross leg values the simulator now records — and solves
  each structure's breakeven plus the exact flip slippage where the
  gross ranking reverses. Two-year smoke: CSP led gross 12/15, spread
  3/15; at the 5% yardstick CSP led 14/15 (AAPL flipped at 2.5%,
  META at 4.2%, NFLX's spread lead held to 11.0%). Leg-by-leg
  crossing is deliberately pessimistic vs real multi-leg pricing.
  Descriptive only; it picks no structure.)
- v31: ✅ entry-DTE sensitivity sweep (shipped 2026-12-18:
  `python backtest.py --dte-sweep --all` re-runs the CSP simulation
  once per entry DTE across the live 30–45 band (30/35/40/45),
  ranked by total P&L and by annualized return on cash-secured
  capital-days, config default 35 flagged — the exit rules (v5) and
  delta target (v25) had robustness checks, the entry DTE did not.
  Two-year smoke (15 tickers): the P&L and efficiency rankings
  agreed completely on every ticker (one position at a time means
  capital-days barely move across DTEs, so longer-DTE wins are not
  just capital occupation), the long end won most often (45 best on
  7, 40 on 4, 30 on 3, 35 on 1), and the 35 default ranked last on
  5 of 15 — not robust on this period. DTEs at/below the 21-DTE
  manage exit are rejected (the time exit would fire on the first
  mark). Descriptive only; the live 30–45 band and 35 default are
  unchanged, and any change is the owner's call.)
- v32: ✅ entry-DTE sweep re-test on an earlier window (shipped
  2026-12-21: `python backtest.py --dte-sweep --all --years 2
  --offset-years 2` re-runs the v31 sweep on the 2-year window ending
  2 years ago — the v27 move for v31, same grid, same rule, different
  period; the report records the window and says plainly that this
  run IS the re-test. Earlier-window smoke (2022-12-23 to 2024-12-20,
  15 tickers): the v31 long-end pattern did NOT repeat cleanly — best
  was 45 on 6 tickers, the 35 default on 5, 30 on 4, 40 on none; the
  default ranked #1 on 5 and last on 5, and P&L vs efficiency
  rankings fully agreed on only 11 of 15 (v31: all 15). Two windows,
  two different answers: the entry DTE inside the band looks
  period-dependent, not robust — descriptive only, live band and 35
  default unchanged, any change is the owner's call.)
- v33: ✅ entry-DTE sweep across windows (shipped 2026-12-23:
  `python backtest.py --dte-sweep --all --years 2 --dte-windows 0,2,4`
  runs the v31 sweep on three non-overlapping 2-year windows at once
  (one fetch per ticker, windows sliced from one series — the v18/v28
  move for the DTE sweep) and counts the pattern per ticker: default
  rank on P&L and on capital efficiency per window, medians across
  readable windows only (thin cells print, never count), best-DTE
  tallies, P&L-vs-efficiency agreement. Three-window smoke (15
  tickers, 45 readable ticker-windows): every ticker's verdict is
  "mixed" — the 35 default is first in every window on 0 tickers and
  last in every window on 0; median of median default ranks #3.0,
  median P&L gap $+499.42/contract, 45 the most common best (16 of
  45), rankings agreeing in 41 of 45 cells. Three windows settle what
  two suggested: where entries land inside the band is
  period-dependent, not a robust edge either way. Descriptive only;
  live 30–45 band and 35 default unchanged, any change is the
  owner's call.)
- Later, only with explicit approval at each stage: paper-trading broker
  integration. **Live auto-trading is never in scope without the owner's
  explicit go-ahead.**

## License

MIT — see [LICENSE](LICENSE).
