# Luk Lab v0.4 — Alpaca research edition

Educational research and supervised **paper trading only**. The adapter fixes the brokerage host to paper-api.alpaca.markets; there is no live-trading switch. Zero real money orders and zero brokerage calls were made during development.

## macOS HTTPS troubleshooting

After pulling updates run `python -m pip install -r requirements.txt` in the active
virtual environment. The Alpaca adapter uses verified HTTPS with the default
trust store supplemented by certifi's certificate bundle. Explicit
`SSL_CERT_FILE` or `SSL_CERT_DIR` settings are respected instead; check that
they refer to valid CA certificates if connection errors persist. The adapter
now distinguishes certificate, TLS, DNS, timeout and connection failures
without logging credentials or raw proxy messages. It never disables TLS
verification or retries order submissions automatically.

## v0.4 — fixed hypotheses from the 2022 pilot

The v0.3 defaults remain in force: long-only, next daily open, 0.3% risk per trade,
1.5% aggregate risk cap, 21 EMA exit, no trailing stop, all regimes, original momentum
ranking. The following are **research experiments**, not verified rules of Martin Luk.
No new paper order behavior is deployed. No API credentials or minute bars are needed
for these daily experiments.

### Run the prespecified comparison

```powershell
python -m unittest -v
python luk_lab.py backtest --data data/pilot_research.csv --config config.json --start 2022-01-01 --end 2022-12-31 --out out/v4_pilot --compare-v4
Import-Csv out/v4_pilot/v4_comparison.csv | Format-Table mode,total_return,trades,win_rate,profit_factor,expectancy_r,max_drawdown,aggregate_risk_rejections
```

The 13 fixed modes are baseline; bull-only, neutral-only, bear-only (long entries
in bear sessions), and non-bearish; entry-risk and dual-risk; relative-strength,
composite ranking, and contraction (one factor each); bull + entry-risk and
non-bearish + entry-risk; and the full combined hypothesis (non-bearish + entry-risk
+ relative strength + composite ranking + contraction). The suite is long-only,
daily, no trailing, and rejects enabling the legacy market filter. Each mode uses
the provided config's unchanged per-trade risk, gross exposure, position count,
position cap, momentum threshold, costs and exit EMA. The main report is the
specified config; mode-level results and exact configs are under
`out/v4_pilot/v4_modes/<mode>/`. The mode comparison evaluates three fixed
horizons and one threshold, not an optimizer; it can take time for wide universes.
The old `--compare-modes` remains available for v0.3 comparisons.

### 1. Portfolio risk methods

- `--portfolio-risk-mode mark_to_stop` (default): existing share quantity times
  the positive side-adjusted current price-to-active-stop distance, summed without
  netting. This retains the 1.5% equity-based cap.
- `--portfolio-risk-mode entry_to_stop`: same 1.5% cap for remaining positive
  entry-to-active-stop distance, without a mark-to-stop cap. It permits more
  current equity giveback; it is not a risk-free increase in capacity.
- `--portfolio-risk-mode dual --equity-risk-cap 0.03`: same 1.5% entry-risk cap
  plus a separate 3% mark-to-stop cap. The 3% value is a prespecified exploratory
  assumption (not a documented Luk rule).
- Existing position risks are price-distance measures (not guarantees of fills);
  new trade budgets still include modeled stop slippage and round-trip fees.
  Per-position giveback = max(0, mark risk minus entry risk); it is the portion of
  stop-distance risk attributable to open gains, not the full unrealized P&L.
  Caps constrain **new entries**, not subsequent price drift; no forced reduction
  is made when existing positions grow beyond a cap. Overnight gaps, borrow costs
  and slippage may exceed any estimate. Gross, cash, per-position and per-trade
  constraints remain in force. Risk reports include both risk measures, giveback,
  and the binding caps; the equity report records closing risk exposure.

### 2. Relative strength and ranking

`--relative-strength aligned` requires the stock to outperform SPY on at least
two of three completed 20-, 63- and 126-session relative price-return horizons
(underperformance for a trend short). Relative return is
(stock close / earlier stock close) / (SPY close / earlier SPY close) - 1.
All three horizons must have matching benchmark and stock lookback dates; missing
history is not imputed. Include SPY and at least 126 prior sessions of warmup.
`--ranking composite` changes priority, not the momentum eligibility rule:
40% directional momentum percentile, 40% directional mean percentile rank of
the three relative returns among eligible symbols, 20% stop efficiency
(1 - signal-stop distance / permitted ADR-limited stop distance).
If relative rank is missing, that component is .5 (neutral) so ranking alone
does not exclude newer names; alphabetical tie-breaking remains deterministic.
These look backward only as of the signal close; entries still occur at the next
open. Trend research filters/rank do not modify the separate climax-short setup.

### 3. Volatility contraction and regimes

`--contraction range_ratio --contraction-threshold 0.8` requires the mean
(high-low)/open range of the last five completed sessions (including signal day)
to be at most 80% of the mean range of the preceding 20 nonoverlapping sessions.
This is a range-contraction proxy, not an earnings, catalyst, or volume filter.

`--regime non_bearish` permits only new longs in bull or neutral regimes, rejects
unknown regimes, and does not force exits when a regime changes. The previous
bull/neutral/bear/directional/all controls remain. Standalone flags can be combined:

```powershell
python luk_lab.py backtest --data data/pilot_research.csv --config config.json --start 2022-01-01 --end 2022-12-31 --out out/v4_dual --portfolio-risk-mode dual --regime non_bearish
```

### 4. Diagnostics and limitations

- `v4_comparison.csv`: comparable performance, exposure, risk-cap rejections,
  winner concentration, and bootstrap ranges for each mode.
- `trade_contribution.csv`: gross-profit share, contribution to return, and
  return/profit factor with that trade's P&L removed. This is arithmetic, not a
  new portfolio simulation; other trades and sizing would change.
- `metrics.json`: top-one/top-three gross profit shares, performance without
  the biggest winner, and deterministic 95% percentile bootstrap intervals
  (2,000 resamples, 20-session circular blocks, seed 42). Resample session-level
  returns and exit-day R sums/counts jointly by block to retain some temporal
  and same-exit-day dependence. Blocks do not reproduce whole trades across
  boundaries, selection or execution; intervals are exploratory, not future
  return guarantees. No intervals for fewer than 40 sessions; empty exit
  samples are omitted from expectancy intervals and the valid count is reported.
- `signal_filtered.csv` and `signal_filter_summary.csv`: first recorded
  regime/relative-strength/contraction gate rejection, separate from existing
  next-open execution skips. The regime gate runs before the signal stop check;
  filter counts are therefore not all otherwise-executable trades.
- `trades.csv` stores signal ranking score, relative returns and contraction
  ratio; `risk_diagnostics.csv` reports both risk measures and cap bindings.
- Current universe selection still has survivorship bias, ETF/instrument
  classification limitations, and incomplete historical membership. The 2022
  pilot is an inspected development period. Do not select thresholds on the
  future holdout. Freeze comparison modes and settings, extend identical pilot
  symbols with at least 126 sessions of warmup, and run 2023–2025 once before
  interpreting or adjusting the hypotheses. A broader current snapshot is a
  robustness study, not a replacement for point-in-time data with delistings.

The new risk, ranking and contraction settings are backtest-only (paper preview
and submission explicitly reject them); v0.3 hybrid intraday remains available,
but these candidate-quality experiments are daily-only. Nothing here places
orders. These tests use synthetic data locally; actual pilot results must be
generated from your existing Alpaca dataset.

## v0.3 — investigate the 2022 pilot

The four v0.3 changes are research/backtest features. Default config retains the v0.2 daily-open model, fixed stop, and all regimes so existing commands remain comparable. New outputs are additive.

### 1. Run the same pilot with risk diagnostics

```powershell
python luk_lab.py backtest --data data/pilot_research.csv --config config.json --start 2022-01-01 --end 2022-12-31 --out out/v3_baseline
Import-Csv out/v3_baseline/skip_summary.csv | Format-Table
```

- `skip_summary.csv`: original reason plus precise detail and count. Existing reason names remain compatible with earlier PowerShell groupings.
- `risk_diagnostics.csv`: every sizing decision that reaches the risk calculation, including entry/stop, equity, gross room, free cash, risk per share, aggregate mark-to-stop risk, each independent whole-share limit, binding constraints, and outcome. Multiple equal binding constraints are separated by semicolons. A zero cap can mean remaining room is nonzero but insufficient for one share.
- `skipped.csv`: extra details for invalid stops, entry gaps, risk and cash limits, missing/incomplete intraday data, and lack of confirmation. Stop diagnostics distinguish structural stop through entry, stop too wide, and minimum stop exceeding the ADR cap.
- `equity.csv`: end-of-session mark-to-stop risk and market regime, in addition to original fields. No risk cap has been increased by default.

### 2. Test trailing protective stops independently

```powershell
python luk_lab.py backtest --data data/pilot_research.csv --config config.json --start 2022-01-01 --end 2022-12-31 --out out/v3_daily_modes --compare-modes
```

The default comparison includes daily baseline, trailing only, directional regime filter only, and trailing plus directional filter. The comparison uses the provided config's risk, momentum, exit EMA, universe, and legacy market filter for all runs. Default trailing mode in this comparison is `r_multiple` (activate at 2 initial price-R, trail 3 price-R behind best favorable daily close, with a break-even price floor). Custom controls:

```powershell
python luk_lab.py backtest --data data/pilot_research.csv --config config.json --start 2022-01-01 --end 2022-12-31 --out out/v3_trailing --trailing-mode r_multiple --trail-activate-r 2 --trail-distance-r 3
```

Alternatively use `--trailing-mode breakeven` to ratchet once to entry price after activation. The stop never moves in the risk-increasing direction. Trailing is based on **completed session closes**, effective the next session; no intraday hindsight from using today's high to update a stop hit by today's low. Original stop and planned dollar risk are preserved in trade P&L/R accounting. Breakeven refers to entry **price**, not net breakeven after friction or gaps. A new trailing stop may be skipped if its proposed value is on the wrong side of the close.

### 3. Download targeted 5-minute SIP bars

Re-use the exact daily Alpaca CSV and its accompanying `.json` manifest, which record original source and SHA-256. No need to download five-minute history for the entire 2,000-symbol pilot.

```powershell
python intraday_data.py --daily data/pilot_research.csv --config config.json --start 2022-01-01 --end 2022-12-31 --out data/pilot_5min.csv
```

The downloader computes each session's previous-close candidates, over-fetching down to the 70th momentum percentile by default (configurable with `--momentum-floor`). Add `--shorts` to both download and backtest for simulated short candidates. Request paginated split-adjusted SIP 5-minute bars for only those symbol/session pairs. Alpaca keys must be set locally. It uses the exchange calendar, handles early closes, and requires exact, regular-session 5-minute grids: incomplete candidate sessions are reported and rejected, not imputed. A CSV and manifest record coverage and pin the daily dataset hash. Missing bars can arise from sparse trading as well as provider gaps; review coverage to avoid selection bias. No future test data is used to build a past signal.

```powershell
python luk_lab.py backtest --data data/pilot_research.csv --intraday data/pilot_5min.csv --config config.json --start 2022-01-01 --end 2022-12-31 --out out/v3_intraday --compare-modes
Import-Csv out/v3_intraday/mode_comparison.csv | Format-Table mode,total_return,trades,win_rate,profit_factor,expectancy_r,missing_intraday
```

**Intraday entry hypothesis (not a documented Luk rule):** from the prior-day fixed support (closest qualifying EMA9/21 or AVWAP; climax short uses prior signal close), wait for a completed five-minute candle whose range touches within 0.5% of support. A subsequent completed candle must close beyond its predecessor's high (long) or low (short), be directionally colored, and reclaim the support/resistance. Enter at the **following bar's open** with normal slippage, within the first 120 minutes, subject to stop/ADR and gap checks. Structural stop is the observed extreme from touch through confirmation, with buffer. No reattempt after first trigger. No entry if no confirmation. New entrants and holdings with complete downloaded bars replay in timestamp order; exits from future bars cannot free capacity early. Daily low/high before an intraday entry cannot stop it out.

**Hybrid simulation limitation:** candidate-targeted downloads don't guarantee full 5-minute history on every later holding day. For holdings without complete bars, the daily exit model remains in effect: known daily open for marking during entry decisions, opening gap or pending exit at open, daily range stop assessed after intraday replay. Held names with complete regular-session bars use their actual five-minute marks and stop replay. Daily feature values still come from the original provider daily bars, whose aggregation may differ from the regular-session minute bars. Fallback holding sessions, missing candidate data, and no-confirmation skips are reported. Do not treat a hybrid backtest as fully intraday-validated; compare coverage and consider additional holding-session data before drawing strong conclusions. Market fills, halts, spreads, borrow and intrabar gap/slippage remain modeled, not measured.

The mode comparison with `--intraday` adds confirmed entry only, confirmed entry + trailing, confirmed entry + directional regime, and all three. It is exploratory and can take longer on a broad universe. Mode rows report missing intraday and no-confirmation counts; a daily mode can trade names with no complete minute data, so comparisons can mix execution changes and coverage effects.

### 4. Separate market regimes

Regime is determined from SPY's completed prior-session close relative to its 50-day EMA: above by >1% = bull, below by >1% = bear, within ±1% = neutral, warmup/missing = unknown. The band is configurable. Reports and trade entry tags use the previously known label, never use today's closing price to select today's entries.

```powershell
Import-Csv out/v3_baseline/regime_summary.csv | Format-Table
Import-Csv out/v3_baseline/trade_regime_summary.csv | Format-Table
python luk_lab.py backtest --data data/pilot_research.csv --config config.json --start 2022-01-01 --end 2022-12-31 --out out/v3_directional --regime directional
```

Available filters: `all`, `bull_only`, `bear_only`, `neutral_only`, `directional` (longs in bull, shorts in bear; no entries with unknown/neutral labels). The original `use_market_filter` remains independently supported for backward compatibility; leave it false to isolate the new filter. Market regime reports show daily P&L/exposure and trade P&L by entry regime. Compounded session returns group nonconsecutive sessions for attribution; they are not independent regime-filtered portfolio backtests.

Regression: original v0.2 tests and v0.3 tests cover baseline arithmetic, individual caps, stop timing/ratchet, long/short confirmation, complete bar coverage, no pre-entry stops, same-bar post-entry stops and prior-day regime labels. The original synthetic regression matches the saved baseline equity, trades, and skip reason columns. These are engineering checks, not evidence of profitability. **No real historical 5-minute downloads or broker tests were performed here.** Run the new commands on your own machine. Paper order execution is unchanged; new trailing/5-minute logic is not deployed to the broker. For unbiased validation, treat the previously inspected 2022 run as development and set aside an untouched period.

---

## 1. Sources and data architecture

- **Historical / daily screening:** Alpaca Market Data v2, explicitly `feed=sip`, `timeframe=1Day`, `adjustment=split`. Request fully completed New York calendar days (at least 16 minutes after midnight), not today's partial daily bar. Since 2016 according to Alpaca's published plan table. Free Basic historical consolidated data requires the historical end to be >=15 minutes old and the account to have the appropriate entitlement. Paper-only account entitlement can differ; on an authorization error, stop and confirm your subscription. No silent fallback from SIP to IEX.
- **Real-time paper entry pricing:** IEX top-of-book quotes by default. This is one venue, not consolidated NBBO. Optional `--quote-feed sip` requires the appropriate subscription. Alpaca's paper fill simulation uses NBBO and does not reproduce all live-market frictions.
- **Calendar, assets, account, positions and orders:** Alpaca paper trading REST API. Current asset snapshot is only appropriate for present-day screening.
- **Storage:** validated OHLCV CSV plus separate provenance JSON, with SHA-256, feed, adjustment, dates, missing symbols/sessions, and coverage. Each download writes a complete rolling window (default 365 calendar days), not a scalable incremental data lake. Retain dated snapshots if you need reproducibility. For a full-market pipeline, partition Parquet by date/feed, preserve raw responses/revisions, and introduce an exchange-session-aware incremental ingestion job.
- **AVWAP:** cumulative volume-weighted bar VWAP since an algorithmic anchor if provider VWAP is present; otherwise daily typical-price approximation. Anchor is a testable proxy, not Luk's exact discretionary method.
- **Research bias:** a snapshot of today's tradable symbols is NOT a point-in-time historical security master. Survivorship, delisting returns, ticker reuse, retroactive adjustments, IPOs and historical membership are not solved. A provider such as Norgate Data can supply historical constituent and delisted security data, but this package does not include an automated Norgate integration or per-date universe membership. Real validation requires those additions. Also, daily bars have provider-specific trade-session and sale-condition rules; the daily simulator's open/close and stop approximations are not exact regular-hours minute-bar executions.

Official references:
- https://docs.alpaca.markets/us/v1.4.2/docs/about-market-data-api
- https://docs.alpaca.markets/us/docs/market-data-faq
- https://docs.alpaca.markets/us/reference/stockbars
- https://docs.alpaca.markets/us/docs/orders-at-alpaca
- https://docs.alpaca.markets/us/docs/paper-trading
- https://norgatedata.com/accessibility.php

## 2. Install and configure

Python 3.10+ (macOS, Linux, Windows).

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v
```

Create a **dedicated paper trading account** at https://app.alpaca.markets/ and generate its paper key pair. Never paste keys into ChatGPT or into files that will be shared or committed.

Set environment variables privately in your local shell / password manager (macOS example, input hidden):

```bash
read -rs 'APCA_API_KEY_ID?Paper key ID: '; echo
read -rs 'APCA_API_SECRET_KEY?Paper secret: '; echo
export APCA_API_KEY_ID APCA_API_SECRET_KEY
```

The exact prompt syntax above is for macOS zsh. In Bash, use `read -rsp 'Paper key ID: ' APCA_API_KEY_ID; echo` and likewise for the secret. The Python process uses these environment variables; it does not automatically source a .env file. Use a local secure environment configuration for a scheduler.

## 3. Download real historical data and backtest

```bash
# Small example universe just to verify credentials and plumbing.
python alpaca_workflow.py download --symbols-file sample_universe.txt --start 2016-01-01 --end 2025-12-31 --out data/research.csv
# Alpaca historical coverage begins in 2016. Use a 2017 evaluation start for warmup.
python luk_lab.py backtest --data data/research.csv --config config.json --start 2017-01-01 --end 2022-12-31 --out out/train
python luk_lab.py backtest --data data/research.csv --config config.json --start 2023-01-01 --end 2025-12-31 --out out/holdout
# Optional simulated short setups, with model borrow costs (not live availability):
python luk_lab.py backtest --data data/research.csv --config config.json --shorts --start 2023-01-01 --end 2025-12-31 --out out/research_shorts
```

**Do not interpret the sample as a reliable strategy backtest.** It is a hand-selected fixed universe, includes ETFs, and suffers major historical selection bias. Use pre-registered development/holdout windows, dated eligibility, delisting/corporate-action handling and independently validated price data. If the downloader flags missing dates or symbols, review the manifest before using the CSV. The backtester rejects missing bars when a position is held rather than inventing a delisting price.

## 4. Refresh universe and daily scan

```bash
# Save current active exchange-listed assets (may include ETFs, funds, ADRs,
# warrants or other instruments; check classification).
python alpaca_workflow.py universe --out data/universe.txt

# Start with the sample or a curated liquid universe; full universe is larger.
# No --start needed: rolls back 365 calendar days. End defaults to prior exchange session.
python alpaca_workflow.py download --symbols-file sample_universe.txt --out data/daily.csv
python alpaca_workflow.py scan --data data/daily.csv --config config.json --out out/scan
```

To try the full present-day universe, substitute `data/universe.txt` and add `--universe-kind current_snapshot`. Inspect the manifest; the scanner requires at least 90% coverage on the precise most recent session and no entire missing market sessions. That threshold is a prototype assumption and does not establish point-in-time completeness. If provider access denies SIP, do not switch to IEX and treat it as consolidated data. To evaluate connectivity with IEX use `--feed iex`: offline screening is possible but the paper entry module refuses IEX signal bars.

Run the refresh before the US regular market opens (e.g. 8:30 a.m. New York / 7:30 a.m. Houston on weekdays), after prior-day bars have finalized. Use the exchange calendar; holidays do not create trades. There is no installed scheduled job. The daily scanner writes candidate signals to `watchlist.csv`.

## 5. Paper entry preview and supervised submission

Use a fresh dedicated paper account (no manual orders/other strategies). Set `initial_equity` in config to the maximum research allocation, default $20,000. The broker account may have a different simulated equity; allocation is conservatively capped at the lower value. The backtest's monthly size-up model is not reproduced in the paper entry module (fixed allocation cap instead). Paper orders are long-only; the backtest still supports shorts.

Run during the first 5–120 minutes of a regular session, e.g. 9:35 a.m. ET / 8:35 a.m. CT:

```bash
# Read-only preview, uses latest quote and broker account state.
python alpaca_workflow.py paper --data data/daily.csv --config config.json --out out/paper

# Only after reviewing plan.json; explicit simulated order permission.
# This can submit up to one paper entry and re-computes the plan before sending.
python alpaca_workflow.py paper --data data/daily.csv --config config.json --out out/paper --submit --confirm PAPER_ONLY --max-orders 1

# Read-only reconciliation and discretionary EMA exit review.
python alpaca_workflow.py audit --data data/daily.csv --config config.json --out out/audit
```

The second command is **not a replay of the preview**: it re-reads quotes/risk and can select a different candidate as the market changes. Check the new plan and monitor the broker dashboard. Only use with a paper account. Preview mode places no order.

### Guardrails

- Fresh real-time quote (<=30 seconds), maximum 0.5% bid/ask spread, next-session entry gap check. Reject if rounded stop exceeds risk distance.
- Current broker account and positions checked against 0.3% planned per-trade risk, 1.5% modeled aggregate stop risk, 35% notional cap, 100% gross cap, whole-share quantities, available cash and max five positions. Require active existing protective sell stops. Approximate account risk is not atomic with order submission; dedicated account and no other order submitters are required.
- Marketable limit order, one-triggers-other (OTO) protective **stop** order. The limit bounds the entry fill, but not the protective stop fill. Only regular hours; GTC stop can persist across days. Alpaca may activate the protective leg only after full entry execution; partial fills can be unprotected. Do not leave this workflow unattended. It attempts to cancel a zero-fill GTC entry after the wait; races and partial fills require manual review. An active stop does not guarantee price or execution.
- Stable client order ID for each symbol/session; no blind retry of POST; lookup after ambiguous responses. Durable journal, exclusive local lock and persistent HALT.json written before mutation. If halt exists or journal has unresolved intent, do not delete it until you manually reconcile broker status and protection. The lock applies only to one directory/computer, not a distributed system.
- Stop verification through order lookup; unknown orders or insufficient stop coverage halt additional entries. Broker order restrictions can change, and live API access has not been tested. No autonomous short execution, no pyramiding, no automatic sell-on-EMA or time exit, no dynamic stop replacement, no portfolio close-all, no stream-based supervision or distributed reconciliation. Audit flags EMA exits for human handling; review age/time exits in the dashboard as well. A human must actively supervise open orders and exposures.

## 6. Outputs and validation

- `data/*.csv.json`: data coverage and provenance
- `out/scan/watchlist.csv`: qualifying research signals (no orders)
- `out/paper/plan.json`: preview and risk checks
- `out/paper/journal.jsonl`: intended paper submissions and outcomes
- `out/paper/HALT.json`: fail-closed marker for unresolved order states
- `out/audit/audit.json`: broker position/stop coverage and EMA exit review
- Backtest results: trade ledger, modeled equity curve, drawdown, metrics, skips and parameters

Run `python -m unittest -v` to test the strategy and mocked Alpaca responses. The included tests check data pagination, exact-day selection, manifest tampering, host restrictions, risk sizing, stale quotes, pending orders, partial fills, cancellation uncertainty, idempotency and stop coverage. They do not prove the strategy works or that Alpaca will accept all order payloads. No actual data or keys were available during development.

See STRATEGY.md for the v0.1 strategy details; this v0.2 README supersedes the original workflow and AVWAP description.
