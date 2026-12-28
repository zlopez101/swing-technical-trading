# Luk Lab v0.2 — Alpaca edition

Educational research and supervised **paper trading only**. The adapter fixes the brokerage host to paper-api.alpaca.markets; there is no live-trading switch. Zero real money orders and zero brokerage calls were made during development.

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
