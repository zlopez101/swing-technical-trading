# Luk Lab — research prototype (v0.1)

A daily OHLCV **Luk-inspired** system for screening, portfolio backtesting and research. No live brokerage connection, real trades, recommendations, or guaranteed performance. Start long-only; simulated shorts are optional. Tested on synthetic data, not on real historical markets.

## Quick start (macOS/Linux/Windows, Python 3.10+)

Unzip the folder and enter it.

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell alternative: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v
python luk_lab.py demo --config config.json --out demo
```

The demo generates deliberately artificial price series. The included demo_results comes from the same fixed-seed generator with shorts enabled and default settings. Its metrics are engineering diagnostics, **not historical financial results**.

## Real historical data

Provide a CSV with columns `date,symbol,open,high,low,close,volume`, one row per ticker and trading session. Include the benchmark SPY (optional for simple comparison; required if market filter enabled). Supply at least 100 pre-test sessions for indicator warmup. Use consistent corporate-action handling, and include delisted symbols and delisting returns/exit information. The engine rejects missing bars for held positions instead of fabricating a sale; for production, supply a point-in-time security master, official terminal events and an exchange calendar. Missing ticker bars when not held can still bias cross-sectional ranks. It assumes a common daily trading calendar.

Optional convenience downloader (unofficial Yahoo Finance interface; local internet required; no execution-quality price, completeness, or point-in-time guarantee):

```bash
python -m pip install yfinance
python download_prices.py --tickers "SPY,AAPL,MSFT,NVDA,AMD,AMZN,TSLA,META,GOOG,AVGO,INTC,ORCL" --start 2015-01-01 --end 2026-01-01 --out prices.csv
python luk_lab.py backtest --data prices.csv --config config.json --start 2016-01-01 --end 2022-12-31 --out train
python luk_lab.py backtest --data prices.csv --config config.json --start 2023-01-01 --end 2025-12-31 --out holdout
python luk_lab.py scan --data prices.csv --config config.json --out scan
```

This hand-selected example universe has severe survivorship/selection bias; do not use it to infer real results or choose parameters. Adjusted OHLC and historical volume may differ in corporate-action treatment by provider; dividends, delisting payouts, symbol changes and split-safe live sizing need separate validation. The optional downloader has not been tested in this restricted-network environment. Prefer a licensed point-in-time data source for meaningful tests. A current ticker list cannot reconstruct a past universe.

## Rule provenance

**Published general ideas:** Martin Luk describes pullbacks to moving averages/support confluence, anchored VWAP, shorting failed bounces and stretched reversals, tight stops, reducing portfolio risk per trade to 0.3%, and increasing size more slowly than equity. He's discretionary and often trades intraday; daily bars do not reconstruct his execution. His FAQ also discusses stops tighter than 1.5%, so the tweet's 1.5–5% range is not a universal rule.

- Martin Luk FAQ: https://martinluk.com/faq/
- TraderLion interview (Dec 20, 2026): https://www.youtube.com/watch?v=-XRflzsd2H0
- SEC Investor Bulletin on stops and price gaps: https://www.investor.gov/introduction-investing/general-resources/news-alerts/alerts-bulletins/investor-bulletins-15

**Rules implemented from the supplied tweet (not independently verified as universal):** 0.3% of equity planned risk per trade; 35% maximum position; 1.5–5% stop; upper stop distance half average daily range.

**Research assumptions chosen for this implementation, not attributed to Luk:**

| Component | Default rule |
|---|---|
| Tradable names | Price >= $5; prior 20-day average dollar volume >= $5M; adequate momentum history |
| Momentum | Rank 63-session return among eligible names on each date; top 20% and positive for longs |
| Long trend | 9 EMA > 21 EMA > 50 EMA; 21 EMA rising versus three sessions prior |
| Long entry proxy | Green daily candle; low within ±1.5% of at least one supported level and close at/above it |
| Short trend (opt-in) | Bottom 20% with negative momentum; inverse EMA alignment + red daily rejection candle |
| Climax short (opt-in) | Prior 20-session gain >= 50%; prior close >=15% above 21 EMA; red candle closes below preceding low |
| AVWAP anchor proxy | Last 20-day closing breakout on volume >=1.5× prior 20-day average; typical price × daily volume since that event |
| Stop | Signal candle low/high with 0.2% buffer; post-gap distance widened to >=1.5% or rejected if > min(5%, 0.5 × ADR); ADR = mean (high−low)/open over 20 prior days |
| Entry | Signal at daily close; next session's open + directional slippage; skip gaps >3% absolute or open through structural stop |
| Sizing | Integer shares from min(per-trade risk budget / estimated per-share stop loss including costs, 35% notional cap, remaining gross capacity); floor |
| Size increase | Risk-sizing equity capped at prior month-end equity until next month; declines applied immediately |
| Portfolio | Max five positions, max 100% gross at entry, combined planned open risk cap 1.5%, no intentional leverage or pyramiding |
| Exit | Stop intraday; if open gaps through stop use open rather than stop; otherwise close across 21 EMA or 60 sessions triggers next open exit; liquidate at final test close |
| Costs | 5 bps directional slippage and 1 bp fee per fill; 5% annual short borrowing (illustrative only) |
| Market filter (opt-in) | Benchmark close >/< 50 EMA for long/ordinary short respectively; parabolic shorts exempt |
| Signal ranking | Momentum percentile for pullbacks; climax shorts first, then strongest absolute move; alphabetic tie-break |
| Benchmark | SPY buy-and-hold price proxy starting first evaluation open; no benchmark trading costs; adjusted series may include dividend effects |

Daily-bar fills cannot model intraday order placement, order book liquidity, limit-up/down, halts, locate availability, recalls, actual borrow rates or event risk. A stop is not a guaranteed execution price. Positions may exceed caps after adverse price movements. Shorting can incur losses larger than the initial investment, and the simulated 100% gross entry cap is not a broker margin model. The simulator does not enforce maintenance margin, corporate actions, trading restrictions, or bankruptcy/delisting settlement. It does not model Luk's intraday entries, add-ons, partial exits, withdrawal policy or unusually leveraged positions.

## Outputs

- `watchlist.csv`: next-session research candidates, side, setup, reference and indicative stop, ranking, indicative share count and budget. Sizing is a standalone estimate using configured starting equity; it does **not** account for existing positions. Recompute at actual opening price and portfolio exposure; never treat as an order.
- `trades.csv`: executed simulated trades, entries, stops, fills, risk, P&L, R multiple, borrow costs and exit reason.
- `equity.csv`: daily marked equity, cash, positions, gross exposure, comparator.
- `equity.png`: equity and drawdown plots.
- `metrics.json`: return, CAGR, drawdown, trade count, win rate, average win/loss, R expectancy, profit factor, losing streak, rough Sharpe (zero risk-free rate), benchmark return.
- `skipped.csv`: rejected signals and reason.
- `config_used.json`: settings.
- `sensitivity.csv`: optional exploratory grid when using `--grid` (risk, EMA exits, momentum quantiles; may take time).

## Before considering an actual deployment

1. Obtain reliable daily and minute-bar data including delisted names, point-in-time eligibility, corporate actions, and borrow data.
2. Pre-register the rules and use 2016–2022 for development, 2023–2025 as untouched holdout, or use rolling walk-forward testing. Do not optimize on the holdout.
3. Compare with SPY and simpler momentum strategies at matched exposure/risk. Stress costs, overnight gaps, missing data, and different market regimes.
4. Study trade-level R distribution, concentration in top winners, tail losses, equity volatility, and stability.
5. Add intraday confirmation, broker paper-account adapter, persistent positions/fills, reconciliation, order idempotency, availability checks and hard kill switch. Paper trade and compare modeled vs observed fills before any real-money decision.

This is version 0.1, an executable hypothesis, not a reproduction of Martin Luk's track record.
