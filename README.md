# Yahoo Finance Stage 2 Screener

This command-line screener automates the eight technical Trend Template checks,
then evaluates available Yahoo Finance fundamental triggers for technical
passers.

## What It Checks

The technical gate requires all of the following:

1. Price above the 150-day and 200-day simple moving averages.
2. MA150 above MA200.
3. MA200 above its value 21 trading sessions ago.
4. MA50 above MA150 and MA200.
5. Price above MA50.
6. Price at least 25% above the 52-week low.
7. Price no more than 25% below the 52-week high.
8. Relative-strength proxy rank of at least 70.

The RS value is a percentile rank of each stock's adjusted 12-month return
within the supplied ticker universe. It is not IBD's proprietary RS Rating.
A broad, survivorship-bias-aware universe produces a more meaningful rank than
a short watchlist.

For technical passers, the fundamental score awards one point each for:

- accelerating sequential quarterly net income;
- accelerating sequential quarterly revenue;
- expanding sequential net profit margin;
- a positive latest EPS surprise;
- rising current-quarter EPS estimates or net upward revisions over 30 days.

Yahoo's fundamental and analyst coverage is not complete. A fundamental pass
requires at least three available checks and at least three positive checks.
P/E is intentionally not part of the screen.

## Setup

```powershell
python -m pip install -r requirements.txt
```

The included `tickers.txt` contains the normal-equity (`EQ`) symbols from NSE's
official equity master, converted to Yahoo's `.NS` format. The downloaded source
is retained as `nse_equity_master.csv`.

Put one Yahoo symbol per line in `tickers.txt`. Examples:

```text
AAPL
RELIANCE.NS
TCS.NS
500325.BO
```

## Run

```powershell
python stock_screener.py
```

The full audit is written to `screening_results.csv`, including each Boolean
technical check and failure reasons. Yahoo's SQLite metadata is stored in the
workspace-local `.yfinance-cache` directory by default.

The full NSE universe can take several minutes and Yahoo may occasionally
throttle individual symbols. A technical-only run avoids the slower
per-company fundamental requests.


Technical Screening:
  → Download 18 months of adjusted prices
  → Calculate MA50, MA150 and MA200
  → Calculate 52-week high and low
  → Rank 12-month relative strength
  → Apply all eight trend criteria
  → Save screening_results.csv

Fundamental Screening:
  → Select technical_pass=True
  → Retrieve Yahoo quarterly statements and analyst data
  → Evaluate five fundamental conditions
  → Require at least 3/5
  → Set final_pass=True
  → Update screening_results.csv

Pattern Screening:
  → Select final_pass=True
  → Download one year of OHLCV
  → Detect VCP
  → Detect 3-C
  → Detect Double Bottom
  → Detect Power Play
  → Save pattern_results.csv

User-provided ticker
  → Download long-term OHLCV
  → Calculate moving averages
  → Scan historical 120-session windows
  → Mark historical pattern candidates
  → Evaluate the current setup
  → Read RS and fundamentals from screening_results.csv
  → Save chart under charts/
  → Optionally display the chart

Useful variants:

```powershell
# Recommended two-step workflow for a large universe:
# 1. Download prices and save the technical screen
python stock_screener.py --technical-only

# 2. Reuse the CSV and fetch fundamentals only for technical passers
python stock_screener.py --fundamentals-only

# 3. Analyze chart patterns only for combined Phase 1 passers
python stock_screener.py --patterns-only

# Use roughly five months for the rising-MA200 test
python stock_screener.py --ma200-lookback 105

# Fast price-only run over another universe
python stock_screener.py --tickers nse500.txt --technical-only --output nse500.csv
```

`--fundamentals-only` reads the file specified by `--output` (default:
`screening_results.csv`), verifies that it contains technical results, and
applies the combined technical-and-fundamental gate. It does not download price
history again. Use `--require-fundamentals` only when you want both phases in a
single fresh run.

`--patterns-only` reads the same Phase 1 CSV, selects `final_pass=True` rows
(falling back to `technical_pass=True` if no final column exists), downloads
one year of OHLCV only for those stocks, and writes `pattern_results.csv`.
It flags conservative heuristic candidates for VCP, 3-C, double bottom, and
power play. These are chart-review candidates, not definitive pattern labels.

## Long-Term Chart

Use the separate chart tool to download and plot at least six years of one
stock. It marks spaced historical heuristic detections and reports whether the
latest setup is currently special:

```powershell
python stock_chart.py KTKBANK.NS
python stock_chart.py SONACOMS.NS --years 10 --show
```

Without a ticker argument, the tool prompts for one. PNG files are saved under
`charts/` by default. The shaded area is the latest 120-session pattern window;
the complete chart remains visible for long-term context.

## Practical Limits

`yfinance` is an unofficial client for Yahoo's public interfaces and is
intended for research/personal use. Yahoo can omit fields, throttle requests,
or change responses. Treat results as a candidate list to verify against
company filings, not as an order-generation system or investment advice.
