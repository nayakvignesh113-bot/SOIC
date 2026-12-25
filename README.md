# Daily NSE stock scans (SOIC StockScans equivalent + 7-NEW scan)

Runs every **weekday (Mon–Fri) at 18:47 IST** (GitHub may start it late) on GitHub Actions (free), scans every NSE-listed stock, and posts the
result as a GitHub issue, which GitHub emails to you. Reports are kept in `reports/`, one `.md` and one `.xlsx`
per day (Excel files older than 30 days are pruned, except Fridays).

## What it runs
- **41 scans mirroring stockscans.in/scans** in five groups: Technical 20, Fundamental 8, Holdings 5, Relative Performance 4, Results Tracker 4.
  The `fidelity` column in the Summary sheet marks how close each rule is to SOIC's:
  - `published`: SOIC's published thresholds (15 scans)
  - `partial`: SOIC's named indicators, with our thresholds (10)
  - `ours`: SOIC gives only a one-line description, so the rule is our own reading (16)
- **Market dashboard**: Nifty 500 vs 50/200-DMA, distribution days, breadth, new highs vs lows, and an industry trend table (equal-weight returns, % above 50-DMA, median profit growth).
- **7-NEW composite**: N1–N6 scored per stock, with N7 (market) as the gate.
- **Day-over-day**: 🆕 marks stocks that entered a scan since the previous scan.

- **Track record**: what each scan's picks did next (see below).

## Track record
Every run logs the stocks that entered each scan and works out what earlier ones did since. Code and settings: `outcomes.py`.
- **Signal**: a stock entering a scan it had not been in for 21 sessions. Stocks already in a scan on the first tracked day are not counted.
- **Entry**: the first open after the report came out. Reports up to 24 Dec 2026 were built on closes a session
  old; their entries are still prices you could have paid. A stock locked at its upper circuit all that day counts as unbuyable.
- **Outcome**: return after 5, 21, 63 and 126 sessions, minus the average return of every stock the scans could have picked that
  day (same price and liquidity floor), minus an assumed 0.5% for costs. Taxes are not included.
- **Hit rate**: share of signals that beat the median stock. A coin toss scores 50%.
- **Verdict**: needs 30 finished signals over 8 separate stretches of time, each one horizon long. That is about 2 months of
  signals for the 5-session horizon and 8 for the 21-session one. With about 50 scans tested at once, some look good by luck,
  so the bar is raised to keep false alarms near 10%.
- Finished outcomes are never recalculated. If a scan's rule changes, its record starts again.
- To refresh only this: **Actions → Daily stock scans → Run workflow → outcomes**.

## Data
| What | Source | Notes |
|---|---|---|
| Universe | NSE `EQUITY_L.csv` | Cached copy used if the download fails |
| Prices, 10y daily | Yahoo Finance (`yfinance`) | Adjusted for splits, bonuses and dividends |
| Latest sessions | NSE end-of-day files (`nse_prices.py`) | Yahoo often runs a session late, so sessions it lacks come from NSE. Splits and bonuses in between are handled; a stock with an unexplained jump over 35% stays on Yahoo's prices. If NSE can't be read, the report warns and uses Yahoo alone |
| Fundamentals, shareholding, industry | Screener.in public company pages | Cached in `data/fund/`. A page is re-fetched only when it is 28 days old, or weekly during results season until the new quarter appears |
| Bulk/block deals, insider trades, results calendar | NSE website APIs | Best effort. If NSE blocks the runner, those 5 scans come back empty and the report shows a warning |

Any source failure or page-layout change shows as **⚠ DATA WARNINGS** at the top of the report.

## Setup (one time, ~5 min)
1. Create a new GitHub repo, e.g. `stock-scans`. A private repo is fine: one run uses roughly 20–40 minutes of Actions time, inside the free 2,000 min/month.
2. Upload all files in this folder, keeping `.github/workflows/daily-scan.yml` at that path.
3. Go to repo → **Settings → Actions → General → Workflow permissions** and select **Read and write**.
4. Go to **Actions → Daily stock scans → Run workflow** to do the first run now.
   - The first run builds the Screener cache: about 1,600 pages at 2.5 s each, so roughly 70–90 min.
   - Later runs only fetch what changed.
5. Make sure GitHub notifications for the repo are on (**Watch → All activity**) so each day's issue reaches your email.

## Tuning
- Scan thresholds: `scans.py`. Each scan is one short function.
- 7-NEW thresholds: `NEW_CFG` in `scans.py`.
- Liquidity floor and timing: `CFG` in `run.py`.
