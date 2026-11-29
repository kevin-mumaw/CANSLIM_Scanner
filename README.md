# 📈 CAN SLIM Stock Scanner

A Python-based stock screener implementing William O'Neil's **CAN SLIM** methodology from *How to Make Money in Stocks*. Runs locally. Built on `yfinance`, `pandas`, and `numpy`.

---

## CAN SLIM Criteria

| Letter | Full Name | Criteria | Default Threshold |
|--------|-----------|----------|--------------------|
| **C** | Current Earnings | Quarterly EPS growth YoY | ≥ 25% |
| **A** | Annual Earnings | 3-year average annual EPS growth | ≥ 25% |
| **N** | New Highs | Price within N% of 52-week high | ≤ 10% below |
| **S** | Supply & Demand | Up/Down volume ratio (most recent 50 days) | ≥ 1.0 |
| **L** | Leader or Laggard | Relative Strength vs S&P 500 | RS ≥ 70/99 |
| **I** | Institutional Sponsorship | Sector, industry, inst. ownership | Informational — not counted in the score |
| **M** | Market Direction | SPY above 50-day MA; follow-through day flagged separately | Must pass |

Scores count the 6 scored criteria (C, A, N, S, L, M). I is shown for context only. EPS growth is counted only when EPS is positive in both periods being compared — improving from a loss does not count as growth.

---

## Project Structure

```
CANSLIM_Scanner/
├── canslim_scanner.py       # Core scanner module (importable)
├── data/
│   └── sp500_tickers.csv    # Cached S&P 500 constituents (auto-refreshed quarterly)
├── tests/
│   └── test_canslim_scanner.py
├── requirements.txt
└── README.md
```

---

## Quickstart

Run from the repo folder:

```bash
pip install -r requirements.txt
python canslim_scanner.py
```

Results print in the console and are written to `canslim_results.csv` and `canslim_report.html` in the same folder.

By default the scan covers the sector watchlists below. For a broad CANSLIM hunt, scan the S&P 500 plus growth mid-caps instead:

```bash
python canslim_scanner.py --universe sp500
```

The S&P 500 list is cached in `data/sp500_tickers.csv` and refreshed automatically when the cache is more than 90 days old. `--universe growth` scans only the growth mid-cap list, and any watchlist name (e.g. `--universe mega_cap_tech`) scans just that list.

---

## Usage

```python
from canslim_scanner import CANSLIMScanner, WATCHLISTS

scanner = CANSLIMScanner()

# Scan a custom list
results = scanner.scan(["NVDA", "AAPL", "GOOGL", "JPM"], min_passes=4)
scanner.print_results(results)

# Export to CSV
scanner.export_csv(results, "my_scan.csv")

# Get as DataFrame
df = scanner.to_dataframe(results)

# Use a preset watchlist
results = scanner.scan(WATCHLISTS["mega_cap_tech"])
```

### Override thresholds

```python
scanner = CANSLIMScanner(config={
    "C_min_eps_growth":    20.0,   # lower EPS bar
    "L_min_rs_rating":     60.0,   # accept weaker RS
    "N_near_high_pct":     15.0,   # further from 52-wk high OK
})
```

---

## Outputs

- **Console report** — pass/fail per criterion with values
- **CSV export** — full results with all values and details
- **HTML report** — color-coded cards per symbol (`export_html`)
- **DataFrame** — tidy summary via `to_dataframe`

---

## Built-in Watchlists

```python
WATCHLISTS = {
    "mega_cap_tech":          ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "ORCL", "TSLA", "AVGO", "AMD"],
    "financials":             ["JPM", "BAC", "GS", "MS", "V", "MA", "BRK-B", "AXP", "C", "WFC"],
    "healthcare":             ["UNH", "LLY", "ABBV", "JNJ", "MRK", "AMGN", "TMO", "ABT", "BMY", "ISRG"],
    "industrials":            ["CAT", "GE", "GEV", "RTX", "HON", "DE", "NOC", "BA", "UPS", "LMT"],
    "energy":                 ["XOM", "CVX", "COP", "SLB", "EOG", "MPC", "PSX", "VLO", "OXY", "HAL"],
    "consumer_discretionary": ["HD", "MCD", "BKNG", "TJX", "LOW", "SBUX", "NKE", "RCL", "GM", "ROST"],
    "communication_services": ["NFLX", "TMUS", "DIS", "T", "VZ", "CMCSA", "DASH", "EA", "WBD", "SPOT"],
    "sample_mixed":           ["NVDA", "AAPL", "GOOGL", "META", "JPM", "UNH", "CAT"],
}
```

---

## Roadmap

- [ ] IBD-style Composite Rating (weighted C + A + L)
- [ ] Industry group rank via sector ETFs
- [ ] Integration with `options_scanner.py` signals
- [ ] Streamlit web UI for mobile access
- [ ] GitHub Actions daily scheduled scan
- [ ] Email/SMS alert when stock hits 6/7 or 7/7

---

## Limitations

- EPS data depends on yfinance (coverage varies)
- RS Rating is a proxy, not IBD's proprietary formula. It is a percentile rank only when 20+ symbols are scanned; below that it maps the weighted-performance spread vs SPY
- Industry ranking uses sectors, not IBD's 197 industry groups
- **Not financial advice.** Do your own due diligence.

---

## Dependencies

- `yfinance >= 0.2.40`
- `pandas >= 2.0`
- `numpy >= 1.24`
- `lxml >= 4.9` (S&P 500 constituents fetch)

Run the tests with `python -m unittest discover -s tests`.

---

## License

MIT
