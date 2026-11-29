"""
canslim_scanner.py
==================
CAN SLIM stock screener based on William O'Neil's methodology.

Criteria:
    C - Current quarterly EPS growth >= 25% YoY
    A - Annual EPS growth >= 25% over 3 years
    N - Near 52-week high (within 10%) or making new highs
    S - Up/Down volume ratio >= 1.0 (accumulation)
    L - Relative Strength vs S&P 500 (RS Rating proxy)
    I - Industry/sector filter (informational)
    M - Market direction (S&P 500 above 50-day MA + follow-through day)

Usage:
    from canslim_scanner import CANSLIMScanner
    scanner = CANSLIMScanner()
    results = scanner.scan(["AAPL", "GOOGL", "MSFT"])
    scanner.print_results(results)
"""

import warnings
warnings.filterwarnings("ignore")

import argparse
from pathlib import Path

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional


# ─────────────────────────────────────────────
# Configuration / Thresholds
# ─────────────────────────────────────────────
CONFIG = {
    "C_min_eps_growth":        25.0,   # % current quarterly EPS growth YoY
    "A_min_annual_eps_growth": 25.0,   # % annual EPS growth (3-yr avg)
    "N_near_high_pct":         10.0,   # % below 52-wk high to still qualify
    "S_min_ud_ratio":          1.0,    # up/down volume ratio minimum
    "L_min_rs_rating":         70.0,   # RS rating (0-99 proxy) minimum
    "M_spy_above_ma_days":     50,     # SPY must be above its N-day MA
    "lookback_days":           365,    # history window for most calculations
    "vol_avg_days":            50,     # days for average volume baseline
}


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def _pct_change(new_val, old_val) -> Optional[float]:
    """Safe percent change calculation.

    Returns None when the base value is missing or non-positive: growth
    from a loss (e.g. EPS -$1.00 -> -$0.50) is not earnings growth.
    """
    if new_val is None or old_val is None:
        return None
    if np.isnan(new_val) or np.isnan(old_val) or old_val <= 0:
        return None
    return ((new_val - old_val) / old_val) * 100


def _safe_get(series: pd.Series, idx: int) -> Optional[float]:
    """Safely retrieve a value from a series by position."""
    try:
        val = series.iloc[idx]
        return float(val) if not pd.isna(val) else None
    except (IndexError, TypeError):
        return None


def _weighted_perf(history: pd.DataFrame) -> Optional[float]:
    """IBD-style weighted price performance: 40% last quarter, 20% each prior 3."""
    if history is None or history.empty:
        return None
    c = history["Close"].dropna()
    n = len(c)
    if n < 189:
        return None
    p3  = (c.iloc[-1]   / c.iloc[-63]  - 1) * 100
    p6  = (c.iloc[-63]  / c.iloc[-126] - 1) * 100
    p9  = (c.iloc[-126] / c.iloc[-189] - 1) * 100
    p12 = (c.iloc[-189] / c.iloc[-252] - 1) * 100 if n >= 252 else 0
    return 0.40 * p3 + 0.20 * p6 + 0.20 * p9 + 0.20 * p12


# ─────────────────────────────────────────────
# Individual CAN SLIM checks
# ─────────────────────────────────────────────

def check_C(ticker: yf.Ticker, config: dict = None) -> dict:
    """
    C - Current Quarterly EPS Growth >= 25% YoY.
    Compares most recent quarter EPS vs same quarter last year.
    Both quarters must have positive EPS; improving from a loss is not
    counted as earnings growth.
    """
    cfg = config or CONFIG
    result = {"score": False, "value": None, "detail": "Insufficient data"}
    try:
        income = ticker.quarterly_income_stmt
        if income is None or income.empty:
            return result

        # Look for EPS row (Basic EPS or Diluted EPS)
        eps_rows = [r for r in income.index if "diluted" in r.lower() and "eps" in r.lower()]
        if not eps_rows:
            eps_rows = [r for r in income.index if "basic" in r.lower() and "eps" in r.lower()]
        used_net_income = False
        if not eps_rows:
            # Fall back to net income growth (labeled as such; share-count
            # changes mean it is not identical to EPS growth)
            ni_rows = [r for r in income.index if "net income" in r.lower()]
            if not ni_rows:
                return result
            series = income.loc[ni_rows[0]].dropna()
            used_net_income = True
        else:
            series = income.loc[eps_rows[0]].dropna()

        if len(series) < 5:
            return result
        current_eps = _safe_get(series, 0)
        year_ago_eps = _safe_get(series, 4)

        if current_eps is None or year_ago_eps is None:
            return result
        if current_eps <= 0 or year_ago_eps <= 0:
            result["detail"] = (
                f"EPS not positive in both quarters "
                f"({year_ago_eps:.2f} -> {current_eps:.2f}); growth not counted"
            )
            return result

        growth = _pct_change(current_eps, year_ago_eps)
        if growth is None:
            return result

        passed = growth >= cfg["C_min_eps_growth"]
        label = "Q net income growth (EPS unavailable)" if used_net_income else "Q EPS growth"
        result.update({
            "score": passed,
            "value": round(growth, 1),
            "detail": f"{label}: {growth:.1f}% (min {cfg['C_min_eps_growth']}%)"
        })
    except Exception as e:
        result["detail"] = f"Error: {e}"
    return result


def check_A(ticker: yf.Ticker, config: dict = None) -> dict:
    """
    A - Annual EPS Growth >= 25% (3-year average growth rate).
    All four annual EPS values in the window must be positive.
    """
    cfg = config or CONFIG
    result = {"score": False, "value": None, "detail": "Insufficient data"}
    try:
        income = ticker.income_stmt  # annual
        if income is None or income.empty:
            return result

        eps_rows = [r for r in income.index if "diluted" in r.lower() and "eps" in r.lower()]
        if not eps_rows:
            eps_rows = [r for r in income.index if "basic" in r.lower() and "eps" in r.lower()]

        used_net_income = False
        if not eps_rows:
            ni_rows = [r for r in income.index if "net income" in r.lower()]
            if not ni_rows:
                return result
            series = income.loc[ni_rows[0]].dropna()
            used_net_income = True
        else:
            series = income.loc[eps_rows[0]].dropna()

        if len(series) < 4:
            return result

        values = [_safe_get(series, i) for i in range(4)]
        if any(v is None or v <= 0 for v in values):
            result["detail"] = "Annual EPS not positive across the 3-year window; growth not counted"
            return result

        # Calculate YoY growth for 3 years
        growths = []
        for i in range(3):
            g = _pct_change(values[i], values[i + 1])
            if g is not None:
                growths.append(g)

        if not growths:
            return result

        avg_growth = np.mean(growths)
        passed = avg_growth >= cfg["A_min_annual_eps_growth"]
        label = "3-yr avg annual net income growth (EPS unavailable)" if used_net_income else "3-yr avg annual EPS growth"
        result.update({
            "score": passed,
            "value": round(avg_growth, 1),
            "detail": f"{label}: {avg_growth:.1f}% (min {cfg['A_min_annual_eps_growth']}%)"
        })
    except Exception as e:
        result["detail"] = f"Error: {e}"
    return result


def check_N(history: pd.DataFrame, config: dict = None) -> dict:
    """
    N - New Highs / Near 52-week high (within N_near_high_pct%).
    The 52-week high uses intraday highs when available.
    """
    cfg = config or CONFIG
    result = {"score": False, "value": None, "detail": "Insufficient data"}
    try:
        if history.empty or len(history) < 20:
            return result

        close = history["Close"]
        high_series = history["High"] if "High" in history.columns else close
        high_52w = high_series.rolling(252).max().iloc[-1]
        current = close.iloc[-1]

        pct_from_high = ((high_52w - current) / high_52w) * 100
        passed = pct_from_high <= cfg["N_near_high_pct"]

        result.update({
            "score": passed,
            "value": round(pct_from_high, 1),
            "detail": f"{pct_from_high:.1f}% below 52-wk high of {high_52w:.2f} (max {cfg['N_near_high_pct']}%)"
        })
    except Exception as e:
        result["detail"] = f"Error: {e}"
    return result


def check_S(history: pd.DataFrame, config: dict = None) -> dict:
    """
    S - Supply & Demand: Up/Down Volume Ratio over the most recent
    vol_avg_days trading days. Up days with above-average volume vs
    down days with above-average volume.
    """
    cfg = config or CONFIG
    result = {"score": False, "value": None, "detail": "Insufficient data"}
    try:
        if history.empty or len(history) < cfg["vol_avg_days"]:
            return result

        df = history.copy()
        df["avg_vol"] = df["Volume"].rolling(cfg["vol_avg_days"]).mean()
        df["price_change"] = df["Close"].diff()
        df = df.dropna().tail(cfg["vol_avg_days"])

        above_avg = df[df["Volume"] > df["avg_vol"]]
        up_vol   = above_avg[above_avg["price_change"] > 0]["Volume"].sum()
        down_vol = above_avg[above_avg["price_change"] < 0]["Volume"].sum()

        if down_vol == 0:
            ratio = 99.0
        else:
            ratio = up_vol / down_vol

        passed = ratio >= cfg["S_min_ud_ratio"]
        result.update({
            "score": passed,
            "value": round(ratio, 2),
            "detail": f"{cfg['vol_avg_days']}-day Up/Down vol ratio: {ratio:.2f} (min {cfg['S_min_ud_ratio']})"
        })
    except Exception as e:
        result["detail"] = f"Error: {e}"
    return result


def check_L(history: pd.DataFrame, spy_history: pd.DataFrame,
            universe_perfs: list = None, config: dict = None) -> dict:
    """
    L - Leader or Laggard: RS Rating proxy (0-99).
    Uses IBD-style weighted performance (40% last quarter + 20% each
    prior 3 quarters). With a scanned universe of 20+ symbols the
    rating is a percentile rank within that universe; with fewer, a
    percentile would be meaningless, so the rating maps the stock's
    weighted-performance spread vs SPY instead.
    """
    cfg = config or CONFIG
    result = {"score": False, "value": None, "detail": "Insufficient data"}
    try:
        if history.empty or spy_history.empty:
            return result

        stock_perf = _weighted_perf(history)
        spy_perf   = _weighted_perf(spy_history)

        if stock_perf is None or spy_perf is None:
            return result

        valid = [p for p in (universe_perfs or []) if p is not None]
        if len(valid) >= 20:
            below = sum(1 for p in valid if p < stock_perf)
            rs_rating = round(below / len(valid) * 99)
            basis = f"percentile of {len(valid)} scanned symbols"
        else:
            spread = stock_perf - spy_perf
            rs_rating = max(1, min(99, 50 + spread * 1.5))
            basis = "spread vs SPY (universe too small to rank)"

        rs_rating = max(0, min(99, rs_rating))
        passed = rs_rating >= cfg["L_min_rs_rating"]

        result.update({
            "score": passed,
            "value": round(rs_rating, 1),
            "detail": (
                f"RS Rating: {rs_rating:.0f}/99 ({basis}) | "
                f"Stock: {stock_perf:.1f}% vs SPY: {spy_perf:.1f}% "
                f"(min RS {cfg['L_min_rs_rating']})"
            )
        })
    except Exception as e:
        result["detail"] = f"Error: {e}"
    return result


def check_I(ticker: yf.Ticker) -> dict:
    """
    I - Institutional Sponsorship / Industry.
    Returns sector and industry info. Informational only — no hard pass/fail.
    """
    result = {"score": True, "value": None, "detail": "No sector data"}
    try:
        info = ticker.info
        sector   = info.get("sector", "Unknown")
        industry = info.get("industry", "Unknown")
        inst_pct = info.get("heldPercentInstitutions", None)

        detail = f"Sector: {sector} | Industry: {industry}"
        if inst_pct is not None:
            detail += f" | Inst. ownership: {inst_pct*100:.1f}%"

        result.update({
            "score": True,  # informational — always passes
            "value": inst_pct,
            "detail": detail
        })
    except Exception as e:
        result["detail"] = f"Error: {e}"
    return result


def check_M(spy_history: pd.DataFrame, config: dict = None) -> dict:
    """
    M - Market Direction.
    Pass if SPY is above its 50-day MA.
    Bonus: detect IBD-style Follow-Through Day (FTD):
      - Rally attempt underway (SPY up 4+ days from a low)
      - A big gain day (>1.7%) on volume > prior day
    """
    cfg = config or CONFIG
    result = {"score": False, "value": None, "detail": "Insufficient data", "ftd": False}
    try:
        if spy_history.empty or len(spy_history) < 60:
            return result

        close  = spy_history["Close"]
        volume = spy_history["Volume"]
        ma50   = close.rolling(cfg["M_spy_above_ma_days"]).mean()

        current_price = close.iloc[-1]
        current_ma50  = ma50.iloc[-1]
        above_ma      = current_price > current_ma50

        # Follow-Through Day detection: anchor to the most recent
        # closing low in the last 30 sessions (the rally attempt starts
        # the next session). An FTD is a gain of 1.7%+ on volume higher
        # than the prior day, on attempt day 4-10.
        recent = spy_history.tail(30).copy()
        recent["ret"] = recent["Close"].pct_change()
        ftd = False
        low_pos = int(recent["Close"].values.argmin())
        for i in range(low_pos + 4, min(low_pos + 11, len(recent))):
            day = recent.iloc[i]
            prev = recent.iloc[i - 1]
            if day["ret"] >= 0.017 and day["Volume"] > prev["Volume"]:
                ftd = True
                break

        pct_above_ma = _pct_change(current_price, current_ma50)
        result.update({
            "score": above_ma,
            "value": round(pct_above_ma, 2) if pct_above_ma else None,
            "detail": (
                f"SPY {'ABOVE' if above_ma else 'BELOW'} 50-day MA "
                f"({current_price:.2f} vs MA {current_ma50:.2f}) | "
                f"FTD detected: {'YES ✓' if ftd else 'No'}"
            ),
            "ftd": ftd
        })
    except Exception as e:
        result["detail"] = f"Error: {e}"
    return result


# ─────────────────────────────────────────────
# Main Scanner Class
# ─────────────────────────────────────────────

class CANSLIMScanner:
    """
    Screens a list of tickers against all 7 CAN SLIM criteria.

    Args:
        config (dict): Optional overrides to CONFIG thresholds.

    Example:
        scanner = CANSLIMScanner()
        results = scanner.scan(["AAPL", "MSFT", "GOOGL"])
        scanner.print_results(results)
        df = scanner.to_dataframe(results)
    """

    def __init__(self, config: Optional[dict] = None):
        self.config = {**CONFIG, **(config or {})}
        self._spy_history = None
        self._spy_ticker  = None

    def _get_spy_data(self) -> tuple:
        if self._spy_history is None:
            print("  [M] Fetching SPY market data...")
            spy = yf.Ticker("SPY")
            self._spy_history = spy.history(period="2y")
            if self._spy_history.index.tz is not None:
                self._spy_history.index = self._spy_history.index.tz_localize(None)
            self._spy_history = self._spy_history.dropna(subset=["Close"])
            self._spy_ticker  = spy
        return self._spy_ticker, self._spy_history

    def scan_one(self, symbol: str, _ticker=None, _history=None) -> dict:
        """Run all CAN SLIM checks on a single ticker symbol.

        I is informational and is not counted in "passes"; the scored
        criteria are C, A, N, S, L, M (6 total).
        """
        print(f"\n{'─'*50}")
        print(f"  Scanning: {symbol}")
        print(f"{'─'*50}")

        output = {
            "symbol":  symbol,
            "name":    symbol,   # updated below after ticker.info is fetched
            "scanned": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "C": {}, "A": {}, "N": {}, "S": {}, "L": {}, "I": {}, "M": {},
            "passes": 0,
            "total":  6,
            "error":  None
        }

        try:
            ticker = _ticker if _ticker is not None else yf.Ticker(symbol)
            try:
                output["name"] = ticker.info.get("longName", symbol) or symbol
            except Exception:
                pass
            history = _history if _history is not None else ticker.history(period="2y")

            if history.empty:
                output["error"] = f"No price history for {symbol}"
                return output

            # Normalize timezone-aware index and drop incomplete rows
            if history.index.tz is not None:
                history.index = history.index.tz_localize(None)
            history = history.dropna(subset=["Close"])

            _, spy_history = self._get_spy_data()

            output["C"] = check_C(ticker, self.config)
            output["A"] = check_A(ticker, self.config)
            output["N"] = check_N(history, self.config)
            output["S"] = check_S(history, self.config)
            output["L"] = check_L(history, spy_history, config=self.config)
            output["I"] = check_I(ticker)
            output["M"] = check_M(spy_history, self.config)

            output["passes"] = sum(
                output[k].get("score", False)
                for k in ["C", "A", "N", "S", "L", "M"]
            )

        except Exception as e:
            output["error"] = str(e)

        return output

    def scan(self, symbols: list, min_passes: int = 4) -> list:
        """
        Scan a list of symbols. Two-pass approach:
        Pass 1 — fetch each history once, scan all symbols.
        Pass 2 — assign RS ratings across the full universe.
        "passes" counts the 6 scored criteria (C, A, N, S, L, M);
        I is informational only.
        """
        print(f"\n{'='*50}")
        print(f"  CAN SLIM Scanner — {len(symbols)} symbols")
        print(f"  Min passes required: {min_passes}/6 scored criteria")
        print(f"{'='*50}")

        raw_results = []
        histories   = {}

        for s in symbols:
            sym = s.upper().strip()
            ticker = yf.Ticker(sym)
            try:
                h = ticker.history(period="2y")
                if h.index.tz is not None:
                    h.index = h.index.tz_localize(None)
                h = h.dropna(subset=["Close"])
            except Exception:
                h = None
            histories[sym] = h
            raw_results.append(self.scan_one(sym, _ticker=ticker, _history=h))

        _, spy_history = self._get_spy_data()

        universe_perfs = [_weighted_perf(histories.get(s.upper().strip())) for s in symbols]

        for result in raw_results:
            sym = result["symbol"]
            h   = histories.get(sym)
            if h is not None and not h.empty:
                result["L"] = check_L(h, spy_history, universe_perfs, config=self.config)

        for result in raw_results:
            result["passes"] = sum(
                result[k].get("score", False)
                for k in ["C", "A", "N", "S", "L", "M"]
            )

        raw_results.sort(key=lambda x: x["passes"], reverse=True)

        if min_passes > 0:
            results = [r for r in raw_results if r["passes"] >= min_passes]
        else:
            results = raw_results

        return results

    # ── Output helpers ──────────────────────────────────

    def print_results(self, results: list):
        """Pretty-print scan results to console."""
        if not results:
            print("\nNo symbols passed the minimum criteria threshold.")
            return

        print(f"\n{'='*60}")
        print(f"  SCAN RESULTS — {datetime.now().strftime('%Y-%m-%d')}")
        print(f"{'='*60}")

        for r in results:
            sym    = r["symbol"]
            name   = r.get("name", sym)
            passes = r["passes"]
            bar    = "█" * passes + "░" * (6 - passes)
            label  = f"{sym} — {name}" if name and name != sym else sym

            print(f"\n  {label}")
            print(f"  {'':8s}  [{bar}]  {passes}/6 scored criteria met (I informational)")
            if r.get("error"):
                print(f"    ⚠ Error: {r['error']}")
                continue

            icons = {"C": "💰", "A": "📈", "N": "🆕", "S": "📊",
                     "L": "⭐", "I": "🏭", "M": "🌐"}
            for k in ["C", "A", "N", "S", "L", "I", "M"]:
                crit = r[k]
                chk  = "✓" if crit.get("score") else "✗"
                print(f"    {icons[k]} {k}: {chk}  {crit.get('detail', 'N/A')}")

        print(f"\n{'='*60}")
        print(f"  {len(results)} symbol(s) shown.")

    def to_dataframe(self, results: list) -> pd.DataFrame:
        """
        Convert scan results to a tidy summary DataFrame.
        Useful for sorting, filtering, and export to CSV.
        """
        columns = ["Symbol", "Name", "Passes", "Scanned", "Error"] + [
            f"{k}_{suffix}" for k in ["C", "A", "N", "S", "L", "I", "M"]
            for suffix in ["pass", "value", "detail"]
        ]
        if not results:
            return pd.DataFrame(columns=columns)
        rows = []
        for r in results:
            row = {
                "Symbol":  r["symbol"],
                "Name":    r.get("name", r["symbol"]),
                "Passes":  r["passes"],
                "Scanned": r["scanned"],
                "Error":   r.get("error", ""),
            }
            for k in ["C", "A", "N", "S", "L", "I", "M"]:
                crit = r.get(k, {})
                row[f"{k}_pass"]   = crit.get("score", False)
                row[f"{k}_value"]  = crit.get("value", None)
                row[f"{k}_detail"] = crit.get("detail", "")
            rows.append(row)

        df = pd.DataFrame(rows)
        df = df.sort_values("Passes", ascending=False).reset_index(drop=True)
        return df

    def export_csv(self, results: list, filename: str = "canslim_results.csv"):
        """Export results to CSV."""
        df = self.to_dataframe(results)
        df.to_csv(filename, index=False)
        print(f"\n  Exported {len(df)} rows → {filename}")
        return df

    def export_html(self, results: list, filename: str = "canslim_report.html", min_passes: int = 4):
        """
        Export results to a color-coded HTML report.
        Opens in any browser — no server required.
        """
        from datetime import datetime as _dt

        icons = {"C": "💰", "A": "📈", "N": "🆕", "S": "📊",
                 "L": "⭐", "I": "🏭", "M": "🌐"}
        labels = {
            "C": "Current Earnings",
            "A": "Annual Earnings",
            "N": "Near 52-wk High",
            "S": "Supply/Demand",
            "L": "Leader/Laggard (RS)",
            "I": "Institutional",
            "M": "Market Direction",
        }

        def bar(passes):
            filled = "█" * passes
            empty  = "░" * (6 - passes)
            return f'<span class="bar">{filled}<span class="empty">{empty}</span></span>'

        def score_class(passes):
            if passes == 6: return "score-7"
            if passes >= 5: return "score-6"
            if passes >= 4: return "score-5"
            return "score-4"

        cards = ""
        for r in results:
            sym    = r["symbol"]
            name   = r.get("name", sym)
            passes = r["passes"]
            rows   = ""
            for k in ["C", "A", "N", "S", "L", "I", "M"]:
                crit   = r.get(k, {})
                passed = crit.get("score", False)
                detail = crit.get("detail", "N/A")
                check  = "✓" if passed else "✗"
                row_cls = "pass" if passed else "fail"
                rows += f"""
                <tr class="{row_cls}">
                    <td>{icons[k]} {k}</td>
                    <td class="check">{check}</td>
                    <td>{labels[k]}</td>
                    <td class="detail">{detail}</td>
                </tr>"""

            cards += f"""
            <div class="card {score_class(passes)}">
                <div class="card-header">
                    <div class="symbol-block">
                        <span class="symbol">{sym}</span>
                        <span class="company-name">{name}</span>
                    </div>
                    <span class="passes">{passes}/6</span>
                    {bar(passes)}
                </div>
                <table>{rows}</table>
            </div>"""

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CAN SLIM Report — {_dt.now().strftime('%Y-%m-%d')}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         background: #0f1117; color: #e0e0e0; padding: 20px; }}
  h1 {{ color: #ffffff; margin-bottom: 4px; font-size: 1.4rem; }}
  .subtitle {{ color: #888; font-size: 0.85rem; margin-bottom: 24px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(480px, 1fr));
           gap: 16px; }}
  .card {{ background: #1a1d2e; border-radius: 8px; overflow: hidden;
           border-left: 4px solid #444; }}
  .score-7 {{ border-left-color: #00c853; }}
  .score-6 {{ border-left-color: #64dd17; }}
  .score-5 {{ border-left-color: #ffab00; }}
  .score-4 {{ border-left-color: #ff6d00; }}
  .card-header {{ display: flex; align-items: center; gap: 12px;
                  padding: 12px 16px; background: #22263a; }}
  .symbol-block {{ display: flex; flex-direction: column; min-width: 180px; }}
  .symbol {{ font-size: 1.1rem; font-weight: 700; color: #ffffff; }}
  .company-name {{ font-size: 0.75rem; color: #8899aa; margin-top: 1px; }}
  .passes {{ font-size: 0.9rem; color: #aaa; min-width: 30px; }}
  .bar {{ font-family: monospace; font-size: 1rem; color: #00c853; letter-spacing: 1px; }}
  .empty {{ color: #333; }}
  table {{ width: 100%; border-collapse: collapse; }}
  tr {{ border-bottom: 1px solid #2a2d3e; }}
  tr:last-child {{ border-bottom: none; }}
  td {{ padding: 7px 10px; font-size: 0.78rem; vertical-align: top; }}
  td:first-child {{ width: 48px; color: #aaa; white-space: nowrap; }}
  .check {{ width: 20px; font-weight: bold; text-align: center; }}
  tr.pass .check {{ color: #00c853; }}
  tr.fail .check {{ color: #ff5252; }}
  td:nth-child(3) {{ color: #ccc; width: 140px; }}
  .detail {{ color: #888; }}
  tr.pass {{ background: rgba(0,200,83,0.03); }}
  tr.fail {{ background: rgba(255,82,82,0.03); }}
</style>
</head>
<body>
<h1>📊 CAN SLIM Scanner</h1>
<p class="subtitle">Report generated {_dt.now().strftime('%Y-%m-%d %H:%M')} &nbsp;|&nbsp;
{len(results)} symbol(s) shown &nbsp;|&nbsp; Min {min_passes}/6 scored criteria (I informational)</p>
<div class="grid">{cards}</div>
</body>
</html>"""

        with open(filename, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"  Report → {filename}  (open in any browser)")
        return filename


# ─────────────────────────────────────────────
# Watchlist presets
# ─────────────────────────────────────────────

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


# ─────────────────────────────────────────────
# Broad universes
# ─────────────────────────────────────────────

# Growth-oriented names outside (or at the growth end of) the S&P 500.
# Refresh quarterly, after earnings season.
GROWTH_MIDCAPS = [
    "SMCI", "ARM", "MU", "AMAT", "LRCX", "KLAC", "MRVL", "ON", "MPWR",
    "CRWD", "PANW", "NOW", "CRM", "DDOG", "NET", "MDB", "SNOW", "PLTR",
    "APP", "AXON", "ANET", "TSM", "ASML", "MELI", "SHOP", "SE", "NU",
    "HOOD", "COIN", "ELF", "ONON", "DECK", "LULU", "CMG", "WING", "CAVA",
    "HIMS", "MEDP", "INSM", "VRTX", "REGN", "DXCM", "PODD", "FIX", "EME",
]

SP500_CACHE = Path(__file__).parent / "data" / "sp500_tickers.csv"
SP500_CACHE_MAX_AGE_DAYS = 90
SP500_SOURCE_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def _normalize_ticker(symbol: str) -> str:
    """Convert index-style tickers (BRK.B) to Yahoo style (BRK-B)."""
    return symbol.strip().upper().replace(".", "-")


def _fetch_sp500_tickers() -> list:
    """Fetch current S&P 500 constituents from Wikipedia."""
    import io
    import urllib.request

    request = urllib.request.Request(
        SP500_SOURCE_URL, headers={"User-Agent": "Mozilla/5.0 (CANSLIM scanner)"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        html = response.read().decode("utf-8", errors="ignore")
    tables = pd.read_html(io.StringIO(html))
    for table in tables:
        for col in table.columns:
            if str(col).strip().lower() == "symbol":
                tickers = [_normalize_ticker(str(s)) for s in table[col].dropna()]
                tickers = [s for s in tickers if s and s != "NAN"]
                if len(tickers) > 400:
                    return tickers
    raise RuntimeError("Could not find the S&P 500 constituents table")


def get_sp500_tickers(refresh: bool = False) -> list:
    """S&P 500 tickers from the local cache, refreshed quarterly.

    The cache (data/sp500_tickers.csv) is re-fetched when it is missing,
    older than SP500_CACHE_MAX_AGE_DAYS, or refresh=True. If the fetch
    fails and a cache exists, the cache is used.
    """
    cache_fresh = (
        SP500_CACHE.exists()
        and (datetime.now() - datetime.fromtimestamp(SP500_CACHE.stat().st_mtime)).days
        < SP500_CACHE_MAX_AGE_DAYS
    )
    if cache_fresh and not refresh:
        return pd.read_csv(SP500_CACHE)["Symbol"].tolist()
    try:
        tickers = _fetch_sp500_tickers()
    except Exception:
        if SP500_CACHE.exists():
            return pd.read_csv(SP500_CACHE)["Symbol"].tolist()
        raise
    SP500_CACHE.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"Symbol": tickers}).to_csv(SP500_CACHE, index=False)
    return tickers


def get_universe(name: str) -> list:
    """Resolve a universe name to a deduplicated ticker list.

    "sp500"      — S&P 500 constituents plus GROWTH_MIDCAPS
    "growth"     — GROWTH_MIDCAPS only
    "watchlists" — the sector WATCHLISTS above (sample_mixed excluded)
    Any other WATCHLISTS key returns that list.
    """
    key = name.strip().lower()
    if key == "sp500":
        symbols = get_sp500_tickers() + GROWTH_MIDCAPS
    elif key == "growth":
        symbols = list(GROWTH_MIDCAPS)
    elif key == "watchlists":
        symbols = [
            sym for k, group in WATCHLISTS.items()
            for sym in group
            if k != "sample_mixed"
        ]
    elif key in WATCHLISTS:
        symbols = list(WATCHLISTS[key])
    else:
        raise ValueError(
            f"Unknown universe {name!r}; use 'sp500', 'growth', 'watchlists', "
            f"or one of {sorted(WATCHLISTS)}"
        )
    return list(dict.fromkeys(symbols))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CAN SLIM stock scanner")
    parser.add_argument(
        "--universe", default="watchlists",
        help="'sp500' (S&P 500 + growth mid-caps), 'growth', 'watchlists' "
             "(default), or a WATCHLISTS key",
    )
    parser.add_argument(
        "--min-passes", type=int, default=4,
        help="minimum scored criteria to show (default 4 of 6)",
    )
    args = parser.parse_args()

    scanner = CANSLIMScanner()
    results = scanner.scan(get_universe(args.universe), min_passes=args.min_passes)
    scanner.print_results(results)
    scanner.export_csv(results)
    scanner.export_html(results, min_passes=args.min_passes)