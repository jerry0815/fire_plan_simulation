"""Daily data for the trend-strategy FIRE research (see docs/research/FIRE_research_handoff.md).

`build_cache()` downloads from Yahoo Finance (+ monthly gold from github.com/datasets/gold-prices)
and writes data/daily/raw_prices.csv. `load_returns()` turns that cache into a daily return panel
(net of fund fees already in NAVs, minus non-US-person dividend/interest withholding drags).
"""
from __future__ import annotations

import io
import os

import numpy as np
import pandas as pd

CACHE = os.path.join(os.path.dirname(__file__), "..", "..", "data", "daily", "raw_prices.csv")

TICKERS = ["^GSPC", "^NDX", "^IRX", "VFINX", "VTSMX", "PRITX", "VGTSX", "VT", "VEIEX",
           "VFITX", "VUSTX", "VBMFX", "VFISX", "VIPSX", "VGSIX", "GC=F", "VWEHX"]
GOLD_URL = "https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv"


def build_cache(path: str = CACHE) -> pd.DataFrame:
    import requests
    import yfinance as yf

    adj = yf.download(TICKERS, start="1988-01-01", auto_adjust=True, progress=False)
    cols = {}
    for t in TICKERS:
        cols[f"{t}|close"] = adj["Close"][t]
    for t in ["^GSPC", "^NDX"]:  # OHLC needed for ATR (price indices: unadjusted == adjusted)
        cols[f"{t}|high"] = adj["High"][t]
        cols[f"{t}|low"] = adj["Low"][t]
    df = pd.DataFrame(cols)
    df = df[df["^GSPC|close"].notna()]
    # Monthly gold (LBMA-based) to fill pre-2000 daily gold by geometric interpolation.
    resp = requests.get(GOLD_URL, timeout=30)
    resp.raise_for_status()
    g = pd.read_csv(io.StringIO(resp.text))
    g.index = pd.to_datetime(g["Date"]) + pd.offsets.MonthEnd(0)
    df["GOLDM|close"] = np.exp(np.log(g["Price"]).reindex(df.index.union(g.index)).interpolate("time")).reindex(df.index)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.round(6).to_csv(path)
    return df


def load_raw(path: str = CACHE) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0, parse_dates=True)


def _ret(s: pd.Series) -> pd.Series:
    return s.ffill().pct_change()


def _splice(*series: pd.Series) -> pd.Series:
    """First non-null source wins at each date (series in priority order)."""
    out = series[0].copy()
    for s in series[1:]:
        out = out.fillna(s)
    return out


WHT = 0.30  # US withholding on dividends / interest for a non-US person (conservative)


def load_returns(path: str = CACHE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (rets, px): daily simple returns per sleeve, and index price data for signals."""
    raw = load_raw(path)
    c = lambda t: raw[f"{t}|close"]
    irx = c("^IRX").ffill() / 100.0  # 13-week T-bill, annualised
    rate = irx.clip(lower=0)
    day = lambda annual: annual / 252.0

    r = pd.DataFrame(index=raw.index)
    r["cash"] = day(rate * (1 - WHT))                       # money-market fund, interest withheld
    r["spx"] = _ret(c("VFINX")) - day(0.013 * WHT)
    r["ndx"] = _ret(c("^NDX"))                               # price index only (as trade_bot)
    borrow = rate + 0.004
    r["ndx3x"] = 3 * r["ndx"] - day(2 * borrow + 0.0095)
    us_total = _splice(_ret(c("VTSMX")), _ret(c("VFINX")))
    intl = _splice(_ret(c("VGTSX")), _ret(c("PRITX")))
    vt_proxy = 0.55 * us_total + 0.45 * intl
    vt = _ret(c("VT"))
    vt = vt.where(raw.index >= "2008-06-27", vt_proxy)
    r["vt"] = vt - day(0.02 * WHT)
    r["intl"] = intl - day(0.025 * WHT)
    r["em"] = _ret(c("VEIEX")) - day(0.025 * WHT)
    # Bonds: drag = withholding on an approximate coupon (cash rate + term premium). Conservative:
    # in reality much of a US Treasury fund's distribution is exempt "interest-related dividend".
    r["itt"] = _splice(_ret(c("VFITX")), _ret(c("VBMFX"))) - day(WHT * (rate + 0.010))
    r["ltt"] = _ret(c("VUSTX")) - day(WHT * (rate + 0.015))
    r["agg"] = _ret(c("VBMFX")) - day(WHT * (rate + 0.012))
    r["stt"] = _splice(_ret(c("VFISX")), day(rate)) - day(WHT * (rate + 0.003))
    r["tips"] = _ret(c("VIPSX")) - day(WHT * (rate + 0.005))
    r["reit"] = _ret(c("VGSIX")) - day(0.04 * WHT)
    r["hy"] = _ret(c("VWEHX")) - day(WHT * (rate + 0.04))
    r["gold"] = _splice(_ret(c("GC=F")).where(raw.index >= "2001-01-01"), _ret(c("GOLDM"))) - day(0.0025)

    px = pd.DataFrame({
        "spx_c": c("^GSPC"), "spx_h": raw["^GSPC|high"], "spx_l": raw["^GSPC|low"],
        "ndx_c": c("^NDX"), "ndx_h": raw["^NDX|high"], "ndx_l": raw["^NDX|low"],
        "rate": rate,
    }, index=raw.index).ffill()
    # Total-return index levels for signal construction
    for k in ["spx", "vt", "intl", "itt", "ltt", "agg", "gold", "reit", "em", "cash", "ndx"]:
        px[f"{k}_tr"] = (1 + r[k].fillna(0)).cumprod().where(r[k].notna().cummax())
    return r, px
