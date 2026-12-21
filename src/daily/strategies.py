"""Daily target-weight strategies. Each builder returns a DataFrame of weights (rows: dates,
columns: sleeves of the returns panel) already lagged, i.e. row t is the weight earned on
return row t. Decisions use closes up to t-lag.

lag=1 ~ decide at close, trade next open (trade_bot D/C convention, ignores overnight gap)
lag=2 ~ decide at close, trade at next close (conservative; default for 1x strategies)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ASSETS = ["cash", "spx", "ndx", "ndx3x", "vt", "intl", "em", "itt", "ltt", "agg", "stt", "tips",
          "reit", "hy", "gold"]


def _w(index, **weights) -> pd.DataFrame:
    df = pd.DataFrame(0.0, index=index, columns=ASSETS)
    for k, v in weights.items():
        df[k] = v
    return df


def _lag(df: pd.DataFrame, lag: int) -> pd.DataFrame:
    out = df.shift(lag)
    out.iloc[:lag] = 0.0
    out.loc[out.sum(axis=1) == 0, "cash"] = 1.0
    return out


def atr_bands(c, h=None, l=None, n=200, k=2.5, atr_n=14):
    sma = c.rolling(n).mean()
    if h is None:
        tr = c.diff().abs()
    else:
        pc = c.shift(1)
        tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()
    return sma + k * atr, sma - k * atr


def hysteresis(above: pd.Series, below: pd.Series) -> pd.Series:
    st = pd.Series(np.nan, index=above.index)
    st[above] = 1.0
    st[below] = 0.0
    return st.ffill().fillna(0.0).astype(bool)


def d_signal(px: pd.DataFrame, n=200, k=2.5, stop=0.08, lockout=60, use_stop=True) -> pd.Series:
    """trade_bot D (use_stop=True) / C (False): dual NDX+SPX ATR band with SPX trailing stop.
    Returns state at close t (True = in market; caller shifts by lag=1 for next-day execution)."""
    up_s, lo_s = atr_bands(px.spx_c, px.spx_h, px.spx_l, n, k)
    up_n, lo_n = atr_bands(px.ndx_c, px.ndx_h, px.ndx_l, n, k)
    both_up = (px.spx_c > up_s) & (px.ndx_c > up_n)
    both_dn = (px.spx_c < lo_s) & (px.ndx_c < lo_n)
    # Dual-signal hysteresis runs independently first (matching trade_bot DualSignalAgreement).
    trend = hysteresis(both_up, both_dn).values
    if not use_stop:
        return pd.Series(trend, index=px.index)

    spx = px.spx_c.values
    state = np.zeros(len(px), dtype=bool)
    was_in, peak, cooldown = False, 0.0, 0
    for t in range(len(px)):
        if cooldown > 0:
            cooldown -= 1
            was_in = False
            state[t] = False
            continue
        if not trend[t]:
            was_in = False
            state[t] = False
            continue
        if not was_in:
            peak = spx[t]
            was_in = True
            state[t] = True
            continue
        if spx[t] > peak:
            peak = spx[t]
        if spx[t] < (1.0 - stop) * peak:
            was_in = False
            cooldown = lockout
            state[t] = False
        else:
            state[t] = True
    return pd.Series(state, index=px.index)


def single_atr_signal(tr: pd.Series, n=200, k=2.5) -> pd.Series:
    up, lo = atr_bands(tr, n=n, k=k)
    return hysteresis(tr > up, tr < lo)


def month_ends(index) -> pd.Series:
    s = pd.Series(index, index=index)
    return s.groupby([index.year, index.month]).transform("max") == s


def momentum_gate(tr: pd.Series, n=126) -> pd.Series:
    return (tr / tr.shift(n) - 1) > 0


# ---------------------------------------------------------------- builders
def signal_switch(sig: pd.Series, on: dict, off: dict, lag: int) -> pd.DataFrame:
    w_on, w_off = _w(sig.index, **on), _w(sig.index, **off)
    m = sig.values[:, None]
    return _lag(pd.DataFrame(np.where(m, w_on.values, w_off.values), index=sig.index, columns=ASSETS), lag)


def gated_off(px, asset="itt", n=126):
    """Exit allocation: `asset` if its 6m momentum > 0, else cash (state at close t)."""
    return momentum_gate(px[f"{asset}_tr"], n)


def trend_with_bond_exit(sig, gate, risk_asset, bond="itt", lag=2) -> pd.DataFrame:
    if risk_asset == bond:
        raise ValueError(f"risk_asset and bond must differ (both {risk_asset!r})")
    idx = sig.index
    w = _w(idx)
    w[risk_asset] = sig.astype(float)
    w[bond] = (~sig & gate).astype(float)
    w["cash"] = (~sig & ~gate).astype(float)
    return _lag(w, lag)


def static_mix(index, weights: dict) -> pd.DataFrame:
    return _w(index, **weights)


def monthly_decisions(index, fn, lag=2) -> pd.DataFrame:
    """fn(t_date) -> dict weights, evaluated at month-end closes, held until next decision."""
    me = month_ends(index)
    w = pd.DataFrame(np.nan, index=index, columns=ASSETS)
    for d in index[me.values]:
        wd = fn(d)
        if wd is not None:
            w.loc[d] = 0.0
            for k, v in wd.items():
                w.loc[d, k] = v
    w = w.ffill().fillna(0.0)
    return _lag(w, lag)


def gem(px, lag=2):
    tr = {k: px[f"{k}_tr"] for k in ["spx", "intl", "agg", "cash"]}

    def fn(d):
        try:
            m = {k: tr[k].loc[d] / tr[k].loc[:d].iloc[-253] - 1 for k in tr}
        except IndexError:
            return None
        if np.isnan(m["spx"]):
            return None
        if m["spx"] > m["cash"]:
            return {"spx": 1.0} if m["spx"] >= m["intl"] else {"intl": 1.0}
        return {"agg": 1.0}
    return monthly_decisions(px.index, fn, lag)


def sma_trend_basket(px, assets: dict, months=10, lag=2):
    """Faber-style: each asset keeps its weight if month-end TR > its 10-month SMA, else cash."""
    me = month_ends(px.index)
    monthly = px.loc[me.values, [f"{a}_tr" for a in assets]]
    above = monthly > monthly.rolling(months).mean()

    def fn(d):
        if d not in above.index or monthly.loc[:d].shape[0] < months:
            return None
        out, cash = {}, 0.0
        for a, wt in assets.items():
            if above.loc[d, f"{a}_tr"]:
                out[a] = wt
            else:
                cash += wt
        out["cash"] = out.get("cash", 0.0) + cash
        return out
    return monthly_decisions(px.index, fn, lag)


def inverse_vol(px, rets, assets, lookback=63, trend_months=None, lag=2):
    """Risk parity (inverse vol, monthly). Optional 10m-SMA trend filter per asset -> cash."""
    vol = rets[assets].rolling(lookback).std()
    me = month_ends(px.index)
    monthly = px.loc[me.values, [f"{a}_tr" for a in assets]]
    above = monthly > monthly.rolling(trend_months or 1).mean() if trend_months else None

    def fn(d):
        v = vol.loc[d]
        if v.isna().any():
            return None
        iv = 1 / v
        w = (iv / iv.sum()).to_dict()
        if above is not None:
            if monthly.loc[:d].shape[0] < trend_months:
                return None
            cash = sum(w[a] for a in assets if not above.loc[d, f"{a}_tr"])
            w = {a: (w[a] if above.loc[d, f"{a}_tr"] else 0.0) for a in assets}
            w["cash"] = cash
        return w
    return monthly_decisions(px.index, fn, lag)


def vol_target(rets, asset="vt", target=0.10, span=60, step=0.1, max_w=1.0, lag=2, sig=None):
    vol = rets[asset].ewm(span=span).std() * np.sqrt(252)
    w = (target / vol).clip(upper=max_w)
    w = (np.floor(w / step) * step).fillna(0.0)
    if sig is not None:
        w = w * sig.astype(float)
    df = _w(rets.index)
    df[asset] = w
    df["cash"] = 1 - w
    return _lag(df, lag)


def blend(parts: list[tuple[float, pd.DataFrame]]) -> pd.DataFrame:
    out = sum(wt * df for wt, df in parts)
    return out
