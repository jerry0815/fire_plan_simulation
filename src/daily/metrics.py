from __future__ import annotations

import numpy as np
import pandas as pd


def strat_returns(W: pd.DataFrame, rets: pd.DataFrame) -> pd.Series:
    r = (W[rets.columns.intersection(W.columns)] * rets[W.columns].fillna(0.0)).sum(axis=1)
    # turnover cost: 5 bp per unit traded
    turn = W.diff().abs().sum(axis=1).fillna(0) / 2
    return r - 0.0005 * turn


def stats(r: pd.Series, cash: pd.Series, start=None, end=None) -> dict:
    r = r.loc[start:end]
    c = cash.loc[r.index].fillna(0)
    yrs = len(r) / 252
    nav = (1 + r).cumprod()
    cagr = nav.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(252)
    ex = r - c
    sharpe = ex.mean() / ex.std() * np.sqrt(252)
    dd = nav / nav.cummax() - 1
    ulcer = np.sqrt((dd ** 2).mean())
    yr = (1 + r).groupby(r.index.year).prod() - 1
    return dict(CAGR=cagr, Vol=vol, Sharpe=sharpe, MaxDD=dd.min(), Ulcer=ulcer,
                Calmar=cagr / -dd.min(), worst_yr=yr.min(),
                y2008=yr.get(2008, np.nan), y2022=yr.get(2022, np.nan))
