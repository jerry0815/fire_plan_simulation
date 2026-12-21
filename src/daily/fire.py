"""Rolling-window FIRE runs on the daily engine + summary statistics."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from .engine import FireParams, Universe


def load_cpi(path="data/historical_returns.csv") -> pd.Series:
    df = pd.read_csv(path)
    return df.set_index("Year")["Inflation_Rate"].dropna()


def monthly_starts(first="1993-01-01", last="2006-12-01"):
    return list(pd.date_range(first, last, freq="MS"))


def run_rolling(u: Universe, Wr: pd.DataFrame, Ws: pd.DataFrame | None, starts, years,
                p: FireParams) -> pd.DataFrame:
    Wr_ = Wr[u.assets].values
    Ws_ = (Ws if Ws is not None else Wr)[u.assets].values
    rows = []
    for s in starts:
        o = u.run(Wr_, Ws_, s, years, p)
        w, real, st = o["wealth"], o["real"], o["states"]
        peak = np.maximum.accumulate(w)
        dd = (w / np.where(peak > 0, peak, 1) - 1).min()
        work = int((st == 2).sum())
        rows.append(dict(
            start=s, depleted=bool(o["depleted"]), cut_years=int((st >= 1).sum()),
            work_years=work, max_dd=dd, real_min=real.min() / p.capital,
            real_end=real[-1] / p.capital, nominal_end=w[-1], tax=o["tax"],
            avg_share=float(o["share"].mean()),
            below_2_3=bool((real < p.capital * 2 / 3).any()),
            below_half=bool((real < p.capital * 0.5).any()),
            real_end_lt_start=bool(real[-1] < p.capital),
        ))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, p: FireParams) -> dict:
    return {
        "P(兼職)": (df.work_years > 0).mean(),
        "兼職最長": df.work_years.max(),
        "P(砍預算)": (df.cut_years > 0).mean(),
        "P(耗盡)": df.depleted.mean(),
        "P(實質跌破2/3)": df.below_2_3.mean(),
        "P(實質跌破1/2)": df.below_half.mean(),
        "最大回撤(最差)": df.max_dd.min(),
        "最大回撤(中位)": df.max_dd.median(),
        "實質最低(最差,倍起始)": df.real_min.min(),
        "期末實質中位(倍起始)": df.real_end.median(),
        "期末實質P10(倍起始)": df.real_end.quantile(0.10),
        "期末實質最差(倍起始)": df.real_end.min(),
        "P(期末實質<起始)": df.real_end_lt_start.mean(),
        "累計稅中位(萬)": df.tax.median() / 1e4,
        "平均D比重": df.avg_share.mean(),
    }


def with_(p: FireParams, **kw) -> FireParams:
    return dataclasses.replace(p, **kw)
