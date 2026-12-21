"""Daily FIRE engine: guardrails + cash tent on anniversaries, cost-basis tracking, Taiwan AMT
(overseas income >= 1M counted, 20% above 7.5M exemption, paid next May), December gain harvest,
and an optional wealth-dependent mix between a risky and a safe sleeve (policy = piecewise-linear
risky share as a function of the current multiple = total assets / current annual budget).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numba import njit

from ..config import ENGINE_PARAMS

INCOME_YIELD = {  # gross annual income yield used for the AMT overseas-income estimate
    "cash": None, "spx": 0.013, "ndx": 0.0, "ndx3x": 0.0, "vt": 0.02, "intl": 0.025, "em": 0.025,
    "itt": ("rate", 0.010), "ltt": ("rate", 0.015), "agg": ("rate", 0.012), "stt": ("rate", 0.003),
    "tips": ("rate", 0.005), "reit": 0.04, "hy": ("rate", 0.04), "gold": 0.0,
}


@dataclass
class FireParams:
    capital: float = 30_000_000
    budget: float = 500_000
    tent_years: float = float(ENGINE_PARAMS["cash_tent_size_years"])
    tier1: float = float(ENGINE_PARAMS["tier_1_wr_threshold"])
    tier2: float = float(ENGINE_PARAMS["tier_2_wr_threshold"])
    cut: float = float(ENGINE_PARAMS["budget_cut_percentage"])
    barista: float = float(ENGINE_PARAMS["barista_annual_income"])
    guardrails: bool = True
    amt: bool = True
    harvest: bool = True
    amt_threshold: float = 1_000_000
    amt_exempt: float = 7_500_000
    amt_rate: float = 0.20
    cost_bps: float = 5.0            # one-way turnover cost in bps (matching metrics.strat_returns)
    rebalance_band: float = 0.05     # min change of risky share before re-mixing sleeves
    ratchet: bool = False            # risky share may only go down (one-way de-risking)
    # Native CPPI/TIPP (used when cppi_mult > 0, overrides pol_x/pol_y):
    #   floor = max(cppi_floor x budget, tipp x peak assets); share = clip(mult*(1-floor/V), 0, cap)
    cppi_floor: float = 0.0
    cppi_mult: float = 0.0
    cppi_cap: float = 1.0
    tipp: float = 0.0
    pol_x: np.ndarray = field(default_factory=lambda: np.array([0.0, 1e9]))
    pol_y: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0]))


@njit(cache=True)
def _interp(x, xs, ys):
    if x <= xs[0]:
        return ys[0]
    for i in range(1, xs.shape[0]):
        if x <= xs[i]:
            f = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
            return ys[i - 1] + f * (ys[i] - ys[i - 1])
    return ys[-1]


@njit(cache=True)
def _sell_pro_rata(h, b, amount):
    tot = h.sum()
    if tot <= 0 or amount <= 0:
        return 0.0, 0.0
    amt = min(amount, tot)
    frac = amt / tot
    gain = 0.0
    for i in range(h.shape[0]):
        if h[i] > 0:
            s = h[i] * frac
            gain += s - b[i] * frac
            b[i] -= b[i] * frac
            h[i] -= s
    return gain, amt


@njit(cache=True)
def _rebalance(h, b, target, cost_rate=0.0):
    gain = 0.0
    turnover = 0.0
    for i in range(h.shape[0]):
        d = target[i] - h[i]
        turnover += abs(d)
        if d < 0:  # sell
            if h[i] > 0:
                frac = -d / h[i]
                gain += -d - b[i] * frac
                b[i] -= b[i] * frac
        else:
            b[i] += d
        h[i] = target[i]
    if cost_rate > 0.0 and turnover > 0.0:
        tot = h.sum()
        if tot > 0.0:
            cost = 0.5 * turnover * cost_rate
            scale = max(0.0, 1.0 - cost / tot)
            for i in range(h.shape[0]):
                h[i] *= scale
    return gain


@njit(cache=True)
def run_window(R, Wr, Ws, Y, cash_r, cash_y, month_start, year_end, may_first, anniv, infl_fac,
               capital, budget0, tent_years, tier1, tier2, cut, barista, guardrails, amt, harvest,
               amt_thr, amt_ex, amt_rate, band, pol_x, pol_y, ratchet,
               c_floor, c_mult, c_cap, tipp, cost_rate=0.0005):
    """Returns wealth path (T,), share path (T,), per-anniversary state (K,), taxes paid, depleted."""
    T, A = R.shape
    wealth = np.zeros(T)
    share_path = np.zeros(T)
    K = anniv.sum()
    states = np.zeros(K, np.int64)
    h = np.zeros(A)
    b = np.zeros(A)
    tent = min(budget0 * tent_years, capital) if guardrails else 0.0
    invest = capital - tent
    peak = capital
    if c_mult > 0:
        share = min(max(c_mult * (1 - max(c_floor * budget0, tipp * peak) / capital), 0.0), c_cap)
    else:
        share = _interp(capital / budget0, pol_x, pol_y)
    w0 = share * Wr[0] + (1 - share) * Ws[0]
    for i in range(A):
        h[i] = invest * w0[i]
        b[i] = h[i]
    oi = 0.0          # overseas income this calendar year
    tax_due = 0.0
    tax_paid = 0.0
    depleted = False
    k = 0
    budget = budget0
    for t in range(T):
        # ---- start of day t: annual withdrawal, taxes, re-mixing --------------------------
        if anniv[t]:
            budget = budget0 * infl_fac[k]
            total = h.sum() + tent
            st = 0
            spend = budget
            inc = 0.0
            if guardrails and total > 0:
                wr = budget / total
                if wr >= tier2:
                    st = 2
                    spend = budget * (1 - cut)
                    inc = barista * infl_fac[k]
                elif wr >= tier1:
                    st = 1
                    spend = budget * (1 - cut)
            need = max(spend - inc, 0.0)
            take = min(need, tent)
            tent -= take
            need -= take
            if need > 0:
                g, got = _sell_pro_rata(h, b, need)
                oi += g
                if got < need - 1e-6:
                    depleted = True
            states[k] = st if not depleted else 3
            k += 1
        if may_first[t] and tax_due > 0:
            take = min(tax_due, tent)
            tent -= take
            rest = tax_due - take
            got = 0.0
            if rest > 0:
                g, got = _sell_pro_rata(h, b, rest)
                oi += g
                if got < rest - 1e-6:
                    depleted = True
            tax_paid += take + got
            tax_due = 0.0
        V = h.sum()
        if V > 0:
            changed = False
            for i in range(A):
                if t > 0 and (Wr[t, i] != Wr[t - 1, i] or Ws[t, i] != Ws[t - 1, i]):
                    changed = True
                    break
            if month_start[t] or changed or t == 0:
                if c_mult > 0:
                    tot = V + tent
                    fl = max(c_floor * budget, tipp * peak)
                    new_share = min(max(c_mult * (1 - fl / tot), 0.0), c_cap)
                else:
                    new_share = _interp((V + tent) / budget, pol_x, pol_y)
                if ratchet and new_share > share:
                    new_share = share
                if abs(new_share - share) >= band or (new_share != share and (new_share == 0.0 or new_share == 1.0)):
                    share = new_share
                    changed = True
                if changed or month_start[t]:
                    tgt = (share * Wr[t] + (1 - share) * Ws[t]) * V
                    oi += _rebalance(h, b, tgt, cost_rate)
        # ---- market move ---------------------------------------------------------------
        for i in range(A):
            oi += h[i] * Y[t, i] / 252.0
            h[i] *= 1.0 + R[t, i]
            if h[i] < 0:
                h[i] = 0.0
        oi += tent * cash_y[t] / 252.0
        tent *= 1.0 + cash_r[t]
        # ---- December: harvest gains into the exemption, compute AMT --------------------
        if year_end[t]:
            ex = amt_ex * (infl_fac[k - 1] if k > 0 else 1.0)
            if amt and harvest:
                room = ex - max(oi, 0.0)
                if room > 0:
                    unreal = 0.0
                    for i in range(A):
                        if h[i] > b[i]:
                            unreal += h[i] - b[i]
                    if unreal > 0:
                        f = min(1.0, room / unreal)
                        for i in range(A):
                            if h[i] > b[i]:
                                g = (h[i] - b[i]) * f
                                b[i] += g
                                oi += g
            if amt and oi >= amt_thr:
                tax_due += amt_rate * max(oi - ex, 0.0)
            oi = 0.0
        wealth[t] = h.sum() + tent
        if wealth[t] > peak:
            peak = wealth[t]
        share_path[t] = share
        if depleted:
            wealth[t] = 0.0
    return wealth, share_path, states, tax_paid, depleted


class Universe:
    """Pre-computed arrays for the whole history; slice per window."""

    def __init__(self, rets: pd.DataFrame, px: pd.DataFrame, cpi_annual: pd.Series):
        from .strategies import ASSETS
        self.idx = rets.index
        self.assets = ASSETS
        self.R = rets[ASSETS].fillna(0.0).values
        rate = px["rate"].values
        Y = np.zeros_like(self.R)
        for j, a in enumerate(ASSETS):
            spec = INCOME_YIELD[a]
            if spec is None:
                Y[:, j] = rate
            elif isinstance(spec, tuple):
                Y[:, j] = rate + spec[1]
            else:
                Y[:, j] = spec
        self.Y = Y
        self.cash_r = rets["cash"].fillna(0.0).values
        self.cash_y = rate
        idx = self.idx
        ym = idx.year * 12 + idx.month
        self.month_start = np.r_[True, ym[1:] != ym[:-1]]
        self.year_end = np.r_[idx.year[1:] != idx.year[:-1], False]
        self.may_first = self.month_start & (idx.month == 5)
        self.cpi = cpi_annual

    def window(self, start: pd.Timestamp, years: int):
        i0 = self.idx.searchsorted(start)
        end = start + pd.DateOffset(years=years)
        i1 = self.idx.searchsorted(end)
        sl = slice(i0, i1)
        dates = self.idx[sl]
        anniv = np.zeros(len(dates), bool)
        for kk in range(years):
            j = dates.searchsorted(start + pd.DateOffset(years=kk))
            if j < len(dates):
                anniv[j] = True
        fac = [1.0]
        for kk in range(1, years + 1):
            y = (start + pd.DateOffset(years=kk - 1)).year
            fac.append(fac[-1] * (1 + self.cpi.get(y, 0.027)))
        # daily real deflator for reporting
        return sl, dates, anniv, np.array(fac)

    def run(self, Wr: np.ndarray, Ws: np.ndarray, start, years, p: FireParams):
        sl, dates, anniv, fac = self.window(start, years)
        out = run_window(self.R[sl], Wr[sl], Ws[sl], self.Y[sl], self.cash_r[sl], self.cash_y[sl],
                         self.month_start[sl], self.year_end[sl], self.may_first[sl], anniv, fac,
                         p.capital, p.budget, p.tent_years, p.tier1, p.tier2, p.cut, p.barista,
                         p.guardrails, p.amt, p.harvest, p.amt_threshold, p.amt_exempt, p.amt_rate,
                         p.rebalance_band, np.asarray(p.pol_x, float), np.asarray(p.pol_y, float), p.ratchet,
                         p.cppi_floor, p.cppi_mult, p.cppi_cap, p.tipp, p.cost_bps / 10000.0)
        wealth, share, states, tax, depleted = out
        # real deflator per day (step at anniversaries)
        k = np.cumsum(anniv) - 1
        defl = fac[np.clip(k, 0, len(fac) - 1)]
        return dict(dates=dates, wealth=wealth, real=wealth / defl, share=share, states=states,
                    tax=tax, depleted=depleted, budget_fac=fac)
