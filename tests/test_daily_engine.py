import numpy as np
import pandas as pd

import pytest

from src.daily.engine import FireParams, run_window
from src.daily.strategies import d_signal, trend_with_bond_exit


def _run(R, p: FireParams, W=None, years=2, Y=None, fac=None):
    T, A = R.shape
    W = np.ones((T, A)) / A if W is None else W
    Y = np.zeros((T, A)) if Y is None else Y
    idx = pd.bdate_range("2001-01-01", periods=T)
    ym = idx.year * 12 + idx.month
    ms = np.r_[True, ym[1:] != ym[:-1]]
    ye = np.r_[idx.year[1:] != idx.year[:-1], False]
    may = ms & (idx.month == 5)
    anniv = np.zeros(T, bool)
    for k in range(years):
        anniv[idx.searchsorted(pd.Timestamp("2001-01-01") + pd.DateOffset(years=k))] = True
    if fac is None:
        fac = np.ones(years + 1)
    return run_window(R, W, W, Y, np.zeros(T), np.zeros(T), ms, ye, may, anniv, np.asarray(fac, float),
                      p.capital, p.budget, p.tent_years, p.tier1, p.tier2, p.cut, p.barista,
                      p.guardrails, p.amt, p.harvest, p.amt_threshold, p.amt_exempt, p.amt_rate,
                      p.rebalance_band, p.pol_x, p.pol_y, p.ratchet, p.cppi_floor, p.cppi_mult,
                      p.cppi_cap, p.tipp, p.cost_bps / 10000.0)


def test_flat_returns_only_withdrawals():
    T = 520
    p = FireParams(capital=10_000_000, budget=300_000, amt=False)
    w, share, states, tax, dep = _run(np.zeros((T, 2)), p)
    assert np.isclose(w[-1], 10_000_000 - 2 * 300_000)
    assert (states == 0).all() and tax == 0 and not dep


def test_guardrail_tier2_triggers_work():
    p = FireParams(capital=4_000_000, budget=300_000, amt=False)  # WR 7.5% >= tier2
    _, _, states, _, _ = _run(np.zeros((300, 1)), p, years=1)
    assert states[0] == 2


def test_barista_income_is_inflation_indexed():
    # Year 0: capital 5M, budget 400k (WR 8% >= 7% -> cut 30% = 280k, barista 240k -> drain 40k)
    # Year 1: infl_fac = 2.0 -> budget 800k, cut -> 560k, indexed barista 480k -> drain 80k
    # Total drain = 120k (would be 360k if barista were unindexed).
    T = 520
    p = FireParams(capital=5_000_000, budget=400_000, barista=240_000, amt=False, cost_bps=0.0)
    w, _, states, _, _ = _run(np.zeros((T, 1)), p, years=2, fac=[1.0, 2.0, 2.0])
    assert (states == 2).all()
    assert np.isclose(w[-1], 5_000_000 - 120_000)


def test_amt_charged_on_large_realized_gain():
    # asset doubles, then strategy switches to cash -> realise 10M gain; harvest off
    T = 400
    R = np.zeros((T, 2))
    R[5, 0] = 1.0
    W = np.zeros((T, 2))
    W[:, 0] = 1.0
    W[100:, 0] = 0.0
    W[100:, 1] = 1.0
    p = FireParams(capital=10_000_000, budget=1, guardrails=False, harvest=False)
    w, _, _, tax, _ = _run(R, p, W=W)
    assert np.isclose(tax, 0.2 * (10_000_000 - 7_500_000), rtol=1e-6)
    # 5bp turnover cost applied on 100% switch (20M * 0.0005 = 10,000)
    assert np.isclose(w[-1], 20_000_000 - 10_000 - tax - 2, rtol=1e-6)


def test_may_amt_depletion_marks_depleted_and_caps_tax_paid():
    # Asset grows +100% then switches (realises 10M gain -> 500k AMT due next May),
    # then crashes -99% before May so portfolio cannot cover the 500k tax bill.
    T = 400
    R = np.zeros((T, 2))
    R[5, 0] = 1.0
    R[200, 1] = -0.99
    W = np.zeros((T, 2))
    W[:, 0] = 1.0
    W[100:, 0] = 0.0
    W[100:, 1] = 1.0
    p = FireParams(capital=10_000_000, budget=1, guardrails=False, harvest=False, cost_bps=0.0)
    w, _, _, tax_paid, dep = _run(R, p, W=W)
    assert dep is True
    assert w[-1] == 0.0
    assert tax_paid < 500_000


def test_harvest_uses_exemption_without_tax():
    T = 400
    R = np.zeros((T, 1))
    R[5, 0] = 0.5
    p = FireParams(capital=10_000_000, budget=1, guardrails=False, harvest=True)
    _, _, _, tax, _ = _run(R, p)
    assert tax == 0.0


def test_cppi_share_zero_below_floor():
    p = FireParams(capital=10_000_000, budget=500_000, amt=False, cppi_floor=25, cppi_mult=2.0)
    _, share, _, _, _ = _run(np.zeros((300, 1)), p, years=1)
    assert share[0] == 0.0  # 20x < 25x floor


def test_trend_with_bond_exit_rejects_same_asset():
    idx = pd.bdate_range("2020-01-01", periods=10)
    sig = pd.Series(True, index=idx)
    with pytest.raises(ValueError, match="must differ"):
        trend_with_bond_exit(sig, sig, risk_asset="itt", bond="itt")


def test_d_signal_cooldown_and_reentry_without_fresh_breakout():
    # Uptrend enters above upper band, then drops 9% (stop triggers, stays above lower band),
    # then holds flat inside the band through 60d cooldown -> must re-enter on day 61.
    n = 340
    idx = pd.bdate_range("2020-01-01", periods=n)
    c = np.concatenate([
        100.0 + np.arange(250) * 0.2,       # rising to 149.8 (well above SMA+2.5*ATR)
        np.full(90, 149.8 * 0.91),          # 9% drop -> stop fires, stays above lower band
    ])
    px = pd.DataFrame({
        "spx_c": c, "spx_h": c + 0.5, "spx_l": c - 0.5,
        "ndx_c": c, "ndx_h": c + 0.5, "ndx_l": c - 0.5,
    }, index=idx)
    sig = d_signal(px, n=200, k=2.5, stop=0.08, lockout=60, use_stop=True)
    assert sig.iloc[249] is np.bool_(True)
    assert sig.iloc[250] is np.bool_(False)          # stop triggered on close 250 (no extra 1-day lag)
    assert not sig.iloc[250:311].any()               # exit day + 60 cooldown days = 61 False days
    assert sig.iloc[311] is np.bool_(True)           # re-enters immediately when trend still True
