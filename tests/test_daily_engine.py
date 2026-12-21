import numpy as np
import pandas as pd

from src.daily.engine import FireParams, run_window


def _run(R, p: FireParams, W=None, years=2, Y=None):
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
    fac = np.ones(years + 1)
    return run_window(R, W, W, Y, np.zeros(T), np.zeros(T), ms, ye, may, anniv, fac,
                      p.capital, p.budget, p.tent_years, p.tier1, p.tier2, p.cut, p.barista,
                      p.guardrails, p.amt, p.harvest, p.amt_threshold, p.amt_exempt, p.amt_rate,
                      p.rebalance_band, p.pol_x, p.pol_y, p.ratchet, p.cppi_floor, p.cppi_mult,
                      p.cppi_cap, p.tipp)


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
