import pytest

from src.guyton_klinger import run_guyton_klinger


def _run(capital, budget, returns, inflation, **kw):
    n = len(returns)
    return run_guyton_klinger(capital, budget, 0, returns, inflation, [0.0] * n, **kw)


def test_inflation_raise_in_normal_year():
    recs = _run(1_000_000, 40_000, [0.10, 0.10], [0.05, 0.0], preservation_off_years=0)
    assert recs[1]["actual_spend"] == pytest.approx(42_000)
    assert recs[1]["state"] == "Hold"


def test_raise_skipped_after_loss_when_wr_above_initial():
    # year 0 loses 20% -> year 1 WR above initial 4% -> no inflation raise
    recs = _run(1_000_000, 40_000, [-0.20, 0.0], [0.05, 0.0], preservation_off_years=0)
    assert recs[1]["state"] in ("Freeze", "Cut")
    assert recs[1]["actual_spend"] <= 40_000


def test_capital_preservation_cut_is_persistent():
    # big loss pushes WR well above 1.2x initial -> 10% cut, and it carries into later years
    recs = _run(1_000_000, 40_000, [-0.40, 0.0, 0.0], [0.0, 0.0, 0.0], preservation_off_years=0)
    assert recs[1]["state"] == "Cut"
    assert recs[1]["actual_spend"] == pytest.approx(36_000)
    assert recs[2]["actual_spend"] <= 36_000


def test_preservation_rule_off_in_final_years():
    recs = _run(1_000_000, 40_000, [-0.40, 0.0], [0.0, 0.0], preservation_off_years=15)
    assert recs[1]["state"] != "Cut"


def test_prosperity_raise():
    recs = _run(1_000_000, 40_000, [0.60, 0.0], [0.0, 0.0], preservation_off_years=0)
    assert recs[1]["state"] == "Raise"
    assert recs[1]["actual_spend"] == pytest.approx(44_000)
