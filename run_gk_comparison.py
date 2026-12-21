"""Compare the dual-trigger guardrail engine with classic Guyton-Klinger (2006) decision rules.

Both engines see the same rolling 50-year windows, the same VT net-of-cost returns, the same cash tent
and drain order. Spending is measured as real consumption relative to the inflation-adjusted target
budget (1.0 = full lifestyle). For the dual-trigger engine, consumption in a cut year is the cut budget
whether or not part-time work pays for part of it.
"""
import os

import numpy as np
import pandas as pd

from src.backtest import load_historical_data, wrapped_window
from src.config import ENGINE_PARAMS, HORIZON_YEARS, VT_NET_DRAG
from src.decumulation import run_decumulation
from src.guyton_klinger import run_guyton_klinger
from src.scenarios import load_scenarios

SCENARIO = "single_taipei"
DATA = "data/historical_returns_vt.csv"
DRAG = VT_NET_DRAG
TABLE_WRS = [0.030, 0.035, 0.040, 0.045, 0.050, 0.055]
SWEEP_WRS = [round(0.020 + 0.001 * i, 4) for i in range(51)]  # 2.0% .. 7.0%
SUCCESS_THRESHOLD = 0.95


def _trial_metrics(consumption_ratio, survived, end_real_multiple, years_worked):
    c = np.array(consumption_ratio)
    return {
        "survived": survived,
        "mean_ratio": c.mean(),
        "min_ratio": c.min(),
        "years_below_90": int((c < 0.9 - 1e-9).sum()),
        "years_below_75": int((c < 0.75 - 1e-9).sum()),
        "years_worked": years_worked,
        "end_real_multiple": end_real_multiple,
    }


def run_trials(method, wr, annual_cost, df, horizon, params):
    capital = annual_cost / wr
    rows = []
    for s in range(len(df)):
        w = wrapped_window(df, s, horizon)
        returns = [r - params["annual_return_drag"] for r in w["Global_Market_Return"]]
        infl, cash = w["Inflation_Rate"].tolist(), w["Cash_Yield"].tolist()
        if method == "dual_trigger":
            recs = run_decumulation(capital, annual_cost, params["cash_tent_size_years"],
                                    params["tier_1_wr_threshold"], params["tier_2_wr_threshold"],
                                    params["budget_cut_percentage"], params["barista_annual_income"],
                                    returns, infl, cash)
            cut = params["budget_cut_percentage"]
            ratio = [0.0 if r["state"] == "Depleted" else (1 - cut if r["state"] in ("B", "C") else 1.0)
                     for r in recs]
            worked = sum(r["state"] == "C" for r in recs)
        else:
            recs = run_guyton_klinger(capital, annual_cost, params["cash_tent_size_years"], returns, infl, cash)
            ratio = [r["actual_spend"] / r["target_budget"] for r in recs]
            worked = 0
        survived = recs[-1]["end_portfolio"] > 0
        end_real = recs[-1]["end_portfolio"] / (recs[-1]["target_budget"] / annual_cost) / capital
        rows.append(_trial_metrics(ratio, survived, end_real, worked))
    return pd.DataFrame(rows)


def summarize(trials: pd.DataFrame) -> dict:
    return {
        "survival": trials["survived"].mean(),
        "median_mean_spend": trials["mean_ratio"].median(),
        "p5_min_spend": trials["min_ratio"].quantile(0.05),
        "worst_min_spend": trials["min_ratio"].min(),
        "avg_years_below_90": trials["years_below_90"].mean(),
        "avg_years_below_75": trials["years_below_75"].mean(),
        "avg_years_worked": trials["years_worked"].mean(),
        "median_end_real_multiple": trials["end_real_multiple"].median(),
    }


FLOORS = [0.0, 0.70, 0.80, 0.90]
METHODS = ("dual_trigger", "guyton_klinger")


def _safe_ok(trials: pd.DataFrame, floor: float) -> bool:
    """>= 95% of trials survive, never force work, and never consume below `floor`."""
    ok = trials["survived"] & (trials["years_worked"] == 0) & (trials["min_ratio"] >= floor - 1e-9)
    return ok.mean() >= SUCCESS_THRESHOLD


def safe_wr(method, annual_cost, df, horizon, params, floor):
    """Max WR in SWEEP_WRS that passes `_safe_ok` for `floor` (None if none does)."""
    return safe_wr_table(annual_cost, df, horizon, params, [floor], methods=(method,))[0][method]


def safe_wr_table(annual_cost, df, horizon, params, floors=FLOORS, methods=METHODS) -> list[dict]:
    """[{min_spend_floor, <method>: safe WR or None}] — each (method, WR) is simulated once for all floors."""
    best = {(m, f): None for m in methods for f in floors}
    for method in methods:
        for wr in SWEEP_WRS:
            t = run_trials(method, wr, annual_cost, df, horizon, params)
            for f in floors:
                if _safe_ok(t, f):
                    best[(method, f)] = wr
    return [{"min_spend_floor": f, **{m: best[(m, f)] for m in methods}} for f in floors]


def comparison_table(annual_cost, df, horizon, params, wrs=TABLE_WRS) -> pd.DataFrame:
    rows = []
    for wr in wrs:
        for method in METHODS:
            rows.append({"method": method, "initial_wr": wr,
                         **summarize(run_trials(method, wr, annual_cost, df, horizon, params))})
    return pd.DataFrame(rows)


def main(output_dir="output"):
    params = dict(ENGINE_PARAMS, annual_return_drag=DRAG)
    df = load_historical_data(DATA)
    cost = load_scenarios("config/scenarios.yaml")[SCENARIO].annual_cost
    table = comparison_table(cost, df, HORIZON_YEARS, params)
    safe = pd.DataFrame(safe_wr_table(cost, df, HORIZON_YEARS, params))
    os.makedirs(output_dir, exist_ok=True)
    table.to_csv(os.path.join(output_dir, "gk_comparison.csv"), index=False)
    safe.to_csv(os.path.join(output_dir, "gk_safe_wr.csv"), index=False)
    return table, safe


if __name__ == "__main__":
    table, safe = main()
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))
    print()
    print("safe WR (>=95% of trials: survive, no forced work, real spending never below floor):")
    print(safe.to_string(index=False))
