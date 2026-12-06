"""Required FIRE capital per scenario: annual_cost / safe withdrawal rate, across return datasets."""
import os

import pandas as pd

from src.backtest import load_historical_data, run_withdrawal_rate_sweep
from src.config import ENGINE_PARAMS, HORIZON_YEARS
from src.report import write_summary_csv
from src.scenarios import load_scenarios

WITHDRAWAL_RATES = [round(0.015 + 0.001 * i, 4) for i in range(66)]  # 1.5% .. 8.0% step 0.1%
SUCCESS_THRESHOLD = 0.95

# VT: ~0.07% expense ratio + ~2% dividend yield x 30% US withholding for non-US-person Taiwan residents.
VT_NET_DRAG = 0.007

# (label, csv path, annual_return_drag)
DATASETS = [
    ("sp500_gross", "data/historical_returns.csv", 0.0),
    ("vt_gross", "data/historical_returns_vt.csv", 0.0),
    ("vt_net", "data/historical_returns_vt.csv", VT_NET_DRAG),
]

# (success column, console label)
SUCCESS_TIERS = [
    ("capped_work_success_rate", "A: cuts ok, < 5 years of forced work"),
    ("comfortable_success_rate", "B: cuts ok, never forced back to work"),
    ("no_cut_success_rate", "C: never cut spending"),
]


def required_capital_table(sweep_df: pd.DataFrame, annual_cost: float, threshold: float) -> list[dict]:
    rows = []
    for success_column, _label in SUCCESS_TIERS:
        safe = sweep_df[sweep_df[success_column] >= threshold]
        safe_wr = safe["withdrawal_rate"].max() if not safe.empty else float("nan")
        rows.append({
            "tier": success_column,
            "safe_withdrawal_rate": safe_wr,
            "required_capital_ntd": annual_cost / safe_wr if safe_wr == safe_wr else float("nan"),
        })
    return rows


def main(
    scenarios_path: str = "config/scenarios.yaml",
    datasets: list = DATASETS,
    output_dir: str = "output",
    horizon_years: int = HORIZON_YEARS,
):
    scenarios = load_scenarios(scenarios_path)
    rows = []
    for dataset_label, csv_path, drag in datasets:
        historical_df = load_historical_data(csv_path)
        params = dict(ENGINE_PARAMS, annual_return_drag=drag)
        for scenario_name, scenario in scenarios.items():
            sweep = run_withdrawal_rate_sweep(scenario, WITHDRAWAL_RATES, historical_df, horizon_years, params)
            for row in required_capital_table(sweep, scenario.first_year_cost, SUCCESS_THRESHOLD):
                rows.append({
                    "dataset": dataset_label,
                    "scenario": scenario_name,
                    "annual_cost_ntd": scenario.annual_cost,
                    "first_year_cost_ntd": scenario.first_year_cost,
                    **row,
                })
    result = pd.DataFrame(rows)
    os.makedirs(output_dir, exist_ok=True)
    write_summary_csv(result, os.path.join(output_dir, "required_capital.csv"))
    return result


if __name__ == "__main__":
    result = main()
    for success_column, label in SUCCESS_TIERS:
        sub = result[result["tier"] == success_column]
        print(f"-- tier {label} (>= {SUCCESS_THRESHOLD:.0%} success, {HORIZON_YEARS} years) --")
        wr = sub.pivot(index="scenario", columns="dataset", values="safe_withdrawal_rate") * 100
        cap = sub.pivot(index="scenario", columns="dataset", values="required_capital_ntd") / 10_000
        print("safe withdrawal rate (%):")
        print(wr.round(2).to_string())
        print("required capital (10k NTD / 萬):")
        print(cap.round(0).to_string())
        print()
