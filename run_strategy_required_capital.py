"""Required FIRE capital per scenario under the trend strategies from docs/research (TQQQ-based D, trend VT).

Uses the yearly engine with the annual strategy returns in docs/research/historical_returns_strategies.csv
(1990-2024; already net of fees and 30% US withholding, NOT of Taiwan AMT). Every dataset here shares
the same years, inflation and cash yield, so differences come from the strategy alone.

Rough comparison only: the yearly engine misses intra-year entries/exits, AMT timing and monthly
rebalancing, and a 50-year horizon on 35 years of data wraps around for every start year.
"""
import os

import pandas as pd

from run_required_capital import SUCCESS_TIERS, required_capital_rows
from src.config import HORIZON_YEARS
from src.report import write_summary_csv
from src.scenarios import load_scenarios

STRATEGY_CSV = "docs/research/historical_returns_strategies.csv"
WITHDRAWAL_RATES = [round(0.015 + 0.001 * i, 4) for i in range(86)]  # 1.5% .. 10.0% step 0.1%

# D haircut stress test from FIRE_research_round2.md 2.3: D's CAGR pushed down to ~14.6%.
D_HAIRCUT_TARGET_CAGR = 0.146
# Rough Taiwan AMT sensitivity for 1x trend strategies (research: ~0.2-0.5% of assets per year).
AMT_DRAG = 0.003


def _cagr(series: pd.Series) -> float:
    return (1 + series).prod() ** (1 / len(series)) - 1


def load_strategy_frame(path: str = STRATEGY_CSV) -> pd.DataFrame:
    df = pd.read_csv(path).dropna(subset=["Inflation_Rate", "Cash_Yield"]).reset_index(drop=True)
    factor = (1 + D_HAIRCUT_TARGET_CAGR) / (1 + _cagr(df["D_3x"]))
    df["D_3x_haircut"] = (1 + df["D_3x"]) * factor - 1
    low_risk = 0.5 * df["A1_Dsig_SPX1x"] + 0.5 * df["VTATR_bond"]
    df["A1_VTATR"] = low_risk
    df["D30_lowrisk70"] = 0.3 * df["D_3x"] + 0.7 * low_risk
    df["D30hc_lowrisk70"] = 0.3 * df["D_3x_haircut"] + 0.7 * low_risk
    return df


# (label, strategy column, annual_return_drag)
STRATEGIES = [
    ("VT_bh", "VT_bh", 0.0),
    ("VTATR_bond", "VTATR_bond", 0.0),
    ("A1", "A1_Dsig_SPX1x", 0.0),
    ("A1+VTATR", "A1_VTATR", 0.0),
    ("30%D+70%(A1+VTATR)", "D30_lowrisk70", 0.0),
    ("30%D_hc+70%(A1+VTATR)", "D30hc_lowrisk70", 0.0),
    ("100%D", "D_3x", 0.0),
    ("100%D_hc", "D_3x_haircut", 0.0),
    ("A1+VTATR (AMT 0.3%)", "A1_VTATR", AMT_DRAG),
]


def build_datasets(frame: pd.DataFrame, strategies: list = STRATEGIES) -> list:
    datasets = []
    for label, column, drag in strategies:
        sub = frame[["Year", column, "Inflation_Rate", "Cash_Yield"]].rename(columns={column: "Global_Market_Return"})
        datasets.append((label, sub.reset_index(drop=True), drag))
    return datasets


def main(
    scenarios_path: str = "config/scenarios.yaml",
    strategy_csv: str = STRATEGY_CSV,
    output_dir: str = "output",
    horizon_years: int = HORIZON_YEARS,
    strategies: list = STRATEGIES,
):
    datasets = build_datasets(load_strategy_frame(strategy_csv), strategies)
    result = required_capital_rows(
        load_scenarios(scenarios_path), datasets, horizon_years, withdrawal_rates=WITHDRAWAL_RATES
    )
    os.makedirs(output_dir, exist_ok=True)
    write_summary_csv(result, os.path.join(output_dir, "strategy_required_capital.csv"))
    return result


if __name__ == "__main__":
    result = main()
    order = [label for label, _c, _d in STRATEGIES]
    for success_column, label in SUCCESS_TIERS:
        sub = result[result["tier"] == success_column]
        print(f"-- tier {label} (>= 95% success, {HORIZON_YEARS} years, 1990-2024 data) --")
        wr = sub.pivot(index="dataset", columns="scenario", values="safe_withdrawal_rate").loc[order] * 100
        cap = sub.pivot(index="dataset", columns="scenario", values="required_capital_ntd").loc[order] / 10_000
        print("safe withdrawal rate (%):")
        print(wr.round(1).to_string())
        print("required capital (10k NTD / 萬):")
        print(cap.round(0).to_string())
        print()
