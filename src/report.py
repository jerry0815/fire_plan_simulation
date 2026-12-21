import pandas as pd


def _pyplot():
    """Import matplotlib lazily so CSV-only callers (e.g. the site-data exporter) don't need it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def build_summary_table(all_results: dict) -> pd.DataFrame:
    rows = []
    for (scenario_name, years_worked), agg in all_results.items():
        row = {"scenario": scenario_name, "years_worked": years_worked}
        row.update(agg)
        rows.append(row)
    return (
        pd.DataFrame(rows)
        .sort_values(["scenario", "years_worked"])
        .reset_index(drop=True)
    )


def write_summary_csv(summary_df: pd.DataFrame, path: str) -> None:
    summary_df.to_csv(path, index=False)


def plot_success_rate(summary_df: pd.DataFrame, path: str) -> None:
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(8, 5))
    for scenario_name, group in summary_df.groupby("scenario"):
        group = group.sort_values("years_worked")
        ax.plot(group["years_worked"], group["success_rate"] * 100, marker="o", label=scenario_name)
    ax.set_xlabel("Years Worked Before FIRE")
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("Retirement Success Rate vs. Years Worked")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(path)
    plt.close(fig)


def plot_wr_success_rate(
    summary_df: pd.DataFrame,
    path: str,
    success_column: str = "success_rate",
    title: str = "Retirement Success Rate vs. Withdrawal Rate",
) -> None:
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(8, 5))
    for scenario_name, group in summary_df.groupby("scenario"):
        group = group.sort_values("withdrawal_rate")
        ax.plot(group["withdrawal_rate"] * 100, group[success_column] * 100, marker="o", label=scenario_name)
    ax.axhline(95, color="gray", linestyle=":", linewidth=1, label="95% success")
    ax.set_xlabel("Nominal Starting Withdrawal Rate (%)")
    ax.set_ylabel("Success Rate (%)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.savefig(path)
    plt.close(fig)


def plot_safe_wr_vs_years_worked(safe_df: pd.DataFrame, path: str, title: str) -> None:
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(8, 5))
    for scenario_name, group in safe_df.groupby("scenario"):
        group = group.sort_values("years_worked")
        ax.plot(group["years_worked"], group["safe_withdrawal_rate"] * 100, marker="o", label=scenario_name)
    ax.set_xlabel("Years Worked Before FIRE")
    ax.set_ylabel("Safe Withdrawal Rate (%)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.savefig(path)
    plt.close(fig)


def plot_ending_balance(summary_df: pd.DataFrame, path: str) -> None:
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(8, 5))
    for scenario_name, group in summary_df.groupby("scenario"):
        group = group.sort_values("years_worked")
        ax.plot(group["years_worked"], group["median_ending_balance"], marker="o", label=f"{scenario_name} (median)")
        ax.plot(group["years_worked"], group["p10_ending_balance"], marker="x", linestyle="--", label=f"{scenario_name} (p10)")
    ax.set_xlabel("Years Worked Before FIRE")
    ax.set_ylabel("Ending Portfolio Balance (NTD)")
    ax.set_title("Ending Balance vs. Years Worked")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.savefig(path)
    plt.close(fig)
