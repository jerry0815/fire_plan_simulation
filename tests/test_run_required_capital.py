import os
import pathlib

from run_required_capital import SUCCESS_TIERS, main


def test_main_produces_required_capital_table(tmp_path):
    repo_root = pathlib.Path(__file__).parent.parent
    datasets = [
        ("vt_gross", str(repo_root / "data" / "historical_returns_vt.csv"), 0.0),
        ("vt_net", str(repo_root / "data" / "historical_returns_vt.csv"), 0.007),
    ]

    result = main(
        scenarios_path=str(repo_root / "config" / "scenarios.yaml"),
        datasets=datasets,
        output_dir=str(tmp_path / "output"),
    )

    assert len(result) == 2 * 6 * len(SUCCESS_TIERS)
    assert os.path.exists(tmp_path / "output" / "required_capital.csv")
    valid = result.dropna()
    assert ((valid["required_capital_ntd"] - valid["first_year_cost_ntd"] / valid["safe_withdrawal_rate"]).abs() < 1).all()
    # return drag can only lower the safe withdrawal rate, i.e. raise required capital
    pivot = result.pivot_table(index=["scenario", "tier"], columns="dataset", values="safe_withdrawal_rate")
    assert (pivot["vt_net"] <= pivot["vt_gross"]).all()
