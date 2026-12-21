import pytest

from run_strategy_required_capital import _cagr, build_datasets, load_strategy_frame, main


def test_load_strategy_frame_builds_blends_and_haircut():
    df = load_strategy_frame()
    assert df["Inflation_Rate"].notna().all()  # 2025 row (no CPI) dropped
    assert _cagr(df["D_3x_haircut"]) == pytest.approx(0.146, abs=1e-6)
    low = 0.5 * df["A1_Dsig_SPX1x"] + 0.5 * df["VTATR_bond"]
    assert (df["D30_lowrisk70"] - (0.3 * df["D_3x"] + 0.7 * low)).abs().max() < 1e-12


def test_main_small_run(tmp_path):
    strategies = [("VT_bh", "VT_bh", 0.0), ("A1+VTATR", "A1_VTATR", 0.0)]
    result = main(output_dir=str(tmp_path), horizon_years=20, strategies=strategies)
    assert (tmp_path / "strategy_required_capital.csv").exists()
    assert set(result["dataset"]) == {"VT_bh", "A1+VTATR"}
    assert len(build_datasets(load_strategy_frame(), strategies)) == 2
