"""Shared simulation parameters used by every run_*.py entrypoint."""

ENGINE_PARAMS = {
    "cash_tent_size_years": 3,
    "tier_1_wr_threshold": 0.048,
    "tier_2_wr_threshold": 0.070,
    "budget_cut_percentage": 0.30,
    "barista_annual_income": 240_000,  # today's NTD; inflation-indexed each year
    # Annual drag subtracted from equity returns (fund fees + dividend withholding tax). 0 = gross returns.
    "annual_return_drag": 0.0,
}
HORIZON_YEARS = 50
