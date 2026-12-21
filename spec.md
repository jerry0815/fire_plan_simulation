# Specification: Taiwan Lean-FIRE Dual-Trigger Simulator

## 1. Project Overview
Backtesting simulation suite for evaluating sequence-of-returns risk for an early retirement (FIRE) portfolio for Taiwan tax residents. It provides:
- **Yearly engine (`src/`)**: 50-year rolling wrapped-window backtester combining a dual-trigger guardrail (inspired by Guyton-Klinger, with fixed WR thresholds and single-year cuts), a 3-year cash tent, inflation-indexed Barista FIRE fallback income, and optional time-limited costs (e.g., 22-year child expenses). Includes a classic Guyton-Klinger (2006) comparison (`src/guyton_klinger.py`).
- **Daily engine (`src/daily/`)**: Daily trend-strategy FIRE simulator with cost-basis tracking, Taiwan AMT (overseas income >= 1M counted, 20% above inflation-indexed 7.5M exemption, paid next May), December gain harvesting, 5bp one-way turnover cost, and multiple-based / CPPI risky-sleeve allocation.
- **Website exporter (`scripts/export_site_data.py`)**: Exports schema-v1 `fire.json` and `fire_allocation.json` for `jerry0815.github.io`.

## 2. Shared Parameters (`src/config.py`)
- `HORIZON_YEARS = 50`
- `cash_tent_size_years = 3` (clamped at `min(first_year_cost * cash_tent_size_years, initial_capital)`)
- `tier_1_wr_threshold = 0.048` (triggers 30% single-year budget cut)
- `tier_2_wr_threshold = 0.070` (triggers 30% single-year budget cut + part-time work)
- `budget_cut_percentage = 0.30`
- `barista_annual_income = 240_000` (today's NTD, inflation-indexed each year with cumulative CPI)
- `VT_NET_DRAG = 0.007` (fund expense ratio ~0.06% + 30% US dividend withholding tax on ~2% yield)

## 3. Datasets (`data/`)
Yearly CSV files (`historical_returns.csv`, `historical_returns_vt.csv`, 1970–2025) contain:
- `Year` (YYYY)
- `Global_Market_Return` (annual total return as decimal, e.g. `-0.145`)
- `Inflation_Rate` (annual CPI-U change as decimal, e.g. `0.026`)
- `Cash_Yield` (annual 3-month T-bill yield as decimal, e.g. `0.041`)

Daily price cache (`data/daily/raw_prices.csv`, 1988–2026) stores Yahoo Finance closes/OHLC and interpolated pre-2001 gold prices.

## 4. Yearly Decumulation Loop (`src/decumulation.py`)
For each retirement year `t = 0 .. horizon - 1`:
1. **Inflation Adjustment**: Multiply `(initial_annual_budget + extra_budget[t])` by `cumulative_inflation` (from prior years' CPI) to obtain `target_budget`.
2. **Jan 1 Evaluation**: `total_portfolio = equity + cash_tent`; if depleted or `<= 0`, log `"Depleted"`. Otherwise `wr = target_budget / total_portfolio`.
3. **Guardrail State**:
   - **State A (`wr < 0.048`)**: `actual_spend = target_budget`, `barista_income = 0`.
   - **State B (`0.048 <= wr < 0.070`)**: `actual_spend = target_budget * (1 - 0.30)`, `barista_income = 0`.
   - **State C (`wr >= 0.070`)**: `actual_spend = target_budget * (1 - 0.30)`, `barista_income = barista_annual_income * cumulative_inflation`.
4. **Net Drain**: `required_withdrawal = max(actual_spend - barista_income, 0)`. Drain from `cash_tent` first, then `equity`.
5. **Apply Market Returns**: `equity *= (1 + returns[t] - annual_return_drag)`, `cash_tent *= (1 + cash_yields[t])`. Clamp to `0` and mark depleted if `equity + cash_tent <= 0`.

## 5. Success Tiers (`run_required_capital.py`)
Evaluated across all rolling starting years (`>= 95%` pass threshold):
- **Bare survival (`success_rate`)**: ending balance > 0 at year 50.
- **Tier A (`capped_work_success_rate`)**: survives and works fewer than 5 years.
- **Tier B (`comfortable_success_rate`)**: survives and never forced to work (0 Tier 2 years).
- **Tier C (`no_cut_success_rate`)**: survives and never cuts spending (0 Tier 1 or Tier 2 years).
