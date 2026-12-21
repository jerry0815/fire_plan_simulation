"""Guyton-Klinger (2006) decision rules, for comparison against the dual-trigger guardrail engine.

Rules implemented (Guyton & Klinger, "Decision Rules and Maximum Initial Withdrawal Rates",
Journal of Financial Planning, March 2006):

- Withdrawal (inflation) rule: each year the withdrawal rises with last year's inflation, EXCEPT
  that the raise is skipped after a year with a negative portfolio return if the current withdrawal
  rate is above the initial withdrawal rate. A skipped raise is never made up.
- Capital preservation rule: if the current withdrawal rate exceeds the initial rate by more than
  `guardrail` (20%), cut the withdrawal by `adjustment` (10%). Not applied in the final
  `preservation_off_years` (15) years of the horizon.
- Prosperity rule: if the current withdrawal rate falls more than `guardrail` (20%) below the
  initial rate, raise the withdrawal by `adjustment` (10%).

Unlike the dual-trigger engine, adjustments are persistent: a cut lowers every later year's
spending until a prosperity raise restores it. There is no part-time income.

The cash tent and drain order (cash first, then equity) are kept identical to the dual-trigger
engine so the comparison isolates the spending rule.
"""


def run_guyton_klinger(
    initial_capital: float,
    initial_annual_budget: float,
    cash_tent_years: float,
    returns: list[float],
    inflation: list[float],
    cash_yields: list[float],
    guardrail: float = 0.20,
    adjustment: float = 0.10,
    preservation_off_years: int = 15,
) -> list[dict]:
    horizon = len(returns)
    cash_tent = min(initial_annual_budget * cash_tent_years, initial_capital)
    equity = initial_capital - cash_tent
    initial_wr = initial_annual_budget / initial_capital
    withdrawal = initial_annual_budget
    cumulative_inflation = 1.0
    prev_return = 0.0
    depleted = False
    records: list[dict] = []

    for t in range(horizon):
        if t > 0:
            cumulative_inflation *= (1 + inflation[t - 1])
        target_budget = initial_annual_budget * cumulative_inflation
        total_portfolio = equity + cash_tent

        if depleted or total_portfolio <= 0:
            records.append({"year_index": t, "target_budget": target_budget, "actual_spend": 0.0,
                            "wr": None, "state": "Depleted", "end_portfolio": 0.0})
            equity = cash_tent = 0.0
            depleted = True
            continue

        state = "Hold"
        if t > 0:
            skip_raise = prev_return < 0 and (withdrawal / total_portfolio) > initial_wr
            if not skip_raise:
                withdrawal *= (1 + inflation[t - 1])
            else:
                state = "Freeze"
            wr = withdrawal / total_portfolio
            years_left = horizon - t
            if wr > initial_wr * (1 + guardrail) and years_left > preservation_off_years:
                withdrawal *= (1 - adjustment)
                state = "Cut"
            elif wr < initial_wr * (1 - guardrail):
                withdrawal *= (1 + adjustment)
                state = "Raise"
        wr = withdrawal / total_portfolio

        start_total = total_portfolio
        drain_from_cash = min(withdrawal, cash_tent)
        cash_tent -= drain_from_cash
        equity -= withdrawal - drain_from_cash
        equity *= (1 + returns[t])
        cash_tent *= (1 + cash_yields[t])
        end_portfolio = equity + cash_tent
        prev_return = (end_portfolio + withdrawal) / start_total - 1 if start_total > 0 else 0.0
        if end_portfolio <= 0:
            equity = cash_tent = end_portfolio = 0.0
            depleted = True

        records.append({"year_index": t, "target_budget": target_budget, "actual_spend": withdrawal,
                        "wr": wr, "state": state, "end_portfolio": end_portfolio})
    return records
