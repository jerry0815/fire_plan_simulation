from dataclasses import dataclass

import yaml


@dataclass
class Scenario:
    name: str
    annual_cost: float  # permanent annual cost (today's NTD), lasts the whole horizon
    current_capital: float
    current_age: int
    monthly_work_income: float
    # time-limited extra costs: tuple of (annual_cost, years), counted from the first retirement year
    temporary_costs: tuple = ()

    @property
    def first_year_cost(self) -> float:
        return self.annual_cost + sum(cost for cost, years in self.temporary_costs if years > 0)

    def extra_budget_schedule(self, horizon: int) -> list[float]:
        """Extra annual budget (today's NTD, before inflation) for each retirement year index."""
        return [
            sum(cost for cost, years in self.temporary_costs if t < years)
            for t in range(horizon)
        ]


def _load_temporary_costs(key: str, raw_temp) -> tuple:
    if raw_temp is None:
        return ()
    entries = []
    for label, entry in raw_temp.items():
        if not isinstance(entry, dict) or "years" not in entry or "monthly_costs_ntd" not in entry:
            raise ValueError(
                f"scenario '{key}' temporary_costs.{label} needs 'years' and 'monthly_costs_ntd'"
            )
        years = entry["years"]
        if not isinstance(years, int) or years < 0:
            raise ValueError(f"scenario '{key}' temporary_costs.{label}.years must be a non-negative integer")
        entries.append((sum(entry["monthly_costs_ntd"].values()) * 12, years))
    return tuple(entries)


def load_scenarios(path: str) -> dict[str, Scenario]:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    scenarios: dict[str, Scenario] = {}
    for key, cfg in raw.items():
        monthly_costs = cfg.get("monthly_costs_ntd")
        if monthly_costs is None:
            raise ValueError(f"scenario '{key}' missing 'monthly_costs_ntd'")

        placeholders = cfg.get("placeholders")
        if placeholders is None:
            raise ValueError(f"scenario '{key}' missing 'placeholders'")

        for field in ("current_capital_ntd", "current_age", "monthly_work_income_ntd"):
            if field not in placeholders:
                raise ValueError(f"scenario '{key}' missing placeholders.{field}")

        annual_cost = sum(monthly_costs.values()) * 12
        scenarios[key] = Scenario(
            name=key,
            annual_cost=annual_cost,
            current_capital=placeholders["current_capital_ntd"],
            current_age=placeholders["current_age"],
            monthly_work_income=placeholders["monthly_work_income_ntd"],
            temporary_costs=_load_temporary_costs(key, cfg.get("temporary_costs")),
        )
    return scenarios
