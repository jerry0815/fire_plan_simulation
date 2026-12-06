import textwrap
import pytest
from src.scenarios import load_scenarios, Scenario

def test_load_scenarios_computes_annual_cost_and_placeholders(tmp_path):
    yaml_content = textwrap.dedent("""
        single_taipei:
          monthly_costs_ntd:
            rent: 13000
            food: 9000
          placeholders:
            current_capital_ntd: 500000
            current_age: 40
            monthly_work_income_ntd: 40000
    """)
    config_path = tmp_path / "scenarios.yaml"
    config_path.write_text(yaml_content, encoding="utf-8")

    scenarios = load_scenarios(str(config_path))

    assert set(scenarios.keys()) == {"single_taipei"}
    s = scenarios["single_taipei"]
    assert isinstance(s, Scenario)
    assert s.name == "single_taipei"
    assert s.annual_cost == (13000 + 9000) * 12
    assert s.current_capital == 500000
    assert s.current_age == 40
    assert s.monthly_work_income == 40000


def test_load_scenarios_missing_field_raises(tmp_path):
    yaml_content = textwrap.dedent("""
        single_taipei:
          monthly_costs_ntd:
            rent: 13000
          placeholders:
            current_age: 40
            monthly_work_income_ntd: 40000
    """)
    config_path = tmp_path / "scenarios.yaml"
    config_path.write_text(yaml_content, encoding="utf-8")

    with pytest.raises(ValueError, match="current_capital_ntd"):
        load_scenarios(str(config_path))


def test_load_scenarios_temporary_costs(tmp_path):
    yaml_content = textwrap.dedent("""
        family:
          monthly_costs_ntd:
            rent: 20000
          temporary_costs:
            child:
              years: 2
              monthly_costs_ntd:
                education: 5000
                food: 5000
          placeholders:
            current_capital_ntd: 0
            current_age: 35
            monthly_work_income_ntd: 40000
    """)
    config_path = tmp_path / "scenarios.yaml"
    config_path.write_text(yaml_content, encoding="utf-8")

    s = load_scenarios(str(config_path))["family"]

    assert s.annual_cost == 240_000
    assert s.temporary_costs == ((120_000, 2),)
    assert s.first_year_cost == 360_000
    assert s.extra_budget_schedule(4) == [120_000, 120_000, 0, 0]


def test_load_scenarios_temporary_costs_missing_years_raises(tmp_path):
    yaml_content = textwrap.dedent("""
        family:
          monthly_costs_ntd:
            rent: 20000
          temporary_costs:
            child:
              monthly_costs_ntd:
                education: 5000
          placeholders:
            current_capital_ntd: 0
            current_age: 35
            monthly_work_income_ntd: 40000
    """)
    config_path = tmp_path / "scenarios.yaml"
    config_path.write_text(yaml_content, encoding="utf-8")

    with pytest.raises(ValueError, match="temporary_costs.child"):
        load_scenarios(str(config_path))
