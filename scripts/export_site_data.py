"""Export the datasets shown on jerry0815.github.io (/fire/) as schema-v1 envelopes.

    python scripts/export_site_data.py --out <dir>

Run from the repo root. Needs only numpy, pandas and pyyaml; reads committed data only (no network)
and uses the yearly engine (not src.daily, which needs numba). Writes exactly two files into <dir>:

- fire.json             required capital, WR sweep, sensitivity, Guyton-Klinger comparison
- fire_allocation.json  D-share summary and low-risk strategy table (docs/research round 2)

The site-side contract is DATA_CONTRACT.md in the website repo.
"""
import argparse
import datetime as dt
import decimal
import json
import math
import os
import re
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import run_gk_comparison as gk  # noqa: E402
from run_required_capital import (  # noqa: E402
    DATASETS,
    SUCCESS_TIERS,
    VT_NET_DRAG,
    required_capital_rows,
)
from src.backtest import load_historical_data, run_withdrawal_rate_sweep  # noqa: E402
from src.config import ENGINE_PARAMS, HORIZON_YEARS  # noqa: E402
from src.scenarios import load_scenarios  # noqa: E402

SCHEMA_VERSION = 1
SOURCE_REPO = "jerry0815/fire_plan_simulation"
SCENARIOS_PATH = "config/scenarios.yaml"
VT_PATH = "data/historical_returns_vt.csv"
RESEARCH_DIR = "docs/research"
RESULTS_DIR = os.path.join(RESEARCH_DIR, "results")

# ---------------------------------------------------------------------------------------------
# fire.json
# ---------------------------------------------------------------------------------------------

# Display order and Traditional Chinese labels used on the site.
SCENARIO_LABELS = {
    "single_taichung": "單身・台中",
    "single_taipei": "單身・台北",
    "couple_taichung": "夫妻・台中",
    "couple_taipei": "夫妻・台北",
    "couple_child_taichung": "夫妻+1孩・台中",
    "couple_child_taipei": "夫妻+1孩・台北",
}

FOCUS_SCENARIO = "single_taipei"  # sweep / sensitivity / GK use this scenario on VT net of costs
SWEEP_WRS = [round(0.02 + 0.0025 * i, 4) for i in range(25)]  # 2.00% .. 8.00% step 0.25%
SWEEP_COLUMNS = [
    "success_rate",
    "capped_work_success_rate",
    "comfortable_success_rate",
    "no_cut_success_rate",
    "avg_years_tier1_cut",
    "avg_years_tier2_worked",
]
SENS_TIER_KEYS = {"capped_work_success_rate": "A", "comfortable_success_rate": "B", "no_cut_success_rate": "C"}
VT_NAV_2009 = 0.341  # VT actual 2009 NAV total return; the proxy CSV has 32.4%


def _sens_baseline(df):
    return df, {}


def _sens_2009(df):
    df = df.copy()
    df.loc[df["Year"] == 2009, "Global_Market_Return"] = VT_NAV_2009
    return df, {}


def _sens_cash(df):
    df = df.copy()
    df["Cash_Yield"] = 0.015
    return df, {}


def _sens_inflation(df):
    df = df.copy()
    df["Inflation_Rate"] = df["Inflation_Rate"] - 0.015
    return df, {}


def _sens_barista(df):
    return df, {"barista_annual_income": ENGINE_PARAMS["barista_annual_income"] / 2}


# (site label, perturbation of (historical df) -> (df, engine param overrides))
SENSITIVITY_CASES = [
    ("基準（VT 扣成本 0.7%）", _sens_baseline),
    ("2009 年報酬改為 VT 實際 NAV +34.1%", _sens_2009),
    ("現金帳篷殖利率固定 1.5%（台幣定存水準）", _sens_cash),
    ("通膨每年少 1.5pp（接近台灣 CPI）", _sens_inflation),
    ("兼職收入減半為 12 萬/年", _sens_barista),
]


def _num(x, ndigits=None):
    """Plain JSON number: int when integral, NaN -> None, optional half-up rounding.

    Half-up on the shortest decimal repr (0.625 -> 0.63), matching the research write-ups;
    Python's round() would give 0.62 because 0.625 is exactly representable and rounds to even.
    """
    if x is None:
        return None
    x = float(x)
    if math.isnan(x):
        return None
    if ndigits is not None:
        q = decimal.Decimal(1).scaleb(-ndigits)
        x = float(decimal.Decimal(repr(x)).quantize(q, rounding=decimal.ROUND_HALF_UP))
    return int(x) if x.is_integer() else x


def _scenario_block(key, raw, scenario):
    temporary = {}
    for name, entry in (raw.get("temporary_costs") or {}).items():
        temporary[name] = {"years": entry["years"], "monthly": dict(entry["monthly_costs_ntd"])}
    return {
        "label": SCENARIO_LABELS[key],
        "monthly": dict(raw["monthly_costs_ntd"]),
        "temporary": temporary,
        "annual_cost": _num(scenario.annual_cost),
        "first_year_cost": _num(scenario.first_year_cost),
        "required": {},
    }


def _safe_wr_by_tier(rows: pd.DataFrame) -> dict:
    return {r["tier"]: r["safe_withdrawal_rate"] for _, r in rows.iterrows()}


def build_fire() -> dict:
    with open(SCENARIOS_PATH, "r", encoding="utf-8") as f:
        raw_scenarios = yaml.safe_load(f)
    scenarios = load_scenarios(SCENARIOS_PATH)
    missing = set(scenarios) - set(SCENARIO_LABELS)
    if missing:
        raise ValueError(f"no site label for scenario(s): {sorted(missing)}")
    order = [k for k in SCENARIO_LABELS if k in scenarios]

    vt_df = load_historical_data(VT_PATH)
    vt_params = dict(ENGINE_PARAMS, annual_return_drag=VT_NET_DRAG)

    # Required capital: max WR (0.1% grid) with >= 95% success per tier; capital = first-year cost / SWR.
    required = required_capital_rows(scenarios, DATASETS, HORIZON_YEARS)
    blocks = {k: _scenario_block(k, raw_scenarios[k], scenarios[k]) for k in order}
    for (dataset, scenario_name), grp in required.groupby(["dataset", "scenario"], sort=False):
        blocks[scenario_name]["required"][dataset] = {
            r["tier"]: {"swr": _num(r["safe_withdrawal_rate"], 4), "capital": _num(r["required_capital_ntd"], 0)}
            for _, r in grp.iterrows()
        }

    focus = scenarios[FOCUS_SCENARIO]

    # Success-rate sweep for the focus scenario on VT net of costs.
    sweep_df = run_withdrawal_rate_sweep(focus, SWEEP_WRS, vt_df, HORIZON_YEARS, vt_params)
    sweep = {"withdrawal_rate": [_num(w, 4) for w in sweep_df["withdrawal_rate"]]}
    for col in SWEEP_COLUMNS:
        sweep[col] = [_num(v, 4) for v in sweep_df[col]]

    # Sensitivity: tier A/B/C safe WR of the focus scenario under perturbed inputs.
    sensitivity = []
    for label, perturb in SENSITIVITY_CASES:
        df, overrides = perturb(vt_df)
        rows = required_capital_rows(
            {FOCUS_SCENARIO: focus},
            [("vt_net", df, VT_NET_DRAG)],
            HORIZON_YEARS,
            engine_params=dict(ENGINE_PARAMS, **overrides),
        )
        swr = _safe_wr_by_tier(rows)
        sensitivity.append({"case": label, **{SENS_TIER_KEYS[t]: _num(swr[t], 4) for t, _ in SUCCESS_TIERS}})

    # Dual-trigger vs Guyton-Klinger (run_gk_comparison.py).
    gk_df = load_historical_data(gk.DATA)
    gk_params = dict(ENGINE_PARAMS, annual_return_drag=gk.DRAG)
    gk_cost = scenarios[gk.SCENARIO].annual_cost
    table = gk.comparison_table(gk_cost, gk_df, HORIZON_YEARS, gk_params)
    gk_table = [{k: (v if isinstance(v, str) else _num(v, 4)) for k, v in row.items()}
                for row in table.to_dict(orient="records")]
    gk_safe = [{k: _num(v, 4) for k, v in row.items()}
               for row in gk.safe_wr_table(gk_cost, gk_df, HORIZON_YEARS, gk_params)]

    return {
        "engine": {**ENGINE_PARAMS, "horizon": HORIZON_YEARS, "vt_net_drag": VT_NET_DRAG},
        "data_range": {
            "start_year": int(vt_df["Year"].min()),
            "end_year": int(vt_df["Year"].max()),
            "years": int(len(vt_df)),
        },
        "order": order,
        "scenarios": blocks,
        "sweep": sweep,
        "sensitivity": sensitivity,
        "gk": {"table": gk_table, "safe": gk_safe},
    }


# ---------------------------------------------------------------------------------------------
# fire_allocation.json
# ---------------------------------------------------------------------------------------------

# Low-risk table rows: (strategy id in results CSVs, site label, highlighted?)
LOW_RISK_ROWS = [
    ("VT_bh", "VT 買進持有", False),
    ("6040", "60/40", False),
    ("A1+VTATR_bond", "A1 + VTATR_bond", False),
    ("VTATR_bond+Permanent", "VTATR_bond + 永久組合", True),
    ("A1+VTATR_bond+GTAA4", "A1 + VTATR_bond + GTAA4", False),
    ("VTATR_bond+Gold20", "VTATR_bond + 20% 黃金", False),
    ("SPXATR_bond", "SPXATR_bond", False),
    ("Permanent", "永久組合", False),
]
LOW_RISK_BUDGET = 1_000_000  # FIRE simulation budget column used for below / median

# D-share summary: table in FIRE_research_round2.md whose header starts with this cell.
DSHARE_HEADER = "可承受的最大回撤"
DSHARE_BEST_MAX_DD = "−35%"  # the recommended ~30% D row


def _md_table(path: str, first_header: str) -> list[list[str]]:
    """Body rows of the first markdown table whose first header cell is `first_header`."""
    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    for i, line in enumerate(lines):
        cells = _md_cells(line)
        if cells and cells[0] == first_header:
            body = []
            for row in lines[i + 2:]:
                if not row.strip().startswith("|"):
                    break
                body.append(_md_cells(row))
            return body
    raise ValueError(f"table with header '{first_header}' not found in {path}")


def _md_cells(line: str) -> list[str]:
    line = line.strip()
    if not line.startswith("|"):
        return []
    return [c.strip() for c in line.strip("|").split("|")]


def _strip_bold(s: str) -> str:
    return re.sub(r"\*\*(.*?)\*\*", r"\1", s)


def build_fire_allocation() -> dict:
    dshare = []
    for cells in _md_table(os.path.join(RESEARCH_DIR, "FIRE_research_round2.md"), DSHARE_HEADER):
        if len(cells) < 4:
            raise ValueError(f"unexpected D-share row: {cells}")
        max_dd, d_share, raw, haircut = (_strip_bold(c) for c in cells[:4])
        dshare.append({
            "maxDd": max_dd,
            "dShare": d_share,
            "growthRaw": raw,
            "growthHaircut": haircut,
            "best": max_dd == DSHARE_BEST_MAX_DD,
        })
    if not any(r["best"] for r in dshare):
        raise ValueError(f"D-share table has no row for {DSHARE_BEST_MAX_DD}")

    stats = pd.read_csv(os.path.join(RESULTS_DIR, "stats.csv"), index_col=0)
    halves = pd.read_csv(os.path.join(RESULTS_DIR, "t2_halves.csv"), index_col=0)
    fire = pd.read_csv(os.path.join(RESULTS_DIR, "topic2_fire.csv"))
    fire = fire[fire["budget"] == LOW_RISK_BUDGET].set_index("strategy")

    low_risk = []
    for sid, label, best in LOW_RISK_ROWS:
        s, h, f = stats.loc[sid], halves.loc[sid], fire.loc[sid]
        row = {
            "name": label,
            "cagr": _num(s["CAGR"] * 100, 1),
            "sharpe": _num(s["Sharpe"], 2),
            "dd": _num(s["MaxDD"] * 100, 1),
            "post09": _num(h["Sharpe09_26"], 2),
            "y08": _num(s["y2008"] * 100, 1),
            "y22": _num(s["y2022"] * 100, 1),
            "below": float(_num(f["P(實質跌破2/3)"], 2)),
            "median": _num(f["期末實質中位(倍起始)"], 2),
        }
        if best:
            row["best"] = True
        low_risk.append(row)

    return {
        "source": f"https://github.com/{SOURCE_REPO}",
        "dShare": dshare,
        "lowRisk": low_risk,
    }


# ---------------------------------------------------------------------------------------------


def _commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                             text=True, check=True)
        sha = out.stdout.strip()
        if sha:
            return sha
    except (OSError, subprocess.CalledProcessError):
        pass
    return os.environ.get("GITHUB_SHA") or "unknown"


def envelope(name: str, data: dict, commit: str) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "name": name,
        "source": {
            "repo": SOURCE_REPO,
            "commit": commit,
            "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "data": data,
    }


DATASET_BUILDERS = [("fire", build_fire), ("fire_allocation", build_fire_allocation)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="output directory for <name>.json envelopes")
    args = parser.parse_args(argv)
    out_dir = os.path.abspath(args.out)

    os.chdir(REPO_ROOT)
    commit = _commit()
    payloads = {name: envelope(name, build(), commit) for name, build in DATASET_BUILDERS}

    os.makedirs(out_dir, exist_ok=True)
    for name, payload in payloads.items():
        path = os.path.join(out_dir, f"{name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
