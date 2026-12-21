import json
import pathlib
import subprocess
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).parent.parent
EXPORTER = REPO_ROOT / "scripts" / "export_site_data.py"


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    out = tmp_path_factory.mktemp("site_export")
    subprocess.run([sys.executable, str(EXPORTER), "--out", str(out)], cwd=REPO_ROOT, check=True)
    return out


def _load(out, name):
    return json.loads((out / f"{name}.json").read_text(encoding="utf-8"))


def test_writes_exactly_the_two_envelopes(exported):
    assert sorted(p.name for p in exported.iterdir()) == ["fire.json", "fire_allocation.json"]
    for name in ("fire", "fire_allocation"):
        env = _load(exported, name)
        assert set(env) == {"schema_version", "name", "source", "data"}
        assert env["schema_version"] == 1
        assert env["name"] == name
        assert env["source"]["repo"] == "jerry0815/fire_plan_simulation"
        assert env["source"]["commit"]
        assert env["source"]["generated_at"].endswith("Z")


def test_fire_key_values(exported):
    data = _load(exported, "fire")["data"]
    assert data["data_range"] == {"start_year": 1970, "end_year": 2025, "years": 56}
    assert data["order"][0] == "single_taichung"
    assert set(data["order"]) == set(data["scenarios"])
    taipei = data["scenarios"]["single_taipei"]
    assert taipei["label"] == "單身・台北"
    assert taipei["annual_cost"] == 801996
    vt_net = taipei["required"]["vt_net"]
    assert vt_net["comfortable_success_rate"] == {"swr": 0.036, "capital": 22277667}
    assert vt_net["capped_work_success_rate"]["swr"] == 0.041
    assert vt_net["no_cut_success_rate"]["swr"] == 0.025
    child = data["scenarios"]["couple_child_taipei"]
    assert child["first_year_cost"] == 1836000
    assert child["temporary"]["child"]["years"] == 22

    sweep = data["sweep"]
    assert sweep["withdrawal_rate"][0] == 0.02 and sweep["withdrawal_rate"][-1] == 0.08
    assert all(len(v) == len(sweep["withdrawal_rate"]) for v in sweep.values())

    assert [r["case"] for r in data["sensitivity"]][0] == "基準（VT 扣成本 0.7%）"
    assert data["sensitivity"][0] == {"case": "基準（VT 扣成本 0.7%）", "A": 0.041, "B": 0.036, "C": 0.025}

    assert len(data["gk"]["table"]) == 12
    assert data["gk"]["safe"][0] == {"min_spend_floor": 0, "dual_trigger": 0.036, "guyton_klinger": 0.066}
    assert data["gk"]["safe"][1] == {"min_spend_floor": 0.7, "dual_trigger": 0.036, "guyton_klinger": 0.022}
    assert data["gk"]["safe"][2]["guyton_klinger"] is None


def test_fire_allocation_key_values(exported):
    data = _load(exported, "fire_allocation")["data"]
    assert [r["maxDd"] for r in data["dShare"]][:3] == ["−25%", "−35%", "−45%"]
    assert [r["best"] for r in data["dShare"]] == [False, True, False, False]
    rows = {r["name"]: r for r in data["lowRisk"]}
    assert rows["VTATR_bond + 永久組合"]["best"] is True
    assert rows["VT 買進持有"]["cagr"] == 8.1
    assert rows["60/40"]["below"] == 0.63  # half-up rounding of 0.631
