import math
from typing import Any

import numpy as np
import pytest

from cgm_ml.eval import bulk_explore
from cgm_ml.eval.bulk_explore import cohorts, counts, describe_cohort


def _unit(unit: str, n: int, worse: int, *, role: str = "confirm", office: str = "o1",
          damage_type: str = "腐食") -> list[dict[str, Any]]:  # fmt: skip
    return [{"unit": unit, "bridge": f"b-{unit}", "office": office, "role": role,
             "damage_type": damage_type, "change": "worse" if k < worse else "same"}
            for k in range(n)]  # fmt: skip


def _cohort() -> list[dict[str, Any]]:
    rows = _unit("bulk1", 6, 6, office="o1") + _unit("bulk2", 5, 4, office="o2")
    rows += _unit("rest1", 10, 3, office="o1") + _unit("rest2", 10, 2, office="o3")
    rows += _unit("rest3", 8, 2, office="o4", damage_type="ひびわれ")
    return [{**r, "area": "関東"} for r in rows]


def _fake(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(rows: list[dict[str, Any]], _rater: object):
        # bulk units' worsening shows no change, other units' worsening shows +1, the rest 0
        delta = [1.0 if r["change"] == "worse" and not r["unit"].startswith("bulk") else 0.0
                 for r in rows]  # fmt: skip
        return list(rows), np.array([r["change"] for r in rows]), np.array(delta)

    monkeypatch.setattr(bulk_explore, "visible_changes", fake)


def test_cohorts_split_by_role_and_label_the_region() -> None:
    rows = _unit("a", 2, 1) + _unit("b", 3, 0, role="fit")
    out = cohorts(rows, "中部")
    assert (len(out["confirm"]), len(out["fit"]), len(out["all"])) == (2, 3, 5)
    assert {r["area"] for r in out["all"]} == {"中部"}


def test_counts_name_nothing_and_count_bulk_units() -> None:
    rows = _cohort()
    out = counts(rows, {"bulk1", "bulk2"})
    assert (out["units"], out["pairs"], out["worse"]) == (5, 39, 17)
    assert (out["bulk_units"], out["bulk_pairs"], out["bulk_bridges"]) == (2, 11, 2)
    assert (out["bulk_offices"], out["bulk_worse"]) == (2, 10)
    assert out["bulk_worse_by_type"] == {"腐食": 10}


def test_describe_cohort_reads_bulk_worsening_below_the_rest(monkeypatch) -> None:
    _fake(monkeypatch)
    out = describe_cohort(_cohort(), rater=None, n_boot=50)
    assert out["bulk_units"] == 2
    assert out["bulk_auroc"]["estimate"] == pytest.approx(1.0)
    assert out["bulk_worse_vs_same"]["estimate"] == pytest.approx(0.5)
    assert out["other_worse_vs_same"]["estimate"] == pytest.approx(1.0)
    assert out["corrosion"]["other_worse_vs_same"]["estimate"] == pytest.approx(1.0)
    assert out["rules"]["6+ pairs, 90%+ worse"]["bulk_units"] == 1


def test_describe_cohort_without_bulk_units(monkeypatch) -> None:
    _fake(monkeypatch)
    rows = [r for r in _cohort() if not r["unit"].startswith("bulk")]
    out = describe_cohort(rows, rater=None, n_boot=20)
    assert out["bulk_units"] == 0 and "bulk_auroc" not in out
    assert math.isnan(out["bulk_worse_vs_same"]["estimate"])
    assert out["other_worse_vs_same"]["estimate"] == pytest.approx(1.0)


def test_main_prints_a_cohort_without_answers(monkeypatch, tmp_path, capsys) -> None:
    def no_answers(rows: list[dict[str, Any]], _rater: object):
        return [], np.array([], dtype=str), np.array([], dtype=float)

    monkeypatch.setattr(bulk_explore, "visible_changes", no_answers)
    monkeypatch.setattr(bulk_explore, "load_rater", lambda spec, root: None)
    monkeypatch.setattr(bulk_explore, "read_jsonl_gz", lambda path: _cohort())
    config = tmp_path / "c.yaml"
    config.write_text("root: .\nraters:\n  E7: {}\n", encoding="utf-8")
    out = tmp_path / "out.json"
    bulk_explore.main(["--config", str(config), "--region", "関東", "--out", str(out)])
    assert "damages_readable': 0" in capsys.readouterr().out
    assert out.exists()


def test_cohorts_keep_their_own_area_or_take_the_bridge_as_unit() -> None:
    rows = [{**r, "area": "四国"} for r in _unit("u", 3, 1)]
    out = cohorts(rows, None, unit="bridge")
    assert {r["area"] for r in out["all"]} == {"四国"}
    assert {(r["unit"], r["site_unit"]) for r in out["all"]} == {("b-u", "u")}
    with pytest.raises(SystemExit, match="no area"):
        cohorts(_unit("u", 1, 0), None)


def test_unit_sizes_count_pairs_and_bridges_per_unit() -> None:
    out = bulk_explore.unit_sizes(_cohort())
    assert out["pairs_per_unit"][1] == 8.0
    assert out["bridges_per_unit"] == [1.0, 1.0, 1.0, 1.0]
