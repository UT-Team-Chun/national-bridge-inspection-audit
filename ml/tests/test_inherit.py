"""S8: repeats of the element record between two inspections, against a chance level."""

import json
import math
from pathlib import Path
from typing import Any

import pytest

from cgm_ml.datasets.inspection_pairs import write_jsonl_gz
from cgm_ml.eval.audit import half
from cgm_ml.eval.inherit import (
    analyse,
    chance_level,
    main,
    measured_value,
    office_heterogeneity,
    read_panel,
    strata_bootstrap,
)


def _state(grade: str, fa: str = "", fb: str = "", measured: str = "", unit: str = "",
           source: str = "row") -> dict[str, Any]:  # fmt: skip
    return {"grade": grade, "factor_a": fa or None, "factor_b": fb or None,
            "measured": measured or None, "unit": unit or None, "source": source}  # fmt: skip


def _row(bridge: str, code: str, prev: dict[str, Any] | None, cur: dict[str, Any] | None,
         role: str = "fit", office: str = "01", coverage: float = 1.0) -> dict[str, Any]:  # fmt: skip
    return {"bridge": bridge, "office": office, "role": role, "damage_code": code,
            "damage_type": {"06": "ひびわれ", "01": "腐食"}.get(code), "key_coverage": coverage,
            "previous": prev, "current": cur}  # fmt: skip


def test_measured_values_compare_as_numbers() -> None:
    assert measured_value("0.20", "mm") == measured_value("0.2", "㎜")
    assert measured_value("２００×２００", "mm×mm") == ((200.0, 200.0), "mm,mm")
    assert measured_value("不明", "mm") is None and measured_value(None, "mm") is None


def test_chance_level_within_strata() -> None:
    # One stratum, three keys: earlier values 1, 1, 2; current 1, 2, 2.
    observed, chance, n = chance_level([("s", 1, 1), ("s", 1, 2), ("s", 2, 2)])
    assert n == 3 and observed == pytest.approx(2 / 3)  # noqa: PLR2004
    # key 1 (1->1): others' currents {2,2} -> 0; key 2 (1->2): others {1,2} -> 1/2;
    # key 3 (2->2): others {1,2} -> 1/2.
    assert chance == pytest.approx((0 + 0.5 + 0.5) / 3)
    assert math.isnan(chance_level([("a", 1, 1)])[0])  # a stratum of one key is left out


def test_analyse_counts_repeats_by_grade_factors_and_measures() -> None:
    rows = [
        _row(
            "B1", "06", _state("c", "中", "小", "0.2", "mm"), _state("c", "中", "小", "0.20", "mm")
        ),
        _row(
            "B1", "06", _state("c", "中", "小", "0.3", "mm"), _state("d", "大", "小", "0.5", "mm")
        ),
        _row("B2", "01", _state("b", "小", "小"), _state("b", "小", "小")),
        _row("B2", "01", _state("e"), _state("e")),
    ]
    report = analyse(rows, seed=1)
    assert report["grade_repeat"]["share"] == 0.75  # noqa: PLR2004
    assert report["grade_repeat_by_earlier_grade"]["c"]["share"] == 0.5  # noqa: PLR2004
    assert report["full_repeat"]["n"] == 3 and report["full_repeat"]["share"] == pytest.approx(
        2 / 3, abs=1e-4
    )
    measured = report["measured_repeat"]
    assert measured["n"] == 2 and measured["share"] == 0.5  # noqa: PLR2004
    assert measured["chance_in_strata"] == 0.0 and measured["observed_in_strata"] == 0.5  # noqa: PLR2004
    assert "01" not in json.dumps(report["office_spread"])  # no office codes in the spread
    assert all("office_spread" in v for v in report["measured_repeat_by_type"].values())


def test_panel_reading_keeps_fit_bridges_with_coverage_and_rows_in_both(tmp_path: Path) -> None:
    panel = tmp_path / "elements.jsonl.gz"
    write_jsonl_gz(panel, [
        _row("B1", "06", _state("c"), _state("c")),
        _row("B2", "06", _state("c"), _state("c"), role="confirm"),
        _row("B3", "06", _state("c"), _state("c"), coverage=0.5),
        _row("B1", "01", _state("a", source="no_damage_row"), _state("c")),
        _row("B1", "01", None, _state("c")),
    ])  # fmt: skip
    rows, counts = read_panel(panel, ["fit"], 0.8)
    assert [r["bridge"] for r in rows] == ["B1"]
    assert counts["keys_low_coverage"] == 1 and counts["keys_not_in_both"] == 2  # noqa: PLR2004
    out = tmp_path / "out"
    main(["--panel", str(panel), "--out", str(out)])
    report = json.loads((out / "inherit.json").read_text(encoding="utf-8"))
    assert report["roles"] == ["fit"] and report["counts"]["keys_used"] == 1
    main(["--panel", str(panel), "--out", str(out), "--confirmatory", "--min-coverage", "0"])
    report = json.loads((out / "inherit.json").read_text(encoding="utf-8"))
    assert report["roles"] == ["confirm"] and report["counts"]["bridges_used"] == 1


def test_confirm_half_keeps_one_half_of_the_units(tmp_path: Path) -> None:
    salt = tmp_path / "SALT"
    salt.write_text("s\n", encoding="utf-8")
    rows = []
    for u in range(12):
        row = _row(f"B{u}", "06", _state("c"), _state("c"), role="confirm")
        row["unit"] = f"u{u}"
        rows.append(row)
    panel = tmp_path / "elements.jsonl.gz"
    write_jsonl_gz(panel, rows)
    out = tmp_path / "out"
    main(["--panel", str(panel), "--out", str(out), "--confirmatory", "--half", "B",
          "--salt", str(salt)])  # fmt: skip
    report = json.loads((out / "inherit.json").read_text(encoding="utf-8"))
    in_b = sum(half(f"u{u}", "s") == "B" for u in range(12))
    assert report["half"] == "B" and report["counts"]["bridges_used_in_half"] == in_b
    with pytest.raises(SystemExit):
        main(["--panel", str(panel), "--out", str(out), "--half", "B"])


def test_strata_bootstrap_compares_observed_and_chance_on_the_same_keys() -> None:
    copied = {f"u{i}": [(f"b{i}|06|mm", (0.2,), (0.2,)), (f"b{i}|06|mm", (0.3,), (0.3,)),
                        (f"b{i}|06|mm", (0.4,), (0.4,))] for i in range(20)}  # fmt: skip
    out = strata_bootstrap(copied, n_boot=50, seed=0)
    assert out["observed_in_strata"] == 1.0 and out["chance_in_strata"] == 0.0
    assert out["low"] == out["high"] == 1.0 and out["clusters"] == 20  # noqa: PLR2004
    fresh = {f"u{i}": [(f"b{i}|06|mm", (0.2,), (0.3,)), (f"b{i}|06|mm", (0.3,), (0.2,))]
             for i in range(20)}  # fmt: skip
    assert strata_bootstrap(fresh, n_boot=50, seed=0)["difference"] < 0


def test_office_heterogeneity_permutes_offices_between_clusters() -> None:
    office = {f"u{i}": f"o{i % 4}" for i in range(40)}
    totals = dict.fromkeys(office, 50)
    split = {u: 45 if office[u] in ("o0", "o1") else 5 for u in office}  # offices differ
    alike = {u: 25 for u in office}
    assert office_heterogeneity(split, totals, office, n_perm=200)["p_permutation"] < 0.01  # noqa: PLR2004
    assert office_heterogeneity(alike, totals, office, n_perm=200)["p_permutation"] > 0.5  # noqa: PLR2004
    single = office_heterogeneity(alike, totals, {u: "o0" for u in office}, n_perm=10)
    assert single == {"offices": 1}


def test_analyse_resamples_units_and_counts_multi_number_values() -> None:
    rows = []
    for i in range(12):
        row = _row(f"B{i}", "07", _state("c", measured="300×200", unit="mm×mm"),
                   _state("c", measured="300×200", unit="mm×mm"), office=f"0{i % 3}")  # fmt: skip
        row["unit"] = f"u{i // 2}"
        rows.append(row)
    report = analyse(rows, cluster="unit", n_boot_strata=20, n_perm=20)
    assert report["cluster"] == "unit" and report["multi_number_repeat"]["bridges"] == 6  # noqa: PLR2004
    assert report["multi_number_repeat"]["share"] == 1.0
