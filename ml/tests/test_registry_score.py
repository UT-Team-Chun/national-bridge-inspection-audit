"""Scoring the registry: FY2024 outcomes by the registered rules, deposits checked and combined."""

import gzip
import json
import urllib.parse
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_registry_elements import (
    NATIONAL,
    _elements_args,
    _inputs,
    _national_args,
    _scored_registry,
    _v1_args,
    _xrow,
    with_v1_fetch,
)

from cgm_ml.eval import registry_score as score_module
from cgm_ml.eval.registry import main as v0_main
from cgm_ml.eval.registry import sha256
from cgm_ml.eval.registry_elements import main as v01_main
from cgm_ml.eval.registry_elements import within_auroc
from cgm_ml.eval.registry_score import (
    carry_over,
    later_state,
    main,
    office_of,
    outcome_of,
    site_spread,
)

FID = "35.681236,139.767125"  # the bridge of test_registry_elements._inputs


def _year(cache: Path, year: int, fid: str, rows: list[dict[str, Any]],
          others: list[dict[str, Any]] | None = None) -> None:  # fmt: skip
    folder = cache / "report" / str(year) / urllib.parse.quote(fid, safe="")
    folder.mkdir(parents=True, exist_ok=True)
    form = {"result": [{"nendo": year, "c11": [{"diameter": "1", "damage_mains": rows}]}]}
    (folder / "11.json").write_text(json.dumps(form, ensure_ascii=False), encoding="utf-8")
    if others is not None:
        form12 = {"result": [{"nendo": year, "c12": [{"diameter": "1", "damage_others": others}]}]}
        (folder / "12.json").write_text(json.dumps(form12, ensure_ascii=False), encoding="utf-8")


def test_later_state_follows_the_registered_rules(tmp_path: Path) -> None:
    fid = "38.1,140.1"
    _year(tmp_path, 2019, fid, [_xrow("0101", "腐食", "c"), _xrow("0102", "腐食", "b"),
                                _xrow("0103", "NON", "a"), _xrow("0104", "剥離", "c"),
                                _xrow("0105", "剥離", "c")], [])  # fmt: skip
    assert later_state(tmp_path, fid) is None  # FY2024 not fetched
    _year(tmp_path, 2024, fid, [_xrow("0101", "腐食", "d"), _xrow("0102", "NON", "a"),
                                _xrow("0103", "腐食", "b"), _xrow("0104", "腐食", "c"),
                                _xrow("0105", "NON", "a"), _xrow("0105", "腐食", "b")], [])  # fmt: skip
    state = later_state(tmp_path, fid)
    assert state is not None and state["element_coverage"] == 1.0
    grade = {k[3]: g for k, g in state["grade"].items()}
    # 0102 and 0105: a NON row stands in for the missing type; 0104: its 剥離 is not found
    assert grade == {"0101": "d", "0102": "a", "0105": "a"}
    assert state["key_coverage"] == 1 / 4  # as on the Kanto panel: typed keys found as typed keys
    assert state["elements"][(fid, "1", "Mg", "0103")]["worst"] > 0


def test_rows_read_from_the_pdf_give_the_state_the_json_forms_give(tmp_path: Path) -> None:
    fid = "38.1,140.1"
    main_19 = [_xrow("0101", "腐食", "c"), _xrow("0102", "NON", "a")]
    other_19 = [{**_xrow("0201", "腐食", "b"), "part_material_code": "Pm"}]
    main_24 = [_xrow("0101", "腐食", "d"), _xrow("0102", "腐食", "c")]
    other_24 = [{**_xrow("0201", "腐食", "b"), "part_material_code": "Pm"}]
    json_cache, pdf_root = tmp_path / "json", tmp_path / "pdf"
    _year(json_cache, 2019, fid, main_19, other_19)
    _year(json_cache, 2024, fid, main_24, other_24)
    assert later_state(json_cache, fid, pdf_root=pdf_root) is None  # its PDF was not read
    # the PDF holds both forms in one table layout (alg's xroad_pdf.as_form)
    folder = pdf_root / "report" / "2024" / urllib.parse.quote(fid, safe="")
    folder.mkdir(parents=True)
    form = {
        "result": [{"nendo": 2024, "pdf": [{"diameter": "1", "pdf_rows": main_24 + other_24}]}]
    }
    (folder / "11.json").write_text(json.dumps(form, ensure_ascii=False), encoding="utf-8")
    from_json = later_state(json_cache, fid)
    from_pdf = later_state(json_cache, fid, pdf_root=pdf_root)
    assert from_json is not None and from_pdf is not None
    for field in ("grade", "earlier_keys", "earlier_elements", "element_coverage", "key_coverage"):
        assert from_pdf[field] == from_json[field], field
    assert (fid, "1", "Pm", "0201", "腐食") in from_pdf["grade"]  # form 12 is compared too


def test_outcomes_left_undecided_are_counted_by_reason(tmp_path: Path) -> None:
    fid = "38.2,140.2"
    _year(tmp_path, 2019, fid, [_xrow("0101", "NON", "a"), _xrow("0102", "NON", "a"),
                                _xrow("0103", "NON", "a")],
          [_xrow("0201", "NON", "a")])  # fmt: skip
    _year(tmp_path, 2024, fid, [_xrow("0101", "腐食", "不可視"), _xrow("0102", "NON", "a"),
                                _xrow("0103", "腐食", "c")])  # FY2024 form 12 missing  # fmt: skip
    state = later_state(tmp_path, fid)
    assert state is not None and state["forms"] == (11,)
    new = lambda el: {"outcome": "new_element", "bridge": fid, "span": "1",  # noqa: E731
                      "member_code": "Mg", "element": el}  # fmt: skip
    assert outcome_of(new("0101"), state, 0.8) == (None, "ungraded")
    assert outcome_of(new("0102"), state, 0.8) == (0, "scored")
    assert outcome_of(new("0103"), state, 0.8) == (1, "scored")
    assert outcome_of(new("0201"), state, 0.8) == (None, "form_missing_in_fy2024")


def _deposits(tmp_path: Path) -> list[str]:
    common = _inputs(tmp_path)  # FY2019: 0101 NON, 0102 腐食 c, 0103 NON
    v0_main(["build", *common, "--out", str(tmp_path / "v0")])
    v01_main(["build", *common, *_elements_args(tmp_path),
              "--climate-kanto", str(tmp_path / "climate.jsonl.gz"),
              "--climate-cache", str(tmp_path / "zips"), "--out", str(tmp_path / "v01"),
              "--name", "national forecast registry v0.1",
              "--previous", str(tmp_path / "v0" / "registry.jsonl.gz")])  # fmt: skip
    return ["--deposit", str(tmp_path / "v0" / "manifest.json"),
            str(tmp_path / "v0" / "registry.jsonl.gz"),
            "--deposit", str(tmp_path / "v01" / "manifest.json"),
            str(tmp_path / "v01" / "registry.jsonl.gz")]  # fmt: skip


def test_score_decides_each_deposited_forecast_once_fy2024_is_public(tmp_path: Path) -> None:
    deposits = _deposits(tmp_path)
    _year(tmp_path / "cache", 2024, FID,
          [_xrow("0101", "腐食", "c"), _xrow("0102", "腐食", "d"), _xrow("0103", "NON", "a")], [])  # fmt: skip
    out = tmp_path / "score" / "score.json"
    main([*deposits, "--cache", str(tmp_path / "cache"), "--out", str(out), "--n-boot", "20"])
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["counts"] == {"new_element_scored": 2, "worse_scored": 1}
    assert [(d["forecasts_added"], d["values_differing_from_earlier"])
            for d in result["deposits"]] == [(1, 0), (2, 0)]  # fmt: skip
    assert set(result["hypotheses"]) == {"R-H1", "R-H1-all", "R-H2", "R-H3", "N-S7", "N-S7-new",
                                         "N-S8"}  # fmt: skip
    assert result["site_spread"]["new_element_table"] is None  # one bridge, no office in form 0
    with gzip.open(out.with_suffix(".rows.jsonl.gz"), "rt", encoding="utf-8") as f:
        rows = {(r["outcome"], r["element"]): r for r in map(json.loads, f)}
    assert {k: r["y"] for k, r in rows.items()} == {
        ("new_element", "0101"): 1, ("new_element", "0103"): 0, ("worse", "0102"): 1}  # fmt: skip
    assert rows["worse", "0102"]["deposit"] == "national forecast registry v0"
    assert "p_record_climate" in rows["worse", "0102"]  # first deposited by v0.1


def test_score_refuses_a_registry_that_is_not_the_deposited_file(tmp_path: Path) -> None:
    deposits = _deposits(tmp_path)
    out = ["--cache", str(tmp_path / "cache"), "--out", str(tmp_path / "s.json")]
    with pytest.raises(SystemExit, match="v0's deposit is required"):
        main([*deposits[3:6], *out])
    with gzip.open(tmp_path / "v01" / "registry.jsonl.gz", "at", encoding="utf-8") as f:
        f.write("{}\n")
    with pytest.raises(SystemExit, match="is not the deposited"):
        main([*deposits, *out])


def test_within_auroc_counts_only_pairs_from_the_same_stratum() -> None:
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.2, 0.1])  # every pair inside A or inside B is ranked right
    assert within_auroc(y, p, np.array(["A", "A", "B", "B"])) == 1.0
    assert within_auroc(y, p, np.array(["A"] * 4)) == 0.75  # across strata one pair is wrong


def test_site_spread_uses_bridges_within_their_offices(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    rows, offices = [], {}
    for b in range(40):
        fid = f"38.{b},140.{b}"
        offices[fid] = f"office{b % 4}"
        shift = rng.normal(0, 1.5)  # bridges differ a lot in what gets recorded
        for _ in range(60):
            p = 0.2
            rows.append({"bridge": fid, "y": int(rng.random() < 1 / (1 + np.exp(-(np.log(p / (1 - p)) + shift)))),
                         "p_table": p})  # fmt: skip
    offices["38.0,140.0"] = None  # no form 0: its forecasts are left out
    out = site_spread(rows, offices, "table")
    assert out is not None and out["bridges"] == 39 and out["left_out"] == 60  # noqa: PLR2004
    assert out["random_intercept_unit_within_office"]["low"] > 0.5  # noqa: PLR2004
    folder = tmp_path / "report" / "2019" / urllib.parse.quote("38.1,140.1", safe="")
    folder.mkdir(parents=True)
    (folder / "0.json").write_text(json.dumps({"result": [{"nendo": 2019, "basicinfo": {
        "office_value": "東北の事務所"}}]}, ensure_ascii=False), encoding="utf-8")  # fmt: skip
    assert office_of(tmp_path, "38.1,140.1") == "東北の事務所" and office_of(tmp_path, "x") is None


def _vrow(element: str, level: str, value: str) -> dict[str, Any]:
    return {
        **_xrow(element, "ひびわれ", level),
        "fixed_get_value": value,
        "fixed_get_unit": "ｍｍ",
    }


def test_carry_over_compares_repeated_values_with_chance_in_strata(tmp_path: Path) -> None:
    fid = "38.3,140.3"
    _year(tmp_path, 2019, fid, [_vrow("0101", "c", "0.2"), _vrow("0102", "c", "0.3"),
                                _vrow("0103", "c", "")], [])  # fmt: skip
    _year(tmp_path, 2024, fid, [_vrow("0101", "c", "0.20"), _vrow("0102", "d", "0.4"),
                                _vrow("0103", "c", "0.1")], [])  # fmt: skip
    state = later_state(tmp_path, fid)
    assert state is not None and len(state["measured_pairs"]) == 2  # 0103 has no earlier value
    out = carry_over({fid: state}, {fid: "東北の事務所"}, seed=0)
    assert out["exact_share"]["share"] == 0.5  # "0.20" is "0.2"  # noqa: PLR2004
    assert out["vs_chance"]["difference"] == 0.5 and out["vs_chance"]["low"] == 0.5  # noqa: PLR2004


def _v1_deposit(tmp_path: Path) -> list[str]:
    """A v1 deposit: the bridge's FY2021 forms (as its FY2019 ones), a fetch that found the FY2026
    list closed."""
    common = _inputs(tmp_path)
    src = tmp_path / "cache" / "report" / "2019" / urllib.parse.quote(FID, safe="")
    dst = tmp_path / "cache" / "report" / "2021" / urllib.parse.quote(FID, safe="")
    dst.mkdir(parents=True)
    for form in ("11.json", "12.json"):
        (dst / form).write_text((src / form).read_text(encoding="utf-8"), encoding="utf-8")
    sample = json.loads((tmp_path / "sample.json").read_text(encoding="utf-8"))
    sample = {k: v for k, v in sample.items() if k != "fy2024_reports_open"}
    sample.update(earlier_year=2021, target_year=2026, target_list_open=False,
                  target_list_count=0,
                  target_list_checked_at=datetime.now(UTC).isoformat(timespec="seconds"))  # fmt: skip
    sample = with_v1_fetch(tmp_path, sample, FID)
    (tmp_path / "sample_v1.json").write_text(
        json.dumps(sample, ensure_ascii=False), encoding="utf-8"
    )
    common[common.index("--sample") + 1] = str(tmp_path / "sample_v1.json")
    reference = tmp_path / "v01b_manifest.json"
    reference.write_text(json.dumps({"sha256": {
        "panel": sha256(tmp_path / "elements.jsonl.gz"),
        "no_damage": sha256(tmp_path / "no_damage.jsonl.gz"),
        "element_bridges": sha256(tmp_path / "element_bridges.jsonl.gz")}}), encoding="utf-8")  # fmt: skip
    scored = _scored_registry(tmp_path, NATIONAL)
    v01_main(["build", *common, *_elements_args(tmp_path),
              "--climate-kanto", str(tmp_path / "climate.jsonl.gz"),
              "--climate-cache", str(tmp_path / "zips"), "--out", str(tmp_path / "v1"),
              "--name", "national forecast registry v1", "--kanto-reference", str(reference),
              "--national-scored", str(scored), "--national-scored-sha256", sha256(scored)])  # fmt: skip
    return ["--deposit", str(tmp_path / "v1" / "manifest.json"),
            str(tmp_path / "v1" / "registry.jsonl.gz")]  # fmt: skip


def test_score_reads_the_years_from_a_v1_deposit(tmp_path: Path) -> None:
    deposit = _v1_deposit(tmp_path)
    _year(tmp_path / "cache", 2026, FID,
          [_xrow("0101", "腐食", "c"), _xrow("0102", "腐食", "d"), _xrow("0103", "NON", "a")], [])  # fmt: skip
    out = tmp_path / "score_v1" / "score.json"
    main([*deposit, "--cache", str(tmp_path / "cache"), "--out", str(out), "--n-boot", "20"])
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["years"] == {"earlier": 2021, "later": 2026}
    assert result["counts"] == {"new_element_scored": 2, "worse_scored": 1}
    assert set(result["hypotheses"]) == {"R1-H1", "R1-H2", "R1-H3-new", "R1-H3-worse",
                                         "N1-S7", "N1-S7-new", "N1-S8"}  # fmt: skip
    assert result["hypotheses"]["R1-H2"]["not_decided"] == "too few bridges or events"
    with gzip.open(out.with_suffix(".rows.jsonl.gz"), "rt", encoding="utf-8") as f:
        rows = {(r["outcome"], r["element"]): r for r in map(json.loads, f)}
    assert rows["worse", "0102"]["grade_2021"] == "c" and rows["worse", "0102"]["y"] == 1


def test_score_refuses_deposits_of_different_years_together(tmp_path: Path) -> None:
    v0_deposits = _deposits(tmp_path / "a")
    v1_deposit = _v1_deposit(tmp_path / "b")
    with pytest.raises(SystemExit, match="different years"):
        main([*v0_deposits, *v1_deposit, "--cache", str(tmp_path / "a" / "cache"),
              "--out", str(tmp_path / "s.json")])  # fmt: skip


def test_outcome_of_reads_the_forecasts_earlier_grade_and_names_the_later_year() -> None:
    state = {"earlier_keys": set(), "earlier_elements": set(), "key_coverage": 1.0,
             "element_coverage": 1.0, "grade": {}, "elements": {}}  # fmt: skip
    worse = {"outcome": "worse", "bridge": "b", "span": "1", "member_code": "Mg",
             "element": "0101", "damage_type": "腐食", "grade_2021": "c"}  # fmt: skip
    assert outcome_of(worse, state, 0.8, (2021, 2026)) == (None, "form_missing_in_fy2026")
    key = ("b", "1", "Mg", "0101", "腐食")
    state.update(earlier_keys={key}, grade={key: "d"})
    assert outcome_of(worse, state, 0.8, (2021, 2026)) == (1, "scored")


def test_score_compares_national_and_kanto_trained_forecasts_of_v1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = _v1_args(tmp_path)
    scored = _scored_registry(tmp_path, NATIONAL)
    v01_main(["build", *args, *_national_args(scored), "--out", str(tmp_path / "v1")])
    _year(tmp_path / "cache", 2026, FID,
          [_xrow("0101", "腐食", "c"), _xrow("0102", "腐食", "d"), _xrow("0103", "NON", "a")], [])  # fmt: skip
    out = tmp_path / "score_v1" / "score.json"
    main(["--deposit", str(tmp_path / "v1" / "manifest.json"),
          str(tmp_path / "v1" / "registry.jsonl.gz"), "--cache", str(tmp_path / "cache"),
          "--out", str(out), "--n-boot", "20"])  # fmt: skip
    result = json.loads(out.read_text(encoding="utf-8"))
    differences = result["new_element"]["differences"]
    assert "record_climate_national_minus_record_climate" in differences
    within = result["national_within_area"]["new_element"]
    assert within["record_climate_national_minus_record"] is not None
    h = result["hypotheses"]["R1-H3-new"]
    assert h["supported"] is None and h["data"] == {"bridges": 1, "events": 1}  # one test bridge
    monkeypatch.setattr(score_module, "MIN_BRIDGES_V1", 0)
    monkeypatch.setattr(score_module, "MIN_EVENTS_V1", 0)
    out2 = tmp_path / "score_v1b" / "score.json"
    main(["--deposit", str(tmp_path / "v1" / "manifest.json"),
          str(tmp_path / "v1" / "registry.jsonl.gz"), "--cache", str(tmp_path / "cache"),
          "--out", str(out2), "--n-boot", "20"])  # fmt: skip
    decided = json.loads(out2.read_text(encoding="utf-8"))["hypotheses"]["R1-H3-new"]
    assert decided["lower_bound"] is not None and isinstance(decided["supported"], bool)


def test_score_refuses_when_every_deposit_is_left_out(tmp_path: Path) -> None:
    deposit = _v1_deposit(tmp_path)
    manifest = Path(deposit[1])
    record = json.loads(manifest.read_text(encoding="utf-8"))
    manifest.write_text(
        json.dumps({**record, "target_list_open_at_fetch": None}), encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="every one was left out"):
        main([*deposit, "--cache", str(tmp_path / "cache"), "--out", str(tmp_path / "s.json")])
