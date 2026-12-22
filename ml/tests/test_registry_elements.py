"""Registry v0.1: new damage per element from NON rows, with climate, on both sources."""

import gzip
import hashlib
import io
import json
import random
import urllib.parse
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from cgm_ml.datasets.inspection_pairs import write_jsonl_gz
from cgm_ml.eval.registry import key_hash as v0_key_hash
from cgm_ml.eval.registry import sha256 as v0_sha256
from cgm_ml.eval.registry import main as v0_main
from cgm_ml.eval.registry_elements import (
    V1_AREAS,
    add_element_features,
    blind_years,
    describe_elements,
    elements_from_rows,
    fetch_complete,
    kanto_elements,
    main,
    near_pairs,
    verify_list_checks,
)


def _xrow(element: str, damage: str, level: str) -> dict[str, Any]:
    return {"part_material_code": "Mg", "element_no": element, "damage_type_value": damage,
            "damage_level": level, "fixed_get_value": ""}  # fmt: skip


def _bridge(cache: Path, fid: str, rows: list[dict[str, Any]]) -> None:
    folder = cache / "report" / "2019" / urllib.parse.quote(fid, safe="")
    folder.mkdir(parents=True)
    form = {"result": [{"nendo": 2019, "c11": [{"diameter": "1", "damage_mains": rows}]}]}
    (folder / "11.json").write_text(json.dumps(form, ensure_ascii=False), encoding="utf-8")
    empty = {"result": [{"nendo": 2019, "c12": [{"diameter": "1", "damage_others": []}]}]}
    (folder / "12.json").write_text(json.dumps(empty), encoding="utf-8")


def test_elements_from_rows_reads_non_rows_as_clean() -> None:
    rows = [{"bridge": "b", "span": "1", "member_code": "Mg", "element": "0101",
             "damage_type": "NON", "grade": "a", "measured": False},
            {"bridge": "b", "span": "1", "member_code": "Mg", "element": "0102",
             "damage_type": "腐食", "grade": "d", "measured": False}]  # fmt: skip
    rows.append({**rows[1], "grade": "e"})  # the same key twice: one severe key
    out = elements_from_rows(rows)
    assert out[("b", "1", "Mg", "0101")]["clean"] and not out[("b", "1", "Mg", "0102")]["clean"]
    assert out[("b", "1", "Mg", "0102")]["severe"] == 1
    elements = [{"bridge": "b", "span": "1", "member_code": "Mg", "element": k[3], **v}
                for k, v in out.items()]  # fmt: skip
    add_element_features(elements)
    assert elements[0]["features"]["nb_damaged"] == 1.0  # its neighbour 0102


def _panel_row(i: int, unit: int, g0: str, g1: str) -> dict[str, Any]:
    state = lambda g: {"grade": g, "measured": None, "source": "row"}  # noqa: E731
    return {"damage": f"d{i}", "bridge": f"B{unit}", "unit": f"u{unit}", "role": "fit",
            "office": "01", "span": 1, "span_division": 0, "member_code": "Mg",
            "element": f"01{i % 9 + 1:02d}", "damage_code": "01", "damage_type": "腐食",
            "key_coverage": 1.0, "previous": state(g0), "current": state(g1)}  # fmt: skip


def _inputs(tmp_path: Path) -> list[str]:
    """A synthetic Kanto panel, its climate, one cached xROAD bridge with its mesh zip, a sample."""
    rng = random.Random(0)
    panel = [_panel_row(i, i // 9, *rng.choice([("a", "a"), ("a", "c"), ("c", "c"), ("c", "d")]))
             for i in range(900)]  # fmt: skip
    write_jsonl_gz(tmp_path / "elements.jsonl.gz", panel)
    write_jsonl_gz(tmp_path / "element_bridges.jsonl.gz",
                   [{"bridge": f"B{u}", "office": f"0{u % 3}", "unit": f"u{u % 20}",
                     "role": "fit", "element_coverage": 1.0} for u in range(100)])  # fmt: skip
    write_jsonl_gz(tmp_path / "no_damage.jsonl.gz",  # one element per bridge clean in both cycles
                   [{"bridge": f"B{u}", "span": 1, "span_division": 0, "member_code": "Mg",
                     "element": "0201", "previous": True, "current": True} for u in range(100)])  # fmt: skip
    write_jsonl_gz(tmp_path / "climate.jsonl.gz",
                   [{"bridge": f"B{u}", "temp_mean": 12.0, "temp_jan_min": -1.0, "precip": 1500.0,
                     "snow_depth_max": float(u % 4)} for u in range(100)])  # fmt: skip
    fid = "35.681236,139.767125"
    _bridge(tmp_path / "cache", fid, [_xrow("0101", "NON", "a"), _xrow("0102", "腐食", "c"),
                                      _xrow("0103", "NON", "a")])  # fmt: skip
    props = {"G02_001": "53394611", "G02_053": "158", "G02_016": "12", "G02_014": "15985",
             "G02_058": "3"}  # fmt: skip
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("a.geojson", json.dumps({"features": [{"properties": props}]}))
    (tmp_path / "zips").mkdir()
    (tmp_path / "zips" / "G02-22_5339-jgd_GML.zip").write_bytes(buf.getvalue())
    sample = {"run_at": "t", "fy2024_reports_open": False,
              "areas": {"東北": {"status": {fid: {"11": "ok", "12": "ok"}}}}}  # fmt: skip
    (tmp_path / "sample.json").write_text(json.dumps(sample, ensure_ascii=False), encoding="utf-8")
    return ["--cache", str(tmp_path / "cache"), "--sample", str(tmp_path / "sample.json"),
            "--panel", str(tmp_path / "elements.jsonl.gz")]  # fmt: skip


def _elements_args(tmp_path: Path) -> list[str]:
    return ["--no-damage", str(tmp_path / "no_damage.jsonl.gz"),
            "--element-bridges", str(tmp_path / "element_bridges.jsonl.gz")]  # fmt: skip


def test_build_v01_writes_both_outcomes_with_climate_and_keeps_v0(tmp_path: Path) -> None:
    common = _inputs(tmp_path)
    v0_main(["build", *common, "--out", str(tmp_path / "v0")])
    out = tmp_path / "out"
    main(["build", *common, *_elements_args(tmp_path),
          "--climate-kanto", str(tmp_path / "climate.jsonl.gz"),
          "--climate-cache", str(tmp_path / "zips"), "--out", str(out),
          "--name", "national forecast registry v0.1",
          "--previous", str(tmp_path / "v0" / "registry.jsonl.gz")])  # fmt: skip
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["forecasts"] == {"new_element": 2, "worse": 1}
    assert manifest["with_climate"] == {"kanto_elements": 1000, "xroad_elements": 3,
                                        "kanto_keys": 900, "xroad_keys": 1}  # fmt: skip
    assert manifest["agreement"] == {"v0": {"forecasts": 1, "held_again": 1,
                                            "max_abs_difference": {"table": 0.0, "record": 0.0}}}  # fmt: skip
    with gzip.open(out / "registry.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    new = [r for r in rows if r["outcome"] == "new_element"]
    assert {r["element"] for r in new} == {"0101", "0103"}
    assert all(0 < r["p_record_climate"] < 1 for r in rows)


def test_cv_scores_new_damage_on_kanto_by_bridge(tmp_path: Path) -> None:
    _inputs(tmp_path)
    out = tmp_path / "cv.json"
    main(["cv", "--panel", str(tmp_path / "elements.jsonl.gz"), *_elements_args(tmp_path),
          "--climate-kanto",
          str(tmp_path / "climate.jsonl.gz"), "--out", str(out), "--n-boot", "20"])  # fmt: skip
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["group"] == "bridge" and result["groups"] <= 100  # noqa: PLR2004
    assert set(result["models"]) == {"table", "record", "record_climate", "record_recal",
                                     "record_climate_recal"}  # fmt: skip
    assert "record_climate_minus_record" in result["differences"]
    assert result["climate_matched"] == result["with_climate"] == 1000  # noqa: PLR2004 - 900 + 100
    assert result["folds_by"] == "bridge" and result["within_office"]["n_strata"] == 3  # noqa: PLR2004
    main(["cv", "--panel", str(tmp_path / "elements.jsonl.gz"), *_elements_args(tmp_path),
          "--climate-kanto", str(tmp_path / "climate.jsonl.gz"), "--out", str(out),
          "--n-boot", "20", "--group-by", "office", "--k", "3"])  # fmt: skip
    by_office = json.loads(out.read_text(encoding="utf-8"))
    assert by_office["folds_by"] == "office"
    assert "record_climate_minus_record" == by_office["within_office"]["difference"]["name"]


def test_kanto_elements_count_code_98_elements_on_both_sides(tmp_path: Path) -> None:
    state = lambda g, src="row": {"grade": g, "measured": None, "source": src}  # noqa: E731
    row = lambda b, el, kind, p, c: {"bridge": b, "role": "fit", "span": 1, "span_division": 0,  # noqa: E731
                                     "member_code": "Mg", "element": el, "damage_type": kind,
                                     "key_coverage": 1.0, "previous": p, "current": c}  # fmt: skip
    write_jsonl_gz(tmp_path / "p.jsonl.gz", [
        row("B1", "0101", "腐食", state("a", "no_damage_row"), state("c")),  # 98, then typed
        row("B1", "0102", "腐食", state("c"), state("c")),  # damaged before: no outcome
        row("B2", "0101", "腐食", state("a", "no_damage_row"), state("c")),  # renumbered bridge
    ])  # fmt: skip
    write_jsonl_gz(tmp_path / "n.jsonl.gz", [
        {"bridge": "B1", "span": 1, "span_division": 0, "member_code": "Mg", "element": e,
         "previous": p, "current": c}
        for e, p, c in (("0101", True, False), ("0103", True, True), ("0104", True, False))])  # fmt: skip
    write_jsonl_gz(tmp_path / "b.jsonl.gz", [{"bridge": "B1", "role": "fit", "element_coverage": 0.9},
                                             {"bridge": "B2", "role": "fit", "element_coverage": 0.5}])  # fmt: skip
    rows = kanto_elements(
        tmp_path / "p.jsonl.gz", tmp_path / "n.jsonl.gz", tmp_path / "b.jsonl.gz"
    )
    by = {r["element"]: r for r in rows}
    assert {r["bridge"] for r in rows} == {"B1"}
    assert by["0101"]["y"] == 1 and by["0103"]["y"] == 0 and by["0104"]["y"] is None
    assert by["0102"]["y"] is None and not by["0102"]["clean"] and by["0103"]["via98"]
    stats = describe_elements(rows)
    assert stats["clean"] == 3 and stats["clean_with_outcome"] == 2  # noqa: PLR2004
    assert stats["outcome_rate"] == 0.5  # noqa: PLR2004


def test_describe_reports_s7_new_keys_by_source(tmp_path: Path) -> None:
    common = _inputs(tmp_path)
    out = tmp_path / "describe.json"
    main(["describe", *common, *_elements_args(tmp_path), "--out", str(out)])
    result = json.loads(out.read_text(encoding="utf-8"))
    assert set(result) == {"kanto_elements", "kanto_new_keys_s7", "xroad_elements"}
    assert set(result["kanto_new_keys_s7"]["by_source"]) == {"row->row"}
    assert result["xroad_elements"]["clean"] == 2  # noqa: PLR2004


def test_build_refuses_when_fy2024_was_not_found_closed(tmp_path: Path) -> None:
    common = _inputs(tmp_path)
    sample = json.loads((tmp_path / "sample.json").read_text(encoding="utf-8"))
    sample["fy2024_reports_open"] = True
    (tmp_path / "sample.json").write_text(json.dumps(sample, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(SystemExit, match="not be blind"):
        main(["build", *common, *_elements_args(tmp_path),
              "--climate-kanto", str(tmp_path / "climate.jsonl.gz"),
              "--climate-cache", str(tmp_path / "zips"), "--out", str(tmp_path / "out"),
              "--name", "test"])  # fmt: skip
    assert not (tmp_path / "out").exists()


def test_sites_reports_the_spread_between_sites_and_bridges_on_fit(tmp_path: Path) -> None:
    _inputs(tmp_path)
    out = tmp_path / "sites.json"
    main(["sites", "--panel", str(tmp_path / "elements.jsonl.gz"), *_elements_args(tmp_path),
          "--climate-kanto", str(tmp_path / "climate.jsonl.gz"), "--out", str(out),
          "--n-boot", "10"])  # fmt: skip
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["units"] == 20 and result["bridges"] == 100 and result["offices"] == 3  # noqa: PLR2004
    for level in ("sites", "bridges_as_units"):
        assert set(result[level]) == {"table", "record_recal", "record_climate_recal"}
        assert "tau" in result[level]["table"]["random_intercept_unit_within_office"]


def _now(hours_ago: float = 0.0) -> str:
    return (datetime.now(UTC) - timedelta(hours=hours_ago)).isoformat(timespec="seconds")


def test_blind_years_refuse_a_target_that_was_open() -> None:
    assert blind_years({"fy2024_reports_open": False}) == (2019, 2024)  # v0 and v0.1
    v1 = {"earlier_year": 2021, "target_year": 2026, "target_list_open": False,
          "target_list_count": 0, "target_list_checked_at": _now()}  # fmt: skip
    assert blind_years(v1) == (2021, 2026)
    without_count = {k: v for k, v in v1.items() if k != "target_list_count"}  # before 12-04
    for sample in ({"fy2024_reports_open": True}, {**v1, "target_list_open": True},
                   {"earlier_year": 2021, "target_year": 2026}, without_count,
                   {**v1, "target_list_count": 3}, {**v1, "target_list_count": False}):  # fmt: skip
        with pytest.raises(SystemExit, match="not be blind"):
            blind_years(sample)
    for stale in ({**v1, "target_list_checked_at": _now(80)},
                  {k: v for k, v in v1.items() if k != "target_list_checked_at"}):  # fmt: skip
        with pytest.raises(SystemExit, match="ask again"):
            blind_years(stale)


def test_fetch_complete_needs_the_nine_bureaus_and_a_final_answer_per_form(tmp_path: Path) -> None:
    sample = with_v1_fetch(tmp_path, {}, "f")
    fetch_complete(sample)
    sample["areas"]["東北"]["status"]["f"]["0"] = "error 500"
    with pytest.raises(SystemExit, match="no final answer"):
        fetch_complete(sample)
    sample = with_v1_fetch(tmp_path, {}, "f")
    del sample["areas"]["沖縄"]
    with pytest.raises(SystemExit, match="nine bureaus"):
        fetch_complete(sample)
    sample = with_v1_fetch(tmp_path, {}, "f")
    sample["areas"]["東北"]["status"]["f"].pop("12")
    with pytest.raises(SystemExit, match="no final answer"):
        fetch_complete(sample)
    sample = with_v1_fetch(tmp_path, {}, "f")
    sample["areas"]["北陸"]["chosen"].pop()  # 299: a short list page would hide a bureau's bridges
    with pytest.raises(SystemExit, match="chosen bridges per bureau"):
        fetch_complete(sample)
    sample = with_v1_fetch(tmp_path, {}, "f")
    sample["areas"]["沖縄"] = {"chosen": [], "status": {}}
    with pytest.raises(SystemExit, match="chosen bridges per bureau"):
        fetch_complete(sample)


def test_verify_list_checks_refuses_any_listed_or_unreadable_reply(tmp_path: Path) -> None:
    sample = with_v1_fetch(tmp_path, {"target_list_checked_at": "t"}, "f")
    folder = tmp_path / "list_checks"
    result = verify_list_checks(folder, sample, 2026)
    assert result["count"] == 0 and len(result["replies"]) == 1
    _keep(folder, 2026, _list_reply(2026, 0, []), stamp="20261203T153300Z")  # an earlier check
    assert len(verify_list_checks(folder, sample, 2026)["replies"]) == 2  # noqa: PLR2004
    _keep(folder, 2026, _list_reply(2026, 0, ["0"]), stamp="20261203T150000Z")
    with pytest.raises(SystemExit, match="lists 1 facilities"):  # an earlier check saw a bridge
        verify_list_checks(folder, sample, 2026)


UNREADABLE_EMPTY = [
    b"<html>",
    json.dumps(
        {
            "resultset": {"count": 0, "is_error": True},
            "result": [],
            "metadata": {"parameter": {"nendo": 2026}},
        }
    ).encode(),  # fmt: skip
    json.dumps(
        {
            "resultset": {"count": 0, "is_error": False},
            "result": [],
            "metadata": {"parameter": {"nendo": 2025}},
        }
    ).encode(),  # fmt: skip
    json.dumps({"resultset": {"count": 0, "is_error": False}, "result": []}).encode(),
]
UNREADABLE_LISTING = [
    json.dumps(
        {
            "resultset": {"count": 4, "is_error": True},
            "result": [],
            "metadata": {"parameter": {"nendo": 2026}},
        }
    ).encode(),  # fmt: skip
    json.dumps({"resultset": {"count": "2"}, "result": []}).encode(),
    json.dumps({"resultset": {"is_error": False}, "result": ["35.1,139.1"]}).encode(),
]


@pytest.mark.parametrize("body", UNREADABLE_EMPTY)
def test_verify_list_checks_lists_an_unreadable_reply_without_a_facility(
    tmp_path: Path, body: bytes
) -> None:
    sample = with_v1_fetch(tmp_path, {}, "f")
    kept = _keep(tmp_path / "list_checks", 2026, body, stamp="20261203T000000Z")
    result = verify_list_checks(tmp_path / "list_checks", sample, 2026)
    assert [u["file"] for u in result["unreadable"]] == [kept["file"]]


def test_verify_list_checks_refuses_a_reply_holding_a_facility_id_anywhere(tmp_path: Path) -> None:
    sample = with_v1_fetch(tmp_path, {}, "f")
    body = json.dumps({"resultset": {"count": 0, "is_error": False}, "result": [],
                       "metadata": {"parameter": {"nendo": 2026}, "note": "26.21234,127.68123"}}).encode()  # fmt: skip
    _keep(tmp_path / "list_checks", 2026, body, stamp="20261203T000000Z")
    with pytest.raises(SystemExit, match="holds a facility ID"):
        verify_list_checks(tmp_path / "list_checks", sample, 2026)


@pytest.mark.parametrize("body", UNREADABLE_LISTING)
def test_verify_list_checks_refuses_an_unreadable_reply_that_shows_a_facility(
    tmp_path: Path, body: bytes
) -> None:
    sample = with_v1_fetch(tmp_path, {}, "f")
    _keep(tmp_path / "list_checks", 2026, body, stamp="20261203T000000Z")
    with pytest.raises(SystemExit, match="shows a listed facility"):
        verify_list_checks(tmp_path / "list_checks", sample, 2026)


def test_verify_list_checks_needs_the_last_check_and_a_listing_control(tmp_path: Path) -> None:
    sample = with_v1_fetch(tmp_path, {}, "f")
    folder = tmp_path / "list_checks"
    renamed = folder / "2026_20261204T000000Z_000000000000.json"
    (folder / sample["list_check_replies"]["2026"]["file"]).rename(renamed)
    with pytest.raises(SystemExit, match="does not hold the reply"):
        verify_list_checks(folder, sample, 2026)
    (tmp_path / "b").mkdir()
    sample = with_v1_fetch(tmp_path / "b", {}, "f")
    sample["list_check_replies"]["2025"] = _keep(tmp_path / "b" / "list_checks", 2025,
                                                 _list_reply(2025, 0, []))  # fmt: skip
    with pytest.raises(SystemExit, match="control list read as empty"):
        verify_list_checks(tmp_path / "b" / "list_checks", sample, 2026)
    sample.pop("list_check_replies")
    with pytest.raises(SystemExit, match="no kept reply of the last"):
        verify_list_checks(tmp_path / "b" / "list_checks", sample, 2026)


def _scored_registry(tmp_path: Path, fids: list[str]) -> Path:
    """A scored national registry over ``fids`` (FY2019 forms cached): outcomes for clean elements
    and graded keys, with made-up Kanto-trained forecasts."""
    rng = random.Random(1)
    rows = []
    for k, fid in enumerate(fids):
        # the forecast bridge of _inputs has its FY2019 forms cached already
        if not (
            tmp_path / "cache" / "report" / "2019" / urllib.parse.quote(fid, safe="")
        ).exists():
            _bridge(tmp_path / "cache", fid, [_xrow("0101", "NON", "a"), _xrow("0102", "腐食", "c"),
                                              _xrow("0103", "NON", "a"), _xrow("0104", "NON", "a"),
                                              _xrow("0105", "腐食", "b")])  # fmt: skip
        for j, element in enumerate(("0101", "0103", "0104")):
            rows.append({"outcome": "new_element", "area": "東北", "bridge": fid, "span": "1",
                         "member_code": "Mg", "element": element, "y": (k + j) % 2,
                         "p_table": rng.random(), "p_record": rng.random(),
                         "p_record_climate": rng.random()})  # fmt: skip
        for j, (element, grade) in enumerate((("0102", "c"), ("0105", "b"))):
            key = {"bridge": fid, "span": "1", "member_code": "Mg", "element": element,
                   "damage_type": "腐食"}  # fmt: skip
            rows.append({"outcome": "worse", "area": "東北", **key, "grade_2019": grade,
                         "key_hash": v0_key_hash(key), "y": (k + j) % 2,
                         "p_table": rng.random(), "p_record": rng.random(),
                         "p_record_climate": rng.random()})  # fmt: skip
    write_jsonl_gz(tmp_path / "scored.rows.jsonl.gz", rows)
    return tmp_path / "scored.rows.jsonl.gz"


def _list_reply(year: int, count: int, result: list[str]) -> bytes:
    return json.dumps({"resultset": {"count": count, "is_error": False}, "result": result,
                       "metadata": {"parameter": {"nendo": year}}}).encode()  # fmt: skip


def _keep(folder: Path, year: int, body: bytes, stamp: str = "20261204T000000Z") -> dict[str, Any]:
    folder.mkdir(exist_ok=True)
    digest = hashlib.sha256(body).hexdigest()
    name = f"{year}_{stamp}_{digest[:12]}.json"
    (folder / name).write_bytes(body)
    try:
        count = json.loads(body)["resultset"]["count"]
    except (ValueError, KeyError, TypeError):
        count = None
    return {"file": name, "sha256": digest, "count": count}


def with_v1_fetch(tmp_path: Path, sample: dict[str, Any], fid: str) -> dict[str, Any]:
    """The v1 fetch's shape: the nine bureaus (the bridge in Tohoku) with forms 0, 11 and 12, and
    the kept replies of the last list check (FY2026 empty, the FY2025 control listing facilities)."""
    missing = {"0": "missing", "11": "missing", "12": "missing"}
    areas: dict[str, Any] = {}
    for area in V1_AREAS:
        chosen = [f"{area}-{i}" for i in range(70 if area == "沖縄" else 300)]
        areas[area] = {"chosen": chosen, "status": {f: dict(missing) for f in chosen}}
    areas["東北"]["chosen"][0] = fid
    areas["東北"]["status"].pop("東北-0")
    areas["東北"]["status"][fid] = {"0": "ok", "11": "ok", "12": "ok"}
    folder = tmp_path / "list_checks"
    last = {"2026": _keep(folder, 2026, _list_reply(2026, 0, [])),
            "2025": _keep(folder, 2025, _list_reply(2025, 3, ["x"]))}  # fmt: skip
    return {**sample, "areas": areas, "list_check_replies": last}


def _v1_args(tmp_path: Path) -> list[str]:
    common = _inputs(tmp_path)
    src = tmp_path / "cache" / "report" / "2019" / urllib.parse.quote(FID_V1, safe="")
    dst = tmp_path / "cache" / "report" / "2021" / urllib.parse.quote(FID_V1, safe="")
    dst.mkdir(parents=True)
    for form in ("11.json", "12.json"):
        (dst / form).write_text((src / form).read_text(encoding="utf-8"), encoding="utf-8")
    sample = json.loads((tmp_path / "sample.json").read_text(encoding="utf-8"))
    sample = {k: v for k, v in sample.items() if k != "fy2024_reports_open"}
    sample.update(earlier_year=2021, target_year=2026, target_list_open=False,
                  target_list_count=0, target_list_checked_at=_now())  # fmt: skip
    sample = with_v1_fetch(tmp_path, sample, FID_V1)
    (tmp_path / "sample_v1.json").write_text(
        json.dumps(sample, ensure_ascii=False), encoding="utf-8"
    )
    common[common.index("--sample") + 1] = str(tmp_path / "sample_v1.json")
    reference = {"sha256": {"panel": v0_sha256(tmp_path / "elements.jsonl.gz"),
                            "no_damage": v0_sha256(tmp_path / "no_damage.jsonl.gz"),
                            "element_bridges": v0_sha256(tmp_path / "element_bridges.jsonl.gz")}}  # fmt: skip
    (tmp_path / "v01b_manifest.json").write_text(json.dumps(reference), encoding="utf-8")
    return [*common, *_elements_args(tmp_path), "--climate-kanto", str(tmp_path / "climate.jsonl.gz"),
            "--climate-cache", str(tmp_path / "zips"), "--name", "national forecast registry v1",
            "--kanto-reference", str(tmp_path / "v01b_manifest.json")]  # fmt: skip


def _national_args(scored: Path) -> list[str]:
    return ["--national-scored", str(scored), "--national-scored-sha256", v0_sha256(scored)]


FID_V1 = "35.681236,139.767125"  # the bridge of _inputs
NATIONAL = [f"{35.676 + 0.001 * k:.6f},{139.765 + 0.001 * k:.6f}" for k in range(6)]  # same mesh


def test_build_v1_adds_models_trained_on_the_scored_registry(tmp_path: Path) -> None:
    args = _v1_args(tmp_path)
    scored = _scored_registry(tmp_path, NATIONAL)
    out = tmp_path / "v1"
    main(["build", *args, *_national_args(scored), "--out", str(out), "--report-listed", "2025"])
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert (manifest["earlier_year"], manifest["target_year"]) == (2021, 2026)
    assert manifest["fetch_stopped"] is None and manifest["listed"] == {"2025": 0}
    check = manifest["target_list_check"]
    assert check["count"] == 0 and [r["count"] for r in check["replies"]] == [0]
    assert {"fetch_script", "list_check", "xroad_client", "preregistration"} <= set(
        manifest["sha256"]
    )
    assert manifest["kanto_reference"]["sha256"] and manifest["versions"]["scikit_learn"]
    assert manifest["national_training"]["bridges"] == 6
    assert manifest["national_training"]["elements_with_outcome"] == 18
    assert manifest["national_training"]["keys_with_outcome"] == 12
    assert {"table_national", "record_national", "record_climate_national"} <= set(
        manifest["models"]["new_element"]
    )
    assert {"table_national", "record_national", "record_climate_national"} <= set(
        manifest["models"]["worse"]
    )
    with gzip.open(out / "registry.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    assert rows and all(0 < r["p_record_national"] < 1 for r in rows)
    assert all("grade_2021" in r for r in rows if r["outcome"] == "worse")


def test_build_v1_refuses_to_train_on_a_bridge_it_forecasts(tmp_path: Path) -> None:
    args = _v1_args(tmp_path)
    scored = _scored_registry(tmp_path, [*NATIONAL[:5], "35.681236,139.767125"])
    with pytest.raises(SystemExit, match="both trained on and forecast"):
        main(["build", *args, *_national_args(scored), "--out", str(tmp_path / "v1")])


def test_build_v1_refuses_when_a_scored_bridge_has_no_earlier_record(tmp_path: Path) -> None:
    args = _v1_args(tmp_path)
    scored = _scored_registry(tmp_path, NATIONAL)
    folder = tmp_path / "cache" / "report" / "2019" / urllib.parse.quote(NATIONAL[0], safe="")
    for form in folder.iterdir():
        form.unlink()
    folder.rmdir()
    with pytest.raises(SystemExit, match="earlier record"):
        main(["build", *args, *_national_args(scored), "--out", str(tmp_path / "v1")])


def test_build_v1_refuses_other_kanto_inputs_than_the_reference(tmp_path: Path) -> None:
    args = _v1_args(tmp_path)
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps({"sha256": {"panel": "0" * 64, "no_damage": "0" * 64,
                                                "element_bridges": "0" * 64}}))  # fmt: skip
    scored = _scored_registry(tmp_path, NATIONAL)
    with pytest.raises(SystemExit, match="is not the panel"):
        main(["build", *args, *_national_args(scored), "--kanto-reference", str(reference),
              "--out", str(tmp_path / "v1")])  # fmt: skip


def test_build_v1_refuses_a_scored_registry_with_another_sha256(tmp_path: Path) -> None:
    args = _v1_args(tmp_path)
    scored = _scored_registry(tmp_path, NATIONAL)
    with pytest.raises(SystemExit, match="is not the scored registry"):
        main(["build", *args, "--national-scored", str(scored), "--national-scored-sha256",
              "0" * 64, "--out", str(tmp_path / "v1")])  # fmt: skip


def test_near_pairs_counts_bridges_within_the_distance() -> None:
    fids = ["35.000000,139.000000", "35.010000,139.000000", "not,a point"]
    others = ["35.000500,139.000000"]  # about 56 m from the first, 1.06 km from the second
    assert near_pairs(fids, others, 100.0) == 1
    assert near_pairs(fids, others, 2000.0) == 2
    assert near_pairs(fids, [], 100.0) == 0


def test_cv_national_reports_areas_and_within_area_differences(tmp_path: Path) -> None:
    common = _inputs(tmp_path)
    fids = [f"{35.676 + 0.0005 * k:.6f},{139.764 + 0.0008 * k:.6f}" for k in range(10)]
    scored = _scored_registry(tmp_path, fids)
    rows = []
    with gzip.open(scored, "rt", encoding="utf-8") as f:
        for k, r in enumerate(map(json.loads, f)):
            rows.append({**r, "area": "東北" if k % 2 else "近畿"})  # two areas
    write_jsonl_gz(scored, rows)
    out = tmp_path / "cv.json"
    main(["cv-national", "--cache", str(tmp_path / "cache"), "--scored", str(scored),
          "--climate-cache", str(tmp_path / "zips"),
          "--climate-kanto", str(tmp_path / "climate.jsonl.gz"),
          "--panel", common[common.index("--panel") + 1], *_elements_args(tmp_path),
          "--out", str(out), "--k", "2", "--n-boot", "10"])  # fmt: skip
    result = json.loads(out.read_text(encoding="utf-8"))
    for name in ("new_element", "worse"):
        assert result[name]["by_area"], name
        assert set(result[name]["within_area"]) == {
            "record_climate_national_minus_record_climate", "record_climate_national_minus_record",
            "record_national_minus_record", "record_climate_national_minus_record_national"}  # fmt: skip
    assert "table_v01" in result["worse"]["models"]  # the deposited v0.1 forecasts, for comparison


def test_build_v1_needs_its_pins_and_a_completed_fetch(tmp_path: Path) -> None:
    args = _v1_args(tmp_path)
    scored = _scored_registry(tmp_path, NATIONAL)
    with pytest.raises(SystemExit, match="needs --national-scored"):
        main(["build", *args, "--out", str(tmp_path / "v1")])
    sample = json.loads((tmp_path / "sample_v1.json").read_text(encoding="utf-8"))
    sample["stopped"] = "xROAD: 500 requests today (cap 500)"
    (tmp_path / "sample_v1.json").write_text(
        json.dumps(sample, ensure_ascii=False), encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="did not complete"):
        main(["build", *args, *_national_args(scored), "--out", str(tmp_path / "v1")])
