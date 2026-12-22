"""The national forecast registry: xROAD rows, shared features, and the deposit's manifest."""

import gzip
import json
import random
import urllib.parse
from pathlib import Path
from typing import Any

from cgm_ml.datasets.element_panel import NO_DAMAGE_ROW
from cgm_ml.datasets.inspection_pairs import write_jsonl_gz
from cgm_ml.eval.registry import fold, kanto_rows, main, outcome, xroad_rows


def _form(
    rows: list[dict[str, Any]], span: str = "1", key: str = "c11", inner: str = "damage_mains"
) -> dict[str, Any]:
    return {"result": [{"nendo": 2019, key: [{"diameter": span, inner: rows}]}]}


def _xrow(element: str, damage: str, level: str, value: str = "") -> dict[str, Any]:
    return {"part_material_code": "Mg", "element_no": element, "damage_type_value": damage,
            "damage_level": level, "fixed_get_value": value}  # fmt: skip


def _write_bridge(cache: Path, fid: str, rows11: list[dict[str, Any]]) -> None:
    folder = cache / "report" / "2019" / urllib.parse.quote(fid, safe="")
    folder.mkdir(parents=True)
    (folder / "11.json").write_text(
        json.dumps(_form(rows11), ensure_ascii=False), encoding="utf-8"
    )
    (folder / "12.json").write_text(json.dumps(_form([], key="c12", inner="damage_others")),
                                    encoding="utf-8")  # fmt: skip


def test_rows_fold_and_outcomes(tmp_path: Path) -> None:
    _write_bridge(tmp_path, "35.1,139.1", [_xrow("0101", "腐食", "c", "3"), _xrow("0101", "腐食", "d"),
                                          _xrow("0102", "腐食", "a"), _xrow("0103", "", "c"),
                                          _xrow("0104", "NON", "a")])  # fmt: skip
    rows = xroad_rows(tmp_path, "35.1,139.1")
    by_element = {r["element"]: r for r in rows}
    assert (
        set(by_element) == {"0101", "0102"} and by_element["0101"]["grade"] == "d"
    )  # most severe
    assert by_element["0102"]["grade"] == "a" and not by_element["0102"]["measured"]
    assert outcome("a", "c", "腐食", "new") == 1 and outcome("c", "e", "腐食", "worse") == 1
    assert outcome("e", "e", "腐食", "worse") is None and outcome(None, "a", "腐食", "new") is None
    assert len(fold(rows)) == len(rows)


def _panel_row(i: int, unit: int, g0: str, g1: str) -> dict[str, Any]:
    state = lambda g: {"grade": g, "measured": None, "source": "row"}  # noqa: E731
    return {"damage": f"d{i}", "bridge": f"B{unit}", "unit": f"u{unit}", "role": "fit",
            "office": "01", "span": 1, "span_division": 0, "member_code": "Mg",
            "element": f"01{i % 9 + 1:02d}", "damage_code": "01", "damage_type": "腐食",
            "key_coverage": 1.0, "previous": state(g0), "current": state(g1)}  # fmt: skip


def test_build_writes_a_registry_and_a_manifest(tmp_path: Path) -> None:
    rng = random.Random(0)
    panel = [_panel_row(i, i % 30, g0, g1)
             for i in range(900)
             for g0, g1 in [rng.choice([("a", "a"), ("a", "c"), ("c", "c"), ("c", "d")])]]  # fmt: skip
    write_jsonl_gz(tmp_path / "elements.jsonl.gz", panel)
    cache = tmp_path / "cache"
    _write_bridge(
        cache, "35.1,139.1", [_xrow(f"01{j:02d}", "腐食", rng.choice("ac")) for j in range(1, 10)]
    )
    _write_bridge(cache, "35.2,139.2", [_xrow("0101", "未知の損傷", "c")])
    sample = {"run_at": "x", "fy2024_reports_open": False,
              "areas": {"東北": {"status": {"35.1,139.1": {"11": "ok", "12": "ok"},
                                           "35.2,139.2": {"11": "ok", "12": "ok"},
                                           "35.3,139.3": {"11": "error 500", "12": "ok"}}}}}  # fmt: skip
    (tmp_path / "sample.json").write_text(json.dumps(sample, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "out"
    main(["build", "--cache", str(cache), "--sample", str(tmp_path / "sample.json"),
          "--panel", str(tmp_path / "elements.jsonl.gz"), "--out", str(out),
          "--outcomes", "new", "worse"])  # fmt: skip
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert (
        manifest["areas"]["東北"]["bridges"] == 2
        and manifest["fy2024_reports_open_at_fetch"] is False
    )  # noqa: PLR2004
    assert manifest["vocabulary"]["damage_type"]["xroad_values_not_in_kanto"] == ["未知の損傷"]
    assert len(manifest["sha256"]["registry"]) == 64  # noqa: PLR2004
    with gzip.open(out / "registry.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    assert {r["outcome"] for r in rows} == {"new", "worse"}
    assert all(0 < r["p_table"] < 1 and 0 < r["p_record"] < 1 for r in rows)


def test_v0_deposits_worsening_only_by_default(tmp_path: Path) -> None:
    rng = random.Random(1)
    panel = [_panel_row(i, i % 30, *rng.choice([("c", "c"), ("c", "d")])) for i in range(600)]
    write_jsonl_gz(tmp_path / "elements.jsonl.gz", panel)
    cache = tmp_path / "cache"
    _write_bridge(cache, "35.1,139.1", [_xrow("0101", "腐食", "c"), _xrow("0102", "NON", "a")])
    sample = {"areas": {"東北": {"status": {"35.1,139.1": {"11": "ok", "12": "ok"}}}}}
    (tmp_path / "sample.json").write_text(json.dumps(sample, ensure_ascii=False), encoding="utf-8")
    main(["build", "--cache", str(cache), "--sample", str(tmp_path / "sample.json"),
          "--panel", str(tmp_path / "elements.jsonl.gz"), "--out", str(tmp_path / "o")])  # fmt: skip
    manifest = json.loads((tmp_path / "o" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["outcomes"] == ["worse"] and manifest["keys_per_outcome"] == {"worse": 1}
    assert manifest["vocabulary"]["damage_type"]["xroad_values_not_in_kanto"] == []  # NON dropped


def test_kanto_rows_with_all_keys_drop_stand_ins_and_keep_keys_without_a_later_record(
    tmp_path: Path,
) -> None:
    found = _panel_row(0, 0, "c", "d")
    gone = {**_panel_row(1, 0, "b", "b"), "current": None}
    stood_in = {**_panel_row(2, 0, "a", "c"),
                "previous": {"grade": "a", "measured": None, "source": NO_DAMAGE_ROW}}  # fmt: skip
    write_jsonl_gz(tmp_path / "panel.jsonl.gz", [found, gone, stood_in])
    v0_rows = kanto_rows(tmp_path / "panel.jsonl.gz")
    assert [r["element"] for r in v0_rows] == [found["element"], stood_in["element"]]
    v1_rows = kanto_rows(tmp_path / "panel.jsonl.gz", all_keys=True)
    assert [r["element"] for r in v1_rows] == [found["element"], gone["element"]]
    assert v1_rows[1]["y"] == {"new": None, "worse": None}
    assert v1_rows[0]["y"]["worse"] == 1
