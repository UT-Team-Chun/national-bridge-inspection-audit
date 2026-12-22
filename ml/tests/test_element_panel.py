"""The element panel: two inspections' evaluation tables joined per element and damage type."""

import json
from pathlib import Path
from typing import Any

from alg.core.inspection_record.splits import salted_digest
from cgm_ml.datasets.element_panel import (
    NO_DAMAGE_ROW,
    build,
    damage_code,
    fold,
    main,
    no_damage_elements,
)
from cgm_ml.datasets.inspection_pairs import CONFIRM, FIT, read_jsonl_gz, write_jsonl_gz

SALT = "test-salt"


def _row(bridge: str, element: str, code: str, grade: str, **kw: Any) -> dict[str, Any]:
    return {
        "橋梁管理番号": bridge, "径間番号": kw.get("span", 1), "径間分割番号": 0,
        "部材種別Ｃ": kw.get("member", "Mg"), "要素番号": element, "損傷の種類Ｃ": code,
        "損傷の種類": kw.get("name", "腐食"), "損傷程度": grade, "工種Ｃ": "S", "材料Ｃ": "S",
        "損傷規模a": kw.get("fa", ""), "損傷規模b": kw.get("fb", ""),
        "定量的取得値": kw.get("measured", ""), "定量的取得値単位": kw.get("unit", ""),
        "分類": "", "要素番号位置": kw.get("position", ""), "隔壁間分割番号": "",
    }  # fmt: skip


def _write_root(root: Path) -> None:
    raw = root / "raw" / "01"
    previous = [
        _row("B1", "0101", "01", "c", fa="小", fb="大"),
        _row("B1", "0101", "5", "b", name="防食機能の劣化"),  # one-digit code
        _row("B1", "0102", "98", "a", name="NON"),  # element listed once, without damage
        _row("B1", "0103", "98", "a", name="NON"),  # without damage in both cycles
        _row("B1", "0301", "01", "d"),  # element renumbered or removed in 2024
        _row("B1", "0401", "  ", "x"),  # not inspected: no key
        _row("B2", "0101", "06", "b", name="ひびわれ", measured="0.2", unit="mm"),
        _row("B3", "0101", "01", "c"),  # bridge without photographs in the main dataset
        _row("B9", "0101", "01", "c"),  # bridge graded only in the earlier cycle
    ]
    current = [
        _row("B1", "0101", "01", "c", position="L"),
        _row("B1", "0101", "01", "e", position="R", fa="大", fb="大"),  # folds with L
        _row("B1", "0101", "05", "c", name="防食機能の劣化"),
        _row("B1", "0102", "06", "c", name="ひびわれ"),  # new damage on a no-damage element
        _row("B1", "0201", "01", "b"),  # new key
        _row("B1", "0103", "98", "a", name="NON"),
        _row("B2", "0101", "06", "b", name="ひびわれ", measured="0.2", unit="mm"),
        _row("B3", "0101", "01", "c"),
    ]
    write_jsonl_gz(raw / "tbl_prev_eval.jsonl.gz", previous)
    write_jsonl_gz(raw / "tbl_eval.jsonl.gz", current)
    karte = [{"橋梁管理番号": b, "架設竣工年": "1980", "塩害地域区分": "B", "橋梁種別": "鋼橋"}
             for b in ("B1", "B2", "B3")]  # fmt: skip
    write_jsonl_gz(raw / "bridge_card.jsonl.gz", karte)
    write_jsonl_gz(raw / "bridge_spec.jsonl.gz", [{"橋梁管理番号": "B1", "緊急輸送道路": "1次"}])
    write_jsonl_gz(raw / "insp_dates.jsonl.gz", [
        {"橋梁管理番号": "B1", "前回定期点検年月日": "20190601", "定期点検年月日_開始": "20240601"},
    ])  # fmt: skip
    write_jsonl_gz(root / "golds.jsonl.gz", [
        {"record_id": "r1", "bridge_id": "B1"}, {"record_id": "r2", "bridge_id": "B2"},
    ])  # fmt: skip
    write_jsonl_gz(root / "splits.jsonl.gz", [
        {"record_id": "r1", "split": "train", "unit": "u1"},
        {"record_id": "r2", "split": "test_id", "unit": "u2"},
    ])  # fmt: skip
    (root / "SALT").write_text(SALT + "\n", encoding="utf-8")


def test_codes_and_folding() -> None:
    assert damage_code("5") == "05" and damage_code(" 01 ") == "01" and damage_code("  ") == ""
    folded = fold(
        [_row("B", "1", "01", "c"), _row("B", "1", "01", "NA"), _row("B", "1", "01", "e")]
    )
    assert (folded["grade"], folded["rows"]) == ("e", 3)
    assert fold([_row("B", "1", "01", "x"), _row("B", "1", "01", "NA")])["grade"] == "NA"


def test_panel_joins_folds_imputes_and_assigns_roles(tmp_path: Path) -> None:
    _write_root(tmp_path)
    rows, stats = build(tmp_path, SALT)
    by = {(r["bridge"], r["element"], r["damage_code"]): r for r in rows}
    b1 = salted_digest(SALT, "bridge", "B1")[:16]
    b2 = salted_digest(SALT, "bridge", "B2")[:16]
    folded = by[b1, "0101", "01"]
    assert folded["previous"]["grade"] == "c" and folded["previous"]["factor_b"] == "大"
    assert (folded["current"]["grade"], folded["current"]["rows"]) == ("e", 2)
    assert folded["current"]["factor_a"] == "大"  # from the winning (most severe) row
    assert (
        folded["damage"] == salted_digest(SALT, "damage", "B1", "1", "0", "Mg", "0101", "01")[:16]
    )
    assert by[b1, "0101", "05"]["previous"]["grade"] == "b"  # "5" joined "05"
    new_damage = by[b1, "0102", "06"]
    assert (
        new_damage["previous"]["source"] == NO_DAMAGE_ROW
        and new_damage["previous"]["grade"] == "a"
    )
    assert new_damage["current"]["grade"] == "c"
    assert by[b1, "0201", "01"]["previous"] is None  # new to the 2024 tables
    assert by[b1, "0301", "01"]["current"] is None  # absent from 2024
    assert (b1, "0401", "") not in {(r["bridge"], r["element"], r["damage_code"]) for r in rows}
    assert {r["role"] for r in rows if r["bridge"] == b1} == {FIT}
    assert {r["role"] for r in rows if r["bridge"] == b2} == {CONFIRM}
    assert folded["key_coverage"] == round(2 / 3, 4)  # 0101/01 and 0101/05 found, 0301/01 not
    assert folded["years_between"] == 5.0 and folded["bridge_age"] == 44  # noqa: PLR2004
    assert folded["emergency_route"] == "1次" and by[b2, "0101", "06"]["emergency_route"] is None
    assert stats["bridges_without_role"] == 1 and stats["bridges_previous_only"] == 1
    assert stats["previous_from_no_damage_row"] == 1 and stats["current_folded_keys"] == 1
    assert stats["previous_rows_without_key"] == 1
    assert "transition" not in json.dumps(stats)  # linkage counts only


def test_cli_writes_panel_and_stats(tmp_path: Path) -> None:
    _write_root(tmp_path)
    main(["build", "--root", str(tmp_path)])
    rows = read_jsonl_gz(tmp_path / "panel" / "elements.jsonl.gz")
    stats = json.loads((tmp_path / "panel" / "stats.json").read_text(encoding="utf-8"))
    assert len(rows) == stats["rows"] == 6  # noqa: PLR2004 - B1: 5 keys, B2: 1, no B3/B9


def test_no_damage_step_lists_code_98_elements_and_element_coverage(tmp_path: Path) -> None:
    _write_root(tmp_path)
    elements, per_bridge, stats = no_damage_elements(tmp_path, SALT)
    b1 = salted_digest(SALT, "bridge", "B1")[:16]
    assert [(e["element"], e["previous"], e["current"]) for e in elements] == [
        ("0102", True, False), ("0103", True, True)]  # fmt: skip
    assert all(e["bridge"] == b1 for e in elements)
    by = {b["bridge"]: b for b in per_bridge}
    assert (
        by[b1]["element_coverage"] == 0.75
    )  # 0101, 0102, 0103 found again; 0301 not  # noqa: PLR2004
    assert by[b1]["role"] == FIT and len(by) == 2  # noqa: PLR2004 - B3 has no role, B9 one cycle
    assert stats == {"bridges": 2, "bridges_without_role": 1, "no_damage_both": 1,
                     "previous_no_damage": 2}  # fmt: skip
    main(["no-damage", "--root", str(tmp_path)])
    assert len(read_jsonl_gz(tmp_path / "panel" / "no_damage_elements.jsonl.gz")) == 2  # noqa: PLR2004
    assert not (tmp_path / "panel" / "elements.jsonl.gz").exists()  # the rows are left alone
