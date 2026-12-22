"""The expert check of visible change: a protected, pick-only workbook that reads back (Q1-Q7)."""

import io
import zipfile
from pathlib import Path

import pytest
from openpyxl import Workbook, load_workbook
from PIL import Image

from cgm_ml.expert.change_workbook import (
    BOUNDARY,
    BOUNDARY_CODES,
    BOUNDARY_SUBCODES,
    HEADERS,
    LEGACY_BOUNDARY,
    NOT_ASKED,
    REFERENCE_LINES,
    THUMB_DISPLAY,
    THUMB_SIZE,
    ChangeItem,
    build_change_workbook,
    read_change_workbook,
)


def _photo(path: Path, shade: int) -> Path:
    Image.new("RGB", (640, 480), (shade, shade, shade)).save(path)
    return path


def test_workbook_round_trip(tmp_path: Path) -> None:
    items = [ChangeItem(f"{i:03d}", _photo(tmp_path / f"a{i}.jpg", 40 * i),
                        _photo(tmp_path / f"b{i}.jpg", 200 - 40 * i), "腐食・主桁（鋼）")
             for i in range(1, 4)]  # fmt: skip
    path = build_change_workbook(items, tmp_path / "R1_01.xlsx", title="変化の確認")
    wb = load_workbook(path)
    ws = wb["評価"]
    assert ws.protection.sheet  # only the answer cells are unlocked
    assert not ws["E2"].protection.locked and ws["A2"].protection.locked
    assert len(ws._images) == 6  # two photographs per row
    assert "前回" not in str([c.value for c in ws[1]])  # the order is not revealed in the header
    wb = load_workbook(path)  # a fresh copy to write in (a rater's session)
    ws = wb["評価"]
    ws["E2"], ws["F2"], ws["G2"], ws["H2"], ws["I2"] = "写真 2", "c", "d", "同じ場所", "写真 1"
    ws["E3"], ws["F3"], ws["G3"] = "同程度", "b", "b"  # Q4 and Q5 left empty
    wb.save(path)
    answers = {a.item_id: a for a in read_change_workbook(path)}
    assert answers["001"].complete and answers["001"].more_severe == "写真 2"
    assert answers["001"].same_place == "同じ場所" and answers["001"].earlier == "写真 1"
    assert not answers["002"].complete and answers["003"].more_severe is None
    headers = [c.value for c in load_workbook(path)["評価"][1]]
    assert "Q4 2 枚は同じ場所か" in headers and "Q5 先に撮ったと思うのは" in headers
    for cell, bad in (("F4", "f"), ("H4", "たぶん")):
        wb = load_workbook(path)
        wb["評価"][cell] = bad
        wb.save(path)
        with pytest.raises(ValueError, match="unexpected answer"):
            read_change_workbook(path)
        wb = load_workbook(path)
        wb["評価"][cell] = None
        wb.save(path)


Q1_TO_Q5 = (
    "Q1 損傷が重く見えるのは",
    "Q2 写真 1 の程度",
    "Q3 写真 2 の程度",
    "Q4 2 枚は同じ場所か",
    "Q5 先に撮ったと思うのは",
)
DEEP, SURFACE, COATING, NEITHER, UNSURE = BOUNDARY  # the five answers of 2026-12-08


def test_q6_q7_follow_q5_on_corrosion_and_coating_rows_only(tmp_path: Path) -> None:
    a, b = _photo(tmp_path / "a.jpg", 60), _photo(tmp_path / "b.jpg", 160)
    items = [
        ChangeItem("C0001", a, b, "腐食\n主桁（鋼）", boundary=True),
        ChangeItem("C0002", a, b, "ひびわれ\n床版"),
        ChangeItem("C0003", a, b, "防食機能の劣化\n主桁（鋼）", boundary=True),
    ]
    path = build_change_workbook(items, tmp_path / "R1_01.xlsx", title="変化の確認")
    ws = load_workbook(path)["評価"]
    headers = [c.value for c in ws[1]]
    assert tuple(headers[4:9]) == Q1_TO_Q5  # Q1-Q5: wording and columns unchanged
    assert headers[9].startswith("Q6 写真 1") and headers[10].startswith("Q7 写真 2")
    assert headers[11] == "コメント（任意）" and tuple(headers[:12]) == HEADERS
    assert headers[13] == "残りの件数" and "K2" in ws["N2"].value  # the counter covers Q6/Q7
    # rows that do not ask Q6/Q7: 対象外, locked; rows that ask: empty, unlocked
    assert ws["J3"].value == NOT_ASKED and ws["K3"].value == NOT_ASKED
    assert ws["J3"].protection.locked and ws["K3"].protection.locked
    assert ws["J2"].value is None and not ws["J2"].protection.locked
    assert ws["K4"].value is None and not ws["K4"].protection.locked
    rules = [dv for dv in ws.data_validations.dataValidation if DEEP in dv.formula1]
    assert len(rules) == 1
    ranges = str(rules[0].sqref)
    assert "J2:K2" in ranges and "J4:K4" in ranges and "J3" not in ranges
    assert rules[0].formula1 == '"' + ",".join(BOUNDARY) + '"'  # the five, in order
    assert len(rules[0].formula1) < 255  # Excel's limit on a list typed into the rule
    assert not any(old in rules[0].formula1.split('"')[1].split(",") for old in LEGACY_BOUNDARY)
    wb = load_workbook(path)
    ws = wb["評価"]
    for column, value in zip("EFGHIJKL", ("写真 1", "d", "c", "同じ場所", "写真 2", DEEP,
                                          COATING, "錆汁あり"), strict=True):  # fmt: skip
        ws[f"{column}2"] = value
    for column, value in zip(
        "EFGHI", ("同程度", "b", "b", "同じ場所", "判断できない"), strict=True
    ):
        ws[f"{column}3"] = value  # Q6/Q7 not asked: complete on Q1-Q5
    for column, value in zip("EFGHIJ", ("写真 2", "c", "c", "違う場所", "写真 1", "どちらも見えない"),
                             strict=True):  # fmt: skip
        ws[f"{column}4"] = value  # Q7 left empty
    wb.save(path)
    answers = {x.item_id: x for x in read_change_workbook(path)}
    first = answers["C0001"]
    assert first.complete and first.boundary_first == DEEP
    assert first.boundary_second == COATING and first.comment == "錆汁あり"
    assert BOUNDARY_CODES[BOUNDARY_SUBCODES[first.boundary_second]] == "coating_only"
    assert answers["C0002"].complete  # 対象外 counts as filled
    assert answers["C0002"].boundary_first is None and answers["C0002"].boundary_second is None
    assert not answers["C0003"].complete and answers["C0003"].boundary_first == "どちらも見えない"
    wb = load_workbook(path)
    wb["評価"]["K4"] = "たぶん塗装"
    wb.save(path)
    with pytest.raises(ValueError, match="unexpected answer"):
        read_change_workbook(path)


def test_a_workbook_made_before_q6_q7_still_reads(tmp_path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "評価"
    ws.append(["No", "写真 1", "写真 2", "損傷の種類・部材", *Q1_TO_Q5, "コメント（任意）"])
    ws.append(["C0001", None, None, "腐食", "写真 1", "c", "d", "同じ場所", "写真 2", "メモ"])
    ws.append(["C0002", None, None, "腐食", "同程度", "b", None, None, None, None])
    path = tmp_path / "old.xlsx"
    wb.save(path)
    first, second = read_change_workbook(path)
    assert first.complete and first.comment == "メモ" and first.earlier == "写真 2"
    assert first.boundary_first is None and first.boundary_second is None
    assert not second.complete and second.grade_first == "b"


def test_the_five_answers_are_coded_and_the_two_old_ones_still_read(tmp_path: Path) -> None:
    assert len(BOUNDARY) == 5 and UNSURE == "判断できない" and NEITHER == "どちらも見えない"
    assert "腐食 d・e" in DEEP and "板厚減少" in DEEP and "腐食 b・c" in SURFACE
    assert "耐候性鋼材" in COATING and "点錆" in COATING
    assert [BOUNDARY_SUBCODES[x] for x in BOUNDARY] == [
        "corrosion_deep", "corrosion_surface", "coating_only", "neither", "unclear"]  # fmt: skip
    assert [BOUNDARY_SUBCODES[x] for x in LEGACY_BOUNDARY] == ["corrosion_deep", "coating_only"]
    # both corrosion answers fall on the 01 腐食 side, so 01 against 05 compares as before
    assert {x: BOUNDARY_CODES[BOUNDARY_SUBCODES[x]] for x in (*BOUNDARY, *LEGACY_BOUNDARY)} == {
        DEEP: "corrosion", SURFACE: "corrosion", COATING: "coating_only", NEITHER: "neither",
        UNSURE: "unclear", LEGACY_BOUNDARY[0]: "corrosion", LEGACY_BOUNDARY[1]: "coating_only"}  # fmt: skip
    a, b = _photo(tmp_path / "a.jpg", 60), _photo(tmp_path / "b.jpg", 160)
    rows = [ChangeItem(f"C{i:04d}", a, b, "腐食\n主桁（鋼）", boundary=True) for i in range(1, 5)]
    path = build_change_workbook(rows, tmp_path / "R1_01.xlsx", title="変化の確認")
    wb = load_workbook(path)
    ws = wb["評価"]
    said = ((SURFACE, NEITHER), (UNSURE, DEEP), LEGACY_BOUNDARY, (COATING, LEGACY_BOUNDARY[0]))
    for row, (q6, q7) in enumerate(said, start=2):
        for column, value in zip("EFGHIJK", ("同程度", "c", "c", "同じ場所", "写真 1", q6, q7),
                                 strict=True):  # fmt: skip
            ws[f"{column}{row}"] = value
    wb.save(path)
    answers = read_change_workbook(path)
    assert all(x.complete for x in answers)
    assert [(x.boundary_first, x.boundary_second) for x in answers] == list(said)


def test_the_quick_reference_explains_the_five_answers_and_coating() -> None:
    text = "\n".join(REFERENCE_LINES)
    assert all(choice in text for choice in BOUNDARY)
    corrosion = next(line for line in REFERENCE_LINES if line.startswith("・腐食："))
    assert "b・c" in corrosion and "板厚の減少が見えない" in corrosion
    assert "d・e" in corrosion and "膨張" in corrosion
    coating = next(line for line in REFERENCE_LINES if line.startswith("・防食機能の劣化："))
    assert "耐候性鋼材" in coating and "点錆" in coating and "めっき" in coating
    assert "a・c・d・e" in coating and "b はありません" in coating


def test_photographs_are_embedded_sharp_and_shown_in_the_same_box(tmp_path: Path) -> None:
    assert THUMB_SIZE == (960, 720) and THUMB_DISPLAY == (320, 240)
    wide = tmp_path / "wide.jpg"
    Image.new("RGB", (2000, 1500), (60, 90, 120)).save(wide)
    tall = tmp_path / "tall.jpg"
    Image.new("RGB", (600, 1200), (120, 90, 60)).save(tall)
    path = build_change_workbook([ChangeItem("C0001", wide, tall, "腐食")], tmp_path / "R1_01.xlsx",
                                 title="t")  # fmt: skip
    with zipfile.ZipFile(path) as z:
        media = sorted(n for n in z.namelist() if n.startswith("xl/media/"))
        sizes = [Image.open(io.BytesIO(z.read(n))).size for n in media]
        formats = [Image.open(io.BytesIO(z.read(n))).format for n in media]
    assert sizes == [(960, 720), (360, 720)] and formats == ["JPEG", "JPEG"]  # full pixels kept
    ws = load_workbook(path)["評価"]
    shown = [(im.anchor.ext.width / 9525, im.anchor.ext.height / 9525) for im in ws._images]
    assert shown == [(320, 240), (120, 240)]  # inside the 320 x 240 box, aspect kept
    assert ws.row_dimensions[2].height == 185 and ws.column_dimensions["B"].width == 46
