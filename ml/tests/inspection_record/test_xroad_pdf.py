import pytest
pytest.importorskip('pymupdf')
"""The xROAD PDF reader on synthetic PDFs (no real record)."""

from pathlib import Path

import pymupdf

from alg.core.inspection_record.xroad_pdf import (
    as_form,
    columns,
    element_rows,
    span_in_tables,
    span_of,
    table_rows,
)

HEADER_2019 = [
    ["工種", "材料", "部材種別", None, "要素番号", "損傷程度", "定量的に取得した値", "単位",
     "損傷パターン", "損傷の種類", "分類"],
    [None, None, "名称", "記号", None, "損傷程度の評価", None, None, None, None, None],
]  # fmt: skip


def test_columns_are_found_by_header_words_whatever_their_position() -> None:
    cols, start = columns(HEADER_2019)
    assert start == 2
    assert cols["part_material_code"] == 3
    assert cols["damage_level"] == 5  # 損傷程度の評価 wins over 損傷程度
    assert cols["damage_type_value"] == 9
    wide = [["", "現地確認年月日", *row] for row in HEADER_2019]
    cols, _ = columns(wide)
    assert cols["element_no"] == 6
    assert columns([["橋梁名", "路線名"], ["x", "y"]]) is None


def test_rows_carry_merged_member_and_element_cells_down() -> None:
    table = [
        *HEADER_2019,
        ["S", "S", "主桁", "Mg", "0101", "\uff45", "", "", "", "防食機能の劣化", ""],
        [None, None, None, None, None, "c", "0.3", "mm", "(1)", "腐食", ""],
        ["S", "S", "横桁", "Cr", "0201", "a", "", "", "", "NON", ""],
        ["", "", "", "", "", "", "", "", "", "", ""],
    ]
    rows = table_rows(table, "1", 7)
    assert [(r["part_material_code"], r["element_no"], r["damage_level"], r["damage_type_value"])
            for r in rows] == [("Mg", "0101", "e", "防食機能の劣化"), ("Mg", "0101", "c", "腐食"),
                               ("Cr", "0201", "a", "NON")]  # fmt: skip
    assert rows[1]["fixed_get_value"] == "0.3"
    assert "element_position" not in rows[0]
    assert rows[1]["fixed_get_unit"] == "mm"
    assert {r["diameter"] for r in rows} == {"1"}


def test_a_position_appended_to_the_element_number_is_split_off() -> None:
    table = [
        *HEADER_2019,
        ["S", "S", "主桁", "Mg", "0101B", "d", "", "", "", "腐食", ""],
        ["S", "S", "主桁", "Mg", "0101l", "c", "", "", "", "腐食", ""],
    ]
    rows = table_rows(table, "1", 1)
    assert [(r["element_no"], r["element_position"]) for r in rows] == [
        ("0101", "B"),
        ("0101", "L"),
    ]


def test_span_is_read_after_its_label() -> None:
    assert span_of(["橋梁名", "径間番号", "2", "工種"]) == "2"
    assert span_of(["径間番号1-2"]) == "1-2"
    assert span_of(["径間番号", "工種"]) == ""
    assert span_in_tables([[["橋梁名", "x"], ["径間番号", None, "3"]]]) == "3"
    assert span_in_tables([[["径間番号", "路線名"], ["2", "y"]]]) == "2"  # the cell below
    assert span_in_tables([[["径間番号", "路線名"], ["", "y"]]]) == ""
    assert span_in_tables([[["径間番号", "1\u20102"]]]) == "1-2"  # FY2024 writes 1‐2
    assert span_of(["径間番号", "3\u22121"]) == "3-1"


def test_whole_pdf_skips_labelled_pages_and_lays_rows_out_as_a_form(tmp_path: Path) -> None:
    doc = pymupdf.open()
    for label, span in (("その10 損傷写真", "1"), ("", "1"), ("", "2")):
        page = doc.new_page()
        y = 40
        for line in (label, "径間番号", span):
            if line:
                page.insert_text((50, y), line, fontname="japan")
                y += 16
        rows = [*HEADER_2019, ["S", "S", "主桁", "Mg", f"0{span}01", "d", "", "", "", "腐食", ""]]
        y = 120
        for row in rows:
            x = 20
            for cell in row:
                page.draw_rect(pymupdf.Rect(x, y, x + 50, y + 18))
                if cell:
                    page.insert_text((x + 2, y + 13), cell, fontname="japan", fontsize=7)
                x += 50
            y += 18
    path = tmp_path / "report.pdf"
    doc.save(path)
    rows = element_rows(path)
    assert [(r["diameter"], r["element_no"]) for r in rows] == [("1", "0101"), ("2", "0201")]
    form = as_form(rows, 2024)
    spans = form["result"][0]["pdf"]
    assert [s["diameter"] for s in spans] == ["1", "2"]
    assert spans[0]["pdf_rows"][0]["damage_type_value"] == "腐食"
    assert "page" not in spans[0]["pdf_rows"][0]
