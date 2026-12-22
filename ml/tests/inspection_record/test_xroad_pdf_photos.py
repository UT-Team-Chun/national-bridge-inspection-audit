import pytest
pytest.importorskip('pymupdf')
"""The photograph-page reader on a synthetic table laid out as the FY2024 PDFs lay it out."""

from alg.core.inspection_record.xroad_pdf_photos import photo_pairs, table_blocks

ROWS, COLS = 15, 19
STARTS = (1, 6, 13)  # each block's first column; the last column holds 前回損傷程度 and メモ
LASTS = (5, 12, 18)


def _grid(blocks: dict[tuple[int, int], dict[str, str]]) -> list[list[str | None]]:
    cells: list[list[str | None]] = [[""] * COLS for _ in range(ROWS)]
    for (r, k), b in blocks.items():
        c, last = STARTS[k], LASTS[k]
        cells[r][c : c + 4] = ["写真番号", b["no"], "撮影年月日", b["date"]]
        cells[r + 1][c : c + 4] = ["部材名", b["member"], "要素番号", b["element"]]
        cells[r + 2][c : c + 4] = ["損傷の種類", b["type"], "損傷程度", b["grade"]]
        cells[r + 3][last] = b.get("side", "前回損傷程度")
        cells[r + 4][last] = b.get("previous", "")
        cells[r + 5][last] = "メモ"
        cells[r + 6][last] = b.get("memo", "")
        cells[r + 4][c + 1] = None  # covered by the photograph's merged cell
    return cells


def _boxes() -> list[list[tuple[float, float, float, float]]]:
    return [
        [(c * 10.0, r * 10.0, c * 10.0 + 10, r * 10.0 + 10) for c in range(COLS)]
        for r in range(ROWS)
    ]


def test_blocks_and_pairs_of_current_and_previous_photographs() -> None:
    cells = _grid({
        (1, 0): {"no": "3", "date": "2024.10.05", "member": "主桁", "element": "0101B",
                 "type": "腐食", "grade": "D", "previous": "c", "memo": "下フランジに腐食"},
        (1, 1): {"no": "前回\u20103", "date": "2019/9/2", "member": "主桁", "element": "0101",
                 "type": "腐食", "grade": "c", "side": "前回点検年度:2019年度", "previous": "c"},
        (8, 0): {"no": "4", "date": "2024.10.05", "member": "床版", "element": "0201",
                 "type": "ひびわれ", "grade": "b"},
    })  # fmt: skip
    images = [
        (11, (25.0, 45.0, 45.0, 65.0)),
        (12, (75.0, 45.0, 95.0, 65.0)),
        (13, (25.0, 115.0, 45.0, 135.0)),
    ]
    blocks = table_blocks(cells, _boxes(), images)
    assert [b["photo_no"] for b in blocks] == ["3", "前回-3", "4"]  # empty blocks are left out
    assert not any(b["placeholder"] for b in blocks)
    now, before, _ = blocks
    assert now["date"] == "2024-10-05"
    assert before["date"] == "2019-09-02"
    assert (now["element_no"], now["element_position"]) == ("0101", "B")
    assert now["grade"] == "d"
    assert now["previous_grade"] == "c"
    assert now["memo"] == "下フランジに腐食"
    assert before["previous_no"] == "3"  # its own number at the previous inspection
    assert before["previous_year"] == "2019"
    assert now["previous_no"] is None
    assert [b["xref"] for b in blocks] == [11, 12, 13]
    pairs = photo_pairs([{"page": 1, "span": "1", **b} for b in blocks])
    assert len(pairs) == 1  # the same damage (span, member, element, type); 0201 has no previous
    assert [b["xref"] for b in pairs[0]["current"]] == [11]
    assert [b["xref"] for b in pairs[0]["previous"]] == [12]
    assert pairs[0]["key"] == ["1", "主桁", "0101", "腐食"]


def test_inline_images_and_previous_blocks_without_a_readable_number() -> None:
    cells = _grid({
        (1, 0): {"no": "5", "date": "2024.10.05", "member": "主桁", "element": "0101",
                 "type": "腐食", "grade": "c"},
        (1, 1): {"no": "前回", "date": "2019/9/2", "member": "主桁", "element": "0101",
                 "type": "腐食", "grade": "c"},
        (8, 0): {"no": "", "date": "2019/9/3", "member": "主桁", "element": "0102",
                 "type": "腐食", "grade": "b", "side": "前回点検年度:2019年度"},
        (8, 1): {"no": "12", "date": "2024.10.05", "member": "主桁", "element": "0103",
                 "type": "腐食", "grade": "c", "memo": "前回点検年度:2019年度より進行"},
    })  # fmt: skip
    images = [
        (0, (25.0, 45.0, 45.0, 65.0)),  # drawn inline: no xref
        (12, (75.0, 45.0, 95.0, 65.0)),
        (13, (25.0, 115.0, 45.0, 135.0)),
        (14, (75.0, 115.0, 95.0, 135.0)),
    ]
    blocks = table_blocks(cells, _boxes(), images)
    # 前回 without N; no number but 前回点検年度; a current number whose memo mentions the year
    assert [b["previous_no"] for b in blocks] == [None, "", "", None]
    assert blocks[3].get("previous_year_on_current") is True
    assert [b["image_inline"] for b in blocks] == [True, False, False, False]
    assert not blocks[0]["placeholder"]  # it has an image, only not one we can extract
