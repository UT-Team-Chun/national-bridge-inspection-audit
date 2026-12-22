r"""Read the damage-photograph pages of an xROAD FY2024 whole-report PDF: photographs and pairs.

The FY2024 PDFs print each damage's photographs on the pages labelled 「その3-2」 (損傷写真),
in a table of blocks. A block holds one photograph and its record: 写真番号 (photo number),
撮影年月日 (date), 部材名 and 要素番号 (member and element), 損傷の種類 and 損傷程度 (type and
grade), and a side column with 前回損傷程度 (the grade recorded at the previous inspection) and
メモ. A previous inspection's photograph has its own block, numbered 前回-N (N is its number at
that inspection, as in the bureau database's photograph table), and carries 前回点検年度:YYYY年度. This is
form 10 of the JSON (current and previous photographs), which xROAD no longer serves for
FY2024.

- **Blocks** are found from their 写真番号 labels: a block spans the columns up to the next
  label in its row and the rows up to the next label in its column. A field's value is the next
  non-empty cell to the right of its label within the block (前回損傷程度 and メモ: the next
  one below).
- **Photographs**: an image belongs to the block whose cells hold its centre (the largest one if
  several do).
- **Pairs**: a damage's previous photographs and its current ones are the blocks with the same
  span, member, element number (without its position) and damage type, as the bureau database links them.
- Text is read as ``xroad_pdf`` reads it (NFKC, no spaces; element positions split off; any dash
  in 前回-N becomes "-"); dates become YYYY-MM-DD. No image is decoded here: a photograph is its
  ``xref`` in the PDF (0 for an image drawn inline, which has no xref: ``image_inline``). A block
  with a number but neither a date nor an image (the service puts a dummy in place of a
  photograph that may show a person) is kept with ``placeholder`` set.
- **Previous blocks**: numbered 前回-N, or numbered 前回 without a readable N, or numbered
  neither way and carrying 前回点検年度 (``previous_no`` is N, or "" when it does not read; None
  for a current block). A block numbered with digits only is current even if a memo mentions
  前回点検年度 (``previous_year_on_current``).
- ``photo_blocks(path, stats)`` counts the pages it reads, the small tables it skips (the
  page's header tables) and the photograph pages where it finds no block.
"""

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pymupdf

from alg.core.inspection_record.xroad_pdf import (
    DASHES,
    HEAD_LINES,
    POSITIONED,
    norm,
    span_in_tables,
    span_of,
)

PHOTO_FORM = "3-2"
FORM_LABEL = re.compile(r"その(\d+(?:-\d+)?)")
ANCHOR = "写真番号"
RIGHT = {"写真番号": "photo_no", "撮影年月日": "date", "部材名": "member",
         "要素番号": "element_no", "損傷の種類": "damage_type", "損傷程度": "grade"}  # fmt: skip
BELOW = {"前回損傷程度": "previous_grade", "メモ": "memo"}
LABELS = frozenset(RIGHT) | frozenset(BELOW)
PREVIOUS_NO = re.compile(r"前回-(\d+)")
PREVIOUS_YEAR = re.compile(r"前回点検年度:?(\d{4})")
DATE = re.compile(r"(\d{4})[./年-](\d{1,2})[./月-](\d{1,2})")
GRADES = frozenset("abcde")
MIN_ROWS = 10  # the photograph table, not the page's header tables

Box = tuple[float, float, float, float]


def _date(text: str) -> str:
    m = DATE.search(text)
    return f"{m[1]}-{int(m[2]):02d}-{int(m[3]):02d}" if m else ""


def _anchors(cells: Sequence[Sequence[str | None]]) -> list[tuple[int, int]]:
    return [
        (r, c) for r, row in enumerate(cells) for c, cell in enumerate(row) if norm(cell) == ANCHOR
    ]


def _extent(
    anchors: list[tuple[int, int]], r: int, c: int, rows: int, cols: int
) -> tuple[int, int]:
    """Return the last row and column of the block whose 写真番号 label is at (r, c)."""
    right = [c2 for r2, c2 in anchors if r2 == r and c2 > c]
    below = [r2 for r2, c2 in anchors if c2 == c and r2 > r]
    return (min(below) - 1 if below else rows - 1), (min(right) - 1 if right else cols - 1)


def _value_right(row: Sequence[str | None], c: int, last: int) -> str:
    for cell in row[c + 1 : last + 1]:
        text = norm(cell)
        if text in LABELS:
            return ""
        if text:
            return text
    return ""


def _value_below(cells: Sequence[Sequence[str | None]], r: int, c: int, last: int) -> str:
    for row in cells[r + 1 : last + 1]:
        text = norm(row[c]) if c < len(row) else ""
        if text in LABELS:
            return ""
        if text:
            return text
    return ""


def _holds(area: Sequence[Box], box: Box) -> bool:
    """Whether one of the cells in ``area`` holds the centre of ``box``."""
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in area)


def table_blocks(
    cells: Sequence[Sequence[str | None]],
    boxes: Sequence[Sequence[Box | None]],
    images: Sequence[tuple[int, Box]],
) -> list[dict[str, Any]]:
    """Read the photograph blocks of one table from its cell texts, their boxes and the images."""
    rows, cols = len(cells), max((len(row) for row in cells), default=0)
    anchors = _anchors(cells)
    out = []
    for r, c in anchors:
        last_row, last_col = _extent(anchors, r, c, rows, cols)
        block: dict[str, Any] = {}
        for r2 in range(r, last_row + 1):
            row = cells[r2]
            for c2 in range(c, min(last_col, len(row) - 1) + 1):
                text = norm(row[c2])
                if text in RIGHT and RIGHT[text] not in block:
                    block[RIGHT[text]] = _value_right(row, c2, last_col)
                elif text in BELOW and BELOW[text] not in block:
                    block[BELOW[text]] = _value_below(cells, r2, c2, last_row)
                elif PREVIOUS_YEAR.search(text) and "previous_year" not in block:
                    block["previous_year"] = PREVIOUS_YEAR.search(text)[1]
        area = [b for row in boxes[r : last_row + 1] for b in row[c : last_col + 1] if b]
        inside = [(xref, box) for xref, box in images if _holds(area, box)]
        if inside:
            xref, box = max(inside, key=lambda i: (i[1][2] - i[1][0]) * (i[1][3] - i[1][1]))
            block["xref"], block["image_box"] = xref, [round(v, 1) for v in box]
            block["image_inline"] = xref == 0
        if not block.get("photo_no") and "xref" not in block:
            continue  # an empty block
        block["placeholder"] = "xref" not in block and not block.get("date")
        block["date"] = _date(block.get("date", ""))
        grade = block.get("grade", "")
        block["grade"] = grade.lower() if grade.lower() in GRADES else grade
        previous = block.get("previous_grade", "")
        block["previous_grade"] = previous.lower() if previous.lower() in GRADES else previous
        positioned = POSITIONED.fullmatch(block.get("element_no", ""))
        if positioned:
            block["element_no"], block["element_position"] = positioned[1], positioned[2].upper()
        block["photo_no"] = block.get("photo_no", "").translate(DASHES)  # 前回‐N (U+2010) too
        block["previous_no"] = _previous_no(block)
        out.append(block)
    return out


def _previous_no(block: dict[str, Any]) -> str | None:
    """N of a previous block (前回-N), "" when it does not read, None for a current block.

    A number of digits only is a current photograph's, even when a cell of the block (a memo)
    mentions 前回点検年度 (``previous_year_on_current`` marks it); a block numbered neither way
    is previous when it carries 前回点検年度.
    """
    number = PREVIOUS_NO.fullmatch(block["photo_no"])
    if number:
        return number[1]
    if block["photo_no"].isdigit():
        if "previous_year" in block:
            block["previous_year_on_current"] = True
        return None
    if block["photo_no"].startswith("前回") or "previous_year" in block:
        return ""
    return None


def photo_blocks(path: Path, stats: Counter[str] | None = None) -> list[dict[str, Any]]:
    """Every photograph block of the 「その3-2」 pages of one FY2024 PDF, in page order."""
    out: list[dict[str, Any]] = []
    counts: Counter[str] = Counter() if stats is None else stats
    with pymupdf.open(path) as doc:
        for number, page in enumerate(doc, start=1):
            lines = [norm(x) for x in page.get_text("text").splitlines() if x.strip()]
            head = [m for line in lines[:HEAD_LINES] for m in FORM_LABEL.findall(line)]
            if not head or head[0] != PHOTO_FORM:
                continue
            counts["photo_pages"] += 1
            tables = page.find_tables().tables
            texts = [t.extract() for t in tables]
            span = span_in_tables(texts) or span_of(lines)
            images = [(i["xref"], tuple(i["bbox"])) for i in page.get_image_info(xrefs=True)]
            found = 0
            for table, cells in zip(tables, texts, strict=True):
                if table.row_count < MIN_ROWS:
                    counts["small_tables_skipped"] += 1
                    continue
                boxes = [list(row.cells) for row in table.rows]
                blocks = table_blocks(cells, boxes, images)
                found += len(blocks)
                out.extend({"page": number, "span": span, **block} for block in blocks)
            counts["photo_pages_without_blocks"] += found == 0
    return out


def damage_key(block: dict[str, Any]) -> tuple[str, str, str, str]:
    """Return the damage a block shows: span, member, element number and damage type."""
    return (block.get("span", ""), block.get("member", ""), block.get("element_no", ""),
            block.get("damage_type", ""))  # fmt: skip


def photo_pairs(blocks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group each damage's previous-inspection blocks with its current ones (damages with both)."""
    current: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    previous: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for b in blocks:
        (previous if b.get("previous_no") is not None else current)[damage_key(b)].append(b)
    return [{"key": list(k), "current": current[k], "previous": previous[k]}
            for k in previous if k in current]  # fmt: skip
