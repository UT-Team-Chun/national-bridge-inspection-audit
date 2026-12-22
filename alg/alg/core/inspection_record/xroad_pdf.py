r"""Read the element evaluation tables of an xROAD whole-report PDF into rows of the JSON forms.

xROAD serves the FY2024 inspection records only as one PDF per inspection (定期点検調書一式); its
JSON forms stop at FY2023. The PDF prints the evaluation tables of forms 11 and 12 (損傷程度の評価)
with one row per element and damage type and the fields of the JSON forms: member name and code,
element number, grade, a measured value and its unit, damage pattern, damage type and class.
FY2019 PDFs print them in 11 columns, FY2024 PDFs in 15 (cells of the page header share the
table), so the columns are found by their header words, never by position.

- **Pages**: the evaluation tables sit on pages whose head carries no form label (「その N」).
- **Span**: the cell after or below a 径間番号 cell in the page's tables (``span_in_tables``),
  else the page text after 径間番号 (``span_of``). FY2024 PDFs join a span and its division with
  U+2010 HYPHEN (or another dash), the JSON forms with "-" (1-1); every dash becomes "-".
- **Merged cells**: pymupdf gives ``None`` for a cell covered by a merge. Work type, material,
  member name and code and the element number are carried down within a table; the other fields
  are not.
- **Element positions**: the 2024 manual splits some elements by position (L/R/T/B), and the
  FY2024 PDFs append it to the element number (0101B). The number stays in ``element_no``, as the
  JSON forms and earlier years write it, and the letters go to ``element_position``; rows of one
  element then fold as the Kanto element panel folds them.
- **Text**: NFKC without spaces. Grades are lower case (a-e; 不可視 stays as written). An element
  without damage is a row whose damage type is ``NON``, as in the JSON forms.

``as_form`` lays the rows out as a JSON form (``result`` -> spans with ``diameter`` -> rows), so
code that reads the JSON forms reads them unchanged. Only pymupdf and the standard library are
used; nothing here fetches anything.
"""

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pymupdf

LABEL = re.compile(r"その\d+")
HEAD_LINES = 4  # lines at the top of a page searched for its form label
HEADER_ROWS = 4  # rows at the top of a table searched for header words
SPAN = re.compile(r"\d+(?:-\d+)?")
SPAN_LOOKAHEAD = 3  # lines after 径間番号 searched for the span number
# FY2024 PDFs write a divided span with U+2010 HYPHEN; the JSON forms write 1-1
DASHES = str.maketrans(
    dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u30fc\uff70\ufe63", "-")
)

HEADERS = {
    "工種": "work",
    "材料": "material",
    "名称": "part_material_value",
    "記号": "part_material_code",
    "要素番号": "element_no",
    "損傷程度の評価": "damage_level",
    "損傷程度": "damage_level",
    "定量的に取得した値": "fixed_get_value",
    "単位": "fixed_get_unit",
    "損傷パターン": "damage_pattern",
    "損傷の種類": "damage_type_value",
    "分類": "damage_class",
}
"""Header word -> field; 損傷程度の評価 is preferred to 損傷程度 when a table holds both."""

REQUIRED = ("part_material_code", "element_no", "damage_level", "damage_type_value")
CARRIED = ("work", "material", "part_material_value", "part_material_code", "element_no")
GRADES = frozenset("abcde")
POSITIONED = re.compile(r"(\d+)([A-Za-z]+)")  # an element number with its position (0101B)


def norm(text: object) -> str:
    """NFKC, without spaces (``None`` -> "")."""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(text or "")))


def columns(table: Sequence[Sequence[object]]) -> tuple[dict[str, int], int] | None:
    """Map each field to its column by the header words, and count the header rows.

    ``None`` when the table is not an evaluation table (a required field has no column).
    """
    found: dict[str, int] = {}
    last = -1
    for r, row in enumerate(table[:HEADER_ROWS]):
        for c, cell in enumerate(row):
            field = HEADERS.get(norm(cell))
            if field is None:
                continue
            exact = norm(cell) == "損傷程度の評価"
            if field not in found or (field == "damage_level" and exact):
                found[field] = c
            last = max(last, r)
    if not all(f in found for f in REQUIRED):
        return None
    return found, last + 1


def span_of(lines: Sequence[str]) -> str:
    """Return the span number printed after 径間番号 on a page ("" if none)."""
    for i, line in enumerate(lines):
        if "径間番号" not in line:
            continue
        rest = line.split("径間番号", 1)[1]
        for candidate in (rest, *lines[i + 1 : i + 1 + SPAN_LOOKAHEAD]):
            if SPAN.fullmatch(candidate.translate(DASHES)):
                return candidate.translate(DASHES)
    return ""


def span_in_tables(tables: Sequence[Sequence[Sequence[object]]]) -> str:
    """Return the span number in the cell after or below a 径間番号 cell ("" if none)."""
    for table in tables:
        for r, row in enumerate(table):
            for c, cell in enumerate(row):
                text = norm(cell)
                if "径間番号" not in text:
                    continue
                candidates = [text.split("径間番号", 1)[1]]
                candidates += [norm(x) for x in row[c + 1 : c + 1 + SPAN_LOOKAHEAD]]
                if r + 1 < len(table) and c < len(table[r + 1]):
                    candidates.append(norm(table[r + 1][c]))
                for candidate in candidates:
                    if SPAN.fullmatch(candidate.translate(DASHES)):
                        return candidate.translate(DASHES)
    return ""


def _grade(text: str) -> str:
    return text.lower() if text.lower() in GRADES else text


def table_rows(table: Sequence[Sequence[object]], span: str, page: int) -> list[dict[str, str]]:
    """Return the element rows of one evaluation table ([] if it is not one)."""
    mapped = columns(table)
    if mapped is None:
        return []
    cols, start = mapped
    carried: dict[str, str] = {}
    out = []
    for row in table[start:]:
        values = {}
        for field, c in cols.items():
            raw = row[c] if c < len(row) else None
            if raw is None and field in CARRIED:  # covered by a merged cell
                values[field] = carried.get(field, "")
            else:
                values[field] = norm(raw)
        for field in CARRIED:
            if values.get(field):
                carried[field] = values[field]
        if not values.get("element_no") or not (
            values.get("damage_type_value") or values.get("damage_level")
        ):
            continue
        values["damage_level"] = _grade(values.get("damage_level", ""))
        positioned = POSITIONED.fullmatch(values["element_no"])
        if positioned:
            values["element_no"], values["element_position"] = positioned[1], positioned[2].upper()
        out.append({"diameter": span, "page": str(page), **values})
    return out


def element_rows(path: Path) -> list[dict[str, str]]:
    """Read every element row of the evaluation tables of one whole-report PDF, in page order."""
    out: list[dict[str, str]] = []
    with pymupdf.open(path) as doc:
        for number, page in enumerate(doc, start=1):
            lines = [norm(x) for x in page.get_text("text").splitlines() if x.strip()]
            if any(LABEL.search(line) for line in lines[:HEAD_LINES]):
                continue
            tables = [table.extract() for table in page.find_tables().tables]
            span = span_in_tables(tables) or span_of(lines)
            for table in tables:
                out.extend(table_rows(table, span, number))
    return out


def as_form(rows: Iterable[Mapping[str, str]], nendo: int) -> dict[str, Any]:
    """Lay the rows out as a JSON form: spans (``diameter``) in order, rows in ``pdf_rows``."""
    spans: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        spans.setdefault(r["diameter"], []).append(
            {k: v for k, v in r.items() if k not in {"diameter", "page"}}
        )
    return {
        "result": [
            {"nendo": nendo, "pdf": [{"diameter": s, "pdf_rows": rs} for s, rs in spans.items()]}
        ]
    }
