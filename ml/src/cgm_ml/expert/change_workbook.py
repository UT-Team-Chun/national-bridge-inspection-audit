"""Workbooks for the expert check of visible change (plan P1, S1): two photographs of one damage.

Each row shows two photographs of the same damage, in an order drawn at random per row: the previous
inspection's and the current one's (a damage of the audit's sample), or two taken at one inspection
(a control: the same state). The rater is not told which is which, nor any recorded grade, so that
neither the expectation of deterioration nor the record can pull the answer. The rater picks, from
dropdowns only:

- Q1 which photograph shows the damage more severe (写真 1 / 写真 2 / 同程度 / 判断できない);
- Q2, Q3 the grade each photograph shows on the damage type's scale (a-e / 判断できない);
- Q4 whether the two photographs show the same place (同じ場所 / 違う場所 / 判断できない);
- Q5 which one the rater thinks was taken first (写真 1 / 写真 2 / 判断できない);
- Q6, Q7 (rows whose shown type is 腐食 or 防食機能の劣化) what photograph 1 (Q6) and photograph 2
  (Q7) show, one of five (``BOUNDARY``): corrosion with section loss or marked expansion (腐食 d・e),
  superficial corrosion without section loss (腐食 b・c), deterioration of the anticorrosion
  function only (paint or plating, spot rust, the abnormal rust of weathering steel), neither, or
  判断できない. Other rows hold 対象外 in both cells, locked.

Q4 and Q5 (added 2026-11-30, before any workbook was made; change log of the pre-registration) are
described only: Q4 tells whether a pair shows one place, Q5 whether the order can be guessed from
the photographs themselves (which would weaken the blinding of time). Q6 and Q7 (added 2026-12-07,
before any workbook was made; same change log, item (4)) come after Q5, the wording and order of
Q1-Q5 unchanged: the boundary between corrosion and coating deterioration on one photograph,
described only. ``read_change_workbook`` finds the columns by their headers, so a workbook made
before Q6 and Q7 reads back with both left empty.

Revised 2026-12-08 (before any workbook was made; same change log): Q6 and Q7 had two answers
(板厚減少等を伴う腐食 / 防食機能の劣化だけ（塗装の劣化や点錆）), which left superficial corrosion
(MLIT's 腐食 b・c, most photographs recorded 腐食) no place but the coating side. They now have the
five of ``BOUNDARY``; ``BOUNDARY_SUBCODES`` codes each answer (the two old answers too, which
still read back: ``LEGACY_BOUNDARY``) and ``BOUNDARY_CODES`` folds both corrosion answers into
``corrosion``, so the comparison of 01 腐食 with 05 防食機能の劣化 is the same as before. The
photographs are embedded at up to ``THUMB_SIZE`` (960 x 720) and shown in the same box as before
(``THUMB_DISPLAY``, 320 x 240), so that a rater can zoom in on fine cracks and spot rust; the quick
reference gains 防食機能の劣化 and the grades of 腐食.

The damage type and the member are given. The sheet is protected (only the answer cells unlock),
filled rows turn green and a counter shows how many are left; a second sheet holds the quick
reference. The key (which photograph is the previous one, and which rows are controls) stays out of
the workbook, with the study owner.
"""

import io
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.drawing.image import Image as XlImage
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill, Protection
from openpyxl.worksheet.datavalidation import DataValidation
from PIL import Image

MORE_SEVERE: tuple[str, ...] = ("写真 1", "写真 2", "同程度", "判断できない")
GRADES: tuple[str, ...] = ("a", "b", "c", "d", "e", "判断できない")
SAME_PLACE: tuple[str, ...] = ("同じ場所", "違う場所", "判断できない")
EARLIER: tuple[str, ...] = ("写真 1", "写真 2", "判断できない")
BOUNDARY: tuple[str, ...] = (  # Q6 and Q7 (2026-12-08): the dropdown
    "板厚減少・著しい膨張を伴う腐食（腐食 d・e 相当）",
    "板厚減少を伴わない表面的な腐食（腐食 b・c 相当）",
    "防食機能の劣化だけ（塗膜劣化・点錆・耐候性鋼材さび異常等）",
    "どちらも見えない",
    "判断できない",
)
LEGACY_BOUNDARY: tuple[str, ...] = (  # the 2026-12-07 answers: read back, never offered
    "板厚減少等を伴う腐食",
    "防食機能の劣化だけ（塗装の劣化や点錆）",
)
BOUNDARY_SUBCODES: dict[str, str] = {
    **dict(zip(BOUNDARY, ("corrosion_deep", "corrosion_surface", "coating_only", "neither",
                          "unclear"), strict=True)),
    **dict(zip(LEGACY_BOUNDARY, ("corrosion_deep", "coating_only"), strict=True)),
}  # fmt: skip
BOUNDARY_CODES: dict[str, str] = {  # subcode -> the side of 01 腐食 / 05 防食機能の劣化
    "corrosion_deep": "corrosion",
    "corrosion_surface": "corrosion",
    "coating_only": "coating_only",
    "neither": "neither",
    "unclear": "unclear",
}
BOUNDARY_TYPES: tuple[str, ...] = ("腐食", "防食機能の劣化")  # the shown types that ask Q6 and Q7
NOT_ASKED = "対象外"  # Q6 and Q7 on the other rows (locked)
BOUNDARY_READ: tuple[str, ...] = (*BOUNDARY, *LEGACY_BOUNDARY, NOT_ASKED)  # what Q6/Q7 may hold
COMMENT = "コメント（任意）"
HEADERS: tuple[str, ...] = (
    "No",
    "写真 1",
    "写真 2",
    "損傷の種類・部材",
    "Q1 損傷が重く見えるのは",
    "Q2 写真 1 の程度",
    "Q3 写真 2 の程度",
    "Q4 2 枚は同じ場所か",
    "Q5 先に撮ったと思うのは",
    "Q6 写真 1 に見えるのは（腐食・防食機能の劣化の行）",
    "Q7 写真 2 に見えるのは（腐食・防食機能の劣化の行）",
    COMMENT,
)
WIDTHS: tuple[int, ...] = (6, 46, 46, 22, 18, 14, 14, 16, 16, 24, 24, 24)
ANSWER_COLUMNS = "EFGHIJK"  # Q1-Q7: a row is done when none is empty (対象外 counts as filled)
NOT_ASKED_FILL = PatternFill("solid", fgColor="EDEDED")
THUMB_SIZE = (960, 720)  # the embedded JPEG at most (zoom in for fine cracks and spot rust)
THUMB_DISPLAY = (320, 240)  # the box it is shown in (column width 46, row 185 pt)
ROW_HEIGHT_PT = 185
DONE_FILL = PatternFill("solid", fgColor="E2F0D9")
HEADER_FILL = PatternFill("solid", fgColor="D9E1F2")
REFERENCE_LINES: tuple[str, ...] = (
    "使い方",
    "・各行には、同じ損傷を撮った 2 枚の写真があります。撮った時期は行によって違い、どちらが先かは伏せてあります。",
    "・Q1 は損傷が重く見える方、Q2・Q3 は各写真の損傷程度です。緑の列のプルダウンから選んでください（入力は選ぶだけです）。",
    "・Q4 は 2 枚が同じ場所を写しているか、Q5 はどちらが先に撮られたと思うかです。写真から受ける印象のままで構いません。",
    "・Q6・Q7 は、損傷の種類が腐食か防食機能の劣化の行だけです（ほかの行は「対象外」と入っています）。写真 1（Q6）・写真 2（Q7）に見えるものを、次の 5 つから選んでください。",
    "　① 板厚減少・著しい膨張を伴う腐食（腐食 d・e 相当）　② 板厚減少を伴わない表面的な腐食（腐食 b・c 相当）",
    "　③ 防食機能の劣化だけ（塗膜劣化・点錆・耐候性鋼材さび異常等）　④ どちらも見えない　⑤ 判断できない",
    "・写真は拡大して見られます（Excel の表示倍率を上げてください）。",
    "・写真だけでは決められないときは「判断できない」を選んでください。1 ファイル 25〜35 分を目安に、途中で保存して構いません。",
    "",
    "損傷程度の目安（国土交通省 橋梁定期点検要領）",
    "・a：損傷なし　b〜e：損傷の大きさの区分（e が最も大きい）。種類によって使う区分が違います（例：腐食は a〜e、防食機能の劣化は a・c・d・e、うきは a・e）。",
    "・腐食：b・c は錆が表面的で、板厚の減少が見えないもの（c は範囲が広い）。d・e は板厚の減少か、鋼材表面の著しい膨張が見えるもの（e は範囲が広い）。",
    "・防食機能の劣化：塗装・めっき・金属溶射などの防食皮膜の劣化（変色、うき、剥離、点錆）と、無塗装の耐候性鋼材のさびの異常（粗いさび、うろこ状や層状のさび）。区分は a・c・d・e で、b はありません。",
    "・ひびわれ：d・e は幅が大きいもの　・剥離・鉄筋露出：d・e は鉄筋が露出しているもの",
    "・漏水・遊離石灰：e は錆汁を伴うもの　・うき：e はうきがあるもの",
)


@dataclass(frozen=True)
class ChangeItem:
    """One row as the rater sees it: two photographs in the row's order, and the context."""

    item_id: str
    first: Path
    second: Path
    context: str
    boundary: bool = False  # ask Q6 and Q7 (the shown type is in BOUNDARY_TYPES)


@dataclass(frozen=True)
class ChangeAnswer:
    item_id: str
    more_severe: str | None
    grade_first: str | None
    grade_second: str | None
    comment: str | None
    complete: bool
    same_place: str | None = None
    earlier: str | None = None
    boundary_first: str | None = None  # Q6 as picked (None: empty, or 対象外)
    boundary_second: str | None = None  # Q7


def _thumbnail(path: Path) -> io.BytesIO:
    with Image.open(path) as img:
        thumb = img.convert("RGB")
        thumb.thumbnail(THUMB_SIZE)
        buffer = io.BytesIO()
        thumb.save(buffer, format="JPEG", quality=85)
    buffer.seek(0)
    return buffer


def _embedded(path: Path) -> XlImage:
    """The photograph at up to ``THUMB_SIZE``, shown scaled into ``THUMB_DISPLAY``: openpyxl writes
    the JPEG as it is and only the drawing's size changes, so zooming in shows the full pixels."""
    image = XlImage(_thumbnail(path))
    scale = min(THUMB_DISPLAY[0] / image.width, THUMB_DISPLAY[1] / image.height)
    image.width, image.height = round(image.width * scale), round(image.height * scale)
    return image


def _validation(choices: Sequence[str], *cells: str) -> DataValidation:
    rule = DataValidation(type="list", formula1='"' + ",".join(choices) + '"', allow_blank=True,
                          showErrorMessage=True, errorTitle="選択肢から選んでください",
                          error="プルダウンの中から選んでください。")  # fmt: skip
    for cell_range in cells:
        rule.add(cell_range)
    return rule


def _column(index: int) -> str:
    return "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[index - 1]


def build_change_workbook(items: Sequence[ChangeItem], path: Path, *, title: str) -> Path:
    """Write one protected, pick-only workbook and return its path."""
    wb = Workbook()
    ws = wb.active
    ws.title = "評価"
    ws.append(list(HEADERS))
    for column, width in enumerate(WIDTHS, start=1):
        ws.column_dimensions[ws.cell(row=1, column=column).column_letter].width = width
        header = ws.cell(row=1, column=column)
        header.font = Font(bold=True, size=12)
        header.fill = HEADER_FILL
        header.alignment = Alignment(wrap_text=True, vertical="center")
    ws.freeze_panes = "D2"
    last = len(items) + 1
    for row, item in enumerate(items, start=2):
        for column, value in ((1, item.item_id), (4, item.context)):
            cell = ws.cell(row=row, column=column, value=value)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.font = Font(size=12)
        ws.add_image(_embedded(item.first), f"B{row}")
        ws.add_image(_embedded(item.second), f"C{row}")
        ws.row_dimensions[row].height = ROW_HEIGHT_PT
        for column in range(5, len(HEADERS) + 1):
            cell = ws.cell(row=row, column=column)
            cell.protection = Protection(locked=False)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.font = Font(size=12)
        if not item.boundary:  # Q6 and Q7 are not asked: filled in and locked
            for column in ANSWER_COLUMNS[-2:]:
                cell = ws[f"{column}{row}"]
                cell.value = NOT_ASKED
                cell.protection = Protection(locked=True)
                cell.fill = NOT_ASKED_FILL
    ws.add_data_validation(_validation(MORE_SEVERE, f"E2:E{last}"))
    ws.add_data_validation(_validation(GRADES, f"F2:G{last}"))
    ws.add_data_validation(_validation(SAME_PLACE, f"H2:H{last}"))
    ws.add_data_validation(_validation(EARLIER, f"I2:I{last}"))
    asked = [row for row, item in enumerate(items, start=2) if item.boundary]
    if asked:
        ws.add_data_validation(_validation(BOUNDARY, *(f"J{r}:K{r}" for r in asked)))
    last_column = _column(len(HEADERS))
    done = ",".join(f'${c}2<>""' for c in ANSWER_COLUMNS)
    ws.conditional_formatting.add(
        f"A2:{last_column}{last}", FormulaRule(formula=[f"AND({done})"], fill=DONE_FILL)
    )
    counter = _column(len(HEADERS) + 2)
    ws[f"{counter}1"] = "残りの件数"
    empty = "+".join(f'({c}2:{c}{last}="")' for c in ANSWER_COLUMNS)
    ws[f"{counter}2"] = f"=SUMPRODUCT(--({empty}>0))"
    ws[f"{counter}1"].font = Font(bold=True, size=12)
    ws.protection.sheet = True
    reference = wb.create_sheet("早見表")
    reference.column_dimensions["A"].width = 130
    reference.append([title])
    reference["A1"].font = Font(bold=True, size=14)
    for line in REFERENCE_LINES:
        reference.append([line])
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


def read_change_workbook(path: Path) -> list[ChangeAnswer]:
    """Read the answers back; anything outside the dropdown lists raises ValueError. Columns are
    found by their headers: a workbook made before Q6 and Q7 (comment in the tenth column) reads
    with both empty and its rows complete on Q1-Q5. 対象外 (Q6, Q7 not asked) reads as None; the
    two answers of 2026-12-07 (``LEGACY_BOUNDARY``) read as they are."""
    ws = load_workbook(path)["評価"]
    header = [c.value for c in ws[1]]
    position = {name: i for i, name in enumerate(header) if name is not None}
    has_boundary = HEADERS[9] in position and HEADERS[10] in position

    def at(values: Sequence[Any], name: str) -> Any:
        i = position.get(name)
        return values[i] if i is not None and i < len(values) else None

    answers = []
    for values in ws.iter_rows(min_row=2, max_col=len(header), values_only=True):
        if values[0] is None:
            continue
        more, grade1, grade2, same_place, earlier, q6, q7 = (at(values, h) for h in HEADERS[4:11])
        comment = at(values, COMMENT)
        checked = [(more, MORE_SEVERE), (grade1, GRADES), (grade2, GRADES),
                   (same_place, SAME_PLACE), (earlier, EARLIER),
                   (q6, BOUNDARY_READ), (q7, BOUNDARY_READ)]  # fmt: skip
        for value, allowed in checked:
            if value is not None and value not in allowed:
                msg = f"{path.name} item {values[0]}: unexpected answer {value!r}"
                raise ValueError(msg)
        required = [more, grade1, grade2, same_place, earlier]
        if has_boundary:
            required += [q6, q7]
        answers.append(ChangeAnswer(str(values[0]), more, grade1, grade2, comment,
                                    None not in required, same_place=same_place, earlier=earlier,
                                    boundary_first=None if q6 == NOT_ASKED else q6,
                                    boundary_second=None if q7 == NOT_ASKED else q7))  # fmt: skip
    return answers
