r"""The element panel: the evaluation tables of two inspections, joined per element and damage type.

    cd ml && PYTHONPATH=src:../alg uv run --group dev \\
        python -m cgm_ml.datasets.element_panel build

The bureau database's evaluation tables grade every element of a bridge for every damage type that applies:
``tbl_eval`` for the FY2024 cycle and ``tbl_prev_eval`` for the cycle before it (mostly FY2019). A row holds
the grade (a-e; NA when the type does not apply; x when the element could not be inspected), the
manual's two grading factors (損傷規模a/b; corrosion: depth x area, cracks: width x spacing) and a
measured value where one was taken (定量的取得値 and its unit). Plan: docs/paper/national_plan.md,
section 4 (0-1); the panel feeds S7 (forecasting the next inspection) and S8 (inherited records).

- **Key**: (bridge, span, span division, member code, element number, damage code), built as the
  pair dataset builds it, so a row's ``damage`` id is the same salted id as in
  ``pairs/cross.jsonl.gz``. Damage codes are two digits ("5" -> "05").
- **Folding**: the 2024 manual splits some elements by position (要素番号位置 L/R/T/B and
  隔壁間分割番号), which the earlier tables never use, and a few keys repeat. All rows of one key
  fold into one: the most severe graded row (a < b < ... < e) wins and supplies the factors and
  the measured value; with no graded row, NA beats x. ``rows`` keeps how many were folded.
- **No-damage rows**: an element without any damage is often listed once, under code 98 (NON,
  grade a), instead of once per type. When one cycle lists a type for an element and the other
  lists only that element's code-98 row, the latter's grade for the type is a, marked
  ``source: no_damage_row``.
- Rows without a damage code (an element not inspected) are left out.
- **Rows** are the keys found in either cycle on bridges graded in both; ``previous`` or
  ``current`` is null where the key is absent from that cycle. A key absent from the earlier cycle
  is new to the 2024 tables (new member types such as 落橋防止構造, or renumbered elements).
- **Role** is the bridge's: ``fit`` when its photographs are in the main training split, else
  ``confirm`` (as for the pairs); ``unit`` is its site unit. Bridges without photographs in the
  main dataset get neither and are counted, then left out.
- **Covariates** come from the karte and the inspection dates (``inspection_pairs.bridges``).
  ``key_coverage`` is the share of the bridge's earlier typed keys found again in 2024: a low share
  means its elements were renumbered, which no analysis should read as damage appearing.

**Elements without damage** (step ``no-damage``, 2026-11-23): the rows above are typed keys only,
so an element listed under code 98 in both cycles is in no row, and one listed under code 98 in
the earlier cycle appears only when the later cycle types it. Forecasting new damage per element
needs those elements, so this step writes, without touching the rows above,
``panel/no_damage_elements.jsonl.gz`` (each element listed under code 98 in either cycle, on the
panel's bridges, with the cycles that list it so) and ``panel/element_bridges.jsonl.gz`` (per
bridge: role, unit, office, the elements of each cycle, typed or code 98, and
``element_coverage``, the share of the earlier cycle's elements found again in the later one).

``panel/elements.jsonl.gz`` and ``panel/stats.json`` stay under data/derived (gitignored). The
stats hold linkage counts only, never transitions between grades: those are the outcomes of S7
and S8, explored on fit bridges and confirmed once after a pre-registration.
"""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from alg.core.inspection_record.schema import DEGREES
from alg.core.inspection_record.splits import salted_digest
from alg.core.inspection_record.taxonomy import NO_DAMAGE_CODE
from cgm_ml.datasets.inspection_pairs import (
    CONFIRM,
    FIT,
    ID_LENGTH,
    ROOT,
    Bridge,
    bridges,
    read_jsonl_gz,
    write_jsonl_gz,
)

CURRENT_TABLE, PREVIOUS_TABLE = "tbl_eval", "tbl_prev_eval"
NOT_APPLICABLE, NOT_INSPECTED = "NA", "x"
NO_DAMAGE_ROW = "no_damage_row"

Key = tuple[str, int, int, str, str, str]
ElementKey = tuple[str, int, int, str, str]


def _text(value: object) -> str:
    return "" if value is None else str(value).strip()


def damage_code(value: object) -> str:
    """The two-digit damage code ("5" -> "05"); "" for none."""
    text = _text(value)
    return text.zfill(2) if text.isdigit() else text


def key_of(row: Mapping[str, Any]) -> Key | None:
    """The row's key, or None for a row that cannot be keyed (no damage code, bad span)."""
    code = damage_code(row.get("損傷の種類Ｃ"))
    try:
        span, division = int(_text(row.get("径間番号"))), int(_text(row.get("径間分割番号")))
    except ValueError:
        return None
    if not code:
        return None
    return (_text(row.get("橋梁管理番号")), span, division, _text(row.get("部材種別Ｃ")),
            _text(row.get("要素番号")), code)  # fmt: skip


def _rank(grade: str) -> int:
    """Folding order: x < NA < a < b < c < d < e (unknown values lowest)."""
    if grade in DEGREES:
        return 2 + DEGREES.index(grade)
    return {NOT_APPLICABLE: 1, NOT_INSPECTED: 0}.get(grade, -1)


def fold(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """One cycle's state of one key from all its rows: the most severe row wins."""
    items = list(rows)
    best = max(items, key=lambda r: _rank(_text(r.get("損傷程度"))))
    return {
        "grade": _text(best.get("損傷程度")) or None,
        "factor_a": _text(best.get("損傷規模a")) or None,
        "factor_b": _text(best.get("損傷規模b")) or None,
        "measured": _text(best.get("定量的取得値")) or None,
        "unit": _text(best.get("定量的取得値単位")) or None,
        "class": _text(best.get("分類")) or None,
        "rows": len(items),
        "source": "row",
    }


def _no_damage_state() -> dict[str, Any]:
    return {"grade": DEGREES[0], "factor_a": None, "factor_b": None, "measured": None,
            "unit": None, "class": None, "rows": 0, "source": NO_DAMAGE_ROW}  # fmt: skip


def read_table(path: Path) -> tuple[dict[Key, list[dict[str, Any]]], set[ElementKey], int]:
    """(typed rows by key, elements listed under code 98, rows left out for having no key)."""
    typed: dict[Key, list[dict[str, Any]]] = defaultdict(list)
    no_damage: set[ElementKey] = set()
    unkeyed = 0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            key = key_of(row)
            if key is None:
                unkeyed += 1
            elif key[5] == NO_DAMAGE_CODE:
                no_damage.add(key[:5])
            else:
                typed[key].append(row)
    return typed, no_damage, unkeyed


def bridge_roles(
    golds: Iterable[Mapping[str, Any]], assignment: Mapping[str, Mapping[str, Any]]
) -> dict[str, tuple[str, str]]:
    """Bridge -> (role, unit) from its photographs' splits, as the pairs assign roles."""
    splits: dict[str, set[str]] = defaultdict(set)
    units: dict[str, Counter[str]] = defaultdict(Counter)
    for g in golds:
        a = assignment.get(g["record_id"])
        if a is None:
            continue
        splits[str(g["bridge_id"])].add(a["split"])
        units[str(g["bridge_id"])][a["unit"]] += 1
    return {bid: (FIT if "train" in s else CONFIRM, units[bid].most_common(1)[0][0])
            for bid, s in splits.items()}  # fmt: skip


def _state(
    key: Key, typed: Mapping[Key, list[dict[str, Any]]], no_damage: set[ElementKey]
) -> dict[str, Any] | None:
    if key in typed:
        return fold(typed[key])
    if key[:5] in no_damage:
        return _no_damage_state()
    return None


def join_office(  # noqa: PLR0913 - one office's tables and the bridge facts
    previous: tuple[dict[Key, list[dict[str, Any]]], set[ElementKey]],
    current: tuple[dict[Key, list[dict[str, Any]]], set[ElementKey]],
    office: str,
    roles: Mapping[str, tuple[str, str]],
    karte: Mapping[str, Bridge],
    salt: str,
    stats: Counter[str],
) -> list[dict[str, Any]]:
    """The panel rows of one office: every key of a bridge graded in both cycles."""
    (p_typed, p_none), (c_typed, c_none) = previous, current
    p_bridges = {k[0] for k in p_typed} | {e[0] for e in p_none}
    c_bridges = {k[0] for k in c_typed} | {e[0] for e in c_none}
    both = p_bridges & c_bridges
    stats["bridges_previous_only"] += len(p_bridges - c_bridges)
    stats["bridges_current_only"] += len(c_bridges - p_bridges)
    names = {k: _text(rows[0].get("損傷の種類")) for k, rows in c_typed.items()}
    names.update(
        {k: _text(rows[0].get("損傷の種類")) for k, rows in p_typed.items() if k not in names}
    )
    by_bridge: dict[str, set[Key]] = defaultdict(set)
    for k in set(p_typed) | set(c_typed):
        if k[0] in both:
            by_bridge[k[0]].add(k)
    out = []
    for bid in sorted(by_bridge):
        if bid not in roles:
            stats["bridges_without_role"] += 1
            continue
        role, unit = roles[bid]
        earlier = [k for k in by_bridge[bid] if k in p_typed]
        coverage = sum(k in c_typed for k in earlier) / len(earlier) if earlier else None
        bridge = karte.get(bid)
        years = None
        if bridge and bridge.inspection and bridge.previous_inspection:
            years = round((bridge.inspection - bridge.previous_inspection).days / 365.25, 2)
        age = None
        if bridge and bridge.completed and bridge.inspection:
            age = bridge.inspection.year - bridge.completed
        stats[f"bridges_{role}"] += 1
        for key in sorted(by_bridge[bid]):
            p, c = _state(key, p_typed, p_none), _state(key, c_typed, c_none)
            stats["rows"] += 1
            stats[f"rows_{role}"] += 1
            stats[
                "keys_both" if p and c else ("keys_previous_only" if p else "keys_current_only")
            ] += 1
            for side, state in (("previous", p), ("current", c)):
                if state and state["source"] == NO_DAMAGE_ROW:
                    stats[f"{side}_from_no_damage_row"] += 1
                if state and state["rows"] > 1:
                    stats[f"{side}_folded_keys"] += 1
            src = c_typed.get(key) or p_typed[key]
            out.append({
                "damage": salted_digest(salt, "damage", *map(str, key))[:ID_LENGTH],
                "bridge": salted_digest(salt, "bridge", bid)[:ID_LENGTH],
                "office": office, "role": role, "unit": unit,
                "span": key[1], "span_division": key[2], "member_code": key[3],
                "element": key[4], "damage_code": key[5], "damage_type": names.get(key),
                "work_type": _text(src[0].get("工種Ｃ")) or None,
                "material": _text(src[0].get("材料Ｃ")) or None,
                "previous": p, "current": c,
                "key_coverage": round(coverage, 4) if coverage is not None else None,
                "years_between": years, "bridge_age": age,
                "salt_zone": bridge.salt_zone if bridge else None,
                "bridge_kind": bridge.kind if bridge else None,
                "emergency_route": bridge.emergency_route if bridge else None,
            })  # fmt: skip
    return out


def build(
    root: Path, salt: str, sink: Callable[[list[dict[str, Any]]], None] | None = None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The panel and its linkage counts, office by office. With ``sink``, each office's rows go to
    it and none are kept (the full panel has about 1.7 million rows)."""
    golds = read_jsonl_gz(root / "golds.jsonl.gz")
    assignment = {s["record_id"]: s for s in read_jsonl_gz(root / "splits.jsonl.gz")}
    roles = bridge_roles(golds, assignment)
    del golds, assignment
    karte = bridges(root)
    stats: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    coverages: list[float] = []
    for office in sorted(p.name for p in (root / "raw").iterdir() if p.name.isdigit()):
        raw = root / "raw" / office
        if not (raw / f"{CURRENT_TABLE}.jsonl.gz").exists():
            continue
        p_typed, p_none, p_unkeyed = read_table(raw / f"{PREVIOUS_TABLE}.jsonl.gz")
        c_typed, c_none, c_unkeyed = read_table(raw / f"{CURRENT_TABLE}.jsonl.gz")
        stats["previous_rows_without_key"] += p_unkeyed
        stats["current_rows_without_key"] += c_unkeyed
        part = join_office((p_typed, p_none), (c_typed, c_none), office, roles, karte, salt, stats)
        coverages += sorted({r["bridge"]: r["key_coverage"] for r in part
                             if r["key_coverage"] is not None}.values())  # fmt: skip
        if sink is None:
            rows.extend(part)
        else:
            sink(part)
    coverages.sort()
    summary: dict[str, Any] = dict(sorted(stats.items()))
    if coverages:
        summary["key_coverage_quantiles"] = {
            str(q): coverages[round(q * (len(coverages) - 1))]
            for q in (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1)
        }
        summary["bridges_key_coverage_below_0.8"] = sum(c < 0.8 for c in coverages)  # noqa: PLR2004
    return rows, summary


def no_damage_elements(
    root: Path, salt: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """(code-98 elements of the panel's bridges, one row per bridge with its element coverage,
    counts). A bridge takes part as in ``join_office``: graded in both cycles, with a role."""
    golds = read_jsonl_gz(root / "golds.jsonl.gz")
    assignment = {s["record_id"]: s for s in read_jsonl_gz(root / "splits.jsonl.gz")}
    roles = bridge_roles(golds, assignment)
    del golds, assignment
    elements: list[dict[str, Any]] = []
    bridges_out: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    for office in sorted(p.name for p in (root / "raw").iterdir() if p.name.isdigit()):
        raw = root / "raw" / office
        if not (raw / f"{CURRENT_TABLE}.jsonl.gz").exists():
            continue
        p_typed, p_none, _ = read_table(raw / f"{PREVIOUS_TABLE}.jsonl.gz")
        c_typed, c_none, _ = read_table(raw / f"{CURRENT_TABLE}.jsonl.gz")
        p_elements = {k[:5] for k in p_typed} | p_none
        c_elements = {k[:5] for k in c_typed} | c_none
        by_bridge: dict[str, set[ElementKey]] = defaultdict(set)
        for e in p_elements | c_elements:
            by_bridge[e[0]].add(e)
        both = {e[0] for e in p_elements} & {e[0] for e in c_elements}
        for bid in sorted(both):
            if bid not in roles:
                stats["bridges_without_role"] += 1
                continue
            role, unit = roles[bid]
            sid = salted_digest(salt, "bridge", bid)[:ID_LENGTH]
            earlier = [e for e in by_bridge[bid] if e in p_elements]
            later = [e for e in by_bridge[bid] if e in c_elements]
            found = sum(e in c_elements for e in earlier)
            bridges_out.append({"bridge": sid, "office": office, "role": role, "unit": unit,
                                "elements_previous": len(earlier), "elements_current": len(later),
                                "element_coverage": round(found / len(earlier), 4) if earlier else None})  # fmt: skip
            stats["bridges"] += 1
            for e in sorted(by_bridge[bid]):
                if e in p_none or e in c_none:
                    elements.append({"bridge": sid, "span": e[1], "span_division": e[2],
                                     "member_code": e[3], "element": e[4],
                                     "previous": e in p_none, "current": e in c_none})  # fmt: skip
                    stats["previous_no_damage" if e in p_none else "current_only_no_damage"] += 1
                    stats["no_damage_both"] += e in p_none and e in c_none
    return elements, bridges_out, dict(sorted(stats.items()))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["build", "no-damage"])
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    salt = (args.root / "SALT").read_text(encoding="utf-8").strip()
    out = args.root / "panel"
    out.mkdir(parents=True, exist_ok=True)
    if args.step == "no-damage":
        elements, per_bridge, counts = no_damage_elements(args.root, salt)
        write_jsonl_gz(out / "no_damage_elements.jsonl.gz", elements)
        write_jsonl_gz(out / "element_bridges.jsonl.gz", per_bridge)
        print(json.dumps(counts, ensure_ascii=False, indent=1))
        return
    n = 0
    with gzip.open(out / "elements.jsonl.gz", "wt", encoding="utf-8") as f:

        def sink(part: list[dict[str, Any]]) -> None:
            nonlocal n
            for row in part:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += len(part)

        _, stats = build(args.root, salt, sink)
    (out / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1) + "\n", "utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    print(f"wrote {out / 'elements.jsonl.gz'} ({n:,} rows) and stats.json")


if __name__ == "__main__":
    main()
