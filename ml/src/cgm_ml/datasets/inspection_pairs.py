r"""Photographs of the same damage taken twice: across two inspections and within one (plan P1).

    cd ml && PYTHONPATH=src:../alg uv run --group dev \\
        python -m cgm_ml.datasets.inspection_pairs build
    cd ml && PYTHONPATH=src:../alg uv run --group dev \\
        python -m cgm_ml.datasets.inspection_pairs cache --workers 12

A damage is one element's damage of one type: (bridge, span, span division, member, element, damage
code). The bureau archive attaches to the current inspection's record of a damage, besides its own photographs
(写真区分 0, the main task's), the photographs of the previous inspection (写真区分 1, mostly 2019).

- **cross** (``pairs/cross.jsonl.gz``): damages with a previous photograph and a current one in the
  main task. A damage counts only when its current photographs agree on the recorded grade and the
  previous grade (``g1``, ``g0``): when they differ, the element holds several instances of the type
  and the previous photograph cannot be matched to one of them (counted, then left out).
- **within** (``pairs/within.jsonl.gz``): damages with two or more current photographs of one
  inspection, all with the same recorded grade: the same state seen in different photographs.

Each damage carries its site unit and the ``role`` of that unit: ``fit`` for training units of the
main split (the main models have seen their current photographs), ``confirm`` for every other unit.
Covariates come from the bridge's karte (completion year, salt-damage zone, bridge kind, emergency
route), its diagnosis (I-III) and the inspection dates. Bridges and damages are salted hashes (the
salt is the main dataset's); photographs are paths under the archive directory, to be read on the Mac,
Miyabi or the on-prem nodes only. ``cache`` writes the previous photographs (<= 1280 px, EXIF
dropped) to ``pairs/images/`` as the main export does for the current ones.
"""

import argparse
import gzip
import io
import json
import os
import tarfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

from alg.core.inspection_record.schema import DEGREES
from alg.core.inspection_record.splits import salted_digest, salted_fraction
from alg.core.inspection_record.taxonomy import (
    NO_DAMAGE,
    is_severe,
    is_valid_degree,
    normalized_severity,
    spec_for,
)
from alg.core.inspection_record.schema import Setting
from cgm_ml.datasets.image_cache import SUMS_FILE, cache_image, file_sha256, write_shards
from cgm_ml.datasets.inspection_export import build_row
from cgm_ml.datasets.inspection_vlm import _meta, dataset_record

ROOT = Path(__file__).resolve().parents[4] / "data/derived/inspection_vlm/v1"
ARCHIVE_DIR = Path(__file__).resolve().parents[4] / "data/kanto_archive"
ID_LENGTH = 16
CURRENT, PREVIOUS = "0", "1"
FIT, CONFIRM = "fit", "confirm"

DamageKey = tuple[str, int, int, str, str, str]


def damage_key(record: Mapping[str, Any]) -> DamageKey:
    return (str(record["bridge_id"]), int(record["span"]), int(record["span_division"]),
            str(record["member_code"]), str(record["element_number"]), str(record["damage_code"]))  # fmt: skip


def read_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl_gz(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def _year(value: object) -> int | None:
    text = str(value or "").strip()
    return int(text[:4]) if len(text) >= 4 and text[:4].isdigit() else None


def _date(value: object) -> date | None:
    text = "".join(ch for ch in str(value or "") if ch.isdigit())
    if len(text) < 8:
        return None
    try:
        return date(int(text[:4]), int(text[4:6]), int(text[6:8]))
    except ValueError:
        return None


@dataclass(frozen=True)
class Bridge:
    """What the karte and the inspection dates say about one bridge."""

    completed: int | None
    salt_zone: str | None
    kind: str | None
    emergency_route: str | None
    previous_inspection: date | None
    inspection: date | None


def bridges(root: Path) -> dict[str, Bridge]:
    out: dict[str, Bridge] = {}
    for office in sorted(p.name for p in (root / "raw").iterdir() if p.name.isdigit()):
        raw = root / "raw" / office
        spec = {r["橋梁管理番号"]: r for r in read_jsonl_gz(raw / "bridge_spec.jsonl.gz")}
        dates = {r["橋梁管理番号"]: r for r in read_jsonl_gz(raw / "insp_dates.jsonl.gz")}
        for row in read_jsonl_gz(raw / "bridge_card.jsonl.gz"):
            bid = row["橋梁管理番号"]
            d = dates.get(bid, {})
            out[bid] = Bridge(
                completed=_year(row.get("架設竣工年")) or _year(row.get("施設完成年度")),
                salt_zone=row.get("塩害地域区分") or None,
                kind=row.get("橋梁種別") or None,
                emergency_route=(spec.get(bid) or {}).get("緊急輸送道路") or None,
                previous_inspection=_date(d.get("前回定期点検年月日")),
                inspection=_date(d.get("定期点検年月日_開始")) or _date(d.get("点検年月日")),
            )
    return out


def recorded_type(record: Mapping[str, Any]) -> str | None:
    """The damage's type as recorded. A typed row of grade a is "no damage" in the extracted record
    (and in the main task's gold) with the type kept in ``damage_name``; here it keeps its type, so
    that a damage found at grade a this time (repaired, or no longer seen) stays the same damage."""
    if record["damage_type"] != NO_DAMAGE:
        return record["damage_type"]
    name = record.get("damage_name")
    return name if name and spec_for(name) is not None else None


def on_scale(damage_type: str, degree: str) -> bool:
    return damage_type != NO_DAMAGE and is_valid_degree(damage_type, degree)


def severity(damage_type: str, degree: str) -> float:
    """Normalized severity on the type's own scale (no damage and grade a are 0); a grade off the
    type's current scale (the manual's scales changed between inspections) falls back to its letter
    position, as in ``scoring._severity``."""
    if damage_type == NO_DAMAGE or degree == "a":
        return 0.0
    if not is_valid_degree(damage_type, degree):
        return DEGREES.index(degree) / (len(DEGREES) - 1)
    return normalized_severity(damage_type, degree)


def change(damage_type: str, g0: str, g1: str) -> str:
    """``worse`` / ``same`` / ``better`` from the previous to the current recorded grade."""
    d = severity(damage_type, g1) - severity(damage_type, g0)
    return "worse" if d > 0 else ("better" if d < 0 else "same")


def _common(values: Iterable[Any]) -> Any:  # noqa: ANN401
    counts = Counter(values)
    return counts.most_common(1)[0][0] if counts else None


def build(
    records: Sequence[Mapping[str, Any]],
    golds: Mapping[str, Mapping[str, Any]],
    assignment: Mapping[str, Mapping[str, Any]],
    karte: Mapping[str, Bridge],
    salt: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """(cross, within, stats) from the extracted records, the golds (by photo) and the splits."""
    current: dict[DamageKey, list[tuple[Mapping[str, Any], Mapping[str, Any]]]] = defaultdict(list)
    previous: dict[DamageKey, list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        if r["kubun"] == CURRENT and r["photo"] in golds:
            current[damage_key(r)].append((r, golds[r["photo"]]))
        elif r["kubun"] == PREVIOUS and r.get("photo_status") == "resolved":
            previous[damage_key(r)].append(r)
    stats: Counter[str] = Counter()
    cross, within = [], []
    for key in sorted(current):
        photos = sorted(current[key], key=lambda x: (x[0]["photo_number"], x[0]["photo"]))
        gold0 = photos[0][1]
        damage_type = recorded_type(photos[0][0])
        splits = sorted({assignment[g["record_id"]]["split"] for _, g in photos})
        units = {assignment[g["record_id"]]["unit"] for _, g in photos}
        if len(units) != 1:
            stats["damages_across_units"] += 1
            continue
        bid = str(key[0])
        bridge = karte.get(bid)
        common = {
            "damage": salted_digest(salt, "damage", *map(str, key))[:ID_LENGTH],
            "bridge": salted_digest(salt, "bridge", bid)[:ID_LENGTH],
            "unit": next(iter(units)),
            "role": FIT if "train" in splits else CONFIRM,
            "splits": splits,
            "office": gold0["office"],
            "inspection_year": gold0["inspection_year"],
            "damage_type": damage_type,
            "member_class": gold0["member_class"],
            "material": gold0["material"],
            "diagnosis": gold0.get("diagnosis"),
            "bridge_age": (gold0["inspection_year"] - bridge.completed)
            if bridge and bridge.completed else None,
            "salt_zone": bridge.salt_zone if bridge else None,
            "bridge_kind": bridge.kind if bridge else None,
            "emergency_route": bridge.emergency_route if bridge else None,
            "current": [{"photo": g["photo"], "record_id": g["record_id"],
                         "shot": r.get("shot_date") or None} for r, g in photos],
        }  # fmt: skip
        degrees = {g["degree"] for _, g in photos}
        if len(photos) >= 2 and len(degrees) == 1:
            within.append({**common, "degree": gold0["degree"],
                           "severe": bool(damage_type) and is_severe(damage_type, gold0["degree"])})  # fmt: skip
            stats["within"] += 1
        if key not in previous:
            continue
        stats["damages_with_previous_photo"] += 1
        g0s = {g.get("previous_degree") for _, g in photos}
        if len(degrees) != 1 or len(g0s) != 1:
            stats["cross_ambiguous_instances"] += 1
            continue
        g0, g1 = next(iter(g0s)), gold0["degree"]
        if g0 not in DEGREES or not damage_type or damage_type == NO_DAMAGE:
            stats["cross_no_previous_grade_or_type"] += 1
            continue
        if not on_scale(damage_type, g0):
            stats["cross_g0_off_current_scale"] += 1
        prev = sorted(previous[key], key=lambda r: (r["photo_number"], r["photo"]))
        shots = [_date(r.get("shot_date")) for r in prev]
        now = _date(photos[0][0].get("shot_date"))
        gap = [(now - s).days / 365.25 for s in shots if s and now]
        cross.append({
            **common,
            "g0": g0, "g1": g1,
            "change": change(damage_type, g0, g1),
            "g0_on_scale": on_scale(damage_type, g0),
            "severe0": is_severe(damage_type, g0),
            "severe1": is_severe(damage_type, g1),
            "progression": gold0.get("progression"),
            "years_between_photos": round(sum(gap) / len(gap), 2) if gap else None,
            "previous": [{"photo": r["photo"], "shot": r.get("shot_date") or None,
                          "image_hash": salted_digest(salt, "previous_image", bid,
                                                      r["filename"])[:20]} for r in prev],
        })  # fmt: skip
        stats["cross"] += 1
    for row in cross:
        stats[f"cross_{row['role']}"] += 1
        stats[f"cross_{row['role']}_{row['change']}"] += 1
    for row in within:
        stats[f"within_{row['role']}"] += 1
    return cross, within, dict(sorted(stats.items()))


def _cache(job: tuple[str, str]) -> None:
    source, target = Path(job[0]), Path(job[1])
    if not target.exists():
        cache_image(source, target)


def export_previous(root: Path) -> None:
    """``export/pairs_previous/``: ``rows.jsonl`` (the previous photographs), ``rows_check.jsonl``
    and ``shards/`` with the cached previous photographs (members ``images/<hh>/<hash>.jpg``), to be
    staged on Miyabi as a split of its own (``infra/miyabi/stage_data.sh --manifest``)."""
    salt = (root / "SALT").read_text(encoding="utf-8").strip()
    cross = read_jsonl_gz(root / "pairs" / "cross.jsonl.gz")
    golds = {g["photo"]: g for g in read_jsonl_gz(root / "golds.jsonl.gz")}
    assignment = {s["record_id"]: s for s in read_jsonl_gz(root / "splits.jsonl.gz")}
    export_rows: dict[str, dict[str, Any]] = {}
    for split in sorted({a["split"] for a in assignment.values()}):
        with (root / "export" / split / "rows.jsonl").open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                export_rows[str(row["id"])] = row
    out = root / "export" / "pairs_previous"
    out.mkdir(parents=True, exist_ok=True)
    rows = previous_rows(cross, golds, export_rows)
    check = check_rows(cross, golds, export_rows, assignment, salt)
    for name, items in (("rows.jsonl", rows), ("rows_check.jsonl", check)):
        (out / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items),
                                encoding="utf-8")  # fmt: skip
    files = [(previous_image(root, r["id"].split(":", 1)[1]), r["images"][0]) for r in rows]
    shards = write_shards(files, out / "shards")
    print(f"wrote {out}: {len(rows)} previous rows, {len(check)} check rows, {len(shards)} shards")


def previous_image(root: Path, image_hash: str) -> Path:
    return root / "pairs" / "images" / image_hash[:2] / f"{image_hash}.jpg"


def photo_rows(
    cross: Sequence[Mapping[str, Any]],
    within: Sequence[Mapping[str, Any]],
    golds: Mapping[str, Mapping[str, Any]],
    assignment: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """One row per photograph of the pairs, for ``cgm_ml.infer.embed`` and batch inference: ids
    ``prev:<image hash>`` and ``cur:<record id>``, images relative to ``pairs/`` (the current ones
    are the main export's cached copies)."""
    rows: dict[str, dict[str, Any]] = {}
    for row in cross:
        for p in row["previous"]:
            h = p["image_hash"]
            rows[f"prev:{h}"] = {"id": f"prev:{h}", "images": [f"images/{h[:2]}/{h}.jpg"]}
    for row in [*cross, *within]:
        for c in row["current"]:
            g = golds[c["photo"]]
            split = assignment[g["record_id"]]["split"]
            h = g["image_hash"]
            rows[f"cur:{g['record_id']}"] = {
                "id": f"cur:{g['record_id']}",
                "images": [f"../export/{split}/images/{h[:2]}/{h}.jpg"],
            }
    return [rows[k] for k in sorted(rows)]


CHECK_ROWS = 500  # current photographs inferred again with the previous ones (reproducibility)


def previous_rows(
    cross: Sequence[Mapping[str, Any]],
    golds: Mapping[str, Mapping[str, Any]],
    export_rows: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Batch-inference rows for the previous photographs: each asks exactly what its damage's first
    current photograph asks (the same member line), with the previous photograph as the image and
    the previous record as the gold (grade a is no damage, as in the main task)."""
    out: dict[str, dict[str, Any]] = {}
    for row in cross:
        current = export_rows[golds[row["current"][0]["photo"]]["record_id"]]
        gold = json.loads(current["gold"])
        no_damage = row["g0"] == "a"
        gold.update({"damage_type": NO_DAMAGE if no_damage else row["damage_type"],
                     "degree": row["g0"], "secondary": [], "progression": None})  # fmt: skip
        for p in row["previous"]:
            h = p["image_hash"]
            out[f"prev:{h}"] = {
                "id": f"prev:{h}",
                "images": [f"images/{h[:2]}/{h}.jpg"],
                "messages": current["messages"],
                "setting": current["setting"],
                "gold": json.dumps(gold, ensure_ascii=False),
                "target": None,
                "meta": {
                    "cluster": row["unit"],
                    "damage": row["damage"],
                    "role": row["role"],
                    "office": row["office"],
                    "kind": "previous",
                },  # fmt: skip
            }
    return [out[k] for k in sorted(out)]


def check_rows(
    cross: Sequence[Mapping[str, Any]],
    golds: Mapping[str, Mapping[str, Any]],
    export_rows: Mapping[str, Mapping[str, Any]],
    assignment: Mapping[str, Mapping[str, Any]],
    salt: str,
    n: int = CHECK_ROWS,
) -> list[dict[str, Any]]:
    """``n`` current photographs of confirm damages (salted order), as the main export asks them,
    with images relative to the pairs split on Miyabi (``../<split>/images/...``)."""
    ids = sorted({golds[c["photo"]]["record_id"] for row in cross if row["role"] == CONFIRM
                  for c in row["current"]}, key=lambda i: salted_digest(salt, "check", i))  # fmt: skip
    out = []
    for record_id in ids[:n]:
        row = dict(export_rows[record_id])
        split = assignment[record_id]["split"]
        row["images"] = [f"../{split}/{image}" for image in row["images"]]
        row["id"] = f"cur:{record_id}"
        out.append(row)
    return out


NO_RECORD_SHARE = 0.5  # history SFT damages shown without the previous record (salted per damage)


def history_rows(
    cross: Sequence[Mapping[str, Any]],
    golds: Mapping[str, Mapping[str, Any]],
    assignment: Mapping[str, Mapping[str, Any]],
    salt: str,
    baselines: dict[str, list[dict[str, Any]]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """(sft, eval, eval without the record) rows of the history setting (PMRP; plan P1, S3): the
    damage's first previous photograph, then the current one, with the member and, unless left out,
    the previous record, answered with the current record and its progression. One row per current
    photograph. SFT rows (with the target) come from fit damages that have a finding; for a salted
    half of those damages the previous record is left out, so that the model learns to read the
    change off the two photographs and not only to copy the record. Evaluation rows come from
    confirm damages, once with the record and once without; ``baselines`` (if given) receives the
    same confirm photographs asked without the previous photograph, as PM and PMR rows (keys "PM",
    "PMR"). Images are relative to ``export/pairs_history/`` (the previous ones from
    ``pairs_previous``)."""
    sft, evaluation, without = [], [], []
    baselines = {} if baselines is None else baselines
    for row in cross:
        h = row["previous"][0]["image_hash"]
        previous = f"../pairs_previous/images/{h[:2]}/{h}.jpg"
        fit = row["role"] == FIT
        no_record = salted_fraction(salt, "history-no-record", row["damage"]) < NO_RECORD_SHARE
        for c in row["current"]:
            g = golds[c["photo"]]
            a = assignment[g["record_id"]]
            record = dataset_record(g, _meta(g, a, salt))
            if fit and record.finding is None:
                continue
            images = [previous, f"../{a['split']}/{record.image}"]
            meta = {"damage": row["damage"], "role": row["role"], "change": row["change"]}
            variants = (
                [(fit and no_record, sft)] if fit else [(False, evaluation), (True, without)]
            )
            if not fit:  # the same photographs without the previous photograph: PM and PMR
                for setting in (Setting.PM, Setting.PMR):
                    base = build_row(record, setting, with_target=False)
                    base["images"] = [images[1]]
                    base["meta"] = {**base["meta"], **meta}
                    baselines.setdefault(setting.value, []).append(base)
            for drop, out in variants:
                shown = (
                    replace(record, previous_degree=None, previous_note=None) if drop else record
                )
                built = build_row(shown, Setting.PMRP, with_target=fit)
                built["images"] = images
                built["meta"] = {**built["meta"], **meta, "previous_record": not drop}
                out.append(built)
    return sft, evaluation, without


MULTIVIEW_NON_SHARE = 0.25  # as the main SFT data: damage-free rows kept for a salted quarter


def multiview_rows(
    within: Sequence[Mapping[str, Any]],
    golds: Mapping[str, Mapping[str, Any]],
    assignment: Mapping[str, Mapping[str, Any]],
    salt: str,
    singles: dict[str, list[dict[str, Any]]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(sft, eval) rows of the multi-view setting (PMV; plan P1, S4): two photographs of one damage
    taken at one inspection with one recorded grade, chosen and ordered in salted order, with the
    member, answered with the damage's record (the first photograph's record: its finding; type and
    grade are the damage's). One row per damage, id ``mv:<damage>``. SFT rows come from fit damages
    with a finding, the damage-free ones kept for a salted quarter (as the main SFT data);
    evaluation rows from every confirm damage, and ``singles`` (if given) receives the same two
    photographs asked one at a time (PM rows under key "PM", ids their record ids). Images are
    relative to ``export/pairs_multiview/``."""
    sft, evaluation = [], []
    singles = {} if singles is None else singles
    for row in within:
        if len(row["current"]) < 2:  # noqa: PLR2004 - a pair of photographs
            continue
        chosen = sorted(row["current"], key=lambda c: salted_digest(
            salt, "multiview-order", row["damage"], c["record_id"]))[:2]  # fmt: skip
        records = []
        for c in chosen:
            g = golds[c["photo"]]
            a = assignment[g["record_id"]]
            records.append((a, dataset_record(g, _meta(g, a, salt))))
        fit = row["role"] == FIT
        first = records[0][1]
        if fit and first.finding is None:
            continue
        if (fit and first.damage_type == NO_DAMAGE
                and salted_fraction(salt, "multiview-non", row["damage"]) >= MULTIVIEW_NON_SHARE):  # fmt: skip
            continue
        built = build_row(first, Setting.PMV, with_target=fit)
        built["id"] = f"mv:{row['damage']}"
        built["images"] = [f"../{a['split']}/{rec.image}" for a, rec in records]
        built["meta"] = {**built["meta"], "damage": row["damage"], "role": row["role"],
                         "records": [rec.record_id for _, rec in records]}  # fmt: skip
        (sft if fit else evaluation).append(built)
        if not fit:
            for a, rec in records:
                base = build_row(rec, Setting.PM, with_target=False)
                base["images"] = [f"../{a['split']}/{rec.image}"]
                base["meta"] = {**base["meta"], "damage": row["damage"], "role": row["role"]}
                singles.setdefault(Setting.PM.value, []).append(base)
    return sft, evaluation


INPUT_IMAGE_DIRS = ("../pairs_previous/", "../train/")


def input_image(path: str) -> str:
    """A history row's image as the training input directory names it: the previous photographs'
    shards and the train split's both hold ``images/<hh>/<hash>.jpg``."""
    for prefix in INPUT_IMAGE_DIRS:
        if path.startswith(prefix + "images/"):
            return path[len(prefix) :]
    msg = f"not a previous or train image: {path}"
    raise ValueError(msg)


def training_rows(main: Sequence[str], history: Sequence[Mapping[str, Any]]) -> list[str]:
    """The history model's SFT file (plan P1, S3): E7's SFT rows as they are, then the history rows
    with their images named as in the training input and their ``meta`` cut to the main rows' keys,
    in the main rows' order. Every row then has one schema: Hugging Face datasets infers the
    ``meta`` struct from the first rows of the file and stopped at the history rows' extra keys
    (damage, role, change, previous_record) before the first step (2026-10-25)."""
    keys = list(json.loads(main[0])["meta"]) if main else []
    out = list(main)
    for row in history:
        meta = {k: row["meta"].get(k) for k in keys} if keys else row["meta"]
        images = [input_image(p) for p in row["images"]]
        out.append(json.dumps({**row, "images": images, "meta": meta}, ensure_ascii=False))
    return out


TRAINING_INPUTS = {"history": ("pairs_history", "train_history", True),
                   "multiview": ("pairs_multiview", "train_multiview", False)}  # fmt: skip


def export_training(root: Path, kind: str = "history") -> Path:
    """``export/train_<kind>/``, a pairs model's training input, pushed to the NAS as one directory
    (``infra/onprem_k8s/push_shards.sh``): ``rows.tar`` (``sft.jsonl`` from ``training_rows``: E7's SFT
    rows and the kind's SFT rows), the train split's image shards (hard links), for the history
    model also the previous photographs' shards as ``prev-NNNNN.tar``, and ``SHA256SUMS`` over all
    of them."""
    source, name, with_previous = TRAINING_INPUTS[kind]
    export = root / "export"
    out = export / name
    out.mkdir(parents=True, exist_ok=True)
    main = [line for line in (export / "train" / "sft.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]  # fmt: skip
    history = [json.loads(line) for line in
               (export / source / "sft.jsonl").read_text(encoding="utf-8").splitlines()
               if line.strip()]  # fmt: skip
    lines = training_rows(main, history)
    previous = (
        {json.loads(line)["images"][0] for line in lines[len(main) :]} if with_previous else set()
    )
    clash = previous & {json.loads(line)["images"][0] for line in main}
    if clash:
        msg = f"{len(clash)} previous photographs share a name with train photographs"
        raise SystemExit(msg)
    data = ("\n".join(lines) + "\n").encode("utf-8")
    rows_tar = out / "rows.tar"
    with tarfile.open(rows_tar, "w", format=tarfile.USTAR_FORMAT) as tar:
        info = tarfile.TarInfo("sft.jsonl")
        info.size, info.mtime, info.mode = len(data), 0, 0o644
        tar.addfile(info, io.BytesIO(data))
    links = [(src, out / f"prev-{src.name.split('-', 1)[1]}")
             for src in sorted((export / "pairs_previous" / "shards").glob("images-*.tar"))
             if with_previous]  # fmt: skip
    links += [(src, out / src.name) for src in sorted((export / "train" / "shards").glob("images-*.tar"))]  # fmt: skip
    for src, dst in links:
        if not dst.exists():
            os.link(src, dst)
        elif not dst.samefile(src):
            msg = f"{dst} is not {src}: rebuild {out}"
            raise SystemExit(msg)
    files = [rows_tar, *(dst for _, dst in links)]
    sums = "".join(f"{file_sha256(p)}  {p.name}\n" for p in files)
    (out / SUMS_FILE).write_text(sums, encoding="utf-8")
    print(f"wrote {out}: {len(main)} main rows and {len(history)} {kind} rows, {len(files)} files")
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "step", choices=["build", "cache", "rows", "export", "history", "multiview", "train"]
    )
    parser.add_argument("--kind", choices=sorted(TRAINING_INPUTS), default="history",
                        help="train: which pairs model's input to assemble")  # fmt: skip
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--archive", dest="archive", type=Path, default=ARCHIVE_DIR)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    root = args.root
    if args.step == "build":
        salt = (root / "SALT").read_text(encoding="utf-8").strip()
        records = [r for p in sorted((root / "records").glob("*.jsonl.gz"))
                   for r in read_jsonl_gz(p)]  # fmt: skip
        golds = {g["photo"]: g for g in read_jsonl_gz(root / "golds.jsonl.gz")}
        assignment = {s["record_id"]: s for s in read_jsonl_gz(root / "splits.jsonl.gz")}
        cross, within, stats = build(records, golds, assignment, bridges(root), salt)
        write_jsonl_gz(root / "pairs" / "cross.jsonl.gz", cross)
        write_jsonl_gz(root / "pairs" / "within.jsonl.gz", within)
        (root / "pairs" / "stats.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        print(json.dumps(stats, ensure_ascii=False, indent=1))
    elif args.step == "export":
        export_previous(root)
    elif args.step == "train":
        export_training(root, args.kind)
    elif args.step == "multiview":
        salt = (root / "SALT").read_text(encoding="utf-8").strip()
        within = read_jsonl_gz(root / "pairs" / "within.jsonl.gz")
        golds = {g["photo"]: g for g in read_jsonl_gz(root / "golds.jsonl.gz")}
        assignment = {s["record_id"]: s for s in read_jsonl_gz(root / "splits.jsonl.gz")}
        singles: dict[str, list[dict[str, Any]]] = {}
        sft, evaluation = multiview_rows(within, golds, assignment, salt, singles)
        out = root / "export" / "pairs_multiview"
        out.mkdir(parents=True, exist_ok=True)
        for name, items in (("sft.jsonl", sft), ("rows.jsonl", evaluation),
                            ("rows_pm.jsonl", singles.get("PM", []))):  # fmt: skip
            (out / name).write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8"
            )
        print(f"wrote {out}: {len(sft)} SFT rows (fit), {len(evaluation)} evaluation rows "
              f"(confirm) and {len(singles.get('PM', []))} single-photograph rows")  # fmt: skip
    elif args.step == "history":
        salt = (root / "SALT").read_text(encoding="utf-8").strip()
        cross = read_jsonl_gz(root / "pairs" / "cross.jsonl.gz")
        golds = {g["photo"]: g for g in read_jsonl_gz(root / "golds.jsonl.gz")}
        assignment = {s["record_id"]: s for s in read_jsonl_gz(root / "splits.jsonl.gz")}
        baselines: dict[str, list[dict[str, Any]]] = {}
        sft, evaluation, without = history_rows(cross, golds, assignment, salt, baselines)
        out = root / "export" / "pairs_history"
        out.mkdir(parents=True, exist_ok=True)
        for name, items in (("sft.jsonl", sft), ("rows.jsonl", evaluation),
                            ("rows_norec.jsonl", without),
            ("rows_pm.jsonl", baselines["PM"]),
            ("rows_pmr.jsonl", baselines["PMR"])):  # fmt: skip
            (out / name).write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8"
            )
        print(f"wrote {out}: {len(sft)} SFT rows (fit), {len(evaluation)} evaluation rows with the "
              f"record and {len(without)} without (confirm)")  # fmt: skip
    elif args.step == "rows":
        cross = read_jsonl_gz(root / "pairs" / "cross.jsonl.gz")
        within = read_jsonl_gz(root / "pairs" / "within.jsonl.gz")
        golds = {g["photo"]: g for g in read_jsonl_gz(root / "golds.jsonl.gz")}
        assignment = {s["record_id"]: s for s in read_jsonl_gz(root / "splits.jsonl.gz")}
        rows = photo_rows(cross, within, golds, assignment)
        out = root / "pairs" / "photos.jsonl"
        out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        missing = sum(not (out.parent / r["images"][0]).exists() for r in rows)
        print(f"wrote {out} ({len(rows)} photographs, {missing} image files missing)")
    else:
        cross = read_jsonl_gz(root / "pairs" / "cross.jsonl.gz")
        jobs = sorted({(str(args.archive / p["photo"]), str(previous_image(root, p["image_hash"])))
                       for row in cross for p in row["previous"]})  # fmt: skip
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(_cache, jobs, chunksize=64))
        print(f"cached {len(jobs)} previous photographs under {root / 'pairs' / 'images'}")


if __name__ == "__main__":
    main()
