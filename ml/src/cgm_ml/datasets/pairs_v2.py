r"""Pairs v2: each element-type key's own photographs from both inspections (national plan, 0-1).

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \\
        python -m cgm_ml.datasets.pairs_v2 build --out ../data/derived/inspection_vlm/v1/pairs_v2

Pairs v1 (``inspection_pairs``) pair a 2024 photograph with the previous photograph the inspector
placed in the 2024 record (写真区分 1). Pairs v2 take the earlier inspection's own photographs: the
previous cycle's photo table (tbl_prev_photos, mostly FY2019, prev_photos of each bridge folder),
keyed like the element panel (``element_panel.key_of``: bridge, span, span division, member code,
element number, damage code) and joined to the panel's keys. Each written key carries

- ``previous``: its tbl_prev_photos photographs (``prev:<hash>``, shot date, the grade the 2019 record gave
  beside the photograph). The hash is pairs v1's (``salted_digest(salt, "previous_image", bridge,
  file name)``), so a photograph the inspector also placed in the 2024 record has the same id in
  both, and its features are shared;
- ``current``: its 2024 photographs of the main task (tbl_photos 写真区分 0) that are in the main
  dataset (``cur:<record id>``, from the extracted records and the golds);
- the panel's grades (``g0``, ``g1``: null where the key is absent from a cycle), its role, unit,
  office, damage type and member code, and ``in_v1`` (the damage is a pairs v1 cross damage).

Only bridges whose panel key coverage is at least ``--min-coverage`` (renumbered elements
otherwise). Written to ``--out``: ``keys.jsonl.gz`` (keys with at least one previous photograph),
``previous_photos.jsonl`` (one row per previous photograph: id, office, and the file's path under
the archive directory, ``<bridge folder>/prev_photos/<file name>``, for staging on the Mac and
Miyabi only), ``photos.jsonl`` (one row per photograph for ``cgm_ml.infer.embed``, with image paths
in Miyabi's layout relative to ``data/inspection_vlm/v1/pairs_v2``: previous photographs under
``pairs_v2_previous/images``, current ones in their split's ``images``) and ``counts.json``. Bridge
folders come from the extracted records' photo paths, so no directory is listed here.

``stage`` runs on Miyabi (in the embedding job): it gives every previous photograph its id's place,
``pairs_v2_previous/images/<h[:2]>/<h>.jpg``, hard-linked from pairs v1's cached copy when the
photograph is also a pairs v1 one, else from the files rsynced from the Mac (``--src``, the archive
tree, whose names may be NFD or differ in case: matched by ``photo_key``), and writes
``photos_found.jsonl``, the rows of ``photos.jsonl`` whose image exists, and ``staged.json``.
"""

import argparse
import gzip
import json
import os
import shutil
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from alg.core.inspection_record.paths import PREVIOUS_PHOTO_DIR, photo_key
from alg.core.inspection_record.splits import salted_digest
from cgm_ml.datasets.element_panel import key_of
from cgm_ml.datasets.inspection_pairs import (
    CURRENT,
    ID_LENGTH,
    ROOT,
    damage_key,
    read_jsonl_gz,
    write_jsonl_gz,
)

MIN_COVERAGE = 0.8
HASH_LENGTH = 20  # as pairs v1's image_hash
BRIDGE_FOLDER_PARTS = 5  # <office>/<subdir>/定期点検/Image/<bridge folder>
PREVIOUS_V2 = "pairs_v2_previous"


def previous_hash(salt: str, bridge_id: str, file_name: str) -> str:
    """Pairs v1's id of a previous photograph (inspection_pairs.build)."""
    return salted_digest(salt, "previous_image", bridge_id, file_name)[:HASH_LENGTH]


def bridge_folders(records: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """bridge id -> its folder under the archive directory, read off resolved photo paths."""
    out: dict[str, str] = {}
    for r in records:
        parts = str(r.get("photo") or "").split("/")
        if r.get("photo_status") == "resolved" and len(parts) > BRIDGE_FOLDER_PARTS:
            out.setdefault(str(r["bridge_id"]), "/".join(parts[:BRIDGE_FOLDER_PARTS]))
    return out


PANEL_FIELDS = ("bridge", "unit", "role", "office", "damage_type", "damage_code", "member_code",
                "material")  # fmt: skip


def read_panel(path: Path, min_coverage: float) -> dict[str, dict[str, Any]]:
    """damage id -> the fields pairs v2 keep, for panel keys with a role on bridges with enough
    key coverage (``g0``/``g1``: each cycle's grade, None where the key is absent)."""
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            cov = row.get("key_coverage")
            if row.get("role") and cov is not None and cov >= min_coverage:
                out[row["damage"]] = {
                    **{k: row.get(k) for k in PANEL_FIELDS},
                    "g0": (row.get("previous") or {}).get("grade"),
                    "g1": (row.get("current") or {}).get("grade"),
                }
    return out


def build(
    tbl_prev_photos: Iterable[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
    golds: Mapping[str, Mapping[str, Any]],
    panel: Mapping[str, Mapping[str, Any]],
    v1_damages: set[str],
    salt: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """(keys, previous photographs, counts). ``panel`` maps damage id -> panel row."""
    counts: Counter[str] = Counter()
    folders = bridge_folders(records)

    def damage_id(key: Sequence[Any]) -> str:
        return salted_digest(salt, "damage", *map(str, key))[:ID_LENGTH]

    previous: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    photos: dict[str, dict[str, Any]] = {}
    for row in tbl_prev_photos:
        counts["tbl_prev_photos_rows"] += 1
        name = str(row.get("ファイル名") or "").strip()
        key = key_of(row)
        if not name or key is None:
            counts["tbl_prev_photos_no_file_or_key"] += 1
            continue
        damage = damage_id(key)
        if damage not in panel:
            counts["tbl_prev_photos_not_in_panel"] += 1
            continue
        bridge_id = key[0]
        folder = folders.get(bridge_id)
        if folder is None:
            counts["tbl_prev_photos_bridge_folder_unknown"] += 1
            continue
        h = previous_hash(salt, bridge_id, name)
        previous[damage].setdefault(f"prev:{h}", {
            "id": f"prev:{h}", "shot": str(row.get("撮影年月日") or "").strip() or None,
            "grade": str(row.get("損傷程度") or "").strip() or None,
        })  # fmt: skip
        photos.setdefault(f"prev:{h}", {"id": f"prev:{h}", "office": panel[damage]["office"],
                                         "source": f"{folder}/{PREVIOUS_PHOTO_DIR}/{name}"})  # fmt: skip
    current: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r.get("kubun") != CURRENT or r.get("photo") not in golds:
            continue
        damage = damage_id(damage_key(r))
        if damage in previous:
            g = golds[r["photo"]]
            current[damage].append({"id": f"cur:{g['record_id']}",
                                    "shot": r.get("shot_date") or None})  # fmt: skip
    keys = []
    for damage in sorted(previous):
        cur = sorted({c["id"]: c for c in current.get(damage, [])}.values(), key=lambda c: c["id"])
        keys.append({
            "damage": damage, **panel[damage], "in_v1": damage in v1_damages,
            "previous": sorted(previous[damage].values(), key=lambda x: x["id"]),
            "current": cur,
        })  # fmt: skip
    for k in keys:
        counts[f"keys_{k['role']}"] += 1
        counts[f"keys_{k['role']}_with_current"] += bool(k["current"])
        counts[f"keys_{k['role']}_in_v1"] += k["in_v1"]
    counts["keys"] = len(keys)
    counts["previous_photos"] = len(photos)
    counts["previous_photos_on_v1_damages"] = len({x["id"] for k in keys if k["in_v1"]
                                                   for x in k["previous"]})  # fmt: skip
    return keys, sorted(photos.values(), key=lambda x: x["id"]), dict(sorted(counts.items()))


def _image(h: str) -> str:
    return f"images/{h[:2]}/{h}.jpg"


def embed_rows(
    keys: Sequence[Mapping[str, Any]],
    golds_by_record: Mapping[str, Mapping[str, Any]],
    assignment: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """One row per photograph of the keys, images relative to Miyabi's pairs_v2 directory."""
    rows: dict[str, dict[str, Any]] = {}
    for k in keys:
        for p in k["previous"]:
            h = p["id"].split(":", 1)[1]
            rows[p["id"]] = {"id": p["id"], "images": [f"../{PREVIOUS_V2}/{_image(h)}"]}
        for c in k["current"]:
            record = c["id"].split(":", 1)[1]
            split = assignment[record]["split"]
            rows[c["id"]] = {"id": c["id"],
                             "images": [f"../{split}/{_image(golds_by_record[record]['image_hash'])}"]}  # fmt: skip
    return [rows[i] for i in sorted(rows)]


def _link(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def stage(
    photos: Sequence[Mapping[str, Any]], src: Path, v1_images: Path, dest: Path
) -> dict[str, int]:
    """Put each previous photograph at ``dest/images/<h[:2]>/<h>.jpg`` (see the module's text)."""
    index = {}
    for dirpath, _, files in os.walk(src):
        for name in files:
            full = Path(dirpath) / name
            index[photo_key(full.relative_to(src).as_posix())] = full
    counts: Counter[str] = Counter()
    for row in photos:
        h = row["id"].split(":", 1)[1]
        target = dest / _image(h)
        if target.exists():
            counts["present"] += 1
        elif (v1_images / h[:2] / f"{h}.jpg").exists():
            _link(v1_images / h[:2] / f"{h}.jpg", target)
            counts["from_v1"] += 1
        elif photo_key(row["source"]) in index:
            _link(index[photo_key(row["source"])], target)
            counts["from_src"] += 1
        else:
            counts["missing"] += 1
    return dict(sorted(counts.items()))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["build", "stage"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True, help="pairs v2's directory")
    parser.add_argument("--min-coverage", type=float, default=MIN_COVERAGE)
    parser.add_argument("--src", type=Path, help="stage: the rsynced archive tree")
    parser.add_argument("--v1-images", type=Path, help="stage: pairs v1's previous images")
    parser.add_argument("--dest", type=Path, help=f"stage: {PREVIOUS_V2}")
    args = parser.parse_args(argv)
    if args.step == "stage":
        if not (args.src and args.v1_images and args.dest):
            parser.error("stage needs --src, --v1-images and --dest")
        previous = [
            json.loads(x) for x in (args.out / "previous_photos.jsonl").open(encoding="utf-8")
        ]
        counts = stage(previous, args.src, args.v1_images, args.dest)
        found = []
        for line in (args.out / "photos.jsonl").open(encoding="utf-8"):
            row = json.loads(line)
            if (args.out / row["images"][0]).exists():
                found.append(row)
        counts["rows"], counts["rows_found"] = (
            sum(1 for _ in (args.out / "photos.jsonl").open()),
            len(found),
        )
        (args.out / "photos_found.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in found), encoding="utf-8"
        )
        (args.out / "staged.json").write_text(
            json.dumps(counts, indent=1) + "\n", encoding="utf-8"
        )
        print(json.dumps(counts, indent=1))
        return
    root = args.root
    salt = (root / "SALT").read_text(encoding="utf-8").strip()
    tbl_prev_photos = (
        r for p in sorted((root / "raw").glob("*/tbl_prev_photos.jsonl.gz")) for r in read_jsonl_gz(p)
    )
    records = [r for p in sorted((root / "records").glob("*.jsonl.gz")) for r in read_jsonl_gz(p)]
    golds = {g["photo"]: g for g in read_jsonl_gz(root / "golds.jsonl.gz")}
    panel = read_panel(root / "panel" / "elements.jsonl.gz", args.min_coverage)
    v1 = {r["damage"] for r in read_jsonl_gz(root / "pairs" / "cross.jsonl.gz")}
    keys, photos, counts = build(tbl_prev_photos, records, golds, panel, v1, salt)
    assignment = {s["record_id"]: s for s in read_jsonl_gz(root / "splits.jsonl.gz")}
    rows = embed_rows(keys, {g["record_id"]: g for g in golds.values()}, assignment)
    counts["embed_rows"] = len(rows)
    write_jsonl_gz(args.out / "keys.jsonl.gz", keys)
    (args.out / "previous_photos.jsonl").write_text(
        "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in photos), encoding="utf-8"
    )
    (args.out / "photos.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    (args.out / "counts.json").write_text(json.dumps(counts, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
