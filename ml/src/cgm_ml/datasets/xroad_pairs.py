r"""National S1: damages photographed at two inspections, from the FY2024 PDFs' photograph blocks.

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \\
        python -m cgm_ml.datasets.xroad_pairs --photos ../data/xroad/photos/registry \\
            --offices ../data/xroad/registry/offices.json --salt ../data/xroad/photos/SALT

``s_20261124_xroad_photo_extract`` writes one block per photograph of the 「その3-2」 pages (its
record, its element's member and material codes, its embedded image). This writes beside them, in
the shapes ``inspection_pairs`` and ``cgm_ml.eval.audit`` use for our bureau database (pre-registration
``docs/research/2026-11-24_national_s1_preregistration.md``):

- ``pairs/cross.jsonl.gz``: damages with usable current photographs and previous ones. A damage is
  (bridge, span, member name, element number, damage type). Its current records (every current
  block of the damage whose record passes the database QC rules, photographs replaced by a dummy
  included) must agree on the grade (g1) and on the previous grade written beside them (g0), else
  it is counted and left out. ``change`` is worse, same or better on the type's scale. A damage
  typed NON (an element photographed without damage) enters ``within`` only, as in our bureau database.
- ``pairs/within.jsonl.gz``: damages with two or more usable current photographs of one grade.
- ``export/current/rows.jsonl`` and ``export/previous/rows.jsonl``: inference rows in setting PM
  (the photograph and the member line: the member's canonical name from its code, else the PDF's
  name, and its material), as the evaluation rows ask. A previous photograph is asked what its
  damage's current photographs are asked. Images are cached at most 1,280 px, as in the bureau database.
- ``pairs/stats.json``: counts only.
- with ``--shards``, ``export/<name>/shards/``: the rows and their images in tar shards with
  ``SHA256SUMS``, the input of ``render_jobs.py infer --inputs`` (rows at ``@IN@/extracted/rows.jsonl``).

**The QC rules**, as ``inspection_vlm`` keeps a current photograph (``qc.label_quality``): the
grade on the type's scale (G1), the type allowed for the member's material (G3) and class (G4), and
the photograph shot at most 400 days outside the inspection window, here the fiscal year FY2024
(``WINDOW``; the PDFs print no window per bridge). A typed record of grade a is a damage checked
and found without it, as in the bureau database (the pair keeps its type).

**Photographs not used**: a dummy (placeholder), an image drawn inline or not extracted, an image
found in ``STAND_IN_BLOCKS`` or more blocks (a stand-in, not a photograph of one damage), an image
found on two or more bridges, and a current photograph whose bytes equal one of its damage's
previous photographs (both are counted).

**Units** as the Kanto splits form them (``splits.site_groups``): bridges of one office with the
same name stem, or within 300 m of each other (chained), joined where bridges share an image that
is not a stand-in. ``--offices`` gives each facility ID its office, name and area
(``cgm_ml.datasets.xroad_offices``); it is required for the registry set, and a bridge without an
office matches no other by name. Every unit is ``confirm``: the raters never trained on these
photographs.

**Identifiers**: bridges, damages, units and offices are salted hashes (``--salt``, a file kept
beside the photographs and never published), so no output names a bridge or an office; the area
(the regional bureau) is kept. A photograph's id is the hash of its image and the member line it
is asked with. The registry set never makes a salt: it uses the one whose sha256 the
pre-registration's ``final.json`` names.
"""

import argparse
import hashlib
import json
import math
import secrets
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from alg.core.inspection_record.members import MemberClass, member_code
from alg.core.inspection_record.qc import LabelInput, label_quality
from alg.core.inspection_record.schema import DEGREES, Setting
from alg.core.inspection_record.scoring import GoldRecord, gold_to_json
from alg.core.inspection_record.splits import Bridge, join_units, salted_digest, site_groups
from alg.core.inspection_record.taxonomy import (
    NO_DAMAGE,
    Material,
    canonical_type,
    resolve_record_type,
    spec_for,
)
from cgm_ml.datasets.image_cache import cache_image, write_shards
from cgm_ml.datasets.inspection_pairs import CONFIRM, change, read_jsonl_gz, write_jsonl_gz
from cgm_ml.prompts import PromptInput, build_messages, context_text

NO_DAMAGE_ROW = "NON"  # the type a photograph of an element without damage carries
MATERIALS = {"S": Material.STEEL, "C": Material.CONCRETE}  # any other code: その他, as in the bureau database
HASH = 20  # characters of a photograph's id
ID_LENGTH = 16  # characters of a salted bridge, damage, unit or office id
WINDOW = (date(2024, 4, 1), date(2025, 3, 31))  # FY2024, the inspection window of every bridge
STAND_IN_BLOCKS = 5  # an image in this many blocks or more is a stand-in
REPO = Path(__file__).resolve().parents[4]
FINAL = REPO / "docs/research/measurements/national_s1/final.json"

Block = Mapping[str, Any]


def damage_key(b: Block) -> tuple[str, str, str, str, str]:
    return (b["bridge"], b.get("span", ""), b.get("member", ""), b.get("element_no", ""),
            b.get("damage_type", ""))  # fmt: skip


def number(b: Block) -> tuple[int, int, str]:
    """Order of a block's photograph: its number (前回-N: N), then its page."""
    text = str(b.get("previous_no") if b.get("previous_no") is not None else b.get("photo_no", ""))
    return (int(text) if text.isdigit() else 10**9, int(b.get("page", 0)), text)


def member_line(b: Block) -> tuple[str | None, Material | None, MemberClass | None]:
    """The member's canonical name and class (from its code), else the PDF's name; its material."""
    code = member_code(b.get("member_code", ""))
    name = code.name if code else (b.get("member") or None)
    material_code = str(b.get("material", "")).upper()
    material = MATERIALS.get(material_code, Material.OTHER) if material_code else None
    return name, material, code.member_class if code else None


def _date(text: str) -> date | None:
    try:
        return date.fromisoformat(text) if text else None
    except ValueError:
        return None


def record_reasons(b: Block) -> list[str]:
    """Why a current block's record fails the QC rules ([] when it passes)."""
    text = b.get("damage_type", "")
    grade = str(b.get("grade", "")).lower()
    recorded = NO_DAMAGE if text == NO_DAMAGE_ROW else resolve_record_type(text, grade)
    _, material, member_class = member_line(b)
    quality = label_quality(LabelInput(
        damage_type=recorded, degree="a" if recorded == NO_DAMAGE else grade, material=material,
        member_class=member_class, shot_date=_date(b.get("date", "")), window=WINDOW,
    ))  # fmt: skip
    return [r.value for r in quality.reasons]


def damage_type_of(b: Block) -> str | None:
    """The damage's type as the pairs keep it: canonical, grade a included; None for NON."""
    text = b.get("damage_type", "")
    return None if text == NO_DAMAGE_ROW else canonical_type(text)


def image_counts(blocks: Iterable[Block]) -> tuple[Counter[str], dict[str, set[str]]]:
    """(blocks per image, bridges per image)."""
    per_image: Counter[str] = Counter()
    bridges: dict[str, set[str]] = defaultdict(set)
    for b in blocks:
        if b.get("image_sha256"):
            per_image[b["image_sha256"]] += 1
            bridges[b["image_sha256"]].add(b["bridge"])
    return per_image, bridges


def unusable(b: Block, per_image: Counter[str], bridges: Mapping[str, set[str]]) -> str | None:
    """Why a block's photograph is not used (None when it is)."""
    if b.get("placeholder"):
        return "placeholder"
    if b.get("image_inline"):
        return "image_inline"
    if not b.get("image"):
        return "no_image"
    if per_image[b["image_sha256"]] >= STAND_IN_BLOCKS:
        return "stand_in"
    if len(bridges[b["image_sha256"]]) > 1:
        return "image_on_two_bridges"
    return None


def _location(fid: str) -> tuple[float, float] | None:
    try:
        lat, lon = (float(x) for x in fid.split(",")[:2])
    except ValueError:
        return None
    return (lat, lon) if math.isfinite(lat) and math.isfinite(lon) else None


def units(
    fids: Iterable[str],
    places: Mapping[str, Mapping[str, Any]],
    shared: Iterable[Iterable[str]] = (),
) -> dict[str, str]:
    """Facility ID -> its unit's smallest facility ID: ``site_groups``, then joins by shared images."""
    ids = sorted(set(fids))
    groups = site_groups([
        Bridge(bridge_id=f, office=(places.get(f) or {}).get("office") or f"?{f}",
               name=(places.get(f) or {}).get("name") or "", location=_location(f))
        for f in ids
    ])  # fmt: skip
    return join_units(groups, [list(c) for c in shared])


def photo_id(image_sha256: str, name: str | None, material: Material | None) -> str:
    """A photograph's id: its image and the member line it is asked with."""
    line = "|".join([image_sha256, name or "", material.value if material else ""])
    return hashlib.sha256(line.encode()).hexdigest()[:HASH]


def build(  # noqa: C901, PLR0912, PLR0915 - one pass over the damages, as inspection_pairs.build
    blocks: Sequence[Block], places: Mapping[str, Mapping[str, Any]], salt: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """(cross, within, stats) from the photograph blocks."""
    stats: Counter[str] = Counter()
    per_image, bridges = image_counts(blocks)
    current: dict[tuple[str, ...], list[Block]] = defaultdict(list)
    previous: dict[tuple[str, ...], list[Block]] = defaultdict(list)
    for b in blocks:
        stats["blocks"] += 1
        why = unusable(b, per_image, bridges)
        if why is not None:
            stats[f"photo_not_used {why}"] += 1
        (previous if b.get("previous_no") is not None else current)[damage_key(b)].append(b)
    shared = [sorted(bs) for h, bs in bridges.items()
              if len(bs) > 1 and per_image[h] < STAND_IN_BLOCKS]  # fmt: skip
    root_of = units((b["bridge"] for b in blocks), places, shared)

    def hashed(kind: str, *parts: str) -> str:
        return salted_digest(salt, kind, *parts)[:ID_LENGTH]

    cross, within = [], []
    for key in sorted(current):
        fid = key[0]
        records = []
        for b in current[key]:
            reasons = record_reasons(b)
            for r in reasons:
                stats[f"record_dropped {r}"] += 1
            if not reasons:
                records.append(b)
        if not records:
            stats["damages_without_a_kept_record"] += 1
            continue
        previous_images = {b["image_sha256"] for b in previous[key] if b.get("image_sha256")}
        current_images = {b["image_sha256"] for b in records if b.get("image_sha256")}
        photos = sorted((b for b in records if unusable(b, per_image, bridges) is None
                         and b["image_sha256"] not in previous_images), key=number)  # fmt: skip
        stats["current_photos_equal_to_previous"] += sum(
            1 for b in records if b.get("image_sha256") in previous_images
        )
        prev = sorted((b for b in previous[key] if unusable(b, per_image, bridges) is None
                       and b["image_sha256"] not in current_images), key=number)  # fmt: skip
        first = records[0]
        damage_type = damage_type_of(first)
        if first.get("damage_type") != NO_DAMAGE_ROW and (
            damage_type is None or spec_for(damage_type) is None
        ):
            stats["damages_type_not_in_manual"] += 1
            continue
        g1s = {str(b.get("grade", "")).lower() for b in records}
        g0s = {str(b.get("previous_grade", "")).lower() for b in records}
        name, material, member_class = member_line(first)
        office = (places.get(fid) or {}).get("office")
        common = {
            "damage": hashed("damage", *key), "bridge": hashed("bridge", fid),
            "unit": hashed("unit", root_of[fid]), "role": CONFIRM,
            "office": hashed("office", office) if office else None,
            "area": (places.get(fid) or {}).get("area"),
            "damage_type": damage_type, "member": name,
            "member_class": member_class.value if member_class else None,
            "material": material.value if material else None,
            "code_match": first.get("code_match"),
            "current": [{"photo": b["image"], "record_id": photo_id(b["image_sha256"], name, material),
                         "shot": b.get("date") or None} for b in photos],
        }  # fmt: skip
        degrees = {"a"} if damage_type is None else g1s  # every kept record; no damage is a (G2)
        if len(photos) >= 2 and len(degrees) == 1 and next(iter(degrees)) in DEGREES:  # noqa: PLR2004
            within.append({**common, "degree": next(iter(degrees))})
            stats["within"] += 1
        if not previous[key] or damage_type is None:
            continue
        stats["damages_with_previous_block"] += 1
        if len(g1s) != 1 or len(g0s) != 1:
            stats["cross_ambiguous_instances"] += 1
            continue
        g1, g0 = next(iter(g1s)), next(iter(g0s))
        if g1 not in DEGREES or g0 not in DEGREES:
            stats["cross_grade_not_a_to_e"] += 1
            continue
        if not photos or not prev:
            stats["cross_without_usable_photographs"] += 1
            continue
        cross.append({
            **common, "g0": g0, "g1": g1, "change": change(damage_type, g0, g1),
            "previous_year": prev[0].get("previous_year"),
            "previous": [{"photo": b["image"], "shot": b.get("date") or None,
                          "image_hash": photo_id(b["image_sha256"], name, material)} for b in prev],
        })  # fmt: skip
        stats["cross"] += 1
        stats[f"cross_{cross[-1]['change']}"] += 1
        stats[f"cross_previous_year {cross[-1]['previous_year']}"] += 1
    stats["units"] = len({r["unit"] for r in cross + within})
    stats["areas"] = len({r["area"] for r in cross + within})
    return cross, within, dict(sorted(stats.items()))


def _row(rid: str, image: str, row: Mapping[str, Any], degree: str, kind: str) -> dict[str, Any]:
    material = Material(row["material"]) if row["material"] else None
    given = PromptInput(member=row["member"], material=row["material"])
    gold = GoldRecord(
        damage_type=row["damage_type"] if degree != "a" and row["damage_type"] else NO_DAMAGE,
        degree=degree, material=material, input_text=context_text(Setting.PM, given),
    )  # fmt: skip
    meta = {"cluster": row["unit"], "damage": row["damage"], "role": row["role"],
            "office": row["office"], "area": row["area"], "kind": kind,
            "member_class": row["member_class"]}  # fmt: skip
    return {"id": rid, "images": [image], "messages": build_messages(Setting.PM, given),
            "setting": Setting.PM.value, "gold": gold_to_json(gold), "target": None, "meta": meta}  # fmt: skip


def rows(
    cross: Sequence[Mapping[str, Any]], within: Sequence[Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    """Inference rows for the current photographs (cross and within) and the previous ones, and
    each row id's source image."""
    current: dict[str, dict[str, Any]] = {}
    previous: dict[str, dict[str, Any]] = {}
    sources: dict[str, str] = {}
    for row in [*cross, *within]:
        for c in row["current"]:
            h = c["record_id"]  # the audit reads its answers as cur:<record id>
            degree = row.get("g1") or row.get("degree") or "a"
            current[f"cur:{h}"] = _row(
                f"cur:{h}", f"images/{h[:2]}/{h}.jpg", row, degree, "current"
            )
            sources[f"cur:{h}"] = c["photo"]
        for p in row.get("previous", []):
            h = p["image_hash"]
            previous[f"prev:{h}"] = _row(
                f"prev:{h}", f"images/{h[:2]}/{h}.jpg", row, row["g0"], "previous"
            )
            sources[f"prev:{h}"] = p["photo"]
    return [current[k] for k in sorted(current)], [previous[k] for k in sorted(previous)], sources


def cache(
    photos: Path, out_rows: Sequence[Mapping[str, Any]], sources: Mapping[str, str], out: Path
) -> int:
    """Cache every row's image (at most 1,280 px) under ``out``; return how many were written."""
    written = 0
    for r in out_rows:
        target = out / r["images"][0]
        if target.is_file():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        cache_image(photos / sources[r["id"]], target)
        written += 1
    return written


def read_salt(path: Path, *, make: bool = True) -> str:
    """The salt in ``path``; made (32 random bytes) when the file does not exist and ``make``."""
    if not path.is_file():
        if not make:
            msg = f"no salt at {path}: the registry set uses the salt named in final.json"
            raise SystemExit(msg)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_hex(32) + "\n", encoding="utf-8")
        print(f"made a new salt in {path}")
    return path.read_text(encoding="utf-8").strip()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--photos", type=Path, required=True, help="the extraction's output folder"
    )
    parser.add_argument("--offices", type=Path,
                        help="JSON: facility ID -> {office, name, area} (required for the registry)")  # fmt: skip
    parser.add_argument("--salt", type=Path, required=True,
                        help="the salt file (made if missing; never published)")  # fmt: skip
    parser.add_argument("--shards", action="store_true",
                        help="also pack each export (rows.jsonl and its images) into shards/ for "
                             "render_jobs.py infer --inputs")  # fmt: skip
    args = parser.parse_args(argv)
    manifest_path = args.photos / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )
    if manifest.get("set") == "registry" and args.offices is None:
        raise SystemExit("the registry set needs --offices (cgm_ml.datasets.xroad_offices)")
    blocks = read_jsonl_gz(args.photos / "blocks.jsonl.gz")
    places = json.loads(args.offices.read_text(encoding="utf-8")) if args.offices else {}
    registry = manifest.get("set") == "registry"
    salt = read_salt(args.salt, make=not registry)  # the registry set never makes a new salt
    if registry:  # and uses only the salt and the code the pre-registration was made final with
        final = json.loads(FINAL.read_text(encoding="utf-8")) if FINAL.is_file() else {}
        if final.get("salt_sha256") != hashlib.sha256(args.salt.read_bytes()).hexdigest():
            msg = f"refused: the salt is not the one {FINAL} names"
            raise SystemExit(msg)
        for path, digest in final.get("code_sha256", {}).items():
            if hashlib.sha256((REPO / path).read_bytes()).hexdigest() != digest:
                msg = f"refused: {path} differs from the code made final"
                raise SystemExit(msg)
    cross, within, stats = build(blocks, places, salt)
    stats["salt_sha256"] = hashlib.sha256(args.salt.read_bytes()).hexdigest()
    stats["bridges_with_office"] = sum(1 for f in {b["bridge"] for b in blocks}
                                       if (places.get(f) or {}).get("office"))  # fmt: skip
    current_rows, previous_rows, sources = rows(cross, within)
    pairs = args.photos / "pairs"
    write_jsonl_gz(pairs / "cross.jsonl.gz", cross)
    write_jsonl_gz(pairs / "within.jsonl.gz", within)
    for name, out_rows in (("current", current_rows), ("previous", previous_rows)):
        folder = args.photos / "export" / name
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "rows.jsonl").open("w", encoding="utf-8") as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[f"rows_{name}"] = len(out_rows)
        stats[f"images_cached_{name}"] = cache(args.photos, out_rows, sources, folder)
        if args.shards:
            files = [(folder / "rows.jsonl", "rows.jsonl")]
            files += [(folder / r["images"][0], r["images"][0]) for r in out_rows]
            stats[f"shards_{name}"] = len(write_shards(files, folder / "shards"))
    (pairs / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
