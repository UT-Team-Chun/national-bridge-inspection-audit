r"""S6's pairs: two photographs of one damage in time order, and the controls (national plan 0-2).

    python -m cgm_ml.datasets.order_pairs build --inputs DIR --salt SALT --layout miyabi \\
        --out data/inspection_vlm/v1/order

``--inputs`` holds the pair dataset's ``cross.jsonl.gz``, ``within.jsonl.gz`` and ``photos.jsonl``
(``cgm_ml.datasets.inspection_pairs``). Every pair has an ``earlier`` and a ``later`` photograph id
(``prev:<hash>``, ``cur:<record id>``) and one of four sets:

- ``cross``: a previous (mostly 2019) and a current (2024-25) photograph of one damage; every
  previous x current combination, weighted 1/(n_prev x n_cur) so each damage counts once. Carries
  the recorded change, both grades, the memo's progression and ``repaired`` (the memo says
  repaired, or the grade improved);
- ``diffday``: two photographs of one damage taken on different days of one inspection (the
  earliest and the latest): a true order, little deterioration and no change of camera era;
- ``sameday``: two photographs of one damage taken on the same day (first two by photo number):
  no order at all; their score difference measures view-to-view noise;
- ``mismatch``: the first previous photograph of a cross damage with the first current
  photograph of another cross damage of the same type and member class, from another site unit
  in the same cross-validation fold and role: ordered by camera era alone.

``fold`` is a salted function of the site unit (``fold_of``), fixed here so that the mismatch
partners and the evaluation's folds agree. ``photos.jsonl`` lists every photograph used, with the
image path for ``--layout`` (``mac``: the Mac's derived tree; ``miyabi``: Miyabi's
data/inspection_vlm/v1, with the previous photographs under pairs_previous/), relative to the
output directory.
"""

import argparse
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from alg.core.inspection_record.splits import salted_digest
from cgm_ml.datasets.inspection_pairs import _date, read_jsonl_gz, write_jsonl_gz

FOLDS = 5
LAYOUTS = ("mac", "miyabi")


def fold_of(salt: str, unit: str, k: int = FOLDS) -> int:
    """The cross-validation fold of a site unit (salted, stable)."""
    return int(salted_digest(salt, "order_fold", unit)[:8], 16) % k


def image_path(photo_id: str, mac_path: str, layout: str) -> str:
    """A photograph's path relative to the output directory (a sibling of pairs/ and export/ on
    the Mac; under data/inspection_vlm/v1 on Miyabi)."""
    if layout == "mac":
        return f"../pairs/{mac_path}" if photo_id.startswith("prev:") else mac_path
    if photo_id.startswith("prev:"):
        return f"../pairs_previous/{mac_path}"
    return mac_path.replace("../export/", "../", 1)


def _common(row: Mapping[str, Any], salt: str) -> dict[str, Any]:
    return {
        "role": row["role"],
        "unit": row["unit"],
        "fold": fold_of(salt, row["unit"]),
        "damage": row["damage"],
        "bridge": row["bridge"],
        "office": row["office"],
        "damage_type": row["damage_type"],
        "member_class": row["member_class"],
    }


def cross_pairs(cross: Sequence[Mapping[str, Any]], salt: str) -> list[dict[str, Any]]:
    out = []
    for row in cross:
        prev = [f"prev:{p['image_hash']}" for p in row["previous"]]
        cur = [f"cur:{c['record_id']}" for c in row["current"]]
        weight = 1.0 / (len(prev) * len(cur))
        repaired = row.get("progression") == "repaired" or row["change"] == "better"
        for i, e in enumerate(prev):
            for j, later in enumerate(cur):
                out.append({**_common(row, salt), "set": "cross", "earlier": e, "later": later,
                            "first": i == 0 and j == 0, "weight": weight,
                            "change": row["change"], "g0": row["g0"], "g1": row["g1"],
                            "progression": row.get("progression"), "repaired": repaired,
                            "years": row.get("years_between_photos")})  # fmt: skip
    return out


def within_pairs(within: Sequence[Mapping[str, Any]], salt: str) -> list[dict[str, Any]]:
    out = []
    for row in within:
        photos = [(c.get("shot"), f"cur:{c['record_id']}") for c in row["current"]]
        days = sorted({_date(s) for s, _ in photos if _date(s)})
        common = {**_common(row, salt), "degree": row.get("degree"), "weight": 1.0}
        if len(days) >= 2:  # noqa: PLR2004
            first = next(p for s, p in photos if _date(s) == days[0])
            last = next(p for s, p in photos if _date(s) == days[-1])
            out.append({**common, "set": "diffday", "earlier": first, "later": last,
                        "days": (days[-1] - days[0]).days})  # fmt: skip
        same: dict[Any, list[str]] = defaultdict(list)
        for s, p in photos:
            if _date(s):
                same[_date(s)].append(p)
        group = next((ps for ps in same.values() if len(ps) >= 2), None)  # noqa: PLR2004
        if group:
            out.append({**common, "set": "sameday", "earlier": group[0], "later": group[1]})
    return out


def mismatch_pairs(cross: Sequence[Mapping[str, Any]], salt: str) -> list[dict[str, Any]]:
    """For each cross damage, another damage's current photograph: same type, member class, role
    and fold; another site unit (chosen by salted order)."""
    pool: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in cross:
        key = (row["damage_type"], row["member_class"], row["role"], fold_of(salt, row["unit"]))
        pool[key].append(row)
    out = []
    for row in cross:
        key = (row["damage_type"], row["member_class"], row["role"], fold_of(salt, row["unit"]))
        candidates = [r for r in pool[key] if r["unit"] != row["unit"]]
        if not candidates:
            continue
        partner = min(candidates, key=lambda r: salted_digest(salt, "mismatch", row["damage"],
                                                             r["damage"]))  # fmt: skip
        out.append({**_common(row, salt), "set": "mismatch",
                    "earlier": f"prev:{row['previous'][0]['image_hash']}",
                    "later": f"cur:{partner['current'][0]['record_id']}",
                    "partner_unit": partner["unit"], "weight": 1.0})  # fmt: skip
    return out


def build(
    inputs: Path, salt: str, layout: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """(pairs, photographs, counts)."""
    if layout not in LAYOUTS:
        raise ValueError(f"layout {layout!r}: one of {LAYOUTS}")
    cross = read_jsonl_gz(inputs / "cross.jsonl.gz")
    within = read_jsonl_gz(inputs / "within.jsonl.gz")
    paths = {}
    with (inputs / "photos.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            paths[row["id"]] = row["images"][0]
    pairs = cross_pairs(cross, salt) + within_pairs(within, salt) + mismatch_pairs(cross, salt)
    used = sorted({p[side] for p in pairs for side in ("earlier", "later")})
    missing = [u for u in used if u not in paths]
    if missing:
        raise ValueError(f"{len(missing)} photographs not in photos.jsonl, e.g. {missing[:3]}")
    photos = [{"id": u, "images": [image_path(u, paths[u], layout)]} for u in used]
    counts: dict[str, int] = defaultdict(int)
    for p in pairs:
        counts[f"{p['set']}_{p['role']}"] += 1
    counts["photos"] = len(photos)
    return pairs, photos, dict(sorted(counts.items()))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["build"])
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--salt", type=Path, required=True, help="the main dataset's SALT file")
    parser.add_argument("--layout", choices=LAYOUTS, default="mac")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    salt = args.salt.read_text(encoding="utf-8").strip()
    pairs, photos, counts = build(args.inputs, salt, args.layout)
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl_gz(args.out / "pairs.jsonl.gz", pairs)
    with (args.out / "photos.jsonl").open("w", encoding="utf-8") as f:
        for p in photos:
            f.write(json.dumps(p) + "\n")
    (args.out / "counts.json").write_text(json.dumps(counts, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
