r"""Which damages get a printed previous photograph: selection into the audit's pairs, from the
records alone (no photograph is opened). Asked for by the simulated reviewers of the flagship
(2026-12-07, ``docs/research/2026-12-07_flagship_review_round1.md``: E-M6, D-M2, R-M3). Descriptive.

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \
        python -m cgm_ml.eval.pair_selection --cohort registry \
        --out ../docs/research/measurements/national_s1/pair_selection.json
    (--cohort confirm2025 for the FY2025 cohort)

Every damage of the cohort's reports is a damage key of ``cgm_ml.datasets.xroad_pairs`` (bridge,
span, member name, element number, damage type) with current photograph blocks. A damage counts
when its current records pass the QC rules as the pairs keep them (``record_reasons``, with the
cohort's inspection window), its type is in the manual, and its current blocks agree on the
current grade and on the previous grade printed beside them, both a-e. For each such damage this
records whether the report also prints a previous photograph of it (a previous block with the same
key) and whether it became an audited pair (usable photographs on both sides, as ``build`` asks),
by area, damage type, recorded change (worse, same, better) and previous grade. Outputs are counts
and shares only; no bridge, office or photograph is named.
"""

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from alg.core.inspection_record.schema import DEGREES
from alg.core.inspection_record.taxonomy import spec_for

from cgm_ml.datasets import xroad_confirm, xroad_pairs
from cgm_ml.datasets.inspection_pairs import change, read_jsonl_gz

COHORTS = {
    "registry": ("data/xroad/photos/registry", "data/xroad/registry/offices.json", None),
    "confirm2025": ("data/xroad/photos/confirm2025", "data/xroad/photos/confirm2025/places.json",
                    xroad_confirm.WINDOW),
}  # fmt: skip
GROUPS = {"腐食": "corrosion", "ひびわれ": "cracking"}


def tally(
    blocks: Sequence[Mapping[str, Any]], places: Mapping[str, Mapping[str, Any]]
) -> tuple[Counter[tuple[str, str, str, str, bool, bool]], Counter[str]]:
    """Counts keyed (area, type group, change, previous grade, previous printed, audited pair)."""
    skipped: Counter[str] = Counter()
    per_image, bridges = xroad_pairs.image_counts(blocks)
    current: dict[tuple[str, ...], list[Mapping[str, Any]]] = defaultdict(list)
    previous: dict[tuple[str, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for b in blocks:
        (previous if b.get("previous_no") is not None else current)[
            xroad_pairs.damage_key(b)
        ].append(b)
    counts: Counter[tuple[str, str, str, str, bool, bool]] = Counter()
    for key, blocks_of in current.items():
        records = [b for b in blocks_of if not xroad_pairs.record_reasons(b)]
        if not records:
            skipped["no kept record"] += 1
            continue
        damage_type = xroad_pairs.damage_type_of(records[0])
        if damage_type is None or spec_for(damage_type) is None:
            skipped["no damage or type not in the manual"] += 1
            continue
        g1s = {str(b.get("grade", "")).lower() for b in records}
        g0s = {str(b.get("previous_grade", "")).lower() for b in records}
        if len(g1s) != 1 or len(g0s) != 1:
            skipped["grades disagree"] += 1
            continue
        g1, g0 = next(iter(g1s)), next(iter(g0s))
        if g1 not in DEGREES or g0 not in DEGREES:
            skipped["grade not a-e"] += 1
            continue
        printed = bool(previous[key])
        prev_images = {b["image_sha256"] for b in previous[key] if b.get("image_sha256")}
        cur_images = {b["image_sha256"] for b in records if b.get("image_sha256")}
        photos = [b for b in records if xroad_pairs.unusable(b, per_image, bridges) is None
                  and b["image_sha256"] not in prev_images]  # fmt: skip
        prev = [b for b in previous[key] if xroad_pairs.unusable(b, per_image, bridges) is None
                and b["image_sha256"] not in cur_images]  # fmt: skip
        area = str((places.get(key[0]) or {}).get("area"))
        group = GROUPS.get(damage_type, "other")
        counts[
            (
                area,
                group,
                change(damage_type, g0, g1),
                g0,
                printed,
                bool(printed and photos and prev),
            )
        ] += 1
    return counts, skipped


def summarise(counts: Counter[tuple[str, str, str, str, bool, bool]]) -> dict[str, Any]:
    """Shares printed and paired by area x group x change, and by area x group x change x g0."""

    def block(keys: list[tuple[str, str, str, str, bool, bool]]) -> dict[str, Any]:
        n = sum(counts[k] for k in keys)
        printed = sum(counts[k] for k in keys if k[4])
        paired = sum(counts[k] for k in keys if k[5])
        return {"damages": n, "printed": printed, "paired": paired,
                "printed_share": round(printed / n, 4) if n else None,
                "paired_share": round(paired / n, 4) if n else None}  # fmt: skip

    by: dict[str, Any] = defaultdict(dict)
    for group in ("corrosion", "cracking", "all"):
        for area in sorted({k[0] for k in counts}) + ["all"]:
            for chg in ("worse", "same", "better", "all"):
                keys = [k for k in counts if (group == "all" or k[1] == group)
                        and (area == "all" or k[0] == area) and (chg == "all" or k[2] == chg)]  # fmt: skip
                if keys:
                    by[group][f"{area}|{chg}"] = block(keys)
                    by[group][f"{area}|{chg}|by_previous_grade"] = {
                        g0: block([k for k in keys if k[3] == g0]) for g0 in sorted({k[3] for k in keys})}  # fmt: skip
    return dict(by)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cohort", choices=sorted(COHORTS), required=True)
    parser.add_argument(
        "--root", type=Path, default=Path(".."), help="the checkout the data paths sit under"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    photos, places_path, window = COHORTS[args.cohort]
    blocks = read_jsonl_gz(args.root / photos / "blocks.jsonl.gz")
    places = json.loads((args.root / places_path).read_text(encoding="utf-8"))
    national = xroad_pairs.WINDOW
    if window is not None:
        xroad_pairs.WINDOW = window
    try:
        counts, skipped = tally(blocks, places)
    finally:
        xroad_pairs.WINDOW = national
    report = {"cohort": args.cohort, "damages_counted": sum(counts.values()), "skipped": dict(skipped),
              "shares": summarise(counts)}  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for group in ("corrosion", "cracking"):
        for chg in ("worse", "same", "better"):
            b = report["shares"].get(group, {}).get(f"all|{chg}")
            if b:
                print(group, chg, b)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
