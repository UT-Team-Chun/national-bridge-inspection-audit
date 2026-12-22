r"""Exploration (not pre-registered): how much of each recorded change the photographs show beyond their noise.

    render_jobs.py script --project ml --node cpu_node --root national/repo --no-secret \
        -- -m cgm_ml.eval.visible_shares --config configs/audit_national.yaml \
           --audit ../docs/research/measurements/national_s1/audit/audit.json \
           --out ../docs/research/measurements/national_s1/explore_visible_shares/shares.json

The audit (``cgm_ml.eval.audit``) reports AUROCs, and a direction without a threshold. A general
reader asks a simpler question: of the damages recorded worse, how many look worse in the photographs
by more than two photographs of one damage taken at the same inspection differ? The audit's
``threshold`` is that noise's 90th percentile (``within`` pairs: one damage, one inspection, one
grade, two photographs), per rater.

For each rater and recorded change (worse, same, better): the share of damages whose visible change
(``region_contrast.visible_changes``: first current minus first previous photograph) is above the
threshold (``up``), below minus the threshold (``down``), or between (``flat``); overall, per region
and per damage type with at least ``MIN_GROUP`` damages; site-unit bootstrap stratified by region
(B = ``--n-boot``, seed 0). By construction about 10% of same-inspection pairs fall outside the
threshold, so ``up`` and ``down`` on damages recorded the same are the reference. Counts and
statistics only.
"""

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from cgm_ml.datasets.inspection_pairs import read_jsonl_gz
from cgm_ml.eval.audit import load_rater
from cgm_ml.eval.audit_strata import refuse_unfiltered_chubu
from cgm_ml.eval.bulk_sides import Boot
from cgm_ml.eval.region_contrast import visible_changes

CHANGES = ("worse", "same", "better")
MIN_GROUP = 30


def shares(
    kept: Sequence[Mapping[str, Any]],
    change: np.ndarray,
    delta: np.ndarray,
    threshold: float,
    n_boot: int,
) -> dict[str, Any]:
    units = [str(r["unit"]) for r in kept]
    areas = [str(r.get("area")) for r in kept]
    boot = Boot(units, areas, n_boot)
    up = (delta > threshold).astype(float)
    down = (delta < -threshold).astype(float)
    flat = 1.0 - up - down

    def block(mask: np.ndarray) -> dict[str, Any]:
        return {"damages": int(mask.sum()), "up": boot.mean(up, mask),
                "flat": boot.mean(flat, mask), "down": boot.mean(down, mask)}  # fmt: skip

    out: dict[str, Any] = {"overall": {c: block(change == c) for c in CHANGES}}
    for field, name in (("area", "by_region"), ("damage_type", "by_type")):
        values = np.array([str(r.get(field)) for r in kept])
        out[name] = {}
        for v in sorted(set(values)):
            masks = {c: (change == c) & (values == v) for c in CHANGES}
            if masks["worse"].sum() >= MIN_GROUP:
                out[name][v] = {c: block(m) for c, m in masks.items()}
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True, help="the cohort's audit.json")
    parser.add_argument("--pairs", type=Path, help="default: the config root's pairs folder")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-unfiltered-chubu", action="store_true",
                        help="read chubu_v1/pairs although chubu_v1/pairs_main exists")  # fmt: skip
    args = parser.parse_args(argv)
    if args.out.exists():
        msg = f"refused: {args.out} exists"
        raise SystemExit(msg)
    if "confirm2025" in str(args.config.resolve()) or "audit_confirm" in args.config.name:
        msg = "refused: an exploration does not read the confirmation cohort"
        raise SystemExit(msg)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = (args.config.parent / config["root"]).resolve()
    pairs = args.pairs or root / "pairs"
    refuse_unfiltered_chubu(pairs, args.allow_unfiltered_chubu)
    cross = read_jsonl_gz(pairs / "cross.jsonl.gz")
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    report: dict[str, Any] = {"pairs": str(pairs), "n_boot": args.n_boot, "raters": {}}
    for name, spec in config["raters"].items():
        threshold = float(audit["raters"][name]["threshold"])
        kept, change, delta = visible_changes(cross, load_rater(spec, root))
        report["raters"][name] = {"threshold": threshold, "damages": len(kept),
                                  **shares(kept, change, delta, threshold, args.n_boot)}  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for name, r in report["raters"].items():
        o = r["overall"]
        print(name, "threshold", round(r["threshold"], 3),
              {c: (o[c]["damages"], round(o[c]["up"]["estimate"], 3), round(o[c]["down"]["estimate"], 3))
               for c in CHANGES})  # fmt: skip
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
