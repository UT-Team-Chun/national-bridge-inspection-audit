r"""Exploration (not pre-registered): bulk site units in the Kanto and Chubu bureau cohorts.

    render_jobs.py script --project ml --node cpu_node --root national/repo --no-secret \
        -- -m cgm_ml.eval.bulk_explore --config configs/audit.yaml --region 関東 \
           --out ../docs/research/measurements/national_s1/explore_bulk_db/kanto.json

The national S1's exploration (``docs/research/2026-11-30_national_s1_regions_exploration.md``,
second addendum of 12/01) found, among the xROAD pairs, site units where nearly every pair was
recorded worse at once, and the AI rater reading their recorded worsening as less visible change
than other units' when damages are pooled. The experts' two-photograph comparison can show bureau
photographs only (Kanto, and Chubu under Kanto's terms), not xROAD ones, so whether such units
exist in the bureau cohorts decides whether experts can look at them at all.

This applies the confirmation addendum's rule unchanged (``bulk_contrast.bulk_units``: a site unit
with at least 5 pairs, any damage type, of which at least 80% were recorded worse; and the rules of
``bulk_contrast.SENSITIVITY``) to each cohort of the bureau pairs (role ``confirm``, role ``fit``, and
both), and describes per rater:

- counts: units, pairs, recorded worsening, bulk units, their pairs, bridges and offices (counted,
  never named), their recorded worsening by damage type;
- ``bulk_contrast.rule_quantities``: the AUROC of other units' against bulk units' worsening within
  damage types (site- and office-clustered bootstraps) and the office test;
- bulk and other units' worsening each against the damages recorded the same (all types, and
  corrosion only), with the site-unit bootstrap.

The region name (``--region``) only labels the rows: ``bulk_contrast`` strata are region x type.
``--unit bridge`` applies the rule to bridges (the bureau site units hold more pairs than the xROAD
ones, which makes an 80% share harder to reach), and ``unit_sizes`` reports the pairs and bridges
per unit. Counts and statistics only; no photograph, memo, bridge or office is named. The modules this reads
(``audit``, ``bulk_contrast``, ``region_contrast``) are pinned by frozen records and are not changed.
"""

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from cgm_ml.datasets.inspection_pairs import CONFIRM, FIT, read_jsonl_gz
from cgm_ml.eval.audit import Rater, load_rater
from cgm_ml.eval.bulk_contrast import SENSITIVITY, bulk_units, rule_quantities
from cgm_ml.eval.region_contrast import (
    CORROSION,
    stratified_bootstrap,
    visible_changes,
    within_region_auroc,
)

COHORTS = ("confirm", "fit", "all")


def cohorts(
    rows: Sequence[Mapping[str, Any]], region: str | None, unit: str = "site"
) -> dict[str, list[dict[str, Any]]]:
    """The pairs of each cohort. With ``region`` every row gets it as its area (the bureau pairs have
    none); without, the rows keep their own (the xROAD pairs). ``unit="bridge"`` makes the bridge
    the unit, for the rule and the bootstrap alike (the site unit stays as ``site_unit``)."""
    tagged = []
    for r in rows:
        row = {**r, "area": region} if region else {**r}
        if "area" not in row:
            msg = "the pairs have no area: give --region"
            raise SystemExit(msg)
        if unit == "bridge":
            row["site_unit"], row["unit"] = row["unit"], str(row["bridge"])
        tagged.append(row)
    return {
        "confirm": [r for r in tagged if r["role"] == CONFIRM],
        "fit": [r for r in tagged if r["role"] == FIT],
        "all": tagged,
    }


def counts(cross: Sequence[Mapping[str, Any]], bulk: set[str]) -> dict[str, Any]:
    """Counts of the cohort and of its bulk units, from the records alone."""
    in_bulk = [r for r in cross if str(r["unit"]) in bulk]
    return {
        "units": len({str(r["unit"]) for r in cross}),
        "pairs": len(cross),
        "worse": sum(r["change"] == "worse" for r in cross),
        "bulk_units": len(bulk),
        "bulk_pairs": len(in_bulk),
        "bulk_bridges": len({str(r["bridge"]) for r in in_bulk}),
        "bulk_offices": len({str(r.get("office")) for r in in_bulk if r.get("office")}),
        "bulk_worse": sum(r["change"] == "worse" for r in in_bulk),
        "bulk_worse_by_type": dict(
            Counter(str(r["damage_type"]) for r in in_bulk if r["change"] == "worse").most_common()
        ),
    }


def unit_sizes(cross: Sequence[Mapping[str, Any]]) -> dict[str, list[float]]:
    """Quartiles and the 90th percentile of the pairs and of the bridges per unit."""
    pairs = Counter(str(r["unit"]) for r in cross)
    bridges: dict[str, set[str]] = {}
    for r in cross:
        bridges.setdefault(str(r["unit"]), set()).add(str(r["bridge"]))
    q = (0.25, 0.5, 0.75, 0.9)
    return {
        "pairs_per_unit": [float(x) for x in np.quantile(list(pairs.values()), q)],
        "bridges_per_unit": [float(x) for x in np.quantile([len(b) for b in bridges.values()], q)],
    }


def describe_cohort(
    cross: Sequence[Mapping[str, Any]], rater: Rater, n_boot: int
) -> dict[str, Any]:
    """One rater's description of one cohort (see the module docstring)."""
    bulk = bulk_units(cross)
    out: dict[str, Any] = {
        **counts(cross, bulk),
        "unit_sizes": unit_sizes(cross),
        "rules": {
            f"{m}+ pairs, {s:.0%}+ worse": counts(cross, bulk_units(cross, m, s))
            for m, s in SENSITIVITY
        },
    }
    kept, change, delta = visible_changes(cross, rater)
    out["damages_readable"] = len(kept)
    if not kept:
        return out
    units = [str(r["unit"]) for r in kept]
    area = np.array([str(r["area"]) for r in kept])
    in_bulk = np.array([str(r["unit"]) in bulk for r in kept])
    same = change == "same"
    corrosion = np.array([r["damage_type"] == CORROSION for r in kept])
    if (in_bulk & (change == "worse")).any():
        out.update(rule_quantities(kept, change, delta, bulk, n_boot))

    def auroc(mask: np.ndarray) -> dict[str, float]:
        f = within_region_auroc(change, delta, mask, area)
        return stratified_bootstrap(units, list(area), f, n_boot, null=0.5)

    out["bulk_worse_vs_same"] = auroc(in_bulk | same)
    out["other_worse_vs_same"] = auroc(~in_bulk | same)
    out["corrosion"] = {
        "bulk_worse_vs_same": auroc(corrosion & (in_bulk | same)),
        "other_worse_vs_same": auroc(corrosion & (~in_bulk | same)),
    }
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--region", help="the label of the rows (e.g. 関東); default: their own")
    parser.add_argument("--unit", choices=("site", "bridge"), default="site",
                        help="the unit the rule groups pairs by (and the bootstrap resamples)")  # fmt: skip
    parser.add_argument("--pairs", type=Path, help="default: the config root's pairs folder")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args(argv)
    if args.out.exists():
        msg = f"refused: {args.out} exists"
        raise SystemExit(msg)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = (args.config.parent / config["root"]).resolve()
    pairs = args.pairs or root / "pairs"
    by_cohort = cohorts(read_jsonl_gz(pairs / "cross.jsonl.gz"), args.region, args.unit)
    report: dict[str, Any] = {"region": args.region, "unit": args.unit, "pairs": str(pairs),
                              "n_boot": args.n_boot,
                              "rule": "bulk_contrast.bulk_units (5+ pairs, 80%+ worse)",
                              "cohorts": {}}  # fmt: skip
    raters = {name: load_rater(spec, root) for name, spec in config["raters"].items()}
    for cohort in COHORTS:
        if not by_cohort[cohort]:
            continue
        report["cohorts"][cohort] = {
            name: describe_cohort(by_cohort[cohort], rater, args.n_boot)
            for name, rater in raters.items()
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for cohort, by_rater in report["cohorts"].items():
        for name, d in by_rater.items():
            keys = ("units", "worse", "bulk_units", "bulk_worse", "damages_readable")
            line = {k: d.get(k) for k in keys}
            # a cohort without answers (Kanto's fit units) has counts only
            for k in ("bulk_auroc", "bulk_worse_vs_same", "other_worse_vs_same"):
                if k in d:
                    line[k] = round(d[k]["estimate"], 3)
            print(cohort, name, line)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
