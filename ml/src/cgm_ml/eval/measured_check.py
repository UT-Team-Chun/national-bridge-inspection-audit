r"""Does the rater's visible change follow the crack widths the inspectors measured? Descriptive;
Kanto confirmation units; asked for by the simulated reviewers of the flagship (2026-12-07, D-M1:
a repair is a large change and does not show that the rater can tell one step of progression;
R-M1: no standard independent of the grades).

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \
        python -m cgm_ml.eval.measured_check --config configs/audit.yaml --half all \
        --panel ../data/derived/inspection_vlm/v1/panel/elements.jsonl.gz \
        --out ../docs/research/measurements/p1_audit/measured_check.json

The element panel (``cgm_ml.datasets.element_panel``) holds each key's measured value in both
cycles (定量的取得値 and its unit; for concrete cracking mostly the largest crack width in mm), and
its rows carry the pairs' salted damage id. On the audit's concrete-cracking damage pairs of the
confirmation units with a width in both cycles (``width``: the value's first number, in mm, at
most 5 mm; the values also give lengths and spacings), with the rater's answers as the registered
audit read them:

- counts of the width's change (wider, the same number, narrower) by recorded change;
- within-stratum AUROCs (strata: recorded change x previous grade; van Elteren weights; site
  units resampled) of the visible change for "wider" against "the same number", over all pairs
  and over the pairs recorded unchanged, and for "narrower" against "the same number" (both ways);
- Spearman's rho of the width change with the visible change (site units resampled).

A measured width is the inspector's gauge reading, often copied from the previous report (about
half of Kanto's measured values repeat number for number), so a wider reading marks a change the
inspector measured, finer than the grade's steps.
"""

import argparse
import gzip
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray
from scipy.stats import spearmanr

from cgm_ml.datasets.inspection_pairs import CONFIRM, read_jsonl_gz
from cgm_ml.eval.audit import Rater, first_current, first_previous, half, load_rater
from cgm_ml.eval.audit_strata import stratified_auroc
from cgm_ml.eval.board_check import pair_flags, read_detections
from cgm_ml.eval.inherit import measured_value
from cgm_ml.eval.region_contrast import stratified_bootstrap

CRACKING = "ひびわれ"
MAX_WIDTH_MM = 5.0
CLASSES = ("wider", "same", "narrower")


def width(value: str | None, unit: str | None) -> float | None:
    """The crack width: the value's first number, which the reports write first ("W=0.2", "幅0.2",
    "0.2/500" for width and length, "0.2(L=500)", "w=0.2,間隔0.5m以上"), when the unit begins with
    mm and the number is at most 5 mm (a larger first number is not a width); else None."""
    parsed = measured_value(value, unit)
    if parsed is None:
        return None
    numbers, u = parsed
    if re.split(r"[,\-]", u)[0] != "mm":
        return None
    return numbers[0] if numbers[0] <= MAX_WIDTH_MM else None


def read_widths(path: Path, ids: set[str]) -> dict[str, tuple[float, float]]:
    """Damage id -> (earlier width, later width) for the panel's keys with a width in both cycles."""
    out: dict[str, tuple[float, float]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("damage") not in ids:
                continue
            a, b = r.get("previous") or {}, r.get("current") or {}
            w0, w1 = (
                width(a.get("measured"), a.get("unit")),
                width(b.get("measured"), b.get("unit")),
            )
            if w0 is not None and w1 is not None:
                out[r["damage"]] = (w0, w1)
    return out


def quantities(
    rows: Sequence[Mapping[str, Any]],
    rater: Rater,
    widths: Mapping[str, tuple[float, float]],
    n_boot: int,
) -> dict[str, Any]:
    kept, delta = [], []
    for r in rows:
        if r["damage_type"] != CRACKING or r["damage"] not in widths:
            continue
        p = rater.severity(first_previous(r), r["damage_type"])
        c = rater.severity(first_current(r), r["damage_type"])
        if not (np.isnan(p) or np.isnan(c)):
            kept.append(r)
            delta.append(c - p)
    d = np.array(delta, dtype=float)
    dw = np.array([widths[r["damage"]][1] - widths[r["damage"]][0] for r in kept], dtype=float)
    same_width = np.isclose(dw, 0.0)
    cls = np.where(same_width, "same", np.where(dw > 0, "wider", "narrower"))
    change = np.array([r["change"] for r in kept])
    strata = np.array([f"{c}|{r['g0']}" for c, r in zip(change, kept, strict=True)])
    units = [str(r["unit"]) for r in kept]
    regions = [str(r.get("area")) for r in kept]

    def est(positive: NDArray[np.bool_], control: NDArray[np.bool_]) -> dict[str, Any]:
        f = stratified_auroc(d, positive, control, strata)
        out = stratified_bootstrap(units, regions, f, n_boot, null=0.5)
        out.update(positive=int(positive.sum()), control=int(control.sum()))
        return out

    def rho(i: NDArray[np.int64]) -> float:
        return float(spearmanr(dw[i], d[i]).statistic) if len(i) > 2 else float("nan")  # noqa: PLR2004

    unchanged = change == "same"
    counts = Counter(zip(change.tolist(), cls.tolist(), strict=True))
    return {
        "pairs": len(kept),
        "counts": {f"{c}|{w}": n for (c, w), n in sorted(counts.items())},
        "median_width_change_when_wider": float(np.median(dw[cls == "wider"])) if (cls == "wider").any() else None,
        "wider_vs_same": est(cls == "wider", cls == "same"),
        "wider_vs_same_recorded_unchanged": est((cls == "wider") & unchanged, (cls == "same") & unchanged),
        "narrower_vs_same": est(cls == "narrower", cls == "same"),
        "narrower_vs_same_recorded_unchanged": est((cls == "narrower") & unchanged, (cls == "same") & unchanged),
        "spearman": stratified_bootstrap(units, regions, rho, n_boot),
    }  # fmt: skip


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--half", choices=("A", "B", "all"), required=True)
    parser.add_argument(
        "--marks",
        type=Path,
        action="append",
        default=[],
        help="the marks detections (board_check --kind marks); with them, the same "
        "quantities on the pairs without any mark and without a legible number",
    )
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = (args.config.parent / config["root"]).resolve()
    salt = (root / "SALT").read_text(encoding="utf-8").strip() if args.half != "all" else ""
    cross = [r for r in read_jsonl_gz((args.pairs or root / "pairs") / "cross.jsonl.gz")
             if r["role"] == CONFIRM and (args.half == "all" or half(r["unit"], salt) == args.half)]  # fmt: skip
    widths = read_widths(args.panel, {r["damage"] for r in cross if r["damage_type"] == CRACKING})
    report: dict[str, Any] = {"config": str(args.config), "half": args.half,
                              "cracking_pairs": sum(r["damage_type"] == CRACKING for r in cross),
                              "with_widths": len(widths), "raters": {}}  # fmt: skip
    subsets: list[tuple[str, list[dict[str, Any]]]] = []
    if args.marks:
        labels = read_detections(args.marks, "marks")
        flags, missing = pair_flags(cross, labels, ("any", "number"))
        report["marks"] = {"pairs_without_detection": missing,
                           "cracking_pairs_flagged": {n: int((f & np.array([r["damage_type"] == CRACKING for r in cross])).sum())
                                                      for n, f in flags.items()}}  # fmt: skip
        subsets = [(f"without_{n}", [r for r, k in zip(cross, f, strict=True) if not k])
                   for n, f in flags.items()]  # fmt: skip
    for name, spec in config["raters"].items():
        rater = load_rater(spec, root)
        q = quantities(cross, rater, widths, args.n_boot)
        for label, rows in subsets:
            q[label] = quantities(rows, rater, widths, args.n_boot)
        report["raters"][name] = q
        print(name, q["pairs"], q["counts"], "wider/same", q["wider_vs_same"].get("estimate"),
              "rho", q["spearman"].get("estimate"), flush=True)  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
