r"""How the audit's score treats the rater's answers, and whether the corrosion results depend on it.
Descriptive, after the registered analyses; asked for by the flagship's second simulated review
(2026-12-07, domain M2: an answer naming another type of the recorded type's family, such as coating
deterioration for corrosion, is scored on its own scale, so coating grade e counts as corrosion e).

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \
        python -m cgm_ml.eval.answer_scoring --config configs/audit_confirm.yaml --half all \
        --n-boot 2000 --out ../docs/research/measurements/national_s1_confirm/answer_scoring.json

Each answer of the nine per photograph (greedy and eight samples) falls in one class against the
recorded type: ``same_type``; ``same_family`` (another type of the family, e.g. coating
deterioration for corrosion); ``other_family``; ``no_damage`` (no damage, or grade a); ``unparsed``
(no parse, or a grade off the answered type's scale). Four scores per photograph:

- ``registered``: the audit's (``audit.answer_severity``): same type and same family at the answered
  type's normalised grade, other family and no damage 0, unparsed left out;
- ``family_dropped``: as registered, but answers naming another type of the family left out (so
  the change from ``registered`` is the family's share alone);
- ``same_type_only``: same type at its grade and no damage 0; the other classes left out (missing
  when none is left);
- ``detected_share``: the share of parsed answers that name the recorded type;
- ``grade_if_detected``: the mean grade of the answers that name the recorded type (missing when
  none does).

For corrosion and concrete cracking, on the audit's damage pairs (confirmation; ``--half`` as the
cohort's audit): the composition of the answers by side and recorded grade; per score, the mean
of the current photographs by recorded grade, and the AUROC of the change (current minus previous)
between damages recorded worse and unchanged at the same previous grade in the same region, and
between damages recorded better and unchanged (downward), with van Elteren weights and site units
resampled within regions. For corrosion also the worsening AUROC in Hokkaido and Shikoku, in the
other regions and the difference (other minus focus), as ``audit_strata`` reports it.
"""

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from alg.core.inspection_record.schema import Setting, parse_completion
from alg.core.inspection_record.taxonomy import (
    NO_DAMAGE,
    is_valid_degree,
    normalized_severity,
    same_family,
)
from cgm_ml.datasets.inspection_pairs import CONFIRM, read_jsonl_gz
from cgm_ml.eval.audit import Rater, first_current, first_previous, half, load_rater
from cgm_ml.eval.audit_strata import stratified_auroc
from cgm_ml.eval.region_contrast import stratified_bootstrap

GROUPS = {"corrosion": "腐食", "cracking": "ひびわれ"}
CLASSES = ("same_type", "same_family", "other_family", "no_damage", "unparsed")
SCORES = ("registered", "family_dropped", "same_type_only", "detected_share", "grade_if_detected")
FOCUS = ("北海道", "四国")  # the two regions of the FY2024 exploration (region_contrast.FOCUS)
GRADES = ("a", "b", "c", "d", "e")


def classify_answer(text: str, recorded: str) -> tuple[str, float | None, str | None]:
    """(class, the answer's normalised grade or None, the answered type)."""
    out = parse_completion(text, Setting.PM, strict=False).output
    if out is None:
        return "unparsed", None, None
    if out.damage_type == NO_DAMAGE or out.degree == "a":
        return "no_damage", 0.0, NO_DAMAGE
    if not is_valid_degree(out.damage_type, out.degree):
        return "unparsed", None, out.damage_type
    sev = float(normalized_severity(out.damage_type, out.degree))
    if out.damage_type == recorded:
        return "same_type", sev, out.damage_type
    if same_family(recorded, out.damage_type):
        return "same_family", sev, out.damage_type
    return "other_family", sev, out.damage_type


def photo_scores(
    answers: Sequence[str], recorded: str
) -> tuple[dict[str, float], list[tuple[str, str | None]]]:
    """The four scores of one photograph (NaN when undefined) and each answer's (class, type)."""
    classes = [classify_answer(a, recorded) for a in answers]
    reg, fam, same, det, grade = [], [], [], [], []
    for cls, sev, _ in classes:
        if cls == "unparsed":
            continue
        reg.append(sev if cls in ("same_type", "same_family") else 0.0)
        if cls != "same_family":
            fam.append(sev if cls == "same_type" else 0.0)
        det.append(1.0 if cls == "same_type" else 0.0)
        if cls in ("same_type", "no_damage"):
            same.append(sev if cls == "same_type" else 0.0)
        if cls == "same_type":
            grade.append(sev)
    mean = lambda v: float(np.mean(v)) if v else float("nan")  # noqa: E731
    scores = {"registered": mean(reg), "family_dropped": mean(fam), "same_type_only": mean(same),
              "detected_share": mean(det), "grade_if_detected": mean(grade)}  # fmt: skip
    return scores, [(c, t) for c, _, t in classes]


def _answers(rater: Rater, photo: str) -> list[str]:
    return ([rater.greedy[photo]] if photo in rater.greedy else []) + list(
        rater.samples.get(photo, [])
    )


def group_quantities(rows: Sequence[Mapping[str, Any]], rater: Rater, recorded: str,
                     n_boot: int) -> dict[str, Any]:  # fmt: skip
    composition: dict[str, Counter[str]] = defaultdict(Counter)
    by_region: dict[str, Counter[str]] = defaultdict(Counter)
    family_types: Counter[str] = Counter()
    per_score: dict[str, list[tuple[Mapping[str, Any], float, float]]] = {s: [] for s in SCORES}
    for r in rows:
        if r["damage_type"] != recorded:
            continue
        sides = {}
        for side, photo, grade in (("previous", first_previous(r), r["g0"]),
                                   ("current", first_current(r), r["g1"])):  # fmt: skip
            scores, classes = photo_scores(_answers(rater, photo), recorded)
            sides[side] = scores
            where = "focus" if str(r.get("area")) in FOCUS else "other"
            for cls, typ in classes:
                composition[f"{side}|{grade}"][cls] += 1
                by_region[where][cls] += 1
                if cls == "same_family" and typ:
                    family_types[typ] += 1
        for s in SCORES:
            p, c = sides["previous"][s], sides["current"][s]
            if not (np.isnan(p) or np.isnan(c)):
                per_score[s].append((r, p, c))
    out: dict[str, Any] = {
        "composition": {
            k: {cls: v[cls] for cls in CLASSES} for k, v in sorted(composition.items())
        },
        "same_family_types": dict(family_types.most_common(5)),
        "composition_by_region": {
            k: {cls: v[cls] for cls in CLASSES} for k, v in sorted(by_region.items())
        },
        "scores": {},
    }
    for s, kept in per_score.items():
        if not kept:
            out["scores"][s] = None
            continue
        d = np.array([c - p for _, p, c in kept])
        cur = np.array([c for _, _, c in kept])
        change = np.array([r["change"] for r, _, _ in kept])
        g0 = np.array([str(r["g0"]) for r, _, _ in kept])
        g1 = np.array([str(r["g1"]) for r, _, _ in kept])
        area = [str(r.get("area")) for r, _, _ in kept]
        units = [str(r["unit"]) for r, _, _ in kept]
        strata = np.array([f"{a}|{g}" for a, g in zip(area, g0, strict=True)])
        same = change == "same"

        def est(pos: NDArray[np.bool_], values: NDArray[np.float64]) -> dict[str, Any]:
            f = stratified_auroc(values, pos, same, strata)
            res = stratified_bootstrap(units, area, f, n_boot, null=0.5)
            res["positive"] = int(pos.sum())
            return res

        focus = np.isin(np.array(area), FOCUS)
        regional: dict[str, Any] = {}
        if recorded == GROUPS["corrosion"] and focus.any() and (~focus).any():
            worse = change == "worse"
            f_focus = stratified_auroc(d, worse & focus, same & focus, strata)
            f_other = stratified_auroc(d, worse & ~focus, same & ~focus, strata)
            regional = {
                "focus": stratified_bootstrap(units, area, f_focus, n_boot, null=0.5),
                "other": stratified_bootstrap(units, area, f_other, n_boot, null=0.5),
                "difference": stratified_bootstrap(
                    units, area, lambda i: f_other(i) - f_focus(i), n_boot, null=0.0
                ),
            }
        out["scores"][s] = {
            "pairs": len(kept),
            **({"regions": regional} if regional else {}),
            "mean_current_by_grade": {
                g: round(float(np.mean(cur[g1 == g])), 4) for g in GRADES if (g1 == g).any()
            },  # fmt: skip
            "worse": est(change == "worse", d),
            "repair": est(change == "better", -d),
        }
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--half", choices=("A", "B", "all"), required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = (args.config.parent / config["root"]).resolve()
    salt = (root / "SALT").read_text(encoding="utf-8").strip() if args.half != "all" else ""
    cross = [r for r in read_jsonl_gz((args.pairs or root / "pairs") / "cross.jsonl.gz")
             if r.get("role", CONFIRM) == CONFIRM
             and (args.half == "all" or half(r["unit"], salt) == args.half)]  # fmt: skip
    report: dict[str, Any] = {"config": str(args.config), "half": args.half, "pairs": len(cross),
                              "raters": {}}  # fmt: skip
    for name, spec in config["raters"].items():
        rater = load_rater(spec, root)
        report["raters"][name] = {g: group_quantities(cross, rater, t, args.n_boot)
                                  for g, t in GROUPS.items()}  # fmt: skip
        for g, q in report["raters"][name].items():
            line = {s: (v or {}).get("worse", {}).get("estimate") for s, v in q["scores"].items()}
            print(name, g, {s: round(x, 3) if isinstance(x, float) else x for s, x in line.items()},
                  q["same_family_types"], flush=True)  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
