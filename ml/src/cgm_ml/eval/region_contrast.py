r"""National S1 confirmation: corrosion and cracking within regions, on new bridges.

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \
        python -m cgm_ml.eval.region_contrast --config configs/audit_confirm.yaml \
        --pairs ../data/xroad/photos/confirm2025/pairs \
        --audit ../docs/research/measurements/national_s1_confirm/audit/audit.json \
        --answers ../docs/research/measurements/national_s1_confirm/answers_sha256.json \
        --n-boot 10000 --out ../docs/research/measurements/national_s1_confirm/contrast.json

The exploration after the national S1 (``docs/research/2026-11-30_national_s1_regions_exploration.md``)
found recorded corrosion worsening following the photographs less in Hokkaido and Shikoku than in
the other regions, and cracking worsening following them in every region where it could be
measured. The confirmation pre-registration (``docs/research/2026-11-30_national_s1_confirm_preregistration.md``)
tests both on new bridges. Every AUROC here compares a damage recorded worse with one recorded the
same **in the same region** (the per-region AUROCs with van Elteren's weights
n_worse x n_same / (n_worse + n_same + 1), close to their inverse variances: a region's shift
in visible change, from its cameras or its photographs' age, cancels), from the audit's visible
change (the first previous and the first current photograph's visible severities; damages without
a readable answer are left out). Per rater:

- ``cracking``: of type ひびわれ, over every region (V-H2);
- ``corrosion_other`` and ``corrosion_focus``: of type 腐食, in the regions other than ``FOCUS``
  and in ``FOCUS`` (V-H4 is the first above 0.5);
- ``corrosion_difference``: the first minus the second (V-H3);
- described: each region's AUROC per type (at least ``MIN_TYPE`` recorded worse), the corrosion
  transitions (g0 -> g1) per group, V-H3 without the site holding most corrosion recorded worse,
  V-H3 with offices as the clusters (a damage without an office keeps its site unit; their number
  is reported) and V-H3 with only b -> d among the damages recorded worse.

Intervals: a site-clustered bootstrap stratified by region (each region's sites resampled with
replacement, B = ``--n-boot``, seed 0). One-sided p: the share of replicates at or below 0
(difference) or 0.5.

``decide``: V-H1 is the audit's H1 (repairs visible; the prerequisite); V-H2 to V-H4 under Holm at
0.05, decided only when V-H1 holds and only for the primary rater (``PRIMARY``); a quantity with
fewer than ``MIN_TYPE`` damages recorded worse (per group for V-H3) is not tested. Refuses to run
unless the confirmation pre-registration is final and the answers are those whose sha256 was
committed before the analysis.
"""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray
from sklearn.metrics import roc_auc_score

from alg.core.inspection_record.freeze import check_final
from cgm_ml.datasets.inspection_pairs import read_jsonl_gz
from cgm_ml.eval.audit import ALPHA, MIN_TYPE, Rater, first_current, first_previous, load_rater
from cgm_ml.eval.statistics import holm

FOCUS = ("北海道", "四国")
CORROSION, CRACKING = "腐食", "ひびわれ"
PRIMARY = "E7"
PAIRS_FILES = ("pairs/cross.jsonl.gz", "pairs/within.jsonl.gz")
REPO = Path(__file__).resolve().parents[4]
FINAL = REPO / "docs/research/measurements/national_s1_confirm/final.json"
SELECTION = "data/xroad/confirm2025/selection.json"

Statistic = Any  # a function of row indices (with repeats) -> float


def visible_changes(
    cross: Sequence[Mapping[str, Any]], rater: Rater
) -> tuple[list[Mapping[str, Any]], NDArray[np.str_], NDArray[np.float64]]:
    """The damages with a visible severity on both photographs, their recorded change and the
    visible change (current minus previous), as the audit computes them."""
    kept, delta = [], []
    for r in cross:
        p = rater.severity(first_previous(r), r["damage_type"])
        c = rater.severity(first_current(r), r["damage_type"])
        if not (np.isnan(p) or np.isnan(c)):
            kept.append(r)
            delta.append(c - p)
    return kept, np.array([r["change"] for r in kept]), np.array(delta, dtype=float)


def within_region_auroc(
    change: NDArray[np.str_],
    delta: NDArray[np.float64],
    mask: NDArray[np.bool_],
    region: NDArray[np.str_],
) -> Statistic:
    """AUROC over (worse, same) pairs of one region, within ``mask``: the regions' AUROCs with van
    Elteren's weights n_worse x n_same / (n_worse + n_same + 1) (NaN without any such pair)."""

    def f(i: NDArray[np.int64]) -> float:
        num = den = 0.0
        for r in np.unique(region[i]):
            m = mask[i] & (region[i] == r) & ((change[i] == "worse") | (change[i] == "same"))
            y = change[i][m] == "worse"
            n_worse, n_same = int(y.sum()), int((~y).sum())
            if n_worse and n_same:
                weight = n_worse * n_same / (n_worse + n_same + 1)
                num += weight * float(roc_auc_score(y.astype(int), delta[i][m]))
                den += weight
        return num / den if den else float("nan")

    return f


def stratified_bootstrap(
    clusters: Sequence[str],
    strata: Sequence[str],
    statistic: Statistic,
    n_boot: int,
    seed: int = 0,
    null: float | None = None,
) -> dict[str, float]:
    """Estimate, 95% interval and (with ``null``) one-sided p of ``statistic(row indices)``, each
    stratum's clusters resampled with replacement."""
    rng = np.random.default_rng(seed)
    rows_of: dict[tuple[str, str], list[int]] = defaultdict(list)
    for k, (s, c) in enumerate(zip(strata, clusters, strict=True)):
        rows_of[(s, c)].append(k)
    by_stratum: dict[str, list[list[int]]] = defaultdict(list)
    for (s, _), rows in sorted(rows_of.items()):
        by_stratum[s].append(rows)
    full = statistic(np.arange(len(clusters)))
    draws = []
    for _ in range(n_boot):
        idx: list[int] = []
        for groups in by_stratum.values():
            for g in rng.integers(0, len(groups), len(groups)):
                idx.extend(groups[g])
        draws.append(statistic(np.array(idx, dtype=np.int64)))
    d = np.array(draws, dtype=float)
    finite = d[np.isfinite(d)]
    out = {"estimate": float(full),
           "low": float(np.quantile(finite, 0.025)) if finite.size else float("nan"),
           "high": float(np.quantile(finite, 0.975)) if finite.size else float("nan")}  # fmt: skip
    if null is not None:
        out["p_above"] = float(np.mean(finite <= null)) if finite.size else float("nan")
    return out


def contrast(  # noqa: PLR0914 - one rater's quantities and their descriptions
    cross: Sequence[Mapping[str, Any]], rater: Rater, n_boot: int
) -> dict[str, Any]:
    kept, change, delta = visible_changes(cross, rater)
    units = [str(r["unit"]) for r in kept]
    area = np.array([str(r.get("area")) for r in kept])
    damage_type = np.array([str(r["damage_type"]) for r in kept])
    focus = np.isin(area, FOCUS)
    corrosion, cracking = damage_type == CORROSION, damage_type == CRACKING
    worse = change == "worse"
    regions = list(area)

    def quantities(keep: NDArray[np.bool_], clusters: Sequence[str]) -> dict[str, Any]:
        other_f = within_region_auroc(change, delta, corrosion & ~focus & keep, area)
        focus_f = within_region_auroc(change, delta, corrosion & focus & keep, area)

        def difference(i: NDArray[np.int64]) -> float:
            return other_f(i) - focus_f(i)

        return {
            "corrosion_other": stratified_bootstrap(clusters, regions, other_f, n_boot, null=0.5),
            "corrosion_focus": stratified_bootstrap(clusters, regions, focus_f, n_boot, null=0.5),
            "corrosion_difference": stratified_bootstrap(
                clusters, regions, difference, n_boot, null=0.0
            ),  # fmt: skip
        }

    everyone = np.ones(len(kept), dtype=bool)
    out: dict[str, Any] = {
        "damages": len(kept),
        "worse": {
            "cracking": int((worse & cracking).sum()),
            "corrosion_other": int((worse & corrosion & ~focus).sum()),
            "corrosion_focus": int((worse & corrosion & focus).sum()),
        },  # fmt: skip
        "cracking": stratified_bootstrap(
            units, regions, within_region_auroc(change, delta, cracking, area), n_boot, null=0.5
        ),  # fmt: skip
        **quantities(everyone, units),
    }
    per_site = Counter(u for u, w, c in zip(units, worse, corrosion, strict=True) if w and c)
    if per_site:
        largest = min(per_site.items(), key=lambda kv: (-kv[1], kv[0]))
        keep = np.array([u != largest[0] for u in units])
        out["without_largest_site"] = {"site_worse": largest[1],
                                       **quantities(keep, units)}  # fmt: skip
    if kept:  # offices as the clusters; a damage without an office keeps its site unit
        offices = [str(r.get("office") or f"unit:{r['unit']}") for r in kept]
        out["office_clusters"] = {
            "damages_without_office": sum(not r.get("office") for r in kept),
            **quantities(everyone, offices),
        }
    b_to_d = np.array([r["g0"] == "b" and r["g1"] == "d" for r in kept])
    out["worse_b_to_d_only"] = quantities(~worse | b_to_d, units)
    out["by_region"] = {}
    for region in sorted(set(regions)):
        for name, mask in ((CORROSION, corrosion), (CRACKING, cracking)):
            m = mask & (area == region)
            if int((worse & m).sum()) >= MIN_TYPE:
                out["by_region"].setdefault(region, {})[name] = {
                    "worse": int((worse & m).sum()),
                    **stratified_bootstrap(units, regions,
                                           within_region_auroc(change, delta, m, area),
                                           n_boot, null=0.5),
                }  # fmt: skip
    out["corrosion_transitions"] = {
        group: dict(Counter(f"{r['g0']}>{r['g1']}" for r, c, g in zip(kept, corrosion, focus, strict=True)
                            if c and g == (group == "focus")))
        for group in ("other", "focus")
    }  # fmt: skip
    return out


def finite_p(q: Mapping[str, Any]) -> float:
    """A quantity's one-sided p, or 1 when it is missing or not finite (no finite replicate)."""
    p = q.get("p_above")
    return float(p) if p is not None and math.isfinite(p) else 1.0


def decide(audit_rater: Mapping[str, Any], result: Mapping[str, Any], *, primary: bool
           ) -> dict[str, Any]:  # fmt: skip
    """V-H1 to V-H4 for one rater; only the primary rater's are decisions (E14 is described)."""
    h1 = audit_rater["decisions"]["H1"]
    interpreted = bool(primary and h1["supported"])
    out: dict[str, Any] = {"V-H1": {"estimate": h1["estimate"], "p_above": h1["p_above"],
                                    "supported": bool(h1["supported"]) if primary else None},
                           "primary": primary, "interpreted": interpreted}  # fmt: skip
    w = result["worse"]
    family = {
        "V-H2": (result["cracking"], w["cracking"] >= MIN_TYPE),
        "V-H3": (result["corrosion_difference"],
                 min(w["corrosion_other"], w["corrosion_focus"]) >= MIN_TYPE),
        "V-H4": (result["corrosion_other"], w["corrosion_other"] >= MIN_TYPE),
    }  # fmt: skip
    tested = [k for k, (_, ok) in family.items() if ok]
    adjusted = dict(zip(tested, holm([finite_p(family[k][0]) for k in tested]), strict=True))
    for k, (q, ok) in family.items():
        out[k] = {"estimate": q["estimate"], "p_above": q.get("p_above"), "tested": ok}
        if ok:
            out[k]["p_holm"] = adjusted[k]
            out[k]["supported"] = bool(adjusted[k] < ALPHA) if interpreted else None
    return out


def check_answers(record: Path, root: Path, spec: Mapping[str, Any]) -> None:
    """Refuse unless every answer file the config names, and the pairs (the recorded changes),
    have the sha256 committed before the analysis."""
    committed = json.loads(record.read_text(encoding="utf-8"))
    for files in [*spec.values(), {"greedy": list(PAIRS_FILES)}]:
        for rel in [*files.get("greedy", []), *files.get("samples", [])]:
            digest = hashlib.sha256((root / rel).read_bytes()).hexdigest()
            if committed.get(rel) != digest:
                msg = f"refused: {rel} is not the answer file whose sha256 was committed"
                raise SystemExit(msg)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True, help="the audit's audit.json")
    parser.add_argument("--answers", type=Path, required=True,
                        help="the committed sha256 of the answer files (path -> sha256)")  # fmt: skip
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    config_rel = str(args.config.resolve().relative_to(REPO))
    check_final(FINAL, REPO, [Path(__file__)], data=[SELECTION], files=[config_rel, "ml/uv.lock"])
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = (args.config.parent / config["root"]).resolve()
    if args.pairs.resolve() != root / "pairs":
        msg = f"refused: the pairs must be the config root's ({root / 'pairs'})"
        raise SystemExit(msg)
    check_answers(args.answers, root, config["raters"])
    cross = read_jsonl_gz(args.pairs / "cross.jsonl.gz")
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    ran = (audit.get("half"), audit.get("n_boot"), Path(str(audit.get("pairs"))).resolve(),
           audit.get("config"), audit.get("answers_record_sha256"))  # fmt: skip
    expected = ("all", args.n_boot, args.pairs.resolve(), config_rel,
                hashlib.sha256(args.answers.read_bytes()).hexdigest())  # fmt: skip
    if ran != expected:
        msg = (
            f"refused: {args.audit} is not cgm_ml.eval.confirm_audit's audit of every unit of "
            "these pairs, with this config, these answers and this B"
        )
        raise SystemExit(msg)
    report: dict[str, Any] = {"n_boot": args.n_boot, "focus": list(FOCUS), "raters": {}}
    for name, spec in config["raters"].items():
        result = contrast(cross, load_rater(spec, root), args.n_boot)
        result["decisions"] = decide(audit["raters"][name], result, primary=name == PRIMARY)
        report["raters"][name] = result
        print(name, {k: (round(v["estimate"], 3), v.get("supported"))
                     for k, v in result["decisions"].items() if k.startswith("V-")})  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
