r"""Audit the change between two inspections' records with one consistent rater (plan P1, S1).

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \\
        python -m cgm_ml.eval.audit --config configs/audit.yaml --out DIR [--confirmatory]

Inspectors change from one inspection to the next; a trained model answers every photograph by the
same standard. A photograph's **visible severity** of a damage is the mean, over the model's answers
(the greedy one and, when given, its 8 samples), of the severity each answer gives *the recorded
damage*: on the type's scale when the answer names the recorded type's family, 0 when it says no
damage or names another family (answers that do not parse, or grade off their type's scale, are left
out). The **visible change** of a damage is its current photograph's visible severity minus its
previous photograph's. Then:

- **noise floor**: two photographs of one damage taken at one inspection with one recorded grade
  (``within``) show the same state, so the difference of their visible severities is the rater's
  photograph-to-photograph noise (reported; its 90th percentile also stratifies the expert sample);
- **cycle offset**: on damages recorded unchanged, the mean of (visible severity - recorded
  severity) on the previous photographs minus the same on the current ones (older cameras or other
  photographers could make a cycle look milder), reported and not subtracted: the AUROC and the
  mean difference below do not move with a constant, and the directions are read off the raw
  change. Photographs and the rater alone cannot tell such an offset from deterioration left
  unrecorded on unchanged records: that share is for the experts' two-phase sample to estimate;
- **visibility of recorded deterioration**: the AUROC of the visible change between damages
  recorded worse and damages recorded unchanged, and the difference of their mean visible changes,
  overall and per damage type (no threshold);
- **repairs as a positive control**: the AUROC of the visible change, downward, between damages
  recorded better (mostly repaired) and unchanged;
- **direction**: per recorded change, the share of damages that look worse minus the share that look
  milder (visible change above or below zero);
- **clusters**: site x type cells with at least ``CLUSTER_MIN`` damages recorded worse, with the
  shares that look worse and milder (a cell recorded worse that looks milder is a documentation
  question for the experts, not a finding);
- **robustness**: the overall quantities again without the site that holds most damages recorded
  worse (ties: the smallest site id).
- **regions** (when the pairs carry an ``area``, as the national S1's do): the quantities per
  region, and ``regions_repairs``: each region with at least ``REGION_MIN_BETTER`` damages recorded
  better (after answers that do not parse are left out) sees repairs when the repair AUROC is above
  ``REGION_AUROC`` and its lower bound above 0.5; supported when every such region does (N-S1-R).
- **office clusters** (when every damage carries an office): the overall, per-type and
  without-the-largest-site quantities again with offices as the bootstrap's clusters (sensitivity).
- **decisions**: H1 (repairs visible, p_above < 0.05) as the prerequisite; H2 (``ひびわれ``), H3
  (without the largest site) and H4 (``腐食``) on worsening, Holm over those that are tested (a type
  with fewer than ``MIN_TYPE`` damages recorded worse is not), at alpha 0.05.

Intervals: site-clustered bootstrap. Only ``confirm`` units are used (the rater was trained on the
fit units' current photographs), split by a salted hash of the site unit into half A (exploration)
and half B (held for a pre-registered test): the run uses half A unless ``--confirmatory``.
``--sample N`` also writes N damages per cell of recorded change (worse / same / better) x visible
change (up / flat / down), drawn in salted order, with every cell's size (two-phase sampling for the
expert check, ``cgm_ml.expert.change_workbook``).
"""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray
from sklearn.metrics import roc_auc_score

from alg.core.inspection_record.schema import Setting, parse_completion
from alg.core.inspection_record.splits import salted_digest, salted_fraction
from alg.core.inspection_record.taxonomy import (
    NO_DAMAGE,
    is_valid_degree,
    normalized_severity,
    same_family,
)
from cgm_ml.datasets.inspection_pairs import CONFIRM, severity
from cgm_ml.eval.sample_select import read_samples
from cgm_ml.eval.score import read_outputs
from cgm_ml.eval.statistics import cluster_weights, holm

Array = NDArray[np.float64]
HALVES = ("A", "B")
FLOOR_QUANTILE = 0.90  # visible change beyond this quantile of the within-inspection noise
MIN_TYPE = 15  # damages recorded worse for a per-type estimate
CLUSTER_MIN = 10  # damages recorded worse for a site x type cell to be listed
REGION_MIN_BETTER = 30  # damages recorded better for a region's repair test (N-S1-R)
REGION_AUROC = 0.70  # a region sees repairs above this AUROC (and a lower bound above 0.5)
ALPHA = 0.05
TESTED_TYPES = {"H2": "ひびわれ", "H4": "腐食"}  # concrete cracking (not 床版ひびわれ), corrosion


def answer_severity(text: str, damage_type: str | None = None) -> float | None:
    """The severity an answer gives. With ``damage_type``, the recorded damage as the answer sees
    it: the answer's grade when it names that type's family, 0 for no damage or another family.
    None when the answer does not parse or grades off its type's scale."""
    out = parse_completion(text, Setting.PM, strict=False).output
    if out is None:
        return None
    if out.damage_type == NO_DAMAGE or out.degree == "a":
        return 0.0
    if damage_type is not None and not (
        out.damage_type == damage_type or same_family(damage_type, out.damage_type)
    ):
        return 0.0
    if not is_valid_degree(out.damage_type, out.degree):
        return None
    return normalized_severity(out.damage_type, out.degree)


def visible_severity(answers: Sequence[str], damage_type: str | None = None) -> float:
    values = [v for v in (answer_severity(a, damage_type) for a in answers) if v is not None]
    return float(np.mean(values)) if values else float("nan")


def half(unit: str, salt: str) -> str:
    return "A" if salted_fraction(salt, "audit-half", unit) < 0.5 else "B"


@dataclass(frozen=True)
class Rater:
    """One model's answers: id -> greedy answer and id -> samples (``prev:<hash>`` and
    ``cur:<record id>`` ids)."""

    greedy: dict[str, str]
    samples: dict[str, list[str]]

    def severity(self, photo_id: str, damage_type: str | None = None) -> float:
        answers = [self.greedy[photo_id]] if photo_id in self.greedy else []
        answers += self.samples.get(photo_id, [])
        return visible_severity(answers, damage_type) if answers else float("nan")


def load_rater(spec: Mapping[str, Any], root: Path) -> Rater:
    """Read the configured outputs; current photographs' files are keyed by record id and get the
    ``cur:`` prefix, previous photographs' files already carry ``prev:`` ids. The first file to
    answer a photograph wins: the previous photographs' runs also answer 500 current photographs
    again (a reproducibility check), and the audit keeps the evaluations' original answers."""
    greedy: dict[str, str] = {}
    samples: dict[str, list[str]] = {}
    for path in spec.get("greedy", []):
        for k, v in read_outputs(root / path).items():
            greedy.setdefault(k if ":" in k else f"cur:{k}", v)
    for path in spec.get("samples", []):
        for k, v in read_samples(root / path).items():
            samples.setdefault(k if ":" in k else f"cur:{k}", v)
    return Rater(greedy, samples)


def first_previous(row: Mapping[str, Any]) -> str:
    return f"prev:{row['previous'][0]['image_hash']}"


def first_current(row: Mapping[str, Any]) -> str:
    return f"cur:{row['current'][0]['record_id']}"


Statistic = Callable[[NDArray[np.int64]], float]


def _bootstrap(
    units: Sequence[str],
    statistic: Statistic,
    n_boot: int,
    seed: int = 0,
    null: float | None = None,
) -> dict[str, float]:
    """Estimate and 95% interval of ``statistic(row indices)`` under a site-clustered bootstrap;
    with ``null``, also ``p_above``: the share of replicates at or below it (one-sided p-value for
    the statistic exceeding ``null``)."""
    names = sorted(set(units))
    pos = {u: i for i, u in enumerate(names)}
    cluster = np.array([pos[u] for u in units])
    weights = cluster_weights(len(names), n_boot, seed)[:, cluster]
    full = statistic(np.arange(len(units)))
    draws = np.array([statistic(np.repeat(np.arange(len(units)), w.astype(int))) for w in weights])
    if np.isnan(draws).all():
        return {"estimate": float(full), "low": float("nan"), "high": float("nan")}
    out = {"estimate": float(full), "low": float(np.nanquantile(draws, 0.025)),
           "high": float(np.nanquantile(draws, 0.975))}  # fmt: skip
    if null is not None:
        out["p_above"] = float(np.mean(draws[~np.isnan(draws)] <= null))
    return out


@dataclass
class Changes:
    """Per damage: recorded change, visible change and site, for the statistics."""

    rows: list[Mapping[str, Any]]
    change: NDArray[np.str_]
    delta: Array  # visible change corrected by the cycle offset
    units: list[str]

    def share(self, mask: NDArray[np.bool_], cond: NDArray[np.bool_]) -> Statistic:
        def f(i: NDArray[np.int64]) -> float:
            c = cond[i]
            return float(mask[i][c].mean()) if c.any() else float("nan")

        return f


def _quantities(ch: Changes, n_boot: int) -> dict[str, Any]:
    worse, same, better = ch.change == "worse", ch.change == "same", ch.change == "better"
    up, down = ch.delta > 0, ch.delta < 0

    def auroc(positive: NDArray[np.bool_], sign: float) -> Statistic:
        def f(i: NDArray[np.int64]) -> float:
            m = positive[i] | same[i]
            y = positive[i][m].astype(int)
            if not 0 < y.sum() < len(y):
                return float("nan")
            return float(roc_auc_score(y, sign * ch.delta[i][m]))

        return f

    def shift(i: NDArray[np.int64]) -> float:
        w, s_ = worse[i], same[i]
        return (
            float(ch.delta[i][w].mean() - ch.delta[i][s_].mean())
            if w.any() and s_.any()
            else float("nan")
        )

    def direction(cond: NDArray[np.bool_]) -> Statistic:
        return lambda i: ch.share(up, cond)(i) - ch.share(down, cond)(i)

    return {
        "damages": len(ch.rows), "counts": dict(Counter(ch.change.tolist())),
        "worsening_auroc": _bootstrap(ch.units, auroc(worse, 1.0), n_boot, null=0.5),
        "worsening_shift": _bootstrap(ch.units, shift, n_boot),
        "repair_auroc": _bootstrap(ch.units, auroc(better, -1.0), n_boot, null=0.5),
        "direction_worse": _bootstrap(ch.units, direction(worse), n_boot),
        "direction_same": _bootstrap(ch.units, direction(same), n_boot),
        "direction_better": _bootstrap(ch.units, direction(better), n_boot),
    }  # fmt: skip


def audit(
    cross: Sequence[Mapping[str, Any]],
    within: Sequence[Mapping[str, Any]],
    rater: Rater,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """The audit's quantities on the given damages (one half of the confirm units)."""
    # the noise floor: one damage, one inspection, one grade, two photographs
    w_diff = []
    for r in within:
        if len(r["current"]) < 2 or not r.get("damage_type"):
            continue
        a = rater.severity(f"cur:{r['current'][0]['record_id']}", r["damage_type"])
        b = rater.severity(f"cur:{r['current'][1]['record_id']}", r["damage_type"])
        if not (np.isnan(a) or np.isnan(b)):
            w_diff.append(abs(a - b))
    w_abs = np.array(w_diff)
    floor = {f"q{q}": float(np.quantile(w_abs, q / 100)) for q in (50, 90, 95, 99)}
    t = float(np.quantile(w_abs, FLOOR_QUANTILE))
    # the visible change of each damage across the two inspections
    kept, prev, cur = [], [], []
    for r in cross:
        p = rater.severity(first_previous(r), r["damage_type"])
        c = rater.severity(first_current(r), r["damage_type"])
        if not (np.isnan(p) or np.isnan(c)):
            kept.append(r)
            prev.append(p)
            cur.append(c)
    p_arr, c_arr = np.array(prev), np.array(cur)
    sev0 = np.array([severity(r["damage_type"], r["g0"]) for r in kept])
    sev1 = np.array([severity(r["damage_type"], r["g1"]) for r in kept])
    change = np.array([r["change"] for r in kept])
    units = [r["unit"] for r in kept]
    same = change == "same"

    def offset(i: NDArray[np.int64]) -> float:
        m = same[i]
        return float(np.mean((p_arr - sev0)[i][m]) - np.mean((c_arr - sev1)[i][m]))

    cycle_offset = _bootstrap(units, offset, n_boot)
    delta = c_arr - p_arr  # raw: see the docstring on the offset
    out: dict[str, Any] = {"within_pairs": len(w_abs), "floor": floor, "threshold": t,
                           "cycle_offset": cycle_offset}  # fmt: skip
    worse_types = [(d, n) for d, n in Counter(
        r["damage_type"] for r, ch in zip(kept, change, strict=True) if ch == "worse"
    ).most_common() if n >= MIN_TYPE]  # fmt: skip
    # robustness: without the site holding most damages recorded worse (ties: the smallest id)
    per_site = Counter(u for u, ch in zip(units, change, strict=True) if ch == "worse")
    largest = min(per_site.items(), key=lambda kv: (-kv[1], kv[0])) if per_site else None

    def subset(idx: Sequence[int], clusters: Sequence[str]) -> Changes:
        return Changes([kept[i] for i in idx], change[idx], delta[idx], [clusters[i] for i in idx])

    def summary(clusters: Sequence[str]) -> dict[str, Any]:
        res: dict[str, Any] = {
            "overall": _quantities(subset(range(len(kept)), clusters), n_boot),
            "by_type": {},
        }
        for damage_type, _ in worse_types:
            idx = [i for i, r in enumerate(kept) if r["damage_type"] == damage_type]
            res["by_type"][damage_type] = _quantities(subset(idx, clusters), n_boot)
        if largest is not None:
            idx = [i for i, u in enumerate(units) if u != largest[0]]
            res["without_largest_site"] = {"site_worse": largest[1],
                                           **_quantities(subset(idx, clusters), n_boot)}  # fmt: skip
        return res

    out.update(summary(units))
    # site x type cells recorded worse
    cells: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, r in enumerate(kept):
        if change[i] == "worse":
            cells[(r["unit"], r["damage_type"])].append(i)
    out["clusters"] = [
        {"site": unit, "damage_type": damage_type, "office": kept[idx[0]]["office"],
         "worse": len(idx), "up": float(np.mean(delta[idx] > 0)),
         "down": float(np.mean(delta[idx] < 0))}
        for (unit, damage_type), idx in sorted(cells.items(), key=lambda kv: -len(kv[1]))
        if len(idx) >= CLUSTER_MIN
    ]  # fmt: skip
    # regions (the national S1)
    areas = sorted({str(r["area"]) for r in kept if r.get("area")})
    if areas:
        out["by_area"] = {
            area: _quantities(subset([i for i, r in enumerate(kept) if r.get("area") == area],
                                     units), n_boot)
            for area in areas
        }  # fmt: skip
        out["regions_repairs"] = region_repairs(out["by_area"])
    # sensitivity: offices as the clusters
    if kept and all(r.get("office") for r in kept):
        out["office_clusters"] = summary([str(r["office"]) for r in kept])
    out["decisions"] = decide(out)
    return out


def region_repairs(by_area: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """N-S1-R: repairs visible in every region with enough damages recorded better."""
    regions = {}
    for area, q in sorted(by_area.items()):
        n = int(q["counts"].get("better", 0))
        r = q["repair_auroc"]
        eligible = n >= REGION_MIN_BETTER
        passes = eligible and r["estimate"] > REGION_AUROC and r["low"] > 0.5  # noqa: PLR2004
        regions[area] = {"better": n, "eligible": eligible, "estimate": r["estimate"],
                         "low": r["low"], "high": r["high"], "passes": bool(passes)}  # fmt: skip
    eligible = [a for a, v in regions.items() if v["eligible"]]
    return {"regions": regions, "eligible": len(eligible),
            "passing": sum(regions[a]["passes"] for a in eligible),
            "supported": bool(eligible) and all(regions[a]["passes"] for a in eligible)}  # fmt: skip


def decide(result: Mapping[str, Any]) -> dict[str, Any]:
    """H1 (prerequisite) and H2-H4 with Holm over the tested ones, from one rater's quantities."""
    h1 = result["overall"]["repair_auroc"]
    out: dict[str, Any] = {"H1": {"estimate": h1["estimate"], "p_above": h1.get("p_above"),
                                  "supported": h1.get("p_above", 1.0) < ALPHA}}  # fmt: skip
    family: dict[str, dict[str, Any]] = {}
    for name, damage_type in TESTED_TYPES.items():
        q = result["by_type"].get(damage_type)
        family[name] = {"damage_type": damage_type, "tested": q is not None}
        if q is not None:
            family[name].update(estimate=q["worsening_auroc"]["estimate"],
                                p_above=q["worsening_auroc"].get("p_above", 1.0))  # fmt: skip
    q = result.get("without_largest_site")
    family["H3"] = {"tested": q is not None}
    if q is not None:
        family["H3"].update(estimate=q["worsening_auroc"]["estimate"],
                            p_above=q["worsening_auroc"].get("p_above", 1.0))  # fmt: skip
    tested = [k for k in ("H2", "H3", "H4") if family[k]["tested"]]
    adjusted = holm([family[k]["p_above"] for k in tested])
    for k, p in zip(tested, adjusted, strict=True):
        family[k].update(p_holm=p, supported=p < ALPHA)
    out.update({k: family[k] for k in ("H2", "H3", "H4")})
    out["interpreted"] = out["H1"]["supported"]  # H2-H4 are read only when H1 holds
    return out


def expert_sample(
    cross: Sequence[Mapping[str, Any]],
    rater: Rater,
    threshold: float,
    per_cell: int,
    salt: str,
) -> dict[str, Any]:
    """Damages for the expert check, ``per_cell`` from each cell of recorded change x visible
    change, in salted order, with every cell's size (for inverse-probability weights)."""
    cells: dict[str, list[Mapping[str, Any]]] = {}
    for r in cross:
        p = rater.severity(first_previous(r), r["damage_type"])
        c = rater.severity(first_current(r), r["damage_type"])
        if np.isnan(p) or np.isnan(c):
            continue
        d = c - p
        visible = "up" if d > threshold else ("down" if d < -threshold else "flat")
        cells.setdefault(f"{r['change']}|{visible}", []).append(r)
    out: dict[str, Any] = {"cells": {}, "damages": []}
    for cell, rows in sorted(cells.items()):
        ordered = sorted(rows, key=lambda r: salted_digest(salt, "expert-sample", r["damage"]))
        chosen = ordered[:per_cell]
        out["cells"][cell] = {"size": len(rows), "sampled": len(chosen)}
        out["damages"] += [{"damage": r["damage"], "cell": cell} for r in chosen]
    return out


def read_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--sample", type=int, default=0, help="damages per cell for the experts")
    parser.add_argument("--confirmatory", action="store_true",
                        help="half B (only once the test is pre-registered)")  # fmt: skip
    parser.add_argument("--pairs", type=Path,
                        help="a pairs folder (cross, within) other than the config root's, e.g. "
                             "the national S1's (cgm_ml.datasets.xroad_pairs)")  # fmt: skip
    parser.add_argument("--all-units", action="store_true",
                        help="every confirm unit, without halves: data never explored (national S1)")  # fmt: skip
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = (args.config.parent / config["root"]).resolve()
    which = "all" if args.all_units else ("B" if args.confirmatory else "A")
    pairs = args.pairs or root / "pairs"
    # the halves and the expert sample need the main dataset's salt; every unit does not
    salt = (
        (root / "SALT").read_text(encoding="utf-8").strip()
        if which != "all" or args.sample
        else ""
    )

    def kept(r: Mapping[str, Any]) -> bool:
        return r["role"] == CONFIRM and (which == "all" or half(r["unit"], salt) == which)

    all_cross = read_jsonl_gz(pairs / "cross.jsonl.gz")
    all_within = read_jsonl_gz(pairs / "within.jsonl.gz")
    if which == "all" and any(r["role"] != CONFIRM for r in [*all_cross, *all_within]):
        msg = "every unit is used (--all-units), but some pairs are not confirm (fit): refused"
        raise SystemExit(msg)
    cross = [r for r in all_cross if kept(r)]
    within = [r for r in all_within if kept(r)]
    report: dict[str, Any] = {"half": which, "pairs": str(pairs), "n_boot": args.n_boot,
                              "raters": {}}  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    for name, spec in config["raters"].items():
        rater = load_rater(spec, root)
        result = audit(cross, within, rater, args.n_boot)
        report["raters"][name] = result
        if args.sample:
            sample = expert_sample(cross, rater, result["threshold"], args.sample, salt)  # fmt: skip
            result["expert_sample_cells"] = sample["cells"]
            (args.out / f"expert_sample_{name}.json").write_text(
                json.dumps(sample, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
            )
        o = result["overall"]
        print(name, "worsening AUROC", round(o["worsening_auroc"]["estimate"], 3),
              "repair AUROC", round(o["repair_auroc"]["estimate"], 3))  # fmt: skip
    (args.out / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                         encoding="utf-8")  # fmt: skip
    print(f"wrote {args.out / 'audit.json'}")


if __name__ == "__main__":
    main()
