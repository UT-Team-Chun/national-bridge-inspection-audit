r"""Recorded worsening in bulk site units against worsening elsewhere (power, and the addendum's description).

    render_jobs.py script --project ml --node cpu_node --root national/repo --no-secret \
        -- -m cgm_ml.eval.bulk_contrast power
    cd ml && PYTHONPATH=src:../alg uv run --group analysis \
        python -m cgm_ml.eval.bulk_contrast describe --config configs/audit_confirm.yaml \
        --pairs ../data/xroad/photos/confirm2025/pairs \
        --audit ../docs/research/measurements/national_s1_confirm/audit/audit.json \
        --answers ../docs/research/measurements/national_s1_confirm/answers_sha256.json \
        --n-boot 10000 --out ../docs/research/measurements/national_s1_confirm/bulk.json

After the national S1, an exploration (``docs/research/2026-11-30_national_s1_regions_exploration.md``,
second addendum of 12/01) found site units where nearly every damage was recorded worse at once,
and the AI rater's visible change on their recorded worsening below that of the other units when
damages are pooled, though not consistently across offices. The addendum to the confirmation
(``ADDENDUM``) fixes, before the confirmation cohort's pairs exist, what is reported about such
units on the new bridges; it decides no hypothesis.

- **Bulk unit** (``bulk_units``), from the records alone: a site unit with at least ``MIN_PAIRS``
  pairs (any damage type; with ``damage_type``, pairs of that type only) of which at least
  ``SHARE`` were recorded worse, over every pair of the cohort, with or without a readable answer.
- **Placement** (``placements``): for a damage recorded worse in a bulk unit, in a stratum of region
  x damage type that also holds damages recorded worse in other units, the share of those other
  damages whose visible change (``region_contrast.visible_changes``: first current minus first
  previous photograph) is larger, ties counting one half. 0.5 when the bulk unit's worsening shows
  as much visible change as the other units' in the same region and type.
- **Office test** (``office_test``): the placements averaged per office (a damage without an office
  keeps its unit), and a one-sided one-sample t test of the office means against 0.5
  (df = offices - 1). The office is the replicate: a change of inspection team or contract acts per
  office, and the cohort's units (bridges within 300 m) can split one office's episode into several.
- Described (``contrast_bulk``): the office test, and the stratified AUROC of other units' against
  bulk units' worsening (``bulk_auroc``: per stratum, van Elteren's weights n_rest x n_bulk /
  (n_rest + n_bulk + 1)) with site- and office-clustered bootstraps stratified by region
  (B = ``--n-boot``, seed 0; the share of replicates without a value is reported); the same on
  corrosion only, on b -> d only, on damages whose first previous photograph is at least
  ``SMALL_PREVIOUS`` px on its long side (from the extraction's blocks), and against other units
  with at least ``MIN_PAIRS`` pairs only; the rules of ``SENSITIVITY``; bulk and other units'
  worsening each against the damages recorded the same in the same region; the confirmation's V-H3
  statistic (corrosion, other regions minus Hokkaido and Shikoku, within regions) without the bulk
  units of the all-type rule and of the corrosion-pair rule; counts by region and type.
  ``summarize_bulk`` adds the confirmation's V-H1 and whether the counts reach ``MIN_BULK_UNITS``
  units in ``MIN_BULK_OFFICES`` known offices of at least ``MIN_OFFICE_DAMAGES`` placed damages
  each (units standing in for a missing office do not count) with ``MIN_BULK_WORSE`` placed
  damages in all (below them the office test is reported as too small to read).
- ``power`` (the national S1's FY2024 cohort, E7's answers): the statistic and the office test on
  FY2024 (exploratory: the rule comes from this cohort), and how often the office test would reach
  p < 0.05 when the new bridges hold 3, 5 or 8 offices with bulk units, from the noncentral t at
  FY2024's spread of office means for true means of 0.55 to 0.70. Writes ``POWER_OUT``.

``describe`` refuses unless the addendum is final (its own final record, naming the addendum and
pinning the confirmation's final record), the answers, the pairs and the extraction's blocks
(``BLOCKS``, read for the previous photographs' sizes) have the sha256 committed in the answers
record, the audit is ``cgm_ml.eval.confirm_audit``'s (as ``region_contrast`` checks) and ``--out``
is new.
"""

import argparse
import gzip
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
from scipy import stats
from sklearn.metrics import roc_auc_score

from alg.core.inspection_record.freeze import check_final
from cgm_ml.datasets.inspection_pairs import read_jsonl_gz
from cgm_ml.eval.audit import ALPHA, Rater, load_rater
from cgm_ml.eval.region_contrast import (
    CORROSION,
    FOCUS,
    PRIMARY,
    SELECTION,
    check_answers,
    visible_changes,
    within_region_auroc,
)

MIN_PAIRS = 5
SHARE = 0.8
SENSITIVITY = ((4, 0.75), (6, 0.9))
MIN_BULK_UNITS = 5
MIN_BULK_OFFICES = 3
MIN_BULK_WORSE = 30
MIN_OFFICE_DAMAGES = 5  # an office counts toward MIN_BULK_OFFICES with this many placed damages
SMALL_PREVIOUS = 800  # px, the long side
UNIT_FALLBACK = "unit:"  # a damage without an office keeps its unit, marked so
ZERO_SPREAD = 1e-12
BLOCKS = "blocks.jsonl.gz"  # the extraction's photograph blocks, under the config's root
REPO = Path(__file__).resolve().parents[4]
ADDENDUM = "docs/research/2026-12-01_national_s1_confirm_bulk_addendum.md"
MAIN_FINAL = "docs/research/measurements/national_s1_confirm/final.json"
FINAL_BULK = REPO / "docs/research/measurements/national_s1_confirm_bulk/final.json"
CONFIG = REPO / "ml/configs/audit_national.yaml"
PAIRS = REPO / "data/xroad/photos/registry/pairs"
POWER_OUT = REPO / "docs/research/measurements/national_s1_confirm/bulk_power.json"
N_BOOT = 2000
OFFICE_COUNTS = (3, 5, 8)
TRUE_VALUES = (0.55, 0.60, 0.65, 0.70)

Statistic = Any  # a function of row indices (with repeats) -> float


def bulk_units(
    cross: Sequence[Mapping[str, Any]],
    min_pairs: int = MIN_PAIRS,
    share: float = SHARE,
    damage_type: str | None = None,
) -> set[str]:
    """Site units with at least ``min_pairs`` pairs (of ``damage_type`` when given) of which at
    least ``share`` were recorded worse (records only)."""
    total: dict[str, int] = defaultdict(int)
    worse: dict[str, int] = defaultdict(int)
    for r in cross:
        if damage_type is None or r["damage_type"] == damage_type:
            total[str(r["unit"])] += 1
            worse[str(r["unit"])] += r["change"] == "worse"
    return {u for u, n in total.items() if n >= min_pairs and worse[u] / n >= share}


def bulk_auroc(
    change: NDArray[np.str_],
    delta: NDArray[np.float64],
    in_bulk: NDArray[np.bool_],
    stratum: NDArray[np.str_],
) -> Statistic:
    """Among damages recorded worse: AUROC of the visible change, other units' damages positive
    and bulk units' negative, within strata, van Elteren's weights (NaN without any stratum
    holding both)."""
    worse = change == "worse"

    def f(i: NDArray[np.int64]) -> float:
        i = i[worse[i]]
        s, b, d = stratum[i], in_bulk[i], delta[i]
        num = den = 0.0
        for key in np.unique(s):
            m = s == key
            y = ~b[m]
            n_rest = int(y.sum())
            n_bulk = int(m.sum()) - n_rest
            if n_rest and n_bulk:
                weight = n_rest * n_bulk / (n_rest + n_bulk + 1)
                num += weight * float(roc_auc_score(y.astype(int), d[m]))
                den += weight
        return num / den if den else float("nan")

    return f


def strata_with_both(
    change: NDArray[np.str_], in_bulk: NDArray[np.bool_], stratum: NDArray[np.str_]
) -> list[str]:
    """The strata holding damages recorded worse both in bulk units and elsewhere."""
    worse = change == "worse"
    return sorted(
        str(s)
        for s in np.unique(stratum[worse])
        if (worse & (stratum == s) & in_bulk).any() and (worse & (stratum == s) & ~in_bulk).any()
    )


def placements(
    change: NDArray[np.str_],
    delta: NDArray[np.float64],
    in_bulk: NDArray[np.bool_],
    stratum: NDArray[np.str_],
) -> dict[int, float]:
    """Index -> placement of each bulk-unit damage recorded worse in a stratum that also holds
    other units' worsening: the share of those with a larger visible change (ties one half)."""
    worse = change == "worse"
    out: dict[int, float] = {}
    for key in np.unique(stratum[worse]):
        m = worse & (stratum == key)
        rest = np.sort(delta[m & ~in_bulk])
        if not rest.size:
            continue
        for k in np.flatnonzero(m & in_bulk):
            low = int(np.searchsorted(rest, delta[k], side="left"))
            high = int(np.searchsorted(rest, delta[k], side="right"))
            out[int(k)] = (rest.size - high + 0.5 * (high - low)) / rest.size
    return out


def office_test(
    place: Mapping[int, float], offices: Sequence[str], units: Sequence[str]
) -> dict[str, Any]:
    """The one-sided t test of the office means of the placements against 0.5, with the office
    means themselves (sorted, each with its number of damages; no office is named)."""
    by_office: dict[str, list[float]] = defaultdict(list)
    for k, v in place.items():
        by_office[offices[k]].append(v)
    names = sorted(by_office)
    means = np.array([float(np.mean(by_office[n])) for n in names])
    order = np.argsort(means, kind="stable")
    out: dict[str, Any] = {
        "damages": len(place),
        "units": len({units[k] for k in place}),
        "offices": len(means),
        "known_offices": sum(not n.startswith(UNIT_FALLBACK) for n in names),
        f"known_offices_with_{MIN_OFFICE_DAMAGES}_damages": sum(
            not n.startswith(UNIT_FALLBACK) and len(by_office[n]) >= MIN_OFFICE_DAMAGES
            for n in names
        ),
        "unit_fallbacks": sum(n.startswith(UNIT_FALLBACK) for n in names),
        "office_means": [{"mean": round(float(means[k]), 4), "damages": len(by_office[names[k]])}
                         for k in order],
        "above_half": int((means > 0.5).sum()),
        "mean_of_office_means": float(means.mean()) if means.size else float("nan"),
        "sd_of_office_means": float(means.std(ddof=1)) if means.size > 1 else float("nan"),
        "zero_spread": False,
        "t": float("nan"),
        "p": float("nan"),
    }  # fmt: skip
    if means.size > 1:
        if float(means.std(ddof=1)) < ZERO_SPREAD:
            # every office the same: the t test's limit, p = 0 above 0.5 and 1 otherwise
            out["zero_spread"] = True
            out["p"] = 0.0 if float(means.mean()) > 0.5 else 1.0
        else:
            result = stats.ttest_1samp(means, 0.5, alternative="greater")
            out["t"], out["p"] = float(result.statistic), float(result.pvalue)
    return out


def _bootstrap(
    clusters: Sequence[str],
    strata: Sequence[str],
    statistic: Statistic,
    n_boot: int,
    seed: int = 0,
) -> dict[str, float]:
    """Estimate, 95% interval, one-sided p against 0.5 and the share of replicates without a value,
    each stratum's clusters resampled with replacement (as ``region_contrast.stratified_bootstrap``,
    which does not report that share)."""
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
    return {"estimate": float(full),
            "low": float(np.quantile(finite, 0.025)) if finite.size else float("nan"),
            "high": float(np.quantile(finite, 0.975)) if finite.size else float("nan"),
            "p_above": float(np.mean(finite <= 0.5)) if finite.size else float("nan"),
            "no_value_share": float(1 - finite.size / n_boot)}  # fmt: skip


def _office_of(r: Mapping[str, Any]) -> str:
    return str(r.get("office") or f"{UNIT_FALLBACK}{r['unit']}")


def _arrays(
    kept: Sequence[Mapping[str, Any]], bulk: set[str]
) -> tuple[NDArray[np.str_], NDArray[np.str_], NDArray[np.bool_], list[str], list[str]]:
    area = np.array([str(r.get("area")) for r in kept])
    stratum = np.array([f"{r.get('area')}|{r['damage_type']}" for r in kept])
    in_bulk = np.array([str(r["unit"]) in bulk for r in kept])
    return area, stratum, in_bulk, [str(r["unit"]) for r in kept], [_office_of(r) for r in kept]


def rule_quantities(
    kept: Sequence[Mapping[str, Any]],
    change: NDArray[np.str_],
    delta: NDArray[np.float64],
    bulk: set[str],
    n_boot: int,
) -> dict[str, Any]:
    """The office test and statistic for one rule and one set of damages, with their counts."""
    area, stratum, in_bulk, units, offices = _arrays(kept, bulk)
    worse = change == "worse"
    stat = bulk_auroc(change, delta, in_bulk, stratum)
    return {
        "bulk_units_with_readable_damages": len({u for u, b in zip(units, in_bulk, strict=True) if b}),
        "bulk_bridges": len({str(r["bridge"]) for r, b in zip(kept, in_bulk, strict=True) if b}),
        "worse_in_bulk": int((worse & in_bulk).sum()),
        "worse_elsewhere": int((worse & ~in_bulk).sum()),
        "strata_with_both": strata_with_both(change, in_bulk, stratum),
        "office_test": office_test(placements(change, delta, in_bulk, stratum), offices, units),
        "bulk_auroc": _bootstrap(units, list(area), stat, n_boot),
        "bulk_auroc_office_clusters": _bootstrap(offices, list(area), stat, n_boot),
    }  # fmt: skip


def _subset(
    kept: Sequence[Mapping[str, Any]],
    change: NDArray[np.str_],
    delta: NDArray[np.float64],
    bulk: set[str],
    keep: NDArray[np.bool_],
    n_boot: int,
) -> dict[str, Any]:
    idx = np.flatnonzero(keep)
    return rule_quantities([kept[k] for k in idx], change[idx], delta[idx], bulk, n_boot)


def previous_sizes(blocks: Path) -> dict[str, int]:
    """Image path -> long side in px, from the extraction's photograph blocks."""
    sizes: dict[str, int] = {}
    with gzip.open(blocks, "rt", encoding="utf-8") as f:
        for line in f:
            b = json.loads(line)
            if b.get("image") and b.get("width"):
                sizes[str(b["image"])] = max(int(b["width"]), int(b["height"]))
    return sizes


def contrast_bulk(
    cross: Sequence[Mapping[str, Any]], rater: Rater, n_boot: int, sizes: Mapping[str, int]
) -> dict[str, Any]:
    """One rater's described quantities on the confirmation cohort."""
    bulk = bulk_units(cross)
    kept, change, delta = visible_changes(cross, rater)
    area, _, in_bulk, units, _ = _arrays(kept, bulk)
    regions = list(area)
    worse, same = change == "worse", change == "same"
    corrosion = np.array([r["damage_type"] == CORROSION for r in kept])
    b_to_d = np.array([r["g0"] == "b" and r["g1"] == "d" for r in kept])
    side = np.array([sizes.get(str(r["previous"][0]["photo"]), 0) for r in kept])
    pairs_of = Counter(str(r["unit"]) for r in cross)
    big_unit = np.array([pairs_of[str(r["unit"])] >= MIN_PAIRS for r in kept])
    out: dict[str, Any] = {
        "rule": {"min_pairs": MIN_PAIRS, "share": SHARE},
        "bulk_units_in_cohort": len(bulk),
        "damages": len(kept),
        **rule_quantities(kept, change, delta, bulk, n_boot),
        "corrosion_only": _subset(kept, change, delta, bulk, corrosion, n_boot),
        "worse_b_to_d_only": _subset(kept, change, delta, bulk, ~worse | b_to_d, n_boot),
        f"previous_{SMALL_PREVIOUS}px_or_more": {
            "damages_without_size": int((side == 0).sum()),
            **_subset(kept, change, delta, bulk, side >= SMALL_PREVIOUS, n_boot),
        },
        f"other_units_with_{MIN_PAIRS}_pairs_only": _subset(
            kept, change, delta, bulk, in_bulk | big_unit, n_boot
        ),
        "rules": {
            f"{m}+ pairs, {s:.0%}+ worse": rule_quantities(
                kept, change, delta, bulk_units(cross, m, s), n_boot
            )
            for m, s in SENSITIVITY
        },
    }
    out["bulk_worse_vs_same"] = _bootstrap(
        units, regions, within_region_auroc(change, delta, in_bulk | same, area), n_boot
    )
    out["other_worse_vs_same"] = _bootstrap(
        units, regions, within_region_auroc(change, delta, ~in_bulk | same, area), n_boot
    )
    # the confirmation's V-H3 without bulk units (described, outside its pre-registration): the
    # all-type rule, and the corrosion-pair rule the exploration of 12/01 promised
    focus = np.isin(area, FOCUS)
    corrosion_rule = bulk_units(cross, damage_type=CORROSION)
    out["v_h3_without_bulk_units"] = {}
    for name, units_out in (("all_types_rule", bulk), ("corrosion_pairs_rule", corrosion_rule)):
        keep = np.array([u not in units_out for u in units])
        other_f = within_region_auroc(change, delta, corrosion & ~focus & keep, area)
        focus_f = within_region_auroc(change, delta, corrosion & focus & keep, area)
        out["v_h3_without_bulk_units"][name] = {
            "units_left_out": len(units_out),
            **_difference_bootstrap(units, regions, other_f, focus_f, n_boot),
        }
    out["bulk_offices"] = len({_office_of(r) for r, b in zip(kept, in_bulk, strict=True) if b})
    out["bulk_damages_by_region"] = dict(
        Counter(str(r.get("area")) for r, b in zip(kept, in_bulk, strict=True) if b).most_common()
    )
    out["bulk_worse_by_type"] = dict(
        Counter(
            str(r["damage_type"]) for r, b, w in zip(kept, in_bulk, worse, strict=True) if b and w
        ).most_common()
    )
    return out


def _difference_bootstrap(
    units: Sequence[str], regions: Sequence[str], a: Statistic, b: Statistic, n_boot: int
) -> dict[str, float]:
    """``a - b`` with the stratified bootstrap; p is the share of replicates at or below 0."""
    q = _bootstrap(units, regions, lambda i: a(i) - b(i) + 0.5, n_boot)
    return {"estimate": q["estimate"] - 0.5, "low": q["low"] - 0.5, "high": q["high"] - 0.5,
            "p_above": q["p_above"], "no_value_share": q["no_value_share"]}  # fmt: skip


def summarize_bulk(
    audit_rater: Mapping[str, Any], result: Mapping[str, Any], *, primary: bool
) -> dict[str, Any]:
    """The description's headline for one rater: no hypothesis is decided. The office test is read
    only with enough bulk-unit worsening placed (offices counted among known offices only), and
    only alongside the confirmation's V-H1."""
    h1 = audit_rater["decisions"]["H1"]
    q = result["office_test"]
    enough = (
        q["units"] >= MIN_BULK_UNITS
        and q[f"known_offices_with_{MIN_OFFICE_DAMAGES}_damages"] >= MIN_BULK_OFFICES
        and q["damages"] >= MIN_BULK_WORSE
    )
    p = q["p"] if q.get("p") is not None and math.isfinite(q["p"]) else 1.0
    return {
        "V-H1": {"estimate": h1["estimate"], "p_above": h1["p_above"],
                 "supported": bool(h1["supported"]) if primary else None},
        "primary": primary,
        "office_test": {"offices": q["offices"], "known_offices": q["known_offices"],
                        f"known_offices_with_{MIN_OFFICE_DAMAGES}_damages":
                            q[f"known_offices_with_{MIN_OFFICE_DAMAGES}_damages"],
                        "unit_fallbacks": q["unit_fallbacks"], "above_half": q["above_half"],
                        "office_means": q["office_means"],
                        "mean_of_office_means": q["mean_of_office_means"], "t": q["t"], "p": p,
                        "zero_spread": q["zero_spread"], "units": q["units"],
                        "damages": q["damages"], "enough_to_read": enough},
        "auroc": result["bulk_auroc"]["estimate"],
    }  # fmt: skip


def t_test_power(sd: float, n_offices: int, true_mean: float) -> float:
    """Power of the one-sided one-sample t test at ``ALPHA`` with ``n_offices`` office means of SD
    ``sd`` around ``true_mean`` (the noncentral t)."""
    df = n_offices - 1
    critical = float(stats.t.ppf(1 - ALPHA, df))
    noncentrality = (true_mean - 0.5) / (sd / math.sqrt(n_offices))
    return float(1 - stats.nct.cdf(critical, df, noncentrality))


def power(n_boot: int = N_BOOT) -> dict[str, Any]:
    """The FY2024 cohort's statistic and office test (exploratory), and the decision's power."""
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    root = (CONFIG.parent / config["root"]).resolve()
    cross = read_jsonl_gz(PAIRS / "cross.jsonl.gz")
    bulk = bulk_units(cross)
    kept, change, delta = visible_changes(cross, load_rater(config["raters"]["E7"], root))
    q = rule_quantities(kept, change, delta, bulk, n_boot)
    means = np.array([o["mean"] for o in q["office_test"]["office_means"]], dtype=float)
    return {
        "rule": {"min_pairs": MIN_PAIRS, "share": SHARE},
        "rater": "E7",
        "bulk_units": len(bulk),
        "fy2024_exploratory": q,
        "sd_of_office_means": float(means.std(ddof=1)),
        "share_reaching_p_below_alpha": {
            f"{n} offices": {
                f"true {v:.2f}": round(t_test_power(float(means.std(ddof=1)), n, v), 3)
                for v in TRUE_VALUES
            }
            for n in OFFICE_COUNTS
        },
    }


def describe(args: argparse.Namespace) -> dict[str, Any]:
    """The description on the confirmation cohort, behind the addendum's final record and the
    checks."""
    config_rel = str(args.config.resolve().relative_to(REPO))
    final = check_final(FINAL_BULK, REPO, [Path(__file__)], data=[SELECTION],
                        files=[config_rel, "ml/uv.lock", MAIN_FINAL])  # fmt: skip
    if final.get("preregistration") != ADDENDUM:
        msg = f"refused: {FINAL_BULK} does not make {ADDENDUM} final"
        raise SystemExit(msg)
    if args.out.exists():
        msg = f"refused: {args.out} exists; the description is run once"
        raise SystemExit(msg)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = (args.config.parent / config["root"]).resolve()
    if args.pairs.resolve() != root / "pairs":
        msg = f"refused: the pairs must be the config root's ({root / 'pairs'})"
        raise SystemExit(msg)
    check_answers(args.answers, root, config["raters"])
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
    blocks = root / BLOCKS
    digest = hashlib.sha256(blocks.read_bytes()).hexdigest()
    if json.loads(args.answers.read_text(encoding="utf-8")).get(BLOCKS) != digest:
        msg = f"refused: {blocks} is not the file whose sha256 the answers record holds"
        raise SystemExit(msg)
    cross = read_jsonl_gz(args.pairs / "cross.jsonl.gz")
    sizes = previous_sizes(blocks)
    report: dict[str, Any] = {"n_boot": args.n_boot, "blocks_sha256": digest, "raters": {}}
    for name, spec in config["raters"].items():
        result = contrast_bulk(cross, load_rater(spec, root), args.n_boot, sizes)
        result["summary"] = summarize_bulk(audit["raters"][name], result, primary=name == PRIMARY)
        report["raters"][name] = result
        print(name, result["summary"]["office_test"], flush=True)
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("power", help="the FY2024 cohort's statistic and the office test's reach")
    t = steps.add_parser("describe", help="the description on the confirmation cohort (once)")
    t.add_argument("--config", type=Path, required=True)
    t.add_argument("--pairs", type=Path, required=True)
    t.add_argument("--audit", type=Path, required=True, help="confirm_audit's audit.json")
    t.add_argument("--answers", type=Path, required=True,
                   help="the committed sha256 of the answer and pairs files")  # fmt: skip
    t.add_argument("--n-boot", type=int, default=10_000)
    t.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.step == "power":
        report, out = power(), POWER_OUT
    else:
        report, out = describe(args), args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if args.step == "power":
        print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
