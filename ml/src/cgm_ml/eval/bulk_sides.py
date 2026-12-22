r"""Which photograph of a bulk unit's recorded worsening disagrees with its own grade.

    render_jobs.py script --project ml --node cpu_node --root national/repo --no-secret \
        -- -m cgm_ml.eval.bulk_sides explore --config configs/audit_national.yaml \
           --out ../docs/research/measurements/national_s1/explore_bulk_sides/sides_v2.json
    cd ml && PYTHONPATH=src:../alg uv run --group analysis \
        python -m cgm_ml.eval.bulk_sides describe --config configs/audit_confirm.yaml \
        --pairs ../data/xroad/photos/confirm2025/pairs \
        --audit ../docs/research/measurements/national_s1_confirm/audit/audit.json \
        --answers ../docs/research/measurements/national_s1_confirm/answers_sha256.json \
        --n-boot 10000 --out ../docs/research/measurements/national_s1_confirm/sides.json

A damage recorded worse goes from grade g0 at the previous inspection to g1 at the current one. On
the national S1's bulk units (``bulk_contrast.bulk_units``: 5+ pairs, 80%+ recorded worse), the AI
rater sees less change in that worsening than in other units' worsening
(``docs/research/2026-11-30_national_s1_regions_exploration.md``). This asks which photograph
disagrees with its own grade: the previous one (it looks more or less severe than photographs
recorded at g0) or the current one (than photographs recorded at g1). It does not say why.

- **Excess** (``excess``): a first photograph's visible severity minus the mean visible severity of
  the same side's first photographs of the same damage type recorded at the same grade, over damages
  outside bulk units. ``national``: the nation's cell; ``area``: the region's cell when it holds at
  least ``MIN_CELL`` photographs, else the nation's. A cell with fewer than ``MIN_CELL`` photographs
  gives no excess (counted).
- **Groups**: bulk units' worsening, other units' worsening, damages recorded the same, better.
- **Scopes**: every type; corrosion; worsening recorded b -> d only; first previous photographs of
  at least ``SMALL_PREVIOUS`` px (the extraction's blocks; with sizes only); without the office
  holding the most bulk-unit worsening.
- **Quantities** per baseline, scope and side: each group's mean excess (site-unit bootstrap); the
  bulk group's mean and bulk minus other units' worsening, each also with an office bootstrap (a
  damage without an office keeps its unit); every bootstrap stratified by region, B = ``--n-boot``,
  seed 0, with the share of replicates without a value. Also per recorded transition (g0 -> g1) the
  mean excess of each side in both worsening groups (national), the bulk units' office means
  (largest first, unit fallbacks marked, no office named) and bulk minus other units' worsening
  under the rules of ``bulk_contrast.SENSITIVITY``.
- **Position** (``position``, ``classify``): a side is ``above`` when, under both baselines, the
  office-bootstrap interval of bulk minus other units' worsening and that of the bulk group's own
  mean lie above 0 (every type); ``below`` when both lie below 0 under both baselines; otherwise
  ``undecided``. The description's sentence takes one clause per side from it (``CLAUSES``).

``explore`` runs on any cohort except the confirmation's (the national S1's FY2024 pairs, not
pre-registered). ``describe`` is the confirmation cohort's description fixed by the second addendum
(``ADDENDUM``) before that cohort's pairs exist; it decides no hypothesis. It refuses unless the
addendum's final record pins this code, the configuration, the lock file, the confirmation's and the
first addendum's final records and the selection as they are now; the answers, the pairs and the
extraction's blocks have the sha256 of the committed answers record; the audit is
``cgm_ml.eval.confirm_audit``'s on these pairs, answers and B; and ``--out`` is new.
``summarize_sides`` adds the confirmation's V-H1, whether the bulk worsening with an excess on both
sides reaches the first addendum's counts (``bulk_contrast.MIN_BULK_UNITS`` units,
``MIN_BULK_OFFICES`` known offices with ``MIN_OFFICE_DAMAGES`` damages each, ``MIN_BULK_WORSE``
damages), and the sentence: none when the counts are too small or (for the primary rater) V-H1 is
not supported. Counts and statistics only: no photograph, memo, bridge or office is named.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from alg.core.inspection_record.freeze import check_final
from cgm_ml.datasets.inspection_pairs import read_jsonl_gz
from cgm_ml.eval.audit import Rater, first_current, first_previous, load_rater
from cgm_ml.eval.bulk_contrast import (
    BLOCKS,
    MIN_BULK_OFFICES,
    MIN_BULK_UNITS,
    MIN_BULK_WORSE,
    MIN_OFFICE_DAMAGES,
    SENSITIVITY,
    SMALL_PREVIOUS,
    UNIT_FALLBACK,
    bulk_units,
    previous_sizes,
)
from cgm_ml.eval.region_contrast import CORROSION, PRIMARY, SELECTION, check_answers

REPO = Path(__file__).resolve().parents[4]
ADDENDUM = "docs/research/2026-12-02_national_s1_confirm_sides_addendum.md"
FINAL_SIDES = REPO / "docs/research/measurements/national_s1_confirm_sides/final.json"
MAIN_FINAL = "docs/research/measurements/national_s1_confirm/final.json"
BULK_FINAL = "docs/research/measurements/national_s1_confirm_bulk/final.json"
CONFIRM_ROOT = "data/xroad/photos/confirm2025"  # explore refuses it
MIN_CELL = 20
SIDES = ("previous", "current")
BASELINES = ("national", "area")
GROUPS = ("bulk_worse", "other_worse", "same", "better")
# The sentence's clause for each position: the previous side's continues the sentence and the
# current side's closes it; the reference is "photographs recorded at the same previous / current
# grade".
CLAUSES = {
    "previous": {
        "above": "同じ前回の程度と記録された写真より重く見え",
        "below": "同じ前回の程度と記録された写真より軽く見え",
        "undecided": "同じ前回の程度と記録された写真と見分けられず",
    },
    "current": {
        "above": "同じ今回の程度と記録された写真より重く見えた",
        "below": "同じ今回の程度と記録された写真より軽く見えた",
        "undecided": "同じ今回の程度と記録された写真と見分けられなかった",
    },
}


def office_of(r: Mapping[str, Any]) -> str:
    return str(r.get("office") or f"{UNIT_FALLBACK}{r['unit']}")


def severities(
    cross: Sequence[Mapping[str, Any]], rater: Rater
) -> tuple[list[Mapping[str, Any]], NDArray[np.float64], NDArray[np.float64]]:
    """The damages with a visible severity on both first photographs, and the two severities."""
    kept, prev, cur = [], [], []
    for r in cross:
        p = rater.severity(first_previous(r), r["damage_type"])
        c = rater.severity(first_current(r), r["damage_type"])
        if not (np.isnan(p) or np.isnan(c)):
            kept.append(r)
            prev.append(p)
            cur.append(c)
    return kept, np.array(prev, dtype=float), np.array(cur, dtype=float)


def cell_means(
    keys: Sequence[tuple[str, ...]], values: NDArray[np.float64], use: NDArray[np.bool_]
) -> dict[tuple[str, ...], tuple[float, int]]:
    """Key -> (mean, count) of ``values`` over the rows in ``use``."""
    sums: dict[tuple[str, ...], list[float]] = defaultdict(list)
    for k, v, u in zip(keys, values, use, strict=True):
        if u:
            sums[k].append(float(v))
    return {k: (float(np.mean(v)), len(v)) for k, v in sums.items()}


def excess(
    kept: Sequence[Mapping[str, Any]],
    values: NDArray[np.float64],
    grade_field: str,
    reference: NDArray[np.bool_],
    baseline: str,
) -> NDArray[np.float64]:
    """Each photograph's severity minus the mean over the reference damages' photographs of the
    same type recorded at the same grade (``baseline="area"``: the region's cell when it holds
    ``MIN_CELL`` photographs). NaN when no cell used holds ``MIN_CELL`` photographs."""
    national = [(str(r["damage_type"]), str(r[grade_field])) for r in kept]
    by_nation = cell_means(national, values, reference)
    by_area: dict[tuple[str, ...], tuple[float, int]] = {}
    if baseline == "area":
        keys = [(str(r.get("area")), *k) for r, k in zip(kept, national, strict=True)]
        by_area = cell_means(keys, values, reference)
    out = np.full(len(kept), np.nan)
    for i, (r, key) in enumerate(zip(kept, national, strict=True)):
        local = by_area.get((str(r.get("area")), *key))
        whole = by_nation.get(key)
        if local is not None and local[1] >= MIN_CELL:
            out[i] = values[i] - local[0]
        elif whole is not None and whole[1] >= MIN_CELL:
            out[i] = values[i] - whole[0]
    return out


def weights(
    clusters: Sequence[str], strata: Sequence[str], n_boot: int, seed: int = 0
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Each row's cluster index, and the clusters' counts in every replicate (shape n_boot x
    clusters): each stratum's clusters drawn with replacement, as many as it holds."""
    names = sorted(set(zip(strata, clusters, strict=True)))
    index = {name: j for j, name in enumerate(names)}
    row_cluster = np.array([index[(s, c)] for s, c in zip(strata, clusters, strict=True)])
    rng = np.random.default_rng(seed)
    w = np.zeros((n_boot, len(names)), dtype=np.int64)
    by_stratum: dict[str, list[int]] = defaultdict(list)
    for j, (s, _) in enumerate(names):
        by_stratum[s].append(j)
    for s in sorted(by_stratum):
        cols = by_stratum[s]
        w[:, cols] = rng.multinomial(len(cols), np.full(len(cols), 1.0 / len(cols)), size=n_boot)
    return row_cluster, w


def _sums(
    e: NDArray[np.float64], mask: NDArray[np.bool_], row_cluster: NDArray[np.int64], n: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    use = mask & np.isfinite(e)
    total = np.bincount(row_cluster[use], weights=e[use], minlength=n)
    count = np.bincount(row_cluster[use], minlength=n).astype(float)
    return total, count


def _interval(estimate: float, draws: NDArray[np.float64]) -> dict[str, float]:
    finite = draws[np.isfinite(draws)]
    return {
        "estimate": estimate,
        "low": float(np.quantile(finite, 0.025)) if finite.size else float("nan"),
        "high": float(np.quantile(finite, 0.975)) if finite.size else float("nan"),
        "no_value_share": float(1 - finite.size / draws.size) if draws.size else float("nan"),
    }


class Boot:
    """Means of excesses over row masks, and differences of two means, under one clustering."""

    def __init__(self, clusters: Sequence[str], strata: Sequence[str], n_boot: int) -> None:
        self.row_cluster, self.w = weights(clusters, strata, n_boot)
        self.n = self.w.shape[1]

    def _draws(self, e: NDArray[np.float64], mask: NDArray[np.bool_]) -> tuple[float, Any]:
        total, count = _sums(e, mask, self.row_cluster, self.n)
        estimate = float(total.sum() / count.sum()) if count.sum() else float("nan")
        with np.errstate(invalid="ignore", divide="ignore"):
            draws = (self.w @ total) / (self.w @ count)
        return estimate, draws

    def mean(self, e: NDArray[np.float64], mask: NDArray[np.bool_]) -> dict[str, float]:
        return _interval(*self._draws(e, mask))

    def difference(
        self, e: NDArray[np.float64], a: NDArray[np.bool_], b: NDArray[np.bool_]
    ) -> dict[str, float]:
        """mean over ``a`` minus mean over ``b``."""
        ea, da = self._draws(e, a)
        eb, db = self._draws(e, b)
        return _interval(ea - eb, da - db)


def position(q: Mapping[str, float]) -> str:
    low, high = q.get("low", float("nan")), q.get("high", float("nan"))
    if not (np.isfinite(low) and np.isfinite(high)):
        return "undecided"
    return "above" if low > 0 else "below" if high < 0 else "undecided"


def classify(result: Mapping[str, Any], side: str) -> str:
    """``above`` / ``below`` when, under both baselines, bulk minus other units' worsening and the
    bulk group's own mean (office bootstrap, every type) both lie on that side of 0."""
    seen = set()
    for baseline in BASELINES:
        q = result[baseline]["all_types"][side]
        d, own = position(q["bulk_minus_other_worse_office"]), position(q["bulk_worse_office"])
        seen.add(d if d == own else "undecided")
    return seen.pop() if len(seen) == 1 else "undecided"


def _scopes(
    kept: Sequence[Mapping[str, Any]],
    change: NDArray[np.str_],
    in_bulk: NDArray[np.bool_],
    offices: Sequence[str],
    sizes: Mapping[str, int] | None,
) -> dict[str, NDArray[np.bool_]]:
    worse = change == "worse"
    b_to_d = np.array([r["g0"] == "b" and r["g1"] == "d" for r in kept])
    bulk_offices = Counter(o for o, b, w in zip(offices, in_bulk, worse, strict=True) if b and w)
    largest = bulk_offices.most_common(1)[0][0] if bulk_offices else None
    scopes = {
        "all_types": np.ones(len(kept), dtype=bool),
        "corrosion": np.array([r["damage_type"] == CORROSION for r in kept]),
        "worse_b_to_d_only": ~worse | b_to_d,
        "without_largest_bulk_office": np.array([o != largest for o in offices]),
    }
    if sizes is not None:
        side = np.array([sizes.get(str(r["previous"][0].get("photo")), 0) for r in kept])
        scopes[f"previous_{SMALL_PREVIOUS}px_or_more"] = side >= SMALL_PREVIOUS
    return scopes


def describe(
    cross: Sequence[Mapping[str, Any]],
    rater: Rater,
    n_boot: int,
    sizes: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """One rater's description (see the module docstring)."""
    bulk = bulk_units(cross)
    kept, prev, cur = severities(cross, rater)
    change = np.array([r["change"] for r in kept])
    in_bulk = np.array([str(r["unit"]) in bulk for r in kept])
    units = [str(r["unit"]) for r in kept]
    areas = [str(r.get("area")) for r in kept]
    offices = [office_of(r) for r in kept]
    worse = change == "worse"
    groups = {"bulk_worse": in_bulk & worse, "other_worse": ~in_bulk & worse,
              "same": change == "same", "better": change == "better"}  # fmt: skip
    by_site, by_office = Boot(units, areas, n_boot), Boot(offices, areas, n_boot)
    scopes = _scopes(kept, change, in_bulk, offices, sizes)
    out: dict[str, Any] = {
        "bulk_units": len(bulk),
        "damages_readable": len(kept),
        "group_sizes": {g: int(m.sum()) for g, m in groups.items()},
        "scope_sizes": {
            s: {g: int((m & keep).sum()) for g, m in groups.items()} for s, keep in scopes.items()
        },  # fmt: skip
        "bulk_worse_transitions": dict(
            Counter(
                f"{r['g0']}->{r['g1']}"
                for r, m in zip(kept, groups["bulk_worse"], strict=True)
                if m
            ).most_common()
        ),  # fmt: skip
    }
    e = {b: {"previous": excess(kept, prev, "g0", ~in_bulk, b),
             "current": excess(kept, cur, "g1", ~in_bulk, b)} for b in BASELINES}  # fmt: skip
    # both sides are averaged over the same damages: those with an excess on both sides
    both = {b: np.isfinite(e[b]["previous"]) & np.isfinite(e[b]["current"]) for b in BASELINES}
    for baseline in BASELINES:
        on = both[baseline]
        part: dict[str, Any] = {
            "without_baseline": {s: int(np.isnan(v).sum()) for s, v in e[baseline].items()},
            "damages_with_both": {g: int((m & on).sum()) for g, m in groups.items()},
        }
        for scope, keep in scopes.items():
            block: dict[str, Any] = {}
            for side in SIDES:
                x = e[baseline][side]
                q = {g: by_site.mean(x, m & keep & on) for g, m in groups.items()}
                bulk_m = groups["bulk_worse"] & keep & on
                other_m = groups["other_worse"] & keep & on
                q["bulk_minus_other_worse"] = by_site.difference(x, bulk_m, other_m)
                q["bulk_worse_office"] = by_office.mean(x, bulk_m)
                q["bulk_minus_other_worse_office"] = by_office.difference(x, bulk_m, other_m)
                block[side] = q
            part[scope] = block
        out[baseline] = part
    on = both["national"]
    out["transitions"] = _transitions(kept, groups, e["national"], on)
    out["bulk_worse_office_means"] = _office_means(kept, groups["bulk_worse"] & on, offices,
                                                   e["national"])  # fmt: skip
    out["rules"] = _rules(cross, kept, prev, cur, worse, by_office)
    # the damages left out for want of a reference (e.g. recorded a, no damage, before): their
    # count and their photographs' raw visible severity
    out["without_both_excesses"] = {
        g: {"damages": int((groups[g] & ~on).sum()),
            "previous_visible_severity": _mean(prev, groups[g] & ~on),
            "current_visible_severity": _mean(cur, groups[g] & ~on)}
        for g in ("bulk_worse", "other_worse")
    }  # fmt: skip
    readable = [r for r, m, k in zip(kept, groups["bulk_worse"], on, strict=True) if m and k]
    known = Counter(str(r["office"]) for r in readable if r.get("office"))
    out["reading_counts"] = {
        "units": len({str(r["unit"]) for r in readable}),
        "known_offices": len(known),
        f"known_offices_with_{MIN_OFFICE_DAMAGES}_damages": sum(
            n >= MIN_OFFICE_DAMAGES for n in known.values()
        ),
        "damages": len(readable),
    }
    out["position"] = {side: classify(out, side) for side in SIDES}
    return out


def _mean(values: NDArray[np.float64], mask: NDArray[np.bool_]) -> float:
    v = values[mask & np.isfinite(values)]
    return float(v.mean()) if v.size else float("nan")


def _transitions(
    kept: Sequence[Mapping[str, Any]],
    groups: Mapping[str, NDArray[np.bool_]],
    e: Mapping[str, NDArray[np.float64]],
    on: NDArray[np.bool_],
) -> dict[str, Any]:
    """Per recorded transition, both worsening groups' counts (all, and with both excesses) and
    the mean excess of each side over the damages with both."""
    out: dict[str, Any] = {}
    for g in ("bulk_worse", "other_worse"):
        rows: dict[str, list[int]] = defaultdict(list)
        for k in np.flatnonzero(groups[g]):
            rows[f"{kept[k]['g0']}->{kept[k]['g1']}"].append(int(k))
        out[g] = {}
        for t, ks in sorted(rows.items(), key=lambda kv: -len(kv[1])):
            idx = np.array(ks)
            mask = np.zeros(len(kept), dtype=bool)
            mask[idx] = True
            mask &= on
            out[g][t] = {"damages": len(ks), "with_both": int(mask.sum()),
                         **{s: _mean(e[s], mask) for s in SIDES}}  # fmt: skip
    return out


def _office_means(
    kept: Sequence[Mapping[str, Any]],
    bulk_worse: NDArray[np.bool_],
    offices: Sequence[str],
    e: Mapping[str, NDArray[np.float64]],
) -> list[dict[str, Any]]:
    """The bulk units' offices (largest first; no office is named), with unit fallbacks marked."""
    by_office: dict[str, list[int]] = defaultdict(list)
    for k in np.flatnonzero(bulk_worse):
        by_office[offices[k]].append(int(k))
    means = []
    for office, ks in by_office.items():
        entry: dict[str, Any] = {
            "damages": len(ks),
            "unit_fallback": office.startswith(UNIT_FALLBACK),
        }
        for s in SIDES:
            v = e[s][ks]
            entry[s] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
        means.append(entry)
    return sorted(means, key=lambda d: -d["damages"])


def _rules(
    cross: Sequence[Mapping[str, Any]],
    kept: Sequence[Mapping[str, Any]],
    prev: NDArray[np.float64],
    cur: NDArray[np.float64],
    worse: NDArray[np.bool_],
    by_office: Boot,
) -> dict[str, Any]:
    """Bulk minus other units' worsening (national, every type, office bootstrap) under the
    sensitivity rules; each rule's own bulk units leave the reference cells."""
    out: dict[str, Any] = {}
    for m, s in SENSITIVITY:
        bulk = bulk_units(cross, m, s)
        in_bulk = np.array([str(r["unit"]) in bulk for r in kept])
        entry: dict[str, Any] = {
            "bulk_units": len(bulk),
            "bulk_worse": int((in_bulk & worse).sum()),
        }
        x = {"previous": excess(kept, prev, "g0", ~in_bulk, "national"),
             "current": excess(kept, cur, "g1", ~in_bulk, "national")}  # fmt: skip
        on = np.isfinite(x["previous"]) & np.isfinite(x["current"])
        for side in SIDES:
            entry[side] = by_office.difference(
                x[side], in_bulk & worse & on, ~in_bulk & worse & on
            )
        out[f"{m}+ pairs, {s:.0%}+ worse"] = entry
    return out


def summarize_sides(
    audit_rater: Mapping[str, Any],
    result: Mapping[str, Any],
    *,
    primary: bool,
    primary_supported: bool,
) -> dict[str, Any]:
    """One rater's headline: no hypothesis is decided. The sentence is written only with enough
    bulk-unit worsening (the first addendum's counts) and when the primary rater's V-H1 is
    supported (for both raters)."""
    h1 = audit_rater["decisions"]["H1"]
    c = result["reading_counts"]
    enough = (
        c["units"] >= MIN_BULK_UNITS
        and c[f"known_offices_with_{MIN_OFFICE_DAMAGES}_damages"] >= MIN_BULK_OFFICES
        and c["damages"] >= MIN_BULK_WORSE
    )
    supported = bool(h1["supported"])
    q = result["national"]["all_types"]
    read = enough and primary_supported
    pos = result["position"]
    return {
        "V-H1": {
            "estimate": h1["estimate"],
            "p_above": h1["p_above"],
            "supported": supported if primary else None,
        },  # fmt: skip
        "primary": primary,
        "reading_counts": c,
        "enough_to_read": enough,
        "read": read,
        "position": dict(result["position"]),
        "sentence": (
            f"前回の写真は、{CLAUSES['previous'][pos['previous']]}、"
            f"今回の写真は、{CLAUSES['current'][pos['current']]}。"
            if read
            else None
        ),
        "bulk_worse_office": {side: q[side]["bulk_worse_office"] for side in SIDES},
        "bulk_minus_other_worse_office": {
            side: q[side]["bulk_minus_other_worse_office"] for side in SIDES
        },
        "other_worse": {side: q[side]["other_worse"] for side in SIDES},
    }


def _sizes_if_any(root: Path) -> dict[str, int] | None:
    blocks = root / BLOCKS
    return previous_sizes(blocks) if blocks.is_file() else None


def explore(args: argparse.Namespace) -> dict[str, Any]:
    """Any cohort but the confirmation's, without checks (exploration)."""
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = (args.config.parent / config["root"]).resolve()
    pairs = (args.pairs or root / "pairs").resolve()
    if CONFIRM_ROOT in str(root) or CONFIRM_ROOT in str(pairs):
        msg = "refused: explore never reads the confirmation cohort (use describe)"
        raise SystemExit(msg)
    cross = read_jsonl_gz(pairs / "cross.jsonl.gz")
    sizes = _sizes_if_any(root)
    report: dict[str, Any] = {"pairs": str(pairs), "n_boot": args.n_boot, "min_cell": MIN_CELL,
                              "sizes": sizes is not None, "raters": {}}  # fmt: skip
    for name, spec in config["raters"].items():
        report["raters"][name] = describe(cross, load_rater(spec, root), args.n_boot, sizes)
    return report


def describe_confirm(args: argparse.Namespace) -> dict[str, Any]:
    """The description on the confirmation cohort, behind the addendum's final record and the
    checks (see the module docstring)."""
    config_rel = str(args.config.resolve().relative_to(REPO))
    final = check_final(FINAL_SIDES, REPO, [Path(__file__)], data=[SELECTION],
                        files=[config_rel, "ml/uv.lock", MAIN_FINAL, BULK_FINAL])  # fmt: skip
    if final.get("preregistration") != ADDENDUM:
        msg = f"refused: {FINAL_SIDES} does not make {ADDENDUM} final"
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
    report: dict[str, Any] = {"n_boot": args.n_boot, "min_cell": MIN_CELL,
                              "blocks_sha256": digest, "raters": {}}  # fmt: skip
    primary_supported = bool(audit["raters"][PRIMARY]["decisions"]["H1"]["supported"])
    for name, spec in config["raters"].items():
        result = describe(cross, load_rater(spec, root), args.n_boot, sizes)
        result["summary"] = summarize_sides(audit["raters"][name], result,
                                            primary=name == PRIMARY,
                                            primary_supported=primary_supported)  # fmt: skip
        report["raters"][name] = result
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)
    e = steps.add_parser("explore", help="any cohort but the confirmation's (exploration)")
    e.add_argument("--config", type=Path, required=True)
    e.add_argument("--pairs", type=Path, help="default: the config root's pairs folder")
    e.add_argument("--n-boot", type=int, default=2000)
    e.add_argument("--out", type=Path, required=True)
    d = steps.add_parser("describe", help="the confirmation cohort, once, behind the addendum")
    d.add_argument("--config", type=Path, required=True)
    d.add_argument("--pairs", type=Path, required=True)
    d.add_argument("--audit", type=Path, required=True, help="confirm_audit's audit.json")
    d.add_argument("--answers", type=Path, required=True,
                   help="the committed sha256 of the answer, pairs and blocks files")  # fmt: skip
    d.add_argument("--n-boot", type=int, default=10_000)
    d.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        msg = f"refused: {args.out} exists; it is written once"
        raise SystemExit(msg)
    report = explore(args) if args.step == "explore" else describe_confirm(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for name, d in report["raters"].items():
        for side in SIDES:
            q = d["national"]["all_types"][side]
            print(name, side, d["position"][side],
                  {g: round(q[g]["estimate"], 3) for g in
                   ("bulk_worse", "other_worse", "same", "bulk_minus_other_worse_office")})  # fmt: skip
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
