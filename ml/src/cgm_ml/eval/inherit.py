r"""S8: how much of the element record repeats the inspection before (national plan, 0-4).

    cd ml && PYTHONPATH=src:../alg uv run --group dev \\
        python -m cgm_ml.eval.inherit --out ../docs/research/measurements/p1_inherit/fit

Reads the element panel (``cgm_ml.datasets.element_panel``) and uses fit bridges only unless
``--confirmatory`` is given (confirm bridges are read once, after the S8 pre-registration).
Bridges whose key coverage is below ``--min-coverage`` are left out, since their keys may point at
different elements in the two cycles.

On keys with a row in both cycles (not stood in by a code-98 row):

- **grade repeat**: the same grade a-e in both cycles, overall and by the earlier grade;
- **full repeat**: the same grade and the same two grading factors, on keys whose rows carry the
  factors in both cycles;
- **measured repeat**: the same measured numbers in both cycles (NFKC; numbers compared as
  numbers, so "0.20" equals "0.2"; units normalised), on keys with a value in both. Values are
  coarse (crack widths are rounded to 0.1 mm), so each share stands beside its **chance level**:
  the share expected if each earlier value met another key's 2024 value of the same bridge, damage
  type and unit (within such strata of two or more keys; observed shares are also given on those
  strata only).

Shares have 95% bootstrap intervals over bridges. The spread across offices (with at least
``MIN_OFFICE_KEYS`` keys) is given as a sorted list and its range, without office codes: the plan
reports how much offices differ, not which office is which. For measured repeats it is also given
within each damage type (offices with at least ``MIN_OFFICE_KEYS_IN_TYPE`` keys of it), so that a
different mix of damage types across offices cannot explain it. Findings describe how records
repeat or vary, never inspector error.
"""

import argparse
import gzip
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from alg.core.inspection_record.schema import DEGREES
from cgm_ml.datasets.element_panel import NO_DAMAGE_ROW
from cgm_ml.datasets.inspection_pairs import CONFIRM, FIT, ROOT
from cgm_ml.eval.audit import HALVES, half

PANEL = ROOT / "panel" / "elements.jsonl.gz"
MIN_COVERAGE = 0.8
MIN_OFFICE_KEYS = 200
MIN_OFFICE_KEYS_IN_TYPE = 50  # the spread within one damage type, so office mix is not the cause
N_BOOT = 2000
N_BOOT_STRATA = 1000  # the chance level is recomputed in each replicate
N_PERM = 2000
MIN_CLUSTERS_PER_OFFICE = 2
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def measured_value(value: str | None, unit: str | None) -> tuple[tuple[float, ...], str] | None:
    """(numbers, unit) of a measured value, or None when it holds no number."""
    if not value:
        return None
    text = unicodedata.normalize("NFKC", value)
    numbers = tuple(float(n) for n in NUMBER.findall(text))
    if not numbers:
        return None
    u = unicodedata.normalize("NFKC", unit or "").lower().replace(" ", "")
    u = re.sub(r"[×x*･・/、,]+", ",", u)
    return numbers, u


def _both_rows(row: Mapping[str, Any]) -> bool:
    p, c = row.get("previous"), row.get("current")
    return bool(p and c and p["source"] != NO_DAMAGE_ROW and c["source"] != NO_DAMAGE_ROW)


def read_panel(
    path: Path, roles: Iterable[str], min_coverage: float
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Keys with rows in both cycles, on bridges of ``roles`` with enough key coverage."""
    wanted = set(roles)
    kept: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["role"] not in wanted:
                continue
            counts["keys_in_roles"] += 1
            cov = row.get("key_coverage")
            if cov is None or cov < min_coverage:
                counts["keys_low_coverage"] += 1
                continue
            if not _both_rows(row):
                counts["keys_not_in_both"] += 1
                continue
            kept.append(row)
    counts["keys_used"] = len(kept)
    counts["bridges_used"] = len({r["bridge"] for r in kept})
    return kept, counts


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _share(hits: Mapping[str, int], totals: Mapping[str, int], seed: int) -> dict[str, Any]:
    """A share pooled over clusters (bridges, or site units), with a bootstrap interval resampling
    clusters (the key ``bridges`` counts clusters)."""
    bridges = sorted(totals)
    h = np.array([hits.get(b, 0) for b in bridges], dtype=float)
    t = np.array([totals[b] for b in bridges], dtype=float)
    if t.sum() == 0:
        return {"share": None, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(bridges), size=(N_BOOT, len(bridges)))
    boot = h[idx].sum(axis=1) / np.maximum(t[idx].sum(axis=1), 1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"share": round(float(h.sum() / t.sum()), 4), "low": round(float(lo), 4),
            "high": round(float(hi), 4), "n": int(t.sum()), "bridges": len(bridges)}  # fmt: skip


def chance_level(pairs: Sequence[tuple[str, Any, Any]]) -> tuple[float, float, int]:
    """(observed, chance, n) over strata of two or more keys: pairs are (stratum, earlier,
    current); chance is the mean over earlier values of the share of the stratum's *other* keys'
    current values equal to it."""
    strata: dict[str, list[tuple[Any, Any]]] = defaultdict(list)
    for s, earlier, current in pairs:
        strata[s].append((earlier, current))
    observed = chance = 0.0
    n = 0
    for items in strata.values():
        if len(items) < 2:  # noqa: PLR2004
            continue
        currents = Counter(c for _, c in items)
        for earlier, current in items:
            observed += earlier == current
            others = currents[earlier] - (current == earlier)
            chance += others / (len(items) - 1)
            n += 1
    if n == 0:
        return math.nan, math.nan, 0
    return observed / n, chance / n, n


def _office_spread(
    hits: Mapping[str, int], totals: Mapping[str, int], min_keys: int = MIN_OFFICE_KEYS
) -> dict[str, Any]:
    shares = sorted(round(hits.get(o, 0) / t, 4) for o, t in totals.items() if t >= min_keys)
    return {
        "offices": len(shares),
        "sorted_shares": shares,
        "range": round(shares[-1] - shares[0], 4) if shares else None,
    }


def strata_bootstrap(
    pairs_by_cluster: Mapping[str, Sequence[tuple[str, Any, Any]]], n_boot: int, seed: int
) -> dict[str, Any]:
    """Observed and chance shares on the same keys (strata of two or more), their difference and
    its interval from a bootstrap of clusters (a cluster drawn twice keeps its strata apart)."""
    clusters = sorted(pairs_by_cluster)
    observed, chance, n = chance_level([x for c in clusters for x in pairs_by_cluster[c]])
    if n == 0:
        return {"keys_in_strata": 0}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(clusters), len(clusters))
        items = [(f"{s}#{k}", a, b) for k, j in enumerate(pick)
                 for s, a, b in pairs_by_cluster[clusters[j]]]  # fmt: skip
        o, c, m = chance_level(items)
        if m:
            diffs.append(o - c)
    return {"observed_in_strata": round(observed, 4), "chance_in_strata": round(chance, 4),
            "keys_in_strata": n, "difference": round(observed - chance, 4),
            "low": round(float(np.quantile(diffs, 0.025)), 4),
            "high": round(float(np.quantile(diffs, 0.975)), 4), "clusters": len(clusters)}  # fmt: skip


def office_heterogeneity(
    hits: Mapping[str, int], totals: Mapping[str, int], office_of: Mapping[str, str],
    n_perm: int = N_PERM, seed: int = 0, min_clusters: int = MIN_CLUSTERS_PER_OFFICE,
) -> dict[str, Any]:  # fmt: skip
    """Do offices differ in a share beyond what their clusters do? The keys-weighted variance of
    the offices' shares, against office labels permuted between clusters (offices with at least
    ``min_clusters`` clusters; one-sided p = (1 + draws at or above) / (1 + draws))."""
    clusters = [c for c in sorted(totals) if totals[c] > 0]
    n_office = Counter(office_of[c] for c in clusters)
    clusters = [c for c in clusters if n_office[office_of[c]] >= min_clusters]
    if len({office_of[c] for c in clusters}) < 2:  # noqa: PLR2004
        return {"offices": len({office_of[c] for c in clusters})}
    h = np.array([hits.get(c, 0) for c in clusters], dtype=float)
    t = np.array([totals[c] for c in clusters], dtype=float)
    names = sorted({office_of[c] for c in clusters})
    labels = np.array([names.index(office_of[c]) for c in clusters])

    def stat(lab: NDArray[np.int64]) -> float:
        hk = np.bincount(lab, weights=h, minlength=len(names))
        tk = np.bincount(lab, weights=t, minlength=len(names))
        share = hk / tk
        mean = hk.sum() / tk.sum()
        return float(np.sum(tk * (share - mean) ** 2) / tk.sum())

    observed = stat(labels)
    rng = np.random.default_rng(seed)
    draws = [stat(rng.permutation(labels)) for _ in range(n_perm)]
    hk = np.bincount(labels, weights=h, minlength=len(names))
    tk = np.bincount(labels, weights=t, minlength=len(names))
    shares = sorted(round(float(x), 4) for x in hk / tk)
    return {"offices": len(names), "clusters": len(clusters), "sorted_shares": shares,
            "range": round(shares[-1] - shares[0], 4),
            "p_permutation": round((1 + sum(d >= observed for d in draws)) / (1 + n_perm), 5),
            "perm_draws": n_perm}  # fmt: skip


def analyse(  # noqa: C901, PLR0912, PLR0915
    rows: Sequence[Mapping[str, Any]], seed: int = 0, cluster: str = "bridge",
    n_boot_strata: int = N_BOOT_STRATA, n_perm: int = N_PERM,
) -> dict[str, Any]:  # fmt: skip
    """Every quantity of the module docstring. Intervals resample ``cluster`` (bridge or unit)."""
    grade_hit, grade_n = Counter(), Counter()
    by_prev_hit: dict[str, Counter[str]] = defaultdict(Counter)
    by_prev_n: dict[str, Counter[str]] = defaultdict(Counter)
    full_hit, full_n = Counter(), Counter()
    meas_hit, meas_n = Counter(), Counter()
    off = {k: (Counter(), Counter()) for k in ("grade", "full", "measured")}
    meas_pairs: list[tuple[str, Any, Any]] = []
    meas_by_type: dict[str, list[tuple[str, Any, Any]]] = defaultdict(list)
    meas_office_type: dict[str, tuple[Counter[str], Counter[str]]] = defaultdict(
        lambda: (Counter(), Counter())
    )
    pairs_by_cluster: dict[str, list[tuple[str, Any, Any]]] = defaultdict(list)
    multi_by_cluster: dict[str, list[tuple[str, Any, Any]]] = defaultdict(list)
    multi_hit, multi_n = Counter(), Counter()
    cluster_offices: dict[str, Counter[str]] = defaultdict(Counter)
    for r in rows:
        p, c, o = r["previous"], r["current"], r["office"]
        b = str(r[cluster])  # the bootstrap's cluster
        cluster_offices[b][o] += 1
        if p["grade"] in DEGREES and c["grade"] in DEGREES:
            same = p["grade"] == c["grade"]
            grade_hit[b] += same
            grade_n[b] += 1
            by_prev_hit[p["grade"]][b] += same
            by_prev_n[p["grade"]][b] += 1
            off["grade"][0][o] += same
            off["grade"][1][o] += 1
            if p["factor_a"] and p["factor_b"] and c["factor_a"] and c["factor_b"]:
                same_full = same and (p["factor_a"], p["factor_b"]) == (
                    c["factor_a"],
                    c["factor_b"],
                )
                full_hit[b] += same_full
                full_n[b] += 1
                off["full"][0][o] += same_full
                off["full"][1][o] += 1
        mp, mc = measured_value(p["measured"], p["unit"]), measured_value(c["measured"], c["unit"])
        if mp and mc:
            same_m = mp == mc
            meas_hit[b] += same_m
            meas_n[b] += 1
            off["measured"][0][o] += same_m
            off["measured"][1][o] += 1
            stratum = f"{r['bridge']}|{r['damage_code']}|{mc[1]}"
            meas_pairs.append((stratum, mp, mc))
            pairs_by_cluster[b].append((stratum, mp, mc))
            if len(mp[0]) >= 2 and len(mc[0]) >= 2:  # noqa: PLR2004 - dimensions and the like
                multi_by_cluster[b].append((stratum, mp, mc))
                multi_hit[b] += same_m
                multi_n[b] += 1
            kind = r.get("damage_type") or r["damage_code"]
            meas_by_type[kind].append((stratum, mp, mc))
            meas_office_type[kind][0][o] += same_m
            meas_office_type[kind][1][o] += 1
    observed, chance, n_strata = chance_level(meas_pairs)
    by_type = {}
    for t, items in sorted(meas_by_type.items(), key=lambda kv: -len(kv[1])):
        if len(items) < 100:  # noqa: PLR2004
            continue
        o_t, c_t, n_t = chance_level(items)
        by_type[t] = {"keys": len(items), "exact_share": round(sum(a == b for _, a, b in items) / len(items), 4),
                      "observed_in_strata": round(o_t, 4), "chance_in_strata": round(c_t, 4),
                      "keys_in_strata": n_t,
                      "office_spread": _office_spread(*meas_office_type[t], MIN_OFFICE_KEYS_IN_TYPE)}  # fmt: skip
    return {
        "grade_repeat": _share(grade_hit, grade_n, seed),
        "grade_repeat_by_earlier_grade": {
            g: _share(by_prev_hit[g], by_prev_n[g], seed) for g in DEGREES if by_prev_n[g]
        },
        "full_repeat": _share(full_hit, full_n, seed),
        "measured_repeat": {
            **_share(meas_hit, meas_n, seed),
            "observed_in_strata": round(observed, 4) if n_strata else None,
            "chance_in_strata": round(chance, 4) if n_strata else None,
            "keys_in_strata": n_strata,
        },
        "measured_repeat_by_type": by_type,
        "office_spread": {k: _office_spread(h, t) for k, (h, t) in off.items()},
        "cluster": cluster,
        "measured_repeat_vs_chance": strata_bootstrap(pairs_by_cluster, n_boot_strata, seed),
        "multi_number_repeat": {
            **_share(multi_hit, multi_n, seed),
            "vs_chance": strata_bootstrap(multi_by_cluster, n_boot_strata, seed),
        },
        "office_heterogeneity": office_heterogeneity(
            meas_hit,
            meas_n,
            {k: v.most_common(1)[0][0] for k, v in cluster_offices.items()},
            n_perm,
            seed,
        ),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-coverage", type=float, default=MIN_COVERAGE)
    parser.add_argument("--confirmatory", action="store_true", help="read confirm bridges (once)")
    parser.add_argument("--half", choices=HALVES,
                        help="with --confirmatory: only the confirm units of this half of the "
                             "audit's salted split (S8 is confirmed on half B)")  # fmt: skip
    parser.add_argument("--salt", type=Path, default=ROOT / "SALT")
    parser.add_argument("--cluster", choices=["bridge", "unit"], default="bridge",
                        help="what the intervals resample (unit: site units, for the confirmation)")  # fmt: skip
    parser.add_argument("--n-boot-strata", type=int, default=N_BOOT_STRATA)
    parser.add_argument("--n-perm", type=int, default=N_PERM)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.half and not args.confirmatory:
        parser.error("--half applies to the confirm units only (--confirmatory)")
    roles = [CONFIRM] if args.confirmatory else [FIT]
    rows, counts = read_panel(args.panel, roles, args.min_coverage)
    if args.half:
        salt = args.salt.read_text(encoding="utf-8").strip()
        rows = [r for r in rows if half(str(r["unit"]), salt) == args.half]
        counts["keys_used_in_half"] = len(rows)
        counts["bridges_used_in_half"] = len({r["bridge"] for r in rows})
    report = {
        "provenance": {
            "panel_sha256": _sha256(args.panel),
            "module_sha256": _sha256(Path(__file__)),
        },
        "roles": roles,
        "half": args.half,
        "min_coverage": args.min_coverage,
        "counts": dict(sorted(counts.items())),
        **analyse(rows, args.seed, args.cluster, args.n_boot_strata, args.n_perm),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "inherit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
