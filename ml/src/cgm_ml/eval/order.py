r"""S6: a deterioration clock learned from time order alone, and checks that it is not a camera
clock (national plan, 0-2).

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \\
        python -m cgm_ml.eval.order --pairs ORDER/pairs.jsonl.gz --embeddings EMB \\
        --out ../docs/research/measurements/p1_order/fit

The clock is a linear score s(photo) = w . phi(photo) on frozen image features (``EMB/<t>.npz``
from ``cgm_ml.infer.embed`` with ``--transform t``; SigLIP 2). ``w`` is the bias-free logistic
regression of "which photograph is later" on the feature difference of every cross pair, in both
orders (the pairs' weights; no grade, no damage type). Folds are the pairs' (whole site units): a
photograph's score comes from the model that did not see its unit. Fit units only, unless
``--confirmatory`` (confirm units are read once, after the S6 pre-registration).

Reported per variant (transform x regularisation ``C``):

- **order**: P(later scored higher) on cross pairs, by recorded change (weighted);
- **repairs**: AUROC of the score falling, repaired vs unchanged (first pair of each damage);
- **worse**: AUROC of the score rising, recorded worse vs unchanged;
- **memo**: AUROC of the score rising, memo "progressed" vs "no change", grade unchanged;
- **diffday**: P(later scored higher) on pairs taken days apart in one inspection (true order,
  no change of camera era: a clock should not order them);
- **noise**: SD of the score difference on same-day pairs, against the mean absolute difference
  on cross pairs;
- **era share**: (accuracy on mismatched pairs - 0.5) / (accuracy on matched pairs - 0.5), near 1
  for a camera clock;
- **degrade swap** (variants on ``eq``): accuracy on unchanged pairs when the later photograph is
  replaced by its degraded copy (``eqd``), and when the earlier one is;
- **era probe**: AUROC of a single-photograph classifier (later vs earlier cycle; logistic with an
  intercept) across the folds: how easily the cycle can be read from one photograph;
- **severity**: within each bridge with at least ``MIN_BRIDGE_PHOTOS`` current photographs and two
  or more severities, the Spearman correlation of the score with the recorded severity (one
  camera era: a clock of deterioration should rank the damages).

The fit-stage gates of the plan (repairs >= 0.58, worse >= 0.53, diffday 0.42-0.58, degrade swap
moving accuracy by <= 0.05) are flagged per variant. Intervals: site-clustered bootstrap.
"""

import argparse
import gzip
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from cgm_ml.datasets.inspection_pairs import CONFIRM, FIT, severity
from cgm_ml.datasets.order_pairs import FOLDS

Array = NDArray[np.float64]
TRANSFORMS = ("raw", "eq")
CS = (0.01, 0.1, 1.0)  # repaired pairs act as label noise: weak regularisation overfits them
N_BOOT = 1000
MIN_BRIDGE_PHOTOS = 10
GATES = {"repairs": 0.58, "worse": 0.53, "diffday": (0.42, 0.58), "degrade": 0.05}


def load_embeddings(path: Path) -> tuple[dict[str, int], Array]:
    data = np.load(path)
    ids = [str(i) for i in data["ids"]]
    return {pid: i for i, pid in enumerate(ids)}, data["feats"].astype(np.float32)


def read_pairs(path: Path, roles: Sequence[str]) -> list[dict[str, Any]]:
    wanted = set(roles)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [p for p in (json.loads(line) for line in f) if p["role"] in wanted]


def photo_folds(pairs: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Each photograph's fold (its unit's; a mismatch partner is in the same fold)."""
    out: dict[str, int] = {}
    for p in pairs:
        for side in ("earlier", "later"):
            out.setdefault(p[side], p["fold"])
    return out


def fit_clocks(
    pairs: Sequence[Mapping[str, Any]],
    index: Mapping[str, int],
    feats: Array,
    c: float,
    k: int = FOLDS,
) -> dict[int, Array]:
    """One weight vector per held-out fold, trained on the other folds' cross pairs."""
    cross = [p for p in pairs if p["set"] == "cross"]
    weights = {}
    for fold in range(k):
        train = [p for p in cross if p["fold"] != fold]
        if not train:
            continue
        d = np.array([feats[index[p["later"]]] - feats[index[p["earlier"]]] for p in train])
        w = np.array([p["weight"] for p in train])
        x = np.vstack([d, -d])
        y = np.concatenate([np.ones(len(d)), np.zeros(len(d))])
        model = LogisticRegression(C=c, fit_intercept=False, max_iter=2000)
        model.fit(x, y, sample_weight=np.concatenate([w, w]))
        weights[fold] = model.coef_[0].astype(np.float64)
    return weights


def scores(
    folds: Mapping[str, int], index: Mapping[str, int], feats: Array, clocks: Mapping[int, Array]
) -> dict[str, float]:
    """Each photograph's score from the clock of its own fold."""
    return {pid: float(feats[index[pid]] @ clocks[f]) for pid, f in folds.items() if f in clocks}


def _acc(diff: Array, weight: Array) -> float:
    if not len(diff) or weight.sum() == 0:
        return math.nan
    hits = (diff > 0) + 0.5 * (diff == 0)
    return float((hits * weight).sum() / weight.sum())


def _auroc(y: Array, x: Array, weight: Array | None = None) -> float:
    if len(set(y.tolist())) < 2:  # noqa: PLR2004
        return math.nan
    return float(roc_auc_score(y, x, sample_weight=weight))


class Metrics:
    """The quantities of the module docstring for one set of photograph scores; ``unit_w`` maps a
    site unit to its bootstrap copies (None: the point estimate)."""

    def __init__(self, pairs: Sequence[Mapping[str, Any]], s: Mapping[str, float]) -> None:
        self.pairs = [p for p in pairs if p["earlier"] in s and p["later"] in s]
        self.s = s

    def _d(self, items: Sequence[Mapping[str, Any]]) -> Array:
        return np.array([self.s[p["later"]] - self.s[p["earlier"]] for p in items])

    def compute(self, unit_w: Mapping[str, float] | None = None) -> dict[str, float]:
        def w(items: Sequence[Mapping[str, Any]], base: str | None = "weight") -> Array:
            return np.array([(p[base] if base else 1.0) * (unit_w.get(p["unit"], 0.0)
                             if unit_w is not None else 1.0) for p in items])  # fmt: skip

        by = defaultdict(list)
        for p in self.pairs:
            by[p["set"]].append(p)
        cross = by["cross"]
        first = [p for p in cross if p["first"]]
        unchanged = [p for p in first if p["change"] == "same" and not p["repaired"]]
        repaired = [p for p in first if p["repaired"] and p["change"] != "worse"]
        worse = [p for p in first if p["change"] == "worse"]
        memo = [p for p in first if p["change"] == "same" and p["progression"] in
                ("progressed", "no_change")]  # fmt: skip
        out: dict[str, float] = {}
        for change in ("same", "worse", "better"):
            items = [p for p in cross if p["change"] == change]
            out[f"order_{change}"] = _acc(self._d(items), w(items))
        rep = repaired + unchanged
        out["repairs"] = _auroc(np.array([1.0] * len(repaired) + [0.0] * len(unchanged)),
                                -self._d(rep), w(rep, None))  # fmt: skip
        wor = worse + unchanged
        out["worse"] = _auroc(np.array([1.0] * len(worse) + [0.0] * len(unchanged)),
                              self._d(wor), w(wor, None))  # fmt: skip
        out["memo"] = _auroc(np.array([float(p["progression"] == "progressed") for p in memo]),
                             self._d(memo), w(memo, None))  # fmt: skip
        out["diffday"] = _acc(self._d(by["diffday"]), w(by["diffday"]))
        matched = _acc(self._d(first), w(first, None))
        mismatch = _acc(self._d(by["mismatch"]), w(by["mismatch"]))
        out["order_matched"] = matched
        out["order_mismatch"] = mismatch
        out["era_share"] = (
            (mismatch - 0.5) / (matched - 0.5) if abs(matched - 0.5) > 1e-9 else math.nan
        )
        same = self._d(by["sameday"])
        ws = w(by["sameday"])
        if len(same) and ws.sum() > 0:
            mean = (same * ws).sum() / ws.sum()
            out["noise_sd"] = float(math.sqrt(((same - mean) ** 2 * ws).sum() / ws.sum()))
        else:
            out["noise_sd"] = math.nan
        dc = np.abs(self._d(first))
        wc = w(first, None)
        out["cross_abs_diff"] = float((dc * wc).sum() / wc.sum()) if wc.sum() else math.nan
        return out


def era_probe(
    pairs: Sequence[Mapping[str, Any]], index: Mapping[str, int], feats: Array, k: int = FOLDS
) -> float:
    """AUROC of reading the cycle (later vs earlier) off one photograph, across the folds."""
    photos: dict[str, tuple[int, int]] = {}
    for p in pairs:
        if p["set"] == "cross":
            photos[p["earlier"]] = (0, p["fold"])
            photos[p["later"]] = (1, p["fold"])
    ids = sorted(photos)
    y = np.array([photos[i][0] for i in ids], dtype=float)
    fold = np.array([photos[i][1] for i in ids])
    x = np.array([feats[index[i]] for i in ids])
    prob = np.full(len(ids), np.nan)
    for f in range(k):
        test, train = fold == f, fold != f
        if test.any() and len(set(y[train].tolist())) == 2:  # noqa: PLR2004
            model = LogisticRegression(C=1.0, max_iter=2000).fit(x[train], y[train])
            prob[test] = model.predict_proba(x[test])[:, 1]
    ok = ~np.isnan(prob)
    return _auroc(y[ok], prob[ok])


def severity_correlation(
    pairs: Sequence[Mapping[str, Any]], s: Mapping[str, float]
) -> dict[str, float]:
    """Within-bridge Spearman correlation of the score with the recorded severity of current
    photographs (one camera era)."""
    rows: dict[str, dict[str, float]] = defaultdict(dict)
    for p in pairs:
        if p["set"] == "cross" and p["later"] in s:
            rows[p["bridge"]][p["later"]] = severity(p["damage_type"] or "", p["g1"])
        elif p["set"] in ("diffday", "sameday") and p.get("degree"):
            for side in ("earlier", "later"):
                if p[side] in s:
                    rows[p["bridge"]][p[side]] = severity(p["damage_type"] or "", p["degree"])
    rhos = []
    for photos in rows.values():
        if len(photos) < MIN_BRIDGE_PHOTOS or len(set(photos.values())) < 2:  # noqa: PLR2004
            continue
        ids = sorted(photos)
        rho = spearmanr([s[i] for i in ids], [photos[i] for i in ids]).statistic
        if math.isfinite(rho):
            rhos.append(float(rho))
    if not rhos:
        return {"bridges": 0, "median": math.nan, "mean": math.nan}
    return {"bridges": len(rhos), "median": float(np.median(rhos)), "mean": float(np.mean(rhos)),
            "share_positive": float(np.mean(np.array(rhos) > 0))}  # fmt: skip


def bootstrap(metrics: Metrics, n_boot: int, seed: int) -> dict[str, dict[str, float]]:
    units = sorted({p["unit"] for p in metrics.pairs})
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = defaultdict(list)
    for counts in rng.multinomial(len(units), np.full(len(units), 1 / len(units)), size=n_boot):
        unit_w = dict(zip(units, counts.astype(float), strict=True))
        for name, value in metrics.compute(unit_w).items():
            draws[name].append(value)
    point = metrics.compute()
    return {name: {"estimate": round(point[name], 4),
                   "low": round(float(np.nanquantile(v, 0.025)), 4),
                   "high": round(float(np.nanquantile(v, 0.975)), 4)}
            for name, v in draws.items()}  # fmt: skip


def gates(m: Mapping[str, Mapping[str, float]], degrade_shift: float | None) -> dict[str, bool]:
    lo, hi = GATES["diffday"]
    out = {
        "repairs": m["repairs"]["estimate"] >= GATES["repairs"],
        "worse": m["worse"]["estimate"] >= GATES["worse"],
        "diffday": lo <= m["diffday"]["estimate"] <= hi,
    }
    if degrade_shift is not None:
        out["degrade"] = abs(degrade_shift) <= GATES["degrade"]
    out["all"] = all(out.values())
    return out


def run(  # noqa: PLR0913
    pairs: Sequence[Mapping[str, Any]],
    embeddings: Path,
    transforms: Sequence[str] = TRANSFORMS,
    cs: Sequence[float] = CS,
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> dict[str, Any]:
    folds = photo_folds(pairs)
    loaded = {t: load_embeddings(embeddings / f"{t}.npz") for t in transforms}
    degraded = (
        load_embeddings(embeddings / "eqd.npz") if (embeddings / "eqd.npz").exists() else None
    )
    report: dict[str, Any] = {"variants": {}, "era_probe": {}}
    for t in transforms:
        index, feats = loaded[t]
        report["era_probe"][t] = round(era_probe(pairs, index, feats), 4)
        for c in cs:
            clocks = fit_clocks(pairs, index, feats, c)
            s = scores(folds, index, feats, clocks)
            m = Metrics(pairs, s)
            stats = bootstrap(m, n_boot, seed)
            entry: dict[str, Any] = {"metrics": stats, "severity": severity_correlation(pairs, s)}
            shift = None
            if t == "eq" and degraded is not None:
                d_index, d_feats = degraded
                s_d = scores(folds, d_index, d_feats, clocks)
                same = [p for p in m.pairs if p["set"] == "cross" and p["first"]
                        and p["change"] == "same" and not p["repaired"]]  # fmt: skip
                w = np.array([1.0] * len(same))
                base = _acc(np.array([s[p["later"]] - s[p["earlier"]] for p in same]), w)
                later_old = _acc(np.array([s_d[p["later"]] - s[p["earlier"]] for p in same]), w)
                earlier_old = _acc(np.array([s[p["later"]] - s_d[p["earlier"]] for p in same]), w)
                shift = later_old - base
                entry["degrade_swap"] = {"unchanged_accuracy": round(base, 4),
                                         "later_degraded": round(later_old, 4),
                                         "earlier_degraded": round(earlier_old, 4)}  # fmt: skip
            entry["gates"] = gates(stats, shift)
            report["variants"][f"{t}_C{c:g}"] = entry
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True, help="dir with <transform>.npz")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--transforms", nargs="+", default=list(TRANSFORMS))
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--confirmatory", action="store_true", help="read confirm units (once)")
    args = parser.parse_args(argv)
    roles = [CONFIRM] if args.confirmatory else [FIT]
    pairs = read_pairs(args.pairs, roles)
    counts: dict[str, int] = defaultdict(int)
    for p in pairs:
        counts[p["set"]] += 1
    report = {"roles": roles, "counts": dict(sorted(counts.items())),
              **run(pairs, args.embeddings, args.transforms, n_boot=args.n_boot, seed=args.seed)}  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "order.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
