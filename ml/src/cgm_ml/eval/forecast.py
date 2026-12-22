r"""Does the previous inspection's photograph foretell the next grade? (plan P1, pillar E; exploratory)

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \\
        python -m cgm_ml.eval.forecast \\
        --pairs ../data/derived/inspection_vlm/v1/pairs/cross.jsonl.gz \\
        [--embeddings ../data/derived/inspection_vlm/v1/pairs/siglip2_cross_fit.npz] \\
        --out ../docs/research/measurements/p1_forecast/fit

For each damage photographed at two inspections (``cgm_ml.datasets.inspection_pairs``) whose next
grade can be worse (damaged before and below the top of its type's scale), the outcome is whether the
next inspection records it worse (``worse``) and, among those not severe before, whether it becomes
severe (``to_severe``). Nested models predict it from what the previous inspection left, with
cross-validation in folds of whole site units (stratified by the outcome; out-of-fold predictions):

- ``records``: the previous grade on its type's scale, the type, member class, material, office,
  bridge age, salt-damage zone, bridge kind, emergency route, diagnosis and the years between the
  photographs (L2 logistic regression);
- ``records+photo_grade``: plus the previous photograph's grade as a probe reads it (ridge from the
  image embedding to severity, fitted on the training folds' *current* photographs and their recorded
  grades): what the photograph says about the state at that time;
- ``records+photo``: plus the photograph itself (principal components of its embedding, fitted on
  the training folds): anything else the photograph holds.

``records+photo`` above ``records+photo_grade`` is information about the future beyond the state the
photograph shows. With ``--state-config`` (``configs/audit.yaml``) and ``--state-rater`` (E7), the
trained VLM's visible severity of the previous photograph (``cgm_ml.eval.audit``: its greedy answer
and 8 samples) is that state instead: ``records+state`` and ``records+state+photo``, a stricter
test of information beyond the state than the embedding probe. Metrics (AUROC, log loss, Brier) come with site-clustered bootstrap intervals, and
the differences between models with paired ones. Every encoder, probe and projection is fitted inside
the training folds. Runs on the ``fit`` role (training units of the main split) unless
``--confirmatory`` is given: the ``confirm`` units are held back for a pre-registered test.
"""

import argparse
import gzip
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from alg.core.inspection_record.taxonomy import spec_for
from cgm_ml.datasets.inspection_pairs import severity
from cgm_ml.eval.audit import first_previous, load_rater
from cgm_ml.eval.statistics import cluster_weights

Array = NDArray[np.float64]
CATEGORICAL = ("damage_type", "member_class", "material", "office", "salt_zone", "bridge_kind",
               "emergency_route", "diagnosis", "g0_on_type")  # fmt: skip
NUMERIC = ("bridge_age", "years_between_photos", "g0_severity")
MIN_COUNT = 20  # rarer categories share the encoder's "infrequent" column
OUTCOMES = ("worse", "to_severe")
C = 1.0  # inverse L2 strength of every logistic model, fixed before looking at any result
RIDGE_ALPHA = 10.0
METRICS: dict[str, Callable[[Array, Array], float]] = {
    "auroc": lambda y, p: float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
    "log_loss": lambda y, p: float(log_loss(y, p, labels=[0, 1])),
    "brier": lambda y, p: float(brier_score_loss(y, p)),
}


def read_pairs(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def can_worsen(row: Mapping[str, Any]) -> bool:
    """Recorded with damage before (not grade a) and below the top of its type's scale: the
    damages whose next grade can be worse. Grade a before is a new damage, the top cannot rise."""
    spec = spec_for(row["damage_type"])
    top = spec.degrees[-1] if spec else "e"
    return row["g0"] not in ("a", top)


def outcome(row: Mapping[str, Any], name: str) -> int | None:
    """1/0, or None when the damage is outside the outcome's population (``can_worsen``; for
    ``to_severe``, also not severe before)."""
    if not can_worsen(row):
        return None
    if name == "worse":
        return int(row["change"] == "worse")
    if name == "to_severe":
        return None if row["severe0"] else int(row["severe1"])
    raise ValueError(name)


def _value(row: Mapping[str, Any], name: str) -> object:
    if name == "g0_on_type":
        return f"{row['damage_type']}|{row['g0']}"
    if name == "g0_severity":
        return severity(row["damage_type"], row["g0"])
    return row.get(name)


class Records:
    """The records' design: one-hot categoricals (rare levels pooled) and imputed, standardized
    numerics with missing flags, fitted on the fitting rows only."""

    def fit(self, rows: Sequence[Mapping[str, Any]]) -> "Records":
        self.onehot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=MIN_COUNT,
                                    sparse_output=False).fit(self._cat(rows))  # fmt: skip
        self.impute = SimpleImputer(strategy="mean", add_indicator=True).fit(self._num(rows))
        self.scale = StandardScaler().fit(self.impute.transform(self._num(rows)))
        return self

    def transform(self, rows: Sequence[Mapping[str, Any]]) -> Array:
        num = self.scale.transform(self.impute.transform(self._num(rows)))
        return np.hstack([self.onehot.transform(self._cat(rows)), num])

    @staticmethod
    def _cat(rows: Sequence[Mapping[str, Any]]) -> NDArray[np.object_]:
        return np.array([[str(_value(r, c)) for c in CATEGORICAL] for r in rows], dtype=object)

    @staticmethod
    def _num(rows: Sequence[Mapping[str, Any]]) -> Array:
        values = [[_value(r, c) for c in NUMERIC] for r in rows]
        return np.array([[np.nan if v is None else float(v) for v in row] for row in values])


def embedding_of(rows: Sequence[Mapping[str, Any]], feats: Mapping[str, Array], key: str) -> Array:
    """Mean embedding of each damage's previous (``key='previous'``) or current photographs; NaN
    rows for a damage with none embedded."""
    dim = len(next(iter(feats.values())))
    out = np.full((len(rows), dim), np.nan)
    for i, r in enumerate(rows):
        ids = ([f"prev:{p['image_hash']}" for p in r["previous"]] if key == "previous"
               else [f"cur:{c['record_id']}" for c in r["current"]])  # fmt: skip
        vectors = [feats[x] for x in ids if x in feats]
        if vectors:
            out[i] = np.mean(vectors, axis=0)
    return out


def _logistic(x: Array, y: Array) -> LogisticRegression:
    return LogisticRegression(C=C, max_iter=5000).fit(x, y)


def _with_state(x: Array, state: Array, fill: float) -> Array:
    missing = np.isnan(state)
    return np.column_stack([x, np.where(missing, fill, state), missing.astype(float)])


def cross_validate(
    rows: Sequence[Mapping[str, Any]],
    y: Array,
    feats: Mapping[str, Array] | None,
    k: int = 5,
    components: int = 32,
    seed: int = 0,
    state: Array | None = None,
) -> dict[str, Array]:
    """Out-of-fold predicted probabilities of each model (``state``: a rater's visible severity of
    each damage's previous photograph, NaN where it has none)."""
    groups = [r["unit"] for r in rows]
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    models = ["records"] + (["records+photo_grade", "records+photo"] if feats else [])
    if state is not None:
        models += ["records+state"] + (["records+state+photo"] if feats else [])
    preds = {m: np.full(len(rows), np.nan) for m in models}
    prev = embedding_of(rows, feats, "previous") if feats else None
    cur = embedding_of(rows, feats, "current") if feats else None
    for train, test in splitter.split(np.zeros(len(rows)), y, groups):
        tr_rows, te_rows = [rows[i] for i in train], [rows[i] for i in test]
        design = Records().fit(tr_rows)
        xtr, xte = design.transform(tr_rows), design.transform(te_rows)
        preds["records"][test] = _logistic(xtr, y[train]).predict_proba(xte)[:, 1]
        if state is not None:  # the records plus the VLM's reading of the previous photograph
            fill_state = float(np.nanmean(state[train]))
            str_ = _with_state(xtr, state[train], fill_state)
            ste = _with_state(xte, state[test], fill_state)
            preds["records+state"][test] = _logistic(str_, y[train]).predict_proba(ste)[:, 1]
        if prev is None or cur is None:
            continue
        # the probe reads a grade off a photograph: current photographs -> their recorded severity
        ok = ~np.isnan(cur[train]).any(axis=1)
        target = np.array([severity(r["damage_type"], r["g1"]) for r in tr_rows])
        probe = Ridge(alpha=RIDGE_ALPHA).fit(cur[train][ok], target[ok])
        has_tr, has_te = ~np.isnan(prev[train]).any(axis=1), ~np.isnan(prev[test]).any(axis=1)
        fill = float(probe.predict(prev[train][has_tr]).mean())

        def grade(e: Array, has: Array) -> Array:
            g = np.full(len(e), fill)
            if has.any():
                g[has] = probe.predict(e[has])
            return np.column_stack([g, (~has).astype(float)])

        gtr, gte = grade(prev[train], has_tr), grade(prev[test], has_te)
        model = _logistic(np.hstack([xtr, gtr]), y[train])
        preds["records+photo_grade"][test] = model.predict_proba(np.hstack([xte, gte]))[:, 1]
        pca = PCA(n_components=components, random_state=seed).fit(prev[train][has_tr])
        scale = StandardScaler().fit(pca.transform(prev[train][has_tr]))

        def photo(e: Array, has: Array) -> Array:
            z = np.zeros((len(e), components))
            if has.any():
                z[has] = scale.transform(pca.transform(e[has]))
            return z

        ztr, zte = photo(prev[train], has_tr), photo(prev[test], has_te)
        model = _logistic(np.hstack([xtr, gtr, ztr]), y[train])
        preds["records+photo"][test] = model.predict_proba(np.hstack([xte, gte, zte]))[:, 1]
        if state is not None:  # the photograph beyond the VLM's reading of it
            model = _logistic(np.hstack([str_, ztr]), y[train])
            preds["records+state+photo"][test] = model.predict_proba(np.hstack([ste, zte]))[:, 1]
    return preds


def evaluate(
    rows: Sequence[Mapping[str, Any]],
    y: Array,
    preds: Mapping[str, Array],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Each model's metrics and the differences between nested models, with intervals from one
    site-clustered bootstrap shared by all models (so the differences are paired)."""
    units = sorted({r["unit"] for r in rows})
    index = {u: i for i, u in enumerate(units)}
    cluster = np.array([index[r["unit"]] for r in rows])
    weights = cluster_weights(len(units), n_boot, seed)[:, cluster]  # (B, rows): copies per row
    replicates = [np.repeat(np.arange(len(rows)), w.astype(int)) for w in weights]
    draws = {m: {name: np.array([metric(y[i], p[i]) for i in replicates])
                 for name, metric in METRICS.items()} for m, p in preds.items()}  # fmt: skip

    def interval(estimate: float, d: Array) -> dict[str, float]:
        return {"estimate": estimate, "low": float(np.nanquantile(d, 0.025)),
                "high": float(np.nanquantile(d, 0.975))}  # fmt: skip

    out: dict[str, Any] = {"n": len(rows), "events": int(y.sum()), "units": len(units),
                           "models": {}, "differences": {}}  # fmt: skip
    for m, p in preds.items():
        out["models"][m] = {name: interval(metric(y, p), draws[m][name])
                            for name, metric in METRICS.items()}  # fmt: skip
    pairs = [("records+photo_grade", "records"), ("records+photo", "records"),
             ("records+photo", "records+photo_grade"), ("records+state", "records"),
             ("records+state+photo", "records+state")]  # fmt: skip
    for a, b in pairs:
        if a in preds and b in preds:
            out["differences"][f"{a} - {b}"] = {
                name: interval(metric(y, preds[a]) - metric(y, preds[b]),
                               draws[a][name] - draws[b][name])
                for name, metric in METRICS.items()
            }  # fmt: skip
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, help="npz from cgm_ml.infer.embed")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--components", type=int, default=32)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--confirmatory", action="store_true",
                        help="use the confirm units (only once the test is pre-registered)")  # fmt: skip
    parser.add_argument("--state-config", type=Path, help="configs/audit.yaml (the raters' files)")
    parser.add_argument("--state-rater", default="E7")
    parser.add_argument("--outcomes", nargs="+", default=list(OUTCOMES))
    args = parser.parse_args(argv)
    role = "confirm" if args.confirmatory else "fit"
    pairs = [r for r in read_pairs(args.pairs) if r["role"] == role]
    feats = None
    if args.embeddings:
        z = np.load(args.embeddings)
        feats = {str(i): v.astype(np.float64) for i, v in zip(z["ids"], z["feats"], strict=True)}
    rater = None
    if args.state_config:
        spec = yaml.safe_load(args.state_config.read_text(encoding="utf-8"))
        rater = load_rater(spec["raters"][args.state_rater],
                           (args.state_config.parent / spec["root"]).resolve())  # fmt: skip
    report: dict[str, Any] = {"role": role, "folds": args.folds, "components": args.components,
                              "C": C, "ridge_alpha": RIDGE_ALPHA, "n_boot": args.n_boot,
                              "state_rater": args.state_rater if rater else None,
                              "outcomes": {}}  # fmt: skip
    for name in args.outcomes:
        rows = [r for r in pairs if outcome(r, name) is not None]
        y = np.array([outcome(r, name) for r in rows], dtype=float)
        state = (np.array([rater.severity(first_previous(r)) for r in rows])
                 if rater else None)  # fmt: skip
        preds = cross_validate(rows, y, feats, args.folds, args.components, state=state)
        report["outcomes"][name] = evaluate(rows, y, preds, args.n_boot)
        summary = {m: round(v["auroc"]["estimate"], 3)
                   for m, v in report["outcomes"][name]["models"].items()}  # fmt: skip
        print(name, json.dumps(summary))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "forecast.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out / 'forecast.json'}")


if __name__ == "__main__":
    main()
