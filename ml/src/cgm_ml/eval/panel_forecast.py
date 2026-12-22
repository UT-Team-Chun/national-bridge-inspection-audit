r"""S7: forecasting the next inspection from the element record (national plan, 0-3).

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \\
        python -m cgm_ml.eval.panel_forecast --out ../docs/research/measurements/p1_panel_forecast/fit

Reads the element panel (``cgm_ml.datasets.element_panel``): fit bridges unless ``--confirmatory``
(confirm bridges are read once, after the S7 pre-registration), and only bridges whose key
coverage is at least ``--min-coverage``. The outcomes, at the next inspection, of keys graded a-e
in both cycles:

- ``new``: an element-type graded a before (a row, or the element's code-98 no-damage row) is
  graded b-e now: damage appears;
- ``worse``: graded b, c or d before, graded more severe now on its type's scale.

Models (``--models``), all fitted inside the training folds of a cross-validation in whole groups
(``--group-by``: site units, or offices for transfer to an office never seen; stratified by the
outcome, out-of-fold predictions):

- ``table``: the rate per (damage type, member code, earlier grade), shrunk toward the rate per
  (damage type, earlier grade) and then the overall rate (``SMOOTH`` pseudo-counts each): the
  transition-table method of the national technical note (NILIM TN 985);
- ``context``: gradient boosting on the key's earlier record (type, member, work type, material,
  grade, the two grading factors, whether a value was measured, whether it stood in for a code-98
  row), the bridge (age, years between the inspections, salt zone, kind, emergency route,
  office), and the earlier record around the key: the element's other damage types (how many
  were damaged, the worst severity), the same member code in the same span, and the whole bridge
  (share of damaged keys, count graded d or e). Nothing from the current inspection enters;
- ``context_no_office``: the same without the office;
- ``physical``: ``context_no_office`` plus where the element sits and what its neighbours showed
  (``add_position``): the place of the element number in its member's grid (both two-digit
  halves; the ends of a girder sit at an edge) and the earlier grades of its four neighbours, for
  the same damage type and for any;
- ``<model>_recal``: the model's predictions recalibrated for groups it has not seen: a logistic
  recalibration (intercept and slope on the logit) fitted on the model's out-of-group predictions
  inside the training folds (an inner cross-validation in the same groups), then applied to the
  outer predictions.

Metrics: AUROC, log loss, Brier, the calibration slope (logistic regression of the outcome on the
logit of the prediction) and the calibration intercept (with the slope held at 1), each with a
group-clustered bootstrap interval; differences between pairs of models (``--compare A:B``) are
paired (one bootstrap for all). The plan's pass marks (AUROC +0.03, log loss 5% lower, calibration
slope 0.9-1.1) are reported beside each pair, not decided here.

``--heterogeneity`` adds, for the listed models, how far the recorded outcome rates of site units
and offices stray from what the model predicts: the SD of a random group intercept on the logit
scale over the out-of-fold predictions (maximum likelihood by Gauss-Hermite quadrature, with a
profile-likelihood interval), the AUROC within single units (net of their base rates), and the
metrics after giving each unit its own intercept fitted on its own outcomes (an oracle, not a
forecast: how much of the miscalibration is the units' base rates).
"""

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OrdinalEncoder

from alg.core.inspection_record.schema import DEGREES
from cgm_ml.datasets.element_panel import NO_DAMAGE_ROW
from cgm_ml.datasets.inspection_pairs import CONFIRM, FIT, ROOT, severity
from cgm_ml.eval.statistics import cluster_weights

Array = NDArray[np.float64]
PANEL = ROOT / "panel" / "elements.jsonl.gz"
MIN_COVERAGE = 0.8
OUTCOMES = ("new", "worse")
GROUPS = ("unit", "office")
SMOOTH = 20.0
N_BOOT = 200
INNER_FOLDS = 3
EPS = 1e-6
SEVERE_GRADES = ("d", "e")
RECAL = "_recal"
CATEGORICAL = ("damage_code", "member_code", "work_type", "material", "grade0", "factor_a0",
               "factor_b0", "salt_zone", "bridge_kind", "emergency_route", "office")  # fmt: skip
NUMERIC = ("severity0", "measured0", "from_no_damage_row", "bridge_age", "years_between",
           "el_damaged", "el_worst", "ms_share", "ms_worst", "br_share", "br_severe",
           "br_keys")  # fmt: skip
POSITION = ("pos_a_rel", "pos_b_rel", "pos_a_edge", "pos_b_edge", "n_a", "n_b", "nb_found",
            "nb_same_damaged", "nb_same_worst", "nb_any_damaged")  # fmt: skip
CLIMATE = ("temp_mean", "temp_jan_min", "precip", "snow_depth_max")  # cgm_ml.datasets.climate
PASS = {"auroc_gain": 0.03, "log_loss_reduction": 0.05, "slope": (0.9, 1.1)}
QUADRATURE_NODES = 10
ORACLE_PRIOR_SD = 2.0
OFFICE_FIXED_SD = 1e3  # offices' own intercepts, effectively unpenalised
MIN_EACH_WITHIN = 10
TAU_MAX = 5.0
CHI2_95 = 3.841


@dataclass(frozen=True)
class Spec:
    kind: str  # "table" or "boost"
    office: bool = True
    position: bool = False
    climate: bool = False  # implies position (the climate columns follow the position ones)


MODELS: dict[str, Spec] = {
    "table": Spec("table"),
    "context": Spec("boost"),
    "context_no_office": Spec("boost", office=False),
    "physical": Spec("boost", office=False, position=True),
    "physical_climate": Spec("boost", office=False, position=True, climate=True),
}
MODEL_CHOICES = tuple(MODELS) + tuple(m + RECAL for m in MODELS)


def outcome(row: Mapping[str, Any], name: str) -> int | None:
    """The outcome ``name`` of one key, or None when the key does not take part."""
    p, c = row.get("previous"), row.get("current")
    if not p or not c or p["grade"] not in DEGREES or c["grade"] not in DEGREES:
        return None
    g0, g1 = p["grade"], c["grade"]
    if name == "new":
        return int(g1 != DEGREES[0]) if g0 == DEGREES[0] else None
    if name == "worse":
        if g0 not in ("b", "c", "d"):
            return None
        kind = row.get("damage_type") or ""
        return int(severity(kind, g1) > severity(kind, g0))
    raise ValueError(f"unknown outcome {name!r}")


def read_panel(path: Path, roles: Sequence[str], min_coverage: float) -> list[dict[str, Any]]:
    """Panel rows of ``roles`` on bridges with enough key coverage (all outcomes decided later)."""
    wanted = set(roles)
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            cov = row.get("key_coverage")
            if row["role"] in wanted and cov is not None and cov >= min_coverage:
                rows.append(row)
    return rows


def _sev(row: Mapping[str, Any]) -> float | None:
    p = row.get("previous")
    if not p or p["grade"] not in DEGREES:
        return None
    return severity(row.get("damage_type") or "", p["grade"])


def add_context(rows: Sequence[dict[str, Any]]) -> None:
    """Set each row's ``context``: the earlier record around the key (element, member in span,
    bridge). Uses the earlier cycle only."""
    element: dict[tuple[Any, ...], list[tuple[str, float]]] = defaultdict(list)
    member: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    bridge: dict[str, list[tuple[float, bool]]] = defaultdict(list)
    for r in rows:
        s = _sev(r)
        if s is None:
            continue
        el = (r["bridge"], r["span"], r["span_division"], r["member_code"], r["element"])
        element[el].append((r["damage_code"], s))
        member[(r["bridge"], r["span"], r["member_code"])].append(s)
        bridge[r["bridge"]].append((s, r["previous"]["grade"] in SEVERE_GRADES))
    for r in rows:
        el = (r["bridge"], r["span"], r["span_division"], r["member_code"], r["element"])
        others = [s for code, s in element.get(el, []) if code != r["damage_code"]]
        ms = member.get((r["bridge"], r["span"], r["member_code"]), [])
        br = bridge.get(r["bridge"], [])
        r["context"] = {
            "el_damaged": sum(s > 0 for s in others),
            "el_worst": max(others, default=0.0),
            "ms_share": sum(s > 0 for s in ms) / len(ms) if ms else 0.0,
            "ms_worst": max(ms, default=0.0),
            "br_share": sum(s > 0 for s, _ in br) / len(br) if br else 0.0,
            "br_severe": sum(severe for _, severe in br),
            "br_keys": len(br),
        }


def add_climate(rows: Sequence[dict[str, Any]], path: Path | None) -> int:
    """Set each row's ``climate`` from ``cgm_ml.datasets.climate``'s table (by salted bridge id);
    returns the rows matched. Without a table nothing is set (the columns are NaN)."""
    if path is None:
        return 0
    table = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            table[row["bridge"]] = {k: row.get(k) for k in CLIMATE}
    matched = 0
    for r in rows:
        if r["bridge"] in table:
            r["climate"] = table[r["bridge"]]
            matched += 1
    return matched


def element_parts(element: object) -> tuple[int, int] | None:
    """The two two-digit halves of a four-digit element number ("0203" -> (2, 3)), else None."""
    text = "" if element is None else str(element).strip()
    if len(text) == 4 and text.isdigit():  # noqa: PLR2004
        return int(text[:2]), int(text[2:])
    return None


def add_position(rows: Sequence[dict[str, Any]]) -> None:
    """Set each row's ``position``: where its element sits in its member's grid of element numbers
    (bridge, span, span division, member code) and the earlier grades of its four neighbours (one
    half of the number the same, the other one apart), for the key's damage type and for any type.
    Which half runs along the span differs between members, so both are given. Earlier cycle
    only; NaN where the element number is not four digits or the grid has no earlier record."""
    grid: dict[tuple[Any, ...], dict[tuple[int, int], dict[str, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for r in rows:
        s, parts = _sev(r), element_parts(r["element"])
        if s is None or parts is None:
            continue
        grid[(r["bridge"], r["span"], r["span_division"], r["member_code"])][parts][
            r["damage_code"]
        ] = s
    bounds = {}
    for g, cells in grid.items():
        a = [p[0] for p in cells]
        b = [p[1] for p in cells]
        bounds[g] = (min(a), max(a), min(b), max(b), len(set(a)), len(set(b)))
    for r in rows:
        parts = element_parts(r["element"])
        g = (r["bridge"], r["span"], r["span_division"], r["member_code"])
        if parts is None or g not in bounds:
            r["position"] = dict.fromkeys(POSITION, math.nan)
            continue
        a0, a1, b0, b1, na, nb = bounds[g]
        a, b = parts
        cells = grid[g]
        near = [cells[q] for q in ((a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)) if q in cells]
        same = [n[r["damage_code"]] for n in near if r["damage_code"] in n]
        r["position"] = {
            "pos_a_rel": (a - a0) / (a1 - a0) if a1 > a0 else 0.5,
            "pos_b_rel": (b - b0) / (b1 - b0) if b1 > b0 else 0.5,
            "pos_a_edge": float(a in (a0, a1)),
            "pos_b_edge": float(b in (b0, b1)),
            "n_a": float(na),
            "n_b": float(nb),
            "nb_found": float(len(near)),
            "nb_same_damaged": float(sum(s > 0 for s in same)),
            "nb_same_worst": max(same, default=0.0),
            "nb_any_damaged": float(sum(any(v > 0 for v in n.values()) for n in near)),
        }


def _features(row: Mapping[str, Any]) -> tuple[list[str], list[float]]:
    p = row["previous"]
    cat = [str(row.get("damage_code") or ""), str(row.get("member_code") or ""),
           str(row.get("work_type") or ""), str(row.get("material") or ""), p["grade"],
           str(p.get("factor_a") or ""), str(p.get("factor_b") or ""),
           str(row.get("salt_zone") or ""), str(row.get("bridge_kind") or ""),
           str(row.get("emergency_route") or ""), str(row.get("office") or "")]  # fmt: skip
    ctx = row["context"]
    pos = row.get("position") or {}

    def num(v: object) -> float:
        return float(v) if isinstance(v, int | float) else math.nan

    values = [_sev(row) or 0.0, float(bool(p.get("measured"))),
              float(p.get("source") == NO_DAMAGE_ROW), num(row.get("bridge_age")),
              num(row.get("years_between")), *(float(ctx[k]) for k in NUMERIC[5:]),
              *(num(pos.get(k)) for k in POSITION),
              *(num((row.get("climate") or {}).get(k)) for k in CLIMATE)]  # fmt: skip
    return cat, values


class TransitionTable:
    """Rates per (type, member, earlier grade), shrunk toward (type, grade) and the overall rate."""

    def fit(self, rows: Sequence[Mapping[str, Any]], y: NDArray[np.int64]) -> "TransitionTable":
        self.overall = float(y.mean()) if len(y) else 0.0
        self.fine: dict[tuple[str, str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
        self.coarse: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
        for r, yi in zip(rows, y, strict=True):
            g = r["previous"]["grade"]
            for table, key in ((self.fine, (r["damage_code"], r["member_code"], g)),
                               (self.coarse, (r["damage_code"], g))):  # fmt: skip
                table[key][0] += yi
                table[key][1] += 1
        return self

    def predict(self, rows: Sequence[Mapping[str, Any]]) -> Array:
        out = np.empty(len(rows))
        for i, r in enumerate(rows):
            g = r["previous"]["grade"]
            hit, n = self.coarse.get((r["damage_code"], g), (0.0, 0.0))
            mid = (hit + SMOOTH * self.overall) / (n + SMOOTH)
            hit, n = self.fine.get((r["damage_code"], r["member_code"], g), (0.0, 0.0))
            out[i] = (hit + SMOOTH * mid) / (n + SMOOTH)
        return np.clip(out, EPS, 1 - EPS)


def _logit(p: Array) -> Array:
    return np.log(p / (1 - p))


def _boost(
    cat_tr: NDArray[Any],
    num_tr: Array,
    y_tr: NDArray[np.int64],
    cat_te: NDArray[Any],
    num_te: Array,
    seed: int,
) -> Array:
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                         encoded_missing_value=-1).fit(cat_tr)  # fmt: skip
    xtr = np.hstack([enc.transform(cat_tr), num_tr])
    xte = np.hstack([enc.transform(cat_te), num_te])
    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100,
        l2_regularization=1.0, categorical_features=list(range(cat_tr.shape[1])),
        early_stopping=False, random_state=seed,
    )  # fmt: skip
    model.fit(xtr, y_tr)
    return np.clip(model.predict_proba(xte)[:, 1], EPS, 1 - EPS)


def _fit_predict(
    name: str,
    rows: Sequence[Mapping[str, Any]],
    y: NDArray[np.int64],
    design: tuple[NDArray[Any], Array],
    train: NDArray[np.int64],
    test: NDArray[np.int64],
    seed: int,
) -> Array:
    spec = MODELS[name]
    if spec.kind == "table":
        return (
            TransitionTable()
            .fit([rows[i] for i in train], y[train])
            .predict([rows[i] for i in test])
        )
    xc, xn = design
    cats = [i for i, c in enumerate(CATEGORICAL) if spec.office or c != "office"]
    nums = list(
        range(
            len(NUMERIC)
            + (len(POSITION) if spec.position else 0)
            + (len(CLIMATE) if spec.climate else 0)
        )
    )
    return _boost(xc[np.ix_(train, cats)], xn[np.ix_(train, nums)], y[train],
                  xc[np.ix_(test, cats)], xn[np.ix_(test, nums)], seed)  # fmt: skip


def _loglik(z: Array, y: NDArray[np.int64]) -> float:
    return float(np.sum(y * z - np.logaddexp(0.0, z)))


def logistic_2p(x: Array, y: NDArray[np.int64], iters: int = 100) -> tuple[float, float]:
    """(intercept, slope) of a logistic regression of ``y`` on one covariate: Newton's method from
    the intercept-only fit, halving a step until the likelihood does not fall."""
    if len(y) == 0 or y.min() == y.max():
        return math.nan, math.nan
    rate = float(np.clip(y.mean(), EPS, 1 - EPS))
    a, b = math.log(rate / (1 - rate)), 0.0
    ll = _loglik(a + b * x, y)
    for _ in range(iters):
        q = expit(a + b * x)
        w = q * (1 - q)
        g0, g1 = float(np.sum(y - q)), float(np.sum((y - q) * x))
        h00, h01, h11 = float(np.sum(w)), float(np.sum(w * x)), float(np.sum(w * x * x))
        det = h00 * h11 - h01 * h01
        if not det > 0:  # the covariate does not vary: no slope
            return math.nan, math.nan
        da, db = (h11 * g0 - h01 * g1) / det, (h00 * g1 - h01 * g0) / det
        step = 1.0
        while step > 1e-8:  # noqa: PLR2004
            new = _loglik(a + step * da + (b + step * db) * x, y)
            if new >= ll - 1e-9:  # noqa: PLR2004
                break
            step /= 2
        else:
            break  # no step improves: the optimum, to rounding
        a, b, ll = a + step * da, b + step * db, new
        if step * (abs(da) + abs(db)) < 1e-10:  # noqa: PLR2004
            break
    return a, b


def calibration_slope(y: NDArray[np.int64], p: Array) -> float:
    return logistic_2p(_logit(p), y)[1]


def calibration_intercept(y: NDArray[np.int64], p: Array, iters: int = 100) -> float:
    """The log-odds shift that makes the predictions right on average (slope held at 1)."""
    if len(y) == 0 or y.min() == y.max():
        return math.nan
    x, a = _logit(p), 0.0
    ll = _loglik(x, y)
    for _ in range(iters):
        q = expit(x + a)
        full = float(np.sum(y - q)) / max(float(np.sum(q * (1 - q))), 1e-300)
        step = 1.0
        while step > 1e-8:  # noqa: PLR2004
            new = _loglik(x + a + step * full, y)
            if new >= ll - 1e-9:  # noqa: PLR2004
                break
            step /= 2
        else:
            break
        a, ll = a + step * full, new
        if abs(step * full) < 1e-10:  # noqa: PLR2004
            break
    return a


def _recalibrate(p: Array, a: float, b: float) -> Array:
    return np.clip(expit(a + b * _logit(p)), EPS, 1 - EPS)


def cross_validate(
    rows: Sequence[Mapping[str, Any]],
    y: NDArray[np.int64],
    k: int = 5,
    seed: int = 0,
    models: Sequence[str] = ("table", "context"),
    group: str = "unit",
    inner: int = INNER_FOLDS,
) -> dict[str, Array]:
    """Out-of-fold predictions of each model in ``models``, in folds of whole ``group``s. A
    recalibrated model whose recalibration fails in any fold is left out of the result (the
    caller reports it as failed)."""
    groups = np.array([str(r[group]) for r in rows])
    cats, nums = zip(*(_features(r) for r in rows), strict=True)
    design = (np.array(cats, dtype=object), np.array(nums, dtype=float))
    preds = {m: np.full(len(rows), np.nan) for m in models}
    failed: set[str] = set()
    bases = list(dict.fromkeys(m.removesuffix(RECAL) for m in models))
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for train, test in splitter.split(np.zeros(len(rows)), y, groups):
        for base in bases:
            p = _fit_predict(base, rows, y, design, train, test, seed)
            if base in preds:
                preds[base][test] = p
            if base + RECAL in preds and base + RECAL not in failed:
                q = np.full(len(train), np.nan)
                inner_split = StratifiedGroupKFold(n_splits=inner, shuffle=True,
                                                   random_state=seed + 1)  # fmt: skip
                for itr, ite in inner_split.split(np.zeros(len(train)), y[train], groups[train]):
                    q[ite] = _fit_predict(base, rows, y, design, train[itr], train[ite], seed)
                a, b = logistic_2p(_logit(q), y[train])
                if math.isfinite(a) and math.isfinite(b):
                    preds[base + RECAL][test] = _recalibrate(p, a, b)
                else:
                    failed.add(base + RECAL)
    return {m: v for m, v in preds.items() if m not in failed}


def train_predict(
    train_rows: Sequence[Mapping[str, Any]],
    y_train: NDArray[np.int64],
    test_rows: Sequence[Mapping[str, Any]],
    models: Sequence[str],
    inner: int = INNER_FOLDS,
    seed: int = 0,
    group: str = "unit",
) -> dict[str, Array]:
    """Each model trained on ``train_rows`` (a recalibrated one on inner out-of-group predictions
    there) and applied to ``test_rows``, whose outcomes are never read. Failed recalibrations are
    left out, as in ``cross_validate``."""
    rows = [*train_rows, *test_rows]
    n_train = len(train_rows)
    y = np.concatenate([y_train, np.zeros(len(test_rows), dtype=np.int64)])  # test: placeholders
    train, test = np.arange(n_train), np.arange(n_train, len(rows))
    groups = np.array([str(r[group]) for r in rows])
    cats, nums = zip(*(_features(r) for r in rows), strict=True)
    design = (np.array(cats, dtype=object), np.array(nums, dtype=float))
    preds: dict[str, Array] = {}
    for base in dict.fromkeys(m.removesuffix(RECAL) for m in models):
        p = _fit_predict(base, rows, y, design, train, test, seed)
        if base in models:
            preds[base] = p
        if base + RECAL in models:
            q = np.full(n_train, np.nan)
            inner_split = StratifiedGroupKFold(n_splits=inner, shuffle=True, random_state=seed + 1)
            for itr, ite in inner_split.split(np.zeros(n_train), y_train, groups[:n_train]):
                q[ite] = _fit_predict(base, rows, y, design, train[itr], train[ite], seed)
            a, b = logistic_2p(_logit(q), y_train)
            if math.isfinite(a) and math.isfinite(b):
                preds[base + RECAL] = _recalibrate(p, a, b)
    return preds


METRICS: dict[str, Callable[[NDArray[np.int64], Array], float]] = {
    "auroc": lambda y, p: roc_auc_score(y, p) if 0 < y.sum() < len(y) else math.nan,
    "log_loss": lambda y, p: log_loss(y, p, labels=[0, 1]),
    "brier": brier_score_loss,
    "calibration_slope": calibration_slope,
    "calibration_intercept": calibration_intercept,
}


def _interval(estimate: float, d: Sequence[float]) -> dict[str, float]:
    a = np.asarray(d, dtype=float)
    return {"estimate": round(float(estimate), 5),
            "low": round(float(np.nanquantile(a, 0.025)), 5),
            "high": round(float(np.nanquantile(a, 0.975)), 5)}  # fmt: skip


def evaluate(
    rows: Sequence[Mapping[str, Any]],
    y: NDArray[np.int64],
    preds: Mapping[str, Array],
    n_boot: int = N_BOOT,
    seed: int = 0,
    compare: Sequence[tuple[str, str]] = (("context", "table"),),
    group: str = "unit",
) -> dict[str, Any]:
    """Each model's metrics and the paired differences ``compare``, from one bootstrap of whole
    ``group``s."""
    names = sorted({str(r[group]) for r in rows})
    index = {u: i for i, u in enumerate(names)}
    cluster = np.array([index[str(r[group])] for r in rows])
    weights = cluster_weights(len(names), n_boot, seed)
    draws: dict[str, dict[str, list[float]]] = {m: defaultdict(list) for m in preds}
    for w in weights:
        idx = np.repeat(np.arange(len(rows)), w[cluster])
        for m, p in preds.items():
            for name, metric in METRICS.items():
                draws[m][name].append(metric(y[idx], p[idx]))
    out: dict[str, Any] = {"n": len(rows), "events": int(y.sum()), "groups": len(names),
                           "group": group, "rate": round(float(y.mean()), 5), "models": {},
                           "differences": {}, "pass_marks": {}}  # fmt: skip
    point = {m: {name: metric(y, p) for name, metric in METRICS.items()} for m, p in preds.items()}
    for m in preds:
        out["models"][m] = {name: _interval(point[m][name], draws[m][name]) for name in METRICS}
    for a, b in compare:
        if a not in preds or b not in preds:
            continue
        key = f"{a}_minus_{b}"
        out["differences"][key] = {
            name: _interval(point[a][name] - point[b][name],
                            np.subtract(draws[a][name], draws[b][name]))
            for name in ("auroc", "log_loss", "brier")
        }  # fmt: skip
        reduction = 1 - point[a]["log_loss"] / point[b]["log_loss"]
        slope = point[a]["calibration_slope"]
        out["pass_marks"][key] = {
            "auroc_gain": round(point[a]["auroc"] - point[b]["auroc"], 5),
            "auroc_gain_met": point[a]["auroc"] - point[b]["auroc"] >= PASS["auroc_gain"],
            "log_loss_reduction": round(reduction, 4),
            "log_loss_reduction_met": reduction >= PASS["log_loss_reduction"],
            "slope": round(slope, 4),
            "slope_in_range": PASS["slope"][0] <= slope <= PASS["slope"][1],
        }
    return out


def by_type(
    rows: Sequence[Mapping[str, Any]], y: NDArray[np.int64], preds: Mapping[str, Array]
) -> dict[str, Any]:
    """AUROC per damage type with at least 50 events (point estimates; exploratory)."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r.get("damage_type") or r["damage_code"]].append(i)
    out = {}
    for kind, idx in sorted(groups.items(), key=lambda kv: -int(y[kv[1]].sum())):
        yi = y[idx]
        if yi.sum() < 50 or yi.sum() == len(yi):  # noqa: PLR2004
            continue
        out[kind] = {"n": len(idx), "events": int(yi.sum()),
                     **{m: round(float(roc_auc_score(yi, p[idx])), 4) for m, p in preds.items()}}  # fmt: skip
    return out


# ------------------------------------------------------------------------------- heterogeneity
def _codes(groups: Sequence[str]) -> tuple[NDArray[np.int64], int]:
    names, codes = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
    return codes.astype(np.int64), len(names)


class RandomIntercept:
    """Marginal likelihood of y ~ Bernoulli(sigmoid(offset + b0 + u_g)), u_g ~ N(0, tau^2), by
    adaptive Gauss-Hermite quadrature: each group's nodes sit at the mode of its integrand and are
    scaled by its curvature. Groups hold hundreds to tens of thousands of keys, so each integrand is
    far narrower than tau, and nodes fixed on the prior's scale would miss it. The modes of the
    last call start the next one."""

    def __init__(
        self, y: NDArray[np.int64], offset: Array, codes: NDArray[np.int64], n_groups: int,
        nodes: int = QUADRATURE_NODES,
    ) -> None:  # fmt: skip
        self.y, self.offset, self.codes, self.n = y, offset, codes, n_groups
        self.x, self.w = np.polynomial.hermite.hermgauss(nodes)
        self.u = np.zeros(n_groups)

    def _sum(self, values: Array) -> Array:
        return np.bincount(self.codes, weights=values, minlength=self.n)

    def _ll(self, z: Array) -> Array:
        return -(self.y * np.logaddexp(0.0, -z) + (1 - self.y) * np.logaddexp(0.0, z))

    def loglik(self, b0: float, tau: float) -> float:
        base = self.offset + b0
        if tau <= 0:
            return float(np.sum(self._ll(base)))
        u = self.u.copy()
        for _ in range(100):
            q = expit(base + u[self.codes])
            grad = self._sum(self.y - q) - u / tau**2
            hess = self._sum(q * (1 - q)) + 1 / tau**2
            step = np.clip(grad / hess, -1.0, 1.0)
            u += step
            if np.abs(step).max() < 1e-9:  # noqa: PLR2004
                break
        self.u = u
        q = expit(base + u[self.codes])
        scale = math.sqrt(2.0) / np.sqrt(self._sum(q * (1 - q)) + 1 / tau**2)
        acc = np.empty((self.n, len(self.x)))
        for k, (xk, wk) in enumerate(zip(self.x, self.w, strict=True)):
            v = u + scale * xk
            acc[:, k] = math.log(wk) + xk**2 + self._sum(self._ll(base + v[self.codes]))
            acc[:, k] -= v**2 / (2 * tau**2)
        m = acc.max(axis=1)
        groups = m + np.log(np.exp(acc - m[:, None]).sum(axis=1)) + np.log(scale)
        return float(np.sum(groups) - self.n * 0.5 * math.log(2 * math.pi * tau**2))


def random_intercept_sd(
    y: NDArray[np.int64], p: Array, groups: Sequence[str], nodes: int = QUADRATURE_NODES
) -> dict[str, Any]:
    """Maximum-likelihood SD (logit scale) of a random group intercept over the predictions ``p``
    (an offset), with its profile-likelihood 95% interval and the odds ratio between the 97.5th
    and 2.5th percentile groups."""
    codes, n_groups = _codes(groups)
    model = RandomIntercept(y, _logit(p), codes, n_groups, nodes)

    def profile(tau: float) -> float:
        res = minimize_scalar(lambda b0: -model.loglik(b0, tau), bounds=(-5.0, 5.0),
                              method="bounded", options={"xatol": 1e-5})  # fmt: skip
        return -float(res.fun)

    best = minimize_scalar(lambda t: -profile(t), bounds=(0.0, TAU_MAX), method="bounded",
                           options={"xatol": 1e-3})  # fmt: skip
    tau, top = float(best.x), -float(best.fun)
    if profile(0.0) > top:
        tau, top = 0.0, profile(0.0)

    def drop(t: float) -> float:
        return 2 * (top - profile(t)) - CHI2_95

    low = 0.0 if tau == 0.0 or drop(0.0) <= 0 else brentq(drop, 0.0, tau, xtol=1e-3)
    high = brentq(drop, tau, TAU_MAX, xtol=1e-3) if drop(TAU_MAX) > 0 else TAU_MAX
    return {"groups": n_groups, "tau": round(tau, 4), "low": round(low, 4),
            "high": round(high, 4),
            "odds_ratio_95_range": round(math.exp(2 * 1.96 * tau), 3)}  # fmt: skip


def oracle_intercepts(
    y: NDArray[np.int64], p: Array, groups: Sequence[str], prior_sd: float = ORACLE_PRIOR_SD
) -> Array:
    """``p`` shifted, per group, by the group's own intercept fitted on its own outcomes (MAP under
    a normal prior with SD ``prior_sd``): an oracle, used only to split miscalibration."""
    codes, n_groups = _codes(groups)
    offset, d = _logit(p), np.zeros(n_groups)
    for _ in range(50):
        q = expit(offset + d[codes])
        grad = np.bincount(codes, weights=y - q, minlength=n_groups) - d / prior_sd**2
        hess = np.bincount(codes, weights=q * (1 - q), minlength=n_groups) + 1 / prior_sd**2
        step = np.clip(grad / hess, -2.0, 2.0)  # damped: each group's problem is concave
        d += step
        if np.abs(step).max() < 1e-8:  # noqa: PLR2004
            break
    return np.clip(expit(offset + d[codes]), EPS, 1 - EPS)


def within_auroc(
    y: NDArray[np.int64], p: Array, groups: Sequence[str], min_each: int = MIN_EACH_WITHIN
) -> dict[str, Any]:
    """AUROC inside each group with at least ``min_each`` events and non-events: the mean weighted
    by keys, the median and the number of groups."""
    idx: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        idx[g].append(i)
    values, sizes = [], []
    for members in idx.values():
        yi = y[members]
        events = int(yi.sum())
        if events >= min_each and len(yi) - events >= min_each:
            values.append(roc_auc_score(yi, p[members]))
            sizes.append(len(members))
    if not values:
        return {"groups": 0}
    return {"groups": len(values), "mean": round(float(np.average(values, weights=sizes)), 4),
            "median": round(float(np.median(values)), 4)}  # fmt: skip


def heterogeneity(
    rows: Sequence[Mapping[str, Any]], y: NDArray[np.int64], p: Array
) -> dict[str, Any]:
    """Random intercepts of units, of offices, and of units once each office's own intercept
    (maximum likelihood) is in the offset; AUROC within units; the oracle with units' intercepts."""
    units = [str(r["unit"]) for r in rows]
    offices = [str(r["office"]) for r in rows]
    oracle = oracle_intercepts(y, p, units)
    office_shifted = oracle_intercepts(y, p, offices, prior_sd=OFFICE_FIXED_SD)
    return {
        "random_intercept_unit": random_intercept_sd(y, p, units),
        "random_intercept_office": random_intercept_sd(y, p, offices),
        "random_intercept_unit_within_office": random_intercept_sd(y, office_shifted, units),
        "within_unit_auroc": within_auroc(y, p, units),
        "oracle_unit_intercepts": {
            name: round(float(metric(y, oracle)), 5) for name, metric in METRICS.items()
        },  # fmt: skip
    }


def _provenance(panel: Path) -> dict[str, str]:
    def sha(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()

    return {"panel_sha256": sha(panel), "module_sha256": sha(Path(__file__))}


def _train_on_fit(args: argparse.Namespace) -> None:
    """--train-on-fit: predictions for the confirm keys from models trained on the fit keys."""
    fit = read_panel(args.panel, [FIT], args.min_coverage)
    conf = read_panel(args.panel, [CONFIRM], args.min_coverage)
    for rows in (fit, conf):
        add_context(rows)
        add_position(rows)
        add_climate(rows, args.climate)
    report: dict[str, Any] = {"provenance": _provenance(args.panel),
                              "roles": [CONFIRM], "trained_on": [FIT], "models": args.models,
                              "min_coverage": args.min_coverage, "outcomes": {}}  # fmt: skip
    args.predictions.mkdir(parents=True, exist_ok=True)
    for name in args.outcomes:
        train = [r for r in fit if outcome(r, name) is not None]
        y_train = np.array([outcome(r, name) for r in train], dtype=np.int64)
        test = [r for r in conf if outcome(r, name) is not None]
        preds = train_predict(train, y_train, test, args.models, args.inner_folds, args.seed)
        extra = {}
        if not args.omit_outcomes:  # saved for the analysis, never read here
            extra["y"] = np.array([outcome(r, name) for r in test], dtype=np.int64)
        np.savez_compressed(
            args.predictions / f"{name}_unit.npz", **extra,
            damage=np.array([r["damage"] for r in test]),
            unit=np.array([str(r["unit"]) for r in test]),
            office=np.array([str(r["office"]) for r in test]),
            roles=np.array([CONFIRM]), trained_on=np.array([FIT]),
            **{f"pred_{m}": p for m, p in preds.items()},
        )  # fmt: skip
        report["outcomes"][name] = {"train_keys": len(train), "confirm_keys": len(test),
                                    "failed_models": [m for m in args.models if m not in preds]}  # fmt: skip
        print(name, report["outcomes"][name], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / args.name).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                      encoding="utf-8")  # fmt: skip


def _pair(text: str) -> tuple[str, str]:
    a, sep, b = text.partition(":")
    if not sep or a not in MODEL_CHOICES or b not in MODEL_CHOICES:
        raise argparse.ArgumentTypeError(f"{text!r}: MODEL:MODEL, models from {MODEL_CHOICES}")
    return a, b


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", default="panel_forecast.json", help="the report's file name")
    parser.add_argument("--min-coverage", type=float, default=MIN_COVERAGE)
    parser.add_argument("--outcomes", nargs="+", choices=OUTCOMES, default=list(OUTCOMES))
    parser.add_argument("--models", nargs="+", choices=MODEL_CHOICES, default=["table", "context"])
    parser.add_argument("--compare", nargs="+", type=_pair, default=[("context", "table")],
                        help="pairs A:B whose paired differences A - B are reported")  # fmt: skip
    parser.add_argument("--group-by", choices=GROUPS, default="unit")
    parser.add_argument("--heterogeneity", nargs="*", choices=MODEL_CHOICES, default=[],
                        help="models whose out-of-fold predictions get the heterogeneity block")  # fmt: skip
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=INNER_FOLDS)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--confirmatory", action="store_true", help="read confirm bridges (once)")
    parser.add_argument("--predictions", type=Path,
                        help="also write each outcome's out-of-fold predictions here (npz; keep "
                             "under data/derived, they carry damage ids)")  # fmt: skip
    parser.add_argument("--climate", type=Path,
                        help="cgm_ml.datasets.climate's bridges.jsonl.gz (physical_climate)")  # fmt: skip
    parser.add_argument("--omit-outcomes", action="store_true",
                        help="with --train-on-fit: leave the confirm outcomes out of the file (for "
                             "counting eligible units before the pre-registration)")  # fmt: skip
    parser.add_argument("--train-on-fit", action="store_true",
                        help="with --confirmatory and --predictions: train every model on the fit "
                             "bridges and write predictions for the confirm keys only (nothing "
                             "evaluated, no confirm outcome read)")  # fmt: skip
    args = parser.parse_args(argv)
    missing = [m for m in args.heterogeneity if m not in args.models]
    if missing:
        parser.error(f"--heterogeneity {missing}: not among --models")
    if args.train_on_fit:
        if not (args.confirmatory and args.predictions):
            parser.error("--train-on-fit needs --confirmatory and --predictions")
        _train_on_fit(args)
        return
    roles = [CONFIRM] if args.confirmatory else [FIT]
    rows = read_panel(args.panel, roles, args.min_coverage)
    add_context(rows)
    add_position(rows)
    climate_rows = add_climate(rows, args.climate)
    report: dict[str, Any] = {"provenance": _provenance(args.panel),
                              "climate_rows": climate_rows,
                              "roles": roles, "min_coverage": args.min_coverage,
                              "bridges": len({r["bridge"] for r in rows}),
                              "models": args.models, "group_by": args.group_by,
                              "outcomes": {}}  # fmt: skip
    counts: Counter[str] = Counter()
    for name in args.outcomes:
        part = [r for r in rows if outcome(r, name) is not None]
        y = np.array([outcome(r, name) for r in part], dtype=np.int64)
        counts[name] = len(part)
        preds = cross_validate(part, y, k=args.folds, seed=args.seed, models=args.models,
                               group=args.group_by, inner=args.inner_folds)  # fmt: skip
        failed = [m for m in args.models if m not in preds]
        if args.predictions:
            args.predictions.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                args.predictions / f"{name}_{args.group_by}.npz", y=y,
                damage=np.array([r["damage"] for r in part]),
                unit=np.array([str(r["unit"]) for r in part]),
                office=np.array([str(r["office"]) for r in part]),
                roles=np.array(roles), **{f"pred_{m}": p for m, p in preds.items()},
            )  # fmt: skip
        report["outcomes"][name] = {
            **evaluate(part, y, preds, n_boot=args.n_boot, seed=args.seed,
                       compare=[c for c in args.compare if c[0] in preds and c[1] in preds],
                       group=args.group_by),
            "units": len({r["unit"] for r in part}),
            "failed_models": failed,
            "by_type": by_type(part, y, preds),
            "heterogeneity": {m: heterogeneity(part, y, preds[m])
                              for m in args.heterogeneity if m in preds},
        }  # fmt: skip
        print(f"{name}: n {len(part):,}, events {int(y.sum()):,}", flush=True)
        args.out.mkdir(parents=True, exist_ok=True)  # written after each outcome
        (args.out / args.name).write_text(
            json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
