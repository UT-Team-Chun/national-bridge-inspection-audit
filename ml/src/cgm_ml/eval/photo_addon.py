r"""S7's photo add-on: does the earlier inspection's own photograph forecast the next one beyond the
record? (national plan, 0-3, item 3)

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \\
        python -m cgm_ml.eval.photo_addon --keys ../data/derived/inspection_vlm/v1/pairs_v2/keys.jsonl.gz \\
        --embeddings ../data/derived/inspection_vlm/v1/pairs_v2_emb/raw.npz \\
        --out ../docs/research/measurements/p1_photo_addon/fit

The panel's keys (``panel_forecast``: fit bridges with key coverage >= 0.8 unless ``--confirmatory``)
that take part in an outcome (``worse`` by default: graded b-d before) and hold at least one
previous photograph in pairs v2 (``cgm_ml.datasets.pairs_v2``: the earlier inspection's own
photographs, mostly FY2019) with features in ``--embeddings`` (SigLIP 2, ``cgm_ml.infer.embed``).
A key's photograph is the mean of its previous photographs' features.

Two models on the same keys, in a cross-validation in whole site units (stratified, 5 folds):

- ``record``: ``panel_forecast``'s ``physical`` model (the earlier record, the bridge, the
  surrounding record and the neighbours; no office);
- ``record_photo``: the same plus ``--components`` principal components of the photograph's
  features, fitted and standardised inside the training folds.

Reported: AUROC, log loss and Brier of both, and the paired difference ``record_photo - record``
with a site-clustered bootstrap (``panel_forecast.evaluate``); the plan's mark is AUROC +0.02.
Pairs v1 (S2) asked the same with about 4,000 damages; pairs v2 has several times more.
"""

import argparse
import gzip
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import StratifiedGroupKFold

from cgm_ml.datasets.inspection_pairs import CONFIRM, FIT
from cgm_ml.eval.panel_forecast import (
    CATEGORICAL,
    MIN_COVERAGE,
    NUMERIC,
    PANEL,
    POSITION,
    _boost,
    _features,
    add_context,
    add_position,
    by_type,
    evaluate,
    outcome,
    read_panel,
)

Array = NDArray[np.float64]
COMPONENTS = 16
N_BOOT = 1000


def photo_features(keys_path: Path, embeddings: Path) -> dict[str, Array]:
    """damage id -> the mean feature vector of its previous photographs that have features."""
    data = np.load(embeddings)
    index = {str(i): j for j, i in enumerate(data["ids"].tolist())}
    feats = data["feats"].astype(np.float32)
    out = {}
    with gzip.open(keys_path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows = [index[p["id"]] for p in row["previous"] if p["id"] in index]
            if rows:
                out[row["damage"]] = feats[rows].mean(axis=0)
    return out


def _components(train: Array, test: Array, k: int) -> tuple[Array, Array]:
    """Principal components fitted on ``train`` (centred, standardised scores)."""
    mean = train.mean(axis=0)
    _, _, vt = np.linalg.svd(train - mean, full_matrices=False)
    basis = vt[:k].T
    a, b = (train - mean) @ basis, (test - mean) @ basis
    sd = a.std(axis=0) + 1e-9
    return a / sd, b / sd


def cross_validate(
    rows: Sequence[Mapping[str, Any]],
    y: NDArray[np.int64],
    photos: Array,
    k: int = 5,
    seed: int = 0,
    components: int = COMPONENTS,
) -> dict[str, Array]:
    """Out-of-fold predictions of ``record`` and ``record_photo`` on the same keys."""
    groups = np.array([str(r["unit"]) for r in rows])
    cats, nums = zip(*(_features(r) for r in rows), strict=True)
    xc, xn = np.array(cats, dtype=object), np.array(nums, dtype=float)
    keep_cat = [i for i, c in enumerate(CATEGORICAL) if c != "office"]
    keep_num = list(range(len(NUMERIC) + len(POSITION)))
    xc, xn = xc[:, keep_cat], xn[:, keep_num]
    preds = {"record": np.full(len(rows), np.nan), "record_photo": np.full(len(rows), np.nan)}
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for train, test in splitter.split(np.zeros(len(rows)), y, groups):
        preds["record"][test] = _boost(xc[train], xn[train], y[train], xc[test], xn[test], seed)
        a, b = _components(photos[train], photos[test], components)
        preds["record_photo"][test] = _boost(xc[train], np.hstack([xn[train], a]), y[train],
                                             xc[test], np.hstack([xn[test], b]), seed)  # fmt: skip
    return preds


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--keys", type=Path, required=True, help="pairs v2 keys.jsonl.gz")
    parser.add_argument(
        "--embeddings", type=Path, required=True, help="<transform>.npz of pairs v2"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--outcome", choices=["worse", "new"], default="worse")
    parser.add_argument("--components", type=int, default=COMPONENTS)
    parser.add_argument("--min-coverage", type=float, default=MIN_COVERAGE)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--confirmatory", action="store_true", help="confirm bridges (once)")
    args = parser.parse_args(argv)
    roles = [CONFIRM] if args.confirmatory else [FIT]
    rows = read_panel(args.panel, roles, args.min_coverage)
    add_context(rows)
    add_position(rows)
    photo = photo_features(args.keys, args.embeddings)
    part = [r for r in rows if outcome(r, args.outcome) is not None and r["damage"] in photo]
    y = np.array([outcome(r, args.outcome) for r in part], dtype=np.int64)
    photos = np.stack([photo[r["damage"]] for r in part])
    preds = cross_validate(part, y, photos, seed=args.seed, components=args.components)
    report = {
        "roles": roles, "outcome": args.outcome, "components": args.components,
        "keys_in_outcome": sum(outcome(r, args.outcome) is not None for r in rows),
        "keys_with_photo": len(part), "units": len({r["unit"] for r in part}),
        **evaluate(part, y, preds, n_boot=args.n_boot, seed=args.seed,
                   compare=[("record_photo", "record")]),
        "by_type": by_type(part, y, preds),
    }  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"photo_addon_{args.outcome}_k{args.components}.json"
    (args.out / name).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                 encoding="utf-8")  # fmt: skip
    print(
        json.dumps({k: v for k, v in report.items() if k != "by_type"}, ensure_ascii=False)[:2000]
    )


if __name__ == "__main__":
    main()
