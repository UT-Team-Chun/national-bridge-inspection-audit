r"""S8's consequence: where a measured value repeats number for number, do the photographs show change?

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \\
        python -m cgm_ml.eval.inherit_photos --config configs/audit.yaml \\
        --out ../docs/research/measurements/p1_inherit/photos_half_a

National plan, 0-4 (S8), next step 2. Joins the element panel's keys that carry a measured value in
both cycles (``cgm_ml.eval.inherit``: rows in both cycles, bridges with key coverage of at least
``--min-coverage``) to the pair dataset's damages by the salted ``damage`` id, on the confirm units
of one half of the audit's split: half A unless ``--confirmatory`` (half B, once, after the S8
pre-registration). Fit units are never used: the raters were trained on their current photographs.

A damage's **visible change** is a rater's visible severity of its first current photograph minus
that of its first previous photograph (``cgm_ml.eval.audit``: the mean over the greedy answer and
the samples of the severity each gives the recorded damage), for each configured rater and for
their mean. It **looks worse** (milder) when it exceeds the rater's noise floor (below minus it):
the 90th percentile of the absolute difference between two photographs of one damage taken at one
inspection with one grade (the audit's threshold, on the same half).

Keys with the same grade in both cycles fall in four groups by their measured numbers:
``repeat`` (the same numbers and unit), ``larger`` and ``smaller`` (the largest number grew or
shrank, same unit), ``other`` (a different unit, or the largest number unchanged while others
moved). Keys recorded worse are a fifth group, for reference. Per group and rater: damages, mean
visible change, shares that look worse and milder; and the contrasts the question turns on:

- ``repeat_minus_larger``: share that looks worse among repeats minus among larger values (near 0
  if repeated numbers hide growth as often as re-measured ones record it);
- ``auroc_larger_vs_repeat``: AUROC of the visible change, larger vs repeat (0.5: the photographs
  cannot tell them apart);
- ``auroc_worse_vs_repeat``: the same for keys recorded worse vs repeats.

Intervals: site-clustered bootstrap. The cycle offset (older cameras) shifts every group alike,
so the contrasts do not depend on it. Findings describe how records carry over, never inspector
error; offices are not reported here.
"""

import argparse
import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import yaml
from numpy.typing import NDArray
from sklearn.metrics import roc_auc_score

from alg.core.inspection_record.schema import DEGREES
from cgm_ml.datasets.inspection_pairs import CONFIRM, severity
from cgm_ml.eval.audit import (
    FLOOR_QUANTILE,
    Rater,
    first_current,
    first_previous,
    half,
    load_rater,
    read_jsonl_gz,
)
from cgm_ml.eval.inherit import MIN_COVERAGE, measured_value, read_panel
from cgm_ml.eval.statistics import cluster_weights

Array = NDArray[np.float64]
GROUPS = ("repeat", "larger", "smaller", "other", "recorded_worse")
N_BOOT = 2000
MEAN = "mean"


class Reader(Protocol):
    def severity(self, photo_id: str, damage_type: str | None = None) -> float: ...


class MeanRater:
    """The raters' mean visible severity of a photograph (NaN unless every rater reads it)."""

    def __init__(self, raters: Sequence[Reader]) -> None:
        self.raters = list(raters)

    def severity(self, photo_id: str, damage_type: str | None = None) -> float:
        values = [r.severity(photo_id, damage_type) for r in self.raters]
        return float("nan") if any(np.isnan(v) for v in values) else float(np.mean(values))


def value_group(row: Mapping[str, Any]) -> str | None:
    """The key's group, or None when it lacks a measured value in either cycle or a grade."""
    p, c = row["previous"], row["current"]
    g0, g1 = p.get("grade"), c.get("grade")
    kind = row.get("damage_type") or ""
    if g0 not in DEGREES or g1 not in DEGREES:
        return None
    a, b = (
        measured_value(p.get("measured"), p.get("unit")),
        measured_value(c.get("measured"), c.get("unit")),
    )
    if a is None or b is None:
        return None
    if g0 != g1:
        return "recorded_worse" if severity(kind, g1) > severity(kind, g0) else None
    if a == b:
        return "repeat"
    if a[1] != b[1] or max(a[0]) == max(b[0]):
        return "other"
    return "larger" if max(b[0]) > max(a[0]) else "smaller"


def noise_floor(within: Sequence[Mapping[str, Any]], rater: Reader) -> float:
    """The audit's threshold: a quantile of |difference| of two same-inspection photographs."""
    diffs = []
    for r in within:
        if len(r["current"]) < 2 or not r.get("damage_type"):  # noqa: PLR2004
            continue
        a = rater.severity(f"cur:{r['current'][0]['record_id']}", r["damage_type"])
        b = rater.severity(f"cur:{r['current'][1]['record_id']}", r["damage_type"])
        if not (np.isnan(a) or np.isnan(b)):
            diffs.append(abs(a - b))
    return float(np.quantile(diffs, FLOOR_QUANTILE)) if diffs else float("nan")


def visible_change(cross: Mapping[str, Mapping[str, Any]], rater: Reader) -> dict[str, float]:
    """damage id -> current minus previous visible severity (first photographs), where both read."""
    out = {}
    for damage, r in cross.items():
        p = rater.severity(first_previous(r), r["damage_type"])
        c = rater.severity(first_current(r), r["damage_type"])
        if not (np.isnan(p) or np.isnan(c)):
            out[damage] = c - p
    return out


Statistic = Callable[[NDArray[np.int64]], float]


def _bootstrap(units: Sequence[str], stat: Statistic, n_boot: int, seed: int) -> dict[str, float]:
    names = sorted(set(units))
    pos = {u: i for i, u in enumerate(names)}
    cluster = np.array([pos[u] for u in units])
    weights = cluster_weights(len(names), n_boot, seed)[:, cluster]
    full = stat(np.arange(len(units)))
    draws = np.array([stat(np.repeat(np.arange(len(units)), w)) for w in weights])
    finite = draws[np.isfinite(draws)]
    if not len(finite):
        return {"estimate": round(full, 5), "low": float("nan"), "high": float("nan")}
    return {"estimate": round(full, 5), "low": round(float(np.quantile(finite, 0.025)), 5),
            "high": round(float(np.quantile(finite, 0.975)), 5)}  # fmt: skip


def contrasts(
    groups: NDArray[np.str_],
    delta: Array,
    units: Sequence[str],
    floor: float,
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> dict[str, Any]:
    """Per-group summaries and the contrasts, from one site-clustered bootstrap per statistic."""
    up, down = delta > floor, delta < -floor

    def share(mask: NDArray[np.bool_], name: str) -> Statistic:
        member = groups == name

        def f(i: NDArray[np.int64]) -> float:
            m = member[i]
            return float(mask[i][m].mean()) if m.any() else float("nan")

        return f

    def mean(name: str) -> Statistic:
        member = groups == name
        return lambda i: float(delta[i][member[i]].mean()) if member[i].any() else float("nan")

    def auroc(positive: str, negative: str) -> Statistic:
        pos, neg = groups == positive, groups == negative

        def f(i: NDArray[np.int64]) -> float:
            m = pos[i] | neg[i]
            y = pos[i][m].astype(int)
            if not 0 < y.sum() < len(y):
                return float("nan")
            return float(roc_auc_score(y, delta[i][m]))

        return f

    def difference(a: Statistic, b: Statistic) -> Statistic:
        return lambda i: a(i) - b(i)

    out: dict[str, Any] = {"floor": round(floor, 5), "groups": {}}
    for name in GROUPS:
        n = int((groups == name).sum())
        if n == 0:
            continue
        out["groups"][name] = {
            "damages": n,
            "mean_change": _bootstrap(units, mean(name), n_boot, seed),
            "looks_worse": _bootstrap(units, share(up, name), n_boot, seed),
            "looks_milder": _bootstrap(units, share(down, name), n_boot, seed),
        }
    out["repeat_minus_larger"] = _bootstrap(
        units, difference(share(up, "repeat"), share(up, "larger")), n_boot, seed
    )
    out["auroc_larger_vs_repeat"] = _bootstrap(units, auroc("larger", "repeat"), n_boot, seed)
    out["auroc_worse_vs_repeat"] = _bootstrap(
        units, auroc("recorded_worse", "repeat"), n_boot, seed
    )
    return out


def analyse(
    panel: Sequence[Mapping[str, Any]],
    cross: Sequence[Mapping[str, Any]],
    within: Sequence[Mapping[str, Any]],
    raters: Mapping[str, Rater],
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """The groups and contrasts for each rater and, with two or more, their mean."""
    by_damage = {r["damage"]: r for r in cross}
    keyed = {}
    for row in panel:
        g = value_group(row)
        if g is not None and row["damage"] in by_damage:
            keyed[row["damage"]] = g
    report: dict[str, Any] = {"keys_with_values_and_photos": len(keyed),
                              "groups": dict(Counter(keyed.values())), "raters": {}}  # fmt: skip
    readers: dict[str, Reader] = dict(raters)
    if len(raters) > 1:
        readers[MEAN] = MeanRater(list(raters.values()))
    for name, reader in readers.items():
        change = visible_change({d: by_damage[d] for d in keyed}, reader)
        damages = sorted(change)
        report["raters"][name] = {
            "damages": len(damages),
            **contrasts(np.array([keyed[d] for d in damages]),
                        np.array([change[d] for d in damages]),
                        [by_damage[d]["unit"] for d in damages], noise_floor(within, reader),
                        n_boot),
        }  # fmt: skip
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True, help="the audit's config (raters)")
    parser.add_argument("--panel", type=Path, help="default: <root>/panel/elements.jsonl.gz")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-coverage", type=float, default=MIN_COVERAGE)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--confirmatory", action="store_true",
                        help="half B (only once the S8 test is pre-registered)")  # fmt: skip
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = (args.config.parent / config["root"]).resolve()
    salt = (root / "SALT").read_text(encoding="utf-8").strip()
    which = "B" if args.confirmatory else "A"

    def mine(r: Mapping[str, Any]) -> bool:
        return r["role"] == CONFIRM and half(r["unit"], salt) == which

    panel, counts = read_panel(args.panel or root / "panel" / "elements.jsonl.gz", [CONFIRM],
                               args.min_coverage)  # fmt: skip
    panel = [r for r in panel if mine(r)]
    cross = [r for r in read_jsonl_gz(root / "pairs/cross.jsonl.gz") if mine(r)]
    within = [r for r in read_jsonl_gz(root / "pairs/within.jsonl.gz") if mine(r)]
    raters = {name: load_rater(spec, root) for name, spec in config["raters"].items()}
    report = {"half": which, "min_coverage": args.min_coverage, "panel_keys": len(panel),
              "cross_damages": len(cross), "n_boot": args.n_boot,
              **analyse(panel, cross, within, raters, args.n_boot)}  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "photos.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                          encoding="utf-8")  # fmt: skip
    print(json.dumps({k: v for k, v in report.items() if k != "raters"}, ensure_ascii=False))
    print(f"wrote {args.out / 'photos.json'} ({counts['keys_used']} confirm keys before the half)")


if __name__ == "__main__":
    main()
