r"""Bridge-level triage from the photographs' readings (plan P1, S5; pillar C1): do a model's readings
of a bridge's photographs pick out the bridges diagnosed III as well as the records do?

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \\
        python -m cgm_ml.eval.bridges --config configs/bridges.yaml --n-boot 10000 \\
        --out ../docs/research/measurements/p1_bridges

Registered in docs/research/2026-10-27_p1_s5_preregistration.md before any reader's bridge-level
value on the test bridges was computed. Every test photograph (test-ID, test-temporal,
test-OOD-office) belongs to one bridge (``meta.bridge``) and one site unit (``meta.cluster``); the
bridge's diagnosis (告示に基づく健全性の診断の区分; I to III in these data) comes from the gold records.
A reader is the records themselves (the inspector's type and grade) or a system's greedy answers,
read as in the main table (lenient parsing; an unreadable answer records nothing). A bridge's score
under a reader is the number of its photographs that the reader records as severe
(``taxonomy.is_severe``: corrosion d or e, cracks e, ...). The score was chosen on the train
bridges' records alone (AUROC for III 0.849, against 0.796 for the share of severe photographs).

The AUROC for III against I or II counts pairs of bridges within the same split group only
(``stratified_auroc``): the groups differ in year and office, and test-ID bridges keep only their
test photographs (their val and calib photographs are left out for every reader). Intervals come
from a site-unit cluster bootstrap. Tests:

- **H1**: the fine-tuned model's AUROC minus the records', non-inferior at margin ``MARGIN``
  (one-sided p: the share of replicates at or below -``MARGIN``);
- **H2**: the fine-tuned model's AUROC minus the zero-shot model's, above 0 (share at or below 0);
- H1 and H2 under Holm at ``ALPHA``.

Described: every reader's AUROC (stratified, pooled, per group); the differences between readers
and from the bridge's number of photographs (a baseline that reads nothing, the same for every
reader); the readers' severe counts against the records' (overall, per bridge, per damage family on
the III bridges); a learned aggregator (a logistic regression fitted on the train bridges' records,
from the log counts of severe photographs per damage family and of photographs) applied to each
reader; a screening rule (flag a bridge with at least ``k`` severe photographs, ``k`` the largest
with sensitivity at least ``SCREEN_SENSITIVITY`` on the train bridges' records) on the temporal and
OOD bridges, which keep all their photographs; and the other systems on the test-ID bridges alone.
Writes ``bridges.json`` and ``summary.md``.
"""

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

from alg.core.inspection_record.scoring import gold_from_json
from alg.core.inspection_record.taxonomy import NO_DAMAGE, Family, family_of, is_severe
from cgm_ml.eval.audit import _bootstrap, read_jsonl_gz
from cgm_ml.eval.multiview import GROUPS, read_rows
from cgm_ml.eval.score import read_outputs, score_rows
from cgm_ml.eval.statistics import holm

Array = NDArray[np.float64]
Mask = NDArray[np.bool_]
Statistic = Callable[[NDArray[np.int64]], float]
ALPHA = 0.05
MARGIN = 0.05
POSITIVE = "Ⅲ"
RECORDS = "records"
PHOTOGRAPHS = "photographs"  # the reader-free baseline: how many photographs the bridge has
SCREEN_SENSITIVITY = 0.9
SCREEN_GROUPS = ("temporal", "OOD")
FAMILIES: tuple[str, ...] = tuple(f.value for f in Family if f is not Family.NONE)


@dataclass(frozen=True)
class Reading:
    """Per photograph under one reader: severe or not, and the family of the recorded type."""

    severe: Mask
    family: list[str | None]


def record_reading(rows: Sequence[Mapping[str, Any]]) -> Reading:
    """The records' own type and grade."""
    golds = [gold_from_json(r["gold"]) for r in rows]
    return _reading([(g.damage_type, g.degree) for g in golds])


def system_reading(rows: Sequence[dict[str, Any]], outputs: Mapping[str, str]) -> Reading:
    """A system's first answers, parsed as in the main table (missing or unreadable: nothing)."""
    scored = score_rows(rows, dict(outputs))
    return _reading([(s.score.pred_type, s.score.pred_degree) for s in scored])


def _reading(pairs: Sequence[tuple[str | None, str | None]]) -> Reading:
    severe = np.array([bool(t and d and is_severe(t, d)) for t, d in pairs], dtype=bool)
    family = []
    for t, _ in pairs:
        f = family_of(t) if t and t != NO_DAMAGE else None
        family.append(f.value if f is not None and f is not Family.NONE else None)
    return Reading(severe, family)


@dataclass
class Bridges:
    """The test bridges: their site units, split groups, diagnoses and photographs."""

    ids: list[str]
    units: list[str]
    group: NDArray[np.str_]
    positive: Mask
    photographs: Array
    index: NDArray[np.int64]  # per photograph, its bridge's position

    @classmethod
    def of(
        cls, rows: Sequence[Mapping[str, Any]], diagnosis: Mapping[str, str | None]
    ) -> "Bridges":
        order: dict[str, int] = {}
        unit: dict[str, str] = {}
        group: dict[str, str] = {}
        diag: dict[str, str | None] = {}
        for r in rows:
            m = r["meta"]
            b = str(m["bridge"])
            order.setdefault(b, len(order))
            for seen, value in ((unit, str(m["cluster"])), (group, GROUPS[m["split"]]),
                                (diag, diagnosis[r["id"]])):  # fmt: skip
                if seen.setdefault(b, value) != value:
                    msg = f"bridge {b} has more than one site unit, split group or diagnosis"
                    raise ValueError(msg)
        ids = list(order)
        index = np.array([order[str(r["meta"]["bridge"])] for r in rows], dtype=np.int64)
        return cls(ids, [unit[b] for b in ids], np.array([group[b] for b in ids]),
                   np.array([diag[b] == POSITIVE for b in ids], dtype=bool),
                   np.bincount(index, minlength=len(ids)).astype(float), index)  # fmt: skip

    def count(self, mask: Mask) -> Array:
        """Per bridge, the number of its photographs where ``mask`` holds."""
        return np.bincount(self.index, weights=mask.astype(float), minlength=len(self.ids))


def _concordance(pos: Array, neg: Array) -> float:
    """Pairs (positive, negative) with the positive scored higher, ties counting one half."""
    s = np.sort(neg)
    below = np.searchsorted(s, pos, side="left")
    tied = np.searchsorted(s, pos, side="right") - below
    return float(below.sum() + 0.5 * tied.sum())


def stratified_auroc(score: Array, positive: Mask, group: NDArray[np.str_]) -> Statistic:
    """AUROC over the (positive, negative) pairs that share a group; NaN without such pairs."""

    def f(i: NDArray[np.int64]) -> float:
        s, y, g = score[i], positive[i], group[i]
        num = den = 0.0
        for k in np.unique(g):
            m = g == k
            pos, neg = s[m & y], s[m & ~y]
            if len(pos) and len(neg):
                num += _concordance(pos, neg)
                den += len(pos) * len(neg)
        return num / den if den else float("nan")

    return f


def difference(a: Statistic, b: Statistic) -> Statistic:
    """``a`` minus ``b`` on the same replicate."""
    return lambda i: a(i) - b(i)


def screen_threshold(counts: Array, positive: Mask, sensitivity: float) -> int:
    """The largest k such that flagging counts >= k keeps at least ``sensitivity`` of the positives."""
    k = 0
    while (counts[positive] >= k + 1).mean() >= sensitivity:
        k += 1
    return k


def family_features(
    severe: Mask, family: Sequence[str | None], index: NDArray[np.int64], n_bridges: int
) -> Array:
    """Per bridge: log(1 + severe photographs) per damage family, then log(1 + photographs)."""
    cols = []
    fam = np.array([f or "" for f in family])
    for name in FAMILIES:
        m = severe & (fam == name)
        cols.append(np.bincount(index, weights=m.astype(float), minlength=n_bridges))
    cols.append(np.bincount(index, minlength=n_bridges).astype(float))
    return np.log1p(np.column_stack(cols))


@dataclass
class Aggregator:
    """A logistic regression on standardized family features, fitted on the train bridges' records."""

    mean: Array
    scale: Array
    model: LogisticRegression

    @classmethod
    def fit(cls, features: Array, positive: Mask) -> "Aggregator":
        mean, scale = features.mean(axis=0), features.std(axis=0)
        scale[scale == 0] = 1.0
        model = LogisticRegression(C=1.0, max_iter=5000).fit((features - mean) / scale, positive)
        return cls(mean, scale, model)

    def score(self, features: Array) -> Array:
        return self.model.decision_function((features - self.mean) / self.scale)


@dataclass
class Train:
    """The train bridges' records: per bridge, the severe photographs and the family features."""

    counts: Array
    features: Array
    positive: Mask

    @classmethod
    def of(cls, golds: Sequence[Mapping[str, Any]], split: Mapping[str, str]) -> "Train":
        rows = [g for g in golds if split.get(g["record_id"]) == "train"]
        order: dict[str, int] = {}
        diag: dict[str, bool] = {}
        for g in rows:
            order.setdefault(g["bridge_id"], len(order))
            diag[g["bridge_id"]] = g["diagnosis"] == POSITIVE
        index = np.array([order[g["bridge_id"]] for g in rows], dtype=np.int64)
        reading = _reading([(g["damage_type"], g["degree"]) for g in rows])
        n = len(order)
        counts = np.bincount(index, weights=reading.severe.astype(float), minlength=n)
        features = family_features(reading.severe, reading.family, index, n)
        return cls(counts, features, np.array([diag[b] for b in order], dtype=bool))


def _interval(stat: Statistic, b: Bridges, keep: NDArray[np.int64], n_boot: int,
              null: float | None = None) -> dict[str, float]:  # fmt: skip
    units = [b.units[i] for i in keep]
    return _bootstrap(units, lambda j: stat(keep[j]), n_boot, null=null)


def evaluate(
    b: Bridges,
    readings: Mapping[str, Reading],
    train: Train,
    *,
    fine_tuned: str,
    zero_shot: str,
    n_boot: int,
    n_boot_described: int,
) -> dict[str, Any]:
    """The registered tests and the described quantities for the readers on every test bridge."""
    everything = np.arange(len(b.ids))
    counts = {name: b.count(r.severe) for name, r in readings.items()}
    auroc = {name: stratified_auroc(c, b.positive, b.group) for name, c in counts.items()}
    h1 = _interval(difference(auroc[fine_tuned], auroc[RECORDS]), b, everything, n_boot,
                   null=-MARGIN)  # fmt: skip
    h2 = _interval(
        difference(auroc[fine_tuned], auroc[zero_shot]), b, everything, n_boot, null=0.0
    )
    p_holm = holm([h1["p_above"], h2["p_above"]])
    tests = {
        "H1": {
            **h1,
            "fine_tuned": auroc[fine_tuned](everything),
            "records": auroc[RECORDS](everything),
            "p_holm": p_holm[0],
            "supported": p_holm[0] < ALPHA,
        },
        "H2": {
            **h2,
            "fine_tuned": auroc[fine_tuned](everything),
            "zero_shot": auroc[zero_shot](everything),
            "p_holm": p_holm[1],
            "supported": p_holm[1] < ALPHA,
        },
        "margin": MARGIN,
        "alpha": ALPHA,
        "n_boot": n_boot,
    }
    nb = n_boot_described
    groups = sorted(set(b.group))
    one = np.array(["all"] * len(b.ids))
    aggregator = Aggregator.fit(train.features, train.positive)
    k = screen_threshold(train.counts, train.positive, SCREEN_SENSITIVITY)
    screened = np.flatnonzero(np.isin(b.group, SCREEN_GROUPS))
    readers: dict[str, Any] = {}
    for name, r in readings.items():
        c = counts[name]
        learned = aggregator.score(family_features(r.severe, r.family, b.index, len(b.ids)))
        flagged = c >= k
        readers[name] = {
            "auroc": _interval(auroc[name], b, everything, nb),
            "auroc_pooled": _interval(stratified_auroc(c, b.positive, one), b, everything, nb),
            "auroc_by_group": {
                g: _interval(auroc[name], b, np.flatnonzero(b.group == g), nb) for g in groups
            },
            "auroc_learned": _interval(
                stratified_auroc(learned, b.positive, b.group), b, everything, nb
            ),
            "severe_photographs": int(r.severe.sum()),
            "severe_ratio_to_records": float(r.severe.sum() / readings[RECORDS].severe.sum()),
            "spearman_with_records": _spearman(c, counts[RECORDS]),
            "screen": {
                "sensitivity": _share(flagged, b.positive, b, screened, nb),
                "specificity": _share(~flagged, ~b.positive, b, screened, nb),
                "flagged": float(flagged[screened].mean()),
            },
        }
    differences = {}
    names = [n for n in readings if n != RECORDS]
    for name in names:
        differences[f"{name} - {RECORDS}"] = _interval(difference(auroc[name], auroc[RECORDS]),
                                                       b, everything, nb)  # fmt: skip
    for name in names:
        if name != fine_tuned:
            differences[f"{name} - {fine_tuned}"] = _interval(
                difference(auroc[name], auroc[fine_tuned]), b, everything, nb
            )
    photographs = stratified_auroc(b.photographs, b.positive, b.group)
    for name in readings:
        differences[f"{name} - {PHOTOGRAPHS}"] = _interval(
            difference(auroc[name], photographs), b, everything, nb
        )
    h1_by_group = {
        g: _interval(
            difference(auroc[fine_tuned], auroc[RECORDS]), b, np.flatnonzero(b.group == g), nb
        )
        for g in groups
    }
    return {
        "tests": tests,
        "bridges": {
            "n": len(b.ids),
            "positive": int(b.positive.sum()),
            "units": len(set(b.units)),
            "by_group": {
                g: {
                    "n": int((b.group == g).sum()),
                    "positive": int(b.positive[b.group == g].sum()),
                }
                for g in groups
            },
        },
        "train": {
            "n": len(train.positive),
            "positive": int(train.positive.sum()),
            "screen_k": k,
            "screen_sensitivity": float((train.counts[train.positive] >= k).mean()),
            "screen_specificity": float((train.counts[~train.positive] < k).mean()),
        },
        "readers": readers,
        "photographs": _interval(photographs, b, everything, nb),
        "differences": differences,
        "h1_by_group": h1_by_group,
        "families_on_positive": _families(b, readings),
    }


def _spearman(a: Array, b: Array) -> float:
    """Rank correlation, NaN when either reader gives every bridge the same count."""
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def _share(
    hit: Mask, cond: Mask, b: Bridges, keep: NDArray[np.int64], n_boot: int
) -> dict[str, float]:
    def f(i: NDArray[np.int64]) -> float:
        c = cond[i]
        return float(hit[i][c].mean()) if c.any() else float("nan")

    return _interval(f, b, keep, n_boot)


def _families(b: Bridges, readings: Mapping[str, Reading]) -> dict[str, dict[str, int]]:
    """Per reader, the severe photographs on the positive bridges by recorded damage family."""
    on_positive = b.positive[b.index]
    out = {}
    for name, r in readings.items():
        c: Counter[str] = Counter()
        for sev, fam, pos in zip(r.severe, r.family, on_positive, strict=True):
            if sev and pos:
                c[fam or "none"] += 1
        out[name] = dict(c.most_common())
    return out


def evaluate_group(
    b: Bridges, readings: Mapping[str, Reading], group: str, n_boot: int
) -> dict[str, Any]:
    """The other systems on one split group: each reader's AUROC and its difference from the records."""
    keep = np.flatnonzero(b.group == group)
    counts = {name: b.count(r.severe) for name, r in readings.items()}
    auroc = {name: stratified_auroc(c, b.positive, b.group) for name, c in counts.items()}
    out = {}
    for name in readings:
        out[name] = {
            "auroc": _interval(auroc[name], b, keep, n_boot),
            "minus_records": _interval(difference(auroc[name], auroc[RECORDS]), b, keep, n_boot),
            "severe_ratio_to_records": float(
                readings[name].severe[np.isin(b.index, keep)].sum()
                / readings[RECORDS].severe[np.isin(b.index, keep)].sum()
            ),
        }
    return out


def _fmt(x: Mapping[str, float], scale: float = 1.0, digits: int = 3) -> str:
    est, low, high = (x[k] * scale for k in ("estimate", "low", "high"))
    return f"{est:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def _plain(x: Mapping[str, float]) -> str:
    return f"{x['estimate']:.3f} [{x['low']:.3f}, {x['high']:.3f}]"


def summary(report: Mapping[str, Any]) -> str:
    t = report["tests"]
    lines = ["| test | estimate [95% CI] | one-sided p | Holm | decision |", "|---|---|---|---|---|",
             f"| H1 fine-tuned - records (AUROC) | {_fmt(t['H1'])} | {t['H1']['p_above']:.4f} | "
             f"{t['H1']['p_holm']:.4f} | {'supported' if t['H1']['supported'] else 'not supported'}"
             f" (margin {t['margin']}) |",
             f"| H2 fine-tuned - zero-shot (AUROC) | {_fmt(t['H2'])} | {t['H2']['p_above']:.4f} | "
             f"{t['H2']['p_holm']:.4f} | {'supported' if t['H2']['supported'] else 'not supported'} |",
             "", "| reader | AUROC (within group) | pooled | learned aggregator | severe photos "
             "(x records) | screen sens. | screen spec. |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for name, r in report["readers"].items():
        s = r["screen"]
        lines.append(
            f"| {name} | {_plain(r['auroc'])} | {r['auroc_pooled']['estimate']:.3f} | "
            f"{r['auroc_learned']['estimate']:.3f} | {r['severe_photographs']} "
            f"({r['severe_ratio_to_records']:.2f}) | {s['sensitivity']['estimate']:.3f} | "
            f"{s['specificity']['estimate']:.3f} |"
        )
    lines.append(f"| ({PHOTOGRAPHS}, no reading) | {_plain(report['photographs'])} | | | | | |")
    if report.get("other_systems"):
        lines += ["", f"Other systems on the {report['other_group']} bridges:", "",
                  "| system | AUROC | minus records | severe photos (x records) |",
                  "|---|---|---|---|"]  # fmt: skip
        for name, r in report["other_systems"].items():
            lines.append(f"| {name} | {_plain(r['auroc'])} | {_fmt(r['minus_records'])} | "
                         f"{r['severe_ratio_to_records']:.2f} |")  # fmt: skip
    return "\n".join(lines) + "\n"


def run_config(config: Mapping[str, Any], config_dir: Path, *, n_boot: int,
               n_boot_described: int) -> dict[str, Any]:  # fmt: skip
    root = (config_dir / config["root"]).resolve()
    golds = read_jsonl_gz(root / config["golds"])
    diagnosis = {g["record_id"]: g["diagnosis"] for g in golds}
    split = {r["record_id"]: r["split"] for r in read_jsonl_gz(root / config["splits"])}
    rows = [r for path in config["items"].values() for r in read_rows(root / path)]
    by_split: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_split[r["meta"]["split"]].append(i)
    bridges = Bridges.of(rows, diagnosis)
    readings: dict[str, Reading] = {RECORDS: record_reading(rows)}
    for name, paths in config["systems"].items():
        outputs: dict[str, str] = {}
        for s, path in paths.items():
            got = read_outputs(root / path)
            want = {rows[i]["id"] for i in by_split[s]}
            if not want <= set(got):
                msg = f"{name}: {len(want - set(got))} {s} photographs have no output"
                raise ValueError(msg)
            outputs.update(got)
        readings[name] = system_reading(rows, outputs)
    train = Train.of(golds, split)
    report = evaluate(bridges, readings, train, fine_tuned=config["tests"]["fine_tuned"],
                      zero_shot=config["tests"]["zero_shot"], n_boot=n_boot,
                      n_boot_described=n_boot_described)  # fmt: skip
    other = config.get("other_systems") or {}
    if other:
        group_split = config["other_split"]
        keep = by_split[group_split]
        sub = [rows[i] for i in keep]
        sub_bridges = Bridges.of(sub, diagnosis)
        sub_readings = {RECORDS: record_reading(sub)}
        for name in config.get("other_from_systems", []):
            sub_readings[name] = Reading(readings[name].severe[keep],
                                         [readings[name].family[i] for i in keep])  # fmt: skip
        for name, path in other.items():
            sub_readings[name] = system_reading(sub, read_outputs(root / path))
        report["other_group"] = GROUPS[group_split]
        report["other_systems"] = evaluate_group(sub_bridges, sub_readings, GROUPS[group_split],
                                                 n_boot_described)  # fmt: skip
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--n-boot-described", type=int, default=2000)
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    report = run_config(config, args.config.parent, n_boot=args.n_boot,
                        n_boot_described=args.n_boot_described)  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "bridges.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                           encoding="utf-8")  # fmt: skip
    text = summary(report)
    (args.out / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
