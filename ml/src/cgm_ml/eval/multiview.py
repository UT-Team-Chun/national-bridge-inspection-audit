r"""The multi-view model's evaluation (plan P1, S4): do two photographs of one damage help?

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \\
        python -m cgm_ml.eval.multiview --config configs/multiview.yaml \\
        --out ../docs/research/measurements/p1_multiview

Registered in docs/research/2026-10-25_p1_s4_preregistration.md. Each confirm damage photographed
twice at one inspection with one recorded grade is asked once with both photographs (PMV, row id
``mv:<damage>``, ``meta.records`` its two photographs' record ids) and once per photograph (PM, row
id the record id). The record (type and grade) is the damage's, the same for both photographs. Every
answer is scored as in the main table (``score.score_rows``): the type exactly, the grade end to end
(no damage or an unreadable answer is a). Per damage, with a site-clustered bootstrap
(``meta.cluster``), paired:

- **H1**: grade right with both photographs minus the mean over the two photographs alone, above 0
  (one-sided p: the share of replicates at or below 0);
- **H2**: the same for the damage type; H1 and H2 under Holm at 0.05.

Described: the joint answer against rules that combine the two single answers (the more severe
answer, its grade's position on a-e, the first photograph's on a tie; the agreeing answer, else the
first photograph's), severe under-calls and false alarms, the damages whose single answers disagree
and those where they agree, per damage type (at least ``MIN_TYPE`` damages) and split group, the
multi-view model's single answers against the reference model's, and the reference model's joint
answers against its single ones. Writes ``multiview.json`` and ``summary.md``.
"""

import argparse
import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from alg.core.inspection_record.schema import DEGREES
from cgm_ml.eval.agreement import _grade, predicted_type
from cgm_ml.eval.audit import _bootstrap
from cgm_ml.eval.score import ScoredRow, read_outputs, score_rows
from cgm_ml.eval.statistics import holm

Array = NDArray[np.float64]
Statistic = Callable[[NDArray[np.int64]], float]
ALPHA = 0.05
MIN_TYPE = 50
GROUPS = {"test_id": "ID", "val": "ID", "calib": "ID", "test_temporal": "temporal",
          "test_ood_office": "OOD"}  # fmt: skip


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


@dataclass(frozen=True)
class Reading:
    """One answer to one damage: its type and end-to-end grade, and the main table's flags."""

    damage_type: str
    grade: int  # position on a-e, no damage or unreadable = 0
    undercall: bool
    severe: bool
    false_alarm: bool
    no_damage: bool

    @classmethod
    def of(cls, row: ScoredRow) -> "Reading":
        s = row.score
        return cls(predicted_type(row), _grade(row), s.undercall or (s.severe_gold and not s.format_ok),
                   s.severe_gold, s.false_alarm, row.gold_type == "損傷なし")  # fmt: skip


@dataclass
class Damages:
    """Per damage (in the PMV rows' order): its site, split group, record and the readings."""

    ids: list[str]
    units: list[str]
    groups: NDArray[np.str_]
    gold_type: NDArray[np.str_]
    gold_grade: NDArray[np.int64]
    joint: list[Reading]
    first: list[Reading]
    second: list[Reading]

    def hits(self, readings: Sequence[Reading], what: str) -> NDArray[np.float64]:
        if what == "grade":
            return np.array(
                [r.grade == g for r, g in zip(readings, self.gold_grade, strict=True)], float
            )
        return np.array(
            [r.damage_type == t for r, t in zip(readings, self.gold_type, strict=True)], float
        )


def damages(pmv_rows: Sequence[Mapping[str, Any]], joint: Mapping[str, ScoredRow],
            single: Mapping[str, ScoredRow]) -> Damages:  # fmt: skip
    """The damages with their joint reading and the readings of their two photographs."""
    ids, units, groups, gold_type, gold_grade, j, a, b = [], [], [], [], [], [], [], []
    for row in pmv_rows:
        rid = str(row["id"])
        first, second = row["meta"]["records"]
        jr = joint[rid]
        ids.append(rid)
        units.append(str(row["meta"]["cluster"]))
        groups.append(GROUPS.get(row["meta"].get("split", ""), row["meta"].get("split", "")))
        gold_type.append(jr.gold_type)
        gold_grade.append(DEGREES.index(jr.gold_degree))
        j.append(Reading.of(jr))
        a.append(Reading.of(single[first]))
        b.append(Reading.of(single[second]))
    return Damages(
        ids, units, np.array(groups), np.array(gold_type), np.array(gold_grade), j, a, b
    )


def combine(first: Sequence[Reading], second: Sequence[Reading], rule: str) -> list[Reading]:
    """A combined single answer per damage: ``severe`` (the more severe grade, the first on a tie)
    or ``agree`` (the first photograph's answer; the same as the second's when they agree)."""
    if rule == "severe":
        return [b if b.grade > a.grade else a for a, b in zip(first, second, strict=True)]
    return list(first)


def mean_difference(x: Array, y: Array, mask: NDArray[np.bool_] | None = None) -> Statistic:
    m = np.ones(len(x), dtype=bool) if mask is None else mask

    def f(i: NDArray[np.int64]) -> float:
        keep = m[i]
        return float(np.mean(x[i][keep] - y[i][keep])) if keep.any() else float("nan")

    return f


def share(x: Array, mask: NDArray[np.bool_]) -> Statistic:
    def f(i: NDArray[np.int64]) -> float:
        keep = mask[i]
        return float(np.mean(x[i][keep])) if keep.any() else float("nan")

    return f


def _flag(readings: Sequence[Reading], name: str) -> Array:
    return np.array([getattr(r, name) for r in readings], dtype=float)


def evaluate(d: Damages, reference: Damages | None = None, *, n_boot: int = 10_000,
             n_boot_described: int = 2_000) -> dict[str, Any]:  # fmt: skip
    """The registered tests and the described quantities (``reference``: the reference model's
    readings of the same damages, its joint ones optional)."""
    single = {w: (d.hits(d.first, w) + d.hits(d.second, w)) / 2 for w in ("grade", "type")}
    joint = {w: d.hits(d.joint, w) for w in ("grade", "type")}
    tests: dict[str, Any] = {}
    for name, w in (("H1", "grade"), ("H2", "type")):
        tests[name] = _bootstrap(d.units, mean_difference(joint[w], single[w]), n_boot, null=0.0)
        tests[name]["joint"] = float(joint[w].mean())
        tests[name]["single"] = float(single[w].mean())
    adjusted = holm([tests["H1"]["p_above"], tests["H2"]["p_above"]])
    for name, p in zip(("H1", "H2"), adjusted, strict=True):
        tests[name]["p_holm"] = p
        tests[name]["supported"] = bool(p < ALPHA)
    b = n_boot_described
    out: dict[str, Any] = {"damages": len(d.ids), "sites": len(set(d.units)), "tests": tests,
                           "n_boot": n_boot}  # fmt: skip
    rules = {}
    for rule in ("severe", "agree"):
        combined = combine(d.first, d.second, rule)
        rules[rule] = {w: _bootstrap(d.units, mean_difference(joint[w], d.hits(combined, w)), b)
                       for w in ("grade", "type")}  # fmt: skip
    out["against_rules"] = rules
    severe = np.array([r.severe for r in d.joint])
    clean = np.array([r.no_damage for r in d.joint])
    out["safety"] = {
        "severe_damages": int(severe.sum()), "no_damage": int(clean.sum()),
        "undercall_joint": _bootstrap(d.units, share(_flag(d.joint, "undercall"), severe), b),
        "undercall_single": _bootstrap(d.units, share((_flag(d.first, "undercall")
                                                       + _flag(d.second, "undercall")) / 2, severe), b),
        "false_alarm_joint": _bootstrap(d.units, share(_flag(d.joint, "false_alarm"), clean), b),
        "false_alarm_single": _bootstrap(d.units, share((_flag(d.first, "false_alarm")
                                                         + _flag(d.second, "false_alarm")) / 2, clean), b),
    }  # fmt: skip
    disagree = np.array([(a.damage_type, a.grade) != (c.damage_type, c.grade)
                         for a, c in zip(d.first, d.second, strict=True)])  # fmt: skip
    out["by_agreement"] = {
        name: {"damages": int(mask.sum()),
               **{w: _bootstrap(d.units, mean_difference(joint[w], single[w], mask), b)
                  for w in ("grade", "type")}}
        for name, mask in (("disagree", disagree), ("agree", ~disagree))
    }  # fmt: skip
    out["by_type"] = {}
    for t, n in Counter(d.gold_type.tolist()).most_common():
        if n < MIN_TYPE:
            break
        mask = d.gold_type == t
        out["by_type"][t] = {"damages": n, **{w: _bootstrap(d.units, mean_difference(joint[w], single[w], mask), b)
                                              for w in ("grade", "type")}}  # fmt: skip
    out["by_group"] = {g: {"damages": int((d.groups == g).sum()),
                           **{w: _bootstrap(d.units, mean_difference(joint[w], single[w], d.groups == g), b)
                              for w in ("grade", "type")}}
                       for g in sorted(set(d.groups.tolist())) if g}  # fmt: skip
    if reference is not None:
        ref_single = {w: (reference.hits(reference.first, w) + reference.hits(reference.second, w)) / 2
                      for w in ("grade", "type")}  # fmt: skip
        out["single_against_reference"] = {w: _bootstrap(d.units, mean_difference(single[w], ref_single[w]), b)
                                           for w in ("grade", "type")}  # fmt: skip
        if reference.joint:
            out["reference_joint"] = {w: _bootstrap(d.units, mean_difference(
                reference.hits(reference.joint, w), ref_single[w]), b) for w in ("grade", "type")}  # fmt: skip
    return out


def _scored(items: Sequence[Mapping[str, Any]], path: Path) -> dict[str, ScoredRow]:
    rows = score_rows(items, read_outputs(path))
    return {r.id: r for r in rows}


def run_config(config: Mapping[str, Any], config_dir: Path, *, n_boot: int,
               n_boot_described: int) -> dict[str, Any]:  # fmt: skip
    root = (config_dir / config["root"]).resolve()
    pmv = read_rows(root / config["rows"]["PMV"])
    pm = read_rows(root / config["rows"]["PM"])
    systems = {}
    for name, spec in config["systems"].items():
        joint = _scored(pmv, root / spec["PMV"]) if spec.get("PMV") else None
        single = _scored(pm, root / spec["PM"])
        systems[name] = (joint, single)
    main_joint, main_single = systems["MV"]
    d = damages(pmv, main_joint, main_single)
    reference = None
    if "Q35" in systems:
        ref_joint, ref_single = systems["Q35"]
        reference = damages(pmv, ref_joint or main_joint, ref_single)
        if ref_joint is None:
            reference.joint = []
    return evaluate(d, reference, n_boot=n_boot, n_boot_described=n_boot_described)


def summary(report: Mapping[str, Any]) -> str:
    t = report["tests"]

    def row(name: str, label: str) -> str:
        h = t[name]
        decision = "supported" if h["supported"] else "not supported"
        return (f"| {label} | {h['joint'] * 100:.1f} | {h['single'] * 100:.1f} | "
                f"{h['estimate'] * 100:+.1f} [{h['low'] * 100:+.1f}, {h['high'] * 100:+.1f}] | "
                f"{h['p_above']:.4f} | {h['p_holm']:.4f} | {decision} |")  # fmt: skip

    lines = ["| test | both (%) | one (%) | difference (pt) [95% CI] | one-sided p | Holm | decision |",
             "|---|---|---|---|---|---|---|", row("H1", "H1 grade"), row("H2", "H2 type")]  # fmt: skip
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--n-boot-described", type=int, default=2_000)
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    report = run_config(config, args.config.parent, n_boot=args.n_boot,
                        n_boot_described=args.n_boot_described)  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "multiview.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                             encoding="utf-8")  # fmt: skip
    (args.out / "summary.md").write_text(summary(report), encoding="utf-8")
    print(summary(report))


if __name__ == "__main__":
    main()
