r"""The history model's evaluation (plan P1, S3): does the previous photograph help?

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \\
        python -m cgm_ml.eval.history --config configs/history.yaml --out DIR

The history model (HIST: Qwen3.5-9B fine-tuned on E7's SFT rows plus the fit damages' two-photograph
rows, ``inspection_pairs.history_rows``) answers every current photograph of the confirm damages in
four settings: PM (the photograph and member), PMR (+ the previous record), PMRP (+ the previous
photograph, shown first) and PMRP-R (both photographs, without the previous record). The same base
fine-tuned without the history rows (Q35) answers PM and PMR. Every setting asks about the same
photographs (ids are record ids; a photograph listed twice under one damage counts once). A
photograph's **recorded change** (``meta.change``: worse, same, better) is its damage's, the current
record's degree against the previous record's.

Registered (docs/research/2026-10-25_p1_s3_preregistration.md), with a site-clustered bootstrap:

- **H1**: on photographs recorded worse, HIST's degree accuracy in PMRP minus in PMR (the previous
  photograph's effect when the record is given), one-sided p for a difference above 0;
- **H2**: the same difference on photographs recorded unchanged, non-inferior when the lower end of
  its 95% interval is above ``-MARGIN``;
- **H3**: per damage (its first previous and first current photograph, as in the audit), the AUROC
  between damages recorded worse and unchanged of the **joint** score minus that of the
  **post-classification comparison** (PCC), one-sided p for a difference above 0. The joint score is
  HIST's own change judgment from both photographs without the record: the mean, over its greedy
  answer and 8 samples in PMRP-R, of the progression's sign (progressed or new +1, no change 0,
  repaired -1; answers without a progression left out). The PCC is HIST reading each photograph
  alone (PM): the visible severity of the recorded damage on the current photograph minus on the
  previous one (``audit.visible_severity``, greedy + 8 samples). H1 and H3 are one family under Holm.

Degree accuracy is end-to-end (no damage or an unreadable answer = a, as ``score.metric_matrices``);
a missing output counts as an unreadable answer. Described beside the tests: accuracy per system x
setting and recorded change, type and joint (type and degree) accuracy, the copy-previous baseline
(the previous record's degree), anchoring (answers that give the previous record's degree where the
record changed), progression against the recorded change, paired differences between settings and
systems, the AUROCs for repairs (better against unchanged, downward), per damage type, without the
site holding most damages recorded worse, against the record's progression label (memo or derived)
instead of the degree change, per split group (ID, temporal, OOD), and the PCC of the audit's
reference rater (E7) on the same damages.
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
from sklearn.metrics import roc_auc_score

from alg.core.inspection_record.schema import DEGREES, Progression, Setting, parse_completion
from alg.core.inspection_record.scoring import gold_from_json
from alg.core.inspection_record.taxonomy import NO_DAMAGE
from cgm_ml.datasets.inspection_pairs import CONFIRM, read_jsonl_gz
from cgm_ml.eval.audit import Rater, _bootstrap, first_current, first_previous, load_rater
from cgm_ml.eval.sample_select import read_samples
from cgm_ml.eval.score import read_outputs
from cgm_ml.eval.statistics import holm

Array = NDArray[np.float64]
Mask = NDArray[np.bool_]
Statistic = Callable[[NDArray[np.int64]], float]

SETTINGS = {"PM": Setting.PM, "PMR": Setting.PMR, "PMRP": Setting.PMRP, "PMRP-R": Setting.PMRP}
CHANGES = ("same", "worse", "better")
MARGIN = 0.01  # H2: degree accuracy on unchanged records may drop by less than one point
ALPHA = 0.05
MIN_TYPE = 15  # damages recorded worse for a per-type AUROC (as the audit)
SIGN = {
    Progression.NEW: 1.0,
    Progression.PROGRESSED: 1.0,
    Progression.NO_CHANGE: 0.0,
    Progression.REPAIRED: -1.0,
}
GROUPS = {"test_id": "ID", "val": "ID", "calib": "ID", "test_temporal": "temporal",
          "test_ood_office": "OOD"}  # fmt: skip


@dataclass(frozen=True)
class Answer:
    damage_type: str | None
    degree: str  # end-to-end: a for no damage or an answer that does not parse
    progression: Progression | None


def read_answer(text: str, setting: Setting) -> Answer:
    out = parse_completion(text, setting, strict=False).output
    if out is None:
        return Answer(None, "a", None)
    degree = "a" if out.damage_type == NO_DAMAGE or out.degree not in DEGREES else out.degree
    return Answer(out.damage_type, degree, out.progression)


def change_score(answers: Sequence[str]) -> float:
    """The joint score of one photograph pair: mean progression sign over the answers that give one
    (NaN if none does)."""
    signs = [SIGN[a.progression] for a in (read_answer(t, Setting.PMRP) for t in answers)
             if a.progression is not None]  # fmt: skip
    return float(np.mean(signs)) if signs else float("nan")


def read_rows(path: Path) -> dict[str, dict[str, Any]]:
    """Rows by id, in file order; a photograph listed twice under one damage is one row."""
    rows: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows.setdefault(str(row["id"]), row)
    return rows


@dataclass
class Photos:
    """The confirm damages' current photographs and their records, one entry per id."""

    ids: list[str]
    units: list[str]
    change: NDArray[np.str_]
    gold_degree: NDArray[np.str_]
    gold_type: NDArray[np.str_]
    previous_degree: NDArray[np.str_]  # "" where the record has none
    progression: NDArray[np.str_]  # the record's (memo or derived), "" where none
    group: NDArray[np.str_]

    @classmethod
    def from_rows(cls, rows: Mapping[str, Mapping[str, Any]]) -> "Photos":
        ids = list(rows)
        golds = [gold_from_json(rows[i]["gold"]) for i in ids]
        metas = [rows[i]["meta"] for i in ids]
        return cls(
            ids=ids,
            units=[str(m["cluster"]) for m in metas],
            change=np.array([m["change"] for m in metas]),
            gold_degree=np.array([g.degree for g in golds]),
            gold_type=np.array([g.damage_type for g in golds]),
            previous_degree=np.array([m.get("previous_degree") or "" for m in metas]),
            progression=np.array([g.progression.value if g.progression else "" for g in golds]),
            group=np.array([GROUPS.get(m["split"], m["split"]) for m in metas]),
        )


@dataclass
class Run:
    """One system's greedy answers in one setting, aligned with ``Photos.ids``."""

    degree: NDArray[np.str_]
    damage_type: NDArray[np.str_]  # "" for an unreadable answer
    progression: NDArray[np.str_]  # "" where the answer gives none
    missing: int
    unreadable: int

    @classmethod
    def from_outputs(cls, photos: Photos, outputs: Mapping[str, str], setting: Setting) -> "Run":
        answers = [read_answer(outputs.get(i, ""), setting) for i in photos.ids]
        return cls(
            degree=np.array([a.degree for a in answers]),
            damage_type=np.array([a.damage_type or "" for a in answers]),
            progression=np.array([a.progression.value if a.progression else "" for a in answers]),
            missing=sum(i not in outputs for i in photos.ids),
            unreadable=sum(a.damage_type is None for a in answers),
        )

    def degree_hit(self, photos: Photos) -> Mask:
        return self.degree == photos.gold_degree

    def type_hit(self, photos: Photos) -> Mask:
        return self.damage_type == photos.gold_type


def accuracy(hit: Mask, mask: Mask) -> Statistic:
    def f(i: NDArray[np.int64]) -> float:
        m = mask[i]
        return float(hit[i][m].mean()) if m.any() else float("nan")

    return f


def difference(hit_b: Mask, hit_a: Mask, mask: Mask) -> Statistic:
    """B's accuracy minus A's on the same photographs."""

    def f(i: NDArray[np.int64]) -> float:
        m = mask[i]
        return float(hit_b[i][m].mean() - hit_a[i][m].mean()) if m.any() else float("nan")

    return f


def auroc(score: Array, positive: Mask, negative: Mask, sign: float = 1.0) -> Statistic:
    def f(i: NDArray[np.int64]) -> float:
        m = positive[i] | negative[i]
        y = positive[i][m].astype(int)
        if not 0 < y.sum() < len(y):
            return float("nan")
        return float(roc_auc_score(y, sign * score[i][m]))

    return f


def auroc_difference(
    score_b: Array, score_a: Array, positive: Mask, negative: Mask, sign: float = 1.0
) -> Statistic:
    fb, fa = auroc(score_b, positive, negative, sign), auroc(score_a, positive, negative, sign)
    return lambda i: fb(i) - fa(i)


@dataclass
class Damages:
    """Per confirm damage with both scores: its recorded change, site and the two change scores."""

    rows: list[Mapping[str, Any]]
    units: list[str]
    change: NDArray[np.str_]
    progression: NDArray[np.str_]  # the record's
    group: NDArray[np.str_]
    joint: Array
    pcc: Array

    def subset(self, keep: Sequence[int]) -> "Damages":
        idx = list(keep)
        return Damages([self.rows[i] for i in idx], [self.units[i] for i in idx],
                       self.change[idx], self.progression[idx], self.group[idx], self.joint[idx],
                       self.pcc[idx])  # fmt: skip


def damages(
    cross: Sequence[Mapping[str, Any]],
    joint_answers: Mapping[str, Sequence[str]],
    pm: Rater,
    groups: Mapping[str, str],
) -> tuple[Damages, int]:
    """The damages whose first current photograph has a joint score and whose two photographs both
    have a visible severity, and how many were left out."""
    kept, joint, pcc = [], [], []
    for r in cross:
        cur = r["current"][0]["record_id"]
        j = change_score(joint_answers.get(cur, []))
        p = pm.severity(first_previous(r), r["damage_type"])
        c = pm.severity(first_current(r), r["damage_type"])
        if np.isnan(j) or np.isnan(p) or np.isnan(c):
            continue
        kept.append(r)
        joint.append(j)
        pcc.append(c - p)
    out = Damages(
        rows=kept,
        units=[r["unit"] for r in kept],
        change=np.array([r["change"] for r in kept]),
        progression=np.array([r.get("progression") or "" for r in kept]),
        group=np.array([groups.get(r["current"][0]["record_id"], "") for r in kept]),
        joint=np.array(joint, dtype=float),
        pcc=np.array(pcc, dtype=float),
    )
    return out, len(cross) - len(kept)


def _aurocs(d: Damages, n_boot: int, *, null: float | None = None) -> dict[str, Any]:
    """Joint and PCC AUROCs for recorded worsening and repairs, and their differences."""
    worse, same, better = d.change == "worse", d.change == "same", d.change == "better"
    return {
        "damages": len(d.rows), "counts": dict(Counter(d.change.tolist())),
        "worsening": {
            "joint": _bootstrap(d.units, auroc(d.joint, worse, same), n_boot, null=0.5),
            "pcc": _bootstrap(d.units, auroc(d.pcc, worse, same), n_boot, null=0.5),
            "difference": _bootstrap(d.units, auroc_difference(d.joint, d.pcc, worse, same),
                                     n_boot, null=null),
        },
        "repair": {
            "joint": _bootstrap(d.units, auroc(d.joint, better, same, -1.0), n_boot, null=0.5),
            "pcc": _bootstrap(d.units, auroc(d.pcc, better, same, -1.0), n_boot, null=0.5),
            "difference": _bootstrap(
                d.units, auroc_difference(d.joint, d.pcc, better, same, -1.0), n_boot),
        },
    }  # fmt: skip


def _by_change(photos: Photos, hit: Mask, n_boot: int) -> dict[str, Any]:
    everyone = np.ones(len(photos.ids), dtype=bool)
    out = {"all": _bootstrap(photos.units, accuracy(hit, everyone), n_boot)}
    for c in CHANGES:
        out[c] = _bootstrap(photos.units, accuracy(hit, photos.change == c), n_boot)
    return out


def _paired(photos: Photos, hit_b: Mask, hit_a: Mask, n_boot: int) -> dict[str, Any]:
    everyone = np.ones(len(photos.ids), dtype=bool)
    out = {"all": _bootstrap(photos.units, difference(hit_b, hit_a, everyone), n_boot)}
    for c in CHANGES:
        out[c] = _bootstrap(photos.units, difference(hit_b, hit_a, photos.change == c), n_boot)
    return out


def _anchoring(photos: Photos, run: Run) -> dict[str, float]:
    """Where the record changed, the share of answers that give the previous record's degree."""
    out = {}
    for c in ("worse", "better"):
        m = (photos.change == c) & (photos.previous_degree != "")
        same = run.degree[m] == photos.previous_degree[m]
        out[c] = float(same.mean()) if m.any() else float("nan")
    return out


def _progression_table(photos: Photos, run: Run) -> dict[str, dict[str, int]]:
    return {c: dict(Counter(run.progression[photos.change == c].tolist())) for c in CHANGES}


def evaluate(
    photos: Photos,
    runs: Mapping[str, Mapping[str, Run]],
    dmg: Damages,
    *,
    n_boot: int = 10_000,
    n_boot_described: int = 2_000,
    reference: Mapping[str, Damages] | None = None,
) -> dict[str, Any]:
    """The registered tests and the described quantities (``runs``: system -> setting -> Run;
    HIST needs PM, PMR, PMRP and PMRP-R)."""
    hist = runs["HIST"]
    worse, same = photos.change == "worse", photos.change == "same"
    pmrp, pmr = hist["PMRP"].degree_hit(photos), hist["PMR"].degree_hit(photos)
    h1 = _bootstrap(photos.units, difference(pmrp, pmr, worse), n_boot, null=0.0)
    h2 = _bootstrap(photos.units, difference(pmrp, pmr, same), n_boot)
    h2["non_inferior"] = bool(h2["low"] > -MARGIN)
    h3 = _bootstrap(dmg.units, auroc_difference(dmg.joint, dmg.pcc, dmg.change == "worse",
                                                dmg.change == "same"), n_boot, null=0.0)  # fmt: skip
    adjusted = holm([h1["p_above"], h3["p_above"]])
    for h, p in zip((h1, h3), adjusted, strict=True):
        h["p_holm"] = p
        h["supported"] = bool(p < ALPHA)
    tests = {"H1": h1, "H2": h2, "H3": h3, "margin": MARGIN, "alpha": ALPHA, "n_boot": n_boot}
    # described: accuracy per system x setting, and the copy-previous baseline
    b = n_boot_described
    table: dict[str, Any] = {}
    for system, settings in runs.items():
        for setting, run in settings.items():
            hit = run.degree_hit(photos)
            table[f"{system} {setting}"] = {
                "degree": _by_change(photos, hit, b),
                "type": float(run.type_hit(photos).mean()),
                "joint": float((hit & run.type_hit(photos)).mean()),
                "anchoring": _anchoring(photos, run),
                "progression": _progression_table(photos, run),
                "missing": run.missing, "unreadable": run.unreadable,
            }  # fmt: skip
    copy = photos.previous_degree == photos.gold_degree
    table["copy previous"] = {"degree": _by_change(photos, copy, b)}
    pairs = [("HIST PMRP", "HIST PMR"), ("HIST PMRP-R", "HIST PM"), ("HIST PMRP", "HIST PM"),
             ("HIST PM", "Q35 PM"), ("HIST PMR", "Q35 PMR"), ("HIST PMRP", "Q35 PMR")]  # fmt: skip
    hits = {f"{s} {k}": r.degree_hit(photos) for s, settings in runs.items()
            for k, r in settings.items()}  # fmt: skip
    hits["copy previous"] = copy
    pairs.append(("HIST PMRP", "copy previous"))
    paired = {f"{x} - {y}": _paired(photos, hits[x], hits[y], b) for x, y in pairs
              if x in hits and y in hits}  # fmt: skip
    # described: the change scores
    scores: dict[str, Any] = {"all": _aurocs(dmg, b), "left_out": None}
    scores["by_type"] = {}
    for damage_type, n in Counter(r["damage_type"] for r, c in zip(dmg.rows, dmg.change, strict=True)
                                  if c == "worse").most_common():  # fmt: skip
        if n < MIN_TYPE:
            break
        keep = [i for i, r in enumerate(dmg.rows) if r["damage_type"] == damage_type]
        scores["by_type"][damage_type] = _aurocs(dmg.subset(keep), b)
    worst = Counter(u for u, c in zip(dmg.units, dmg.change, strict=True) if c == "worse")
    if worst:
        site, n = worst.most_common(1)[0]
        keep = [i for i, u in enumerate(dmg.units) if u != site]
        scores["without_largest_site"] = {"site_worse": n, **_aurocs(dmg.subset(keep), b)}
    scores["by_group"] = {g: _aurocs(dmg.subset([i for i, x in enumerate(dmg.group) if x == g]), b)
                          for g in sorted(set(dmg.group.tolist())) if g}  # fmt: skip
    progressed = np.isin(dmg.progression, ["progressed", "new"])
    unchanged = dmg.progression == "no_change"
    scores["record_progression"] = {
        "joint": _bootstrap(dmg.units, auroc(dmg.joint, progressed, unchanged), b),
        "pcc": _bootstrap(dmg.units, auroc(dmg.pcc, progressed, unchanged), b),
    }
    if reference:
        scores["reference_pcc"] = {}
        for name, ref in reference.items():
            w, s = ref.change == "worse", ref.change == "same"
            scores["reference_pcc"][name] = {
                "damages": len(ref.rows),
                "worsening": _bootstrap(ref.units, auroc(ref.pcc, w, s), b),
                "repair": _bootstrap(
                    ref.units, auroc(ref.pcc, ref.change == "better", s, -1.0), b
                ),
            }
    groups = {}
    for g in sorted(set(photos.group.tolist())):
        m = photos.group == g
        groups[g] = {"photos": int(m.sum()),
                     "H1_difference": _bootstrap(photos.units, difference(pmrp, pmr, worse & m), b),
                     "H2_difference": _bootstrap(photos.units, difference(pmrp, pmr, same & m), b)}  # fmt: skip
    return {"tests": tests, "photos": len(photos.ids),
            "counts": dict(Counter(photos.change.tolist())), "accuracy": table, "paired": paired,
            "change_scores": scores, "by_group": groups}  # fmt: skip


def reference_damages(cross: Sequence[Mapping[str, Any]], rater: Rater, keep: set[str]) -> Damages:
    """A reference rater's PCC on the same damages (``keep``: damage ids with both HIST scores)."""
    rows, pcc = [], []
    for r in cross:
        if r["damage"] not in keep:
            continue
        p = rater.severity(first_previous(r), r["damage_type"])
        c = rater.severity(first_current(r), r["damage_type"])
        if not (np.isnan(p) or np.isnan(c)):
            rows.append(r)
            pcc.append(c - p)
    n = len(rows)
    return Damages(rows, [r["unit"] for r in rows], np.array([r["change"] for r in rows]),
                   np.array([""] * n), np.array([""] * n), np.full(n, np.nan),
                   np.array(pcc, dtype=float))  # fmt: skip


def _greedy(spec: Mapping[str, Any], root: Path) -> dict[str, str]:
    return read_outputs(root / spec["greedy"])


def _answers(spec: Mapping[str, Any], root: Path) -> dict[str, list[str]]:
    """id -> greedy answer followed by the samples."""
    out = {k: [v] for k, v in _greedy(spec, root).items()}
    if spec.get("samples"):
        for k, v in read_samples(root / spec["samples"]).items():
            out.setdefault(k, []).extend(v)
    return out


def run_config(config: Mapping[str, Any], config_dir: Path, *, n_boot: int,
               n_boot_described: int) -> dict[str, Any]:  # fmt: skip
    root = (config_dir / config["root"]).resolve()
    rows = {name: read_rows(root / path) for name, path in config["rows"].items()}
    ids = list(rows["PM"])
    for name, r in rows.items():
        if list(r) != ids:
            msg = f"the {name} rows are not the PM rows' photographs in the same order"
            raise SystemExit(msg)
    photos = Photos.from_rows(rows["PM"])
    runs = {system: {setting: Run.from_outputs(photos, _greedy(spec, root), SETTINGS[setting])
                     for setting, spec in settings.items() if setting in SETTINGS}
            for system, settings in config["systems"].items()}  # fmt: skip
    hist = config["systems"]["HIST"]
    pm = load_rater({"greedy": [hist["PM"]["greedy"], hist["previous"]["greedy"]],
                     "samples": [hist["PM"]["samples"], hist["previous"]["samples"]]}, root)  # fmt: skip
    cross = [r for r in read_jsonl_gz(root / "pairs/cross.jsonl.gz") if r["role"] == CONFIRM]
    groups = dict(zip(photos.ids, photos.group.tolist(), strict=True))
    dmg, left_out = damages(cross, _answers(hist["PMRP-R"], root), pm, groups)
    reference = {}
    if config.get("reference"):
        ref_path = config_dir / config["reference"]["config"]
        ref_config = yaml.safe_load(ref_path.read_text(encoding="utf-8"))
        ref_root = (ref_path.parent / ref_config["root"]).resolve()
        name = config["reference"]["rater"]
        rater = load_rater(ref_config["raters"][name], ref_root)
        reference[name] = reference_damages(cross, rater, {r["damage"] for r in dmg.rows})
    report = evaluate(photos, runs, dmg, n_boot=n_boot, n_boot_described=n_boot_described,
                      reference=reference)  # fmt: skip
    report["change_scores"]["left_out"] = left_out
    return report


def summary(report: Mapping[str, Any]) -> str:
    """The registered tests and the main table as Markdown."""

    def ci(x: Mapping[str, float], pct: bool = True) -> str:
        k = 100 if pct else 1
        d = 1 if pct else 3
        return f"{x['estimate'] * k:+.{d}f} [{x['low'] * k:+.{d}f}, {x['high'] * k:+.{d}f}]"

    def tested(h: Mapping[str, Any]) -> str:
        decision = "supported" if h["supported"] else "not supported"
        return f"{h['p_above']:.4f} | {h['p_holm']:.4f} | {decision}"

    t = report["tests"]
    h2 = "non-inferior" if t["H2"]["non_inferior"] else "not shown"
    lines = [
        "| test | estimate [95% CI] | one-sided p | Holm | decision |",
        "|---|---|---|---|---|",
        f"| H1 PMRP - PMR, worse (pt) | {ci(t['H1'])} | {tested(t['H1'])} |",
        f"| H2 PMRP - PMR, same (pt) | {ci(t['H2'])} | - | - | {h2} "
        f"(margin {t['margin'] * 100:.1f}) |",
        f"| H3 joint - PCC AUROC, worse vs same | {ci(t['H3'], False)} | {tested(t['H3'])} |",
        "",
        "| system | all | same | worse | better | type | joint |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, row in report["accuracy"].items():
        d = row["degree"]
        cells = [f"{d[k]['estimate'] * 100:.1f}" for k in ("all", *CHANGES)]
        extra = [f"{row[k] * 100:.1f}" if k in row else "-" for k in ("type", "joint")]
        lines.append(f"| {name} | {' | '.join(cells)} | {' | '.join(extra)} |")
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
    (args.out / "history.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                           encoding="utf-8")  # fmt: skip
    (args.out / "summary.md").write_text(summary(report), encoding="utf-8")
    print(summary(report))


if __name__ == "__main__":
    main()
