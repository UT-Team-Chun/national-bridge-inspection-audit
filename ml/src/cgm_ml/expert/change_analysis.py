r"""What the experts saw on two photographs of one damage (plan P1, S1, section 4 of its
pre-registration; this analysis is registered in docs/research/2026-10-25_p1_s1_expert_preregistration.md).

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \\
        python -m cgm_ml.expert.change_analysis \\
        --study ../data/derived/inspection_vlm/v1/expert/change_study --answers RETURNED \\
        --sample ../docs/research/measurements/p1_audit/half_b_n8/expert_sample_E7.json \\
        --out ../docs/research/measurements/p1_expert_change

Inputs: the study's key (``key.jsonl`` of ``cgm_ml.expert.change_study``: item -> damage, kind, cell,
which photograph is the previous one), the returned workbooks (``<rater>_<nn>.xlsx``, read with
``read_change_workbook``) and the audit's two-phase sample (``expert_sample_E7.json``: each cell's
size). Q1 of a rating becomes a direction in time: the current photograph more severe (worse), the
previous one (better), the same, or none (unanswered or 判断できない). On a control (two photographs
of one inspection and one recorded grade) either photograph more severe is a false change (differ).
An item's share of a direction is over its decisive ratings (each item has two raters).

Estimates for the half-B damages. A cell h (recorded change x the audit rater's visible change)
holds N_h damages, n_h of them sampled; for a recorded change R the share seen in direction d is
sum over the cells of R of N_h x (mean item share of d in h) / sum of their N_h:

- prerequisite (repairs visible): among damages recorded better, the share seen better exceeds that
  among damages recorded unchanged;
- **E-H1** (net unrecorded deterioration): among damages recorded unchanged, the share seen worse
  minus the share seen better is above 0 (direction-symmetric noise cancels);
- **E-H2** (the audit rater agrees with the experts): Cohen's kappa between the experts' majority
  direction and the audit rater's (E7's visible change, the cell's second part: up, flat, down) on
  the sampled damages is above 0;
- described: the share seen worse among damages recorded unchanged (E1), not seen worse among those
  recorded worse (E2), seen better among those recorded better (E3), the controls' false-change
  rate (the experts' noise floor), Krippendorff's alpha between the raters (direction, nominal;
  grades, ordinal), the experts' grades against the records' (current photograph against the
  current grade, previous against the previous grade: exact share and QWK), and the same estimates
  with 判断できない counted as the same and with a site-clustered bootstrap.

Intervals and one-sided p-values: stratified bootstrap of the items within each cell and of the
controls (B = ``--n-boot``, seed 0); E-H1 and E-H2 under Holm at 0.05, interpreted only when the
prerequisite holds. Writes ``change_analysis.json`` and ``change_analysis.md``.

Checks (added 2026-11-30, before any workbook was made; change log of the pre-registration),
described only, never in the tests: the attention rows passed per rater (Q1 同程度 and Q4 同じ場所 on
one photograph shown twice), the same direction on a repeated item (test-retest, with kappa), the
answers to Q4 (same place) and Q5 (taken first: the share of decisive answers that name the earlier
photograph), and the estimates again without the raters who passed under half of their attention
rows and without the items every decisive rater saw as two different places.

Added 2026-12-07 (before any workbook was made; change log of the pre-registration, items (1)-(4)),
outside the Holm family and described only:

- **Substantive agreement** (``validity``): beside the unweighted kappa of E-H2, ``kappa_ipw`` (the
  3 x 3 table of E7's visible change against the experts' majority direction, ties out, each item
  weighted N_h / m_h, m_h the items of cell h with a majority) and ``auroc_worse`` /
  ``auroc_better`` (E7's continuous visible change ``delta_v``, and its negative, separating majority
  worse, or better, from majority same; each pair counted with the product of its items' weights,
  ties one half; not reported when either side has under ``MIN_AUROC`` items), with the unweighted
  values for reference. 95% intervals: site units (``cluster``) resampled with replacement within
  each cell, the weights recomputed in each replicate (B = ``--n-boot``, seed 0).
  ``substantive_agreement`` holds when the prerequisite is met and the lower bound of
  ``auroc_worse`` exceeds 0.60 or that of ``kappa_ipw`` exceeds 0.20; the same again with 判断できない
  counted as the same (``unclear_as_same``).
- **By damage type** (``by_type``): those quantities, Krippendorff's alpha, the share of Q4 answers
  saying 同じ場所 and E1-E3 (the same weights) for every item, 腐食 (``corrosion``) and ひびわれ
  (``cracking``), with the items per cell; the criterion applied per type, described.
- **By cohort** (``by_cohort``): the items carry a ``cohort``; the prerequisite, E-H1, E-H2 and the
  estimates above are Kanto's alone (``kanto``, confirmatory), and the Chubu stratum (``chubu``) is
  read on its own cells' sizes (the key's ``stratum_size`` or ``--chubu-sample``) as a pre-specified
  secondary reading: E1-E3, the controls' false changes, the prerequisite and the blocks above,
  never decided and never pooled with Kanto.
- **One photograph** (``single_photo``, per cohort, on the cross items' photographs, each once):
  for photographs recorded 腐食, the raters' agreement on the Q2/Q3 grade (ordinal alpha, exact),
  E7's mean visible severity by the experts' majority grade and by the recorded grade on the same
  photographs, the AUROCs of adjacent grades and of b against d, and the experts' grades against
  the record (exact, QWK); and from Q6/Q7, the weighted share of photographs recorded 腐食 that the
  experts' majority calls 防食機能の劣化だけ, beside the share of E7's answers on them naming
  防食機能の劣化, kappa between the two majorities (corrosion or coating only) and the raters'
  nominal alpha (the same for photographs recorded 防食機能の劣化, described).

Revised 2026-12-08 (before any workbook was made; change log of the pre-registration), the
prerequisite, E-H1, E-H2, their Holm family and the ``substantive_agreement`` rule unchanged:

- ``validity``'s bootstrap needs ``MIN_AUROC`` items a side in every replicate too (a replicate
  short of them gives NaN, never a spike at 0 or 1).
- The per-type blocks (``corrosion``, ``cracking``) weight cell by type: N_{h,t} / m_{h,t}, with
  N_{h,t} the key's ``stratum_type_size`` (the first phase's damages of cell h and type t) when
  known, else N_h n_{h,t} / n_h (n_h the cell's sampled items, n_{h,t} those of the type), m_{h,t}
  the type's items of the cell with a majority (kappa_IPW, AUROCs) or with a decisive rating
  (E1-E3, the scores below). With every item decided and no ``stratum_type_size`` this is N_h / n_h,
  the weight before; the type's own ties and 判断できない no longer borrow the other type's weight.
  ``all`` keeps N_h / m_h.
- ``joint_site_bootstrap`` (described, beside the registered within-cell intervals): whole site
  units resampled across every cell at once, so a site's items in different cells move together.
- Ties kept (described): S_human = (n_worse - n_better) / n_decisive per item, in [-1, 1];
  ``auroc_worse_tie_inclusive`` (delta_v separating S_human > 0 from S_human = 0, decisive weights,
  ``MIN_AUROC`` items a side; and unweighted) and ``corr_delta_human_ipw`` (weighted Pearson of
  delta_v and S_human), so the 1-1 splits of two raters count instead of dropping out.
- Q6/Q7 (``boundary``) is read per item and side, each weighted by its own cell (a photograph that
  two items show counts in each, so the result does not depend on the order of the items), with the
  five answers (``BOUNDARY_SUBCODES``) broken down beside the two sides.
"""

import argparse
import dataclasses
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from alg.core.inspection_record.schema import DEGREES
from cgm_ml.datasets.inspection_pairs import read_jsonl_gz
from cgm_ml.eval.audit_strata import auroc, refuse_unfiltered_chubu
from cgm_ml.eval.statistics import holm
from cgm_ml.expert.analysis import cohen_kappa, krippendorff_alpha
from cgm_ml.expert.change_workbook import (
    BOUNDARY_CODES,
    BOUNDARY_SUBCODES,
    ChangeAnswer,
    read_change_workbook,
)

WORSE, SAME, BETTER, DIFFER = "worse", "same", "better", "differ"
CHANGES = (WORSE, SAME, BETTER)
DIRECTIONS = (WORSE, SAME, BETTER, DIFFER)
VISIBLE = {"up": WORSE, "flat": SAME, "down": BETTER}  # the audit rater's visible change
UNSURE = "判断できない"
ALPHA = 0.05
SAME_PLACE, OTHER_PLACE = "同じ場所", "違う場所"
ATTENTION_PASS = 0.5  # a rater passing under this share of their attention rows is flagged
KANTO, CHUBU = "kanto", "chubu"
COHORTS = (KANTO, CHUBU)
CORROSION, CRACKING, COATING = "腐食", "ひびわれ", "防食機能の劣化"
TYPE_GROUPS: dict[str, str | None] = {"all": None, "corrosion": CORROSION, "cracking": CRACKING}
MIN_AUROC = 10  # items with a majority of worse (better) and of the same for an AUROC
SUBSTANTIVE_AUROC = 0.60  # the lower bound of AUROC_worse above this: substantive agreement
SUBSTANTIVE_KAPPA = 0.20  # or the lower bound of kappa_IPW above this (Landis and Koch's slight)
GRADE_PAIRS = (("b", "c"), ("c", "d"), ("d", "e"), ("b", "d"))
BOUNDARY_SIDES = ("corrosion", "coating_only")  # the two answers kappa compares
SUBSIDES = ("corrosion_deep", "corrosion_surface", "coating_only", "neither")  # Q6/Q7 broken down
TIE = 1e-12  # |S_human| at or under this is no change
SIDE_FIELDS = {"previous": "g0", "current": "g1"}  # the record's grade of each photograph


def direction(answer: str | None, first_is_previous: bool | None, *, unsure_as_same: bool = False
              ) -> str | None:  # fmt: skip
    """Q1 as a direction in time (``first_is_previous`` None for a control)."""
    if answer is None:
        return None
    if answer == UNSURE:
        return SAME if unsure_as_same else None
    if answer == "同程度":
        return SAME
    if first_is_previous is None:
        return DIFFER
    first_more = answer == "写真 1"
    if first_is_previous:
        return BETTER if first_more else WORSE
    return WORSE if first_more else BETTER


@dataclass(frozen=True)
class Item:
    """A row of the study with its ratings (rater, answer)."""

    item_id: str
    kind: str  # cross, control, or the checks: attention, repeat
    damage: str
    cell: str
    first_is_previous: bool | None
    ratings: tuple[tuple[str, ChangeAnswer], ...]
    of: str | None = None  # a check: the item it comes from
    info: Mapping[str, Any] = field(default_factory=dict, compare=False, repr=False)  # key row

    @property
    def cohort(self) -> str:
        return str(self.info.get("cohort") or KANTO)

    @property
    def damage_type(self) -> str | None:
        v = self.info.get("damage_type")
        return str(v) if v else None

    @property
    def delta_v(self) -> float | None:
        """E7's visible change (current minus previous visible severity), when the key has it."""
        v = self.info.get("delta_v")
        return float(v) if v is not None and math.isfinite(float(v)) else None

    def sides(self) -> tuple[str, str]:
        """What photographs 1 and 2 are: previous and current (in the row's order) on a cross item,
        first and second on a control."""
        if self.first_is_previous is None:
            return ("first", "second")
        return ("previous", "current") if self.first_is_previous else ("current", "previous")

    def photo_id(self, side: str) -> str:
        v = self.info.get(side)
        if v is None:
            return f"{self.item_id}:{side}"
        return f"prev:{v}" if side == "previous" else f"cur:{v}"

    def directions(self, *, unsure_as_same: bool = False) -> list[str]:
        out = [direction(a.more_severe, self.first_is_previous, unsure_as_same=unsure_as_same)
               for _, a in self.ratings]  # fmt: skip
        return [d for d in out if d is not None]

    def shares(self, *, unsure_as_same: bool = False) -> dict[str, float] | None:
        dirs = self.directions(unsure_as_same=unsure_as_same)
        return {d: dirs.count(d) / len(dirs) for d in DIRECTIONS} if dirs else None

    def majority(self, *, unsure_as_same: bool = False) -> str | None:
        """The direction most of its decisive ratings give; None on a tie or without one."""
        counts = Counter(self.directions(unsure_as_same=unsure_as_same)).most_common()
        if not counts or (len(counts) > 1 and counts[0][1] == counts[1][1]):
            return None
        return counts[0][0]

    def grades(self) -> tuple[list[str], list[str]]:
        """The experts' grades of the (previous, current) photographs; controls: (first, second)."""
        previous, current = [], []
        for _, a in self.ratings:
            first, second = a.grade_first, a.grade_second
            if self.first_is_previous is False:
                first, second = second, first
            if first in DEGREES:
                previous.append(first)
            if second in DEGREES:
                current.append(second)
        return previous, current


def read_answers(answers_dir: Path) -> tuple[dict[str, list[tuple[str, ChangeAnswer]]], list[str]]:
    """item -> [(rater, answer)] from every returned workbook ``<rater>_<nn>.xlsx``."""
    out: dict[str, list[tuple[str, ChangeAnswer]]] = defaultdict(list)
    files = sorted(answers_dir.glob("*.xlsx"))
    for path in files:
        rater = path.stem.rsplit("_", 1)[0]
        for answer in read_change_workbook(path):
            out[answer.item_id].append((rater, answer))
    return dict(out), [p.name for p in files]


def load_items(key: Sequence[Mapping[str, Any]],
               answers: Mapping[str, Sequence[tuple[str, ChangeAnswer]]]) -> list[Item]:  # fmt: skip
    return [
        Item(
            str(k["item_id"]),
            str(k["kind"]),
            str(k["damage"]),
            str(k["cell"]),
            k.get("first_is_previous") if k["kind"] in ("cross", "repeat") else None,
            tuple(answers.get(str(k["item_id"]), ())),
            str(k["of"]) if k.get("of") else None,
            dict(k),
        )  # fmt: skip
        for k in key
    ]


def cluster_of(it: Item, records: Mapping[str, Mapping[str, Any]]) -> str:
    """The item's site unit: the key's ``cluster``, else the record's ``unit``, else the damage."""
    v = it.info.get("cluster") or records.get(it.damage, {}).get("unit")
    return str(v) if v else it.damage


def recorded_grade(it: Item, side: str, records: Mapping[str, Mapping[str, Any]]) -> str | None:
    """The recorded grade of one photograph: the key's ``recorded_grades``, else the record's
    (g0 for the previous photograph, g1 for the current, a control's ``degree``)."""
    v = (it.info.get("recorded_grades") or {}).get(side)
    if v is None:
        v = records.get(it.damage, {}).get(SIDE_FIELDS.get(side, "degree"))
    return str(v) if v is not None else None


Estimates = dict[str, Any]


def estimate(cross: Sequence[Item], controls: Sequence[Item], sizes: Mapping[str, int], *,
             unsure_as_same: bool = False) -> Estimates:  # fmt: skip
    """The population shares by recorded change and the derived quantities, from these items."""
    by_cell: dict[str, list[dict[str, float]]] = defaultdict(list)
    for it in cross:
        s = it.shares(unsure_as_same=unsure_as_same)
        if s is not None:
            by_cell[it.cell].append(s)
    theta: dict[str, dict[str, float]] = {}
    for recorded in CHANGES:
        num = dict.fromkeys(CHANGES, 0.0)
        den = 0.0
        for cell, shares in by_cell.items():
            if cell.split("|", 1)[0] != recorded or not shares:
                continue
            for d in CHANGES:
                num[d] += sizes[cell] * float(np.mean([s[d] for s in shares]))
            den += sizes[cell]
        theta[recorded] = {d: num[d] / den if den else math.nan for d in CHANGES}
    false = [s[DIFFER] for s in (c.shares(unsure_as_same=unsure_as_same) for c in controls) if s]
    pairs = [(VISIBLE[it.cell.split("|", 1)[1]], it.majority(unsure_as_same=unsure_as_same))
             for it in cross]  # fmt: skip
    pairs = [(a, b) for a, b in pairs if b is not None]
    return {
        "theta": theta,
        "repairs_contrast": theta[BETTER][BETTER] - theta[SAME][BETTER],
        "E1": theta[SAME][WORSE],
        "E1_net": theta[SAME][WORSE] - theta[SAME][BETTER],
        "E2": 1 - theta[WORSE][WORSE],
        "E3": theta[BETTER][BETTER],
        "control_false_change": float(np.mean(false)) if false else math.nan,
        "kappa_rater": cohen_kappa([a for a, _ in pairs], [b for _, b in pairs]),
        "kappa_n": len(pairs),
    }


SCALARS = ("repairs_contrast", "E1", "E1_net", "E2", "E3", "control_false_change", "kappa_rater")


def bootstrap(cross: Sequence[Item], controls: Sequence[Item], sizes: Mapping[str, int],
              n_boot: int, *, seed: int = 0, by_site: Mapping[str, str] | None = None,
              unsure_as_same: bool = False) -> dict[str, NDArray[np.float64]]:  # fmt: skip
    """Replicates of the scalars: items resampled within their cell (and the controls), or, with
    ``by_site`` (damage -> site), whole sites resampled."""
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {k: [] for k in SCALARS}
    cells: dict[str, list[Item]] = defaultdict(list)
    for it in cross:
        cells[it.cell].append(it)
    sites: dict[str, list[Item]] = defaultdict(list)
    if by_site is not None:
        for it in (*cross, *controls):
            sites[by_site.get(it.damage, it.damage)].append(it)
    names = sorted(sites)
    for _ in range(n_boot):
        if by_site is None:
            boot = [it for items in cells.values()
                    for it in (items[i] for i in rng.integers(0, len(items), len(items)))]  # fmt: skip
            ctrl = (
                [controls[i] for i in rng.integers(0, len(controls), len(controls))]
                if controls
                else []
            )
        else:
            chosen = [
                it for i in rng.integers(0, len(names), len(names)) for it in sites[names[i]]
            ]
            boot = [it for it in chosen if it.kind == "cross"]
            ctrl = [it for it in chosen if it.kind == "control"]
        e = estimate(boot, ctrl, sizes, unsure_as_same=unsure_as_same)
        for k in SCALARS:
            draws[k].append(e[k])
    return {k: np.array(v, dtype=float) for k, v in draws.items()}


def interval(estimate_value: float, draws: NDArray[np.float64], null: float | None = None
             ) -> dict[str, float]:  # fmt: skip
    finite = draws[np.isfinite(draws)]
    out = {"estimate": float(estimate_value),
           "low": float(np.quantile(finite, 0.025)) if finite.size else math.nan,
           "high": float(np.quantile(finite, 0.975)) if finite.size else math.nan}  # fmt: skip
    if null is not None:
        out["p_above"] = float(np.mean(finite <= null)) if finite.size else math.nan
    return out


def _qwk(gold: Sequence[str], answer: Sequence[str]) -> float:
    """Quadratic weighted kappa on the letters a-e."""
    if not gold:
        return math.nan
    k = len(DEGREES)
    cm = np.zeros((k, k))
    for g, a in zip(gold, answer, strict=True):
        cm[DEGREES.index(g), DEGREES.index(a)] += 1
    w = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    expected = np.outer(cm.sum(1), cm.sum(0)) / cm.sum()
    denominator = (w * expected).sum()
    return float(1 - (w * cm).sum() / denominator) if denominator else math.nan


def grade_agreement(
    cross: Sequence[Item], records: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """The experts' grades against the records': the previous photograph against the previous grade
    and the current one against the current grade, over every rating that gives a grade."""
    out: dict[str, Any] = {}
    for side in ("previous", "current"):
        gold, answer = [], []
        for it in cross:
            recorded = recorded_grade(it, side, records)
            if recorded not in DEGREES:
                continue
            grades = it.grades()[0 if side == "previous" else 1]
            gold += [recorded] * len(grades)
            answer += grades
        exact = (
            float(np.mean([g == a for g, a in zip(gold, answer, strict=True)]))
            if gold
            else math.nan
        )
        out[side] = {"ratings": len(gold), "exact": exact, "qwk": _qwk(gold, answer)}
    return out


def inter_rater(items: Sequence[Item]) -> dict[str, Any]:
    """Krippendorff's alpha between an item's raters: direction (nominal) and grades (ordinal)."""
    directions = [[direction(a.more_severe, it.first_is_previous) for _, a in it.ratings]
                  for it in items]  # fmt: skip
    grade_units = []
    for it in items:
        grade_units.append(
            [a.grade_first if a.grade_first in DEGREES else None for _, a in it.ratings]
        )
        grade_units.append(
            [a.grade_second if a.grade_second in DEGREES else None for _, a in it.ratings]
        )
    return {
        "direction_alpha": krippendorff_alpha(directions),
        "grade_alpha": krippendorff_alpha(grade_units, levels=DEGREES),
    }


def _without(items: Sequence[Item], raters: set[str]) -> list[Item]:
    """The items with the ratings of ``raters`` left out."""
    return [dataclasses.replace(it, ratings=tuple((r, a) for r, a in it.ratings if r not in raters))
            for it in items]  # fmt: skip


def checks(items: Sequence[Item], sizes: Mapping[str, int], n_boot: int) -> dict[str, Any]:
    """The described checks on the raters and the sensitivity estimates they lead to (the
    attention rows and repeats of every cohort; Q4, Q5 and the estimates on Kanto's items)."""
    cross = [it for it in items if it.kind == "cross" and it.cohort == KANTO]
    controls = [it for it in items if it.kind == "control" and it.cohort == KANTO]
    out: dict[str, Any] = {}
    seen: dict[str, list[bool]] = defaultdict(list)
    for it in items:
        if it.kind == "attention":
            for rater, a in it.ratings:
                if a.more_severe is not None or a.same_place is not None:
                    seen[rater].append(a.more_severe == "同程度" and a.same_place == SAME_PLACE)
    flagged = {r for r, v in seen.items() if v and float(np.mean(v)) < ATTENTION_PASS}
    out["attention"] = {"raters": {r: {"rows": len(v), "passed": int(sum(v))}
                                   for r, v in sorted(seen.items())},
                        "flagged": sorted(flagged)}  # fmt: skip
    by_item = {it.item_id: it for it in items}
    same, retest = 0, []
    for it in items:
        if it.kind != "repeat" or it.of not in by_item:
            continue
        first = dict(by_item[it.of].ratings)
        for rater, a in it.ratings:
            if rater not in first:
                continue
            d0 = direction(first[rater].more_severe, by_item[it.of].first_is_previous)
            d1 = direction(a.more_severe, it.first_is_previous)
            if d0 is not None and d1 is not None:
                retest.append((d0, d1))
                same += d0 == d1
    out["repeat"] = {"pairs": len(retest), "same_direction": same / len(retest) if retest else math.nan,
                     "kappa": cohen_kappa([a for a, _ in retest], [b for _, b in retest])
                     if retest else math.nan}  # fmt: skip
    places = Counter(a.same_place for it in cross for _, a in it.ratings if a.same_place)
    other = {it.item_id for it in cross
             if (v := [a.same_place for _, a in it.ratings if a.same_place in (SAME_PLACE, OTHER_PLACE)])
             and all(x == OTHER_PLACE for x in v)}  # fmt: skip
    out["same_place"] = {"answers": dict(places), "items_seen_as_two_places": len(other)}
    guesses: dict[str, list[bool]] = defaultdict(list)
    for it in cross:
        for _, a in it.ratings:
            if a.earlier in ("写真 1", "写真 2") and it.first_is_previous is not None:
                correct = (a.earlier == "写真 1") == it.first_is_previous
                guesses[it.cell.split("|", 1)[0]].append(correct)
    flat = [g for v in guesses.values() for g in v]
    out["earlier"] = {"decisive": len(flat), "named_the_earlier": float(np.mean(flat)) if flat else math.nan,
                      "by_recorded_change": {k: {"decisive": len(v), "named_the_earlier": float(np.mean(v))}
                                             for k, v in sorted(guesses.items())},
                      "controls_decisive": sum(a.earlier in ("写真 1", "写真 2")
                                               for it in controls for _, a in it.ratings)}  # fmt: skip

    def again(c: Sequence[Item], k: Sequence[Item]) -> dict[str, Any]:
        e = estimate(c, k, sizes)
        draws = bootstrap(c, k, sizes, n_boot)
        return {s: interval(e[s], draws[s]) for s in SCALARS}

    out["without_flagged_raters"] = (
        again(_without(cross, flagged), _without(controls, flagged)) if flagged else None
    )
    out["without_two_places"] = (
        again([it for it in cross if it.item_id not in other], controls) if other else None
    )
    return out


# --- 2026-12-07 (change log items (1)-(4)): substantive agreement, types, cohorts, one photograph --

NULL_ZERO = ("repairs_contrast", "E1_net", "kappa_rater")  # one-sided p against 0
VALIDITY = ("kappa", "kappa_ipw", "auroc_worse", "auroc_worse_unweighted", "auroc_better",
            "auroc_better_unweighted", "E1", "E1_net", "E2", "E3",
            "auroc_worse_tie_inclusive", "auroc_worse_tie_inclusive_unweighted",
            "corr_delta_human_ipw")  # fmt: skip


def type_of(it: Item, records: Mapping[str, Mapping[str, Any]]) -> str | None:
    """The recorded damage type: the key's, else the record's."""
    v = it.damage_type or records.get(it.damage, {}).get("damage_type")
    return str(v) if v else None


def human_score(it: Item, *, unsure_as_same: bool = False) -> float | None:
    """S_human: (seen worse - seen better) / decisive ratings, in [-1, 1]; None without one.
    Two raters split worse and better give 0, worse and the same +0.5."""
    s = it.shares(unsure_as_same=unsure_as_same)
    return None if s is None else s[WORSE] - s[BETTER]


def _table_kappa(a: NDArray[np.int64], b: NDArray[np.int64], w: NDArray[np.float64]) -> float:
    """Cohen's kappa from the (weighted) 3 x 3 table of the codes ``a`` x ``b``."""
    table = np.zeros((len(CHANGES), len(CHANGES)))
    np.add.at(table, (a, b), w)
    total = table.sum()
    if total <= 0:
        return math.nan
    observed = np.trace(table) / total
    expected = float(table.sum(axis=1) @ table.sum(axis=0)) / total**2
    return math.nan if expected >= 1 - 1e-12 else float((observed - expected) / (1 - expected))


def weighted_auroc(positive: NDArray[np.float64], w_positive: NDArray[np.float64],
                   negative: NDArray[np.float64], w_negative: NDArray[np.float64]) -> float:  # fmt: skip
    """P(positive > negative) + P(tie) / 2, each pair counted with the product of its weights."""
    total = float(w_positive.sum() * w_negative.sum())
    if not (len(positive) and len(negative)) or total <= 0:
        return math.nan
    diff = positive[:, None] - negative[None, :]
    wins = (diff > 0) + 0.5 * (diff == 0)
    return float(w_positive @ wins @ w_negative / total)


def _ipw(stratum: NDArray[np.int64], keep: NDArray[np.bool_], size: NDArray[np.float64]
         ) -> NDArray[np.float64]:  # fmt: skip
    """N_h / m_h on the kept items (m_h: the kept items of cell h), 0 on the others."""
    m = np.bincount(stratum[keep], minlength=len(size)).astype(float)
    return np.where(keep, size[stratum] / np.maximum(m[stratum], 1.0), 0.0)


def _ipw_type(stratum: NDArray[np.int64], member: NDArray[np.bool_], keep: NDArray[np.bool_],
              size: NDArray[np.float64], type_size: NDArray[np.float64]) -> NDArray[np.float64]:  # fmt: skip
    """Cell-by-type weights N_{h,t} / m_{h,t} on the kept members (one type), 0 on the others.
    N_{h,t} is ``type_size`` where known (the key's ``stratum_type_size``), else N_h n_{h,t} / n_h:
    n_h the items of cell h, n_{h,t} the members among them, m_{h,t} the kept members."""
    n = np.bincount(stratum, minlength=len(size)).astype(float)
    n_type = np.bincount(stratum[member], minlength=len(size)).astype(float)
    m_type = np.bincount(stratum[member & keep], minlength=len(size)).astype(float)
    estimated = size * n_type / np.maximum(n, 1.0)
    population = np.where(np.isfinite(type_size), type_size, estimated[stratum])
    return np.where(member & keep, population / np.maximum(m_type[stratum], 1.0), 0.0)


def weighted_corr(x: NDArray[np.float64], y: NDArray[np.float64], w: NDArray[np.float64]) -> float:
    """Pearson's correlation of ``x`` and ``y``, each point counted with its weight; NaN when
    either is constant on the weighted points."""
    on = w > 0
    if on.sum() < 2 or np.ptp(x[on]) == 0 or np.ptp(y[on]) == 0:
        return math.nan
    x, y, w = x[on], y[on], w[on] / w[on].sum()
    dx, dy = x - w @ x, y - w @ y
    denominator = math.sqrt(float(w @ (dx * dx)) * float(w @ (dy * dy)))
    return float(w @ (dx * dy)) / denominator if denominator > 0 else math.nan


@dataclass(frozen=True)
class CrossArrays:
    """One cohort's cross items as arrays, for the validity quantities and their bootstrap."""

    stratum: NDArray[np.int64]  # the item's cell (index into ``size``)
    size: NDArray[np.float64]  # N_h of each cell
    recorded: NDArray[np.int64]  # the cell's recorded change: 0 worse, 1 same, 2 better
    visible: NDArray[np.int64]  # E7's visible change in the same codes (up, flat, down)
    majority: NDArray[np.int64]  # the experts' majority direction, -1 without one
    shares: NDArray[np.float64]  # (n, 3) the item's shares of worse, same, better; NaN undecided
    delta: NDArray[np.float64]  # E7's continuous visible change, NaN when the key lacks it
    groups: dict[str, NDArray[np.bool_]]  # TYPE_GROUPS name -> its items
    blocks: tuple[tuple[NDArray[np.int64], ...], ...]  # per cell, the items of each site unit
    type_size: NDArray[np.float64]  # N_{h,t} of the item's cell and type (the key's), NaN unknown
    sites: tuple[NDArray[np.int64], ...]  # the items of each site unit, over every cell

    @classmethod
    def of(cls, cross: Sequence[Item], sizes: Mapping[str, int],
           records: Mapping[str, Mapping[str, Any]], *, unsure_as_same: bool = False
           ) -> "CrossArrays":  # fmt: skip
        cells = sorted({it.cell for it in cross})
        index = {c: i for i, c in enumerate(cells)}
        stratum = np.array([index[it.cell] for it in cross], dtype=np.int64)
        majority, shares = [], []
        for it in cross:
            m = it.majority(unsure_as_same=unsure_as_same)
            majority.append(CHANGES.index(m) if m in CHANGES else -1)
            s = it.shares(unsure_as_same=unsure_as_same)
            shares.append([s[d] for d in CHANGES] if s else [math.nan] * len(CHANGES))
        blocks = []
        for h in range(len(cells)):
            units: dict[str, list[int]] = defaultdict(list)
            for i in np.flatnonzero(stratum == h):
                units[cluster_of(cross[i], records)].append(int(i))
            blocks.append(tuple(np.array(v, dtype=np.int64) for _, v in sorted(units.items())))
        sites: dict[str, list[int]] = defaultdict(list)
        for i, it in enumerate(cross):
            sites[cluster_of(it, records)].append(i)
        type_size = []
        for it in cross:
            v = it.info.get("stratum_type_size")
            type_size.append(float(v) if v is not None and math.isfinite(float(v)) else math.nan)
        types = [type_of(it, records) for it in cross]
        return cls(
            stratum=stratum,
            size=np.array([float(sizes[c]) for c in cells]),
            recorded=np.array([CHANGES.index(it.cell.split("|", 1)[0]) for it in cross], dtype=np.int64),
            visible=np.array([CHANGES.index(VISIBLE[it.cell.split("|", 1)[1]]) for it in cross],
                             dtype=np.int64),
            majority=np.array(majority, dtype=np.int64),
            shares=np.array(shares, dtype=float).reshape(len(cross), len(CHANGES)),
            delta=np.array([math.nan if it.delta_v is None else it.delta_v for it in cross]),
            groups={name: np.array([t is None or x == t for x in types], dtype=bool)
                    for name, t in TYPE_GROUPS.items()},
            blocks=tuple(blocks),
            type_size=np.array(type_size, dtype=float),
            sites=tuple(np.array(v, dtype=np.int64) for _, v in sorted(sites.items())),
        )  # fmt: skip

    def within_cells(self, rng: np.random.Generator) -> NDArray[np.int64]:
        """A replicate: in every cell, its site units drawn with replacement (the registered
        stratified cluster bootstrap)."""
        return np.concatenate([blocks[j] for blocks in self.blocks
                               for j in rng.integers(0, len(blocks), len(blocks))])  # fmt: skip

    def joint_sites(self, rng: np.random.Generator) -> NDArray[np.int64]:
        """A replicate: the site units drawn with replacement over every cell at once, each with
        all its items (a site in several cells keeps them together)."""
        return np.concatenate([self.sites[j] for j in rng.integers(0, len(self.sites), len(self.sites))])  # fmt: skip

    def values(self, idx: NDArray[np.int64], *, minimum: int) -> dict[str, dict[str, float]]:
        """The validity quantities of every group on the items ``idx`` (a replicate repeats some),
        the weights computed on them; an AUROC or a correlation needs ``minimum`` items on each
        side. ``all`` is weighted N_h / m_h, a type N_{h,t} / m_{h,t} (``_ipw_type``)."""
        st, maj, vis, rec = (
            self.stratum[idx],
            self.majority[idx],
            self.visible[idx],
            self.recorded[idx],
        )
        delta, shares, type_size = self.delta[idx], self.shares[idx], self.type_size[idx]
        decided = maj >= 0
        decisive = ~np.isnan(shares[:, 0])
        human = shares[:, 0] - shares[:, 2]  # S_human: (worse - better) / decisive, NaN without
        out = {}
        for name, members in self.groups.items():
            g = members[idx]
            if name == "all":  # kappa_IPW and the AUROCs: m_h items with a majority; E1-E3 as
                w = _ipw(st, decided, self.size)  # ``estimate``: items with a decisive rating
                w_share = _ipw(st, decisive, self.size)
            else:
                w = _ipw_type(st, g, decided, self.size, type_size)
                w_share = _ipw_type(st, g, decisive, self.size, type_size)
            d = g & decided
            v = {"kappa": _table_kappa(vis[d], maj[d], np.ones(int(d.sum()))),
                 "kappa_ipw": _table_kappa(vis[d], maj[d], w[d])}  # fmt: skip
            known = d & ~np.isnan(delta)
            for metric, positive, sign in (("auroc_worse", 0, 1.0), ("auroc_better", 2, -1.0)):
                pos, neg = known & (maj == positive), known & (maj == 1)
                if pos.sum() < minimum or neg.sum() < minimum:
                    v[metric] = v[f"{metric}_unweighted"] = math.nan
                    continue
                score_pos, score_neg = sign * delta[pos], sign * delta[neg]
                v[metric] = weighted_auroc(score_pos, w[pos], score_neg, w[neg])
                v[f"{metric}_unweighted"] = weighted_auroc(score_pos, np.ones(len(score_pos)),
                                                           score_neg, np.ones(len(score_neg)))  # fmt: skip
            theta = []
            for r in range(len(CHANGES)):
                sel = g & decisive & (rec == r)
                total = w_share[sel].sum()
                theta.append(w_share[sel] @ shares[sel] / total if total > 0
                             else np.full(len(CHANGES), math.nan))  # fmt: skip
            worse, same, better = theta
            v.update(E1=float(same[0]), E1_net=float(same[0] - same[2]), E2=float(1 - worse[0]),
                     E3=float(better[2]))  # fmt: skip
            # ties kept (described): S_human over the decisive items, the decisive weights
            known = g & decisive & ~np.isnan(delta)
            pos, zero = known & (human > TIE), known & (np.abs(human) <= TIE)
            if pos.sum() < minimum or zero.sum() < minimum:
                v["auroc_worse_tie_inclusive"] = math.nan
                v["auroc_worse_tie_inclusive_unweighted"] = math.nan
            else:
                v["auroc_worse_tie_inclusive"] = weighted_auroc(delta[pos], w_share[pos],
                                                                delta[zero], w_share[zero])  # fmt: skip
                v["auroc_worse_tie_inclusive_unweighted"] = weighted_auroc(
                    delta[pos], np.ones(int(pos.sum())), delta[zero], np.ones(int(zero.sum()))
                )
            v["corr_delta_human_ipw"] = (weighted_corr(delta[known], human[known], w_share[known])
                                         if known.sum() >= minimum else math.nan)  # fmt: skip
            out[name] = v
        return out


def _resampled(arrays: CrossArrays, n_boot: int, seed: int,
               draw: Callable[[np.random.Generator], NDArray[np.int64]]
               ) -> dict[str, dict[str, dict[str, float]]]:  # fmt: skip
    """``VALIDITY`` per group with the 95% intervals of the replicates ``draw`` makes (the weights
    recomputed in each; ``MIN_AUROC`` items a side in each, else NaN). A quantity that is not
    reported on the items themselves has no interval either."""
    full = arrays.values(np.arange(len(arrays.stratum)), minimum=MIN_AUROC)
    rng = np.random.default_rng(seed)
    draws = {(g, k): np.full(n_boot, math.nan) for g in full for k in VALIDITY}
    for b in range(n_boot):
        for g, values in arrays.values(draw(rng), minimum=MIN_AUROC).items():
            for k in VALIDITY:
                draws[(g, k)][b] = values[k]
    return {g: {k: interval(v[k], draws[(g, k)] if math.isfinite(v[k]) else np.array([]))
                for k in VALIDITY}
            for g, v in full.items()}  # fmt: skip


def validity(cross: Sequence[Item], sizes: Mapping[str, int],
             records: Mapping[str, Mapping[str, Any]], n_boot: int, *, seed: int = 0,
             unsure_as_same: bool = False) -> dict[str, dict[str, dict[str, float]]]:  # fmt: skip
    """``VALIDITY`` per group of ``TYPE_GROUPS`` with 95% intervals: site units resampled with
    replacement within each cell (the registered intervals), the weights recomputed in each
    replicate. An AUROC that is not reported (under ``MIN_AUROC`` items on a side) has no
    interval either, and a replicate short of ``MIN_AUROC`` items on a side gives NaN."""
    if not cross:
        return {}
    arrays = CrossArrays.of(cross, sizes, records, unsure_as_same=unsure_as_same)
    return _resampled(arrays, n_boot, seed, arrays.within_cells)


def joint_site_bootstrap(cross: Sequence[Item], sizes: Mapping[str, int],
                         records: Mapping[str, Mapping[str, Any]], n_boot: int, *, seed: int = 0,
                         unsure_as_same: bool = False) -> dict[str, dict[str, Any]]:  # fmt: skip
    """``VALIDITY`` per group with 95% intervals from whole site units resampled over every cell
    at once (described, beside ``validity``): a site's items in different cells are drawn
    together, so a site's pull on several cells stays in the interval. A replicate can miss a cell
    (its weight then goes); the share of such replicates is reported."""
    if not cross:
        return {}
    arrays = CrossArrays.of(cross, sizes, records, unsure_as_same=unsure_as_same)
    missing = 0

    def draw(rng: np.random.Generator) -> NDArray[np.int64]:
        nonlocal missing
        idx = arrays.joint_sites(rng)
        missing += len(np.unique(arrays.stratum[idx])) < len(arrays.size)
        return idx

    out: dict[str, dict[str, Any]] = dict(_resampled(arrays, n_boot, seed, draw))
    for block in out.values():
        block["sites"] = len(arrays.sites)
        block["replicates_missing_a_cell"] = missing / n_boot if n_boot else math.nan
    return out


def _same_place(items: Sequence[Item]) -> dict[str, Any]:
    """Q4 on these items: the answers, and the share saying 同じ場所 (of all, of the decisive)."""
    answers = [a.same_place for it in items for _, a in it.ratings if a.same_place]
    decisive = [x for x in answers if x in (SAME_PLACE, OTHER_PLACE)]
    return {"answers": len(answers),
            "share": answers.count(SAME_PLACE) / len(answers) if answers else math.nan,
            "decisive_share": decisive.count(SAME_PLACE) / len(decisive) if decisive else math.nan}  # fmt: skip


def substantive(block: Mapping[str, Any], prerequisite_met: bool) -> bool:
    """The pre-registered criterion: the prerequisite, and the lower bound of AUROC_worse above
    ``SUBSTANTIVE_AUROC`` (when reported) or that of kappa_IPW above ``SUBSTANTIVE_KAPPA``."""
    if "kappa_ipw" not in block:
        return False
    auroc_ok = (
        block["auroc_worse_n"]["reported"] and block["auroc_worse"]["low"] > SUBSTANTIVE_AUROC
    )
    return bool(prerequisite_met and (auroc_ok or block["kappa_ipw"]["low"] > SUBSTANTIVE_KAPPA))


def type_blocks(cross: Sequence[Item], controls: Sequence[Item], sizes: Mapping[str, int],
                records: Mapping[str, Mapping[str, Any]], n_boot: int, *, prerequisite_met: bool,
                unsure_as_same: bool = False) -> dict[str, dict[str, Any]]:  # fmt: skip
    """Per group of ``TYPE_GROUPS`` (every item, 腐食, ひびわれ): the items per cell, the validity
    quantities, Krippendorff's alpha, Q4's same-place share, E1-E3 and the criterion; described
    beside them, the joint site bootstrap and the counts of the ties-kept AUROC."""
    values = validity(cross, sizes, records, n_boot, unsure_as_same=unsure_as_same)
    joint = joint_site_bootstrap(cross, sizes, records, n_boot, unsure_as_same=unsure_as_same)
    out = {}
    for name, damage_type in TYPE_GROUPS.items():
        members = [
            it for it in cross if damage_type is None or type_of(it, records) == damage_type
        ]
        ctrl = [
            it for it in controls if damage_type is None or type_of(it, records) == damage_type
        ]
        majorities = [it.majority(unsure_as_same=unsure_as_same) for it in members]
        counts = Counter(m for m in majorities if m)

        def known(d: str, members: list[Item] = members, majorities: list = majorities) -> int:
            return sum(
                m == d and it.delta_v is not None
                for it, m in zip(members, majorities, strict=True)
            )

        block: dict[str, Any] = {
            "items": len(members), "decided": sum(m is not None for m in majorities),
            "cells": dict(sorted(Counter(it.cell for it in members).items())),
            "majority": {d: counts.get(d, 0) for d in CHANGES},
            **values.get(name, {}),
            "agreement": inter_rater([*members, *ctrl]),
            "same_place": _same_place(members),
        }  # fmt: skip
        for metric, positive in (("auroc_worse", WORSE), ("auroc_better", BETTER)):
            n_pos, n_same = known(positive), known(SAME)
            block[f"{metric}_n"] = {"positive": n_pos, "same": n_same,
                                    "reported": n_pos >= MIN_AUROC and n_same >= MIN_AUROC}  # fmt: skip
        scores = [s for it in members if it.delta_v is not None
                  and (s := human_score(it, unsure_as_same=unsure_as_same)) is not None]  # fmt: skip
        n_pos, n_zero = sum(s > TIE for s in scores), sum(abs(s) <= TIE for s in scores)
        block["auroc_worse_tie_inclusive_n"] = {"positive": n_pos, "same": n_zero,
                                                "reported": n_pos >= MIN_AUROC and n_zero >= MIN_AUROC}  # fmt: skip
        block["corr_delta_human_n"] = len(scores)
        block["cell_type_sizes"] = (
            {} if damage_type is None
            else dict(sorted({it.cell: int(it.info["stratum_type_size"]) for it in members
                              if it.info.get("stratum_type_size") is not None}.items()))
        )  # fmt: skip
        block["joint_site_bootstrap"] = joint.get(name, {})
        block["substantive_agreement"] = substantive(block, prerequisite_met)
        out[name] = block
    return out


def reading(block: Mapping[str, Any], eh2_supported: bool | None = None) -> str:
    """The words the pre-registration fixed: substantive, beyond chance only (E-H2 alone), or
    not shown."""
    if block.get("substantive_agreement"):
        return "substantive"
    return "beyond_chance_only" if eh2_supported else "not_shown"


@dataclass
class Photo:
    """One photograph of a cross item, with what the experts and the audit rater said of it."""

    photo_id: str
    cell: str
    recorded_type: str | None
    recorded: str | None  # the recorded grade of this photograph
    severity: float | None  # E7's visible severity of the recorded damage
    answers: Mapping[str, int] | None  # the types E7's answers name
    grades: list[str] = field(default_factory=list)  # Q2/Q3 a-e, one per rating that gave one


def photographs(cross: Sequence[Item], records: Mapping[str, Mapping[str, Any]]) -> list[Photo]:
    """Every photograph of the cross items once (by photograph id), with the Q2/Q3 grade each
    rating gave it."""
    out: dict[str, Photo] = {}
    for it in cross:
        visible = it.info.get("visible_severity") or {}
        answers = it.info.get("rater_answers") or {}
        for k, side in enumerate(it.sides()):
            pid = it.photo_id(side)
            if pid not in out:
                sev = visible.get(side)
                out[pid] = Photo(pid, it.cell, type_of(it, records), recorded_grade(it, side, records),
                                 float(sev) if sev is not None and math.isfinite(sev) else None,
                                 answers.get(side))  # fmt: skip
            for _, a in it.ratings:
                grade = a.grade_first if k == 0 else a.grade_second
                if grade in DEGREES:
                    out[pid].grades.append(grade)
    return list(out.values())


@dataclass(frozen=True)
class ItemSide:
    """One photograph as one cross item shows it (Q6 for photograph 1, Q7 for photograph 2): the
    item's own cell and recorded type, each rating's answer coded, and E7's answers on it."""

    item_id: str
    side: str  # previous or current
    photo_id: str
    cell: str
    recorded_type: str | None
    codes: tuple[str | None, ...]  # BOUNDARY_CODES of each rating (None: empty or 対象外)
    subcodes: tuple[str | None, ...]  # BOUNDARY_SUBCODES of each rating
    answers: Mapping[str, int] | None  # the types E7's answers name


def item_sides(cross: Sequence[Item], records: Mapping[str, Mapping[str, Any]]) -> list[ItemSide]:
    """Every (item, side) of the cross items, in the order of item id and side, whatever the order
    of ``cross``: a photograph that two items show is two observations, each in its own cell."""
    out = []
    for it in cross:
        rater = it.info.get("rater_answers") or {}
        for k, side in enumerate(it.sides()):
            said = [a.boundary_first if k == 0 else a.boundary_second for _, a in it.ratings]
            sub = tuple(BOUNDARY_SUBCODES.get(x) if x else None for x in said)
            out.append(ItemSide(it.item_id, side, it.photo_id(side), it.cell, type_of(it, records),
                                tuple(BOUNDARY_CODES.get(s) if s else None for s in sub), sub,
                                rater.get(side)))  # fmt: skip
    return sorted(out, key=lambda o: (o.item_id, o.side, o.cell, o.photo_id))


def _mode(values: Sequence[str | None]) -> str | None:
    counts = Counter(v for v in values if v is not None).most_common()
    if not counts or (len(counts) > 1 and counts[0][1] == counts[1][1]):
        return None
    return counts[0][0]


def _exact(gold: Sequence[str], answer: Sequence[str]) -> float:
    return (
        float(np.mean([g == a for g, a in zip(gold, answer, strict=True)])) if gold else math.nan
    )


def grade_yardstick(photos: Sequence[Photo]) -> dict[str, Any]:
    """The corrosion grade on one photograph without the record (item (4)): on the photographs
    recorded 腐食, the raters' agreement on Q2/Q3, E7's mean visible severity by the experts'
    majority grade and by the recorded grade on the same photographs (those with both and a
    visible severity), the AUROCs of ``GRADE_PAIRS``, and the experts' grades against the record."""
    rated = [p for p in photos if p.recorded_type == CORROSION]
    pairs = [x == y for p in rated for i, x in enumerate(p.grades) for y in p.grades[i + 1 :]]
    majority = {p.photo_id: _mode(p.grades) for p in rated}
    same = [p for p in rated
            if majority[p.photo_id] and p.recorded in DEGREES and p.severity is not None]  # fmt: skip

    def by(grade_of: Any) -> dict[str, Any]:
        groups: dict[str, list[float]] = defaultdict(list)
        for p in same:
            groups[grade_of(p)].append(float(p.severity))  # type: ignore[arg-type]
        return {"mean_severity": {g: {"photographs": len(groups[g]), "mean": float(np.mean(groups[g]))}
                                  for g in DEGREES if groups[g]},
                "auroc": {f"{lo}-{hi}": {"estimate": auroc(np.array(groups[hi]), np.array(groups[lo])),
                                         "lower": len(groups[lo]), "higher": len(groups[hi])}
                          for lo, hi in GRADE_PAIRS}}  # fmt: skip

    gold, answer = [], []
    for p in rated:
        if p.recorded in DEGREES:
            gold += [p.recorded] * len(p.grades)
            answer += p.grades
    decided = [(p.recorded, majority[p.photo_id]) for p in rated
               if p.recorded in DEGREES and majority[p.photo_id]]  # fmt: skip
    return {
        "photographs": len(rated),
        "inter_rater": {"alpha_ordinal": krippendorff_alpha([p.grades for p in rated], levels=DEGREES),
                        "exact": float(np.mean(pairs)) if pairs else math.nan, "pairs": len(pairs)},
        "same_photographs": len(same),
        "by_expert_grade": by(lambda p: majority[p.photo_id]),
        "by_recorded_grade": by(lambda p: p.recorded),
        "record_agreement": {
            "answers": {"ratings": len(gold), "exact": _exact(gold, answer), "qwk": _qwk(gold, answer)},
            "majority": {"photographs": len(decided), "exact": _exact(*zip(*decided, strict=True)) if decided else math.nan,
                         "qwk": _qwk(*zip(*decided, strict=True)) if decided else math.nan},
        },
    }  # fmt: skip


def _cell_weights(cells: Sequence[str], sizes: Mapping[str, int]) -> NDArray[np.float64]:
    """N_h / m_h per observation, m_h the observations of cell h among these."""
    m = Counter(cells)
    return np.array([sizes[c] / m[c] for c in cells], dtype=float)


def _weighted_mean(x: NDArray[np.float64], w: NDArray[np.float64]) -> float:
    return float(w @ x / w.sum()) if len(x) and w.sum() > 0 else math.nan


def rater_side(answers: Mapping[str, int] | None) -> str | None:
    """E7's majority between 腐食 (corrosion) and 防食機能の劣化 (coating only); None on a tie."""
    if not answers:
        return None
    n_corrosion, n_coating = answers.get(CORROSION, 0), answers.get(COATING, 0)
    if n_corrosion == n_coating:
        return None
    return "corrosion" if n_corrosion > n_coating else "coating_only"


def _split(o: ItemSide, majority: str) -> dict[str, float]:
    """An observation's majority (``boundary``) over ``SUBSIDES``: a corrosion majority split by
    the share of its corrosion answers saying d・e or b・c (the two old answers: d・e)."""
    if majority != "corrosion":
        return {s: float(s == majority) for s in SUBSIDES}
    deep = [
        s == "corrosion_deep" for s in o.subcodes if s in ("corrosion_deep", "corrosion_surface")
    ]
    share = float(np.mean(deep)) if deep else math.nan
    return {"corrosion_deep": share, "corrosion_surface": 1 - share, "coating_only": 0.0,
            "neither": 0.0}  # fmt: skip


def boundary(sides: Sequence[ItemSide], sizes: Mapping[str, int], recorded_type: str
             ) -> dict[str, Any]:  # fmt: skip
    """Q6/Q7 on the photographs recorded ``recorded_type`` (item (4)), per item and side
    (``item_sides``; ``photographs`` counts these, ``distinct_photographs`` the photographs): the
    experts' majority answer (判断できない left out, ties none), its shares weighted N_h / m_h by
    the item's own cell (and unweighted), the five answers broken down (``subanswers``, and the
    majority over ``SUBSIDES``, ``experts_subweighted``: its corrosion and coating-only shares add up
    to those of ``experts_weighted``), the share of E7's answers naming 防食機能の劣化 (and 腐食) on the
    same photographs with the same weights, Cohen's kappa between the two majorities (corrosion or
    coating only) and the raters' nominal alpha."""
    on = [o for o in sides if o.recorded_type == recorded_type and o.cell in sizes]
    coded = [[c if c != "unclear" else None for c in o.codes] for o in on]
    decided = [(o, m) for o, c in zip(on, coded, strict=True) if (m := _mode(c)) is not None]
    w = _cell_weights([o.cell for o, _ in decided], sizes)
    codes = ("corrosion", "coating_only", "neither")
    said = {c: np.array([m == c for _, m in decided], dtype=float) for c in codes}
    split = [_split(o, m) for o, m in decided]
    answered = [(o, m) for o, m in decided if o.answers and sum(o.answers.values())]
    w_rater = _cell_weights([o.cell for o, _ in answered], sizes)

    def rater_share(name: str) -> NDArray[np.float64]:
        return np.array([o.answers.get(name, 0) / sum(o.answers.values()) for o, _ in answered])  # type: ignore[union-attr]

    pairs = [
        (m, r)
        for o, m in decided
        if m in BOUNDARY_SIDES and (r := rater_side(o.answers)) is not None
    ]
    return {
        "photographs": len(on),
        "distinct_photographs": len({o.photo_id for o in on}),
        "decided": len(decided),
        "answers": dict(sorted(Counter(c for o in on for c in o.codes if c).items())),
        "subanswers": dict(sorted(Counter(s for o in on for s in o.subcodes if s).items())),
        "experts_weighted": {c: _weighted_mean(said[c], w) for c in codes},
        "experts_unweighted": {c: float(said[c].mean()) if len(decided) else math.nan for c in codes},
        "experts_subweighted": {s: _weighted_mean(np.array([x[s] for x in split], dtype=float), w)
                                for s in SUBSIDES},
        "rater_photographs": len(answered),
        "rater_coating_share": _weighted_mean(rater_share(COATING), w_rater),
        "rater_corrosion_share": _weighted_mean(rater_share(CORROSION), w_rater),
        "kappa": cohen_kappa([m for m, _ in pairs], [r for _, r in pairs]) if pairs else math.nan,
        "kappa_n": len(pairs),
        "alpha_nominal": krippendorff_alpha(coded),
    }  # fmt: skip


def single_photo(cross: Sequence[Item], sizes: Mapping[str, int],
                 records: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:  # fmt: skip
    """Item (4) of the 2026-12-07 change log on one cohort's cross items (Q6/Q7 per item and
    side, 2026-12-08)."""
    photos = photographs(cross, records)
    sides = item_sides(cross, records)
    return {"photographs": len(photos), "grades": grade_yardstick(photos),
            "boundary": {"corrosion": boundary(sides, sizes, CORROSION),
                         "coating": boundary(sides, sizes, COATING)}}  # fmt: skip


def cohort_sizes(cross: Sequence[Item], given: Mapping[str, int] | None, cohort: str
                 ) -> dict[str, int]:  # fmt: skip
    """The cells' sizes N_h: ``given`` (the sample), checked against the key's ``stratum_size``,
    or the key's alone."""
    from_key: dict[str, int] = {}
    for it in cross:
        n = it.info.get("stratum_size")
        if n is not None and from_key.setdefault(it.cell, int(n)) != int(n):
            msg = f"{cohort}: cell {it.cell} has two sizes in the key"
            raise ValueError(msg)
    if given is None:
        missing = sorted({it.cell for it in cross} - set(from_key))
        if missing:
            msg = f"{cohort}: no size for the cells {missing} (give the sample)"
            raise ValueError(msg)
        return from_key
    for cell, n in from_key.items():
        if cell in given and int(given[cell]) != n:
            msg = (
                f"{cohort}: cell {cell} holds {n} damages in the key, {given[cell]} in the sample"
            )
            raise ValueError(msg)
    return dict(given)


def _cells(cross: Sequence[Item], sizes: Mapping[str, int]) -> dict[str, dict[str, int]]:
    return {cell: {"size": sizes[cell], "items": sum(it.cell == cell for it in cross),
                   "decisive": sum(it.cell == cell and it.shares() is not None for it in cross)}
            for cell in sorted({it.cell for it in cross})}  # fmt: skip


def cohort_block(cohort: str, cross: Sequence[Item], controls: Sequence[Item],
                 sizes: Mapping[str, int], records: Mapping[str, Mapping[str, Any]], n_boot: int, *,
                 prerequisite_met: bool, eh2_supported: bool | None = None) -> dict[str, Any]:  # fmt: skip
    """Items (1), (2) and (4) on one cohort: the validity quantities by type (and with 判断できない
    as the same), the reading and the one-photograph yardsticks."""
    by_type = type_blocks(
        cross, controls, sizes, records, n_boot, prerequisite_met=prerequisite_met
    )
    unsure = type_blocks(cross, controls, sizes, records, n_boot, prerequisite_met=prerequisite_met,
                         unsure_as_same=True)  # fmt: skip
    by_type["all"]["reading"] = reading(by_type["all"], eh2_supported)
    for name in TYPE_GROUPS:
        if name != "all":
            by_type[name]["reading"] = reading(by_type[name])
    return {"role": "confirmatory" if cohort == KANTO else "described (out of distribution)",
            "items": {"cross": len(cross), "control": len(controls)},
            "by_type": by_type, "by_type_unclear_as_same": unsure,
            "single_photo": single_photo(cross, sizes, records)}  # fmt: skip


def described_estimates(cross: Sequence[Item], controls: Sequence[Item], sizes: Mapping[str, int],
                        n_boot: int) -> dict[str, Any]:  # fmt: skip
    """E1-E3, the controls' false changes and the prerequisite's contrast with item-bootstrap
    intervals, nothing decided (the Chubu stratum's secondary reading)."""
    e = estimate(cross, controls, sizes)
    draws = bootstrap(cross, controls, sizes, n_boot)
    est = {k: interval(e[k], draws[k], 0.0 if k in NULL_ZERO else None) for k in SCALARS}
    p = est["repairs_contrast"].get("p_above", math.nan)
    return {"cells": _cells(cross, sizes), "theta": e["theta"], "estimates": est,
            "kappa_n": e["kappa_n"], "prerequisite": {"p_above": p, "met": bool(p < ALPHA)}}  # fmt: skip


def analyse(key: Sequence[Mapping[str, Any]], answers: Mapping[str, Sequence[tuple[str, ChangeAnswer]]],
            sizes: Mapping[str, int], records: Mapping[str, Mapping[str, Any]], *,
            n_boot: int = 10_000, chubu_sizes: Mapping[str, int] | None = None) -> dict[str, Any]:  # fmt: skip
    """The registered analysis on Kanto's items (``sizes``: Kanto's cells), the 2026-12-07
    additions per cohort (``chubu_sizes``: the Chubu draw's cells, else the key's), the checks."""
    every = load_items(key, answers)
    # the checks and the other cohorts stay out of the registered estimates
    items = [it for it in every if it.kind in ("cross", "control") and it.cohort == KANTO]
    cross = [it for it in items if it.kind == "cross"]
    controls = [it for it in items if it.kind == "control"]
    sizes = cohort_sizes(cross, sizes, KANTO)
    main = estimate(cross, controls, sizes)
    draws = bootstrap(cross, controls, sizes, n_boot)
    report: dict[str, Any] = {"n_boot": n_boot, "items": dict(Counter(it.kind for it in every))}
    report["cohorts"] = {c: dict(Counter(it.kind for it in every
                                         if it.cohort == c and it.kind in ("cross", "control")))
                         for c in COHORTS
                         if any(it.cohort == c and it.kind in ("cross", "control") for it in every)}  # fmt: skip
    report["cells"] = _cells(cross, sizes)
    report["ratings"] = dict(Counter(r for it in items for r, a in it.ratings if a.more_severe))
    report["unsure"] = sum(a.more_severe == UNSURE for it in items for _, a in it.ratings)
    report["theta"] = main["theta"]
    report["estimates"] = {k: interval(main[k], draws[k], 0.0 if k in NULL_ZERO else None)
                           for k in SCALARS}  # fmt: skip
    report["kappa_n"] = main["kappa_n"]
    prerequisite = report["estimates"]["repairs_contrast"]["p_above"] < ALPHA
    p = [report["estimates"]["E1_net"]["p_above"], report["estimates"]["kappa_rater"]["p_above"]]
    adjusted = holm(p)
    report["tests"] = {
        "prerequisite": {"p_above": report["estimates"]["repairs_contrast"]["p_above"],
                         "met": bool(prerequisite)},
        "E-H1": {"p_above": p[0], "p_holm": adjusted[0], "supported": bool(prerequisite and adjusted[0] < ALPHA)},
        "E-H2": {"p_above": p[1], "p_holm": adjusted[1], "supported": bool(prerequisite and adjusted[1] < ALPHA)},
    }  # fmt: skip
    # sensitivity: 判断できない as the same, and whole sites resampled
    unsure = estimate(cross, controls, sizes, unsure_as_same=True)
    unsure_draws = bootstrap(cross, controls, sizes, n_boot, unsure_as_same=True)
    report["unsure_as_same"] = {k: interval(unsure[k], unsure_draws[k]) for k in SCALARS}
    by_site = {it.damage: cluster_of(it, records) for it in items}
    site_draws = bootstrap(cross, controls, sizes, n_boot, by_site=by_site)
    report["site_bootstrap"] = {k: interval(main[k], site_draws[k]) for k in SCALARS}
    report["agreement"] = inter_rater(items)
    report["grades"] = grade_agreement(cross, records)
    table: Counter[tuple[str, str]] = Counter()
    for it in cross:
        m = it.majority()
        table[(VISIBLE[it.cell.split("|", 1)[1]], m or "none")] += 1
    report["rater_vs_experts"] = {f"{a}|{b}": n for (a, b), n in sorted(table.items())}
    # 2026-12-07: described, outside the Holm family; Kanto's block is the confirmatory cohort's
    kanto = {"cells": report["cells"], "estimates": report["estimates"],
             "prerequisite": report["tests"]["prerequisite"],
             **cohort_block(KANTO, cross, controls, sizes, records, n_boot,
                            prerequisite_met=bool(prerequisite),
                            eh2_supported=report["tests"]["E-H2"]["supported"])}  # fmt: skip
    report["validity"] = {**kanto["by_type"]["all"],
                          "unclear_as_same": kanto["by_type_unclear_as_same"]["all"]}  # fmt: skip
    report["by_type"] = kanto["by_type"]
    report["single_photo"] = kanto["single_photo"]
    report["by_cohort"] = {KANTO: kanto}
    c_cross = [it for it in every if it.kind == "cross" and it.cohort == CHUBU]
    c_controls = [it for it in every if it.kind == "control" and it.cohort == CHUBU]
    if c_cross or c_controls:
        c_sizes = cohort_sizes(c_cross, chubu_sizes, CHUBU)
        described = described_estimates(c_cross, c_controls, c_sizes, n_boot)
        report["by_cohort"][CHUBU] = {
            **described,
            **cohort_block(CHUBU, c_cross, c_controls, c_sizes, records, n_boot,
                           prerequisite_met=described["prerequisite"]["met"]),
        }  # fmt: skip
    report["checks"] = checks(every, sizes, n_boot)
    return report


def _ci(x: Mapping[str, float], pct: bool = True) -> str:
    k = 100 if pct else 1
    d = 1 if pct else 3
    if not math.isfinite(x["estimate"]):
        return "-"
    return f"{x['estimate'] * k:.{d}f} [{x['low'] * k:.{d}f}, {x['high'] * k:.{d}f}]"


def _num(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}" if isinstance(x, float | int) and math.isfinite(x) else "-"


def _validity_lines(title: str, blocks: Mapping[str, Mapping[str, Any]]) -> list[str]:
    lines = ["", f"| {title} | items | kappa | kappa_IPW | AUROC_worse | AUROC_better | "
             "alpha (direction) | Q4 same place | E1 (%) | E2 (%) | E3 (%) | criterion |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for name, b in blocks.items():
        if "kappa" not in b:
            lines.append(f"| {name} | {b['items']} | - | - | - | - | - | - | - | - | - | - |")
            continue
        aw = (
            _ci(b["auroc_worse"], False)
            if b["auroc_worse_n"]["reported"]
            else (
                f"not reported ({b['auroc_worse_n']['positive']} worse, {b['auroc_worse_n']['same']} same)"
            )
        )
        ab = (
            _ci(b["auroc_better"], False)
            if b["auroc_better_n"]["reported"]
            else (
                f"not reported ({b['auroc_better_n']['positive']} better, {b['auroc_better_n']['same']} same)"
            )
        )
        lines.append(
            f"| {name} | {b['items']} | {_ci(b['kappa'], False)} | {_ci(b['kappa_ipw'], False)} | {aw} | {ab} | "
            f"{_num(b['agreement']['direction_alpha'])} | {_num(b['same_place']['share'])} | {_ci(b['E1'])} | "
            f"{_ci(b['E2'])} | {_ci(b['E3'])} | {b.get('reading', '-')} |"
        )  # fmt: skip
    lines += ["", f"| {title}: ties kept and the joint site bootstrap (described) | "
              "AUROC_worse, ties kept | corr(delta_v, S_human), IPW | kappa_IPW, joint sites | "
              "AUROC_worse, joint sites |", "|---|---|---|---|---|"]  # fmt: skip
    for name, b in blocks.items():
        if "kappa" not in b:
            continue
        n, joint = b["auroc_worse_tie_inclusive_n"], b.get("joint_site_bootstrap", {})
        tie = (_ci(b["auroc_worse_tie_inclusive"], False) if n["reported"]
               else f"not reported ({n['positive']} worse, {n['same']} no change)")  # fmt: skip
        lines.append(
            f"| {name} | {tie} | {_ci(b['corr_delta_human_ipw'], False)} ({b['corr_delta_human_n']}) | "
            f"{_ci(joint['kappa_ipw'], False) if 'kappa_ipw' in joint else '-'} | "
            f"{_ci(joint['auroc_worse'], False) if 'auroc_worse' in joint else '-'} |"
        )  # fmt: skip
    return lines


def _single_photo_lines(title: str, s: Mapping[str, Any]) -> list[str]:
    g, c = s["grades"], s["boundary"]["corrosion"]

    def means(block: Mapping[str, Any]) -> str:
        return ", ".join(f"{k} {v['mean']:.2f} ({v['photographs']})"
                         for k, v in block["mean_severity"].items()) or "-"  # fmt: skip

    return [
        "", f"| {title}: one photograph, recorded 腐食 (described) | value |", "|---|---|",
        f"| photographs; grade alpha (ordinal), exact | {g['photographs']}; {_num(g['inter_rater']['alpha_ordinal'])}, "
        f"{_num(g['inter_rater']['exact'])} |",
        f"| E7 visible severity by the experts' grade | {means(g['by_expert_grade'])} |",
        f"| E7 visible severity by the recorded grade | {means(g['by_recorded_grade'])} |",
        f"| AUROC b-d: experts' grade / recorded grade | {_num(g['by_expert_grade']['auroc']['b-d']['estimate'])} / "
        f"{_num(g['by_recorded_grade']['auroc']['b-d']['estimate'])} |",
        f"| experts vs record (answers): exact, QWK | {_num(g['record_agreement']['answers']['exact'])}, "
        f"{_num(g['record_agreement']['answers']['qwk'])} |",
        f"| Q6/Q7 coating only, experts' majority (weighted) | {_num(c['experts_weighted']['coating_only'])} "
        f"({c['decided']} photographs) |",
        "| Q6/Q7 broken down (weighted): d・e / b・c / coating only / neither | "
        + " / ".join(_num(c["experts_subweighted"][s]) for s in SUBSIDES) + " |",
        f"| E7 answers naming 防食機能の劣化 (weighted) | {_num(c['rater_coating_share'])} |",
        f"| kappa experts vs E7 (corrosion / coating only); alpha | {_num(c['kappa'])} ({c['kappa_n']}); "
        f"{_num(c['alpha_nominal'])} |",
    ]  # fmt: skip


def render(report: Mapping[str, Any]) -> str:
    e, t = report["estimates"], report["tests"]
    lines = [
        "| quantity | estimate [95% CI] | one-sided p | Holm | decision |", "|---|---|---|---|---|",
        f"| prerequisite: repairs seen (better − unchanged, %) | {_ci(e['repairs_contrast'])} | "
        f"{t['prerequisite']['p_above']:.4f} | - | {'met' if t['prerequisite']['met'] else 'not met'} |",
        f"| E-H1 unchanged: seen worse − seen better (%) | {_ci(e['E1_net'])} | {t['E-H1']['p_above']:.4f} | "
        f"{t['E-H1']['p_holm']:.4f} | {'supported' if t['E-H1']['supported'] else 'not supported'} |",
        f"| E-H2 kappa, audit rater vs experts | {_ci(e['kappa_rater'], False)} | {t['E-H2']['p_above']:.4f} | "
        f"{t['E-H2']['p_holm']:.4f} | {'supported' if t['E-H2']['supported'] else 'not supported'} |",
        "", "| described | estimate [95% CI] |", "|---|---|",
        f"| E1 unchanged, seen worse (%) | {_ci(e['E1'])} |",
        f"| E2 recorded worse, not seen worse (%) | {_ci(e['E2'])} |",
        f"| E3 recorded better, seen better (%) | {_ci(e['E3'])} |",
        f"| controls, false change (%) | {_ci(e['control_false_change'])} |",
    ]  # fmt: skip
    c = report.get("checks")
    if c:
        passed = ", ".join(
            f"{r} {v['passed']}/{v['rows']}" for r, v in c["attention"]["raters"].items()
        )
        lines += [
            "", "| check (described) | value |", "|---|---|",
            f"| attention rows passed | {passed or '-'} |",
            f"| raters flagged (under half passed) | {', '.join(c['attention']['flagged']) or 'none'} |",
            f"| repeated items, same direction | {c['repeat']['same_direction']:.3f} ({c['repeat']['pairs']} pairs) |",
            f"| Q4 answers on cross items | {c['same_place']['answers']} |",
            f"| items every decisive rater saw as two places | {c['same_place']['items_seen_as_two_places']} |",
            f"| Q5 named the earlier photograph | {c['earlier']['named_the_earlier']:.3f} ({c['earlier']['decisive']} decisive) |",
        ]  # fmt: skip
    for cohort, block in report.get("by_cohort", {}).items():
        title = (
            "Kanto (confirmatory cohort)"
            if cohort == KANTO
            else "Chubu (described, out of distribution)"
        )
        if cohort != KANTO:
            ce = block["estimates"]
            lines += ["", f"| {title} | estimate [95% CI] |", "|---|---|",
                      f"| prerequisite: repairs seen (%) | {_ci(ce['repairs_contrast'])} "
                      f"({'met' if block['prerequisite']['met'] else 'not met'}, described) |",
                      f"| E1 / E2 / E3 (%) | {_ci(ce['E1'])} / {_ci(ce['E2'])} / {_ci(ce['E3'])} |",
                      f"| controls, false change (%) | {_ci(ce['control_false_change'])} |"]  # fmt: skip
        lines += _validity_lines(f"{title}: agreement by type", block["by_type"])
        lines += _single_photo_lines(title, block["single_photo"])
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--study", type=Path, required=True, help="change_study's directory (key.jsonl)"
    )
    parser.add_argument("--answers", type=Path, required=True, help="the returned workbooks")
    parser.add_argument("--sample", type=Path, required=True, help="the audit's expert sample")
    parser.add_argument("--root", type=Path,
                        default=Path(__file__).resolve().parents[4] / "data/derived/inspection_vlm/v1")  # fmt: skip
    parser.add_argument("--chubu-sample", type=Path,
                        help="the Chubu draw (its cells' sizes; default: the key's stratum_size)")  # fmt: skip
    parser.add_argument("--chubu-root", type=Path,
                        default=Path(__file__).resolve().parents[4] / "data/derived/inspection_vlm/chubu_v1")  # fmt: skip
    parser.add_argument("--chubu-pairs", type=Path, help="default: <chubu-root>/pairs_main")
    parser.add_argument("--allow-unfiltered-chubu", action="store_true",
                        help="read chubu_v1/pairs although chubu_v1/pairs_main exists")  # fmt: skip
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=10_000)
    args = parser.parse_args(argv)
    key = [json.loads(line) for line in (args.study / "key.jsonl").read_text(encoding="utf-8").splitlines()
           if line.strip()]  # fmt: skip
    answers, files = read_answers(args.answers)
    unknown = sorted(set(answers) - {str(k["item_id"]) for k in key})
    if unknown:
        msg = f"answers to items the key does not know: {unknown[:5]}"
        raise SystemExit(msg)
    sizes = {
        cell: int(v["size"])
        for cell, v in json.loads(args.sample.read_text(encoding="utf-8"))["cells"].items()
    }
    damages = {str(k["damage"]) for k in key if (k.get("cohort") or KANTO) == KANTO}
    records = {r["damage"]: r for name in ("cross", "within")
               for r in read_jsonl_gz(args.root / "pairs" / f"{name}.jsonl.gz") if r["damage"] in damages}  # fmt: skip
    chubu_damages = {str(k["damage"]) for k in key if k.get("cohort") == CHUBU}
    chubu_sizes = None
    if chubu_damages:
        pairs = args.chubu_pairs or args.chubu_root / "pairs_main"
        refuse_unfiltered_chubu(pairs, args.allow_unfiltered_chubu)
        if (pairs / "cross.jsonl.gz").exists():
            chubu_records = {r["damage"]: r for name in ("cross", "within")
                             for r in read_jsonl_gz(pairs / f"{name}.jsonl.gz") if r["damage"] in chubu_damages}  # fmt: skip
            clash = sorted(set(chubu_records) & set(records))
            if clash:
                msg = f"damage ids in both cohorts: {clash[:5]}"
                raise SystemExit(msg)
            records.update(chubu_records)
        if args.chubu_sample:
            chubu_sizes = {cell: int(v["size"]) for cell, v in
                           json.loads(args.chubu_sample.read_text(encoding="utf-8"))["cells"].items()}  # fmt: skip
    report = analyse(key, answers, sizes, records, n_boot=args.n_boot, chubu_sizes=chubu_sizes)
    report["workbooks"] = files
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "change_analysis.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                                   encoding="utf-8")  # fmt: skip
    (args.out / "change_analysis.md").write_text(render(report), encoding="utf-8")
    print(render(report))


if __name__ == "__main__":
    main()
