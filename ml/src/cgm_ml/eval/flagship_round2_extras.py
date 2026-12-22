r"""Descriptive extras for the flagship's second simulated review (2026-12-07). Not pre-registered:
run once, after the cohorts' registered audits, on the answers and pairs those audits read.

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \
        python -m cgm_ml.eval.flagship_round2_extras --repo-root .. --n-boot 2000 \
        --out ../docs/research/measurements/flagship_round2_extras.json

Paths are relative to ``--repo-root`` (``PATHS``; ``--path NAME=PATH`` overrides one). A part whose
input is missing is skipped and says why (``{"skipped": ...}``). Cohorts (``COHORTS``): Kanto (the
confirm units' half B of ``inspection_vlm/v1/pairs``, as its registered audit), Chubu
(``chubu_v1/pairs_main``: 7,692 pairs; never ``chubu_v1/pairs``, which still holds near copies of
Kanto training photographs), FY2024 (``national_s1``) and FY2025 (``national_s1_confirm``). One rater
(``--rater``, E7). A damage's visible change is the audit's: its first current photograph's visible
severity minus its first previous one's (``region_contrast.visible_changes``; damages without a
readable answer are left out).

1. ``reweighted_national`` (FY2024, FY2025). Per region, the AUROC of the visible change for repairs
   (recorded better against unchanged, downward; every type), concrete cracking worsening and
   corrosion worsening (recorded worse against unchanged), combined over regions with
   ``van_elteren`` weights n_p n_c / (n_p + n_c + 1) (the registered ones: the cracking value is
   ``contrast.json``'s), as an ``equal_region`` mean (regions with at least 15 events, 30 for
   repairs; ``_min5``: at least 5) and ``bridge_population_weighted`` (each region's bridges in that
   cycle's xROAD list: ``bridges_2024`` of ``xroad/registry/sample.json``, ``listed`` of
   ``xroad/confirm2025/selection.json``; the audited bridges when the list is absent), each also
   minus the van Elteren value. ``high_vs_low_print``: the regions printing a previous photograph
   for more than 14% of their unchanged damages (``pair_selection.json``; Hokkaido, Kyushu and
   Okinawa in both cycles) against the other regions.
2. ``ipw_selection`` (FY2024, FY2025; corrosion and concrete cracking). Each pair weighted by
   1 / max(p, 0.01), p the share of the cohort's damages of its region and recorded change
   (``p_rc``), or region, change and previous grade (``p_rcg``), that became an audited pair
   (``pair_selection.json``'s ``paired_share``; ``p_rcg`` falls back to ``p_rc`` where its stratum
   is missing). The worsening AUROC pooled, within regions and within region x previous grade,
   unweighted and weighted (each pair of rows weighted w_i w_j; strata combined with van Elteren
   weights on the weighted counts), and weighted minus unweighted. Within a region ``p_rc`` is
   constant on each side, so it moves only how regions combine; within region x previous grade
   ``p_rcg`` moves only how strata combine.
3. ``transitions_and_clean_unchanged`` (all cohorts). Corrosion's recorded transitions (b->c and
   d->e: extent, one step; c->d: one step, depth up and extent down; b->d and c->e: depth, two
   steps; b->e: three steps), each against unchanged corrosion of the same region and previous
   grade: the AUROC, the positives' mean visible change, the unchanged damages' mean in the
   positives' strata and the difference. ``clean_unchanged``: the worsening AUROC (region x type x
   previous grade strata) against every unchanged damage and against the unchanged damages whose
   record states no progression, the difference, and the AUROC of unchanged damages that state
   progression against those that do not. Kanto and Chubu: the record's own progression label as
   the pairs carry it (``progressed`` or ``new`` on an unchanged grade can only come from the
   note); FY2024 and FY2025: the memos of the damage's current photograph blocks (the current part
   of ``parse_memo``, ``classify_progression``), joined by the salted damage key.
4. ``mundlak_site_spread`` (all cohorts; recorded worse against unchanged, per type group).
   ``spread_vs_photos.spread`` again (Chubu on ``pairs_main``) with the latent ICC
   tau^2 / (tau^2 + pi^2 / 3) of each model; the split-half reliability of a site's mean visible
   change (sites with at least 4 damages; each site's damages split at random into halves, the
   half means correlated over sites, averaged over 200 splits; with Spearman-Brown's 2r / (1 + r));
   a Mundlak logistic model: the offset of ``spread_vs_photos`` (the cohort's rate of recorded
   worsening per type and previous grade), each office's intercept (prior SD 10), the site's mean
   visible change and the damage's visible change minus it (between and within slopes and their
   difference); and the correlation over sites between their empirical-Bayes intercepts
   (conditional modes of the random site intercept over the offset with office intercepts, the
   ``records_only`` model of ``spread_vs_photos``) and their mean visible change.
5. ``record_consistency``. On the national registry's keys (bridges of the deposits v0, v0.1 and
   v0.1b with key coverage at least 0.8; FY2024 rows from the PDFs, as ``registry_score`` reads
   them) and on Kanto's confirm units of half B (the element panel, site units as clusters, as S8's
   confirmation): ``multi_number_repeat`` (measured values holding two numbers or more in both
   cycles, repeated number for number, against the chance level within bridge x type x unit, as
   ``inherit``'s S8-H2) and ``repeat_when_grade_changed`` (the exact repeat among keys whose grade
   changed and among keys whose grade stayed, each against its chance level, and the difference).
   ``printed_prev_grade_vs_form``: FY2024 photograph blocks with a printed previous grade, matched
   to the FY2019 element forms (bridge, span, member code, element number, type): the share whose
   printed grade is the form's (all, and keys whose previous photographs say FY2019).
   ``better_without_repair`` (Kanto half B, Chubu ``pairs_main``, FY2024, FY2025): the share of
   recorded improvements whose current record says nothing of a repair or cleaning (no
   ``REPAIR_WORDS`` in the memo's current part or the finding, no ``repaired`` progression from the
   memo). A memo saying a repair is needed also counts as saying something, so the share is a
   lower bound.

Intervals: site units (bridges for the registry, the S8 unit for Kanto's panel) resampled with
replacement within regions, B = ``--n-boot``, seed 0, drawn as ``region_contrast.stratified_bootstrap``
draws them (a replicate weights each row by how often it was drawn: the statistic of the repeated
rows). One-sided p: the share of replicates at or below the null (0.5, or 0 for a difference).
Counts and statistics only: no bridge, office or site is named.
"""

import argparse
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from scipy.stats import rankdata

from alg.core.inspection_record.memo import classify_progression, parse_memo
from alg.core.inspection_record.schema import DEGREES, Progression
from alg.core.inspection_record.splits import salted_digest
from alg.core.inspection_record.taxonomy import canonical_type
from cgm_ml.datasets import xroad_pairs
from cgm_ml.datasets.inspection_pairs import CONFIRM, read_jsonl_gz, recorded_type
from cgm_ml.datasets.inspection_vlm import offices
from cgm_ml.datasets.inspection_vlm import read_jsonl_gz as read_aligned
from cgm_ml.eval import registry as v0
from cgm_ml.eval.audit import (
    MIN_TYPE,
    REGION_MIN_BETTER,
    Rater,
    first_current,
    first_previous,
    half,
    load_rater,
)
from cgm_ml.eval.answer_scoring import FOCUS, _answers, classify_answer
from cgm_ml.eval.audit_strata import refuse_unfiltered_chubu
from cgm_ml.eval.inherit import (
    MIN_COVERAGE,
    N_BOOT_STRATA,
    _share,
    measured_value,
    read_panel,
    strata_bootstrap,
)
from cgm_ml.eval.panel_forecast import (
    OFFICE_FIXED_SD,
    TAU_MAX,
    RandomIntercept,
    _logit,
    oracle_intercepts,
)
from cgm_ml.eval.region_contrast import visible_changes
from cgm_ml.eval.registry_score import LATER, _key, later_state
from cgm_ml.eval.spread_vs_photos import GROUPS as SPREAD_GROUPS
from cgm_ml.eval.spread_vs_photos import spread

Array = NDArray[np.float64]
Bool = NDArray[np.bool_]
Statistic = Callable[[Array], Any]  # row weights -> a float or a vector

CORROSION, CRACKING = "腐食", "ひびわれ"
TYPE_GROUPS: dict[str, str | None] = {"corrosion": CORROSION, "cracking": CRACKING, "all": None}
GROUP_OF = {CORROSION: "corrosion", CRACKING: "cracking"}  # pair_selection's groups
MIN_ANY = 5  # events for the "_min5" combinations
HIGH_PRINT = ("北海道", "九州", "沖縄")  # used when pair_selection.json is absent
HIGH_PRINT_RATE = 0.14  # unchanged damages printed with a previous photograph
P_FLOOR = 0.01
TRANSITIONS: dict[str, tuple[str, str, str]] = {
    "b_to_c": ("b", "c", "extent, one step"),
    "d_to_e": ("d", "e", "extent, one step"),
    "c_to_d": ("c", "d", "one step: depth up, extent down"),
    "b_to_d": ("b", "d", "depth, two steps"),
    "c_to_e": ("c", "e", "depth, two steps"),
    "b_to_e": ("b", "e", "depth and extent, three steps"),
}
SITE_MIN = 4
SPLITS = 200
OFFICE_PRIOR_SD = 10.0
STATED = frozenset({Progression.PROGRESSED, Progression.NEW})
REPAIR_WORDS = re.compile(
    r"補修|補強|修繕|修復|塗装|塗替|塗り替|清掃|洗浄|撤去|除去|交換|取替|取り替|更新|対策|当て板"
    r"|断面修復|注入|充填|充てん|被覆|防錆|打替|打ち替|補填|処置"
)
SECTIONS = ("reweighted_national", "ipw_selection", "transitions_and_clean_unchanged",
            "mundlak_site_spread", "record_consistency")  # fmt: skip
NATIONAL = ("national_s1", "national_s1_confirm")
CHUBU_PAIRS = 7692  # chubu_v1/pairs_main, the pairs of Chubu's registered audit
DEPOSITS = ("v0", "v0.1", "v0.1b")
PATHS: dict[str, str] = {
    "kanto_config": "ml/configs/audit.yaml",
    "kanto_panel": "data/derived/inspection_vlm/v1/panel/elements.jsonl.gz",
    "chubu_config": "ml/configs/audit_chubu.yaml",
    "chubu_pairs": "data/derived/inspection_vlm/chubu_v1/pairs_main",
    "national_s1_config": "ml/configs/audit_national.yaml",
    "national_s1_pairs": "data/xroad/photos/registry/pairs",
    "national_s1_blocks": "data/xroad/photos/registry/blocks.jsonl.gz",
    "national_s1_selection": "docs/research/measurements/national_s1/pair_selection.json",
    "national_s1_population": "data/xroad/registry/sample.json",
    "national_s1_confirm_config": "ml/configs/audit_confirm.yaml",
    "national_s1_confirm_pairs": "data/xroad/photos/confirm2025/pairs",
    "national_s1_confirm_blocks": "data/xroad/photos/confirm2025/blocks.jsonl.gz",
    "national_s1_confirm_selection": "docs/research/measurements/national_s1_confirm/pair_selection.json",  # noqa: E501
    "national_s1_confirm_population": "data/xroad/confirm2025/selection.json",
    "national_s1_confirm_contrast": "docs/research/measurements/national_s1_confirm/contrast.json",
    "xroad_salt": "data/xroad/photos/SALT",
    "xroad_cache": "data/xroad/cache",
    "pdf_rows": "data/xroad/pdf_rows",
    **{f"registry_{d}": f"data/derived/inspection_vlm/v1/registry/{d}/registry.jsonl.gz"
       for d in DEPOSITS},
}  # fmt: skip


# --- the cluster bootstrap, by row weights ---------------------------------------------------


def replicate_weights(
    clusters: Sequence[str], strata: Sequence[str], n_boot: int, seed: int = 0
) -> Iterator[Array]:
    """How often each row is drawn in each replicate: each stratum's clusters resampled with
    replacement, with the generator, seed and order of ``region_contrast.stratified_bootstrap``
    (the same replicates)."""
    keys = sorted(set(zip(map(str, strata), map(str, clusters), strict=True)))
    pos = {k: i for i, k in enumerate(keys)}
    row_cluster = np.array(
        [pos[k] for k in zip(map(str, strata), map(str, clusters), strict=True)], dtype=np.int64
    )
    by_stratum: dict[str, list[int]] = defaultdict(list)
    for i, (s, _) in enumerate(keys):
        by_stratum[s].append(i)
    members = [np.array(v, dtype=np.int64) for v in by_stratum.values()]
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        counts = np.zeros(len(keys))
        for m in members:
            counts += np.bincount(m[rng.integers(0, len(m), len(m))], minlength=len(keys))
        yield counts[row_cluster]


def bootstrap(
    statistic: Statistic, clusters: Sequence[str], strata: Sequence[str], n_boot: int,
    seed: int = 0,
) -> tuple[Array, Array]:  # fmt: skip
    """The statistic on every row (weights 1) and on each replicate, shapes (k,) and (n_boot, k)."""
    full = np.atleast_1d(np.asarray(statistic(np.ones(len(clusters))), dtype=float))
    draws = [np.atleast_1d(np.asarray(statistic(w), dtype=float))
             for w in replicate_weights(clusters, strata, n_boot, seed)]  # fmt: skip
    return full, (np.array(draws) if draws else np.empty((0, len(full))))


def interval(estimate: float, draws: Array, null: float | None = None) -> dict[str, float]:
    """Estimate, 95% percentile interval and (with ``null``) the one-sided p, as
    ``stratified_bootstrap`` reports them."""
    finite = draws[np.isfinite(draws)]
    out = {"estimate": float(estimate),
           "low": float(np.quantile(finite, 0.025)) if finite.size else math.nan,
           "high": float(np.quantile(finite, 0.975)) if finite.size else math.nan}  # fmt: skip
    if null is not None:
        out["p_above"] = float(np.mean(finite <= null)) if finite.size else math.nan
    return out


# --- AUROCs over weighted rows ---------------------------------------------------------------


class WeightedAUROC:
    """P(positive > control) + P(tie) / 2 over pairs of rows weighted w_i w_j (with integer weights,
    the AUROC of the rows repeated); the controls are sorted once."""

    def __init__(self, positive: Array, control: Array) -> None:
        self.order = np.argsort(control, kind="stable")
        ordered = control[self.order]
        self.lo = np.searchsorted(ordered, positive, side="left")
        self.hi = np.searchsorted(ordered, positive, side="right")

    def __call__(self, w_pos: Array, w_con: Array) -> tuple[float, float, float]:
        n_p, n_c = float(w_pos.sum()), float(w_con.sum())
        if n_p <= 0 or n_c <= 0:
            return math.nan, n_p, n_c
        cum = np.concatenate([[0.0], np.cumsum(w_con[self.order])])
        below, upto = cum[self.lo], cum[self.hi]
        return float(np.dot(w_pos, below + 0.5 * (upto - below)) / (n_p * n_c)), n_p, n_c


def van_elteren(auc: Array, n_p: Array, n_c: Array) -> float:
    """Strata AUROCs combined with weights n_p n_c / (n_p + n_c + 1) (NaN without a stratum)."""
    ok = (n_p > 0) & (n_c > 0) & np.isfinite(auc)
    if not ok.any():
        return math.nan
    w = n_p[ok] * n_c[ok] / (n_p[ok] + n_c[ok] + 1)
    return float(np.sum(w * auc[ok]) / np.sum(w))


def population_pairs(auc: Array, n_p: Array, n_c: Array) -> float:
    """Strata AUROCs combined by comparable-pair counts N_p * N_c (target-population concordance)."""
    ok = (n_p > 0) & (n_c > 0) & np.isfinite(auc)
    if not ok.any():
        return math.nan
    w = n_p[ok] * n_c[ok]
    return float(np.sum(w * auc[ok]) / np.sum(w))


@dataclass
class Strata:
    """The positive and control rows of each stratum that holds a positive."""

    names: list[str]
    pos: list[NDArray[np.int64]]
    con: list[NDArray[np.int64]]
    aucs: list[WeightedAUROC]

    @classmethod
    def build(cls, values: Array, positive: Bool, control: Bool, strata: NDArray[np.str_]
              ) -> "Strata":  # fmt: skip
        names, pos, con, aucs = [], [], [], []
        for s in np.unique(strata[positive]):
            p = np.flatnonzero(positive & (strata == s))
            c = np.flatnonzero(control & (strata == s))
            names.append(str(s))
            pos.append(p)
            con.append(c)
            aucs.append(WeightedAUROC(values[p], values[c]))
        return cls(names, pos, con, aucs)

    def each(self, w: Array) -> tuple[Array, Array, Array]:
        """Per stratum: the AUROC and the positives' and controls' weighted counts."""
        if not self.names:
            return np.empty(0), np.empty(0), np.empty(0)
        out = np.array([f(w[p], w[c]) for f, p, c in zip(self.aucs, self.pos, self.con,
                                                           strict=True)])  # fmt: skip
        return out[:, 0], out[:, 1], out[:, 2]

    def combined(self, w: Array) -> float:
        return van_elteren(*self.each(w))

    def combined_sample_ve(self, boot_w: Array, ipw_w: Array) -> float:
        """Within-stratum IPW AUROCs combined across strata by sample van Elteren weights."""
        auc, _, _ = self.each(boot_w * ipw_w)
        _, n_p, n_c = self.each(boot_w)
        return van_elteren(auc, n_p, n_c)

    def combined_population_pairs(self, boot_w: Array, ipw_w: Array) -> float:
        """Within-stratum IPW AUROCs combined across strata by IPW comparable-pair totals N_p N_c."""
        return population_pairs(*self.each(boot_w * ipw_w))


def _mean(x: Array) -> float:
    finite = x[np.isfinite(x)]
    return float(finite.mean()) if finite.size else math.nan


def _weighted(x: Array, weights: Array, mask: Bool) -> float:
    m = mask & np.isfinite(x) & np.isfinite(weights) & (weights > 0)
    return float(np.sum(weights[m] * x[m]) / np.sum(weights[m])) if m.any() else math.nan


def _wmean(x: Array, w: Array) -> float:
    total = float(w.sum())
    return float(np.dot(w, x) / total) if total > 0 else math.nan


# --- the damages of a cohort -----------------------------------------------------------------


@dataclass(frozen=True)
class CohortSpec:
    config: str  # PATHS keys
    pairs: str | None  # None: the config root's pairs
    half: str  # "A", "B" or "all"
    year: int | None = None  # the current inspection's fiscal year (national memos)
    blocks: str | None = None
    selection: str | None = None
    population: tuple[str, str] | None = None  # (PATHS key, the field of each area)


COHORTS: dict[str, CohortSpec] = {
    "kanto": CohortSpec("kanto_config", None, "B"),
    "chubu": CohortSpec("chubu_config", "chubu_pairs", "all"),
    "national_s1": CohortSpec("national_s1_config", "national_s1_pairs", "all", 2024,
                              "national_s1_blocks", "national_s1_selection",
                              ("national_s1_population", "bridges_2024")),
    "national_s1_confirm": CohortSpec("national_s1_confirm_config", "national_s1_confirm_pairs",
                                      "all", 2025, "national_s1_confirm_blocks",
                                      "national_s1_confirm_selection",
                                      ("national_s1_confirm_population", "listed")),
}  # fmt: skip


@dataclass
class Cohort:
    name: str
    spec: CohortSpec
    root: Path  # the config's root
    config: dict[str, Any]
    pairs: Path
    cross: list[dict[str, Any]]


def load_cohort(name: str, paths: Mapping[str, Path], allow_unfiltered: bool = False) -> Cohort:
    """The cohort's damage pairs as its audit kept them (confirm units, its half)."""
    spec = COHORTS[name]
    config_path = paths[spec.config]
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = (config_path.parent / config["root"]).resolve()
    pairs = paths[spec.pairs] if spec.pairs else root / "pairs"
    refuse_unfiltered_chubu(pairs, allow_unfiltered)
    salt = (root / "SALT").read_text(encoding="utf-8").strip() if spec.half != "all" else ""
    cross = [r for r in read_jsonl_gz(pairs / "cross.jsonl.gz")
             if r.get("role", CONFIRM) == CONFIRM
             and (spec.half == "all" or half(r["unit"], salt) == spec.half)]  # fmt: skip
    return Cohort(name, spec, root, config, pairs, cross)


@dataclass
class Damages:
    """Per damage with a visible change: its row and the arrays the statistics use."""

    rows: list[Mapping[str, Any]]
    change: NDArray[np.str_]
    delta: Array
    units: list[str]
    area: NDArray[np.str_]
    damage_type: NDArray[np.str_]
    g0: NDArray[np.str_]
    g1: NDArray[np.str_]

    @classmethod
    def of(cls, rows: Sequence[Mapping[str, Any]], delta: Sequence[float]) -> "Damages":
        def col(name: str) -> NDArray[np.str_]:
            return np.array([str(r.get(name)) for r in rows], dtype=str)

        return cls(list(rows), col("change"), np.asarray(delta, dtype=float),
                   [str(r["unit"]) for r in rows], col("area"), col("damage_type"), col("g0"),
                   col("g1"))  # fmt: skip

    def subset(self, mask: Bool) -> "Damages":
        idx = np.flatnonzero(mask)
        return Damages.of([self.rows[i] for i in idx], self.delta[idx])

    def __len__(self) -> int:
        return len(self.rows)


def rater_damages_and_model(cohort: Cohort, rater_name: str) -> tuple[Damages, Rater]:
    rater = load_rater(cohort.config["raters"][rater_name], cohort.root)
    kept, _, delta = visible_changes(cohort.cross, rater)
    return Damages.of(kept, delta), rater


def rater_damages(cohort: Cohort, rater_name: str) -> Damages:
    return rater_damages_and_model(cohort, rater_name)[0]


def _strata(*parts: Sequence[str]) -> NDArray[np.str_]:
    return np.array(["|".join(map(str, p)) for p in zip(*parts, strict=True)], dtype=str)


# --- 1. regions combined three ways ----------------------------------------------------------

OUTCOMES: dict[str, tuple[str | None, str, float, int]] = {
    "repair": (None, "better", -1.0, REGION_MIN_BETTER),
    "cracking_worsening": (CRACKING, "worse", 1.0, MIN_TYPE),
    "corrosion_worsening": (CORROSION, "worse", 1.0, MIN_TYPE),
}
COMBINATIONS = (
    ("van_elteren", 0.5), ("van_elteren_eligible", 0.5),
    ("equal_region", 0.5), ("equal_region_min5", 0.5),
    ("bridge_population_weighted", 0.5), ("bridge_population_weighted_min5", 0.5),
    ("equal_region_minus_van_elteren", 0.0), ("bridge_population_minus_van_elteren", 0.0),
    ("equal_region_minus_van_elteren_eligible", 0.0),
    ("bridge_population_minus_van_elteren_eligible", 0.0),
)  # fmt: skip
PRINT_COMBINATIONS = (
    ("high_van_elteren", 0.5), ("low_van_elteren", 0.5), ("high_minus_low_van_elteren", None),
    ("high_equal_region", 0.5), ("low_equal_region", 0.5), ("high_minus_low_equal_region", None),
)  # fmt: skip


def reweighted_regions(
    d: Damages, population: Mapping[str, float], high: Sequence[str], n_boot: int,
    seed: int = 0,
) -> dict[str, Any]:  # fmt: skip
    """Per outcome: each region's AUROC and the regions combined (module docstring, 1)."""
    out: dict[str, Any] = {}
    ones = np.ones(len(d))
    for name, (damage_type, positive, sign, min_events) in OUTCOMES.items():
        typed = (
            np.ones(len(d), dtype=bool) if damage_type is None else d.damage_type == damage_type
        )
        strata = Strata.build(sign * d.delta, typed & (d.change == positive),
                              typed & (d.change == "same"), d.area)  # fmt: skip
        names = np.array(strata.names, dtype=str)
        _, n_p0, n_c0 = strata.each(ones)
        eligible = (n_p0 >= min_events) & (n_c0 >= MIN_TYPE)
        min5 = (n_p0 >= MIN_ANY) & (n_c0 >= MIN_ANY)
        pop = np.array([float(population.get(r, math.nan)) for r in names])
        high_mask = np.isin(names, list(high))

        def stat(w: Array, strata: Strata = strata, eligible: Bool = eligible, min5: Bool = min5,
                 pop: Array = pop, high_mask: Bool = high_mask) -> Array:  # fmt: skip
            auc, n_p, n_c = strata.each(w)
            ve = van_elteren(auc, n_p, n_c)
            ve_el = van_elteren(auc[eligible], n_p[eligible], n_c[eligible])
            eq = _mean(auc[eligible])
            popw = _weighted(auc, pop, eligible)
            hi = van_elteren(auc[high_mask], n_p[high_mask], n_c[high_mask])
            lo = van_elteren(auc[~high_mask], n_p[~high_mask], n_c[~high_mask])
            hi_eq, lo_eq = _mean(auc[eligible & high_mask]), _mean(auc[eligible & ~high_mask])
            return np.r_[auc, ve, ve_el, eq, _mean(auc[min5]), popw, _weighted(auc, pop, min5),
                         eq - ve, popw - ve, eq - ve_el, popw - ve_el,
                         hi, lo, hi - lo, hi_eq, lo_eq, hi_eq - lo_eq]  # fmt: skip

        full, draws = bootstrap(stat, d.units, d.area, n_boot, seed)
        k = len(names)
        block: dict[str, Any] = {
            "min_events": min_events,
            "regions": {
                str(r): {
                    "positives": int(n_p0[j]),
                    "controls": int(n_c0[j]),
                    "eligible": bool(eligible[j]),
                    "population": pop[j],
                    **interval(full[j], draws[:, j], 0.5),
                }
                for j, r in enumerate(names)
            },  # fmt: skip
            "eligible_regions": [str(r) for r in names[eligible]],
            "min5_regions": [str(r) for r in names[min5]],
        }
        for i, (label, null) in enumerate([*COMBINATIONS, *PRINT_COMBINATIONS]):
            block[label] = interval(full[k + i], draws[:, k + i], 0.0 if null is None else null)
        block["high_print_regions"] = [str(r) for r in names[high_mask]]
        out[name] = block
    return out


def print_rates(selection: Mapping[str, Any] | None) -> tuple[dict[str, float], list[str], str]:
    """Each region's share of unchanged damages printed with a previous photograph, and the
    regions above ``HIGH_PRINT_RATE`` (``HIGH_PRINT`` without pair_selection.json)."""
    if selection is None:
        return {}, list(HIGH_PRINT), "fixed list (pair_selection.json absent)"
    rates = {}
    for key, block in selection.get("shares", {}).get("all", {}).items():
        area, _, change = key.partition("|")
        if change == "same" and area != "all" and block.get("printed_share") is not None:
            rates[area] = float(block["printed_share"])
    if not rates:
        return {}, list(HIGH_PRINT), "fixed list (no unchanged shares in pair_selection.json)"
    high = sorted(a for a, v in rates.items() if v > HIGH_PRINT_RATE)
    return rates, high, f"pair_selection.json, printed_share of unchanged > {HIGH_PRINT_RATE}"


def region_population(path: Path | None, key: str, d: Damages) -> tuple[dict[str, float], str]:
    """Bridges per region in the cycle's xROAD list, else the cohort's audited bridges."""
    if path is not None and path.exists():
        areas = json.loads(path.read_text(encoding="utf-8")).get("areas", {})
        pop = {str(a): float(v[key]) for a, v in areas.items()
               if isinstance(v, Mapping) and isinstance(v.get(key), int | float)}  # fmt: skip
        if pop:
            return pop, f"{path.name}: {key}"
    bridges: dict[str, set[str]] = defaultdict(set)
    for r in d.rows:
        bridges[str(r.get("area"))].add(str(r.get("bridge")))
    return {a: float(len(b)) for a, b in bridges.items()}, "audited bridges per region (fallback)"


# --- 2. inverse-probability weights for the printed previous photograph ----------------------


def _preexisting_rc_share(group: Mapping[str, Any], key: str) -> float | None:
    """Paired share among pre-existing damages (g0 != 'a') when grade counts exist, else key's."""
    grades = group.get(f"{key}|by_previous_grade")
    if isinstance(grades, Mapping):
        num = den = 0
        have_counts = False
        for g, cell in grades.items():
            if g == "a" or not isinstance(cell, Mapping):
                continue
            if "paired" in cell and "damages" in cell:
                have_counts = True
                num += int(cell["paired"])
                den += int(cell["damages"])
        if have_counts:
            return (num / den) if den > 0 else None
    val = (group.get(key) or {}).get("paired_share")
    return None if val is None else float(val)


def selection_probabilities(
    rows: Sequence[Mapping[str, Any]], shares: Mapping[str, Any]
) -> tuple[Array, Array, int]:
    """p_rc (over pre-existing damages, g0 != 'a') and p_rcg per row (NaN where pair_selection.json
    has no stratum or g0 == 'a'), and the number of rows whose p_rcg fell back to p_rc."""
    p_rc, p_rcg, fallback = [], [], 0
    for r in rows:
        if str(r.get("g0")) == "a":
            p_rc.append(math.nan)
            p_rcg.append(math.nan)
            continue
        group = shares.get(GROUP_OF.get(str(r["damage_type"]), "all"), {})
        key = f"{r.get('area')}|{r['change']}"
        rc = _preexisting_rc_share(group, key)
        rcg = ((group.get(f"{key}|by_previous_grade") or {}).get(str(r["g0"])) or {}).get(
            "paired_share"
        )
        if rcg is None:
            fallback += 1
            rcg = rc
        p_rc.append(math.nan if rc is None else float(rc))
        p_rcg.append(math.nan if rcg is None else float(rcg))
    return np.array(p_rc), np.array(p_rcg), fallback


def ipw_weights(p: Array, floor: float = P_FLOOR) -> Array:
    """1 / max(p, floor); 0 where p is unknown (the row is left out of the weighted AUROCs)."""
    out = np.zeros(len(p))
    known = np.isfinite(p)
    out[known] = 1.0 / np.maximum(p[known], floor)
    return out


IPW_LEVELS = (
    "pooled",
    "within_region",
    "within_region_grade",
    "within_region_population_pairs",
    "within_region_grade_population_pairs",
)
IPW_SCHEMES = ("unweighted", "ipw_region_change", "ipw_region_change_grade")


def ipw_selection(d: Damages, shares: Mapping[str, Any], n_boot: int, seed: int = 0
                  ) -> dict[str, Any]:  # fmt: skip
    """Worsening AUROCs of corrosion and cracking on pre-existing damages (g0 != 'a'), unweighted
    and inverse-probability weighted (within_region / within_region_grade combine strata by sample
    van Elteren weights; *_population_pairs combine strata by IPW comparable-pair totals N_p N_c)."""
    out: dict[str, Any] = {}
    for group in ("corrosion", "cracking"):
        typed = d.damage_type == TYPE_GROUPS[group]
        sub_all = d.subset(typed)
        excluded_g0_a = int(np.sum(sub_all.g0 == "a"))
        sub = sub_all.subset(sub_all.g0 != "a")
        worse, same = sub.change == "worse", sub.change == "same"
        p_rc, p_rcg, fallback = selection_probabilities(sub.rows, shares)
        w_rc, w_rcg = ipw_weights(p_rc), ipw_weights(p_rcg)
        known = np.isfinite(p_rc) & np.isfinite(p_rcg)
        s_pool = Strata.build(sub.delta, worse & known, same & known,
                              np.full(len(sub), "all", dtype=str))
        s_reg = Strata.build(sub.delta, worse & known, same & known, sub.area)
        s_rg = Strata.build(sub.delta, worse & known, same & known, _strata(sub.area, sub.g0))

        def stat(w: Array, s_pool: Strata = s_pool, s_reg: Strata = s_reg, s_rg: Strata = s_rg,
                 w_rc: Array = w_rc, w_rcg: Array = w_rcg) -> Array:  # fmt: skip
            vals = []
            for s, mode in ((s_pool, "ve"), (s_reg, "ve"), (s_rg, "ve"),
                            (s_reg, "pop"), (s_rg, "pop")):
                comb = s.combined_sample_ve if mode == "ve" else s.combined_population_pairs
                base = comb(w, np.ones(len(w)))
                a, b = comb(w, w_rc), comb(w, w_rcg)
                vals += [base, a, b, a - base, b - base]
            return np.array(vals)

        full, draws = bootstrap(stat, sub.units, sub.area, n_boot, seed)
        block: dict[str, Any] = {
            "pairs": len(sub), "excluded_new_g0_a": excluded_g0_a,
            "worse": int(worse.sum()), "unchanged": int(same.sum()),
            "without_probability": int((~known).sum()), "p_rcg_from_p_rc": fallback,
            "p_floor": P_FLOOR,
            "at_floor": int(np.sum(np.isfinite(p_rcg) & (p_rcg < P_FLOOR))),
            "mean_p_rcg": {c: _mean(p_rcg[sub.change == c]) for c in ("worse", "same")},
            "weight_range": [float(np.min(w_rcg[known])), float(np.max(w_rcg[known]))]
            if known.any() else None,
        }  # fmt: skip
        labels = [*IPW_SCHEMES, "ipw_region_change_minus_unweighted",
                  "ipw_region_change_grade_minus_unweighted"]  # fmt: skip
        for j, level in enumerate(IPW_LEVELS):
            block[level] = {
                label: interval(full[5 * j + i], draws[:, 5 * j + i],
                                0.0 if label.endswith("minus_unweighted") else 0.5)
                for i, label in enumerate(labels)
            }  # fmt: skip
        out[group] = block
    return out


def _corrosion_alt_scores(
    rows: Sequence[Mapping[str, Any]], rater: Rater, mode: str
) -> tuple[Damages, dict[str, float]]:
    """Damages scored for CORROSION under ``same_type_zero`` (every non-CORROSION parsed answer is 0,
    so 100% of pairs with parsed answers are kept) or ``same_type_only`` (only CORROSION and
    no-damage answers kept)."""
    kept_rows: list[Mapping[str, Any]] = []
    deltas: list[float] = []
    by_grade: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r.get("damage_type") != CORROSION:
            continue
        sides: dict[str, float] = {}
        for side, photo in (("previous", first_previous(r)), ("current", first_current(r))):
            vals = []
            for ans in _answers(rater, photo):
                cls, sev, _ = classify_answer(ans, CORROSION)
                if cls == "unparsed":
                    continue
                if mode == "same_type_zero":
                    vals.append(float(sev) if cls == "same_type" and sev is not None else 0.0)
                elif mode == "same_type_only" and cls in ("same_type", "no_damage"):
                    vals.append(float(sev) if cls == "same_type" and sev is not None else 0.0)
            if vals:
                sides[side] = float(np.mean(vals))
        if "current" in sides:
            by_grade[str(r.get("g1"))].append(sides["current"])
        if "previous" in sides and "current" in sides:
            kept_rows.append(r)
            deltas.append(sides["current"] - sides["previous"])
    means = {g: float(np.mean(by_grade[g])) for g in DEGREES if by_grade.get(g)}
    return Damages.of(kept_rows, deltas), means


def corrosion_no_attrition_and_transitions(
    rows: Sequence[Mapping[str, Any]], rater: Rater, national: bool, n_boot: int, seed: int = 0
) -> dict[str, Any]:
    """Zero-imputed corrosion-only score (100% pair retention) and corrosion transitions under both
    ``same_type_zero`` and ``same_type_only``."""
    total_cor = sum(1 for r in rows if r.get("damage_type") == CORROSION)
    out: dict[str, Any] = {"total_corrosion_pairs": total_cor}
    for mode in ("same_type_zero", "same_type_only"):
        d, means = _corrosion_alt_scores(rows, rater, mode)
        strata = _strata(d.area, d.g0)
        worse, same, better = d.change == "worse", d.change == "same", d.change == "better"
        s_w = Strata.build(d.delta, worse, same, strata)
        s_r = Strata.build(-d.delta, better, same, strata)
        focus = np.isin(d.area, list(FOCUS))
        s_wf = Strata.build(d.delta, worse & focus, same & focus, strata) if national else None
        s_wo = Strata.build(d.delta, worse & ~focus, same & ~focus, strata) if national else None

        def stat(
            w: Array,
            s_w: Strata = s_w,
            s_r: Strata = s_r,
            s_wf: Strata | None = s_wf,
            s_wo: Strata | None = s_wo,
        ) -> Array:
            vals = [s_w.combined(w), s_r.combined(w)]
            if s_wf is not None and s_wo is not None:
                vf, vo = s_wf.combined(w), s_wo.combined(w)
                vals += [vf, vo, vo - vf]
            return np.array(vals)

        full, draws = bootstrap(stat, d.units, d.area, n_boot, seed) if len(d) else (np.empty(0), np.empty((0, 0)))
        blk: dict[str, Any] = {
            "pairs": len(d),
            "kept_share": (len(d) / total_cor) if total_cor else math.nan,
            "mean_current_by_grade": means,
            "worse": interval(full[0], draws[:, 0], 0.5) if full.size else None,
            "repair": interval(full[1], draws[:, 1], 0.5) if full.size else None,
            "transitions": transitions(d, n_boot, seed) if len(d) else {},
        }
        if national and full.size >= 5:
            blk["regions"] = {
                "focus": interval(full[2], draws[:, 2], 0.5),
                "other": interval(full[3], draws[:, 3], 0.5),
                "difference": interval(full[4], draws[:, 4], 0.0),
            }
        out[mode] = blk
    return out


def transitions(d: Damages, n_boot: int, seed: int = 0) -> dict[str, Any]:
    """Each corrosion transition against unchanged corrosion of its region and previous grade."""
    cor = d.damage_type == CORROSION
    same = cor & (d.change == "same")
    strata = _strata(d.area, d.g0)
    out: dict[str, Any] = {
        "unchanged_by_previous_grade": {
            g: {"damages": int((same & (d.g0 == g)).sum()),
                "mean_visible_change": _mean(d.delta[same & (d.g0 == g)])}
            for g in DEGREES if (same & (d.g0 == g)).any()
        },
    }  # fmt: skip
    items: list[tuple[str, Strata, Bool]] = []
    for name, (a, b, kind) in TRANSITIONS.items():
        pos = cor & (d.change == "worse") & (d.g0 == a) & (d.g1 == b)
        out[name] = {"kind": kind, "worse": int(pos.sum())}
        if pos.any():
            items.append((name, Strata.build(d.delta, pos, same, strata), pos))

    def stat(w: Array) -> Array:
        vals: list[float] = []
        for _, s, pos in items:
            num = den = control_num = 0.0
            for p, c in zip(s.pos, s.con, strict=True):
                wc, wp = w[c], w[p]
                if wc.sum() > 0 and wp.sum() > 0:
                    m = _wmean(d.delta[c], wc)
                    num += float(np.dot(wp, d.delta[p] - m))
                    control_num += float(wp.sum()) * m
                    den += float(wp.sum())
            vals += [s.combined(w), _wmean(d.delta[pos], w[pos]),
                     control_num / den if den else math.nan, num / den if den else math.nan]  # fmt: skip
        return np.array(vals)

    if items:
        full, draws = bootstrap(stat, d.units, d.area, n_boot, seed)
        labels = (("auroc", 0.5), ("mean_visible_change", None),
                  ("unchanged_mean_in_strata", None), ("difference", 0.0))  # fmt: skip
        for j, (name, s, _) in enumerate(items):
            out[name]["unchanged_in_strata"] = int(sum(len(c) for c in s.con))
            for i, (label, null) in enumerate(labels):
                out[name][label] = interval(full[4 * j + i], draws[:, 4 * j + i], null)
    return out


@lru_cache(maxsize=200_000)
def memo_labels(text: str, year: int | None = None) -> frozenset[Progression]:
    """Progression labels the current part of a memo states (``parse_memo``: the earlier
    inspections' sections are left out)."""
    parsed = parse_memo(text, current_year=year)
    sentences = [*parsed.progression_statements, *parsed.narrative, *parsed.notes, *parsed.headers]
    return frozenset(lab for lab in map(classify_progression, sentences) if lab is not None)


@lru_cache(maxsize=200_000)
def memo_current_text(text: str, year: int | None = None) -> str:
    parsed = parse_memo(text, current_year=year)
    return "\n".join([*parsed.narrative, *parsed.progression_statements, *parsed.notes,
                      *parsed.headers, *parsed.measurements])  # fmt: skip


def stated_from_labels(rows: Sequence[Mapping[str, Any]]) -> tuple[Bool, Bool]:
    """(states progression, known) from the record's own progression label (Kanto, Chubu)."""
    labels = [r.get("progression") for r in rows]
    stated = np.array([lab in (Progression.PROGRESSED.value, Progression.NEW.value)
                       for lab in labels])  # fmt: skip
    return stated, np.array([lab is not None for lab in labels])


def stated_from_memos(
    rows: Sequence[Mapping[str, Any]], memos: Mapping[str, Sequence[str]], year: int | None
) -> tuple[Bool, Bool]:
    """(states progression, known) from the damage's current blocks' memos (national)."""
    stated, known = [], []
    for r in rows:
        texts = memos.get(str(r["damage"]))
        known.append(texts is not None)
        stated.append(bool(texts) and any(memo_labels(t, year) & STATED for t in texts))
    return np.array(stated, dtype=bool), np.array(known, dtype=bool)


def clean_unchanged(d: Damages, stated: Bool, known: Bool, n_boot: int, seed: int = 0
                    ) -> dict[str, Any]:  # fmt: skip
    """Worsening against every unchanged damage and against those stating no progression."""
    out: dict[str, Any] = {}
    for group, damage_type in TYPE_GROUPS.items():
        typed = (
            np.ones(len(d), dtype=bool) if damage_type is None else d.damage_type == damage_type
        )
        worse, same = typed & (d.change == "worse"), typed & (d.change == "same")
        clean = same & known & ~stated
        says = same & known & stated
        strata = _strata(d.area, d.damage_type, d.g0)
        s_all = Strata.build(d.delta, worse, same, strata)
        s_clean = Strata.build(d.delta, worse, clean, strata)
        s_says = Strata.build(d.delta, says, clean, strata)

        def stat(w: Array, s_all: Strata = s_all, s_clean: Strata = s_clean,
                 s_says: Strata = s_says) -> Array:  # fmt: skip
            a, c = s_all.combined(w), s_clean.combined(w)
            return np.array([a, c, c - a, s_says.combined(w)])

        block: dict[str, Any] = {
            "worse": int(worse.sum()), "unchanged": int(same.sum()),
            "unchanged_known": int((same & known).sum()), "unchanged_stating": int(says.sum()),
            "share_stating": float(says.sum() / (same & known).sum()) if (same & known).any()
            else None,
        }  # fmt: skip
        if worse.any() and same.any():
            full, draws = bootstrap(stat, d.units, d.area, n_boot, seed)
            for i, (label, null) in enumerate((("worse_vs_unchanged", 0.5),
                                               ("worse_vs_clean_unchanged", 0.5),
                                               ("clean_minus_all", 0.0),
                                               ("stating_vs_clean_unchanged", 0.5))):  # fmt: skip
                block[label] = interval(full[i], draws[:, i], null)
        out[group] = block
    return out


def block_memos(blocks: Sequence[Mapping[str, Any]], salt: str) -> dict[str, list[str]]:
    """Salted damage key (as ``xroad_pairs.build`` hashes it) -> its current blocks' memos."""
    out: dict[str, list[str]] = {}
    for b in blocks:
        if b.get("previous_no") is not None:
            continue
        key = salted_digest(salt, "damage", *xroad_pairs.damage_key(b))[: xroad_pairs.ID_LENGTH]
        memos = out.setdefault(key, [])
        memo = str(b.get("memo") or "").strip()
        if memo and memo not in memos:
            memos.append(memo)
    return out


# --- 4. between-site spread: reliability, Mundlak, empirical Bayes ---------------------------


def site_reliability(
    delta: Array, units: Sequence[str], min_rows: int = SITE_MIN, splits: int = SPLITS,
    seed: int = 0,
) -> dict[str, Any]:  # fmt: skip
    """Split-half reliability of the sites' mean visible change (sites with ``min_rows`` damages):
    the correlation of the two halves' means over sites, averaged over ``splits`` random splits,
    and Spearman-Brown's 2r / (1 + r)."""
    names, codes = np.unique(np.asarray(units, dtype=str), return_inverse=True)
    counts = np.bincount(codes, minlength=len(names))
    keep = counts[codes] >= min_rows
    if not keep.any():
        return {"sites": 0}
    _, c = np.unique(codes[keep], return_inverse=True)
    x = delta[keep]
    n_sites = int(c.max()) + 1
    size = np.bincount(c, minlength=n_sites)
    rng = np.random.default_rng(seed)
    rs = []
    for _ in range(splits):
        order = np.lexsort((rng.random(len(x)), c))
        sorted_c = c[order]
        rank = np.arange(len(x)) - np.searchsorted(sorted_c, sorted_c, side="left")
        first = np.empty(len(x), dtype=bool)
        first[order] = rank < size[sorted_c] // 2
        m1 = np.bincount(c[first], x[first], n_sites) / np.bincount(c[first], minlength=n_sites)
        m2 = np.bincount(c[~first], x[~first], n_sites) / np.bincount(c[~first], minlength=n_sites)
        if np.std(m1) > 0 and np.std(m2) > 0:
            rs.append(float(np.corrcoef(m1, m2)[0, 1]))
    r = float(np.mean(rs)) if rs else math.nan
    return {"sites": n_sites, "damages": int(keep.sum()), "splits": splits,
            "split_half_r": r, "split_half_r_sd": float(np.std(rs)) if rs else math.nan,
            "spearman_brown": 2 * r / (1 + r) if np.isfinite(r) and r > -1 else math.nan}  # fmt: skip


def fit_fe_logit(
    y: Array, offset: Array, codes: NDArray[np.int64], n_groups: int, x: Array,
    weights: Array | None = None, ridge: float = 1 / OFFICE_PRIOR_SD**2,
    start: tuple[Array, Array] | None = None, iters: int = 100, tol: float = 1e-9,
) -> tuple[Array, Array]:  # fmt: skip
    """Maximum likelihood of y ~ Bernoulli(sigmoid(offset + a[group] + x b)) with frequency
    ``weights`` and a normal prior (``ridge`` = 1 / SD^2) on the group intercepts ``a``: Newton
    steps solved through the Schur complement of the groups' diagonal block."""
    w = np.ones(len(y)) if weights is None else weights
    a = np.zeros(n_groups) if start is None else start[0].copy()
    b = np.zeros(x.shape[1]) if start is None else start[1].copy()
    for _ in range(iters):
        q = expit(offset + a[codes] + x @ b)
        r, v = w * (y - q), w * q * (1 - q)
        ga = np.bincount(codes, r, n_groups) - ridge * a
        gb = x.T @ r
        dd = np.bincount(codes, v, n_groups) + ridge
        bb = np.column_stack(
            [np.bincount(codes, v * x[:, j], n_groups) for j in range(x.shape[1])]
        )
        cc = (x * v[:, None]).T @ x + 1e-10 * np.eye(x.shape[1])
        schur = cc - bb.T @ (bb / dd[:, None])
        db = np.linalg.solve(schur, gb - bb.T @ (ga / dd))
        da = (ga - bb @ db) / dd
        step = max(float(np.abs(da).max(initial=0.0)), float(np.abs(db).max(initial=0.0)))
        scale = min(1.0, 2.0 / step) if step > 0 else 1.0
        a += scale * da
        b += scale * db
        if step < tol:
            break
    return a, b


def _offset_codes(types: Sequence[str], g0: Sequence[str]) -> NDArray[np.int64]:
    return np.unique(_strata(types, g0), return_inverse=True)[1].astype(np.int64)


def baseline_offset(y: Array, codes: NDArray[np.int64], w: Array) -> Array:
    """The logit of ``spread_vs_photos.baseline`` (the rate per type x previous grade, add-one
    smoothed) under row weights ``w``."""
    n = int(codes.max()) + 1 if len(codes) else 0
    hits, total = np.bincount(codes, w * y, n), np.bincount(codes, w, n)
    return logit(((hits + 1.0) / (total + 2.0))[codes])


def site_means(delta: Array, units: Sequence[str]) -> Array:
    _, codes = np.unique(np.asarray(units, dtype=str), return_inverse=True)
    return (np.bincount(codes, delta) / np.bincount(codes))[codes]


def mundlak(d: Damages, n_boot: int, seed: int = 0) -> dict[str, Any]:
    """Between-site and within-site slopes of the visible change on recorded worsening, over the
    baseline offset and each office's intercept."""
    y = (d.change == "worse").astype(float)
    office_names = [str(r.get("office") or r["unit"]) for r in d.rows]
    _, office = np.unique(np.asarray(office_names, dtype=str), return_inverse=True)
    n_offices = int(office.max()) + 1
    mean = site_means(d.delta, d.units)
    x = np.column_stack([mean, d.delta - mean])
    tg = _offset_codes(d.damage_type, d.g0)
    start = fit_fe_logit(y, baseline_offset(y, tg, np.ones(len(y))), office, n_offices, x)

    def stat(w: Array) -> Array:
        _, b = fit_fe_logit(y, baseline_offset(y, tg, w), office, n_offices, x, weights=w,
                            start=start)  # fmt: skip
        return np.array([b[0], b[1], b[0] - b[1]])

    full, draws = bootstrap(stat, d.units, d.area, n_boot, seed)
    return {"damages": len(d), "worse": int(y.sum()), "sites": len(set(d.units)),
            "offices": n_offices,
            "between_site_slope": interval(full[0], draws[:, 0], 0.0),
            "within_site_slope": interval(full[1], draws[:, 1], 0.0),
            "between_minus_within": interval(full[2], draws[:, 2], 0.0)}  # fmt: skip


def eb_intercepts(y: NDArray[np.int64], p: Array, groups: Sequence[str]
                  ) -> tuple[float, list[str], Array]:  # fmt: skip
    """tau (maximum likelihood, as ``panel_forecast.random_intercept_sd``) and each group's
    conditional mode of its random intercept over the offset logit(p)."""
    names, codes = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
    model = RandomIntercept(y, _logit(p), codes.astype(np.int64), len(names))

    def profile(tau: float) -> tuple[float, float]:
        res = minimize_scalar(lambda b0: -model.loglik(b0, tau), bounds=(-5.0, 5.0),
                              method="bounded", options={"xatol": 1e-5})  # fmt: skip
        return -float(res.fun), float(res.x)

    best = minimize_scalar(lambda t: -profile(t)[0], bounds=(0.0, TAU_MAX), method="bounded",
                           options={"xatol": 1e-3})  # fmt: skip
    tau = float(best.x)
    if profile(0.0)[0] > -float(best.fun) or tau <= 0:
        return 0.0, [str(n) for n in names], np.zeros(len(names))
    _, b0 = profile(tau)
    model.loglik(b0, tau)
    return tau, [str(n) for n in names], model.u.copy()


def _weighted_corr(a: Array, b: Array, w: Array) -> float:
    total = w.sum()
    if total <= 0:
        return math.nan
    ma, mb = np.dot(w, a) / total, np.dot(w, b) / total
    cov = np.dot(w, (a - ma) * (b - mb))
    va, vb = np.dot(w, (a - ma) ** 2), np.dot(w, (b - mb) ** 2)
    return float(cov / math.sqrt(va * vb)) if va > 0 and vb > 0 else math.nan


def eb_correlation(d: Damages, n_boot: int, seed: int = 0) -> dict[str, Any]:
    """Correlation over sites of their empirical-Bayes intercepts for recorded worsening (over the
    baseline offset with each office's own intercept) with their mean visible change; sites
    resampled within regions, the intercepts held at their full-data values."""
    y = (d.change == "worse").astype(np.int64)
    tg = _offset_codes(d.damage_type, d.g0)
    p0 = expit(baseline_offset(y.astype(float), tg, np.ones(len(y))))
    office_names = [str(r.get("office") or r["unit"]) for r in d.rows]
    shifted = oracle_intercepts(y, p0, office_names, prior_sd=OFFICE_FIXED_SD)
    tau, sites, u = eb_intercepts(y, shifted, d.units)
    index = {s: i for i, s in enumerate(sites)}
    codes = np.array([index[s] for s in d.units])
    n_rows = np.bincount(codes, minlength=len(sites))
    mean = np.bincount(codes, d.delta, len(sites)) / n_rows
    region = np.empty(len(sites), dtype=object)
    for i, a in zip(codes, d.area, strict=True):
        region[i] = str(a)
    out: dict[str, Any] = {"tau": tau, "sites": len(sites)}
    if tau <= 0:
        return out
    for label, keep in (
        ("all_sites", n_rows >= 1),
        (f"sites_with_{SITE_MIN}", n_rows >= SITE_MIN),
    ):
        idx = np.flatnonzero(keep)
        if len(idx) < 3:  # noqa: PLR2004
            out[label] = {"sites": int(len(idx))}
            continue
        uu, mm = u[idx], mean[idx]

        def stat(w: Array, uu: Array = uu, mm: Array = mm) -> float:
            return _weighted_corr(uu, mm, w)

        full, draws = bootstrap(stat, [sites[i] for i in idx], [region[i] for i in idx], n_boot,
                                seed)  # fmt: skip
        out[label] = {"sites": int(len(idx)), "pearson": interval(full[0], draws[:, 0], 0.0),
                      "spearman": _weighted_corr(rankdata(uu), rankdata(mm), np.ones(len(idx)))}  # fmt: skip
    return out


def latent_icc(tau: float | None) -> float | None:
    """tau^2 / (tau^2 + pi^2 / 3): the share of latent variance between groups."""
    if tau is None or not math.isfinite(tau):
        return None
    return tau**2 / (tau**2 + math.pi**2 / 3)


def spread_with_icc(rows: Sequence[Mapping[str, Any]], delta: Array, facts: bool
                    ) -> dict[str, Any]:  # fmt: skip
    out = spread(rows, delta, facts)
    for model in ("records_only", "with_visible_change", "with_bridge_facts", "with_both"):
        q = out.get(model)
        if isinstance(q, dict) and "tau" in q:
            q["latent_icc"] = {k: latent_icc(q.get(t)) for k, t in
                               (("estimate", "tau"), ("low", "low"), ("high", "high"))}  # fmt: skip
    return out


def site_spread(d: Damages, n_boot: int, seed: int = 0, facts: bool = False,
                splits: int = SPLITS) -> dict[str, Any]:  # fmt: skip
    """Section 4 for one cohort: per type group, on damages recorded worse or unchanged."""
    out: dict[str, Any] = {}
    modelled = np.isin(d.change, ["worse", "same"])
    for group, types in SPREAD_GROUPS.items():
        mask = modelled & (np.ones(len(d), dtype=bool) if types is None
                           else np.isin(d.damage_type, sorted(types)))  # fmt: skip
        if not mask.any():
            continue
        sub = d.subset(mask)
        out[group] = {
            "spread_vs_photos": spread_with_icc(sub.rows, sub.delta, facts),
            "site_mean_reliability": site_reliability(sub.delta, sub.units, splits=splits,
                                                      seed=seed),
            "mundlak": mundlak(sub, n_boot, seed),
            "eb_intercept_vs_site_mean": eb_correlation(sub, n_boot, seed),
        }  # fmt: skip
        rel = out[group]["site_mean_reliability"].get("spearman_brown")
        eb = out[group]["eb_intercept_vs_site_mean"].get(f"sites_with_{SITE_MIN}", {})
        if rel and rel > 0 and "pearson" in eb:
            eb["pearson_over_sqrt_reliability"] = eb["pearson"]["estimate"] / math.sqrt(rel)
    return out


# --- 5. record consistency -------------------------------------------------------------------

Item = tuple[
    str, Any, Any, str | None, str | None
]  # (stratum, earlier, later, g_earlier, g_later)


def share_difference(
    a: tuple[Mapping[str, int], Mapping[str, int]], b: tuple[Mapping[str, int], Mapping[str, int]],
    n_boot: int, seed: int = 0,
) -> dict[str, Any]:  # fmt: skip
    """Pooled share a minus pooled share b, clusters resampled with replacement."""
    clusters = sorted(set(a[1]) | set(b[1]))
    ha, ta, hb, tb = (np.array([m.get(c, 0) for c in clusters], dtype=float)
                      for m in (a[0], a[1], b[0], b[1]))  # fmt: skip
    if not (ta.sum() and tb.sum()):
        return {"estimate": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(clusters), size=(n_boot, len(clusters)))
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = ha[idx].sum(1) / ta[idx].sum(1) - hb[idx].sum(1) / tb[idx].sum(1)
    return {"estimate": float(ha.sum() / ta.sum() - hb.sum() / tb.sum()),
            **{k: v for k, v in interval(0.0, draws).items() if k != "estimate"},
            "clusters": len(clusters)}  # fmt: skip


def repeat_stats(items: Mapping[str, Sequence[Item]], n_boot: int, seed: int = 0
                 ) -> dict[str, Any]:  # fmt: skip
    """Exact repeats of measured values (two or more numbers; grade changed or not) and their
    chance levels within strata, clusters resampled."""

    def part(keep: Callable[[Item], bool]) -> tuple[dict[str, Any], tuple[Counter, Counter]]:
        kept = {c: [it[:3] for it in v if keep(it)] for c, v in items.items()}
        pairs = {c: v for c, v in kept.items() if v}
        hits = Counter({c: sum(a == b for _, a, b in v) for c, v in pairs.items()})
        totals = Counter({c: len(v) for c, v in pairs.items()})
        return ({**_share(hits, totals, seed),
                 "vs_chance": strata_bootstrap(pairs, N_BOOT_STRATA, seed)}, (hits, totals))  # fmt: skip

    def multi(it: Item) -> bool:
        return len(it[1][0]) >= 2 and len(it[2][0]) >= 2  # noqa: PLR2004

    def graded(it: Item) -> bool:
        return it[3] in DEGREES and it[4] in DEGREES

    changed, ch = part(lambda it: graded(it) and it[3] != it[4])
    unchanged, un = part(lambda it: graded(it) and it[3] == it[4])
    return {
        "measured_keys": sum(len(v) for v in items.values()),
        "multi_number_repeat": part(multi)[0],
        "repeat_when_grade_changed": {
            "changed": changed, "unchanged": unchanged,
            "difference_changed_minus_unchanged": share_difference(ch, un, n_boot, seed),
        },
    }  # fmt: skip


def registry_key_pairs(
    cache: Path, fid: str, pdf_root: Path | None, earlier: int = v0.EARLIER, later: int = LATER
) -> tuple[float, list[Item]] | None:
    """A registry bridge's key coverage and measured-value pairs with both grades, read as
    ``registry_score.later_state`` reads them (None without the later record)."""
    state = later_state(cache, fid, later, pdf_root=pdf_root, earlier=earlier)
    if state is None:
        return None
    if pdf_root is None:
        later_rows = v0.xroad_raw_rows(cache, fid, later, state["forms"])
    else:
        later_rows = v0.xroad_raw_rows(pdf_root, fid, later, v0.FORMS[:1])
    by_key = {_key(r): r for r in v0.fold(later_rows)}
    items: list[Item] = []
    for r in v0.fold(v0.xroad_raw_rows(cache, fid, earlier, state["forms"])):
        c = by_key.get(_key(r))
        mp = measured_value(r["value"], r["value_unit"])
        mc = measured_value(c["value"], c["value_unit"]) if c else None
        if mp and mc and c is not None:
            items.append((f"{fid}|{r['damage_type']}|{mc[1]}", mp, mc, r["grade"], c["grade"]))
    return float(state["key_coverage"]), items


def panel_items(rows: Sequence[Mapping[str, Any]], cluster: str = "unit"
                ) -> dict[str, list[Item]]:  # fmt: skip
    """Kanto's element panel keys as ``inherit.analyse`` pairs their measured values."""
    out: dict[str, list[Item]] = defaultdict(list)
    for r in rows:
        p, c = r["previous"], r["current"]
        mp, mc = measured_value(p["measured"], p["unit"]), measured_value(c["measured"], c["unit"])
        if mp and mc:
            out[str(r[cluster])].append((f"{r['bridge']}|{r['damage_code']}|{mc[1]}", mp, mc,
                                         p["grade"], c["grade"]))  # fmt: skip
    return dict(out)


def _norm_type(text: str) -> str:
    return canonical_type(text) or unicodedata.normalize("NFKC", text).strip()


def printed_vs_form(
    blocks: Sequence[Mapping[str, Any]], cache: Path, earlier: int = v0.EARLIER, seed: int = 0
) -> dict[str, Any]:
    """The previous grade printed beside FY2024 photographs against the earlier element forms."""
    counts: Counter[str] = Counter()
    printed: dict[tuple[str, ...], set[str]] = defaultdict(set)
    years: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for b in blocks:
        text = str(b.get("damage_type") or "")
        if not text or text == xroad_pairs.NO_DAMAGE_ROW or not b.get("member_code"):
            counts["blocks_untyped_or_without_member_code"] += 1
            continue
        key = (str(b["bridge"]), str(b.get("span") or ""), str(b["member_code"]),
               str(b.get("element_no") or "").lstrip("0"), _norm_type(text))  # fmt: skip
        if b.get("previous_no") is not None:
            years[key].add(str(b.get("previous_year") or ""))
            continue
        g0 = str(b.get("previous_grade") or "").lower()
        if g0 not in DEGREES:
            counts["current_blocks_without_printed_grade"] += 1
            continue
        printed[key].add(g0)
    exact: dict[tuple[str, ...], str | None] = {}
    main_span: dict[tuple[str, ...], set[str | None]] = defaultdict(set)
    with_form: set[str] = set()
    fids = sorted({k[0] for k in printed})
    with ThreadPoolExecutor(max_workers=24) as pool:
        fetched = list(pool.map(lambda fid: (fid, v0.xroad_raw_rows(cache, fid, earlier)), fids))
    for fid, rows in fetched:
        if not rows:
            counts["bridges_without_form"] += 1
            continue
        with_form.add(fid)
        for r in v0.fold(rows):
            k = (fid, r["span"], r["member_code"], r["element"].lstrip("0"),
                 _norm_type(r["damage_type"]))  # fmt: skip
            exact[k] = r["grade"]
            main_span[(fid, r["span"].split("-")[0], *k[2:])].add(r["grade"])
    counts["bridges_with_form"] = len(with_form)
    hits: dict[str, Counter[str]] = defaultdict(Counter)
    totals: dict[str, Counter[str]] = defaultdict(Counter)
    crosstab: Counter[str] = Counter()
    direction: Counter[str] = Counter()
    missing = object()
    for key, grades in printed.items():
        if key[0] not in with_form:
            continue
        if len(grades) > 1:
            counts["keys_printed_with_two_grades"] += 1
            continue
        g0 = next(iter(grades))
        form: Any = exact.get(key, missing)
        how = "exact"
        if form is missing:
            found = main_span.get((key[0], key[1].split("-")[0], *key[2:]), set())
            form, how = (next(iter(found)), "main_span") if len(found) == 1 else (missing, "")
        if form is missing:
            counts["keys_not_in_form"] += 1
            continue
        if form is None:
            counts["keys_ungraded_in_form"] += 1
            continue
        counts[f"keys_matched_{how}"] += 1
        agree = g0 == form
        in_year = years.get(key) == {str(earlier)}
        for group in (GROUP_OF.get(key[4], "other"), "all"):
            for scope in ("all_keys", f"previous_photographs_{earlier}"):
                if scope == "all_keys" or in_year:
                    hits[f"{scope}|{group}"][key[0]] += agree
                    totals[f"{scope}|{group}"][key[0]] += 1
        crosstab[f"{g0}>{form}"] += 1
        d = DEGREES.index(g0) - DEGREES.index(form)
        direction[
            "same" if d == 0 else ("printed_more_severe" if d > 0 else "printed_milder")
        ] += 1
    return {"counts": dict(sorted(counts.items())),
            "agreement": {k: _share(hits[k], totals[k], seed) for k in sorted(totals)},
            "direction": dict(direction), "printed_vs_form": dict(sorted(crosstab.items()))}  # fmt: skip


@dataclass(frozen=True)
class RecordText:
    """What a damage's current record says: memos, findings and the golds' progression labels."""

    memos: tuple[str, ...] = ()
    findings: tuple[str, ...] = ()
    labels: tuple[tuple[str | None, str | None], ...] = ()  # (progression, its source)
    year: int | None = None
    found: bool = False


def repair_flags(t: RecordText) -> dict[str, bool]:
    memo_repaired = any(Progression.REPAIRED in memo_labels(m, t.year) for m in t.memos)
    words = any(REPAIR_WORDS.search(memo_current_text(m, t.year)) for m in t.memos) or any(
        REPAIR_WORDS.search(f) for f in t.findings
    )
    label = any(p == Progression.REPAIRED.value and s == "memo" for p, s in t.labels)
    return {"memo_repaired": memo_repaired, "repair_words": bool(words),
            "record_label_repaired": label, "says_repair": memo_repaired or bool(words) or label,
            "text": bool(t.memos or t.findings), "found": t.found}  # fmt: skip


def better_without_repair(rows: Sequence[Mapping[str, Any]], texts: Sequence[RecordText],
                          seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """Share of recorded improvements whose record says nothing of a repair, by type group."""
    out: dict[str, Any] = {}
    flags = [repair_flags(t) for t in texts]
    for group, damage_type in TYPE_GROUPS.items():
        idx = [i for i, r in enumerate(rows) if r["change"] == "better"
               and (damage_type is None or r["damage_type"] == damage_type)]  # fmt: skip
        hits: Counter[str] = Counter()
        totals: Counter[str] = Counter()
        with_text_hits: Counter[str] = Counter()
        with_text: Counter[str] = Counter()
        for i in idx:
            unit = str(rows[i]["unit"])
            lacking = not flags[i]["says_repair"]
            hits[unit] += lacking
            totals[unit] += 1
            if flags[i]["text"]:
                with_text_hits[unit] += lacking
                with_text[unit] += 1
        out[group] = {
            "better": len(idx),
            "with_text": sum(with_text.values()),
            "found": sum(flags[i]["found"] for i in idx),
            "components": {k: sum(flags[i][k] for i in idx)
                           for k in ("memo_repaired", "repair_words", "record_label_repaired")},
            "lacking_repair": _share(hits, totals, seed),
            "lacking_repair_with_text": _share(with_text_hits, with_text, seed),
        }  # fmt: skip
    return out


def memos_by_photo(root: Path, photos: set[str]) -> dict[str, list[tuple[str | None, str, Any]]]:
    """Photo -> (recorded type, memo, inspection year) of its records: ``records/<office>`` and
    ``raw/<office>/tbl_photos`` aligned row by row, as ``inspection_vlm`` aligns them ({} without
    them)."""
    out: dict[str, list[tuple[str | None, str, Any]]] = defaultdict(list)
    if not (root / "raw").is_dir() or not (root / "records").is_dir():
        return {}
    for office in offices(root):
        rec, memo = (
            root / "records" / f"{office}.jsonl.gz",
            root / "raw" / office / "tbl_photos.jsonl.gz",
        )
        if not (rec.exists() and memo.exists()):
            continue
        records, raws = read_aligned(rec), read_aligned(memo)
        if len(records) != len(raws):
            continue
        for record, raw in zip(records, raws, strict=True):
            if record.get("photo") not in photos:
                continue
            if (record.get("bridge_id"), record.get("serial")) != (raw.get("橋梁管理番号"),
                                                                    raw.get("連番")):  # fmt: skip
                continue
            out[record["photo"]].append((recorded_type(record), str(raw.get("メモ") or ""),
                                         record.get("inspection_year")))  # fmt: skip
    return dict(out)


def db_texts(cohort: Cohort, rows: Sequence[Mapping[str, Any]]) -> list[RecordText]:
    """Kanto and Chubu: the memos of each damage's current photographs' records of its type, and
    the golds' findings and progression labels."""
    photos = {c["photo"] for r in rows for c in r["current"]}
    golds_path = cohort.root / "golds.jsonl.gz"
    golds = ({g["photo"]: g for g in read_jsonl_gz(golds_path) if g.get("photo") in photos}
             if golds_path.exists() else {})  # fmt: skip
    memos = memos_by_photo(cohort.root, photos)
    out = []
    for r in rows:
        texts, findings, labels, year = [], [], [], r.get("inspection_year")
        for c in r["current"]:
            for t, m, y in memos.get(c["photo"], []):
                if t == r["damage_type"] and m and m not in texts:
                    texts.append(m)
                    year = y or year
            g = golds.get(c["photo"])
            if g is not None:
                if g.get("finding"):
                    findings.append(str(g["finding"]))
                labels.append((g.get("progression"), g.get("progression_source")))
        out.append(RecordText(tuple(texts), tuple(findings), tuple(labels),
                              int(year) if year else None, bool(texts or labels)))  # fmt: skip
    return out


# --- orchestration ---------------------------------------------------------------------------


def _json(obj: Any) -> Any:  # noqa: ANN401
    """JSON-safe: numpy scalars to Python, NaN and infinities to None."""
    if isinstance(obj, Mapping):
        return {str(k): _json(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple | set | frozenset):
        return [_json(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Run:
    paths: dict[str, Path]
    n_boot: int
    seed: int
    rater: str
    allow_unfiltered: bool = False
    splits: int = SPLITS
    cohorts: dict[str, Cohort] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    damages: dict[str, Damages] = field(default_factory=dict)
    loaded_raters: dict[str, Rater] = field(default_factory=dict)
    blocks: dict[str, list[dict[str, Any]] | None] = field(default_factory=dict)
    memos: dict[str, dict[str, list[str]] | None] = field(default_factory=dict)

    def load(self, names: Sequence[str], with_rater: bool) -> None:
        """Each cohort's pairs, and with ``with_rater`` its visible changes; a missing input
        skips the cohort (its pairs stay for the record checks when only the answers are
        missing)."""
        for name in names:
            try:
                self.cohorts[name] = cohort = load_cohort(name, self.paths, self.allow_unfiltered)
            except FileNotFoundError as error:
                self.skipped[name] = f"missing input: {error.filename or error}"
                print(name, "skipped:", self.skipped[name], flush=True)
                continue
            if not with_rater:
                continue
            try:
                self.damages[name], self.loaded_raters[name] = rater_damages_and_model(
                    cohort, self.rater
                )
            except FileNotFoundError as error:
                self.skipped[name] = f"missing answers: {error.filename or error}"
                print(name, "skipped:", self.skipped[name], flush=True)
                continue
            print(name, "pairs", len(cohort.cross), "with a visible change",
                  len(self.damages[name]), flush=True)  # fmt: skip

    def path(self, key: str | None) -> Path | None:
        return None if key is None else self.paths.get(key)

    def cohort_blocks(self, name: str) -> list[dict[str, Any]] | None:
        if name not in self.blocks:
            p = self.path(COHORTS[name].blocks)
            self.blocks[name] = read_jsonl_gz(p) if p is not None and p.exists() else None
        return self.blocks[name]

    def cohort_memos(self, name: str) -> dict[str, list[str]] | None:
        if name not in self.memos:
            blocks, salt = self.cohort_blocks(name), self.paths["xroad_salt"]
            self.memos[name] = (block_memos(blocks, xroad_pairs.read_salt(salt, make=False))
                                if blocks is not None and salt.exists() else None)  # fmt: skip
        return self.memos[name]

    def selection(self, name: str) -> dict[str, Any] | None:
        p = self.path(COHORTS[name].selection)
        return json.loads(p.read_text(encoding="utf-8")) if p is not None and p.exists() else None

    def present(self, names: Sequence[str]) -> list[str]:
        return [n for n in names if n in self.damages]


def section_reweighted(run: Run) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in NATIONAL:
        if name not in run.damages:
            out[name] = {"skipped": run.skipped.get(name, "cohort not requested")}
            continue
        d = run.damages[name]
        spec = COHORTS[name]
        pop_key = spec.population or ("", "")
        population, pop_source = region_population(run.path(pop_key[0]), pop_key[1], d)
        rates, high, high_source = print_rates(run.selection(name))
        block = {"damages": len(d), "population": population, "population_source": pop_source,
                 "print_rates_unchanged": rates, "high_print_regions": high,
                 "high_print_source": high_source,
                 **reweighted_regions(d, population, high, run.n_boot, run.seed)}  # fmt: skip
        contrast = run.paths.get(f"{name}_contrast")
        if contrast is not None and contrast.exists():
            registered = json.loads(contrast.read_text(encoding="utf-8"))
            value = registered.get("raters", {}).get(run.rater, {}).get("cracking", {})
            if "estimate" in value:
                mine = block["cracking_worsening"]["van_elteren"]["estimate"]
                block["check_cracking_vs_contrast_json"] = {
                    "contrast_json": value["estimate"], "here": mine,
                    "equal": bool(abs(value["estimate"] - mine) < 1e-9)}  # fmt: skip
        out[name] = block
    return out


def section_ipw(run: Run) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in NATIONAL:
        selection = run.selection(name)
        if name not in run.damages or selection is None:
            out[name] = {"skipped": run.skipped.get(name, "no damages or no pair_selection.json")}
            continue
        out[name] = ipw_selection(run.damages[name], selection["shares"], run.n_boot, run.seed)
    return out


def section_transitions(run: Run) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in COHORTS:
        if name not in run.damages:
            out[name] = {"skipped": run.skipped.get(name, "cohort not requested")}
            continue
        d = run.damages[name]
        block: dict[str, Any] = {"corrosion_transitions": transitions(d, run.n_boot, run.seed)}
        if name in run.loaded_raters:
            block["corrosion_alt_scores"] = corrosion_no_attrition_and_transitions(
                run.cohorts[name].cross,
                run.loaded_raters[name],
                name in NATIONAL,
                run.n_boot,
                run.seed,
            )
        if name in NATIONAL:
            memos = run.cohort_memos(name)
            if memos is None:
                block["clean_unchanged"] = {"skipped": "no photograph blocks or no salt"}
                out[name] = block
                continue
            stated, known = stated_from_memos(d.rows, memos, COHORTS[name].year)
            source = "memos of the current photograph blocks"
        else:
            stated, known = stated_from_labels(d.rows)
            source = "the record's progression label"
        block["clean_unchanged"] = {"source": source,
                                    **clean_unchanged(d, stated, known, run.n_boot, run.seed)}  # fmt: skip
        out[name] = block
    return out


def section_mundlak(run: Run) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in COHORTS:
        if name not in run.damages:
            out[name] = {"skipped": run.skipped.get(name, "cohort not requested")}
            continue
        out[name] = {"pairs": str(run.cohorts[name].pairs.name),
                     **site_spread(run.damages[name], run.n_boot, run.seed, facts=name == "kanto",
                                   splits=run.splits)}  # fmt: skip
        print(name, "site spread done", flush=True)
    return out


def section_records(run: Run) -> dict[str, Any]:  # noqa: C901
    out: dict[str, Any] = {}
    cache, pdf_rows = run.paths["xroad_cache"], run.paths["pdf_rows"]
    deposits = [run.paths[f"registry_{d}"] for d in DEPOSITS]
    if cache.is_dir() and any(p.exists() for p in deposits):
        bridges = sorted({str(r["bridge"]) for p in deposits if p.exists()
                          for r in read_jsonl_gz(p)})  # fmt: skip
        items: dict[str, list[Item]] = {}
        counts: Counter[str] = Counter()
        pdf_dir = pdf_rows if pdf_rows.is_dir() else None
        with ThreadPoolExecutor(max_workers=24) as pool:
            fetched = list(
                pool.map(lambda fid: (fid, registry_key_pairs(cache, fid, pdf_dir)), bridges)
            )
        for fid, got in fetched:
            if got is None:
                counts["bridges_without_later_record"] += 1
            elif got[0] < MIN_COVERAGE:
                counts["bridges_renumbered"] += 1
            elif got[1]:
                items[fid] = got[1]
        counts["bridges_scored"] = len(items)
        out["national_registry"] = {"counts": dict(counts), "cluster": "bridge",
                                    **repeat_stats(items, run.n_boot, run.seed)}  # fmt: skip
    else:
        out["national_registry"] = {"skipped": "no xROAD cache or no registry deposit"}
    panel = run.paths["kanto_panel"]
    kanto_salt = run.cohorts["kanto"].root / "SALT" if "kanto" in run.cohorts else None
    if panel.exists() and kanto_salt is not None and kanto_salt.exists():
        rows, _ = read_panel(panel, [CONFIRM], MIN_COVERAGE)
        salt = kanto_salt.read_text(encoding="utf-8").strip()
        rows = [r for r in rows if half(str(r["unit"]), salt) == "B"]
        out["kanto_half_b"] = {"keys": len(rows), "cluster": "unit",
                               **repeat_stats(panel_items(rows), run.n_boot, run.seed)}  # fmt: skip
    else:
        out["kanto_half_b"] = {"skipped": "no element panel or no Kanto cohort (SALT)"}
    blocks = run.cohort_blocks("national_s1")
    out["printed_prev_grade_vs_form"] = (
        printed_vs_form(blocks, cache, v0.EARLIER, run.seed)
        if blocks is not None and cache.is_dir() else {"skipped": "no FY2024 blocks or cache"}
    )  # fmt: skip
    better: dict[str, Any] = {}
    for name, cohort in run.cohorts.items():
        rows = cohort.cross
        if name in NATIONAL:
            memos = run.cohort_memos(name)
            if memos is None:
                better[name] = {"skipped": "no photograph blocks or no salt"}
                continue
            texts = [RecordText(tuple(memos.get(str(r["damage"]), ())), year=COHORTS[name].year,
                                found=str(r["damage"]) in memos) for r in rows]  # fmt: skip
        else:
            texts = db_texts(cohort, rows)
        better[name] = better_without_repair(rows, texts, run.seed)
    out["better_without_repair"] = better
    return out


SECTION_FUNCTIONS: dict[str, Callable[[Run], dict[str, Any]]] = {
    "reweighted_national": section_reweighted,
    "ipw_selection": section_ipw,
    "transitions_and_clean_unchanged": section_transitions,
    "mundlak_site_spread": section_mundlak,
    "record_consistency": section_records,
}


def resolve_paths(repo: Path, overrides: Sequence[str]) -> dict[str, Path]:
    paths = {k: (repo / v).resolve() for k, v in PATHS.items()}
    for item in overrides:
        name, sep, value = item.partition("=")
        if not sep or name not in PATHS:
            msg = f"--path takes NAME=PATH with NAME one of {sorted(PATHS)}: {item!r}"
            raise SystemExit(msg)
        p = Path(value)
        paths[name] = (p if p.is_absolute() else repo / p).resolve()
    return paths


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo-root", type=Path, default=Path(".."),
                        help="the checkout the data and docs paths sit under")  # fmt: skip
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rater", default="E7")
    parser.add_argument("--sections", nargs="+", choices=SECTIONS, default=list(SECTIONS))
    parser.add_argument("--cohorts", nargs="+", choices=sorted(COHORTS), default=list(COHORTS))
    parser.add_argument("--splits", type=int, default=SPLITS, help="random split halves")
    parser.add_argument("--path", action="append", default=[], metavar="NAME=PATH",
                        help="override one of PATHS (relative to --repo-root)")  # fmt: skip
    parser.add_argument("--allow-unfiltered-chubu", action="store_true",
                        help="let a Chubu path point at chubu_v1/pairs (never for the paper)")  # fmt: skip
    args = parser.parse_args(argv)
    repo = args.repo_root.resolve()
    run = Run(resolve_paths(repo, args.path), args.n_boot, args.seed, args.rater,
              args.allow_unfiltered_chubu, args.splits)  # fmt: skip
    with_rater = any(s != "record_consistency" for s in args.sections)
    run.load(args.cohorts, with_rater)
    report: dict[str, Any] = {
        "module": "cgm_ml.eval.flagship_round2_extras",
        "module_sha256": _sha256(Path(__file__)),
        "n_boot": args.n_boot, "seed": args.seed, "rater": args.rater, "splits": args.splits,
        "cohorts": {n: {"pairs": str(c.pairs.relative_to(repo)) if c.pairs.is_relative_to(repo)
                        else c.pairs.name, "half": c.spec.half, "pairs_in_half": len(c.cross),
                        "cross_sha256": _sha256(c.pairs / "cross.jsonl.gz"),
                        **({"with_visible_change": len(run.damages[n])} if n in run.damages
                           else {})}
                    for n, c in run.cohorts.items()},
        "skipped_cohorts": run.skipped,
    }  # fmt: skip
    if "chubu" in run.cohorts:
        n = len(run.cohorts["chubu"].cross)
        report["cohorts"]["chubu"]["registered_pairs"] = CHUBU_PAIRS
        report["cohorts"]["chubu"]["matches_registered"] = n == CHUBU_PAIRS
        if n != CHUBU_PAIRS:
            print(f"warning: chubu has {n} pairs, not the registered {CHUBU_PAIRS}", flush=True)
    for section in args.sections:
        print("section", section, flush=True)
        report[section] = SECTION_FUNCTIONS[section](run)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(_json(report), ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")  # fmt: skip
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
