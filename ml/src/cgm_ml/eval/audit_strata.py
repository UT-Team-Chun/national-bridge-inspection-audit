r"""Descriptive audit quantities asked for by the simulated reviewers of the flagship (2026-12-07,
``docs/research/2026-12-07_flagship_review_round1.md``: D-M2, R-M2, R-M3, R-m14). Not
pre-registered: run once per cohort, after its registered audit, on the answers that audit read.

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \
        python -m cgm_ml.eval.audit_strata --config configs/audit_confirm.yaml --half all \
        --n-boot 2000 --out ../docs/research/measurements/national_s1_confirm/strata.json

Per rater, for corrosion (腐食) and concrete cracking (ひびわれ), from the audit's visible change
(current minus previous visible severity of the first photographs; damages without a readable
answer are left out):

- ``by_previous_grade``: the AUROC of visible change between damages recorded worse and damages
  recorded unchanged **at the same previous grade in the same region** (strata region x g0,
  combined with van Elteren's weights n_w n_u / (n_w + n_u + 1)). Damages unchanged at the top
  grade drop out, as no damage recorded worse shares their stratum. For corrosion also in
  Hokkaido and Shikoku, in the other regions, and the difference (other minus focus).
- ``classes`` (corrosion only; its grades b-e are depth x extent cells): extent (b->c, d->e),
  depth (b->d, c->e), both (b->e), each against the unchanged damages of its strata.
- ``steps``: one grade step, and two or more, each against the unchanged damages of its strata.
- ``ceiling`` (the expected AUROC of the flagship; the key keeps its first name): the AUROC this
  rater would give if recorded changes agreed with the photographs as well as recorded grades do,
  that is, if photographs of one grade looked alike up to the rater's photograph-to-photograph
  noise. A damage recorded
  g0 -> g1 changes visibly by m(g1) - m(g0) + D, an unchanged one by D', where m(g) is the mean
  visible severity of the cohort's current photographs recorded g (this type) and D, D' are
  independent draws of the same-inspection difference (two photographs of one damage at one
  inspection, this type, both signs). Same strata and weights as above; also per class and step.
  It is not a bound in either direction: it leaves out what changes between inspections (season,
  camera, framing over five years), which would lower it, and differences within a grade that go
  with the recorded change, which would raise it.

Intervals: site units resampled with replacement within regions (B = ``--n-boot``, seed 0); the
ceiling is a point value. Nothing names a site, office or bridge.

Chubu's audit reads ``chubu_v1/pairs_main`` (near copies of Kanto training photographs left out);
``refuse_unfiltered_chubu`` stops a run pointed at ``chubu_v1/pairs`` (``--allow-unfiltered-chubu``
overrides it). ``spread_vs_photos`` and ``visible_shares`` call it too.
"""

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray
from scipy.stats import rankdata

from cgm_ml.datasets.inspection_pairs import CONFIRM, read_jsonl_gz
from cgm_ml.eval.audit import Rater, first_current, first_previous, half, load_rater
from cgm_ml.eval.region_contrast import FOCUS, stratified_bootstrap

CORROSION, CRACKING = "腐食", "ひびわれ"
TYPES = (CORROSION, CRACKING)
GRADES = "abcde"
CLASSES: dict[str, frozenset[tuple[str, str]]] = {
    "extent": frozenset({("b", "c"), ("d", "e")}),
    "depth": frozenset({("b", "d"), ("c", "e")}),
    "both": frozenset({("b", "e")}),
}
CEILING_DRAWS = 400_000
Statistic = Callable[[NDArray[np.int64]], float]
CHUBU_UNFILTERED = (
    "Use chubu_v1/pairs_main (7,692 pairs, near-duplicates excluded), never chubu_v1/pairs"
)


def refuse_unfiltered_chubu(pairs: Path, allow: bool = False) -> None:
    """Raise when ``pairs`` is Chubu's unfiltered ``chubu_v1/pairs`` beside a ``pairs_main``
    (the folder the Chubu audit read), unless ``allow``."""
    folder = Path(pairs).resolve()
    if (
        not allow
        and folder.name == "pairs"
        and folder.parent.name == "chubu_v1"
        and (folder.parent / "pairs_main").exists()
    ):
        raise ValueError(CHUBU_UNFILTERED)


def steps(g0: str, g1: str) -> int:
    """Grade steps from g0 to g1 (negative for an improvement; 0 when either is off a-e)."""
    if g0 not in GRADES or g1 not in GRADES:
        return 0
    return GRADES.index(g1) - GRADES.index(g0)


def auroc(positive: NDArray[np.float64], control: NDArray[np.float64]) -> float:
    """P(positive > control) + P(tie) / 2, by ranks."""
    n_p, n_c = len(positive), len(control)
    if not (n_p and n_c):
        return float("nan")
    ranks = rankdata(np.concatenate([positive, control]))
    return float((ranks[:n_p].sum() - n_p * (n_p + 1) / 2) / (n_p * n_c))


def stratified_auroc(
    delta: NDArray[np.float64],
    positive: NDArray[np.bool_],
    control: NDArray[np.bool_],
    strata: NDArray[np.str_],
) -> Statistic:
    """van Elteren-weighted AUROC of ``delta`` between ``positive`` and ``control`` rows of each
    stratum (NaN without a stratum holding both)."""

    def f(i: NDArray[np.int64]) -> float:
        num = den = 0.0
        s_i, d_i, p_i, c_i = strata[i], delta[i], positive[i], control[i]
        for s in np.unique(s_i[p_i]):
            m = s_i == s
            pos, con = d_i[m & p_i], d_i[m & c_i]
            if len(pos) and len(con):
                w = len(pos) * len(con) / (len(pos) + len(con) + 1)
                num += w * auroc(pos, con)
                den += w
        return num / den if den else float("nan")

    return f


def ceiling_auroc(
    shift: NDArray[np.float64],
    positive: NDArray[np.bool_],
    control: NDArray[np.bool_],
    strata: NDArray[np.str_],
    noise: NDArray[np.float64],
    draws: int = CEILING_DRAWS,
    seed: int = 0,
) -> float:
    """The van Elteren-weighted AUROC when a positive row's visible change is ``shift`` + D and a
    control's is D', D and D' independent draws from ``noise``: per stratum, the mean over its
    positives of P(D' - D < shift) + P(D' - D = shift) / 2, weighted by the stratum's counts."""
    if not len(noise):
        return float("nan")
    rng = np.random.default_rng(seed)
    diff = np.sort(rng.choice(noise, draws) - rng.choice(noise, draws))

    def p_above(x: NDArray[np.float64]) -> NDArray[np.float64]:
        lo = np.searchsorted(diff, x, side="left")
        hi = np.searchsorted(diff, x, side="right")
        return (lo + 0.5 * (hi - lo)) / len(diff)

    num = den = 0.0
    for s in np.unique(strata[positive]):
        m = strata == s
        pos = shift[m & positive]
        pos = pos[np.isfinite(pos)]
        n_c = int((m & control).sum())
        if len(pos) and n_c:
            w = len(pos) * n_c / (len(pos) + n_c + 1)
            num += w * float(np.mean(p_above(pos)))
            den += w
    return num / den if den else float("nan")


def type_quantities(
    delta: NDArray[np.float64],
    change: NDArray[np.str_],
    g0: NDArray[np.str_],
    g1: NDArray[np.str_],
    area: NDArray[np.str_],
    units: Sequence[str],
    current_severity: NDArray[np.float64],
    noise: NDArray[np.float64],
    n_boot: int,
    corrosion: bool,
) -> dict[str, Any]:
    """The quantities for one type's damages (arrays aligned by damage)."""
    worse, same = change == "worse", change == "same"
    strata = np.array([f"{a}|{g}" for a, g in zip(area, g0, strict=True)])
    regions = list(area)
    n_steps = np.array([steps(a, b) for a, b in zip(g0, g1, strict=True)])
    grades = sorted({g for g in g1 if g in GRADES})
    mean_by_grade = {g: float(np.mean(current_severity[(g1 == g) & np.isfinite(current_severity)]))
                     for g in grades if np.isfinite(current_severity[g1 == g]).any()}  # fmt: skip
    shift = np.array([mean_by_grade.get(b, np.nan) - mean_by_grade.get(a, np.nan)
                      for a, b in zip(g0, g1, strict=True)])  # fmt: skip

    def est(positive: NDArray[np.bool_], keep: NDArray[np.bool_] | None = None) -> dict[str, Any]:
        k = np.ones(len(delta), dtype=bool) if keep is None else keep
        f = stratified_auroc(delta, positive & k, same & k, strata)
        out = stratified_bootstrap(units, regions, f, n_boot, null=0.5)
        out["worse"] = int((positive & k).sum())
        out["unchanged_in_strata"] = int(sum(
            (same & k & (strata == s)).sum() for s in np.unique(strata[positive & k])))  # fmt: skip
        out["ceiling"] = ceiling_auroc(shift, positive & k, same & k, strata, noise)
        return out

    result: dict[str, Any] = {
        "damages": len(delta),
        "noise_pairs": int(len(noise) // 2),
        "mean_visible_severity_by_grade": {g: round(v, 4) for g, v in mean_by_grade.items()},
        "by_previous_grade": est(worse),
        "steps": {"one": est(worse & (n_steps == 1)), "two_or_more": est(worse & (n_steps >= 2))},
    }
    if corrosion:
        pairs = list(zip(g0, g1, strict=True))
        result["classes"] = {name: est(worse & np.array([p in members for p in pairs]))
                             for name, members in CLASSES.items()}  # fmt: skip
        focus = np.isin(area, FOCUS)
        if focus.any() and (~focus).any():
            f_focus = stratified_auroc(delta, worse & focus, same & focus, strata)
            f_other = stratified_auroc(delta, worse & ~focus, same & ~focus, strata)

            def difference(i: NDArray[np.int64]) -> float:
                return f_other(i) - f_focus(i)

            result["focus"] = est(worse, focus)
            result["other"] = est(worse, ~focus)
            result["difference"] = stratified_bootstrap(
                units, regions, difference, n_boot, null=0.0
            )
        transitions: dict[str, int] = {}
        for a, b, c in zip(g0, g1, change, strict=True):
            if c in ("worse", "same"):
                transitions[f"{a}>{b}"] = transitions.get(f"{a}>{b}", 0) + 1
        result["transitions"] = dict(sorted(transitions.items()))
    return result


def rater_quantities(
    cross: Sequence[Mapping[str, Any]],
    within: Sequence[Mapping[str, Any]],
    rater: Rater,
    n_boot: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for damage_type in TYPES:
        rows, prev, cur = [], [], []
        for r in cross:
            if r["damage_type"] != damage_type:
                continue
            p = rater.severity(first_previous(r), damage_type)
            c = rater.severity(first_current(r), damage_type)
            if not (np.isnan(p) or np.isnan(c)):
                rows.append(r)
                prev.append(p)
                cur.append(c)
        noise: list[float] = []
        for r in within:
            if r.get("damage_type") != damage_type or len(r["current"]) < 2:
                continue
            a = rater.severity(f"cur:{r['current'][0]['record_id']}", damage_type)
            b = rater.severity(f"cur:{r['current'][1]['record_id']}", damage_type)
            if not (np.isnan(a) or np.isnan(b)):
                noise += [a - b, b - a]
        if not rows:
            continue
        cur_a = np.array(cur)
        out[damage_type] = type_quantities(
            delta=cur_a - np.array(prev),
            change=np.array([r["change"] for r in rows]),
            g0=np.array([str(r["g0"]) for r in rows]),
            g1=np.array([str(r["g1"]) for r in rows]),
            area=np.array([str(r.get("area")) for r in rows]),
            units=[str(r["unit"]) for r in rows],
            current_severity=cur_a,
            noise=np.array(noise, dtype=float),
            n_boot=n_boot,
            corrosion=damage_type == CORROSION,
        )
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, help="a pairs folder other than the config root's")
    parser.add_argument("--half", choices=("A", "B", "all"), required=True,
                        help="the confirm units' half (Kanto's registered audit used B), or all")  # fmt: skip
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-unfiltered-chubu", action="store_true",
                        help="read chubu_v1/pairs although chubu_v1/pairs_main exists")  # fmt: skip
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = (args.config.parent / config["root"]).resolve()
    pairs = args.pairs or root / "pairs"
    refuse_unfiltered_chubu(pairs, args.allow_unfiltered_chubu)
    salt = (root / "SALT").read_text(encoding="utf-8").strip() if args.half != "all" else ""

    def kept(r: Mapping[str, Any]) -> bool:
        return r["role"] == CONFIRM and (args.half == "all" or half(r["unit"], salt) == args.half)

    all_cross = read_jsonl_gz(pairs / "cross.jsonl.gz")
    all_within = read_jsonl_gz(pairs / "within.jsonl.gz")
    if args.half == "all" and any(r["role"] != CONFIRM for r in [*all_cross, *all_within]):
        msg = "--half all, but some pairs are not confirm (fit): refused"
        raise SystemExit(msg)
    cross = [r for r in all_cross if kept(r)]
    within = [r for r in all_within if kept(r)]
    report: dict[str, Any] = {"config": str(args.config), "pairs": str(pairs), "half": args.half,
                              "n_boot": args.n_boot, "raters": {}}  # fmt: skip
    for name, spec in config["raters"].items():
        report["raters"][name] = rater_quantities(
            cross, within, load_rater(spec, root), args.n_boot
        )
        for t, q in report["raters"][name].items():
            b = q["by_previous_grade"]
            print(name, t, round(b["estimate"], 3), "ceiling", round(b["ceiling"], 3))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
