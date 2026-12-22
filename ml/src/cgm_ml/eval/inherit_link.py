r"""S7 x S8: do sites whose records carry measured values over also record less change elsewhere?

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \\
        python -m cgm_ml.eval.inherit_link --predictions ../data/derived/inspection_vlm/v1/s7_predictions \\
        --out ../docs/research/measurements/p1_inherit_link/fit

National plan, 0-3 and 0-4. Keys of ``--role``'s bridges with key coverage of at least
``--min-coverage`` and rows in both cycles (and, with ``--half``, of one half of the audit's salted
split). Keys whose rows were folded (``rows`` > 1 in either cycle: the 2024 manual's position
splits, whose most severe row also supplies the value) and keys stood in by a code-98 row are left
out unless ``--keep-folded``. Per site unit:

- **carry-over** (S8): among keys with a measured value in both cycles (``inherit.measured_value``)
  and the same grade in both, the share whose numbers repeat exactly. Definitions: values of two or
  more numbers in both cycles (``multi_same_grade``, primary; on fit bridges their chance level of
  an exact repeat within bridge, type and unit is 17%, as for all values, though for the
  dimensions of spalling it is 1%), any value (``all_same_grade``), and the same two without the
  grade condition (``multi_number``, ``all_values``);
- **recorded change elsewhere** (S7): observed (O) over expected (E) new damage and worsening on
  keys with no measured value in the earlier cycle (``--outcome-keys earlier``; ``either`` also
  drops keys with a value now, an earlier rule that selects on what the later inspection
  recorded). E is the prediction in ``--predictions`` (``panel_forecast --predictions``: out of
  fold on the fit bridges; trained on fit for the confirm bridges). Outcome keys hold no earlier
  value, carry-over keys hold one, so the two never share a key.

Eligible units are fixed without any outcome or repeat: at least ``MIN_VALUE_KEYS`` keys with a
value of the definition's kind in both cycles (grades not looked at) and ``MIN_EXPECTED`` expected
events under ``--eligibility-expectation`` (default the expectation itself; one unit set across
expectations when it is set to ``table``). A unit's office is the office of most of its keys. Reported per outcome and definition:

- the odds ratio per 0.1 of carry-over in a logistic model of the outcome keys with the
  expectation's logit as offset and office fixed effects (offices with at least
  ``MIN_UNITS_IN_MODEL`` eligible units). **Decision**: a permutation test that shuffles carry-over
  between units within each office (``--n-perm``; one-sided p = (1 + draws at or below the
  observed coefficient, failed fits counted with them) / (1 + draws)); interval: a bootstrap of
  units within offices (``--n-boot-or``; failed fits counted and left out);
- the same coefficient from a unit-level regression of log((O + 0.5) / (E + 0.5)) on carry-over
  and office, weighted by E, with the same permutations;
- sensitivity: the coefficient without each unit in turn (range), without the unit with most
  observed events, and without ``--drop-offices``;
- descriptive: Spearman correlation across units, and within offices (office means removed;
  offices with at least ``MIN_UNITS_PER_OFFICE`` units) with a permutation p-value.

Reading: a negative association means sites that repeat numbers also record less change on other
keys: what a site-level habit of carrying the record forward would produce, and also what sites
that are genuinely stable, or judged so, would produce. Offices are not named; findings describe
records, never inspector error.
"""

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit
from scipy.stats import spearmanr

from alg.core.inspection_record.schema import DEGREES
from cgm_ml.datasets.element_panel import NO_DAMAGE_ROW
from cgm_ml.datasets.inspection_pairs import CONFIRM, FIT, ROOT
from cgm_ml.eval.audit import HALVES, half
from cgm_ml.eval.inherit import MIN_COVERAGE, measured_value
from cgm_ml.eval.panel_forecast import outcome

Array = NDArray[np.float64]
PANEL = ROOT / "panel" / "elements.jsonl.gz"
OUTCOMES = ("new", "worse")
DEFINITIONS = ("multi_same_grade", "all_same_grade", "multi_number", "all_values")
OUTCOME_KEYS = ("earlier", "either")
MIN_VALUE_KEYS = 20
MIN_EXPECTED = 5.0
MIN_UNITS_PER_OFFICE = 3  # within-office Spearman
MIN_UNITS_IN_MODEL = 2  # an office of one unit says nothing within offices
N_BOOT = 2000
N_BOOT_OR = 200
N_PERM = 2000
N_PERM_NEW = 200
PER = 0.1  # coefficients per 0.1 of carry-over


def read_keys(
    path: Path,
    min_coverage: float,
    role: str = FIT,
    keep_unit: Callable[[str], bool] | None = None,
    keep_folded: bool = False,
    blind: bool = False,
) -> dict[str, dict[str, Any]]:
    """damage id -> the fields this module needs, for keys of ``role`` (and of units ``keep_unit``
    accepts) with rows in both cycles. A key folded or stood in by a code-98 row in either cycle
    does not count for carry-over (``carry_ok``); as an outcome key it is dropped only for its
    earlier cycle (``outcome_ok``), since what the later inspection wrote must not choose the
    outcome keys; ``keep_folded`` keeps all. ``y`` holds each outcome (``panel_forecast.outcome``).
    With ``blind`` neither the repeat, the grade change nor any outcome is computed."""
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            cov = row.get("key_coverage")
            if row.get("role") != role or cov is None or cov < min_coverage:
                continue
            if keep_unit is not None and not keep_unit(str(row["unit"])):
                continue
            p, c = row.get("previous") or {}, row.get("current") or {}
            if not p or not c:
                continue
            odd_prev = (p.get("rows") or 1) > 1 or p.get("source") == NO_DAMAGE_ROW
            odd_cur = (c.get("rows") or 1) > 1 or c.get("source") == NO_DAMAGE_ROW
            a = measured_value(p.get("measured"), p.get("unit"))
            b = measured_value(c.get("measured"), c.get("unit"))
            both = a is not None and b is not None
            g0, g1 = p.get("grade"), c.get("grade")
            out[row["damage"]] = {
                "unit": str(row["unit"]), "office": str(row["office"]),
                "earlier_value": a is not None, "any_value": a is not None or b is not None,
                "both": both, "multi": both and len(a[0]) >= 2 and len(b[0]) >= 2,  # noqa: PLR2004
                "repeat": None if blind or not both else a == b,
                "same_grade": None if blind else (g0 in DEGREES and g0 == g1),
                "carry_ok": keep_folded or not (odd_prev or odd_cur),
                "outcome_ok": keep_folded or not odd_prev,
                "y": None if blind else {name: outcome(row, name) for name in OUTCOMES},
            }  # fmt: skip
    return out


def unit_offices(keys: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """unit -> the office of most of its keys (ties: the smallest code)."""
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for k in keys.values():
        counts[k["unit"]][k["office"]] += 1
    return {u: min(c, key=lambda o: (-c[o], o)) for u, c in counts.items()}


def value_keys(keys: Mapping[str, Mapping[str, Any]], definition: str) -> Counter[str]:
    """unit -> keys with a value of the definition's kind in both cycles (no grade, no repeat)."""
    multi = definition.startswith("multi")
    return Counter(k["unit"] for k in keys.values()
                   if k["both"] and k["carry_ok"] and (k["multi"] or not multi))  # fmt: skip


def carry_over(
    keys: Mapping[str, Mapping[str, Any]], definition: str
) -> dict[str, tuple[int, int]]:
    """unit -> (repeated, keys) over the definition's value keys."""
    multi, same = definition.startswith("multi"), definition.endswith("same_grade")
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for k in keys.values():
        if not k["both"] or not k["carry_ok"] or (multi and not k["multi"]):
            continue
        if same and not k["same_grade"]:
            continue
        counts[k["unit"]][0] += bool(k["repeat"])
        counts[k["unit"]][1] += 1
    return {u: (r, n) for u, (r, n) in counts.items()}


def outcome_rows(
    keys: Mapping[str, Mapping[str, Any]], damage: Sequence[str], outcome_keys: str
) -> list[int]:
    """Indices of the predictions whose key is an outcome key."""
    if outcome_keys not in OUTCOME_KEYS:
        raise ValueError(f"outcome keys {outcome_keys!r}: one of {OUTCOME_KEYS}")
    field = "earlier_value" if outcome_keys == "earlier" else "any_value"
    return [i for i, d in enumerate(damage)
            if d in keys and keys[d]["outcome_ok"] and not keys[d][field]]  # fmt: skip


def eligible_units(
    keys: Mapping[str, Mapping[str, Any]],
    damage: Sequence[str],
    p: Array,
    definition: str,
    outcome_keys: str = "earlier",
) -> tuple[list[str], dict[str, float]]:
    """Units with enough value keys and expected events, and E per unit: outcome-blind."""
    counts = value_keys(keys, definition)
    expected: dict[str, float] = defaultdict(float)
    for i in outcome_rows(keys, damage, outcome_keys):
        expected[keys[damage[i]]["unit"]] += float(p[i])
    units = sorted(
        u for u in counts if counts[u] >= MIN_VALUE_KEYS and expected[u] >= MIN_EXPECTED
    )
    return units, dict(expected)


def logistic_offset(
    x: Array, y: NDArray[np.int64], offset: Array, iters: int = 100
) -> tuple[Array, bool]:
    """(coefficients, converged) of a logistic regression with an offset (Newton, halving)."""
    beta = np.zeros(x.shape[1])

    def ll(b: Array) -> float:
        z = offset + x @ b
        return float(np.sum(y * z - np.logaddexp(0.0, z)))

    current = ll(beta)
    for _ in range(iters):
        q = expit(offset + x @ beta)
        grad = x.T @ (y - q)
        hess = (x * (q * (1 - q))[:, None]).T @ x + 1e-9 * np.eye(x.shape[1])
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            return beta, False
        t = 1.0
        while t > 1e-8:  # noqa: PLR2004
            new = ll(beta + t * step)
            if new >= current - 1e-9:  # noqa: PLR2004
                break
            t /= 2
        else:
            return beta, bool(np.abs(grad).max() < 1e-4)  # noqa: PLR2004
        beta, current = beta + t * step, new
        if np.abs(t * step).max() < 1e-10:  # noqa: PLR2004
            return beta, True
    return beta, False


def weighted_ols(x: Array, y: Array, w: Array) -> Array:
    sw = np.sqrt(w)
    return np.linalg.lstsq(x * sw[:, None], y * sw, rcond=None)[0]


class Units:
    """One outcome's eligible units: carry-over, O, E, office, and the outcome keys' rows."""

    def __init__(self, units: Sequence[str], carry: Mapping[str, tuple[int, int]],
                 office: Mapping[str, str], rows: Sequence[int], unit_of_row: Sequence[str],
                 y: NDArray[np.int64], p: Array) -> None:  # fmt: skip
        self.units = [u for u in units if carry.get(u, (0, 0))[1] > 0]
        self.c = np.array([carry[u][0] / carry[u][1] for u in self.units])
        self.office = [office[u] for u in self.units]
        index = {u: j for j, u in enumerate(self.units)}
        sel = [(i, index[u]) for i, u in zip(rows, unit_of_row, strict=True) if u in index]
        self.key_unit = np.array([j for _, j in sel], dtype=np.int64)
        self.y = np.array([y[i] for i, _ in sel], dtype=np.int64)
        pk = np.array([p[i] for i, _ in sel], dtype=float)
        self.offset = np.log(pk / (1 - pk))
        self.o = np.bincount(self.key_unit, weights=self.y, minlength=len(self.units))
        self.e = np.bincount(self.key_unit, weights=pk, minlength=len(self.units))
        names = sorted(set(self.office))
        self.office_code = np.array([names.index(o) for o in self.office], dtype=np.int64)

    def dummies(self, slot_office: NDArray[np.int64]) -> Array:
        """One column per office present in ``slot_office`` (codes), one row per entry."""
        present, codes = np.unique(slot_office, return_inverse=True)
        return np.eye(len(present))[codes]

    @property
    def log_oe(self) -> Array:
        return np.log((self.o + 0.5) / (self.e + 0.5))

    def model_units(self, drop: set[int] | None = None) -> list[int]:
        """Units in the key-level model: offices with enough eligible units, minus ``drop``."""
        drop = drop or set()
        left = [j for j in range(len(self.units)) if j not in drop]
        n = Counter(self.office[j] for j in left)
        return [j for j in left if n[self.office[j]] >= MIN_UNITS_IN_MODEL]

    def key_coef(self, carry: Array, units: Sequence[int]) -> tuple[float, bool]:
        """Coefficient per 0.1 of carry-over (key level, offset, office fixed effects)."""
        keep = np.isin(self.key_unit, units)
        ku = self.key_unit[keep]
        x = np.column_stack([carry[ku] / PER, self.dummies(self.office_code[ku])])
        beta, ok = logistic_offset(x, self.y[keep], self.offset[keep])
        return float(beta[0]), ok

    def unit_coef(self, carry: Array, units: Sequence[int]) -> float:
        """Coefficient per 0.1 of carry-over from log O/E on carry-over and office, weights E."""
        idx = np.array(units)
        x = np.column_stack([carry[idx] / PER, self.dummies(self.office_code[idx])])
        return float(weighted_ols(x, self.log_oe[idx], self.e[idx])[0])


def _permute_within(c: Array, offices: Sequence[str], units: Sequence[int],
                    rng: np.random.Generator) -> Array:  # fmt: skip
    out = c.copy()
    groups: dict[str, list[int]] = defaultdict(list)
    for j in units:
        groups[offices[j]].append(j)
    for members in groups.values():
        out[members] = c[rng.permutation(members)]
    return out


def _one_sided(observed: float, draws: Sequence[float]) -> float:
    """(1 + draws at or below the observed, failed ones counted) / (1 + draws)."""
    at_or_below = sum(1 for d in draws if not math.isfinite(d) or d <= observed)
    return (1 + at_or_below) / (1 + len(draws))


def _rho(a: Array, b: Array) -> float:
    return float(spearmanr(a, b).statistic) if len(a) > 2 else math.nan  # noqa: PLR2004


def _centred(values: Array, offices: Sequence[str]) -> Array:
    out = values.copy()
    for o in set(offices):
        m = np.array([x == o for x in offices])
        out[m] -= values[m].mean()
    return out


def link(
    keys: Mapping[str, Mapping[str, Any]],
    pred: Mapping[str, Any],
    definition: str,
    expectation: str = "table",
    outcome_keys: str = "earlier",
    drop_offices: Sequence[str] = (),
    n_boot: int = N_BOOT,
    n_boot_or: int = N_BOOT_OR,
    n_perm: int = N_PERM,
    seed: int = 0,
    eligibility: str | None = None,
) -> dict[str, Any]:
    """One outcome's predictions (``y``, ``damage``, ``pred_<expectation>``) against one
    carry-over definition; the eligible units come from ``pred_<eligibility>``."""
    damage = pred["damage"].tolist()
    p, y = pred[f"pred_{expectation}"], pred["y"]
    office = unit_offices(keys)
    p_elig = pred[f"pred_{eligibility or expectation}"]
    units, _ = eligible_units(keys, damage, p_elig, definition, outcome_keys)
    rows = outcome_rows(keys, damage, outcome_keys)
    if len(rows) and (np.asarray(y)[rows] < 0).any():
        raise ValueError("an outcome key without an outcome")
    data = Units(units, carry_over(keys, definition), office, rows,
                 [keys[damage[i]]["unit"] for i in rows], y, p)  # fmt: skip
    out: dict[str, Any] = {"definition": definition, "expectation": expectation,
                           "eligibility": eligibility or expectation,
                           "outcome_keys": outcome_keys, "units_eligible": len(units),
                           "units": len(data.units)}  # fmt: skip
    if len(data.units) < 5:  # noqa: PLR2004
        return out
    rng = np.random.default_rng(seed)
    c = data.c
    out["carry_over_quantiles"] = [round(float(q), 3)
                                   for q in np.quantile(c, [0.1, 0.25, 0.5, 0.75, 0.9])]  # fmt: skip
    # key level: decision by permutation within offices, interval by a within-office bootstrap
    model = data.model_units()
    out["units_in_model"], out["offices_in_model"] = (
        len(model),
        len({data.office[j] for j in model}),
    )
    beta, ok = data.key_coef(c, model)
    perms, unit_perms = [], []
    for _ in range(n_perm):
        cp = _permute_within(c, data.office, model, rng)
        b, good = data.key_coef(cp, model)
        perms.append(b if good else math.nan)
        unit_perms.append(data.unit_coef(cp, model))
    by_office: dict[str, list[int]] = defaultdict(list)
    for j in model:
        by_office[data.office[j]].append(j)
    order = np.argsort(data.key_unit, kind="stable")
    bounds = np.searchsorted(data.key_unit[order], np.arange(len(data.units) + 1))
    key_index = [order[bounds[j] : bounds[j + 1]] for j in range(len(data.units))]
    boots, failed = [], 0
    for _ in range(n_boot_or):
        pick = np.concatenate([rng.choice(v, len(v)) for v in by_office.values()])
        # a unit drawn twice enters twice: its keys once per draw
        members = [key_index[j] for j in pick]
        keys_idx = np.concatenate(members)
        slot = np.repeat(np.arange(len(pick)), [len(m) for m in members])
        x = np.column_stack([c[pick][slot] / PER, data.dummies(data.office_code[pick][slot])])
        b, good = logistic_offset(x, data.y[keys_idx], data.offset[keys_idx])
        if good:
            boots.append(float(b[0]))
        else:
            failed += 1
    out["key_level"] = {
        "coef_per_0_1": round(beta, 4), "converged": ok,
        "odds_ratio_per_0_1": round(math.exp(beta), 4),
        "odds_ratio_per_sd": round(math.exp(beta * float(c[model].std()) / PER), 4),
        "low": round(math.exp(float(np.quantile(boots, 0.025))), 4) if boots else None,
        "high": round(math.exp(float(np.quantile(boots, 0.975))), 4) if boots else None,
        "boot_draws": n_boot_or, "boot_failed": failed,
        "p_permutation": round(_one_sided(beta, perms), 5), "perm_draws": n_perm,
        "perm_failed": int(sum(not math.isfinite(b) for b in perms)), "keys": int(np.isin(data.key_unit, model).sum()),
    }  # fmt: skip
    ub = data.unit_coef(c, model)
    out["unit_level"] = {
        "coef_per_0_1": round(ub, 4),
        "p_permutation": round(_one_sided(ub, unit_perms), 5),
    }
    # sensitivity
    loo = [data.key_coef(c, data.model_units({j}))[0] for j in model]
    top = max(model, key=lambda j: data.o[j])  # the busiest unit in the model
    without_top = data.model_units({top})
    out["sensitivity"] = {
        "leave_one_unit_out_odds_ratio": [round(math.exp(min(loo)), 4), round(math.exp(max(loo)), 4)],
        "without_most_events_odds_ratio": round(math.exp(data.key_coef(c, without_top)[0]), 4),
    }  # fmt: skip
    if drop_offices:
        rest = data.model_units(
            {j for j in range(len(data.units)) if data.office[j] in set(drop_offices)}
        )
        if len(rest) >= 5:  # noqa: PLR2004
            out["sensitivity"]["without_offices"] = {
                "offices": sorted(drop_offices), "units": len(rest),
                "odds_ratio_per_0_1": round(math.exp(data.key_coef(c, rest)[0]), 4),
            }  # fmt: skip
    # descriptive
    r = data.log_oe
    boot_rho = [_rho(c[i], r[i]) for i in (rng.integers(0, len(c), len(c)) for _ in range(n_boot))]
    out["spearman"] = {"estimate": round(_rho(c, r), 4),
                       "low": round(float(np.nanquantile(boot_rho, 0.025)), 4),
                       "high": round(float(np.nanquantile(boot_rho, 0.975)), 4)}  # fmt: skip
    n_office = Counter(data.office)
    keep = [j for j in range(len(c)) if n_office[data.office[j]] >= MIN_UNITS_PER_OFFICE]
    if len(keep) > 5:  # noqa: PLR2004
        ko = [data.office[j] for j in keep]
        rho_w = _rho(_centred(c[keep], ko), _centred(r[keep], ko))
        draws = []
        for _ in range(n_perm):
            cp = _permute_within(c, data.office, keep, rng)
            draws.append(_rho(_centred(cp[keep], ko), _centred(r[keep], ko)))
        out["spearman_within_office"] = {"units": len(keep), "offices": len(set(ko)),
                                         "estimate": round(rho_w, 4),
                                         "p_permutation": round(_one_sided(rho_w, draws), 5)}  # fmt: skip
    return out


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv: Sequence[str] | None = None) -> None:  # noqa: PLR0915
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--predictions", type=Path, required=True,
                        help="panel_forecast --predictions output (<outcome>_unit.npz)")  # fmt: skip
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--name", default=None, help="report file (default link_<expectation>.json)"
    )
    parser.add_argument("--min-coverage", type=float, default=MIN_COVERAGE)
    parser.add_argument("--expectation", default="table",
                        help="the saved model whose predictions give E: table or physical_recal")  # fmt: skip
    parser.add_argument("--predictions-sha256", nargs="*", default=[],
                        help="OUTCOME=SHA256: stop unless the predictions file has this hash "
                             "(the registered outcome-free predictions)")  # fmt: skip
    parser.add_argument("--blind-predictions", type=Path,
                        help="the outcome-free predictions the eligible units were counted from: "
                             "the analysis stops unless its predictions equal them")  # fmt: skip
    parser.add_argument("--eligibility-expectation", default=None,
                        help="the saved model whose E decides eligible units (default: --expectation)")  # fmt: skip
    parser.add_argument("--definitions", nargs="+", choices=DEFINITIONS, default=list(DEFINITIONS))
    parser.add_argument("--outcomes", nargs="+", choices=OUTCOMES, default=list(OUTCOMES))
    parser.add_argument("--outcome-keys", choices=OUTCOME_KEYS, default="earlier")
    parser.add_argument("--keep-folded", action="store_true",
                        help="keep folded keys and code-98 stand-ins (left out by default)")  # fmt: skip
    parser.add_argument("--drop-offices", nargs="*", default=[],
                        help="sensitivity: the key-level coefficient without these offices")  # fmt: skip
    parser.add_argument("--count-only", action="store_true",
                        help="only count eligible units (outcome-blind: no outcome or repeat read)")  # fmt: skip
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--n-boot-or", type=int, default=N_BOOT_OR)
    parser.add_argument("--n-perm", type=int, default=N_PERM, help="permutations (worsening)")
    parser.add_argument("--n-perm-new", type=int, default=N_PERM_NEW,
                        help="permutations and bootstrap refits for new damage (descriptive; "
                             "each refit is a Newton fit on ~0.4 M keys)")  # fmt: skip
    parser.add_argument("--confirmatory", action="store_true",
                        help="confirm keys, with predictions for them trained on fit (once)")  # fmt: skip
    parser.add_argument("--half", choices=HALVES,
                        help="with --confirmatory: only this half of the audit's salted split")  # fmt: skip
    parser.add_argument("--salt", type=Path, default=ROOT / "SALT")
    args = parser.parse_args(argv)
    if args.half and not args.confirmatory:
        parser.error("--half applies to the confirm units only (--confirmatory)")
    salt = args.salt.read_text(encoding="utf-8").strip() if args.salt.exists() else ""
    keep = None
    if args.half:

        def keep(unit: str) -> bool:
            return half(unit, salt) == args.half

    role = CONFIRM if args.confirmatory else FIT
    keys = read_keys(args.panel, args.min_coverage, role, keep, args.keep_folded, args.count_only)
    report: dict[str, Any] = {
        "role": role, "half": args.half, "keys": len(keys), "expectation": args.expectation,
        "eligibility_expectation": args.eligibility_expectation or args.expectation,
        "outcome_keys": args.outcome_keys, "keep_folded": args.keep_folded,
        "provenance": {"panel_sha256": file_sha256(args.panel),
                       "salt_sha256": hashlib.sha256(salt.encode()).hexdigest() if salt else None,
                       "module_sha256": file_sha256(Path(__file__))},
        "outcomes": {},
    }  # fmt: skip
    for name in args.outcomes:
        path = args.predictions / f"{name}_unit.npz"
        if not path.exists():
            continue
        npz = np.load(path)
        roles = [str(r) for r in npz["roles"].tolist()] if "roles" in npz.files else []
        if roles and roles != [role]:
            parser.error(f"{path}: predictions for {roles}, keys of {role}")
        report["provenance"][f"{name}_predictions_sha256"] = file_sha256(path)
        expected = dict(x.split("=", 1) for x in args.predictions_sha256)
        if (
            name in expected
            and expected[name] != report["provenance"][f"{name}_predictions_sha256"]
        ):
            parser.error(f"{path}: sha256 differs from the registered {expected[name]}")
        damage = npz["damage"].tolist()
        p = npz[f"pred_{args.expectation}"]
        elig = args.eligibility_expectation or args.expectation
        if args.blind_predictions:
            blind = np.load(args.blind_predictions / f"{name}_unit.npz")
            for field in {"damage", f"pred_{args.expectation}", f"pred_{elig}"}:
                if not np.array_equal(blind[field], npz[field]):
                    parser.error(f"{path}: {field} differs from the blind predictions")
            report["provenance"][f"{name}_blind_predictions_sha256"] = file_sha256(
                args.blind_predictions / f"{name}_unit.npz"
            )
        p_elig = npz[f"pred_{elig}"]
        if args.count_only:  # outcome-blind: neither the outcomes nor any repeat flag is read
            report["outcomes"][name] = {
                d: {"eligible_units": len(eligible_units(keys, damage, p_elig, d,
                                                         args.outcome_keys)[0])}
                for d in args.definitions
            }  # fmt: skip
        else:  # outcomes from the panel; a file's own outcomes must agree
            y = np.array(
                [(keys[d]["y"][name] if d in keys else None) for d in damage], dtype=object
            )
            if "y" in npz.files:
                stored = npz["y"]
                agree = [int(a) == int(b) for a, b in zip(y, stored, strict=True) if a is not None]
                if not all(agree):
                    parser.error(f"{path}: outcomes differ from the panel's")
            y = np.array([-1 if v is None else int(v) for v in y], dtype=np.int64)
            pred = {"y": y, "damage": npz["damage"], f"pred_{args.expectation}": p,
                    f"pred_{elig}": p_elig}  # fmt: skip
            n_perm = args.n_perm if name == "worse" else args.n_perm_new
            n_boot_or = args.n_boot_or if name == "worse" else min(args.n_boot_or, args.n_perm_new)
            report["outcomes"][name] = {
                d: link(keys, pred, d, args.expectation, args.outcome_keys, args.drop_offices,
                        args.n_boot, n_boot_or, n_perm, eligibility=elig)
                for d in args.definitions
            }  # fmt: skip
        print(name, json.dumps(report["outcomes"][name], ensure_ascii=False), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    out_name = args.name or ("count" if args.count_only else f"link_{args.expectation}") + ".json"
    (args.out / out_name).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                     encoding="utf-8")  # fmt: skip


if __name__ == "__main__":
    main()
