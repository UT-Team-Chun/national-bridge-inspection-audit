r"""How much of the between-site spread in recorded worsening the photographs explain. Descriptive;
asked for by the simulated reviewers of the flagship (2026-12-07, R-M5: "compare the between-bridge
variance of recorded change with that of the rater's visible change").

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \
        python -m cgm_ml.eval.spread_vs_photos --config configs/audit_confirm.yaml --half all \
        --out ../docs/research/measurements/national_s1_confirm/spread_vs_photos.json

On the audit's damage pairs recorded worse or unchanged (the answers the cohort's audit read), per
damage-type group (corrosion, concrete cracking, all types): the outcome is "recorded worse". The
baseline offset is the cohort's rate of recorded worsening for the damage's type and previous grade
(add-one smoothed). Model 0 is that offset with each office's own intercept; model 1 adds the
damage's visible change with one slope fitted by maximum likelihood. For each, the SD of a random
intercept of site units (``panel_forecast.random_intercept_sd``: maximum likelihood with its
profile-likelihood interval). If sites differed in recorded worsening because their damages looked
worse in the photographs, model 1's SD would be clearly smaller than model 0's.

With ``--bridge-facts`` (Kanto: the pairs carry the bridge's age at the inspection, salt zone, kind
and emergency-route flag; asked for by the editor reviewer, E-M8: bridges may differ because they
deteriorate differently), two more models: the offset with the bridge facts (age per decade,
centred, with a missing flag; the others one-hot against their first level), and with the facts
and the visible change, fitted jointly by maximum likelihood with a ridge of 1 (prior SD 1 on the
log-odds coefficients); then the same office intercepts and random-intercept SD.
"""

import argparse
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

from cgm_ml.datasets.inspection_pairs import CONFIRM, read_jsonl_gz
from cgm_ml.eval.audit import Rater, first_current, first_previous, half, load_rater
from cgm_ml.eval.audit_strata import refuse_unfiltered_chubu
from cgm_ml.eval.panel_forecast import OFFICE_FIXED_SD, oracle_intercepts, random_intercept_sd

GROUPS = {"corrosion": {"腐食"}, "cracking": {"ひびわれ"}, "all": None}
FACTS = ("salt_zone", "bridge_kind", "emergency_route")
RIDGE = 1.0


def bridge_facts(rows: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, list[str]] | None:
    """The bridge facts as columns (age per decade, centred, with a missing flag; the categorical
    facts one-hot against their first level), or None when the rows carry none."""
    cols: list[np.ndarray] = []
    names: list[str] = []
    ages = np.array(
        [np.nan if r.get("bridge_age") is None else float(r["bridge_age"]) for r in rows]
    )
    if np.isfinite(ages).any():
        missing = ~np.isfinite(ages)
        cols.append(np.where(missing, 0.0, (ages - np.nanmean(ages)) / 10.0))
        names.append("age_per_decade")
        if missing.any():
            cols.append(missing.astype(float))
            names.append("age_missing")
    for fact in FACTS:
        values = [str(r.get(fact)) for r in rows]
        if all(v == "None" for v in values):
            continue
        for level in sorted(set(values))[1:]:
            cols.append(np.array([v == level for v in values], dtype=float))
            names.append(f"{fact}={level}")
    return (np.column_stack(cols), names) if cols else None


def fit_offset_logit(
    y: np.ndarray, offset: np.ndarray, x: np.ndarray, ridge: float = RIDGE
) -> np.ndarray:
    """Coefficients of ``x`` on the logit scale over a fixed offset (Newton steps, ridge penalty)."""
    b = np.zeros(x.shape[1])
    for _ in range(100):
        q = expit(offset + x @ b)
        grad = x.T @ (y - q) - ridge * b
        hess = (x * (q * (1 - q))[:, None]).T @ x + ridge * np.eye(x.shape[1])
        step = np.clip(np.linalg.solve(hess, grad), -2.0, 2.0)
        b += step
        if np.max(np.abs(step)) < 1e-8:  # noqa: PLR2004
            break
    return b


def baseline(types: Sequence[str], g0: Sequence[str], y: np.ndarray) -> np.ndarray:
    """The rate of y = 1 per (type, previous grade), add-one smoothed."""
    hits: dict[tuple[str, str], float] = defaultdict(float)
    n: dict[tuple[str, str], float] = defaultdict(float)
    for t, g, v in zip(types, g0, y, strict=True):
        hits[(t, g)] += float(v)
        n[(t, g)] += 1.0
    return np.array(
        [(hits[(t, g)] + 1.0) / (n[(t, g)] + 2.0) for t, g in zip(types, g0, strict=True)]
    )


def fit_slope(y: np.ndarray, offset: np.ndarray, x: np.ndarray) -> float:
    """Maximum-likelihood slope of x on the logit scale, over a fixed offset."""

    def nll(b: float) -> float:
        q = np.clip(expit(offset + b * x), 1e-12, 1 - 1e-12)
        return -float(np.sum(y * np.log(q) + (1 - y) * np.log(1 - q)))

    return float(minimize_scalar(nll, bounds=(-20.0, 20.0), method="bounded").x)


def spread(
    rows: Sequence[Mapping[str, Any]], delta: np.ndarray, facts: bool = False
) -> dict[str, Any]:
    y = np.array([1 if r["change"] == "worse" else 0 for r in rows], dtype=np.int64)
    units = [str(r["unit"]) for r in rows]
    offices = [str(r.get("office") or r["unit"]) for r in rows]
    p0 = baseline([str(r["damage_type"]) for r in rows], [str(r["g0"]) for r in rows], y)
    off0 = logit(p0)
    slope = fit_slope(y, off0, delta)
    p1 = expit(off0 + slope * delta)
    out: dict[str, Any] = {"damages": len(rows), "worse": int(y.sum()), "units": len(set(units)),
                           "offices": len(set(offices)), "visible_change_slope": round(slope, 4)}  # fmt: skip
    models = [("records_only", p0), ("with_visible_change", p1)]
    known = bridge_facts(rows) if facts else None
    if known is not None:
        x, names = known
        b2 = fit_offset_logit(y, off0, x)
        both = np.column_stack([delta, x])
        b3 = fit_offset_logit(y, off0, both)
        out["bridge_facts"] = {"columns": names, "coefficients": [round(float(v), 4) for v in b2],
                               "with_visible_change": [round(float(v), 4) for v in b3]}  # fmt: skip
        models += [
            ("with_bridge_facts", expit(off0 + x @ b2)),
            ("with_both", expit(off0 + both @ b3)),
        ]
    for name, p in models:
        shifted = oracle_intercepts(y, p, offices, prior_sd=OFFICE_FIXED_SD)
        out[name] = random_intercept_sd(y, shifted, units)
    return out


def rater_spread(
    cross: Sequence[Mapping[str, Any]], rater: Rater, facts: bool = False
) -> dict[str, Any]:
    kept, delta = [], []
    for r in cross:
        if r["change"] not in ("worse", "same"):
            continue
        p = rater.severity(first_previous(r), r["damage_type"])
        c = rater.severity(first_current(r), r["damage_type"])
        if not (np.isnan(p) or np.isnan(c)):
            kept.append(r)
            delta.append(c - p)
    d = np.array(delta, dtype=float)
    out = {}
    for name, types in GROUPS.items():
        m = np.array([types is None or r["damage_type"] in types for r in kept])
        if m.sum():
            out[name] = spread([r for r, k in zip(kept, m, strict=True) if k], d[m], facts)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--half", choices=("A", "B", "all"), required=True)
    parser.add_argument(
        "--bridge-facts",
        action="store_true",
        help="also fit the bridge facts the pairs carry (Kanto)",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-unfiltered-chubu", action="store_true",
                        help="read chubu_v1/pairs although chubu_v1/pairs_main exists")  # fmt: skip
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = (args.config.parent / config["root"]).resolve()
    pairs = args.pairs or root / "pairs"
    refuse_unfiltered_chubu(pairs, args.allow_unfiltered_chubu)
    salt = (root / "SALT").read_text(encoding="utf-8").strip() if args.half != "all" else ""
    cross = [r for r in read_jsonl_gz(pairs / "cross.jsonl.gz")
             if r["role"] == CONFIRM and (args.half == "all" or half(r["unit"], salt) == args.half)]  # fmt: skip
    report: dict[str, Any] = {"config": str(args.config), "half": args.half, "raters": {}}
    for name, spec in config["raters"].items():
        report["raters"][name] = rater_spread(cross, load_rater(spec, root), args.bridge_facts)
        for g, q in report["raters"][name].items():
            a, b = q["records_only"], q["with_visible_change"]
            print(
                name,
                g,
                q["damages"],
                "slope",
                q["visible_change_slope"],
                "tau",
                a.get("tau"),
                "->",
                b.get("tau"),
                *(
                    ("facts", q["with_bridge_facts"].get("tau"), "both", q["with_both"].get("tau"))
                    if "with_both" in q
                    else ()
                ),
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
