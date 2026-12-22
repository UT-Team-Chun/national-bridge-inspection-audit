r"""The FY2024 forecast registry scored again under other coverage thresholds, and with the keys
left without an outcome given one, as a description (the simulated reviewers of the flagship,
2026-12-07: a quarter of the deposited worsening keys were not scored). The registered score
stands; this changes nothing in ``registry_score`` and calls its functions as they are.

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \
        python -m cgm_ml.eval.registry_coverage \
        --deposit ../docs/research/measurements/national_registry/v0/manifest.json \
                  ../data/derived/inspection_vlm/v1/registry/v0/registry.jsonl.gz \
        (one --deposit per deposit: v0, v0.1, v0.1b) \
        --cache ../data/xroad/cache --later-pdf-rows ../data/xroad/pdf_rows \
        --out ../docs/research/measurements/national_registry/score/coverage.json

1. Thresholds: a bridge's key coverage (worsening) and element coverage (new damage) must reach
   0.5, 0.6, 0.7, 0.8 (the registered value) or 0.9; the metrics of every model on what is
   scored (bridge bootstrap, the registered B and seed).
2. Filled: at the registered threshold, the keys not found in FY2024 (worsening) and the elements
   not listed (new damage) scored as 0, and as 1, with the rest as registered.
3. Left out: per outcome and reason, the number of forecasts and bridges, the mean forecast of the
   model the paper reports (the transition table for worsening, the boosted record model for new
   damage) and the regions' shares, scored or not.
"""

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from cgm_ml.eval import registry as v0
from cgm_ml.eval.registry_score import (
    N_BOOT,
    _metrics,
    later_state,
    load_deposits,
    outcome_of,
    score_rows,
)

THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)
MISSING = {"worse": "not_found", "new_element": "not_listed"}
REPORTED = {"worse": "table", "new_element": "record"}


def filled_rows(forecasts: Sequence[Mapping[str, Any]], states: Mapping[str, dict[str, Any] | None],
                years: tuple[int, int], min_coverage: float, fill: int) -> list[dict[str, Any]]:  # fmt: skip
    """The registered outcomes, with the keys not found and the elements not listed given ``fill``."""
    out: list[dict[str, Any]] = []
    for r in forecasts:
        b = states[r["bridge"]]
        if b is None:
            continue
        y, why = outcome_of(r, b, min_coverage, years)
        if y is None and why == MISSING[r["outcome"]]:
            y = fill
        if y is not None:
            out.append({**r, "y": y})
    return out


def left_out(forecasts: Sequence[Mapping[str, Any]], states: Mapping[str, dict[str, Any] | None],
             years: tuple[int, int], min_coverage: float = v0.MIN_COVERAGE) -> dict[str, Any]:  # fmt: skip
    """Per outcome and reason (``scored`` included): forecasts, bridges, mean reported forecast,
    regions' shares."""
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in forecasts:
        b = states[r["bridge"]]
        why = "bridge_not_fetched" if b is None else outcome_of(r, b, min_coverage, years)[1]
        groups[f"{r['outcome']}_{why}"].append(r)
    out: dict[str, Any] = {}
    for name, rows in sorted(groups.items()):
        model = REPORTED[rows[0]["outcome"]]
        p = [float(r[f"p_{model}"]) for r in rows if f"p_{model}" in r]
        areas = Counter(str(r.get("area")) for r in rows)
        out[name] = {"forecasts": len(rows), "bridges": len({r["bridge"] for r in rows}),
                     "model": model, "mean_forecast": round(float(np.mean(p)), 4) if p else None,
                     "areas": {a: round(n / len(rows), 4) for a, n in sorted(areas.items())}}  # fmt: skip
    return out


def by_outcome(rows: Sequence[Mapping[str, Any]], n_boot: int, seed: int) -> dict[str, Any]:
    return {name: _metrics([r for r in rows if r["outcome"] == name], n_boot, seed)
            for name in ("worse", "new_element")}  # fmt: skip


def _auroc(result: Mapping[str, Any] | None, model: str) -> float | None:
    a = ((result or {}).get("models") or {}).get(model, {}).get("auroc") or {}
    return round(float(a["estimate"]), 3) if "estimate" in a else None


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--deposit", nargs=2, type=Path, action="append", required=True,
                        metavar=("MANIFEST", "REGISTRY"))  # fmt: skip
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--later-pdf-rows", type=Path, default=None)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    forecasts, deposits, years = load_deposits([tuple(d) for d in args.deposit])
    earlier, later = years
    states = {fid: later_state(args.cache, fid, later, pdf_root=args.later_pdf_rows, earlier=earlier)
              for fid in sorted({r["bridge"] for r in forecasts})}  # fmt: skip
    result: dict[str, Any] = {
        "deposits": deposits, "years": {"earlier": earlier, "later": later},
        "registered_threshold": v0.MIN_COVERAGE, "reported_models": REPORTED,
        "left_out": left_out(forecasts, states, years), "thresholds": {}, "filled": {},
    }  # fmt: skip
    for t in THRESHOLDS:
        scored, counts = score_rows(forecasts, states, min_coverage=t, years=years)
        result["thresholds"][f"{t:.1f}"] = {"counts": dict(sorted(counts.items())),
                                            **by_outcome(scored, args.n_boot, args.seed)}  # fmt: skip
        q = result["thresholds"][f"{t:.1f}"]
        print(t, {n: (q[n] or {}).get("n") for n in REPORTED},
              {n: _auroc(q[n], m) for n, m in REPORTED.items()}, flush=True)  # fmt: skip
    for fill in (0, 1):
        rows = filled_rows(forecasts, states, years, v0.MIN_COVERAGE, fill)
        result["filled"][str(fill)] = by_outcome(rows, args.n_boot, args.seed)
        q = result["filled"][str(fill)]
        print("filled", fill, {n: _auroc(q[n], m) for n, m in REPORTED.items()}, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
