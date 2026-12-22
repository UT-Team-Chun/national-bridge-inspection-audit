r"""The FY2024 forecast deposits scored again without one area, as a description (the simulated
reviewers of the flagship, 2026-12-07, R-M6: the Chubu bureau's database, which holds the FY2024
records of the 150 deposited Chubu bridges, was on a laboratory drive before the deposits, found
on 27 November 2026 and not opened before). The registered score stands; this changes nothing in
``registry_score`` and calls its functions as they are, then leaves the area's bridges out before
the metrics (bridge bootstrap, same B and seed).

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \
        python -m cgm_ml.eval.registry_without_area --exclude-area 中部 \
        --deposit ../docs/research/measurements/national_registry/v0/manifest.json \
                  ../data/derived/inspection_vlm/v1/registry/v0/registry.jsonl.gz \
        (one --deposit per deposit: v0, v0.1, v0.1b) \
        --cache ../data/xroad/cache --later-pdf-rows ../data/xroad/pdf_rows \
        --out ../docs/research/measurements/national_registry/score/without_chubu.json
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cgm_ml.eval.registry_score import N_BOOT, _metrics, later_state, load_deposits, score_rows


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--deposit", nargs=2, type=Path, action="append", required=True,
                        metavar=("MANIFEST", "REGISTRY"))  # fmt: skip
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--later-pdf-rows", type=Path, default=None)
    parser.add_argument("--exclude-area", required=True)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    forecasts, deposits, years = load_deposits([tuple(d) for d in args.deposit])
    earlier, later = years
    states = {fid: later_state(args.cache, fid, later, pdf_root=args.later_pdf_rows, earlier=earlier)
              for fid in sorted({r["bridge"] for r in forecasts})}  # fmt: skip
    scored, counts = score_rows(forecasts, states, years=years)
    kept = [r for r in scored if r.get("area") != args.exclude_area]
    result: dict[str, Any] = {
        "excluded_area": args.exclude_area,
        "deposits": deposits,
        "counts": dict(sorted(counts.items())),
        "scored_rows": len(scored),
        "kept_rows": len(kept),
        "bridges_kept": len({r["bridge"] for r in kept}),
        "bridges_left_out": len({r["bridge"] for r in scored}) - len({r["bridge"] for r in kept}),
    }
    for name in ("worse", "new_element"):
        result[name] = _metrics([r for r in kept if r["outcome"] == name], args.n_boot, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for name in ("worse", "new_element"):
        m = (result[name] or {}).get("models", {})
        print(name, {k: round(v["auroc"]["estimate"], 3) for k, v in m.items() if "auroc" in v})
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
