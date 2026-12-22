r"""Do the raters answer Kanto's 500 reproduction rows as the original evaluation did?

    cd ml && PYTHONPATH=src:../alg uv run --group analysis python -m cgm_ml.eval.check_rows \
        --config configs/audit.yaml --rows ../data/derived/inspection_vlm/v1/export/pairs_previous/rows_check.jsonl \
        --outputs E7=<a job's greedy outputs.jsonl> --outputs E14=<...> --out <report.json>

Every Chubu inference job also answers Kanto's 500 reproduction rows (``s_20261127_chubu_check_rows``;
pre-registration ``docs/research/2026-11-27_chubu_preregistration.md``, section 3). For each rater,
the share of the rows whose greedy (damage type, degree) in the job equals the original evaluation's
(the greedy outputs ``--config`` names, as the Kanto audit reads them); an answer that is missing or
does not parse counts as different. The check passes when every share is at least ``--min``
(0.97); otherwise the job's answers are not used and the command exits with 1. The rule is for
the greedy jobs. For the 8-sample jobs (``--samples``) the share of rows whose most frequent label
among the samples equals the original samples' most frequent label is reported, without a
threshold (temperature-1 samples are not expected to repeat).
"""

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import yaml

from alg.core.inspection_record.schema import Setting, parse_completion
from cgm_ml.eval.audit import load_rater
from cgm_ml.eval.sample_select import read_samples
from cgm_ml.eval.score import read_outputs

MIN_SAME = 0.97


def label(text: str | None) -> tuple[str, str] | None:
    out = parse_completion(text or "", Setting.PM, strict=False).output
    return (out.damage_type, out.degree) if out is not None else None


def share_same(ids: Sequence[str], original: dict[str, str], new: dict[str, str]) -> float:
    """Share of ``ids`` whose new greedy label parses and equals the original's."""
    same = 0
    for rid in ids:
        a = label(new.get(rid))
        same += a is not None and a == label(original.get(rid))
    return same / len(ids) if ids else float("nan")


def modal(answers: Sequence[str]) -> tuple[str, str] | None:
    """Return the most frequent parsed label (ties: the first in sorted order), or None."""
    counts = Counter(x for x in map(label, answers) if x is not None)
    if not counts:
        return None
    top = max(counts.values())
    return min(k for k, n in counts.items() if n == top)


def share_same_modal(
    ids: Sequence[str], original: dict[str, list[str]], new: dict[str, list[str]]
) -> float:
    """Share of ``ids`` whose new samples' modal label parses and equals the original's."""
    same = 0
    for rid in ids:
        a = modal(new.get(rid, []))
        same += a is not None and a == modal(original.get(rid, []))
    return same / len(ids) if ids else float("nan")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True, help="the Kanto audit config")
    parser.add_argument("--rows", type=Path, required=True, help="Kanto's reproduction rows")
    parser.add_argument("--outputs", action="append", default=[], metavar="RATER=PATH",
                        help="a greedy job's outputs (the 97%% rule)")  # fmt: skip
    parser.add_argument("--samples", action="append", default=[], metavar="RATER=PATH",
                        help="an 8-sample job's outputs (described, no threshold)")  # fmt: skip
    parser.add_argument("--min", type=float, default=MIN_SAME)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = (args.config.parent / config["root"]).resolve()
    ids = [json.loads(x)["id"] for x in args.rows.read_text(encoding="utf-8").splitlines() if x]
    report: dict[str, dict[str, object]] = {}
    for spec in args.outputs:
        name, path = spec.split("=", 1)
        original = load_rater(config["raters"][name], root).greedy
        share = share_same(ids, original, read_outputs(Path(path)))
        report[f"{name} {path}"] = {
            "rows": len(ids),
            "same_label": share,
            "passes": share >= args.min,
        }
    for spec in args.samples:
        name, path = spec.split("=", 1)
        original_samples = load_rater(config["raters"][name], root).samples
        share = share_same_modal(ids, original_samples, read_samples(Path(path)))
        report[f"{name} {path}"] = {"rows": len(ids), "same_modal_label": share, "described": True}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    if not all(r.get("passes", True) for r in report.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
