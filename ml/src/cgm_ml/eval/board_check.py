r"""Does the rater read text in the photographs? The audit without the damage pairs whose photographs
show an inspection board, marks written on the member, a crack scale, a legible number, or text
naming a damage type or a grade. Descriptive; asked for by the simulated reviewers of the flagship
(2026-12-07: round 1 E-M3 and R-M1; round 2 editor M3 and domain M4).

    cd ml && PYTHONPATH=src:../alg uv run --group analysis \
        python -m cgm_ml.eval.board_check --config configs/audit_confirm.yaml --kind marks \
        --detections ../data/xroad/photos/confirm2025/eval/marks-current/outputs.jsonl \
        --detections ../data/xroad/photos/confirm2025/eval/marks-previous/outputs.jsonl \
        --n-boot 2000 --out ../docs/research/measurements/national_s1_confirm/marks_check.json

The detections are the base model's zero-shot answers on every photograph of the cohort, to the
board question (``--kind board``: ``cgm_ml.prompt_variants`` BLACKBOARD, read by
``cgm_ml.eval.blackboard.classify``) or to the marks question (``--kind marks``: MARKS, read by
``classify_marks``). A damage pair is flagged when its first previous or first current photograph,
the two the audit reads, is flagged. Flags of ``board``: ``board`` and ``answer`` (the board names a
damage type or writes a grade). Flags of ``marks``: ``any`` (a board, marks on the member or a crack
scale), ``number`` (a digit is legible in them) and ``answer``.

Rows: the cohort's confirmation pairs (``role`` confirm; ``--half`` A or B for Kanto, ``all``
elsewhere), as the cohort's audit reads them. Per rater: within-region AUROCs (van Elteren weights,
site units resampled within regions) for recorded worsening of corrosion and of concrete cracking
against unchanged, and for recorded repair (any type, downward), on all pairs and without each flag;
and the shares of flagged pairs by recorded change and by damage type.
"""

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from cgm_ml.datasets.inspection_pairs import CONFIRM, read_jsonl_gz
from cgm_ml.eval.audit import Rater, first_current, first_previous, half, load_rater
from cgm_ml.eval.blackboard import classify, classify_marks
from cgm_ml.eval.region_contrast import stratified_bootstrap, within_region_auroc

CORROSION, CRACKING = "腐食", "ひびわれ"
FLAGS = {"board": ("board", "answer"), "marks": ("any", "number", "answer")}


def read_detections(paths: Sequence[Path], kind: str = "board") -> dict[str, dict[str, Any]]:
    """Photo id (``cur:`` record ids, ``prev:`` hashes, as the audit keys them) -> its labels."""
    replies: dict[str, str] = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                key = str(record["id"])
                replies[key if ":" in key else f"cur:{key}"] = (record.get("completions") or [""])[
                    0
                ]
    return classify(replies) if kind == "board" else classify_marks(replies)


def pair_flags(
    cross: Sequence[Mapping[str, Any]],
    labels: Mapping[str, Mapping[str, Any]],
    names: Sequence[str],
) -> tuple[dict[str, NDArray[np.bool_]], int]:
    """Per flag, whether either audited photograph of each pair has it; and the pairs without a
    detection on one side."""
    flags: dict[str, list[bool]] = {n: [] for n in names}
    missing = 0
    for r in cross:
        a, b = labels.get(first_previous(r)), labels.get(first_current(r))
        missing += a is None or b is None
        for n in names:
            flags[n].append(bool((a or {}).get(n)) or bool((b or {}).get(n)))
    return {n: np.array(v, dtype=bool) for n, v in flags.items()}, missing


def quantities(
    rows: Sequence[Mapping[str, Any]],
    rater: Rater,
    flags: Mapping[str, NDArray[np.bool_]],
    n_boot: int,
) -> dict[str, Any]:
    kept, delta, keep_idx = [], [], []
    for k, r in enumerate(rows):
        p = rater.severity(first_previous(r), r["damage_type"])
        c = rater.severity(first_current(r), r["damage_type"])
        if not (np.isnan(p) or np.isnan(c)):
            kept.append(r)
            delta.append(c - p)
            keep_idx.append(k)
    idx = np.array(keep_idx, dtype=int)
    d = np.array(delta, dtype=float)
    change = np.array([r["change"] for r in kept])
    area = np.array([str(r.get("area")) for r in kept])
    units = [str(r["unit"]) for r in kept]
    dtype = np.array([str(r["damage_type"]) for r in kept])
    kept_flags = {n: f[idx] for n, f in flags.items()}
    # recorded repair as a within-region AUROC: "better" plays "worse" on the negated change
    repair_change = np.where(
        change == "better", "worse", np.where(change == "same", "same", "other")
    )
    out: dict[str, Any] = {"damages": len(kept)}
    subsets = [("all", np.ones(len(kept), dtype=bool))]
    subsets += [(f"without_{n}", ~f) for n, f in kept_flags.items()]
    for label, keep in subsets:
        q: dict[str, Any] = {"pairs": int(keep.sum())}
        for name, mask, chg, values in (
            ("corrosion", dtype == CORROSION, change, d),
            ("cracking", dtype == CRACKING, change, d),
            ("repair", np.ones(len(kept), dtype=bool), repair_change, -d),
        ):
            f = within_region_auroc(chg, values, mask & keep, area)
            q[name] = stratified_bootstrap(units, list(area), f, n_boot, null=0.5)
        out[label] = q

    def shares(mask: NDArray[np.bool_]) -> dict[str, Any]:
        res: dict[str, Any] = {"pairs": int(mask.sum())}
        for n, f in kept_flags.items():
            res[n] = round(float(f[mask].mean()), 4) if mask.any() else None
        return res

    out["flagged_share"] = {chg: shares(change == chg) for chg in ("worse", "same", "better")}
    out["flagged_share_by_type"] = {
        "corrosion": shares(dtype == CORROSION),
        "cracking": shares(dtype == CRACKING),
        "other": shares((dtype != CORROSION) & (dtype != CRACKING)),
    }
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--kind", choices=tuple(FLAGS), default="board")
    parser.add_argument("--half", choices=("A", "B", "all"), default="all")
    parser.add_argument("--detections", type=Path, action="append", required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = (args.config.parent / config["root"]).resolve()
    salt = (root / "SALT").read_text(encoding="utf-8").strip() if args.half != "all" else ""
    cross = [r for r in read_jsonl_gz((args.pairs or root / "pairs") / "cross.jsonl.gz")
             if r.get("role", CONFIRM) == CONFIRM
             and (args.half == "all" or half(r["unit"], salt) == args.half)]  # fmt: skip
    labels = read_detections(args.detections, args.kind)
    names = FLAGS[args.kind]
    flags, missing = pair_flags(cross, labels, names)
    report: dict[str, Any] = {
        "kind": args.kind, "half": args.half, "pairs": len(cross), "pairs_without_detection": missing,
        "photos": {"detected": len(labels), "unparsed": sum(not v["parsed"] for v in labels.values()),
                   **{n: sum(bool(v.get(n)) for v in labels.values()) for n in names}},
        "pairs_flagged": {n: int(f.sum()) for n, f in flags.items()},
        "raters": {},
    }  # fmt: skip
    for name, spec in config["raters"].items():
        report["raters"][name] = quantities(cross, load_rater(spec, root), flags, args.n_boot)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("pairs", "pairs_without_detection", "photos", "pairs_flagged")
            },
            ensure_ascii=False,
        )
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
