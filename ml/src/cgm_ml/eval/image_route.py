r"""Do the raters read a PDF's copy of a photograph as they read the bureau database's? (national S1, Kanto)

    cd ml && PYTHONPATH=src:../alg uv run --group analysis python -m cgm_ml.eval.image_route \\
        build --pairs ../data/xroad/recon/image_pairs.jsonl --photos ../data/xroad/photos/kanto \\
            --out ../data/xroad/photos/kanto/route
    cd ml && PYTHONPATH=src:../alg uv run --group analysis python -m cgm_ml.eval.image_route \\
        analyse --pairs ../data/xroad/recon/image_pairs.jsonl --route ../data/xroad/photos/kanto/route \\
            --config configs/audit.yaml --out ../docs/research/measurements/national_s1/image_route.json

The national S1 (pre-registration ``docs/research/2026-11-24_national_s1_preregistration.md``) reads
photographs embedded in the FY2024 PDFs; the Kanto S1 read the bureau database's. On the 33 Kanto bridges both
exist for the same damages: ``s_20261125_xroad_pairs_identity`` lists, per damage paired from both
sources, the first current and the first previous photograph with the same number on both sides.
On the damages of confirm units:

- ``build`` writes the rows the raters answer on gpu48_node: each photograph twice, the PDF's copy
  (``pdf|<id>``) and the database's cached copy (``db|<id>``), both with the PDF row's messages (the
  national S1's member line), so only the image differs; and packs them into shards for
  ``render_jobs.py infer --inputs``.
- ``analyse`` reads those answers (``<route>/eval/{e7,e14}`` greedy and ``-n8`` samples) and the
  Miyabi answers the Kanto audit used (``--config``), and reports per rater: the share of
  photographs whose greedy (type, grade) is the same for the two copies; the mean absolute difference
  of their visible severities (the damage's type, as the audit reads it); and the repair and
  worsening AUROCs of the visible change on the same damages three ways: PDF copies on gpu48_node, database
  copies on gpu48_node, database copies on Miyabi (``audit``'s quantities, clustered by unit).

Descriptive: it sizes how much of a difference between the national S1 and the Kanto S1 the image
route (and gpu48_node's FP8 against Miyabi's BF16) can make on its own.
"""

import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from alg.core.inspection_record.schema import Setting, parse_completion
from cgm_ml.datasets.image_cache import write_shards
from cgm_ml.datasets.inspection_pairs import CONFIRM
from cgm_ml.eval.audit import Changes, Rater, _quantities, load_rater
from cgm_ml.eval.sample_select import read_samples
from cgm_ml.eval.score import read_outputs

REPO = Path(__file__).resolve().parents[4]
RATERS = ("E7", "E14")
ROUTES = ("pdf_gpu48", "db_gpu48", "db_miyabi")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build(pairs: Sequence[Mapping[str, Any]], photos: Path, out: Path) -> dict[str, int]:
    """Rows of both copies of every confirm photograph in ``pairs``, and their shards."""
    rows_by_id: dict[str, tuple[dict[str, Any], str]] = {}
    for kind in ("current", "previous"):
        for r in read_jsonl(photos / "export" / kind / "rows.jsonl"):
            rows_by_id[r["id"]] = (r, kind)
    out_rows: dict[str, dict[str, Any]] = {}
    files: list[tuple[Path, str]] = []
    for p in pairs:
        if p["role"] != CONFIRM:
            continue
        row, kind = rows_by_id[p["pdf_id"]]
        sources = {"pdf": photos / "export" / kind / row["images"][0], "db": REPO / p["db"]}
        for route, source in sources.items():
            rid = f"{route}|{p['pdf_id']}"
            if rid in out_rows:
                continue
            name = f"images/{route}/{hashlib.sha256(rid.encode()).hexdigest()[:20]}.jpg"
            target = out / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)  # both copies are cached JPEGs of at most 1,280 px
            out_rows[rid] = {**row, "id": rid, "images": [name]}
            files.append((target, name))
    with (out / "rows.jsonl").open("w", encoding="utf-8") as f:
        for r in out_rows.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    shards = write_shards([*files, (out / "rows.jsonl", "rows.jsonl")], out / "shards")
    return {"rows": len(out_rows), "shards": len(shards)}


def _label(text: str | None) -> tuple[str, str] | None:
    out = parse_completion(text or "", Setting.PM, strict=False).output
    return (out.damage_type, out.degree) if out is not None else None


def _gpu48(route: Path, name: str) -> Rater:
    folder = route / "eval" / name.lower()
    greedy = read_outputs(folder / "outputs.jsonl")
    samples = read_samples(route / "eval" / f"{name.lower()}-n8" / "outputs.jsonl")
    return Rater(greedy, samples)


def compare(
    pairs: Sequence[Mapping[str, Any]], gpu48: Rater, miyabi: Rater, n_boot: int
) -> dict[str, Any]:
    """One rater's agreement between the two copies and the three routes' quantities."""
    confirm = [p for p in pairs if p["role"] == CONFIRM]
    same_label, both, gaps = 0, 0, []
    for p in confirm:
        a, b = (
            _label(gpu48.greedy.get(f"pdf|{p['pdf_id']}")),
            _label(gpu48.greedy.get(f"db|{p['pdf_id']}")),
        )
        if a is not None and b is not None:
            both += 1
            same_label += a == b
        sa = gpu48.severity(f"pdf|{p['pdf_id']}", p["damage_type"])
        sb = gpu48.severity(f"db|{p['pdf_id']}", p["damage_type"])
        if not (np.isnan(sa) or np.isnan(sb)):
            gaps.append(abs(sa - sb))
    by_damage: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for p in confirm:
        by_damage[p["damage"]][p["kind"]] = p
    kept, deltas = [], {r: [] for r in ROUTES}
    for kinds in by_damage.values():
        if set(kinds) != {"current", "previous"}:
            continue
        cur, prev = kinds["current"], kinds["previous"]
        t = cur["damage_type"]
        d = {
            "pdf_gpu48": gpu48.severity(f"pdf|{cur['pdf_id']}", t) - gpu48.severity(f"pdf|{prev['pdf_id']}", t),
            "db_gpu48": gpu48.severity(f"db|{cur['pdf_id']}", t) - gpu48.severity(f"db|{prev['pdf_id']}", t),
            "db_miyabi": miyabi.severity(cur["miyabi_id"], t) - miyabi.severity(prev["miyabi_id"], t),
        }  # fmt: skip
        if any(np.isnan(v) for v in d.values()):
            continue
        kept.append(cur)
        for r in ROUTES:
            deltas[r].append(d[r])
    change = np.array([r["change"] for r in kept])
    units = [r["unit"] for r in kept]
    out: dict[str, Any] = {
        "photographs": len(confirm), "labels_both_parsed": both,
        "same_greedy_label": same_label / both if both else float("nan"),
        "severity_gap_mean": float(np.mean(gaps)) if gaps else float("nan"),
        "damages": len(kept),
    }  # fmt: skip
    for r in ROUTES:
        out[r] = _quantities(Changes(kept, change, np.array(deltas[r]), units), n_boot)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="step", required=True)
    b = sub.add_parser("build")
    b.add_argument("--pairs", type=Path, required=True)
    b.add_argument("--photos", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("analyse")
    a.add_argument("--pairs", type=Path, required=True)
    a.add_argument("--route", type=Path, required=True)
    a.add_argument("--config", type=Path, required=True, help="the Kanto audit's raters (Miyabi)")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args(argv)
    pairs = read_jsonl(args.pairs)
    if args.step == "build":
        print(json.dumps(build(pairs, args.photos, args.out)))
        return
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = (args.config.parent / config["root"]).resolve()
    report = {
        name: compare(
            pairs, _gpu48(args.route, name), load_rater(config["raters"][name], root), args.n_boot
        )
        for name in RATERS
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(
        json.dumps({n: {k: v for k, v in r.items() if k not in ROUTES} for n, r in report.items()})
    )


if __name__ == "__main__":
    main()
