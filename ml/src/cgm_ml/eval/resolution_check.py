r"""Does the AI rater read a smaller copy of the same photograph differently? (exploration)

    render_jobs.py script --project ml --node cpu_node --root national/repo --no-secret \
        -- -m cgm_ml.eval.resolution_check build
    render_jobs.py script --project ml --node cpu_node --root national/repo --no-secret \
        -- -m cgm_ml.datasets.pack_rows --rows ../data/xroad/recon/resolution_check/rows_all.jsonl \
           --out ../data/xroad/recon/resolution_check/shards_all
    (Miyabi: infra/miyabi/submit_resolution.sh; answers back under OUT/eval/rescheck-*/)
    render_jobs.py script --project ml --node cpu_node --root national/repo --no-secret \
        -- -m cgm_ml.eval.resolution_check analyse

The exploration of 12/01 (``docs/research/2026-11-30_national_s1_regions_exploration.md``, second
addendum) compared pairs whose previous photograph is small (under 800 px) with pairs whose
previous photograph is large, and found the same audit in both. Those groups differ in more than
the photographs' size. This asks the question of the same photographs:

- ``build``: the national S1's damages (``data/xroad/photos/registry/pairs/cross.jsonl.gz``) and
  their first current photograph's row as the audit's rater read it
  (``export/current/rows.jsonl``: long side at most 1,280 px), up to ``PER_TYPE`` damages for each
  of the ``N_TYPES`` most common damage types, in salted order (``SALT``). Each photograph in four
  versions with the same messages: ``orig`` (the export's file as it is), ``r1280`` (decoded and
  re-encoded as the image cache does, JPEG quality 92, no resizing), ``r960`` and ``r640`` (shrunk
  to that long side with Lanczos and re-encoded the same way). Writes ``OUT/rows_all.jsonl``
  (ids ``<version>:<record id>``) and ``OUT/images/<version>/``.
- ``analyse``: per rater and version, each photograph's visible severity
  (``audit.Rater.severity``, the damage's recorded type, greedy and samples as the audit reads
  them; the files that have arrived, listed in the report) minus that of its ``orig``: the mean with a 95% interval from a bootstrap over bridges
  (B = ``N_BOOT``, seed 0), overall and per type, and the share of photographs whose greedy answer
  (type and grade) is the same as for ``orig``. Writes ``RESULT``. Counts and statistics only.
"""

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from alg.core.inspection_record.schema import Setting, parse_completion
from cgm_ml.datasets.image_cache import cache_image
from cgm_ml.datasets.inspection_pairs import read_jsonl_gz
from cgm_ml.eval.audit import load_rater
from cgm_ml.eval.statistics import cluster_weights

REPO = Path(__file__).resolve().parents[4]
PHOTOS = REPO / "data/xroad/photos/registry"
EXPORT = PHOTOS / "export/current"
OUT = REPO / "data/xroad/recon/resolution_check"
RESULT = REPO / "docs/research/measurements/national_s1/explore_resolution/same_photo.json"
SALT = "resolution-check-2026-12-01"
N_TYPES = 8
PER_TYPE = 150
VERSIONS: tuple[tuple[str, int | None], ...] = (
    ("orig", None),
    ("r1280", 1280),
    ("r960", 960),
    ("r640", 640),
)
RATERS = {  # infra/miyabi/fetch_runs.sh names each folder after the experiment (runs/rescheck-*)
    "E7": {"greedy": ["eval/rescheck-e7/outputs.jsonl"],
           "samples": ["eval/rescheck-e7-n8/outputs.jsonl"]},
    "E14": {"greedy": ["eval/rescheck-e14/outputs.jsonl"]},
}  # fmt: skip
N_BOOT = 2000


def _order(record_id: str) -> str:
    return hashlib.sha256(f"{SALT}|{record_id}".encode()).hexdigest()


def choose(cross: Sequence[Mapping[str, Any]]) -> list[tuple[str, Mapping[str, Any]]]:
    """(record id of the first current photograph, its pair) for up to ``PER_TYPE`` damages of
    each of the ``N_TYPES`` most common types, in salted order; each photograph once."""
    by_type: dict[str, list[tuple[str, Mapping[str, Any]]]] = defaultdict(list)
    for r in cross:
        by_type[str(r["damage_type"])].append((str(r["current"][0]["record_id"]), r))
    common = [t for t, _ in Counter({t: len(v) for t, v in by_type.items()}).most_common(N_TYPES)]
    chosen: list[tuple[str, Mapping[str, Any]]] = []
    seen: set[str] = set()
    for t in common:
        taken = 0
        for rid, r in sorted(by_type[t], key=lambda x: _order(x[0])):
            if taken >= PER_TYPE:
                break
            if rid not in seen:
                seen.add(rid)
                chosen.append((rid, r))
                taken += 1
    return chosen


def build() -> dict[str, Any]:
    cross = read_jsonl_gz(PHOTOS / "pairs/cross.jsonl.gz")
    rows: dict[str, dict[str, Any]] = {}
    with (EXPORT / "rows.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["id"])] = row
    out_rows = []
    missing = 0
    for rid, pair in choose(cross):
        source = rows.get(f"cur:{rid}")
        if source is None:
            missing += 1
            continue
        image = EXPORT / source["images"][0]
        for version, side in VERSIONS:
            name = f"images/{version}/{rid[:2]}/{rid}.jpg"
            target = OUT / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if side is None:
                shutil.copyfile(image, target)
            else:
                cache_image(image, target, long_side=side)
            meta = {**source.get("meta", {}), "version": version,
                    "damage_type": pair["damage_type"], "bridge": pair["bridge"]}  # fmt: skip
            out_rows.append({**source, "id": f"{version}:{rid}", "images": [name], "meta": meta})
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "rows_all.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows)
    return {"rows": len(out_rows), "photographs": len(out_rows) // len(VERSIONS),
            "missing_export_rows": missing,
            "by_type": dict(Counter(r["meta"]["damage_type"] for r in out_rows
                                    if r["meta"]["version"] == "orig"))}  # fmt: skip


def _greedy_label(text: str | None) -> tuple[str, str] | None:
    if text is None:
        return None
    out = parse_completion(text, Setting.PM, strict=False).output
    return None if out is None else (str(out.damage_type), str(out.degree))


def _mean_interval(values: np.ndarray, clusters: Sequence[str]) -> dict[str, float]:
    names = sorted(set(clusters))
    pos = {c: i for i, c in enumerate(names)}
    index = np.array([pos[c] for c in clusters])
    weights = cluster_weights(len(names), N_BOOT, 0)[:, index]
    draws = (weights * values).sum(axis=1) / weights.sum(axis=1)
    return {"n": len(values), "mean": float(values.mean()),
            "low": float(np.quantile(draws, 0.025)), "high": float(np.quantile(draws, 0.975))}  # fmt: skip


def analyse() -> dict[str, Any]:
    meta: dict[str, dict[str, Any]] = {}
    with (OUT / "rows_all.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                meta[str(row["id"])] = row["meta"]
    rids = sorted({i.split(":", 1)[1] for i in meta})
    report: dict[str, Any] = {"photographs": len(rids), "raters": {}}
    for name, full_spec in RATERS.items():
        # the 8-sample run may come later than the greedy ones: read what has arrived, and say so
        spec = {
            kind: [f for f in files if (OUT / f).is_file()] for kind, files in full_spec.items()
        }
        report.setdefault("files_read", {})[name] = spec
        if not spec.get("greedy"):
            continue
        rater = load_rater(spec, OUT)
        base = {r: rater.severity(f"orig:{r}", meta[f"orig:{r}"]["damage_type"]) for r in rids}
        versions: dict[str, Any] = {}
        for version, _ in VERSIONS[1:]:
            diffs, clusters, types, same = [], [], [], []
            for r in rids:
                m = meta[f"{version}:{r}"]
                s = rater.severity(f"{version}:{r}", m["damage_type"])
                if np.isfinite(s) and np.isfinite(base[r]):
                    diffs.append(s - base[r])
                    clusters.append(str(m["bridge"]))
                    types.append(str(m["damage_type"]))
                a = _greedy_label(rater.greedy.get(f"{version}:{r}"))
                b = _greedy_label(rater.greedy.get(f"orig:{r}"))
                if a is not None and b is not None:
                    same.append(a == b)
            d = np.array(diffs, dtype=float)
            by_type = {}
            for t in sorted(set(types)):
                idx = [k for k, x in enumerate(types) if x == t]
                by_type[t] = _mean_interval(d[idx], [clusters[k] for k in idx])
            versions[version] = {
                "minus_orig": _mean_interval(d, clusters) if len(d) else None,
                "by_type": by_type,
                "same_greedy_answer": float(np.mean(same)) if same else None,
                "answered_both": len(same),
            }
        report["raters"][name] = versions
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("build", help="write the four versions of each chosen photograph")
    steps.add_parser("analyse", help="compare the raters' readings of the versions")
    args = parser.parse_args(argv)
    if args.step == "build":
        print(json.dumps(build(), ensure_ascii=False))
        return
    report = analyse()
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
