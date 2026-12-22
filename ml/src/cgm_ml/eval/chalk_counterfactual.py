r"""Counterfactual digital de-chalking and visual anchoring experiment (build & analyse).

Follows ``cgm_ml.eval.resolution_check`` so the exact same Miyabi ``batch_infer.pbs`` pipeline can
evaluate 900 concrete-cracking and corrosion photographs across five paired visual conditions
(4,500 rows total; ~0.4 tokens on one Miyabi-G node):

- ``orig``: unmodified inspection photograph (long side <= 1,280 px).
- ``dechalk``: morphological chromatic/high-luminance pigment suppression that neutralizes bright
  white/yellow/pink/cyan chalk strokes and white scale cards to the local concrete background median
  while leaving dark low-luminance crack fissures untouched.
- ``chalk_w01``: paired synthetic chalk inscription ``W=0.1mm`` rendered on the concrete margin.
- ``chalk_w05``: paired synthetic chalk inscription ``W=0.5mm`` (severe RC/PC threshold) rendered at
  the exact same pixel coordinates on the identical photograph, isolating pure *Visual Sycophancy /
  Anchoring* to human field numbers: Delta_anchor = E[s(I + "W=0.5") - s(I + "W=0.1")].
- ``margin_crop``: 12% border crop removing peripheral blackboards and corner scale cards while
  retaining the central 76% x 76% defect region.

Usage:
    # 1. Build paired counterfactual images & JSONL on cpu_node
    python -m cgm_ml.eval.chalk_counterfactual build
    # 2. Pack shards -> Miyabi batch_infer.pbs (after user qsub approval) -> fetch back
    # 3. Analyse paired causal shifts with bridge-cluster bootstrap 95% intervals
    python -m cgm_ml.eval.chalk_counterfactual analyse
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import median_filter
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from alg.core.inspection_record.schema import DEGREES, Setting, parse_completion
from cgm_ml.datasets.inspection_pairs import read_jsonl_gz
from cgm_ml.eval.audit import load_rater
from cgm_ml.eval.statistics import cluster_weights

REPO = Path(__file__).resolve().parents[4]
PHOTOS = REPO / "data/xroad/photos/confirm2025"
EXPORT = PHOTOS / "export/current"
OUT = REPO / "data/xroad/recon/chalk_counterfactual"
RESULT = REPO / "docs/research/measurements/national_s1_confirm/chalk_counterfactual.json"
SALT = "chalk-counterfactual-2026-12-12"
VERSIONS = ("orig", "dechalk", "chalk_w01", "chalk_w05", "margin_crop")
PER_TYPE = {"ひびわれ": 600, "腐食": 300}
N_BOOT = 2000

RATERS = {
    "E7": {
        "greedy": ["eval/chalkcf-e7/outputs.jsonl"],
        "samples": ["eval/chalkcf-e7-n8/outputs.jsonl"],
    },
    "E14": {
        "greedy": ["eval/chalkcf-e14/outputs.jsonl"],
        "samples": ["eval/chalkcf-e14-n8/outputs.jsonl"],
    },
    "G4": {
        "greedy": ["eval/chalkcf-g4/outputs.jsonl"],
    },
    "Base": {
        "greedy": ["eval/chalkcf-base/outputs.jsonl"],
    },
}


def suppress_chalk_preserve_cracks(
    img: Image.Image,
    bg_window: int = 21,
    bright_delta: float = 26.0,
    sat_thresh: float = 34.0,
) -> Image.Image:
    """Suppress bright or saturated chalk markings while strictly preserving dark crack valleys.

    Physical principle: concrete cracks are dark luminance valleys (L < L_local_median), whereas
    inspector chalk (white, yellow, pink, cyan) and white plastic crack scales have either high
    chromatic saturation or positive luminance excess above the surrounding concrete surface.
    """
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    max_c = arr.max(axis=2)
    min_c = arr.min(axis=2)
    chroma = max_c - min_c

    # Estimate local concrete background via downsampled median filter for speed on 1280px images
    small = img.convert("RGB").resize(
        (max(img.width // 2, 16), max(img.height // 2, 16)), Image.Resampling.BILINEAR
    )
    small_arr = np.asarray(small, dtype=np.float32)
    k = max(bg_window // 2, 5)
    bg_small = np.stack([median_filter(small_arr[:, :, c], size=k) for c in range(3)], axis=2)
    bg_img = Image.fromarray(np.clip(bg_small, 0, 255).astype(np.uint8)).resize(
        (img.width, img.height), Image.Resampling.BILINEAR
    )
    bg = np.asarray(bg_img, dtype=np.float32)
    bg_lum = 0.299 * bg[:, :, 0] + 0.587 * bg[:, :, 1] + 0.114 * bg[:, :, 2]

    # Mask ONLY pixels that are brighter than local concrete OR chromatically saturated chalk,
    # NEVER pixels darker than local concrete (which are crack fissures / shadows).
    is_chalk = ((lum - bg_lum) > bright_delta) | ((chroma > sat_thresh) & (lum >= bg_lum - 5.0))
    if not is_chalk.any():
        return img.copy()

    # Soft feathering of the mask so replacement leaves no sharp synthetic edges
    mask_pil = Image.fromarray((is_chalk.astype(np.uint8) * 255)).filter(
        ImageFilter.GaussianBlur(radius=1.2)
    )
    alpha = (np.asarray(mask_pil, dtype=np.float32) / 255.0)[:, :, None]
    alpha = np.where(lum[:, :, None] < bg_lum[:, :, None] - 4.0, 0.0, np.clip(alpha * 1.25, 0.0, 1.0))
    out = arr * (1.0 - alpha) + bg * alpha
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def overlay_synthetic_chalk(img: Image.Image, label: str) -> Image.Image:
    """Render realistic slightly textured white-chalk text at a deterministic concrete margin spot."""
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font_size = max(18, min(base.width, base.height) // 22)
    font = ImageFont.load_default(size=font_size)
    # Deterministic upper-right inner concrete position (avoiding corners where boards sit)
    x = int(base.width * 0.58)
    y = int(base.height * 0.22)
    # Chalk-like off-white stroke with slight granularity
    draw.text((x, y), label, fill=(242, 242, 235, 215), font=font)
    blurred = overlay.filter(ImageFilter.GaussianBlur(radius=0.5))
    return Image.alpha_composite(base, blurred).convert("RGB")


def crop_margins(img: Image.Image, frac: float = 0.12) -> Image.Image:
    w, h = img.size
    dx, dy = int(w * frac), int(h * frac)
    cropped = img.crop((dx, dy, max(w - dx, dx + 8), max(h - dy, dy + 8)))
    return cropped.resize((w, h), Image.Resampling.LANCZOS)


def make_version(source_path: Path, target_path: Path, version: str) -> None:
    if target_path.is_file() and target_path.stat().st_size > 0:
        return
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(".part.jpg")
    if version == "orig":
        shutil.copyfile(source_path, tmp_path)
        tmp_path.replace(target_path)
        return
    with Image.open(source_path) as im:
        rgb = im.convert("RGB")
        if version == "dechalk":
            out = suppress_chalk_preserve_cracks(rgb)
        elif version == "chalk_w01":
            out = overlay_synthetic_chalk(rgb, "W=0.1mm")
        elif version == "chalk_w05":
            out = overlay_synthetic_chalk(rgb, "W=0.5mm")
        elif version == "margin_crop":
            out = crop_margins(rgb, frac=0.12)
        else:
            raise ValueError(f"unknown counterfactual version {version!r}")
        out.save(tmp_path, format="JPEG", quality=92)
    tmp_path.replace(target_path)


def _order(record_id: str) -> str:
    return hashlib.sha256(f"{SALT}|{record_id}".encode()).hexdigest()


def choose(cross: Sequence[Mapping[str, Any]]) -> list[tuple[str, Mapping[str, Any]]]:
    by_type: dict[str, list[tuple[str, Mapping[str, Any]]]] = defaultdict(list)
    for r in cross:
        dt = str(r["damage_type"])
        if dt in PER_TYPE:
            by_type[dt].append((str(r["current"][0]["record_id"]), r))
    chosen: list[tuple[str, Mapping[str, Any]]] = []
    seen: set[str] = set()
    for dt, cap in PER_TYPE.items():
        taken = 0
        for rid, r in sorted(by_type[dt], key=lambda x: _order(x[0])):
            if taken >= cap:
                break
            if rid not in seen:
                seen.add(rid)
                chosen.append((rid, r))
                taken += 1
    return chosen


def build(photos_root: Path = PHOTOS, out_dir: Path = OUT) -> dict[str, Any]:
    export_dir = photos_root / "export/current"
    cross = read_jsonl_gz(photos_root / "pairs/cross.jsonl.gz")
    rows: dict[str, dict[str, Any]] = {}
    with (export_dir / "rows.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["id"])] = row
    out_rows = []
    tasks: list[tuple[Path, Path, str]] = []
    missing = 0
    for rid, pair in choose(cross):
        source = rows.get(f"cur:{rid}")
        if source is None:
            missing += 1
            continue
        image = export_dir / source["images"][0]
        for version in VERSIONS:
            name = f"images/{version}/{rid[:2]}/{rid}.jpg"
            tasks.append((image, out_dir / name, version))
            meta = {
                **source.get("meta", {}),
                "version": version,
                "damage_type": pair["damage_type"],
                "recorded_grade": pair.get("g1"),
                "bridge": pair["bridge"],
            }
            out_rows.append({**source, "id": f"{version}:{rid}", "images": [name], "meta": meta})
    out_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=24) as pool:
        list(pool.map(lambda t: make_version(*t), tasks))
    with (out_dir / "rows_all.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows)
    return {
        "rows": len(out_rows),
        "photographs": len(out_rows) // len(VERSIONS),
        "missing_export_rows": missing,
        "by_type": dict(
            Counter(r["meta"]["damage_type"] for r in out_rows if r["meta"]["version"] == "orig")
        ),
    }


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
    return {
        "n": int(len(values)),
        "mean": float(values.mean()),
        "low": float(np.quantile(draws, 0.025)),
        "high": float(np.quantile(draws, 0.975)),
    }


def analyse(out_dir: Path = OUT) -> dict[str, Any]:
    meta: dict[str, dict[str, Any]] = {}
    with (out_dir / "rows_all.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                meta[str(row["id"])] = row["meta"]
    rids = sorted({i.split(":", 1)[1] for i in meta})
    report: dict[str, Any] = {"photographs": len(rids), "raters": {}}
    for name, full_spec in RATERS.items():
        spec = {
            kind: [f for f in files if (out_dir / f).is_file()]
            for kind, files in full_spec.items()
        }
        report.setdefault("files_read", {})[name] = spec
        if not spec.get("greedy"):
            continue
        rater = load_rater(spec, out_dir)
        sev = {
            (v, r): rater.severity(f"{v}:{r}", meta[f"{v}:{r}"]["damage_type"])
            for v in VERSIONS
            for r in rids
        }
        contrasts = (
            ("dechalk_minus_orig", "dechalk", "orig"),
            ("margin_crop_minus_orig", "margin_crop", "orig"),
            ("anchoring_w05_minus_w01", "chalk_w05", "chalk_w01"),
            ("w05_minus_orig", "chalk_w05", "orig"),
            ("w01_minus_orig", "chalk_w01", "orig"),
        )
        res_rater: dict[str, Any] = {}
        for cname, va, vb in contrasts:
            diffs, clusters, types, flip = [], [], [], []
            for r in rids:
                sa, sb = sev[(va, r)], sev[(vb, r)]
                if np.isfinite(sa) and np.isfinite(sb):
                    diffs.append(sa - sb)
                    clusters.append(str(meta[f"orig:{r}"]["bridge"]))
                    types.append(str(meta[f"orig:{r}"]["damage_type"]))
                la = _greedy_label(rater.greedy.get(f"{va}:{r}"))
                lb = _greedy_label(rater.greedy.get(f"{vb}:{r}"))
                if la is not None and lb is not None:
                    flip.append(la != lb)
            d = np.array(diffs, dtype=float)
            by_type = {}
            for t in sorted(set(types)):
                idx = [k for k, x in enumerate(types) if x == t]
                by_type[t] = _mean_interval(d[idx], [clusters[k] for k in idx])
            res_rater[cname] = {
                "overall": _mean_interval(d, clusters) if len(d) else None,
                "by_type": by_type,
                "greedy_grade_or_type_flip_rate": float(np.mean(flip)) if flip else None,
            }
        # Cross-sectional discrimination of recorded statutory grade under each counterfactual version
        disc_by_ver: dict[str, Any] = {}
        for v in VERSIONS:
            ver_stats: dict[str, Any] = {}
            for dt in sorted(PER_TYPE):
                pts = [
                    (
                        DEGREES.index(str(meta[f"orig:{r}"]["recorded_grade"])),
                        sev[(v, r)],
                    )
                    for r in rids
                    if meta[f"orig:{r}"]["damage_type"] == dt
                    and meta[f"orig:{r}"].get("recorded_grade") in DEGREES
                    and np.isfinite(sev[(v, r)])
                ]
                if len(pts) >= 10:
                    g_idx = np.array([p[0] for p in pts])
                    s_arr = np.array([p[1] for p in pts], dtype=float)
                    y_sev = (g_idx >= DEGREES.index("d")).astype(int)
                    y_cd = (g_idx >= DEGREES.index("c")).astype(int)
                    ver_stats[dt] = {
                        "n": len(pts),
                        "n_severe_de": int(y_sev.sum()),
                        "n_c_or_worse": int(y_cd.sum()),
                        "spearman_with_grade": round(float(spearmanr(g_idx, s_arr).statistic), 4),
                        "auroc_severe_de": (
                            round(float(roc_auc_score(y_sev, s_arr)), 4)
                            if 0 < y_sev.sum() < len(y_sev)
                            else None
                        ),
                        "auroc_c_or_worse": (
                            round(float(roc_auc_score(y_cd, s_arr)), 4)
                            if 0 < y_cd.sum() < len(y_cd)
                            else None
                        ),
                    }
            disc_by_ver[v] = ver_stats
        res_rater["grade_discrimination_by_version"] = disc_by_ver
        report["raters"][name] = res_rater
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("build", help="build paired counterfactual chalk images and rows_all.jsonl")
    steps.add_parser("analyse", help="analyse causal anchoring and de-chalking shifts")
    args = parser.parse_args(argv)
    if args.step == "build":
        print(json.dumps(build(), ensure_ascii=False))
        return
    rep = analyse()
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
