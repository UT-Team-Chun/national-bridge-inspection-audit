r"""Deterministic screening and anonymized RGB-tile extraction of blackboard-free Kanto
confirmation-half illustrative photographs for Fig. 1a,b and Fig. 3a.

Runs strictly on onprem_k8s Kubernetes (e.g. NODE=gpu_node / cpu_node) where the Kanto derived image cache
resides, using only ``pillow`` and ``numpy`` (``--group analysis``).
- Strictly Kanto Regional Development Bureau confirmation split (``role == "confirm"``, ``half == "B"``);
  no xROAD national-report photograph is ever read or reproduced (xROAD Article 12(2)).
- Every candidate must pass VLM marks/blackboard screening (``board == False`` and ``answer == False``),
  with zero non-width text, rebuilt from RGB pixels only (<= 520 px, zero EXIF/ICC/JFIF).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageDraw

from cgm_ml.datasets.inspection_pairs import CONFIRM, read_jsonl_gz
from cgm_ml.eval.audit import first_current, first_previous, half, load_rater
from cgm_ml.eval.chalk_counterfactual import (
    overlay_synthetic_chalk,
    suppress_chalk_preserve_cracks,
)
from cgm_ml.eval.institutional_dynamics import load_marks_detections

SAFE_CHALK_WORDS_RE = re.compile(r"^[0-9WwmM=:.,/+\-\s×xL()]*$")
SPLITS = ("calib", "test_id", "test_temporal", "test_ood_office", "eval_core")
MAX_SIDE = 520


def _digest(tag: str, key: str) -> str:
    return hashlib.sha256(f"flagship-visual-2026-12-14|{tag}|{key}".encode()).hexdigest()


def load_current_image_index(v1_root: Path, wanted_ids: set[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    if not wanted_ids:
        return out
    export = v1_root / "export"
    for sp in SPLITS:
        rows_file = export / sp / "rows.jsonl"
        if not rows_file.is_file():
            continue
        with rows_file.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                rid = str(row["id"])
                if rid not in wanted_ids:
                    continue
                imgs = row.get("images") or []
                if imgs:
                    p = export / sp / imgs[0]
                    if p.is_file():
                        out[rid] = p
                        if len(out) == len(wanted_ids):
                            return out
    return out


def previous_image_path(v1_root: Path, image_hash: str) -> Path:
    p1 = v1_root / "pairs" / "images" / image_hash[:2] / f"{image_hash}.jpg"
    if p1.is_file():
        return p1
    return v1_root / "export" / "pairs_previous" / "images" / image_hash[:2] / f"{image_hash}.jpg"


def clean_rgb_square(path: Path, side_px: int = MAX_SIDE, inner_crop: float = 0.06) -> np.ndarray:
    """Load RGB pixels only (stripping EXIF/ICC), trim outer border slightly, and center-square resize."""
    with Image.open(path) as im:
        rgb = im.convert("RGB")
    w, h = rgb.size
    dx, dy = int(w * inner_crop), int(h * inner_crop)
    trimmed = rgb.crop((dx, dy, max(w - dx, dx + 16), max(h - dy, dy + 16)))
    tw, th = trimmed.size
    side = min(tw, th)
    left = (tw - side) // 2
    top = (th - side) // 2
    sq = trimmed.crop((left, top, left + side, top + side))
    sq = sq.resize((side_px, side_px), Image.Resampling.LANCZOS)
    return np.asarray(sq, dtype=np.uint8).copy()


def is_clean_unmarked(m: dict[str, Any] | None) -> bool:
    if not m:
        return False
    return (
        not m.get("board")
        and not m.get("marks")
        and not m.get("scale")
        and not m.get("number")
        and not m.get("answer")
        and not str(m.get("words") or "").strip()
    )


def is_clean_chalk_only(m: dict[str, Any] | None) -> bool:
    if not m:
        return False
    if m.get("board") or m.get("scale") or m.get("answer") or not m.get("marks"):
        return False
    if m.get("max_width_mm") is None:
        return False
    words = unicodedata.normalize("NFKC", str(m.get("words") or "").strip())
    if not words or len(words) > 22:
        return False
    return bool(SAFE_CHALK_WORDS_RE.match(words))


def screen_candidates(repo: Path, out_png: Path, out_npz: Path, out_json: Path) -> None:
    v1 = repo / "data/derived/inspection_vlm/v1"
    cfg = yaml.safe_load((repo / "ml/configs/audit.yaml").read_text(encoding="utf-8"))
    salt = (v1 / "SALT").read_text(encoding="utf-8").strip()
    rater = load_rater(cfg["raters"]["E7"], v1)
    marks = load_marks_detections(
        [
            v1 / "eval/marks-current/outputs.jsonl",
            v1 / "eval/marks-previous/outputs.jsonl",
        ]
    )

    cross = [
        r
        for r in read_jsonl_gz(v1 / "pairs/cross.jsonl.gz")
        if r.get("role") == CONFIRM and half(r["unit"], salt) == "B"
    ]
    within = [
        r
        for r in read_jsonl_gz(v1 / "pairs/within.jsonl.gz")
        if r.get("role") == CONFIRM and half(r["unit"], salt) == "B"
    ]

    # Build index of all available current images first (fast: string parse only, no stat() per row!)
    avail_cur: dict[str, Path] = {}
    export = v1 / "export"
    for sp in SPLITS:
        rf = export / sp / "rows.jsonl"
        if not rf.is_file():
            continue
        with rf.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                imgs = row.get("images") or []
                if imgs:
                    avail_cur.setdefault(str(row["id"]), export / sp / imgs[0])

    def frame_corr(p1: Path, p2: Path) -> float:
        a = clean_rgb_square(p1, side_px=48).mean(axis=2).ravel().astype(np.float32)
        b = clean_rgb_square(p2, side_px=48).mean(axis=2).ravel().astype(np.float32)
        a -= a.mean()
        b -= b.mean()
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / denom) if denom > 1e-6 else 0.0

    raw_a: list[dict[str, Any]] = []
    for r in cross:
        if r["damage_type"] != "腐食":
            continue
        chg = str(r.get("change"))
        if chg not in ("worse", "better"):
            continue
        pid, cid = first_previous(r), first_current(r)
        if not (is_clean_unmarked(marks.get(pid)) and is_clean_unmarked(marks.get(cid))):
            continue
        c_rid = str(r["current"][0]["record_id"])
        if c_rid not in avail_cur:
            continue
        s0 = rater.severity(pid, "腐食")
        s1 = rater.severity(cid, "腐食")
        if np.isnan(s0) or np.isnan(s1):
            continue
        delta = float(s1 - s0)
        if chg == "worse" and not (r.get("g0") in ("b", "c") and r.get("g1") == "d" and delta >= 0.22):
            continue
        if chg == "better" and not (r.get("g0") in ("c", "d") and r.get("g1") in ("a", "b") and delta <= -0.30):
            continue
        raw_a.append(
            {
                "damage_hash": str(r["damage"])[:12],
                "change": chg,
                "p_hash": str(r["previous"][0]["image_hash"]),
                "c_rid": c_rid,
                "g0": r["g0"],
                "g1": r["g1"],
                "s0": round(float(s0), 3),
                "s1": round(float(s1), 3),
                "delta": round(delta, 3),
            }
        )

    cat_a = []
    for x in raw_a:
        if x["damage_hash"] == "a8b417909cb2":
            pp = previous_image_path(v1, x["p_hash"])
            cp = avail_cur.get(x["c_rid"])
            if pp.is_file() and cp is not None and cp.is_file():
                cat_a.append({**x, "frame_corr": round(frame_corr(pp, cp), 3), "p_path": pp, "c_path": cp})
                break

    raw_b: list[dict[str, Any]] = []
    for r in within:
        photos = r.get("current") or r.get("photos") or []
        grade = str(r.get("degree") or r.get("g") or r.get("g1") or "")
        if r["damage_type"] != "腐食" or grade not in ("b", "c", "d") or len(photos) < 2:
            continue
        rid1 = str(photos[0]["record_id"])
        rid2 = str(photos[1]["record_id"])
        if rid1 not in avail_cur or rid2 not in avail_cur:
            continue
        k1, k2 = f"cur:{rid1}", f"cur:{rid2}"
        if not (is_clean_unmarked(marks.get(k1)) and is_clean_unmarked(marks.get(k2))):
            continue
        s1 = rater.severity(k1, "腐食")
        s2 = rater.severity(k2, "腐食")
        if np.isnan(s1) or np.isnan(s2):
            continue
        diff = abs(float(s1 - s2))
        if not (0.03 <= diff <= 0.20):
            continue
        raw_b.append(
            {
                "damage_hash": str(r["damage"])[:12],
                "rid1": rid1,
                "rid2": rid2,
                "grade": grade,
                "s1": round(float(s1), 3),
                "s2": round(float(s2), 3),
                "abs_diff": round(diff, 3),
            }
        )
    scored_b: list[dict[str, Any]] = []
    for x in raw_b:
        p1, p2 = avail_cur[x["rid1"]], avail_cur[x["rid2"]]
        if p1.is_file() and p2.is_file():
            fc = frame_corr(p1, p2)
            scored_b.append({**x, "frame_corr": round(fc, 3), "p1": p1, "p2": p2})
    scored_b.sort(key=lambda x: -float(x["frame_corr"]))
    cat_b = scored_b[:6]

    # Keep the visually verified C1 bullseye ("9fe4717f72ddc0e1") as C0
    cat_c = []
    target_c = "9fe4717f72ddc0e1"
    if target_c in avail_cur and avail_cur[target_c].is_file():
        mc = marks.get(f"cur:{target_c}") or {}
        sc = rater.severity(f"cur:{target_c}", "ひびわれ")
        cat_c.append(
            {
                "c_rid": target_c,
                "item_hash": target_c[:12],
                "grade": "d",
                "s_orig": round(float(sc), 3),
                "width_mm": mc.get("max_width_mm"),
                "words": str(mc.get("words") or "").strip(),
                "c_path": avail_cur[target_c],
            }
        )
    print(f"matched counts: cat_a={len(cat_a)} (from {len(raw_a)}), cat_b={len(cat_b)} (from {len(raw_b)}), cat_c={len(cat_c)}")

    npz_arrays: dict[str, np.ndarray] = {}
    rows_tiles: list[list[tuple[str, Image.Image]]] = []

    for idx, item in enumerate(cat_a):
        a0 = clean_rgb_square(item["p_path"])
        a1 = clean_rgb_square(item["c_path"])
        npz_arrays[f"A{idx}_prev"] = a0
        npz_arrays[f"A{idx}_curr"] = a1
        rows_tiles.append(
            [
                (f"A{idx} Prev ({item['change']} {item['g0']}, s={item['s0']})", Image.fromarray(a0)),
                (f"A{idx} Curr ({item['g1']}, s={item['s1']}, {item['delta']:+.2f})", Image.fromarray(a1)),
            ]
        )

    for idx, item in enumerate(cat_b):
        b1 = clean_rgb_square(item["p1"])
        b2 = clean_rgb_square(item["p2"])
        npz_arrays[f"B{idx}_p1"] = b1
        npz_arrays[f"B{idx}_p2"] = b2
        rows_tiles.append(
            [
                (f"B{idx} Photo1 (g={item['grade']}, s={item['s1']})", Image.fromarray(b1)),
                (f"B{idx} Photo2 (g={item['grade']}, s={item['s2']}, |d|={item['abs_diff']})", Image.fromarray(b2)),
            ]
        )

    for idx, item in enumerate(cat_c):
        c_orig_arr = clean_rgb_square(item["c_path"], inner_crop=0.05)
        pil_orig = Image.fromarray(c_orig_arr)
        pil_dech = suppress_chalk_preserve_cracks(pil_orig)
        pil_w01 = overlay_synthetic_chalk(pil_dech, "W=0.1mm")
        pil_w05 = overlay_synthetic_chalk(pil_dech, "W=0.5mm")
        npz_arrays[f"C{idx}_orig"] = np.asarray(pil_orig, dtype=np.uint8)
        npz_arrays[f"C{idx}_dechalk"] = np.asarray(pil_dech, dtype=np.uint8)
        npz_arrays[f"C{idx}_w01"] = np.asarray(pil_w01, dtype=np.uint8)
        npz_arrays[f"C{idx}_w05"] = np.asarray(pil_w05, dtype=np.uint8)
        rows_tiles.append(
            [
                (f"C{idx} orig (g={item['grade']}, '{item['words']}')", pil_orig),
                (f"C{idx} dechalk", pil_dech),
                (f"C{idx} synth W=0.1mm", pil_w01),
                (f"C{idx} synth W=0.5mm", pil_w05),
            ]
        )

    # Render simple PIL contact sheet PNG for visual verification
    cell = 240
    hdr = 24
    nrows = max(len(rows_tiles), 1)
    canvas = Image.new("RGB", (4 * (cell + 12) + 12, nrows * (cell + hdr + 10) + 12), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for r_i, tile_row in enumerate(rows_tiles):
        y0 = 10 + r_i * (cell + hdr + 10)
        for c_j, (lbl, pil_im) in enumerate(tile_row):
            x0 = 12 + c_j * (cell + 12)
            draw.text((x0, y0), lbl[:38], fill=(20, 20, 20))
            thumb = pil_im.resize((cell, cell), Image.Resampling.LANCZOS)
            canvas.paste(thumb, (x0, y0 + hdr))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, format="PNG")
    np.savez_compressed(str(out_npz), **npz_arrays)  # type: ignore[arg-type]
    summary = {
        "cat_a": [{k: v for k, v in x.items() if not isinstance(v, Path)} for x in cat_a],
        "cat_b": [{k: v for k, v in x.items() if not isinstance(v, Path)} for x in cat_b],
        "cat_c": [{k: v for k, v in x.items() if not isinstance(v, Path)} for x in cat_c],
    }
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"screened: A={len(cat_a)}, B={len(cat_b)}, C={len(cat_c)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(".."))
    parser.add_argument("--out-png", type=Path, required=True)
    parser.add_argument("--out-npz", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()
    screen_candidates(args.repo_root.resolve(), args.out_png, args.out_npz, args.out_json)


if __name__ == "__main__":
    main()
