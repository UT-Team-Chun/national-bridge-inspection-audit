r"""Institutional observation dynamics in national bridge-inspection ledgers.

Quantifies four cross-modal and longitudinal mechanisms across Kanto, Chubu, National FY2024
(registry) and National FY2025 (confirm2025):

1. ``marks_and_chalk_forensics``: separates previous-cycle (t0) vs current-cycle (t1) physical
   annotations (blackboards, chalk lines/text, physical crack scales, and OCR-extracted crack widths
   in mm) across 260,764 photographs; tests whether frozen VLMs (E7, E14, and G4 where available)
   detect cracking worsening on *digit-constant* pairs (where t0 and t1 chalk widths are equal or
   absent, so OCR digits carry zero directional signal) versus pure OCR digit differences; and
   cross-checks Kanto & National tabular measurement carry-over against on-site crack-scale usage
   and photo chalk discrepancies.
2. ``hierarchical_batch_decomposition``: decomposes within-office variance of recorded grade
   worsening and exact measurement repetition into standard operational schedule tiers
   (sub-office territory, inspection-month lot and site unit) versus individual bridges, including a
   leave-one-bridge-out peer test controlling for office and bridge attributes.
3. ``deterioration_curve_distortion``: estimates standard 5-year Markov transition matrices (NILIM
   Tech Note 985 convention) and fundamental-matrix mean absorption times E[T_{b -> d/e}] (years to
   severe state) on Kanto (1.29M-row element panel) and National 9-region matched element records,
   comparing naive statutory matrices against low- vs high-carry-over office regimes, explicit
   mover-stayer (sticky carry-over) observation-debiased matrices, and unified coating+corrosion
   steel state spaces.
4. ``soundness_and_policy_impact``: quantifies bridge-level Soundness III vs visual-severity
   discordance across 1,909 Kanto and Chubu bridges, and simulates risk-based inspection-interval
   deferral (5-year -> 10-year on lowest-risk 50% of bridges) on out-of-sample National FY2024
   bridges.

Outputs aggregate counts, rates, AUROCs, sojourn times and bootstrap intervals only; no bridge,
office or organization is named.
"""

import argparse
import gzip
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray
from itertools import permutations
from scipy.stats import pearsonr, spearmanr

from alg.core.inspection_record.schema import DEGREES
from alg.core.inspection_record.splits import salted_digest
from alg.core.inspection_record.taxonomy import is_severe
from cgm_ml.datasets.inspection_pairs import CONFIRM, FIT, ID_LENGTH, read_jsonl_gz
from cgm_ml.eval import registry as v0
from cgm_ml.eval.audit import Rater, first_current, first_previous, half, load_rater
from cgm_ml.eval.blackboard import classify_marks
from cgm_ml.eval.flagship_round2_extras import (
    DEPOSITS,
    PATHS,
    WeightedAUROC,
    interval,
    registry_key_pairs,
)
from cgm_ml.eval.inherit import (
    MIN_COVERAGE,
    chance_level,
    measured_value,
    read_panel,
)
from cgm_ml.eval.region_contrast import stratified_bootstrap, within_region_auroc
from cgm_ml.eval.registry_score import LATER, office_of

Array = NDArray[np.float64]

CORROSION = "腐食"
COATING = "防食機能の劣化"
CRACKING = "ひびわれ"
SPALLING = "剥離・鉄筋露出"

# Explicit crack-width patterns in chalk/board OCR text: e.g. "W=0.2", "w0.15", "0.2mm", "0.2/0.3"
EXPLICIT_WIDTH_RE = re.compile(
    r"(?:[wWｗＷ幅]\s*[=:：]?\s*)(\d+(?:\.\d+)?)|(\d+\.\d+)\s*(?:mm|㎜)",
    re.UNICODE,
)
DECIMAL_TOKEN_RE = re.compile(r"(?<![0-9.])(0\.\d{1,2}|[1-4]\.\d{1,2})(?![0-9.])")


def parse_chalk_widths_mm(text: str) -> list[float]:
    """Extract plausible crack-width readings (0.04 <= w <= 4.0 mm) from MARKS OCR text."""
    if not text:
        return []
    norm = unicodedata.normalize("NFKC", text)
    found: list[float] = []
    for m in EXPLICIT_WIDTH_RE.finditer(norm):
        raw = m.group(1) or m.group(2)
        if raw:
            val = float(raw)
            if 0.04 <= val <= 4.0:
                found.append(val)
    if found:
        return found
    for m in DECIMAL_TOKEN_RE.finditer(norm):
        val = float(m.group(1))
        if 0.04 <= val <= 3.0:
            found.append(val)
    return found


def load_marks_detections(paths: Sequence[Path]) -> dict[str, dict[str, Any]]:
    """Photo id ('cur:...' or 'prev:...') -> parsed marks dictionary + extracted chalk widths."""
    replies: dict[str, str] = {}
    for path in paths:
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    key = str(rec["id"])
                    replies[key if ":" in key else f"cur:{key}"] = (
                        rec.get("completions") or [""]
                    )[0]
    classified = classify_marks(replies)
    for info in classified.values():
        widths = parse_chalk_widths_mm(info.get("words", ""))
        info["widths_mm"] = widths
        info["max_width_mm"] = max(widths) if widths else None
    return classified


def simple_auroc(scores: Array, pos_mask: NDArray[np.bool_], con_mask: NDArray[np.bool_]) -> float:
    pos = scores[pos_mask]
    con = scores[con_mask]
    if pos.size == 0 or con.size == 0:
        return math.nan
    calc = WeightedAUROC(pos, con)
    auc, _, _ = calc(np.ones(pos.size), np.ones(con.size))
    return auc


# ---------------------------------------------------------------------------
# 1. Multimodal Forensics of MARKS, Chalk Widths, and Ledger Carry-Over
# ---------------------------------------------------------------------------


def analyse_cohort_marks(
    name: str,
    config_path: Path,
    pairs_dir: Path,
    marks_paths: Sequence[Path],
    half_mode: str,
    n_boot: int,
    extra_rater_cfg: Path | None = None,
) -> dict[str, Any]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = (config_path.parent / config["root"]).resolve()
    salt = (root / "SALT").read_text(encoding="utf-8").strip() if half_mode != "all" else ""
    cross = [
        r
        for r in read_jsonl_gz(pairs_dir / "cross.jsonl.gz")
        if r.get("role", CONFIRM) == CONFIRM
        and (half_mode == "all" or half(r["unit"], salt) == half_mode)
    ]
    marks = load_marks_detections(marks_paths)
    if not marks:
        return {"skipped": f"no marks detections for {name}"}

    # Side-by-side t0 vs t1 physical annotation rates
    side_stats: dict[str, Any] = {}
    for dtype_label, pred in (
        ("all", lambda _r: True),
        ("cracking", lambda r: r["damage_type"] == CRACKING),
        ("corrosion", lambda r: r["damage_type"] == CORROSION),
    ):
        sub = [r for r in cross if pred(r)]
        if not sub:
            continue
        by_change: dict[str, Any] = {}
        for chg_label in ("all", "worse", "same", "better"):
            rows = sub if chg_label == "all" else [r for r in sub if r["change"] == chg_label]
            if not rows:
                continue
            m0 = [marks.get(first_previous(r), {}) for r in rows]
            m1 = [marks.get(first_current(r), {}) for r in rows]
            n = len(rows)
            w0_list = [x.get("max_width_mm") for x in m0]
            w1_list = [x.get("max_width_mm") for x in m1]
            both_w = [
                (a, b) for a, b in zip(w0_list, w1_list, strict=True) if a is not None and b is not None
            ]
            by_change[chg_label] = {
                "pairs": n,
                "t0_board": round(sum(bool(x.get("board")) for x in m0) / n, 4),
                "t1_board": round(sum(bool(x.get("board")) for x in m1) / n, 4),
                "t0_marks": round(sum(bool(x.get("marks")) for x in m0) / n, 4),
                "t1_marks": round(sum(bool(x.get("marks")) for x in m1) / n, 4),
                "t0_scale": round(sum(bool(x.get("scale")) for x in m0) / n, 4),
                "t1_scale": round(sum(bool(x.get("scale")) for x in m1) / n, 4),
                "t0_number": round(sum(bool(x.get("number")) for x in m0) / n, 4),
                "t1_number": round(sum(bool(x.get("number")) for x in m1) / n, 4),
                "t0_width_mm": round(sum(a is not None for a in w0_list) / n, 4),
                "t1_width_mm": round(sum(b is not None for b in w1_list) / n, 4),
                "both_width_mm_pairs": len(both_w),
                "chalk_width_equal_when_both": (
                    round(sum(math.isclose(a, b, abs_tol=1e-6) for a, b in both_w) / len(both_w), 4)
                    if both_w
                    else None
                ),
                "chalk_width_grew_when_both": (
                    round(sum(b > a + 1e-6 for a, b in both_w) / len(both_w), 4)
                    if both_w
                    else None
                ),
            }
        side_stats[dtype_label] = by_change

    # Digit-constant vs OCR-digit causal decomposition on concrete cracking
    raters_spec = dict(config["raters"])
    if extra_rater_cfg and extra_rater_cfg.exists():
        ecfg = yaml.safe_load(extra_rater_cfg.read_text(encoding="utf-8"))
        for rk, rv in (ecfg.get("raters") or {}).items():
            if rk not in raters_spec:
                raters_spec[rk] = rv

    cracking_rows = [r for r in cross if r["damage_type"] == CRACKING]
    rater_decomp: dict[str, Any] = {}
    for rname, rspec in raters_spec.items():
        rater: Rater = load_rater(rspec, root)
        kept, delta, w0_arr, w1_arr, num0_arr, num1_arr, words0_arr, words1_arr = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        for r in cracking_rows:
            p = rater.severity(first_previous(r), CRACKING)
            c = rater.severity(first_current(r), CRACKING)
            if np.isnan(p) or np.isnan(c):
                continue
            m0 = marks.get(first_previous(r), {})
            m1 = marks.get(first_current(r), {})
            kept.append(r)
            delta.append(c - p)
            w0_arr.append(m0.get("max_width_mm"))
            w1_arr.append(m1.get("max_width_mm"))
            num0_arr.append(bool(m0.get("number")))
            num1_arr.append(bool(m1.get("number")))
            words0_arr.append(str(m0.get("words") or "").strip())
            words1_arr.append(str(m1.get("words") or "").strip())

        if not kept:
            continue
        d = np.array(delta, dtype=float)
        chg = np.array([r["change"] for r in kept])
        area = np.array([str(r.get("area") or "single") for r in kept])
        units = [str(r["unit"]) for r in kept]

        has_both_w = np.array(
            [a is not None and b is not None for a, b in zip(w0_arr, w1_arr, strict=True)],
            dtype=bool,
        )
        no_w_either = np.array(
            [a is None and b is None for a, b in zip(w0_arr, w1_arr, strict=True)],
            dtype=bool,
        )
        equal_w = np.array(
            [
                (a is not None and b is not None and math.isclose(a, b, abs_tol=1e-6))
                for a, b in zip(w0_arr, w1_arr, strict=True)
            ],
            dtype=bool,
        )
        grew_w = np.array(
            [
                (a is not None and b is not None and b > a + 1e-6)
                for a, b in zip(w0_arr, w1_arr, strict=True)
            ],
            dtype=bool,
        )
        # Zero directional width-digit cue: either both photos carry the exact same chalk width
        # or neither photo carries a legible chalk width.
        zero_width_cue = equal_w | no_w_either

        # Pure OCR width-delta score (0 when one side lacks a width)
        ocr_dw = np.array(
            [
                (b - a) if (a is not None and b is not None) else 0.0
                for a, b in zip(w0_arr, w1_arr, strict=True)
            ],
            dtype=float,
        )

        def boot_within(values: Array, mask: NDArray[np.bool_]) -> dict[str, Any]:
            n_worse = int(((chg == "worse") & mask).sum())
            n_same = int(((chg == "same") & mask).sum())
            if n_worse < 3 or n_same < 3:
                return {"pairs_worse": n_worse, "pairs_same": n_same, "estimate": None}
            fn = within_region_auroc(chg, values, mask, area)
            res = stratified_bootstrap(units, list(area), fn, n_boot, null=0.5)
            res["pairs_worse"] = n_worse
            res["pairs_same"] = n_same
            return res

        # Within unchanged recorded grade: do pairs whose chalk width grew look visually worse
        # than pairs whose chalk width repeated identically?
        unch = chg == "same"
        pseudo_chg = np.where(
            unch & grew_w, "worse", np.where(unch & equal_w, "same", "other")
        )
        n_unch_grew = int((unch & grew_w).sum())
        n_unch_eq = int((unch & equal_w).sum())
        if n_unch_grew >= 5 and n_unch_eq >= 5:
            fn_sub = within_region_auroc(pseudo_chg, d, unch & (grew_w | equal_w), area)
            unch_chalk_growth = stratified_bootstrap(
                units, list(area), fn_sub, n_boot, null=0.5
            )
            unch_chalk_growth["pairs_chalk_grew"] = n_unch_grew
            unch_chalk_growth["pairs_chalk_equal"] = n_unch_eq
        else:
            unch_chalk_growth = {
                "pairs_chalk_grew": n_unch_grew,
                "pairs_chalk_equal": n_unch_eq,
                "estimate": None,
            }

        rater_decomp[rname] = {
            "total_cracking_pairs": len(kept),
            "vlm_all_pairs": boot_within(d, np.ones(len(kept), dtype=bool)),
            "pure_ocr_width_delta_all_pairs": boot_within(
                ocr_dw, np.ones(len(kept), dtype=bool)
            ),
            "pure_ocr_width_delta_both_legible": boot_within(ocr_dw, has_both_w),
            "vlm_on_both_legible": boot_within(d, has_both_w),
            "vlm_on_equal_chalk_width_only": boot_within(d, equal_w),
            "vlm_on_zero_width_cue_equal_or_absent": boot_within(d, zero_width_cue),
            "vlm_unchanged_grade_chalk_grew_vs_equal": unch_chalk_growth,
        }

    return {"side_by_side_marks": side_stats, "cracking_causal_decomposition": rater_decomp}


def analyse_kanto_ledger_vs_marks(
    panel_path: Path,
    pairs_dir: Path,
    marks_paths: Sequence[Path],
) -> dict[str, Any]:
    """3-way cross-check on Kanto confirmation bridges: Ledger measurement vs Photo chalk OCR vs
    Physical crack scale."""
    marks = load_marks_detections(marks_paths)
    if not marks:
        return {"skipped": "no Kanto marks"}
    cross = [r for r in read_jsonl_gz(pairs_dir / "cross.jsonl.gz") if r["role"] == CONFIRM]
    pair_by_damage = {r["damage"]: r for r in cross if r.get("damage")}

    rows_joined = []
    with gzip.open(panel_path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["role"] != CONFIRM or (row.get("key_coverage") or 0.0) < MIN_COVERAGE:
                continue
            p, c = row.get("previous"), row.get("current")
            if not (p and c and p.get("source") != "no_damage_row" and c.get("source") != "no_damage_row"):
                continue
            mp = measured_value(p.get("measured"), p.get("unit"))
            mc = measured_value(c.get("measured"), c.get("unit"))
            if not (mp and mc):
                continue
            pr = pair_by_damage.get(row.get("damage"))
            if pr is None:
                continue
            m0 = marks.get(first_previous(pr), {})
            m1 = marks.get(first_current(pr), {})
            rows_joined.append(
                {
                    "office": str(row["office"]),
                    "unit": str(row["unit"]),
                    "bridge": str(row["bridge"]),
                    "damage_type": str(pr["damage_type"]),
                    "change": str(pr["change"]),
                    "ledger_repeat": mp == mc,
                    "mp": mp,
                    "mc": mc,
                    "t1_scale": bool(m1.get("scale")),
                    "t0_scale": bool(m0.get("scale")),
                    "t1_marks": bool(m1.get("marks")),
                    "t1_number": bool(m1.get("number")),
                    "t0_chalk_w": m0.get("max_width_mm"),
                    "t1_chalk_w": m1.get("max_width_mm"),
                }
            )

    if not rows_joined:
        return {"skipped": "no joined rows"}

    def summarise_subset(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {"n": 0}
        rep = [x for x in items if x["ledger_repeat"]]
        upd = [x for x in items if not x["ledger_repeat"]]
        out_sub: dict[str, Any] = {"n": len(items), "ledger_repeat_share": round(len(rep) / len(items), 4)}
        for lbl, grp in (("when_ledger_repeated", rep), ("when_ledger_updated", upd)):
            if not grp:
                out_sub[lbl] = {"n": 0}
                continue
            # Check width concordance when ledger unit is mm and width <= 4.0
            width_checks = []
            for x in grp:
                l0, u0 = x["mp"]
                l1, u1 = x["mc"]
                if u1.startswith("mm") and l1[0] <= 4.0 and x["t1_chalk_w"] is not None:
                    width_checks.append((l0[0], l1[0], x["t0_chalk_w"], x["t1_chalk_w"]))
            out_sub[lbl] = {
                "n": len(grp),
                "t1_crack_scale_share": round(sum(x["t1_scale"] for x in grp) / len(grp), 4),
                "t1_marks_share": round(sum(x["t1_marks"] for x in grp) / len(grp), 4),
                "t1_number_share": round(sum(x["t1_number"] for x in grp) / len(grp), 4),
                "with_t1_chalk_width_mm": len(width_checks),
                "chalk_t1_matches_ledger_t1": (
                    round(
                        sum(math.isclose(cw1, lw1, abs_tol=0.02) for _, lw1, _, cw1 in width_checks)
                        / len(width_checks),
                        4,
                    )
                    if width_checks
                    else None
                ),
                "chalk_t1_exceeds_ledger_t1": (
                    round(
                        sum(cw1 > lw1 + 0.02 for _, lw1, _, cw1 in width_checks)
                        / len(width_checks),
                        4,
                    )
                    if width_checks
                    else None
                ),
                "chalk_t1_below_ledger_t1": (
                    round(
                        sum(cw1 < lw1 - 0.02 for _, lw1, _, cw1 in width_checks)
                        / len(width_checks),
                        4,
                    )
                    if width_checks
                    else None
                ),
            }
        return out_sub

    return {
        "all_measured_paired_damages": summarise_subset(rows_joined),
        "cracking_only": summarise_subset(
            [x for x in rows_joined if x["damage_type"] == CRACKING]
        ),
        "cracking_grade_unchanged_only": summarise_subset(
            [x for x in rows_joined if x["damage_type"] == CRACKING and x["change"] == "same"]
        ),
    }


# ---------------------------------------------------------------------------
# 2. Hierarchical Batch / Contract-Package Decomposition (120x Variance)
# ---------------------------------------------------------------------------


def _load_kanto_institutional_batches(v1_root: Path) -> dict[str, dict[str, Any]]:
    """Map salted bridge id -> {sub_office, insp_month (YYYY-MM), bridge_length_m, build_year}."""
    salt_path = v1_root / "SALT"
    raw_dir = v1_root / "raw"
    if not (salt_path.exists() and raw_dir.exists()):
        return {}
    salt = salt_path.read_text(encoding="utf-8").strip()
    meta: dict[str, dict[str, Any]] = {}
    for off_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir() and p.name.isdigit()):
        off = off_dir.name
        sub_by_bid: dict[str, str] = {}
        len_by_bid: dict[str, float] = {}
        year_by_bid: dict[str, float] = {}
        kb = off_dir / "bridge_card.jsonl.gz"
        if kb.exists():
            with gzip.open(kb, "rt", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    bid = str(r.get("橋梁管理番号") or "").strip()
                    sub = str(r.get("出張所Ｃ") or r.get("出張所") or "").strip()
                    if bid:
                        sub_by_bid[bid] = sub
                        raw_len = str(r.get("橋長") or r.get("橋長ｍ") or "").strip()
                        try:
                            vlen = float(raw_len)
                            if 1.0 <= vlen <= 20000.0:
                                len_by_bid[bid] = vlen
                        except ValueError:
                            pass
                        for yr_key in ("架設竣工年", "施設完成年度", "架設年次", "供用年", "完成年", "供用開始日"):
                            raw_yr = str(r.get(yr_key) or "").strip()
                            m_yr = re.search(r"(19\d{2}|20[0-2]\d)", raw_yr)
                            if m_yr:
                                y_val = float(m_yr.group(1))
                                if 1900.0 <= y_val <= 2026.0:
                                    year_by_bid[bid] = y_val
                                    break
        ks = off_dir / "bridge_spec.jsonl.gz"
        if ks.exists():
            with gzip.open(ks, "rt", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    bid = str(r.get("橋梁管理番号") or "").strip()
                    if bid:
                        raw_len = str(r.get("橋長") or r.get("橋長ｍ") or "").strip()
                        try:
                            vlen = float(raw_len)
                            if 1.0 <= vlen <= 20000.0:
                                len_by_bid[bid] = vlen
                        except ValueError:
                            pass
        insp_by_bid: dict[str, str] = {}
        d11 = off_dir / "insp_dates.jsonl.gz"
        if d11.exists():
            with gzip.open(d11, "rt", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    bid = str(r.get("橋梁管理番号") or "").strip()
                    if not bid:
                        continue
                    for dt_key in ("定期点検年月日_完了", "点検年月日", "定期点検年月日_開始"):
                        raw_dt = str(r.get(dt_key) or "").strip()
                        digits = re.sub(r"\D", "", raw_dt)
                        if len(digits) >= 6:
                            yr_i, mo_i = int(digits[:4]), int(digits[4:6])
                            if 2018 <= yr_i <= 2026 and 1 <= mo_i <= 12:
                                insp_by_bid[bid] = f"{yr_i:04d}-{mo_i:02d}"
                                break
        all_bids = set(sub_by_bid) | set(insp_by_bid)
        for bid in all_bids:
            sbid = salted_digest(salt, "bridge", bid)[:ID_LENGTH]
            meta[sbid] = {
                "office": off,
                "sub_office": sub_by_bid.get(bid, ""),
                "insp_month": insp_by_bid.get(bid, ""),
                "bridge_length_m": len_by_bid.get(bid),
                "build_year": year_by_bid.get(bid),
            }
    return meta


def analyse_batch_decomposition(panel_path: Path, n_perm: int = 2000) -> dict[str, Any]:
    """Decompose Kanto element worsening & measurement carry-over across standard operational
    schedule tiers:
      - Sub-office territory within Regional Office
      - Inspection-month lot (YYYY-MM within an office)
      - Multi-bridge site unit (``unit`` within an office)
    with leave-one-bridge-out (LOBO) within-office peer permutation tests."""
    rows, counts = read_panel(panel_path, roles=(FIT, CONFIRM), min_coverage=MIN_COVERAGE)
    v1_root = panel_path.resolve().parents[1]
    batch_meta = _load_kanto_institutional_batches(v1_root)

    by_bridge: dict[str, dict[str, Any]] = {}
    for r in rows:
        b = str(r["bridge"])
        bm = batch_meta.get(b, {})
        info = by_bridge.setdefault(
            b,
            {
                "office": str(r["office"]),
                "sub_office": bm.get("sub_office", ""),
                "insp_month": bm.get("insp_month", ""),
                "bridge_length_m": bm.get("bridge_length_m"),
                "build_year": bm.get("build_year"),
                "unit": str(r["unit"]),
                "role": str(r["role"]),
                "total_rows": 0,
                "steel_rows": 0,
                "crack_rows": 0,
                "init_cde_rows": 0,
                "worse_n": 0,
                "worse_elig": 0,
                "rep_n": 0,
                "rep_elig": 0,
            },
        )
        info["total_rows"] += 1
        dt = str(r.get("damage_type") or "")
        if dt in (CORROSION, COATING):
            info["steel_rows"] += 1
        elif "ひびわれ" in dt:
            info["crack_rows"] += 1
        g0 = r["previous"].get("grade")
        g1 = r["current"].get("grade")
        if g0 in ("c", "d", "e"):
            info["init_cde_rows"] += 1
        if g0 in ("b", "c", "d") and g1 in DEGREES:
            info["worse_elig"] += 1
            if DEGREES.index(g1) > DEGREES.index(g0):
                info["worse_n"] += 1
        mp = measured_value(r["previous"].get("measured"), r["previous"].get("unit"))
        mc = measured_value(r["current"].get("measured"), r["current"].get("unit"))
        if mp and mc:
            info["rep_elig"] += 1
            if mp == mc:
                info["rep_n"] += 1

    bridges = sorted(by_bridge)
    by_off: dict[str, list[str]] = defaultdict(list)
    for b, inf in by_bridge.items():
        by_off[inf["office"]].append(b)

    def lobo_peer_test_by_group(
        group_field: str, num_key: str, den_key: str, min_den: int = 5
    ) -> dict[str, Any]:
        """Within-office LOBO test: for bridges sharing (office, group_field), does the OTHER
        bridges' pooled rate in the same batch predict this bridge's rate beyond the rest of the
        same office? Permutation p-value permutes bridge batch labels *within each office*."""
        by_grp: dict[tuple[str, str], list[str]] = defaultdict(list)
        for b, inf in by_bridge.items():
            gval = str(inf.get(group_field) or "")
            if gval:
                by_grp[(inf["office"], gval)].append(b)
        multi = {k: v for k, v in by_grp.items() if len(v) >= 2}

        elig_by_off: dict[str, list[str]] = {
            off: [
                b
                for b in b_list
                if by_bridge[b][den_key] >= min_den and str(by_bridge[b].get(group_field) or "")
            ]
            for off, b_list in by_off.items()
        }

        def compute_within_corr(group_of_bridge: Mapping[str, str]) -> tuple[float, float, int, int, int]:
            grp_map: dict[tuple[str, str], list[str]] = defaultdict(list)
            for off, blist in elig_by_off.items():
                for b in blist:
                    grp_map[(off, group_of_bridge[b])].append(b)
            own_ex, peer_ex, raw_own, raw_peer = [], [], [], []
            used_offs = set()
            used_grps = 0
            for (off, gv), blist in grp_map.items():
                if len(blist) < 2:
                    continue
                other_b = [x for x in elig_by_off[off] if group_of_bridge[x] != gv]
                if not other_b:
                    continue
                used_offs.add(off)
                used_grps += 1
                off_rest = sum(by_bridge[x][num_key] for x in other_b) / sum(
                    by_bridge[x][den_key] for x in other_b
                )
                tot_num = sum(by_bridge[x][num_key] for x in blist)
                tot_den = sum(by_bridge[x][den_key] for x in blist)
                for b in blist:
                    p_num = tot_num - by_bridge[b][num_key]
                    p_den = tot_den - by_bridge[b][den_key]
                    r_b = by_bridge[b][num_key] / by_bridge[b][den_key]
                    r_p = p_num / p_den
                    raw_own.append(r_b)
                    raw_peer.append(r_p)
                    own_ex.append(r_b - off_rest)
                    peer_ex.append(r_p - off_rest)
            if len(own_ex) < 10:
                return math.nan, math.nan, len(own_ex), len(used_offs), used_grps
            return (
                float(spearmanr(raw_own, raw_peer).statistic),
                float(spearmanr(own_ex, peer_ex).statistic),
                len(own_ex),
                len(used_offs),
                used_grps,
            )

        true_grp = {b: str(by_bridge[b].get(group_field) or "") for b in bridges}
        r_raw, r_within, n_tested, n_offs, n_grps = compute_within_corr(true_grp)
        if math.isnan(r_within):
            return {"bridges_tested": n_tested, "multi_bridge_groups": len(multi), "spearman_within_office": None}

        rng = np.random.default_rng(0)
        perm_corrs = []
        for _ in range(n_perm):
            perm_map = dict(true_grp)
            for _off, blist in elig_by_off.items():
                if len(blist) > 1:
                    shuffled_labels = [true_grp[x] for x in rng.permutation(blist)]
                    for b, lbl in zip(blist, shuffled_labels, strict=True):
                        perm_map[b] = str(lbl)
            _, r_p, _, _, _ = compute_within_corr(perm_map)
            if not math.isnan(r_p):
                perm_corrs.append(r_p)
        p_val = float(np.mean(np.array(perm_corrs) >= r_within)) if perm_corrs else math.nan
        return {
            "group_field": group_field,
            "bridges_tested": n_tested,
            "offices_represented": n_offs,
            "multi_bridge_groups_tested": n_grps,
            "spearman_raw_with_batch_peers": round(r_raw, 4),
            "spearman_within_office_excess": round(r_within, 4),
            "within_office_label_permutation_p": round(p_val, 5),
        }

    def variance_shares_for(group_field: str, num_key: str, den_key: str, min_den: int = 10) -> dict[str, Any]:
        elig = [
            b
            for b in bridges
            if by_bridge[b][den_key] >= min_den and str(by_bridge[b].get(group_field) or "")
        ]
        if len(elig) < 10:
            return {"eligible_bridges": len(elig)}
        logits = {
            b: math.log(
                (by_bridge[b][num_key] + 0.5)
                / (by_bridge[b][den_key] - by_bridge[b][num_key] + 0.5)
            )
            for b in elig
        }
        vals = np.array([logits[b] for b in elig])
        off_m, grp_m = defaultdict(list), defaultdict(list)
        for b in elig:
            off_m[by_bridge[b]["office"]].append(logits[b])
            grp_m[(by_bridge[b]["office"], str(by_bridge[b][group_field]))].append(logits[b])
        mu_off = np.array([np.mean(off_m[by_bridge[b]["office"]]) for b in elig])
        mu_grp = np.array(
            [np.mean(grp_m[(by_bridge[b]["office"], str(by_bridge[b][group_field]))]) for b in elig]
        )
        ss_tot = float(np.sum((vals - vals.mean()) ** 2))
        ss_off = float(np.sum((mu_off - vals.mean()) ** 2))
        ss_grp_in_off = float(np.sum((mu_grp - mu_off) ** 2))
        ss_res = float(np.sum((vals - mu_grp) ** 2))
        df_within = len(elig) - len(off_m)
        df_res = len(elig) - len(grp_m)
        adj_within = (
            1.0 - (ss_res / df_res) / ((ss_tot - ss_off) / df_within)
            if df_res > 0 and df_within > 0 and (ss_tot - ss_off) > 0
            else None
        )
        return {
            "group_field": group_field,
            "eligible_bridges": len(elig),
            "offices": len(off_m),
            "distinct_office_groups": len(grp_m),
            "total_logit_sd": round(float(np.std(vals, ddof=1)), 4),
            "ss_share_office": round(ss_off / ss_tot, 4) if ss_tot else None,
            "ss_share_group_within_office": round(ss_grp_in_off / ss_tot, 4) if ss_tot else None,
            "ss_share_residual_within_group": round(ss_res / ss_tot, 4) if ss_tot else None,
            "df_adjusted_within_office_var_explained": (
                round(adj_within, 4) if adj_within is not None else None
            ),
        }

    group_axes = ("sub_office", "insp_month", "unit")

    def covariate_adjusted_noncolocated_lobo(
        group_field: str, num_key: str, den_key: str, min_den: int = 5
    ) -> dict[str, Any]:
        """Confounding check: residualize bridge outcome logit on office fixed effects + structural
        covariates (log element count, steel-damage share, concrete-cracking share, prior moderate/
        severe grade share, plus bridge length and build year when available) AND restrict batch
        peers strictly to bridges in DIFFERENT 300 m site clusters (unit_j != unit_i)."""
        elig = [
            b
            for b in bridges
            if by_bridge[b][den_key] >= min_den and str(by_bridge[b].get(group_field) or "")
        ]
        if len(elig) < 15:
            return {"bridges_tested": 0, "spearman_adjusted_noncolocated": None}

        y = np.array(
            [
                math.log(
                    (by_bridge[b][num_key] + 0.5)
                    / (by_bridge[b][den_key] - by_bridge[b][num_key] + 0.5)
                )
                for b in elig
            ],
            dtype=np.float64,
        )
        offs = sorted({by_bridge[b]["office"] for b in elig})
        off_idx = {o: idx for idx, o in enumerate(offs)}

        raw_lens = [by_bridge[b].get("bridge_length_m") for b in elig]
        valid_lens = [float(v) for v in raw_lens if v is not None]
        med_len = float(np.median(valid_lens)) if valid_lens else 50.0

        raw_yrs = [by_bridge[b].get("build_year") for b in elig]
        valid_yrs = [float(v) for v in raw_yrs if v is not None]
        med_yr = float(np.median(valid_yrs)) if valid_yrs else 1980.0

        feats = []
        for b in elig:
            inf = by_bridge[b]
            tot = max(inf["total_rows"], 1)
            oh = [0.0] * len(offs)
            oh[off_idx[inf["office"]]] = 1.0
            blen = float(inf["bridge_length_m"]) if inf.get("bridge_length_m") is not None else med_len
            byr = float(inf["build_year"]) if inf.get("build_year") is not None else med_yr
            covs = [
                math.log1p(tot),
                inf["steel_rows"] / tot,
                inf["crack_rows"] / tot,
                inf["init_cde_rows"] / tot,
                math.log1p(blen),
                1.0 if inf.get("bridge_length_m") is not None else 0.0,
                (byr - 1980.0) / 25.0,
                1.0 if inf.get("build_year") is not None else 0.0,
            ]
            feats.append(oh + covs)
        X = np.asarray(feats, dtype=np.float64)
        # Standardize non-office columns slightly and solve ridge-stabilized least squares
        gram = X.T @ X + 1e-4 * np.eye(X.shape[1])
        beta = np.linalg.solve(gram, X.T @ y)
        resid_arr = y - X @ beta
        resid = {b: float(r) for b, r in zip(elig, resid_arr, strict=True)}

        elig_by_off: dict[str, list[str]] = defaultdict(list)
        for b in elig:
            elig_by_off[by_bridge[b]["office"]].append(b)

        def score_noncolocated(group_of_bridge: Mapping[str, str]) -> tuple[float, int, int, int]:
            grp_map: dict[tuple[str, str], list[str]] = defaultdict(list)
            for b in elig:
                grp_map[(by_bridge[b]["office"], group_of_bridge[b])].append(b)
            own_r, peer_r = [], []
            used_offs = set()
            used_grps = 0
            for (off, gv), blist in grp_map.items():
                if len(blist) < 2:
                    continue
                grp_contributed = False
                for b in blist:
                    u_b = by_bridge[b]["unit"]
                    peers = [x for x in blist if x != b and by_bridge[x]["unit"] != u_b]
                    if not peers:
                        continue
                    grp_contributed = True
                    own_r.append(resid[b])
                    peer_r.append(float(np.mean([resid[x] for x in peers])))
                if grp_contributed:
                    used_offs.add(off)
                    used_grps += 1
            if len(own_r) < 10:
                return math.nan, len(own_r), len(used_offs), used_grps
            return float(spearmanr(own_r, peer_r).statistic), len(own_r), len(used_offs), used_grps

        true_grp = {b: str(by_bridge[b].get(group_field) or "") for b in elig}
        r_adj, n_tested, n_offs, n_grps = score_noncolocated(true_grp)
        if math.isnan(r_adj):
            return {"group_field": group_field, "bridges_tested": n_tested, "spearman_adjusted_noncolocated": None}

        rng = np.random.default_rng(0)
        perm_corrs = []
        for _ in range(n_perm):
            perm_map = dict(true_grp)
            for _off, blist in elig_by_off.items():
                if len(blist) > 1:
                    shuffled = [true_grp[x] for x in rng.permutation(blist)]
                    for b, lbl in zip(blist, shuffled, strict=True):
                        perm_map[b] = str(lbl)
            rp, _, _, _ = score_noncolocated(perm_map)
            if not math.isnan(rp):
                perm_corrs.append(rp)
        p_val = float(np.mean(np.array(perm_corrs) >= r_adj)) if perm_corrs else math.nan
        return {
            "group_field": group_field,
            "bridges_tested": n_tested,
            "offices_represented": n_offs,
            "noncolocated_groups_tested": n_grps,
            "bridges_with_length_meta": len(valid_lens),
            "bridges_with_year_meta": len(valid_yrs),
            "spearman_adjusted_noncolocated": round(r_adj, 4),
            "within_office_label_permutation_p": round(p_val, 5),
        }

    non_unit_axes = ("sub_office", "insp_month")
    return {
        "panel_counts": dict(counts),
        "bridges_with_raw_batch_metadata": sum(1 for b in bridges if b in batch_meta),
        "worsening_variance_by_grouping": {
            g: variance_shares_for(g, "worse_n", "worse_elig", min_den=10) for g in group_axes
        },
        "measurement_repeat_variance_by_grouping": {
            g: variance_shares_for(g, "rep_n", "rep_elig", min_den=5) for g in group_axes
        },
        "lobo_within_office_peer_tests_worsening": {
            g: lobo_peer_test_by_group(g, "worse_n", "worse_elig", min_den=10) for g in group_axes
        },
        "lobo_within_office_peer_tests_measurement_repeat": {
            g: lobo_peer_test_by_group(g, "rep_n", "rep_elig", min_den=5) for g in group_axes
        },
        "lobo_covariate_adjusted_noncolocated_worsening": {
            g: covariate_adjusted_noncolocated_lobo(g, "worse_n", "worse_elig", min_den=10)
            for g in non_unit_axes
        },
        "lobo_covariate_adjusted_noncolocated_measurement_repeat": {
            g: covariate_adjusted_noncolocated_lobo(g, "rep_n", "rep_elig", min_den=5)
            for g in non_unit_axes
        },
    }


# ---------------------------------------------------------------------------
# 3. National & Kanto Markov Deterioration Curve Distortion
# ---------------------------------------------------------------------------


def transition_counts_matrix(
    transitions: Sequence[tuple[str, str]],
    transient_states: Sequence[str],
) -> Array:
    """Count matrix of shape (k, k+1) for one bridge or cohort (last col = severe absorption)."""
    idx_map = {s: i for i, s in enumerate(transient_states)}
    k = len(transient_states)
    counts = np.zeros((k, k + 1), dtype=float)
    rank_map = {d: i for i, d in enumerate(DEGREES)}
    max_trans_rank = rank_map[transient_states[-1]]
    for g0, g1 in transitions:
        i = idx_map.get(g0)
        r1 = rank_map.get(g1)
        if i is None or r1 is None:
            continue
        r0 = rank_map[g0]
        if r1 < r0:
            continue
        if r1 > max_trans_rank:
            counts[i, k] += 1.0
        else:
            j = idx_map.get(g1)
            if j is not None:
                counts[i, j] += 1.0
    return counts


def markov_from_counts(
    counts: Array,
    transient_states: Sequence[str],
    cycle_years: float = 5.0,
    sticky_pi: float = 0.0,
) -> dict[str, Any]:
    k = len(transient_states)
    row_totals = counts.sum(axis=1)
    if (row_totals < 5).any():
        return {"valid": False, "row_totals": row_totals.tolist()}

    p_mat = counts / row_totals[:, None]
    if sticky_pi > 0.0:
        scale = 1.0 / max(1.0 - sticky_pi, 0.05)
        p_adj = np.zeros_like(p_mat)
        for i in range(k):
            off_diag = p_mat[i, i + 1 :] * scale
            off_sum = float(off_diag.sum())
            if off_sum >= 0.995:
                off_diag = off_diag * (0.995 / off_sum)
                off_sum = 0.995
            p_adj[i, i + 1 :] = off_diag
            p_adj[i, i] = 1.0 - off_sum
        p_mat = p_adj

    q_mat = p_mat[:, :k]
    try:
        fund = np.linalg.inv(np.eye(k) - q_mat)
    except np.linalg.LinAlgError:
        return {"valid": False, "row_totals": row_totals.tolist()}

    mean_steps = fund.sum(axis=1)
    mean_years = mean_steps * cycle_years

    q4 = np.linalg.matrix_power(q_mat, 4)
    q6 = np.linalg.matrix_power(q_mat, 6)
    inc_20yr = float(1.0 - q4[0].sum())
    inc_30yr = float(1.0 - q6[0].sum())

    return {
        "valid": True,
        "transient_states": list(transient_states),
        "row_totals": [int(x) for x in row_totals],
        "stay_probs": [round(float(p_mat[i, i]), 4) for i in range(k)],
        "mean_years_to_severe_from_each_state": {
            transient_states[i]: round(float(mean_years[i]), 2) for i in range(k)
        },
        "cumulative_severe_20yr_from_first": round(inc_20yr, 4),
        "cumulative_severe_30yr_from_first": round(inc_30yr, 4),
    }


def markov_sojourn_years(
    transitions: Sequence[tuple[str, str]],
    transient_states: Sequence[str],
    cycle_years: float = 5.0,
    sticky_pi: float = 0.0,
) -> dict[str, Any]:
    counts = transition_counts_matrix(transitions, transient_states)
    return markov_from_counts(counts, transient_states, cycle_years, sticky_pi)


def standardized_markov_tertile_years(
    initial_grades: Sequence[str],
    dest_states: Sequence[str],
    high_regime: Sequence[int],
    covariates: np.ndarray,
    l2: float = 1.0,
    cycle_years: float = 5.0,
    row_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Covariate-standardized (G-computation) two-state Markov mean years from 'b' to 'de'
    comparing low- vs high-carry-over office regimes via L2-regularized multinomial/logistic models."""
    from scipy.optimize import minimize
    from scipy.special import logsumexp

    def _fit_mn(X: np.ndarray, y: np.ndarray, n_cls: int, w: np.ndarray | None) -> np.ndarray:
        n, d = X.shape
        Xb = np.hstack([X, np.ones((n, 1))])
        k1 = n_cls - 1
        wr = np.ones(n, dtype=np.float64) if w is None else w.astype(np.float64)

        def loss_grad(wf: np.ndarray) -> tuple[float, np.ndarray]:
            W = wf.reshape(d + 1, k1)
            lg = np.hstack([Xb @ W, np.zeros((n, 1))])
            lse = logsumexp(lg, axis=1, keepdims=True)
            pr = np.exp(lg - lse)
            nll = -np.sum(wr * (lg[np.arange(n), y] - lse[:, 0])) + 0.5 * l2 * np.sum(W[:-1] ** 2)
            yoh = np.zeros((n, n_cls))
            yoh[np.arange(n), y] = 1.0
            G = Xb.T @ (wr[:, None] * (pr[:, :k1] - yoh[:, :k1]))
            G[:-1] += l2 * W[:-1]
            return float(nll), G.ravel()

        return minimize(loss_grad, np.zeros((d + 1) * k1), jac=True, method="L-BFGS-B").x.reshape(d + 1, k1)

    def _pred_mn(X: np.ndarray, W: np.ndarray) -> np.ndarray:
        Xb = np.hstack([X, np.ones((X.shape[0], 1))])
        lg = np.hstack([Xb @ W, np.zeros((X.shape[0], 1))])
        lg -= logsumexp(lg, axis=1, keepdims=True)
        return np.exp(lg)

    models_p = {0: np.zeros((2, 3)), 1: np.zeros((2, 3))}
    for g0_state in ("b", "c"):
        idxs = [i for i, g in enumerate(initial_grades) if g == g0_state]
        w_sub = None if row_weights is None else row_weights[idxs]
        X_cov = covariates[idxs].astype(np.float64)
        if X_cov.shape[1] > 0:
            sd = np.std(X_cov, axis=0)
            sd[sd == 0] = 1.0
            X_cov = (X_cov - np.mean(X_cov, axis=0)) / sd
        H = np.array([[float(high_regime[i])] for i in idxs], dtype=np.float64)
        X = np.hstack([H, X_cov]) if X_cov.shape[1] > 0 else H
        if g0_state == "b":
            ym = {"b": 0, "c": 1, "de": 2}
            y = np.array([ym[dest_states[i]] for i in idxs], dtype=np.int64)
            W = _fit_mn(X, y, 3, w_sub)
            for hv in (0, 1):
                Xh = X.copy()
                Xh[:, 0] = float(hv)
                models_p[hv][0, :] = np.average(_pred_mn(Xh, W), axis=0, weights=w_sub)
        else:
            ym = {"c": 0, "de": 1}
            y = np.array([ym[dest_states[i]] for i in idxs], dtype=np.int64)
            W = _fit_mn(X, y, 2, w_sub)
            for hv in (0, 1):
                Xh = X.copy()
                Xh[:, 0] = float(hv)
                pr = np.average(_pred_mn(Xh, W), axis=0, weights=w_sub)
                models_p[hv][1, 1] = pr[0]
                models_p[hv][1, 2] = pr[1]

    out = {}
    for hv, lbl in ((0, "low_carryover"), (1, "high_carryover")):
        qm = np.clip(models_p[hv][:, :2], 0.0, 0.995)
        out[lbl] = round(float(np.linalg.inv(np.eye(2) - qm).sum(axis=1)[0] * cycle_years), 2)
    out["diff_years"] = round(out["high_carryover"] - out["low_carryover"], 2)
    out["ratio_high_over_low"] = round(out["high_carryover"] / max(out["low_carryover"], 1e-6), 3)
    return out


def bootstrap_markov_distortion(
    bridge_transitions: Mapping[str, Sequence[tuple[str, str]]],
    transient_states: Sequence[str],
    excess_carryover_pi: float,
    n_boot: int = 1000,
) -> dict[str, Any]:
    bridges = sorted(bridge_transitions)
    if not bridges:
        return {"bridges": 0}
    per_bridge = np.stack(
        [transition_counts_matrix(bridge_transitions[b], transient_states) for b in bridges],
        axis=0,
    )
    tot_counts = per_bridge.sum(axis=0)
    naive = markov_from_counts(tot_counts, transient_states, sticky_pi=0.0)
    half_deb = markov_from_counts(
        tot_counts, transient_states, sticky_pi=0.5 * excess_carryover_pi
    )
    full_deb = markov_from_counts(tot_counts, transient_states, sticky_pi=excess_carryover_pi)
    if not (naive.get("valid") and full_deb.get("valid")):
        return {"naive": naive, "debiased_full": full_deb}

    s0 = transient_states[0]
    rng = np.random.default_rng(0)
    naive_draws, full_draws, ratio_draws = [], [], []
    for _ in range(n_boot):
        sampled = rng.integers(0, len(bridges), size=len(bridges))
        c_b = per_bridge[sampled].sum(axis=0)
        m_n = markov_from_counts(c_b, transient_states, sticky_pi=0.0)
        m_d = markov_from_counts(c_b, transient_states, sticky_pi=excess_carryover_pi)
        if m_n.get("valid") and m_d.get("valid"):
            yn = m_n["mean_years_to_severe_from_each_state"][s0]
            yd = m_d["mean_years_to_severe_from_each_state"][s0]
            naive_draws.append(yn)
            full_draws.append(yd)
            if yd > 0:
                ratio_draws.append(yn / yd)

    return {
        "bridges": len(bridges),
        "transitions_count": sum(len(bridge_transitions[b]) for b in bridges),
        "excess_carryover_pi_used": round(excess_carryover_pi, 4),
        "naive_statutory": naive,
        "debiased_50pct_inertia": half_deb,
        "debiased_100pct_excess_inertia": full_deb,
        "years_from_initial_to_severe_ci": {
            "naive": interval(
                naive["mean_years_to_severe_from_each_state"][s0], np.array(naive_draws)
            ),
            "debiased_full": interval(
                full_deb["mean_years_to_severe_from_each_state"][s0], np.array(full_draws)
            ),
            "inflation_factor_naive_over_debiased": interval(
                naive["mean_years_to_severe_from_each_state"][s0]
                / full_deb["mean_years_to_severe_from_each_state"][s0],
                np.array(ratio_draws),
            ),
        },
    }


def analyse_deterioration_distortion(
    panel_path: Path,
    xroad_cache: Path,
    pdf_rows: Path,
    registry_paths: Sequence[Path],
    offices_json: Path,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Fit Markov deterioration curves and office carry-over regimes on Kanto (1.29M panel) and
    National 9-region registry bridges."""
    rows, _ = read_panel(panel_path, roles=(FIT, CONFIRM), min_coverage=MIN_COVERAGE)

    # 1. Kanto office-level excess measurement carry-over pi_o = (obs - chance) / (1 - chance)
    kanto_meas_by_off: dict[str, list[tuple[str, Any, Any]]] = defaultdict(list)
    for r in rows:
        mp = measured_value(r["previous"].get("measured"), r["previous"].get("unit"))
        mc = measured_value(r["current"].get("measured"), r["current"].get("unit"))
        if mp and mc:
            kanto_meas_by_off[str(r["office"])].append(
                (f"{r['bridge']}|{r['damage_code']}|{mc[1]}", mp, mc)
            )

    all_kanto_meas = [it for v in kanto_meas_by_off.values() for it in v]
    k_obs, k_ch, k_n = chance_level(all_kanto_meas)
    k_excess_pi = (k_obs - k_ch) / max(1.0 - k_ch, 1e-6) if k_n else 0.0

    kanto_off_pi: dict[str, float] = {}
    for off, items in kanto_meas_by_off.items():
        obs, ch, n = chance_level(items)
        if n >= 100:
            kanto_off_pi[off] = max(0.0, (obs - ch) / max(1.0 - ch, 1e-6))

    # Split Kanto offices into Low-Inertia (bottom half of pi_o) vs High-Inertia (top half of pi_o)
    sorted_k_offs = sorted(kanto_off_pi, key=lambda o: kanto_off_pi[o])
    mid_k = len(sorted_k_offs) // 2
    low_pi_offs = set(sorted_k_offs[:mid_k])
    high_pi_offs = set(sorted_k_offs[mid_k:])

    kanto_tr_crack: dict[str, list[tuple[str, str]]] = defaultdict(list)
    kanto_tr_corr: dict[str, list[tuple[str, str]]] = defaultdict(list)
    kanto_tr_crack_low: dict[str, list[tuple[str, str]]] = defaultdict(list)
    kanto_tr_crack_high: dict[str, list[tuple[str, str]]] = defaultdict(list)
    kanto_tr_corr_low: dict[str, list[tuple[str, str]]] = defaultdict(list)
    kanto_tr_corr_high: dict[str, list[tuple[str, str]]] = defaultdict(list)

    # Also build element-level Unified Steel state (Coating + Corrosion combined per bridge-span-member-element)
    steel_elem: dict[tuple[str, str, str, str], list[tuple[str, str, str]]] = defaultdict(list)

    for r in rows:
        b = str(r["bridge"])
        off = str(r["office"])
        dtype = str(r.get("damage_type") or "")
        g0 = str(r["previous"].get("grade") or "")
        g1 = str(r["current"].get("grade") or "")
        if dtype == CRACKING:
            kanto_tr_crack[b].append((g0, g1))
            if off in low_pi_offs:
                kanto_tr_crack_low[b].append((g0, g1))
            elif off in high_pi_offs:
                kanto_tr_crack_high[b].append((g0, g1))
        elif dtype == CORROSION:
            kanto_tr_corr[b].append((g0, g1))
            if off in low_pi_offs:
                kanto_tr_corr_low[b].append((g0, g1))
            elif off in high_pi_offs:
                kanto_tr_corr_high[b].append((g0, g1))
        if dtype in (CORROSION, COATING):
            ekey = (b, str(r.get("span")), str(r.get("member_code")), str(r.get("element")))
            steel_elem[ekey].append((dtype, g0, g1))

    # Unified 3-stage progressive steel scale before severe section loss (d/e):
    #   'b' = early coating (c) or superficial corrosion (b)
    #   'c' = advanced coating/spot rust (coating d/e) or wide superficial corrosion (c)
    #   'd'/'e' = section-loss corrosion (corrosion d or e) -> severe absorption
    def unified_steel_grade(entries: Sequence[tuple[str, str, str]], idx: int) -> str:
        best = "a"
        rank = {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4}
        for dt, g0, g1 in entries:
            g = g0 if idx == 0 else g1
            mapped = "a"
            if dt == CORROSION and g in ("b", "c", "d", "e"):
                mapped = g
            elif dt == COATING:
                if g == "c":
                    mapped = "b"
                elif g in ("d", "e"):
                    mapped = "c"
            if rank[mapped] > rank[best]:
                best = mapped
        return best

    kanto_tr_steel_unified: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for (b, _, _, _), ents in steel_elem.items():
        ug0, ug1 = unified_steel_grade(ents, 0), unified_steel_grade(ents, 1)
        if ug0 != "a" or ug1 != "a":
            kanto_tr_steel_unified[b].append((ug0, ug1))

    # 2. National 9-region matched element records (FY2019 -> FY2024)
    fids_area: dict[str, str] = {}
    for rp in registry_paths:
        if rp.exists():
            for row in read_jsonl_gz(rp):
                fids_area.setdefault(str(row["bridge"]), str(row["area"]))
    off_map = json.loads(offices_json.read_text(encoding="utf-8")) if offices_json.exists() else {}

    nat_meas_all: list[tuple[str, Any, Any]] = []
    nat_meas_by_off: dict[str, list[tuple[str, Any, Any]]] = defaultdict(list)
    nat_tr_crack: dict[str, list[tuple[str, str]]] = defaultdict(list)
    nat_tr_corr: dict[str, list[tuple[str, str]]] = defaultdict(list)
    nat_tr_steel_unified: dict[str, list[tuple[str, str]]] = defaultdict(list)
    nat_off_worsening: dict[str, list[int]] = defaultdict(list)

    def _read_nat_bridge(fid: str) -> tuple[str, str, list[tuple[str, Any, Any]], list[int], list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]] | None:
        pair_res = registry_key_pairs(xroad_cache, fid, pdf_rows)
        if pair_res is None:
            return None
        cov, meas_items = pair_res
        if cov < MIN_COVERAGE:
            return None
        off_label = str((off_map.get(fid) or {}).get("office") or office_of(xroad_cache, fid) or "")
        area_off = f"{fids_area[fid]}|{off_label}" if off_label else ""
        m_out = [(stratum, mp, mc) for stratum, mp, mc, _g0, _g1 in meas_items]
        earlier_rows = v0.fold(v0.xroad_raw_rows(xroad_cache, fid, v0.EARLIER))
        later_rows = v0.fold(v0.xroad_raw_rows(pdf_rows, fid, LATER, v0.FORMS[:1]))
        by_k = {
            (r["span"], r["member_code"], r["element"], r["damage_type"]): r for r in later_rows
        }
        nat_steel_el: dict[tuple[str, str, str], list[tuple[str, str, str]]] = defaultdict(list)
        w_out: list[int] = []
        c_crack: list[tuple[str, str]] = []
        c_corr: list[tuple[str, str]] = []
        for r in earlier_rows:
            c = by_k.get((r["span"], r["member_code"], r["element"], r["damage_type"]))
            if c is None:
                continue
            g0, g1 = str(r.get("grade") or ""), str(c.get("grade") or "")
            dt = str(r.get("damage_type") or "")
            if g0 in ("b", "c", "d") and g1 in DEGREES and area_off:
                w_out.append(int(DEGREES.index(g1) > DEGREES.index(g0)))
            if dt == CRACKING:
                c_crack.append((g0, g1))
            elif dt == CORROSION:
                c_corr.append((g0, g1))
            if dt in (CORROSION, COATING):
                nat_steel_el[(r["span"], r["member_code"], r["element"])].append((dt, g0, g1))
        c_steel: list[tuple[str, str]] = []
        for ents in nat_steel_el.values():
            ug0, ug1 = unified_steel_grade(ents, 0), unified_steel_grade(ents, 1)
            if ug0 != "a" or ug1 != "a":
                c_steel.append((ug0, ug1))
        return fid, area_off, m_out, w_out, c_crack, c_corr, c_steel

    with ThreadPoolExecutor(max_workers=24) as pool:
        fetched_nat = list(pool.map(_read_nat_bridge, sorted(fids_area)))

    for item in fetched_nat:
        if item is None:
            continue
        fid, area_off, m_out, w_out, c_crack, c_corr, c_steel = item
        nat_meas_all.extend(m_out)
        if area_off:
            nat_meas_by_off[area_off].extend(m_out)
            nat_off_worsening[area_off].extend(w_out)
        if c_crack:
            nat_tr_crack[fid].extend(c_crack)
        if c_corr:
            nat_tr_corr[fid].extend(c_corr)
        if c_steel:
            nat_tr_steel_unified[fid].extend(c_steel)

    n_obs, n_ch, n_cnt = chance_level(nat_meas_all)
    n_excess_pi = (n_obs - n_ch) / max(1.0 - n_ch, 1e-6) if n_cnt else 0.0

    # Office-level relationship in National data: excess carry-over pi_o vs recorded worsening rate
    nat_off_pi_vals, nat_off_worse_vals = [], []
    nat_low_offs, nat_high_offs = set(), set()
    nat_off_pis: dict[str, float] = {}
    for aoff, m_list in nat_meas_by_off.items():
        obs_o, ch_o, cnt_o = chance_level(m_list)
        w_list = nat_off_worsening.get(aoff, [])
        if cnt_o >= 40 and len(w_list) >= 40:
            pi_o = max(0.0, (obs_o - ch_o) / max(1.0 - ch_o, 1e-6))
            nat_off_pis[aoff] = pi_o
            nat_off_pi_vals.append(pi_o)
            nat_off_worse_vals.append(float(np.mean(w_list)))

    if nat_off_pis:
        s_noffs = sorted(nat_off_pis, key=lambda o: nat_off_pis[o])
        n_tertile = max(len(s_noffs) // 3, 1)
        nat_low_offs = set(s_noffs[:n_tertile])
        nat_high_offs = set(s_noffs[-n_tertile:])

    nat_corr_low, nat_corr_high, nat_crack_low, nat_crack_high = (
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
    )
    for fid in nat_tr_corr:
        off_label = str((off_map.get(fid) or {}).get("office") or office_of(xroad_cache, fid) or "")
        aoff = f"{fids_area[fid]}|{off_label}" if off_label else ""
        if aoff in nat_low_offs:
            nat_corr_low[fid].extend(nat_tr_corr[fid])
        elif aoff in nat_high_offs:
            nat_corr_high[fid].extend(nat_tr_corr[fid])
    for fid in nat_tr_crack:
        off_label = str((off_map.get(fid) or {}).get("office") or office_of(xroad_cache, fid) or "")
        aoff = f"{fids_area[fid]}|{off_label}" if off_label else ""
        if aoff in nat_low_offs:
            nat_crack_low[fid].extend(nat_tr_crack[fid])
        elif aoff in nat_high_offs:
            nat_crack_high[fid].extend(nat_tr_crack[fid])

    off_corr_summary = None
    if len(nat_off_pi_vals) >= 8:
        res_sp = spearmanr(nat_off_pi_vals, nat_off_worse_vals)
        off_corr_summary = {
            "offices": len(nat_off_pi_vals),
            "excess_carryover_pi_min_median_max": [
                round(float(np.min(nat_off_pi_vals)), 4),
                round(float(np.median(nat_off_pi_vals)), 4),
                round(float(np.max(nat_off_pi_vals)), 4),
            ],
            "spearman_office_pi_vs_worsening_rate": round(float(res_sp.statistic), 4),
            "p_value": round(float(res_sp.pvalue), 4),
        }

    return {
        "kanto": {
            "excess_measurement_carryover_pi": round(k_excess_pi, 4),
            "observed_repeat": round(k_obs, 4),
            "chance_repeat": round(k_ch, 4),
            "cracking_b_c_to_de": bootstrap_markov_distortion(
                kanto_tr_crack, ("b", "c"), k_excess_pi, n_boot
            ),
            "corrosion_b_c_to_de": bootstrap_markov_distortion(
                kanto_tr_corr, ("b", "c"), k_excess_pi, n_boot
            ),
            "steel_unified_coating_corrosion_to_de": bootstrap_markov_distortion(
                kanto_tr_steel_unified, ("b", "c"), k_excess_pi, n_boot
            ),
            "office_regime_comparison": {
                "low_inertia_offices_mean_pi": (
                    round(float(np.mean([kanto_off_pi[o] for o in low_pi_offs])), 4)
                    if low_pi_offs
                    else None
                ),
                "high_inertia_offices_mean_pi": (
                    round(float(np.mean([kanto_off_pi[o] for o in high_pi_offs])), 4)
                    if high_pi_offs
                    else None
                ),
                "cracking_low_inertia_offices": markov_sojourn_years(
                    [t for v in kanto_tr_crack_low.values() for t in v], ("b", "c")
                ),
                "cracking_high_inertia_offices": markov_sojourn_years(
                    [t for v in kanto_tr_crack_high.values() for t in v], ("b", "c")
                ),
                "corrosion_low_inertia_offices": markov_sojourn_years(
                    [t for v in kanto_tr_corr_low.values() for t in v], ("b", "c")
                ),
                "corrosion_high_inertia_offices": markov_sojourn_years(
                    [t for v in kanto_tr_corr_high.values() for t in v], ("b", "c")
                ),
            },
        },
        "national_9_regions": {
            "excess_measurement_carryover_pi": round(n_excess_pi, 4),
            "observed_repeat": round(n_obs, 4),
            "chance_repeat": round(n_ch, 4),
            "office_carryover_vs_worsening": off_corr_summary,
            "cracking_b_c_to_de": bootstrap_markov_distortion(
                nat_tr_crack, ("b", "c"), n_excess_pi, n_boot
            ),
            "corrosion_b_c_to_de": bootstrap_markov_distortion(
                nat_tr_corr, ("b", "c"), n_excess_pi, n_boot
            ),
            "steel_unified_coating_corrosion_to_de": bootstrap_markov_distortion(
                nat_tr_steel_unified, ("b", "c"), n_excess_pi, n_boot
            ),
            "office_regime_comparison_tertiles": {
                "low_inertia_tertile_offices": len(nat_low_offs),
                "high_inertia_tertile_offices": len(nat_high_offs),
                "low_inertia_mean_pi": (
                    round(float(np.mean([nat_off_pis[o] for o in nat_low_offs])), 4)
                    if nat_low_offs
                    else None
                ),
                "high_inertia_mean_pi": (
                    round(float(np.mean([nat_off_pis[o] for o in nat_high_offs])), 4)
                    if nat_high_offs
                    else None
                ),
                "cracking_low_inertia_tertile": markov_sojourn_years(
                    [t for v in nat_crack_low.values() for t in v], ("b", "c")
                ),
                "cracking_high_inertia_tertile": markov_sojourn_years(
                    [t for v in nat_crack_high.values() for t in v], ("b", "c")
                ),
                "corrosion_low_inertia_tertile": markov_sojourn_years(
                    [t for v in nat_corr_low.values() for t in v], ("b", "c")
                ),
                "corrosion_high_inertia_tertile": markov_sojourn_years(
                    [t for v in nat_corr_high.values() for t in v], ("b", "c")
                ),
            },
            **(
                {
                    "covariate_adjusted_office_carryover_checks": analyse_covariate_adjusted_office_carryover_checks(
                        xroad_cache=xroad_cache,
                        pdf_rows=pdf_rows,
                        registry_paths=registry_paths,
                        offices_json=offices_json,
                        climate_cache=xroad_cache.parent.parent / "derived/inspection_vlm/v1/climate/zips",
                    )
                }
                if (xroad_cache.parent.parent / "derived/inspection_vlm/v1/climate/zips").is_dir()
                else {}
            ),
        },
    }


def analyse_covariate_adjusted_office_carryover_checks(
    xroad_cache: Path,
    pdf_rows: Path,
    registry_paths: Sequence[Path],
    offices_json: Path,
    climate_cache: Path,
) -> dict[str, Any]:
    """Covariate-standardized (G-computation) Markov service-life checks across office carry-over
    regimes and 41-office covariate-adjusted worsening correlations (member class, bridge structure,
    1-km mesh climate normals, and regional bureau fixed effects)."""
    from scipy.optimize import minimize
    from scipy.special import logsumexp

    from cgm_ml.datasets.climate import normals_for

    def _fit_mn(X: np.ndarray, y: np.ndarray, n_classes: int, l2: float = 1.0) -> np.ndarray:
        n, d = X.shape
        Xb = np.hstack([X, np.ones((n, 1))])
        k1 = n_classes - 1

        def loss_grad(w_flat: np.ndarray) -> tuple[float, np.ndarray]:
            W = w_flat.reshape(d + 1, k1)
            logits = np.hstack([Xb @ W, np.zeros((n, 1))])
            lse = logsumexp(logits, axis=1, keepdims=True)
            probs = np.exp(logits - lse)
            nll = -np.sum(logits[np.arange(n), y] - lse[:, 0]) + 0.5 * l2 * np.sum(W[:-1] ** 2)
            y_oh = np.zeros((n, n_classes))
            y_oh[np.arange(n), y] = 1.0
            G = Xb.T @ (probs[:, :k1] - y_oh[:, :k1])
            G[:-1] += l2 * W[:-1]
            return float(nll), G.ravel()

        return minimize(loss_grad, np.zeros((d + 1) * k1), jac=True, method="L-BFGS-B").x.reshape(d + 1, k1)

    def _pred_mn(X: np.ndarray, W: np.ndarray) -> np.ndarray:
        Xb = np.hstack([X, np.ones((X.shape[0], 1))])
        logits = np.hstack([Xb @ W, np.zeros((X.shape[0], 1))])
        logits -= logsumexp(logits, axis=1, keepdims=True)
        return np.exp(logits)

    fids_area: dict[str, str] = {}
    for rp in registry_paths:
        if rp.exists():
            for row in read_jsonl_gz(rp):
                fids_area.setdefault(str(row["bridge"]), str(row["area"]))
    off_map = json.loads(offices_json.read_text(encoding="utf-8")) if offices_json.exists() else {}

    pts: list[tuple[str, float, float]] = []
    for fid in sorted(fids_area):
        try:
            lat_s, lon_s = fid.split(",")
            pts.append((fid, float(lat_s), float(lon_s)))
        except ValueError:
            pass
    clim_map = normals_for(pts, climate_cache)
    n_clim_ok = sum(1 for v in clim_map.values() if v.get("temp_mean") is not None)

    def _read_bridge(fid: str) -> tuple[Any, ...] | None:
        pair_res = registry_key_pairs(xroad_cache, fid, pdf_rows)
        if pair_res is None:
            return None
        cov, meas_items = pair_res
        if cov < MIN_COVERAGE:
            return None
        off_label = str((off_map.get(fid) or {}).get("office") or office_of(xroad_cache, fid) or "")
        area = fids_area[fid]
        area_off = f"{area}|{off_label}" if off_label else ""
        m_out = [(stratum, mp, mc) for stratum, mp, mc, _g0, _g1 in meas_items]
        earlier_rows = v0.fold(v0.xroad_raw_rows(xroad_cache, fid, v0.EARLIER))
        later_rows = v0.fold(v0.xroad_raw_rows(pdf_rows, fid, LATER, v0.FORMS[:1]))
        by_k = {(r["span"], r["member_code"], r["element"], r["damage_type"]): r for r in later_rows}

        spans = {str(r.get("span") or "").split(".")[0].split("-")[0] for r in earlier_rows if r.get("span") is not None}
        el_set = {(r.get("span"), r.get("member_code"), r.get("element")) for r in earlier_rows}
        n_rows = max(len(earlier_rows), 1)
        n_steel = sum(1 for r in earlier_rows if str(r.get("damage_type") or "") in (CORROSION, COATING))
        n_crack = sum(1 for r in earlier_rows if str(r.get("damage_type") or "") == CRACKING)
        n_cde = sum(1 for r in earlier_rows if str(r.get("grade") or "") in ("c", "d", "e"))
        b_struct = {
            "log_elements": math.log1p(len(el_set)),
            "log_spans": math.log1p(len(spans)),
            "steel_share": n_steel / n_rows,
            "crack_share": n_crack / n_rows,
            "init_cde_share": n_cde / n_rows,
        }
        w_rows = []
        crack_rows = []
        for r in earlier_rows:
            c = by_k.get((r["span"], r["member_code"], r["element"], r["damage_type"]))
            if c is None:
                continue
            g0, g1 = str(r.get("grade") or ""), str(c.get("grade") or "")
            dt = str(r.get("damage_type") or "")
            mc_code = str(r.get("member_code") or "UNK")
            if g0 in ("b", "c", "d") and g1 in DEGREES and area_off:
                w_rows.append((dt, mc_code, g0, int(DEGREES.index(g1) > DEGREES.index(g0))))
            if dt == CRACKING and g0 in ("b", "c") and g1 in ("b", "c", "d", "e"):
                if DEGREES.index(g1) >= DEGREES.index(g0):
                    crack_rows.append((mc_code, g0, g1))
        return fid, area, area_off, b_struct, m_out, w_rows, crack_rows

    with ThreadPoolExecutor(max_workers=16) as pool:
        fetched = [x for x in pool.map(_read_bridge, sorted(fids_area)) if x is not None]

    nat_meas_by_off: dict[str, list[Any]] = defaultdict(list)
    nat_off_w: dict[str, list[int]] = defaultdict(list)
    for _fid, _area, aoff, _bs, m_out, w_rows, _cr in fetched:
        if aoff:
            nat_meas_by_off[aoff].extend(m_out)
            nat_off_w[aoff].extend([w for _, _, _, w in w_rows])

    nat_off_pis: dict[str, float] = {}
    for aoff, m_list in nat_meas_by_off.items():
        obs_o, ch_o, cnt_o = chance_level(m_list)
        w_list = nat_off_w.get(aoff, [])
        if cnt_o >= 40 and len(w_list) >= 40:
            nat_off_pis[aoff] = max(0.0, (obs_o - ch_o) / max(1.0 - ch_o, 1e-6))

    s_noffs = sorted(nat_off_pis, key=lambda o: nat_off_pis[o])
    n_tertile = max(len(s_noffs) // 3, 1)
    low_offs = set(s_noffs[:n_tertile])
    high_offs = set(s_noffs[-n_tertile:])

    clim_keys = ("temp_mean", "temp_jan_min", "precip", "snow_depth_max")
    reg_clim_med: dict[tuple[str, str], float] = {}
    for k in clim_keys:
        all_v = [clim_map[fid][k] for fid, *_ in fetched if clim_map.get(fid, {}).get(k) is not None]
        g_med = float(np.median(all_v)) if all_v else 0.0
        for area in {a for _, a, *_ in fetched}:
            av = [clim_map[fid][k] for fid, a, *_ in fetched if a == area and clim_map.get(fid, {}).get(k) is not None]
            reg_clim_med[(area, k)] = float(np.median(av)) if av else g_med

    def get_clim(fid: str, area: str) -> list[float]:
        cm = clim_map.get(fid) or {}
        tm = cm.get("temp_mean") if cm.get("temp_mean") is not None else reg_clim_med[(area, "temp_mean")]
        tj = cm.get("temp_jan_min") if cm.get("temp_jan_min") is not None else reg_clim_med[(area, "temp_jan_min")]
        pr = cm.get("precip") if cm.get("precip") is not None else reg_clim_med[(area, "precip")]
        sn = cm.get("snow_depth_max") if cm.get("snow_depth_max") is not None else reg_clim_med[(area, "snow_depth_max")]
        return [float(tm), float(tj), math.log1p(max(float(pr), 0.0)), math.log1p(max(float(sn), 0.0))]

    all_areas = sorted({a for _, a, *_ in fetched})
    top_members = [
        m for m, _ in Counter(mc for _, _, aoff, _, _, _, cr in fetched if aoff in nat_off_pis for mc, _, _ in cr).most_common(10)
    ]

    def feat_vec(
        area: str, mc: str, b_struct: dict[str, float], fid: str,
        include_region: bool = True, include_struct: bool = True, include_clim: bool = True,
    ) -> list[float]:
        v: list[float] = []
        if include_region:
            v.extend([1.0 if area == a else 0.0 for a in all_areas[:-1]])
        if include_struct:
            v.extend([1.0 if mc == tm else 0.0 for tm in top_members])
            v.extend([
                b_struct["log_elements"], b_struct["log_spans"],
                b_struct["steel_share"], b_struct["crack_share"], b_struct["init_cde_share"],
            ])
        if include_clim:
            v.extend(get_clim(fid, area))
        return v

    cr_items_lh = []
    cr_items_41 = []
    for fid, area, aoff, bs, _, _, cr in fetched:
        if aoff not in nat_off_pis:
            continue
        pi_o = nat_off_pis[aoff]
        for mc, g0, g1 in cr:
            dst = "de" if g1 in ("d", "e") else g1
            rec = (fid, area, aoff, pi_o, mc, bs, g0, dst)
            cr_items_41.append(rec)
            if aoff in low_offs or aoff in high_offs:
                cr_items_lh.append(rec)

    init_lh = [r[6] for r in cr_items_lh]
    dest_lh = [r[7] for r in cr_items_lh]
    high_lh = [1 if r[2] in high_offs else 0 for r in cr_items_lh]

    tertile_specs = [
        ("unadjusted", False, False, False),
        ("structure_adjusted", False, True, False),
        ("climate_1km_adjusted", False, False, True),
        ("structure_and_climate_adjusted", False, True, True),
        ("region_fe_adjusted", True, False, False),
        ("region_structure_climate_adjusted", True, True, True),
    ]
    tertile_results: dict[str, Any] = {}
    for key, ir, ist, icl in tertile_specs:
        cov_mat = (
            np.array([feat_vec(r[1], r[4], r[5], r[0], ir, ist, icl) for r in cr_items_lh], dtype=np.float64)
            if (ir or ist or icl)
            else np.empty((len(cr_items_lh), 0), dtype=np.float64)
        )
        tertile_results[key] = standardized_markov_tertile_years(init_lh, dest_lh, high_lh, cov_mat, l2=1.0)

    cov_full = np.array([feat_vec(r[1], r[4], r[5], r[0], True, True, True) for r in cr_items_lh], dtype=np.float64)
    lh_bridges = sorted({r[0] for r in cr_items_lh})
    b_to_idx = {b: i for i, b in enumerate(lh_bridges)}
    row_b_idx = np.array([b_to_idx[r[0]] for r in cr_items_lh], dtype=np.int64)
    rng = np.random.default_rng(0)
    boot_lo, boot_hi, boot_diff, boot_ratio = [], [], [], []
    for _ in range(500):
        drawn_b = rng.integers(0, len(lh_bridges), size=len(lh_bridges))
        b_mult = np.bincount(drawn_b, minlength=len(lh_bridges)).astype(np.float64)
        rb = standardized_markov_tertile_years(
            init_lh, dest_lh, high_lh, cov_full, l2=1.0, row_weights=b_mult[row_b_idx]
        )
        boot_lo.append(rb["low_carryover"])
        boot_hi.append(rb["high_carryover"])
        boot_diff.append(rb["diff_years"])
        boot_ratio.append(rb["ratio_high_over_low"])
    tertile_results["region_structure_climate_adjusted"]["bridge_bootstrap_500"] = {
        "low_95ci": [round(float(np.quantile(boot_lo, 0.025)), 2), round(float(np.quantile(boot_lo, 0.975)), 2)],
        "high_95ci": [round(float(np.quantile(boot_hi, 0.025)), 2), round(float(np.quantile(boot_hi, 0.975)), 2)],
        "diff_years_95ci": [round(float(np.quantile(boot_diff, 0.025)), 2), round(float(np.quantile(boot_diff, 0.975)), 2)],
        "ratio_95ci": [round(float(np.quantile(boot_ratio, 0.025)), 3), round(float(np.quantile(boot_ratio, 0.975)), 3)],
        "p_one_sided_high_le_low": round(float(np.mean(np.array(boot_diff) <= 0.0)), 4),
    }

    def _fit_continuous_pi_markov(inc_reg: bool, inc_str: bool, inc_cli: bool, pi_lo: float = 0.2265, pi_hi: float = 0.7371) -> dict[str, float]:
        models_p = {0: np.zeros((2, 3)), 1: np.zeros((2, 3))}
        for g0_state in ("b", "c"):
            sub = [r for r in cr_items_41 if r[6] == g0_state]
            X_cov = (
                np.array([feat_vec(r[1], r[4], r[5], r[0], inc_reg, inc_str, inc_cli) for r in sub], dtype=np.float64)
                if (inc_reg or inc_str or inc_cli)
                else np.empty((len(sub), 0), dtype=np.float64)
            )
            if X_cov.shape[1] > 0:
                sd = np.std(X_cov, axis=0)
                sd[sd == 0] = 1.0
                X_cov = (X_cov - np.mean(X_cov, axis=0)) / sd
            P = np.array([[r[3]] for r in sub], dtype=np.float64)
            X = np.hstack([P, X_cov]) if X_cov.shape[1] > 0 else P
            if g0_state == "b":
                ym = {"b": 0, "c": 1, "de": 2}
                W = _fit_mn(X, np.array([ym[r[7]] for r in sub]), 3, l2=1.0)
                for idx_p, p_val in ((0, pi_lo), (1, pi_hi)):
                    Xh = X.copy()
                    Xh[:, 0] = p_val
                    models_p[idx_p][0, :] = _pred_mn(Xh, W).mean(axis=0)
            else:
                ym = {"c": 0, "de": 1}
                W = _fit_mn(X, np.array([ym[r[7]] for r in sub]), 2, l2=1.0)
                for idx_p, p_val in ((0, pi_lo), (1, pi_hi)):
                    Xh = X.copy()
                    Xh[:, 0] = p_val
                    pr = _pred_mn(Xh, W).mean(axis=0)
                    models_p[idx_p][1, 1] = pr[0]
                    models_p[idx_p][1, 2] = pr[1]
        yrs_lo = float(np.linalg.inv(np.eye(2) - models_p[0][:, :2]).sum(axis=1)[0] * 5.0)
        yrs_hi = float(np.linalg.inv(np.eye(2) - models_p[1][:, :2]).sum(axis=1)[0] * 5.0)
        return {"low_pi_years": round(yrs_lo, 2), "high_pi_years": round(yrs_hi, 2), "ratio": round(yrs_hi / yrs_lo, 3)}

    cont_results = {
        key: _fit_continuous_pi_markov(ir, ist, icl)
        for key, ir, ist, icl in (
            ("unadjusted", False, False, False),
            ("structure_and_climate_adjusted", False, True, True),
            ("region_structure_climate_adjusted", True, True, True),
        )
    }

    wr_low, wr_high = set(), set()
    by_reg_off: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for aoff, pi_v in nat_off_pis.items():
        by_reg_off[aoff.split("|")[0]].append((pi_v, aoff))
    for _reg, lst in by_reg_off.items():
        if len(lst) >= 2:
            lst.sort()
            mid = len(lst) // 2
            wr_low.update(ao for _, ao in lst[:mid])
            wr_high.update(ao for _, ao in lst[-mid:])
    wr_low_tr = [(g0, g1) for _, _, aoff, _, _, _, cr in fetched if aoff in wr_low for _, g0, g1 in cr]
    wr_high_tr = [(g0, g1) for _, _, aoff, _, _, _, cr in fetched if aoff in wr_high for _, g0, g1 in cr]
    wr_lo_y = markov_sojourn_years(wr_low_tr, ("b", "c"))["mean_years_to_severe_from_each_state"]["b"]
    wr_hi_y = markov_sojourn_years(wr_high_tr, ("b", "c"))["mean_years_to_severe_from_each_state"]["b"]

    all_w_items = [
        (fid, area, aoff, nat_off_pis[aoff], dt, mc, g0, bs, w)
        for fid, area, aoff, bs, _, w_rows, _ in fetched
        if aoff in nat_off_pis
        for dt, mc, g0, w in w_rows
    ]
    top_dt = [d for d, _ in Counter(r[4] for r in all_w_items).most_common(12)]
    top_mc_all = [m for m, _ in Counter(r[5] for r in all_w_items).most_common(12)]
    yw = np.array([r[8] for r in all_w_items], dtype=np.int64)
    Xw_np = np.asarray(
        [
            [1.0 if area == a else 0.0 for a in all_areas[:-1]]
            + [1.0 if dt == d else 0.0 for d in top_dt]
            + [1.0 if g0 == g else 0.0 for g in ("c", "d")]
            + [1.0 if mc == m else 0.0 for m in top_mc_all]
            + [bs["log_elements"], bs["log_spans"], bs["steel_share"], bs["crack_share"], bs["init_cde_share"]]
            + get_clim(fid, area)
            for fid, area, _aoff, _pi_o, dt, mc, g0, bs, _w in all_w_items
        ],
        dtype=np.float64,
    )
    sd_w = np.std(Xw_np, axis=0)
    sd_w[sd_w == 0] = 1.0
    Xw_np = (Xw_np - np.mean(Xw_np, axis=0)) / sd_w
    W_base = _fit_mn(Xw_np, 1 - yw, 2, l2=1.0)
    p_hat = _pred_mn(Xw_np, W_base)[:, 0]
    off_obs: dict[str, list[float]] = defaultdict(list)
    off_exp: dict[str, list[float]] = defaultdict(list)
    for (_fid, _area, aoff, *_), y_i, p_i in zip(all_w_items, yw, p_hat):
        off_obs[aoff].append(float(y_i))
        off_exp[aoff].append(float(p_i))
    offs41 = sorted(nat_off_pis)
    pis41 = [nat_off_pis[o] for o in offs41]
    oe_diff = [float(np.mean(off_obs[o]) - np.mean(off_exp[o])) for o in offs41]
    oe_ratio = [float((np.sum(off_obs[o]) + 0.5) / (np.sum(off_exp[o]) + 0.5)) for o in offs41]
    sp_diff = spearmanr(pis41, oe_diff)
    sp_rat = spearmanr(pis41, oe_ratio)

    return {
        "bridges_scored": len(fetched),
        "climate_1km_matched_bridges": n_clim_ok,
        "offices_41_cracking_transitions": len(cr_items_41),
        "tertiles_26_offices_cracking_transitions": len(cr_items_lh),
        "tertile_standardized_markov_years_b_to_de": tertile_results,
        "continuous_41office_standardized_markov_years_b_to_de": cont_results,
        "within_region_balanced_split_markov_years_b_to_de": {
            "low_offices": len(wr_low),
            "high_offices": len(wr_high),
            "low_carryover_years": round(wr_lo_y, 2),
            "high_carryover_years": round(wr_hi_y, 2),
            "ratio_high_over_low": round(wr_hi_y / wr_lo_y, 3),
        },
        "all_defect_41office_covariate_adjusted_worsening": {
            "keys": len(all_w_items),
            "spearman_pi_vs_obs_minus_exp": round(float(sp_diff.statistic), 4),
            "p_obs_minus_exp": round(float(sp_diff.pvalue), 4),
            "spearman_pi_vs_obs_over_exp": round(float(sp_rat.statistic), 4),
            "p_obs_over_exp": round(float(sp_rat.pvalue), 4),
        },
    }


# ---------------------------------------------------------------------------
# 4. Bridge-Level Soundness (I/II vs III) & National Inspection Triage Impact
# ---------------------------------------------------------------------------


def analyse_bridge_soundness_discordance(
    label: str,
    config_path: Path,
    pairs_dir: Path,
) -> dict[str, Any]:
    """Compare bridge-level statutory Soundness (I/II vs III/IV) against frozen VLM (E7) visual
    severity across audited bridges in Kanto and Chubu."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = (config_path.parent / config["root"]).resolve()
    rater = load_rater(config["raters"]["E7"], root)
    cross = list(read_jsonl_gz(pairs_dir / "cross.jsonl.gz"))

    by_bridge: dict[str, dict[str, Any]] = {}
    for r in cross:
        diag = str(r.get("diagnosis") or "").strip()
        if diag not in ("Ⅰ", "Ⅱ", "Ⅲ", "Ⅳ", "I", "II", "III", "IV"):
            continue
        norm_diag = {"Ⅰ": "I", "Ⅱ": "II", "Ⅲ": "III", "Ⅳ": "IV"}.get(diag, diag)
        sev = rater.severity(first_current(r), r["damage_type"])
        if np.isnan(sev):
            continue
        b = str(r["bridge"])
        inf = by_bridge.setdefault(
            b,
            {
                "diagnosis": norm_diag,
                "office": str(r.get("office") or ""),
                "unit": str(r.get("unit") or ""),
                "vlm_severities": [],
                "recorded_severe_count": 0,
            },
        )
        inf["vlm_severities"].append(float(sev))
        g1 = str(r.get("g1") or "")
        if g1 and is_severe(r["damage_type"], g1):
            inf["recorded_severe_count"] += 1

    if not by_bridge:
        return {"skipped": f"no bridges with diagnosis in {label}"}

    bridges = sorted(by_bridge)
    diag_counts = Counter(by_bridge[b]["diagnosis"] for b in bridges)
    top3_vlm = np.array(
        [
            float(np.mean(sorted(by_bridge[b]["vlm_severities"], reverse=True)[:3]))
            for b in bridges
        ]
    )
    high_photo_cnt = np.array(
        [sum(s >= 0.75 for s in by_bridge[b]["vlm_severities"]) for b in bridges], dtype=float
    )
    is_iii = np.array([by_bridge[b]["diagnosis"] in ("III", "IV") for b in bridges], dtype=bool)
    is_ii = np.array([by_bridge[b]["diagnosis"] == "II" for b in bridges], dtype=bool)
    is_i_or_ii = ~is_iii

    auc_top3 = simple_auroc(top3_vlm, is_iii, is_i_or_ii)
    auc_cnt = simple_auroc(high_photo_cnt, is_iii, is_i_or_ii)

    # Discordance: share of Soundness II bridges whose VLM visual severity exceeds the median of
    # Soundness III bridges ("visually severe yet graded Soundness II")
    med_iii_top3 = float(np.median(top3_vlm[is_iii])) if is_iii.any() else math.nan
    ii_exceeding_iii_median = (
        round(float(np.mean(top3_vlm[is_ii] >= med_iii_top3)), 4)
        if is_ii.any() and is_iii.any()
        else None
    )

    # Office variation in Soundness III assignment at matched high visual severity (top3_vlm >= 0.65)
    high_vis = top3_vlm >= 0.65
    off_iii_rates = []
    by_off: dict[str, list[bool]] = defaultdict(list)
    for b, hv, iii in zip(bridges, high_vis, is_iii, strict=True):
        if hv:
            by_off[by_bridge[b]["office"]].append(bool(iii))
    for vals in by_off.values():
        if len(vals) >= 10:
            off_iii_rates.append(round(float(np.mean(vals)), 4))

    return {
        "bridges": len(bridges),
        "diagnosis_distribution": dict(sorted(diag_counts.items())),
        "auroc_vlm_top3_severity_for_soundness_III": round(auc_top3, 4),
        "auroc_vlm_severe_photo_count_for_soundness_III": round(auc_cnt, 4),
        "median_top3_vlm_severity_in_III": round(med_iii_top3, 4) if is_iii.any() else None,
        "median_top3_vlm_severity_in_II": (
            round(float(np.median(top3_vlm[is_ii])), 4) if is_ii.any() else None
        ),
        "share_of_soundness_II_exceeding_III_median_visual_severity": ii_exceeding_iii_median,
        "office_soundness_III_rates_among_high_visual_severity_bridges": sorted(off_iii_rates),
    }


def analyse_national_triage_simulation(
    xroad_cache: Path,
    pdf_rows: Path,
    registry_paths: Sequence[Path],
    offices_json: Path,
) -> dict[str, Any]:
    """Simulate a 5-year -> 10-year extended inspection interval policy on the 774+ scored National
    Registry bridges: rank bridges by predicted bridge-level worsening probability under Naive
    Stationary Table vs Contextual GBDT vs Inertia-Debiased Score, and check actual FY2024 severe
    d/e worsening outcomes."""
    # Collect earliest deposited p_table and p_record per key across v0, v0.1, v0.1b
    forecasts_by_bridge: dict[str, dict[tuple[str, ...], dict[str, Any]]] = defaultdict(dict)
    area_of_bridge: dict[str, str] = {}
    for rp in registry_paths:
        if not rp.exists():
            continue
        for row in read_jsonl_gz(rp):
            if row.get("outcome") not in (None, "worse"):
                continue
            if "p_table" not in row and "table" not in row:
                continue
            fid = str(row["bridge"])
            area_of_bridge[fid] = str(row.get("area") or "")
            k = (
                str(row.get("span") or ""),
                str(row.get("member_code") or ""),
                str(row.get("element") or ""),
                str(row.get("damage_type") or ""),
            )
            if k not in forecasts_by_bridge[fid]:
                forecasts_by_bridge[fid][k] = {
                    "g0": str(
                        row.get("grade_2019")
                        or row.get("earlier_grade")
                        or row.get("grade")
                        or ""
                    ),
                    "p_table": float(
                        row["p_table"]
                        if row.get("p_table") is not None
                        else (row.get("table") or 0.0)
                    ),
                    "p_record": float(
                        row["p_record"]
                        if row.get("p_record") is not None
                        else (row.get("record") or row.get("p_table") or 0.0)
                    ),
                }

    off_map = json.loads(offices_json.read_text(encoding="utf-8")) if offices_json.exists() else {}

    # Estimate office excess measurement carry-over pi_o to de-bias apparent hazard
    off_meas: dict[str, list[tuple[str, Any, Any]]] = defaultdict(list)
    bridge_outcomes: dict[str, dict[str, Any]] = {}
    def _triage_one(item: tuple[str, dict[tuple[str, ...], dict[str, Any]]]) -> tuple[str, str, list[tuple[str, Any, Any]], dict[str, Any] | None] | None:
        fid, fmap = item
        pair_res = registry_key_pairs(xroad_cache, fid, pdf_rows)
        if pair_res is None or pair_res[0] < MIN_COVERAGE:
            return None
        off = str((off_map.get(fid) or {}).get("office") or office_of(xroad_cache, fid) or "")
        aoff = f"{area_of_bridge.get(fid, '')}|{off}"
        m_items = [(s, mp, mc) for s, mp, mc, _, _ in pair_res[1]]

        later_rows = v0.fold(v0.xroad_raw_rows(pdf_rows, fid, LATER, v0.FORMS[:1]))
        by_k = {
            (r["span"], r["member_code"], r["element"], r["damage_type"]): r for r in later_rows
        }
        any_worse = 0
        any_severe_worse = 0
        matched_p_table, matched_p_rec = [], []
        for k, fc in fmap.items():
            c = by_k.get(k)
            if c is None:
                continue
            g0, g1 = fc["g0"], str(c.get("grade") or "")
            if g0 not in ("b", "c", "d") or g1 not in DEGREES:
                continue
            matched_p_table.append(fc["p_table"])
            matched_p_rec.append(fc["p_record"])
            if DEGREES.index(g1) > DEGREES.index(g0):
                any_worse += 1
                if g1 in ("d", "e"):
                    any_severe_worse += 1
        b_out = None
        if len(matched_p_table) >= 5:
            pt = np.clip(np.array(matched_p_table), 1e-4, 0.999)
            pr = np.clip(np.array(matched_p_rec), 1e-4, 0.999)
            b_out = {
                "aoff": aoff,
                "area": area_of_bridge.get(fid, ""),
                "n_keys": len(matched_p_table),
                "mean_p_table": float(pt.mean()),
                "mean_p_record": float(pr.mean()),
                "prob_any_table": float(1.0 - np.prod(1.0 - pt)),
                "prob_any_record": float(1.0 - np.prod(1.0 - pr)),
                "actual_worsened_count": any_worse,
                "actual_severe_worsened_count": any_severe_worse,
                "actual_any_severe_worsened": any_severe_worse > 0,
            }
        return fid, aoff, m_items, b_out

    with ThreadPoolExecutor(max_workers=24) as pool:
        triage_fetched = list(pool.map(_triage_one, sorted(forecasts_by_bridge.items())))

    for res_t in triage_fetched:
        if res_t is None:
            continue
        fid, aoff, m_items, b_out = res_t
        off_meas[aoff].extend(m_items)
        if b_out is not None:
            bridge_outcomes[fid] = b_out

    if len(bridge_outcomes) < 30:
        return {"skipped": f"only {len(bridge_outcomes)} scored bridges"}

    # Office excess carry-over pi_o
    off_pi: dict[str, float] = {}
    all_m = [it for v in off_meas.values() for it in v]
    g_obs, g_ch, _ = chance_level(all_m)
    global_pi = max(0.0, (g_obs - g_ch) / max(1.0 - g_ch, 1e-6))
    for aoff, items in off_meas.items():
        obs_o, ch_o, n_o = chance_level(items)
        if n_o >= 30:
            off_pi[aoff] = min(0.85, max(0.0, (obs_o - ch_o) / max(1.0 - ch_o, 1e-6)))

    fids = sorted(bridge_outcomes)
    score_table = np.array([bridge_outcomes[f]["mean_p_table"] for f in fids])
    score_record = np.array([bridge_outcomes[f]["mean_p_record"] for f in fids])
    # Inertia-adjusted physical hazard score: bridges in high-carry-over offices had suppressed
    # historical recording, whereas true physical hazard scales by 1 / (1 - pi_o)
    pi_vec = np.array([off_pi.get(bridge_outcomes[f]["aoff"], global_pi) for f in fids])
    score_debiased = score_record / np.maximum(1.0 - pi_vec, 0.15)

    sev_worse = np.array([bridge_outcomes[f]["actual_any_severe_worsened"] for f in fids], dtype=bool)

    # Policy simulation: defer lowest-risk 50% of bridges from 5-year to 10-year cycle.
    # How many bridges change eligibility ("defer" <-> "inspect at 5 yr") between Naive Table,
    # Contextual Record, and Inertia-Debiased Contextual Record?
    med_table = float(np.median(score_table))
    med_rec = float(np.median(score_record))
    med_deb = float(np.median(score_debiased))

    defer_table = score_table < med_table
    defer_rec = score_record < med_rec
    defer_deb = score_debiased < med_deb

    return {
        "scored_bridges": len(fids),
        "bridges_with_recorded_severe_de_worsening": int(sev_worse.sum()),
        "bridge_auroc_for_recorded_severe_worsening": {
            "naive_table_mean": round(simple_auroc(score_table, sev_worse, ~sev_worse), 4),
            "contextual_record_mean": round(simple_auroc(score_record, sev_worse, ~sev_worse), 4),
        },
        "defer_lowest_50pct_policy_reclassification": {
            "share_reclassified_table_vs_contextual": round(
                float(np.mean(defer_table != defer_rec)), 4
            ),
            "share_reclassified_contextual_vs_inertia_debiased": round(
                float(np.mean(defer_rec != defer_deb)), 4
            ),
            "share_reclassified_naive_table_vs_inertia_debiased": round(
                float(np.mean(defer_table != defer_deb)), 4
            ),
            "false_deferral_recorded_severe_share_naive_table": round(
                float(sev_worse[defer_table].sum() / max(sev_worse.sum(), 1)), 4
            ),
            "false_deferral_recorded_severe_share_contextual": round(
                float(sev_worse[defer_rec].sum() / max(sev_worse.sum(), 1)), 4
            ),
        },
    }


def _safe_corr(fn: Any, a: Sequence[float], b: Sequence[float]) -> tuple[float | None, float | None]:
    if len(a) < 3 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return None, None
    res = fn(a, b)
    return round(float(res.statistic), 4), round(float(res.pvalue), 5)


def analyse_cross_year_persistence(
    ps24_shares: Mapping[str, Any], ps25_shares: Mapping[str, Any], field: str = "paired"
) -> dict[str, Any]:
    """Evaluate cross-year (FY2024 -> FY2025, zero bridge overlap) persistence of regional
    previous-photograph pairing conventions across pre-existing defects (prior grades b, c, d),
    grade-standardized to the FY2024 national baseline composition, including prior-year baselines,
    exact 9! = 362,880 regional-assignment permutation test, and leave-one-region-out stability."""
    regions = [
        ("北海道", "Hokkaido"),
        ("東北", "Tohoku"),
        ("北陸", "Hokuriku"),
        ("中部", "Chubu"),
        ("近畿", "Kinki"),
        ("中国", "Chugoku"),
        ("四国", "Shikoku"),
        ("九州", "Kyushu"),
        ("沖縄", "Okinawa"),
    ]
    n_reg = len(regions)
    out: dict[str, Any] = {}
    for dtype in ("all", "corrosion", "cracking"):
        s24 = ps24_shares[dtype]
        s25 = ps25_shares[dtype]
        w24 = {
            g: sum(
                s24.get(f"all|{ch}|by_previous_grade", {}).get(g, {}).get("damages", 0)
                for ch in ("worse", "same", "better")
            )
            for g in ("b", "c", "d")
        }
        wtot = sum(w24.values()) or 1
        w24 = {g: v / wtot for g in ("b", "c", "d") for v in [w24[g]]}

        nat_tw24 = 0.0
        for g in ("b", "c", "d"):
            d24_nat_g = {ch: s24.get(f"all|{ch}|by_previous_grade", {}).get(g, {}) for ch in ("worse", "same", "better")}
            n24_nat_g = sum(d24_nat_g[ch].get("damages", 0) for ch in ("worse", "same", "better"))
            if n24_nat_g:
                nat_tw24 += w24[g] * (d24_nat_g["worse"].get("damages", 0) / n24_nat_g)

        reg_d24_list: list[dict[str, dict[str, Any]]] = []
        reg_m24_list: list[dict[str, float]] = []
        reg_d25_list: list[dict[str, dict[str, Any]]] = []
        for r_ja, _r_en in regions:
            rm: dict[str, float] = {}
            for ch in ("worse", "same", "better"):
                c_p = sum(s24.get(f"{r_ja}|{ch}|by_previous_grade", {}).get(g, {}).get(field, 0) for g in ("b", "c", "d"))
                c_d = sum(s24.get(f"{r_ja}|{ch}|by_previous_grade", {}).get(g, {}).get("damages", 0) for g in ("b", "c", "d"))
                rm[ch] = (c_p + 0.5) / (c_d + 1.0)
            reg_m24_list.append(rm)
            reg_d24_list.append({
                g: {ch: s24.get(f"{r_ja}|{ch}|by_previous_grade", {}).get(g, {}) for ch in ("worse", "same", "better")}
                for g in ("b", "c", "d")
            })
            reg_d25_list.append({
                g: {ch: s25.get(f"{r_ja}|{ch}|by_previous_grade", {}).get(g, {}) for ch in ("worse", "same", "better")}
                for g in ("b", "c", "d")
            })

        def ipw_from_ref(i25: int, ref_by_g: Mapping[str, Mapping[str, Any]], prior_m: Mapping[str, float] | None) -> float:
            val = 0.0
            for g in ("b", "c", "d"):
                d25_g = reg_d25_list[i25][g]
                ref_g = ref_by_g[g]
                ests = {}
                for ch in ("worse", "same", "better"):
                    rc = ref_g[ch].get(field, 0)
                    rd = ref_g[ch].get("damages", 0)
                    pr = (rc + 10.0 * prior_m[ch]) / (rd + 10.0) if prior_m is not None else (rc + 0.5) / (rd + 1.0)
                    ests[ch] = d25_g[ch].get(field, 0) / max(pr, 1e-4)
                s_e = sum(ests.values())
                val += w24[g] * (ests["worse"] / s_e if s_e > 0 else 0.0)
            return val

        d24_nat_by_g = {
            g: {ch: s24.get(f"all|{ch}|by_previous_grade", {}).get(g, {}) for ch in ("worse", "same", "better")}
            for g in ("b", "c", "d")
        }

        per_reg: dict[str, Any] = {}
        ps24_v, ps25_v, pw24_v, pw25_v = [], [], [], []
        tw24_v, tw25_v, naive25_v, ipw_nat25_v, ipw_reg25_v = [], [], [], [], []
        tot24_n = tot25_n = tot25_p = 0

        for idx, (_r_ja, r_en) in enumerate(regions):
            ps_24 = ps_25 = pw_24 = pw_25 = tw_24 = tw_25 = naive_num = 0.0
            n24_r = n25_r = p25_r = 0
            for g in ("b", "c", "d"):
                d24 = reg_d24_list[idx][g]
                d25 = reg_d25_list[idx][g]
                n24 = sum(d24[ch].get("damages", 0) for ch in ("worse", "same", "better"))
                n25 = sum(d25[ch].get("damages", 0) for ch in ("worse", "same", "better"))
                p25 = sum(d25[ch].get(field, 0) for ch in ("worse", "same", "better"))
                n24_r += n24
                n25_r += n25
                p25_r += p25
                wg = w24[g]
                ps_24 += wg * (d24["same"].get(field, 0) / d24["same"]["damages"] if d24["same"].get("damages") else 0.0)
                ps_25 += wg * (d25["same"].get(field, 0) / d25["same"]["damages"] if d25["same"].get("damages") else 0.0)
                pw_24 += wg * (d24["worse"].get(field, 0) / d24["worse"]["damages"] if d24["worse"].get("damages") else 0.0)
                pw_25 += wg * (d25["worse"].get(field, 0) / d25["worse"]["damages"] if d25["worse"].get("damages") else 0.0)
                tw_24 += wg * (d24["worse"].get("damages", 0) / n24 if n24 else 0.0)
                tw_25 += wg * (d25["worse"].get("damages", 0) / n25 if n25 else 0.0)
                naive_num += wg * (d25["worse"].get(field, 0) / p25 if p25 else 0.0)

            ipw_nat_num = ipw_from_ref(idx, d24_nat_by_g, None)
            ipw_reg_num = ipw_from_ref(idx, reg_d24_list[idx], reg_m24_list[idx])

            tot24_n += n24_r
            tot25_n += n25_r
            tot25_p += p25_r
            per_reg[r_en] = {
                "fy2024_damages_bcd": n24_r,
                "fy2025_damages_bcd": n25_r,
                f"fy2025_{field}_bcd": p25_r,
                "pair_prob_unchanged_fy2024": round(ps_24, 4),
                "pair_prob_unchanged_fy2025": round(ps_25, 4),
                "pair_prob_worsened_fy2024": round(pw_24, 4),
                "pair_prob_worsened_fy2025": round(pw_25, 4),
                "standardized_worsening_fy2024": round(tw_24, 4),
                "standardized_worsening_fy2025": round(tw_25, 4),
                "naive_photo_worsening_fy2025": round(naive_num, 4),
                "ipw_fy2024_national_worsening_fy2025": round(ipw_nat_num, 4),
                "ipw_fy2024_regional_worsening_fy2025": round(ipw_reg_num, 4),
            }
            ps24_v.append(ps_24)
            ps25_v.append(ps_25)
            pw24_v.append(pw_24)
            pw25_v.append(pw_25)
            tw24_v.append(tw_24)
            tw25_v.append(tw_25)
            naive25_v.append(naive_num)
            ipw_nat25_v.append(ipw_nat_num)
            ipw_reg25_v.append(ipw_reg_num)

        # Cross-pairing matrix M[i, j]: FY2025 region i calibrated with FY2024 region j's pairing habit
        cross_mat = np.zeros((n_reg, n_reg), dtype=np.float64)
        for i25 in range(n_reg):
            for j24 in range(n_reg):
                cross_mat[i25, j24] = ipw_from_ref(i25, reg_d24_list[j24], reg_m24_list[j24])

        # Exact 9! = 362,880 permutation distribution of Spearman rho
        tw25_arr = np.asarray(tw25_v, dtype=np.float64)
        perm_idx = np.asarray(list(permutations(range(n_reg))), dtype=np.int64)  # (362880, 9)
        perm_vals = cross_mat[np.arange(n_reg)[None, :], perm_idx]  # (362880, 9)
        # Rank along axis=1 (average ranks via argsort-of-argsort when ties absent; use scipy rankdata if needed)
        from scipy.stats import rankdata
        r_true = rankdata(tw25_arr)
        r_true_c = r_true - r_true.mean()
        r_true_norm = float(np.sqrt(np.sum(r_true_c ** 2)))
        r_perm = rankdata(perm_vals, axis=1)
        r_perm_c = r_perm - r_perm.mean(axis=1, keepdims=True)
        r_perm_norm = np.sqrt(np.sum(r_perm_c ** 2, axis=1))
        valid_mask = (r_perm_norm > 0) & (r_true_norm > 0)
        perm_rhos = np.full(len(perm_idx), np.nan, dtype=np.float64)
        perm_rhos[valid_mask] = (r_perm_c[valid_mask] @ r_true_c) / (r_perm_norm[valid_mask] * r_true_norm)

        top3_true = set(np.argsort(tw25_v)[-3:])
        u_rho, u_p = _safe_corr(spearmanr, ps24_v, ps25_v)
        u_r, _ = _safe_corr(pearsonr, ps24_v, ps25_v)
        w_rho, w_p = _safe_corr(spearmanr, pw24_v, pw25_v)
        r_ph, _ = _safe_corr(spearmanr, tw25_v, naive25_v)
        r_nat, _ = _safe_corr(spearmanr, tw25_v, ipw_nat25_v)
        r_prior_reg, p_prior_reg = _safe_corr(spearmanr, tw25_v, tw24_v)
        r_reg, p_reg = _safe_corr(spearmanr, tw25_v, ipw_reg25_v)

        perm_valid = perm_rhos[np.isfinite(perm_rhos)]
        obs_r_exact = float(perm_rhos[0]) if len(perm_rhos) else math.nan  # identity permutation is index 0
        perm_ge = int(np.sum(perm_valid >= obs_r_exact - 1e-12)) if len(perm_valid) and math.isfinite(obs_r_exact) else None
        perm_p = round(perm_ge / len(perm_valid), 5) if perm_ge is not None and len(perm_valid) else None
        perm_med = round(float(np.median(perm_valid)), 4) if len(perm_valid) else None

        loro_rhos = []
        for drop_idx in range(n_reg):
            sub_t = [tw25_v[k] for k in range(n_reg) if k != drop_idx]
            sub_e = [ipw_reg25_v[k] for k in range(n_reg) if k != drop_idx]
            sr, _ = _safe_corr(spearmanr, sub_t, sub_e)
            if sr is not None:
                loro_rhos.append(sr)

        out[dtype] = {
            "fy2024_damages_bcd": tot24_n,
            "fy2025_damages_bcd": tot25_n,
            f"fy2025_{field}_bcd": tot25_p,
            "unchanged_pair_persistence_spearman": u_rho,
            "unchanged_pair_persistence_p": u_p,
            "unchanged_pair_persistence_pearson": u_r,
            "worsened_pair_persistence_spearman": w_rho,
            "worsened_pair_persistence_p": w_p,
            "fy2025_rank_spearman_photo_only": r_ph,
            "fy2025_mae_pt_photo_only": round(float(100 * np.mean(np.abs(tw25_arr - np.array(naive25_v)))), 2),
            "fy2025_top3_match_photo_only": len(top3_true & set(np.argsort(naive25_v)[-3:])),
            "fy2025_rank_spearman_fy24_national_ipw": r_nat,
            "fy2025_mae_pt_fy24_national_ipw": round(float(100 * np.mean(np.abs(tw25_arr - np.array(ipw_nat25_v)))), 2),
            "fy2025_top3_match_fy24_national_ipw": len(top3_true & set(np.argsort(ipw_nat25_v)[-3:])),
            "fy2025_rank_spearman_fy24_prior_regional_rate": r_prior_reg,
            "fy2025_rank_p_fy24_prior_regional_rate": p_prior_reg,
            "fy2025_mae_pt_fy24_prior_regional_rate": round(float(100 * np.mean(np.abs(tw25_arr - np.array(tw24_v)))), 2),
            "fy2025_top3_match_fy24_prior_regional_rate": len(top3_true & set(np.argsort(tw24_v)[-3:])),
            "fy2025_mae_pt_fy24_prior_national_mean": round(float(100 * np.mean(np.abs(tw25_arr - nat_tw24))), 2),
            "fy2025_rank_spearman_fy24_regional_ipw": r_reg,
            "fy2025_rank_p_fy24_regional_ipw": p_reg,
            "fy2025_mae_pt_fy24_regional_ipw": round(float(100 * np.mean(np.abs(tw25_arr - np.array(ipw_reg25_v)))), 2),
            "fy2025_top3_match_fy24_regional_ipw": len(top3_true & set(np.argsort(ipw_reg25_v)[-3:])),
            "regional_assignment_perm_total": int(len(perm_valid)),
            "regional_assignment_perm_ge_count": perm_ge,
            "regional_assignment_perm_exact_p": perm_p,
            "regional_assignment_perm_median_spearman": perm_med,
            "leave_one_region_out_spearman_min": min(loro_rhos) if loro_rhos else None,
            "leave_one_region_out_spearman_max": max(loro_rhos) if loro_rhos else None,
            "by_region": per_reg,
        }
    return out


def analyse_national_office_cross_year_persistence(
    office_doc: Mapping[str, Any],
    field: str = "paired",
    min_same: int = 20,
    min_paired_fy25: int = 10,
    n_perm: int = 10000,
    n_boot: int = 5000,
) -> dict[str, Any]:
    """Cross-year (FY2024 -> FY2025, zero bridge overlap) persistence of recording conventions
    across individual national highway offices, with office-cluster bootstrap 95% intervals,
    within-region office-label permutation tests, leave-one-office-out stability, and breakdowns
    by damage type and initial grade."""
    offices = list(office_doc.get("offices") or [])

    def eval_slice(dtype: str, grades: tuple[str, ...], req_same: int, req_p25: int) -> dict[str, Any]:
        # Global and regional FY2024 marginal pairing probabilities for empirical-Bayes shrinkage
        nat_m24: dict[str, float] = {}
        reg_c24: dict[str, dict[str, int]] = defaultdict(lambda: {"worse": 0, "same": 0, "better": 0})
        reg_d24: dict[str, dict[str, int]] = defaultdict(lambda: {"worse": 0, "same": 0, "better": 0})
        for ch in ("worse", "same", "better"):
            cp = 0
            cd = 0
            for r in offices:
                rg = str(r["region"])
                c_r = sum(r.get("fy2024", {}).get(dtype, {}).get(ch, {}).get(g, {}).get(field, 0) for g in grades)
                d_r = sum(r.get("fy2024", {}).get(dtype, {}).get(ch, {}).get(g, {}).get("damages", 0) for g in grades)
                cp += c_r
                cd += d_r
                reg_c24[rg][ch] += c_r
                reg_d24[rg][ch] += d_r
            nat_m24[ch] = (cp + 0.5) / (cd + 1.0)

        all_reg_names = sorted(reg_d24.keys())
        reg_probs24_all: dict[str, dict[str, float]] = {
            rg: {
                ch: (reg_c24[rg][ch] + 10.0 * nat_m24[ch]) / (reg_d24[rg][ch] + 10.0)
                for ch in ("worse", "same", "better")
            }
            for rg in all_reg_names
        }

        rows_e = []
        b24_sum = b25_sum = t25_sum = p25_sum = 0
        for r in offices:
            d24 = r.get("fy2024", {}).get(dtype, {})
            d25 = r.get("fy2025", {}).get(dtype, {})
            s24_d = sum(d24.get("same", {}).get(g, {}).get("damages", 0) for g in grades)
            s25_d = sum(d25.get("same", {}).get(g, {}).get("damages", 0) for g in grades)
            p25_tot = sum(
                d25.get(ch, {}).get(g, {}).get(field, 0)
                for ch in ("worse", "same", "better")
                for g in grades
            )
            if s24_d < req_same or s25_d < req_same or p25_tot < req_p25:
                continue
            rg = str(r["region"])
            b24_sum += int(r.get("fy2024_bridges_bcd", 0))
            b25_sum += int(r.get("fy2025_bridges_bcd", 0))
            s24_p = sum(d24.get("same", {}).get(g, {}).get(field, 0) for g in grades)
            s25_p = sum(d25.get("same", {}).get(g, {}).get(field, 0) for g in grades)
            t24_d = sum(d24.get(ch, {}).get(g, {}).get("damages", 0) for ch in ("worse", "same", "better") for g in grades)
            t25_d = sum(d25.get(ch, {}).get(g, {}).get("damages", 0) for ch in ("worse", "same", "better") for g in grades)
            t25_sum += t25_d
            p25_sum += p25_tot
            w24_d = sum(d24.get("worse", {}).get(g, {}).get("damages", 0) for g in grades)
            w25_d = sum(d25.get("worse", {}).get(g, {}).get("damages", 0) for g in grades)
            w25_p = sum(d25.get("worse", {}).get(g, {}).get(field, 0) for g in grades)

            probs24 = {}
            loo_reg_probs24 = {}
            p25_by_ch = {}
            for ch in ("worse", "same", "better"):
                rc = sum(d24.get(ch, {}).get(g, {}).get(field, 0) for g in grades)
                rd = sum(d24.get(ch, {}).get(g, {}).get("damages", 0) for g in grades)
                probs24[ch] = (rc + 10.0 * nat_m24[ch]) / (rd + 10.0)
                loo_c = max(reg_c24[rg][ch] - rc, 0)
                loo_d = max(reg_d24[rg][ch] - rd, 0)
                loo_reg_probs24[ch] = (loo_c + 10.0 * nat_m24[ch]) / (loo_d + 10.0)
                p25_by_ch[ch] = sum(d25.get(ch, {}).get(g, {}).get(field, 0) for g in grades)

            def _ipw_est(pr_map: Mapping[str, float]) -> float:
                es = {ch: p25_by_ch[ch] / max(pr_map[ch], 1e-4) for ch in ("worse", "same", "better")}
                tot_es = sum(es.values())
                return es["worse"] / tot_es if tot_es > 0 else 0.0

            ipw_w = _ipw_est(probs24)
            ipw_reg_w = _ipw_est(reg_probs24_all[rg])
            ipw_loo_reg_w = _ipw_est(loo_reg_probs24)
            rows_e.append({
                "region": rg,
                "u24": s24_p / s24_d,
                "u25": s25_p / s25_d,
                "tw24": w24_d / t24_d if t24_d else 0.0,
                "tw25": w25_d / t25_d if t25_d else 0.0,
                "nv25": w25_p / p25_tot if p25_tot else 0.0,
                "ipw25": ipw_w,
                "ipw_reg25": ipw_reg_w,
                "ipw_loo_reg25": ipw_loo_reg_w,
                "probs24": probs24,
                "loo_reg_probs24": loo_reg_probs24,
                "p25_by_ch": p25_by_ch,
            })

        n_off = len(rows_e)
        if n_off < 6:
            return {"offices_evaluated": n_off}

        u24 = np.array([x["u24"] for x in rows_e])
        u25 = np.array([x["u25"] for x in rows_e])
        tw24 = np.array([x["tw24"] for x in rows_e])
        tw25 = np.array([x["tw25"] for x in rows_e])
        nv25 = np.array([x["nv25"] for x in rows_e])
        ipw25 = np.array([x["ipw25"] for x in rows_e])
        ipw_reg25 = np.array([x["ipw_reg25"] for x in rows_e])
        ipw_loo_reg25 = np.array([x["ipw_loo_reg25"] for x in rows_e])
        regs = [x["region"] for x in rows_e]

        u_rho, u_p = _safe_corr(spearmanr, u24, u25)
        u_r, _ = _safe_corr(pearsonr, u24, u25)
        tw_rho, tw_p = _safe_corr(spearmanr, tw24, tw25)
        nv_rho, nv_p = _safe_corr(spearmanr, tw25, nv25)
        ipw_rho, ipw_p = _safe_corr(spearmanr, tw25, ipw25)
        reg_ipw_rho, reg_ipw_p = _safe_corr(spearmanr, tw25, ipw_reg25)
        loo_reg_rho, loo_reg_p = _safe_corr(spearmanr, tw25, ipw_loo_reg25)

        # Within-region office-demeaned persistence + within-region office-label permutation test
        reg_idx: dict[str, list[int]] = defaultdict(list)
        for i, rg in enumerate(regs):
            reg_idx[rg].append(i)
        du24 = np.array([u24[i] - float(np.mean(u24[reg_idx[regs[i]]])) for i in range(n_off)])
        du25 = np.array([u25[i] - float(np.mean(u25[reg_idx[regs[i]]])) for i in range(n_off)])
        wr_rho, _ = _safe_corr(spearmanr, du24, du25)

        eval_reg_names = sorted(reg_idx.keys())
        rng = np.random.default_rng(0)
        perm_u_ge = 0
        perm_wr_ge = 0
        perm_ipw_ge = 0
        perm_ipw_wr_ge = 0
        perm_loo_reg_ge = 0
        for _ in range(n_perm):
            # Permute FY2024 office profiles across all offices
            p_all = rng.permutation(n_off)
            r_pa, _ = _safe_corr(spearmanr, u24[p_all], u25)
            if r_pa is not None and u_rho is not None and r_pa >= u_rho - 1e-12:
                perm_u_ge += 1
            ipw_perm = np.zeros(n_off, dtype=np.float64)
            for i25 in range(n_off):
                pr24 = rows_e[int(p_all[i25])]["probs24"]
                p25c = rows_e[i25]["p25_by_ch"]
                es = {ch: p25c[ch] / max(pr24[ch], 1e-4) for ch in ("worse", "same", "better")}
                ipw_perm[i25] = es["worse"] / sum(es.values()) if sum(es.values()) > 0 else 0.0
            r_ip, _ = _safe_corr(spearmanr, tw25, ipw_perm)
            if r_ip is not None and ipw_rho is not None and r_ip >= ipw_rho - 1e-12:
                perm_ipw_ge += 1
            # Within-region office-label permutation (both for pairing persistence and office IPW)
            p_wr = np.arange(n_off)
            for idxs in reg_idx.values():
                if len(idxs) > 1:
                    p_wr[idxs] = rng.permutation(idxs)
            r_w, _ = _safe_corr(spearmanr, du24[p_wr], du25)
            if r_w is not None and wr_rho is not None and r_w >= wr_rho - 1e-12:
                perm_wr_ge += 1
            ipw_wr_perm = np.zeros(n_off, dtype=np.float64)
            for i25 in range(n_off):
                pr24 = rows_e[int(p_wr[i25])]["probs24"]
                p25c = rows_e[i25]["p25_by_ch"]
                es = {ch: p25c[ch] / max(pr24[ch], 1e-4) for ch in ("worse", "same", "better")}
                ipw_wr_perm[i25] = es["worse"] / sum(es.values()) if sum(es.values()) > 0 else 0.0
            r_ip_wr, _ = _safe_corr(spearmanr, tw25, ipw_wr_perm)
            if r_ip_wr is not None and ipw_rho is not None and r_ip_wr >= ipw_rho - 1e-12:
                perm_ipw_wr_ge += 1
            # Regional-habit permutation across regions for leave-one-office-out regional IPW
            shuf_regs = rng.permutation(eval_reg_names)
            reg_map_perm = {orig_r: str(new_r) for orig_r, new_r in zip(eval_reg_names, shuf_regs, strict=True)}
            loo_perm = np.zeros(n_off, dtype=np.float64)
            for i25 in range(n_off):
                mapped_r = reg_map_perm[regs[i25]]
                pr_reg = rows_e[i25]["loo_reg_probs24"] if mapped_r == regs[i25] else reg_probs24_all[mapped_r]
                p25c = rows_e[i25]["p25_by_ch"]
                es = {ch: p25c[ch] / max(pr_reg[ch], 1e-4) for ch in ("worse", "same", "better")}
                loo_perm[i25] = es["worse"] / sum(es.values()) if sum(es.values()) > 0 else 0.0
            r_lp, _ = _safe_corr(spearmanr, tw25, loo_perm)
            if r_lp is not None and loo_reg_rho is not None and r_lp >= loo_reg_rho - 1e-12:
                perm_loo_reg_ge += 1

        # Office-cluster bootstrap 95% intervals
        boot_u, boot_ipw, boot_loo_reg, boot_d_off, boot_d_loo = [], [], [], [], []
        for _ in range(n_boot):
            bi = rng.integers(0, n_off, size=n_off)
            bu, _ = _safe_corr(spearmanr, u24[bi], u25[bi])
            bnv, _ = _safe_corr(spearmanr, tw25[bi], nv25[bi])
            bip, _ = _safe_corr(spearmanr, tw25[bi], ipw25[bi])
            bloo, _ = _safe_corr(spearmanr, tw25[bi], ipw_loo_reg25[bi])
            if bu is not None:
                boot_u.append(bu)
            if bip is not None:
                boot_ipw.append(bip)
            if bloo is not None:
                boot_loo_reg.append(bloo)
            if bip is not None and bnv is not None:
                boot_d_off.append(bip - bnv)
            if bloo is not None and bnv is not None:
                boot_d_loo.append(bloo - bnv)

        # Leave-one-office-out stability
        looo_u, looo_ipw, looo_loo_reg = [], [], []
        for drop_i in range(n_off):
            keep = [k for k in range(n_off) if k != drop_i]
            lu, _ = _safe_corr(spearmanr, u24[keep], u25[keep])
            li, _ = _safe_corr(spearmanr, tw25[keep], ipw25[keep])
            lr, _ = _safe_corr(spearmanr, tw25[keep], ipw_loo_reg25[keep])
            if lu is not None:
                looo_u.append(lu)
            if li is not None:
                looo_ipw.append(li)
            if lr is not None:
                looo_loo_reg.append(lr)

        def _q95(vals: list[float]) -> list[float] | None:
            return [round(float(np.quantile(vals, 0.025)), 4), round(float(np.quantile(vals, 0.975)), 4)] if vals else None

        return {
            "offices_evaluated": n_off,
            "regions_represented": len(reg_idx),
            "offices_by_region": {k: len(reg_idx[k]) for k in sorted(reg_idx)},
            "fy2024_bridges_bcd": b24_sum,
            "fy2025_bridges_bcd": b25_sum,
            "fy2025_damages_bcd_evaluated": t25_sum,
            "fy2025_paired_bcd_evaluated": p25_sum,
            "unchanged_pair_persistence_spearman": u_rho,
            "unchanged_pair_persistence_p": u_p,
            "unchanged_pair_persistence_perm_p": round(perm_u_ge / n_perm, 5),
            "unchanged_pair_persistence_boot_95ci": _q95(boot_u),
            "unchanged_pair_persistence_pearson": u_r,
            "within_region_office_demeaned_spearman": wr_rho,
            "within_region_office_permutation_p": round(perm_wr_ge / n_perm, 5),
            "leave_one_office_out_persistence_range": [min(looo_u), max(looo_u)] if looo_u else None,
            "tabular_worsening_persistence_spearman": tw_rho,
            "tabular_worsening_persistence_p": tw_p,
            "fy2025_office_mae_pt_fy24_prior_office_rate": round(float(100 * np.mean(np.abs(tw25 - tw24))), 2),
            "fy2025_office_rank_spearman_photo_only": nv_rho,
            "fy2025_office_rank_p_photo_only": nv_p,
            "fy2025_office_mae_pt_photo_only": round(float(100 * np.mean(np.abs(tw25 - nv25))), 2),
            "fy2025_office_rank_spearman_fy24_office_ipw": ipw_rho,
            "fy2025_office_rank_p_fy24_office_ipw": ipw_p,
            "fy2025_office_mae_pt_fy24_office_ipw": round(float(100 * np.mean(np.abs(tw25 - ipw25))), 2),
            "fy2025_office_rank_perm_p_fy24_office_ipw": round(perm_ipw_ge / n_perm, 5),
            "fy2025_office_rank_within_region_perm_p_fy24_office_ipw": round(perm_ipw_wr_ge / n_perm, 5),
            "fy2025_office_rank_boot_95ci_fy24_office_ipw": _q95(boot_ipw),
            "fy2025_office_rank_delta_over_photo_fy24_office_ipw": (
                round(ipw_rho - nv_rho, 4) if ipw_rho is not None and nv_rho is not None else None
            ),
            "fy2025_office_rank_delta_over_photo_boot_95ci_fy24_office_ipw": _q95(boot_d_off),
            "leave_one_office_out_ipw_rank_range": [min(looo_ipw), max(looo_ipw)] if looo_ipw else None,
            "fy2025_office_rank_spearman_fy24_regional_ipw": reg_ipw_rho,
            "fy2025_office_rank_p_fy24_regional_ipw": reg_ipw_p,
            "fy2025_office_mae_pt_fy24_regional_ipw": round(float(100 * np.mean(np.abs(tw25 - ipw_reg25))), 2),
            "fy2025_office_rank_spearman_fy24_loo_regional_ipw": loo_reg_rho,
            "fy2025_office_rank_p_fy24_loo_regional_ipw": loo_reg_p,
            "fy2025_office_mae_pt_fy24_loo_regional_ipw": round(float(100 * np.mean(np.abs(tw25 - ipw_loo_reg25))), 2),
            "fy2025_office_rank_perm_p_fy24_loo_regional_ipw": round(perm_loo_reg_ge / n_perm, 5),
            "fy2025_office_rank_boot_95ci_fy24_loo_regional_ipw": _q95(boot_loo_reg),
            "fy2025_office_rank_delta_over_photo_fy24_loo_regional_ipw": (
                round(loo_reg_rho - nv_rho, 4) if loo_reg_rho is not None and nv_rho is not None else None
            ),
            "fy2025_office_rank_delta_over_photo_boot_95ci_fy24_loo_regional_ipw": _q95(boot_d_loo),
            "leave_one_office_out_loo_regional_ipw_rank_range": [min(looo_loo_reg), max(looo_loo_reg)] if looo_loo_reg else None,
        }

    def eval_unified_scale_and_policy(n_sim: int = 10000) -> dict[str, Any]:
        elig = []
        for r in offices:
            d24 = r.get("fy2024", {}).get("all", {})
            d25 = r.get("fy2025", {}).get("all", {})
            s24_d = sum(d24.get("same", {}).get(g, {}).get("damages", 0) for g in ("b", "c", "d"))
            s25_d = sum(d25.get("same", {}).get(g, {}).get("damages", 0) for g in ("b", "c", "d"))
            p25_tot = sum(
                d25.get(ch, {}).get(g, {}).get(field, 0)
                for ch in ("worse", "same", "better")
                for g in ("b", "c", "d")
            )
            if s24_d >= min_same and s25_d >= min_same and p25_tot >= min_paired_fy25:
                elig.append(r)
        n_off = len(elig)
        if n_off < 6:
            return {"offices_evaluated": n_off}

        w24 = {
            g: sum(
                o["fy2024"]["all"].get(ch, {}).get(g, {}).get("damages", 0)
                for o in elig
                for ch in ("worse", "same", "better")
            )
            for g in ("b", "c", "d")
        }
        wtot = sum(w24.values()) or 1
        w24 = {g: w24[g] / wtot for g in ("b", "c", "d")}

        nat_m24_pool = {
            ch: (
                sum(o["fy2024"]["all"].get(ch, {}).get(g, {}).get(field, 0) for o in elig for g in ("b", "c", "d"))
                + 0.5
            )
            / (
                sum(o["fy2024"]["all"].get(ch, {}).get(g, {}).get("damages", 0) for o in elig for g in ("b", "c", "d"))
                + 1.0
            )
            for ch in ("worse", "same", "better")
        }
        nat_m24_g = {
            g: {
                ch: (
                    sum(o["fy2024"]["all"].get(ch, {}).get(g, {}).get(field, 0) for o in elig) + 0.5
                )
                / (
                    sum(o["fy2024"]["all"].get(ch, {}).get(g, {}).get("damages", 0) for o in elig) + 1.0
                )
                for ch in ("worse", "same", "better")
            }
            for g in ("b", "c", "d")
        }

        regs = sorted({str(o["region"]) for o in elig})
        reg_tw_pool, reg_nv_pool, reg_ipw_pool = [], [], []
        reg_tw_std, reg_nv_std, reg_ipw_std = [], [], []
        for rg in regs:
            ro = [o for o in elig if str(o["region"]) == rg]
            t25 = sum(
                o["fy2025"]["all"].get(ch, {}).get(g, {}).get("damages", 0)
                for o in ro for ch in ("worse", "same", "better") for g in ("b", "c", "d")
            )
            w25 = sum(o["fy2025"]["all"].get("worse", {}).get(g, {}).get("damages", 0) for o in ro for g in ("b", "c", "d"))
            p25 = sum(
                o["fy2025"]["all"].get(ch, {}).get(g, {}).get(field, 0)
                for o in ro for ch in ("worse", "same", "better") for g in ("b", "c", "d")
            )
            wp25 = sum(o["fy2025"]["all"].get("worse", {}).get(g, {}).get(field, 0) for o in ro for g in ("b", "c", "d"))
            es = {}
            for ch in ("worse", "same", "better"):
                rc = sum(o["fy2024"]["all"].get(ch, {}).get(g, {}).get(field, 0) for o in ro for g in ("b", "c", "d"))
                rd = sum(o["fy2024"]["all"].get(ch, {}).get(g, {}).get("damages", 0) for o in ro for g in ("b", "c", "d"))
                pr = (rc + 10.0 * nat_m24_pool[ch]) / (rd + 10.0)
                pc = sum(o["fy2025"]["all"].get(ch, {}).get(g, {}).get(field, 0) for o in ro for g in ("b", "c", "d"))
                es[ch] = pc / max(pr, 1e-4)
            reg_tw_pool.append(w25 / t25 if t25 else 0.0)
            reg_nv_pool.append(wp25 / p25 if p25 else 0.0)
            reg_ipw_pool.append(es["worse"] / sum(es.values()) if sum(es.values()) > 0 else 0.0)

            rm_g = {
                ch: (
                    sum(o["fy2024"]["all"].get(ch, {}).get(g, {}).get(field, 0) for o in ro for g in ("b", "c", "d"))
                    + 0.5
                )
                / (
                    sum(o["fy2024"]["all"].get(ch, {}).get(g, {}).get("damages", 0) for o in ro for g in ("b", "c", "d"))
                    + 1.0
                )
                for ch in ("worse", "same", "better")
            }
            tw_s = nv_s = ipw_s = 0.0
            wa_t = wa_n = 0.0
            for g in ("b", "c", "d"):
                n25g = sum(o["fy2025"]["all"].get(ch, {}).get(g, {}).get("damages", 0) for o in ro for ch in ("worse", "same", "better"))
                p25g = sum(o["fy2025"]["all"].get(ch, {}).get(g, {}).get(field, 0) for o in ro for ch in ("worse", "same", "better"))
                if n25g > 0:
                    tw_s += w24[g] * (sum(o["fy2025"]["all"].get("worse", {}).get(g, {}).get("damages", 0) for o in ro) / n25g)
                    wa_t += w24[g]
                if p25g > 0:
                    nv_s += w24[g] * (sum(o["fy2025"]["all"].get("worse", {}).get(g, {}).get(field, 0) for o in ro) / p25g)
                    wa_n += w24[g]
                esg = {}
                for ch in ("worse", "same", "better"):
                    rc = sum(o["fy2024"]["all"].get(ch, {}).get(g, {}).get(field, 0) for o in ro)
                    rd = sum(o["fy2024"]["all"].get(ch, {}).get(g, {}).get("damages", 0) for o in ro)
                    pr = (rc + 10.0 * rm_g[ch]) / (rd + 10.0)
                    pc = sum(o["fy2025"]["all"].get(ch, {}).get(g, {}).get(field, 0) for o in ro)
                    esg[ch] = pc / max(pr, 1e-4)
                if sum(esg.values()) > 0:
                    ipw_s += w24[g] * (esg["worse"] / sum(esg.values()))
            reg_tw_std.append(tw_s / wa_t if wa_t else 0.0)
            reg_nv_std.append(nv_s / wa_n if wa_n else 0.0)
            reg_ipw_std.append(ipw_s / wa_n if wa_n else 0.0)

        off_tw_pool, off_tw24_pool, off_nv_pool, off_ipw_pool, off_loo_pool = [], [], [], [], []
        off_tw_std, off_nv_std, off_ipw_std, off_reg_std, off_loo_std = [], [], [], [], []
        complete_g_mask = []
        tot25_arr, wor25_arr, pair25_arr, wor_pair25_arr, chg_pair25_arr = [], [], [], [], []
        hk_same25 = []
        for o in elig:
            rg = str(o["region"])
            d24 = o["fy2024"]["all"]
            d25 = o["fy2025"]["all"]
            s25_d = sum(d25.get("same", {}).get(g, {}).get("damages", 0) for g in ("b", "c", "d"))
            s25_p = sum(d25.get("same", {}).get(g, {}).get(field, 0) for g in ("b", "c", "d"))
            if rg == "Hokkaido" and s25_d > 0:
                hk_same25.append(s25_p / s25_d)

            t24 = sum(d24.get(ch, {}).get(g, {}).get("damages", 0) for ch in ("worse", "same", "better") for g in ("b", "c", "d"))
            w24_n = sum(d24.get("worse", {}).get(g, {}).get("damages", 0) for g in ("b", "c", "d"))
            t25 = sum(d25.get(ch, {}).get(g, {}).get("damages", 0) for ch in ("worse", "same", "better") for g in ("b", "c", "d"))
            w25_n = sum(d25.get("worse", {}).get(g, {}).get("damages", 0) for g in ("b", "c", "d"))
            p25 = sum(d25.get(ch, {}).get(g, {}).get(field, 0) for ch in ("worse", "same", "better") for g in ("b", "c", "d"))
            wp25 = sum(d25.get("worse", {}).get(g, {}).get(field, 0) for g in ("b", "c", "d"))
            bp25 = sum(d25.get("better", {}).get(g, {}).get(field, 0) for g in ("b", "c", "d"))
            tot25_arr.append(t25)
            wor25_arr.append(w25_n)
            pair25_arr.append(p25)
            wor_pair25_arr.append(wp25)
            chg_pair25_arr.append(wp25 + bp25)
            off_tw_pool.append(w25_n / t25 if t25 else 0.0)
            off_tw24_pool.append(w24_n / t24 if t24 else 0.0)
            off_nv_pool.append(wp25 / p25 if p25 else 0.0)

            es_op, es_lp = {}, {}
            for ch in ("worse", "same", "better"):
                rc = sum(d24.get(ch, {}).get(g, {}).get(field, 0) for g in ("b", "c", "d"))
                rd = sum(d24.get(ch, {}).get(g, {}).get("damages", 0) for g in ("b", "c", "d"))
                pr_o = (rc + 10.0 * nat_m24_pool[ch]) / (rd + 10.0)
                reg_c = sum(
                    x.get("fy2024", {}).get("all", {}).get(ch, {}).get(g, {}).get(field, 0)
                    for x in offices if str(x["region"]) == rg and x["office_id"] != o["office_id"]
                    for g in ("b", "c", "d")
                )
                reg_d = sum(
                    x.get("fy2024", {}).get("all", {}).get(ch, {}).get(g, {}).get("damages", 0)
                    for x in offices if str(x["region"]) == rg and x["office_id"] != o["office_id"]
                    for g in ("b", "c", "d")
                )
                pr_l = (reg_c + 10.0 * nat_m24_pool[ch]) / (reg_d + 10.0)
                pc = sum(d25.get(ch, {}).get(g, {}).get(field, 0) for g in ("b", "c", "d"))
                es_op[ch] = pc / max(pr_o, 1e-4)
                es_lp[ch] = pc / max(pr_l, 1e-4)
            off_ipw_pool.append(es_op["worse"] / sum(es_op.values()) if sum(es_op.values()) > 0 else 0.0)
            off_loo_pool.append(es_lp["worse"] / sum(es_lp.values()) if sum(es_lp.values()) > 0 else 0.0)

            ro_elig = [x for x in elig if str(x["region"]) == rg]
            rm_reg_g = {
                ch: (
                    sum(x["fy2024"]["all"].get(ch, {}).get(g, {}).get(field, 0) for x in ro_elig for g in ("b", "c", "d"))
                    + 0.5
                )
                / (
                    sum(x["fy2024"]["all"].get(ch, {}).get(g, {}).get("damages", 0) for x in ro_elig for g in ("b", "c", "d"))
                    + 1.0
                )
                for ch in ("worse", "same", "better")
            }

            tw_s = nv_s = o_s = r_s = l_s = 0.0
            wa_t = wa_n = 0.0
            n_g_paired = 0
            for g in ("b", "c", "d"):
                n25g = sum(d25.get(ch, {}).get(g, {}).get("damages", 0) for ch in ("worse", "same", "better"))
                p25g = sum(d25.get(ch, {}).get(g, {}).get(field, 0) for ch in ("worse", "same", "better"))
                if n25g > 0:
                    tw_s += w24[g] * (d25.get("worse", {}).get(g, {}).get("damages", 0) / n25g)
                    wa_t += w24[g]
                if p25g > 0:
                    nv_s += w24[g] * (d25.get("worse", {}).get(g, {}).get(field, 0) / p25g)
                    wa_n += w24[g]
                    n_g_paired += 1
                es_og, es_rg, es_lg = {}, {}, {}
                for ch in ("worse", "same", "better"):
                    rc = d24.get(ch, {}).get(g, {}).get(field, 0)
                    rd = d24.get(ch, {}).get(g, {}).get("damages", 0)
                    pr_o = (rc + 10.0 * nat_m24_g[g][ch]) / (rd + 10.0)
                    reg_full_c = sum(x["fy2024"]["all"].get(ch, {}).get(g, {}).get(field, 0) for x in ro_elig)
                    reg_full_d = sum(x["fy2024"]["all"].get(ch, {}).get(g, {}).get("damages", 0) for x in ro_elig)
                    pr_r = (reg_full_c + 10.0 * rm_reg_g[ch]) / (reg_full_d + 10.0)
                    reg_c = sum(
                        x.get("fy2024", {}).get("all", {}).get(ch, {}).get(g, {}).get(field, 0)
                        for x in offices if str(x["region"]) == rg and x["office_id"] != o["office_id"]
                    )
                    reg_d = sum(
                        x.get("fy2024", {}).get("all", {}).get(ch, {}).get(g, {}).get("damages", 0)
                        for x in offices if str(x["region"]) == rg and x["office_id"] != o["office_id"]
                    )
                    pr_l = (reg_c + 10.0 * nat_m24_g[g][ch]) / (reg_d + 10.0)
                    pc = d25.get(ch, {}).get(g, {}).get(field, 0)
                    es_og[ch] = pc / max(pr_o, 1e-4)
                    es_rg[ch] = pc / max(pr_r, 1e-4)
                    es_lg[ch] = pc / max(pr_l, 1e-4)
                if sum(es_og.values()) > 0:
                    o_s += w24[g] * (es_og["worse"] / sum(es_og.values()))
                if sum(es_rg.values()) > 0:
                    r_s += w24[g] * (es_rg["worse"] / sum(es_rg.values()))
                if sum(es_lg.values()) > 0:
                    l_s += w24[g] * (es_lg["worse"] / sum(es_lg.values()))
            complete_g_mask.append(n_g_paired == 3)
            off_tw_std.append(tw_s / wa_t if wa_t else 0.0)
            off_nv_std.append(nv_s / wa_n if wa_n else 0.0)
            off_ipw_std.append(o_s / wa_n if wa_n else 0.0)
            off_reg_std.append(r_s / wa_n if wa_n else 0.0)
            off_loo_std.append(l_s / wa_n if wa_n else 0.0)

        def _topk_match(truth: Sequence[float], pred: Sequence[float], k: int) -> int:
            k_eff = min(k, len(truth))
            return len(set(np.argsort(truth)[-k_eff:]) & set(np.argsort(pred)[-k_eff:]))

        def _waterfill_equal_quotas(caps: np.ndarray, total_budget: int) -> np.ndarray:
            alloc = np.zeros_like(caps)
            target = min(int(total_budget), int(caps.sum()))
            while int(alloc.sum()) < target:
                open_idx = np.flatnonzero(alloc < caps)
                if len(open_idx) == 0:
                    break
                rem_b = target - int(alloc.sum())
                q, r = divmod(rem_b, len(open_idx))
                if q == 0:
                    alloc[open_idx[:r]] += 1
                    break
                step = np.minimum(caps[open_idx] - alloc[open_idx], q)
                alloc[open_idx] += step
            return alloc

        k10 = max(1, int(round(0.10 * n_off)))
        k20 = max(1, int(round(0.20 * n_off)))

        # Equal-budget random photo-retention policy simulation (hypergeometric without replacement)
        from scipy.stats import rankdata
        rng = np.random.default_rng(0)
        tot_np = np.asarray(tot25_arr, dtype=np.int64)
        wor_np = np.asarray(wor25_arr, dtype=np.int64)
        pair_np = np.asarray(pair25_arr, dtype=np.int64)
        wor_pair_np = np.asarray(wor_pair25_arr, dtype=np.int64)
        chg_pair_np = np.asarray(chg_pair25_arr, dtype=np.int64)
        tw_np = np.asarray(off_tw_pool, dtype=np.float64)

        eq_np = _waterfill_equal_quotas(tot_np, int(pair_np.sum()))
        audit_budget = max(int(pair_np.sum() - chg_pair_np.sum()), n_off)
        audit_np = _waterfill_equal_quotas(tot_np, audit_budget)

        r_true = rankdata(tw_np)
        r_true_c = r_true - r_true.mean()
        r_true_n = float(np.sqrt(np.sum(r_true_c ** 2)))
        top10_set = set(np.argsort(tw_np)[-k10:])
        top20_set = set(np.argsort(tw_np)[-k20:])

        def _run_policy_sim(counts_np: np.ndarray, keep_existing_changed: bool = False) -> dict[str, Any]:
            w_drawn = rng.hypergeometric(
                wor_np[None, :], (tot_np - wor_np)[None, :], counts_np[None, :], size=(n_sim, n_off)
            )
            draws = w_drawn / np.maximum(counts_np[None, :], 1)
            r_d = rankdata(draws, axis=1)
            r_dc = r_d - r_d.mean(axis=1, keepdims=True)
            r_dn = np.sqrt(np.sum(r_dc ** 2, axis=1))
            valid = (r_dn > 0) & (r_true_n > 0)
            rhos = np.zeros(n_sim, dtype=np.float64)
            rhos[valid] = (r_dc[valid] @ r_true_c) / (r_dn[valid] * r_true_n)
            maes = 100.0 * np.mean(np.abs(draws - tw_np[None, :]), axis=1)
            # Symmetric random tie-breaking for top-k selection when small offices hit ties (e.g., 0 worsenings)
            jitter = rng.uniform(-1e-12, 1e-12, size=draws.shape)
            ord_idx = np.argsort(draws + jitter, axis=1)
            t10 = [len(top10_set & set(row[-k10:])) for row in ord_idx]
            t20 = [len(top20_set & set(row[-k20:])) for row in ord_idx]
            if keep_existing_changed:
                # Track 1 retains all wor_pair_np paired worsened defects; Track 2 adds newly sampled unpaired worsened defects
                unpaired_wor = np.maximum(wor_np - wor_pair_np, 0)
                # Expected new worsened pairs = w_drawn * (unpaired_wor / max(wor_np, 1))
                w_frac = np.where(wor_np > 0, unpaired_wor / np.maximum(wor_np, 1), 0.0)
                retained_wor = float(wor_pair_np.sum() + np.mean(np.sum(w_drawn * w_frac[None, :], axis=1)))
                total_used = int(chg_pair_np.sum() + counts_np.sum())
            else:
                retained_wor = float(np.mean(np.sum(w_drawn, axis=1)))
                total_used = int(counts_np.sum())
            return {
                "photo_pairs_allocated": total_used,
                "audit_photo_pairs": int(counts_np.sum()),
                "mean_spearman": round(float(np.mean(rhos)), 4),
                "q95_spearman": [round(float(np.quantile(rhos, 0.025)), 4), round(float(np.quantile(rhos, 0.975)), 4)],
                "mean_mae_pt": round(float(np.mean(maes)), 2),
                f"mean_top{k10}_match": round(float(np.mean(t10)), 2),
                f"mean_top{k20}_match": round(float(np.mean(t20)), 2),
                "mean_retained_worsened_pairs": round(retained_wor, 1),
            }

        hk_low = [x for x in hk_same25 if x < 0.10]
        hk_high = [x for x in hk_same25 if x > 0.50]
        cg_idx = [i for i, ok in enumerate(complete_g_mask) if ok]

        return {
            "unified_cohort_region_vs_office": {
                "offices": n_off,
                "offices_with_all_three_grades_paired": len(cg_idx),
                "regions": len(regs),
                "fy2025_damages_bcd": int(sum(tot25_arr)),
                "fy2025_paired_bcd": int(sum(pair25_arr)),
                "fy2025_paired_worsened_bcd": int(sum(wor_pair25_arr)),
                "fy2025_paired_changed_bcd": int(sum(chg_pair25_arr)),
                "region_level_grade_standardized": {
                    "photo_only_spearman": _safe_corr(spearmanr, reg_tw_std, reg_nv_std)[0],
                    "regional_ipw_spearman": _safe_corr(spearmanr, reg_tw_std, reg_ipw_std)[0],
                    "top3_match_photo_only": _topk_match(reg_tw_std, reg_nv_std, 3),
                    "top3_match_regional_ipw": _topk_match(reg_tw_std, reg_ipw_std, 3),
                },
                "region_level_pooled": {
                    "photo_only_spearman": _safe_corr(spearmanr, reg_tw_pool, reg_nv_pool)[0],
                    "regional_ipw_spearman": _safe_corr(spearmanr, reg_tw_pool, reg_ipw_pool)[0],
                },
                "office_level_grade_standardized": {
                    "photo_only_spearman": _safe_corr(spearmanr, off_tw_std, off_nv_std)[0],
                    "regional_ipw_identical_weights_spearman": _safe_corr(spearmanr, off_tw_std, off_reg_std)[0],
                    "regional_ipw_complete_grades_spearman": (
                        _safe_corr(spearmanr, [off_tw_std[i] for i in cg_idx], [off_reg_std[i] for i in cg_idx])[0]
                        if len(cg_idx) >= 6 else None
                    ),
                    "office_ipw_spearman": _safe_corr(spearmanr, off_tw_std, off_ipw_std)[0],
                    "loo_regional_ipw_spearman": _safe_corr(spearmanr, off_tw_std, off_loo_std)[0],
                    f"top{k10}_match_photo_only": _topk_match(off_tw_std, off_nv_std, k10),
                    f"top{k10}_match_regional_ipw_identical_weights": _topk_match(off_tw_std, off_reg_std, k10),
                    f"top{k10}_match_office_ipw": _topk_match(off_tw_std, off_ipw_std, k10),
                    f"top{k10}_match_loo_regional_ipw": _topk_match(off_tw_std, off_loo_std, k10),
                },
                "office_level_pooled": {
                    "photo_only_spearman": _safe_corr(spearmanr, off_tw_pool, off_nv_pool)[0],
                    "prior_office_spearman": _safe_corr(spearmanr, off_tw_pool, off_tw24_pool)[0],
                    "office_ipw_spearman": _safe_corr(spearmanr, off_tw_pool, off_ipw_pool)[0],
                    "loo_regional_ipw_spearman": _safe_corr(spearmanr, off_tw_pool, off_loo_pool)[0],
                    f"top{k10}_match_photo_only": _topk_match(off_tw_pool, off_nv_pool, k10),
                    f"top{k10}_match_prior_office": _topk_match(off_tw_pool, off_tw24_pool, k10),
                    f"top{k10}_match_office_ipw": _topk_match(off_tw_pool, off_ipw_pool, k10),
                    f"top{k10}_match_loo_regional_ipw": _topk_match(off_tw_pool, off_loo_pool, k10),
                    f"top{k20}_match_photo_only": _topk_match(off_tw_pool, off_nv_pool, k20),
                    f"top{k20}_match_office_ipw": _topk_match(off_tw_pool, off_ipw_pool, k20),
                    f"top{k20}_match_loo_regional_ipw": _topk_match(off_tw_pool, off_loo_pool, k20),
                },
            },
            "hokkaido_unchanged_pairing_bimodality": {
                "offices_total": len(hk_same25),
                "low_retention_lt10pct_offices": len(hk_low),
                "low_retention_fy2025_range": [round(min(hk_low), 4), round(max(hk_low), 4)] if hk_low else None,
                "high_retention_gt50pct_offices": len(hk_high),
                "high_retention_fy2025_range": [round(min(hk_high), 4), round(max(hk_high), 4)] if hk_high else None,
            },
            "equal_budget_random_sampling_simulation": {
                "total_photo_pairs_budget": int(pair_np.sum()),
                "current_retained_worsened_pairs": int(wor_pair_np.sum()),
                "current_retained_changed_pairs": int(chg_pair_np.sum()),
                "simulations": n_sim,
                "top_decile_k": k10,
                "top_quintile_k": k20,
                "preserve_office_photo_counts_random": _run_policy_sim(pair_np, False),
                "equalize_office_photo_counts_random": _run_policy_sim(eq_np, False),
                "keep_changed_plus_equal_random_audit": _run_policy_sim(audit_np, True),
            },
        }

    return {
        "all_bcd_min20": eval_slice("all", ("b", "c", "d"), min_same, min_paired_fy25),
        "all_bcd_min50": eval_slice("all", ("b", "c", "d"), 50, min_paired_fy25),
        "by_damage_type_min10": {
            dt: eval_slice(dt, ("b", "c", "d"), 10, 5) for dt in ("corrosion", "cracking")
        },
        "by_prior_grade_min10": {
            g: eval_slice("all", (g,), 10, 5) for g in ("b", "c")
        },
        "unified_scale_and_sampling_policy": eval_unified_scale_and_policy(),
    }


def build_office_pair_selection_cross_year(repo_root: Path) -> dict[str, Any]:
    """Build anonymized office-level pre-existing defect (prior grades b, c, d) and previous-photo
    print/pair counts across FY2024 national registry reports (1,273 bridges) and FY2025 confirmation
    reports (2,354 separate bridges), harmonized by the cover-page maintenance-office line."""
    import hashlib
    import urllib.parse

    import pymupdf

    from alg.core.inspection_record.taxonomy import spec_for
    from cgm_ml.datasets import xroad_confirm, xroad_pairs
    from cgm_ml.datasets.inspection_pairs import change

    region_en = {
        "北海道": "Hokkaido",
        "東北": "Tohoku",
        "北陸": "Hokuriku",
        "中部": "Chubu",
        "近畿": "Kinki",
        "中国": "Chugoku",
        "四国": "Shikoku",
        "九州": "Kyushu",
        "沖縄": "Okinawa",
    }
    groups = {CORROSION: "corrosion", CRACKING: "cracking"}

    def _norm(text: object) -> str:
        return "".join(unicodedata.normalize("NFKC", str(text or "")).split())

    def _pdf_office_line(path: Path) -> str | None:
        if not path.is_file():
            return None
        with pymupdf.open(path) as doc:
            lines = doc[0].get_text().splitlines() if len(doc) else []
        for line in lines:
            t = _norm(line)
            if t.endswith("事務所") and len(t) > len("事務所"):
                return t
        return None

    offices24_raw = json.loads((repo_root / "data/xroad/registry/offices.json").read_text(encoding="utf-8"))
    pdf24_dir = repo_root / "data/xroad/cache/pdf/2024"
    places24: dict[str, dict[str, str]] = {}
    for fid, info in offices24_raw.items():
        qfid = urllib.parse.quote(fid, safe="")
        p_off = _pdf_office_line(pdf24_dir / f"{qfid}.pdf")
        places24[fid] = {"area": info["area"], "office": p_off if p_off is not None else _norm(info.get("office"))}

    places25_raw = json.loads((repo_root / "data/xroad/photos/confirm2025/places.json").read_text(encoding="utf-8"))
    places25 = {fid: {"area": info["area"], "office": _norm(info.get("office"))} for fid, info in places25_raw.items()}

    def _collect(blocks_path: Path, places: dict[str, dict[str, str]], window: Any) -> tuple[Any, Any]:
        blocks = read_jsonl_gz(blocks_path)
        orig_win = xroad_pairs.WINDOW
        if window is not None:
            xroad_pairs.WINDOW = window
        try:
            per_image, bridges = xroad_pairs.image_counts(blocks)
            current: dict[Any, list[dict[str, Any]]] = defaultdict(list)
            previous: dict[Any, list[dict[str, Any]]] = defaultdict(list)
            for b in blocks:
                (previous if b.get("previous_no") is not None else current)[xroad_pairs.damage_key(b)].append(b)
            acc: dict[Any, Any] = defaultdict(
                lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0, 0])))
            )
            b_set: dict[tuple[str, str], set[str]] = defaultdict(set)
            for key, blocks_of in current.items():
                records = [b for b in blocks_of if not xroad_pairs.record_reasons(b)]
                if not records:
                    continue
                damage_type = xroad_pairs.damage_type_of(records[0])
                if damage_type is None or spec_for(damage_type) is None:
                    continue
                g1s = {str(b.get("grade", "")).lower() for b in records}
                g0s = {str(b.get("previous_grade", "")).lower() for b in records}
                if len(g1s) != 1 or len(g0s) != 1:
                    continue
                g1, g0 = next(iter(g1s)), next(iter(g0s))
                if g1 not in DEGREES or g0 not in DEGREES or g0 not in ("b", "c", "d"):
                    continue
                printed = bool(previous[key])
                prev_images = {b["image_sha256"] for b in previous[key] if b.get("image_sha256")}
                cur_images = {b["image_sha256"] for b in records if b.get("image_sha256")}
                photos = [
                    b for b in records
                    if xroad_pairs.unusable(b, per_image, bridges) is None and b["image_sha256"] not in prev_images
                ]
                prev = [
                    b for b in previous[key]
                    if xroad_pairs.unusable(b, per_image, bridges) is None and b["image_sha256"] not in cur_images
                ]
                paired = bool(printed and photos and prev)
                pl = places.get(key[0]) or {}
                reg_en = region_en[str(pl.get("area"))]
                okey = (reg_en, str(pl.get("office") or "UNKNOWN"))
                b_set[okey].add(key[0])
                chg = change(damage_type, g0, g1)
                for dt_grp in ("all", groups.get(damage_type)):
                    if dt_grp is not None:
                        cell = acc[okey][dt_grp][chg][g0]
                        cell[0] += 1
                        cell[1] += int(printed)
                        cell[2] += int(paired)
            return acc, b_set
        finally:
            xroad_pairs.WINDOW = orig_win

    acc24, b24 = _collect(repo_root / "data/xroad/photos/registry/blocks.jsonl.gz", places24, None)
    acc25, b25 = _collect(repo_root / "data/xroad/photos/confirm2025/blocks.jsonl.gz", places25, xroad_confirm.WINDOW)

    def _pack(dmap: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for dt in ("all", "corrosion", "cracking"):
            if dt not in dmap:
                continue
            dt_out: dict[str, Any] = {}
            for chg in ("worse", "same", "better"):
                if chg not in dmap[dt]:
                    continue
                chg_out = {
                    g: {"damages": dmap[dt][chg][g][0], "printed": dmap[dt][chg][g][1], "paired": dmap[dt][chg][g][2]}
                    for g in ("b", "c", "d")
                    if g in dmap[dt][chg] and dmap[dt][chg][g][0] > 0
                }
                if chg_out:
                    dt_out[chg] = chg_out
            if dt_out:
                out[dt] = dt_out
        return out

    entries = []
    for reg_en, off in sorted(set(acc24) | set(acc25)):
        oid = hashlib.sha256(f"cgm-national-office-pdfline-v1|{reg_en}|{off}".encode("utf-8")).hexdigest()[:12]
        entries.append(
            {
                "office_id": oid,
                "region": reg_en,
                "fy2024_bridges_bcd": len(b24.get((reg_en, off), ())),
                "fy2025_bridges_bcd": len(b25.get((reg_en, off), ())),
                "fy2024": _pack(acc24.get((reg_en, off), {})),
                "fy2025": _pack(acc25.get((reg_en, off), {})),
            }
        )
    entries.sort(key=lambda x: x["office_id"])
    return {
        "description": (
            "Anonymized office-level pre-existing defect (prior grades b, c, d) counts and previous-photograph "
            "print/pair counts across FY2024 national registry reports (1,273 bridges) and FY2025 out-of-sample "
            "national reports (2,354 separate bridges, zero bridge overlap), using the harmonized cover-page "
            "maintenance-office line across all nine regional jurisdictions including Hokkaido. Office identifiers "
            "are salted SHA-256 digests; no office or bridge name appears."
        ),
        "offices_fy2024": sum(1 for e in entries if e["fy2024_bridges_bcd"] > 0),
        "offices_fy2025": sum(1 for e in entries if e["fy2025_bridges_bcd"] > 0),
        "offices_in_both_years": sum(
            1 for e in entries if e["fy2024_bridges_bcd"] > 0 and e["fy2025_bridges_bcd"] > 0
        ),
        "offices": entries,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo-root", type=Path, default=Path(".."))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--only-batch", action="store_true", help="update only section 2 in --out")
    parser.add_argument("--only-cross-year", action="store_true", help="update only cross-year persistence in --out")
    parser.add_argument("--build-office-cross-year", action="store_true", help="rebuild office_pair_selection_cross_year.json when raw blocks exist")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    R = args.repo_root.resolve()

    if args.build_office_cross_year:
        off_cy_p = R / "docs/research/measurements/national_s1_confirm/office_pair_selection_cross_year.json"
        off_doc = build_office_pair_selection_cross_year(R)
        off_cy_p.parent.mkdir(parents=True, exist_ok=True)
        off_cy_p.write_text(json.dumps(off_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {off_cy_p}")

    if args.only_cross_year and args.out.exists():
        report = json.loads(args.out.read_text(encoding="utf-8"))
        print("[cross-year only] Updating FY2024 -> FY2025 convention persistence...")
        ps24 = json.loads((R / "docs/research/measurements/national_s1/pair_selection.json").read_text(encoding="utf-8"))
        ps25 = json.loads((R / "docs/research/measurements/national_s1_confirm/pair_selection.json").read_text(encoding="utf-8"))
        off_cy_p = R / "docs/research/measurements/national_s1_confirm/office_pair_selection_cross_year.json"
        cy_out: dict[str, Any] = {
            "national_9_regions_paired": analyse_cross_year_persistence(ps24["shares"], ps25["shares"], field="paired"),
            "national_9_regions_printed": analyse_cross_year_persistence(ps24["shares"], ps25["shares"], field="printed"),
        }
        if off_cy_p.exists():
            cy_out["national_offices_paired"] = analyse_national_office_cross_year_persistence(
                json.loads(off_cy_p.read_text(encoding="utf-8")), field="paired"
            )
        report["cross_year_convention_persistence"] = cy_out
        args.out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"updated {args.out}")
        return

    if args.only_batch and args.out.exists():
        report = json.loads(args.out.read_text(encoding="utf-8"))
        print("[2/4 only] Updating operational lot decomposition...")
        report["hierarchical_batch_decomposition"] = analyse_batch_decomposition(
            R / PATHS["kanto_panel"], n_perm=2000
        )
        args.out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"updated {args.out}")
        return

    cohorts_marks = {
        "kanto_half_b": (
            R / PATHS["kanto_config"],
            R / "data/derived/inspection_vlm/v1/pairs",
            [
                R / "data/derived/inspection_vlm/v1/eval/marks-current/outputs.jsonl",
                R / "data/derived/inspection_vlm/v1/eval/marks-previous/outputs.jsonl",
            ],
            "B",
            None,
        ),
        "chubu": (
            R / PATHS["chubu_config"],
            R / PATHS["chubu_pairs"],
            [
                R / "data/derived/inspection_vlm/chubu_v1/eval/marks-current/outputs.jsonl",
                R / "data/derived/inspection_vlm/chubu_v1/eval/marks-previous/outputs.jsonl",
            ],
            "all",
            None,
        ),
        "national_fy2024": (
            R / PATHS["national_s1_config"],
            R / PATHS["national_s1_pairs"],
            [
                R / "data/xroad/photos/registry/eval/marks-current/outputs.jsonl",
                R / "data/xroad/photos/registry/eval/marks-previous/outputs.jsonl",
            ],
            "all",
            None,
        ),
        "national_fy2025": (
            R / PATHS["national_s1_confirm_config"],
            R / PATHS["national_s1_confirm_pairs"],
            [
                R / "data/xroad/photos/confirm2025/eval/marks-current/outputs.jsonl",
                R / "data/xroad/photos/confirm2025/eval/marks-previous/outputs.jsonl",
            ],
            "all",
            R / "ml/configs/audit_confirm_g4.yaml",
        ),
    }

    report: dict[str, Any] = {"n_boot": args.n_boot}

    print("[1/4] Running multimodal MARKS & chalk-width causal decomposition...")
    report["marks_and_chalk_forensics"] = {
        cname: analyse_cohort_marks(cname, cfg, pdir, mpaths, hmode, args.n_boot, ecfg)
        for cname, (cfg, pdir, mpaths, hmode, ecfg) in cohorts_marks.items()
    }
    report["kanto_ledger_vs_photo_marks_3way"] = analyse_kanto_ledger_vs_marks(
        R / PATHS["kanto_panel"],
        R / "data/derived/inspection_vlm/v1/pairs",
        cohorts_marks["kanto_half_b"][2],
    )

    print("[2/4] Running operational lot variance decomposition...")
    report["hierarchical_batch_decomposition"] = analyse_batch_decomposition(
        R / PATHS["kanto_panel"], n_perm=2000
    )

    print("[3/4] Running national & Kanto Markov deterioration curve distortion...")
    reg_paths = [R / PATHS[f"registry_{d}"] for d in DEPOSITS]
    offices_json = R / "data/xroad/registry/offices.json"
    report["deterioration_curve_distortion"] = analyse_deterioration_distortion(
        R / PATHS["kanto_panel"],
        R / PATHS["xroad_cache"],
        R / PATHS["pdf_rows"],
        reg_paths,
        offices_json,
        n_boot=args.n_boot,
    )

    print("[4/4] Running bridge-level Soundness III discordance & 10-year triage impact...")
    report["soundness_and_policy_impact"] = {
        "kanto_soundness_discordance": analyse_bridge_soundness_discordance(
            "kanto", R / PATHS["kanto_config"], R / "data/derived/inspection_vlm/v1/pairs"
        ),
        "chubu_soundness_discordance": analyse_bridge_soundness_discordance(
            "chubu", R / PATHS["chubu_config"], R / PATHS["chubu_pairs"]
        ),
        "national_10yr_triage_simulation": analyse_national_triage_simulation(
            R / PATHS["xroad_cache"],
            R / PATHS["pdf_rows"],
            reg_paths,
            offices_json,
        ),
    }

    ps24_p = R / "docs/research/measurements/national_s1/pair_selection.json"
    ps25_p = R / "docs/research/measurements/national_s1_confirm/pair_selection.json"
    off_cy_p = R / "docs/research/measurements/national_s1_confirm/office_pair_selection_cross_year.json"
    if ps24_p.exists() and ps25_p.exists():
        ps24 = json.loads(ps24_p.read_text(encoding="utf-8"))
        ps25 = json.loads(ps25_p.read_text(encoding="utf-8"))
        cy_out = {
            "national_9_regions_paired": analyse_cross_year_persistence(ps24["shares"], ps25["shares"], field="paired"),
            "national_9_regions_printed": analyse_cross_year_persistence(ps24["shares"], ps25["shares"], field="printed"),
        }
        if off_cy_p.exists():
            cy_out["national_offices_paired"] = analyse_national_office_cross_year_persistence(
                json.loads(off_cy_p.read_text(encoding="utf-8")), field="paired"
            )
        report["cross_year_convention_persistence"] = cy_out

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
