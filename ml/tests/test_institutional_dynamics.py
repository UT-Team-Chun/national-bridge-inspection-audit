"""Unit tests for institutional_dynamics and chalk_counterfactual."""

import math
import numpy as np
from PIL import Image, ImageDraw

from cgm_ml.eval.chalk_counterfactual import (
    crop_margins,
    overlay_synthetic_chalk,
    suppress_chalk_preserve_cracks,
)
from cgm_ml.eval.institutional_dynamics import (
    analyse_cross_year_persistence,
    analyse_national_office_cross_year_persistence,
    markov_from_counts,
    parse_chalk_widths_mm,
    standardized_markov_tertile_years,
    transition_counts_matrix,
)


def test_parse_chalk_widths_mm() -> None:
    assert parse_chalk_widths_mm("W=0.25 L=1200") == [0.25]
    assert parse_chalk_widths_mm("幅:0.3 / 0.4") == [0.3]
    assert parse_chalk_widths_mm("0.15mm, A1-2") == [0.15]
    assert parse_chalk_widths_mm("300×150×20") == []
    assert parse_chalk_widths_mm("0.2") == [0.2]


def test_markov_sticky_inertia_exact_scaling() -> None:
    # Under Mover-Stayer carry-over P_obs(i->j) = (1 - pi) P_true(i->j) for j > i,
    # fundamental matrix N = (I - Q)^{-1} scales linearly by 1 / (1 - pi).
    transitions = [("b", "b")] * 90 + [("b", "c")] * 8 + [("b", "d")] * 2 + [
        ("c", "c")
    ] * 85 + [("c", "d")] * 15
    counts = transition_counts_matrix(transitions, ("b", "c"))
    naive = markov_from_counts(counts, ("b", "c"), sticky_pi=0.0)
    debiased = markov_from_counts(counts, ("b", "c"), sticky_pi=0.5)
    assert naive["valid"] and debiased["valid"]
    ratio = (
        naive["mean_years_to_severe_from_each_state"]["b"]
        / debiased["mean_years_to_severe_from_each_state"]["b"]
    )
    assert math.isclose(ratio, 2.0, rel_tol=1e-3)


def test_dechalk_preserves_dark_crack_and_suppresses_bright_chalk() -> None:
    # Synthetic grey concrete (128), dark crack fissure (35), and yellow/white chalk stroke (245)
    arr = np.full((120, 160, 3), 128, dtype=np.uint8)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    # Dark crack across row 50
    draw.line([(20, 50), (140, 50)], fill=(35, 35, 35), width=2)
    # Bright yellow chalk line across row 80
    draw.line([(20, 80), (140, 80)], fill=(250, 240, 40), width=3)

    cleaned = suppress_chalk_preserve_cracks(img)
    out = np.asarray(cleaned, dtype=np.float32)
    orig = np.asarray(img, dtype=np.float32)

    # Dark crack pixels at row 50 remain untouched (mean luminance difference < 1.0)
    assert abs(float(out[50, 40:120].mean() - orig[50, 40:120].mean())) < 1.0
    # Yellow chalk pixels at row 80 are strongly pulled back toward concrete grey (~128)
    assert float(out[80, 40:120, 0].mean()) < 175.0


def test_synthetic_chalk_and_margin_crop_shapes() -> None:
    img = Image.fromarray(np.full((100, 140, 3), 120, dtype=np.uint8))
    w01 = overlay_synthetic_chalk(img, "W=0.1mm")
    w05 = overlay_synthetic_chalk(img, "W=0.5mm")
    cropped = crop_margins(img, frac=0.12)
    assert w01.size == img.size
    assert w05.size == img.size
    assert cropped.size == img.size
    # Identical concrete background outside the text box, distinct text pixels inside
    assert not np.array_equal(np.asarray(w01), np.asarray(w05))


def test_cross_year_persistence_recovers_regional_ranking() -> None:
    regions = ["北海道", "東北", "北陸", "中部", "近畿", "中国", "四国", "九州", "沖縄"]

    def make_year(true_rates: list[float], same_pair_probs: list[float]) -> dict:
        block: dict = {}
        for ch in ("worse", "same", "better"):
            block[f"all|{ch}|by_previous_grade"] = {
                g: {"damages": 300, "paired": 100} for g in ("b", "c", "d")
            }
        for reg, wr, sp in zip(regions, true_rates, same_pair_probs, strict=True):
            for g in ("b", "c", "d"):
                n_w = int(round(1000 * wr))
                n_s = 1000 - n_w - 50
                n_b = 50
                block[f"{reg}|worse|by_previous_grade"] = {
                    **(block.get(f"{reg}|worse|by_previous_grade") or {}),
                    g: {"damages": n_w, "paired": int(round(0.5 * n_w))},
                }
                block[f"{reg}|same|by_previous_grade"] = {
                    **(block.get(f"{reg}|same|by_previous_grade") or {}),
                    g: {"damages": n_s, "paired": int(round(sp * n_s))},
                }
                block[f"{reg}|better|by_previous_grade"] = {
                    **(block.get(f"{reg}|better|by_previous_grade") or {}),
                    g: {"damages": n_b, "paired": int(round(0.4 * n_b))},
                }
        return {"all": block, "corrosion": block, "cracking": block}

    true_24 = [0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12]
    true_25 = [0.03, 0.11, 0.04, 0.09, 0.05, 0.12, 0.06, 0.10, 0.07]
    # Strong selective pairing bias inversely ordered to create distortion when unadjusted
    same_probs = [0.35, 0.30, 0.02, 0.25, 0.015, 0.20, 0.03, 0.18, 0.04]
    res = analyse_cross_year_persistence(
        make_year(true_24, same_probs), make_year(true_25, same_probs)
    )["all"]
    assert res["unchanged_pair_persistence_spearman"] > 0.95
    assert res["fy2025_rank_spearman_fy24_regional_ipw"] > 0.85
    assert res["fy2025_mae_pt_fy24_regional_ipw"] < res["fy2025_mae_pt_photo_only"]
    assert res["regional_assignment_perm_total"] == 362880
    assert res["regional_assignment_perm_exact_p"] < 0.05


def test_national_office_cross_year_persistence() -> None:
    offices = []
    for idx in range(12):
        reg = "Hokkaido" if idx < 4 else ("Tohoku" if idx < 8 else "Kinki")
        p_same = 0.03 + 0.03 * idx
        wr = 0.04 + 0.01 * ((idx * 5) % 12)
        n_w = int(round(400 * wr))
        n_s = 400 - n_w - 20
        offices.append({
            "office_id": f"off_{idx:02d}",
            "region": reg,
            "fy2024_bridges_bcd": 15,
            "fy2025_bridges_bcd": 20,
            "fy2024": {
                "all": {
                    "worse": {"b": {"damages": n_w, "paired": int(round(0.45 * n_w))}},
                    "same": {"b": {"damages": n_s, "paired": int(round(p_same * n_s))}},
                    "better": {"b": {"damages": 20, "paired": 8}},
                }
            },
            "fy2025": {
                "all": {
                    "worse": {"b": {"damages": n_w, "paired": int(round(0.45 * n_w))}},
                    "same": {"b": {"damages": n_s, "paired": int(round(p_same * n_s))}},
                    "better": {"b": {"damages": 20, "paired": 8}},
                }
            },
        })
    out_all = analyse_national_office_cross_year_persistence(
        {"offices": offices}, min_same=20, min_paired_fy25=5, n_perm=500, n_boot=300
    )
    res = out_all["all_bcd_min20"]
    assert res["offices_evaluated"] == 12
    assert res["regions_represented"] == 3
    assert res["unchanged_pair_persistence_spearman"] > 0.95
    assert res["within_region_office_demeaned_spearman"] > 0.85
    assert res["within_region_office_permutation_p"] < 0.02
    assert "fy2025_office_rank_spearman_fy24_loo_regional_ipw" in res
    assert "fy2025_office_rank_within_region_perm_p_fy24_office_ipw" in res
    pol = out_all["unified_scale_and_sampling_policy"]
    assert pol["unified_cohort_region_vs_office"]["offices"] == 12
    sim_block = pol["equal_budget_random_sampling_simulation"]
    assert sim_block["equalize_office_photo_counts_random"]["photo_pairs_allocated"] == sim_block["total_photo_pairs_budget"]
    assert sim_block["keep_changed_plus_equal_random_audit"]["photo_pairs_allocated"] == sim_block["total_photo_pairs_budget"]
    assert (
        sim_block["keep_changed_plus_equal_random_audit"]["mean_retained_worsened_pairs"]
        >= sim_block["current_retained_worsened_pairs"]
    )
    assert (
        sim_block["equalize_office_photo_counts_random"]["mean_spearman"]
        >= sim_block["preserve_office_photo_counts_random"]["mean_spearman"]
    )


def test_standardized_markov_tertile_years_removes_confounder() -> None:
    # Pure regional confounder: region 1 has slower progression AND mostly high-regime offices,
    # while within each region high_regime=0 and high_regime=1 have identical transition probabilities.
    g0, dst, h, reg = [], [], [], []
    for r_val, stay_n, step_n, hi_rep, lo_rep in [(0, 30, 10, 1, 4), (1, 38, 2, 4, 1)]:
        for h_val, reps in ((0, lo_rep), (1, hi_rep)):
            for _ in range(reps):
                g0.extend(["b"] * (stay_n + step_n) + ["c"] * (stay_n + step_n))
                dst.extend(["b"] * stay_n + ["c"] * step_n + ["c"] * stay_n + ["de"] * step_n)
                h.extend([h_val] * (2 * (stay_n + step_n)))
                reg.extend([[float(r_val)]] * (2 * (stay_n + step_n)))
    unadj = standardized_markov_tertile_years(g0, dst, h, np.empty((len(g0), 0)), l2=0.01)
    adj = standardized_markov_tertile_years(g0, dst, h, np.asarray(reg), l2=0.01)
    assert unadj["ratio_high_over_low"] > 1.8
    assert abs(adj["ratio_high_over_low"] - 1.0) < 0.08
