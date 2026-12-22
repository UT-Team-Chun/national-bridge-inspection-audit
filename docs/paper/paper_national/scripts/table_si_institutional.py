"""Generate Supplementary Table 10 (figures/si_table_institutional.tex) from committed outputs.

    ../../../ml/.venv/bin/python scripts/table_si_institutional.py   # from docs/paper/paper_national
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
M = HERE.parent.parent / "research" / "measurements"


def fmt_ci(q: dict, key: str = "estimate", digits: int = 3) -> str:
    est = q[key]
    lo, hi = q["low"], q["high"]
    fmt = f"{{:.{digits}f}}"
    s_lo = fmt.format(lo).replace("-", "$-$")
    s_hi = fmt.format(hi).replace("-", "$-$")
    s_e = fmt.format(est).replace("-", "$-$")
    return f"{s_e} ({s_lo} to {s_hi})"


def main() -> None:
    inst = json.loads((M / "institutional_dynamics.json").read_text(encoding="utf-8"))
    cf = json.loads((M / "national_s1_confirm" / "chalk_counterfactual.json").read_text(encoding="utf-8"))

    mf = inst["marks_and_chalk_forensics"]
    hb = inst["hierarchical_batch_decomposition"]
    cy = inst["cross_year_convention_persistence"]
    det = inst["deterioration_curve_distortion"]
    sp = inst["soundness_and_policy_impact"]

    lines = [
        r"\begin{sidewaystable}[p]",
        r"\singlespacing",
        r"\centering",
        r"\caption{\textbf{Field-chalk forensics, counterfactual interventions, within-office lot structure and Markov sensitivity.}",
        r"\textbf{a}, Concrete-cracking AUROCs (fine-tuned rater; 95\% site-unit intervals, 1,000 bootstraps; within-region van Elteren weights nationally) across all pairs, zero-chalk-cue pairs ($w_1=w_0$ or absent), written-width optical character recognition (OCR) deltas (30.3\%--44.4\% dual-width; rater 0.931 Kanto, 0.716 Chubu, 0.723 FY2024, 0.709 FY2025), and unchanged grades ($g_0=g_1$) with expanding versus repeated widths.",
        r"\textbf{b}, Counterfactual test on 900 FY2025 images (600 cracking, 300 corrosion; one greedy answer per image): point-estimate severe-grade (d/e vs milder) AUROC across unmodified, border-cropped and chalk-suppressed images, and width shift $\Delta_{\text{anchor}}$ (\texttt{W=0.5mm} minus \texttt{W=0.1mm}; 95\% bridge intervals, 2,000 bootstraps).",
        r"\textbf{c}, Within-office leave-one-bridge-out $\rho$ across 477 Kanto bridges (434 in worsening, 422 in carry-over; $>300$~m adjusted $\rho$ and $p$, 2,000 permutations), variance shares, cross-year persistence (FY2024 $\to$ FY2025 across 9 regions and 71 offices, exact $9!$ and 10,000 within-region permutations, leave-one-region-out [LOO] range, grade-standardized check, $\Delta\rho$ intervals, Hokkaido bimodality), and equal-budget ($14{,}382$-pair) random retention simulations.",
        r"\textbf{d}, Five-year Markov mean years to severe damage (d/e) across coupling $\gamma \in \{0, 0.5, 1.0\}$ ($\pi_{\text{grade}}=\gamma\hat{\pi}$; 95\% bridge intervals), covariate-standardized office tertiles and 41-office worsening correlations (structure, 1-km climate, bureau fixed effects [FE]), Soundness III spread, and 746-bridge ranking sensitivity.}",
        r"\label{stab:institutional}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{0.82}",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{0.25\linewidth} >{\raggedright\arraybackslash}p{0.25\linewidth} >{\raggedright\arraybackslash}p{0.24\linewidth} >{\raggedright\arraybackslash}p{0.22\linewidth}}",
        r"\toprule",
        r"\multicolumn{4}{l}{\textbf{a. Longitudinal concrete-cracking forensics (AUROC, 95\% interval)}} \\",
        r"Cohort & All pairs / Zero width cue & Chalk-width OCR (all / both) & Unchanged grade, chalk grew vs equal \\",
        r"\midrule",
    ]

    cohorts = [
        ("kanto_half_b", "Kanto confirmation half"),
        ("chubu", "Chubu database"),
        ("national_fy2024", "Nine regions, FY2024"),
        ("national_fy2025", "FY2025 cohort"),
    ]
    for ck, cname in cohorts:
        cd = mf[ck]["cracking_causal_decomposition"]["E7"]
        c_all = fmt_ci(cd["vlm_all_pairs"])
        c_zero = fmt_ci(cd["vlm_on_zero_width_cue_equal_or_absent"])
        c_ocr = f"{cd['pure_ocr_width_delta_all_pairs']['estimate']:.3f} / {cd['pure_ocr_width_delta_both_legible']['estimate']:.3f}"
        c_sub = fmt_ci(cd["vlm_unchanged_grade_chalk_grew_vs_equal"])
        lines.append(f"{cname} & {c_all} / {c_zero} & {c_ocr} & {c_sub} \\\\")

    lines += [
        r"\midrule",
        r"\multicolumn{4}{l}{\textbf{b. Counterfactual chalk intervention on 900 FY2025 photographs}} \\",
        r"Model & Cracking severe AUROC (\texttt{orig}/\texttt{crop}/\texttt{dechalk}) & Cracking shift $\Delta_{\text{anchor}}$ & Corrosion shift / all-photo flip rate \\",
        r"\midrule",
    ]
    raters = [
        ("E7", "Fine-tuned rater (27B)"),
        ("E14", "Reinforcement-learned rater (27B)"),
        ("G4", "Second-family (Gemma 4, 31B)"),
        ("Base", "Untuned base model (27B)"),
    ]
    for rk, rname in raters:
        rd = cf["raters"][rk]
        gd = rd["grade_discrimination_by_version"]
        a_o = gd["orig"]["ひびわれ"]["auroc_severe_de"]
        a_c = gd["margin_crop"]["ひびわれ"]["auroc_severe_de"]
        a_d = gd["dechalk"]["ひびわれ"]["auroc_severe_de"]
        anc_cr = fmt_ci(rd["anchoring_w05_minus_w01"]["by_type"]["ひびわれ"], key="mean")
        anc_co = fmt_ci(rd["anchoring_w05_minus_w01"]["by_type"]["腐食"], key="mean")
        flip = rd["anchoring_w05_minus_w01"]["greedy_grade_or_type_flip_rate"] * 100.0
        lines.append(
            f"{rname} & {a_o:.3f} / {a_c:.3f} / {a_d:.3f} & +{anc_cr} & {anc_co} / {flip:.1f}\\% \\\\"
        )

    lines += [
        r"\midrule",
        r"\multicolumn{4}{l}{\textbf{c. Within-office operational lot structure and non-colocated ($>$300~m) covariate check}} \\",
        r"Grouping within regional office & Carry-over $\rho$ (non-colocated adj.\ $p$) & Worsening $\rho$ (non-colocated adj.\ $p$) & Variance share (carry-over / worsening) \\",
        r"\midrule",
    ]
    adj_rep = hb.get("lobo_covariate_adjusted_noncolocated_measurement_repeat", {})
    adj_wor = hb.get("lobo_covariate_adjusted_noncolocated_worsening", {})
    mv_hb = hb["measurement_repeat_variance_by_grouping"]
    wv_hb = hb["worsening_variance_by_grouping"]
    b_axes = [
        ("sub_office", f"Sub-office territory ({mv_hb['sub_office']['distinct_office_groups']} groups)"),
        ("insp_month", f"Inspection-month lot ({mv_hb['insp_month']['distinct_office_groups']} lots)"),
        ("unit", f"Site unit ({mv_hb['unit']['distinct_office_groups']} / {wv_hb['unit']['distinct_office_groups']} units)"),
    ]
    for bk, bname in b_axes:
        rp = hb["lobo_within_office_peer_tests_measurement_repeat"][bk]
        wp = hb["lobo_within_office_peer_tests_worsening"][bk]
        rv = hb["measurement_repeat_variance_by_grouping"][bk]["df_adjusted_within_office_var_explained"] * 100.0
        wv = hb["worsening_variance_by_grouping"][bk]["df_adjusted_within_office_var_explained"] * 100.0
        if bk in adj_rep:
            ar_p = adj_rep[bk]["within_office_label_permutation_p"]
            aw_p = adj_wor[bk]["within_office_label_permutation_p"]
            ar_r = adj_rep[bk]["spearman_adjusted_noncolocated"]
            aw_r = adj_wor[bk]["spearman_adjusted_noncolocated"]
            pr_s = f"adj.\\ $\\rho={ar_r:.3f}$, " + ("$p<0.0005$" if ar_p == 0 else f"$p={ar_p:.3f}$")
            pw_s = f"adj.\\ $\\rho={aw_r:.3f}$, " + ("$p<0.0005$" if aw_p == 0 else f"$p={aw_p:.3f}$")
        else:
            pr_s = "colocated tier"
            pw_s = "colocated tier"
        lines.append(
            f"{bname} & {rp['spearman_within_office_excess']:.3f} ({pr_s}) & {wp['spearman_within_office_excess']:.3f} ({pw_s}) & {rv:.1f}\\% / {wv:.1f}\\% \\\\"
        )
    nc = cy["national_9_regions_paired"]["all"]
    oc = cy["national_offices_paired"]["all_bcd_min20"]
    oc_t = cy["national_offices_paired"]["by_damage_type_min10"]
    lines.append(
        f"Cross-year 9 regions ($1{{,}}273 \\to 2{{,}}354$ bridges) & Pairing $\\rho={nc['unchanged_pair_persistence_spearman']:.3f}$ ($p={nc['unchanged_pair_persistence_p']:.4f}$) & Rank $\\rho$: photo {nc['fy2025_rank_spearman_photo_only']:.3f}, prior {nc['fy2025_rank_spearman_fy24_prior_regional_rate']:.3f} $\\to$ IPW {nc['fy2025_rank_spearman_fy24_regional_ipw']:.3f} & $9!$ perm.\\ $p={nc['regional_assignment_perm_exact_p']:.4f}$ (LOO {nc['leave_one_region_out_spearman_min']:.3f}--{nc['leave_one_region_out_spearman_max']:.3f}) \\\\"
    )
    pol = cy["national_offices_paired"]["unified_scale_and_sampling_policy"]
    uni = pol["unified_cohort_region_vs_office"]
    sim = pol["equal_budget_random_sampling_simulation"]
    d_ci = oc["fy2025_office_rank_delta_over_photo_boot_95ci_fy24_loo_regional_ipw"]
    d_lo = f"{d_ci[0]:.3f}".replace("-", "$-$")
    d_hi = f"+{d_ci[1]:.3f}"
    p_wr_s = (
        "$p<0.0001$"
        if oc["within_region_office_permutation_p"] == 0
        else f"$p={oc['within_region_office_permutation_p']:.4f}$"
    )
    lines.append(
        f"Cross-year {oc['offices_evaluated']} offices (${oc['fy2024_bridges_bcd']:,} \\to {oc['fy2025_bridges_bcd']:,}$ bridges)".replace(",", "{,}")
        + f" & Pairing $\\rho={oc['unchanged_pair_persistence_spearman']:.3f}$ (within-reg.\\ {p_wr_s})"
        + f" & Rank $\\rho$: {oc['fy2025_office_rank_spearman_photo_only']:.3f} $\\to$ {oc['fy2025_office_rank_spearman_fy24_loo_regional_ipw']:.3f} ($\\Delta\\rho$ {d_lo} to {d_hi})"
        + f" & Reg.-wt.\\ $p={oc['fy2025_office_rank_perm_p_fy24_loo_regional_ipw']:.4f}$ (corr.\\ {oc_t['corrosion']['unchanged_pair_persistence_spearman']:.3f}, crack {oc_t['cracking']['unchanged_pair_persistence_spearman']:.3f}) \\\\"
    )
    lines.append(
        f"Unified 71-office scale \\& random budget (${sim['total_photo_pairs_budget']:,}$ pairs)".replace(",", "{,}")
        + f" & Grade-std.\\ 9-reg.\\ {uni['region_level_grade_standardized']['photo_only_spearman']:.3f} $\\to$ {uni['region_level_grade_standardized']['regional_ipw_spearman']:.3f} (3/3 top-3)"
        + f" & Grade-std.\\ 71-off.\\ {uni['office_level_grade_standardized']['photo_only_spearman']:.3f} $\\to$ {uni['office_level_grade_standardized']['regional_ipw_identical_weights_spearman']:.3f} (0--2/7 top-7)"
        + f" & Rand.\\ {sim['preserve_office_photo_counts_random']['mean_spearman']:.3f}/{sim['equalize_office_photo_counts_random']['mean_spearman']:.3f}; chg.+audit {sim['keep_changed_plus_equal_random_audit']['mean_spearman']:.3f} ({sim['keep_changed_plus_equal_random_audit']['mean_top7_match']:.1f}/7) \\\\"
    )
    hk = pol["hokkaido_unchanged_pairing_bimodality"]
    hk_lo, hk_hi = hk["low_retention_fy2025_range"], hk["high_retention_fy2025_range"]
    lines.append(
        f"Hokkaido unchanged pairing, FY2025 ({hk['offices_total']} offices)"
        f" & {hk['low_retention_lt10pct_offices']} offices: {hk_lo[0]*100:.1f}\\%--{hk_lo[1]*100:.1f}\\%"
        f" & {hk['high_retention_gt50pct_offices']} offices: {hk_hi[0]*100:.1f}\\%--{hk_hi[1]*100:.1f}\\% & -- \\\\"
    )

    lines += [
        r"\midrule",
        r"\multicolumn{4}{l}{\textbf{d. Markov lifespan sensitivity across coupling scenarios $\gamma$ and policy gate metrics}} \\",
        r"Cohort and transition / decision metric & Statutory baseline ($\gamma=0$) & Partial coupling ($\gamma=0.50$) & Full coupling ($\gamma=1.0$) / spread \\",
        r"\midrule",
    ]
    nat = det["national_9_regions"]
    kan = det["kanto"]
    m_rows = [
        (
            "Nine regions, concrete cracking ($n=11{,}176$)",
            nat["cracking_b_c_to_de"],
            f"{nat['cracking_b_c_to_de']['debiased_50pct_inertia']['mean_years_to_severe_from_each_state']['b']:.1f} yr (20-yr {nat['cracking_b_c_to_de']['debiased_50pct_inertia']['cumulative_severe_20yr_from_first']*100:.1f}\\%)",
        ),
        (
            "Nine regions, unified painted steel ($n=53{,}981$)",
            nat["steel_unified_coating_corrosion_to_de"],
            f"{nat['steel_unified_coating_corrosion_to_de']['debiased_50pct_inertia']['mean_years_to_severe_from_each_state']['b']:.1f} yr (20-yr {nat['steel_unified_coating_corrosion_to_de']['debiased_50pct_inertia']['cumulative_severe_20yr_from_first']*100:.1f}\\%)",
        ),
        (
            "Kanto database, steel corrosion ($n=43{,}711$)",
            kan["corrosion_b_c_to_de"],
            f"{kan['corrosion_b_c_to_de']['debiased_50pct_inertia']['mean_years_to_severe_from_each_state']['b']:.1f} yr (20-yr {kan['corrosion_b_c_to_de']['debiased_50pct_inertia']['cumulative_severe_20yr_from_first']*100:.1f}\\%)",
        ),
    ]
    for idx_m, (mname, md, half_str) in enumerate(m_rows):
        cib = md["years_from_initial_to_severe_ci"]
        lines.append(
            f"{mname} & {fmt_ci(cib['naive'], digits=1)} yr & {half_str} & {fmt_ci(cib['debiased_full'], digits=1)} yr \\\\"
        )
        if idx_m == 0 and "covariate_adjusted_office_carryover_checks" in nat:
            adj_c = nat["covariate_adjusted_office_carryover_checks"]
            ts_c = adj_c["tertile_standardized_markov_years_b_to_de"]
            cs_c = adj_c["continuous_41office_standardized_markov_years_b_to_de"]
            ws_c = adj_c["within_region_balanced_split_markov_years_b_to_de"]
            bci = ts_c["region_structure_climate_adjusted"]["bridge_bootstrap_500"]["diff_years_95ci"]
            b_lo = f"{bci[0]:.1f}".replace("-", "$-$")
            lines.append(
                f"\\quad Office tertiles ($n={adj_c['tertiles_26_offices_cracking_transitions']:,}$)".replace(",", "{,}")
                + f" & Raw 32.1/63.0 (32.4/62.2); +clim.\\ {ts_c['structure_and_climate_adjusted']['low_carryover']:.1f}/{ts_c['structure_and_climate_adjusted']['high_carryover']:.1f}"
                + f" & +Bureau FE: {ts_c['region_structure_climate_adjusted']['low_carryover']:.1f}/{ts_c['region_structure_climate_adjusted']['high_carryover']:.1f} ($\\Delta$ {b_lo} to +{bci[1]:.1f})"
                + f" & 41-off.\\ {cs_c['region_structure_climate_adjusted']['low_pi_years']:.1f}/{cs_c['region_structure_climate_adjusted']['high_pi_years']:.1f}; in-reg.\\ {ws_c['low_carryover_years']:.1f}/{ws_c['high_carryover_years']:.1f} \\\\"
            )
            wc = adj_c["all_defect_41office_covariate_adjusted_worsening"]
            lines.append(
                "\\quad 41 offices, carry-over vs worsening $\\rho$ & Raw $-$0.355 ($p=0.023$)"
                f" & Adj.\\ obs./exp.\\ $-${abs(wc['spearman_pi_vs_obs_over_exp']):.3f} ($p={wc['p_obs_over_exp']:.2f}$)"
                f" & Adj.\\ obs.$-$exp.\\ $-${abs(wc['spearman_pi_vs_obs_minus_exp']):.3f} ($p={wc['p_obs_minus_exp']:.2f}$) \\\\"
            )

    ks = sp["kanto_soundness_discordance"]
    cs = sp["chubu_soundness_discordance"]
    tr = sp["national_10yr_triage_simulation"]
    pol = tr["defer_lowest_50pct_policy_reclassification"]
    lines += [
        f"Bridge Soundness III repair gate ($928$ bridges) & Top-3 visual AUROC {ks['auroc_vlm_top3_severity_for_soundness_III']:.3f} (Kanto/Chubu) & Office median III rate: 20.5\\% / 11.9\\% & Office III range: 0--68.4\\% / 0--40.9\\% \\\\",
        f"Bridge risk-ranking split ($746$ national bridges, 50\\% cut) & Stationary table AUROC {tr['bridge_auroc_for_recorded_severe_worsening']['naive_table_mean']:.3f} & Contextual model AUROC {tr['bridge_auroc_for_recorded_severe_worsening']['contextual_record_mean']:.3f} & Model shift {pol['share_reclassified_table_vs_contextual']*100:.1f}\\% / carry-over shift {pol['share_reclassified_contextual_vs_inertia_debiased']*100:.1f}\\% \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{sidewaystable}",
    ]

    out = HERE / "figures" / "si_table_institutional.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
