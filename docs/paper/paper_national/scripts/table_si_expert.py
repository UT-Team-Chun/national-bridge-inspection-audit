"""Generate Supplementary Table 11 (figures/si_table_expert.tex) from committed two-photograph expert output.

    ../../../ml/.venv/bin/python scripts/table_si_expert.py   # from docs/paper/paper_national
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

HERE = Path(__file__).resolve().parent.parent
M = HERE.parent.parent / "research" / "measurements"


def fmt_ci(q: Mapping[str, Any], *, pct: bool = False, digits: int = 3) -> str:
    est = q.get("estimate", math.nan)
    if not isinstance(est, (int, float)) or not math.isfinite(est):
        return "--"
    scale = 100.0 if pct else 1.0
    d = 1 if pct else digits
    fmt = f"{{:.{d}f}}"
    s_e = fmt.format(est * scale).replace("-", "$-$")
    s_l = fmt.format(q["low"] * scale).replace("-", "$-$")
    s_h = fmt.format(q["high"] * scale).replace("-", "$-$")
    suffix = "\\%" if pct else ""
    return f"{s_e}{suffix} ({s_l} to {s_h})"


def fmt_num(x: Any, digits: int = 3, *, pct: bool = False) -> str:
    if not isinstance(x, (int, float)) or not math.isfinite(x):
        return "--"
    if pct:
        return f"{x * 100.0:.1f}\\%"
    return f"{x:.{digits}f}".replace("-", "$-$")


def main() -> None:
    d = json.loads((M / "p1_expert_change" / "change_analysis.json").read_text(encoding="utf-8"))
    e = d["estimates"]
    t = d["tests"]
    sb = d["site_bootstrap"]
    ua = d["unsure_as_same"]
    w2 = d["checks"]["without_two_places"]
    rve = d["rater_vs_experts"]
    n_above_chg_agree = rve["better|better"] + rve["worse|worse"]
    n_above_rev = rve["better|worse"] + rve["worse|better"]
    n_above_chg = n_above_chg_agree + n_above_rev
    n_above_dec = n_above_chg + rve["better|same"] + rve["worse|same"]
    sp_k_au = d["by_cohort"]["kanto"]["single_photo"]["grades"]["by_expert_grade"]["auroc"]
    au_bc = fmt_num(sp_k_au["b-c"]["estimate"])
    au_cd = fmt_num(sp_k_au["c-d"]["estimate"])

    lines = [
        r"\begin{table}[ht]",
        r"\singlespacing",
        r"\centering",
        r"\caption{\textbf{Pre-specified two-photograph blind expert evaluation across Kanto and Chubu.}",
        r"Four bridge-inspection engineers (7--13 years' experience; 32/32 attention checks passed; 83.3\% direction consistency across 30 scorable pairs of the 32 left--right swapped repeats, $\kappa=0.721$) evaluated 313 five-year pairs (226 Kanto confirmation half, 87 Chubu database) and 35 same-inspection controls (25 Kanto, 10 Chubu), two raters per item, blind to temporal order, recorded grades, cohort and control status (10,000 bootstrap replicates, seed 0).",
        f"\\textbf{{a}}, Pre-specified confirmatory tests and population shares on Kanto confirmation pairs (Holm's correction at one-sided $\\alpha=0.05$ over E-H1 and E-H2 after the repair prerequisite), with pre-specified sensitivity intervals; above the single-photograph noise floor ($|\\Delta V|>0.481$, {n_above_dec} decided items), rater and change-seeing engineer majorities agreed on direction for {n_above_chg_agree}/{n_above_chg} items ({100.0 * n_above_chg_agree / n_above_chg:.1f}\\%, {n_above_rev}/{n_above_dec} = {100.0 * n_above_rev / n_above_dec:.1f}\\% reversals).",
        r"\textbf{b}, Pre-specified inverse-probability-weighted (IPW) agreement, continuous human-change correlation $r_{\text{IPW}}(\Delta V, S_{\text{human}})$, and population visual-change shares by cohort and damage type (substantive criterion: $\text{AUROC}_{\text{worse}}$ lower bound $>0.60$ or $\kappa_{\text{IPW}}$ lower bound $>0.20$; cells with $<10$ majority items on either side omit binary AUROC as pre-specified).",
        f"\\textbf{{c}}, Single-photograph corrosion yardstick independent of official grades (84 Kanto and 50 Chubu corrosion photographs; Kanto expert adjacent-grade AUROCs: b vs.\\ c {au_bc}, c vs.\\ d {au_cd}) and five-option corrosion-versus-coating boundary check. CI, confidence interval; OOD, out-of-distribution; QWK, quadratic-weighted kappa.}}",
        r"\label{stab:expert}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\renewcommand{\arraystretch}{0.88}",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{0.31\linewidth} >{\raggedright\arraybackslash}p{0.22\linewidth} >{\raggedright\arraybackslash}p{0.22\linewidth} >{\raggedright\arraybackslash}p{0.18\linewidth}}",
        r"\toprule",
        r"\multicolumn{4}{l}{\textbf{a. Confirmatory Kanto two-photograph tests and population shares (226 pairs, 25 controls)}} \\",
        r"Quantity & Primary estimate (95\% interval) & Site-cluster / Unsure-as-same & Decision (Holm $p$) \\",
        r"\midrule",
        f"Prerequisite: repairs seen (better minus unchanged) & +{fmt_ci(e['repairs_contrast'], pct=True)} & "
        f"+{fmt_ci(sb['repairs_contrast'], pct=True)} / +{fmt_num(ua['repairs_contrast']['estimate'], pct=True)} & "
        f"Met ($p<0.0001$) \\\\",
        f"E-H1: net unrecorded worsening on unchanged records & +{fmt_ci(e['E1_net'], pct=True)} & "
        f"+{fmt_ci(sb['E1_net'], pct=True)} / +{fmt_num(ua['E1_net']['estimate'], pct=True)} & "
        f"Supported ($p={t['E-H1']['p_holm']:.4f}$) \\\\",
        f"E-H2: direction agreement $\\kappa$, rater vs.\\ experts & {fmt_ci(e['kappa_rater'])} & "
        f"{fmt_ci(sb['kappa_rater'])} / {fmt_num(ua['kappa_rater']['estimate'])} & "
        f"Supported ($p<0.0001$) \\\\",
        f"Unchanged records seen worse ($E_1$) / controls false change & {fmt_ci(e['E1'], pct=True)} & "
        f"Controls: {fmt_ci(e['control_false_change'], pct=True)} & Described (excl.\\ 2-place: {fmt_num(w2['E1']['estimate'], pct=True)}) \\\\",
        f"Recorded worse not seen worse ($E_2$) / repairs seen better ($E_3$) & {fmt_ci(e['E2'], pct=True)} & "
        f"Repairs ($E_3$): {fmt_ci(e['E3'], pct=True)} & Described \\\\",
        r"\midrule",
        r"\multicolumn{4}{l}{\textbf{b. Agreement and mirror-image visual regimes by cohort and damage type (site-cluster IPW intervals)}} \\",
        r"Cohort and slice ($n$ pairs) & $\kappa_{\text{IPW}}$ / Continuous $r_{\text{IPW}}$ & $\text{AUROC}_{\text{worse}}$ (ties-kept) / $\text{AUROC}_{\text{better}}$ & $E_1$ (unchanged worse) / $E_2$ (worse unseen) \\",
        r"\midrule",
    ]

    slices = [
        ("kanto", "all", "Kanto, all types"),
        ("kanto", "cracking", "Kanto, concrete cracking"),
        ("kanto", "corrosion", "Kanto, steel corrosion"),
        ("chubu", "all", "Chubu OOD, all types"),
        ("chubu", "cracking", "Chubu OOD, concrete cracking"),
        ("chubu", "corrosion", "Chubu OOD, steel corrosion"),
    ]
    reading_labels = {
        "beyond_chance_only": "beyond chance",
        "substantive": "substantive",
        "not_shown": "wide CI",
    }
    for coh, tp, label in slices:
        b = d["by_cohort"][coh]["by_type"][tp]
        n_it = b["items"]
        kipw = fmt_ci(b["kappa_ipw"])
        rcorr_val = fmt_num(b["corr_delta_human_ipw"]["estimate"]) if b["corr_delta_human_ipw"] else "--"
        rcorr_s = "n/a" if rcorr_val == "--" else f"$r={rcorr_val}$"
        aw = fmt_num(b["auroc_worse"]["estimate"]) if b["auroc_worse_n"]["reported"] else "n/a"
        awt = fmt_num(b["auroc_worse_tie_inclusive"]["estimate"]) if b["auroc_worse_tie_inclusive_n"]["reported"] else "n/a"
        ab = fmt_num(b["auroc_better"]["estimate"]) if b["auroc_better_n"]["reported"] else "n/a"
        n_same = sum(int(v) for k, v in b["cells"].items() if k.startswith("same|"))
        e1 = f"{fmt_ci(b['E1'], pct=True)} ($n={n_same}$)"
        e2 = fmt_num(b["E2"]["estimate"], pct=True)
        if (coh, tp) == ("chubu", "all"):
            e2 += f"; net {fmt_ci(d['by_cohort']['chubu']['estimates']['E1_net'], pct=True)}"
        rd = reading_labels.get(b.get("reading", ""), b.get("reading", ""))
        lines.append(
            f"{label} ({n_it}; {rd}) & {kipw} / {rcorr_s} & {aw} ({awt}) / {ab} & {e1} / {e2} \\\\"
        )

    lines += [
        r"\midrule",
        r"\multicolumn{4}{l}{\textbf{c. Single-photograph corrosion yardstick independent of official records (described)}} \\",
        r"Cohort ($n$ photographs; inter-rater grade $\alpha$) & Rater b-vs-d AUROC: expert grade vs.\ official record & Expert vs.\ official record (exact / QWK) & Coating-only share: experts vs.\ rater \\",
        r"\midrule",
    ]
    for coh, cname in [("kanto", "Kanto confirmation"), ("chubu", "Chubu out-of-distribution")]:
        sp = d["by_cohort"][coh]["single_photo"]
        g = sp["grades"]
        bc = sp["boundary"]["corrosion"]
        n_ph = g["photographs"]
        alp = fmt_num(g["inter_rater"]["alpha_ordinal"])
        au_exp = fmt_num(g["by_expert_grade"]["auroc"]["b-d"]["estimate"])
        au_rec = fmt_num(g["by_recorded_grade"]["auroc"]["b-d"]["estimate"])
        ex_ag = fmt_num(g["record_agreement"]["answers"]["exact"], pct=True)
        qwk = fmt_num(g["record_agreement"]["answers"]["qwk"])
        coat_exp = fmt_num(bc["experts_weighted"]["coating_only"], pct=True)
        coat_rat = fmt_num(bc["rater_coating_share"], pct=True)
        lines.append(
            f"{cname} ({n_ph}; $\\alpha={alp}$) & {au_exp} (expert) vs.\\ {au_rec} (record) & {ex_ag} / {qwk} & {coat_exp} vs.\\ {coat_rat} \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]

    out = HERE / "figures" / "si_table_expert.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
