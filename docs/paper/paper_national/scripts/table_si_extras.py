"""Supplementary Table 8 of the flagship: the sensitivity checks run after the pre-registered tests
(fine-tuned rater; descriptive). Panel a, regional weighting and inverse-probability weighting for
the selection of printed previous photographs in the two national cohorts; b, corrosion worsening by
recorded grade transition and against unchanged damages whose record states no progression, in all
four cohorts; c, record-only consistency checks.

    python3 scripts/table_si_extras.py   # from docs/paper/paper_national; writes figures/si_table_extras.tex

Reads docs/research/measurements/flagship_round2_extras.json only.
"""

import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
EXTRAS = HERE.parent.parent / "research" / "measurements" / "flagship_round2_extras.json"
NATIONAL = [("national_s1", "FY2024"), ("national_s1_confirm", "FY2025")]
COHORTS = ["kanto", "chubu", "national_s1", "national_s1_confirm"]
HEADERS = ["Kanto, confirmation half", "Chubu", "FY2024, nine regions", "FY2025 cohort"]
CHUBU_PAIRS = 7692  # the pairs of Chubu's registered audit
TRANSITIONS = [("b_to_c", "b to c (one step in extent)"), ("d_to_e", "d to e (one step in extent)"),
               ("c_to_d", "c to d (depth up, extent down)"), ("b_to_d", "b to d (two steps in depth)"),
               ("c_to_e", "c to e (two steps in depth)")]  # fmt: skip
NA = "--"


def num(x: float, d: int = 3, sign: bool = False) -> str:
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    if float(s) == 0:
        s = s.lstrip("+-")
    return s.replace("-", "$-$", 1) if s.startswith("-") else s


def ci(est: float, low: float, high: float, d: int = 3, sign: bool = False) -> str:
    sep = " to " if low < 0 else "--"
    return f"{num(est, d, sign)} ({num(low, d)}{sep}{num(high, d)})"


def auc(q: dict | None) -> str:
    return ci(q["estimate"], q["low"], q["high"]) if q else NA


def percent(x: float, complement: bool = False) -> float:
    """A share stored at four decimals as a percentage rounded half up to one decimal (37.15 is
    37.2, not the binary 37.149...)."""
    v = Decimal(repr(x))
    v = (Decimal(1) - v) if complement else v
    return float((100 * v).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def pct(q: dict) -> str:
    return ci(percent(q["share"]), percent(q["low"]), percent(q["high"]), 1)


def pct_complement(q: dict) -> str:
    """The share of records that do say it: one minus the share lacking it, interval flipped."""
    return ci(percent(q["share"], True), percent(q["high"], True), percent(q["low"], True), 1)


def points(q: dict) -> str:
    est = q["difference"] if "difference" in q else q["estimate"]
    return ci(percent(est), percent(q["low"]), percent(q["high"]), 1, sign=True)


def row(label: str, cells: list[str]) -> str:
    return f"{label} & " + " & ".join(cells) + " \\\\"


def panel_a(d: dict) -> list[str]:
    """Rows of panel a: one per combination, FY2024 then FY2025, repairs, cracking, corrosion."""
    rw, ipw = d["reweighted_national"], d["ipw_selection"]
    regional = [("van_elteren", "van Elteren weights (all regions)"),
                ("van_elteren_eligible", "van Elteren weights (eligible regions)"),
                ("equal_region", "Equal weight per eligible region"),
                ("bridge_population_weighted", "Weighted by the region's bridges on the xROAD list")]  # fmt: skip
    weighted = [("pooled", "unweighted", "Pooled, unweighted"),
                ("pooled", "ipw_region_change", "Pooled, IPW by region and change"),
                ("pooled", "ipw_region_change_grade", "Pooled, IPW by region, change and previous grade"),
                ("within_region", "ipw_region_change_grade",
                 "Within regions (sample VE), IPW by region, change and previous grade"),
                ("within_region_population_pairs", "ipw_region_change_grade",
                 "Within regions (population pairs), IPW by region, change and previous grade"),
                ("within_region_grade", "unweighted",
                 "Within region and previous grade (sample VE; IPW cancels)"),
                ("within_region_grade_population_pairs", "ipw_region_change_grade",
                 "Within region and previous grade (population pairs), IPW")]  # fmt: skip
    out = ["\\multicolumn{7}{l}{\\emph{Within-region AUROCs combined over regions}} \\\\"]
    for key, label in regional:
        out.append(row(label, [auc(rw[c][o][key]) for c, _ in NATIONAL
                               for o in ("repair", "cracking_worsening", "corrosion_worsening")]))  # fmt: skip
    out += ["\\addlinespace[2pt]",
            "\\multicolumn{7}{l}{\\emph{Inverse-probability weights (IPW) for the printed previous photograph}} \\\\"]  # fmt: skip
    for level, scheme, label in weighted:
        out.append(row(label, [cell for c, _ in NATIONAL for cell in
                               (NA, auc(ipw[c]["cracking"][level][scheme]),
                                auc(ipw[c]["corrosion"][level][scheme]))]))  # fmt: skip
    return out


def panel_b(d: dict) -> list[str]:
    tc = d["transitions_and_clean_unchanged"]
    out = ["\\multicolumn{5}{l}{\\emph{Corrosion worsening by recorded transition, against unchanged "
           "corrosion of the same region and previous grade}} \\\\"]  # fmt: skip
    for key, label in TRANSITIONS:
        out.append(row(label, [auc(tc[c]["corrosion_transitions"][key]["auroc"]) for c in COHORTS]))
    out.append(row("Worsenings, b to c / d to e / c to d / b to d / c to e",
                   [" / ".join(f"{tc[c]['corrosion_transitions'][k]['worse']:,}" for k, _ in TRANSITIONS)
                    for c in COHORTS]))  # fmt: skip
    out += ["\\addlinespace[2pt]",
            "\\multicolumn{5}{l}{\\emph{Corrosion-only scoring without pair attrition "
            "(non-corrosion answers scored 0; 100\\% of pairs kept)}} \\\\"]  # fmt: skip
    out.append(row("All corrosion worsenings, within region and previous grade",
                   [auc(tc[c]["corrosion_alt_scores"]["same_type_zero"]["worse"]) for c in COHORTS]))
    out.append(row("b to d (two steps in depth)",
                   [auc(tc[c]["corrosion_alt_scores"]["same_type_zero"]["transitions"]["b_to_d"]["auroc"])
                    for c in COHORTS]))
    out.append(row("Corrosion repairs against unchanged corrosion",
                   [auc(tc[c]["corrosion_alt_scores"]["same_type_zero"]["repair"]) for c in COHORTS]))
    out += ["\\addlinespace[2pt]",
            "\\multicolumn{5}{l}{\\emph{Worsening against unchanged damages, within region, type and "
            "previous grade}} \\\\"]  # fmt: skip
    for group, name in (("corrosion", "Corrosion"), ("cracking", "Concrete cracking"), ("all", "All types")):
        out.append(row(f"{name}, against all unchanged",
                       [auc(tc[c]["clean_unchanged"][group]["worse_vs_unchanged"]) for c in COHORTS]))
        out.append(row(f"{name}, against unchanged without stated progression",
                       [auc(tc[c]["clean_unchanged"][group]["worse_vs_clean_unchanged"]) for c in COHORTS]))  # fmt: skip
    out.append(row("Largest absolute change from leaving out stated progression",
                   [num(max(abs(tc[c]["clean_unchanged"][g]["clean_minus_all"]["estimate"])
                            for g in ("corrosion", "cracking", "all"))) for c in COHORTS]))  # fmt: skip
    out.append(row("Unchanged pairs stating progression (\\%), corrosion / cracking / all",
                   [" / ".join(f"{percent(tc[c]['clean_unchanged'][g]['share_stating']):.1f}"
                               for g in ("corrosion", "cracking", "all")) for c in COHORTS]))  # fmt: skip
    return out


def panel_c(d: dict) -> list[str]:
    rc = d["record_consistency"]
    bw = rc["better_without_repair"]
    out = ["\\multicolumn{5}{l}{\\emph{Recorded improvements whose current record mentions a repair or "
           "treatment (\\%)}} \\\\"]  # fmt: skip
    for group, name in (("all", "All types"), ("corrosion", "Corrosion"), ("cracking", "Concrete cracking")):
        out.append(row(name, [pct_complement(bw[c][group]["lacking_repair"]) for c in COHORTS]))
    out.append(row("Recorded improvements, all / corrosion / cracking",
                   [" / ".join(f"{bw[c][g]['lacking_repair']['n']:,}" for g in ("all", "corrosion", "cracking"))
                    for c in COHORTS]))  # fmt: skip

    pv = rc["printed_prev_grade_vs_form"]
    ag, dr = pv["agreement"], pv["direction"]
    out += ["\\addlinespace[2pt]",
            "\\multicolumn{5}{l}{\\emph{Previous grade printed in the FY2024 reports equal to the FY2019 "
            "element form (\\%; keys and bridges in parentheses)}} \\\\"]  # fmt: skip
    for key, name in (("all_keys|all", "All keys"), ("all_keys|corrosion", "Corrosion"),
                      ("all_keys|cracking", "Concrete cracking"), ("all_keys|other", "Other types"),
                      ("previous_photographs_2019|all", "Keys whose previous photograph is from FY2019")):  # fmt: skip
        q = ag[key]
        out.append(row(f"{name} ({q['n']:,} keys; {q['bridges']:,} bridges)", [NA, NA, pct(q), NA]))
    out.append(row("Keys that disagree: printed grade milder / more severe",
                   [NA, NA, f"{dr['printed_milder']:,} / {dr['printed_more_severe']:,}", NA]))  # fmt: skip

    reg, kan = rc["national_registry"], rc["kanto_half_b"]
    out += ["\\addlinespace[2pt]",
            "\\multicolumn{5}{l}{\\emph{Measured values at both inspections, repeated number for number "
            "(nine regions: registry bridges, FY2019 to FY2024)}} \\\\"]  # fmt: skip

    def pair(fn) -> list[str]:  # noqa: ANN001
        return [fn(kan), NA, fn(reg), NA]

    m = "multi_number_repeat"
    out.append(row("Values with two or more numbers, keys", pair(lambda r: f"{r[m]['n']:,}")))
    out.append(row("\\quad repeated (\\%)", pair(lambda r: pct(r[m]))))
    out.append(row("\\quad observed against chance within strata (\\%)",
                   pair(lambda r: f"{percent(r[m]['vs_chance']['observed_in_strata']):.1f} against "
                                  f"{percent(r[m]['vs_chance']['chance_in_strata']):.1f}")))  # fmt: skip
    out.append(row("\\quad difference (points)", pair(lambda r: points(r[m]["vs_chance"]))))
    g = "repeat_when_grade_changed"
    for part, name in (("changed", "Grade changed"), ("unchanged", "Grade unchanged")):
        out.append(row(f"{name}, keys", pair(lambda r, p=part: f"{r[g][p]['n']:,}")))
        out.append(row("\\quad repeated (\\%)", pair(lambda r, p=part: pct(r[g][p]))))
        out.append(row("\\quad above chance within strata (points)",
                       pair(lambda r, p=part: points(r[g][p]["vs_chance"]))))  # fmt: skip
    out.append(row("Grade changed minus unchanged (points)",
                   pair(lambda r: points(r[g]["difference_changed_minus_unchanged"]))))  # fmt: skip
    return out


CAPTION = (
    "\\textbf{Sensitivity checks after the pre-registered tests.} Descriptive; fine-tuned rater; AUROCs with "
    "95\\% intervals from 2,000 bootstraps over site units within regions. "
    "\\textbf{a}, The two national cohorts: repairs (recorded better against unchanged, all types) and "
    "worsening of concrete cracking and of corrosion (recorded worse against unchanged). The first four "
    "rows combine the within-region AUROCs with van Elteren weights (all regions, or the eligible subset), "
    "with equal weight for each region having at least 15 positives and 15 unchanged controls (30 positives "
    "and 15 controls for repairs), or with weights proportional to the region's bridges on that year's "
    "xROAD list. The IPW rows restrict to pre-existing damages (previous grade b--e, matching "
    "Supplementary Table~7) and weight each pair by $1/\\max(p, 0.01)$, where $p$ is the share of the "
    "cohort's pre-existing damages of its region and recorded change, or of its region, recorded change "
    "and previous grade, that became an audited pair; strata are combined either with sample van Elteren "
    "(VE) weights (under which cell weights cancel within region-and-grade strata) or with population "
    "comparable-pair weights $\\tilde{N}_{w,s}\\tilde{N}_{u,s}$. "
    "\\textbf{b}, Corrosion worsenings by recorded grade transition (b to e, 2 to 9 per cohort, omitted), "
    "zero-attrition corrosion-only scoring (non-corrosion answers scored 0 rather than dropped, keeping "
    "100\\% of corrosion pairs), and worsening against all unchanged damages or only those whose record "
    "states no progression (progression label in Kanto and Chubu; keyword class of current notes "
    "nationally). Panel c follows on the next page."
)  # fmt: skip
CONTINUED = (
    "\\textbf{Supplementary Table~\\thetable\\ (continued).} \\textbf{c}, Records only; 95\\% intervals from "
    "bootstraps over site units (bridges for the registry and the printed grades). An improvement "
    "mentions a repair if its current note or finding names a repair, strengthening, repainting, cleaning, "
    "removal, replacement or other treatment, or its note is classed as repaired; a note that a repair is "
    "needed also counts, so these shares are upper bounds. Printed previous grades are matched to the "
    "FY2019 element forms by bridge, span, member, element number and damage type. Measured values: the "
    "Kanto confirmation half and the registry bridges whose FY2019 keys reappeared in FY2024 at a rate of "
    "at least 0.8; the chance level is computed within strata of bridge, damage type and unit as for the "
    "record-only measures (Methods)."
)  # fmt: skip
COHORT_HEAD = " & " + " & ".join(HEADERS) + " \\\\"
LABEL = ">{\\raggedright\\arraybackslash}p{7.4cm}"


def main() -> None:
    d = json.loads(EXTRAS.read_text(encoding="utf-8"))
    chubu = d["cohorts"]["chubu"]
    assert chubu["pairs_in_half"] == CHUBU_PAIRS and chubu["matches_registered"], chubu
    assert d["reweighted_national"]["national_s1_confirm"]["check_cracking_vs_contrast_json"]["equal"]
    lines = [
        "% written by scripts/table_si_extras.py from docs/research/measurements/flagship_round2_extras.json",
        "% Two pages: panels a and b under the caption, panel c on the next page under a heading that",
        "% repeats the table's number (no second caption, so the number and its link stay single).",
        "\\begin{sidewaystable}[p]", "\\singlespacing", "\\centering", "\\footnotesize",
        f"\\caption{{{CAPTION}}}", "\\label{tab:si_extras}", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{5.8cm}llllll}", "\\toprule",
        "& \\multicolumn{3}{c}{FY2024, nine regions} & \\multicolumn{3}{c}{FY2025 cohort} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
        "\\textbf{a} & Repairs & Cracking worsening & Corrosion worsening & Repairs & Cracking worsening & "
        "Corrosion worsening \\\\", "\\midrule", *panel_a(d), "\\bottomrule", "\\end{tabular}",
        "", "\\vspace{10pt}",
        f"\\begin{{tabular}}{{{LABEL}llll}}", "\\toprule", "\\textbf{b}" + COHORT_HEAD, "\\midrule",
        *panel_b(d), "\\bottomrule", "\\end{tabular}", "\\end{sidewaystable}", "",
        "\\begin{sidewaystable}[p]", "\\singlespacing", "\\footnotesize",
        f"\\noindent {CONTINUED}\\par", "\\vspace{8pt}", "\\centering", "\\scriptsize",
        "\\setlength{\\tabcolsep}{3pt}",
        f"\\begin{{tabular}}{{{LABEL}llll}}", "\\toprule", "\\textbf{c}" + COHORT_HEAD, "\\midrule",
        *panel_c(d), "\\bottomrule", "\\end{tabular}", "\\end{sidewaystable}", "",
    ]  # fmt: skip
    out = HERE / "figures" / "si_table_extras.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
