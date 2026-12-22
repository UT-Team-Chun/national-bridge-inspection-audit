"""Source Data for the flagship (Nature Communications): the values plotted in every figure panel.

    ../../../ml/.venv/bin/python scripts/source_data.py [--check]   # from docs/paper/paper_national
    # (needs matplotlib, because the figure scripts are imported, and openpyxl; the system python3 has
    # openpyxl but not matplotlib, the ml/ uv environment has both)
    # writes submission/source_data/Source_Data.xlsx (one sheet per panel, plus README)
    # and submission/source_data/Source_Data_<panel>.csv (one CSV per sheet)

The Data availability statement promises "Source data underlying Figs. 2-6 and Supplementary Figs.
1-5, aggregated by region, damage type and hashed site unit". Fig. 1d (counts by regional bureau) is
included as well, since it is the only data-bearing panel of the schematic Fig. 1.

Every sheet is built from the same committed summaries (docs/research/measurements/**) and with
the same selection rules as the figure script that draws the panel; the figure scripts' own loaders,
constants and helpers are imported (fig_regions.rows/cell, fig_scoring.corrosion/shares,
fig_corrosion.fy2024/fy2025, fig_records.cohorts/spreads, fig_region_control.fy2024/fy2025,
fig_bulk.load/confirm_reading/sides_reading, ...). Where a figure script builds its rows inside a
drawing function, the same loop is repeated here with the script's constants.

Privacy (hard rule): no bridge, office or organization names, no bridge IDs, no coordinates, no photo
file names, no rater names and no host names. Regions are the nine regional bureaus (English names
as in the manuscript); offices appear only as unnamed values sorted by value (Fig. 5b) or as letters
in the order of their means with binned damage counts (Supplementary Fig. 5c, as in the figure);
site units appear only as unlabelled points (Supplementary Fig. 5a). After writing, every output
cell is scanned for Japanese characters, identifier-like column names and host/file patterns; the
script exits with an error if anything is found.

Optional: --check prints a cross-check of selected values against the numbers stated in the
manuscript's legends and text (the expected values are copied here from sections/*.tex).
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # docs/paper/paper_national
sys.dont_write_bytecode = True  # importing the figure scripts must not write scripts/__pycache__
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fig_bulk as FB  # noqa: E402
import fig_chalk as FCH  # noqa: E402
import fig_corrosion as FC  # noqa: E402
import fig_design as FD  # noqa: E402
import fig_floor_shares as FF  # noqa: E402
import fig_markov_triage as FMT  # noqa: E402
import fig_records as FR  # noqa: E402
import fig_region_control as FRC  # noqa: E402
import fig_regions as F2  # noqa: E402
import fig_registry as FG  # noqa: E402
import fig_robustness as FRB  # noqa: E402
import fig_scoring as FS  # noqa: E402

M = F2.M  # docs/research/measurements
OUT = HERE / "submission" / "source_data"
REGIONS = F2.REGIONS  # Japanese bureau name -> English name (as printed in the figures)
TYPES = {"腐食": "Corrosion", "ひびわれ": "Concrete cracking"}
RATER_NOTE = "Fine-tuned rater"
PRIVACY_DEFAULT = ("Aggregated values only; no bridge, office or organization names, bridge IDs, "
                   "coordinates, photo file names, rater names or host names.")  # fmt: skip


@dataclass
class Sheet:
    name: str  # e.g. "Fig2a" (Excel sheet name, also the CSV suffix)
    figure: str  # e.g. "Fig. 2a"
    title: str
    script: str
    inputs: list[str]
    units: str
    n: str
    columns: list[str]
    rows: list[list] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    privacy: str = PRIVACY_DEFAULT

    def header_block(self) -> list[list]:
        block = [[f"Source Data, {self.figure}"], ["Panel", self.title], ["Units", self.units],
                 ["n", self.n], ["Generating script", f"docs/paper/paper_national/scripts/{self.script}"],
                 ["Input files", "; ".join(f"docs/research/measurements/{p}" for p in self.inputs)],
                 ["Privacy", self.privacy]]  # fmt: skip
        block += [["Note", note] for note in self.notes]
        return block


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(M.resolve()))


def en_region(key: str) -> str:
    return REGIONS[key]


def ci(q: dict | None, key: str = "estimate") -> list:
    if not q:
        return [None, None, None]
    return [q.get(key), q.get("low"), q.get("high")]


def clean(label: str) -> str:
    return " ".join(label.replace("\n", " ").split())


# ---------------------------------------------------------------------------------------------
# Fig. 1d
# ---------------------------------------------------------------------------------------------


def fig1d() -> list[Sheet]:
    regions = FD.json.loads((FD.M / "national_s1/explore_regions/regions.json").read_text("utf-8"))
    entries = regions.values() if isinstance(regions, dict) else regions
    national = {FD.REGIONS[e["region"]]: int(e["cross"]) for e in entries}
    kanto = sum(FB.load(FD.M / "p1_audit/half_b_n8/audit.json")["raters"]["E7"]["overall"]["counts"].values())
    chubu = sum(FB.load(FD.M / "chubu/audit/audit.json")["raters"]["E7"]["overall"]["counts"].values())
    s = Sheet("Fig1d", "Fig. 1d", "Data by regional bureau (tiles placed roughly by geography, not a map)",
              "fig_design.py", ["national_s1/explore_regions/regions.json", "p1_audit/half_b_n8/audit.json",
                                "chubu/audit/audit.json"],
              "counts (damage pairs; bridges)",
              f"{sum(national.values()):,} FY2024 national damage pairs; Kanto DB {kanto:,}; Chubu DB {chubu:,}; "
              f"FY2025 cohort {sum(FD.COHORT.get(n, FD.COHORT_OTHERS) for n in FD.TILES if n != 'Kanto'):,} bridges",
              ["Regional bureau", "FY2024 national reports: damage pairs (FY2019 to FY2024)",
               "Bureau database: damage pairs", "FY2025 cohort: bridges"],
              notes=["All ten regional jurisdictions are included in the study.",
                     "Kanto database count is the confirmation (held-out) half of its sites.",
                     "FY2025 cohort bridge counts are design numbers from its pre-specified protocol "
                     "(constants COHORT and COHORT_OTHERS in fig_design.py)."])  # fmt: skip
    for name in FD.TILES:
        s.rows.append([name, national.get(name), kanto if name == "Kanto" else chubu if name == "Chubu" else None,
                       None if name == "Kanto" else FD.COHORT.get(name, FD.COHORT_OTHERS)])  # fmt: skip
    return [s]


# ---------------------------------------------------------------------------------------------
# Fig. 2
# ---------------------------------------------------------------------------------------------


def fig2() -> list[Sheet]:
    data = F2.rows()
    region_inputs = [f"national_s1/explore_regions/{k}/audit.json" for k in range(9)]
    sheets = []
    for letter, title, damage, key, count in F2.PANELS:
        minimum = F2.MIN_REPAIR if count == "better" else F2.MIN_WORSE
        what = "recorded improvements (better)" if count == "better" else "recorded worsenings"
        s = Sheet(f"Fig2{letter}", f"Fig. 2{letter}",
                  f"{clean(title)}: AUROC with 95% site-unit bootstrap interval ({RATER_NOTE}); "
                  + ("damages recorded better against damages recorded unchanged, downward change"
                     if count == "better" else f"{TYPES[damage].lower()}, recorded worse against unchanged"),
                  "fig_regions.py", [p for _, p in F2.COHORTS] + ["national_s1/explore_regions/regions.json"]
                  + region_inputs,
                  "AUROC (dimensionless, 0 to 1)",
                  f"number of {what} per row (column 'n'); rows with n < {minimum} are not plotted ('too few')",
                  ["Row", "Row type", f"n ({what})", "AUROC estimate", "95% CI low", "95% CI high",
                   "Plotted"],
                  notes=["Bootstrap over site units: 10,000 replicates for the pooled cohort rows, 2,000 for "
                         "the region rows of b and c (figure legend).",
                         "Reference lines: 0.5 (no separation); in a also 0.70, the pre-specified regional "
                         "criterion."])  # fmt: skip
        for name, registered, audit in data:
            r = audit["raters"][F2.RATER]
            block = r["overall"] if damage is None else r["by_type"].get(damage)
            n = int(block["counts"].get(count, 0)) if block else 0
            c = F2.cell(audit, damage, key, count)
            kind = "pre-specified cohort (pooled)" if registered else "FY2024 single region (exploratory)"
            if c is None:
                s.rows.append([name, kind, n, None, None, None, f"no (too few, n < {minimum})"])
            else:
                est, lo, hi, n = c
                s.rows.append([name, kind, n, est, lo, hi, "yes"])
        sheets.append(s)
    return sheets


# ---------------------------------------------------------------------------------------------
# Fig. 3 (field-chalk forensics and counterfactual image interventions) and Fig. 4 (scoring)
# ---------------------------------------------------------------------------------------------


def fig3_chalk() -> list[Sheet]:
    inst, cf = FCH.load_data()
    mf = inst["marks_and_chalk_forensics"]
    cohort_names = [("kanto_half_b", "Kanto confirmation half"), ("chubu", "Chubu database"),
                    ("national_fy2024", "Nine regions, FY2024"), ("national_fy2025", "FY2025 cohort")]  # fmt: skip
    b = Sheet("Fig3b", "Fig. 3b",
              f"Longitudinal concrete-cracking worsening AUROCs ({RATER_NOTE}): all pairs, zero width-digit cue "
              "pairs and pure optical chalk-width differences",
              "fig_chalk.py", ["institutional_dynamics.json"], "AUROC (dimensionless, 0 to 1)",
              "concrete-cracking pairs per cohort and stratum (columns)",
              ["Cohort", "Stratum", "Pairs (n)", "Recorded worsenings (n)", "AUROC estimate", "95% CI low",
               "95% CI high"],
              notes=["95% site-unit bootstrap intervals (1,000 replicates)."])  # fmt: skip
    strata = [("vlm_all_pairs", "All cracking pairs (VLM)"),
              ("vlm_on_zero_width_cue_equal_or_absent", "Zero width-digit cue (w1 = w0 or absent)"),
              ("pure_ocr_width_delta_all_pairs", "Written chalk-width difference alone (OCR)")]  # fmt: skip
    for ck, clabel in cohort_names:
        cd = mf[ck]["cracking_causal_decomposition"]["E7"]
        for sk, slabel in strata:
            q = cd[sk]
            b.rows.append([clabel, slabel, q.get("n_pairs"), q.get("n_worse")] + ci(q))

    c = Sheet("Fig3c", "Fig. 3c",
              "Sub-grade visual progression inside officially unchanged concrete-cracking grades (g0 = g1): "
              "AUROC comparing pairs where written chalk width grew (w1 > w0) against pairs where it repeated (w1 = w0), "
              "with expanding-width share evaluated over all dual-width unchanged pairs",
              "fig_chalk.py", ["institutional_dynamics.json"], "AUROC (0 to 1); share (%)",
              "unchanged cracking pairs with parsed widths at both cycles",
              ["Cohort", "Model variant", "Dual-width unchanged pairs (n)", "Chalk width grew pairs (n)",
               "Chalk width repeated pairs (n)", "Share with expanding chalk width (%)",
               "AUROC estimate", "95% CI low", "95% CI high"])  # fmt: skip
    rater_labels = [("E7", "Fine-tuned (27B)"), ("E14", "Reinforcement-learned (27B)"), ("G4", "Gemma 4 (31B)")]
    for ck, clabel in cohort_names:
        block = mf[ck]["cracking_causal_decomposition"]
        unch = mf[ck]["side_by_side_marks"]["cracking"]["same"]
        grew_pct = 100.0 * unch["chalk_width_grew_when_both"]
        dual_n = int(unch["both_width_mm_pairs"])
        for rk, rlabel in rater_labels:
            if rk not in block:
                continue
            q = block[rk]["vlm_unchanged_grade_chalk_grew_vs_equal"]
            np_g, nn_e = q.get("pairs_chalk_grew"), q.get("pairs_chalk_equal")
            c.rows.append([clabel, rlabel, dual_n, np_g, nn_e, grew_pct] + ci(q))

    d = Sheet("Fig3d", "Fig. 3d",
              "Counterfactual single-photograph experiment on 600 FY2025 concrete-cracking photographs: "
              "cross-sectional AUROC for severe grades (d or e against milder grades; one greedy answer per image)",
              "fig_chalk.py", ["national_s1_confirm/chalk_counterfactual.json"], "AUROC (dimensionless, 0 to 1)",
              "600 FY2025 concrete-cracking photographs evaluated across 3 pixel conditions and 4 models",
              ["Model variant", "Image condition", "Photographs (n)", "AUROC estimate", "Spearman rho with grade"])  # fmt: skip
    conds = [("orig", "Unmodified"), ("margin_crop", "Outer 12% border cropped"),
             ("dechalk", "Morphologically chalk-suppressed")]  # fmt: skip
    cf_raters = [("E7", "Fine-tuned (27B)"), ("E14", "RL-tuned (27B)"),
                 ("G4", "Gemma 4 (31B)"), ("Base", "Untuned base (27B)")]  # fmt: skip
    for rk, rlabel in cf_raters:
        gd = cf["raters"][rk]["grade_discrimination_by_version"]
        for vk, vlabel in conds:
            q = gd[vk]["ひびわれ"]
            d.rows.append([rlabel, vlabel, q["n"], q["auroc_severe_de"], q["spearman_with_grade"]])

    e = Sheet("Fig3e", "Fig. 3e",
              "Paired causal visual anchoring on 900 FY2025 photographs: mean severity shift when rendering "
              "synthetic chalk 'W=0.5mm' minus 'W=0.1mm' at identical coordinates",
              "fig_chalk.py", ["national_s1_confirm/chalk_counterfactual.json"],
              "severity shift on 0 to 1 scale (one grade step = 0.25); flip share (%)",
              "600 concrete-cracking photographs and 300 steel-corrosion control photographs",
              ["Model variant", "Damage type", "Photographs (n)", "Mean shift", "95% CI low", "95% CI high",
               "All-photograph greedy flip share (%)"])  # fmt: skip
    for rk, rlabel in cf_raters:
        anc = cf["raters"][rk]["anchoring_w05_minus_w01"]
        flip = 100.0 * anc["greedy_grade_or_type_flip_rate"]
        for jp, en in (("ひびわれ", "Concrete cracking"), ("腐食", "Steel corrosion (control)")):
            q = anc["by_type"][jp]
            e.rows.append([rlabel, en, q["n"]] + ci(q, "mean") + [flip])
    return [b, c, d, e]


def fig4_scoring() -> list[Sheet]:
    inputs = [r for _, r, _ in FS.COHORTS]
    a = Sheet("Fig4a", "Fig. 4a",
              "The nine answers per photograph on photographs recorded as corrosion, by what they name "
              f"({RATER_NOTE}); national cohorts split into Hokkaido and Shikoku and the other regions",
              "fig_scoring.py", inputs, "count of answers; share of answers (%)",
              "answers per row (column 'Answers counted'; nine answers per photograph, unparsed answers excluded)",
              ["Row", "Answers counted"] + [f"Answers naming: {label} (count)" for _, label, _ in FS.CLASSES]
              + [f"Answers naming: {label} (%)" for _, label, _ in FS.CLASSES],
              notes=["Numbers printed in the bars are these percentages rounded to integers (labels only on "
                     "segments of at least 5%)."])  # fmt: skip
    for name, path, _ in FS.COHORTS:  # the loop of fig_scoring.panel_composition
        q = FS.corrosion(path)
        by_region = q.get("composition_by_region")
        rows = []
        if by_region and "focus" in by_region:
            short = "FY2024" if "FY2024" in name else "FY2025"
            rows += [(f"{short}, Hokkaido and Shikoku", by_region["focus"]),
                     (f"{short}, other regions", by_region["other"])]  # fmt: skip
        else:
            total: dict[str, int] = {}
            for counts in q["composition"].values():
                for c, n in counts.items():
                    total[c] = total.get(c, 0) + n
            rows.append((name, total))
        for label, counts in rows:
            shares = FS.shares(counts)
            a.rows.append([label, sum(counts.get(c, 0) for c, _, _ in FS.CLASSES)]
                          + [counts.get(c, 0) for c, _, _ in FS.CLASSES] + [100 * x for x in shares])  # fmt: skip

    sheets = [a]
    for letter, score, text in (("b", "registered", "merged family score (an answer of coating deterioration "
                                 "counts as corrosion at its own grade)"),
                                ("c", "same_type_only", "counting only the answers that name corrosion or no "
                                 "damage")):  # fmt: skip
        s = Sheet(f"Fig4{letter}", f"Fig. 4{letter}",
                  f"Mean score of current photographs by recorded corrosion grade, {text} ({RATER_NOTE})",
                  "fig_scoring.py", inputs, "mean score (0 to 1; one grade step = 0.25)",
                  "current photographs per cohort and grade (column 'Current photographs'; answers / 9)",
                  ["Cohort", "Recorded corrosion grade", "Mean score of current photographs",
                   "Current photographs", "Plotted"],
                  notes=["Grade a (no damage) is in the input but not plotted (the axis shows b to e)."])  # fmt: skip
        for name, path, _ in FS.COHORTS:  # the loop of fig_scoring.panel_grades
            q = FS.corrosion(path)
            m = q["scores"][score]["mean_current_by_grade"]
            for g in "abcde":
                if g not in m:
                    continue
                answers = sum(v for k, v in q["composition"].get(f"current|{g}", {}).items())
                photos = answers // 9 if answers and answers % 9 == 0 else None
                s.rows.append([name, g, m[g], photos, "yes" if g in "bcde" else "no"])
        sheets.append(s)

    d = Sheet("Fig4d", "Fig. 4d",
              "AUROC of recorded worsening of corrosion against damages unchanged at the same previous grade "
              f"in the same region, under three scores ({RATER_NOTE})",
              "fig_scoring.py", inputs, "AUROC (dimensionless, 0 to 1)",
              "recorded corrosion worsenings (column 'Recorded worsenings') among the scored damage pairs",
              ["Cohort", "Score", "Recorded worsenings", "Scored damage pairs", "AUROC estimate", "95% CI low",
               "95% CI high"],
              notes=["95% intervals from 2,000 bootstraps over site units within regions.",
                     "Markers: merged family score, open circle; coating answers left out, open square; corrosion "
                     "answers only, filled diamond."])  # fmt: skip
    e = Sheet("Fig4e", "Fig. 4e",
              "The other regions minus Hokkaido and Shikoku in the corrosion-worsening AUROC, two national "
              f"cohorts, three scores ({RATER_NOTE})",
              "fig_scoring.py", inputs[2:], "difference in AUROC (other regions minus Hokkaido and Shikoku)",
              "as Fig4d, national cohorts",
              ["Cohort", "Score", "Difference estimate", "95% CI low", "95% CI high",
               "AUROC other regions (not plotted)", "AUROC Hokkaido and Shikoku (not plotted)"])  # fmt: skip
    for name, path, _ in FS.COHORTS:
        q = FS.corrosion(path)["scores"]
        for score, label in FS.SCORES:
            w = q[score]["worse"]
            d.rows.append([name, label, w.get("positive"), q[score].get("pairs")] + ci(w))
            if "regions" in q[score] and path in [p for _, p, _ in FS.COHORTS[2:]]:
                reg = q[score]["regions"]
                e.rows.append([name, label] + ci(reg["difference"]) + [reg["other"]["estimate"],
                                                                         reg["focus"]["estimate"]])  # fmt: skip
    return sheets + [d, e]


# ---------------------------------------------------------------------------------------------
# Supplementary Fig. 2 (regional corrosion replication) and Supplementary Fig. 5 (HS records)
# ---------------------------------------------------------------------------------------------


def supp_fig2_corrosion() -> list[Sheet]:
    old, new = FC.fy2024(), FC.fy2025(FC.CONFIRM)
    region_inputs = ["national_s1/explore_regions/regions.json"] + [
        f"national_s1/explore_regions/{k}/audit.json" for k in range(9)]
    a = Sheet("SuppFig2a", "Supplementary Fig. 2a",
              f"AUROC for recorded corrosion worsening by region ({RATER_NOTE}): FY2024 reports (exploratory) "
              "and FY2025 cohort of new bridges (confirmatory)",
              "fig_corrosion.py", region_inputs + [rel(FC.CONFIRM)], "AUROC (dimensionless, 0 to 1)",
              f"recorded corrosion worsenings per region and cohort (column 'n'); cells with n < {FC.MIN_WORSE} "
              "have no symbol",
              ["Region", "Focus region (Hokkaido or Shikoku)", "Cohort", "n (recorded worsenings)",
               "AUROC estimate", "95% CI low", "95% CI high", "Plotted"],
              notes=["Within-region site-unit bootstrap intervals."])  # fmt: skip
    for key, name in FC.REGIONS.items():
        focus = "yes" if key in FC.FOCUS else "no"
        q = old.get(key)
        a.rows.append([name, focus, "FY2024 reports (exploration)", q["worse"] if q else None] + ci(q)
                      + ["yes" if q else f"no (n < {FC.MIN_WORSE})"])  # fmt: skip
        q2 = new["by_region"].get(key, {}).get(FC.CORROSION) if new else None
        a.rows.append([name, focus, "FY2025 cohort (confirmation)", q2["worse"] if q2 else None] + ci(q2)
                      + ["yes" if q2 else f"no (n < {FC.MIN_WORSE})"])  # fmt: skip

    dec = new["decisions"]
    b = Sheet("SuppFig2b", "Supplementary Fig. 2b",
              "The FY2025 cohort's pre-specified contrast: within-region AUROC minus 0.5 for corrosion worsening "
              "in the other seven regions and in Hokkaido and Shikoku, and their difference, with sensitivity "
              f"readings ({RATER_NOTE})",
              "fig_corrosion.py", [rel(FC.CONFIRM)],
              "plotted: AUROC minus 0.5 (groups) or difference in AUROC (Difference row); raw AUROC also given",
              f"recorded corrosion worsenings: other seven regions {new['worse']['corrosion_other']}, Hokkaido and "
              f"Shikoku {new['worse']['corrosion_focus']}",
              ["Row", "Reading", "Plotted estimate", "Plotted 95% CI low", "Plotted 95% CI high",
               "AUROC or difference (raw)", "Raw 95% CI low", "Raw 95% CI high", "One-sided bootstrap p (p_above)"],
              notes=["95% region-stratified site-bootstrap intervals; 'Offices as clusters' resamples offices.",
                     f"Holm-adjusted p (pre-specified decisions): difference (V-H3) p = {dec['V-H3']['p_holm']}; "
                     f"other seven regions above 0.5 (V-H4) p = {dec['V-H4']['p_holm']}; cracking (V-H2) p = "
                     f"{dec['V-H2']['p_holm']}."])  # fmt: skip
    readings = [("Primary", new)] + [(label, new.get(key)) for key, label in (
        ("without_largest_site", "Without largest site"), ("office_clusters", "Offices as clusters"),
        ("worse_b_to_d_only", "b-to-d worsening only"))]  # fmt: skip
    for row_label, key, ref in (("Other seven regions", "corrosion_other", 0.5),
                                ("Hokkaido and Shikoku", "corrosion_focus", 0.5),
                                ("Difference", "corrosion_difference", 0.0)):  # fmt: skip
        for reading, block in readings:
            if not block or key not in block:
                continue
            q = block[key]
            b.rows.append([row_label, reading, q["estimate"] - ref, q["low"] - ref, q["high"] - ref]
                          + ci(q) + [q.get("p_above")])  # fmt: skip
    return [a, b]


def supp_fig5_hs() -> list[Sheet]:
    groups = FB.load(FC.NOTES)["groups"]
    a = Sheet("SuppFig5a", "Supplementary Fig. 5a",
              "Grade changes of recorded corrosion worsenings, Hokkaido and Shikoku against the other seven "
              "regions, FY2024 (records only, no photograph)",
              "fig_hs_records.py", [rel(FC.NOTES)], "share of recorded corrosion worsenings (%)",
              "recorded corrosion worsenings per group (column 'n')",
              ["Group", "n (recorded worsenings)"] + [f"{t} (%)" for t, _ in FC.TRANSITIONS] + ["other (%)"],
              notes=["Bars print these percentages rounded to integers (segments of at least 5%)."])  # fmt: skip
    b = Sheet("SuppFig5b", "Supplementary Fig. 5b",
              "What the findings of unchanged corrosion records say about progression (fixed keyword rule), "
              "Hokkaido and Shikoku against the other seven regions, FY2024",
              "fig_hs_records.py", [rel(FC.NOTES)], "share of unchanged corrosion records (%)",
              "unchanged corrosion records per group (column 'n')",
              ["Group", "n (unchanged records)"] + [f"{f} (%)" for f, _ in FC.FINDINGS],
              notes=["Bars print these percentages rounded to integers (segments of at least 5%)."])  # fmt: skip
    for label, key in FC.GROUPS:  # the loop of fig_corrosion.panel_records
        g = groups[key]
        n_worse = int(g["corrosion_by_change"]["worse"]["n"])
        by = g["worse_corrosion_by_transition"]
        counts = [sum(by.get(f"{part} {t}", {}).get("n", 0) for part in ("rest", "bulk"))
                  for _, t in FC.TRANSITIONS]  # fmt: skip
        a.rows.append([clean(label), n_worse] + [100 * c / n_worse for c in counts]
                      + [100 * (1 - sum(counts) / n_worse)])  # fmt: skip
        same = g["corrosion_by_change"]["same"]
        b.rows.append([clean(label), int(same["n"])]
                      + [100 * sum(same.get(k) or 0.0 for k in keys) for _, keys in FC.FINDINGS])  # fmt: skip
    return [a, b]


# ---------------------------------------------------------------------------------------------
# Fig. 5
# ---------------------------------------------------------------------------------------------


def fig5() -> list[Sheet]:
    a = Sheet("Fig5a", "Fig. 5a",
              "Standard deviation of the random intercept (log-odds of recorded change) between site units "
              "(Kanto) or bridges (nine regions) within an office, with 95% profile-likelihood intervals",
              "fig_records.py", ["p1_panel_forecast/confirm/unit.json", "national_registry/score/score.json"],
              "SD of random intercept (log-odds)", "site units or bridges and offices per row (columns)",
              ["Row", "SD estimate (tau)", "95% CI low", "95% CI high", "Site units or bridges (groups)",
               "Offices (count)"],
              notes=["Dashed reference line: 0.5, the pre-specified threshold.",
                     "Kanto: 12 offices (worsening, site units); nine regions: offices as printed in the "
                     "row label."])  # fmt: skip
    kanto = FB.load(M / "p1_panel_forecast/confirm/unit.json")["outcomes"]["worse"]["heterogeneity"]["table"]
    spread = FB.load(M / "national_registry/score/score.json")["site_spread"]
    offices = [kanto["random_intercept_office"]["groups"], spread["worse_table"]["offices"],
               spread["new_element_table"]["offices"]]  # same order as fig_records.spreads
    for (label, q), n_off in zip(FR.spreads(), offices, strict=True):
        a.rows.append([clean(label), q["tau"], q["low"], q["high"], q.get("groups"), n_off])

    data = FR.cohorts()
    b = Sheet("Fig5b", "Fig. 5b",
              "Within-strata share of measured values repeated digit for digit against the chance level; "
              "individual offices as unnamed points",
              "fig_records.py", ["p1_inherit/confirm_half_b/inherit.json", "national_registry/score/score.json"],
              "share of measured values (%)",
              "; ".join(f"{clean(c['name'])}: {len(c['offices'])} offices" for c in data),
              ["Cohort", "Element", "Office rank (by value, unnamed)", "Value (%)"],
              notes=["Pooled share and chance are within the same strata (damage type and value range); the "
                     "95% interval is chance + bootstrap interval of the difference (bridge clusters).",
                     "Offices are unnamed and listed only in ascending order of their share."],
              privacy=PRIVACY_DEFAULT + " Offices are unnamed values sorted by value; no office key is kept.")  # fmt: skip
    for c in data:
        name = clean(c["name"])
        b.rows += [[name, "Pooled share (bar)", None, 100 * c["share"]],
                   [name, "Pooled share 95% CI low", None, 100 * c["low"]],
                   [name, "Pooled share 95% CI high", None, 100 * c["high"]],
                   [name, "Chance level, same strata (dashed mark)", None, 100 * c["chance"]]]  # fmt: skip
        b.rows += [[name, "One office (point)", i + 1, 100 * v] for i, v in enumerate(c["offices"])]

    inst = FMT.load_inst()
    hb = inst["hierarchical_batch_decomposition"]
    adj_rep = hb.get("lobo_covariate_adjusted_noncolocated_measurement_repeat", {})
    adj_wor = hb.get("lobo_covariate_adjusted_noncolocated_worsening", {})
    c_sheet = Sheet("Fig5c", "Fig. 5c",
                    "Within-office leave-one-bridge-out (LOBO) Spearman rank correlations across 477 Kanto bridges "
                    "for three operational tiers, with non-colocated (>300 m) covariate-adjusted permutation p values",
                    "fig_records.py", ["institutional_dynamics.json"],
                    "Spearman rank correlation rho; permutation p value (2,000 within-office permutations)",
                    "477 Kanto longitudinal panel bridges across 12 offices",
                    ["Grouping tier within regional office", "Outcome", "Bridges tested (n)", "Groups tested (n)",
                     "Within-office excess Spearman rho", "Within-office permutation p",
                     "Non-colocated (>300 m) covariate-adjusted p"])  # fmt: skip
    d_sheet = Sheet("Fig5d", "Fig. 5d",
                    "Degrees-of-freedom-adjusted within-office bridge variance explained by each operational tier "
                    "against photographed change (~2%), plus 41-office national repetition-versus-worsening summary",
                    "fig_records.py", ["institutional_dynamics.json", "flagship_round2_extras.json"],
                    "adjusted within-office variance explained (%); Spearman rho",
                    "422 to 477 Kanto bridges (variance shares); 41 national offices with >= 40 measured and graded keys",
                    ["Tier or summary", "Distinct groups (n)", "Carry-over within-office variance explained (%)",
                     "Worsening within-office variance explained (%)", "National 41-office Spearman rho",
                     "National 41-office p value"])  # fmt: skip
    tiers = [("sub_office", "Maintenance sub-office"),
             ("insp_month", "Inspection year-month"), ("unit", "Site unit")]  # fmt: skip
    for tk, tlabel in tiers:
        rp = hb["lobo_within_office_peer_tests_measurement_repeat"][tk]
        wp = hb["lobo_within_office_peer_tests_worsening"][tk]
        ar_p = adj_rep.get(tk, {}).get("within_office_label_permutation_p")
        aw_p = adj_wor.get(tk, {}).get("within_office_label_permutation_p")
        c_sheet.rows.append([tlabel, "Excess measurement repetition", rp["bridges_tested"],
                             rp["multi_bridge_groups_tested"], rp["spearman_within_office_excess"],
                             rp["within_office_label_permutation_p"], ar_p])  # fmt: skip
        c_sheet.rows.append([tlabel, "Recorded grade worsening", wp["bridges_tested"],
                             wp["multi_bridge_groups_tested"], wp["spearman_within_office_excess"],
                             wp["within_office_label_permutation_p"], aw_p])  # fmt: skip
        rv = hb["measurement_repeat_variance_by_grouping"][tk]["df_adjusted_within_office_var_explained"] * 100.0
        wv = hb["worsening_variance_by_grouping"][tk]["df_adjusted_within_office_var_explained"] * 100.0
        ng = hb["measurement_repeat_variance_by_grouping"][tk]["distinct_office_groups"]
        d_sheet.rows.append([tlabel, ng, rv, wv, None, None])
    oc = inst["deterioration_curve_distortion"]["national_9_regions"]["office_carryover_vs_worsening"]
    d_sheet.rows.append(["Photographed visible change benchmark (reference line)", None, None, 2.0, None, None])
    d_sheet.rows.append(["National offices excess carry-over vs worsening (inset)", oc["offices"], None, None,
                         oc["spearman_office_pi_vs_worsening_rate"], oc["p_value"]])  # fmt: skip
    return [a, b, c_sheet, d_sheet]


# ---------------------------------------------------------------------------------------------
# Fig. 6 (Markov sensitivity and Soundness III gates) and Extended Data Fig. 1 (out-of-sample forecasts)
# ---------------------------------------------------------------------------------------------


def fig6_markov() -> list[Sheet]:
    inst = FMT.load_inst()
    det = inst["deterioration_curve_distortion"]
    sp = inst["soundness_and_policy_impact"]
    nat, kan = det["national_9_regions"], det["kanto"]

    a = Sheet("Fig6a", "Fig. 6a",
              "Sensitivity envelope of five-year Markov mean time to severe damage (d or e) across grade-carry-over "
              "coupling gamma in [0, 1] (pi_grade = gamma * pi_hat)",
              "fig_markov_triage.py", ["institutional_dynamics.json"], "mean years to severe damage (d or e)",
              "53,981 national painted-steel, 43,711 Kanto corrosion and 11,176 national cracking transitions",
              ["Cohort and transition", "Transitions (n)", "Excess repetition pi_hat", "Coupling gamma",
               "Mean years estimate", "95% CI low", "95% CI high"])  # fmt: skip
    specs = [("Painted steel unified, nine regions", nat["steel_unified_coating_corrosion_to_de"],
              float(nat["excess_measurement_carryover_pi"])),
             ("Steel corrosion, Kanto database", kan["corrosion_b_c_to_de"],
              float(kan["excess_measurement_carryover_pi"])),
             ("Concrete cracking, nine regions", nat["cracking_b_c_to_de"],
              float(nat["excess_measurement_carryover_pi"]))]  # fmt: skip
    for lbl, entry, pi_h in specs:
        nv = entry["years_from_initial_to_severe_ci"]["naive"]
        n_tr = entry["transitions_count"]
        for g in (0.0, 0.25, 0.50, 0.75, 1.0):
            sc = 1.0 - g * pi_h
            a.rows.append([lbl, n_tr, pi_h, g, nv["estimate"] * sc, nv["low"] * sc, nv["high"] * sc])

    b = Sheet("Fig6b", "Fig. 6b",
              "Scenario trajectories of cumulative transition probability (%) from minor concrete cracking (grade b) "
              "to severe cracking (d or e) over 0 to 40 years across nine national regions",
              "fig_markov_triage.py", ["institutional_dynamics.json"], "cumulative transition share (%)",
              "11,176 five-year concrete-cracking transitions across 733 national bridges",
              ["Trajectory", "Elapsed years", "Cumulative severe cracking (%)"])  # fmt: skip
    mk = nat["cracking_b_c_to_de"]
    pi_nat = float(nat["excess_measurement_carryover_pi"])
    ter = nat["office_regime_comparison_tertiles"]
    trajs = [("Statutory baseline (gamma = 0)", *FMT.cumulative_curve_gamma(mk["naive_statutory"], pi_nat, 0.0)),
             ("Partial coupling (gamma = 0.25)", *FMT.cumulative_curve_gamma(mk["naive_statutory"], pi_nat, 0.25)),
             ("Partial coupling (gamma = 0.50)", *FMT.cumulative_curve_gamma(mk["naive_statutory"], pi_nat, 0.50)),
             ("Full coupling (gamma = 1.0)", *FMT.cumulative_curve_gamma(mk["naive_statutory"], pi_nat, 1.0)),
             ("Low-carry-over office tertile (empirical)",
              *FMT.cumulative_curve_from_markov(ter["cracking_low_inertia_tertile"])),
             ("High-carry-over office tertile (empirical)",
              *FMT.cumulative_curve_from_markov(ter["cracking_high_inertia_tertile"]))]  # fmt: skip
    for tname, yrs, probs in trajs:
        for yr, pr in zip(yrs, probs, strict=True):
            b.rows.append([tname, yr, pr])

    c = Sheet("Fig6c", "Fig. 6c",
              "Unnamed office Soundness III assignment rates among visually severe bridges (top-three severity >= 0.65) "
              "across 323 Kanto bridges (10 offices) and 605 Chubu bridges (8 offices)",
              "fig_markov_triage.py", ["institutional_dynamics.json"], "Soundness III assignment rate (%)",
              "10 Kanto offices (323 bridges) and 8 Chubu offices (605 bridges)",
              ["Cohort", "Quantity", "Sorted office rank (unnamed)", "Value (%)"],
              privacy=PRIVACY_DEFAULT + " Offices are unnamed values sorted in ascending order.")  # fmt: skip
    for cname, block in (("Kanto database", sp["kanto_soundness_discordance"]),
                         ("Chubu database", sp["chubu_soundness_discordance"])):  # fmt: skip
        rates = sorted(block["office_soundness_III_rates_among_high_visual_severity_bridges"])
        med = sum(rates[len(rates) // 2 - 1 : len(rates) // 2 + 1]) / 2.0 if len(rates) % 2 == 0 else rates[len(rates) // 2]
        c.rows.append([cname, "Office median Soundness III rate on visually severe bridges (bar)", None, 100.0 * med])
        for idx, r in enumerate(rates, start=1):
            c.rows.append([cname, "One office Soundness III rate on visually severe bridges (point)", idx, 100.0 * r])

    return [a, b, c]


def fig7_registry() -> list[Sheet]:
    score_path = "national_registry/score/score.json"
    score = FB.load(M / score_path)
    a = Sheet("ExtDataFig1a", "Extended Data Fig. 1a",
              "Out-of-sample five-year deterioration forecasts scored on FY2024 national records: worsening of "
              "existing damage and new damage on undamaged elements, pooled and by region, with bridge-bootstrap intervals",
              "fig_registry.py", [score_path], "AUROC (dimensionless, 0 to 1)",
              f"events and records per row (columns); rows with fewer than {FG.MIN_EVENTS} events are not plotted",
              ["Region", "Outcome", "Registered model", "Records (n)", "Events", "Bridges (groups)",
               "AUROC estimate", "95% CI low", "95% CI high", "Plotted"])  # fmt: skip
    for outcome, model, label in FG.FORECASTS:
        blocks = [("All nine regions", score[outcome])] + [
            (name, score["by_area"].get(key, {}).get(outcome)) for key, name in FG.REGIONS.items()]
        for name, block in blocks:
            if not block:
                a.rows.append([name, label, FG.MODELS[model], None, None, None, None, None, None, "no (no data)"])
                continue
            shown = block.get("events", 0) >= FG.MIN_EVENTS
            q = block["models"][model]["auroc"]
            a.rows.append([name, label, FG.MODELS[model], block.get("n"), block.get("events"), block.get("groups")]
                          + ci(q) + ["yes" if shown else f"no (< {FG.MIN_EVENTS} events)"])  # fmt: skip

    b = Sheet("ExtDataFig1b", "Extended Data Fig. 1b",
              "Calibration slope with its bridge-bootstrap interval across forecast models for both outcomes",
              "fig_registry.py", [score_path], "calibration slope (1 = calibrated)",
              f"worsening: {score['worse']['n']:,} records, {score['worse']['events']:,} events; new damage: "
              f"{score['new_element']['n']:,} records, {score['new_element']['events']:,} events",
              ["Outcome", "Model", "Registered forecast", "Slope estimate", "95% CI low", "95% CI high"],
              notes=[f"Shaded band: {FG.PASS[0]} to {FG.PASS[1]}."])  # fmt: skip
    for outcome, registered, label in FG.FORECASTS:  # the loop of fig_registry.panel_calibration
        for model, mlabel in FG.MODELS.items():
            if model in score[outcome]["models"]:
                q = score[outcome]["models"][model]["calibration_slope"]
                b.rows.append([label, mlabel, "yes" if model == registered else "no"] + ci(q))
    return [a, b]


# ---------------------------------------------------------------------------------------------
# Supplementary Fig. 1
# ---------------------------------------------------------------------------------------------


def supp_fig1() -> list[Sheet]:
    data = [FRC.fy2024(), FRC.fy2025()]
    # worsening counts (the figure filters on them but does not print them)
    meta = FRC.load("national_s1/explore_regions/regions.json")
    counts24: dict[str, dict] = {}
    for folder, entry in meta.items():
        r = FRC.load(f"national_s1/explore_regions/{folder}/audit.json")["raters"]["E7"]
        counts24[entry["region"]] = {t: int(b["counts"].get("worse", 0)) for t, b in r["by_type"].items()}
    by_region25 = FRC.load("national_s1_confirm/contrast.json")["raters"]["E7"]["by_region"]
    sheets = []
    for t, title in FRC.TYPES:
        letter, text = title.split("  ", 1)
        s = Sheet(f"SuppFig1{letter}", f"Supplementary Fig. 1{letter}",
                  f"Each region's repair AUROC (positive control, x) against its AUROC for recorded worsening of "
                  f"{text.lower()} (y), FY2024 (exploration) and FY2025 cohort ({RATER_NOTE})",
                  "fig_region_control.py",
                  ["national_s1/audit/audit.json", "national_s1/explore_regions/", "national_s1_confirm/audit/audit.json",
                   "national_s1_confirm/contrast.json"],
                  "AUROC (dimensionless, 0 to 1), both axes",
                  f"recorded improvements and recorded worsenings per region (columns); shown only with >= "
                  f"{FRC.MIN_WORSE} worsenings; open symbol when < {FRC.MIN_BETTER} improvements",
                  ["Region", "Cohort", "Recorded improvements (n)", "Repair AUROC (x)", "x 95% CI low",
                   "x 95% CI high", "Recorded worsenings (n)", "Worsening AUROC (y)", "y 95% CI low",
                   "y 95% CI high", "Symbol"],
                  notes=["95% site-unit bootstrap intervals on both axes.",
                         "Reference lines: 0.5 on both axes; 0.70 (dotted) on x."])  # fmt: skip
        for (label, _, _), (repairs, types) in zip(FRC.COHORTS, data, strict=True):
            for key, name in FRC.REGIONS.items():
                rep, wor = repairs.get(key), types.get(key, {}).get(t)
                if not rep or not wor:
                    continue
                q = rep["repair_auroc"]
                better = int(rep["counts"].get("better", 0))
                n_worse = counts24.get(key, {}).get(t) if label.startswith("FY2024") else by_region25[key][t]["worse"]
                s.rows.append([name, label, better] + ci(q) + [n_worse] + ci(wor)
                              + ["filled" if better >= FRC.MIN_BETTER else "open (< 30 improvements)"])  # fmt: skip
        sheets.append(s)
    return sheets


# ---------------------------------------------------------------------------------------------
# Supplementary Fig. 2
# ---------------------------------------------------------------------------------------------


def supp_fig3_robustness() -> list[Sheet]:
    route = FRB.load("national_s1/image_route.json")["E7"]
    chubu = {k: FRB.load(f"chubu/pdf_db/{k}/audit.json")["raters"]["E7"]["overall"] for k in ("pdf", "db")}
    # the rows of fig_robustness.panel_route; route keys are renamed (no host names kept)
    pairs = [("Kanto", "repair", route["pdf_gpu48"], route["db_gpu48"], "repair_auroc", "better"),
             ("Kanto", "worsening", route["pdf_gpu48"], route["db_gpu48"], "worsening_auroc", "worse"),
             ("Chubu", "repair", chubu["pdf"], chubu["db"], "repair_auroc", "better"),
             ("Chubu", "worsening", chubu["pdf"], chubu["db"], "worsening_auroc", "worse")]  # fmt: skip
    a = Sheet("SuppFig3a", "Supplementary Fig. 3a",
              "Image route: the same damages read from the report photographs and from the bureau databases' "
              f"original files, AUROC for recorded repair and recorded worsening ({RATER_NOTE})",
              "fig_robustness.py", ["national_s1/image_route.json", "chubu/pdf_db/pdf/audit.json",
                                    "chubu/pdf_db/db/audit.json"],
              "AUROC (dimensionless, 0 to 1)",
              f"Kanto: {route['damages']} damages ({route['photographs']} photographs; "
              f"{100 * route['same_greedy_label']:.1f}% identical greedy answers); Chubu: "
              f"{sum(chubu['pdf']['counts'].values())} damages",
              ["Row", "Image route", "Damages", "Recorded events (better or worse)", "AUROC estimate",
               "95% CI low", "95% CI high"])  # fmt: skip
    for cohort, quantity, pdf, db_orig, key, count in pairs:
        for route_label, block in (("Report photographs", pdf), ("Database originals", db_orig)):
            a.rows.append([f"{cohort}, {quantity}", route_label, block.get("damages", sum(block["counts"].values())),
                           block["counts"][count]] + ci(block[key]))  # fmt: skip

    same = FRB.load("national_s1/explore_resolution/same_photo.json")["raters"]["E7"]
    b = Sheet("SuppFig3b", "Supplementary Fig. 3b",
              "Photograph size: change in the mean visible severity when the same photographs are re-encoded at "
              f"their own size and reduced to 960 and 640 pixels ({RATER_NOTE})",
              "fig_robustness.py", ["national_s1/explore_resolution/same_photo.json"],
              "change in visible severity (re-encoded minus original; severity on a 0 to 1 scale); share (%)",
              f"{same['r1280']['minus_orig']['n']:,} photographs (all types); "
              f"{same['r1280']['by_type']['腐食']['n']} corrosion photographs",
              ["Size", "Photographs", "Damage types", "Mean change", "95% CI low", "95% CI high",
               "Identical greedy answers (%)"],
              notes=["'Unresized' is the photograph re-encoded at its own size (about 1,280 pixels on the long "
                     "side)."])  # fmt: skip
    sizes = [("r1280", "Unresized (~1,280 px)"), ("r960", "960 px"), ("r640", "640 px")]
    for key, size_label in sizes:  # the loop of fig_robustness.panel_size
        for label, q in (("All types", same[key]["minus_orig"]), ("Corrosion", same[key]["by_type"]["腐食"])):
            b.rows.append([size_label, q["n"], label] + ci(q, "mean") + [100 * same[key]["same_greedy_answer"]])

    cohorts = {"Kanto": "p1_audit/half_b_n8/audit.json", "Chubu": "chubu/audit/audit.json",
               "Nine regions": "national_s1/audit/audit.json",
               "FY2025 cohort": "national_s1_confirm/audit/audit.json"}  # as fig_robustness.panel_raters
    picks = {"Repair": lambda r: r["overall"]["repair_auroc"],
             "Cracking": lambda r: r["by_type"]["ひびわれ"]["worsening_auroc"],
             "Corrosion": lambda r: r["by_type"]["腐食"]["worsening_auroc"]}  # fmt: skip
    c = Sheet("SuppFig3c", "Supplementary Fig. 3c",
              "The fine-tuned (x) and the reinforcement-learned (y) rater's pooled AUROCs for recorded repair, "
              "cracking worsening and corrosion worsening in the four pre-specified cohorts",
              "fig_robustness.py", list(cohorts.values()), "AUROC (dimensionless, 0 to 1)",
              "pooled cohorts (see Fig2a-c for counts)",
              ["Cohort", "Quantity", "Fine-tuned rater AUROC (x)", "Reinforcement-learned rater AUROC (y)",
               "Fine-tuned 95% CI low (not plotted)", "Fine-tuned 95% CI high (not plotted)",
               "Reinforcement-learned 95% CI low (not plotted)", "Reinforcement-learned 95% CI high (not plotted)"],
              notes=["Fine-tuned and reinforcement-learned rater pooled AUROCs."])  # fmt: skip
    for cohort, path in cohorts.items():
        raters = FRB.load(path)["raters"]
        for quantity, pick in picks.items():
            p, q = pick(raters["E7"]), pick(raters["E14"])
            c.rows.append([cohort, quantity, p["estimate"], q["estimate"], p["low"], p["high"], q["low"], q["high"]])
    return [a, b, c]


# ---------------------------------------------------------------------------------------------
# Supplementary Fig. 3
# ---------------------------------------------------------------------------------------------


def supp_fig4_floor() -> list[Sheet]:
    sheets = []
    for letter, (name, file) in zip("abc", FF.COHORTS, strict=True):
        payload = FB.load(FF.M / file)
        rater = payload["raters"]["E7"]
        threshold = payload.get("threshold")
        s = Sheet(f"SuppFig4{letter}", f"Supplementary Fig. 4{letter}",
                  f"{name}: shares of damages recorded worse, unchanged and better whose visible change exceeds the "
                  f"same-inspection noise floor upward (looks heavier) or downward (looks milder) ({RATER_NOTE})",
                  "fig_floor_shares.py", [rel(FF.M / file)], "share of damages (%)",
                  f"{sum(rater['overall'][k]['damages'] for k, _ in FF.GROUPS):,} damages (column 'Damages' per "
                  "recorded change)",
                  ["Recorded change", "Damages", "Direction", "Share estimate (%)", "95% CI low (%)",
                   "95% CI high (%)"],
                  notes=["Intervals from site-unit bootstraps.",
                         "Noise floor: 90th percentile of the absolute difference in visible severity between two "
                         "photographs of one damage at the same inspection"
                         + (f" (threshold in the input: {threshold})." if isinstance(threshold, (int, float))
                            else ".")])  # fmt: skip
        for key, label in FF.GROUPS:  # the loop of fig_floor_shares.main
            block = rater["overall"][key]
            for direction, dlabel in (("up", "Looks heavier"), ("down", "Looks milder")):
                q = block[direction]
                s.rows.append([clean(label), block["damages"], dlabel] + [100 * v for v in ci(q)])
        sheets.append(s)
    return sheets


# ---------------------------------------------------------------------------------------------
# Supplementary Fig. 5
# ---------------------------------------------------------------------------------------------


def size_bin(n: int) -> str:
    return "fewer than 10" if n < 10 else "10 to 49" if n < 50 else "50 or more"  # as fig_bulk.draw_offices


def offices_sheet(name: str, figure: str, title: str, inputs: list[str], block: dict) -> Sheet:
    test = block["office_test"]
    means = sorted(test["office_means"], key=lambda o: o["mean"])
    q = block["bulk_auroc_office_clusters"]
    s = Sheet(name, figure, title, "fig_bulk.py", inputs, "mean placement (0 to 1; 0.5 = no difference)",
              f"{len(means)} offices; {test.get('damages', sum(o['damages'] for o in means))} recorded worsenings "
              "placed",
              ["Office (letter, in the order of its mean)", "Mean placement among other worsenings",
               "Damages (binned, as the symbol size)"],
              notes=[f"{test['above_half']} of {len(means)} offices above 0.5; one-sided t-test across offices: "
                     f"t = {test.get('t'):.4f}, p = {test.get('p'):.4f}.",
                     f"AUROC within region-and-type strata: {q['estimate']:.4f} (office-bootstrap 95% interval "
                     f"{q['low']:.4f} to {q['high']:.4f})."],
              privacy=PRIVACY_DEFAULT + " Offices are letters assigned in the order of their means (not names "
              "or codes), and their damage counts are binned, as in the figure, so that no office can be "
              "recognised from its count.")  # fmt: skip
    for i, o in enumerate(means):
        s.rows.append([chr(ord("A") + i), o["mean"], size_bin(o["damages"])])
    return s


def group_sizes(sizes: dict) -> str:
    names = {"bulk_worse": "bulk-recorded worse", "other_worse": "worse elsewhere", "same": "unchanged",
             "better": "better"}  # fmt: skip
    return "damages per group: " + ", ".join(f"{names.get(k, k)} {v:,}" for k, v in sizes.items())


def sides_sheet(name: str, figure: str, title: str, inputs: list[str], sides: dict, n: str) -> Sheet:
    s = Sheet(name, figure, title, "fig_bulk.py", inputs,
              "excess visible severity (0 to 1 scale; photographs of the same side, type and recorded grade "
              "elsewhere subtracted)", n,
              ["Photograph", "Group", "Excess estimate", "95% CI low", "95% CI high"],
              notes=["Rule's units: office-bootstrap intervals; other groups: site-bootstrap intervals."])  # fmt: skip
    for side in ("previous", "current"):  # the loop of fig_bulk.draw_sides
        for label, key, _, _ in FB.SIDE_GROUPS:
            q = sides["all_types"][side][key]
            plotted = all(math.isfinite(q[k]) for k in ("estimate", "low", "high"))
            s.rows.append([side.capitalize(), label] + (ci(q) if plotted else [None, None, None]))
    return s


def supp_fig6_bulk() -> list[Sheet]:
    S1 = FB.S1
    d = FB.load(S1 / "explore_bulk_all" / "unit_counts.json")
    rule = d["rule"]
    a = Sheet("SuppFig6a", "Supplementary Fig. 6a",
              "Each site unit's number of damage pairs against its share recorded worse, FY2024 (exploratory)",
              "fig_bulk.py", [rel(S1 / "explore_bulk_all" / "unit_counts.json")],
              "damage pairs (count, log axis); share recorded worse (0 to 1)",
              f"{d['units']:,} site units holding {d['pairs']:,} damage pairs; {d['bulk_units']} meet the rule",
              ["Point (anonymous index)", "Damage pairs in the site unit", "Recorded worse",
               "Share recorded worse", "Meets the rule"],
              notes=[f"Rule (shaded area): at least {rule['min_pairs']} pairs and at least {100 * rule['share']:.0f}% "
                     "recorded worse."],
              privacy=PRIVACY_DEFAULT + " The input holds no site-unit identifier (only pairs and worse per "
              "unit); points are listed in order of (pairs, worse) with an anonymous index, so the order "
              "carries no information about the unit.")  # fmt: skip
    pts = sorted((int(n), int(w)) for n, w in d["pairs_and_worse_per_unit"])
    for i, (n, w) in enumerate(pts, start=1):
        share = w / n
        a.rows.append([i, n, w, share, "yes" if n >= rule["min_pairs"] and share >= rule["share"] else "no"])

    groups = {g: FB.load(S1 / "explore_bulk_all" / g / "audit.json")["raters"][FB.RATER] for g in ("bulk", "rest")}
    every = FB.load(S1 / "audit" / "audit.json")["raters"][FB.RATER]
    b = Sheet("SuppFig6b", "Supplementary Fig. 6b",
              "AUROC against unchanged records for bulk-recorded worsenings and other worsenings, and for corrosion "
              f"worsening without the bulk units, FY2024 ({RATER_NOTE})",
              "fig_bulk.py", [rel(S1 / "explore_bulk_all" / "bulk" / "audit.json"),
                              rel(S1 / "explore_bulk_all" / "rest" / "audit.json"), "national_s1/audit/audit.json"],
              "AUROC (dimensionless, 0 to 1)", "recorded worsenings per row (column 'n worse')",
              ["Row", "n worse", "AUROC estimate", "95% CI low", "95% CI high"],
              notes=["Site-unit bootstrap intervals."])  # fmt: skip
    for label, block in (("Rule's units, all types", groups["bulk"]["overall"]),
                         ("Elsewhere, all types", groups["rest"]["overall"]),
                         ("Rule's units, corrosion", groups["bulk"]["by_type"]["腐食"]),
                         ("Elsewhere, corrosion", groups["rest"]["by_type"]["腐食"]),
                         ("All units, corrosion", every["by_type"]["腐食"])):  # rows of fig_bulk.panel_auroc
        b.rows.append([label, int(block["counts"]["worse"])] + ci(block["worsening_auroc"]))

    c = offices_sheet("SuppFig6c", "Supplementary Fig. 6c",
                      "Office means of the placement of bulk-recorded worsenings among other worsenings of the same "
                      "region and type, FY2024 (exploratory)",
                      [rel(S1 / "explore_bulk_db" / "nat-site.json")],
                      FB.load(S1 / "explore_bulk_db" / "nat-site.json")["cohorts"]["all"][FB.RATER])
    sides24_all = FB.load(S1 / "explore_bulk_sides" / "sides_v3.json")["raters"][FB.RATER]
    d_sheet = sides_sheet("SuppFig6d", "Supplementary Fig. 6d",
                          "Excess visible severity of the previous and the current photographs of bulk-recorded "
                          "worsenings and of other groups, FY2024 (exploratory)",
                          [rel(S1 / "explore_bulk_sides" / "sides_v3.json")], sides24_all["national"],
                          f"{sides24_all['reading_counts']['damages']} bulk-recorded worsenings with comparison "
                          f"photographs on both sides; {group_sizes(sides24_all['group_sizes'])}")
    out = [a, b, c, d_sheet]

    bulk25 = FB.load(FB.CONFIRM / "bulk.json")["raters"][FB.RATER]
    test = bulk25["summary"]["office_test"]
    why = FB.confirm_reading(bulk25["summary"], test["enough_to_read"], test)
    if why is None:
        out.append(offices_sheet("SuppFig6e", "Supplementary Fig. 6e",
                                 "As c, in the FY2025 cohort of new bridges (pre-specified description)",
                                 [rel(FB.CONFIRM / "bulk.json")], bulk25))  # as fig_bulk.panel_confirm_offices
    sides25 = FB.load(FB.CONFIRM / "sides.json")["raters"][FB.RATER]
    if FB.sides_reading(sides25) is None:
        out.append(sides_sheet("SuppFig6f", "Supplementary Fig. 6f",
                               "As d, in the FY2025 cohort of new bridges (pre-specified description)",
                               [rel(FB.CONFIRM / "sides.json")], sides25["national"],
                               f"{sides25['summary']['reading_counts']['damages']} bulk-recorded worsenings with "
                               f"comparison photographs on both sides; {group_sizes(sides25['group_sizes'])}"))
    return out


# ---------------------------------------------------------------------------------------------
# Output, privacy scan, cross-check
# ---------------------------------------------------------------------------------------------


def all_sheets() -> list[Sheet]:
    return (fig1d() + fig2() + fig3_chalk() + fig4_scoring() + fig5() + fig6_markov() + fig7_registry()
            + supp_fig1() + supp_fig2_corrosion() + supp_fig3_robustness() + supp_fig4_floor()
            + supp_fig5_hs() + supp_fig6_bulk())


def cells(sheet: Sheet) -> list[list]:
    return sheet.header_block() + [[]] + [sheet.columns] + sheet.rows


def readme(sheets: list[Sheet]) -> list[list]:
    rows = [["Source Data for: Physical decay and institutional memory in national bridge-inspection records"],
            ["Contents", "One sheet per figure panel with data (Figs. 1d, 2-6, Extended Data Fig. 1 and Supplementary "
             "Figs. 1-6); each sheet starts with a block describing the panel, units, n, generating script and inputs, "
             "followed by the plotted values (points, bars, intervals). The same tables are given as CSV files "
             "(Source_Data_<sheet>.csv)."],
            ["Generated by", "docs/paper/paper_national/scripts/source_data.py from the committed summaries in "
             "docs/research/measurements (the same inputs and selection rules as the figure scripts)."],
            ["Privacy", "Aggregated by region, damage type and recorded change. No bridge, office or organization "
             "names, bridge IDs, coordinates, photo file names, rater names or host names. Offices appear only as "
             "unnamed sorted values or letters; site units only as unlabelled points."],
            ["Not included", "Figs. 1a-1c and Fig. 3a are schematics or anonymized inspection close-ups (Figs. 1a,b and "
             "3a) without tabular data."],
            [], ["Sheet", "Figure panel", "Description"]]  # fmt: skip
    rows += [[s.name, s.figure, s.title] for s in sheets]
    return rows


JAPANESE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uff00-\uffef]")
ID_FIELDS = {"name", "names", "office", "office_name", "office_id", "bridge", "bridge_id", "bridge_name", "id",
             "unit_id", "site_id", "lat", "lon", "lng", "latitude", "longitude", "photo", "photo_file", "filename",
             "file", "path", "rater", "rater_name", "host", "hostname", "company"}  # fmt: skip
LOOSE_TOKENS = re.compile(r"\b(name|office|bridge|lat|lon|latitude|longitude|photo|file|rater|host)", re.I)
PATTERNS = [re.compile(p, re.I) for p in (
    r"\.(jpe?g|png|tiff?|heic|gif)\b", r"\b(gpu48_node|miyabi|wisteria|abci|tsubame)\b", r"\.local\b",
    r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", r"jimusho|kokudo|事務所", r"/Users/", r"\bdata/xroad")]  # fmt: skip


def privacy_scan(tables: dict[str, list[list]], sheets: list[Sheet]) -> tuple[list[str], list[str]]:
    """Hard findings (must be empty) and informational column-name matches."""
    hard, info = [], []
    for name, table in tables.items():
        for r, row in enumerate(table, start=1):
            for c, v in enumerate(row, start=1):
                if not isinstance(v, str):
                    continue
                if JAPANESE.search(v):
                    hard.append(f"{name} R{r}C{c}: Japanese characters: {v[:60]!r}")
                for p in PATTERNS:
                    if p.search(v):
                        hard.append(f"{name} R{r}C{c}: pattern {p.pattern}: {v[:60]!r}")
    for s in sheets:
        for col in s.columns:
            token = re.sub(r"[^a-z_]", "", col.lower().replace(" ", "_"))
            if token in ID_FIELDS:
                hard.append(f"{s.name}: identifier-like column {col!r}")
            elif LOOSE_TOKENS.search(col):
                info.append(f"{s.name}: column {col!r}")
    return hard, info


def write(sheets: list[Sheet]) -> tuple[list[str], list[str]]:
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {"README": readme(sheets)} | {s.name: cells(s) for s in sheets}
    hard, info = privacy_scan(tables, sheets)
    if hard:
        for h in hard:
            print("PRIVACY:", h, file=sys.stderr)
        raise SystemExit("privacy scan failed; nothing written")
    for name, table in tables.items():
        if name == "README":
            continue
        with (OUT / f"Source_Data_{name}.csv").open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(table)
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font
        from openpyxl.utils import get_column_letter
    except ImportError:
        print("openpyxl not installed: CSV files only", file=sys.stderr)
        return hard, info
    wb = Workbook()
    wb.remove(wb.active)
    bold = Font(bold=True)
    for name, table in tables.items():
        ws = wb.create_sheet(name)
        for row in table:
            ws.append(row)
        ws["A1"].font = Font(bold=True, size=12)
        if name == "README":
            for cell in ws[7]:
                cell.font = bold
            for cell in ws["A"]:
                cell.font = bold
        else:
            s = next(x for x in sheets if x.name == name)
            header_rows = len(s.header_block())
            for r in range(2, header_rows + 1):
                ws.cell(r, 1).font = bold
                ws.cell(r, 2).alignment = Alignment(wrap_text=False)
            col_row = header_rows + 2
            for cell in ws[col_row]:
                cell.font = bold
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            ws.freeze_panes = ws.cell(col_row + 1, 1)
            for j in range(1, len(s.columns) + 1):
                ws.column_dimensions[get_column_letter(j)].width = 22 if j > 1 else 34
    wb.save(OUT / "Source_Data.xlsx")
    return hard, info


# Values stated in the manuscript (sections/02_results.tex, 06_figure_legends.tex, si.tex, si_notes.tex),
# copied here with where they are stated, and compared with the Source Data (--check). Each check:
# (label, getter(by) -> value, test, where stated); test is ("approx", expected, tolerance) with the
# tolerance half a unit of the last printed digit, ("in", low, high) for a stated range, or ("eq", expected).


def rows_of(by: dict, sheet: str, where: dict | None = None) -> list[dict]:
    s = by[sheet]
    out = [dict(zip(s.columns, r, strict=True)) for r in s.rows]
    return [r for r in out if all(r[k] == v for k, v in (where or {}).items())]


def get(sheet: str, column: str, **where: str):  # noqa: ANN201
    """Getter of one cell; keyword names are column names with spaces as underscores."""
    def f(by: dict) -> object:
        s = by[sheet]
        w = {next(c for c in s.columns if c.replace(" ", "_") == k or c == k): v for k, v in where.items()}
        found = rows_of(by, sheet, w)
        return found[0][column] if found else "row not found"
    return f


def pct_coating(by: dict, cohort_rows: list[str]) -> float:
    rs = [r for r in rows_of(by, "Fig4a") if r["Row"] in cohort_rows]
    return 100 * sum(r["Answers naming: Coating deterioration (count)"] for r in rs) / sum(
        r["Answers counted"] for r in rs)


def grade(by: dict, sheet: str, cohort: str, g: str) -> float:
    return get(sheet, "Mean score of current photographs", Cohort=cohort, Recorded_corrosion_grade=g)(by)


def rise(by: dict, sheet: str, cohort: str) -> float:
    return grade(by, sheet, cohort, "d") - grade(by, sheet, cohort, "b")


COHORTS3 = ["Kanto", "Chubu", "Nine regions, FY2024", "FY2025 cohort"]
E, LO, HI = "AUROC estimate", "95% CI low", "95% CI high"
N2W = "n (recorded worsenings)"
REG24, REG25 = "FY2024 reports (exploration)", "FY2025 cohort (confirmation)"
FY24ROWS = list(REGIONS.values())
WORSE, NEW = "Worsening of a recorded damage", "New damage on an undamaged element"
A3, A2, A1 = 0.0005, 0.005, 0.05


def fig2_regions(by: dict, sheet: str) -> list[dict]:
    return [r for r in rows_of(by, sheet) if r["Row"] in FY24ROWS and r["Plotted"] == "yes"]


def repair_regions(by: dict, cohort: str) -> dict[str, dict]:
    out = {}
    for sheet in ("SuppFig1a", "SuppFig1b"):
        for r in rows_of(by, sheet, {"Cohort": cohort}):
            out[r["Region"]] = r
    return out


def fig4b(by: dict, row: str, reading: str, column: str) -> float:
    return get("SuppFig2b", column, Row=row, Reading=reading)(by)


def share(sheet: str, change: str, direction: str, column: str = "Share estimate (%)"):  # noqa: ANN201
    return get(sheet, column, Recorded_change=change, Direction=direction)


def total_damages(by: dict, sheet: str) -> int:
    return sum({r["Recorded change"]: r["Damages"] for r in rows_of(by, sheet)}.values())


CHECKS = [
    # Fig. 1d (legend)
    *[(f"Fig1d {name} FY2024 damage pairs", get("Fig1d", "FY2024 national reports: damage pairs (FY2019 to FY2024)",
                                               Regional_bureau=name), ("eq", n), "Fig. 1d legend")
      for name, n in (("Hokkaido", 5453), ("Tohoku", 398), ("Hokuriku", 682), ("Chubu", 820), ("Kinki", 743),
                      ("Chugoku", 701), ("Shikoku", 684), ("Kyushu", 2288), ("Okinawa", 1191))],
    ("Fig1d total FY2024 damage pairs", lambda by: sum(r["FY2024 national reports: damage pairs (FY2019 to FY2024)"]
                                                       or 0 for r in rows_of(by, "Fig1d")), ("eq", 12960),
     "Fig. 1d legend; Results"),
    ("Fig1d Kanto DB pairs", get("Fig1d", "Bureau database: damage pairs", Regional_bureau="Kanto"), ("eq", 3541),
     "Fig. 1d legend"),
    ("Fig1d Chubu DB pairs", get("Fig1d", "Bureau database: damage pairs", Regional_bureau="Chubu"), ("eq", 7692),
     "Fig. 1d legend"),
    ("Fig1d FY2025 cohort bridges", lambda by: sum(r["FY2025 cohort: bridges"] or 0 for r in rows_of(by, "Fig1d")),
     ("eq", 2354), "Fig. 1d legend; Results l.64"),
    # Fig. 2
    *[(f"Fig2a {row}", get("Fig2a", E, Row=row), ("approx", x, A3), "Results l.25")
      for row, x in (("Kanto database (held-out half)", 0.785), ("Chubu database", 0.760),
                     ("Nine regions, FY2024 reports (pooled)", 0.730), ("FY2025 cohort (pooled over regions)", 0.750))],
    ("Fig2a Hokkaido FY2024 repair", get("Fig2a", E, Row="Hokkaido"), ("approx", 0.594, A3), "Results l.27"),
    ("Fig2a FY2024 regions (>=30 improvements) with repair AUROC < 0.70",
     lambda by: f"{sum(r[E] < 0.70 for r in fig2_regions(by, 'Fig2a'))} of {len(fig2_regions(by, 'Fig2a'))}",
     ("eq", "3 of 7"), "Results l.27"),
    ("Fig2a every FY2024 region lower bound > 0.5", lambda by: all(r[LO] > 0.5 for r in fig2_regions(by, "Fig2a")),
     ("eq", True), "Results l.27"),
    *[(f"Fig2b {row}", get("Fig2b", E, Row=row), ("approx", x, A3), "Results l.29")
      for row, x in (("Kanto database (held-out half)", 0.746), ("Chubu database", 0.701),
                     ("Nine regions, FY2024 reports (pooled)", 0.702))],
    *[(f"Fig2b {row} n", get("Fig2b", "n (recorded worsenings)", Row=row), ("eq", n), "Results l.29")
      for row, n in (("Kanto database (held-out half)", 31), ("Chubu database", 134),
                     ("Nine regions, FY2024 reports (pooled)", 207))],
    ("Fig2b Hokkaido FY2024 cracking", get("Fig2b", E, Row="Hokkaido"), ("approx", 0.652, A3), "Results l.59"),
    ("Fig2b Shikoku FY2024 cracking", get("Fig2b", E, Row="Shikoku"), ("approx", 0.749, A3), "Results l.59"),
    *[(f"Fig2c {row}", get("Fig2c", E, Row=row), ("approx", x, A3), "Results l.37-39")
      for row, x in (("Kanto database (held-out half)", 0.639), ("Chubu database", 0.566),
                     ("Nine regions, FY2024 reports (pooled)", 0.526), ("FY2025 cohort (pooled over regions)", 0.594))],
    *[(f"Fig2c {row} n", get("Fig2c", "n (recorded worsenings)", Row=row), ("eq", n), "Results l.37-39")
      for row, n in (("Kanto database (held-out half)", 134), ("Chubu database", 344),
                     ("Nine regions, FY2024 reports (pooled)", 584), ("FY2025 cohort (pooled over regions)", 836))],
    ("Fig2c FY2025 low", get("Fig2c", LO, Row="FY2025 cohort (pooled over regions)"), ("approx", 0.555, A3),
     "Results l.39"),
    ("Fig2c FY2025 high", get("Fig2c", HI, Row="FY2025 cohort (pooled over regions)"), ("approx", 0.632, A3),
     "Results l.39"),
    # Fig. 3 (field-chalk forensics & counterfactuals)
    ("Fig3b FY2025 zero width cue AUROC",
     get("Fig3b", E, Cohort="FY2025 cohort", Stratum="Zero width-digit cue (w1 = w0 or absent)"),
     ("approx", 0.665, A3), "Results"),
    ("Fig3b Kanto zero width cue AUROC",
     get("Fig3b", E, Cohort="Kanto confirmation half", Stratum="Zero width-digit cue (w1 = w0 or absent)"),
     ("approx", 0.726, A3), "Results"),
    ("Fig3d Fine-tuned unmodified AUROC",
     get("Fig3d", E, Model_variant="Fine-tuned (27B)", Image_condition="Unmodified"),
     ("approx", 0.764, A3), "Results"),
    ("Fig3d Fine-tuned border-cropped AUROC",
     get("Fig3d", E, Model_variant="Fine-tuned (27B)", Image_condition="Outer 12% border cropped"),
     ("approx", 0.753, A3), "Results"),
    ("Fig3d Fine-tuned chalk-suppressed AUROC",
     get("Fig3d", E, Model_variant="Fine-tuned (27B)", Image_condition="Morphologically chalk-suppressed"),
     ("approx", 0.664, A3), "Results"),
    ("Fig3e Base cracking shift",
     get("Fig3e", "Mean shift", Model_variant="Untuned base (27B)", Damage_type="Concrete cracking"),
     ("approx", 0.107, A3), "Results"),
    ("Fig3e RL-tuned cracking shift",
     get("Fig3e", "Mean shift", Model_variant="RL-tuned (27B)", Damage_type="Concrete cracking"),
     ("approx", 0.190, A3), "Results"),
    # Fig. 4 (corrosion-coating boundary)
    ("Fig4a Kanto coating answers (%)", lambda by: pct_coating(by, ["Kanto"]), ("approx", 6, 0.5), "Results"),
    ("Fig4a outside Kanto coating answers, cohort level (%), lowest",
     lambda by: min(pct_coating(by, ["Chubu"]), pct_coating(by, ["FY2024, Hokkaido and Shikoku", "FY2024, other regions"]),
                    pct_coating(by, ["FY2025, Hokkaido and Shikoku", "FY2025, other regions"])),
     ("approx", 13, 0.5), "Results"),
    ("Fig4a outside Kanto coating answers, cohort level (%), highest",
     lambda by: max(pct_coating(by, ["Chubu"]), pct_coating(by, ["FY2024, Hokkaido and Shikoku", "FY2024, other regions"]),
                    pct_coating(by, ["FY2025, Hokkaido and Shikoku", "FY2025, other regions"])),
     ("approx", 27, 0.5), "Results"),
    ("Fig4a FY2024 Hokkaido and Shikoku coating (%)", lambda by: pct_coating(by, ["FY2024, Hokkaido and Shikoku"]),
     ("approx", 35, 0.5), "Results"),
    ("Fig4a FY2024 other regions coating (%)", lambda by: pct_coating(by, ["FY2024, other regions"]),
     ("approx", 12, 0.5), "Results"),
    ("Fig4b Kanto rise b to d", lambda by: rise(by, "Fig4b", "Kanto"), ("approx", 0.15, A2), "Results"),
    ("Fig4b largest rise b to d outside Kanto", lambda by: max(rise(by, "Fig4b", c) for c in COHORTS3[1:]),
     ("in", -1, 0.06 + A2), "Results"),
    *[(f"Fig4b {c} grade b", lambda by, c=c: grade(by, "Fig4b", c, "b"), ("in", 0.45 - A2, 0.50 + A2),
       "Results") for c in COHORTS3[2:]],
    ("Fig4c smallest rise b to d", lambda by: min(rise(by, "Fig4c", c) for c in COHORTS3), ("approx", 0.20, A2),
     "Results"),
    ("Fig4c largest rise b to d", lambda by: max(rise(by, "Fig4c", c) for c in COHORTS3), ("approx", 0.29, A2),
     "Results"),
    *[(f"Fig4d {c} corrosion answers only", get("Fig4d", E, Cohort=c, Score="Corrosion answers only"),
       ("approx", x, A3), "Results") for c, x in zip(COHORTS3, (0.635, 0.657, 0.619, 0.615), strict=True)],
    ("Fig4d FY2024 corrosion answers only low", get("Fig4d", LO, Cohort="Nine regions, FY2024",
                                                    Score="Corrosion answers only"), ("approx", 0.571, A3), "Results"),
    ("Fig4d FY2024 corrosion answers only high", get("Fig4d", HI, Cohort="Nine regions, FY2024",
                                                     Score="Corrosion answers only"), ("approx", 0.662, A3), "Results"),
    ("Fig4d FY2025 corrosion answers only low", get("Fig4d", LO, Cohort="FY2025 cohort", Score="Corrosion answers only"),
     ("approx", 0.582, A3), "Results"),
    ("Fig4d FY2025 corrosion answers only high", get("Fig4d", HI, Cohort="FY2025 cohort", Score="Corrosion answers only"),
     ("approx", 0.649, A3), "Results"),
    *[(f"Fig4d {c} merged score", get("Fig4d", E, Cohort=c, Score="Merged family score"), ("in", 0.52 - A2, 0.63 + A2),
       "Results") for c in COHORTS3],
    *[(f"Fig4e FY2024 merged {col}", get("Fig4e", col, Cohort="Nine regions, FY2024", Score="Merged family score"),
       ("approx", x, A3), "Supp. Table 2") for col, x in (("Difference estimate", 0.156), (LO, 0.022), (HI, 0.255))],
    *[(f"Fig4e FY2025 merged {col}", get("Fig4e", col, Cohort="FY2025 cohort", Score="Merged family score"),
       ("approx", x, A3), "Results") for col, x in (("Difference estimate", 0.046), (LO, -0.040), (HI, 0.130))],
    *[(f"Fig4e FY2024 corrosion answers only {col}", get("Fig4e", col, Cohort="Nine regions, FY2024",
                                                          Score="Corrosion answers only"),
       ("approx", x, A3), "Results") for col, x in (("Difference estimate", 0.079), (LO, -0.006), (HI, 0.159))],
    *[(f"Fig4e FY2025 {s}", get("Fig4e", "Difference estimate", Cohort="FY2025 cohort", Score=s),
       ("in", 0.04 - A2, 0.07 + A2), "Results")
      for s in ("Merged family score", "Coating answers left out", "Corrosion answers only")],
    # Supplementary Fig. 2 (regional corrosion replication)
    *[(f"SuppFig2a {reg} FY2024 {col}", get("SuppFig2a", col, Region=reg, Cohort=REG24), test, "Supp. Fig. 2a")
      for reg, col, test in (("Hokkaido", E, ("approx", 0.458, A3)), ("Hokkaido", LO, ("approx", 0.326, A3)),
                             ("Hokkaido", HI, ("approx", 0.600, A3)), ("Hokkaido", N2W, ("eq", 149)),
                             ("Shikoku", E, ("approx", 0.439, A3)), ("Shikoku", LO, ("approx", 0.344, A3)),
                             ("Shikoku", HI, ("approx", 0.632, A3)), ("Shikoku", N2W, ("eq", 135)))],
    ("SuppFig2a FY2024 other regions plotted (n >= 15)",
     lambda by: len([r for r in rows_of(by, "SuppFig2a", {"Cohort": REG24, "Plotted": "yes", "Focus region (Hokkaido or Shikoku)": "no"})]),
     ("eq", 6), "Supp. Fig. 2a"),
    ("SuppFig2a FY2024 other six, lowest AUROC",
     lambda by: min(r[E] for r in rows_of(by, "SuppFig2a", {"Cohort": REG24, "Plotted": "yes",
                                                            "Focus region (Hokkaido or Shikoku)": "no"})),
     ("approx", 0.56, A2), "Supp. Fig. 2a"),
    ("SuppFig2a FY2024 other six, highest AUROC",
     lambda by: max(r[E] for r in rows_of(by, "SuppFig2a", {"Cohort": REG24, "Plotted": "yes",
                                                            "Focus region (Hokkaido or Shikoku)": "no"})),
     ("approx", 0.69, A2), "Supp. Fig. 2a"),
    *[(f"SuppFig2a {reg} FY2025 {col}", get("SuppFig2a", col, Region=reg, Cohort=REG25), test, "Supp. Fig. 2a")
      for reg, col, test in (("Hokkaido", E, ("approx", 0.620, A3)), ("Hokkaido", LO, ("approx", 0.573, A3)),
                             ("Hokkaido", HI, ("approx", 0.664, A3)), ("Hokkaido", N2W, ("eq", 478)),
                             ("Shikoku", E, ("approx", 0.493, A3)), ("Shikoku", LO, ("approx", 0.406, A3)),
                             ("Shikoku", HI, ("approx", 0.573, A3)), ("Shikoku", N2W, ("eq", 160)))],
    ("SuppFig2a Chugoku FY2025 interval low", get("SuppFig2a", LO, Region="Chugoku", Cohort=REG25), ("approx", 0.11, A2),
     "fig_corrosion.py docstring"),
    ("SuppFig2a Chugoku FY2025 interval high", get("SuppFig2a", HI, Region="Chugoku", Cohort=REG25), ("approx", 0.96, A2),
     "fig_corrosion.py docstring"),
    ("SuppFig2b other seven regions AUROC", lambda by: fig4b(by, "Other seven regions", "Primary", "AUROC or difference (raw)"),
     ("approx", 0.594, A3), "Results"),
    *[(f"SuppFig2b Hokkaido and Shikoku {col}", lambda by, col=col: fig4b(by, "Hokkaido and Shikoku", "Primary", col),
       ("approx", x, A3), "Results")
      for col, x in (("AUROC or difference (raw)", 0.591), ("Raw 95% CI low", 0.547), ("Raw 95% CI high", 0.633))],
    *[(f"SuppFig2b difference {col}", lambda by, col=col: fig4b(by, "Difference", "Primary", col), ("approx", x, A3),
       "Results") for col, x in (("Plotted estimate", 0.003), ("Plotted 95% CI low", -0.069),
                                 ("Plotted 95% CI high", 0.077))],
    ("SuppFig2b sensitivity differences, lowest",
     lambda by: min(r["Plotted estimate"] for r in rows_of(by, "SuppFig2b", {"Row": "Difference"}) if r["Reading"] != "Primary"),
     ("approx", -0.003, A3), "Supp. Fig. 2b"),
    ("SuppFig2b sensitivity differences, highest",
     lambda by: max(r["Plotted estimate"] for r in rows_of(by, "SuppFig2b", {"Row": "Difference"}) if r["Reading"] != "Primary"),
     ("approx", 0.003, A3), "Supp. Fig. 2b"),
    ("SuppFig2b sensitivity upper limits, lowest",
     lambda by: min(r["Plotted 95% CI high"] for r in rows_of(by, "SuppFig2b", {"Row": "Difference"}) if r["Reading"] != "Primary"),
     ("approx", 0.073, A3), "Supp. Fig. 2b"),
    ("SuppFig2b sensitivity upper limits, highest",
     lambda by: max(r["Plotted 95% CI high"] for r in rows_of(by, "SuppFig2b", {"Row": "Difference"}) if r["Reading"] != "Primary"),
     ("approx", 0.080, A3), "Supp. Fig. 2b"),
    ("SuppFig2b Holm p, difference (V-H3)", lambda by: FC.fy2025(FC.CONFIRM)["decisions"]["V-H3"]["p_holm"],
     ("approx", 0.448, A3), "Supp. Fig. 2b"),
    ("SuppFig2b Holm p, other seven above 0.5 (V-H4)", lambda by: FC.fy2025(FC.CONFIRM)["decisions"]["V-H4"]["p_holm"],
     ("approx", 0.002, A3), "Supp. Fig. 2b"),
    # Fig. 5
    *[(f"Fig5a {row}", get("Fig5a", "SD estimate (tau)", Row=row), ("approx", x, A2), "Results l.79")
      for row, x in (("Nine regions, worsening (774 bridges, 76 offices)", 1.23),
                     ("Nine regions, new damage (1,024 bridges, 77 offices)", 1.14),
                     ("Kanto, worsening (site units, 12 offices)", 1.17))],
    ("Fig5a Kanto site units", get("Fig5a", "Site units or bridges (groups)", Row="Kanto, worsening (site units, 12 offices)"),
     ("eq", 151), "Fig. 5a legend; Results l.79"),
    ("Fig5a every lower bound > 0.5", lambda by: all(r["95% CI low"] > 0.5 for r in rows_of(by, "Fig5a")), ("eq", True),
     "Results l.79"),
    *[(f"Fig5b {c} {el}", get("Fig5b", "Value (%)", Cohort=c, Element=el), ("approx", x, A1), "Fig. 5b legend")
      for c, el, x in (("Kanto database (held-out half)", "Pooled share (bar)", 53.5),
                       ("Kanto database (held-out half)", "Chance level, same strata (dashed mark)", 11.5),
                       ("Nine regions, reports", "Pooled share (bar)", 68.2),
                       ("Nine regions, reports", "Chance level, same strata (dashed mark)", 26.4))],
    ("Fig5b Kanto offices", lambda by: len(rows_of(by, "Fig5b", {"Cohort": "Kanto database (held-out half)",
                                                                 "Element": "One office (point)"})), ("eq", 9),
     "Fig. 5b legend"),
    ("Fig5b nine-region offices", lambda by: len(rows_of(by, "Fig5b", {"Cohort": "Nine regions, reports",
                                                                       "Element": "One office (point)"})), ("eq", 46),
     "Fig. 5b legend"),
    ("Fig5b Kanto office range (%)", lambda by: [round(f(r["Value (%)"] for r in rows_of(by, "Fig5b", {
        "Cohort": "Kanto database (held-out half)", "Element": "One office (point)"}))) for f in (min, max)],
     ("eq", [8, 73]), "Results l.85 (8% to 73%)"),
    ("Fig5b nine-region office range (%)", lambda by: [round(f(r["Value (%)"] for r in rows_of(by, "Fig5b", {
        "Cohort": "Nine regions, reports", "Element": "One office (point)"}))) for f in (min, max)],
     ("eq", [6, 93]), "Results (6% to 93%)"),
    ("Fig5c sub-office repetition rho",
     get("Fig5c", "Within-office excess Spearman rho", Grouping_tier_within_regional_office="Maintenance sub-office",
         Outcome="Excess measurement repetition"), ("approx", 0.625, A3), "Results"),
    ("Fig5d 41-office national rho",
     get("Fig5d", "National 41-office Spearman rho",
         Tier_or_summary="National offices excess carry-over vs worsening (inset)"),
     ("approx", -0.355, A3), "Results"),
    # Fig. 6 (Markov sensitivity, Soundness II/III, 10-year deferral)
    ("Fig6a cracking statutory years",
     lambda by: [r["Mean years estimate"] for r in rows_of(by, "Fig6a", {
         "Cohort and transition": "Concrete cracking, nine regions", "Coupling gamma": 0.0})][0],
     ("approx", 52.8, A1), "Results"),
    ("Fig6a cracking 50% coupling years",
     lambda by: [r["Mean years estimate"] for r in rows_of(by, "Fig6a", {
         "Cohort and transition": "Concrete cracking, nine regions", "Coupling gamma": 0.5})][0],
     ("approx", 37.8, A1), "Results"),
    ("Fig6b 20-year severe cracking at gamma=0.25 (%)",
     lambda by: [r["Cumulative severe cracking (%)"] for r in rows_of(by, "Fig6b", {
         "Trajectory": "Partial coupling (gamma = 0.25)"}) if abs(float(r["Elapsed years"]) - 20.0) < 1e-6][0],
     ("approx", 30.5, A1), "Results"),
    ("Fig6b 20-year severe cracking at gamma=0.50 (%)",
     lambda by: [r["Cumulative severe cracking (%)"] for r in rows_of(by, "Fig6b", {
         "Trajectory": "Partial coupling (gamma = 0.50)"}) if abs(float(r["Elapsed years"]) - 20.0) < 1e-6][0],
     ("approx", 36.7, A1), "Results"),
    ("Fig6c Kanto max office Soundness III rate (%)",
     lambda by: max(r["Value (%)"] for r in rows_of(by, "Fig6c", {
         "Cohort": "Kanto database",
         "Quantity": "One office Soundness III rate on visually severe bridges (point)"})),
     ("approx", 68.4, A1), "Results"),
    ("Fig6c Chubu max office Soundness III rate (%)",
     lambda by: max(r["Value (%)"] for r in rows_of(by, "Fig6c", {
         "Cohort": "Chubu database",
         "Quantity": "One office Soundness III rate on visually severe bridges (point)"})),
     ("approx", 40.9, A1), "Results"),
    # Extended Data Fig. 1 (out-of-sample forecasts and calibration compression)
    ("ExtDataFig1a pooled worsening AUROC", get("ExtDataFig1a", E, Region="All nine regions", Outcome=WORSE), ("approx", 0.704, A3),
     "Results"),
    ("ExtDataFig1a pooled worsening records", get("ExtDataFig1a", "Records (n)", Region="All nine regions", Outcome=WORSE),
     ("eq", 101086), "Results"),
    ("ExtDataFig1a pooled worsening bridges", get("ExtDataFig1a", "Bridges (groups)", Region="All nine regions", Outcome=WORSE),
     ("eq", 774), "Results"),
    ("ExtDataFig1a pooled new-damage AUROC", get("ExtDataFig1a", E, Region="All nine regions", Outcome=NEW), ("approx", 0.676, A3),
     "Results"),
    ("ExtDataFig1a pooled new-damage records", get("ExtDataFig1a", "Records (n)", Region="All nine regions", Outcome=NEW),
     ("eq", 151042), "Results"),
    ("ExtDataFig1a pooled new-damage bridges", get("ExtDataFig1a", "Bridges (groups)", Region="All nine regions", Outcome=NEW),
     ("eq", 1024), "Results"),
    ("ExtDataFig1b worsening slopes, lowest", lambda by: min(r["Slope estimate"] for r in rows_of(by, "ExtDataFig1b", {"Outcome": WORSE})),
     ("approx", 0.42, A2), "Results"),
    ("ExtDataFig1b worsening slopes, highest", lambda by: max(r["Slope estimate"] for r in rows_of(by, "ExtDataFig1b", {"Outcome": WORSE})),
     ("approx", 0.51, A2), "Results"),
    # Supplementary Fig. 1
    ("SuppFig1 Hokkaido FY2025 repair", lambda by: repair_regions(by, "FY2025 cohort")["Hokkaido"]["Repair AUROC (x)"],
     ("approx", 0.664, A3), "Supp. Fig. 1"),
    ("SuppFig1 FY2025 regions (>=30 improvements) with repair < 0.70",
     lambda by: (lambda rs: f"{sum(r['Repair AUROC (x)'] < 0.70 for r in rs)} of {len(rs)}")(
         [r for r in repair_regions(by, "FY2025 cohort").values() if r["Recorded improvements (n)"] >= 30]),
     ("eq", "1 of 7"), "Supp. Fig. 1"),
    # Supplementary Fig. 3 (image route, size, rater variant)
    ("SuppFig3a Kanto damages", get("SuppFig3a", "Damages", Row="Kanto, repair", Image_route="Report photographs"),
     ("eq", 377), "Supp. Fig. 3a caption"),
    ("SuppFig3a Chubu damages", get("SuppFig3a", "Damages", Row="Chubu, repair", Image_route="Report photographs"),
     ("eq", 816), "Supp. Fig. 3a caption"),
    ("SuppFig3b photographs", get("SuppFig3b", "Photographs", Size="Unresized (~1,280 px)", Damage_types="All types"),
     ("eq", 1200), "Supp. Fig. 3b caption"),
    # Supplementary Fig. 4 (noise floor shares)
    ("SuppFig4c FY2024 worse, heavier (%)", share("SuppFig4c", "Recorded worse", "Looks heavier"), ("approx", 3.9, A1),
     "Supp. Fig. 4"),
    ("SuppFig4c FY2024 worse, heavier low (%)", share("SuppFig4c", "Recorded worse", "Looks heavier", "95% CI low (%)"),
     ("approx", 2.6, A1), "Supp. Fig. 4"),
    ("SuppFig4c FY2024 worse, heavier high (%)", share("SuppFig4c", "Recorded worse", "Looks heavier", "95% CI high (%)"),
     ("approx", 5.4, A1), "Supp. Fig. 4"),
    ("SuppFig4c FY2024 unchanged, heavier (%)", share("SuppFig4c", "Recorded unchanged", "Looks heavier"),
     ("approx", 4.6, A1), "Supp. Fig. 4"),
    ("SuppFig4c FY2024 better, milder (%)", share("SuppFig4c", "Recorded better", "Looks milder"), ("approx", 28.8, A1),
     "Supp. Fig. 4"),
    ("SuppFig4a Kanto worse, heavier (%)", share("SuppFig4a", "Recorded worse", "Looks heavier"), ("approx", 4.4, A1),
     "Supp. Fig. 4"),
    ("SuppFig4a Kanto unchanged, heavier (%)", share("SuppFig4a", "Recorded unchanged", "Looks heavier"),
     ("approx", 2.3, A1), "Supp. Fig. 4"),
    ("SuppFig4b Chubu worse, heavier (%)", share("SuppFig4b", "Recorded worse", "Looks heavier"), ("approx", 7.6, A1),
     "Supp. Fig. 4"),
    ("SuppFig4b Chubu unchanged, heavier (%)", share("SuppFig4b", "Recorded unchanged", "Looks heavier"),
     ("approx", 3.6, A1), "Supp. Fig. 4"),
    ("SuppFig4a Kanto damages", lambda by: total_damages(by, "SuppFig4a"), ("eq", 8222), "Supp. Fig. 4 caption"),
    ("SuppFig4b Chubu damages", lambda by: total_damages(by, "SuppFig4b"), ("eq", 7692), "Supp. Fig. 4 caption"),
    ("SuppFig4c nine-region damages", lambda by: total_damages(by, "SuppFig4c"), ("eq", 12960), "Supp. Fig. 4 caption"),
    # Supplementary Fig. 5 (HS records)
    ("SuppFig5a Hokkaido and Shikoku d to e (%)", get("SuppFig5a", "d to e (%)", Group="Hokkaido and Shikoku"),
     ("approx", 19, 0.5), "Supp. Fig. 5"),
    ("SuppFig5a other seven d to e (%)", get("SuppFig5a", "d to e (%)", Group="Other seven regions"), ("approx", 7, 0.5),
     "Supp. Fig. 5"),
    ("SuppFig5a Hokkaido and Shikoku worsenings", get("SuppFig5a", "n (recorded worsenings)", Group="Hokkaido and Shikoku"),
     ("eq", 284), "Supp. Fig. 5"),
    # Supplementary Fig. 6 (bulk-recorded sites)
    ("SuppFig6a site units", lambda by: len(rows_of(by, "SuppFig6a")), ("eq", 706), "Supp. Fig. 6a caption"),
    ("SuppFig6a units meeting the rule", lambda by: len(rows_of(by, "SuppFig6a", {"Meets the rule": "yes"})), ("eq", 9),
     "Supp. Fig. 6a caption"),
    *[(f"SuppFig6b rule's units, all types {col}", get("SuppFig6b", col, Row="Rule's units, all types"), test,
       "SI Note 2") for col, test in ((E, ("approx", 0.386, A3)), (LO, ("approx", 0.335, A3)),
                                      (HI, ("approx", 0.601, A3)), ("n worse", ("eq", 217)))],
    *[(f"SuppFig6b elsewhere, all types {col}", get("SuppFig6b", col, Row="Elsewhere, all types"), test, "SI Note 2")
      for col, test in ((E, ("approx", 0.579, A3)), (LO, ("approx", 0.539, A3)), (HI, ("approx", 0.613, A3)))],
    *[(f"SuppFig6b elsewhere, corrosion {col}", get("SuppFig6b", col, Row="Elsewhere, corrosion"), test, "SI Note 2")
      for col, test in ((E, ("approx", 0.577, A3)), (LO, ("approx", 0.510, A3)), (HI, ("approx", 0.629, A3)),
                        ("n worse", ("eq", 447)))],
    ("SuppFig6b rule's units, corrosion n", get("SuppFig6b", "n worse", Row="Rule's units, corrosion"), ("eq", 137),
     "SI Note 2"),
    ("SuppFig6c offices", lambda by: len(rows_of(by, "SuppFig6c")), ("eq", 6), "Supp. Fig. 6c caption; SI Note 2"),
    ("SuppFig6c office mean range", lambda by: [round(f(r["Mean placement among other worsenings"]
                                                        for r in rows_of(by, "SuppFig6c")), 2) for f in (min, max)],
     ("eq", [0.24, 0.70]), "SI Note 2"),
    ("SuppFig6c two largest offices", lambda by: [round(r["Mean placement among other worsenings"], 2)
                                                  for r in rows_of(by, "SuppFig6c") if r["Damages (binned, as the symbol size)"] == "50 or more"],
     ("eq", [0.65, 0.70]), "SI Note 2"),
    ("SuppFig6d damages", lambda by: int(by["SuppFig6d"].n.split()[0]), ("eq", 152), "Supp. Fig. 6d caption"),
    ("SuppFig6e offices", lambda by: len(rows_of(by, "SuppFig6e")), ("eq", 12), "Supp. Fig. 6 caption; SI Note 2"),
    ("SuppFig6e offices above 0.5", lambda by: sum(r["Mean placement among other worsenings"] > 0.5
                                                   for r in rows_of(by, "SuppFig6e")), ("eq", 4), "SI Note 2"),
    ("SuppFig6e placed worsenings", lambda by: int(by["SuppFig6e"].n.split("; ")[1].split()[0]), ("eq", 209),
     "Supp. Fig. 6 caption"),
    ("SuppFig6f damages", lambda by: int(by["SuppFig6f"].n.split()[0]), ("eq", 211), "Supp. Fig. 6 caption; SI Note 2"),
]


def check(sheets: list[Sheet]) -> list[str]:
    by = {s.name: s for s in sheets}
    print("\nCross-check against the manuscript")
    bad = []
    for label, getter, test, stated in CHECKS:
        try:
            got = getter(by)
        except Exception as exc:  # noqa: BLE001 (report and continue)
            got = f"error: {exc!r}"
        if test[0] == "eq":
            ok = got == test[1]
            want = repr(test[1])
        elif isinstance(got, (int, float)):
            ok = (abs(got - test[1]) <= test[2] + 1e-9) if test[0] == "approx" else test[1] <= got <= test[2]
            want = f"{test[1]} (+/- {test[2]})" if test[0] == "approx" else f"in [{test[1]}, {test[2]}]"
        else:
            ok, want = False, str(test[1:])
        shown = f"{got:.4f}" if isinstance(got, float) else repr(got)
        line = f"{'OK      ' if ok else 'MISMATCH'} {label}: source data {shown}; manuscript {want} [{stated}]"
        print("  " + line)
        if not ok:
            bad.append(line)
    print(f"{len(CHECKS) - len(bad)} of {len(CHECKS)} checks agree")
    return bad


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="cross-check values against the manuscript")
    args = parser.parse_args()
    sheets = all_sheets()
    names = [s.name for s in sheets]
    assert len(names) == len(set(names)) and all(len(n) <= 31 for n in names)
    hard, info = write(sheets)
    print(f"wrote {OUT / 'Source_Data.xlsx'} and {len(sheets)} CSV files ({len(sheets)} panels: {', '.join(names)})")
    print(f"privacy scan: {len(hard)} findings (Japanese text, identifier columns, file/host patterns)")
    for i in info:
        print(f"  column name with a sensitive word (count or description only, checked): {i}")
    if args.check:
        check(sheets)


if __name__ == "__main__":
    main()
