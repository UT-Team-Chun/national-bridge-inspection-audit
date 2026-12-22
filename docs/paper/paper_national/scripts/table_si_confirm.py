"""Supplementary Tables 3, 4 and 9 of the flagship: the FY2025 cohort's single regions, both raters, and
the two pre-specified descriptions.

    python3 scripts/table_si_confirm.py   # from docs/paper/paper_national; writes figures/si_table_*.tex

Reads only the committed outputs of the confirmation (national_s1_confirm/audit/audit.json,
contrast.json, bulk.json, sides.json) and, for comparison, the FY2024 exploration's committed
summaries (national_s1/explore_regions, explore_bulk_db/nat-site.json,
explore_bulk_sides/sides_v3.json). No site, office or bridge appears.

- Supplementary Table 3 (si_table_regions.tex): per region, the damage pairs, the repair AUROC and
  the within-region AUROCs for recorded worsening of corrosion and of cracking, for both raters in
  FY2025 and the fine-tuned rater in FY2024 (types with fewer than 15 recorded worsenings: no value).
- Supplementary Table 4 (si_table_raters.tex): the four pre-registered quantities, the Hokkaido and
  Shikoku group and the three sensitivity readings of the regional difference, for both raters.
- Supplementary Table 9 (si_table_bulk.tex): the office placement of bulk-recorded worsenings and
  the excess severity of their previous and current photographs, FY2025 (both raters) and FY2024.
"""

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
M = HERE.parent.parent / "research" / "measurements"
CONFIRM = M / "national_s1_confirm"
S1 = M / "national_s1"
REGIONS = [("北海道", "Hokkaido"), ("東北", "Tohoku"), ("北陸", "Hokuriku"), ("中部", "Chubu"),
           ("近畿", "Kinki"), ("中国", "Chugoku"), ("四国", "Shikoku"), ("九州", "Kyushu"),
           ("沖縄", "Okinawa")]  # fmt: skip
CORROSION, CRACKING = "腐食", "ひびわれ"
RATERS = [("E7", "Fine-tuned"), ("E14", "Reinforcement-learned")]
MIN_TYPE = 15
SRC = "% written by scripts/table_si_confirm.py from docs/research/measurements/national_s1_confirm"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def num(v: float | None, signed: bool = False) -> str:
    """Three decimals, minus as $-$; ``signed`` is accepted for symmetry with ``ci`` (no plus sign)."""
    del signed
    if v is None or not math.isfinite(v):
        return "--"
    return "0.000" if abs(v) < 0.0005 else f"{v:.3f}".replace("-", "$-$")  # noqa: PLR2004


def ci(q: dict | None, signed: bool = False) -> str:
    if not q or not math.isfinite(q.get("estimate", float("nan"))):
        return "--"
    sep = " to " if signed else "--"
    return f"{num(q['estimate'], signed)} ({num(q.get('low'), signed)}{sep}{num(q.get('high'), signed)})"


def pval(p: float | None) -> str:
    if p is None or not math.isfinite(p):
        return "--"
    return "$<$0.0001" if p < 0.0001 else (f"{p:.4f}" if p < 0.01 else f"{p:.3f}")  # noqa: PLR2004


def table(label: str, caption: str, spec: str, header: list[str], body: list[str], wide: bool) -> str:
    env = "sidewaystable" if wide else "table"
    return "\n".join([
        SRC, f"\\begin{{{env}}}[p]" if wide else f"\\begin{{{env}}}[ht]", "\\singlespacing", "\\centering",
        f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\footnotesize" if not wide else "\\scriptsize",
        f"\\begin{{tabular}}{{{spec}}}", "\\toprule", *header, "\\midrule", *body, "\\bottomrule",
        "\\end{tabular}", f"\\end{{{env}}}", "",
    ])  # fmt: skip


def fy2024_by_region() -> dict[str, dict[str, dict]]:
    base = S1 / "explore_regions"
    meta = load(base / "regions.json")
    out: dict[str, dict[str, dict]] = {}
    for folder, entry in meta.items() if isinstance(meta, dict) else enumerate(meta):
        r = load(base / str(folder) / "audit.json")["raters"]["E7"]
        for damage_type in (CORROSION, CRACKING):
            block = r["by_type"].get(damage_type)
            if block and int(block["counts"].get("worse", 0)) >= MIN_TYPE:
                out.setdefault(entry["region"], {})[damage_type] = {
                    **block["worsening_auroc"], "worse": int(block["counts"]["worse"])}  # fmt: skip
    return out


def regions_table(audit: dict, contrast: dict) -> str:
    a7, c7, c14 = audit["raters"]["E7"], contrast["raters"]["E7"], contrast["raters"]["E14"]
    old = fy2024_by_region()
    body = []
    for key, name in REGIONS:
        q = a7["by_area"].get(key)
        if not q:
            continue
        n = q["counts"]
        first = True
        for damage_type, type_name in ((CORROSION, "Corrosion"), (CRACKING, "Cracking")):
            new7 = c7["by_region"].get(key, {}).get(damage_type)
            new14 = c14["by_region"].get(key, {}).get(damage_type)
            was = old.get(key, {}).get(damage_type)
            lead = (f"{name} & {int(q['damages']):,} & {int(n['worse']):,} / {int(n['same']):,} / "
                    f"{int(n['better']):,} & {ci(q['repair_auroc'])}") if first else " & & &"  # fmt: skip
            body.append(f"{lead} & {type_name} & {new7['worse'] if new7 else '--'} & {ci(new7)} & "
                        f"{ci(new14)} & {was['worse'] if was else '--'} & {ci(was)} \\\\")  # fmt: skip
            first = False
        body.append("\\addlinespace[1pt]")
    body = body[:-1]
    caption = ("\\textbf{The FY2025 cohort by region.} Damage pairs with the recorded change, the repair "
               "AUROC of the fine-tuned rater, and the AUROC with which visible change separates damages "
               "recorded worse from damages recorded unchanged, for corrosion and concrete cracking, with "
               "95\\% bootstrap intervals over site units. FT, fine-tuned rater; RL, reinforcement-learned "
               "rater; Worse, recorded worsenings of the type. FY2024 values are from the exploration of the nine "
               "regions. A type with fewer than 15 recorded worsenings in a region has no value. All values "
               "in this table are descriptive.")  # fmt: skip
    header = ["& Damage & Worse / unchanged & Repairs & & \\multicolumn{3}{c}{FY2025 cohort} & "
              "\\multicolumn{2}{c}{FY2024 (exploration)} \\\\",
              "\\cmidrule(lr){6-8}\\cmidrule(lr){9-10}",
              "Region & pairs & / better & (FT) & Type & Worse & FT & RL & Worse & FT \\\\"]  # fmt: skip
    return table("tab:si_regions", caption, "lrrllrllrl", header, body, wide=True)


def raters_table(audit: dict, contrast: dict) -> str:
    rows = [
        ("Repairs visible (prerequisite)", lambda a, c: a["overall"]["repair_auroc"], False),
        ("Cracking worsening, within regions", lambda a, c: c["cracking"], False),
        ("Corrosion worsening, other seven regions", lambda a, c: c["corrosion_other"], False),
        ("Corrosion worsening, Hokkaido and Shikoku", lambda a, c: c["corrosion_focus"], False),
        ("Corrosion worsening, nine regions pooled", lambda a, c: a["by_type"]["腐食"]["worsening_auroc"], False),
        ("Difference, other seven minus Hokkaido and Shikoku", lambda a, c: c["corrosion_difference"], True),
        ("\\quad without the site with most corrosion worsenings",
         lambda a, c: c["without_largest_site"]["corrosion_difference"], True),
        ("\\quad offices as bootstrap clusters", lambda a, c: c["office_clusters"]["corrosion_difference"], True),
        ("\\quad worsening restricted to grades b to d",
         lambda a, c: c["worse_b_to_d_only"]["corrosion_difference"], True),
    ]  # fmt: skip
    body = []
    for label, pick, signed in rows:
        cells = []
        for rater, _ in RATERS:
            q = pick(audit["raters"][rater], contrast["raters"][rater])
            cells += [ci(q, signed), pval(q.get("p_above"))]
        body.append(f"{label} & " + " & ".join(cells) + " \\\\")
    g4_path = CONFIRM / "audit_g4" / "audit.json"
    base_path = CONFIRM / "audit_base" / "audit.json"
    if g4_path.is_file() and base_path.is_file():
        g4 = load(g4_path)["raters"]["G4"]
        bs = load(base_path)["raters"]["B"]
        n_g4 = sum(int(v) for v in g4["overall"]["counts"].values())
        n_bs = sum(int(v) for v in bs["overall"]["counts"].values())
        body += [
            "\\midrule",
            f"\\multicolumn{{5}}{{l}}{{\\emph{{Post-test pooled benchmarks (Gemma 4: {n_g4:,} pairs; untuned base: {n_bs:,} pairs)}}}} \\\\",
            " & \\multicolumn{2}{c}{Gemma 4 (31B, Kanto SFT)} & \\multicolumn{2}{c}{Untuned base (27B, greedy)} \\\\",
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
            f"Repairs visible (nine regions pooled) & {ci(g4['overall']['repair_auroc'])} & {pval(g4['overall']['repair_auroc'].get('p_above'))} & {ci(bs['overall']['repair_auroc'])} & {pval(bs['overall']['repair_auroc'].get('p_above'))} \\\\",
            f"Cracking worsening (nine regions pooled) & {ci(g4['by_type'][CRACKING]['worsening_auroc'])} & {pval(g4['by_type'][CRACKING]['worsening_auroc'].get('p_above'))} & {ci(bs['by_type'][CRACKING]['worsening_auroc'])} & {pval(bs['by_type'][CRACKING]['worsening_auroc'].get('p_above'))} \\\\",
            f"Corrosion worsening (nine regions pooled) & {ci(g4['by_type'][CORROSION]['worsening_auroc'])} & {pval(g4['by_type'][CORROSION]['worsening_auroc'].get('p_above'))} & {ci(bs['by_type'][CORROSION]['worsening_auroc'])} & {pval(bs['by_type'][CORROSION]['worsening_auroc'].get('p_above'))} \\\\",
        ]
    caption = ("\\textbf{The FY2025 cohort's pre-specified quantities and post-test model benchmarks.} Within-region "
               "AUROCs combined over regions with van Elteren weights, with 95\\% bootstrap intervals over "
               "site units within regions and one-sided $p$ (share of replicates at or below 0.5, or at or "
               "below 0 for differences), before Holm's correction. The decisions in Supplementary Table~12 are the "
               "fine-tuned rater's. The Hokkaido and Shikoku group and the three sensitivity readings were "
               "specified as descriptions. The repairs row and the pooled rows use the FY2024 test's pooled statistic "
               "(one AUROC over all damages, intervals over site units), including post-test benchmarks for the "
               "second-family Gemma~4 (31B) rater and the untuned Qwen3.8-27B base model (one greedy answer per photograph, "
               "omitting 12.0\\% unparseable pairs).")  # fmt: skip
    header = ["& \\multicolumn{2}{c}{Fine-tuned rater} & \\multicolumn{2}{c}{Reinforcement-learned rater} \\\\",
              "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
              "Quantity & Estimate (95\\% interval) & $p$ & Estimate (95\\% interval) & $p$ \\\\"]  # fmt: skip
    spec = ">{\\raggedright\\arraybackslash}p{0.27\\linewidth}llll"
    return table("tab:si_raters", caption, spec, header, body, wide=False)


def bulk_table(bulk: dict, sides: dict) -> str:
    old_bulk = load(S1 / "explore_bulk_db" / "nat-site.json")["cohorts"]["all"]["E7"]
    old_sides = load(S1 / "explore_bulk_sides" / "sides_v3.json")["raters"]["E7"]
    short = {"E7": "FT", "E14": "RL"}
    entries = [(f"FY2025, {short[r]}", bulk["raters"][r], sides["raters"][r]) for r, _ in RATERS]
    entries.append(("FY2024, FT", old_bulk, old_sides))
    body = ["\\multicolumn{9}{l}{\\emph{a, Placement among other recorded worsenings}} \\\\"]
    for label, q, _ in entries:
        t = q["office_test"]
        body.append(f"{label} & {t['units']} & {t['damages']} & {t['offices']} ({t['known_offices_with_5_damages']}) & "
                    f"{t['above_half']} & {num(t['mean_of_office_means'])} & {pval(t['p'])} & "
                    f"{ci(q['bulk_auroc'])} & {ci(q['bulk_auroc_office_clusters'])} \\\\")  # fmt: skip
    body += ["\\addlinespace",
             "\\multicolumn{9}{l}{\\emph{b, Excess visible severity of the previous and current photographs}} \\\\",
             "Cohort and rater & Means & Side & \\multicolumn{2}{l}{Bulk-recorded worsenings} & "
             "\\multicolumn{2}{l}{Bulk minus other worsenings} & Other worsenings & Unchanged \\\\"]  # fmt: skip
    for label, _, s in entries:
        first = True
        for baseline, base_name in (("national", "national"), ("area", "regional")):
            for side in ("previous", "current"):
                b = s[baseline]["all_types"][side]
                body.append(f"{label if first else ''} & {base_name} & {side} & \\multicolumn{{2}}{{l}}"
                            f"{{{ci(b['bulk_worse_office'], True)}}} & \\multicolumn{{2}}{{l}}"
                            f"{{{ci(b['bulk_minus_other_worse_office'], True)}}} & "
                            f"{ci(b['other_worse'], True)} & {ci(b['same'], True)} \\\\")  # fmt: skip
                first = False
    caption = ("\\textbf{The two pre-specified descriptions of bulk-recorded worsenings.} Site units with at "
               "least five damage pairs of which at least 80\\% were recorded worse. FT, fine-tuned rater; RL, "
               "reinforcement-learned rater; FY2024 values are from the exploration. \\textbf{a}, Office means "
               "of each worsening's placement among other units' worsenings of the same region and type (the "
               "share with larger visible change, so that an office mean above 0.5 means smaller visible change), the one-sided $t$-test of the office means against 0.5, and "
               "the AUROC within region-and-type strata oriented in the same direction (other worsenings against bulk-recorded worsenings, so values above 0.5 indicate smaller visible change on bulk-recorded worsenings) with site-unit and office bootstrap intervals; offices "
               "in parentheses, those with at least five placed worsenings. \\textbf{b}, Visible severity of "
               "the previous and the current photographs minus the mean of photographs outside the bulk units "
               "with the same side, damage type and recorded grade (national or regional means), with office "
               "bootstrap intervals for bulk-recorded worsenings and site-unit intervals otherwise. Both were "
               "fixed as descriptions before the FY2025 cohort's damage pairs were built; they are not "
               "tests.")  # fmt: skip
    header = ["& & & & Offices & Mean of & & AUROC & AUROC \\\\",
              "Cohort and rater & Units & Worsenings & Offices & above 0.5 & office means & $t$-test $p$ & "
              "(site interval) & (office interval) \\\\"]  # fmt: skip
    return table("tab:si_bulk", caption, "lllllllll", header, body, wide=True)


def main() -> None:
    audit, contrast = load(CONFIRM / "audit" / "audit.json"), load(CONFIRM / "contrast.json")
    bulk, sides = load(CONFIRM / "bulk.json"), load(CONFIRM / "sides.json")
    out = HERE / "figures"
    for name, text in (("si_table_regions.tex", regions_table(audit, contrast)),
                       ("si_table_raters.tex", raters_table(audit, contrast)),
                       ("si_table_bulk.tex", bulk_table(bulk, sides))):  # fmt: skip
        (out / name).write_text(text, encoding="utf-8")
        print(f"wrote {out / name}")


if __name__ == "__main__":
    main()
