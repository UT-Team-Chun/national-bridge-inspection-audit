"""Supplementary Table 5 of the flagship: which damages get a printed previous photograph, by region
and recorded change, in the FY2024 national reports and the FY2025 cohort (records only).

    python3 scripts/table_si_selection.py   # from docs/paper/paper_national; writes figures/si_table_selection.tex

Reads the committed outputs of cgm_ml.eval.pair_selection (national_s1/pair_selection.json and
national_s1_confirm/pair_selection.json): among the damages whose current photograph blocks agree
on the current and previous grades, the share whose report also prints a previous photograph.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
M = HERE.parent.parent / "research" / "measurements"
COHORTS = [("FY2024", "national_s1/pair_selection.json"), ("FY2025", "national_s1_confirm/pair_selection.json")]
REGIONS = [("北海道", "Hokkaido"), ("東北", "Tohoku"), ("北陸", "Hokuriku"), ("中部", "Chubu"), ("近畿", "Kinki"),
           ("中国", "Chugoku"), ("四国", "Shikoku"), ("九州", "Kyushu"), ("沖縄", "Okinawa"), ("all", "All regions")]  # fmt: skip
CHANGES = ("worse", "same", "better")


def cell(block: dict | None) -> str:
    if not block or not block["damages"]:
        return "--"
    return f"{100 * block['printed'] / block['damages']:.1f} ({block['damages']:,})"


def existing(by_grade: dict | None) -> dict | None:
    """Worse damages already present at the previous inspection (previous grade b-d): new damage
    (previous grade a) has no previous photograph of the damage to print."""
    if not by_grade:
        return None
    kept = [v for g, v in by_grade.items() if g != "a"]
    return {"damages": sum(v["damages"] for v in kept), "printed": sum(v["printed"] for v in kept)}


def main() -> None:
    data = {c: json.loads((M / rel).read_text(encoding="utf-8"))["shares"] for c, rel in COHORTS}
    body = []
    for key, name in REGIONS:
        row = [name]
        for group in ("corrosion", "cracking"):
            for cohort, _ in COHORTS:
                g = data[cohort].get(group, {})
                row += [cell(existing(g.get(f"{key}|worse|by_previous_grade")) if chg == "worse"
                             else g.get(f"{key}|{chg}")) for chg in CHANGES]  # fmt: skip
        body.append(" & ".join(row) + " \\\\")
        if key == "沖縄":
            body.append("\\addlinespace[2pt]")
    caption = ("\\textbf{Which damages get a printed previous photograph.} Records only. Among the damages "
               "whose current photograph blocks agree on the current grade and on the previous grade "
               "printed beside them, the percentage whose report also prints a previous photograph, with "
               "the number of damages in parentheses, by region and recorded change (W, worse, counting "
               "only damages present at the previous inspection, grades b to d; U, unchanged; B, better). "
               "Damages recorded as new (previous grade a; in FY2024 and FY2025, 70\\% and 76\\% of the "
               "corrosion recorded worse and 65\\% and 63\\% of the cracking) have no previous photograph of "
               "the damage to print and are left out of W. Those with a usable photograph on both sides are "
               "the audit's damage pairs. Reports print a previous photograph about twice as often for a "
               "recorded change as for an unchanged damage, so the pairs over-represent recorded change. "
               "Weighting by such shares within region, recorded change and previous grade would leave each "
               "stratum's AUROC unchanged and change only how strata are combined, and a selection that "
               "depends on how visible a change is cannot be seen in the records.")  # fmt: skip
    head1 = ("& \\multicolumn{6}{c}{Corrosion} & \\multicolumn{6}{c}{Concrete cracking} \\\\")
    head2 = ("\\cmidrule(lr){2-7}\\cmidrule(lr){8-13}"
             "& \\multicolumn{3}{c}{FY2024} & \\multicolumn{3}{c}{FY2025} & \\multicolumn{3}{c}{FY2024} & "
             "\\multicolumn{3}{c}{FY2025} \\\\")
    head3 = "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-13}"
    head4 = "Region & W & U & B & W & U & B & W & U & B & W & U & B \\\\"
    lines = ["% written by scripts/table_si_selection.py from the pair_selection outputs",
             "\\begin{sidewaystable}[p]", "\\singlespacing", "\\centering", f"\\caption{{{caption}}}",
             "\\label{tab:si_selection}", "\\scriptsize", "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{l" + "r" * 12 + "}", "\\toprule",
             head1, head2, head3, head4, "\\midrule", *body, "\\bottomrule", "\\end{tabular}",
             "\\end{sidewaystable}", ""]  # fmt: skip
    out = HERE / "figures" / "si_table_selection.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
