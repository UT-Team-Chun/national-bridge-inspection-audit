"""Supplementary Table 1 of the flagship: site-unit and office-clustered intervals side by side.

    python3 scripts/table_office.py   # from docs/paper/paper_national; writes figures/table_office.tex

For the Chubu and nine-region audits (fine-tuned rater), the pre-registered quantities with their
site-unit bootstrap interval (the primary) and the office-clustered one (the plans' sensitivity
analysis): recorded repair, any recorded worsening, and recorded worsening of cracking and of
corrosion. The Kanto plan specified no office-clustered reading, so Kanto is not in the table.
Inputs are the committed audit summaries; no site or office appears.
"""

from pathlib import Path
import json

HERE = Path(__file__).resolve().parent.parent
M = HERE.parent.parent / "research" / "measurements"
COHORTS = [("Chubu database", "chubu/audit/audit.json"),
           ("Nine regions, reports", "national_s1/audit/audit.json")]  # fmt: skip
ROWS = [("Recorded repair", None, "repair_auroc", "better"),
        ("Any worsening, without largest site", "__wls__", "worsening_auroc", "worse"),
        ("Any worsening (all sites)", None, "worsening_auroc", "worse"),
        ("Cracking, recorded worse", "ひびわれ", "worsening_auroc", "worse"),
        ("Corrosion, recorded worse", "腐食", "worsening_auroc", "worse")]  # fmt: skip


def cell(block: dict, key: str) -> str:
    q = block[key]
    return f"{q['estimate']:.3f} ({q['low']:.3f}--{q['high']:.3f})"


def main() -> None:
    lines = [
        "\\begin{table}[!htbp]",
        "\\singlespacing",
        "\\centering",
        "\\caption{\\textbf{Site-unit and office-clustered intervals.} AUROC of visible change for "
        "the fine-tuned rater with 95\\% bootstrap intervals over site units (the primary analysis) "
        "and over offices (the plans' sensitivity analysis). Excluding the site unit with the most "
        "recorded worsenings is the pre-registered primary quantity (Supplementary Table~12), whereas "
        "Main Table~1 reports all sites together. The Kanto plan specified no office-clustered reading.}",
        "\\label{tab:offices}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{llrrr}",
        "\\toprule",
        "Cohort & Quantity & Events & Site units & Offices \\\\",
        "\\midrule",
    ]
    for c, (name, rel) in enumerate(COHORTS):
        rater = json.loads((M / rel).read_text(encoding="utf-8"))["raters"]["E7"]
        for label, damage, key, count in ROWS:
            if damage == "__wls__":
                site = rater["without_largest_site"]
                office = rater["office_clusters"]["without_largest_site"]
            else:
                site = rater["overall"] if damage is None else rater["by_type"][damage]
                office = (rater["office_clusters"]["overall"] if damage is None
                          else rater["office_clusters"]["by_type"][damage])  # fmt: skip
            events = int(site["counts"][count])
            lines.append(f"{name if label == ROWS[0][0] else ''} & {label} & {events:,} & "
                         f"{cell(site, key)} & {cell(office, key)} \\\\")  # fmt: skip
        if c < len(COHORTS) - 1:
            lines.append("\\addlinespace")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    out = HERE / "figures" / "table_office.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
