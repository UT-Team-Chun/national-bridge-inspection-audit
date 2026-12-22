"""Supplementary Table 2 of the flagship: the rater's answers on corrosion photographs and the
worsening AUROCs of corrosion and cracking under three scores, per cohort and rater
(cgm_ml.eval.answer_scoring; descriptive, after the pre-registered tests).

    python3 scripts/table_si_scoring.py   # from docs/paper/paper_national; writes figures/si_table_scoring.tex
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
M = HERE.parent.parent / "research" / "measurements"
COHORTS = [("Kanto confirmation half", "p1_audit/answer_scoring_half_b.json"), ("Chubu", "chubu/answer_scoring.json"),
           ("FY2024, nine regions", "national_s1/answer_scoring.json"),
           ("FY2025 cohort", "national_s1_confirm/answer_scoring.json")]  # fmt: skip
RATERS = [("E7", "Fine-tuned"), ("E14", "Reinforcement-learned")]
SCORES = ("registered", "family_dropped", "same_type_only")
CLASSES = ("same_type", "same_family", "other_family", "no_damage")


def auc(q: dict) -> str:
    w = q["worse"]
    return f"{w['estimate']:.3f} ({w['low']:.2f}--{w['high']:.2f})"


def composition(group: dict) -> list[str]:
    total = {c: 0 for c in CLASSES}
    for counts in group["composition"].values():
        for c in CLASSES:
            total[c] += counts.get(c, 0)
    n = sum(total.values())
    return [f"{100 * total[c] / n:.0f}" for c in CLASSES]


def main() -> None:
    body = []
    for cohort, rel in COHORTS:
        raters = json.loads((M / rel).read_text(encoding="utf-8"))["raters"]
        for key, name in RATERS:
            corr, crack = raters[key]["corrosion"], raters[key]["cracking"]
            kept = corr["scores"]["same_type_only"]["pairs"] / corr["scores"]["registered"]["pairs"]
            row = [cohort if key == "E7" else "", name, *composition(corr),
                   *(auc(corr["scores"][s]) for s in SCORES), f"{100 * kept:.0f}",
                   auc(crack["scores"]["registered"]), auc(crack["scores"]["same_type_only"])]  # fmt: skip
            body.append(" & ".join(row) + " \\\\")
        body.append("\\addlinespace[2pt]")
    body = body[:-1]
    caption = ("\\textbf{How the rater's answers were scored.} Descriptive, after the pre-specified tests. "
               "Composition: the share (\\%) of the nine answers per photograph on photographs recorded as "
               "corrosion that name corrosion (C), coating deterioration (CD, the same family), another type "
               "(O) or no damage (N). AUROC: recorded worsening against damages unchanged at the same previous "
               "grade in the same region (van Elteren weights; 95\\% intervals from 2,000 bootstraps over site "
               "units within regions) under the merged family score, which counts an answer naming another type of "
               "the family at that type's grade; with those answers left out (CD out); and with only the answers "
               "naming the recorded type or no damage (type only), which keeps the share of pairs shown (Kept).")  # fmt: skip
    lines = ["% written by scripts/table_si_scoring.py from the answer_scoring outputs",
             "\\begin{sidewaystable}[p]", "\\singlespacing", "\\centering", f"\\caption{{{caption}}}",
             "\\label{tab:si_scoring}", "\\scriptsize", "\\setlength{\\tabcolsep}{3.5pt}",
             "\\begin{tabular}{llrrrrllllll}", "\\toprule",
             "& & \\multicolumn{4}{c}{Composition, corrosion (\\%)} & \\multicolumn{4}{c}{Corrosion worsening} & "
             "\\multicolumn{2}{c}{Cracking worsening} \\\\",
             "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\\cmidrule(lr){11-12}",
             "Cohort & Rater & C & CD & O & N & Merged & CD out & Type only & Kept (\\%) & Merged & Type only \\\\",
             "\\midrule", *body, "\\bottomrule", "\\end{tabular}", "\\end{sidewaystable}", ""]  # fmt: skip
    out = HERE / "figures" / "si_table_scoring.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
