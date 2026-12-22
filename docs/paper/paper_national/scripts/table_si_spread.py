"""Supplementary Table 6 of the flagship: the between-site spread in recorded worsening, with and
without the damages' visible change, its between-within contextual logit decomposition and the
reliability of site means (fine-tuned rater; descriptive, after the pre-registered tests).

    python3 scripts/table_si_spread.py   # from docs/paper/paper_national; writes figures/si_table_spread.tex

Reads ``mundlak_site_spread`` of docs/research/measurements/flagship_round2_extras.json, which ran
on the pairs each cohort's registered audit read (Chubu: the 7,692 audited pairs), and the Kanto
bridge-facts models of p1_audit/spread_vs_photos_half_b_facts.json for the caption's note.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
M = HERE.parent.parent / "research" / "measurements"
EXTRAS = M / "flagship_round2_extras.json"
FACTS = M / "p1_audit" / "spread_vs_photos_half_b_facts.json"  # Kanto half B with bridge facts
COHORTS = [("kanto", "Kanto, confirmation half"), ("chubu", "Chubu"),
           ("national_s1", "FY2024, nine regions"), ("national_s1_confirm", "FY2025 cohort")]  # fmt: skip
GROUPS = [("all", "All types"), ("corrosion", "Corrosion"), ("cracking", "Concrete cracking")]
CHUBU_PAIRS = 7692  # the pairs of Chubu's registered audit


def num(x: float, d: int = 2) -> str:
    s = f"{x:.{d}f}"
    return f"$-${s[1:]}" if s.startswith("-") and float(s) != 0 else s.lstrip("-")


def ci(est: float, low: float, high: float, d: int = 2) -> str:
    sep = " to " if low < 0 else "--"
    return f"{num(est, d)} ({num(low, d)}{sep}{num(high, d)})"


def sd(q: dict) -> str:
    return ci(q["tau"], q["low"], q["high"])


def slope(q: dict) -> str:
    return ci(q["estimate"], q["low"], q["high"])


def main() -> None:
    extras = json.loads(EXTRAS.read_text(encoding="utf-8"))
    chubu = extras["cohorts"]["chubu"]
    assert chubu["pairs_in_half"] == CHUBU_PAIRS and chubu["matches_registered"], chubu
    spread = extras["mundlak_site_spread"]
    body = []
    for key, cohort in COHORTS:
        body.append(f"\\multicolumn{{10}}{{l}}{{\\emph{{{cohort}}}}} \\\\")
        for group, name in GROUPS:
            g = spread[key][group]
            s, rel, mu = g["spread_vs_photos"], g["site_mean_reliability"], g["mundlak"]
            eb = g["eb_intercept_vs_site_mean"].get("sites_with_4", {}).get("pearson")
            assert s["units"] == mu["sites"] and s["damages"] == mu["damages"], (key, group)
            r = ci(eb["estimate"], eb["low"], eb["high"]) if eb else "--"
            body.append(
                f"\\quad {name} & {s['damages']:,} / {s['worse']:,} & {s['units']:,} / {s['offices']} & "
                f"{sd(s['records_only'])} & {num(s['records_only']['latent_icc']['estimate'])} & "
                f"{sd(s['with_visible_change'])} & {slope(mu['within_site_slope'])} & "
                f"{slope(mu['between_site_slope'])} & {num(rel['spearman_brown'])} ({rel['sites']:,}) & "
                f"{r} \\\\"
            )  # fmt: skip
        body.append("\\addlinespace[2pt]")
    body = body[:-1]

    facts = json.loads(FACTS.read_text(encoding="utf-8"))["raters"]["E7"]
    kanto = spread["kanto"]
    for group in ("all", "corrosion"):  # the facts file and the extras run must agree
        for model in ("with_bridge_facts", "with_both"):
            a, b = facts[group][model], kanto[group]["spread_vs_photos"][model]
            assert all(abs(a[k] - b[k]) < 1e-4 for k in ("tau", "low", "high")), (group, model)

    caption = (
        "\\textbf{Between-site spread in recorded worsening, and what the photographs say about it.} "
        "Descriptive, after the pre-registered tests; fine-tuned rater. Damage pairs recorded worse or "
        "unchanged, with recorded worsening as the outcome and, as offset, the cohort's rate of recorded "
        "worsening for the damage's type and previous grade, with each office's own intercept. "
        "\\emph{SD}: maximum-likelihood standard deviation (log-odds) of a random intercept of site "
        "units, with its profile-likelihood 95\\% interval, from the records alone and with the "
        "damage's visible change added. \\emph{ICC}: the latent intraclass correlation "
        "$\\tau^2/(\\tau^2+\\pi^2/3)$ of the records-only model. \\emph{Slopes} (log-odds per unit of "
        "visible change) come from a between--within contextual logistic model with the same offset "
        "and penalized office intercepts (no site random intercept), "
        "in which a site's mean visible change gives the between-site slope and each damage's "
        "departure from its site's mean the within-site slope (95\\% intervals from 2,000 bootstraps "
        "over site units within regions). \\emph{Reliability}: Spearman--Brown split-half reliability "
        "of a site's mean visible change, averaged over 200 random splits, on sites with at least four "
        "pairs (their number in parentheses). \\emph{r}: correlation over the same sites between the "
        "records-only model's empirical-Bayes site intercepts (estimated once on the full cohort) and "
        "the sites' mean visible change (no value where the SD is 0). "
        "In the Kanto confirmation half, adding each bridge's age, kind and emergency-route class gave "
        f"an SD of {sd(facts['all']['with_bridge_facts'])} for all types and "
        f"{sd(facts['corrosion']['with_bridge_facts'])} for corrosion, and adding them with the visible "
        f"change {sd(facts['all']['with_both'])} and {sd(facts['corrosion']['with_both'])}; "
        "with 84 site units and 11 offices this check has little power."
    )  # fmt: skip
    lines = [
        "% written by scripts/table_si_spread.py from docs/research/measurements/flagship_round2_extras.json",
        "\\begin{sidewaystable}[p]", "\\singlespacing", "\\centering", f"\\caption{{{caption}}}",
        "\\label{tab:si_spread}", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{lrrlllllll}", "\\toprule",
        "& Damages & Units & \\multicolumn{3}{c}{Site intercept} & \\multicolumn{2}{c}{Contextual logit slopes} & "
        "\\multicolumn{2}{c}{Site means (sites $\\geq$4 pairs)} \\\\",
        "\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}",
        "Type & / worse & / offices & SD, records & ICC & SD, with visible change & "
        "Within sites & Between sites & Reliability (sites) & $r$ \\\\",
        "\\midrule", *body, "\\bottomrule", "\\end{tabular}", "\\end{sidewaystable}", "",
    ]  # fmt: skip
    out = HERE / "figures" / "si_table_spread.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
