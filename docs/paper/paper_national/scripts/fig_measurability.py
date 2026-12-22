"""Figure 3 of the flagship: how well the photographs, read by the rater, can show a change of grade.

    python3 scripts/fig_measurability.py   # from docs/paper/paper_national; writes figures/fig_measurability.pdf

From the descriptive strata analysis (cgm_ml.eval.audit_strata, fine-tuned rater; not
pre-registered), for the four cohorts (Kanto confirmation half, Chubu, nine regions FY2024, FY2025
cohort):
(a, b) the mean visible severity of current photographs by recorded grade, corrosion and concrete
cracking;
(c) the AUROC of recorded worsening against unchanged damages at the same previous grade in the
same region, with its site-unit interval, beside the value expected if recorded changes agreed with
the photographs as well as recorded grades do (the strata's "ceiling" field);
(d) corrosion worsening by transition: extent (b to c, d to e) against depth (b to d, c to e).
Inputs are the committed strata outputs; no photographs.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
M = HERE.parent.parent / "research" / "measurements"
COHORTS = [("Kanto", "p1_audit/strata_half_b.json", "o"), ("Chubu", "chubu/strata.json", "s"),
           ("Nine regions, FY2024", "national_s1/strata.json", "^"),
           ("FY2025 cohort", "national_s1_confirm/strata.json", "D")]  # fmt: skip
COLORS = ["#1f4e79", "#5b8a3c", "#b07d2b", "#8c3b5e"]
CORROSION, CRACKING = "腐食", "ひびわれ"


def load(rel: str) -> dict:
    return json.loads((M / rel).read_text(encoding="utf-8"))["raters"]["E7"]


def panel_grades(ax: plt.Axes, damage: str, grades: str, title: str) -> None:
    for (name, rel, marker), color in zip(COHORTS, COLORS, strict=True):
        m = load(rel)[damage]["mean_visible_severity_by_grade"]
        xs = [i for i, g in enumerate(grades) if g in m]
        ax.plot(xs, [m[grades[i]] for i in xs], marker=marker, ms=3.5, lw=1, color=color, label=name)
    ax.set_xticks(range(len(grades)), list(grades))
    ax.set_xlabel("Recorded grade of the current photograph")
    ax.set_ylim(0.25, 0.75)
    ax.set_title(title, loc="left", fontsize=7.5)


def panel_expected(ax: plt.Axes) -> None:
    labels = []
    y = 0
    for damage, name in ((CORROSION, "Corrosion"), (CRACKING, "Cracking")):
        for (cohort, rel, marker), color in zip(COHORTS, COLORS, strict=True):
            q = load(rel)[damage]["by_previous_grade"]
            ax.plot([q["low"], q["high"]], [y, y], color=color, lw=0.9)
            ax.plot(q["estimate"], y, marker, ms=3.5, color=color)
            ax.plot(q["ceiling"], y, "|", ms=7, mew=1.4, color="0.2")
            labels.append(f"{name}, {cohort}")
            y += 1
        y += 0.6
    ys = [i + (0.6 if i >= len(COHORTS) else 0) for i in range(len(labels))]
    ax.set_yticks(ys, labels)
    ax.invert_yaxis()
    ax.axvline(0.5, color="0.6", lw=0.6, ls="--")
    ax.set_xlim(0.35, 0.95)
    ax.set_xlabel("AUROC within previous grade and region")
    ax.set_title("c  Observed (symbols) and expected (bars)", loc="left", fontsize=7.5)


def panel_transitions(ax: plt.Axes) -> None:
    for k, ((cohort, rel, marker), color) in enumerate(zip(COHORTS, COLORS, strict=True)):
        classes = load(rel)[CORROSION]["classes"]
        for j, cls in enumerate(("extent", "depth")):
            q = classes[cls]
            x = j + (k - 1.5) * 0.12
            ax.plot([x, x], [q["low"], q["high"]], color=color, lw=0.9)
            ax.plot(x, q["estimate"], marker, ms=3.5, color=color)
            ax.text(x, q["high"] + 0.02, str(q["worse"]), ha="center", fontsize=5, color="0.35")
    ax.axhline(0.5, color="0.6", lw=0.6, ls="--")
    ax.set_xticks([0, 1], ["Extent\n(b to c, d to e)", "Depth\n(b to d, c to e)"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("AUROC, corrosion worsening")
    ax.set_title("d  Corrosion: which change", loc="left", fontsize=7.5)


def main() -> None:
    plt.rcParams.update({"font.size": 7, "font.family": "sans-serif", "axes.linewidth": 0.6})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), gridspec_kw={"width_ratios": [1, 1.25]})
    panel_grades(axes[0, 0], CORROSION, "bcde", "a  Corrosion: reading by recorded grade")
    axes[0, 0].set_ylabel("Mean visible severity")
    axes[0, 0].legend(fontsize=5.6, frameon=False, loc="upper left")
    panel_grades(axes[1, 0], CRACKING, "bcd", "b  Cracking: reading by recorded grade")
    axes[1, 0].set_ylabel("Mean visible severity")
    panel_expected(axes[0, 1])
    panel_transitions(axes[1, 1])
    for ax in axes.flat:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout(h_pad=1.4, w_pad=1.2)
    out = HERE / "figures" / "fig_measurability.pdf"
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
