"""Figure 3 of the flagship: how the rater's answers on corrosion photographs are scored, and what
recorded worsening of corrosion looks like under a stricter score.

    python3 scripts/fig_scoring.py   # from docs/paper/paper_national; writes figures/fig_scoring.pdf

From the descriptive answer-scoring analysis (cgm_ml.eval.answer_scoring, fine-tuned rater; after
the pre-registered tests, asked for by the second simulated review), for the four cohorts:
(a) the composition of the nine answers per photograph on photographs recorded as corrosion
(Kanto, Chubu, and the two national cohorts split into Hokkaido and Shikoku and the other regions);
(b, c) the mean score of current photographs by recorded grade, under the registered score and
under the score that keeps only answers naming corrosion (and no damage);
(d) the AUROC of recorded worsening of corrosion against unchanged damages at the same previous
grade in the same region, under the registered score, without the coating answers, and with
corrosion answers only;
(e) Hokkaido and Shikoku against the other regions (other minus focus) in the two national
cohorts, under the same three scores.
Inputs are the committed answer_scoring outputs; no photographs.
Style (all flagship figures): 180 mm wide, Arial, editable TrueType text (pdf.fonttype 42), bold
panel letters; cohort colours from Okabe-Ito with the house blue and ochre, each cohort also with
its own marker.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
M = HERE.parent.parent / "research" / "measurements"
W = 180 / 25.4  # Nature Communications double-column width
STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
         "font.size": 7, "axes.linewidth": 0.6, "axes.titlesize": 7.5, "axes.spines.top": False,
         "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.fontsize": 6, "pdf.fonttype": 42,
         "ps.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
         "mathtext.bf": "Arial:bold", "mathtext.it": "Arial:italic", "mathtext.cal": "Arial",
         "mathtext.sf": "Arial"}  # fmt: skip
COHORTS = [("Kanto", "p1_audit/answer_scoring_half_b.json", "o"),
           ("Chubu", "chubu/answer_scoring.json", "s"),
           ("Nine regions, FY2024", "national_s1/answer_scoring.json", "^"),
           ("FY2025 cohort", "national_s1_confirm/answer_scoring.json", "D")]  # fmt: skip
COLORS = ["#1f4e79", "#009E73", "#b07d2b", "#CC79A7"]  # house blue, OI green, house ochre, OI pink
SCORES = [("registered", "Merged family score"), ("family_dropped", "Coating answers left out"),
          ("same_type_only", "Corrosion answers only")]  # fmt: skip
SCORE_MARKERS = ["o", "s", "D"]
CLASSES = [("same_type", "Corrosion", "#0072B2"), ("same_family", "Coating deterioration", "#E69F00"),
           ("other_family", "Another damage type", "#8c8c8c"), ("no_damage", "No damage", "#e3e3e3")]  # fmt: skip


def title(ax: plt.Axes, letter: str, text: str, **kw: object) -> None:
    """Panel title: the bold lower-case letter, then the title."""
    ax.set_title(rf"$\mathbf{{{letter}}}$  {text}", loc="left", fontsize=7.5, **kw)


def ink(color: str) -> str:
    """White text on dark fills, near-black on light ones (WCAG relative luminance)."""
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color)]
    return "white" if 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] < 0.18 else "0.1"  # noqa: PLR2004


def corrosion(rel: str) -> dict:
    return json.loads((M / rel).read_text(encoding="utf-8"))["raters"]["E7"]["corrosion"]


def shares(counts: dict[str, int]) -> list[float]:
    total = sum(counts.get(c, 0) for c, _, _ in CLASSES)
    return [counts.get(c, 0) / total for c, _, _ in CLASSES]


def panel_composition(ax: plt.Axes) -> None:
    rows: list[tuple[str, dict[str, int]]] = []
    for name, rel, _ in COHORTS:
        q = corrosion(rel)
        by_region = q.get("composition_by_region")
        if by_region and "focus" in by_region:
            short = "FY2024" if "FY2024" in name else "FY2025"
            rows.append((f"{short}, Hokkaido and Shikoku", by_region["focus"]))
            rows.append((f"{short}, other regions", by_region["other"]))
        else:
            total: dict[str, int] = {}
            for counts in q["composition"].values():
                for c, n in counts.items():
                    total[c] = total.get(c, 0) + n
            rows.append((name, total))
    for y, (_, counts) in enumerate(rows):
        left = 0.0
        for share, (_, label, color) in zip(shares(counts), CLASSES, strict=True):
            ax.barh(y, share, left=left, color=color, height=0.72, edgecolor="white", lw=0.4,
                    label=label if y == 0 else None)  # fmt: skip
            if share >= 0.05:  # noqa: PLR2004
                ax.text(left + share / 2, y, f"{100 * share:.0f}", ha="center", va="center",
                        fontsize=6, color=ink(color))  # fmt: skip
            left += share
    ax.set_yticks(range(len(rows)), [r for r, _ in rows])
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100"])
    ax.set_xlabel("Share of the nine answers per photograph (%)")
    ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(-0.02, -0.2), handlelength=1.2,
              columnspacing=1.0, title="The answer names", title_fontsize=6,
              alignment="left")  # fmt: skip
    title(ax, "a", "Answers on corrosion photographs")


def panel_grades(ax: plt.Axes, score: str, text: str, letter: str) -> None:
    grades = "bcde"
    for (name, rel, marker), color in zip(COHORTS, COLORS, strict=True):
        m = corrosion(rel)["scores"][score]["mean_current_by_grade"]
        xs = [i for i, g in enumerate(grades) if g in m]
        ax.plot(xs, [m[grades[i]] for i in xs], marker=marker, ms=4, lw=1, color=color, label=name,
                mec="white", mew=0.4)  # fmt: skip
    ax.set_xticks(range(len(grades)), list(grades))
    ax.set_xlim(-0.3, len(grades) - 0.7)
    ax.set_xlabel("Recorded corrosion grade\n(b mildest, e severest)")
    ax.set_ylim(0.15, 0.75)
    title(ax, letter, text)


def panel_aurocs(ax: plt.Axes) -> None:
    for k, ((_, rel, _), color) in enumerate(zip(COHORTS, COLORS, strict=True)):
        q = corrosion(rel)["scores"]
        for j, ((score, _), marker) in enumerate(zip(SCORES, SCORE_MARKERS, strict=True)):
            w = q[score]["worse"]
            x = k + (j - 1) * 0.22
            ax.plot([x, x], [w["low"], w["high"]], color=color, lw=1.0)
            ax.plot(x, w["estimate"], marker, ms=4.2, color=color, mew=1.0,
                    mfc=color if score == "same_type_only" else "white")  # fmt: skip
    ax.axhline(0.5, color="0.6", lw=0.6, ls="--")
    ax.set_xticks(range(len(COHORTS)), [c for c, _, _ in COHORTS])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, len(COHORTS) - 0.45)
    ax.set_ylim(0.4, 0.8)
    ax.set_ylabel("AUROC, recorded worsening\nof corrosion (95% interval)")
    title(ax, "d", "Recorded worsening of corrosion under three scores")


def score_legend(fig: plt.Figure, ax: plt.Axes) -> None:
    """One legend for the three scores, used by d and e alike (the caption says so)."""
    handles = [Line2D([], [], marker=m, ls="", ms=4.2, color="0.2", mew=1.0,
                      mfc="0.2" if s == "same_type_only" else "white", label=label)
               for (s, label), m in zip(SCORES, SCORE_MARKERS, strict=True)]  # fmt: skip
    ax.legend(handles=handles, frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0.0, 1.0),
              handletextpad=0.3, columnspacing=1.4, borderaxespad=0.2)  # fmt: skip


def panel_regions(ax: plt.Axes) -> None:
    for k, (_, rel, _) in enumerate(COHORTS[2:]):
        q = corrosion(rel)["scores"]
        for j, ((score, _), marker) in enumerate(zip(SCORES, SCORE_MARKERS, strict=True)):
            d = q[score]["regions"]["difference"]
            y = k + (j - 1) * 0.24
            ax.plot([d["low"], d["high"]], [y, y], color="0.3", lw=1.0)
            ax.plot(d["estimate"], y, marker, ms=4.2, color="0.2", mew=1.0,
                    mfc="0.2" if score == "same_type_only" else "white")  # fmt: skip
    ax.set_yticks([0, 1], ["FY2024\nreports", "FY2025\ncohort"])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(1.6, -0.6)
    ax.axvline(0.0, color="0.6", lw=0.6, ls="--")
    ax.set_xlabel("Other regions minus\nHokkaido and Shikoku\n(AUROC, 95% interval)")
    title(ax, "e", "Regional gap")


def main() -> None:
    plt.rcParams.update(STYLE)
    fig = plt.figure(figsize=(W, 5.9), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.06, w_pad=0.04, hspace=0.06, wspace=0.05)
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 0.95], width_ratios=[1.35, 1, 1])
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[0, 2], sharey=ax_b)
    ax_d = fig.add_subplot(grid[1, 0:2])
    ax_e = fig.add_subplot(grid[1, 2])
    panel_composition(ax_a)
    panel_grades(ax_b, "registered", "Merged family score", "b")
    ax_b.set_ylabel("Mean score of current photographs\n(one grade step = 0.25)")
    ax_b.legend(frameon=False, loc="upper left", handlelength=1.8, borderaxespad=0.2)
    panel_grades(ax_c, "same_type_only", "Corrosion answers only", "c")
    panel_aurocs(ax_d)
    score_legend(fig, ax_d)
    panel_regions(ax_e)
    out = HERE / "figures" / "fig_scoring.pdf"
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
