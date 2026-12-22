"""Supplementary Fig. 2 of the flagship: what does not explain the audit.

    python3 scripts/fig_robustness.py   # from docs/paper/paper_national; writes figures/fig_robustness.pdf

(a) Image route: the same damages read from the public reports' embedded photographs and from the
bureau databases' original files (Kanto, 377 damages on 33 bridges; Chubu, 816 damages on the 150
deposited bridges), AUROC for recorded repair and recorded worsening, fine-tuned rater.
(b) Photograph size: the mean change in the severity the rater reads when the same photograph is
re-encoded at its own size (unresized, about 1,280 pixels on the long side; key r1280) and reduced
to 960 and 640 pixels (1,200 photographs; all damage types and corrosion alone), with bootstrap
intervals; the share of identical answers is printed. The first tick says "Unresized", not 1,280 px,
so that no reader takes it for a reduction (editor's spot-check 2, second simulated review).
(c) Two raters: the fine-tuned and the reinforcement-learned rater's pooled AUROCs for the four
registered cohorts (Kanto, Chubu, the nine regions in FY2024 and the FY2025 cohort) and three
quantities, against the line of equality.
Inputs are committed summaries only; no photographs.
Style: 180 mm wide, Arial, editable TrueType text, bold panel letters; quantities in (c) use the
house blue, Okabe-Ito green and the house ochre, and cohorts their own markers.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
M = HERE.parent.parent / "research" / "measurements"
DARK, LIGHT, GREEN = "#1f4e79", "#b07d2b", "#009E73"
W = 180 / 25.4  # Nature Communications double-column width
STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
         "font.size": 7, "axes.linewidth": 0.6, "axes.titlesize": 7.5, "axes.spines.top": False,
         "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.fontsize": 6, "pdf.fonttype": 42,
         "ps.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
         "mathtext.bf": "Arial:bold", "mathtext.it": "Arial:italic", "mathtext.cal": "Arial",
         "mathtext.sf": "Arial"}  # fmt: skip


def title(ax: plt.Axes, letter: str, text: str, **kw: object) -> None:
    """Panel title: the bold lower-case letter, then the title."""
    ax.set_title(rf"$\mathbf{{{letter}}}$  {text}", loc="left", fontsize=7.5, **kw)


def load(rel: str) -> dict:
    return json.loads((M / rel).read_text(encoding="utf-8"))


def panel_route(ax: plt.Axes) -> None:
    route = load("national_s1/image_route.json")["E7"]
    chubu = {k: load(f"chubu/pdf_db/{k}/audit.json")["raters"]["E7"]["overall"] for k in ("pdf", "db")}
    rows = [("Kanto, repair", route["pdf_gpu48"]["repair_auroc"], route["db_gpu48"]["repair_auroc"]),
            ("Kanto, worsening", route["pdf_gpu48"]["worsening_auroc"], route["db_gpu48"]["worsening_auroc"]),
            ("Chubu, repair", chubu["pdf"]["repair_auroc"], chubu["db"]["repair_auroc"]),
            ("Chubu, worsening", chubu["pdf"]["worsening_auroc"], chubu["db"]["worsening_auroc"])]  # fmt: skip
    ys = list(range(len(rows)))[::-1]
    for y, (_, pdf, db_orig) in zip(ys, rows, strict=True):
        for q, dy, color, marker in ((pdf, 0.13, DARK, "o"), (db_orig, -0.13, LIGHT, "s")):
            ax.plot([q["low"], q["high"]], [y + dy] * 2, color=color, lw=1.0)
            ax.plot(q["estimate"], y + dy, marker, ms=3.4, color=color)
    ax.plot([], [], "o", color=DARK, ms=3.4, label="Report photographs")
    ax.plot([], [], "s", color=LIGHT, ms=3.4, label="Database originals")
    ax.axvline(0.5, color="0.6", lw=0.6, ls="--")
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("AUROC (95% interval)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2,
              handletextpad=0.3, columnspacing=1.0)  # fmt: skip
    title(ax, "a", "Image route")


def panel_size(ax: plt.Axes) -> None:
    same = load("national_s1/explore_resolution/same_photo.json")["raters"]["E7"]
    sizes = [("r1280", "Unresized\n(~1,280 px)"), ("r960", "960 px"), ("r640", "640 px")]
    for j, (label, pick, color) in enumerate((("All types", lambda e: e["minus_orig"], DARK),
                                               ("Corrosion", lambda e: e["by_type"]["腐食"], LIGHT))):  # fmt: skip
        xs = [i + (j - 0.5) * 0.22 for i in range(len(sizes))]
        for x, (key, _) in zip(xs, sizes, strict=True):
            q = pick(same[key])
            ax.plot([x, x], [q["low"], q["high"]], color=color, lw=1.0)
            ax.plot(x, q["mean"], "o" if j == 0 else "s", ms=3.4, color=color,
                    label=label if key == "r1280" else None)  # fmt: skip
    for i, (key, _) in enumerate(sizes):
        ax.text(i, 0.049, f"{same[key]['same_greedy_answer'] * 100:.0f}% same", ha="center",
                va="center", fontsize=5.8, color="0.35")  # fmt: skip
    ax.text(-0.5, 0.058, "Identical greedy answers:", ha="left", va="center", fontsize=5.8, color="0.35")
    ax.axhline(0, color="0.6", lw=0.6, ls="--")
    ax.set_xticks(range(len(sizes)), [label for _, label in sizes])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, len(sizes) - 0.45)
    ax.set_ylim(-0.06, 0.06)
    ax.set_ylabel("Change in read severity\n(re-encoded minus original)")
    ax.legend(frameon=False, loc="lower right", handletextpad=0.3)
    title(ax, "b", "Photograph size")


def panel_raters(ax: plt.Axes) -> None:
    cohorts = {"Kanto": "p1_audit/half_b_n8/audit.json", "Chubu": "chubu/audit/audit.json",
               "Nine regions": "national_s1/audit/audit.json",
               "FY2025 cohort": "national_s1_confirm/audit/audit.json"}  # fmt: skip
    marks = {"Kanto": "o", "Chubu": "s", "Nine regions": "^", "FY2025 cohort": "D"}
    picks = {"Repair": lambda r: r["overall"]["repair_auroc"],
             "Cracking": lambda r: r["by_type"]["ひびわれ"]["worsening_auroc"],
             "Corrosion": lambda r: r["by_type"]["腐食"]["worsening_auroc"]}  # fmt: skip
    colors = {"Repair": DARK, "Cracking": GREEN, "Corrosion": LIGHT}
    for cohort, rel in cohorts.items():
        raters = load(rel)["raters"]
        for quantity, pick in picks.items():
            a, b = pick(raters["E7"])["estimate"], pick(raters["E14"])["estimate"]
            ax.plot(a, b, marks[cohort], ms=3.8, color=colors[quantity], alpha=0.9, mec="white", mew=0.3)
    ax.plot([0.45, 0.85], [0.45, 0.85], color="0.6", lw=0.6, ls="--")
    q_handles = [ax.plot([], [], "o", color=c, ms=3.4, ls="", label=q)[0] for q, c in colors.items()]
    c_handles = [ax.plot([], [], m, color="0.4", ms=3.4, ls="", label=c)[0] for c, m in marks.items()]
    ax.set_xlim(0.45, 0.85)
    ax.set_ylim(0.45, 0.85)
    ax.set_xlabel("Fine-tuned rater, AUROC")
    ax.set_ylabel("Reinforcement-learned rater, AUROC")
    first = ax.legend(handles=q_handles, frameon=False, loc="upper left", handletextpad=0.2)
    ax.add_artist(first)
    ax.legend(handles=c_handles, frameon=False, loc="lower right", handletextpad=0.2)
    title(ax, "c", "Two raters")


def main() -> None:
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.75), gridspec_kw={"width_ratios": [1.25, 1, 1]},
                             layout="constrained")  # fmt: skip
    fig.get_layout_engine().set(w_pad=0.05, wspace=0.06)
    panel_route(axes[0])
    panel_size(axes[1])
    panel_raters(axes[2])
    out = HERE / "figures" / "fig_robustness.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
