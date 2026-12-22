"""Supplementary Fig. 1 of the flagship: per-damage shares beyond the noise floor.

    python3 scripts/fig_floor_shares.py   # from docs/paper/paper_national; writes figures/fig_floor_shares.pdf

For Kanto, Chubu and the nine regions (FY2024), the shares of damages recorded worse, unchanged and
better whose visible change exceeds the same-inspection noise floor upward (looks heavier) or
downward (looks milder), fine-tuned rater, with intervals from site-unit bootstraps. The floor is
the 90th percentile of the absolute difference between two photographs of one damage taken at the
same inspection. Inputs are the committed summaries in national_s1/explore_visible_shares; no
photographs.
Style: 180 mm wide, Arial, editable TrueType text, bold panel letters.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
M = HERE.parent.parent / "research" / "measurements" / "national_s1" / "explore_visible_shares"
# Chubu on the 7,692 audited pairs (pairs_main; chubu.json held the 7,720 before the near-duplicate exclusion)
COHORTS = [("Kanto", "kanto.json"), ("Chubu", "chubu_pairs_main.json"), ("Nine regions", "shares.json")]
GROUPS = [("worse", "Recorded\nworse"), ("same", "Recorded\nunchanged"), ("better", "Recorded\nbetter")]
UP, DOWN = "#1f4e79", "#b07d2b"
W = 180 / 25.4  # Nature Communications double-column width
STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
         "font.size": 7, "axes.linewidth": 0.6, "axes.titlesize": 7.5, "axes.spines.top": False,
         "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.fontsize": 6, "pdf.fonttype": 42,
         "ps.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
         "mathtext.bf": "Arial:bold", "mathtext.it": "Arial:italic", "mathtext.cal": "Arial",
         "mathtext.sf": "Arial"}  # fmt: skip


def title(ax: plt.Axes, letter: str, text: str) -> None:
    """Panel title: the bold lower-case letter, then the title."""
    ax.set_title(rf"$\mathbf{{{letter}}}$  {text}", loc="left", fontsize=7.5)


def main() -> None:
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.4), sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, wspace=0.04)
    letters = "abc"
    for ax, letter, (name, file) in zip(axes, letters, COHORTS, strict=True):
        rater = json.loads((M / file).read_text(encoding="utf-8"))["raters"]["E7"]
        for i, (key, _) in enumerate(GROUPS):
            block = rater["overall"][key]
            for direction, dx, color, marker in (("up", -0.12, UP, "o"), ("down", 0.12, DOWN, "s")):
                q = block[direction]
                ax.plot([i + dx] * 2, [q["low"] * 100, q["high"] * 100], color=color, lw=1.0)
                ax.plot(i + dx, q["estimate"] * 100, marker, ms=3.6, color=color)
            ax.text(i, -4.2, f"n = {block['damages']:,}", ha="center", fontsize=5.8, color="0.35")
        ax.set_xticks(range(len(GROUPS)), [g[1] for g in GROUPS])
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.5, len(GROUPS) - 0.5)
        ax.set_ylim(-6, 42)
        ax.axhline(0, color="0.75", lw=0.5)
        title(ax, letter, name)
    axes[0].set_ylabel("Damages beyond the noise floor\n(%, 95% interval)")
    axes[0].plot([], [], "o", color=UP, ms=3.6, ls="", label="Looks heavier")
    axes[0].plot([], [], "s", color=DOWN, ms=3.6, ls="", label="Looks milder")
    axes[0].legend(frameon=False, loc="upper left", handletextpad=0.3)
    out = HERE / "figures" / "fig_floor_shares.pdf"
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
