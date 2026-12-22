"""Figure 6 of the flagship: forecasts deposited before the outcome was read, then scored once.

    python3 scripts/fig_registry.py   # from docs/paper/paper_national; writes figures/fig_registry.pdf

(a) The order of events: the two deposits of the v0.1 registry (GitHub's recorded push times), the
requests for the FY2024 reports of the deposited bridges, the single scoring, and the FY2026 deposit
(v1, 4 December 2026) whose scoring waits for the FY2026 publication. (b) AUROC with the bridge-
cluster bootstrap interval of the registered forecasts per region and pooled: worsening of a
damage already recorded (the transition-table forecast) and new damage on an element recorded
without damage (the surrounding-record forecast), each with its registered bar. (c) Calibration
slope with its bridge-bootstrap interval for every deposited model of both outcomes (1 = calibrated;
below 1, forecasts too extreme); the registered forecasts are filled; the shaded band is the range
the Kanto forecasting analysis pre-specified as calibrated (0.9 to 1.1). Input: the committed scoring summary (national_registry/score/score.json);
no bridge or office appears.
Style: 180 mm wide (fixed page size, no tight bounding box), Arial, editable TrueType text, bold
panel letters; each forest panel carries its own key directly below it.
"""

import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
M = HERE.parent.parent / "research" / "measurements"
REGIONS = {"北海道": "Hokkaido", "東北": "Tohoku", "北陸": "Hokuriku", "中部": "Chubu",
           "近畿": "Kinki", "中国": "Chugoku", "四国": "Shikoku", "九州": "Kyushu", "沖縄": "Okinawa"}  # fmt: skip
MIN_EVENTS = 15
EVENTS = [  # (start, end or None, label, done)
    (date(2026, 11, 22), date(2026, 11, 23), "3 deposits of\nFY2024 forecasts", True),
    (date(2026, 11, 24), date(2026, 11, 27), "Their FY2024\nreports read", True),
    (date(2026, 11, 27), None, "Scored once", True),
    (date(2026, 12, 1), None, "FY2025 cohort's\nplan frozen", True),
    (date(2026, 12, 4), None, "FY2026 forecasts\ndeposited", True),
    (date(2027, 11, 15), None, "FY2026 reports\nout; scored", False),  # about Nov 2027
]
FORECASTS = [("worse", "table", "Worsening of a recorded damage"),
             ("new_element", "record", "New damage on an undamaged element")]  # fmt: skip
MODELS = {"table": "Transition table", "record": "Surrounding record",
          "record_climate": "Record and climate", "record_recal": "Record, recalibrated",
          "record_climate_recal": "Record and climate, recal."}  # fmt: skip
PASS = (0.9, 1.1)  # cgm_ml.eval.panel_forecast.PASS['slope'] (the Kanto forecasting plan)
COLORS = ["#1f4e79", "#b07d2b"]  # worsening, new damage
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


def panel_timeline(ax: plt.Axes) -> None:
    """The events in order, equally spaced (not to scale), each with its date."""
    for i, (start, end, label, done) in enumerate(EVENTS):
        color = "#1f4e79" if done else "#9aa7b4"
        ax.plot(i, 0, "o", ms=5.5, color=color, mfc=color if done else "white", mew=1.0)
        if not done:  # planned events carry a month, never a day
            when = ("late " if start.day > 20 else "about ") + start.strftime("%b %Y")
        elif end is None:
            when = start.strftime("%-d %b %Y")
        else:
            when = f"{start.strftime('%-d')}\u2013{end.strftime('%-d %b %Y')}"
        ax.text(i, 0.35, label, ha="center", va="bottom", fontsize=6.2, color=color)
        ax.text(i, -0.35, when, ha="center", va="top", fontsize=6, color="0.35")
    ax.plot([0, len(EVENTS) - 1], [0, 0], color="0.75", lw=0.8, zorder=0)
    ax.set_xlim(-0.6, len(EVENTS) - 0.4)
    ax.set_ylim(-1, 1.25)
    ax.axis("off")
    title(ax, "a", "Order of events (not to scale; open symbol, planned)")


def panel_scores(ax: plt.Axes, score: dict) -> None:
    names = ["All nine regions"] + list(REGIONS.values())
    ys = list(range(len(names)))[::-1]
    for j, (outcome, model, label) in enumerate(FORECASTS):
        dy = 0.17 if j == 0 else -0.17
        color = COLORS[j]
        blocks = [score[outcome]] + [score["by_area"].get(r, {}).get(outcome) for r in REGIONS]
        for y, block in zip(ys, blocks, strict=True):
            if not block or block.get("events", 0) < MIN_EVENTS:
                continue
            q = block["models"][model]["auroc"]
            ax.plot([q["low"], q["high"]], [y + dy] * 2, color=color, lw=1.0)
            ax.plot(q["estimate"], y + dy, "o" if y == ys[0] else "s", ms=3.6 if y == ys[0] else 3.2,
                    color=color)  # fmt: skip
    ax.axvline(0.5, color="0.6", lw=0.6, ls="--")
    ax.set_yticks(ys, names)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_xlim(0.4, 0.9)
    ax.set_xlabel("AUROC (95% interval)")
    ax.axhline(ys[0] - 0.5, color="0.8", lw=0.5)
    key = [Line2D([], [], marker="s", ms=3.2, color=c, lw=1.0, label=label)
           for c, (_, _, label) in zip(COLORS, FORECASTS, strict=True)]  # fmt: skip
    ax.legend(handles=key, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2,
              handlelength=1.6, columnspacing=1.2)  # fmt: skip
    title(ax, "a", "Out-of-sample five-year forecasts across nine regions")


def panel_calibration(ax: plt.Axes, score: dict) -> None:
    rows = []
    for j, (outcome, registered, _) in enumerate(FORECASTS):
        for model, label in MODELS.items():
            if model in score[outcome]["models"]:
                rows.append((j, model == registered, label, score[outcome]["models"][model]))
    ys = list(range(len(rows)))[::-1]
    ax.axvspan(*PASS, color="0.92", lw=0)
    ax.axvline(1.0, color="0.6", lw=0.6, ls="--")
    for y, (j, registered, _, block) in zip(ys, rows, strict=True):
        q = block["calibration_slope"]
        color = COLORS[j]
        ax.plot([q["low"], q["high"]], [y, y], color=color, lw=1.0)
        ax.plot(q["estimate"], y, "o", ms=3.8, color=color, mfc=color if registered else "white", mew=1.0)
    ax.set_yticks(ys, [r[2] for r in rows])
    first_new = next(i for i, r in enumerate(rows) if r[0] == 1)
    ax.axhline(ys[first_new] + 0.5, color="0.8", lw=0.5)
    for j, label in enumerate(("Worsening", "New damage")):
        group = [y for y, r in zip(ys, rows, strict=True) if r[0] == j]
        ax.text(1.02, sum(group) / len(group), label, rotation=90, va="center", ha="left", fontsize=6.3,
                color=COLORS[j], transform=ax.get_yaxis_transform())  # fmt: skip
    ax.set_xlim(0, 1.5)
    ax.set_xticks([0, 0.5, 1.0, 1.5], ["0", "0.5", "1.0", "1.5"])
    ax.set_xlabel("Calibration slope (95% interval)")
    key = [Line2D([], [], marker="o", ms=3.8, color="0.25", ls="", mew=1.0, label="Primary model"),
           Line2D([], [], marker="o", ms=3.8, color="0.25", mfc="white", ls="", mew=1.0,
                  label="Alternative model"),
           Line2D([], [], marker="s", ms=6, color="0.92", ls="", label="Calibrated band (0.9 to 1.1)")]  # fmt: skip
    ax.legend(handles=key, frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.17), ncol=2,
              handletextpad=0.3, columnspacing=1.0)  # fmt: skip
    title(ax, "b", "Calibration across forecast models")


def main() -> None:
    score = json.loads((M / "national_registry/score/score.json").read_text(encoding="utf-8"))
    plt.rcParams.update(STYLE)
    fig = plt.figure(figsize=(W, 3.35), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.05, w_pad=0.05, hspace=0.04, wspace=0.06)
    grid = fig.add_gridspec(1, 2, width_ratios=[1.3, 1])
    panel_scores(fig.add_subplot(grid[0, 0]), score)
    panel_calibration(fig.add_subplot(grid[0, 1]), score)
    out = HERE / "figures" / "fig_registry.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
