"""Supplementary figure of the flagship: each region's positive control beside its worsening AUROCs.

    python3 scripts/fig_region_control.py   # from docs/paper/paper_national; writes figures/fig_region_control.pdf

For the nine regions outside Kanto, in FY2024 (exploration of the national audit) and in the FY2025
cohort, the repair AUROC of the fine-tuned rater (x) against the AUROC for recorded worsening of
corrosion (a) and of concrete cracking (b) (y), with 95% site-unit intervals on both axes. A region
appears for a type only with at least 15 recorded worsenings of it and for repairs only with at
least 30 recorded improvements; regions below 30 improvements are drawn with open symbols at their
repair estimate. Inputs are committed summaries only; no photographs.
Style: 180 mm wide, Arial, editable TrueType text, bold panel letters; region names are placed
greedily where they hide no other name or marker, and the y axis starts at 0.08 so that no interval
is cut (Chugoku corrosion, FY2025: 0.11 to 0.96).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
M = HERE.parent.parent / "research" / "measurements"
REGIONS = {"北海道": "Hokkaido", "東北": "Tohoku", "北陸": "Hokuriku", "中部": "Chubu", "近畿": "Kinki",
           "中国": "Chugoku", "四国": "Shikoku", "九州": "Kyushu", "沖縄": "Okinawa"}  # fmt: skip
TYPES = [("腐食", "a  Corrosion"), ("ひびわれ", "b  Concrete cracking")]
COHORTS = [("FY2024 (exploration)", "#7f9fbf", "s"), ("FY2025 cohort", "#1f4e79", "o")]
MIN_WORSE, MIN_BETTER = 15, 30
MARKER_PT = 4.2
# label offsets tried in turn (points, horizontal and vertical alignment)
OFFSETS = [(3.5, 2.5, "left", "bottom"), (3.5, -2.5, "left", "top"), (-3.5, 2.5, "right", "bottom"),
           (-3.5, -2.5, "right", "top"), (0, 4.5, "center", "bottom"), (0, -4.5, "center", "top"),
           (5, 0, "left", "center"), (-5, 0, "right", "center"), (8, 7, "left", "bottom"),
           (-8, 7, "right", "bottom"), (8, -7, "left", "top"), (-8, -7, "right", "top"),
           (0, 10, "center", "bottom"), (0, -10, "center", "top"), (14, 10, "left", "bottom"),
           (-14, 10, "right", "bottom"), (14, -10, "left", "top"), (-14, -10, "right", "top"),
           (0, 16, "center", "bottom"), (0, -16, "center", "top"), (18, 0, "left", "center"),
           (-18, 0, "right", "center"), (20, 18, "left", "bottom"), (-20, 18, "right", "bottom"),
           (20, -18, "left", "top"), (-20, -18, "right", "top"), (0, 24, "center", "bottom"),
           (0, -24, "center", "top"), (28, 0, "left", "center"), (-28, 0, "right", "center"),
           (26, 26, "left", "bottom"), (-26, 26, "right", "bottom"), (26, -26, "left", "top"),
           (-26, -26, "right", "top")]  # fmt: skip
LEADER_PT = 7  # labels set farther than this from their point get a thin leader line
HALO = [patheffects.withStroke(linewidth=1.6, foreground="white")]  # names stay legible over intervals
W = 180 / 25.4  # Nature Communications double-column width
STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
         "font.size": 7, "axes.linewidth": 0.6, "axes.titlesize": 7.5, "axes.spines.top": False,
         "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.fontsize": 6, "pdf.fonttype": 42,
         "ps.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
         "mathtext.bf": "Arial:bold", "mathtext.it": "Arial:italic", "mathtext.cal": "Arial",
         "mathtext.sf": "Arial"}  # fmt: skip


def load(rel: str) -> dict:
    return json.loads((M / rel).read_text(encoding="utf-8"))


def fy2024() -> tuple[dict, dict]:
    repairs = {k: v for k, v in load("national_s1/audit/audit.json")["raters"]["E7"]["by_area"].items()}
    meta = load("national_s1/explore_regions/regions.json")
    types: dict[str, dict] = {}
    for folder, entry in meta.items() if isinstance(meta, dict) else enumerate(meta):
        r = load(f"national_s1/explore_regions/{folder}/audit.json")["raters"]["E7"]
        for t, _ in TYPES:
            b = r["by_type"].get(t)
            if b and int(b["counts"].get("worse", 0)) >= MIN_WORSE:
                types.setdefault(entry["region"], {})[t] = b["worsening_auroc"]
    return repairs, types


def fy2025() -> tuple[dict, dict]:
    repairs = load("national_s1_confirm/audit/audit.json")["raters"]["E7"]["by_area"]
    by_region = load("national_s1_confirm/contrast.json")["raters"]["E7"]["by_region"]
    return repairs, {r: {t: v for t, v in d.items() if v.get("worse", 0) >= MIN_WORSE} for r, d in by_region.items()}


def overlap(a: Bbox, b: Bbox) -> float:
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return w * h if w > 0 and h > 0 else 0.0


def text_box(t: plt.Annotation, renderer: object) -> Bbox:
    """The label's own box with a small margin (an annotation's extent would include its leader)."""
    t.update_positions(renderer)
    return Text.get_window_extent(t, renderer).expanded(1.18, 1.45)


def place_labels(
    ax: plt.Axes,
    points: list[tuple[float, float, str, str]],
    ebars: list[tuple[float, float, float, float]],
    renderer: object,
) -> None:
    """Name each point where its label hides no other label and no marker: the first of OFFSETS that
    is free, else the one with the least overlap (greedy, in the order given)."""
    to_px = ax.transData.transform
    r = MARKER_PT * 0.8 * ax.figure.dpi / 72  # the marker with a margin
    markers = [Bbox.from_extents(*(to_px((x, y)) - r), *(to_px((x, y)) + r)) for x, y, _, _ in points]
    bar_boxes = []
    for x0, y0, x1, y1 in ebars:
        p0, p1 = to_px((x0, y0)), to_px((x1, y1))
        bar_boxes.append(
            Bbox.from_extents(
                min(p0[0], p1[0]) - 1.2,
                min(p0[1], p1[1]) - 1.2,
                max(p0[0], p1[0]) + 1.2,
                max(p0[1], p1[1]) + 1.2,
            )
        )
    frame = ax.get_window_extent(renderer)
    placed: list[Bbox] = []
    for i, (x, y, text, color) in enumerate(points):
        best: tuple[float, plt.Annotation] | None = None
        for dx, dy, ha, va in OFFSETS:
            far = max(abs(dx), abs(dy)) > LEADER_PT
            t = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                            fontsize=5.8, color=color, zorder=5, path_effects=HALO,
                            arrowprops={"arrowstyle": "-", "lw": 0.45, "color": color, "shrinkA": 1,
                                        "shrinkB": MARKER_PT * 0.6} if far else None)  # fmt: skip
            box = text_box(t, renderer)
            cost = sum(overlap(box, o) for o in placed) + 3 * sum(
                overlap(box, m) for j, m in enumerate(markers) if j != i)
            cost += 0.35 * sum(overlap(box, b) for b in bar_boxes)
            cost += box.width * box.height - overlap(box, frame)  # outside the axes
            cost += 0.004 * box.width * box.height * (dx * dx + dy * dy) ** 0.5 / LEADER_PT  # nearer is better
            # a name closer to another point than to its own would be read as that point's
            centre = ((box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2)
            own = ((centre[0] - (markers[i].x0 + r)) ** 2 + (centre[1] - (markers[i].y0 + r)) ** 2) ** 0.5
            other = min((((centre[0] - (mk.x0 + r)) ** 2 + (centre[1] - (mk.y0 + r)) ** 2) ** 0.5
                         for j, mk in enumerate(markers) if j != i), default=float("inf"))  # fmt: skip
            if other < own:
                cost += (0.2 if far else 0.6) * box.width * box.height
            if best is None or cost < best[0]:
                if best is not None:
                    best[1].remove()
                best = (cost, t)
            else:
                t.remove()

        assert best is not None
        placed.append(text_box(best[1], renderer))


def main() -> None:
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(W, 4.0), sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.05, wspace=0.05)
    data = [fy2024(), fy2025()]
    labels: dict[int, list[tuple[float, float, str, str]]] = {0: [], 1: []}
    ebars: dict[int, list[tuple[float, float, float, float]]] = {0: [], 1: []}
    for k, (ax, (t, title)) in enumerate(zip(axes, TYPES, strict=True)):
        for (label, color, marker), (repairs, types) in zip(COHORTS, data, strict=True):
            for key, name in REGIONS.items():
                rep, wor = repairs.get(key), types.get(key, {}).get(t)
                if not rep or not wor:
                    continue
                q = rep["repair_auroc"]
                enough = int(rep["counts"].get("better", 0)) >= MIN_BETTER
                ax.plot([q["low"], q["high"]], [wor["estimate"]] * 2, color=color, lw=0.55, alpha=0.55)
                ax.plot([q["estimate"]] * 2, [wor["low"], wor["high"]], color=color, lw=0.55, alpha=0.55)
                ebars[k].append((q["low"], wor["estimate"], q["high"], wor["estimate"]))
                ebars[k].append((q["estimate"], wor["low"], q["estimate"], wor["high"]))
                ax.plot(q["estimate"], wor["estimate"], marker, ms=MARKER_PT, color=color, mew=0.9,
                        mfc=color if enough else "white", zorder=3)  # fmt: skip
                labels[k].append((q["estimate"], wor["estimate"], name, color))
        ax.axhline(0.5, color="0.6", lw=0.6, ls="--")
        ax.axvline(0.5, color="0.6", lw=0.6, ls="--")
        ax.axvline(0.70, color="0.6", lw=0.6, ls=":")
        ax.set_xlim(0.15, 1.0)
        ax.set_ylim(0.08, 1.0)
        ax.set_xlabel("Repair AUROC of the region (positive control)")
        letter, text = title.split("  ", 1)
        ax.set_title(rf"$\mathbf{{{letter}}}$  {text}", loc="left", fontsize=7.5)
    axes[0].set_ylabel("AUROC, recorded worsening of the type")
    for label, color, marker in COHORTS:
        axes[0].plot([], [], marker, color=color, ms=MARKER_PT, ls="", label=label)
    axes[0].plot([], [], "o", color="0.4", mfc="white", ms=MARKER_PT, ls="", mew=0.9,
                 label="Fewer than 30 improvements")  # fmt: skip
    axes[0].legend(frameon=False, loc="lower right", handletextpad=0.3)
    # lay the figure out once, freeze it, then place the names against the final positions
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    fig.set_layout_engine("none")
    renderer = canvas.get_renderer()
    for k, ax in enumerate(axes):
        # the FY2025 cohort (confirmation) is named first, then FY2024
        place_labels(ax, sorted(labels[k], key=lambda p: p[3] != COHORTS[1][1]), ebars[k], renderer)
    out = HERE / "figures" / "fig_region_control.pdf"
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
