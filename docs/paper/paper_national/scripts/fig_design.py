"""Figure 1 of the flagship: multi-channel audit design, illustrative Kanto longitudinal pair, and
national cohorts.

    python3 scripts/fig_design.py   # from docs/paper/paper_national; writes figures/fig_design.pdf

(a) Two five-year inspections of one defect and (b) same-inspection noise floor from two photographs
of one defect taken at one inspection (both illustrated on blackboard-free under-deck steel-girder
corrosion pairs from the Kanto confirmation split, reproduced with permission of the Kanto Regional
Development Bureau, MLIT; rebuilt from RGB pixels only, zero EXIF, zero bridge/office identifiers).
(c) Prospective forecast registry. (d) Cohorts by regional bureau as tiles.
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
M = HERE.parent.parent / "research" / "measurements"
DARK, MID, LIGHT, PHOTO = "#1f4e79", "#5f88b0", "#d9e3ee", "0.86"
REGIONS = {"北海道": "Hokkaido", "東北": "Tohoku", "北陸": "Hokuriku", "中部": "Chubu",
           "近畿": "Kinki", "中国": "Chugoku", "四国": "Shikoku", "九州": "Kyushu", "沖縄": "Okinawa"}  # fmt: skip
TILES = {"Hokkaido": (4, 0), "Hokuriku": (3, 1), "Tohoku": (4, 1), "Chugoku": (1, 2),
         "Kinki": (2, 2), "Chubu": (3, 2), "Kanto": (4, 2), "Kyushu": (0, 3), "Shikoku": (1.5, 3),
         "Okinawa": (0, 4.15)}  # fmt: skip
# the FY2025 cohort's bridges by bureau (docs/research/2026-11-30_national_s1_confirm_preregistration.md)
COHORT = {"Hokkaido": 806, "Shikoku": 578, "Okinawa": 70}
COHORT_OTHERS = 150
W = 180 / 25.4  # Nature Communications double-column width
STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
         "font.size": 7, "axes.linewidth": 0.6, "axes.titlesize": 7.5, "pdf.fonttype": 42,
         "ps.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
         "mathtext.bf": "Arial:bold", "mathtext.it": "Arial:italic", "mathtext.cal": "Arial",
         "mathtext.sf": "Arial", "hatch.linewidth": 0.4}  # fmt: skip


def title(ax: plt.Axes, letter: str, text: str) -> None:
    """Panel title: the bold lower-case letter, then the title."""
    ax.set_title(rf"$\mathbf{{{letter}}}$  {text}", loc="left", fontsize=7.5)


def label(ax: plt.Axes, x: float, y: float, text: str, face: str = "white", color: str = "0.08",
          size: float = 6.3) -> None:  # fmt: skip
    """A text with a box fitted around it, centred on (x, y) in axes coordinates."""
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=color, linespacing=1.18,
            bbox={"boxstyle": "round,pad=0.38,rounding_size=0.22", "fc": face, "ec": DARK,
                  "lw": 0.7})  # fmt: skip


def arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7.5, lw=0.75,
                                 color="0.08", shrinkA=0, shrinkB=0))  # fmt: skip


def box(ax: plt.Axes, x: float, y: float, w: float, h: float, text: str, face: str = "white",
        color: str = "0.08", size: float = 6.3) -> None:
    """A box of a given size centred on (x, y) in axes coordinates, with its text."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.015",
                                fc=face, ec=DARK, lw=0.7))  # fmt: skip
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=color, linespacing=1.18)


def _load_kanto_pair_tiles(npz_path: Path | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load EXIF-stripped RGB pixels for Kanto half-B illustrative pairs:
    Fig. 1a longitudinal 5-yr pair (a8b417909cb2) and Fig. 1b same-inspection pair (69fcc532a25e)."""
    if npz_path is not None and npz_path.is_file():
        with np.load(npz_path) as data:
            a_prev = data["A0_prev"] if "A0_prev" in data else data["A3_prev"]
            a_curr = data["A0_curr"] if "A0_curr" in data else data["A3_curr"]
            return a_prev, a_curr, data["B1_p1"], data["B1_p2"]
    v1 = HERE.parent.parent.parent / "data/derived/inspection_vlm/v1"
    p_path = v1 / "pairs/images/c7/c7ad20b677bf1d57a6db.jpg"
    wanted = {"832bd57da2a74f42", "0bbabbb8c24890be", "34696fa4185e8c70"}
    found: dict[str, Path] = {}
    for sp in ("calib", "test_id", "test_temporal", "test_ood_office", "eval_core"):
        rf = v1 / "export" / sp / "rows.jsonl"
        if not rf.is_file():
            continue
        with rf.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                rid = str(row["id"])
                if rid in wanted and row.get("images"):
                    found[rid] = v1 / "export" / sp / row["images"][0]
                    if len(found) == len(wanted):
                        break
        if len(found) == len(wanted):
            break
    if not p_path.is_file() or len(found) < len(wanted):
        raise FileNotFoundError("Pass --tiles-npz or run on onprem_k8s node with Kanto v1 derived cache")

    def _sq(p: Path) -> np.ndarray:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
        w, h = rgb.size
        dx, dy = int(w * 0.06), int(h * 0.06)
        tr = rgb.crop((dx, dy, w - dx, h - dy))
        s = min(tr.size)
        l0, t0 = (tr.width - s) // 2, (tr.height - s) // 2
        return np.asarray(tr.crop((l0, t0, l0 + s, t0 + s)).resize((520, 520), Image.Resampling.LANCZOS))

    return _sq(p_path), _sq(found["832bd57da2a74f42"]), _sq(found["0bbabbb8c24890be"]), _sq(found["34696fa4185e8c70"])


def panel_reading(ax: plt.Axes, tiles: tuple[np.ndarray, np.ndarray]) -> None:
    prev_rgb, curr_rgb = tiles
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    for (im_arr, x0, y0, hdr, sub) in (
        (prev_rgb, 0.005, 0.565, "Previous cycle", "grade b  (s = 0.25)"),
        (curr_rgb, 0.005, 0.085, "Current (+5 yr)", "grade d  (s = 0.69)"),
    ):
        ins = ax.inset_axes([x0, y0, 0.215, 0.325])
        ins.imshow(im_arr)
        ins.set_xticks([])
        ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_edgecolor(DARK)
            sp.set_linewidth(0.8)
        ax.text(
            x0 + 0.1075,
            y0 + 0.336,
            hdr,
            ha="center",
            va="bottom",
            fontsize=6.3,
            fontweight="bold",
            transform=ax.transAxes,
        )
        ax.text(
            x0 + 0.1075,
            y0 - 0.015,
            sub,
            ha="center",
            va="top",
            fontsize=6.2,
            color=DARK,
            transform=ax.transAxes,
        )

    label(ax, 0.44, 0.50, "Frozen rater reads\neach photo alone\n(member & material\nonly; 9 answers)",
          face=LIGHT, size=6.2)  # fmt: skip
    arrow(ax, (0.232, 0.725), (0.312, 0.58))
    arrow(ax, (0.232, 0.245), (0.312, 0.42))
    label(ax, 0.805, 0.83, "Visible severity, 0 to 1\n(mean of nine answers)", size=6.2)
    label(ax, 0.805, 0.50, "Visible change =\ncurrent minus previous (+0.44)", size=6.2)
    label(ax, 0.805, 0.145, "Audit: AUROC of visible\nchange across worse,\nunchanged & repaired",
          face=DARK, color="white", size=6.2)  # fmt: skip
    arrow(ax, (0.565, 0.60), (0.675, 0.80))
    arrow(ax, (0.81, 0.72), (0.81, 0.59))
    arrow(ax, (0.81, 0.41), (0.81, 0.29))
    title(ax, "a", "Two five-year inspections of one defect (Kanto example)")


def panel_noise(ax: plt.Axes, b_tiles: tuple[np.ndarray, np.ndarray]) -> None:
    b1_rgb, b2_rgb = b_tiles
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.285, 0.985, "One defect, one inspection, one grade (d)", ha="center", va="top",
            fontsize=6.2, color="0.22", transform=ax.transAxes)  # fmt: skip
    for (im_arr, x0, hdr, sub) in (
        (b1_rgb, 0.015, "Photograph 1", "s = 0.64"),
        (b2_rgb, 0.305, "Photograph 2", "s = 0.78"),
    ):
        ins = ax.inset_axes([x0, 0.455, 0.25, 0.345])
        ins.imshow(im_arr)
        ins.set_xticks([])
        ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_edgecolor(DARK)
            sp.set_linewidth(0.8)
        ax.text(x0 + 0.125, 0.812, hdr, ha="center", va="bottom", fontsize=6.3, fontweight="bold",
                transform=ax.transAxes)  # fmt: skip
        ax.text(x0 + 0.125, 0.438, sub, ha="center", va="top", fontsize=6.2, color=DARK,
                transform=ax.transAxes)  # fmt: skip

    label(ax, 0.285, 0.155, "|difference of severity|\n(|0.78 - 0.64| = 0.14)", size=6.2)
    arrow(ax, (0.285, 0.365), (0.285, 0.265))
    xs = [0.63 + 0.033 * i for i in range(10)]
    heights = [0.4, 0.3, 0.22, 0.16, 0.11, 0.08, 0.05, 0.035, 0.02, 0.01]
    for x, h in zip(xs, heights, strict=True):
        ax.add_patch(plt.Rectangle((x, 0.08), 0.028, h, fc=MID, lw=0))
    cut = xs[7] + 0.014
    ax.plot([cut, cut], [0.06, 0.6], color=DARK, lw=0.9, ls="--")
    ax.text(cut - 0.01, 0.62, "90th percentile\n= noise floor", fontsize=6.2, color=DARK,
            ha="right", va="bottom")  # fmt: skip
    arrow(ax, (0.50, 0.155), (0.615, 0.155))
    title(ax, "b", "Noise floor (same-inspection pair)")


def panel_registry(ax: plt.Axes) -> None:
    steps = [("National\narchive", "white", "0.08"), ("Finding-drafting\nvisual rater", LIGHT, "0.08"),
             ("Sub-office &\nlot conventions", "white", "0.08"), ("Service-life &\nrepair revision", DARK, "white")]  # fmt: skip
    w, h, gap, y = 0.218, 0.22, 0.039, 0.72
    xs = [0.005 + w / 2 + (w + gap) * i for i in range(len(steps))]
    for i, (x, (text, face, color)) in enumerate(zip(xs, steps, strict=True)):
        box(ax, x, y, w, h, text, face=face, color=color, size=6.2)
        if i:
            arrow(ax, (xs[i - 1] + w / 2 + 0.004, y), (x - w / 2 - 0.004, y))
    ax.text(0.005, 0.46, "Two million longitudinal element records and 260,764 photographs across ten\n"
            "jurisdictions link visual change (frozen VLM, four engineers and field chalk) to\n"
            "sub-office and inspection-lot conventions, carry-over and Markov service lives.",
            fontsize=6.3, color="0.22", va="top", linespacing=1.35)  # fmt: skip
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    title(ax, "c", "From recording conventions to service-life revision")


def panel_data(ax: plt.Axes) -> None:
    regions = json.loads((M / "national_s1/explore_regions/regions.json").read_text("utf-8"))
    entries = regions.values() if isinstance(regions, dict) else regions
    national = {REGIONS[e["region"]]: int(e["cross"]) for e in entries}
    kanto = sum(json.loads((M / "p1_audit/half_b_n8/audit.json").read_text("utf-8"))["raters"]["E7"]
                ["overall"]["counts"].values())  # fmt: skip
    chubu = sum(json.loads((M / "chubu/audit/audit.json").read_text("utf-8"))["raters"]["E7"]
                ["overall"]["counts"].values())  # fmt: skip
    w, h, dx, dy = 1.02, 0.91, 1.1, 0.98
    for name, (col, row) in TILES.items():
        lines = [name]
        if name in national:
            lines.append(f"{national[name]:,}")
        if name == "Kanto":
            lines.append(f"DB {kanto:,}")
        if name == "Chubu":
            lines.append(f"DB {chubu:,}")
        if name != "Kanto":
            lines.append(f"({COHORT.get(name, COHORT_OTHERS)})")
        x, y = col * dx, -row * dy
        ax.add_patch(FancyBboxPatch((x, y - h), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc="#eef3f8", ec=DARK, lw=0.6))  # fmt: skip
        ax.text(x + w / 2, y - h / 2, "\n".join(lines), ha="center", va="center", fontsize=6.1,
                linespacing=1.1)  # fmt: skip
    ax.set_xlim(-0.1, 5 * dx)
    ax.set_ylim(-5.2 * dy, 0.15)
    ax.set_aspect("equal")
    ax.text(1.55, -4.18, "All ten jurisdictions studied.\nNumber: damage pairs, FY2019 to\nFY2024 reports. DB: bureau\n"
            "database pairs. (n): bridges of\nthe FY2025 cohort.",
            fontsize=6.1, color="0.22", va="top", linespacing=1.22)  # fmt: skip
    title(ax, "d", "Data by regional bureau (tiles, not a map)")


def main() -> None:
    parser = argparse.ArgumentParser()
    default_npz = Path(os.environ.get("TMPDIR", "/tmp")) / "tmp_kanto_b.npz"
    parser.add_argument("--tiles-npz", type=Path, default=default_npz)
    args = parser.parse_args()
    a_prev, a_curr, b1_rgb, b2_rgb = _load_kanto_pair_tiles(args.tiles_npz)

    plt.rcParams.update(STYLE)
    fig = plt.figure(figsize=(W, 5.15), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.38, 1], height_ratios=[1.05, 1.12])
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]),
            fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])]  # fmt: skip
    panel_reading(axes[0], (a_prev, a_curr))
    axes[0].axis("off")
    panel_noise(axes[1], (b1_rgb, b2_rgb))
    axes[1].axis("off")
    for ax, draw in zip(axes[2:], (panel_registry, panel_data), strict=True):
        draw(ax)
        ax.axis("off")
    out = HERE / "figures" / "fig_design.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=300)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
