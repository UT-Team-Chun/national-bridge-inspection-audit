"""Figure 3 of the flagship: field-chalk forensics, counterfactual de-chalking and sub-grade decay.

    ../../../ml/.venv/bin/python scripts/fig_chalk.py   # from docs/paper/paper_national

Reads committed outputs:
  - docs/research/measurements/institutional_dynamics.json
  - docs/research/measurements/national_s1_confirm/chalk_counterfactual.json
Writes figures/fig_chalk.pdf (180 mm wide, Arial TrueType Type 42, redundant markers and colours,
no internal rater codes or bridge/office names).
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter, ImageFont  # noqa: E402
from scipy.ndimage import median_filter  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
M = HERE.parent.parent / "research" / "measurements"
W = 180 / 25.4
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.linewidth": 0.6,
    "axes.titlesize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.fontsize": 6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.bf": "Arial:bold",
    "mathtext.it": "Arial:italic",
    "mathtext.cal": "Arial",
    "mathtext.sf": "Arial",
}
BLUE, TEAL, RED, AMBER, GREY = "#1f4e79", "#2b7a78", "#b03a2e", "#b9770e", "#6c757d"

COHORT_SPECS = [
    ("kanto_half_b", "Kanto\n(n = 599)"),
    ("chubu", "Chubu\n(n = 823)"),
    ("national_fy2024", "Nine regions,\nFY2024 (n = 1,188)"),
    ("national_fy2025", "FY2025 cohort\n(n = 2,686)"),
]

RATER_SPECS = [
    ("E7", "Fine-tuned\n(27B)"),
    ("E14", "RL-tuned\n(27B)"),
    ("G4", "Gemma 4\n(31B)"),
    ("Base", "Untuned\nbase (27B)"),
]


def title(ax: plt.Axes, heading: str) -> None:
    letter, text = heading.split("  ", 1)
    ax.set_title(rf"$\mathbf{{{letter}}}$  {text}", loc="left", fontsize=7.5)


def load_data() -> tuple[dict, dict]:
    inst = json.loads((M / "institutional_dynamics.json").read_text(encoding="utf-8"))
    cf = json.loads(
        (M / "national_s1_confirm" / "chalk_counterfactual.json").read_text(encoding="utf-8")
    )
    return inst, cf


def panel_a(ax: plt.Axes, inst: dict) -> None:
    """Longitudinal concrete-cracking AUROC: all pairs vs zero-width-cue pairs vs pure digit OCR."""
    mf = inst["marks_and_chalk_forensics"]
    ys = np.arange(len(COHORT_SPECS))[::-1]
    specs = [
        ("vlm_all_pairs", "All cracking pairs (VLM)", BLUE, "o", 0.22, True),
        (
            "vlm_on_zero_width_cue_equal_or_absent",
            "Zero width-digit cue (w1 = w0 or absent)",
            TEAL,
            "s",
            0.0,
            True,
        ),
        (
            "pure_ocr_width_delta_all_pairs",
            "Written chalk-width digits alone (OCR)",
            AMBER,
            "^",
            -0.22,
            False,
        ),
    ]
    for idx, (ckey, _label) in enumerate(COHORT_SPECS):
        cd = mf[ckey]["cracking_causal_decomposition"]["E7"]
        y0 = ys[idx]
        for field, lbl, col, mk, dy, is_vlm in specs:
            q = cd[field]
            est, lo, hi = q["estimate"], q["low"], q["high"]
            ax.plot([lo, hi], [y0 + dy, y0 + dy], color=col, lw=1.0)
            ax.plot(
                est,
                y0 + dy,
                marker=mk,
                ms=3.8,
                color=col,
                mfc=col if is_vlm else "white",
                mew=0.9,
                label=lbl if idx == 0 else None,
            )
    ax.axvline(0.5, color=RED, lw=0.8, ls="--")
    ax.set_yticks(ys, [lbl for _, lbl in COHORT_SPECS])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.42, 0.96)
    ax.set_ylim(-1.45, len(COHORT_SPECS) - 0.30)
    ax.set_xlabel("AUROC for recorded cracking worsening\n(95% site-unit interval)")
    ax.legend(frameon=False, loc="lower right", fontsize=6.1, handlelength=1.1, labelspacing=0.22, borderaxespad=0.1)
    title(ax, "b  Longitudinal cracking signal without digit cues")


def panel_b(ax: plt.Axes, inst: dict) -> None:
    """Sub-grade crack growth inside officially unchanged grades (g0 == g1)."""
    mf = inst["marks_and_chalk_forensics"]
    ys = np.arange(len(COHORT_SPECS))[::-1]
    shares = []
    denoms = []
    aurocs = []
    for ckey, _ in COHORT_SPECS:
        unch = mf[ckey]["side_by_side_marks"]["cracking"]["same"]
        shares.append(unch["chalk_width_grew_when_both"] * 100.0)
        denoms.append(int(unch["both_width_mm_pairs"]))
        q = mf[ckey]["cracking_causal_decomposition"]["E7"][
            "vlm_unchanged_grade_chalk_grew_vs_equal"
        ]
        aurocs.append(q)

    ax.axvline(0.5, color=RED, lw=0.8, ls="--")
    for idx, y0 in enumerate(ys):
        q = aurocs[idx]
        ax.plot([q["low"], q["high"]], [y0, y0], color=BLUE, lw=1.1)
        ax.plot(q["estimate"], y0, "D", ms=3.8, color=BLUE)
        np_g = q["pairs_chalk_grew"]
        ax.text(
            0.805,
            y0,
            f"{shares[idx]:.1f}% grew\n({np_g}/{denoms[idx]:,})",
            fontsize=6.2,
            va="center",
            ha="left",
            color="#333333",
        )
    ax.text(
        0.805,
        len(COHORT_SPECS) - 0.35,
        "Chalk width\ngrew in grade:",
        fontsize=6.1,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#333333",
    )
    ax.set_yticks(ys, ["Kanto", "Chubu", "Nine regions, FY2024", "FY2025 cohort"])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.40, 0.95)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax.spines["bottom"].set_bounds(0.40, 0.80)
    ax.set_ylim(-0.55, len(COHORT_SPECS) + 0.25)
    ax.set_xlabel("VLM AUROC on unchanged official grades\n(chalk width grew vs repeated)")
    title(ax, "c  Hidden progression within unchanged grades")


def panel_c(ax: plt.Axes, cf: dict) -> None:
    """Counterfactual single-photo severe-cracking discrimination across 4 models."""
    x = np.arange(len(RATER_SPECS))
    w = 0.24
    conds = [
        ("orig", "Unmodified photograph", BLUE, -w, ""),
        ("margin_crop", "Outer 12% cropped (no board)", "#7fa6c9", 0.0, ""),
        ("dechalk", "Chalk & scale suppressed", TEAL, w, "//"),
    ]
    for vkey, lbl, col, dx, hatch in conds:
        vals = [
            cf["raters"][rk]["grade_discrimination_by_version"][vkey]["ひびわれ"]["auroc_severe_de"]
            for rk, _ in RATER_SPECS
        ]
        ax.bar(
            x + dx,
            vals,
            width=w * 0.92,
            color=col,
            edgecolor="#2c3e50",
            lw=0.5,
            hatch=hatch,
            alpha=0.9 if vkey != "dechalk" else 0.85,
            label=lbl,
        )
    ax.axhline(0.5, color=RED, lw=0.8, ls="--")
    ax.set_xticks(x, [lbl for _, lbl in RATER_SPECS])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0.45, 0.86)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8])
    ax.set_ylabel("Severe-grade AUROC (d/e vs milder,\n600 FY2025 cracking photographs)")
    ax.legend(frameon=False, loc="upper right", handlelength=1.2, borderaxespad=0.1)
    title(ax, "d  Counterfactual de-chalking retains crack signal")


def panel_d(ax: plt.Axes, cf: dict) -> None:
    """Causal visual anchoring: identical photo with synthetic 'W=0.5mm' minus 'W=0.1mm'."""
    ys = np.arange(len(RATER_SPECS))[::-1]
    for idx, (rk, _) in enumerate(RATER_SPECS):
        y0 = ys[idx]
        anch = cf["raters"][rk]["anchoring_w05_minus_w01"]["by_type"]
        cr = anch["ひびわれ"]
        co = anch["腐食"]
        ax.plot([cr["low"], cr["high"]], [y0 + 0.14, y0 + 0.14], color=BLUE, lw=1.1)
        ax.plot(
            cr["mean"],
            y0 + 0.14,
            "o",
            ms=4.0,
            color=BLUE,
            label="Concrete cracking (n = 600)" if idx == 0 else None,
        )
        ax.plot([co["low"], co["high"]], [y0 - 0.14, y0 - 0.14], color=GREY, lw=1.0)
        ax.plot(
            co["mean"],
            y0 - 0.14,
            "s",
            ms=3.6,
            color=GREY,
            mfc="white",
            mew=0.9,
            label="Steel corrosion control (n = 300)" if idx == 0 else None,
        )
    ax.axvline(0.0, color=RED, lw=0.8, ls="--")
    ax.axvline(0.25, color="#aaaaaa", lw=0.7, ls=":")
    ax.text(0.245, 0.55, "1 grade\nstep (0.25)", fontsize=6.1, ha="right", va="center", color="#555555")
    ax.set_yticks(ys, [lbl.replace("\n", " ") for _, lbl in RATER_SPECS])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.03, 0.265)
    ax.set_ylim(-1.20, len(RATER_SPECS) - 0.25)
    ax.set_xlabel("Severity shift on identical pixels,\n'W=0.5mm' minus 'W=0.1mm' (95% interval)")
    ax.legend(frameon=False, loc="lower right", fontsize=6.1, handlelength=1.1, labelspacing=0.22, borderaxespad=0.1)
    title(ax, "e  Archive fine-tuning amplifies chalk anchoring")


def _dechalk_rgb(arr: np.ndarray) -> np.ndarray:
    f = arr.astype(np.float32)
    lum = 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]
    chroma = f.max(axis=2) - f.min(axis=2)
    pil = Image.fromarray(arr)
    sm = np.asarray(pil.resize((max(arr.shape[1] // 2, 16), max(arr.shape[0] // 2, 16)), Image.Resampling.BILINEAR), dtype=np.float32)
    bg_sm = np.stack([median_filter(sm[:, :, c], size=10) for c in range(3)], axis=2)
    bg = np.asarray(
        Image.fromarray(np.clip(bg_sm, 0, 255).astype(np.uint8)).resize((arr.shape[1], arr.shape[0]), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    bg_lum = 0.299 * bg[:, :, 0] + 0.587 * bg[:, :, 1] + 0.114 * bg[:, :, 2]
    is_chalk = ((lum - bg_lum) > 26.0) | ((chroma > 34.0) & (lum >= bg_lum - 5.0))
    mask_pil = Image.fromarray((is_chalk.astype(np.uint8) * 255)).filter(ImageFilter.GaussianBlur(radius=1.2))
    alpha = (np.asarray(mask_pil, dtype=np.float32) / 255.0)[:, :, None]
    alpha = np.where(lum[:, :, None] < bg_lum[:, :, None] - 4.0, 0.0, np.clip(alpha * 1.25, 0.0, 1.0))
    return np.clip(f * (1.0 - alpha) + bg * alpha, 0, 255).astype(np.uint8)


def _synth_chalk_rgb(arr: np.ndarray, text: str) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    base = Image.fromarray(arr).convert("RGBA")
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    fs = max(18, min(base.size) // 11)
    font = ImageFont.load_default(size=fs)
    x0, y0 = int(base.width * 0.34), int(base.height * 0.16)
    bx0, by0, bx1, by1 = dr.textbbox((x0, y0), text, font=font)
    dr.text((x0, y0), text, fill=(246, 246, 238, 228), font=font)
    ov = ov.filter(ImageFilter.GaussianBlur(radius=0.45))
    pad_x, pad_top, pad_bot = 7.0, 5.5, 4.0
    box = (bx0 - pad_x, by0 - pad_top, (bx1 - bx0) + 2 * pad_x, (by1 - by0) + pad_top + pad_bot)
    return np.asarray(Image.alpha_composite(base, ov).convert("RGB"), dtype=np.uint8), box


def _load_crack_showcase(npz_path: Path | None) -> list[tuple[str, np.ndarray, tuple[float, float, float, float] | None]]:
    """Load Kanto confirmation crack tile (9fe4717f72ddc0e1), applying dechalk at full image scale
    (matching cgm_ml.eval.chalk_counterfactual) before zooming onto the crack + chalk '0.3' zone."""
    if npz_path is not None and npz_path.is_file():
        with np.load(npz_path) as data:
            sq = data["C0_orig"]
            sq_dech = data["C0_dechalk"]
    else:
        v1 = HERE.parent.parent.parent / "data/derived/inspection_vlm/v1"
        c_path = None
        for sp in ("calib", "test_id", "test_temporal", "test_ood_office", "eval_core"):
            rf = v1 / "export" / sp / "rows.jsonl"
            if not rf.is_file():
                continue
            with rf.open(encoding="utf-8") as f:
                for line in f:
                    if '"9fe4717f72ddc0e1"' in line[:64]:
                        row = json.loads(line)
                        if row["id"] == "9fe4717f72ddc0e1":
                            c_path = v1 / "export" / sp / row["images"][0]
                            break
            if c_path is not None:
                break
        if c_path is None or not c_path.is_file():
            raise FileNotFoundError("Pass --tiles-npz or run on onprem_k8s node with Kanto v1 derived cache")
        with Image.open(c_path) as im:
            rgb = im.convert("RGB")
        w, h = rgb.size
        dx, dy = int(w * 0.05), int(h * 0.05)
        tr = rgb.crop((dx, dy, w - dx, h - dy))
        s = min(tr.size)
        l0, t0 = (tr.width - s) // 2, (tr.height - s) // 2
        sq = np.asarray(tr.crop((l0, t0, l0 + s, t0 + s)).resize((520, 520), Image.Resampling.LANCZOS))
        sq_dech = _dechalk_rgb(sq)

    # Zoom onto the upper concrete crack & erased white '0.3' chalk region (y=60..240, x=60..240)
    crop = sq[60:240, 60:240].copy()
    dech = sq_dech[60:240, 60:240].copy()
    w01, box01 = _synth_chalk_rgb(crop, "W=0.1mm")
    w05, box05 = _synth_chalk_rgb(crop, "W=0.5mm")
    return [
        ("Unmodified (orig: chalk '0.3')", crop, None),
        ("Chalk-suppressed (dechalk)", dech, None),
        ("Synthetic chalk 'W=0.1mm'", w01, box01),
        ("Synthetic chalk 'W=0.5mm'", w05, box05),
    ]


def panel_showcase(
    ax: plt.Axes,
    tiles: list[tuple[str, np.ndarray, tuple[float, float, float, float] | None]],
) -> None:
    ax.axis("off")
    title(ax, "a  Pixel-level counterfactual interventions on a blackboard-free Kanto concrete-cracking photograph")
    w_box = 0.228
    gap = (1.0 - 4 * w_box) / 3.0
    for idx, (lbl, rgb_arr, bbox) in enumerate(tiles):
        x0 = idx * (w_box + gap)
        ins = ax.inset_axes([x0, 0.02, w_box, 0.82])
        ins.imshow(rgb_arr)
        ins.set_xticks([])
        ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_edgecolor(BLUE if bbox is None else TEAL)
            sp.set_linewidth(0.8)
        if bbox is not None:
            ins.add_patch(
                Rectangle(
                    (bbox[0], bbox[1]),
                    bbox[2],
                    bbox[3],
                    fill=False,
                    edgecolor=AMBER,
                    lw=0.9,
                    ls="--",
                )
            )
        ax.text(x0 + w_box / 2, 0.865, lbl, ha="center", va="bottom", fontsize=6.2, color="#1f2d3d")


def main() -> None:
    parser = argparse.ArgumentParser()
    default_npz = Path(os.environ.get("TMPDIR", "/tmp")) / "tmp_kanto_candidates.npz"
    parser.add_argument("--tiles-npz", type=Path, default=default_npz)
    args = parser.parse_args()

    inst, cf = load_data()
    showcase_tiles = _load_crack_showcase(args.tiles_npz)
    plt.rcParams.update(STYLE)
    fig = plt.figure(figsize=(W, 6.35), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.05, wspace=0.06, hspace=0.07)
    gs = fig.add_gridspec(3, 2, height_ratios=[0.82, 1.0, 1.0])
    ax_top = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    ax_d = fig.add_subplot(gs[2, 0])
    ax_e = fig.add_subplot(gs[2, 1])

    panel_showcase(ax_top, showcase_tiles)
    panel_a(ax_b, inst)
    panel_b(ax_c, inst)
    panel_c(ax_d, cf)
    panel_d(ax_e, cf)

    out = HERE / "figures" / "fig_chalk.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=300)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
