"""Figure 4 of the flagship (a, b) and Supplementary Fig. 4 (records only): recorded worsening of steel
corrosion, region by region, FY2024 and FY2025.

    python3 scripts/fig_corrosion.py   # from docs/paper/paper_national; writes figures/fig_corrosion.pdf
    python3 scripts/fig_corrosion.py --confirm FILE --out FILE   # another contrast.json (trials)

(a) Within-region AUROC of recorded corrosion worsening for the fine-tuned rater: the FY2024
reports (exploration after the pooled test: national_s1/explore_regions) and, once it exists, the
FY2025 confirmation cohort of new bridges (national_s1_confirm/contrast.json, run once). Regions
with fewer than 15 recorded worsenings are left out, as the confirmation's rule says.
(b) The confirmation's pre-registered group contrast: the other seven regions, Hokkaido and Shikoku
together, and their difference, each with its region-stratified site bootstrap interval, and the
sensitivity readings (without the largest site, offices as clusters, b-to-d worsening only).
Until the confirmation has run, (b) says so and (a) shows FY2024 alone. If its prerequisite (V-H1,
repair visible for the fine-tuned rater) was not supported, V-H2 to V-H4 are not decided: (b) says
so and (a) again shows FY2024 alone. The decisions themselves (Holm-adjusted p) are in Table 1.
Supplementary Fig. 4 (figures/fig_hs_records.pdf), records only (FY2024, no photograph): the grade
transitions of recorded corrosion worsenings,
and what the findings of unchanged corrosion records say about progression, for Hokkaido and
Shikoku against the other seven regions (national_s1/explore_hs_notes/hs_corrosion_notes.json).
Style: 180 mm wide, Arial, editable TrueType text, bold panel letters; the axis of (a) starts at
0.1 so that no interval is cut (Chugoku, FY2025: 0.11 to 0.96), and its legend sits below the axis.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
M = HERE.parent.parent / "research" / "measurements"
CONFIRM = M / "national_s1_confirm" / "contrast.json"
RATER = "E7"
CORROSION = "腐食"
MIN_WORSE = 15
REGIONS = {"北海道": "Hokkaido", "東北": "Tohoku", "北陸": "Hokuriku", "中部": "Chubu",
           "近畿": "Kinki", "中国": "Chugoku", "四国": "Shikoku", "九州": "Kyushu", "沖縄": "Okinawa"}  # fmt: skip
FOCUS = ("北海道", "四国")
NOTES = M / "national_s1" / "explore_hs_notes" / "hs_corrosion_notes.json"
GROUPS = [("Hokkaido and\nShikoku", "hokkaido_shikoku"), ("Other seven\nregions", "other_seven")]
TRANSITIONS = [("b to c", "b->c"), ("b to d", "b->d"), ("c to d", "c->d"), ("d to e", "d->e")]
FINDINGS = [("Nothing on progression", ("progression_none",)),
            ("Not progressed", ("progression_no_change",)),
            ("Progressed within grade", ("progression_progressed",)),
            ("New or repaired", ("progression_new", "progression_repaired"))]  # fmt: skip
OLD, NEW = "#7f9fbf", "#1f4e79"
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


def ink(color: str) -> str:
    """White text on dark fills, near-black on light ones (WCAG relative luminance)."""
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color)]
    return "white" if 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] < 0.18 else "0.1"  # noqa: PLR2004


def fy2024() -> dict[str, dict]:
    base = M / "national_s1" / "explore_regions"
    meta = json.loads((base / "regions.json").read_text(encoding="utf-8"))
    out = {}
    for folder, entry in (meta.items() if isinstance(meta, dict) else enumerate(meta)):
        r = json.loads((base / str(folder) / "audit.json").read_text(encoding="utf-8"))["raters"][RATER]
        block = r["by_type"].get(CORROSION)
        if block and int(block["counts"].get("worse", 0)) >= MIN_WORSE:
            out[entry["region"]] = {**block["worsening_auroc"], "worse": block["counts"]["worse"]}
    return out


def fy2025(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["raters"][RATER]


def panel_regions(ax: plt.Axes, old: dict, new: dict | None) -> None:
    names = list(REGIONS)
    ys = list(range(len(names)))[::-1]
    for y, region in zip(ys, names, strict=True):
        entries = [(old.get(region), -0.15 if new else 0.0, OLD, "s")]
        if new:
            entries.append((new["by_region"].get(region, {}).get(CORROSION), 0.15, NEW, "o"))
        for q, dy, color, marker in entries:
            if not q:
                continue
            ax.plot([q["low"], q["high"]], [y + dy] * 2, color=color, lw=1.0)
            ax.plot(q["estimate"], y + dy, marker, ms=3.4, color=color)
            ax.text(1.01, y + dy, str(q["worse"]), va="center", fontsize=5.8, color="0.35",
                    transform=ax.get_yaxis_transform())  # fmt: skip
    ax.text(1.01, 1.0, "n", va="bottom", fontsize=5.8, color="0.35", style="italic",
            transform=ax.transAxes)  # fmt: skip
    ax.plot([], [], "s", color=OLD, ms=3.4, label="FY2024 reports (exploration)")
    if new:
        ax.plot([], [], "o", color=NEW, ms=3.4, label="FY2025 cohort, new bridges (confirmation)")
    ax.axvline(0.5, color="0.6", lw=0.6, ls="--")
    ax.set_yticks(ys, [REGIONS[n] + (" *" if n in FOCUS else "") for n in names])
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlim(0.1, 1.0)
    ax.set_xlabel("AUROC, recorded corrosion worsening (95% interval)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2,
              handletextpad=0.3, columnspacing=1.2)  # fmt: skip
    title(ax, "a", "By region (* Hokkaido and Shikoku)")


def panel_contrast(ax: plt.Axes, new: dict | None, note: str | None) -> None:
    title(ax, "b", "Pre-registered contrast, FY2025 cohort")
    if new is None or note:
        ax.text(0.5, 0.5, note or "Confirmation cohort\nnot yet analysed", ha="center",
                va="center", transform=ax.transAxes, fontsize=7, color="0.5")  # fmt: skip
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        return
    readings = [("Primary", new)] + [(label, new.get(key)) for key, label in (
        ("without_largest_site", "Without largest site"), ("office_clusters", "Offices as clusters"),
        ("worse_b_to_d_only", "b-to-d worsening only"))]  # fmt: skip
    rows = [("Other seven regions", "corrosion_other", 0.5),
            ("Hokkaido and Shikoku", "corrosion_focus", 0.5),
            ("Difference", "corrosion_difference", 0.0)]  # fmt: skip
    y = 0
    labels = []
    for row_label, key, ref in rows:
        for j, (reading, block) in enumerate(readings):
            if not block or key not in block:
                continue
            q = block[key]
            color = NEW if j == 0 else OLD
            ax.plot([q["low"] - ref, q["high"] - ref], [-y] * 2, color=color, lw=1.1 if j == 0 else 0.9)
            ax.plot(q["estimate"] - ref, -y, "o" if j == 0 else "s", ms=3.6 if j == 0 else 2.8, color=color)
            labels.append((-y, f"{row_label}" if j == 0 else f"{reading}"))
            y += 1
        y += 0.6
    ax.axvline(0, color="0.6", lw=0.6, ls="--")
    ax.set_yticks([p for p, _ in labels], [t for _, t in labels])
    primary = {r for r, _, _ in rows}
    for tick, (_, text) in zip(ax.get_yticklabels(), labels, strict=True):
        if text in primary:  # the pre-registered reading in bold, its sensitivity readings below it
            tick.set_fontweight("bold")
        else:
            tick.set_fontsize(6.3)
            tick.set_color("0.3")
    ax.set_xlabel("AUROC minus 0.5 (groups) or difference in AUROC\n(95% interval)")


def _stacked(ax: plt.Axes, rows: list[tuple[str, list[float], int]], labels: list[str],
             colors: list[str], heading: str) -> None:
    for y, (_, shares, n) in zip(range(len(rows))[::-1], rows, strict=True):
        left = 0.0
        for share, color in zip(shares, colors, strict=True):
            hollow = color == "white"  # a segment drawn as an outline ("other")
            ax.barh(y, share, left=left, color=color, height=0.55, edgecolor="0.45" if hollow else "white",
                    lw=0.6 if hollow else 0.4)  # fmt: skip
            if share >= 0.05:  # noqa: PLR2004 (label only the wider segments)
                ax.text(left + share / 2, y, f"{share * 100:.0f}", ha="center", va="center",
                        fontsize=6, color=ink(color))  # fmt: skip
            left += share
        ax.text(1.01, y, f"n = {n:,}", va="center", fontsize=5.8, color="0.35",
                transform=ax.get_yaxis_transform())  # fmt: skip
    ax.set_yticks(range(len(rows))[::-1], [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100"])
    ax.set_xlabel("Share (%)")
    handles = [Patch(fc=c, ec="0.45" if c == "white" else c, lw=0.6, label=label)
               for label, c in zip(labels, colors, strict=True)]  # fmt: skip
    ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3),
              ncol=len(labels), handlelength=1.0, columnspacing=0.8, handletextpad=0.4)  # fmt: skip
    letter, text = heading.split("  ", 1)
    title(ax, letter, text)


def panel_records(left: plt.Axes, right: plt.Axes) -> None:
    groups = json.loads(NOTES.read_text(encoding="utf-8"))["groups"]
    moves, notes = [], []
    for label, key in GROUPS:
        g = groups[key]
        n_worse = int(g["corrosion_by_change"]["worse"]["n"])
        by = g["worse_corrosion_by_transition"]
        counts = [sum(by.get(f"{part} {t}", {}).get("n", 0) for part in ("rest", "bulk"))
                  for _, t in TRANSITIONS]  # fmt: skip
        moves.append((label, [c / n_worse for c in counts] + [1 - sum(counts) / n_worse], n_worse))
        same = g["corrosion_by_change"]["same"]
        notes.append((label, [sum(same.get(k) or 0.0 for k in keys) for _, keys in FINDINGS],
                      int(same["n"])))  # fmt: skip
    _stacked(left, moves, [t for t, _ in TRANSITIONS] + ["other"],
             ["#d9e3ee", "#9db8d3", "#5f88b0", "#1f4e79", "white"],
             "a  Recorded worsenings: grade change")  # fmt: skip
    _stacked(right, notes, [f for f, _ in FINDINGS], ["#e3e3e3", "#7f9fbf", "#1f4e79", "#b07d2b"],
             "b  Unchanged records: what the findings say")  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--confirm", type=Path, default=CONFIRM, help="the FY2025 contrast.json")
    parser.add_argument("--out", type=Path, default=HERE / "figures" / "fig_corrosion.pdf")
    parser.add_argument("--records-out", type=Path, default=HERE / "figures" / "fig_hs_records.pdf")
    args = parser.parse_args()
    old, new = fy2024(), fy2025(args.confirm)
    note = None
    if new is not None and not new["decisions"]["interpreted"]:
        note = "Not decided: the confirmation's\nprerequisite (repair visible)\nwas not met"
    plt.rcParams.update(STYLE)
    fig = plt.figure(figsize=(W, 3.5), layout="constrained")
    axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.1, 1]})
    panel_regions(axes[0], old, None if note else new)
    panel_contrast(axes[1], new, note)
    rec_fig = plt.figure(figsize=(W, 2.3), layout="constrained")
    records = rec_fig.subplots(1, 2)
    panel_records(*records)
    for ax in [*axes, *records]:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    rec_fig.savefig(args.records_out)
    shown = "without" if new is None or note else "with"
    print(f"wrote {args.out} ({shown} the confirmation cohort)")


if __name__ == "__main__":
    main()
