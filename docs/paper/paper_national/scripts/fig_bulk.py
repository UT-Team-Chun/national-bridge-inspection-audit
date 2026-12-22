"""Supplementary Fig. 5 of the flagship (Figure 4 before 2026-12-07): sites where nearly every damage was recorded worse at one inspection.

    python3 scripts/fig_bulk.py   # from docs/paper/paper_national; writes figures/fig_bulk.pdf
    python3 scripts/fig_bulk.py --confirm DIR --out FILE   # e and f from another folder (trials)

Panels a to d are the FY2024 exploration (nine regions, reports), fine-tuned rater.
(a) Each site unit's damage pairs (log scale) against its share recorded worse; the shaded corner
is the rule (at least 5 pairs, at least 80% worse). Unit counts carry no unit ID.
(b) AUROC against unchanged records: recorded worsenings in the rule's units and elsewhere, all
types and corrosion, with site-unit bootstrap intervals.
(c) Office means of the placement of the rule's worsenings among other units' worsenings of the
same region and type (0.5 = no difference); symbol area follows the number of damages; offices
are unnamed and sorted by their mean.
(d) Excess visible severity of the previous and the current photograph (photographs elsewhere
with the same side, type and recorded grade subtracted): the rule's worsenings with
office-bootstrap intervals, other groups with site-bootstrap intervals.
(e, f) The same two descriptions in the FY2025 confirmation cohort of new bridges
(national_s1_confirm/bulk.json and sides.json, each run once, pre-specified on 1 and 2 December
2026). A panel draws its values only when the addendum lets them be read: at least 5 units,
3 known offices with 5 damages each and 30 damages, and the confirmation's V-H1 (repair visible,
fine-tuned rater) supported. Otherwise it says why, and the values stay in the table. Until the
files exist, the panels say so.
Inputs are committed summaries only; no photographs, no site or office names.
Style: 180 mm wide, Arial, editable TrueType text, bold panel letters, no text under 5.5 pt; the
four groups of (d, f) differ in marker as well as in colour.
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
M = HERE.parent.parent / "research" / "measurements"
S1 = M / "national_s1"
CONFIRM = M / "national_s1_confirm"
RATER = "E7"
DARK, LIGHT, GREY = "#1f4e79", "#b07d2b", "0.6"
# the addenda's minimum counts for reading (bulk_contrast.MIN_BULK_UNITS, MIN_BULK_OFFICES with
# MIN_OFFICE_DAMAGES damages each, MIN_BULK_WORSE)
MINIMUM = (5, 3, 30)
OFFICES_KEY = "known_offices_with_5_damages"
SIDE_GROUPS = [("Rule's units", "bulk_worse_office", DARK, "o"), ("Worse elsewhere", "other_worse", "0.45", "s"),
               ("Unchanged", "same", "0.68", "^"), ("Better", "better", LIGHT, "D")]  # fmt: skip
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


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def placeholder(ax: plt.Axes, text: str) -> None:
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes, fontsize=6.5,
            color="0.45")  # fmt: skip
    ax.tick_params(left=False, bottom=False)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def p_text(p: float | None) -> str:
    if p is None or not math.isfinite(p):
        return "no value"
    return "p < 0.001" if p < 0.001 else f"p = {p:.2g}"  # noqa: PLR2004


def interval(q: dict) -> str:
    return f"{q['estimate']:.2f} ({q['low']:.2f}–{q['high']:.2f})"


def panel_units(ax: plt.Axes) -> None:
    d = load(S1 / "explore_bulk_all" / "unit_counts.json")
    rule = d["rule"]
    pts = [(n, w / n) for n, w in d["pairs_and_worse_per_unit"]]
    bulk = [(n, s) for n, s in pts if n >= rule["min_pairs"] and s >= rule["share"]]
    rest = [p for p in pts if p not in set(bulk)]
    ax.fill_between([rule["min_pairs"], 2000], rule["share"], 1.02, color="0.92", lw=0)
    ax.scatter(*zip(*rest, strict=True), s=5, color=GREY, alpha=0.45, lw=0)
    ax.scatter(*zip(*bulk, strict=True), s=14, color=DARK, lw=0)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 2000)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Damage pairs in the site unit")
    ax.set_ylabel("Share recorded worse")
    ax.text(0.98, 0.62, f"{d['bulk_units']} of {d['units']:,} units\nmeet the rule (shaded)",
            transform=ax.transAxes, ha="right", fontsize=6, color="0.3")  # fmt: skip
    title(ax, "a", "Site units, FY2024")


def panel_auroc(ax: plt.Axes) -> None:
    groups = {g: load(S1 / "explore_bulk_all" / g / "audit.json")["raters"][RATER]
              for g in ("bulk", "rest")}  # fmt: skip
    every = load(S1 / "audit" / "audit.json")["raters"][RATER]
    rows = [("Rule's units, all types", groups["bulk"]["overall"], DARK),
            ("Elsewhere, all types", groups["rest"]["overall"], GREY),
            ("Rule's units, corrosion", groups["bulk"]["by_type"]["腐食"], DARK),
            ("Elsewhere, corrosion", groups["rest"]["by_type"]["腐食"], GREY),
            ("All units, corrosion", every["by_type"]["腐食"], LIGHT)]  # fmt: skip
    ys = list(range(len(rows)))[::-1]
    for y, (_, block, color) in zip(ys, rows, strict=True):
        q = block["worsening_auroc"]
        ax.plot([q["low"], q["high"]], [y, y], color=color, lw=1.1)
        ax.plot(q["estimate"], y, "o", ms=3.2, color=color)
        ax.text(1.01, y, f"{int(block['counts']['worse']):,}", va="center", fontsize=5.8,
                color="0.35", transform=ax.get_yaxis_transform())  # fmt: skip
    ax.text(1.01, 1.0, "n worse", va="bottom", fontsize=5.8, color="0.35", style="italic",
            transform=ax.transAxes)  # fmt: skip
    ax.axvline(0.5, color="0.6", lw=0.6, ls="--")
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlim(0.2, 0.8)
    ax.set_xlabel("AUROC, recorded worse vs unchanged")
    title(ax, "b", "Worsening against unchanged")


def draw_offices(ax: plt.Axes, block: dict) -> None:
    """Office means of the placement (``office_test``) with the t test and the office-clustered
    interval of the AUROC within strata (``bulk_auroc_office_clusters``)."""
    test = block["office_test"]
    means = sorted(test["office_means"], key=lambda o: o["mean"])
    xs = range(1, len(means) + 1)
    # offices are letters in the order of their means, and their sizes are binned, so that no office
    # can be recognised from its count of damages
    bins = [(10, 10, "fewer than 10"), (50, 30, "10 to 49"), (float("inf"), 70, "50 or more")]

    def size(n: int) -> int:
        return next(s for upper, s, _ in bins if n < upper)

    ax.scatter(xs, [o["mean"] for o in means], s=[size(o["damages"]) for o in means],
               color=DARK, alpha=0.8, lw=0)  # fmt: skip
    for _, s, label in bins:
        ax.scatter([], [], s=s, color=DARK, alpha=0.8, lw=0, label=label)
    ax.legend(title="Damages", fontsize=5.6, title_fontsize=5.6, frameon=False, loc="lower right",
              ncol=3, handletextpad=0.2, columnspacing=0.8)  # fmt: skip
    ax.axhline(0.5, color="0.6", lw=0.6, ls="--")
    ax.set_xticks(list(xs), [chr(ord("A") + i) for i in range(len(means))])
    ax.set_xlim(0.4, len(means) + 0.6)
    ax.set_ylim(0, 1.24)  # the band above 1 holds the text
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel(f"{len(means)} offices, unnamed, in the order of their means")
    ax.set_ylabel("Mean placement among\nother worsenings")
    ax.text(0.03, 0.995, f"{test['above_half']} of {len(means)} above 0.5; t-test across offices, "
            f"{p_text(test.get('p'))}\nAUROC within strata "
            f"{interval(block['bulk_auroc_office_clusters'])}, office interval",
            transform=ax.transAxes, fontsize=5.8, color="0.3", va="top")  # fmt: skip


def draw_sides(ax: plt.Axes, sides: dict, ylim: tuple[float, float], *, legend: bool) -> None:
    """Excess visible severity by side and group (``national`` baseline, every type)."""
    for i, side in enumerate(("previous", "current")):
        for j, (label, key, color, marker) in enumerate(SIDE_GROUPS):
            q = sides["all_types"][side][key]
            if not all(math.isfinite(q[k]) for k in ("estimate", "low", "high")):
                continue
            x = i + (j - 1.5) * 0.17
            ax.plot([x, x], [q["low"], q["high"]], color=color, lw=1.0)
            ax.plot(x, q["estimate"], marker, ms=3.6, color=color, label=label if i == 0 else None)
    ax.axhline(0, color="0.6", lw=0.6, ls="--")
    ax.set_xticks([0, 1], ["Previous", "Current"])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Photograph")
    ax.set_ylabel("Severity above photographs\nof the same grade")
    if legend:
        ax.legend(frameon=False, loc="upper right", ncol=2, handletextpad=0.3, columnspacing=1.0)


def side_range(*blocks: dict) -> tuple[float, float]:
    values = [0.0]
    for sides in blocks:
        for side in ("previous", "current"):
            for _, key, _, _ in SIDE_GROUPS:
                q = sides["all_types"][side][key]
                values += [v for v in (q["low"], q["high"]) if math.isfinite(v)]
    low, high = min(values), max(values)
    pad = 0.12 * (high - low or 1.0)
    return low - pad, high + 2.2 * pad  # room for the legend


def panel_offices(ax: plt.Axes) -> None:
    draw_offices(ax, load(S1 / "explore_bulk_db" / "nat-site.json")["cohorts"]["all"][RATER])
    title(ax, "c", "By office, FY2024")


def confirm_reading(summary: dict, enough: bool, counts: dict) -> str | None:
    """Why a FY2025 description is not read, or None when it is (the addenda's section 4)."""
    if not summary["V-H1"]["supported"]:
        return "Not read: the confirmation's\nprerequisite (repair visible)\nwas not met"
    if not enough:
        units, offices, damages = MINIMUM
        return (f"Too few to read: {counts['units']} units, {counts[OFFICES_KEY]} offices\n"
                f"with 5 damages, {counts['damages']} damages\n(pre-specified minimum "
                f"{units}, {offices} and {damages})")  # fmt: skip
    return None


def sides_reading(block: dict) -> str | None:
    s = block["summary"]
    return confirm_reading(s, s["enough_to_read"], s["reading_counts"])


def panel_confirm_offices(ax: plt.Axes, folder: Path) -> None:
    title(ax, "e", "By office, FY2025 cohort")
    if not (folder / "bulk.json").is_file():
        placeholder(ax, "Pre-specified description\nnot yet run")
        return
    block = load(folder / "bulk.json")["raters"][RATER]
    test = block["summary"]["office_test"]
    why = confirm_reading(block["summary"], test["enough_to_read"], test)
    if why:
        placeholder(ax, why)
        return
    draw_offices(ax, block)


def panel_sides(ax: plt.Axes, ylim: tuple[float, float]) -> None:
    draw_sides(ax, load(S1 / "explore_bulk_sides" / "sides_v3.json")["raters"][RATER]["national"],
               ylim, legend=True)  # fmt: skip
    title(ax, "d", "Which photograph departs, FY2024")


def panel_confirm_sides(ax: plt.Axes, folder: Path, ylim: tuple[float, float]) -> None:
    title(ax, "f", "Which photograph departs, FY2025 cohort")
    if not (folder / "sides.json").is_file():
        placeholder(ax, "Pre-specified description\nnot yet run")
        return
    block = load(folder / "sides.json")["raters"][RATER]
    why = sides_reading(block)
    if why:
        placeholder(ax, why)
        return
    draw_sides(ax, block["national"], ylim, legend=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--confirm", type=Path, default=CONFIRM,
                        help="folder holding the FY2025 bulk.json and sides.json")  # fmt: skip
    parser.add_argument("--out", type=Path, default=HERE / "figures" / "fig_bulk.pdf")
    args = parser.parse_args()
    plt.rcParams.update(STYLE)
    sides24 = load(S1 / "explore_bulk_sides" / "sides_v3.json")["raters"][RATER]["national"]
    shown = [sides24]
    if (args.confirm / "sides.json").is_file():
        block = load(args.confirm / "sides.json")["raters"][RATER]
        if sides_reading(block) is None:
            shown.append(block["national"])
    ylim = side_range(*shown)
    fig = plt.figure(figsize=(W, 7.4), layout="constrained")
    rows = fig.subfigures(3, 1, hspace=0.03, height_ratios=[1, 1, 1])
    a, b = rows[0].subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.05]})
    c, d = rows[1].subplots(1, 2)
    e, f = rows[2].subplots(1, 2)
    panel_units(a)
    panel_auroc(b)
    panel_offices(c)
    panel_sides(d, ylim)
    panel_confirm_offices(e, args.confirm)
    panel_confirm_sides(f, args.confirm, ylim)
    for ax in (a, b, c, d, e, f):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
