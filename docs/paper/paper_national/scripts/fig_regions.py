"""Figure 2 of the flagship: what the consistent rater confirms, cohort by cohort and region by region.

    python3 scripts/fig_regions.py   # from docs/paper/paper_national; writes figures/fig_regions.pdf

Three panels (recorded repair against unchanged; recorded worsening of concrete cracking; recorded
worsening of steel corrosion), each an AUROC with its site-unit bootstrap 95% interval for the
fine-tuned rater. Rows: the four pre-registered cohorts (Kanto, held-out half of its sites;
Chubu; nine regions pooled, FY2024 reports; the FY2025 cohort of new bridges, pooled, whose
registered tests compare within regions), then the nine regions of FY2024 one by one (exploration
after the pooled test). A region-type cell with fewer than MIN_WORSE recorded worsenings (or MIN_REPAIR
repairs) is left empty. Inputs are the committed audit summaries; no photographs, no site names.
Panel letters a to c as in the legend; two bold header rows set the pre-registered cohorts apart
from the single regions, and the FY2025 row says it is pooled over regions (its registered tests
compare within regions). 180 mm wide, Arial, editable TrueType text.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
M = HERE.parent.parent / "research" / "measurements"
RATER = "E7"  # the fine-tuned rater
MIN_WORSE = 15  # the confirmation cohort's rule for a measurable worsening cell
MIN_REPAIR = 30  # the registered regional repair rule counts regions with 30 or more
REGIONS = {"北海道": "Hokkaido", "東北": "Tohoku", "北陸": "Hokuriku", "中部": "Chubu",
           "近畿": "Kinki", "中国": "Chugoku", "四国": "Shikoku", "九州": "Kyushu", "沖縄": "Okinawa"}  # fmt: skip
# the FY2025 row pools the regions; its registered tests compare within regions (Fig. 4b, domain m23)
COHORTS = [("Kanto database (held-out half)", "p1_audit/half_b_n8/audit.json"),
           ("Chubu database", "chubu/audit/audit.json"),
           ("Nine regions, FY2024 reports (pooled)", "national_s1/audit/audit.json"),
           ("FY2025 cohort (pooled over regions)", "national_s1_confirm/audit/audit.json")]  # fmt: skip
PANELS = [("a", "Recorded repair", None, "repair_auroc", "better"),
          ("b", "Cracking, recorded worse", "ひびわれ", "worsening_auroc", "worse"),
          ("c", "Corrosion, recorded worse", "腐食", "worsening_auroc", "worse")]  # fmt: skip
W = 180 / 25.4  # Nature Communications double-column width
STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
         "font.size": 7, "axes.linewidth": 0.6, "axes.titlesize": 7.5, "axes.spines.top": False,
         "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.fontsize": 6, "pdf.fonttype": 42,
         "ps.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
         "mathtext.bf": "Arial:bold", "mathtext.it": "Arial:italic", "mathtext.cal": "Arial",
         "mathtext.sf": "Arial"}  # fmt: skip


def cell(audit: dict, damage: str | None, key: str, count: str) -> tuple | None:
    r = audit["raters"][RATER]
    block = r["overall"] if damage is None else r["by_type"].get(damage)
    if block is None:
        return None
    n = int(block["counts"].get(count, 0))
    if n < (MIN_REPAIR if count == "better" else MIN_WORSE):
        return None
    q = block[key]
    return q["estimate"], q["low"], q["high"], n


def rows() -> list[tuple[str, bool, dict]]:
    out = [(name, True, json.loads((M / path).read_text(encoding="utf-8"))) for name, path in COHORTS]
    base = M / "national_s1" / "explore_regions"
    meta = json.loads((base / "regions.json").read_text(encoding="utf-8"))
    entries = meta.items() if isinstance(meta, dict) else enumerate(meta)
    named = []
    for folder, entry in entries:
        audit = json.loads((base / str(folder) / "audit.json").read_text(encoding="utf-8"))
        named.append((REGIONS.get(entry["region"], entry["region"]), False, audit))
    return out + sorted(named, key=lambda r: list(REGIONS.values()).index(r[0]))


def main() -> None:
    data = rows()
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 3, figsize=(W, 3.75), sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, wspace=0.06)
    # two header rows (no data) set the pre-registered cohorts apart from the single regions
    headers = [("Regional and national cohorts", 0), ("Individual FY2024 regions",
                                                      len(COHORTS))]  # fmt: skip
    labels: list[tuple[str, bool]] = []
    for k, (name, registered, _) in enumerate(data):
        for text, at in headers:
            if at == k:
                labels.append((text, True))
        labels.append((name, False))
    ys = list(range(len(labels)))[::-1]
    data_ys = [y for y, (_, header) in zip(ys, labels, strict=True) if not header]
    header_ys = [y for y, (_, header) in zip(ys, labels, strict=True) if header]
    for ax, (letter, title, damage, key, count) in zip(axes, PANELS, strict=True):
        ax.axvline(0.5, color="0.6", lw=0.6, ls="--")
        if count == "better":  # the registered regional criterion
            ax.axvline(0.70, color="0.6", lw=0.6, ls=":")
        for y, (name, registered, audit) in zip(data_ys, data, strict=True):
            c = cell(audit, damage, key, count)
            if c is None:
                ax.text(0.52, y, "too few", va="center", fontsize=6.2, color="0.45")
                continue
            est, lo, hi, n = c
            color = "#1f4e79" if registered else "#7f9fbf"
            ax.plot([lo, hi], [y, y], color=color, lw=1.1 if registered else 0.9)
            ax.plot(est, y, "o" if registered else "s", ms=3.6 if registered else 3.2, color=color)
            ax.text(1.01, y, f"{n:,}", va="center", fontsize=6.2, color="0.3",
                    transform=ax.get_yaxis_transform())  # fmt: skip
        ax.text(1.01, header_ys[0], "n", va="center", fontsize=6.2, color="0.3", style="italic",
                transform=ax.get_yaxis_transform())  # fmt: skip
        ax.set_title(rf"$\mathbf{{{letter}}}$  {title}", loc="left", fontsize=7.5)
        ax.set_xlim(0.2, 1.0)
        ax.set_ylim(-0.7, len(labels) - 0.4)
        ax.set_xlabel("AUROC (95% interval)")
        ax.axhline(header_ys[1] + 0.55, color="0.8", lw=0.5)
    axes[0].set_yticks(ys, [t for t, _ in labels])
    for tick, (_, header) in zip(axes[0].yaxis.get_major_ticks(), labels, strict=True):
        if header:  # a header: bold, grey, no tick mark
            tick.label1.set_fontweight("bold")
            tick.label1.set_color("0.3")
            tick.label1.set_fontsize(6.6)
            tick.tick1line.set_visible(False)
    for ax in axes[1:]:
        for tick, (_, header) in zip(ax.yaxis.get_major_ticks(), labels, strict=True):
            if header:
                tick.tick1line.set_visible(False)
    out = HERE / "figures" / "fig_regions.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
