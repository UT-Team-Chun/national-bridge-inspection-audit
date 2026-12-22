"""Figure 5 of the flagship: three-tier operational lot structure and five-year measurement carry-over.

    ../../../ml/.venv/bin/python scripts/fig_records.py   # from docs/paper/paper_national

Preserves ``cohorts()`` and ``spreads()`` for ``scripts/source_data.py`` compatibility, and adds:
  (c) Within-office leave-one-bridge-out (LOBO) peer Spearman correlations across the three
      Kanto operational tiers (sub-office territory, inspection-month lot,
      and multi-bridge site cluster).
  (d) Share of within-office variance explained by each operational tier (adjusted for degrees of
      freedom) versus photographed physical change (~2%), with the 41-office national negative
      coupling between excess carry-over and recorded worsening.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402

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
BLUE, TEAL, RED, AMBER = "#1f4e79", "#2b7a78", "#b03a2e", "#b9770e"


def title(ax: plt.Axes, heading: str) -> None:
    letter, text = heading.split("  ", 1)
    ax.set_title(rf"$\mathbf{{{letter}}}$  {text}", loc="left", fontsize=7.5)


def cohorts() -> list[dict]:
    kanto = json.loads((M / "p1_inherit/confirm_half_b/inherit.json").read_text(encoding="utf-8"))
    nat = json.loads((M / "national_registry/score/score.json").read_text(encoding="utf-8"))
    k_vs = kanto["measured_repeat_vs_chance"]
    n_c = nat["carry_over"]
    n_vs = n_c["vs_chance"]
    return [
        {
            "name": "Kanto database\n(held-out half)",
            "offices": kanto["office_heterogeneity"]["sorted_shares"],
            "share": k_vs["observed_in_strata"],
            "low": k_vs["chance_in_strata"] + k_vs["low"],
            "high": k_vs["chance_in_strata"] + k_vs["high"],
            "chance": k_vs["chance_in_strata"],
        },
        {
            "name": "Nine regions,\nreports",
            "offices": n_c["office_heterogeneity"]["sorted_shares"],
            "share": n_vs["observed_in_strata"],
            "low": n_vs["chance_in_strata"] + n_vs["low"],
            "high": n_vs["chance_in_strata"] + n_vs["high"],
            "chance": n_vs["chance_in_strata"],
        },
    ]


def spreads() -> list[tuple[str, dict]]:
    kanto = json.loads((M / "p1_panel_forecast/confirm/unit.json").read_text(encoding="utf-8"))
    nat = json.loads((M / "national_registry/score/score.json").read_text(encoding="utf-8"))
    within = "random_intercept_unit_within_office"
    k = kanto["outcomes"]["worse"]["heterogeneity"]["table"][within]
    w = nat["site_spread"]["worse_table"]
    n = nat["site_spread"]["new_element_table"]
    return [
        ("Kanto, worsening\n(site units, 12 offices)", k),
        (f"Nine regions, worsening\n({w['bridges']} bridges, {w['offices']} offices)", w[within]),
        (f"Nine regions, new damage\n({n['bridges']:,} bridges, {n['offices']} offices)", n[within]),
    ]


def batch_cascade() -> list[dict]:
    inst = json.loads((M / "institutional_dynamics.json").read_text(encoding="utf-8"))
    hb = inst["hierarchical_batch_decomposition"]
    mv = hb["measurement_repeat_variance_by_grouping"]
    wv = hb["worsening_variance_by_grouping"]
    axes = [
        ("sub_office", f"Sub-office territory\n({mv['sub_office']['distinct_office_groups']} groups)"),
        ("insp_month", f"Inspection-month lot\n({mv['insp_month']['distinct_office_groups']} monthly lots)"),
        ("unit", f"Site unit\n({mv['unit']['distinct_office_groups']} / {wv['unit']['distinct_office_groups']} site units)"),
    ]
    rows = []
    for key, label in axes:
        rep = hb["lobo_within_office_peer_tests_measurement_repeat"][key]
        wor = hb["lobo_within_office_peer_tests_worsening"][key]
        rep_v = hb["measurement_repeat_variance_by_grouping"][key]
        wor_v = hb["worsening_variance_by_grouping"][key]
        rows.append(
            {
                "key": key,
                "label": label,
                "rep_rho": rep["spearman_within_office_excess"],
                "rep_p": rep["within_office_label_permutation_p"],
                "rep_var": rep_v["df_adjusted_within_office_var_explained"],
                "wor_rho": wor["spearman_within_office_excess"],
                "wor_p": wor["within_office_label_permutation_p"],
                "wor_var": wor_v["df_adjusted_within_office_var_explained"],
            }
        )
    return rows


def panel_spread(ax: plt.Axes) -> None:
    rows = spreads()
    ys = list(range(len(rows)))[::-1]
    for y, (_, q) in zip(ys, rows, strict=True):
        ax.plot([q["low"], q["high"]], [y, y], color=BLUE, lw=1.1)
        ax.plot(q["tau"], y, "o", ms=3.8, color=BLUE)
    ax.axvline(0.5, color=RED, lw=0.8, ls="--")
    ax.text(0.53, len(rows) - 0.35, "0.5 reference", color=RED, fontsize=6.2, ha="left", va="top")
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1.55)
    ax.set_ylim(-0.6, len(rows) - 0.25)
    ax.set_xlabel("SD of site or bridge intercept within an office\n(log-odds of recorded change, 95% interval)")
    title(ax, "a  Between-bridge spread within offices")


def panel_repeat(ax: plt.Axes, data: list[dict]) -> None:
    title(ax, "b  Digit-for-digit measurement carry-over")
    for x, c in enumerate(data):
        ax.bar(x, c["share"] * 100, width=0.52, color="#d9e2ec", edgecolor="#7f9fbf", lw=0.6)
        if c["low"] is not None and c["high"] is not None:
            ax.errorbar(
                x + 0.35,
                c["share"] * 100,
                yerr=[[(c["share"] - c["low"]) * 100], [(c["high"] - c["share"]) * 100]],
                fmt="o",
                ms=2.8,
                color=BLUE,
                lw=0.9,
                capsize=1.8,
            )
        n = len(c["offices"])
        offsets = [((i % 7) - 3) * 0.035 for i in range(n)]
        ax.scatter(
            [x + o for o in offsets],
            [s * 100 for s in c["offices"]],
            s=7,
            color=BLUE,
            alpha=0.75,
            lw=0,
            zorder=3,
        )
        ax.plot([x - 0.28, x + 0.28], [c["chance"] * 100] * 2, color=RED, lw=0.9, ls="--")
    ax.set_xticks(range(len(data)), [f"{c['name']}\n{len(c['offices'])} offices" for c in data])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Measured values identical to\n5 years earlier (%)")
    ax.set_ylim(0, 125)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.spines["left"].set_bounds(0, 100)
    ax.set_xlim(-0.55, len(data) - 0.2)
    key = [
        Patch(fc="#d9e2ec", ec="#7f9fbf", lw=0.6, label="Pooled share"),
        Line2D([], [], marker="o", ms=2.8, color=BLUE, lw=0.9, label="95% interval"),
        Line2D([], [], marker="o", ms=2.6, color=BLUE, alpha=0.75, ls="", label="One office"),
        Line2D([], [], color=RED, lw=0.9, ls="--", label="Chance, same strata"),
    ]
    ax.legend(
        handles=key,
        frameon=False,
        loc="upper left",
        ncol=2,
        handlelength=1.2,
        columnspacing=0.9,
        handletextpad=0.35,
        borderaxespad=0.1,
    )


def panel_cascade(ax: plt.Axes) -> None:
    rows = batch_cascade()
    ys = np.arange(len(rows))[::-1]
    h = 0.30
    ax.barh(
        ys + h / 2,
        [r["rep_rho"] for r in rows],
        height=h * 0.9,
        color=BLUE,
        alpha=0.88,
        label="Measurement carry-over",
    )
    ax.barh(
        ys - h / 2,
        [r["wor_rho"] for r in rows],
        height=h * 0.9,
        color=TEAL,
        hatch="//",
        edgecolor="#1b4f4d",
        lw=0.4,
        alpha=0.85,
        label="Recorded grade worsening",
    )
    for idx, r in enumerate(rows):
        y0 = ys[idx]
        p_r = "p < 0.0005" if r["rep_p"] == 0 else f"p = {r['rep_p']:.3f}"
        p_w = "p < 0.0005" if r["wor_p"] == 0 else f"p = {r['wor_p']:.3f}"
        ax.text(r["rep_rho"] + 0.015, y0 + h / 2, f"{r['rep_rho']:.2f} ({p_r})", va="center", fontsize=6.1, color=BLUE)
        ax.text(r["wor_rho"] + 0.015, y0 - h / 2, f"{r['wor_rho']:.2f} ({p_w})", va="center", fontsize=6.1, color="#1b4f4d")
    ax.axvline(0.0, color="#666666", lw=0.6)
    ax.set_yticks(ys, [r["label"] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1.02)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6])
    ax.spines["bottom"].set_bounds(0.0, 0.65)
    ax.set_ylim(-0.55, len(rows) - 0.1)
    ax.set_xlabel("Within-office peer correlation with lot mates\n(leave-one-bridge-out Spearman rho, 422 / 434 of 477 Kanto bridges)")
    ax.legend(frameon=False, loc="upper right", handlelength=1.2, borderaxespad=0.1)
    title(ax, "c  Sub-office and inspection-lot clustering within offices")


def panel_variance(ax: plt.Axes) -> None:
    rows = batch_cascade()
    inst = json.loads((M / "institutional_dynamics.json").read_text(encoding="utf-8"))
    coup = inst["deterioration_curve_distortion"]["national_9_regions"]["office_carryover_vs_worsening"]

    short_labels = [
        "Sub-office",
        "Inspection\nmonth",
        "Site\nunit",
    ]
    xs = np.arange(len(rows))
    w = 0.34
    rep_v = [r["rep_var"] * 100.0 for r in rows]
    wor_v = [r["wor_var"] * 100.0 for r in rows]

    ax.bar(xs - w / 2, rep_v, width=w * 0.92, color=BLUE, alpha=0.88, label="Carry-over variance")
    ax.bar(
        xs + w / 2,
        wor_v,
        width=w * 0.92,
        color=TEAL,
        hatch="//",
        edgecolor="#1b4f4d",
        lw=0.4,
        alpha=0.85,
        label="Worsening variance",
    )
    ax.axhline(2.0, color=RED, lw=1.0, ls="--", zorder=4, label="Photographed change (~2%)")

    ax.text(
        0.02,
        0.96,
        f"Across {coup['offices']} national offices\n(carry-over vs worsening):\nraw rho = {coup['spearman_office_pi_vs_worsening_rate']:.3f}, p = {coup['p_value']:.3f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.0,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#f8f9fa", "ec": "#cccccc", "lw": 0.5},
    )
    ax.set_xticks(xs, short_labels)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 72)
    ax.set_ylabel("Within-office bridge variance\nexplained, df-adjusted (%)")
    ax.legend(frameon=False, loc="upper right", handlelength=1.2, fontsize=6.0, borderaxespad=0.1)
    title(ax, "d  Operational lot structure outweighs visible decay")


def main() -> None:
    data = cohorts()
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(2, 2, figsize=(W, 4.9), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.05, h_pad=0.06, wspace=0.07, hspace=0.09)
    panel_spread(axes[0, 0])
    panel_repeat(axes[0, 1], data)
    panel_cascade(axes[1, 0])
    panel_variance(axes[1, 1])
    out = HERE / "figures" / "fig_records.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
