"""Figure 6 of the flagship: sensitivity of Markov service-life curves and Soundness III repair gates to carry-over and office habits.

    ../../../ml/.venv/bin/python scripts/fig_markov_triage.py   # from docs/paper/paper_national

Reads committed output:
  - docs/research/measurements/institutional_dynamics.json
Writes figures/fig_markov_triage.pdf (180 mm wide, 1x3 horizontal layout, Arial TrueType Type 42,
redundant markers/linestyles, no office or bridge names).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
M = HERE.parent.parent / "research" / "measurements"
W = 180 / 25.4
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.linewidth": 0.6,
    "axes.titlesize": 7.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.fontsize": 6.0,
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


def title(ax: plt.Axes, heading: str) -> None:
    letter, text = heading.split("  ", 1)
    ax.set_title(rf"$\mathbf{{{letter}}}$  {text}", loc="left", fontsize=7.3)


def load_inst() -> dict:
    return json.loads((M / "institutional_dynamics.json").read_text(encoding="utf-8"))


def cumulative_curve_from_markov(m: dict, max_steps: int = 8) -> tuple[list[int], list[float]]:
    """Recover exact 5-year transient sub-matrix Q from stay_probs and mean_years_to_severe."""
    q_bb, q_cc = m["stay_probs"]
    tb = m["mean_years_to_severe_from_each_state"]["b"]
    tc = m["mean_years_to_severe_from_each_state"]["c"]
    q_bc = max(0.0, min(1.0 - q_bb, ((1.0 - q_bb) * tb - 5.0) / tc))
    Q = np.array([[q_bb, q_bc], [0.0, q_cc]], dtype=float)
    yrs = [5 * k for k in range(max_steps + 1)]
    probs = [0.0]
    qk = np.eye(2)
    for _ in range(1, max_steps + 1):
        qk = qk @ Q
        probs.append(float(1.0 - qk[0].sum()) * 100.0)
    return yrs, probs


def cumulative_curve_gamma(m_naive: dict, pi_hat: float, gamma: float, max_steps: int = 8) -> tuple[list[int], list[float]]:
    """5-year cumulative absorption curve under assumed grade-carry-over coupling gamma in [0, 1]."""
    q_bb0, q_cc0 = m_naive["stay_probs"]
    tb0 = m_naive["mean_years_to_severe_from_each_state"]["b"]
    tc0 = m_naive["mean_years_to_severe_from_each_state"]["c"]
    cond_bc = max(0.0, min(1.0, (tb0 - 5.0 / max(1.0 - q_bb0, 1e-6)) / max(tc0, 1e-6)))
    pi_g = min(max(gamma * pi_hat, 0.0), 0.95)
    sb = max(0.0, min(1.0, (q_bb0 - pi_g) / (1.0 - pi_g)))
    sc = max(0.0, min(1.0, (q_cc0 - pi_g) / (1.0 - pi_g)))
    Q = np.array([[sb, (1.0 - sb) * cond_bc], [0.0, sc]], dtype=float)
    yrs = [5 * k for k in range(max_steps + 1)]
    probs = [0.0]
    qk = np.eye(2)
    for _ in range(1, max_steps + 1):
        qk = qk @ Q
        probs.append(float(1.0 - qk[0].sum()) * 100.0)
    return yrs, probs


def panel_a(ax: plt.Axes, inst: dict) -> None:
    """Continuous sensitivity envelope of Markov mean time to severe damage over gamma in [0, 1]."""
    det = inst["deterioration_curve_distortion"]
    nat = det["national_9_regions"]
    kan = det["kanto"]

    gammas = np.linspace(0.0, 1.0, 101)
    ax.axvspan(0.25, 0.50, color="#eceff3", zorder=0)
    ax.text(0.375, 7, "25\u201350%\ncoupling", fontsize=6.0, color="#495057", ha="center", va="bottom")

    specs = [
        (
            "Painted steel, 9 regions",
            nat["steel_unified_coating_corrosion_to_de"],
            float(nat["excess_measurement_carryover_pi"]),
            BLUE,
            "-",
            "o",
        ),
        (
            "Steel corrosion, Kanto",
            kan["corrosion_b_c_to_de"],
            float(kan["excess_measurement_carryover_pi"]),
            RED,
            "--",
            "s",
        ),
        (
            "Concrete cracking, 9 regions",
            nat["cracking_b_c_to_de"],
            float(nat["excess_measurement_carryover_pi"]),
            TEAL,
            "-.",
            "^",
        ),
    ]

    for lbl, entry, pi_h, col, ls, mk in specs:
        nv = entry["years_from_initial_to_severe_ci"]["naive"]
        scale = 1.0 - gammas * pi_h
        ax.fill_between(gammas, nv["low"] * scale, nv["high"] * scale, color=col, alpha=0.11, lw=0)
        ax.plot(gammas, nv["estimate"] * scale, color=col, ls=ls, lw=1.25, label=lbl)
        for gp in (0.0, 0.5, 1.0):
            ax.plot(gp, nv["estimate"] * (1.0 - gp * pi_h), mk, color=col, ms=3.1)

    ax.set_xlim(-0.04, 1.05)
    ax.set_ylim(0, 248)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0], ["0\n(raw)", "0.25", "0.50", "0.75", "1.0"])
    ax.set_xlabel("Carry-over coupling $\\gamma$")
    ax.set_ylabel("Mean time to severe damage d/e (yr)")
    ax.legend(frameon=False, loc="upper right", handlelength=1.3, fontsize=6.0, borderaxespad=0.1)
    title(ax, "a  Markov service-life revision")


def panel_b(ax: plt.Axes, inst: dict) -> None:
    """Cumulative severe-damage curves (0-40 years): national concrete cracking sensitivity."""
    nat = inst["deterioration_curve_distortion"]["national_9_regions"]
    mk = nat["cracking_b_c_to_de"]
    pi_nat = float(nat["excess_measurement_carryover_pi"])
    ter = nat["office_regime_comparison_tertiles"]

    yrs, c_0 = cumulative_curve_gamma(mk["naive_statutory"], pi_nat, 0.0)
    _, c_25 = cumulative_curve_gamma(mk["naive_statutory"], pi_nat, 0.25)
    _, c_50 = cumulative_curve_gamma(mk["naive_statutory"], pi_nat, 0.50)
    _, c_100 = cumulative_curve_gamma(mk["naive_statutory"], pi_nat, 1.0)
    _, c_lo = cumulative_curve_from_markov(ter["cracking_low_inertia_tertile"])
    _, c_hi = cumulative_curve_from_markov(ter["cracking_high_inertia_tertile"])

    ax.fill_between(yrs, c_25, c_50, color=AMBER, alpha=0.18, lw=0)
    ax.plot(yrs, c_0, "-o", ms=2.8, lw=1.1, color=GREY, mfc="white", mew=0.9, label="Unadjusted ($\\gamma=0$)")
    ax.plot(yrs, c_50, "-s", ms=2.8, lw=1.2, color=AMBER, label="50% coupled ($\\gamma=0.50$)")
    ax.plot(yrs, c_100, "--^", ms=2.8, lw=1.1, color=RED, label="Full coupling ($\\gamma=1.0$)")
    ax.plot(yrs, c_lo, ":D", ms=2.6, lw=1.05, color=TEAL, label="Low-carry-over offices")
    ax.plot(yrs, c_hi, ":v", ms=2.6, lw=1.0, color=BLUE, label="High-carry-over offices")

    ax.set_xlim(0, 41)
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.spines["left"].set_bounds(0, 100)
    ax.set_xlabel("Years from minor cracking (grade b)")
    ax.set_ylabel("Cumulative severe cracking d/e (%)")
    ax.legend(frameon=False, loc="upper left", handlelength=1.25, fontsize=6.0, labelspacing=0.22, borderaxespad=0.05)
    title(ax, "b  Cracking trajectories by regime")


def panel_c(ax: plt.Axes, inst: dict) -> None:
    """Office-by-office Soundness III assignment spread at matched high visual severity across 928 bridges."""
    sp = inst["soundness_and_policy_impact"]
    k = sp["kanto_soundness_discordance"]
    c = sp["chubu_soundness_discordance"]

    xs = np.array([0.0, 1.0])
    medians = [
        float(np.median(k["office_soundness_III_rates_among_high_visual_severity_bridges"])) * 100.0,
        float(np.median(c["office_soundness_III_rates_among_high_visual_severity_bridges"])) * 100.0,
    ]
    bars = ax.bar(
        xs,
        medians,
        width=0.42,
        color="#d9e2ec",
        edgecolor="#5c7d9e",
        lw=0.6,
        zorder=1,
        label="Office median",
    )
    for idx, (bar, d, med) in enumerate(zip(bars, (k, c), medians, strict=True)):
        rates = [r * 100.0 for r in d["office_soundness_III_rates_among_high_visual_severity_bridges"]]
        offs = np.linspace(-0.11, 0.11, len(rates))
        ax.scatter(
            xs[idx] + offs,
            rates,
            s=15,
            color=RED,
            alpha=0.85,
            zorder=3,
            label="One office ($\\geq 10$ bridges)" if idx == 0 else None,
        )
        ax.plot([xs[idx]] * 2, [min(rates), max(rates)], color=RED, lw=0.8, alpha=0.45, zorder=2)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            max(rates) + 3.0,
            f"0\u2013{max(rates):.1f}%\n(med. {med:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=5.9,
            color="#1f3b57",
        )

    ax.set_xticks(
        xs,
        [
            f"Kanto\n({len(k['office_soundness_III_rates_among_high_visual_severity_bridges'])} offices)",
            f"Chubu\n({len(c['office_soundness_III_rates_among_high_visual_severity_bridges'])} offices)",
        ],
    )
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.spines["left"].set_bounds(0, 100)
    ax.set_ylabel("Soundness III rate on severe photos (%)")
    ax.legend(frameon=False, loc="upper right", handlelength=1.1, fontsize=6.0, labelspacing=0.25, borderaxespad=0.05)
    title(ax, "c  Office spread at Soundness III gate")


def main() -> None:
    inst = load_inst()
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.75), layout="constrained", gridspec_kw={"width_ratios": [1.06, 1.06, 0.94]})
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.04, wspace=0.06)
    panel_a(axes[0], inst)
    panel_b(axes[1], inst)
    panel_c(axes[2], inst)
    out = HERE / "figures" / "fig_markov_triage.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
