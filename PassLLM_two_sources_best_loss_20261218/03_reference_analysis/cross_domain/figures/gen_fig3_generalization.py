import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from paper_plot_style import COLORS, LABELS, save


METRICS = Path(r"D:\杨思远\cross_domain_analysis\cross_domain_metrics.json")
FORMAL = Path(
    r"D:\杨思远\polyguess_eval\runs\mistral_final_corrected_guess_rates.json"
)
SOURCES = ("rockyou", "000webhost", "taobao", "libero")


def main():
    report = json.loads(METRICS.read_text(encoding="utf-8"))
    formal = json.loads(FORMAL.read_text(encoding="utf-8"))["checkpoints"][0]["sources"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), gridspec_kw={"width_ratios": [1.2, 1]})
    budgets = [1_000_000, 10_000_000, 100_000_000]
    for source in SOURCES:
        values = [
            formal[source]["accuracy_1m"] * 100,
            formal[source]["accuracy_10m"] * 100,
            formal[source]["accuracy_100m"] * 100,
        ]
        axes[0].plot(
            budgets,
            values,
            marker="o",
            linewidth=1.7,
            color=COLORS[source],
            label=LABELS[source],
        )
    axes[0].set_xscale("log")
    axes[0].set_xticks(budgets)
    axes[0].set_xticklabels(["1M", "10M", "100M"])
    axes[0].set_xlabel("Monte Carlo guess budget")
    axes[0].set_ylabel("Coverage (%)")
    axes[0].legend(frameon=False, ncol=2)

    rates = [report["sources"][source]["accuracy_10m"] * 100 for source in SOURCES]
    lower = [
        (report["sources"][source]["accuracy_10m"] - report["sources"][source]["ci95_low"])
        * 100
        for source in SOURCES
    ]
    upper = [
        (report["sources"][source]["ci95_high"] - report["sources"][source]["accuracy_10m"])
        * 100
        for source in SOURCES
    ]
    positions = np.arange(len(SOURCES))
    axes[1].bar(
        positions,
        rates,
        color=[COLORS[source] for source in SOURCES],
        width=0.68,
    )
    axes[1].errorbar(positions, rates, yerr=[lower, upper], fmt="none", color="black", capsize=3)
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels([LABELS[source] for source in SOURCES], rotation=20, ha="right")
    axes[1].set_ylabel("10M coverage (%)")
    for x, value in zip(positions, rates):
        axes[1].text(x, value + 0.7, f"{value:.1f}", ha="center", va="bottom", fontsize=8)
    gap = report["generalization_gap_10m"]["gap"] * 100
    axes[1].text(
        0.02,
        0.96,
        f"max-min gap: {gap:.2f} pp",
        transform=axes[1].transAxes,
        ha="left",
        va="top",
        fontsize=9,
    )
    axes[1].set_ylim(0, max(rates) * 1.25)
    fig.tight_layout()
    save(fig, "fig3_cross_domain_generalization")


if __name__ == "__main__":
    main()
