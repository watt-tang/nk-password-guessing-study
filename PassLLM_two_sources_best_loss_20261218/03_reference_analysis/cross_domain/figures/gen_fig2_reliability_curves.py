import json
from pathlib import Path

import matplotlib.pyplot as plt

from paper_plot_style import COLORS, LABELS, save


DATA = Path(r"D:\杨思远\cross_domain_analysis\cross_domain_metrics.json")
SOURCES = ("rockyou", "000webhost", "taobao", "libero")


def main():
    report = json.loads(DATA.read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#666666", linewidth=1, label="Perfect")
    for source in SOURCES:
        calibration = report["sources"][source]["calibration"]
        confidence = calibration["bin_confidences"]
        accuracy = calibration["bin_accuracies"]
        counts = calibration["bin_counts"]
        x = [c for c, n in zip(confidence, counts) if n >= 50]
        y = [a for a, n in zip(accuracy, counts) if n >= 50]
        ax.plot(
            x,
            y,
            marker="o",
            markersize=3,
            linewidth=1.6,
            color=COLORS[source],
            label=LABELS[source],
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Top-1 predicted probability")
    ax.set_ylabel("Observed top-1 accuracy")
    ax.legend(frameon=False, ncol=2)
    save(fig, "fig2_reliability_curves")


if __name__ == "__main__":
    main()
