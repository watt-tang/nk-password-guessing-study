import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from paper_plot_style import COLORS, FIG_DIR, LABELS, save


DATA = Path(r"D:\杨思远\cross_domain_analysis\cross_domain_metrics.json")


def main():
    report = json.loads(DATA.read_text(encoding="utf-8"))
    item = report["rms_standardized_mean_difference"]
    sources = item["sources"]
    matrix = np.asarray(item["matrix"])
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    image = ax.imshow(matrix, cmap="cividis", vmin=0, vmax=max(1.0, matrix.max()))
    ax.set_xticks(range(len(sources)))
    ax.set_yticks(range(len(sources)))
    ax.set_xticklabels([LABELS[source] for source in sources], rotation=20, ha="right")
    ax.set_yticklabels([LABELS[source] for source in sources])
    for row in range(len(sources)):
        for column in range(len(sources)):
            value = matrix[row, column]
            ax.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value < matrix.max() * 0.55 else "black",
                fontsize=9,
            )
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("RMS standardized mean difference")
    ax.set_xlabel("Test source")
    ax.set_ylabel("Test source")
    save(fig, "fig1_distribution_distance_heatmap")


if __name__ == "__main__":
    main()
