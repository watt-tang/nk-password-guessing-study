"""Create dependency-free SVG curves from the official eight-scenario results."""

from __future__ import annotations

from pathlib import Path


COLORS = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
)
X_LABELS = ("1M", "10M", "100M")
X_VALUES = (0, 1, 2)


def _text(x, y, value, size=14, anchor="middle", weight="normal"):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
        f'font-weight="{weight}" font-family="Arial, sans-serif">{value}</text>'
    )


def _base_svg(title: str, width: int, height: int, y_max: int, y_step: int):
    left, right, top, bottom = 82, width - 260, 68, height - 82
    plot_width = right - left
    plot_height = bottom - top
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        _text(width / 2, 32, title, 20, weight="bold"),
    ]
    for tick in range(0, y_max + 1, y_step):
        y = bottom - tick / y_max * plot_height
        elements.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" '
            'stroke="#dddddd" stroke-width="1"/>'
        )
        elements.append(_text(left - 12, y + 5, f"{tick}%", 12, "end"))
    for x, label in zip(X_VALUES, X_LABELS, strict=True):
        px = left + x * plot_width / 2
        elements.append(
            f'<line x1="{px:.1f}" y1="{top}" x2="{px:.1f}" y2="{bottom}" '
            'stroke="#eeeeee" stroke-width="1"/>'
        )
        elements.append(_text(px, bottom + 26, label, 13))
    elements.extend(
        [
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#333333"/>',
            f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#333333"/>',
            _text((left + right) / 2, height - 20, "Guess count", 14),
            f'<text x="20" y="{(top + bottom) / 2}" font-size="14" '
            'font-family="Arial, sans-serif" text-anchor="middle" '
            f'transform="rotate(-90 20 {(top + bottom) / 2})">Success rate</text>',
        ]
    )
    return elements, (left, right, top, bottom)


def _plot_line(elements, bounds, values, color, label, legend_y, y_max, width=3):
    left, right, top, bottom = bounds
    plot_width = right - left
    plot_height = bottom - top
    points = []
    for index, value in enumerate(values):
        x = left + index * plot_width / 2
        y = bottom - value / y_max * plot_height
        points.append((x, y))
    point_text = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    elements.append(
        f'<polyline points="{point_text}" fill="none" stroke="{color}" '
        f'stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>'
    )
    for x, y in points:
        elements.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}"/>'
        )
    elements.append(
        f'<line x1="{right + 22}" y1="{legend_y - 5}" '
        f'x2="{right + 48}" y2="{legend_y - 5}" stroke="{color}" stroke-width="3"/>'
    )
    elements.append(_text(right + 56, legend_y, label, 12, "start"))


def plot_results(result: dict, output_directory: Path) -> tuple[Path, Path]:
    output_directory.mkdir(parents=True, exist_ok=True)
    scenarios_path = output_directory / "real_benchmark_scenarios.svg"
    site_path = output_directory / "real_benchmark_site_comparison.svg"

    elements, bounds = _base_svg(
        "C Markov-PCFG: eight scenario success curves", 1120, 660, 20, 2
    )
    for index, scenario in enumerate(result["scenarios"]):
        values = [
            scenario["checkpoints"][str(guess)]["success_rate_pct"]
            for guess in (1_000_000, 10_000_000, 100_000_000)
        ]
        label = (
            f"{scenario['scenario']}: {scenario['train_source']} → "
            f"{scenario['test_source']}"
        )
        _plot_line(
            elements,
            bounds,
            values,
            COLORS[index],
            label,
            94 + index * 25,
            20,
        )
    elements.append("</svg>")
    scenarios_path.write_text("\n".join(elements), encoding="utf-8")

    elements, bounds = _base_svg(
        "C Markov-PCFG: same-site vs cross-site", 960, 600, 20, 2
    )
    series = (
        ("Eight-scenario mean", "all_eight_mean_pct", "#1f77b4"),
        ("Same-site mean", "same_site_mean_pct", "#ff7f0e"),
        ("Cross-site mean", "cross_site_mean_pct", "#2ca02c"),
    )
    for index, (label, key, color) in enumerate(series):
        values = [
            result["aggregate"][str(guess)][key]
            for guess in (1_000_000, 10_000_000, 100_000_000)
        ]
        _plot_line(
            elements,
            bounds,
            values,
            color,
            label,
            120 + index * 28,
            20,
            width=4,
        )
    elements.append("</svg>")
    site_path.write_text("\n".join(elements), encoding="utf-8")
    return scenarios_path, site_path


if __name__ == "__main__":
    import json
    import sys

    source = Path(sys.argv[1])
    result = json.loads(source.read_text(encoding="utf-8"))
    plot_results(result, source.parent)
