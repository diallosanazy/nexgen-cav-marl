#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _read_summary(path: Path) -> dict[tuple[float, str], dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        rows = csv.DictReader(source)
        summary = {
            (float(row["loss_probability"]), row["method"]): row
            for row in rows
            if row["scenario_id"] == "ALL_DEVELOPMENT"
        }

    expected = {
        (loss, method)
        for loss in (0.0, 0.1, 0.2)
        for method in ("shortest_path", "gpsr", "aodv")
    }
    if summary.keys() != expected:
        raise ValueError(
            f"{path}: expected pooled results for three methods and loss levels"
        )
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot the matched Waymo development-scenario results."
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=PROJECT_ROOT
        / "results/waymo_development_validation/waymo_development_validation_summary.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "results/waymo_development_validation/waymo_development_validation.png",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    summary = _read_summary(args.summary)
    loss_levels = (0.0, 0.1, 0.2)
    loss_percentages = tuple(loss * 100 for loss in loss_levels)
    methods = (
        ("shortest_path", "Shortest path", "#0072B2"),
        ("gpsr", "Greedy GPSR", "#009E73"),
        ("aodv", "AODV prototype", "#D55E00"),
    )

    figure, (delivery_axis, control_axis) = plt.subplots(
        1,
        2,
        figsize=(11, 4.8),
        constrained_layout=True,
    )
    for method, label, color in methods:
        delivery = [
            float(summary[(loss, method)]["delivery_ratio"]) * 100
            for loss in loss_levels
        ]
        delivery_axis.plot(
            loss_percentages,
            delivery,
            marker="o",
            linewidth=2,
            label=label,
            color=color,
        )

    delivery_axis.set(
        title="Message delivery",
        xlabel="Simulated channel loss",
        ylabel="Delivered messages (%)",
        xticks=loss_percentages,
        ylim=(0, 105),
    )
    delivery_axis.grid(axis="y", alpha=0.25)
    delivery_axis.legend(frameon=False)

    control_attempts = [
        float(summary[(loss, "aodv")]["mean_control_transmission_attempts"])
        for loss in loss_levels
    ]
    bars = control_axis.bar(
        loss_percentages,
        control_attempts,
        width=5.5,
        color="#D55E00",
    )
    control_axis.bar_label(bars, fmt="%.0f", padding=3)
    control_axis.set(
        title="AODV control traffic",
        xlabel="Simulated channel loss",
        ylabel="Mean control attempts per run",
        xticks=loss_percentages,
    )
    control_axis.grid(axis="y", alpha=0.25)
    control_axis.set_axisbelow(True)

    figure.suptitle("Waymo development validation")
    figure.text(
        0.5,
        -0.02,
        "Two scenarios, 50 vehicles each, five seeds; all sampled topologies "
        "were connected at 60 m. Two of 18 scheduled pairs were within 60 m.",
        ha="center",
        fontsize=9,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved development validation plot to {args.output}")


if __name__ == "__main__":
    main()
