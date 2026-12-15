#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


SUMMARY_FIELDS = (
    "loss_probability",
    "scenario_id",
    "method",
    "run_count",
    "message_count",
    "delivered_count",
    "delivery_ratio",
    "mean_latency_ms",
    "mean_run_p95_latency_ms",
    "mean_data_transmission_attempts",
    "mean_control_transmission_attempts",
    "mean_deadline_misses",
    "mean_hops_per_delivered_message",
)


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize_runs(
    loss_probability: float,
    scenario_id: str,
    method: str,
    runs: list[dict[str, Any]],
) -> dict[str, int | float | str | None]:
    if not runs:
        raise ValueError("at least one run is required")

    metrics = [run["metrics"] for run in runs]
    message_count = sum(metric["message_count"] for metric in metrics)
    delivered_count = sum(metric["delivered_count"] for metric in metrics)
    delivered_latency_total = sum(
        metric["mean_latency_ms"] * metric["delivered_count"]
        for metric in metrics
        if metric["mean_latency_ms"] is not None
    )
    # Failed packets keep their hop counts, but do not enter this average.
    delivered_hop_total = 0
    for run, metric in zip(runs, metrics, strict=True):
        if "message_hops" not in run:
            raise ValueError(
                "evaluation run is missing message_hops; rerun it with "
                "hop-count export enabled"
            )
        delivered_messages = [
            item
            for item in run["message_hops"]
            if item["status"] == "DELIVERED"
        ]
        if len(delivered_messages) != metric["delivered_count"]:
            raise ValueError(
                f"{scenario_id}/{method}: message_hops delivered count does "
                "not match metrics"
            )
        delivered_hop_total += sum(
            item["hop_count"] for item in delivered_messages
        )
        if metric["delivered_count"] and metric["mean_latency_ms"] is None:
            raise ValueError(
                f"{scenario_id}/{method}: delivered messages have no mean "
                "latency"
            )

    return {
        "loss_probability": loss_probability,
        "scenario_id": scenario_id,
        "method": method,
        "run_count": len(runs),
        "message_count": message_count,
        "delivered_count": delivered_count,
        "delivery_ratio": (
            delivered_count / message_count if message_count else None
        ),
        "mean_latency_ms": (
            delivered_latency_total / delivered_count
            if delivered_count
            else None
        ),
        "mean_run_p95_latency_ms": _mean(
            [
                metric["p95_latency_ms"]
                for metric in metrics
                if metric["p95_latency_ms"] is not None
            ]
        ),
        "mean_data_transmission_attempts": _mean(
            [metric["data_transmission_attempts"] for metric in metrics]
        ),
        "mean_control_transmission_attempts": _mean(
            [metric["control_transmission_attempts"] for metric in metrics]
        ),
        "mean_deadline_misses": _mean(
            [metric["deadline_misses"] for metric in metrics]
        ),
        "mean_hops_per_delivered_message": (
            delivered_hop_total / delivered_count if delivered_count else None
        ),
    }


def summarize_directory(input_dir: Path) -> list[dict[str, int | float | str | None]]:
    grouped_runs: dict[
        tuple[float, str, str], list[dict[str, Any]]
    ] = defaultdict(list)

    files = sorted(input_dir.glob("*_loss_*.json.gz"))
    if not files:
        raise ValueError(f"no compressed evaluation files found in {input_dir}")

    for path in files:
        with gzip.open(path, "rt", encoding="utf-8") as source:
            evaluation = json.load(source)
        loss_probability = evaluation["settings"]["loss_probability"]
        scenario_id = evaluation["scenario_id"]
        for run in evaluation["runs"]:
            grouped_runs[
                (loss_probability, scenario_id, run["method"])
            ].append(run)

    rows = [
        summarize_runs(loss, scenario_id, method, runs)
        for (loss, scenario_id, method), runs in grouped_runs.items()
    ]
    pooled_runs: dict[tuple[float, str], list[dict[str, Any]]] = defaultdict(list)
    for (loss, _scenario_id, method), runs in grouped_runs.items():
        pooled_runs[(loss, method)].extend(runs)
    rows.extend(
        summarize_runs(loss, "ALL_HELD_OUT", method, runs)
        for (loss, method), runs in pooled_runs.items()
    )
    method_order = {
        "shortest_path": 0,
        "gpsr": 1,
        "aodv": 2,
        "ppo": 3,
        "mappo": 4,
    }
    rows.sort(
        key=lambda row: (
            row["loss_probability"],
            row["scenario_id"] == "ALL_HELD_OUT",
            row["scenario_id"],
            method_order.get(str(row["method"]), len(method_order)),
        )
    )
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Summarize compressed matched Waymo evaluation outputs."
    )
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    output = args.output or args.input_dir / "waymo_heldout_50m_summary.csv"
    rows = summarize_directory(args.input_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} summary rows to {output}")


if __name__ == "__main__":
    main()
