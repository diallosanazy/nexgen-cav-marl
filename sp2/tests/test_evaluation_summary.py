import csv
import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest


SUMMARY_SCRIPT = (
    Path(__file__).parents[1] / "scripts" / "summarize_waymo_evaluation.py"
)


def make_run(
    delivered_hops: list[int],
    failed_hops: list[int],
) -> dict[str, object]:
    delivered_count = len(delivered_hops)
    return {
        "method": "shortest_path",
        "metrics": {
            "message_count": delivered_count + len(failed_hops),
            "delivered_count": delivered_count,
            "mean_latency_ms": 10 if delivered_count else None,
            "p95_latency_ms": 10 if delivered_count else None,
            "data_transmission_attempts": 2,
            "control_transmission_attempts": 1,
            "deadline_misses": len(failed_hops),
        },
        "message_hops": [
            *(
                {
                    "message_id": message_id,
                    "status": "DELIVERED",
                    "hop_count": hop_count,
                }
                for message_id, hop_count in enumerate(delivered_hops)
            ),
            *(
                {
                    "message_id": len(delivered_hops) + message_id,
                    "status": "DROPPED",
                    "hop_count": hop_count,
                }
                for message_id, hop_count in enumerate(failed_hops)
            ),
        ],
    }


def write_evaluation(path: Path, runs: list[dict[str, object]]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as destination:
        json.dump(
            {
                "scenario_id": "scenario",
                "settings": {"loss_probability": 0.0},
                "runs": runs,
            },
            destination,
        )


# Failed-message hops should not raise the delivered-message average.
def test_summary_cli_weights_hops_by_delivered_message_and_excludes_failures(
    tmp_path: Path,
) -> None:
    write_evaluation(
        tmp_path / "scenario_loss_00.json.gz",
        [
            make_run([1, 3], [2]),
            make_run([4], [1, 3]),
        ],
    )
    output = tmp_path / "summary.csv"

    subprocess.run(
        [
            sys.executable,
            str(SUMMARY_SCRIPT),
            str(tmp_path),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    with output.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 2
    for row in rows:
        assert row["message_count"] == "6"
        assert row["delivered_count"] == "3"
        assert float(row["mean_hops_per_delivered_message"]) == pytest.approx(
            8 / 3
        )


def test_summary_cli_rejects_outputs_without_per_message_hops(
    tmp_path: Path,
) -> None:
    run = make_run([], [1])
    del run["message_hops"]
    write_evaluation(tmp_path / "scenario_loss_00.json.gz", [run])

    result = subprocess.run(
        [sys.executable, str(SUMMARY_SCRIPT), str(tmp_path)],
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "missing message_hops" in result.stderr
