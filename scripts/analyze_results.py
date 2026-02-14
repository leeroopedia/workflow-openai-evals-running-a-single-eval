#!/usr/bin/env python3
"""
Analyze results from an eval run.

Reads a JSONL log file produced by run_eval.py and prints summary
statistics, per-sample details, and accuracy breakdowns.

Usage:
    # Analyze a specific log file
    python scripts/analyze_results.py /tmp/evallogs/run_id_model_eval.jsonl

    # Show per-sample details
    python scripts/analyze_results.py /tmp/evallogs/run_id_model_eval.jsonl --verbose

    # Analyze all logs in a directory
    python scripts/analyze_results.py /tmp/evallogs/ --all

    # Show only the final report
    python scripts/analyze_results.py /tmp/evallogs/run_id_model_eval.jsonl --summary
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_log_file(path: Path) -> Dict[str, Any]:
    """Parse a JSONL eval log file into structured data.

    The log file format:
    - Line 1: {"spec": {...}} - run specification
    - Lines 2..N-1: event records
    - Line N: {"final_report": {...}} - aggregated metrics

    Args:
        path: Path to the JSONL log file.

    Returns:
        Dict with keys: "spec", "events", "final_report".
    """
    result: Dict[str, Any] = {"spec": None, "events": [], "final_report": None}

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue

            if "spec" in data:
                result["spec"] = data["spec"]
            elif "final_report" in data:
                result["final_report"] = data["final_report"]
            else:
                result["events"].append(data)

    return result


def print_summary(log_data: Dict[str, Any], path: Path) -> None:
    """Print a summary of the eval run.

    Args:
        log_data: Parsed log data from load_log_file().
        path: Path to the log file (for display).
    """
    print(f"\n{'=' * 60}")
    print(f"Eval Run Summary: {path.name}")
    print(f"{'=' * 60}")

    # Run spec
    spec = log_data.get("spec")
    if spec:
        print(f"\n  Run ID:          {spec.get('run_id', 'N/A')}")
        print(f"  Eval:            {spec.get('eval_name', 'N/A')}")
        print(f"  Completion Fn:   {spec.get('completion_fns', 'N/A')}")
        print(f"  Created At:      {spec.get('created_at', 'N/A')}")
        print(f"  Created By:      {spec.get('created_by', 'N/A')}")

    # Event counts
    events = log_data.get("events", [])
    event_types: Dict[str, int] = {}
    for event in events:
        etype = event.get("type", "unknown")
        event_types[etype] = event_types.get(etype, 0) + 1

    print(f"\n  Total Events:    {len(events)}")
    for etype, count in sorted(event_types.items()):
        print(f"    {etype}: {count}")

    # Final report
    report = log_data.get("final_report")
    if report:
        print(f"\n  Final Report:")
        for key, value in report.items():
            if key == "run_id":
                continue
            if isinstance(value, float):
                print(f"    {key}: {value:.4f}")
            else:
                print(f"    {key}: {value}")
    else:
        print("\n  No final report found.")

    print()


def print_sample_details(log_data: Dict[str, Any]) -> None:
    """Print per-sample match results.

    Args:
        log_data: Parsed log data from load_log_file().
    """
    events = log_data.get("events", [])
    match_events = [e for e in events if e.get("type") == "match"]

    if not match_events:
        print("  No match events found.")
        return

    print(f"\n{'─' * 60}")
    print("Per-Sample Results")
    print(f"{'─' * 60}\n")

    correct_count = 0
    for i, event in enumerate(match_events):
        data = event.get("data", {})
        correct = data.get("correct", False)
        expected = data.get("expected", "N/A")
        picked = data.get("picked", "N/A")

        status = "PASS" if correct else "FAIL"
        if correct:
            correct_count += 1

        # Truncate long strings
        picked_str = str(picked)[:50]
        expected_str = str(expected)[:50]

        print(f"  [{status}] Sample {i + 1}: expected={expected_str}, got={picked_str}")

    total = len(match_events)
    print(f"\n  Accuracy: {correct_count}/{total} ({correct_count / total * 100:.1f}%)")


def analyze_directory(directory: Path) -> None:
    """Analyze all JSONL log files in a directory.

    Args:
        directory: Path to the directory containing log files.
    """
    log_files = sorted(directory.glob("*.jsonl"))
    if not log_files:
        print(f"No JSONL files found in {directory}")
        return

    print(f"Found {len(log_files)} log file(s) in {directory}\n")

    for log_file in log_files:
        log_data = load_log_file(log_file)
        print_summary(log_data, log_file)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "path",
        help="Path to a JSONL log file or directory of log files",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show per-sample details",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Analyze all log files in a directory",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Show only the final report",
    )
    args = parser.parse_args()

    path = Path(args.path)

    if path.is_dir() or args.all:
        analyze_directory(path if path.is_dir() else path.parent)
        return

    if not path.exists():
        logger.error("File not found: %s", path)
        sys.exit(1)

    log_data = load_log_file(path)
    print_summary(log_data, path)

    if args.verbose and not args.summary:
        print_sample_details(log_data)


if __name__ == "__main__":
    main()
