#!/usr/bin/env python3
"""
List available evals and completion functions from the registry.

Scans registry directories for YAML configurations and displays
all available eval names and completion function keys.

Usage:
    # List evals from a custom registry
    python scripts/list_evals.py --registry_path examples/registry

    # List only completion functions
    python scripts/list_evals.py --registry_path examples/registry --type completion_fns

    # Show details for a specific eval
    python scripts/list_evals.py --registry_path examples/registry --eval test-match
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.registry.registry import Registry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--registry_path",
        required=True,
        help="Path to registry directory containing evals/ and completion_fns/ subdirs",
    )
    parser.add_argument(
        "--type",
        choices=["evals", "completion_fns", "all"],
        default="all",
        help="What to list (default: all)",
    )
    parser.add_argument(
        "--eval",
        default=None,
        help="Show details for a specific eval",
    )
    args = parser.parse_args()

    registry = Registry()
    registry_path = Path(args.registry_path)

    if args.type in ("evals", "all"):
        registry.load_directory(registry_path, "evals")
    if args.type in ("completion_fns", "all"):
        registry.load_directory(registry_path, "completion_fns")

    if args.eval:
        spec = registry.get_eval(args.eval)
        if spec:
            print(f"\nEval: {args.eval}")
            print(f"  Class: {spec.cls}")
            print(f"  Args:  {spec.args}")
            print(f"  Key:   {spec.key}")
        else:
            print(f"Eval '{args.eval}' not found in registry.")
        return

    if args.type in ("evals", "all"):
        evals = registry.list_evals()
        print(f"\nAvailable Evals ({len(evals)}):")
        for name in evals:
            print(f"  - {name}")

    if args.type in ("completion_fns", "all"):
        fns = registry.list_completion_fns()
        print(f"\nAvailable Completion Functions ({len(fns)}):")
        for name in fns:
            print(f"  - {name}")

    if not registry.list_evals() and not registry.list_completion_fns():
        print("No entries found. Check your --registry_path.")


if __name__ == "__main__":
    main()
