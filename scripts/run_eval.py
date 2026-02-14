#!/usr/bin/env python3
"""
Run a single evaluation using the OpenAI Evals framework.

This script demonstrates the complete workflow for executing a single model
evaluation: setting up the environment, resolving the completion function
and eval spec, running the evaluation, and reporting results.

It mirrors the behavior of the `oaieval` CLI from the OpenAI Evals package
(evals/cli/oaieval.py) while providing a clear, documented walkthrough
of each step.

Usage:
    # Basic usage with defaults from config
    python scripts/run_eval.py gpt-3.5-turbo test-match

    # With sample limit for quick testing
    python scripts/run_eval.py gpt-4 test-match --max_samples 10

    # With custom config and record path
    python scripts/run_eval.py gpt-4o-mini test-match \\
        --config config/default.yaml \\
        --record_path /tmp/my_eval.jsonl

    # Dry run (no API calls)
    python scripts/run_eval.py dummy test-match --dry_run

    # Using a local dataset
    python scripts/run_eval.py gpt-3.5-turbo local-match \\
        --registry_path examples/registry

    # Show all options
    python scripts/run_eval.py --help
"""

import argparse
import datetime
import getpass
import logging
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.completion_fns.protocol import DummyCompletionFn
from src.recording.recorder import DummyRecorder, LocalRecorder
from src.registry.registry import EvalSpec, Registry, RunSpec, is_chat_model, make_object
from src.utils.config import load_config, merge_config_with_args, parse_extra_params

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def get_parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Mirrors the argument structure of oaieval (evals/cli/oaieval.py).
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Required positional arguments
    parser.add_argument(
        "completion_fn",
        help=(
            "Model name or registered completion function key. "
            'Examples: "gpt-3.5-turbo", "gpt-4", "gpt-4o-mini", "dummy"'
        ),
    )
    parser.add_argument(
        "eval",
        help=(
            "Registered eval name. "
            'Examples: "test-match", "arithmetic.dev.match-v1"'
        ),
    )

    # Optional arguments
    parser.add_argument(
        "--config",
        default=None,
        help="Path to YAML config file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum number of samples to evaluate (default: all)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20220722,
        help="Random seed for reproducibility (default: 20220722)",
    )
    parser.add_argument(
        "--record_path",
        default=None,
        help="Path for the output JSONL log file (default: auto-generated)",
    )
    parser.add_argument(
        "--registry_path",
        default=None,
        help="Additional registry directory to load evals from",
    )
    parser.add_argument(
        "--extra_eval_params",
        default=None,
        help='Comma-separated key=value overrides (e.g. "max_tokens=100,temperature=0.7")',
    )
    parser.add_argument(
        "--completion_args",
        default=None,
        help='Comma-separated key=value args for the completion function',
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Run without making API calls (uses DummyCompletionFn)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )

    return parser


def run(args: argparse.Namespace) -> str:
    """Execute a single eval run.

    This function mirrors oaieval.run() from evals/cli/oaieval.py:L118-239.

    The workflow steps are:
    1. Environment Setup - validate API key and dependencies
    2. Identify Completion Function - resolve model name to CompletionFn
    3. Select the Eval - look up EvalSpec from registry
    4. Execute via CLI - run eval with parallel sample processing
    5. Review Results - print final report and write JSONL log

    Args:
        args: Parsed CLI arguments.

    Returns:
        The run_id string for this evaluation run.
    """
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    # ----------------------------------------------------------------
    # Step 1: Environment Setup
    # ----------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("Step 1: Environment Setup")
    logger.info("=" * 60)

    if not args.dry_run and args.completion_fn != "dummy":
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            logger.error(
                "OPENAI_API_KEY environment variable not set. "
                "Set it with: export OPENAI_API_KEY='your-key-here' "
                "Or use --dry_run for testing without API calls."
            )
            sys.exit(1)
        logger.info("OPENAI_API_KEY is set (length=%d)", len(api_key))
    else:
        logger.info("Dry run mode - no API key required")

    # ----------------------------------------------------------------
    # Step 2: Identify Completion Function
    # ----------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("Step 2: Identify Completion Function")
    logger.info("=" * 60)

    # Set up the registry
    registry = Registry()
    if args.registry_path:
        registry.add_registry_paths([Path(args.registry_path)])
        registry.load_directory(Path(args.registry_path), "evals")
        registry.load_directory(Path(args.registry_path), "completion_fns")

    # Parse completion function arguments
    completion_kwargs = parse_extra_params(args.completion_args)

    # Create the completion function
    if args.dry_run or args.completion_fn == "dummy":
        completion_fn = DummyCompletionFn()
        logger.info("Using DummyCompletionFn (no API calls)")
    else:
        completion_fn = registry.make_completion_fn(
            args.completion_fn, **completion_kwargs
        )
        logger.info(
            "Created completion function: %s (%s)",
            args.completion_fn,
            type(completion_fn).__name__,
        )

    if is_chat_model(args.completion_fn):
        logger.info("Model type: Chat (uses messages format)")
    else:
        logger.info("Model type: Completion or custom")

    # ----------------------------------------------------------------
    # Step 3: Select the Eval
    # ----------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("Step 3: Select the Eval")
    logger.info("=" * 60)

    eval_spec = registry.get_eval(args.eval)

    if eval_spec is None:
        logger.error(
            "Eval '%s' not found in registry. "
            "Available evals: %s. "
            "Use --registry_path to add custom registry directories.",
            args.eval,
            registry.list_evals() or "(none loaded)",
        )
        sys.exit(1)

    logger.info("Eval spec resolved:")
    logger.info("  Name: %s", args.eval)
    logger.info("  Class: %s", eval_spec.cls)
    logger.info("  Args: %s", eval_spec.args)

    # ----------------------------------------------------------------
    # Step 4: Execute the Eval
    # ----------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("Step 4: Execute Evaluation")
    logger.info("=" * 60)

    # Parse eval name parts
    eval_parts = args.eval.split(".")
    base_eval = eval_parts[0]
    split = eval_parts[1] if len(eval_parts) > 1 else "default"

    # Build run configuration
    run_config = {
        "completion_fn": args.completion_fn,
        "eval": args.eval,
        "max_samples": args.max_samples,
        "seed": args.seed,
        "extra_eval_params": parse_extra_params(args.extra_eval_params),
        "completion_args": completion_kwargs,
    }

    # Create RunSpec
    run_spec = RunSpec(
        completion_fns=[args.completion_fn],
        eval_name=args.eval,
        base_eval=base_eval,
        split=split,
        run_config=run_config,
        created_by=getpass.getuser(),
    )

    logger.info("Run ID: %s", run_spec.run_id)

    # Determine record path
    if args.record_path:
        record_path = args.record_path
    else:
        log_dir = "/tmp/evallogs"
        os.makedirs(log_dir, exist_ok=True)
        record_path = os.path.join(
            log_dir,
            f"{run_spec.run_id}_{args.completion_fn}_{args.eval}.jsonl",
        )

    # Create recorder
    if args.dry_run:
        recorder = DummyRecorder(run_spec)
        logger.info("Using DummyRecorder (console output only)")
    else:
        recorder = LocalRecorder(log_path=record_path, run_spec=run_spec)
        logger.info("Recording to: %s", record_path)

    # Instantiate the eval class
    eval_class = registry.get_class(eval_spec)
    eval_args = dict(eval_spec.args) if eval_spec.args else {}

    # Merge extra eval params
    extra_params = parse_extra_params(args.extra_eval_params)
    eval_args.update(extra_params)

    eval_instance = eval_class(
        completion_fns=[completion_fn],
        seed=args.seed,
        name=args.eval,
        registry=registry,
        max_samples=args.max_samples,
        **eval_args,
    )

    logger.info("Eval instance created: %s", type(eval_instance).__name__)
    logger.info(
        "Max samples: %s",
        args.max_samples if args.max_samples else "all",
    )

    # Run the evaluation
    logger.info("Starting evaluation...")
    result = eval_instance.run(recorder)

    # ----------------------------------------------------------------
    # Step 5: Review Results
    # ----------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("Step 5: Review Results")
    logger.info("=" * 60)

    # Add token usage if available
    sampling_events = recorder.get_events("sampling")
    if sampling_events:
        logger.info("Total sampling events: %d", len(sampling_events))

    # Log final report
    logger.info("Final Report:")
    for key, value in result.items():
        if isinstance(value, float):
            logger.info("  %s: %.4f", key, value)
        else:
            logger.info("  %s: %s", key, value)

    if not args.dry_run:
        logger.info("Detailed logs written to: %s", record_path)

    logger.info("Run ID: %s", run_spec.run_id)
    logger.info("Evaluation complete.")

    return run_spec.run_id


def main() -> None:
    """Entry point for the run_eval script."""
    parser = get_parser()
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
