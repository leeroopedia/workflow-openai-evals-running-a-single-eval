"""
Configuration loading utilities.

Loads YAML configuration files and merges them with CLI arguments.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Parsed configuration dict.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path) as f:
        config = yaml.safe_load(f)

    logger.info("Loaded config from %s", config_path)
    return config or {}


def merge_config_with_args(
    config: Dict[str, Any],
    args: Any,
) -> Dict[str, Any]:
    """Merge YAML config with CLI arguments, with CLI taking precedence.

    Args:
        config: Base configuration from YAML file.
        args: Parsed argparse namespace.

    Returns:
        Merged configuration dict.
    """
    merged = dict(config)

    # CLI overrides for completion function
    if hasattr(args, "completion_fn") and args.completion_fn:
        merged.setdefault("completion_fn", {})["name"] = args.completion_fn

    # CLI overrides for eval
    if hasattr(args, "eval") and args.eval:
        merged.setdefault("eval", {})["name"] = args.eval

    # CLI overrides for execution
    if hasattr(args, "max_samples") and args.max_samples is not None:
        merged.setdefault("execution", {})["max_samples"] = args.max_samples
    if hasattr(args, "seed") and args.seed is not None:
        merged.setdefault("execution", {})["seed"] = args.seed
    if hasattr(args, "dry_run") and args.dry_run:
        merged.setdefault("execution", {})["dry_run"] = True

    # CLI overrides for recording
    if hasattr(args, "record_path") and args.record_path:
        merged.setdefault("recording", {})["record_path"] = args.record_path

    return merged


def parse_extra_params(params_str: Optional[str]) -> Dict[str, Any]:
    """Parse a comma-separated key=value string into a dict.

    Used for --extra_eval_params and --completion_args CLI flags.

    Args:
        params_str: String in format "key1=value1,key2=value2".

    Returns:
        Dict of parsed parameters with automatic type conversion.

    Examples:
        >>> parse_extra_params("max_tokens=100,temperature=0.7")
        {"max_tokens": 100, "temperature": 0.7}
    """
    if not params_str:
        return {}

    params = {}
    for pair in params_str.split(","):
        pair = pair.strip()
        if "=" not in pair:
            logger.warning("Skipping malformed parameter: %s", pair)
            continue
        key, value = pair.split("=", 1)
        key = key.strip()
        value = value.strip()

        # Auto-convert types
        if value.lower() in ("true", "false"):
            params[key] = value.lower() == "true"
        else:
            try:
                params[key] = int(value)
            except ValueError:
                try:
                    params[key] = float(value)
                except ValueError:
                    params[key] = value

    return params
