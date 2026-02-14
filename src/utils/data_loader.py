"""
Data loading utilities for JSONL, JSON, and CSV files.

The evals framework stores evaluation datasets in JSONL format, where
each line is a JSON object representing one evaluation sample.

In the OpenAI Evals codebase:
    evals/data.py - get_jsonl (L120-133), open_by_file_pattern

Standard JSONL format for eval datasets::

    {"input": [{"role": "user", "content": "What is 2+2?"}], "ideal": "4"}
    {"input": [{"role": "user", "content": "Capital of France?"}], "ideal": "Paris"}
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

logger = logging.getLogger(__name__)


def get_jsonl(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Load samples from a JSONL file or directory of JSONL files.

    If the path is a directory, recursively loads all .jsonl files
    and returns the combined list.

    In the source: evals/data.py:L120-133

    Args:
        path: Path to a .jsonl file or a directory containing .jsonl files.

    Returns:
        List of dicts, one per line in the JSONL file(s).

    Raises:
        FileNotFoundError: If the path does not exist.
    """
    path = Path(path)

    if path.is_dir():
        samples = []
        for jsonl_file in sorted(path.glob("**/*.jsonl")):
            samples.extend(_load_jsonl_file(jsonl_file))
        logger.info("Loaded %d samples from directory %s", len(samples), path)
        return samples

    return _load_jsonl_file(path)


def _load_jsonl_file(path: Path) -> List[Dict[str, Any]]:
    """Load samples from a single JSONL file.

    Args:
        path: Path to the JSONL file.

    Returns:
        List of dicts parsed from each line.
    """
    samples = []
    with open(path, "r") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError as e:
                logger.warning("Skipping invalid JSON at %s:%d: %s", path, line_num, e)
    logger.info("Loaded %d samples from %s", len(samples), path)
    return samples


def iter_jsonl(path: Union[str, Path]) -> Iterator[Dict[str, Any]]:
    """Stream samples from a JSONL file without loading all into memory.

    Args:
        path: Path to the JSONL file.

    Yields:
        Dicts parsed from each line.
    """
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def get_json(path: Union[str, Path]) -> Any:
    """Load a JSON file.

    Args:
        path: Path to the JSON file.

    Returns:
        Parsed JSON content.
    """
    with open(path, "r") as f:
        return json.load(f)


def write_jsonl(path: Union[str, Path], data: List[Dict[str, Any]]) -> None:
    """Write a list of dicts to a JSONL file.

    Args:
        path: Output file path.
        data: List of dicts to serialize.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    logger.info("Wrote %d records to %s", len(data), path)
