"""
Eval base class and parallel sample execution infrastructure.

The Eval class defines the contract for all evaluation tasks. Subclasses
implement eval_sample() for per-sample logic and run() for orchestration.
The base class provides eval_all_samples() which handles parallel execution,
sample shuffling, and recorder integration.

In the OpenAI Evals codebase:
    evals/eval.py - Eval class (L46-166), eval_all_samples (L112-147)

Example:
    class MyEval(Eval):
        def eval_sample(self, sample, rng):
            prompt = sample["input"]
            result = self.completion_fn(prompt)
            expected = sample["ideal"]
            # Record match and return

        def run(self, recorder):
            samples = self.get_samples()
            self.eval_all_samples(recorder, samples)
            return {"accuracy": get_accuracy(recorder.get_events("match"))}
"""

import hashlib
import logging
import os
import random
from abc import ABC, abstractmethod
from multiprocessing.pool import ThreadPool
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tqdm import tqdm

logger = logging.getLogger(__name__)

# Fixed seed for sample shuffling to ensure reproducibility
SHUFFLE_SEED = 123


class Eval(ABC):
    """Abstract base class for all evaluations.

    Each eval subclass defines how individual samples are evaluated
    (eval_sample) and how the overall run is orchestrated (run).
    The base class provides common infrastructure:

    - Sample loading from JSONL files
    - Parallel execution with configurable thread count
    - Deterministic shuffling and sample limiting
    - Recorder context management per sample

    In the source: evals/eval.py:L46-166

    Args:
        completion_fns: List of completion functions to evaluate.
        seed: Random seed for per-sample RNG (default: 20220722).
        name: Eval name in the format "<base_eval>.<split>".
        registry: Optional Registry instance for resolving paths.
        samples_jsonl: Path to the JSONL dataset file.
        max_samples: Maximum number of samples to evaluate (None = all).
    """

    def __init__(
        self,
        completion_fns: List[Any],
        seed: int = 20220722,
        name: str = "no_name_eval.default",
        registry: Optional[Any] = None,
        samples_jsonl: Optional[str] = None,
        max_samples: Optional[int] = None,
    ) -> None:
        self.completion_fns = completion_fns
        self.completion_fn = completion_fns[0] if completion_fns else None
        self.seed = seed
        self.name = name
        self.registry = registry
        self.samples_jsonl = samples_jsonl
        self.max_samples = max_samples

    @abstractmethod
    def eval_sample(self, sample: Any, rng: random.Random) -> None:
        """Evaluate a single sample.

        Subclasses must implement this method to define the evaluation
        logic for one data point. Typically this involves:
        1. Extracting the prompt from the sample
        2. Calling self.completion_fn(prompt) to get the model's output
        3. Comparing the output to the expected answer
        4. Recording the result via the recorder

        Args:
            sample: A dict loaded from the JSONL dataset.
            rng: A deterministic random number generator seeded per sample.
        """
        raise NotImplementedError

    @abstractmethod
    def run(self, recorder: Any) -> Dict[str, float]:
        """Run the complete evaluation.

        Subclasses implement this to orchestrate the full eval:
        1. Load samples
        2. Call eval_all_samples()
        3. Compute aggregate metrics from recorded events
        4. Return metrics dict

        Args:
            recorder: A RecorderBase instance for logging events.

        Returns:
            A dict of metric names to float values (e.g. {"accuracy": 0.85}).
        """
        raise NotImplementedError

    def get_samples(self) -> List[dict]:
        """Load samples from the configured JSONL file.

        Returns:
            A list of sample dicts loaded from the JSONL dataset.

        Raises:
            ValueError: If samples_jsonl is not configured.
        """
        if not self.samples_jsonl:
            raise ValueError("samples_jsonl not configured for this eval")

        from src.utils.data_loader import get_jsonl
        return get_jsonl(self.samples_jsonl)

    def eval_all_samples(
        self,
        recorder: Any,
        samples: Sequence[Any],
        show_progress: bool = True,
        record_raw_sample: bool = True,
    ) -> List[Any]:
        """Evaluate all samples with parallel execution.

        This is the core execution engine. It:
        1. Shuffles samples deterministically (seed=123)
        2. Limits to max_samples if configured
        3. Dispatches eval_sample() calls in parallel via ThreadPool
        4. Sets up per-sample recorder context with unique sample IDs
        5. Creates a deterministic RNG per sample

        In the source: evals/eval.py:L112-147

        Args:
            recorder: RecorderBase instance for event logging.
            samples: Sequence of sample dicts to evaluate.
            show_progress: Whether to display a tqdm progress bar.
            record_raw_sample: Whether to record the raw sample data.

        Returns:
            List of results from eval_sample(), sorted by original index.
        """
        # Index and shuffle samples
        indexed_samples = list(enumerate(samples))
        rng = random.Random(SHUFFLE_SEED)
        rng.shuffle(indexed_samples)

        # Limit samples
        if self.max_samples is not None:
            indexed_samples = indexed_samples[: self.max_samples]

        # Determine thread count
        num_threads = int(os.environ.get("EVALS_THREADS", "10"))
        sequential = os.environ.get("EVALS_SEQUENTIAL", "0") == "1"

        logger.info(
            "Running %d samples (threads=%d, sequential=%s)",
            len(indexed_samples),
            num_threads,
            sequential,
        )

        # Parse eval name parts
        parts = self.name.split(".")
        base_eval = parts[0] if parts else self.name
        split = parts[1] if len(parts) > 1 else "default"

        def eval_sample_wrapper(args: Tuple[int, Any]) -> Tuple[int, Any]:
            idx, sample = args
            sample_id = f"{base_eval}.{split}.{idx}"

            # Create deterministic RNG for this sample
            seed_str = f"{sample_id}:{self.seed}"
            sample_seed = int(hashlib.md5(seed_str.encode()).hexdigest()[:8], 16)
            sample_rng = random.Random(sample_seed)

            # Record raw sample data
            if record_raw_sample and hasattr(recorder, "record_raw"):
                recorder.record_raw(sample)

            # Evaluate the sample
            result = self.eval_sample(sample, sample_rng)
            return idx, result

        # Execute
        results = []
        if sequential:
            iterator = map(eval_sample_wrapper, indexed_samples)
        else:
            pool = ThreadPool(num_threads)
            iterator = pool.imap_unordered(eval_sample_wrapper, indexed_samples)

        wrapped = tqdm(iterator, total=len(indexed_samples), disable=not show_progress)
        for idx, result in wrapped:
            results.append((idx, result))

        if not sequential:
            pool.close()
            pool.join()

        # Sort by original index
        results.sort(key=lambda x: x[0])
        return [r for _, r in results]
