"""
Match eval - the simplest built-in evaluation type.

Checks whether the model's completion exactly matches the expected answer.
This is the eval used by "test-match" and many basic evaluation tasks.

In the OpenAI Evals codebase:
    evals/elsuite/basic/match.py - Match class (L9-65)

Example:
    # Dataset format (JSONL):
    {"input": [{"role": "user", "content": "What is 2+2?"}], "ideal": "4"}

    # The eval sends the input to the model and checks if the
    # completion matches "4" (exact string match).
"""

import logging
from typing import Any, Dict, List, Optional

import random

from src.evaluation.eval_base import Eval

logger = logging.getLogger(__name__)


class Match(Eval):
    """Exact match evaluation.

    For each sample, sends the input prompt to the completion function
    and checks whether the model's output exactly matches the expected
    answer (the "ideal" field). Records match/mismatch events and
    computes overall accuracy.

    In the source: evals/elsuite/basic/match.py:L9-65

    Args:
        completion_fns: List of completion functions to evaluate.
        samples_jsonl: Path to the JSONL dataset.
        max_tokens: Maximum tokens for the completion.
        num_few_shot: Number of few-shot examples to prepend.
        few_shot_jsonl: Path to few-shot examples JSONL.
    """

    def __init__(
        self,
        completion_fns: List[Any],
        samples_jsonl: str,
        max_tokens: int = 500,
        num_few_shot: int = 0,
        few_shot_jsonl: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            completion_fns=completion_fns,
            samples_jsonl=samples_jsonl,
            **kwargs,
        )
        self.max_tokens = max_tokens
        self.num_few_shot = num_few_shot
        self.few_shot_jsonl = few_shot_jsonl

    def eval_sample(self, sample: dict, rng: random.Random) -> dict:
        """Evaluate a single sample with exact match.

        Args:
            sample: Dict with "input" (prompt) and "ideal" (expected answer).
            rng: Per-sample random number generator.

        Returns:
            Dict with "correct" (bool), "expected", "picked" (model output).
        """
        prompt = sample["input"]
        expected = sample["ideal"]

        # Normalize expected to list
        if isinstance(expected, str):
            expected_list = [expected]
        elif isinstance(expected, list):
            expected_list = expected
        else:
            expected_list = [str(expected)]

        # Get model completion
        result = self.completion_fn(prompt, max_tokens=self.max_tokens)
        sampled = result.get_completions()[0].strip()

        # Check exact match
        correct = sampled in expected_list

        logger.debug(
            "Match: expected=%s, sampled='%s', correct=%s",
            expected_list,
            sampled,
            correct,
        )

        return {
            "correct": correct,
            "expected": expected_list,
            "picked": sampled,
            "prompt": prompt,
        }

    def run(self, recorder: Any) -> Dict[str, float]:
        """Run the match evaluation across all samples.

        Args:
            recorder: RecorderBase instance for event logging.

        Returns:
            Dict with "accuracy" and "total_samples" metrics.
        """
        samples = self.get_samples()
        results = self.eval_all_samples(recorder, samples)

        # Compute metrics
        correct_count = sum(1 for r in results if r and r.get("correct", False))
        total = len(results)
        accuracy = correct_count / total if total > 0 else 0.0

        metrics = {
            "accuracy": accuracy,
            "total_samples": float(total),
            "correct_samples": float(correct_count),
        }

        logger.info("Match eval results: %s", metrics)

        if hasattr(recorder, "record_final_report"):
            recorder.record_final_report(metrics)

        return metrics
