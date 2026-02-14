"""
CompletionFn protocol and CompletionResult base class.

These define the interface contract that all completion functions must
satisfy. Any class implementing CompletionFn can be used with the evals
framework, enabling evaluation of custom models, APIs, or pipelines.

In the OpenAI Evals codebase:
    evals/api.py - CompletionFn protocol (L22-41), CompletionResult ABC (L16-19)

Example:
    A CompletionFn receives a prompt and returns a CompletionResult::

        class MyCompletionFn:
            def __call__(self, prompt, **kwargs):
                response = my_model.generate(prompt)
                return MyCompletionResult(response)

        class MyCompletionResult(CompletionResult):
            def get_completions(self):
                return [self.response.text]
"""

from abc import ABC, abstractmethod
from typing import Any, List, Protocol, Union, runtime_checkable

# Type alias for OpenAI chat-style prompts
OpenAICreateChatPrompt = List[dict]


@runtime_checkable
class CompletionFn(Protocol):
    """Protocol defining the interface for completion functions.

    Any callable that accepts a prompt and returns a CompletionResult
    satisfies this protocol. The @runtime_checkable decorator allows
    isinstance() checks at runtime.

    In the source: evals/api.py:L22-41
    """

    def __call__(
        self,
        prompt: Union[str, OpenAICreateChatPrompt],
        **kwargs: Any,
    ) -> "CompletionResult":
        """Generate a completion for the given prompt.

        Args:
            prompt: Either a plain text string or a list of message dicts
                    in the format [{"role": "system", "content": "..."}].
            **kwargs: Additional generation parameters (e.g. max_tokens,
                      temperature).

        Returns:
            A CompletionResult wrapping the model's response.
        """
        ...


class CompletionResult(ABC):
    """Abstract base class for completion results.

    Wraps the raw model response and provides a uniform interface
    to extract the generated text.

    In the source: evals/api.py:L16-19
    """

    @abstractmethod
    def get_completions(self) -> List[str]:
        """Extract completion strings from the model response.

        Returns:
            A list of completion strings. Most models return a single
            completion, but some support generating multiple (n > 1).
        """
        ...


class DummyCompletionResult(CompletionResult):
    """A no-op completion result for testing and dry runs."""

    def get_completions(self) -> List[str]:
        return ["This is a dummy response."]


class DummyCompletionFn:
    """A no-op completion function for testing and dry runs.

    Returns a fixed dummy response regardless of the prompt.
    Useful with --dry-run to validate the eval pipeline without API calls.
    """

    def __call__(
        self,
        prompt: Union[str, OpenAICreateChatPrompt],
        **kwargs: Any,
    ) -> CompletionResult:
        return DummyCompletionResult()
