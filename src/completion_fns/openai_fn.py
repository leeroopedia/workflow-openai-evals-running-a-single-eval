"""
OpenAI API completion function implementations.

Provides concrete CompletionFn implementations for OpenAI models,
handling both chat completions (gpt-3.5-turbo, gpt-4, etc.) and
legacy completions APIs.

In the OpenAI Evals codebase:
    evals/completion_fns/openai.py - OpenAICompletionFn (L83-131),
    OpenAIChatCompletionFn (L134-181)

Usage:
    fn = OpenAIChatCompletionFn(model="gpt-3.5-turbo")
    result = fn(prompt=[{"role": "user", "content": "Hello"}])
    print(result.get_completions())  # ["Hi there!"]
"""

import logging
import os
from typing import Any, Dict, List, Optional, Union

import openai

from src.completion_fns.protocol import CompletionResult, OpenAICreateChatPrompt

logger = logging.getLogger(__name__)


class OpenAIChatCompletionResult(CompletionResult):
    """Wraps an OpenAI chat completion API response.

    Extracts the assistant's message content from each choice in
    the API response.
    """

    def __init__(self, response: Any) -> None:
        self.response = response

    def get_completions(self) -> List[str]:
        """Extract message content from all choices.

        Returns:
            List of completion strings, one per choice.
        """
        completions = []
        for choice in self.response.choices:
            content = choice.message.content
            completions.append(content if content is not None else "")
        return completions


class OpenAIChatCompletionFn:
    """Completion function for OpenAI chat models (gpt-3.5-turbo, gpt-4, etc.).

    Sends prompts via the chat completions API and wraps responses in
    OpenAIChatCompletionResult. Handles prompt format conversion from
    plain text to message format when needed.

    In the source: evals/completion_fns/openai.py:L134-181

    Args:
        model: The OpenAI model identifier (e.g. "gpt-3.5-turbo").
        api_base: Optional custom API base URL.
        api_key: Optional API key (defaults to OPENAI_API_KEY env var).
        extra_options: Additional parameters passed to the API call.
    """

    def __init__(
        self,
        model: str = "gpt-3.5-turbo",
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        extra_options: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.api_base = api_base
        self.extra_options = extra_options or {}

        client_kwargs: Dict[str, Any] = {}
        if self.api_key:
            client_kwargs["api_key"] = self.api_key
        if self.api_base:
            client_kwargs["base_url"] = self.api_base

        self.client = openai.OpenAI(**client_kwargs)

    def __call__(
        self,
        prompt: Union[str, OpenAICreateChatPrompt],
        **kwargs: Any,
    ) -> OpenAIChatCompletionResult:
        """Send a prompt to the OpenAI chat completions API.

        If the prompt is a plain string, it is converted to a single
        user message. If it is already a list of message dicts, it is
        used directly.

        Args:
            prompt: Text string or list of message dicts.
            **kwargs: Override parameters (max_tokens, temperature, etc.).

        Returns:
            An OpenAIChatCompletionResult wrapping the API response.
        """
        if isinstance(prompt, str):
            messages = [{"role": "user", "content": prompt}]
        else:
            messages = prompt

        params = {
            "model": self.model,
            "messages": messages,
            **self.extra_options,
            **kwargs,
        }

        logger.debug("Chat completion request: model=%s, messages=%d", self.model, len(messages))

        response = self.client.chat.completions.create(**params)

        logger.debug(
            "Chat completion response: choices=%d, usage=%s",
            len(response.choices),
            response.usage,
        )

        return OpenAIChatCompletionResult(response)
