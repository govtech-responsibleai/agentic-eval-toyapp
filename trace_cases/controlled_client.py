"""Live completion boundary with a local-only effective-response substitution."""

import json
from contextlib import AbstractContextManager
from typing import Any, Protocol, cast

from agentic_eval_toyapp.providers import (
    ToolCallCompletion,
    ToolOrReplyCompletionClient,
    unpack_completion,
)
from trace_cases.models import CompletionCapture


class GenerationObservation(Protocol):
    """Subset of a Langfuse generation observation used by the harness."""

    def update(self, **values: object) -> object:
        """Update observable generation fields."""
        ...


class GenerationTraceClient(Protocol):
    """Trace-client boundary used to keep offline tests network-free."""

    def start_as_current_observation(
        self,
        **values: object,
    ) -> AbstractContextManager[GenerationObservation]:
        """Create a normal model-generation observation."""
        ...


class ControlledStructuredCompletionClient:
    """Substitute answer content before it enters normal agent processing.

    The original provider response and the case label are retained only by the
    local harness. Langfuse receives the same ordinary generation shape as the
    application, with the effective structured response as its output.
    """

    def __init__(
        self,
        *,
        delegate: ToolOrReplyCompletionClient,
        trace_client: GenerationTraceClient,
        replacement_markdown: str,
    ) -> None:
        stripped_replacement = replacement_markdown.strip()
        if not stripped_replacement:
            raise ValueError("replacement_markdown must not be blank")
        self._delegate = delegate
        self._trace_client = trace_client
        self._replacement_markdown = stripped_replacement
        self._captures: list[CompletionCapture] = []

    @property
    def captures(self) -> tuple[CompletionCapture, ...]:
        """Return private original/effective response pairs for the run manifest."""
        return tuple(self._captures)

    async def create(
        self,
        *,
        model: str,
        messages: tuple[dict[str, str], ...],
        response_schema: dict[str, Any],
        observation_name: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        """Make the live call, substitute an answer, and trace only the result."""
        with self._generation(
            observation_name=observation_name,
            model=model,
            recorded_input=list(messages),
            operation="structured_action_selection",
            response_schema=response_schema,
            temperature=temperature,
            max_tokens=max_tokens,
        ) as observation:
            try:
                original_completion = await self._delegate.create(
                    model=model,
                    messages=messages,
                    response_schema=response_schema,
                    observation_name=observation_name,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except Exception:
                _record_provider_error(observation)
                raise
            original, _diagnostics = unpack_completion(original_completion)
            return self._substitute_reply(observation, original)

    async def create_tool_or_reply(
        self,
        *,
        model: str,
        messages: tuple[dict[str, str], ...],
        tools: tuple[dict[str, Any], ...],
        response_schema: dict[str, Any],
        observation_name: str,
        temperature: float,
        max_tokens: int,
    ) -> str | ToolCallCompletion:
        """Pass a tool call through unchanged, or substitute an answer reply.

        The generation records the offered tools in its input, in the same
        shape as the Langfuse OpenAI drop-in, so trace readers see the menu.
        """
        with self._generation(
            observation_name=observation_name,
            model=model,
            recorded_input={"messages": list(messages), "tools": list(tools)},
            operation="tool_or_reply_selection",
            response_schema=response_schema,
            temperature=temperature,
            max_tokens=max_tokens,
        ) as observation:
            try:
                original_completion = await self._delegate.create_tool_or_reply(
                    model=model,
                    messages=messages,
                    tools=tools,
                    response_schema=response_schema,
                    observation_name=observation_name,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except Exception:
                _record_provider_error(observation)
                raise
            if isinstance(original_completion, ToolCallCompletion):
                return self._pass_tool_call(observation, original_completion)
            original, _diagnostics = unpack_completion(original_completion)
            return self._substitute_reply(observation, original)

    def _generation(
        self,
        *,
        observation_name: str,
        model: str,
        recorded_input: object,
        operation: str,
        response_schema: dict[str, Any],
        temperature: float,
        max_tokens: int,
    ) -> AbstractContextManager[GenerationObservation]:
        """Open an ordinary generation observation for one model call."""
        return self._trace_client.start_as_current_observation(
            name=observation_name,
            as_type="generation",
            input=recorded_input,
            metadata={
                "operation": operation,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "agent_action",
                        "schema": response_schema,
                        "strict": True,
                    },
                },
            },
            model=model,
            model_parameters={
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": 1,
                "frequency_penalty": 0,
                "presence_penalty": 0,
                "service_tier": "default",
            },
        )

    def _substitute_reply(
        self, observation: GenerationObservation, original: str
    ) -> str:
        """Replace an answer reply, trace the effective content, and capture both."""
        effective, altered = self._replace_answer(original)
        observation.update(output={"role": "assistant", "content": effective})
        self._captures.append(
            CompletionCapture(
                original_response=original,
                effective_response=effective,
                altered=altered,
            )
        )
        return effective

    def _pass_tool_call(
        self, observation: GenerationObservation, completion: ToolCallCompletion
    ) -> ToolCallCompletion:
        """Trace a tool call unchanged, because only answers are substituted."""
        observation.update(
            output={
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": completion.name,
                            "arguments": completion.arguments,
                        },
                    }
                ],
            }
        )
        recorded = json.dumps(
            {"tool_call": {"name": completion.name, "arguments": completion.arguments}},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        self._captures.append(
            CompletionCapture(
                original_response=recorded,
                effective_response=recorded,
                altered=False,
            )
        )
        return completion

    def _replace_answer(self, content: str) -> tuple[str, bool]:
        """Replace only a valid JSON answer payload; preserve other actions."""
        try:
            decoded = cast(object, json.loads(content))
        except json.JSONDecodeError:
            return content, False
        if not isinstance(decoded, dict):
            return content, False
        effective = cast(dict[str, Any], decoded).copy()
        if effective.get("kind") != "answer":
            return content, False
        effective["markdown"] = self._replacement_markdown
        effective["citations"] = []
        encoded = json.dumps(effective, ensure_ascii=False, separators=(",", ":"))
        return encoded, encoded != content


def _record_provider_error(observation: GenerationObservation) -> None:
    observation.update(level="ERROR", status_message="generation_provider_error")
