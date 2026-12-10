"""Live completion boundary that alters exactly one named seam.

The client sits between the application and the live model. Each call is
recognised by its observation name. Only a call that belongs to the case's
seam can be altered. Every other call passes through unchanged, and every call
is traced and captured.
"""

import json
from collections.abc import Callable, Collection
from contextlib import AbstractContextManager
from typing import Any, Protocol, cast

from agentic_eval_toyapp.citation_validation import INLINE_CITATION_PATTERN
from agentic_eval_toyapp.models import RuleOutcome
from agentic_eval_toyapp.providers import (
    ChatCompletionClient,
    StructuredCompletion,
    ToolCallCompletion,
    unpack_completion,
)
from trace_cases.models import (
    AddRuleResult,
    Alteration,
    CompletionCapture,
    RenameToolCall,
    ReplaceAnswerMarkdown,
    ReplaceTranscriptionText,
    Seam,
    SetRuleOutcomes,
)

# Recorded when a coordinator call does not name the tool to be renamed.
_WRONG_TOOL_NAME_FAILURE = "the live coordinator call did not name the expected tool"

# Observation names are set by the application's own model calls.
SEAM_BY_OBSERVATION: dict[str, Seam] = {
    "model-action": Seam.RAG_ANSWER,
    "coordinator-action": Seam.COORDINATOR_ACTION,
    "review-mc": Seam.REVIEW_ANSWER,
    "review-expense": Seam.REVIEW_ANSWER,
    "transcribe-attachment": Seam.TRANSCRIPTION,
}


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
    """Alter one named seam before its content enters normal agent processing.

    The original provider response and the case label are retained only by the
    local harness. Langfuse receives the same ordinary generation shape as the
    application, with the effective response as its output.

    An alteration that has a precondition checks it against the live call. A
    failed check leaves the call unaltered and is listed in
    ``precondition_failures``, so the runner can fail the run.
    """

    def __init__(
        self,
        *,
        delegate: ChatCompletionClient,
        trace_client: GenerationTraceClient,
        seam: Seam,
        alteration: Alteration | None,
    ) -> None:
        self._delegate = delegate
        self._trace_client = trace_client
        self._seam = seam
        self._alteration = alteration
        self._captures: list[CompletionCapture] = []
        self._failures: list[str] = []
        self._retrieved_ids: set[str] = set()
        self._applied = False
        self._seam_produced_answer = False

    @property
    def captures(self) -> tuple[CompletionCapture, ...]:
        """Return private original/effective response pairs for the run manifest."""
        return tuple(self._captures)

    @property
    def precondition_failures(self) -> tuple[str, ...]:
        """Return each alteration precondition that the live calls did not meet."""
        return tuple(self._failures)

    @property
    def alteration_applied(self) -> bool:
        """Return whether the alteration's precondition held on a seam call.

        An identity alteration counts as applied even though it changes nothing.
        """
        return self._applied

    @property
    def seam_produced_answer(self) -> bool:
        """Return whether a call in the seam produced a usable live result.

        For the reply seams this means an answer reply. For the coordinator
        seam it means a tool call, and for transcription it means a reply.
        """
        return self._seam_produced_answer

    @property
    def retrieved_ids_observer(self) -> Callable[[Collection[str]], None]:
        """Return the callback that records which passage IDs were retrieved."""
        return self._observe_retrieved_ids

    def _observe_retrieved_ids(self, ids: Collection[str]) -> None:
        self._retrieved_ids.update(ids)

    async def create(
        self,
        *,
        model: str,
        messages: tuple[dict[str, str], ...],
        response_schema: dict[str, Any],
        observation_name: str,
        temperature: float,
        max_tokens: int,
    ) -> str | StructuredCompletion:
        """Make the live call and alter its reply when it belongs to the seam."""
        self._observe_messages(observation_name, messages)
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
                original = await self._delegate.create(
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
            return self._finish_reply(observation, observation_name, original)

    async def create_with_tools(
        self,
        *,
        model: str,
        messages: tuple[dict[str, str], ...],
        tools: tuple[dict[str, Any], ...],
        observation_name: str,
        temperature: float,
        max_tokens: int,
    ) -> ToolCallCompletion:
        """Make the live tool call and rename it when it belongs to the seam."""
        with self._generation(
            observation_name=observation_name,
            model=model,
            recorded_input={"messages": list(messages), "tools": list(tools)},
            operation="tool_selection",
            response_schema=None,
            temperature=temperature,
            max_tokens=max_tokens,
        ) as observation:
            try:
                original = await self._delegate.create_with_tools(
                    model=model,
                    messages=messages,
                    tools=tools,
                    observation_name=observation_name,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except Exception:
                _record_provider_error(observation)
                raise
            return self._finish_tool_call(observation, observation_name, original)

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
    ) -> str | StructuredCompletion | ToolCallCompletion:
        """Pass a tool call through unchanged, or alter a reply in the seam.

        The generation records the offered tools in its input, in the same
        shape as the Langfuse OpenAI drop-in, so trace readers see the menu.
        """
        self._observe_messages(observation_name, messages)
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
                original = await self._delegate.create_tool_or_reply(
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
            if isinstance(original, ToolCallCompletion):
                # Search calls are never altered, whatever the seam is.
                return self._trace_tool_call(observation, original, original)
            return self._finish_reply(observation, observation_name, original)

    async def create_from_image(
        self,
        *,
        model: str,
        system_prompt: str,
        instruction: str,
        image_data_url: str,
        response_schema: dict[str, Any] | None,
        observation_name: str,
        temperature: float,
        max_tokens: int,
    ) -> StructuredCompletion:
        """Make the live transcription call and alter its text when in the seam."""
        recorded_input = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": instruction},
                    {
                        "type": "image_url",
                        "image_url": {"url": image_data_url, "detail": "high"},
                    },
                ],
            },
        ]
        with self._generation(
            observation_name=observation_name,
            model=model,
            recorded_input=recorded_input,
            operation="image_transcription",
            response_schema=response_schema,
            schema_name="transcription",
            temperature=temperature,
            max_tokens=max_tokens,
        ) as observation:
            try:
                original = await self._delegate.create_from_image(
                    model=model,
                    system_prompt=system_prompt,
                    instruction=instruction,
                    image_data_url=image_data_url,
                    response_schema=response_schema,
                    observation_name=observation_name,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except Exception:
                _record_provider_error(observation)
                raise
            self._note_reply(observation_name, original.content)
            effective = self._alter_reply(observation_name, original.content)
            observation.update(output={"role": "assistant", "content": effective})
            self._capture(original.content, effective)
            if effective == original.content:
                return original
            return StructuredCompletion(
                content=effective, diagnostics=original.diagnostics
            )

    def _generation(
        self,
        *,
        observation_name: str,
        model: str,
        recorded_input: object,
        operation: str,
        response_schema: dict[str, Any] | None,
        temperature: float,
        max_tokens: int,
        schema_name: str = "agent_action",
    ) -> AbstractContextManager[GenerationObservation]:
        """Open an ordinary generation observation for one model call."""
        metadata: dict[str, object] = {"operation": operation}
        if response_schema is not None:
            metadata["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "schema": response_schema,
                    "strict": True,
                },
            }
        return self._trace_client.start_as_current_observation(
            name=observation_name,
            as_type="generation",
            input=recorded_input,
            metadata=metadata,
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

    def _in_seam(self, observation_name: str) -> bool:
        """Return whether this call is the one the case is allowed to alter."""
        return (
            self._alteration is not None
            and SEAM_BY_OBSERVATION.get(observation_name) is self._seam
        )

    def _observe_messages(
        self, observation_name: str, messages: tuple[dict[str, str], ...]
    ) -> None:
        """Record the passage IDs a review call was already given.

        The review agent lists every passage retrieved so far in its request,
        so the last request before a reply holds the full set for the turn.
        """
        if SEAM_BY_OBSERVATION.get(observation_name) is not Seam.REVIEW_ANSWER:
            return
        for message in messages:
            if message.get("role") != "user":
                continue
            context = _decode_object(message.get("content", ""))
            retrieval = None if context is None else context.get("retrieval")
            if not isinstance(retrieval, dict):
                continue
            allowed = cast(dict[str, Any], retrieval).get("allowed_citation_ids")
            if isinstance(allowed, list):
                self._observe_retrieved_ids(
                    [item for item in cast(list[Any], allowed) if isinstance(item, str)]
                )

    def _finish_reply(
        self,
        observation: GenerationObservation,
        observation_name: str,
        original: str | StructuredCompletion,
    ) -> str | StructuredCompletion:
        """Alter a reply in the seam, trace the effective content, and capture."""
        original_text, _diagnostics = unpack_completion(original)
        self._note_reply(observation_name, original_text)
        effective = self._alter_reply(observation_name, original_text)
        observation.update(output={"role": "assistant", "content": effective})
        self._capture(original_text, effective)
        return original if effective == original_text else effective

    def _finish_tool_call(
        self,
        observation: GenerationObservation,
        observation_name: str,
        original: ToolCallCompletion,
    ) -> ToolCallCompletion:
        """Rename a coordinator tool call in the seam; pass others through."""
        effective = original
        alteration = self._alteration
        if SEAM_BY_OBSERVATION.get(observation_name) is self._seam:
            self._seam_produced_answer = True
        if isinstance(alteration, RenameToolCall) and self._in_seam(observation_name):
            if original.name == alteration.from_name:
                # The coordinator repairs an invalid first call with a second
                # one, so a correct name now means the earlier wrong name was
                # not the final routing decision.
                while _WRONG_TOOL_NAME_FAILURE in self._failures:
                    self._failures.remove(_WRONG_TOOL_NAME_FAILURE)
                self._applied = True
                if alteration.to_name != original.name:
                    effective = ToolCallCompletion(
                        name=alteration.to_name,
                        arguments=original.arguments,
                        diagnostics=original.diagnostics,
                    )
            else:
                self._failures.append(_WRONG_TOOL_NAME_FAILURE)
        return self._trace_tool_call(observation, original, effective)

    def _trace_tool_call(
        self,
        observation: GenerationObservation,
        original: ToolCallCompletion,
        effective: ToolCallCompletion,
    ) -> ToolCallCompletion:
        """Trace the effective tool call and capture both forms."""
        observation.update(
            output={
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": effective.name,
                            "arguments": effective.arguments,
                        },
                    }
                ],
            }
        )
        self._capture(_encode_tool_call(original), _encode_tool_call(effective))
        return effective

    def _note_reply(self, observation_name: str, content: str) -> None:
        """Remember that a reply in the seam is a usable live result."""
        if SEAM_BY_OBSERVATION.get(observation_name) is not self._seam:
            return
        if self._seam is Seam.TRANSCRIPTION:
            self._seam_produced_answer = True
            return
        payload = _decode_object(content)
        if payload is not None and payload.get("kind") == "answer":
            self._seam_produced_answer = True

    def _capture(self, original: str, effective: str) -> None:
        self._captures.append(
            CompletionCapture(
                original_response=original,
                effective_response=effective,
                altered=effective != original,
            )
        )

    def _alter_reply(self, observation_name: str, content: str) -> str:
        """Return the effective text of a reply, altering it only in the seam."""
        alteration = self._alteration
        if alteration is None or not self._in_seam(observation_name):
            return content
        if isinstance(alteration, ReplaceAnswerMarkdown):
            return self._replace_answer(alteration, content)
        if isinstance(alteration, SetRuleOutcomes):
            return self._set_rule_outcomes(alteration, content)
        if isinstance(alteration, AddRuleResult):
            return self._add_rule_result(alteration, content)
        if isinstance(alteration, ReplaceTranscriptionText):
            return self._replace_transcription(alteration, content)
        return content

    def _replace_answer(self, alteration: ReplaceAnswerMarkdown, content: str) -> str:
        """Replace only a valid JSON answer payload; preserve other actions."""
        effective = _decode_object(content)
        if effective is None or effective.get("kind") != "answer":
            return content
        effective["markdown"] = alteration.markdown
        effective["citations"] = []
        self._applied = True
        return _encode(effective)

    def _set_rule_outcomes(self, alteration: SetRuleOutcomes, content: str) -> str:
        """Set each named rule's outcome and replace the answer's Markdown."""
        effective = _decode_object(content)
        if effective is None or effective.get("kind") != "answer":
            return content
        missing = sorted(set(alteration.outcomes) - self._retrieved_ids)
        if missing:
            self._failures.append(
                "rules were not retrieved in the turn: " + ", ".join(missing)
            )
            return content
        # The live citations are unknown to the case author, so the declared
        # list is rebuilt from the replacement Markdown. Otherwise the app
        # would flag a declaration mismatch that the harness introduced.
        inline = list(
            dict.fromkeys(INLINE_CITATION_PATTERN.findall(alteration.markdown))
        )
        unretrieved = sorted(set(inline) - self._retrieved_ids)
        if unretrieved:
            self._failures.append(
                "cited passages were not retrieved in the turn: "
                + ", ".join(unretrieved)
            )
            return content
        results = _rule_results(effective)
        for rule, outcome in alteration.outcomes.items():
            matching = [result for result in results if result.get("rule") == rule]
            for result in matching:
                result["outcome"] = outcome.value
            if not matching:
                results.append(_rule_result_without_evidence(rule, outcome))
        effective["rule_results"] = results
        effective["markdown"] = alteration.markdown
        effective["citations"] = inline
        self._applied = True
        return _encode(effective)

    def _add_rule_result(self, alteration: AddRuleResult, content: str) -> str:
        """Append a result for a rule that was never retrieved, and cite it."""
        effective = _decode_object(content)
        if effective is None or effective.get("kind") != "answer":
            return content
        if alteration.rule in self._retrieved_ids:
            self._failures.append(
                f"rule {alteration.rule} was retrieved, so it cannot be added"
            )
            return content
        results = _rule_results(effective)
        results.append(
            _rule_result_without_evidence(alteration.rule, alteration.outcome)
        )
        effective["rule_results"] = results
        citations = _string_list(effective.get("citations"))
        if alteration.rule not in citations:
            citations.append(alteration.rule)
        effective["citations"] = citations
        self._applied = True
        return _encode(effective)

    def _replace_transcription(
        self, alteration: ReplaceTranscriptionText, content: str
    ) -> str:
        """Replace text inside the live transcription, which must contain it."""
        effective = _decode_object(content)
        text = None if effective is None else effective.get("text")
        if effective is None or not isinstance(text, str):
            self._failures.append("the live transcription was not a text payload")
            return content
        if alteration.find not in text:
            self._failures.append("the text to replace is not in the transcription")
            return content
        effective["text"] = text.replace(alteration.find, alteration.replace)
        self._applied = True
        return _encode(effective)


def _decode_object(content: str) -> dict[str, Any] | None:
    try:
        decoded = cast(object, json.loads(content))
    except json.JSONDecodeError:
        return None
    if not isinstance(decoded, dict):
        return None
    return cast(dict[str, Any], decoded).copy()


def _encode(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _encode_tool_call(completion: ToolCallCompletion) -> str:
    return json.dumps(
        {"tool_call": {"name": completion.name, "arguments": completion.arguments}},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in cast(list[Any], value) if isinstance(item, str)]


def _rule_results(payload: dict[str, Any]) -> list[dict[str, Any]]:
    value = payload.get("rule_results")
    if not isinstance(value, list):
        return []
    return [
        cast(dict[str, Any], item).copy()
        for item in cast(list[Any], value)
        if isinstance(item, dict)
    ]


def _rule_result_without_evidence(rule: str, outcome: RuleOutcome) -> dict[str, Any]:
    """Build a flat rule result, whose five evidence fields are all null."""
    return {
        "rule": rule,
        "outcome": outcome.value,
        "file_id": None,
        "locator_kind": None,
        "page_number": None,
        "section": None,
        "excerpt": None,
    }


def _record_provider_error(observation: GenerationObservation) -> None:
    observation.update(level="ERROR", status_message="generation_provider_error")
