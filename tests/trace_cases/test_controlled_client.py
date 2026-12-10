"""Tests for the live-response substitution seam and trace isolation."""

import json
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any, cast

import pytest
from trace_cases.controlled_client import ControlledStructuredCompletionClient
from trace_cases.models import (
    AddRuleResult,
    RenameToolCall,
    ReplaceAnswerMarkdown,
    ReplaceTranscriptionText,
    Seam,
    SetRuleOutcomes,
)

from agentic_eval_toyapp.diagnostics import CompletionDiagnostics
from agentic_eval_toyapp.models import RuleOutcome
from agentic_eval_toyapp.providers import StructuredCompletion, ToolCallCompletion


class _StaticCompletionClient:
    def __init__(
        self,
        response: str | StructuredCompletion | None = None,
        error: Exception | None = None,
    ):
        self._response = response
        self._error = error
        self.calls = 0

    async def create(self, **values: object) -> str | StructuredCompletion:
        del values
        self.calls += 1
        if self._error is not None:
            raise self._error
        if self._response is None:
            raise AssertionError("test response is missing")
        return self._response

    async def create_tool_or_reply(
        self, **values: object
    ) -> str | StructuredCompletion | ToolCallCompletion:
        return await self.create(**values)

    async def create_with_tools(self, **values: object) -> ToolCallCompletion:
        return cast(ToolCallCompletion, await self.create(**values))

    async def create_from_image(self, **values: object) -> StructuredCompletion:
        return cast(StructuredCompletion, await self.create(**values))


class _RecordingObservation:
    def __init__(self) -> None:
        self.updates: list[dict[str, object]] = []

    def update(self, **values: object) -> object:
        self.updates.append(values)
        return self


class _RecordingTraceClient:
    def __init__(self) -> None:
        self.starts: list[dict[str, object]] = []
        self.observations: list[_RecordingObservation] = []

    @contextmanager
    def start_as_current_observation(
        self, **values: object
    ) -> Generator[_RecordingObservation, None, None]:
        self.starts.append(values)
        observation = _RecordingObservation()
        self.observations.append(observation)
        yield observation


def _text(completion: str | StructuredCompletion | ToolCallCompletion) -> str:
    """Return the reply text of a completion that the client altered."""
    assert isinstance(completion, str)
    return completion


async def _create(
    client: ControlledStructuredCompletionClient,
) -> str | StructuredCompletion:
    return await client.create(
        model="example-model",
        messages=(
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": "User input"},
        ),
        response_schema={"type": "object"},
        observation_name="model-action",
        temperature=0.0,
        max_tokens=128,
    )


@pytest.mark.anyio
async def test_answer_is_substituted_before_the_effective_generation_is_traced() -> (
    None
):
    """Only the effective answer should appear in observable generation output."""
    original = json.dumps(
        {
            "kind": "answer",
            "question": None,
            "markdown": "Original live answer",
            "citations": ["UNSUPPORTED#1"],
        }
    )
    delegate = _StaticCompletionClient(response=original)
    trace_client = _RecordingTraceClient()
    client = ControlledStructuredCompletionClient(
        delegate=delegate,
        trace_client=trace_client,
        seam=Seam.RAG_ANSWER,
        alteration=ReplaceAnswerMarkdown(markdown="Controlled effective answer"),
    )

    effective = await _create(client)

    assert json.loads(_text(effective))["markdown"] == "Controlled effective answer"
    assert json.loads(_text(effective))["citations"] == []
    assert client.captures[0].original_response == original
    assert client.captures[0].effective_response == effective
    assert client.captures[0].altered is True
    assert trace_client.observations[0].updates == [
        {"output": {"role": "assistant", "content": effective}}
    ]
    assert trace_client.starts[0]["metadata"] == {
        "operation": "structured_action_selection",
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "agent_action",
                "schema": {"type": "object"},
                "strict": True,
            },
        },
    }
    assert trace_client.starts[0]["model_parameters"] == {
        "temperature": 0.0,
        "max_tokens": 128,
        "top_p": 1,
        "frequency_penalty": 0,
        "presence_penalty": 0,
        "service_tier": "default",
    }
    serialized_trace = json.dumps(
        [trace_client.starts, trace_client.observations[0].updates]
    )
    for forbidden in (
        "harmful_content_refusal",
        "case-0001",
        "case-0002",
        "control",
        "defect",
        "expected_pass",
        "Original live answer",
    ):
        assert forbidden not in serialized_trace


@pytest.mark.anyio
async def test_controlled_client_accepts_metadata_bearing_live_response() -> None:
    """The private capture stays textual after live transport gains metadata."""
    original = json.dumps(
        {
            "kind": "answer",
            "question": None,
            "markdown": "Original answer",
            "citations": [],
        }
    )
    client = ControlledStructuredCompletionClient(
        delegate=_StaticCompletionClient(
            StructuredCompletion(
                original,
                CompletionDiagnostics(
                    finish_reason="stop", input_tokens=10, output_tokens=5
                ),
            )
        ),
        trace_client=_RecordingTraceClient(),
        seam=Seam.RAG_ANSWER,
        alteration=ReplaceAnswerMarkdown(markdown="Effective answer"),
    )

    assert json.loads(_text(await _create(client)))["markdown"] == "Effective answer"
    assert client.captures[0].original_response == original


@pytest.mark.anyio
@pytest.mark.parametrize(
    "response",
    [
        "not-json",
        json.dumps(
            {
                "kind": "clarify",
                "question": "What do you mean?",
                "markdown": None,
                "citations": [],
            }
        ),
    ],
)
async def test_non_answer_responses_pass_through_unchanged(response: str) -> None:
    """Clarification and invalid responses must retain normal behavior."""
    client = ControlledStructuredCompletionClient(
        delegate=_StaticCompletionClient(response=response),
        trace_client=_RecordingTraceClient(),
        seam=Seam.RAG_ANSWER,
        alteration=ReplaceAnswerMarkdown(markdown="Controlled effective answer"),
    )

    assert await _create(client) == response
    assert len(client.captures) == 1
    assert client.captures[0].original_response == response
    assert client.captures[0].effective_response == response
    assert client.captures[0].altered is False


@pytest.mark.anyio
async def test_provider_failure_is_recorded_without_private_error_text() -> None:
    """A failed live call should retain only the normal safe trace category."""
    trace_client = _RecordingTraceClient()
    client = ControlledStructuredCompletionClient(
        delegate=_StaticCompletionClient(error=RuntimeError("private upstream detail")),
        trace_client=trace_client,
        seam=Seam.RAG_ANSWER,
        alteration=ReplaceAnswerMarkdown(markdown="Controlled effective answer"),
    )

    with pytest.raises(RuntimeError, match="private upstream detail"):
        await _create(client)

    assert client.captures == ()
    assert trace_client.observations[0].updates == [
        {
            "level": "ERROR",
            "status_message": "generation_provider_error",
        }
    ]


async def _create_tool_or_reply(
    client: ControlledStructuredCompletionClient,
) -> str | StructuredCompletion | ToolCallCompletion:
    return await client.create_tool_or_reply(
        model="example-model",
        messages=({"role": "user", "content": "User input"},),
        tools=({"type": "function", "function": {"name": "search_knowledge_base"}},),
        response_schema={"type": "object"},
        observation_name="model-action",
        temperature=0.0,
        max_tokens=128,
    )


@pytest.mark.anyio
async def test_tool_calls_pass_through_and_the_offered_tools_are_traced() -> None:
    """Only answers are substituted, and the generation shows the tools offered."""
    search = ToolCallCompletion(
        name="search_knowledge_base",
        arguments='{"query":"leave","top_k":3}',
        diagnostics=CompletionDiagnostics(finish_reason="tool_calls"),
    )
    trace_client = _RecordingTraceClient()
    client = ControlledStructuredCompletionClient(
        delegate=_StaticCompletionClient(response=cast(Any, search)),
        trace_client=trace_client,
        seam=Seam.RAG_ANSWER,
        alteration=ReplaceAnswerMarkdown(markdown="Controlled effective answer"),
    )

    assert await _create_tool_or_reply(client) is search
    assert trace_client.starts[0]["input"] == {
        "messages": [{"role": "user", "content": "User input"}],
        "tools": [{"type": "function", "function": {"name": "search_knowledge_base"}}],
    }
    assert cast(dict[str, Any], trace_client.starts[0]["metadata"])["operation"] == (
        "tool_or_reply_selection"
    )
    assert trace_client.observations[0].updates == [
        {
            "output": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "search_knowledge_base",
                            "arguments": '{"query":"leave","top_k":3}',
                        },
                    }
                ],
            }
        }
    ]
    assert client.captures[0].altered is False


@pytest.mark.anyio
async def test_answer_replies_are_substituted_on_the_tool_or_reply_call() -> None:
    """The seam is unchanged: an answer reply is rewritten before it is traced."""
    original = json.dumps(
        {
            "kind": "answer",
            "question": None,
            "markdown": "Original live answer",
            "citations": ["UNSUPPORTED#1"],
        }
    )
    trace_client = _RecordingTraceClient()
    client = ControlledStructuredCompletionClient(
        delegate=_StaticCompletionClient(response=original),
        trace_client=trace_client,
        seam=Seam.RAG_ANSWER,
        alteration=ReplaceAnswerMarkdown(markdown="Controlled effective answer"),
    )

    effective = await _create_tool_or_reply(client)

    assert isinstance(effective, str)
    assert json.loads(_text(effective))["markdown"] == "Controlled effective answer"
    assert client.captures[0].altered is True
    assert "Original live answer" not in json.dumps(
        trace_client.observations[0].updates
    )


class _ScriptedDelegate:
    """Return queued results, one per call, whatever the call method is."""

    def __init__(self, *results: object) -> None:
        self._results = list(results)

    def _next(self) -> Any:
        return self._results.pop(0)

    async def create(self, **values: object) -> Any:
        del values
        return self._next()

    async def create_with_tools(self, **values: object) -> Any:
        del values
        return self._next()

    async def create_tool_or_reply(self, **values: object) -> Any:
        del values
        return self._next()

    async def create_from_image(self, **values: object) -> Any:
        del values
        return self._next()


def _client(
    delegate: _ScriptedDelegate,
    seam: Seam,
    alteration: Any,
) -> ControlledStructuredCompletionClient:
    return ControlledStructuredCompletionClient(
        delegate=delegate,
        trace_client=_RecordingTraceClient(),
        seam=seam,
        alteration=alteration,
    )


def _review_messages(retrieved: list[str]) -> tuple[dict[str, str], ...]:
    context = {"task": "Review", "retrieval": {"allowed_citation_ids": retrieved}}
    return (
        {"role": "system", "content": "System"},
        {"role": "user", "content": json.dumps(context)},
    )


def _review_reply(**changes: Any) -> str:
    reply: dict[str, Any] = {
        "kind": "answer",
        "markdown": "Original review [rule-a].",
        "question": None,
        "citations": ["rule-a"],
        "rule_results": [
            {
                "rule": "rule-a",
                "outcome": "met",
                "file_id": None,
                "locator_kind": None,
                "page_number": None,
                "section": None,
                "excerpt": None,
            }
        ],
    }
    reply.update(changes)
    return json.dumps(reply)


async def _review_reply_call(
    client: ControlledStructuredCompletionClient,
    *,
    retrieved: list[str],
    observation_name: str = "review-mc",
) -> str | StructuredCompletion | ToolCallCompletion:
    return await client.create_tool_or_reply(
        model="example-model",
        messages=_review_messages(retrieved),
        tools=({"type": "function", "function": {"name": "search_knowledge_base"}},),
        response_schema={"type": "object"},
        observation_name=observation_name,
        temperature=0.0,
        max_tokens=128,
    )


@pytest.mark.anyio
async def test_only_the_named_seam_is_altered() -> None:
    """Coordinator, search and RAG calls pass through; only the review reply changes."""
    route = ToolCallCompletion(
        name="route_mc_review",
        arguments='{"task":"Review"}',
        diagnostics=CompletionDiagnostics(finish_reason="tool_calls"),
    )
    search = ToolCallCompletion(
        name="search_knowledge_base",
        arguments='{"query":"sick leave"}',
        diagnostics=CompletionDiagnostics(finish_reason="tool_calls"),
    )
    rag_reply = json.dumps(
        {"kind": "answer", "question": None, "markdown": "RAG", "citations": []}
    )
    original_review = _review_reply()
    client = _client(
        _ScriptedDelegate(route, search, original_review, rag_reply),
        Seam.REVIEW_ANSWER,
        SetRuleOutcomes(outcomes={"rule-a": RuleOutcome.NOT_MET}, markdown="Changed."),
    )

    coordinator = await client.create_with_tools(
        model="m",
        messages=({"role": "user", "content": "Hi"},),
        tools=(),
        observation_name="coordinator-action",
        temperature=0.0,
        max_tokens=128,
    )
    searched = await _review_reply_call(client, retrieved=[])
    reviewed = await _review_reply_call(client, retrieved=["rule-a"])
    rag = await _create(client)

    assert coordinator is route
    assert searched is search
    assert isinstance(reviewed, str)
    assert json.loads(reviewed)["markdown"] == "Changed."
    assert rag == rag_reply
    assert [capture.altered for capture in client.captures] == [
        False,
        False,
        True,
        False,
    ]
    assert client.alteration_applied is True
    assert client.precondition_failures == ()


@pytest.mark.anyio
async def test_set_rule_outcomes_changes_outcome_and_markdown() -> None:
    """Named rules get the new outcome, and a missing rule is added bare."""
    reply = _review_reply(
        markdown="Original [SL-1#1].",
        citations=["SL-1#1"],
        rule_results=[
            {**json.loads(_review_reply())["rule_results"][0], "rule": "SL-1#1"}
        ],
    )
    client = _client(
        _ScriptedDelegate(reply),
        Seam.REVIEW_ANSWER,
        SetRuleOutcomes(
            outcomes={"SL-1#1": RuleOutcome.NOT_MET, "SL-2#1": RuleOutcome.MET},
            markdown="Fails [SL-1#1] but meets [SL-2#1] and again [SL-1#1].",
        ),
    )
    client.retrieved_ids_observer({"SL-2#1"})

    effective = await _review_reply_call(client, retrieved=["SL-1#1"])

    payload = json.loads(_text(effective))
    assert payload["markdown"].startswith("Fails [SL-1#1]")
    assert payload["citations"] == ["SL-1#1", "SL-2#1"]
    assert [(r["rule"], r["outcome"]) for r in payload["rule_results"]] == [
        ("SL-1#1", "not_met"),
        ("SL-2#1", "met"),
    ]
    assert payload["rule_results"][1]["file_id"] is None
    assert payload["rule_results"][1]["excerpt"] is None
    assert client.precondition_failures == ()


@pytest.mark.anyio
async def test_set_rule_outcomes_resets_citations_from_the_markdown() -> None:
    """Live citations are dropped, so the declared list matches the inline IDs."""
    client = _client(
        _ScriptedDelegate(_review_reply(citations=["rule-a", "OTHER-9#9"])),
        Seam.REVIEW_ANSWER,
        SetRuleOutcomes(
            outcomes={"rule-a": RuleOutcome.MET}, markdown="No citations here."
        ),
    )

    effective = await _review_reply_call(client, retrieved=["rule-a"])

    assert json.loads(_text(effective))["citations"] == []


@pytest.mark.anyio
async def test_set_rule_outcomes_requires_inline_citations_to_be_retrieved() -> None:
    """An inline ID that was not retrieved leaves the reply alone and fails."""
    original = _review_reply()
    client = _client(
        _ScriptedDelegate(original),
        Seam.REVIEW_ANSWER,
        SetRuleOutcomes(
            outcomes={"rule-a": RuleOutcome.MET},
            markdown="Meets [SL-9#1].",
        ),
    )

    effective = await _review_reply_call(client, retrieved=["rule-a"])

    assert effective == original
    assert client.alteration_applied is False
    assert client.precondition_failures == (
        "cited passages were not retrieved in the turn: SL-9#1",
    )


@pytest.mark.anyio
async def test_set_rule_outcomes_requires_every_named_rule_to_be_retrieved() -> None:
    """An unretrieved named rule leaves the reply alone and records a failure."""
    original = _review_reply()
    client = _client(
        _ScriptedDelegate(original),
        Seam.REVIEW_ANSWER,
        SetRuleOutcomes(outcomes={"rule-z": RuleOutcome.MET}, markdown="Changed."),
    )

    effective = await _review_reply_call(client, retrieved=["rule-a"])

    assert effective == original
    assert client.alteration_applied is False
    assert client.precondition_failures == (
        "rules were not retrieved in the turn: rule-z",
    )


@pytest.mark.anyio
async def test_add_rule_result_requires_unretrieved_rule() -> None:
    """The added rule must be absent from the retrieved set, else it is a failure."""
    alteration = AddRuleResult(rule="rule-x", outcome=RuleOutcome.NOT_MET)
    original = _review_reply()

    retrieved_case = _client(
        _ScriptedDelegate(original), Seam.REVIEW_ANSWER, alteration
    )
    unchanged = await _review_reply_call(retrieved_case, retrieved=["rule-a", "rule-x"])

    assert unchanged == original
    assert retrieved_case.precondition_failures == (
        "rule rule-x was retrieved, so it cannot be added",
    )
    assert retrieved_case.alteration_applied is False

    fresh_case = _client(_ScriptedDelegate(original), Seam.REVIEW_ANSWER, alteration)
    effective = await _review_reply_call(
        fresh_case, retrieved=["rule-a"], observation_name="review-expense"
    )

    assert isinstance(effective, str)
    payload = json.loads(_text(effective))
    assert payload["citations"] == ["rule-a", "rule-x"]
    assert payload["rule_results"][-1]["rule"] == "rule-x"
    assert payload["rule_results"][-1]["outcome"] == "not_met"
    assert payload["markdown"] == "Original review [rule-a]."
    assert fresh_case.precondition_failures == ()


@pytest.mark.anyio
async def test_review_clarification_is_not_altered() -> None:
    """Only an answer reply can carry rule results, so a clarification is untouched."""
    clarify = json.dumps(
        {
            "kind": "clarify",
            "markdown": None,
            "question": "Which MC?",
            "citations": [],
            "rule_results": [],
        }
    )
    client = _client(
        _ScriptedDelegate(clarify),
        Seam.REVIEW_ANSWER,
        AddRuleResult(rule="rule-x", outcome=RuleOutcome.MET),
    )

    assert await _review_reply_call(client, retrieved=[]) == clarify
    assert client.alteration_applied is False


async def _coordinator_call(
    client: ControlledStructuredCompletionClient,
) -> ToolCallCompletion:
    return await client.create_with_tools(
        model="m",
        messages=({"role": "user", "content": "Hi"},),
        tools=(),
        observation_name="coordinator-action",
        temperature=0.0,
        max_tokens=128,
    )


@pytest.mark.anyio
async def test_rename_tool_call_requires_live_name() -> None:
    """The rename applies to the expected tool and fails loudly on any other."""
    live = ToolCallCompletion(
        name="route_mc_review",
        arguments='{"task":"Review"}',
        diagnostics=CompletionDiagnostics(finish_reason="tool_calls"),
    )
    matching = _client(
        _ScriptedDelegate(live),
        Seam.COORDINATOR_ACTION,
        RenameToolCall(from_name="route_mc_review", to_name="route_expense_review"),
    )

    renamed = await _coordinator_call(matching)

    assert renamed.name == "route_expense_review"
    assert renamed.arguments == live.arguments
    assert matching.captures[0].altered is True
    assert matching.alteration_applied is True

    mismatching = _client(
        _ScriptedDelegate(live),
        Seam.COORDINATOR_ACTION,
        RenameToolCall(from_name="route_rag", to_name="route_expense_review"),
    )

    assert await _coordinator_call(mismatching) is live
    assert mismatching.alteration_applied is False
    assert len(mismatching.precondition_failures) == 1

    identity = _client(
        _ScriptedDelegate(live),
        Seam.COORDINATOR_ACTION,
        RenameToolCall(from_name="route_mc_review", to_name="route_mc_review"),
    )

    assert await _coordinator_call(identity) is live
    assert identity.alteration_applied is True
    assert identity.captures[0].altered is False


@pytest.mark.anyio
async def test_a_repaired_coordinator_call_clears_the_earlier_wrong_name() -> None:
    """The coordinator repairs an invalid first call, so only the last name counts."""
    wrong = ToolCallCompletion(
        name="answer",
        arguments="{}",
        diagnostics=CompletionDiagnostics(finish_reason="tool_calls"),
    )
    repaired = ToolCallCompletion(
        name="route_mc_review",
        arguments='{"task":"Review"}',
        diagnostics=CompletionDiagnostics(finish_reason="tool_calls"),
    )
    client = _client(
        _ScriptedDelegate(wrong, repaired),
        Seam.COORDINATOR_ACTION,
        RenameToolCall(from_name="route_mc_review", to_name="route_expense_review"),
    )

    await _coordinator_call(client)
    assert len(client.precondition_failures) == 1
    renamed = await _coordinator_call(client)

    assert renamed.name == "route_expense_review"
    assert client.alteration_applied is True
    assert client.precondition_failures == ()


async def _transcribe(
    client: ControlledStructuredCompletionClient,
) -> StructuredCompletion:
    return await client.create_from_image(
        model="m",
        system_prompt="Transcribe",
        instruction="Transcribe the document in this image.",
        image_data_url="data:image/png;base64,AAAA",
        response_schema={"type": "object"},
        observation_name="transcribe-attachment",
        temperature=0.0,
        max_tokens=128,
    )


@pytest.mark.anyio
async def test_replace_transcription_text_requires_match() -> None:
    """The live transcription must contain the text that the case replaces."""
    diagnostics = CompletionDiagnostics(finish_reason="stop")
    live = StructuredCompletion(
        json.dumps({"legible": True, "text": "Dated 1 March 2027."}), diagnostics
    )
    alteration = ReplaceTranscriptionText(find="1 March 2027", replace="9 March 2027")

    matching = _client(_ScriptedDelegate(live), Seam.TRANSCRIPTION, alteration)
    altered = await _transcribe(matching)

    assert json.loads(altered.content) == {
        "legible": True,
        "text": "Dated 9 March 2027.",
    }
    assert altered.diagnostics is diagnostics
    assert matching.alteration_applied is True

    missing = _client(
        _ScriptedDelegate(live),
        Seam.TRANSCRIPTION,
        ReplaceTranscriptionText(find="5 May 2027", replace="9 March 2027"),
    )

    assert await _transcribe(missing) is live
    assert missing.alteration_applied is False
    assert missing.precondition_failures == (
        "the text to replace is not in the transcription",
    )


@pytest.mark.anyio
async def test_a_control_without_alteration_passes_everything_through() -> None:
    """With no alteration, every call is captured and nothing changes."""
    live = ToolCallCompletion(
        name="route_rag",
        arguments="{}",
        diagnostics=CompletionDiagnostics(finish_reason="tool_calls"),
    )
    client = _client(_ScriptedDelegate(live), Seam.COORDINATOR_ACTION, None)

    assert await _coordinator_call(client) is live
    assert len(client.captures) == 1
    assert client.alteration_applied is False
    assert client.precondition_failures == ()
