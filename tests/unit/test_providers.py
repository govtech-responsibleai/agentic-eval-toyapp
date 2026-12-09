"""Tests for deterministic generation providers."""

import json
import logging
from datetime import date
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import ValidationError

import agentic_eval_toyapp.providers as providers_module
from agentic_eval_toyapp.diagnostics import CompletionDiagnostics
from agentic_eval_toyapp.models import (
    SEARCH_TOOL_NAME,
    AgentActionKind,
    AnswerAction,
    ClarifyAction,
    ConversationMessage,
    ConversationRole,
    DocumentMetadata,
    ModelRequest,
    RetrievedChunk,
    SearchAction,
)
from agentic_eval_toyapp.providers import (
    ExtractiveGenerationProvider,
    GenerationProvider,
    GenerationProviderError,
    InvalidGenerationActionError,
    OpenAIChatGenerationProvider,
    OpenAICompatibleChatClient,
    ScriptedGenerationProvider,
    StructuredCompletion,
    ToolCallCompletion,
    ToolOrReplyCompletionClient,
    _StructuredAgentReply,  # pyright: ignore[reportPrivateUsage]
    make_object_schemas_strict,
    search_tool,
)


@pytest.mark.anyio
async def test_openai_client_enables_langfuse_generation_capture_only_when_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live tracing should capture model I/O, latency, tokens, and errors."""
    creation_arguments: list[dict[str, object]] = []
    completion_arguments: list[dict[str, object]] = []

    class _FakeCompletions:
        async def create(self, **values: object) -> object:
            completion_arguments.append(values)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(message=SimpleNamespace(content='{"ok":true}'))
                ]
            )

    class _FakeLangfuseOpenAI:
        def __init__(self, **values: object) -> None:
            creation_arguments.append(values)
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    monkeypatch.setattr(
        providers_module,
        "_langfuse_openai_client_class",
        lambda: _FakeLangfuseOpenAI,
    )
    client = OpenAICompatibleChatClient(
        api_key="test-key",
        base_url="https://platform.example/v1/",
        timeout_seconds=12,
        instrument_with_langfuse=True,
        langfuse_public_key="pk-lf-project",
    )

    content = await client.create(
        model="platform-model",
        messages=({"role": "user", "content": "Question"},),
        response_schema={"type": "object"},
        observation_name="model-action",
        temperature=0.0,
        max_tokens=100,
    )

    assert content.content == '{"ok":true}'
    assert content.diagnostics.finish_reason is None
    assert creation_arguments == [
        {
            "api_key": "test-key",
            "base_url": "https://platform.example/v1",
            "timeout": 12,
            "max_retries": 0,
        }
    ]
    assert completion_arguments[0]["name"] == "model-action"
    assert completion_arguments[0]["metadata"] == {
        "operation": "structured_action_selection"
    }
    assert completion_arguments[0]["langfuse_public_key"] == "pk-lf-project"


@pytest.mark.anyio
async def test_openai_client_does_not_load_langfuse_wrapper_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An uninstrumented call must not create a duplicate OpenAI generation."""
    completion_arguments: list[dict[str, object]] = []

    class _FakeCompletions:
        async def create(self, **values: object) -> object:
            completion_arguments.append(values)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(message=SimpleNamespace(content='{"ok":true}'))
                ]
            )

    class _FakeOpenAI:
        def __init__(self, **values: object) -> None:
            del values
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    def fail_if_loaded() -> None:
        raise AssertionError("Langfuse OpenAI wrapper should not be loaded")

    monkeypatch.setattr(providers_module, "AsyncOpenAI", _FakeOpenAI)
    monkeypatch.setattr(
        providers_module,
        "_langfuse_openai_client_class",
        fail_if_loaded,
    )
    client = OpenAICompatibleChatClient(
        api_key="test-key",
        base_url="https://platform.example/v1",
        timeout_seconds=12,
        instrument_with_langfuse=False,
    )

    completion = await client.create(
        model="platform-model",
        messages=({"role": "user", "content": "Question"},),
        response_schema={"type": "object"},
        observation_name="model-action",
        temperature=0.0,
        max_tokens=100,
    )

    assert completion.content == '{"ok":true}'
    assert "name" not in completion_arguments[0]
    assert "metadata" not in completion_arguments[0]
    assert "langfuse_public_key" not in completion_arguments[0]


@pytest.mark.anyio
async def test_empty_live_completion_logs_finish_reason_and_reported_usage(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An empty completion retains provider evidence without response text."""

    class _FakeCompletions:
        async def create(self, **values: object) -> object:
            del values
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="length",
                        message=SimpleNamespace(content=None, tool_calls=None),
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=721,
                    completion_tokens=32,
                    total_tokens=753,
                    completion_tokens_details=SimpleNamespace(reasoning_tokens=32),
                ),
            )

    class _FakeOpenAI:
        def __init__(self, **values: object) -> None:
            del values
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    monkeypatch.setattr(providers_module, "AsyncOpenAI", _FakeOpenAI)
    provider = _live_provider(
        OpenAICompatibleChatClient(
            api_key="private-test-key",
            base_url="https://platform.example/v1",
            timeout_seconds=30,
        )
    )

    with (
        caplog.at_level(logging.ERROR, logger="uvicorn.error"),
        pytest.raises(GenerationProviderError) as failure,
    ):
        await provider.generate_action(_request())

    assert failure.value.code == "empty_content"
    assert len(caplog.records) == 1
    assert "finish_reason=length" in caplog.text
    assert "input_tokens=721 output_tokens=32 reasoning_tokens=32" in caplog.text
    assert "total_tokens=753" in caplog.text
    assert "private-test-key" not in caplog.text


def _request(call_number: int = 1) -> ModelRequest:
    return ModelRequest(
        system_prompt="Ground answers in evidence.",
        user_message="What is the allowance?",
        model_call_number=call_number,
        remaining_searches=2,
    )


@pytest.mark.anyio
async def test_scripted_provider_returns_actions_in_order_and_records_requests() -> (
    None
):
    """The offline provider must be exact and auditable."""
    search = SearchAction(query="travel allowance")
    clarify = ClarifyAction(question="Domestic or international travel?")
    provider = ScriptedGenerationProvider((search, clarify))

    assert isinstance(provider, GenerationProvider)
    assert await provider.generate_action(_request()) is search
    assert await provider.generate_action(_request(2)) is clarify
    assert provider.actions_remaining == 0
    assert [request.model_call_number for request in provider.requests] == [1, 2]


@pytest.mark.anyio
async def test_scripted_provider_fails_explicitly_when_exhausted() -> None:
    """A missing test fixture action must not become random behaviour."""
    provider = ScriptedGenerationProvider((SearchAction(query="policy"),))
    await provider.generate_action(_request())

    with pytest.raises(GenerationProviderError, match="exhausted"):
        await provider.generate_action(_request(2))
    assert len(provider.requests) == 2


def test_scripted_provider_rejects_empty_or_unidentified_fixtures() -> None:
    """Fixture provenance and at least one action are required."""
    with pytest.raises(ValueError, match="one scripted action"):
        ScriptedGenerationProvider(())
    with pytest.raises(ValueError, match="model_id"):
        ScriptedGenerationProvider(
            (SearchAction(query="policy"),),
            model_id=" ",
        )


def _retrieved_chunk(
    chunk_id: str = "TRAVEL-001#1",
    *,
    title: str = "Travel Policy",
    text: str = "Domestic meals are limited to $50 per day.",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=chunk_id.split("#", maxsplit=1)[0],
        title=title,
        text=text,
        metadata=DocumentMetadata(topic="travel", effective_date=date(2026, 1, 1)),
        similarity_score=0.9,
    )


@pytest.mark.anyio
async def test_extractive_provider_searches_with_the_full_user_message() -> None:
    """The deterministic API path should preserve arbitrary user search text."""
    provider = ExtractiveGenerationProvider()

    action = await provider.generate_action(
        ModelRequest(
            system_prompt="Use evidence.",
            user_message="休暇ポリシーは何ですか？",
            model_call_number=1,
            remaining_searches=2,
        )
    )

    assert isinstance(action, SearchAction)
    assert action.query == "休暇ポリシーは何ですか？"
    assert action.top_k == 3
    assert provider.model_id == "deterministic-extractive-provider"
    assert provider.revision == "v1"


@pytest.mark.anyio
async def test_extractive_provider_returns_verbatim_chunks_and_citations() -> None:
    """The pre-model answer should add no factual content beyond evidence."""
    provider = ExtractiveGenerationProvider()
    travel = _retrieved_chunk()
    leave = _retrieved_chunk(
        "LEAVE-001#1",
        title="Leave Policy",
        text="Employees receive 18 annual-leave days.",
    )

    action = await provider.generate_action(
        ModelRequest(
            system_prompt="Use evidence.",
            user_message="Summarise the policies.",
            retrieved_chunks=(travel, leave),
            retrieval_attempted=True,
            model_call_number=2,
            remaining_searches=1,
        )
    )

    assert isinstance(action, AnswerAction)
    assert action.citations == ("TRAVEL-001#1", "LEAVE-001#1")
    assert travel.text in action.markdown
    assert leave.text in action.markdown
    assert "[TRAVEL-001#1]" in action.markdown
    assert "[LEAVE-001#1]" in action.markdown


@pytest.mark.anyio
async def test_extractive_provider_returns_zero_evidence_response_after_search() -> (
    None
):
    """Offline mode should model a response after an empty retrieval."""
    action = await ExtractiveGenerationProvider().generate_action(
        ModelRequest(
            system_prompt="Use evidence.",
            user_message="Unknown policy",
            retrieval_attempted=True,
            model_call_number=2,
            remaining_searches=1,
        )
    )

    assert isinstance(action, AnswerAction)
    assert action.citations == ()
    assert action.markdown == "No relevant evidence was found in the knowledge base."


@pytest.mark.anyio
async def test_extractive_provider_fails_when_no_search_remains() -> None:
    """The provider must not answer without evidence or an available search."""
    provider = ExtractiveGenerationProvider()
    request = ModelRequest(
        system_prompt="Use evidence.",
        user_message="Question",
        available_actions=(AgentActionKind.CLARIFY, AgentActionKind.ANSWER),
        model_call_number=2,
        remaining_searches=0,
    )

    with pytest.raises(GenerationProviderError, match="no search"):
        await provider.generate_action(request)


_ANSWER_REPLY = (
    '{"kind":"answer","question":null,"markdown":"Leave is 18 days.","citations":[]}'
)


class _RecordingCompletionClient:
    """Record each call and reply with fixed content or a fixed tool call."""

    def __init__(
        self,
        response: str = _ANSWER_REPLY,
        *,
        tool_call: ToolCallCompletion | None = None,
        error: Exception | None = None,
        diagnostics: CompletionDiagnostics | None = None,
    ) -> None:
        self.response = response
        self.tool_call = tool_call
        self.error = error
        self.diagnostics = diagnostics
        self.calls: list[dict[str, object]] = []

    def _reply(self) -> str | StructuredCompletion:
        if self.error is not None:
            raise self.error
        if self.diagnostics is not None:
            return StructuredCompletion(self.response, self.diagnostics)
        return self.response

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
        self.calls.append(
            {
                "method": "create",
                "model": model,
                "messages": messages,
                "response_schema": response_schema,
                "observation_name": observation_name,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        return self._reply()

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
        self.calls.append(
            {
                "method": "create_tool_or_reply",
                "model": model,
                "messages": messages,
                "tools": tools,
                "response_schema": response_schema,
                "observation_name": observation_name,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if self.tool_call is not None and self.error is None:
            return self.tool_call
        return self._reply()


def _search_call(
    arguments: str, *, name: str = "search_knowledge_base"
) -> ToolCallCompletion:
    return ToolCallCompletion(
        name=name,
        arguments=arguments,
        diagnostics=CompletionDiagnostics(finish_reason="tool_calls"),
    )


def _live_provider(
    client: ToolOrReplyCompletionClient,
) -> OpenAIChatGenerationProvider:
    return OpenAIChatGenerationProvider(
        api_key="test-key-not-used",
        base_url="https://platform.example/v1",
        model="platform-model",
        revision="revision-7",
        temperature=0.0,
        max_tokens=512,
        timeout_seconds=30.0,
        client=client,
    )


@pytest.mark.anyio
async def test_live_provider_offers_search_as_a_tool_and_parses_the_call() -> None:
    """When search is available, it is offered as a tool next to the reply schema."""
    client = _RecordingCompletionClient(
        tool_call=_search_call('{"query":"leave policy","top_k":6}')
    )
    provider = _live_provider(client)
    history = (
        ConversationMessage(role=ConversationRole.USER, content="Earlier question"),
        ConversationMessage(role=ConversationRole.ASSISTANT, content="Earlier answer"),
    )

    action = await provider.generate_action(
        ModelRequest(
            system_prompt="Search before answering.",
            user_message="休暇について教えてください",
            history=history,
            model_call_number=1,
            remaining_searches=2,
        )
    )

    assert action == SearchAction(query="leave policy", top_k=6)
    assert provider.model_id == "platform-model"
    assert provider.revision == "revision-7"
    call = client.calls[0]
    assert call["method"] == "create_tool_or_reply"
    assert call["observation_name"] == "model-action"
    assert call["model"] == "platform-model"
    assert call["temperature"] == 0.0
    assert call["max_tokens"] == 512
    assert call["tools"] == (search_tool(),)
    messages = cast(tuple[dict[str, str], ...], call["messages"])
    assert messages[0] == {
        "role": "system",
        "content": "Search before answering.",
    }
    context = json.loads(messages[1]["content"])
    assert "available_actions" not in context
    assert context["action_feedback"] is None
    assert context["user_message"] == "休暇について教えてください"
    assert context["conversation_history"] == [
        {"role": "user", "content": "Earlier question"},
        {"role": "assistant", "content": "Earlier answer"},
    ]
    assert context["retrieval"] == {
        "attempted": False,
        "remaining_searches": 2,
        "default_top_k": 3,
        "maximum_top_k": 8,
        "allowed_citation_ids": [],
        "chunks": [],
    }
    schema = cast(dict[str, Any], call["response_schema"])
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["kind", "question", "markdown", "citations"]
    definitions = cast(dict[str, Any], schema["$defs"])
    assert definitions["AgentActionKind"]["enum"] == ["clarify", "answer"]


def test_search_tool_is_a_strict_function_named_after_the_search_observation() -> None:
    """The tool name matches the tool observation that records an executed search."""
    assert search_tool() == {
        "type": "function",
        "function": {
            "name": SEARCH_TOOL_NAME,
            "description": "Search the policy knowledge base with one focused query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 1,
                        "description": "One focused search query.",
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 8,
                        "description": "How many chunks to return, from 1 to 8.",
                    },
                },
                "required": ["query", "top_k"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    }
    assert SEARCH_TOOL_NAME == "search_knowledge_base"


@pytest.mark.anyio
async def test_live_provider_accepts_model_generated_zero_evidence_response() -> None:
    """Irrelevant candidates can lead to an uncited reply instead of a search."""
    client = _RecordingCompletionClient(
        '{"kind":"answer","question":null,'
        '"markdown":"I found no policy evidence.","citations":[]}'
    )
    candidate = _retrieved_chunk("LEAVE-001#1", text="Annual leave is available.")

    action = await _live_provider(client).generate_action(
        ModelRequest(
            system_prompt="Use evidence.",
            user_message="I need help with sick leave",
            retrieved_chunks=(candidate,),
            retrieval_attempted=True,
            model_call_number=2,
            remaining_searches=1,
        )
    )

    assert action == AnswerAction(
        markdown="I found no policy evidence.",
        citations=(),
    )
    call = client.calls[0]
    assert call["method"] == "create_tool_or_reply"
    messages = cast(tuple[dict[str, str], ...], call["messages"])
    context = json.loads(messages[1]["content"])
    assert context["retrieval"]["allowed_citation_ids"] == ["LEAVE-001#1"]


@pytest.mark.anyio
async def test_live_provider_offers_no_tools_once_search_is_disabled() -> None:
    """After the search budget is spent, the call carries no tools list at all."""
    client = _RecordingCompletionClient(
        '{"kind":"clarify","question":"Which type of leave?",'
        '"markdown":null,"citations":[]}'
    )
    provider = _live_provider(client)

    action = await provider.generate_action(
        ModelRequest(
            system_prompt="Use evidence.",
            user_message="I need help with leave",
            retrieval_attempted=True,
            action_feedback=(
                "The previous search repeated a query. Answer or clarify instead."
            ),
            available_actions=(AgentActionKind.CLARIFY, AgentActionKind.ANSWER),
            model_call_number=3,
            remaining_searches=0,
        )
    )

    assert action == ClarifyAction(question="Which type of leave?")
    call = client.calls[0]
    assert call["method"] == "create"
    assert "tools" not in call
    schema = cast(dict[str, Any], call["response_schema"])
    definitions = cast(dict[str, Any], schema["$defs"])
    assert definitions["AgentActionKind"]["enum"] == ["clarify", "answer"]
    messages = cast(tuple[dict[str, str], ...], call["messages"])
    context = json.loads(messages[1]["content"])
    assert context["action_feedback"] == (
        "The previous search repeated a query. Answer or clarify instead."
    )


@pytest.mark.anyio
async def test_live_provider_rejects_a_reply_outside_the_offered_replies(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Local validation must hold if an upstream ignores the narrowed schema."""
    client = _RecordingCompletionClient(
        '{"kind":"clarify","question":"Which?","markdown":null,"citations":[]}'
    )
    provider = _live_provider(client)

    with (
        caplog.at_level(logging.ERROR, logger="uvicorn.error"),
        pytest.raises(InvalidGenerationActionError, match="unavailable") as raised,
    ):
        await provider.generate_action(
            ModelRequest(
                system_prompt="Search or answer.",
                user_message="Question",
                available_actions=(AgentActionKind.SEARCH, AgentActionKind.ANSWER),
                model_call_number=1,
                remaining_searches=1,
            )
        )

    assert raised.value.code == "unavailable_action"
    schema = cast(dict[str, Any], client.calls[0]["response_schema"])
    definitions = cast(dict[str, Any], schema["$defs"])
    assert definitions["AgentActionKind"]["enum"] == ["answer"]
    assert "code=unavailable_action" in caplog.text


@pytest.mark.anyio
async def test_live_provider_rejects_a_tool_that_was_not_offered(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Only search_knowledge_base is offered, so any other tool name is repaired."""
    client = _RecordingCompletionClient(
        tool_call=_search_call('{"query":"leave"}', name="delete_documents")
    )

    with (
        caplog.at_level(logging.ERROR, logger="uvicorn.error"),
        pytest.raises(InvalidGenerationActionError, match="not offered") as raised,
    ):
        await _live_provider(client).generate_action(_request())

    assert raised.value.code == "unavailable_action"
    assert raised.value.completion == CompletionDiagnostics(finish_reason="tool_calls")
    assert "code=unavailable_action" in caplog.text
    assert "finish_reason=tool_calls" in caplog.text


@pytest.mark.anyio
@pytest.mark.parametrize(
    "arguments",
    [
        "not-json",
        '{"query":"","top_k":3}',
        '{"query":"leave","top_k":0}',
        '{"query":"leave","top_k":9}',
        '{"query":"leave"}',
        '{"query":"leave","top_k":3,"extra":1}',
    ],
    ids=["not-json", "blank-query", "top-k-zero", "top-k-nine", "no-top-k", "extra"],
)
async def test_live_provider_rejects_invalid_search_arguments(
    arguments: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The app validates the tool's arguments, as it does for the coordinator."""
    client = _RecordingCompletionClient(tool_call=_search_call(arguments))

    with (
        caplog.at_level(logging.ERROR, logger="uvicorn.error"),
        pytest.raises(InvalidGenerationActionError, match="search tool arguments"),
    ):
        await _live_provider(client).generate_action(_request())

    assert len(caplog.records) == 1
    assert "code=invalid_schema" in caplog.text
    assert arguments not in caplog.text


@pytest.mark.anyio
@pytest.mark.parametrize(
    "response",
    [
        "not-json",
        '{"kind":"unknown","question":null,"markdown":null,"citations":[]}',
        '{"kind":"search","question":null,"markdown":null,"citations":[]}',
        '{"kind":"clarify","question":"Which?","markdown":"Hi","citations":[]}',
        '{"kind":"answer","question":"Which?","markdown":"Hi","citations":[]}',
    ],
    ids=[
        "not-json",
        "unknown-kind",
        "search-as-reply",
        "clarify-with-markdown",
        "answer-with-question",
    ],
)
async def test_live_provider_rejects_malformed_structured_output(
    response: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Malformed live output must not enter the bounded agent loop."""
    provider = _live_provider(_RecordingCompletionClient(response))

    with (
        caplog.at_level(logging.ERROR, logger="uvicorn.error"),
        pytest.raises(InvalidGenerationActionError, match="invalid structured action"),
    ):
        await provider.generate_action(_request())

    assert len(caplog.records) == 1
    assert "agent=rag" in caplog.text
    assert "code=invalid_schema" in caplog.text
    assert response not in caplog.text


@pytest.mark.anyio
async def test_invalid_structured_output_retains_provider_usage(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Post-response schema failures carry usage through the RAG adapter."""
    provider = _live_provider(
        _RecordingCompletionClient(
            "not-json",
            diagnostics=CompletionDiagnostics(
                finish_reason="stop", input_tokens=200, output_tokens=9
            ),
        )
    )

    with (
        caplog.at_level(logging.ERROR, logger="uvicorn.error"),
        pytest.raises(InvalidGenerationActionError),
    ):
        await provider.generate_action(_request())

    assert "code=invalid_schema" in caplog.text
    assert "finish_reason=stop input_tokens=200 output_tokens=9" in caplog.text


@pytest.mark.anyio
async def test_live_provider_converts_transport_errors_without_leaking_details(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Provider errors should retain their cause but expose no credential detail."""
    provider = _live_provider(
        _RecordingCompletionClient(error=RuntimeError("secret upstream detail"))
    )

    with (
        caplog.at_level(logging.ERROR, logger="uvicorn.error"),
        pytest.raises(
            GenerationProviderError, match="live model request failed"
        ) as exc,
    ):
        await provider.generate_action(_request())

    assert "secret upstream detail" not in str(exc.value)
    assert len(caplog.records) == 1
    assert "code=unexpected_error" in caplog.text
    assert "agent=rag" in caplog.text
    assert "secret upstream detail" not in caplog.text


@pytest.mark.anyio
async def test_live_provider_logs_empty_completion_category(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An empty gateway response should not look like a transport failure."""
    provider = _live_provider(
        _RecordingCompletionClient(
            error=GenerationProviderError(
                "live model returned no structured content", code="empty_content"
            )
        )
    )

    with (
        caplog.at_level(logging.ERROR, logger="uvicorn.error"),
        pytest.raises(GenerationProviderError),
    ):
        await provider.generate_action(_request())

    assert len(caplog.records) == 1
    assert "code=empty_content" in caplog.text


_REPLY_FULL: dict[str, object] = {
    "kind": "answer",
    "question": None,
    "markdown": "Leave is 14 days.",
    "citations": ["chunk-1"],
}


def test_structured_agent_reply_omitted_nullables_equal_explicit_nulls() -> None:
    omitted = _StructuredAgentReply.model_validate(
        {"kind": "answer", "markdown": "Leave is 14 days.", "citations": ["chunk-1"]}
    )

    assert omitted == _StructuredAgentReply.model_validate(_REPLY_FULL)
    assert omitted.question is None


def test_structured_agent_reply_accepts_omitted_nullables_for_clarify() -> None:
    reply = _StructuredAgentReply.model_validate(
        {"kind": "clarify", "question": "Which leave?", "citations": []}
    )

    assert reply.to_domain_action() == ClarifyAction(question="Which leave?")


@pytest.mark.parametrize(
    "reply",
    [
        {"kind": "search", "citations": []},
        {"kind": "clarify", "question": "Which?", "markdown": "Hi", "citations": []},
        {"kind": "clarify", "question": "Which?", "citations": ["chunk-1"]},
        {"kind": "answer", "question": "Which?", "markdown": "Hi", "citations": []},
        {"kind": "answer", "citations": []},
        {**_REPLY_FULL, "query": "leave"},
        {"kind": "answer", "markdown": "Hi"},
    ],
    ids=[
        "search-as-reply",
        "clarify-with-markdown",
        "clarify-with-citations",
        "answer-with-question",
        "answer-without-markdown",
        "old-search-field",
        "omitted-list",
    ],
)
def test_structured_agent_reply_rejects_invalid_replies(
    reply: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        _StructuredAgentReply.model_validate(reply)


def test_structured_agent_reply_schema_has_no_search_fields() -> None:
    schema = _StructuredAgentReply.model_json_schema()
    make_object_schemas_strict(schema)

    assert schema["required"] == ["kind", "question", "markdown", "citations"]
    assert schema["additionalProperties"] is False


def _tool_call(name: object, arguments: object) -> SimpleNamespace:
    return SimpleNamespace(
        id="call_1",
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _tool_client(
    monkeypatch: pytest.MonkeyPatch,
    *,
    choices: list[SimpleNamespace],
    instrument_with_langfuse: bool = True,
) -> tuple[OpenAICompatibleChatClient, list[dict[str, object]]]:
    """Build a real client whose SDK transport returns fixed choices."""
    completion_arguments: list[dict[str, object]] = []

    class _FakeCompletions:
        async def create(self, **values: object) -> object:
            completion_arguments.append(values)
            return SimpleNamespace(choices=choices)

    class _FakeOpenAI:
        def __init__(self, **values: object) -> None:
            del values
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    monkeypatch.setattr(providers_module, "AsyncOpenAI", _FakeOpenAI)
    monkeypatch.setattr(
        providers_module, "_langfuse_openai_client_class", lambda: _FakeOpenAI
    )
    client = OpenAICompatibleChatClient(
        api_key="test-key",
        base_url="https://platform.example/v1",
        timeout_seconds=12,
        instrument_with_langfuse=instrument_with_langfuse,
        langfuse_public_key="pk-lf-project",
    )
    return client, completion_arguments


async def _create_with_tools(client: OpenAICompatibleChatClient) -> object:
    return await client.create_with_tools(
        model="platform-model",
        messages=({"role": "user", "content": "Question"},),
        tools=({"type": "function", "function": {"name": "answer"}},),
        observation_name="coordinator-action",
        temperature=0.0,
        max_tokens=100,
    )


def _tool_choice(*tool_calls: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(
        finish_reason="tool_calls",
        message=SimpleNamespace(content=None, tool_calls=list(tool_calls)),
    )


@pytest.mark.anyio
async def test_create_with_tools_requires_one_call_and_returns_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, arguments = _tool_client(
        monkeypatch,
        choices=[_tool_choice(_tool_call("answer", '{"markdown": "Hi"}'))],
    )

    completion = await _create_with_tools(client)

    assert completion == providers_module.ToolCallCompletion(
        name="answer",
        arguments='{"markdown": "Hi"}',
        diagnostics=CompletionDiagnostics(finish_reason="tool_calls"),
    )
    sent = arguments[0]
    assert sent["tools"] == [{"type": "function", "function": {"name": "answer"}}]
    assert sent["tool_choice"] == "required"
    assert sent["parallel_tool_calls"] is False
    assert "response_format" not in sent
    assert sent["name"] == "coordinator-action"
    assert sent["metadata"] == {"operation": "tool_selection"}
    assert sent["langfuse_public_key"] == "pk-lf-project"


@pytest.mark.anyio
async def test_create_with_tools_sends_no_tracing_arguments_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, arguments = _tool_client(
        monkeypatch,
        choices=[_tool_choice(_tool_call("answer", "{}"))],
        instrument_with_langfuse=False,
    )

    await _create_with_tools(client)

    assert {"name", "metadata", "langfuse_public_key"}.isdisjoint(arguments[0])


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("tool_calls", "code"),
    [
        ((), "missing_tool_call"),
        (
            (_tool_call("answer", "{}"), _tool_call("clarify", "{}")),
            "multiple_tool_calls",
        ),
        ((_tool_call(None, "{}"),), "invalid_tool_call"),
        ((_tool_call("answer", None),), "invalid_tool_call"),
    ],
    ids=["no-call", "two-calls", "no-name", "no-arguments"],
)
async def test_create_with_tools_treats_a_wrong_call_count_as_repairable(
    monkeypatch: pytest.MonkeyPatch,
    tool_calls: tuple[SimpleNamespace, ...],
    code: str,
) -> None:
    client, _arguments = _tool_client(monkeypatch, choices=[_tool_choice(*tool_calls)])

    with pytest.raises(InvalidGenerationActionError) as raised:
        await _create_with_tools(client)

    assert raised.value.code == code
    assert raised.value.completion == CompletionDiagnostics(finish_reason="tool_calls")


@pytest.mark.anyio
async def test_create_with_tools_treats_a_null_tool_list_as_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    choice = SimpleNamespace(
        finish_reason="stop", message=SimpleNamespace(content="Hi", tool_calls=None)
    )
    client, _arguments = _tool_client(monkeypatch, choices=[choice])

    with pytest.raises(InvalidGenerationActionError) as raised:
        await _create_with_tools(client)

    assert raised.value.code == "missing_tool_call"


@pytest.mark.anyio
async def test_create_with_tools_reports_empty_choices_as_a_provider_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _arguments = _tool_client(monkeypatch, choices=[])

    with pytest.raises(GenerationProviderError) as raised:
        await _create_with_tools(client)

    assert not isinstance(raised.value, InvalidGenerationActionError)
    assert raised.value.code == "empty_choices"


async def _create_tool_or_reply(client: OpenAICompatibleChatClient) -> object:
    return await client.create_tool_or_reply(
        model="platform-model",
        messages=({"role": "user", "content": "Question"},),
        tools=(search_tool(),),
        response_schema={"type": "object"},
        observation_name="model-action",
        temperature=0.0,
        max_tokens=100,
    )


def _reply_choice(content: str | None, *tool_calls: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(
        finish_reason="tool_calls" if tool_calls else "stop",
        message=SimpleNamespace(content=content, tool_calls=list(tool_calls) or None),
    )


@pytest.mark.anyio
async def test_create_tool_or_reply_sends_tools_and_reply_schema_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model may choose, so tool_choice is auto, not required."""
    client, arguments = _tool_client(
        monkeypatch,
        choices=[_reply_choice(None, _tool_call(SEARCH_TOOL_NAME, '{"query":"q"}'))],
    )

    completion = await _create_tool_or_reply(client)

    assert completion == ToolCallCompletion(
        name=SEARCH_TOOL_NAME,
        arguments='{"query":"q"}',
        diagnostics=CompletionDiagnostics(finish_reason="tool_calls"),
    )
    sent = arguments[0]
    assert sent["tools"] == [search_tool()]
    assert sent["tool_choice"] == "auto"
    assert sent["parallel_tool_calls"] is False
    assert sent["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "agent_action",
            "schema": {"type": "object"},
            "strict": True,
        },
    }
    assert sent["name"] == "model-action"
    assert sent["metadata"] == {"operation": "tool_or_reply_selection"}


@pytest.mark.anyio
async def test_create_tool_or_reply_returns_the_reply_when_no_tool_is_called(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _arguments = _tool_client(
        monkeypatch, choices=[_reply_choice('{"kind":"answer"}')]
    )

    completion = await _create_tool_or_reply(client)

    assert completion == StructuredCompletion(
        content='{"kind":"answer"}',
        diagnostics=CompletionDiagnostics(finish_reason="stop"),
    )


@pytest.mark.anyio
async def test_create_tool_or_reply_prefers_a_tool_call_over_stray_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Content next to a tool call can only be stray text, not a second action."""
    client, _arguments = _tool_client(
        monkeypatch,
        choices=[_reply_choice("Let me search.", _tool_call(SEARCH_TOOL_NAME, "{}"))],
    )

    completion = await _create_tool_or_reply(client)

    assert isinstance(completion, ToolCallCompletion)
    assert completion.name == SEARCH_TOOL_NAME


@pytest.mark.anyio
async def test_create_tool_or_reply_treats_an_empty_response_as_empty_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With neither a tool call nor content, it fails as a plain create would."""
    client, _arguments = _tool_client(monkeypatch, choices=[_reply_choice(None)])

    with pytest.raises(GenerationProviderError) as raised:
        await _create_tool_or_reply(client)

    assert not isinstance(raised.value, InvalidGenerationActionError)
    assert raised.value.code == "empty_content"


@pytest.mark.anyio
async def test_create_tool_or_reply_treats_two_tool_calls_as_repairable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _arguments = _tool_client(
        monkeypatch,
        choices=[
            _reply_choice(
                None,
                _tool_call(SEARCH_TOOL_NAME, "{}"),
                _tool_call(SEARCH_TOOL_NAME, "{}"),
            )
        ],
    )

    with pytest.raises(InvalidGenerationActionError) as raised:
        await _create_tool_or_reply(client)

    assert raised.value.code == "multiple_tool_calls"


@pytest.mark.anyio
async def test_create_tool_or_reply_reports_empty_choices_as_a_provider_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _arguments = _tool_client(monkeypatch, choices=[])

    with pytest.raises(GenerationProviderError) as raised:
        await _create_tool_or_reply(client)

    assert raised.value.code == "empty_choices"
