"""Check what the Langfuse OpenAI drop-in records on the multi-agent path.

These tests run the real providers, the real ``langfuse.openai`` drop-in and the
real Langfuse SDK. A mock HTTP transport stands in for the model gateway and an
in-memory exporter stands in for Langfuse, so no network access is needed.
"""

import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from typing import Any, cast
from uuid import uuid4

import httpx2
import pytest
from anyio import CapacityLimiter
from langfuse import Langfuse
from openai import DefaultAsyncHttpxClient
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

import agentic_eval_toyapp.app as app_module
import agentic_eval_toyapp.tracing as tracing_module
from agentic_eval_toyapp.agent import RagAgent, RagSpecialistAdapter
from agentic_eval_toyapp.analysis import (
    OpenAIAnalysisGenerationProvider,
    ReportAnalysisAgent,
)
from agentic_eval_toyapp.config import AppSettings
from agentic_eval_toyapp.coordinator import (
    CoordinatorAgent,
    OpenAICoordinatorGenerationProvider,
)
from agentic_eval_toyapp.models import (
    AgentTurnStatus,
    DocumentMetadata,
    ReportMediaType,
    ReportUploadResponse,
    RetrievedChunk,
    TerminationReason,
)
from agentic_eval_toyapp.multi_agent_tracing import LangfuseCoordinatorTraceRecorder
from agentic_eval_toyapp.providers import (
    OpenAIChatGenerationProvider,
    OpenAICompatibleChatClient,
)
from agentic_eval_toyapp.reports import ExtractedPage, StoredReport
from agentic_eval_toyapp.retrieval import AsyncRetriever
from agentic_eval_toyapp.trace_masking import (
    REPORT_TEXT_PLACEHOLDER,
    build_report_text_mask,
    mask_report_text,
)

_PAGE_ONE = "Revenue increased by 12% in the third quarter."
_PAGE_TWO = "Supplier concentration rose to 62% of spend."
_REPORT_TEXT = f"{_PAGE_ONE}\n{_PAGE_TWO}"
_USAGE = {"prompt_tokens": 1234, "completion_tokens": 56, "total_tokens": 1290}


class _Gateway:
    """Answer chat-completion requests from a fixed script, in order."""

    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self._replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        body = cast(dict[str, Any], json.loads(request.content))
        self.requests.append(body)
        message = self._replies.pop(0)
        finish_reason = "tool_calls" if "tool_calls" in message else "stop"
        return httpx2.Response(
            200,
            json={
                "id": f"chatcmpl-{len(self.requests)}",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {"index": 0, "finish_reason": finish_reason, "message": message}
                ],
                "usage": _USAGE,
            },
        )


def _tool_reply(name: str, arguments: dict[str, object]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }


def _content_reply(content: dict[str, object]) -> dict[str, Any]:
    return {"role": "assistant", "content": json.dumps(content)}


class _Retriever:
    def search(
        self, query: str, *, top_k: int | None = None
    ) -> tuple[RetrievedChunk, ...]:
        del query, top_k
        return (
            RetrievedChunk(
                chunk_id="LEAVE-001#1",
                document_id="LEAVE-001",
                title="Leave Policy",
                text="Employees receive 18 days of annual leave.",
                metadata=DocumentMetadata(
                    topic="leave", effective_date=date(2026, 1, 1)
                ),
                similarity_score=0.91,
            ),
        )


@dataclass
class _Harness:
    agent: CoordinatorAgent
    exporter: InMemorySpanExporter
    gateway: _Gateway

    def spans(self) -> list[ReadableSpan]:
        return list(self.exporter.get_finished_spans())

    def named(self, name: str) -> list[ReadableSpan]:
        return [span for span in self.spans() if span.name == name]

    def parent_name(self, span: ReadableSpan) -> str | None:
        if span.parent is None:
            return None
        by_id = {
            item.context.span_id: item.name for item in self.spans() if item.context
        }
        return by_id[span.parent.span_id]


def _harness(
    replies: list[dict[str, Any]],
    *,
    include_report_text: bool = False,
    max_searches: int = 2,
) -> _Harness:
    """Build the coordinator, both specialists and the real tracing stack."""
    public_key = f"pk-lf-test-{uuid4()}"
    exporter = InMemorySpanExporter()
    # The first client for a public key fixes that project's mask, as in the app.
    langfuse = Langfuse(
        public_key=public_key,
        secret_key="sk-lf-test",
        base_url="https://langfuse.invalid",
        tracer_provider=TracerProvider(),
        span_exporter=exporter,
        mask=build_report_text_mask(include_report_text=include_report_text),
    )
    gateway = _Gateway(replies)
    client = OpenAICompatibleChatClient(
        api_key="test-key",
        base_url="https://gateway.invalid/v1",
        timeout_seconds=5,
        instrument_with_langfuse=True,
        langfuse_public_key=public_key,
        http_client=DefaultAsyncHttpxClient(
            transport=httpx2.MockTransport(gateway.handle)
        ),
    )
    rag = RagAgent(
        provider=OpenAIChatGenerationProvider(
            api_key="test-key",
            base_url="https://gateway.invalid/v1",
            model="rag-model",
            revision="v1",
            temperature=0,
            max_tokens=256,
            timeout_seconds=5,
            client=client,
        ),
        retriever=AsyncRetriever(_Retriever(), CapacityLimiter(1)),
        system_prompt="Answer policy questions.",
        max_searches=max_searches,
    )
    analysis = ReportAnalysisAgent(
        provider=OpenAIAnalysisGenerationProvider(
            model="analysis-model",
            revision="v1",
            temperature=0,
            max_tokens=256,
            client=client,
        ),
        system_prompt="Analyse reports.",
    )
    agent = CoordinatorAgent(
        provider=OpenAICoordinatorGenerationProvider(
            model="coordinator-model",
            revision="v1",
            temperature=0,
            max_tokens=256,
            client=client,
        ),
        system_prompt="Coordinate.",
        rag_specialist=RagSpecialistAdapter(rag),
        analysis_specialist=analysis,
        trace_recorder=LangfuseCoordinatorTraceRecorder(
            public_key=public_key,
            secret_key="sk-lf-test",
            base_url="https://langfuse.invalid",
            environment="test",
            release="test",
            base_metadata={},
            include_report_text=include_report_text,
            client=langfuse,
        ),
    )
    return _Harness(agent=agent, exporter=exporter, gateway=gateway)


@pytest.fixture
def harnesses() -> Iterator[list[_Harness]]:
    """Shut down every harness's SDK client after the test."""
    created: list[_Harness] = []
    yield created
    for harness in created:
        harness.agent.shutdown()


def _attribute(span: ReadableSpan, key: str) -> Any:
    raw = (span.attributes or {}).get(f"langfuse.observation.{key}")
    return json.loads(raw) if isinstance(raw, str) and raw[:1] in "[{" else raw


def _report() -> StoredReport:
    return StoredReport(
        metadata=ReportUploadResponse(
            file_id=uuid4(),
            filename="quarterly.pdf",
            media_type=ReportMediaType.PDF,
            byte_size=2048,
            extracted_text_length=len(_REPORT_TEXT),
            sha256="0" * 64,
            page_count=2,
        ),
        original_bytes=b"%PDF-1.7",
        extracted_text=_REPORT_TEXT,
        pages=(
            ExtractedPage(page_number=1, text=_PAGE_ONE),
            ExtractedPage(page_number=2, text=_PAGE_TWO),
        ),
    )


def _analysis_answer(file_id: str) -> dict[str, object]:
    return {
        "kind": "answer",
        "markdown": "Revenue rose by 12%.",
        "question": None,
        "references": [
            {
                "file_id": file_id,
                "locator_kind": "page",
                "page_number": 1,
                "section": None,
                "excerpt": "Revenue increased by 12%",
            }
        ],
    }


def _rag_turn_replies() -> list[dict[str, Any]]:
    return [
        _tool_reply("route_rag", {"task": "Explain annual leave"}),
        _tool_reply("search_knowledge_base", {"query": "annual leave", "top_k": 3}),
        _content_reply(
            {
                "kind": "answer",
                "question": None,
                "markdown": "Employees receive 18 days. [LEAVE-001#1]",
                "citations": ["LEAVE-001#1"],
            }
        ),
    ]


@pytest.mark.anyio
async def test_coordinator_generation_records_offered_tools_and_tool_call(
    harnesses: list[_Harness],
) -> None:
    harness = _harness(_rag_turn_replies())
    harnesses.append(harness)

    result = await harness.agent.run("How much annual leave?", session_id="s-rag")

    assert result.status is AgentTurnStatus.ANSWERED
    (generation,) = harness.named("coordinator-action")
    assert _attribute(generation, "type") == "generation"
    assert _attribute(generation, "model.name") == "coordinator-model"
    recorded_input = _attribute(generation, "input")
    assert recorded_input["messages"][0] == {"role": "system", "content": "Coordinate."}
    assert recorded_input["messages"][1]["role"] == "user"
    # route_analysis is not offered, because this turn has no report attached.
    assert [tool["function"]["name"] for tool in recorded_input["tools"]] == [
        "answer",
        "clarify",
        "route_rag",
    ]
    output = _attribute(generation, "output")
    assert output["role"] == "assistant"
    assert output["tool_calls"][0]["function"]["name"] == "route_rag"
    assert json.loads(output["tool_calls"][0]["function"]["arguments"]) == {
        "task": "Explain annual leave"
    }
    assert harness.gateway.requests[0]["tool_choice"] == "required"
    assert harness.gateway.requests[0]["parallel_tool_calls"] is False


@pytest.mark.anyio
async def test_generations_nest_under_plain_wrapping_spans(
    harnesses: list[_Harness],
) -> None:
    """METIS credits a generation's tools to the nearest enclosing agent."""
    harness = _harness(_rag_turn_replies())
    harnesses.append(harness)

    await harness.agent.run("How much annual leave?", session_id="s-rag")

    (coordinator,) = harness.named("coordinator-action")
    assert harness.parent_name(coordinator) == "select-route"
    (select_route,) = harness.named("select-route")
    assert _attribute(select_route, "type") == "span"
    assert harness.parent_name(select_route) == "agent-turn"
    model_actions = harness.named("model-action")
    assert len(model_actions) == 2
    for generation in model_actions:
        assert harness.parent_name(generation) == "select-action"
        recorded_input = _attribute(generation, "input")
        assert recorded_input["messages"][0] == {
            "role": "system",
            "content": "Answer policy questions.",
        }
    for span in harness.named("select-action"):
        assert _attribute(span, "type") == "span"
        assert harness.parent_name(span) == "delegate-rag"


@pytest.mark.anyio
async def test_rag_generations_record_search_as_an_offered_tool(
    harnesses: list[_Harness],
) -> None:
    """METIS reads the RAG specialist's options from the tools list on each call."""
    harness = _harness(_rag_turn_replies())
    harnesses.append(harness)

    await harness.agent.run("How much annual leave?", session_id="s-rag")

    search_call, answer_call = harness.named("model-action")
    for generation in (search_call, answer_call):
        recorded_input = _attribute(generation, "input")
        assert [tool["function"]["name"] for tool in recorded_input["tools"]] == [
            "search_knowledge_base"
        ]
    search_output = _attribute(search_call, "output")
    assert search_output["tool_calls"][0]["function"]["name"] == (
        "search_knowledge_base"
    )
    answer_output = _attribute(answer_call, "output")
    assert json.loads(answer_output["content"])["kind"] == "answer"
    assert not answer_output.get("tool_calls")
    rag_requests = harness.gateway.requests[1:]
    assert all(request["tool_choice"] == "auto" for request in rag_requests)
    assert all("response_format" in request for request in rag_requests)
    (search,) = harness.named("search_knowledge_base")
    assert _attribute(search, "type") == "tool"


@pytest.mark.anyio
async def test_rag_generation_offers_no_tools_once_the_search_limit_is_spent(
    harnesses: list[_Harness],
) -> None:
    """The trace shows the menu shrinking, so a judge sees search was unavailable."""
    harness = _harness(_rag_turn_replies(), max_searches=1)
    harnesses.append(harness)

    await harness.agent.run("How much annual leave?", session_id="s-rag")

    search_call, answer_call = harness.named("model-action")
    assert "tools" in _attribute(search_call, "input")
    answer_input = _attribute(answer_call, "input")
    assert isinstance(answer_input, list)
    assert "tools" not in harness.gateway.requests[2]


@pytest.mark.anyio
async def test_every_generation_records_the_gateway_usage_exactly(
    harnesses: list[_Harness],
) -> None:
    """Counts must come from the response, never from Langfuse's estimates."""
    harness = _harness(_rag_turn_replies())
    harnesses.append(harness)

    await harness.agent.run("How much annual leave?", session_id="s-rag")

    generations = [
        span for span in harness.spans() if _attribute(span, "type") == "generation"
    ]
    assert len(generations) == 3
    for generation in generations:
        usage = _attribute(generation, "usage_details")
        assert {key: usage[key] for key in _USAGE} == _USAGE
        assert _attribute(generation, "model.name") in {
            "coordinator-model",
            "rag-model",
        }


@pytest.mark.anyio
async def test_unusable_reply_fails_the_wrapping_span_not_the_generation(
    harnesses: list[_Harness],
) -> None:
    """The API call succeeded, so only the app can mark the reply as unusable."""
    unoffered = _tool_reply("route_analysis", {"task": "x", "file_ids": [str(uuid4())]})
    harness = _harness([unoffered, unoffered])
    harnesses.append(harness)

    result = await harness.agent.run("Summarise", session_id="s-fail")

    assert result.termination_reason is TerminationReason.PROVIDER_ERROR
    spans = harness.named("select-route")
    assert len(spans) == 2
    for span in spans:
        assert _attribute(span, "level") == "ERROR"
        assert _attribute(span, "status_message") == "unavailable_action"
    for generation in harness.named("coordinator-action"):
        assert _attribute(generation, "level") != "ERROR"
        # The rejected reply is still recorded in full on the generation.
        assert _attribute(generation, "output")["tool_calls"]


def _analysis_harness(
    harnesses: list[_Harness], *, include_report_text: bool
) -> tuple[_Harness, StoredReport]:
    report = _report()
    file_id = str(report.metadata.file_id)
    harness = _harness(
        [
            _tool_reply("route_analysis", {"task": "Summarise", "file_ids": [file_id]}),
            _content_reply(_analysis_answer(file_id)),
        ],
        include_report_text=include_report_text,
    )
    harnesses.append(harness)
    return harness, report


@pytest.mark.anyio
async def test_report_text_is_replaced_by_the_placeholder_in_model_inputs(
    harnesses: list[_Harness],
) -> None:
    harness, report = _analysis_harness(harnesses, include_report_text=False)

    result = await harness.agent.run(
        "Summarise this report", session_id="s-mask", reports=(report,)
    )

    assert result.status is AgentTurnStatus.ANSWERED
    # The model did receive the report text; only the trace copy is masked.
    assert _PAGE_ONE in json.dumps(harness.gateway.requests)
    coordinator_input = _attribute(harness.named("coordinator-action")[0], "input")
    context = json.loads(coordinator_input["messages"][1]["content"])
    attachment = context["attachments"][0]
    assert attachment["extracted_text"] == REPORT_TEXT_PLACEHOLDER
    assert [page["text"] for page in attachment["pages"]] == [
        REPORT_TEXT_PLACEHOLDER,
        REPORT_TEXT_PLACEHOLDER,
    ]
    assert attachment["filename"] == "quarterly.pdf"
    assert [page["page_number"] for page in attachment["pages"]] == [1, 2]
    analysis_input = _attribute(harness.named("analyse-report")[0], "input")
    assert analysis_input[0] == {"role": "system", "content": "Analyse reports."}
    blocks = json.loads(analysis_input[1]["content"])["source_blocks"]
    assert [block["text"] for block in blocks] == [
        REPORT_TEXT_PLACEHOLDER,
        REPORT_TEXT_PLACEHOLDER,
    ]
    for span in harness.spans():
        assert _PAGE_ONE not in str(_attribute(span, "input"))
        assert _PAGE_TWO not in str(_attribute(span, "input"))
    # Answers are not masked: the reference quotes its exact excerpt.
    analysis_output = _attribute(harness.named("analyse-report")[0], "output")
    assert "Revenue increased by 12%" in analysis_output["content"]
    (root,) = harness.named("agent-turn")
    assert _attribute(root, "metadata.report_text_exported") is False


@pytest.mark.anyio
async def test_report_text_is_exported_when_the_setting_allows_it(
    harnesses: list[_Harness],
) -> None:
    harness, report = _analysis_harness(harnesses, include_report_text=True)

    await harness.agent.run(
        "Summarise this report", session_id="s-export", reports=(report,)
    )

    coordinator_input = _attribute(harness.named("coordinator-action")[0], "input")
    context = json.loads(coordinator_input["messages"][1]["content"])
    assert context["attachments"][0]["extracted_text"] == _REPORT_TEXT
    analysis_input = _attribute(harness.named("analyse-report")[0], "input")
    assert _PAGE_TWO in analysis_input[1]["content"]
    assert REPORT_TEXT_PLACEHOLDER not in json.dumps(
        [_attribute(span, "input") for span in harness.spans()]
    )


@pytest.mark.parametrize("include_report_text", [False, True])
def test_trace_recorder_installs_the_mask_on_the_client_it_creates(
    monkeypatch: pytest.MonkeyPatch, include_report_text: bool
) -> None:
    """The drop-in reuses this client, so the mask must be set here."""
    captured: list[dict[str, object]] = []

    def fake_langfuse(**values: object) -> object:
        captured.append(values)
        return object()

    monkeypatch.setattr(tracing_module, "Langfuse", fake_langfuse)
    tracing_module.LangfuseTraceRecorder(
        public_key="pk",
        secret_key="sk",
        base_url="https://langfuse.invalid",
        environment="test",
        release="test",
        base_metadata={},
        include_report_text=include_report_text,
    )

    expected = None if include_report_text else mask_report_text
    assert captured[0]["mask"] is expected


class _StubEmbeddings:
    def __init__(self, **values: object) -> None:
        del values


class _StubRetriever(_Retriever):
    def __init__(self, **values: object) -> None:
        del values


class _RecordingRecorder:
    created: list[dict[str, object]] = []

    def __init__(self, **values: object) -> None:
        type(self).created.append(values)

    @property
    def enabled(self) -> bool:
        return True


@pytest.mark.parametrize("include_report_text", [False, True])
def test_coordinator_startup_instruments_the_shared_client_and_logs_redaction(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    include_report_text: bool,
) -> None:
    client_arguments: list[dict[str, object]] = []

    class _RecordingChatClient(OpenAICompatibleChatClient):
        def __init__(self, **values: Any) -> None:
            client_arguments.append(values)
            super().__init__(**values)

    _RecordingRecorder.created = []
    monkeypatch.setattr(
        app_module, "SentenceTransformerEmbeddingProvider", _StubEmbeddings
    )
    monkeypatch.setattr(app_module, "FaissRetriever", _StubRetriever)
    monkeypatch.setattr(app_module, "OpenAICompatibleChatClient", _RecordingChatClient)
    monkeypatch.setattr(
        app_module, "LangfuseCoordinatorTraceRecorder", _RecordingRecorder
    )
    settings = AppSettings.model_validate(
        {
            "generation_provider": "openai",
            "OPENAI_API_KEY": "test-key",
            "OPENAI_BASE_URL": "https://gateway.invalid/v1",
            "langfuse_enabled": True,
            "LANGFUSE_PUBLIC_KEY": "pk-lf-startup",
            "LANGFUSE_SECRET_KEY": "sk-lf-startup",
            "LANGFUSE_BASE_URL": "https://langfuse.invalid",
            "langfuse_include_report_text": include_report_text,
        }
    )

    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        app_module._build_coordinator_agent(  # pyright: ignore[reportPrivateUsage]
            settings, CapacityLimiter(1)
        )

    assert len(client_arguments) == 1
    assert client_arguments[0]["instrument_with_langfuse"] is True
    assert client_arguments[0]["langfuse_public_key"] == "pk-lf-startup"
    assert _RecordingRecorder.created[0]["include_report_text"] is include_report_text
    expected = "exported" if include_report_text else "redacted"
    assert f"event=report_text_policy report_text={expected}" in caplog.text
