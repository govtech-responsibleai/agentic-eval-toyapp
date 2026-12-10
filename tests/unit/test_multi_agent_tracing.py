"""Offline checks for one coordinator-owned, multi-agent Langfuse tree."""

import logging
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from typing import Any, cast
from uuid import uuid4

import pytest
from anyio import CapacityLimiter
from langfuse import Langfuse
from starlette.testclient import TestClient

import agentic_eval_toyapp.multi_agent_tracing as tracing_module
import agentic_eval_toyapp.tracing as base_tracing_module
from agentic_eval_toyapp.agent import RagAgent, RagSpecialistAdapter
from agentic_eval_toyapp.app import create_app
from agentic_eval_toyapp.clock import FixedClock
from agentic_eval_toyapp.config import AppSettings, GenerationProviderKind
from agentic_eval_toyapp.coordinator import (
    CoordinatorAgent,
    ScriptedCoordinatorGenerationProvider,
)
from agentic_eval_toyapp.models import (
    AgentTurnStatus,
    AnswerAction,
    AttachmentMediaType,
    AttachmentUploadResponse,
    DocumentMetadata,
    RetrievedChunk,
    RuleOutcome,
    RuleResult,
    SearchAction,
)
from agentic_eval_toyapp.multi_agent_tracing import LangfuseCoordinatorTraceRecorder
from agentic_eval_toyapp.orchestration_models import (
    CoordinatorAnswerAction,
    CoordinatorAttachment,
    CoordinatorRequest,
    CoordinatorRouteMcReviewAction,
    CoordinatorRouteRagAction,
)
from agentic_eval_toyapp.providers import (
    InvalidGenerationActionError,
    ScriptedGenerationProvider,
)
from agentic_eval_toyapp.reports import StoredReport
from agentic_eval_toyapp.retrieval import AsyncRetriever
from agentic_eval_toyapp.review import (
    MC_REVIEW_PROFILE,
    ReviewAgent,
    ScriptedReviewGenerationProvider,
)
from agentic_eval_toyapp.review_models import ReviewAnswerAction, ReviewHandoffRequest


def _updates() -> list[dict[str, object]]:
    return []


@dataclass
class _Observation:
    name: str
    kind: str
    input: object
    depth: int
    metadata: object | None
    model: str | None
    id: str = ""
    updates: list[dict[str, object]] = field(default_factory=_updates)

    def update(self, **values: object) -> None:
        self.updates.append(values)


class _Client:
    def __init__(self) -> None:
        self.observations: list[_Observation] = []
        self.depth = 0
        self.active: list[_Observation] = []
        self.flushes = 0
        self.shutdowns = 0

    @contextmanager
    def start_as_current_observation(
        self,
        *,
        name: str,
        as_type: str,
        input: object,
        metadata: object | None = None,
        model: str | None = None,
    ) -> Generator[_Observation]:
        observation = _Observation(name, as_type, input, self.depth, metadata, model)
        observation.id = f"{len(self.observations) + 1:016x}"
        self.observations.append(observation)
        self.active.append(observation)
        self.depth += 1
        try:
            yield observation
        finally:
            self.depth -= 1
            self.active.pop()

    def get_current_trace_id(self) -> str | None:
        return "a" * 32 if self.active else None

    def get_current_observation_id(self) -> str | None:
        return self.active[-1].id if self.active else None

    def flush(self) -> None:
        self.flushes += 1

    def shutdown(self) -> None:
        self.shutdowns += 1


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


def _report() -> StoredReport:
    text = "# Findings\nRevenue increased by 12%."
    return StoredReport(
        metadata=AttachmentUploadResponse(
            file_id=uuid4(),
            filename="findings.md",
            media_type=AttachmentMediaType.MARKDOWN,
            byte_size=len(text.encode()),
            extracted_text_length=len(text),
            sha256="0" * 64,
        ),
        original_bytes=text.encode(),
        extracted_text=text,
    )


def _recorder(client: _Client) -> LangfuseCoordinatorTraceRecorder:
    return LangfuseCoordinatorTraceRecorder(
        public_key="public",
        secret_key="secret",
        base_url="https://langfuse.example",
        environment="test",
        release="0.1.0",
        base_metadata={"corpus_sha256": "a" * 64},
        client=cast(Langfuse, client),
    )


@pytest.fixture(autouse=True)
def _fake_propagation(
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[list[dict[str, object]]]:
    calls: list[dict[str, object]] = []

    @contextmanager
    def record(**values: object) -> Generator[None]:
        calls.append(values)
        yield

    monkeypatch.setattr(tracing_module, "propagate_attributes", record)
    yield calls


def _shape(client: _Client) -> list[tuple[str, str, int]]:
    return [(item.name, item.kind, item.depth) for item in client.observations]


def _updated(observation: _Observation, key: str) -> list[object]:
    return [update[key] for update in observation.updates if key in update]


def _span_input(observation: _Observation) -> dict[str, Any]:
    """Return a wrapping span's input, which must never hold message text."""
    assert observation.kind == "span"
    assert observation.model is None
    span_input = cast(dict[str, Any], observation.input)
    assert "messages" not in span_input
    return span_input


@pytest.mark.anyio
async def test_direct_answer_has_one_output_bearing_root_and_no_delegation(
    _fake_propagation: list[dict[str, object]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _Client()
    agent = CoordinatorAgent(
        provider=ScriptedCoordinatorGenerationProvider(
            (CoordinatorAnswerAction(markdown="Hello."),)
        ),
        system_prompt="Coordinate.",
        trace_recorder=_recorder(client),
    )

    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        result = await agent.run("Hello", session_id="session-123")

    assert result.status is AgentTurnStatus.ANSWERED
    assert _shape(client) == [
        ("agent-turn", "agent", 0),
        ("inspect-input", "span", 1),
        ("select-route", "span", 1),
    ]
    assert _updated(client.observations[0], "output") == ["Hello."]
    assert _span_input(client.observations[2]) == {
        "available_actions": ["answer", "clarify", "route_rag"],
        "attachment_count": 0,
        "history_message_count": 0,
        "model_call_number": 1,
    }
    assert _fake_propagation[0]["session_id"] == "session-123"
    assert client.flushes == 1
    assert "event=started" in caplog.text
    assert "name=inspect-input" in caplog.text
    assert "event=flush_attempted" in caplog.text
    assert "trace_id=" + "a" * 32 in caplog.text


def test_upload_only_does_not_create_a_root_and_message_does() -> None:
    client = _Client()
    agent = CoordinatorAgent(
        provider=ScriptedCoordinatorGenerationProvider(
            (CoordinatorAnswerAction(markdown="Received."),)
        ),
        system_prompt="Coordinate.",
        trace_recorder=_recorder(client),
    )
    application = create_app(
        AppSettings(
            generation_provider=GenerationProviderKind.DETERMINISTIC,
            langfuse_enabled=False,
        ),
        agent=agent,
    )

    with TestClient(application) as api:
        session = api.post("/api/v1/sessions")
        session_id = session.json()["session_id"]
        upload = api.post(
            f"/api/v1/sessions/{session_id}/files",
            files={
                "file": ("findings.md", b"# Findings\nRevenue rose.", "text/markdown")
            },
        )
        assert upload.status_code == 201
        assert client.observations == []

        response = api.post(
            f"/api/v1/sessions/{session_id}/messages",
            json={
                "message": "Acknowledge this report",
                "file_ids": [upload.json()["file_id"]],
            },
        )
        assert response.status_code == 200

    assert [item.name for item in client.observations].count("agent-turn") == 1
    assert client.flushes == 1


@pytest.mark.anyio
async def test_failed_provider_attempt_is_a_classified_span_not_a_second_root() -> None:
    class _RepairingProvider:
        model_id = "scripted-model"
        revision = "v1"

        def __init__(self) -> None:
            self.calls = 0

        async def generate_action(
            self, request: CoordinatorRequest
        ) -> CoordinatorAnswerAction:
            del request
            self.calls += 1
            if self.calls == 1:
                raise InvalidGenerationActionError("private malformed output")
            return CoordinatorAnswerAction(markdown="Recovered.")

    client = _Client()
    agent = CoordinatorAgent(
        provider=_RepairingProvider(),
        system_prompt="Coordinate.",
        trace_recorder=_recorder(client),
    )

    result = await agent.run("Hello", session_id="session-repair")

    assert result.status is AgentTurnStatus.ANSWERED
    assert [item.name for item in client.observations].count("agent-turn") == 1
    actions = [item for item in client.observations if item.name == "select-route"]
    assert len(actions) == 2
    assert all(action.kind == "span" for action in actions)
    assert _updated(actions[0], "output") == [{"error_code": "provider_error"}]
    assert _updated(actions[0], "level") == ["ERROR"]
    assert (
        cast(dict[str, object], _updated(actions[1], "output")[0])["kind"] == "answer"
    )
    assert "private malformed output" not in str(client.observations)


@pytest.mark.anyio
async def test_rag_route_has_one_nested_specialist_and_search_tool() -> None:
    client = _Client()
    rag = RagAgent(
        provider=ScriptedGenerationProvider(
            (
                SearchAction(query="annual leave", top_k=3),
                AnswerAction(
                    markdown="Employees receive 18 days. [LEAVE-001#1]",
                    citations=("LEAVE-001#1",),
                ),
            )
        ),
        retriever=AsyncRetriever(_Retriever(), CapacityLimiter(1)),
        system_prompt="Answer policy questions.",
    )
    agent = CoordinatorAgent(
        provider=ScriptedCoordinatorGenerationProvider(
            (CoordinatorRouteRagAction(task="Explain annual leave"),)
        ),
        system_prompt="Coordinate.",
        rag_specialist=RagSpecialistAdapter(rag),
        trace_recorder=_recorder(client),
    )

    result = await agent.run("How much annual leave?", session_id="session-rag")

    assert result.status is AgentTurnStatus.ANSWERED
    assert _shape(client) == [
        ("agent-turn", "agent", 0),
        ("inspect-input", "span", 1),
        ("select-route", "span", 1),
        ("delegate-rag", "agent", 1),
        ("select-action", "span", 2),
        ("search_knowledge_base", "tool", 2),
        ("select-action", "span", 2),
        ("validate_answer", "evaluator", 2),
        ("return-response", "span", 1),
    ]
    assert _updated(client.observations[0], "output") == [result.message]
    assert _updated(client.observations[3], "output") == [result.message]
    for observation in (
        item for item in client.observations if item.name == "select-action"
    ):
        assert _span_input(observation)["user_message"] == "Explain annual leave"


@pytest.mark.anyio
async def test_mc_review_route_nests_the_review_under_one_delegation() -> None:
    client = _Client()
    report = _report()
    reviewer = ReviewAgent(
        profile=MC_REVIEW_PROFILE,
        provider=ScriptedReviewGenerationProvider(
            (
                SearchAction(query="MC rules", top_k=1),
                ReviewAnswerAction(
                    kind="answer",
                    markdown="Named doctor. [LEAVE-001#1]",
                    citations=("LEAVE-001#1",),
                    rule_results=(
                        RuleResult(rule="LEAVE-001#1", outcome=RuleOutcome.MET),
                    ),
                ),
            )
        ),
        retriever=AsyncRetriever(_Retriever(), CapacityLimiter(1)),
        clock=FixedClock(date(2026, 3, 10)),
        system_prompt="Review.",
    )
    agent = CoordinatorAgent(
        provider=ScriptedCoordinatorGenerationProvider(
            (
                CoordinatorRouteMcReviewAction(
                    task="Check this MC",
                    file_ids=(report.metadata.file_id,),
                ),
            )
        ),
        system_prompt="Coordinate.",
        mc_review_specialist=reviewer,
        trace_recorder=_recorder(client),
    )

    result = await agent.run(
        "Check this MC", session_id="session-review", reports=(report,)
    )

    assert result.status is AgentTurnStatus.ANSWERED
    assert result.rule_results == (
        RuleResult(rule="LEAVE-001#1", outcome=RuleOutcome.MET),
    )
    assert _shape(client) == [
        ("agent-turn", "agent", 0),
        ("inspect-input", "span", 1),
        ("select-route", "span", 1),
        ("delegate-mc-review", "agent", 1),
        ("inspect-content", "span", 2),
        ("select-review", "span", 2),
        ("search_knowledge_base", "tool", 2),
        ("select-review", "span", 2),
        ("validate-review", "evaluator", 2),
        ("return-response", "span", 1),
    ]
    assert _span_input(client.observations[2])["available_actions"] == [
        "answer",
        "clarify",
        "route_rag",
        "route_mc_review",
        "route_expense_review",
    ]
    # Traces are never redacted, so the delegation carries the full MC text.
    delegate_input = cast(dict[str, Any], client.observations[3].input)
    assert delegate_input["attachments"][0]["text"] == report.extracted_text
    assert _updated(client.observations[3], "output") == [result.message]


def test_coordinator_trace_recorder_creates_its_client_without_a_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The coordinator recorder builds its client through the base recorder."""
    captured: list[dict[str, object]] = []

    def fake_langfuse(**values: object) -> object:
        captured.append(values)
        return object()

    monkeypatch.setattr(base_tracing_module, "Langfuse", fake_langfuse)
    LangfuseCoordinatorTraceRecorder(
        public_key="pk",
        secret_key="sk",
        base_url="https://langfuse.invalid",
        environment="test",
        release="test",
        base_metadata={},
    )

    assert len(captured) == 1
    assert "mask" not in captured[0]


def _review_attachment() -> CoordinatorAttachment:
    return CoordinatorAttachment(
        file_id=uuid4(),
        filename="mc.md",
        media_type=AttachmentMediaType.MARKDOWN,
        byte_size=60,
        extracted_text="# Medical Certificate\nDr Tan Wei\nUnfit for duty on 9 March",
    )


def _tool_shape(observation: _Observation) -> tuple[str, str, list[str], list[str]]:
    return (
        observation.name,
        observation.kind,
        sorted(cast(dict[str, object], observation.input)),
        sorted(key for update in observation.updates for key in update),
    )


@pytest.mark.anyio
async def test_review_trace_records_search_like_rag() -> None:
    client = _Client()
    results = _Retriever().search("annual leave")

    async with _recorder(client).start_turn(
        session_id="session-review", user_message="Check", history_message_count=0
    ) as trace:
        with trace.delegate_rag("Explain leave") as rag_trace:
            rag_trace.record_search(query="annual leave", top_k=3, results=results)
        with trace.delegate_review(
            MC_REVIEW_PROFILE, "Check my MC", (_review_attachment(),)
        ) as review:
            review.record_search(query="annual leave", top_k=3, results=results)
            review.record_search(
                query="annual leave",
                top_k=3,
                results=None,
                error_code="retrieval_error",
            )

    rag_search, review_search, review_failure = (
        item for item in client.observations if item.name == "search_knowledge_base"
    )
    assert _tool_shape(review_search) == _tool_shape(rag_search)
    assert review_search.input == rag_search.input
    assert review_search.updates == rag_search.updates
    assert review_search.depth == rag_search.depth
    assert _updated(review_failure, "output") == [{"error_code": "retrieval_error"}]
    assert _updated(review_failure, "level") == ["ERROR"]


@pytest.mark.anyio
async def test_delegate_review_records_full_attachment_text() -> None:
    client = _Client()
    attachment = _review_attachment()
    agent = ReviewAgent(
        profile=MC_REVIEW_PROFILE,
        provider=ScriptedReviewGenerationProvider(
            (
                SearchAction(query="MC rules", top_k=1),
                ReviewAnswerAction(
                    kind="answer",
                    markdown="Named doctor. [LEAVE-001#1]",
                    citations=("LEAVE-001#1",),
                    rule_results=(
                        RuleResult(rule="LEAVE-001#1", outcome=RuleOutcome.MET),
                    ),
                ),
            )
        ),
        retriever=AsyncRetriever(_Retriever(), CapacityLimiter(1)),
        clock=FixedClock(date(2026, 3, 10)),
        system_prompt="Review.",
    )

    async with _recorder(client).start_turn(
        session_id="session-review", user_message="Check", history_message_count=0
    ) as trace:
        with trace.delegate_review(
            MC_REVIEW_PROFILE, "Check my MC", (attachment,)
        ) as review:
            result = await agent.run(
                ReviewHandoffRequest(task="Check my MC", attachments=(attachment,))
            )
            review.complete(result)

    assert result.status is AgentTurnStatus.ANSWERED
    assert _shape(client) == [
        ("agent-turn", "agent", 0),
        ("delegate-mc-review", "agent", 1),
        ("inspect-content", "span", 2),
        ("select-review", "span", 2),
        ("search_knowledge_base", "tool", 2),
        ("select-review", "span", 2),
        ("validate-review", "evaluator", 2),
    ]
    delegate = client.observations[1]
    delegate_input = cast(dict[str, Any], delegate.input)
    assert delegate_input["task"] == "Check my MC"
    assert delegate_input["attachments"][0]["text"] == attachment.extracted_text
    assert delegate_input["attachments"][0]["filename"] == "mc.md"
    assert _updated(delegate, "output") == [result.message]
    for observation in client.observations[3], client.observations[5]:
        span_input = _span_input(observation)
        assert span_input["review_date"] == "2026-03-10"
    validation = client.observations[6]
    validation_input = cast(dict[str, Any], validation.input)
    assert validation_input["rule_results"] == [
        {"rule": "LEAVE-001#1", "outcome": "met", "evidence": None}
    ]
