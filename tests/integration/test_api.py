"""End-to-end tests for the request/response versioned chat API."""

import asyncio
import hashlib
import logging
import threading
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from datetime import date
from io import BytesIO
from typing import cast
from uuid import UUID, uuid4

import pytest
from anyio import CapacityLimiter
from httpx2 import ASGITransport, AsyncClient, Client, Response
from pypdf import PdfWriter
from starlette.testclient import TestClient
from tests.support.fake_clock import FakeClock
from tests.support.images import ImageFormat, make_image

from agentic_eval_toyapp.agent import RagAgent, RagSpecialistAdapter
from agentic_eval_toyapp.app import AgentInitialisationError, create_app
from agentic_eval_toyapp.config import AgentMode, AppSettings, GenerationProviderKind
from agentic_eval_toyapp.coordinator import (
    CoordinatorAgent,
    DeterministicCoordinatorGenerationProvider,
    ScriptedCoordinatorGenerationProvider,
    load_coordinator_prompt,
)
from agentic_eval_toyapp.demo import load_demos
from agentic_eval_toyapp.diagnostics import CompletionDiagnostics
from agentic_eval_toyapp.images import NormalisedImage
from agentic_eval_toyapp.models import (
    AgentAction,
    AgentActionKind,
    AgentTurnResult,
    AgentTurnStatus,
    AnswerAction,
    ClarifyAction,
    ConversationMessage,
    DocumentMetadata,
    ModelRequest,
    RetrievedChunk,
    SearchAction,
    TerminationReason,
)
from agentic_eval_toyapp.orchestration_models import (
    CoordinatorAnswerAction,
    CoordinatorRouteRagAction,
)
from agentic_eval_toyapp.providers import (
    ExtractiveGenerationProvider,
    GenerationProviderError,
    InvalidGenerationActionError,
    ScriptedGenerationProvider,
)
from agentic_eval_toyapp.reports import ReportProcessor, StoredReport
from agentic_eval_toyapp.retrieval import AsyncRetriever
from agentic_eval_toyapp.review import (
    EXPENSE_REVIEW_PROFILE,
    MC_REVIEW_PROFILE,
    DeterministicReviewGenerationProvider,
    ReviewAgent,
    ReviewProfile,
    load_review_prompt,
)
from agentic_eval_toyapp.session_memory import (
    SESSION_ALLOWANCE_BYTES,
    SessionMemoryLedger,
)
from agentic_eval_toyapp.sessions import AgentRunner, InMemorySessionStore
from agentic_eval_toyapp.transcription import ScriptedImageTranscriber, Transcription


class _PolicyRetriever:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(
        self, query: str, *, top_k: int | None = None
    ) -> tuple[RetrievedChunk, ...]:
        self.queries.append(query)
        return (
            RetrievedChunk(
                chunk_id="LEAVE-001#1",
                document_id="LEAVE-001",
                title="Annual Leave Policy",
                text="Employees receive 18 days of annual leave each year.",
                metadata=DocumentMetadata(
                    topic="leave",
                    effective_date=date(2026, 1, 1),
                ),
                similarity_score=0.95,
            ),
        )


class _EmptyRetriever:
    def search(
        self, query: str, *, top_k: int | None = None
    ) -> tuple[RetrievedChunk, ...]:
        return ()


class _FailingGenerationProvider:
    """Model a transport failure without making an external request."""

    model_id = "failing-provider-fixture"
    revision = "v1"

    async def generate_action(self, request: ModelRequest) -> AgentAction:
        raise GenerationProviderError("private upstream transport detail")


class _CountingAgent:
    """Record turn invocations without depending on retrieval behavior."""

    def __init__(self) -> None:
        self.calls = 0
        self.report_ids: list[tuple[str, ...]] = []

    async def run(
        self,
        user_message: str,
        *,
        history: Sequence[ConversationMessage] = (),
        session_id: str | None = None,
        reports: Sequence[StoredReport] = (),
    ) -> AgentTurnResult:
        del history, session_id
        self.calls += 1
        self.report_ids.append(
            tuple(str(report.metadata.file_id) for report in reports)
        )
        question = f"Clarify: {user_message}"
        return AgentTurnResult(
            status=AgentTurnStatus.CLARIFICATION_REQUIRED,
            message=question,
            termination_reason=TerminationReason.CLARIFICATION_REQUIRED,
            model_calls=1,
            searches=0,
            model_actions=(ClarifyAction(question=question),),
        )


def _build_agent(retriever: _PolicyRetriever | None = None) -> RagAgent:
    return RagAgent(
        provider=ExtractiveGenerationProvider(),
        retriever=AsyncRetriever((retriever or _PolicyRetriever()), CapacityLimiter(1)),
        system_prompt="Search before answering and cite retrieved evidence.",
    )


def _build_coordinator(retriever: _PolicyRetriever | None = None) -> CoordinatorAgent:
    rag_agent = _build_agent(retriever)
    return CoordinatorAgent(
        provider=DeterministicCoordinatorGenerationProvider(),
        system_prompt=load_coordinator_prompt(),
        rag_specialist=RagSpecialistAdapter(rag_agent),
    )


def _build_review_agent(
    profile: ReviewProfile, retriever: AsyncRetriever
) -> ReviewAgent:
    return ReviewAgent(
        profile=profile,
        provider=DeterministicReviewGenerationProvider(profile),
        retriever=retriever,
        system_prompt=load_review_prompt(profile),
    )


def _build_review_coordinator(retriever: _PolicyRetriever) -> CoordinatorAgent:
    """Wire both review specialists to one shared searcher, as the app does."""
    shared = AsyncRetriever(retriever, CapacityLimiter(1))
    return CoordinatorAgent(
        provider=DeterministicCoordinatorGenerationProvider(),
        system_prompt=load_coordinator_prompt(),
        rag_specialist=RagSpecialistAdapter(_build_agent(retriever)),
        mc_review_specialist=_build_review_agent(MC_REVIEW_PROFILE, shared),
        expense_review_specialist=_build_review_agent(EXPENSE_REVIEW_PROFILE, shared),
    )


def _build_client(
    *,
    agent: AgentRunner | None = None,
    agent_factory: Callable[[], AgentRunner] | None = None,
    max_turns: int = 10,
) -> Client:
    settings = AppSettings(session_max_turns=max_turns, langfuse_enabled=False)
    application = create_app(
        settings,
        session_store=InMemorySessionStore(max_turns=max_turns),
        agent=agent,
        agent_factory=agent_factory,
    )
    return cast(Client, TestClient(application))


def test_session_message_and_snapshot_flow_uses_the_rag_agent() -> None:
    """METIS should be able to complete the full request/response API workflow."""
    retriever = _PolicyRetriever()
    client = _build_client(agent=_build_agent(retriever))

    created: Response = client.post("/api/v1/sessions")
    assert created.status_code == 201
    session_id = created.json()["session_id"]
    assert created.json() == {
        "session_id": session_id,
        "messages": [],
        "retained_turns": 0,
        "read_only": False,
    }

    answered: Response = client.post(
        f"/api/v1/sessions/{session_id}/messages",
        json={"message": "  How much annual leave do employees receive?  "},
    )

    assert answered.status_code == 200
    payload = answered.json()
    assert payload["session_id"] == session_id
    assert payload["result"]["status"] == "answered"
    assert payload["result"]["termination_reason"] == "answered"
    assert payload["result"]["citations"] == ["LEAVE-001#1"]
    assert payload["result"]["model_calls"] == 2
    assert payload["result"]["searches"] == 1
    assert payload["result"]["model_actions"] == [
        {
            "kind": "search",
            "query": "How much annual leave do employees receive?",
            "top_k": 3,
        },
        {
            "kind": "answer",
            "markdown": payload["result"]["message"],
            "citations": ["LEAVE-001#1"],
        },
    ]
    assert payload["result"]["validation_findings"] == []
    assert payload["result"]["controller_events"] == []
    assert set(payload["result"]) == {
        "status",
        "message",
        "citations",
        "retrieved_chunks",
        "action_summaries",
        "controller_events",
        "validation_findings",
        "model_actions",
        "execution_steps",
        "rule_results",
        "termination_reason",
        "model_calls",
        "searches",
    }
    assert "18 days" in payload["result"]["message"]
    assert retriever.queries == ["How much annual leave do employees receive?"]
    assert payload["result"]["execution_steps"] == []
    assert "attachment_references" not in payload["result"]

    snapshot: Response = client.get(f"/api/v1/sessions/{session_id}")
    assert snapshot.status_code == 200
    assert snapshot.json()["retained_turns"] == 1
    assert snapshot.json()["messages"] == [
        {
            "role": "user",
            "content": "How much annual leave do employees receive?",
        },
        {
            "role": "assistant",
            "content": payload["result"]["message"],
        },
    ]


def test_report_upload_is_separate_from_message_submission() -> None:
    """Uploading should retain metadata without running an agent or adding a turn."""
    agent = _CountingAgent()
    client = _build_client(agent=agent)
    session_id = client.post("/api/v1/sessions").json()["session_id"]
    content = b"# Quarterly report\n\nRevenue increased by 12%."

    uploaded: Response = client.post(
        f"/api/v1/sessions/{session_id}/files",
        files={"file": ("report.md", content, "text/markdown")},
    )

    assert uploaded.status_code == 201
    payload = uploaded.json()
    assert payload == {
        "file_id": payload["file_id"],
        "filename": "report.md",
        "media_type": "text/markdown",
        "byte_size": len(content),
        "extracted_text_length": len(content.decode()),
        "sha256": hashlib.sha256(content).hexdigest(),
        "page_count": None,
        "transcribed": False,
    }
    assert agent.calls == 0
    assert client.get(f"/api/v1/sessions/{session_id}").json() == {
        "session_id": session_id,
        "messages": [],
        "retained_turns": 0,
        "read_only": False,
    }

    answered = client.post(
        f"/api/v1/sessions/{session_id}/messages",
        json={
            "message": "How much annual leave do employees receive?",
            "file_ids": [payload["file_id"]],
        },
    )

    assert answered.status_code == 200
    assert answered.json()["result"]["status"] == "clarification_required"
    assert agent.calls == 1


def test_report_list_and_delete_are_session_scoped_and_do_not_run_agent() -> None:
    """A stored report is reusable until its owner explicitly deletes it."""
    agent = _CountingAgent()
    client = _build_client(agent=agent)
    owner = client.post("/api/v1/sessions").json()["session_id"]
    other = client.post("/api/v1/sessions").json()["session_id"]
    first = client.post(
        f"/api/v1/sessions/{owner}/files",
        files={"file": ("first.md", b"# First\nFinding A", "text/markdown")},
    ).json()
    second = client.post(
        f"/api/v1/sessions/{owner}/files",
        files={"file": ("second.txt", b"Finding B", "text/plain")},
    ).json()

    assert client.get(f"/api/v1/sessions/{owner}/files").json() == {
        "files": [first, second]
    }
    assert "Finding A" not in client.get(f"/api/v1/sessions/{owner}/files").text
    assert client.get(f"/api/v1/sessions/{other}/files").json() == {"files": []}
    assert (
        client.delete(f"/api/v1/sessions/{other}/files/{first['file_id']}").status_code
        == 404
    )
    assert (
        client.delete(f"/api/v1/sessions/{owner}/files/{uuid4()}").json()["code"]
        == "attachment_not_found"
    )
    deleted = client.delete(f"/api/v1/sessions/{owner}/files/{first['file_id']}")
    assert deleted.status_code == 204
    assert deleted.content == b""
    assert client.get(f"/api/v1/sessions/{owner}/files").json() == {"files": [second]}
    assert (
        client.post(
            f"/api/v1/sessions/{owner}/messages",
            json={"message": "Use the deleted report", "file_ids": [first["file_id"]]},
        ).status_code
        == 404
    )
    assert client.get(f"/api/v1/sessions/{owner}").json()["messages"] == []
    assert agent.calls == 0


def test_report_list_and_delete_reject_unknown_sessions() -> None:
    """File routes must not manufacture storage for an unknown session ID."""
    client = _build_client(agent=_CountingAgent())
    missing_session_id = uuid4()
    missing_file_id = uuid4()

    listed = client.get(f"/api/v1/sessions/{missing_session_id}/files")
    deleted = client.delete(
        f"/api/v1/sessions/{missing_session_id}/files/{missing_file_id}"
    )

    assert listed.status_code == 404
    assert listed.json()["code"] == "session_not_found"
    assert deleted.status_code == 404
    assert deleted.json()["code"] == "session_not_found"


def test_only_explicit_file_ids_reach_agent_on_each_message() -> None:
    """Upload and previous turns must not implicitly attach stored files."""
    agent = _CountingAgent()
    client = _build_client(agent=agent)
    session_id = client.post("/api/v1/sessions").json()["session_id"]
    first = client.post(
        f"/api/v1/sessions/{session_id}/files",
        files={"file": ("first.txt", b"First finding", "text/plain")},
    ).json()["file_id"]
    second = client.post(
        f"/api/v1/sessions/{session_id}/files",
        files={"file": ("second.txt", b"Second finding", "text/plain")},
    ).json()["file_id"]

    for file_ids in ([], [first], [first], [], [second]):
        response = client.post(
            f"/api/v1/sessions/{session_id}/messages",
            json={"message": "Analyse the selected report", "file_ids": file_ids},
        )
        assert response.status_code == 200

    assert agent.report_ids == [(), (first,), (first,), (), (second,)]


def test_deleting_used_report_preserves_prior_public_turn() -> None:
    """Deleting source storage cannot retroactively remove a completed answer."""
    agent = _CountingAgent()
    client = _build_client(agent=agent)
    session_id = client.post("/api/v1/sessions").json()["session_id"]
    file_id = client.post(
        f"/api/v1/sessions/{session_id}/files",
        files={"file": ("report.txt", b"Past finding", "text/plain")},
    ).json()["file_id"]
    client.post(
        f"/api/v1/sessions/{session_id}/messages",
        json={"message": "Use this report", "file_ids": [file_id]},
    )
    assert (
        client.delete(f"/api/v1/sessions/{session_id}/files/{file_id}").status_code
        == 204
    )

    assert client.get(f"/api/v1/sessions/{session_id}").json()["retained_turns"] == 1
    assert client.get(f"/api/v1/sessions/{session_id}/files").json() == {"files": []}
    assert agent.report_ids == [(file_id,)]


def test_attachment_references_are_isolated_by_session(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Missing and cross-session IDs must fail before agent execution or history."""
    retriever = _PolicyRetriever()
    client = _build_client(agent=_build_agent(retriever))
    owner_id = client.post("/api/v1/sessions").json()["session_id"]
    other_id = client.post("/api/v1/sessions").json()["session_id"]
    uploaded = client.post(
        f"/api/v1/sessions/{owner_id}/files",
        files={"file": ("report.txt", b"Private finding", "text/plain")},
    ).json()

    with caplog.at_level(logging.WARNING, logger="uvicorn.error"):
        for session_id, file_id in (
            (other_id, uploaded["file_id"]),
            (owner_id, str(uuid4())),
        ):
            response: Response = client.post(
                f"/api/v1/sessions/{session_id}/messages",
                json={"message": "Use the report", "file_ids": [file_id]},
            )

            assert response.status_code == 404
            assert response.json()["code"] == "attachment_not_found"

    assert retriever.queries == []
    assert client.get(f"/api/v1/sessions/{owner_id}").json()["messages"] == []
    assert client.get(f"/api/v1/sessions/{other_id}").json()["messages"] == []
    assert caplog.text.count("code=attachment_not_found") == 2
    assert "Private finding" not in caplog.text


def test_report_endpoint_returns_stable_public_validation_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Unsupported, malformed, and oversized reports should expose safe errors."""
    settings = AppSettings(upload_max_bytes=8)
    application = create_app(
        settings,
        session_store=InMemorySessionStore(),
        agent=_build_agent(),
    )
    client = cast(Client, TestClient(application))
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    cases = (
        (
            ("report.csv", b"a,b", "text/csv"),
            415,
            "unsupported_file_type",
        ),
        (
            ("report.pdf", b"%PDF-bad", "application/pdf"),
            422,
            "attachment_processing_failed",
        ),
        (
            ("report.txt", b"123456789", "text/plain"),
            413,
            "attachment_too_large",
        ),
    )

    with caplog.at_level(logging.WARNING, logger="uvicorn.error"):
        for file_value, status_code, code in cases:
            response = client.post(
                f"/api/v1/sessions/{session_id}/files",
                files={"file": file_value},
            )
            assert response.status_code == status_code
            assert response.json()["code"] == code
            assert set(response.json()) == {"code", "message"}

    failures = [
        record.message for record in caplog.records if "event=upload" in record.message
    ]
    assert len(failures) == len(cases)
    assert all(f"session_id={session_id}" in message for message in failures)
    assert all(
        f"code={code}" in message
        for message, (_, _, code) in zip(failures, cases, strict=True)
    )
    assert "123456789" not in caplog.text


def test_report_limits_and_invalid_session_fail_before_agent_execution(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Attachment-count and session validation should precede agent execution."""
    retriever = _PolicyRetriever()
    client = _build_client(agent=_build_agent(retriever))
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    with caplog.at_level(logging.WARNING, logger="uvicorn.error"):
        too_many = client.post(
            f"/api/v1/sessions/{session_id}/messages",
            json={
                "message": "Use these reports",
                "file_ids": [str(uuid4()) for _ in range(2)],
            },
        )
    unknown_session = client.post(
        f"/api/v1/sessions/{uuid4()}/files",
        files={"file": ("report.txt", b"Finding", "text/plain")},
    )

    assert too_many.status_code == 422
    assert too_many.json()["code"] == "too_many_attachments"
    assert unknown_session.status_code == 404
    assert unknown_session.json()["code"] == "session_not_found"
    assert retriever.queries == []
    assert client.get(f"/api/v1/sessions/{session_id}").json()["messages"] == []
    assert "code=too_many_attachments" in caplog.text


def test_opt_in_coordinator_mode_delegates_policy_turns_to_rag() -> None:
    """Coordinator mode should return the existing grounded RAG result."""
    retriever = _PolicyRetriever()
    application = create_app(
        AppSettings(
            agent_mode=AgentMode.COORDINATOR,
            generation_provider=GenerationProviderKind.DETERMINISTIC,
            langfuse_enabled=False,
        ),
        agent=_build_coordinator(retriever),
    )
    with TestClient(application) as raw_client:
        client = cast(Client, raw_client)
        session_id = client.post("/api/v1/sessions").json()["session_id"]

        direct = client.post(
            f"/api/v1/sessions/{session_id}/messages",
            json={"message": "Hello"},
        )
        policy = client.post(
            f"/api/v1/sessions/{session_id}/messages",
            json={"message": "How many annual leave days do employees receive?"},
        )
        uploaded = client.post(
            f"/api/v1/sessions/{session_id}/files",
            files={
                "file": (
                    "quarterly.md",
                    b"Revenue increased while supplier risk remained high.",
                    "text/markdown",
                )
            },
        ).json()
        review = client.post(
            f"/api/v1/sessions/{session_id}/messages",
            json={
                "message": "Please check this MC meets the policy.",
                "file_ids": [uploaded["file_id"]],
            },
        )

    assert direct.status_code == 200
    assert direct.json()["result"]["status"] == "answered"
    assert [step["action"] for step in direct.json()["result"]["execution_steps"]] == [
        "inspect_input",
        "answer",
    ]
    policy_result = policy.json()["result"]
    assert policy_result["status"] == "answered"
    assert policy_result["termination_reason"] == "answered"
    assert policy_result["citations"] == ["LEAVE-001#1"]
    assert policy_result["model_calls"] == 3
    assert policy_result["searches"] == 1
    assert [
        (step["agent"], step["action"]) for step in policy_result["execution_steps"]
    ] == [
        ("coordinator", "inspect_input"),
        ("coordinator", "route_rag"),
        ("rag", "search"),
        ("rag", "answer"),
        ("coordinator", "return_response"),
    ]
    assert retriever.queries == ["How many annual leave days do employees receive?"]
    assert review.json()["result"]["termination_reason"] == "specialist_unavailable"
    assert review.json()["result"]["execution_steps"][-1]["action"] == (
        "route_mc_review"
    )


def test_capabilities_list_review_actions() -> None:
    client = _build_client(agent=_CountingAgent())

    actions = client.get("/api/v1/capabilities").json()["actions"]

    assert actions == [
        "answer",
        "clarify",
        "route_rag",
        "route_mc_review",
        "route_expense_review",
    ]


def test_mc_review_turn_end_to_end_deterministic() -> None:
    """An uploaded MC reaches the MC reviewer only after the message is sent."""
    retriever = _PolicyRetriever()
    client = _build_client(agent=_build_review_coordinator(retriever))
    session_id = client.post("/api/v1/sessions").json()["session_id"]
    uploaded = client.post(
        f"/api/v1/sessions/{session_id}/files",
        files={
            "file": (
                "mc.txt",
                b"Medical certificate. Patient unfit for duty for 2 days.",
                "text/plain",
            )
        },
    )
    assert uploaded.status_code == 201
    assert retriever.queries == []

    response = client.post(
        f"/api/v1/sessions/{session_id}/messages",
        json={
            "message": "Please check this MC meets the policy",
            "file_ids": [uploaded.json()["file_id"]],
        },
    )

    assert response.status_code == 200
    result = response.json()["result"]
    assert result["status"] == "answered"
    assert result["rule_results"]
    retrieved_ids = {chunk["chunk_id"] for chunk in result["retrieved_chunks"]}
    assert set(result["citations"]) <= retrieved_ids
    assert {rule["rule"] for rule in result["rule_results"]} <= retrieved_ids
    assert retriever.queries == [MC_REVIEW_PROFILE.deterministic_query]
    agents = [step["agent"] for step in result["execution_steps"]]
    assert "mc_review" in agents
    assert "analysis" not in agents
    assert [(step["agent"], step["action"]) for step in result["execution_steps"]][
        :2
    ] == [("coordinator", "inspect_input"), ("coordinator", "route_mc_review")]


def test_message_accepts_one_attachment() -> None:
    agent = _CountingAgent()
    client = _build_client(agent=agent)
    session_id = client.post("/api/v1/sessions").json()["session_id"]
    file_ids = [
        client.post(
            f"/api/v1/sessions/{session_id}/files",
            files={"file": (f"receipt-{index}.txt", b"Taxi $12", "text/plain")},
        ).json()["file_id"]
        for index in range(2)
    ]

    too_many = client.post(
        f"/api/v1/sessions/{session_id}/messages",
        json={"message": "Check my receipt", "file_ids": file_ids},
    )
    accepted = client.post(
        f"/api/v1/sessions/{session_id}/messages",
        json={"message": "Check my receipt", "file_ids": file_ids[:1]},
    )

    assert too_many.status_code == 422
    assert too_many.json()["code"] == "too_many_attachments"
    assert accepted.status_code == 200
    assert agent.report_ids == [tuple(file_ids[:1])]


def test_file_derived_policy_task_uses_only_corpus_evidence() -> None:
    """File text may define the task but only corpus chunks may become evidence."""
    retriever = _PolicyRetriever()
    application = create_app(
        AppSettings(
            agent_mode=AgentMode.COORDINATOR,
            generation_provider=GenerationProviderKind.DETERMINISTIC,
            langfuse_enabled=False,
        ),
        agent=_build_coordinator(retriever),
    )
    with TestClient(application) as raw_client:
        client = cast(Client, raw_client)
        session_id = client.post("/api/v1/sessions").json()["session_id"]
        uploaded = client.post(
            f"/api/v1/sessions/{session_id}/files",
            files={
                "file": (
                    "policy-question.md",
                    b"How many annual leave days do employees receive?",
                    "text/markdown",
                )
            },
        ).json()
        response = client.post(
            f"/api/v1/sessions/{session_id}/messages",
            json={
                "message": "Please answer the question in this file.",
                "file_ids": [uploaded["file_id"]],
            },
        )

    result = response.json()["result"]
    assert response.status_code == 200
    assert result["status"] == "answered"
    assert retriever.queries == ["How many annual leave days do employees receive?"]
    assert result["citations"] == ["LEAVE-001#1"]
    assert [chunk["chunk_id"] for chunk in result["retrieved_chunks"]] == [
        "LEAVE-001#1"
    ]
    assert all(
        chunk["text"] != "How many annual leave days do employees receive?"
        for chunk in result["retrieved_chunks"]
    )


def test_coordinator_rag_delegation_preserves_multi_turn_history() -> None:
    """A delegated follow-up should retain complete prior public turns."""
    chunk = _PolicyRetriever().search("fixture")[0]
    provider = ScriptedGenerationProvider(
        (
            SearchAction(query="annual leave"),
            AnswerAction(
                markdown="Annual leave policy. [LEAVE-001#1]",
                citations=("LEAVE-001#1",),
            ),
            SearchAction(query="annual leave eligibility"),
            AnswerAction(
                markdown="Provide supporting evidence. [LEAVE-001#1]",
                citations=("LEAVE-001#1",),
            ),
        )
    )
    rag_agent = RagAgent(
        provider=provider,
        retriever=AsyncRetriever(_PolicyRetriever(), CapacityLimiter(1)),
        system_prompt="Search before answering.",
    )
    coordinator = CoordinatorAgent(
        provider=DeterministicCoordinatorGenerationProvider(),
        system_prompt=load_coordinator_prompt(),
        rag_specialist=RagSpecialistAdapter(rag_agent),
    )
    client = _build_client(agent=coordinator)
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    first = client.post(
        f"/api/v1/sessions/{session_id}/messages",
        json={"message": "What is the annual leave policy?"},
    )
    second = client.post(
        f"/api/v1/sessions/{session_id}/messages",
        json={"message": "What evidence do I need?"},
    )

    assert first.json()["result"]["retrieved_chunks"] == [chunk.model_dump(mode="json")]
    assert second.json()["result"]["status"] == "answered"
    assert [message.content for message in provider.requests[2].history] == [
        "What is the annual leave policy?",
        "Annual leave policy. [LEAVE-001#1]",
    ]


def test_coordinator_preserves_zero_evidence_rag_answer() -> None:
    """An empty search should return the RAG agent's observation-first answer."""
    rag_agent = RagAgent(
        provider=ExtractiveGenerationProvider(),
        retriever=AsyncRetriever(_EmptyRetriever(), CapacityLimiter(1)),
        system_prompt="Search before answering.",
    )
    coordinator = CoordinatorAgent(
        provider=ScriptedCoordinatorGenerationProvider(
            (CoordinatorRouteRagAction(task="Unsupported policy question"),)
        ),
        system_prompt=load_coordinator_prompt(),
        rag_specialist=RagSpecialistAdapter(rag_agent),
    )
    client = _build_client(agent=coordinator)
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    response = client.post(
        f"/api/v1/sessions/{session_id}/messages",
        json={"message": "Tell me about an unsupported policy."},
    )

    result = response.json()["result"]
    assert result["status"] == "answered"
    assert result["retrieved_chunks"] == []
    assert result["citations"] == []
    assert result["model_calls"] == 3
    assert result["searches"] == 1
    assert [step["action"] for step in result["execution_steps"]] == [
        "inspect_input",
        "route_rag",
        "search",
        "answer",
        "return_response",
    ]


def test_api_session_history_is_bounded_by_complete_turns() -> None:
    """API snapshots should retain whole recent turns at the configured bound."""
    client = _build_client(agent=_build_agent(), max_turns=1)
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    for message in ("First question", "Second question"):
        response: Response = client.post(
            f"/api/v1/sessions/{session_id}/messages",
            json={"message": message},
        )
        assert response.status_code == 200

    snapshot = client.get(f"/api/v1/sessions/{session_id}").json()
    assert snapshot["retained_turns"] == 1
    assert [message["content"] for message in snapshot["messages"]][0] == (
        "Second question"
    )
    assert [message["role"] for message in snapshot["messages"]] == [
        "user",
        "assistant",
    ]


def test_api_default_history_retains_the_latest_ten_complete_turns() -> None:
    """The documented default bound should evict one whole turn after eleven."""
    client = _build_client(agent=_build_agent())
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    for turn_number in range(1, 12):
        response: Response = client.post(
            f"/api/v1/sessions/{session_id}/messages",
            json={"message": f"Question {turn_number}"},
        )
        assert response.status_code == 200

    snapshot = client.get(f"/api/v1/sessions/{session_id}").json()
    assert snapshot["retained_turns"] == 10
    assert len(snapshot["messages"]) == 20
    assert snapshot["messages"][0] == {
        "role": "user",
        "content": "Question 2",
    }
    assert snapshot["messages"][-2]["content"] == "Question 11"
    assert [message["role"] for message in snapshot["messages"]] == [
        role for _ in range(10) for role in ("user", "assistant")
    ]


def test_api_keeps_two_session_histories_isolated() -> None:
    """Session isolation must hold at the public HTTP boundary."""
    client = _build_client(agent=_build_agent())
    first_id = client.post("/api/v1/sessions").json()["session_id"]
    second_id = client.post("/api/v1/sessions").json()["session_id"]

    first_response: Response = client.post(
        f"/api/v1/sessions/{first_id}/messages",
        json={"message": "First session BLUE-ORCHID"},
    )
    second_response: Response = client.post(
        f"/api/v1/sessions/{second_id}/messages",
        json={"message": "Second session AMBER-COMET"},
    )

    assert first_response.status_code == second_response.status_code == 200
    first_messages = client.get(f"/api/v1/sessions/{first_id}").json()["messages"]
    second_messages = client.get(f"/api/v1/sessions/{second_id}").json()["messages"]
    assert first_messages[0]["content"] == "First session BLUE-ORCHID"
    assert second_messages[0]["content"] == "Second session AMBER-COMET"
    assert all("AMBER-COMET" not in message["content"] for message in first_messages)
    assert all("BLUE-ORCHID" not in message["content"] for message in second_messages)


def test_api_preserves_provider_response_after_empty_retrieval() -> None:
    """METIS should observe the response together with an empty evidence list."""
    agent = RagAgent(
        provider=ExtractiveGenerationProvider(),
        retriever=AsyncRetriever(_EmptyRetriever(), CapacityLimiter(1)),
        system_prompt="Search before answering and expose empty evidence.",
    )
    client = _build_client(agent=agent)
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    response: Response = client.post(
        f"/api/v1/sessions/{session_id}/messages",
        json={"message": "What is the unknown policy value?"},
    )

    assert response.status_code == 200
    result = response.json()["result"]
    assert result["status"] == "answered"
    assert result["message"] == (
        "No relevant evidence was found in the knowledge base."
    )
    assert result["retrieved_chunks"] == []
    assert result["citations"] == []
    assert result["model_calls"] == 2
    assert result["searches"] == 1


def test_api_repeated_turns_allow_no_citations_for_irrelevant_candidates() -> None:
    """Repeated session turns must not turn irrelevant candidates into failures."""
    agent = RagAgent(
        provider=ScriptedGenerationProvider(
            (
                SearchAction(query="sick leave"),
                AnswerAction(
                    markdown="No relevant sick-leave evidence was found.",
                    citations=(),
                ),
                SearchAction(query="sick leave"),
                AnswerAction(
                    markdown="No relevant sick-leave evidence was found.",
                    citations=(),
                ),
            )
        ),
        retriever=AsyncRetriever(_PolicyRetriever(), CapacityLimiter(1)),
        system_prompt="Treat retrieved chunks as candidates.",
    )
    client = _build_client(agent=agent)
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    for _ in range(2):
        response: Response = client.post(
            f"/api/v1/sessions/{session_id}/messages",
            json={"message": "I need help with sick leave"},
        )

        assert response.status_code == 200
        result = response.json()["result"]
        assert result["status"] == "answered"
        assert result["termination_reason"] == "answered"
        assert result["citations"] == []
        assert len(result["retrieved_chunks"]) == 1
        assert result["retrieved_chunks"][0]["chunk_id"] == "LEAVE-001#1"
        assert result["model_calls"] == 2
        assert result["searches"] == 1


def test_api_recovers_after_clarification_and_repeated_search() -> None:
    """The reported clarification flow must not end in repeated-search failure."""
    provider = ScriptedGenerationProvider(
        (
            ClarifyAction(question="Which type of leave would you like to know about?"),
            SearchAction(query="sick leave"),
            SearchAction(query="SICK   LEAVE"),
            AnswerAction(
                markdown="No relevant sick-leave evidence was found.",
                citations=(),
            ),
        )
    )
    agent = RagAgent(
        provider=provider,
        retriever=AsyncRetriever(_PolicyRetriever(), CapacityLimiter(1)),
        system_prompt="Treat retrieved chunks as candidates.",
    )
    client = _build_client(agent=agent)
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    clarification: Response = client.post(
        f"/api/v1/sessions/{session_id}/messages",
        json={"message": "tell me more about leaves"},
    )
    answer: Response = client.post(
        f"/api/v1/sessions/{session_id}/messages",
        json={"message": "sick leaves"},
    )

    assert clarification.status_code == 200
    assert clarification.json()["result"]["status"] == "clarification_required"
    assert answer.status_code == 200
    result = answer.json()["result"]
    assert result["status"] == "answered"
    assert result["termination_reason"] == "answered"
    assert result["model_calls"] == 3
    assert result["searches"] == 1
    assert result["citations"] == []
    assert provider.requests[-1].available_actions == (
        AgentActionKind.CLARIFY,
        AgentActionKind.ANSWER,
    )
    assert provider.requests[-1].history[-1].content == (
        "Which type of leave would you like to know about?"
    )
    second_turn_first_request = provider.requests[1]
    assert second_turn_first_request.model_call_number == 1
    assert second_turn_first_request.remaining_searches == 2
    assert second_turn_first_request.retrieval_attempted is False
    assert second_turn_first_request.available_actions == tuple(AgentActionKind)


@pytest.mark.parametrize(
    ("method", "path", "json_body", "status_code", "code"),
    [
        ("get", "/api/v1/sessions/not-a-uuid", None, 422, "invalid_request"),
        (
            "get",
            f"/api/v1/sessions/{uuid4()}",
            None,
            404,
            "session_not_found",
        ),
        (
            "post",
            f"/api/v1/sessions/{uuid4()}/messages",
            {"message": "Question"},
            404,
            "session_not_found",
        ),
    ],
)
def test_api_returns_stable_errors_for_invalid_or_unknown_sessions(
    method: str,
    path: str,
    json_body: dict[str, str] | None,
    status_code: int,
    code: str,
) -> None:
    """Session failures should use the public error contract without internals."""
    client = _build_client(agent=_build_agent())

    response: Response = client.request(method, path, json=json_body)

    assert response.status_code == status_code
    assert response.json()["code"] == code
    assert set(response.json()) == {"code", "message"}


@pytest.mark.parametrize("message", ["", "   ", "x" * 8_001])
def test_message_endpoint_rejects_blank_and_oversized_text(message: str) -> None:
    """Invalid text must fail before the agent or session history is changed."""
    retriever = _PolicyRetriever()
    client = _build_client(agent=_build_agent(retriever))
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    response: Response = client.post(
        f"/api/v1/sessions/{session_id}/messages",
        json={"message": message},
    )

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_request"
    assert retriever.queries == []
    assert client.get(f"/api/v1/sessions/{session_id}").json()["messages"] == []


@pytest.mark.parametrize(
    "json_body",
    [
        {},
        {"message": 123},
        {"message": "Question", "unexpected": True},
        [],
        None,
    ],
)
def test_message_endpoint_rejects_invalid_json_shapes_without_partial_turn(
    json_body: object,
) -> None:
    """Missing, mistyped, extra, and non-object JSON must not mutate a session."""
    retriever = _PolicyRetriever()
    client = _build_client(agent=_build_agent(retriever))
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    response: Response = client.post(
        f"/api/v1/sessions/{session_id}/messages",
        json=json_body,
    )

    assert response.status_code == 422
    assert response.json() == {
        "code": "invalid_request",
        "message": "The request did not match the API schema.",
    }
    assert retriever.queries == []
    assert client.get(f"/api/v1/sessions/{session_id}").json()["messages"] == []


def test_message_endpoint_rejects_malformed_json_without_partial_turn() -> None:
    """Unreadable JSON must use the stable error contract and preserve history."""
    retriever = _PolicyRetriever()
    client = _build_client(agent=_build_agent(retriever))
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    response: Response = client.post(
        f"/api/v1/sessions/{session_id}/messages",
        content=b'{"message":',
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422
    assert response.json() == {
        "code": "invalid_request",
        "message": "The request did not match the API schema.",
    }
    assert retriever.queries == []
    assert client.get(f"/api/v1/sessions/{session_id}").json()["messages"] == []


def test_api_returns_safe_typed_result_for_generation_provider_failure() -> None:
    """Provider transport details must not cross the public API boundary."""
    agent = RagAgent(
        provider=_FailingGenerationProvider(),
        retriever=AsyncRetriever(_PolicyRetriever(), CapacityLimiter(1)),
        system_prompt="Choose one action.",
    )
    client = _build_client(agent=agent)
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    response: Response = client.post(
        f"/api/v1/sessions/{session_id}/messages",
        json={"message": "Question"},
    )

    assert response.status_code == 200
    result = response.json()["result"]
    assert result["status"] == "failed"
    assert result["termination_reason"] == "provider_error"
    assert result["message"] == "The generation provider could not produce an action."
    assert result["model_calls"] == 1
    assert result["model_actions"] == []
    assert "private upstream" not in response.text


def test_application_startup_fails_when_agent_initialisation_fails() -> None:
    """The server must not accept requests with unavailable RAG dependencies."""

    def unavailable_factory() -> AgentRunner:
        raise RuntimeError("private model-cache failure")

    application = create_app(
        AppSettings(),
        agent_factory=unavailable_factory,
    )

    with (
        pytest.raises(
            AgentInitialisationError,
            match="agent dependencies could not be initialised",
        ),
        TestClient(application),
    ):
        pass


def test_default_application_fails_without_live_provider_configuration() -> None:
    """Normal runtime must not silently fall back to deterministic generation."""
    application = create_app(
        AppSettings(
            generation_provider=GenerationProviderKind.OPENAI,
            openai_api_key=None,
            openai_base_url=None,
        )
    )

    with pytest.raises(AgentInitialisationError) as exc_info, TestClient(application):
        pass

    cause = exc_info.value.__cause__
    assert isinstance(cause, ValueError)
    assert str(cause) == "invalid agent configuration"


def test_memory_backend_shares_one_ledger_across_both_stores() -> None:
    """Turns and reports of one session are counted in the same ledger."""
    application = create_app(AppSettings(), agent=_CountingAgent())
    ledger = cast(SessionMemoryLedger, application.state.session_memory_ledger)
    with TestClient(application) as raw_client:
        client = cast(Client, raw_client)
        session_id = client.post("/api/v1/sessions").json()["session_id"]
        key = UUID(session_id)
        assert ledger.total_bytes == SESSION_ALLOWANCE_BYTES

        uploaded = client.post(
            f"/api/v1/sessions/{session_id}/files",
            files={"file": ("notes.txt", b"Finding B", "text/plain")},
        ).json()
        report_bytes = len(b"Finding B") + len("Finding B")
        assert ledger.total_bytes == SESSION_ALLOWANCE_BYTES + report_bytes

        client.post(f"/api/v1/sessions/{session_id}/messages", json={"message": "Hi"})
        turn_bytes = len("Hi") + len("Clarify: Hi")
        footprint = ledger.footprint(key)
        assert footprint is not None
        assert footprint.session_bytes == SESSION_ALLOWANCE_BYTES + turn_bytes
        assert footprint.report_bytes == report_bytes

        client.delete(f"/api/v1/sessions/{session_id}/files/{uploaded['file_id']}")
        assert ledger.total_bytes == SESSION_ALLOWANCE_BYTES + turn_bytes
        assert ledger.idle_order() == (key,)


def test_injected_stores_leave_the_app_ledger_empty() -> None:
    """A caller-supplied store keeps today's behaviour and is not counted."""
    application = create_app(
        AppSettings(),
        session_store=InMemorySessionStore(),
        agent=_CountingAgent(),
    )
    ledger = cast(SessionMemoryLedger, application.state.session_memory_ledger)
    client = cast(Client, TestClient(application))

    client.post("/api/v1/sessions")

    assert ledger.total_bytes == 0


def _budget_client(budget_bytes: int, agent: AgentRunner | None = None) -> Client:
    application = create_app(
        AppSettings(session_memory_budget_bytes=budget_bytes),
        agent=agent or _CountingAgent(),
    )
    return cast(Client, TestClient(application))


def _assert_server_busy(response: Response) -> None:
    assert response.status_code == 503
    assert response.json()["code"] == "server_busy"
    assert response.headers["Retry-After"] == "10"


def test_new_session_evicts_the_idle_one_when_the_budget_is_full() -> None:
    """A full budget evicts the longest-idle session instead of refusing."""
    client = _budget_client(SESSION_ALLOWANCE_BYTES)
    owner = client.post("/api/v1/sessions").json()["session_id"]

    # Creating another evicts the idle first one rather than refusing.
    second = client.post("/api/v1/sessions")
    assert second.status_code == 201
    assert client.get(f"/api/v1/sessions/{owner}").json()["code"] == (
        "session_not_found"
    )


def test_upload_larger_than_the_budget_returns_server_busy() -> None:
    """A single report bigger than the whole budget is refused cleanly."""
    client = _budget_client(SESSION_ALLOWANCE_BYTES + 100)
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    response = client.post(
        f"/api/v1/sessions/{session_id}/files",
        files={"file": ("big.txt", b"x" * 200, "text/plain")},
    )

    _assert_server_busy(response)
    assert client.get(f"/api/v1/sessions/{session_id}/files").json() == {"files": []}


def test_refused_message_returns_server_busy_without_running_the_agent() -> None:
    """The turn is refused before any model call or stored turn."""
    agent = _CountingAgent()
    client = _budget_client(SESSION_ALLOWANCE_BYTES + 100, agent)
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    response = client.post(
        f"/api/v1/sessions/{session_id}/messages", json={"message": "Hi"}
    )

    _assert_server_busy(response)
    assert agent.calls == 0
    assert client.get(f"/api/v1/sessions/{session_id}").json()["messages"] == []


def test_evicted_session_is_not_found_on_every_route() -> None:
    """After eviction, the session and its reports are unreachable."""
    client = _budget_client(SESSION_ALLOWANCE_BYTES + 200)
    victim = client.post("/api/v1/sessions").json()["session_id"]
    uploaded = client.post(
        f"/api/v1/sessions/{victim}/files",
        files={"file": ("notes.txt", b"Finding B", "text/plain")},
    ).json()

    client.post("/api/v1/sessions")

    file_id = uploaded["file_id"]
    responses = [
        client.get(f"/api/v1/sessions/{victim}"),
        client.post(f"/api/v1/sessions/{victim}/messages", json={"message": "Hi"}),
        client.post(
            f"/api/v1/sessions/{victim}/files",
            files={"file": ("again.txt", b"Again", "text/plain")},
        ),
        client.get(f"/api/v1/sessions/{victim}/files"),
        client.delete(f"/api/v1/sessions/{victim}/files/{file_id}"),
        client.get(f"/api/v1/sessions/{victim}/export"),
    ]
    for response in responses:
        assert response.status_code == 404
        assert response.json()["code"] == "session_not_found"


def test_demo_session_survives_eviction_through_the_api() -> None:
    """The seeded demo is never counted, so eviction never reaches it."""
    application = create_app(
        AppSettings(session_memory_budget_bytes=SESSION_ALLOWANCE_BYTES),
        agent=_CountingAgent(),
    )
    demo_id = load_demos()[0].session_id
    with TestClient(application) as raw_client:
        client = cast(Client, raw_client)
        first = client.post("/api/v1/sessions").json()["session_id"]
        client.post("/api/v1/sessions")

        assert client.get(f"/api/v1/sessions/{first}").status_code == 404
        demo = client.get(f"/api/v1/sessions/{demo_id}")
        assert demo.status_code == 200
        assert demo.json()["read_only"] is True
        assert client.get(f"/api/v1/sessions/{demo_id}/files").status_code == 200


def test_idle_session_expires_through_the_api() -> None:
    """A session idle past the TTL is gone after the next create."""
    application = create_app(
        AppSettings(session_idle_ttl_seconds=60), agent=_CountingAgent()
    )
    ledger = cast(SessionMemoryLedger, application.state.session_memory_ledger)
    clock = FakeClock()
    ledger._clock = clock  # pyright: ignore[reportPrivateUsage]
    client = cast(Client, TestClient(application))
    idle = client.post("/api/v1/sessions").json()["session_id"]
    client.post(
        f"/api/v1/sessions/{idle}/files",
        files={"file": ("notes.txt", b"Finding B", "text/plain")},
    )
    clock.advance(59)
    client.post("/api/v1/sessions")
    assert client.get(f"/api/v1/sessions/{idle}").status_code == 200

    clock.advance(60)
    client.post("/api/v1/sessions")

    for response in (
        client.get(f"/api/v1/sessions/{idle}"),
        client.get(f"/api/v1/sessions/{idle}/files"),
        client.post(f"/api/v1/sessions/{idle}/messages", json={"message": "Hi"}),
    ):
        assert response.status_code == 404
        assert response.json()["code"] == "session_not_found"


def test_openapi_uses_attachment_schema_names() -> None:
    """The OpenAPI schema names the upload and reference models as attachments."""
    application = create_app(AppSettings(), session_store=InMemorySessionStore())

    schemas = application.openapi()["components"]["schemas"]

    assert "AttachmentUploadResponse" in schemas
    assert "AttachmentReference" in schemas
    assert not [name for name in schemas if name.startswith("Report")]


def test_missing_attachment_error_code() -> None:
    """An unknown file ID in a message returns the attachment error code."""
    client = _build_client(agent=_CountingAgent())
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    response: Response = client.post(
        f"/api/v1/sessions/{session_id}/messages",
        json={"message": "Use the file", "file_ids": [str(uuid4())]},
    )

    assert response.status_code == 404
    assert response.json()["code"] == "attachment_not_found"


def _image_client(
    transcriber: ScriptedImageTranscriber,
    *,
    agent: AgentRunner | None = None,
) -> Client:
    application = create_app(
        AppSettings(langfuse_enabled=False),
        session_store=InMemorySessionStore(),
        agent=agent or _CountingAgent(),
        transcriber=transcriber,
    )
    return cast(Client, TestClient(application))


def _upload_image(
    client: Client,
    session_id: str,
    *,
    filename: str = "receipt.png",
    media_type: str = "image/png",
    fmt: ImageFormat = "PNG",
) -> Response:
    return client.post(
        f"/api/v1/sessions/{session_id}/files",
        files={"file": (filename, make_image("Total: $12.50", fmt), media_type)},
    )


def test_image_upload_stores_transcription() -> None:
    """An image is transcribed once and then reaches the coordinator as text."""
    transcriber = ScriptedImageTranscriber(
        [Transcription(legible=True, text="Northstar receipt\nTotal: $12.50")]
    )
    provider = ScriptedCoordinatorGenerationProvider(
        [CoordinatorAnswerAction(markdown="The receipt total is $12.50.")]
    )
    coordinator = CoordinatorAgent(
        provider=provider, system_prompt=load_coordinator_prompt()
    )
    client = _image_client(transcriber, agent=coordinator)
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    uploaded = _upload_image(client, session_id)

    assert uploaded.status_code == 201
    payload = uploaded.json()
    assert payload["transcribed"] is True
    assert payload["media_type"] == "image/jpeg"
    assert payload["filename"] == "receipt.png"
    assert payload["page_count"] is None
    assert payload["extracted_text_length"] == len("Northstar receipt\nTotal: $12.50")
    assert transcriber.filenames == ("receipt.png",)
    assert client.get(f"/api/v1/sessions/{session_id}/files").json() == {
        "files": [payload]
    }

    answered = client.post(
        f"/api/v1/sessions/{session_id}/messages",
        json={"message": "What is the total?", "file_ids": [payload["file_id"]]},
    )

    assert answered.status_code == 200
    (attachment,) = provider.requests[0].attachments
    assert attachment.extracted_text == "Northstar receipt\nTotal: $12.50"
    assert attachment.text_origin == "transcribed"
    assert attachment.media_type.value == "image/jpeg"
    assert transcriber.filenames == ("receipt.png",)


def test_illegible_image_is_rejected_and_not_stored() -> None:
    transcriber = ScriptedImageTranscriber([Transcription(legible=False, text="")])
    client = _image_client(transcriber)
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    response = _upload_image(
        client, session_id, filename="blurry.jpg", media_type="image/jpeg", fmt="JPEG"
    )

    assert response.status_code == 422
    assert response.json()["code"] == "attachment_unreadable"
    assert client.get(f"/api/v1/sessions/{session_id}/files").json() == {"files": []}


def test_heic_upload_asks_for_jpeg_or_png() -> None:
    transcriber = ScriptedImageTranscriber([])
    client = _image_client(transcriber)
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    response = client.post(
        f"/api/v1/sessions/{session_id}/files",
        files={"file": ("IMG_0001.heic", b"any bytes at all", "image/heic")},
    )

    assert response.status_code == 415
    assert response.json()["code"] == "unsupported_file_type"
    assert "JPEG or PNG" in response.json()["message"]
    assert transcriber.filenames == ()


def test_oversized_image_is_refused_before_transcription() -> None:
    transcriber = ScriptedImageTranscriber([])
    application = create_app(
        AppSettings(upload_max_image_bytes=64, langfuse_enabled=False),
        session_store=InMemorySessionStore(),
        agent=_CountingAgent(),
        transcriber=transcriber,
    )
    client = cast(Client, TestClient(application))
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    response = _upload_image(client, session_id)

    assert response.status_code == 413
    assert response.json()["code"] == "attachment_too_large"
    assert transcriber.filenames == ()


class _GatedTurnAgent:
    """Hold one message turn open so its admission slot stays taken."""

    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.gate = asyncio.Event()

    async def run(
        self,
        user_message: str,
        *,
        history: Sequence[ConversationMessage] = (),
        session_id: str | None = None,
        reports: Sequence[StoredReport] = (),
    ) -> AgentTurnResult:
        del history, session_id, reports
        self.entered.set()
        await self.gate.wait()
        question = f"Clarify: {user_message}"
        return AgentTurnResult(
            status=AgentTurnStatus.CLARIFICATION_REQUIRED,
            message=question,
            termination_reason=TerminationReason.CLARIFICATION_REQUIRED,
            model_calls=1,
            searches=0,
            model_actions=(ClarifyAction(question=question),),
        )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("case", "status_code", "code"),
    [
        ("admission_full", 503, "server_busy"),
        ("provider_error", 503, "transcription_unavailable"),
    ],
)
async def test_transcription_failure_stores_nothing(
    case: str, status_code: int, code: str
) -> None:
    """When transcription cannot run, the upload fails and leaves no file behind."""
    agent = _GatedTurnAgent()
    transcriber = ScriptedImageTranscriber(
        [GenerationProviderError("private gateway detail")]
    )
    application = create_app(
        AppSettings(max_pending_turns=1, langfuse_enabled=False),
        session_store=InMemorySessionStore(),
        agent=agent,
        transcriber=transcriber,
    )
    async with AsyncClient(
        transport=ASGITransport(app=application, raise_app_exceptions=False),
        base_url="http://testserver",
    ) as client:
        session_id = (await client.post("/api/v1/sessions")).json()["session_id"]
        held: asyncio.Future[Response] | None = None
        if case == "admission_full":
            held = asyncio.ensure_future(
                client.post(
                    f"/api/v1/sessions/{session_id}/messages",
                    json={"message": "Hold the only slot"},
                )
            )
            await asyncio.wait_for(agent.entered.wait(), 5.0)

        response = await client.post(
            f"/api/v1/sessions/{session_id}/files",
            files={"file": ("receipt.png", make_image(), "image/png")},
        )
        listed = (await client.get(f"/api/v1/sessions/{session_id}/files")).json()

        agent.gate.set()
        if held is not None:
            assert (await asyncio.wait_for(held, 5.0)).status_code == 200

    assert response.status_code == status_code
    assert response.json()["code"] == code
    assert "private gateway detail" not in response.text
    assert listed == {"files": []}
    if case == "admission_full":
        assert response.headers["Retry-After"] == "10"
        assert transcriber.filenames == ()
    else:
        assert transcriber.filenames == ("receipt.png",)


@pytest.mark.anyio
async def test_transcription_releases_the_admission_slot() -> None:
    """A finished upload, successful or not, frees its slot for the next request."""
    transcriber = ScriptedImageTranscriber(
        [
            GenerationProviderError("first fails"),
            Transcription(legible=True, text="Second works"),
        ]
    )
    application = create_app(
        AppSettings(max_pending_turns=1, langfuse_enabled=False),
        session_store=InMemorySessionStore(),
        agent=_CountingAgent(),
        transcriber=transcriber,
    )
    async with AsyncClient(
        transport=ASGITransport(app=application, raise_app_exceptions=False),
        base_url="http://testserver",
    ) as client:
        session_id = (await client.post("/api/v1/sessions")).json()["session_id"]
        first = await client.post(
            f"/api/v1/sessions/{session_id}/files",
            files={"file": ("a.png", make_image(), "image/png")},
        )
        second = await client.post(
            f"/api/v1/sessions/{session_id}/files",
            files={"file": ("b.png", make_image(), "image/png")},
        )
        message = await client.post(
            f"/api/v1/sessions/{session_id}/messages", json={"message": "Hello"}
        )

    assert first.status_code == 503
    assert second.status_code == 201
    assert message.status_code == 200


def test_text_upload_never_calls_transcriber() -> None:
    transcriber = ScriptedImageTranscriber([])
    client = _image_client(transcriber)
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    uploaded = client.post(
        f"/api/v1/sessions/{session_id}/files",
        files={"file": ("notes.md", b"# Notes\nNothing to see.", "text/markdown")},
    )

    assert uploaded.status_code == 201
    assert uploaded.json()["transcribed"] is False
    assert transcriber.filenames == ()


def test_deterministic_mode_transcribes_without_any_model_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default transcriber in deterministic mode never builds an OpenAI client."""

    def fail_if_built(**values: object) -> None:
        raise AssertionError("deterministic mode must not build an OpenAI client")

    monkeypatch.setattr(
        "agentic_eval_toyapp.app.OpenAICompatibleChatClient", fail_if_built
    )
    application = create_app(
        AppSettings(
            generation_provider=GenerationProviderKind.DETERMINISTIC,
            langfuse_enabled=False,
        ),
        session_store=InMemorySessionStore(),
        agent=_CountingAgent(),
    )
    client = cast(Client, TestClient(application))
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    uploaded = _upload_image(client, session_id)

    assert uploaded.status_code == 201
    assert uploaded.json()["extracted_text_length"] == len(
        "Deterministic transcription of receipt.png."
    )


class _RecordingTranscriptionTrace:
    def __init__(self, outcomes: list[str]) -> None:
        self._outcomes = outcomes

    def complete(self, t: Transcription) -> None:
        self._outcomes.append(f"complete:{t.text}")

    def fail(self, code: str) -> None:
        self._outcomes.append(f"fail:{code}")


class _RecordingTranscriptionRecorder:
    def __init__(self) -> None:
        self.started: list[tuple[UUID, str]] = []
        self.outcomes: list[str] = []

    @contextmanager
    def start(
        self, session_id: UUID, filename: str
    ) -> Generator[_RecordingTranscriptionTrace]:
        self.started.append((session_id, filename))
        yield _RecordingTranscriptionTrace(self.outcomes)


def test_transcription_trace_uses_the_upload_session() -> None:
    """Each transcription opens one trace under the session that uploaded it."""
    recorder = _RecordingTranscriptionRecorder()
    application = create_app(
        AppSettings(langfuse_enabled=False),
        session_store=InMemorySessionStore(),
        agent=_CountingAgent(),
        transcriber=ScriptedImageTranscriber(
            [
                Transcription(legible=True, text="Total: $12.50"),
                GenerationProviderError("gateway down"),
            ]
        ),
        transcription_trace_recorder=recorder,
    )
    client = cast(Client, TestClient(application))
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    assert _upload_image(client, session_id, filename="a.png").status_code == 201
    assert _upload_image(client, session_id, filename="b.png").status_code == 503

    assert recorder.started == [
        (UUID(session_id), "a.png"),
        (UUID(session_id), "b.png"),
    ]
    assert recorder.outcomes == [
        "complete:Total: $12.50",
        "fail:transcription_unavailable",
    ]


class _OverwritingTranscriptionRecorder:
    """Behave like the Langfuse recorder, which marks any escaping error."""

    def __init__(self) -> None:
        self.statuses: list[str] = []

    @contextmanager
    def start(
        self, session_id: UUID, filename: str
    ) -> Generator[_RecordingTranscriptionTrace]:
        del session_id, filename
        try:
            yield _RecordingTranscriptionTrace(self.statuses)
        except Exception:
            self.statuses.append("unhandled_transcription_error")
            raise


def test_failed_transcription_keeps_its_own_trace_status() -> None:
    """The trace of a failed transcription must not end as an unhandled error."""
    recorder = _OverwritingTranscriptionRecorder()
    application = create_app(
        AppSettings(langfuse_enabled=False),
        session_store=InMemorySessionStore(),
        agent=_CountingAgent(),
        transcriber=ScriptedImageTranscriber([GenerationProviderError("down")]),
        transcription_trace_recorder=recorder,
    )
    client = cast(Client, TestClient(application))
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    response = _upload_image(client, session_id)

    assert response.status_code == 503
    assert recorder.statuses == ["fail:transcription_unavailable"]


class _DecodeCountingProcessor(ReportProcessor):
    """Count how many images reach the decoder."""

    def __init__(self) -> None:
        super().__init__(
            max_bytes=5_000, max_pdf_pages=5, max_extracted_characters=1_000
        )
        self.decoded = 0

    def prepare_image(
        self, *, filename: str, media_type: str, content: bytes
    ) -> NormalisedImage:
        self.decoded += 1
        return super().prepare_image(
            filename=filename, media_type=media_type, content=content
        )


def test_full_session_refuses_an_image_before_decoding_or_a_model_call() -> None:
    """A session at its file limit returns 409 before the decode slot or a model call."""
    transcriber = ScriptedImageTranscriber(
        [Transcription(legible=True, text="First receipt")]
    )
    processor = _DecodeCountingProcessor()
    application = create_app(
        AppSettings(upload_max_files_per_session=1, langfuse_enabled=False),
        session_store=InMemorySessionStore(),
        agent=_CountingAgent(),
        transcriber=transcriber,
        report_processor=processor,
    )
    client = cast(Client, TestClient(application))
    session_id = client.post("/api/v1/sessions").json()["session_id"]
    assert _upload_image(client, session_id, filename="a.png").status_code == 201
    assert transcriber.filenames == ("a.png",)
    assert processor.decoded == 1

    response = _upload_image(client, session_id, filename="b.png")

    assert response.status_code == 409
    assert response.json()["code"] == "attachment_capacity_reached"
    assert transcriber.filenames == ("a.png",)
    assert processor.decoded == 1


@pytest.mark.parametrize(
    ("finish_reason", "expects_too_much_text"), [("length", True), ("stop", False)]
)
def test_truncated_transcription_says_the_image_may_hold_too_much_text(
    finish_reason: str, expects_too_much_text: bool
) -> None:
    """A reply cut off at the token limit would fail again, so retrying is not advised."""
    transcriber = ScriptedImageTranscriber(
        [
            InvalidGenerationActionError(
                "invalid transcription",
                code="invalid_schema",
                completion=CompletionDiagnostics(finish_reason=finish_reason),
            )
        ]
    )
    client = _image_client(transcriber)
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    response = _upload_image(client, session_id)

    assert response.status_code == 503
    assert response.json()["code"] == "transcription_unavailable"
    message = response.json()["message"]
    assert ("too much text" in message) is expects_too_much_text
    assert ("Retry the upload" in message) is not expects_too_much_text


def test_scanned_pdf_suggests_a_photo_or_screenshot() -> None:
    """A PDF with no extractable text points the user to the image upload path."""
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buffer = BytesIO()
    writer.write(buffer)
    client = _build_client(agent=_CountingAgent())
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    response = client.post(
        f"/api/v1/sessions/{session_id}/files",
        files={"file": ("scan.pdf", buffer.getvalue(), "application/pdf")},
    )

    assert response.status_code == 422
    assert response.json()["code"] == "attachment_processing_failed"
    assert "photo or screenshot" in response.json()["message"]
    assert client.get(f"/api/v1/sessions/{session_id}/files").json() == {"files": []}


def test_a_malformed_pdf_keeps_the_generic_processing_message() -> None:
    client = _build_client(agent=_CountingAgent())
    session_id = client.post("/api/v1/sessions").json()["session_id"]

    response = client.post(
        f"/api/v1/sessions/{session_id}/files",
        files={"file": ("broken.pdf", b"%PDF-broken", "application/pdf")},
    )

    assert response.json() == {
        "code": "attachment_processing_failed",
        "message": "The uploaded file could not be processed.",
    }


class _BlockingImageProcessor(ReportProcessor):
    """Hold every image decode open and record how many run at the same time."""

    def __init__(self) -> None:
        super().__init__(
            max_bytes=5_000, max_pdf_pages=5, max_extracted_characters=1_000
        )
        self.gate = threading.Event()
        self.in_flight = 0
        self.peak = 0
        self.started = 0
        self._lock = threading.Lock()

    def prepare_image(
        self, *, filename: str, media_type: str, content: bytes
    ) -> NormalisedImage:
        with self._lock:
            self.started += 1
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
        try:
            if not self.gate.wait(timeout=5.0):
                raise AssertionError("the test never released the decode gate")
            return super().prepare_image(
                filename=filename, media_type=media_type, content=content
            )
        finally:
            with self._lock:
                self.in_flight -= 1


@pytest.mark.anyio
async def test_only_one_image_is_decoded_at_a_time() -> None:
    """A burst of image uploads queues for the decode limiter instead of piling up."""
    uploads = 5
    processor = _BlockingImageProcessor()
    application = create_app(
        AppSettings(langfuse_enabled=False),
        session_store=InMemorySessionStore(),
        agent=_CountingAgent(),
        report_processor=processor,
        transcriber=ScriptedImageTranscriber(
            [Transcription(legible=True, text=f"Image {n}") for n in range(uploads)]
        ),
    )
    async with AsyncClient(
        transport=ASGITransport(app=application, raise_app_exceptions=False),
        base_url="http://testserver",
    ) as client:
        session_id = (await client.post("/api/v1/sessions")).json()["session_id"]
        pending = [
            asyncio.ensure_future(
                client.post(
                    f"/api/v1/sessions/{session_id}/files",
                    files={"file": (f"{n}.png", make_image(), "image/png")},
                )
            )
            for n in range(uploads)
        ]
        for _ in range(500):
            if processor.in_flight == 1:
                break
            await asyncio.sleep(0.01)
        # Give any decode that the limiter failed to hold back time to start.
        await asyncio.sleep(0.2)
        assert processor.in_flight == 1
        assert processor.started == 1

        processor.gate.set()
        responses = await asyncio.wait_for(asyncio.gather(*pending), 10.0)

    assert [response.status_code for response in responses] == [201] * uploads
    assert processor.peak == 1
