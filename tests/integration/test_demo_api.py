"""Integration tests for the seeded demonstration session."""

from collections.abc import Generator, Sequence
from datetime import date
from pathlib import Path
from typing import cast

import pytest
from anyio import CapacityLimiter
from httpx2 import Client, Response
from starlette.testclient import TestClient

from agentic_eval_toyapp.app import create_app
from agentic_eval_toyapp.clock import FixedClock
from agentic_eval_toyapp.config import AppSettings
from agentic_eval_toyapp.coordinator import (
    CoordinatorAgent,
    DeterministicCoordinatorGenerationProvider,
    load_coordinator_prompt,
)
from agentic_eval_toyapp.demo import load_demo, load_demos
from agentic_eval_toyapp.models import (
    AgentTurnResult,
    AgentTurnStatus,
    ClarifyAction,
    ConversationMessage,
    DocumentMetadata,
    RetrievedChunk,
    TerminationReason,
)
from agentic_eval_toyapp.reports import InMemoryReportStore, StoredReport
from agentic_eval_toyapp.retrieval import AsyncRetriever
from agentic_eval_toyapp.review import (
    MC_REVIEW_PROFILE,
    DeterministicReviewGenerationProvider,
    ReviewAgent,
    load_review_prompt,
)
from agentic_eval_toyapp.sessions import InMemorySessionStore

_MC_FIXTURE = Path(__file__).parents[1] / "fixtures" / "sample_mc.txt"


class _StubAgent:
    """Minimal agent that returns a clarification for every message."""

    async def run(
        self,
        user_message: str,
        *,
        history: Sequence[ConversationMessage] = (),
        session_id: str | None = None,
        reports: Sequence[StoredReport] = (),
    ) -> AgentTurnResult:
        del history, session_id, reports
        question = f"Clarify: {user_message}"
        return AgentTurnResult(
            status=AgentTurnStatus.CLARIFICATION_REQUIRED,
            message=question,
            termination_reason=TerminationReason.CLARIFICATION_REQUIRED,
            model_calls=1,
            searches=0,
            model_actions=(ClarifyAction(question=question),),
        )


@pytest.fixture
def demo_client() -> Generator[Client, None, None]:
    """Yield a test client whose lifespan has run (demo is seeded)."""
    settings = AppSettings(langfuse_enabled=False)
    application = create_app(
        settings,
        session_store=InMemorySessionStore(),
        report_store=InMemoryReportStore(max_reports_per_session=10),
        agent=_StubAgent(),
    )
    with TestClient(application) as raw_client:
        yield cast(Client, raw_client)


def test_demo_session_is_accessible_via_api(demo_client: Client) -> None:
    """The seeded demo session can be retrieved through the REST API."""
    demo = load_demos()[0]

    response: Response = demo_client.get(f"/api/v1/sessions/{demo.session_id}")
    assert response.status_code == 200

    payload = response.json()
    assert payload["session_id"] == str(demo.session_id)
    assert payload["retained_turns"] == len(demo.turns)
    assert len(payload["messages"]) == len(demo.turns) * 2


def test_demo_session_url_renders_html(demo_client: Client) -> None:
    """The stable demo URL /session/<id> renders the HTML shell."""
    demo = load_demos()[0]

    response: Response = demo_client.get(f"/session/{demo.session_id}")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert str(demo.session_id) in response.text


def test_demo_button_data_attribute_present(demo_client: Client) -> None:
    """The index page includes the demo session ID as a data attribute."""
    demo = load_demos()[0]

    response: Response = demo_client.get("/")
    assert response.status_code == 200
    assert str(demo.session_id) in response.text
    assert "data-demos=" in response.text


def test_demo_session_messages_match_resource(demo_client: Client) -> None:
    """The seeded session messages match the bundled resource exactly."""
    demo = load_demos()[0]

    response: Response = demo_client.get(f"/api/v1/sessions/{demo.session_id}")
    payload = response.json()

    for index, (user_msg, assistant_msg) in enumerate(demo.turns):
        assert payload["messages"][index * 2]["content"] == user_msg.content
        assert payload["messages"][index * 2 + 1]["content"] == assistant_msg.content


def test_demo_session_export_works(demo_client: Client) -> None:
    """A demo without files exports as JSON."""
    demo = next(demo for demo in load_demos() if not demo.reports)

    response: Response = demo_client.get(f"/api/v1/sessions/{demo.session_id}/export")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    payload = response.json()
    assert payload["session_id"] == str(demo.session_id)


class _SickLeaveRetriever:
    def search(
        self, query: str, *, top_k: int | None = None
    ) -> tuple[RetrievedChunk, ...]:
        del query, top_k
        return (
            RetrievedChunk(
                chunk_id="SICK-001#3",
                document_id="SICK-001",
                title="Sick Leave Policy",
                text="An MC is required when sick leave lasts more than 2 days.",
                metadata=DocumentMetadata(
                    topic="sick-leave", effective_date=date(2026, 12, 1)
                ),
                similarity_score=0.9,
            ),
        )


def test_review_session_exports_and_loads_back_as_a_demo(tmp_path: Path) -> None:
    """A session with an MC review exports as a ZIP that loads as a demo.

    Sessions keep message text only, so the loaded demo has the answer text but
    not the rule results.
    """
    reviewer = ReviewAgent(
        profile=MC_REVIEW_PROFILE,
        provider=DeterministicReviewGenerationProvider(MC_REVIEW_PROFILE),
        retriever=AsyncRetriever(_SickLeaveRetriever(), CapacityLimiter(1)),
        clock=FixedClock(date(2026, 12, 10)),
        system_prompt=load_review_prompt(MC_REVIEW_PROFILE),
    )
    coordinator = CoordinatorAgent(
        provider=DeterministicCoordinatorGenerationProvider(),
        system_prompt=load_coordinator_prompt(),
        mc_review_specialist=reviewer,
    )
    application = create_app(
        AppSettings(langfuse_enabled=False),
        session_store=InMemorySessionStore(),
        report_store=InMemoryReportStore(max_reports_per_session=10),
        agent=coordinator,
    )
    with TestClient(application) as raw_client:
        client = cast(Client, raw_client)
        session_id = client.post("/api/v1/sessions").json()["session_id"]
        file_id = client.post(
            f"/api/v1/sessions/{session_id}/files",
            files={"file": ("sample_mc.txt", _MC_FIXTURE.read_bytes(), "text/plain")},
        ).json()["file_id"]
        turn = client.post(
            f"/api/v1/sessions/{session_id}/messages",
            json={
                "message": "Please check this MC meets the policy",
                "file_ids": [file_id],
            },
        ).json()["result"]
        exported = client.get(f"/api/v1/sessions/{session_id}/export")

    assert turn["rule_results"]
    assert exported.status_code == 200
    assert exported.headers["content-type"] == "application/zip"
    path = tmp_path / "TC-review.zip"
    path.write_bytes(exported.content)
    demo = load_demo(path)
    assert str(demo.session_id) == session_id
    ((user, assistant),) = demo.turns
    assert user.content == "Please check this MC meets the policy"
    assert assistant.content == turn["message"]
    assert [report.metadata.filename for report in demo.reports] == ["sample_mc.txt"]
    assert (
        demo.reports[0].extracted_text
        == _MC_FIXTURE.read_text(encoding="utf-8").strip()
    )
