"""Integration tests for the read-only Policies page and policy API."""

from typing import cast

from httpx2 import Client
from starlette.testclient import TestClient

from agentic_eval_toyapp.app import create_app
from agentic_eval_toyapp.config import AppSettings
from agentic_eval_toyapp.policies import PolicyCorpusResponse
from agentic_eval_toyapp.retrieval import load_corpus
from agentic_eval_toyapp.sessions import AgentRunner


def _raising_factory() -> AgentRunner:
    raise AssertionError("policy routes must not load the agent")


def _client() -> Client:
    application = create_app(
        AppSettings(langfuse_enabled=False),
        agent_factory=_raising_factory,
    )
    return cast(Client, TestClient(application))


def test_policy_api_returns_v3_corpus() -> None:
    """The API lists the version 3 corpus grouped by document."""
    response = _client().get("/api/v1/policies")

    assert response.status_code == 200
    body = PolicyCorpusResponse.model_validate(response.json())
    assert body.corpus_version == "northstar-policies-v3"
    assert sum(len(document.passages) for document in body.documents) == 49


def test_policies_page_lists_every_passage_with_anchor() -> None:
    """Every chunk has an element with its anchor, and the version is shown."""
    response = _client().get("/policies")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "northstar-policies-v3" in response.text
    for chunk in load_corpus().chunks:
        anchor = chunk.chunk_id.replace("#", "-")
        assert f'id="{anchor}"' in response.text
    assert "<script" not in response.text
    assert "style=" not in response.text
    assert "script-src 'self'" in response.headers["content-security-policy"]
    assert response.headers["x-content-type-options"] == "nosniff"


def test_policy_routes_never_load_the_agent() -> None:
    """Both routes work although building the agent would raise."""
    client = _client()

    assert client.get("/policies").status_code == 200
    assert client.get("/api/v1/policies").status_code == 200
