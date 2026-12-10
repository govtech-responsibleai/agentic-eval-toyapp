"""Integration tests for the read-only Policies page and policy API."""

import re
from typing import cast

from httpx2 import Client
from starlette.testclient import TestClient

from agentic_eval_toyapp.app import create_app
from agentic_eval_toyapp.config import AppSettings
from agentic_eval_toyapp.policies import PolicyCorpusResponse, PolicyDocument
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


def test_policy_routes_never_load_the_agent() -> None:
    """Both routes work although building the agent would raise."""
    client = _client()

    assert client.get("/policies").status_code == 200
    assert client.get("/api/v1/policies").status_code == 200


def test_policies_page_sections_are_collapsed_by_default() -> None:
    """Each of the 14 policies is a closed details element."""
    text = _client().get("/policies").text

    opening_tags = re.findall(r"<details\b[^>]*>", text)
    assert len(opening_tags) == 14
    assert all(not re.search(r"\sopen\b", tag) for tag in opening_tags)


def test_policies_page_has_a_navigator() -> None:
    """The navigator links to every policy in corpus order."""
    text = _client().get("/policies").text

    assert '<nav class="policies-nav" aria-label="Policies">' in text
    nav = text.split('<nav class="policies-nav"', 1)[1].split("</nav>", 1)[0]
    expected = [f"#doc-{document.document_id}" for document in _documents()]
    assert len(expected) == 14
    assert re.findall(r'href="(#doc-[^"]+)"', nav) == expected
    for fragment in expected:
        assert f'id="{fragment[1:]}"' in text


def test_policies_page_loads_script_without_inline_code() -> None:
    """The page loads the external script and keeps the strict headers."""
    response = _client().get("/policies")

    assert '<script src="/static/policies.js?v=' in response.text
    assert response.text.count("<script") == 1
    assert "style=" not in response.text
    assert "<style" not in response.text
    assert "script-src 'self'" in response.headers["content-security-policy"]
    assert "style-src 'self'" in response.headers["content-security-policy"]
    assert response.headers["x-content-type-options"] == "nosniff"


def test_policies_script_is_served() -> None:
    """The navigation script is served and handles hash changes."""
    response = _client().get("/static/policies.js")

    assert response.status_code == 200
    assert "hashchange" in response.text
    assert "details" in response.text
    assert "innerHTML" not in response.text


def _documents() -> tuple[PolicyDocument, ...]:
    response = _client().get("/api/v1/policies")
    return PolicyCorpusResponse.model_validate(response.json()).documents
