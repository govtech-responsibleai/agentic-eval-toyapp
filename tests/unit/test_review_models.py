"""Contract tests for the review specialist's request and action models."""

from datetime import date
from typing import Any
from uuid import uuid4

import pytest
from pydantic import TypeAdapter, ValidationError

from agentic_eval_toyapp.models import (
    AgentActionKind,
    AttachmentMediaType,
    DocumentMetadata,
    RetrievedChunk,
    RuleOutcome,
    RuleResult,
    SearchAction,
    SectionLocator,
)
from agentic_eval_toyapp.orchestration_models import CoordinatorAttachment
from agentic_eval_toyapp.report_sources import SourceBlock
from agentic_eval_toyapp.review_models import (
    ReviewAction,
    ReviewAnswerAction,
    ReviewClarifyAction,
    ReviewHandoffRequest,
    ReviewKind,
    ReviewModelRequest,
)


def _block() -> SourceBlock:
    return SourceBlock(
        file_id=uuid4(),
        locator=SectionLocator(section="Document"),
        text="Dr Tan Wei",
    )


def _chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="SICK-001#5",
        document_id="SICK-001",
        title="Sick Leave Policy",
        text="An MC must name the doctor.",
        metadata=DocumentMetadata(topic="leave", effective_date=date(2026, 1, 1)),
        similarity_score=0.8,
    )


def _request(**overrides: Any) -> ReviewModelRequest:
    values: dict[str, Any] = {
        "system_prompt": "Review.",
        "task": "Check my MC.",
        "review_date": date(2026, 3, 10),
        "blocks": (_block(),),
        "model_call_number": 1,
        "remaining_searches": 2,
    }
    values.update(overrides)
    return ReviewModelRequest(**values)


def test_review_kind_values() -> None:
    assert [kind.value for kind in ReviewKind] == ["mc", "expense"]


def test_review_action_union_uses_kind_discriminator() -> None:
    adapter: TypeAdapter[ReviewAction] = TypeAdapter(ReviewAction)

    assert isinstance(
        adapter.validate_python({"kind": "search", "query": "MC rules"}),
        SearchAction,
    )
    assert isinstance(
        adapter.validate_python({"kind": "clarify", "question": "Which days?"}),
        ReviewClarifyAction,
    )
    answer = adapter.validate_python(
        {
            "kind": "answer",
            "markdown": "Named doctor [SICK-001#5].",
            "citations": ["SICK-001#5"],
            "rule_results": [{"rule": "SICK-001#5", "outcome": "met"}],
        }
    )
    assert isinstance(answer, ReviewAnswerAction)
    assert answer.rule_results == (
        RuleResult(rule="SICK-001#5", outcome=RuleOutcome.MET),
    )
    with pytest.raises(ValidationError):
        adapter.validate_python({"kind": "approve", "markdown": "Approved."})


def test_review_answer_caps_rule_results() -> None:
    rule = RuleResult(rule="SICK-001#5", outcome=RuleOutcome.CANNOT_TELL)

    ReviewAnswerAction(
        kind="answer", markdown="Ok.", citations=(), rule_results=(rule,) * 24
    )
    with pytest.raises(ValidationError):
        ReviewAnswerAction(
            kind="answer", markdown="Ok.", citations=(), rule_results=(rule,) * 25
        )


def test_review_answer_and_clarify_reject_blank_text() -> None:
    with pytest.raises(ValidationError):
        ReviewAnswerAction(kind="answer", markdown="  ", citations=())
    with pytest.raises(ValidationError):
        ReviewClarifyAction(kind="clarify", question="")


def test_review_model_request_requires_a_block() -> None:
    with pytest.raises(ValidationError):
        _request(blocks=())


@pytest.mark.parametrize(
    "overrides",
    [
        # Retrieved chunks without an attempted retrieval.
        {"retrieved_chunks": (_chunk(),)},
        # No available actions.
        {"available_actions": ()},
        # Repeated actions.
        {"available_actions": (AgentActionKind.ANSWER, AgentActionKind.ANSWER)},
        # Only search, so the model could never end the turn.
        {"available_actions": (AgentActionKind.SEARCH,)},
        # Search offered with no budget left.
        {"remaining_searches": 0},
    ],
)
def test_review_model_request_shares_model_request_validators(
    overrides: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        _request(**overrides)


def test_review_model_request_accepts_consistent_state() -> None:
    request = _request(
        retrieved_chunks=(_chunk(),),
        retrieval_attempted=True,
        available_actions=(AgentActionKind.CLARIFY, AgentActionKind.ANSWER),
        remaining_searches=0,
    )

    assert request.review_date == date(2026, 3, 10)
    assert request.default_top_k == 3


def test_review_handoff_requires_an_attachment() -> None:
    with pytest.raises(ValidationError):
        ReviewHandoffRequest(task="Check my MC.", attachments=())

    request = ReviewHandoffRequest(
        task="Check my MC.",
        attachments=(
            CoordinatorAttachment(
                file_id=uuid4(),
                filename="mc.txt",
                media_type=AttachmentMediaType.TEXT,
                byte_size=10,
                extracted_text="Dr Tan Wei",
            ),
        ),
    )
    assert request.history == ()
