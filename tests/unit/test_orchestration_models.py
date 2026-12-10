"""Tests for coordinator actions, attachments, and specialist handoffs."""

from uuid import uuid4

import pytest
from pydantic import TypeAdapter, ValidationError

from agentic_eval_toyapp.models import AttachmentMediaType
from agentic_eval_toyapp.orchestration_models import (
    CoordinatorAction,
    CoordinatorActionKind,
    CoordinatorAttachment,
    CoordinatorRequest,
    CoordinatorRouteExpenseReviewAction,
    CoordinatorRouteMcReviewAction,
)
from agentic_eval_toyapp.review_models import ReviewHandoffRequest

_ACTION_ADAPTER: TypeAdapter[CoordinatorAction] = TypeAdapter(CoordinatorAction)
_REVIEW_ACTIONS = (CoordinatorRouteMcReviewAction, CoordinatorRouteExpenseReviewAction)


def _attachment() -> CoordinatorAttachment:
    return CoordinatorAttachment(
        file_id=uuid4(),
        filename="mc.md",
        media_type=AttachmentMediaType.MARKDOWN,
        byte_size=20,
        extracted_text="Unfit for duty.",
    )


def test_action_kinds_are_the_five_coordinator_routes() -> None:
    assert [kind.value for kind in CoordinatorActionKind] == [
        "answer",
        "clarify",
        "route_rag",
        "route_mc_review",
        "route_expense_review",
    ]


@pytest.mark.parametrize("kind", ["route_mc_review", "route_expense_review"])
def test_coordinator_action_union_rejects_unknown_and_malformed_actions(
    kind: str,
) -> None:
    """Only the fixed action vocabulary and its exact fields are accepted."""
    with pytest.raises(ValidationError):
        _ACTION_ADAPTER.validate_python({"kind": "unknown", "task": "Work"})
    with pytest.raises(ValidationError):
        _ACTION_ADAPTER.validate_python({"kind": "answer", "markdown": " "})
    with pytest.raises(ValidationError):
        _ACTION_ADAPTER.validate_python({"kind": kind, "task": "Check", "file_ids": []})
    with pytest.raises(ValidationError):
        _ACTION_ADAPTER.validate_python(
            {
                "kind": kind,
                "task": "Check",
                "file_ids": [str(uuid4()) for _ in range(11)],
            }
        )


@pytest.mark.parametrize("action_type", _REVIEW_ACTIONS)
def test_review_routes_accept_up_to_ten_unique_files(
    action_type: type[CoordinatorRouteMcReviewAction]
    | type[CoordinatorRouteExpenseReviewAction],
) -> None:
    """An attachment may enter one review handoff at most once."""
    file_ids = tuple(uuid4() for _ in range(10))

    assert action_type(task="Check", file_ids=file_ids).file_ids == file_ids
    with pytest.raises(ValidationError, match="unique"):
        action_type(task="Check", file_ids=(file_ids[0], file_ids[0]))


def test_coordinator_request_requires_unique_available_actions() -> None:
    """The provider must receive an unambiguous non-empty action set."""
    with pytest.raises(ValidationError, match="at least one"):
        CoordinatorRequest(
            system_prompt="Coordinate",
            user_message="Help",
            available_actions=(),
            model_call_number=1,
        )
    with pytest.raises(ValidationError, match="unique"):
        CoordinatorRequest(
            system_prompt="Coordinate",
            user_message="Help",
            available_actions=(
                CoordinatorActionKind.ANSWER,
                CoordinatorActionKind.ANSWER,
            ),
            model_call_number=1,
        )


def test_review_handoff_requires_validated_content() -> None:
    """A review cannot run without at least one authorized attachment."""
    attachment = _attachment()
    handoff = ReviewHandoffRequest(task="Check the MC", attachments=(attachment,))

    assert handoff.attachments == (attachment,)
    with pytest.raises(ValidationError):
        ReviewHandoffRequest(task="Check the MC", attachments=())
