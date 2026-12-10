"""Typed coordinator decisions and specialist handoff contracts."""

from enum import StrEnum
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import Field, StringConstraints, model_validator

from agentic_eval_toyapp.models import (
    ApiModel,
    AttachmentMediaType,
    ConversationMessage,
    FilenameString,
    NonEmptyString,
)

CoordinatorText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=8_000),
]


class CoordinatorActionKind(StrEnum):
    """Model-owned decisions available to the coordinator."""

    ANSWER = "answer"
    CLARIFY = "clarify"
    ROUTE_RAG = "route_rag"
    ROUTE_MC_REVIEW = "route_mc_review"
    ROUTE_EXPENSE_REVIEW = "route_expense_review"


class CoordinatorAttachmentPage(ApiModel):
    """Extracted text retained for one source PDF page."""

    page_number: int = Field(ge=1)
    text: NonEmptyString


class CoordinatorAttachment(ApiModel):
    """Authorized attachment content supplied to the coordinator for one turn."""

    file_id: UUID
    filename: FilenameString
    media_type: AttachmentMediaType
    byte_size: int = Field(gt=0)
    extracted_text: NonEmptyString
    pages: tuple[CoordinatorAttachmentPage, ...] = ()
    # Tells the model whether the text was read from the file itself or
    # transcribed from an image by an earlier model call.
    text_origin: Literal["extracted", "transcribed"] = "extracted"


class CoordinatorAnswerAction(ApiModel):
    """Return a direct answer without invoking a specialist."""

    kind: Literal["answer"] = "answer"
    markdown: CoordinatorText


class CoordinatorClarifyAction(ApiModel):
    """Ask for information required before selecting a route."""

    kind: Literal["clarify"] = "clarify"
    question: CoordinatorText


class CoordinatorRouteRagAction(ApiModel):
    """Delegate one focused policy task to the RAG specialist."""

    kind: Literal["route_rag"] = "route_rag"
    task: CoordinatorText


# A review route selects exactly one attachment. The field stays a list so the
# tool schema and traces keep their shape. Uniqueness is checked by a validator
# rather than the schema, so the strict tool schema keeps to the array keywords
# that the live gateway already accepts.
ReviewFileIds = Annotated[tuple[UUID, ...], Field(min_length=1, max_length=1)]


def _require_unique_file_ids(file_ids: tuple[UUID, ...]) -> None:
    """Prevent the same attachment from entering one handoff more than once."""
    if len(file_ids) != len(set(file_ids)):
        raise ValueError("file_ids must be unique")


class CoordinatorRouteMcReviewAction(ApiModel):
    """Delegate one review of an attached medical certificate against the Northstar Sick Leave Policy."""

    kind: Literal["route_mc_review"] = "route_mc_review"
    task: CoordinatorText
    file_ids: ReviewFileIds

    @model_validator(mode="after")
    def validate_unique_file_ids(self) -> Self:
        """Reject a handoff that names one attachment twice."""
        _require_unique_file_ids(self.file_ids)
        return self


class CoordinatorRouteExpenseReviewAction(ApiModel):
    """Delegate one review of an attached receipt against the Northstar Expense Claims and Travel and Expense policies."""

    kind: Literal["route_expense_review"] = "route_expense_review"
    task: CoordinatorText
    file_ids: ReviewFileIds

    @model_validator(mode="after")
    def validate_unique_file_ids(self) -> Self:
        """Reject a handoff that names one attachment twice."""
        _require_unique_file_ids(self.file_ids)
        return self


CoordinatorAction = Annotated[
    CoordinatorAnswerAction
    | CoordinatorClarifyAction
    | CoordinatorRouteRagAction
    | CoordinatorRouteMcReviewAction
    | CoordinatorRouteExpenseReviewAction,
    Field(discriminator="kind"),
]


class CoordinatorRequest(ApiModel):
    """Bounded public context exposed for one coordinator decision."""

    system_prompt: NonEmptyString
    user_message: NonEmptyString
    history: tuple[ConversationMessage, ...] = ()
    attachments: tuple[CoordinatorAttachment, ...] = ()
    available_actions: tuple[CoordinatorActionKind, ...] = tuple(CoordinatorActionKind)
    action_feedback: NonEmptyString | None = None
    model_call_number: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_available_actions(self) -> Self:
        """Require a non-empty, unambiguous action vocabulary."""
        if not self.available_actions:
            raise ValueError("at least one available action is required")
        if len(self.available_actions) != len(set(self.available_actions)):
            raise ValueError("available actions must be unique")
        return self


class RagHandoffRequest(ApiModel):
    """Focused policy task passed by the coordinator to the RAG specialist."""

    task: CoordinatorText
    history: tuple[ConversationMessage, ...] = ()
