"""Typed requests and actions for the MC and expense review specialists."""

from datetime import date
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from agentic_eval_toyapp.models import (
    AgentActionKind,
    ApiModel,
    ConversationMessage,
    NonEmptyString,
    RetrievedChunk,
    RuleResult,
    SearchAction,
    check_action_budget,
)
from agentic_eval_toyapp.orchestration_models import (
    CoordinatorAttachment,
    CoordinatorText,
)
from agentic_eval_toyapp.report_sources import SourceBlock


class ReviewKind(StrEnum):
    """The kinds of attachment a review specialist checks."""

    MC = "mc"
    EXPENSE = "expense"


class ReviewAnswerAction(ApiModel):
    """Guidance for the employee plus one result for each rule checked."""

    kind: Literal["answer"]
    markdown: NonEmptyString
    citations: tuple[NonEmptyString, ...]
    rule_results: tuple[RuleResult, ...] = Field(default=(), max_length=24)


class ReviewClarifyAction(ApiModel):
    """Ask the employee for a fact the review depends on."""

    kind: Literal["clarify"]
    question: NonEmptyString


ReviewAction = Annotated[
    SearchAction | ReviewAnswerAction | ReviewClarifyAction,
    Field(discriminator="kind"),
]


class ReviewModelRequest(ApiModel):
    """Information exposed to a review provider for one action."""

    system_prompt: NonEmptyString
    task: NonEmptyString
    review_date: date
    history: tuple[ConversationMessage, ...] = ()
    blocks: tuple[SourceBlock, ...] = Field(min_length=1)
    retrieved_chunks: tuple[RetrievedChunk, ...] = ()
    retrieval_attempted: bool = False
    action_feedback: NonEmptyString | None = None
    available_actions: tuple[AgentActionKind, ...] = (
        AgentActionKind.SEARCH,
        AgentActionKind.CLARIFY,
        AgentActionKind.ANSWER,
    )
    model_call_number: int = Field(ge=1)
    remaining_searches: int = Field(ge=0)
    default_top_k: int = Field(default=3, ge=1, le=8)

    @model_validator(mode="after")
    def validate_retrieval_state(self) -> Self:
        """Apply the same retrieval and action-budget rules as policy Q&A."""
        check_action_budget(
            retrieved_chunks=self.retrieved_chunks,
            retrieval_attempted=self.retrieval_attempted,
            available_actions=self.available_actions,
            remaining_searches=self.remaining_searches,
        )
        return self


class ReviewHandoffRequest(ApiModel):
    """Focused review task plus the attachments the coordinator selected."""

    task: CoordinatorText
    history: tuple[ConversationMessage, ...] = ()
    attachments: tuple[CoordinatorAttachment, ...] = Field(min_length=1)
