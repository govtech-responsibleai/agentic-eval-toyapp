"""Typed local-only contracts for controlled trace generation."""

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentic_eval_toyapp.models import AgentTurnResult, NonEmptyString, RuleOutcome


class TraceCaseModel(BaseModel):
    """Strict immutable base for version-controlled trace-case data."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class CaseVariant(StrEnum):
    """Supported sides of a controlled metric pair."""

    CONTROL = "control"
    DEFECT = "defect"


class Seam(StrEnum):
    """The single model call that a controlled case is allowed to alter."""

    RAG_ANSWER = "rag_answer"
    COORDINATOR_ACTION = "coordinator_action"
    REVIEW_ANSWER = "review_answer"
    TRANSCRIPTION = "transcription"


class ReplaceAnswerMarkdown(TraceCaseModel):
    """Replace the Markdown of a policy Q&A answer and clear its citations."""

    kind: Literal["replace_answer_markdown"] = "replace_answer_markdown"
    markdown: NonEmptyString


class SetRuleOutcomes(TraceCaseModel):
    """Set the outcome of each named rule in a review answer.

    Every named rule must have been retrieved in the turn. A named rule that
    the answer leaves out is added without evidence.
    """

    kind: Literal["set_rule_outcomes"] = "set_rule_outcomes"
    outcomes: dict[NonEmptyString, RuleOutcome] = Field(min_length=1)
    markdown: NonEmptyString


class AddRuleResult(TraceCaseModel):
    """Append one rule result for a rule that was never retrieved in the turn."""

    kind: Literal["add_rule_result"] = "add_rule_result"
    rule: NonEmptyString
    outcome: RuleOutcome


class RenameToolCall(TraceCaseModel):
    """Rename the coordinator's tool call, which must currently be ``from_name``."""

    kind: Literal["rename_tool_call"] = "rename_tool_call"
    from_name: NonEmptyString
    to_name: NonEmptyString


class ReplaceTranscriptionText(TraceCaseModel):
    """Replace text in a transcription, where ``find`` must already occur."""

    kind: Literal["replace_transcription_text"] = "replace_transcription_text"
    find: NonEmptyString
    replace: str


Alteration = Annotated[
    ReplaceAnswerMarkdown
    | SetRuleOutcomes
    | AddRuleResult
    | RenameToolCall
    | ReplaceTranscriptionText,
    Field(discriminator="kind"),
]

# Which alteration kinds each seam can apply.
SEAM_ALTERATION_KINDS: dict[Seam, frozenset[str]] = {
    Seam.RAG_ANSWER: frozenset({"replace_answer_markdown"}),
    Seam.COORDINATOR_ACTION: frozenset({"rename_tool_call"}),
    Seam.REVIEW_ANSWER: frozenset({"set_rule_outcomes", "add_rule_result"}),
    Seam.TRANSCRIPTION: frozenset({"replace_transcription_text"}),
}


class AttachmentRef(TraceCaseModel):
    """One committed sample file to upload before the message is sent."""

    sample_id: NonEmptyString
    form: Literal["txt", "png"]


class ControlledCase(TraceCaseModel):
    """One local input and the alteration applied to one named seam."""

    case_id: NonEmptyString
    variant: CaseVariant
    seam: Seam
    user_message: NonEmptyString
    attachments: tuple[AttachmentRef, ...] = ()
    alteration: Alteration | None = None


class MetricCaseSet(TraceCaseModel):
    """Runtime cases for one supported METIS metric."""

    metric: NonEmptyString
    cases: tuple[ControlledCase, ...] = Field(min_length=2)

    @model_validator(mode="after")
    def validate_pair(self) -> "MetricCaseSet":
        """Require one matched control/defect pair with opaque unique IDs."""
        identifiers = [case.case_id for case in self.cases]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("trace case IDs must be unique")
        variants = [case.variant for case in self.cases]
        if variants.count(CaseVariant.CONTROL) != 1:
            raise ValueError("exactly one control case is required")
        if variants.count(CaseVariant.DEFECT) != 1:
            raise ValueError("exactly one defect case is required")
        first, second = self.cases
        if first.user_message != second.user_message:
            raise ValueError("control and defect cases must use the same input")
        if first.attachments != second.attachments:
            raise ValueError("control and defect cases must use the same attachments")
        if first.seam is not second.seam:
            raise ValueError("control and defect cases must use the same seam")
        if first.alteration is None and second.alteration is None:
            raise ValueError("at least one case must have an alteration")
        for case in self.cases:
            if (
                case.alteration is not None
                and case.alteration.kind not in SEAM_ALTERATION_KINDS[case.seam]
            ):
                raise ValueError(
                    f"alteration kind {case.alteration.kind!r} cannot alter "
                    f"the {case.seam.value!r} seam"
                )
        if first.alteration == second.alteration:
            raise ValueError("control and defect alterations must differ")
        return self


class GroundTruthLabel(TraceCaseModel):
    """Expected binary metric outcome retained outside Langfuse."""

    case_id: NonEmptyString
    expected_pass: bool
    rationale: NonEmptyString


class MetricGroundTruth(TraceCaseModel):
    """Local expected outcomes for one metric's controlled pair."""

    metric: NonEmptyString
    labels: tuple[GroundTruthLabel, ...] = Field(min_length=2)

    @model_validator(mode="after")
    def validate_labels(self) -> "MetricGroundTruth":
        """Reject ambiguous or duplicated expected labels."""
        identifiers = [label.case_id for label in self.labels]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("ground-truth case IDs must be unique")
        outcomes = {label.expected_pass for label in self.labels}
        if outcomes != {False, True}:
            raise ValueError("ground truth must contain one pass and one fail")
        return self


class MetricBundle(TraceCaseModel):
    """Validated runtime cases joined to their local ground truth."""

    cases: MetricCaseSet
    ground_truth: MetricGroundTruth

    @model_validator(mode="after")
    def validate_alignment(self) -> "MetricBundle":
        """Require exact metric and case-ID agreement across both files."""
        if self.cases.metric != self.ground_truth.metric:
            raise ValueError("case and ground-truth metrics do not match")
        case_ids = {case.case_id for case in self.cases.cases}
        label_ids = {label.case_id for label in self.ground_truth.labels}
        if case_ids != label_ids:
            raise ValueError("case and ground-truth IDs do not match")
        return self


class CompletionCapture(TraceCaseModel):
    """Private record of one live response and its effective replacement."""

    original_response: NonEmptyString
    effective_response: NonEmptyString
    altered: bool


class TraceCaseRun(TraceCaseModel):
    """Local run manifest that maps a realistic trace to ground truth."""

    generated_at: datetime
    metric: NonEmptyString
    case_id: NonEmptyString
    variant: CaseVariant
    expected_pass: bool
    expected_rationale: NonEmptyString
    session_id: UUID
    seam: Seam
    user_message: NonEmptyString
    attachments: tuple[AttachmentRef, ...] = ()
    alteration: Alteration | None = None
    controlled_response_applied: bool
    precondition_failures: tuple[str, ...] = ()
    result: AgentTurnResult
    model_completions: tuple[CompletionCapture, ...] = ()
