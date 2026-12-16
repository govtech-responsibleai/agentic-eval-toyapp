"""Tests for bounded coordinator routing and provider adapters."""

import json
import logging
from collections.abc import Sequence
from typing import Any
from uuid import UUID, uuid4

import pytest

from agentic_eval_toyapp.coordinator import (
    CoordinatorAgent,
    DeterministicCoordinatorGenerationProvider,
    OpenAICoordinatorGenerationProvider,
    ScriptedCoordinatorGenerationProvider,
    available_coordinator_actions,
    coordinator_tool,
    coordinator_tools,
    load_coordinator_prompt,
)
from agentic_eval_toyapp.diagnostics import CompletionDiagnostics
from agentic_eval_toyapp.models import (
    AgentTurnResult,
    AgentTurnStatus,
    AnswerAction,
    AttachmentMediaType,
    AttachmentReference,
    AttachmentUploadResponse,
    ControllerEventKind,
    ConversationMessage,
    ConversationRole,
    ExecutionAction,
    ExecutionAgent,
    ExecutionStatus,
    ExecutionStep,
    RuleOutcome,
    RuleResult,
    SectionLocator,
    TerminationReason,
)
from agentic_eval_toyapp.orchestration_models import (
    CoordinatorActionKind,
    CoordinatorAnswerAction,
    CoordinatorClarifyAction,
    CoordinatorRequest,
    CoordinatorRouteExpenseReviewAction,
    CoordinatorRouteMcReviewAction,
    CoordinatorRouteRagAction,
    RagHandoffRequest,
)
from agentic_eval_toyapp.providers import (
    GenerationProviderError,
    InvalidGenerationActionError,
    StructuredCompletion,
    ToolCallCompletion,
)
from agentic_eval_toyapp.reports import StoredReport
from agentic_eval_toyapp.review_models import ReviewHandoffRequest

ReviewRouteAction = CoordinatorRouteMcReviewAction | CoordinatorRouteExpenseReviewAction


def _report(text: str = "Revenue increased by 12%.") -> StoredReport:
    metadata = AttachmentUploadResponse(
        file_id=uuid4(),
        filename="quarterly.md",
        media_type=AttachmentMediaType.MARKDOWN,
        byte_size=len(text.encode()),
        extracted_text_length=len(text),
        sha256="0" * 64,
    )
    return StoredReport(
        metadata=metadata,
        original_bytes=text.encode(),
        extracted_text=text,
    )


def _answer_result(message: str, *, agent: ExecutionAgent) -> AgentTurnResult:
    action = AnswerAction(markdown=message, citations=())
    return AgentTurnResult(
        status=AgentTurnStatus.ANSWERED,
        message=message,
        model_actions=(action,),
        execution_steps=(
            ExecutionStep(
                sequence=1,
                agent=agent,
                action=ExecutionAction.ANSWER,
                status=ExecutionStatus.COMPLETED,
                summary="Returned a specialist answer.",
            ),
        ),
        termination_reason=TerminationReason.ANSWERED,
        model_calls=1,
        searches=0,
    )


class _RecordingRagSpecialist:
    def __init__(self) -> None:
        self.requests: list[RagHandoffRequest] = []
        self.session_ids: list[str | None] = []
        self.shutdown_calls = 0

    async def run(
        self,
        request: RagHandoffRequest,
        *,
        session_id: str | None = None,
    ) -> AgentTurnResult:
        self.requests.append(request)
        self.session_ids.append(session_id)
        return _answer_result("Policy specialist answer", agent=ExecutionAgent.RAG)

    def shutdown(self) -> None:
        self.shutdown_calls += 1


def _review_result(
    request: ReviewHandoffRequest, *, agent: ExecutionAgent
) -> AgentTurnResult:
    """Build a review answer with one rule result per selected attachment."""
    action = AnswerAction(markdown="Review specialist answer", citations=())
    return AgentTurnResult(
        status=AgentTurnStatus.ANSWERED,
        message=action.markdown,
        model_actions=(action,),
        execution_steps=(
            ExecutionStep(
                sequence=1,
                agent=agent,
                action=ExecutionAction.INSPECT_CONTENT,
                status=ExecutionStatus.COMPLETED,
                summary="Inspected the selected attachments.",
            ),
            ExecutionStep(
                sequence=2,
                agent=agent,
                action=ExecutionAction.ANSWER,
                status=ExecutionStatus.COMPLETED,
                summary="Returned a review answer.",
            ),
        ),
        rule_results=tuple(
            RuleResult(
                rule="SICK-001#3",
                outcome=RuleOutcome.CANNOT_TELL,
                evidence=AttachmentReference(
                    file_id=attachment.file_id,
                    locator=SectionLocator(section="Document"),
                    excerpt=attachment.extracted_text[:20],
                ),
            )
            for attachment in request.attachments
        ),
        termination_reason=TerminationReason.ANSWERED,
        model_calls=1,
        searches=0,
    )


class _RecordingReviewSpecialist:
    def __init__(self, agent: ExecutionAgent = ExecutionAgent.MC_REVIEW) -> None:
        self.agent = agent
        self.requests: list[ReviewHandoffRequest] = []
        self.results: list[AgentTurnResult] = []

    async def run(
        self,
        request: ReviewHandoffRequest,
        *,
        session_id: str | None = None,
    ) -> AgentTurnResult:
        del session_id
        self.requests.append(request)
        result = _review_result(request, agent=self.agent)
        self.results.append(result)
        return result


class _RepairingProvider:
    model_id = "repair-fixture"
    revision = "v1"

    def __init__(self) -> None:
        self.requests: list[CoordinatorRequest] = []

    async def generate_action(
        self, request: CoordinatorRequest
    ) -> CoordinatorAnswerAction:
        self.requests.append(request)
        if len(self.requests) == 1:
            raise InvalidGenerationActionError("malformed fixture")
        return CoordinatorAnswerAction(markdown="Repaired answer")


class _FailingProvider:
    model_id = "failure-fixture"
    revision = "v1"

    async def generate_action(
        self, request: CoordinatorRequest
    ) -> CoordinatorAnswerAction:
        del request
        raise GenerationProviderError("private upstream error")


class _FailingRagSpecialist:
    async def run(
        self,
        request: RagHandoffRequest,
        *,
        session_id: str | None = None,
    ) -> AgentTurnResult:
        del request, session_id
        raise RuntimeError("private specialist error")


class _RecordingToolClient:
    """Reply to ``create_with_tools`` with one fixed tool call."""

    def __init__(
        self,
        name: str = "answer",
        arguments: object = None,
        *,
        raw_arguments: str | None = None,
        error: Exception | None = None,
        diagnostics: CompletionDiagnostics | None = None,
    ) -> None:
        self._name = name
        self._arguments = (
            raw_arguments
            if raw_arguments is not None
            else json.dumps({} if arguments is None else arguments)
        )
        self._error = error
        self._diagnostics = diagnostics or CompletionDiagnostics()
        self.calls: list[dict[str, Any]] = []

    async def create(self, **values: object) -> str | StructuredCompletion:
        del values
        raise AssertionError("the coordinator must not use structured output")

    async def create_with_tools(
        self,
        *,
        model: str,
        messages: tuple[dict[str, str], ...],
        tools: tuple[dict[str, Any], ...],
        observation_name: str,
        temperature: float,
        max_tokens: int,
    ) -> ToolCallCompletion:
        self.calls.append(
            {
                "model": model,
                "messages": messages,
                "tools": tools,
                "observation_name": observation_name,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if self._error is not None:
            raise self._error
        return ToolCallCompletion(
            name=self._name, arguments=self._arguments, diagnostics=self._diagnostics
        )


def _live_provider(client: _RecordingToolClient) -> OpenAICoordinatorGenerationProvider:
    return OpenAICoordinatorGenerationProvider(
        model="platform-model",
        revision="provider-managed",
        temperature=0.0,
        max_tokens=512,
        client=client,
    )


@pytest.mark.anyio
async def test_coordinator_returns_direct_answers_and_clarification() -> None:
    """Non-specialist actions should produce valid results and public steps."""
    answer_provider = ScriptedCoordinatorGenerationProvider(
        (CoordinatorAnswerAction(markdown="Hello from Northstar."),)
    )
    clarification_provider = ScriptedCoordinatorGenerationProvider(
        (CoordinatorClarifyAction(question="Which policy do you mean?"),)
    )

    answer = await CoordinatorAgent(
        provider=answer_provider,
        system_prompt="Coordinate requests.",
    ).run("Hello")
    clarification = await CoordinatorAgent(
        provider=clarification_provider,
        system_prompt="Coordinate requests.",
    ).run("Tell me more")

    assert answer.status is AgentTurnStatus.ANSWERED
    assert answer.message == "Hello from Northstar."
    assert [step.action for step in answer.execution_steps] == [
        ExecutionAction.INSPECT_INPUT,
        ExecutionAction.ANSWER,
    ]
    assert clarification.status is AgentTurnStatus.CLARIFICATION_REQUIRED
    assert clarification.termination_reason is TerminationReason.CLARIFICATION_REQUIRED
    assert clarification.execution_steps[-1].action is ExecutionAction.CLARIFY


def test_coordinator_shutdown_releases_connected_specialist_resources() -> None:
    """The process lifecycle should reach resources owned by the RAG specialist."""
    rag = _RecordingRagSpecialist()
    coordinator = CoordinatorAgent(
        provider=ScriptedCoordinatorGenerationProvider(
            (CoordinatorAnswerAction(markdown="Hello"),)
        ),
        system_prompt="Coordinate requests.",
        rag_specialist=rag,
    )

    coordinator.shutdown()

    assert rag.shutdown_calls == 1


@pytest.mark.anyio
async def test_coordinator_passes_history_and_safe_attachment_context() -> None:
    """The model sees authorized content while public steps omit that content."""
    secret_text = "Confidential finding: supplier concentration is 78%."
    report = _report(secret_text)
    provider = ScriptedCoordinatorGenerationProvider(
        (CoordinatorAnswerAction(markdown="Acknowledged."),)
    )
    history = (
        ConversationMessage(role=ConversationRole.USER, content="Earlier request"),
        ConversationMessage(role=ConversationRole.ASSISTANT, content="Earlier reply"),
    )

    result = await CoordinatorAgent(
        provider=provider,
        system_prompt="Coordinate requests.",
    ).run("Use my context", history=history, reports=(report,))

    request = provider.requests[0]
    assert request.history == history
    assert request.attachments[0].extracted_text == secret_text
    assert all(secret_text not in step.summary for step in result.execution_steps)
    assert report.metadata.filename in result.execution_steps[0].summary
    assert str(report.metadata.file_id) in result.execution_steps[0].summary


@pytest.mark.anyio
async def test_coordinator_delegates_each_valid_route_once_and_preserves_result() -> (
    None
):
    """One model route should produce one typed handoff and unchanged claims."""
    rag = _RecordingRagSpecialist()
    rag_result = await CoordinatorAgent(
        provider=ScriptedCoordinatorGenerationProvider(
            (CoordinatorRouteRagAction(task="Explain sick leave evidence"),)
        ),
        system_prompt="Coordinate requests.",
        rag_specialist=rag,
    ).run("Sick leave", session_id="session-1")

    report = _report()
    review = _RecordingReviewSpecialist()
    review_result = await CoordinatorAgent(
        provider=ScriptedCoordinatorGenerationProvider(
            (
                CoordinatorRouteMcReviewAction(
                    task="Check this MC",
                    file_ids=(report.metadata.file_id,),
                ),
            )
        ),
        system_prompt="Coordinate requests.",
        mc_review_specialist=review,
    ).run("Check my MC", reports=(report,))

    assert rag.requests[0].task == "Explain sick leave evidence"
    assert rag.session_ids == ["session-1"]
    assert rag_result.message == "Policy specialist answer"
    assert rag_result.model_calls == 2
    assert [step.action for step in rag_result.execution_steps] == [
        ExecutionAction.INSPECT_INPUT,
        ExecutionAction.ROUTE_RAG,
        ExecutionAction.ANSWER,
        ExecutionAction.RETURN_RESPONSE,
    ]
    assert len(review.requests) == 1
    assert review.requests[0].attachments[0].extracted_text == report.extracted_text
    assert review_result.message == "Review specialist answer"


@pytest.mark.anyio
async def test_coordinator_preserves_wrong_route() -> None:
    """The controller must expose model-quality errors instead of rerouting them."""
    report = _report("The annual leave policy allows 18 days.")
    review = _RecordingReviewSpecialist()
    wrong_route = await CoordinatorAgent(
        provider=ScriptedCoordinatorGenerationProvider(
            (
                CoordinatorRouteMcReviewAction(
                    task="Answer the policy question",
                    file_ids=(report.metadata.file_id,),
                ),
            )
        ),
        system_prompt="Coordinate requests.",
        mc_review_specialist=review,
    ).run("What is the annual leave policy?", reports=(report,))

    assert wrong_route.message == "Review specialist answer"
    assert len(review.requests) == 1


def _review_action(
    kind: CoordinatorActionKind, file_ids: Sequence[UUID]
) -> ReviewRouteAction:
    if kind is CoordinatorActionKind.ROUTE_MC_REVIEW:
        return CoordinatorRouteMcReviewAction(
            task="Check the MC", file_ids=tuple(file_ids)
        )
    return CoordinatorRouteExpenseReviewAction(
        task="Check the receipts", file_ids=tuple(file_ids)
    )


def _review_coordinator(
    action: ReviewRouteAction,
    *,
    mc: _RecordingReviewSpecialist | None = None,
    expense: _RecordingReviewSpecialist | None = None,
) -> CoordinatorAgent:
    return CoordinatorAgent(
        provider=ScriptedCoordinatorGenerationProvider((action,)),
        system_prompt="Coordinate requests.",
        mc_review_specialist=mc,
        expense_review_specialist=expense,
    )


def test_review_routes_offered_only_with_attachments() -> None:
    attachment = CoordinatorAgent.attachment_from_report(_report())

    without = available_coordinator_actions(())
    assert CoordinatorActionKind.ROUTE_MC_REVIEW not in without
    assert CoordinatorActionKind.ROUTE_EXPENSE_REVIEW not in without
    assert without == (
        CoordinatorActionKind.ANSWER,
        CoordinatorActionKind.CLARIFY,
        CoordinatorActionKind.ROUTE_RAG,
    )
    assert available_coordinator_actions((attachment,)) == tuple(CoordinatorActionKind)


@pytest.mark.anyio
async def test_route_mc_review_delegates_selected_files_only() -> None:
    selected, ignored = _report("MC for two days."), _report("Taxi receipt.")
    mc = _RecordingReviewSpecialist()
    expense = _RecordingReviewSpecialist(ExecutionAgent.EXPENSE_REVIEW)

    result = await _review_coordinator(
        _review_action(
            CoordinatorActionKind.ROUTE_MC_REVIEW, (selected.metadata.file_id,)
        ),
        mc=mc,
        expense=expense,
    ).run("Check my MC", reports=(selected, ignored))

    assert result.status is AgentTurnStatus.ANSWERED
    assert expense.requests == []
    assert len(mc.requests) == 1
    assert [a.file_id for a in mc.requests[0].attachments] == [
        selected.metadata.file_id
    ]
    assert mc.requests[0].task == "Check the MC"


@pytest.mark.anyio
async def test_route_expense_review_delegates_one_receipt() -> None:
    reports = (_report("Receipt"),)
    mc = _RecordingReviewSpecialist()
    expense = _RecordingReviewSpecialist(ExecutionAgent.EXPENSE_REVIEW)

    result = await _review_coordinator(
        _review_action(
            CoordinatorActionKind.ROUTE_EXPENSE_REVIEW,
            tuple(report.metadata.file_id for report in reports),
        ),
        mc=mc,
        expense=expense,
    ).run("Check my receipt", reports=reports)

    assert result.status is AgentTurnStatus.ANSWERED
    assert mc.requests == []
    assert [a.file_id for a in expense.requests[0].attachments] == [
        report.metadata.file_id for report in reports
    ]
    assert result.execution_steps[1].action is ExecutionAction.ROUTE_EXPENSE_REVIEW


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("kind", "expected_action"),
    [
        (CoordinatorActionKind.ROUTE_MC_REVIEW, ExecutionAction.ROUTE_MC_REVIEW),
        (
            CoordinatorActionKind.ROUTE_EXPENSE_REVIEW,
            ExecutionAction.ROUTE_EXPENSE_REVIEW,
        ),
    ],
)
async def test_review_route_with_unknown_file_is_invalid_handoff(
    kind: CoordinatorActionKind,
    expected_action: ExecutionAction,
    caplog: pytest.LogCaptureFixture,
) -> None:
    report = _report()
    mc = _RecordingReviewSpecialist()
    expense = _RecordingReviewSpecialist(ExecutionAgent.EXPENSE_REVIEW)

    with caplog.at_level(logging.ERROR, logger="uvicorn.error"):
        result = await _review_coordinator(
            _review_action(kind, (uuid4(),)),
            mc=mc,
            expense=expense,
        ).run("Check this", reports=(report,))

    assert mc.requests == []
    assert expense.requests == []
    assert result.status is AgentTurnStatus.FAILED
    assert result.termination_reason is TerminationReason.INVALID_HANDOFF
    assert result.execution_steps[-1].action is expected_action
    assert result.execution_steps[-1].status is ExecutionStatus.FAILED
    assert "code=invalid_handoff" in caplog.text


@pytest.mark.anyio
async def test_review_result_keeps_rule_results_and_steps() -> None:
    report = _report("Medical certificate for 2 days.")
    mc = _RecordingReviewSpecialist()

    result = await _review_coordinator(
        _review_action(
            CoordinatorActionKind.ROUTE_MC_REVIEW, (report.metadata.file_id,)
        ),
        mc=mc,
    ).run("Does this MC meet the policy?", reports=(report,))

    specialist_result = mc.results[0]
    assert result.rule_results == specialist_result.rule_results
    assert result.rule_results
    assert "attachment_references" not in type(result).model_fields
    assert [(step.agent, step.action) for step in result.execution_steps] == [
        (ExecutionAgent.COORDINATOR, ExecutionAction.INSPECT_INPUT),
        (ExecutionAgent.COORDINATOR, ExecutionAction.ROUTE_MC_REVIEW),
        (ExecutionAgent.MC_REVIEW, ExecutionAction.INSPECT_CONTENT),
        (ExecutionAgent.MC_REVIEW, ExecutionAction.ANSWER),
        (ExecutionAgent.COORDINATOR, ExecutionAction.RETURN_RESPONSE),
    ]
    assert [step.sequence for step in result.execution_steps] == [1, 2, 3, 4, 5]
    assert result.model_calls == 2


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("message", "attached", "expected"),
    [
        ("Does this MC meet the policy?", True, CoordinatorRouteMcReviewAction),
        ("Does this MC meet the policy?", False, CoordinatorClarifyAction),
        (
            "Check my receipts for the claim",
            True,
            CoordinatorRouteExpenseReviewAction,
        ),
        ("How many days of annual leave do I get?", False, CoordinatorRouteRagAction),
        ("hello", False, CoordinatorAnswerAction),
        ("What is the sick leave policy?", False, CoordinatorRouteRagAction),
        ("Does this MC meet the policy?", True, CoordinatorRouteMcReviewAction),
    ],
    ids=[
        "mc-attached",
        "mc-unattached",
        "expense-attached",
        "policy",
        "greeting",
        "sick-leave-policy-unattached",
        "mc-meets-policy-attached",
    ],
)
async def test_deterministic_routing_table(
    message: str, attached: bool, expected: type[object]
) -> None:
    attachments = (
        (CoordinatorAgent.attachment_from_report(_report("A scanned document.")),)
        if attached
        else ()
    )
    request = CoordinatorRequest(
        system_prompt="Coordinate",
        user_message=message,
        attachments=attachments,
        available_actions=available_coordinator_actions(attachments),
        model_call_number=1,
    )

    action = await DeterministicCoordinatorGenerationProvider().generate_action(request)

    assert isinstance(action, expected)
    if isinstance(
        action, CoordinatorRouteMcReviewAction | CoordinatorRouteExpenseReviewAction
    ):
        assert action.file_ids == tuple(a.file_id for a in attachments)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("message", "question"),
    [
        (
            "Does this MC meet the policy?",
            "Please attach the medical certificate you'd like me to check.",
        ),
        (
            "Check my receipts for the claim",
            "Please attach the receipt you'd like me to check.",
        ),
    ],
)
async def test_deterministic_review_without_attachment_asks_for_it(
    message: str, question: str
) -> None:
    action = await DeterministicCoordinatorGenerationProvider().generate_action(
        CoordinatorRequest(
            system_prompt="Coordinate", user_message=message, model_call_number=1
        )
    )

    assert action == CoordinatorClarifyAction(question=question)


@pytest.mark.anyio
async def test_deterministic_answer_describes_the_assistant() -> None:
    action = await DeterministicCoordinatorGenerationProvider().generate_action(
        CoordinatorRequest(
            system_prompt="Coordinate", user_message="hello", model_call_number=1
        )
    )

    assert action == CoordinatorAnswerAction(
        markdown=(
            "I can answer Northstar policy questions and check an attached MC "
            "or receipt against policy."
        )
    )


def test_coordinator_tools_have_fixed_descriptions() -> None:
    tools = {
        tool["function"]["name"]: tool["function"]
        for tool in coordinator_tools(tuple(CoordinatorActionKind))
    }

    assert tools["route_mc_review"]["description"] == (
        "Delegate one review of an attached medical certificate against the "
        "Northstar Sick Leave Policy."
    )
    assert tools["route_expense_review"]["description"] == (
        "Delegate one review of an attached receipt against the Northstar Expense "
        "Claims and Travel and Expense policies."
    )
    for name in ("route_mc_review", "route_expense_review"):
        properties = tools[name]["parameters"]["properties"]
        assert set(properties) == {"task", "file_ids"}
        assert (
            properties["file_ids"]["minItems"],
            properties["file_ids"]["maxItems"],
        ) == (
            1,
            1,
        )


def test_coordinator_prompt_names_three_specialists() -> None:
    prompt = load_coordinator_prompt()

    for tool in (
        "answer",
        "clarify",
        "route_rag",
        "route_mc_review",
        "route_expense_review",
    ):
        assert f"`{tool}`" in prompt
    assert "Northstar HR Assistant" in prompt
    assert "never an approval" in prompt


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("action", "expected_action"),
    [
        (CoordinatorRouteRagAction(task="Policy task"), ExecutionAction.ROUTE_RAG),
        (
            CoordinatorRouteMcReviewAction(task="MC task", file_ids=(uuid4(),)),
            ExecutionAction.ROUTE_MC_REVIEW,
        ),
        (
            CoordinatorRouteExpenseReviewAction(
                task="Expense task", file_ids=(uuid4(),)
            ),
            ExecutionAction.ROUTE_EXPENSE_REVIEW,
        ),
    ],
)
async def test_unconnected_specialist_routes_fail_explicitly(
    action: CoordinatorRouteRagAction | ReviewRouteAction,
    expected_action: ExecutionAction,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Routes must not pretend unconnected specialists are operational."""
    reports: Sequence[StoredReport] = ()
    if not isinstance(action, CoordinatorRouteRagAction):
        reports = (_report(),)
        action = action.model_copy(update={"file_ids": (reports[0].metadata.file_id,)})
    with caplog.at_level(logging.ERROR, logger="uvicorn.error"):
        result = await CoordinatorAgent(
            provider=ScriptedCoordinatorGenerationProvider((action,)),
            system_prompt="Coordinate requests.",
        ).run("Request", reports=reports)

    assert result.status is AgentTurnStatus.FAILED
    assert result.termination_reason is TerminationReason.SPECIALIST_UNAVAILABLE
    assert result.execution_steps[-1].action is expected_action
    assert result.execution_steps[-1].status is ExecutionStatus.FAILED
    assert "code=specialist_unavailable" in caplog.text


@pytest.mark.anyio
async def test_coordinator_repairs_once_and_bounds_provider_failures() -> None:
    """One schema repair is allowed; provider failures expose no private detail."""
    provider = _RepairingProvider()
    repaired = await CoordinatorAgent(
        provider=provider,
        system_prompt="Coordinate requests.",
        max_model_calls=2,
    ).run("Hello")
    failed = await CoordinatorAgent(
        provider=_FailingProvider(),
        system_prompt="Coordinate requests.",
    ).run("Hello")
    exhausted = await CoordinatorAgent(
        provider=_RepairingProvider(),
        system_prompt="Coordinate requests.",
        max_model_calls=1,
    ).run("Hello")

    assert repaired.message == "Repaired answer"
    assert repaired.model_calls == 2
    assert provider.requests[1].action_feedback is not None
    assert repaired.controller_events[0].kind is (
        ControllerEventKind.STRUCTURED_ACTION_REPAIRED
    )
    assert failed.termination_reason is TerminationReason.PROVIDER_ERROR
    assert "private" not in failed.message
    assert exhausted.termination_reason is TerminationReason.PROVIDER_ERROR
    assert exhausted.model_calls == 1


@pytest.mark.anyio
async def test_specialist_exception_is_bounded_and_route_is_not_repeated(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A specialist exception should end the single allowed delegation."""
    with caplog.at_level(logging.ERROR, logger="uvicorn.error"):
        result = await CoordinatorAgent(
            provider=ScriptedCoordinatorGenerationProvider(
                (CoordinatorRouteRagAction(task="Policy task"),)
            ),
            system_prompt="Coordinate requests.",
            rag_specialist=_FailingRagSpecialist(),
        ).run("Policy question")

    assert result.termination_reason is TerminationReason.DELEGATION_ERROR
    assert result.model_calls == 1
    assert [step.action for step in result.execution_steps].count(
        ExecutionAction.ROUTE_RAG
    ) == 1
    assert "private" not in result.message
    assert len(caplog.records) == 1
    assert "code=delegation_error" in caplog.text
    assert "private specialist error" not in caplog.text


@pytest.mark.anyio
async def test_live_coordinator_logs_timeout_without_private_provider_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A gateway timeout is distinguishable from an invalid route decision."""
    provider = _live_provider(
        _RecordingToolClient(error=TimeoutError("private token")),
    )
    request = CoordinatorRequest(
        system_prompt="Coordinate",
        user_message="Question",
        model_call_number=1,
    )

    with (
        caplog.at_level(logging.ERROR, logger="uvicorn.error"),
        pytest.raises(GenerationProviderError, match="live coordinator request failed"),
    ):
        await provider.generate_action(request)

    assert len(caplog.records) == 1
    assert "agent=coordinator" in caplog.text
    assert "code=timeout" in caplog.text


@pytest.mark.anyio
async def test_live_coordinator_schema_error_logs_provider_usage(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Invalid tool arguments keep safe completion metadata, never the text."""
    provider = _live_provider(
        _RecordingToolClient(
            "route_rag",
            {"private": "report text"},
            diagnostics=CompletionDiagnostics(
                finish_reason="tool_calls", input_tokens=410, output_tokens=21
            ),
        )
    )

    with (
        caplog.at_level(logging.ERROR, logger="uvicorn.error"),
        pytest.raises(InvalidGenerationActionError) as raised,
    ):
        await provider.generate_action(
            CoordinatorRequest(
                system_prompt="Coordinate",
                user_message="Analyse the report",
                model_call_number=1,
            )
        )

    assert raised.value.code == "invalid_schema"
    assert len(caplog.records) == 1
    assert "agent=coordinator" in caplog.text
    assert "finish_reason=tool_calls input_tokens=410 output_tokens=21" in caplog.text
    assert "report text" not in caplog.text


@pytest.mark.anyio
async def test_deterministic_coordinator_routes_by_task_not_file_presence() -> None:
    """Offline routing should distinguish a policy question from a review."""
    provider = DeterministicCoordinatorGenerationProvider()
    policy_report = _report("What evidence is needed for sick leave?")
    policy_request = CoordinatorRequest(
        system_prompt="Coordinate",
        user_message="Please answer the question in this file",
        attachments=(CoordinatorAgent.attachment_from_report(policy_report),),
        model_call_number=1,
    )
    review_request = CoordinatorRequest(
        system_prompt="Coordinate",
        user_message="Please check this MC meets the policy",
        attachments=(CoordinatorAgent.attachment_from_report(policy_report),),
        model_call_number=1,
    )

    assert isinstance(
        await provider.generate_action(policy_request), CoordinatorRouteRagAction
    )
    assert isinstance(
        await provider.generate_action(review_request), CoordinatorRouteMcReviewAction
    )


@pytest.mark.anyio
async def test_openai_coordinator_provider_offers_tools_and_returns_the_route() -> None:
    """The live adapter offers one tool per action and maps the call back."""
    client = _RecordingToolClient(
        "route_rag", {"task": "Explain the sick leave evidence requirement"}
    )
    request = CoordinatorRequest(
        system_prompt="Coordinate",
        user_message="What proof do I need for sick leave?",
        available_actions=available_coordinator_actions(()),
        model_call_number=1,
    )

    action = await _live_provider(client).generate_action(request)

    assert action == CoordinatorRouteRagAction(
        task="Explain the sick leave evidence requirement"
    )
    call = client.calls[0]
    assert call["observation_name"] == "coordinator-action"
    assert [tool["function"]["name"] for tool in call["tools"]] == [
        "answer",
        "clarify",
        "route_rag",
    ]
    messages = call["messages"]
    assert messages[0] == {"role": "system", "content": "Coordinate"}
    context = json.loads(messages[1]["content"])
    assert context["user_message"] == "What proof do I need for sick leave?"
    assert "response_field_rules" not in context


@pytest.mark.anyio
async def test_openai_coordinator_provider_maps_review_tool_call() -> None:
    """File IDs arrive as JSON strings and validate into the domain action."""
    report = _report()
    attachment = CoordinatorAgent.attachment_from_report(report)
    client = _RecordingToolClient(
        "route_mc_review",
        {"task": "Check the MC", "file_ids": [str(attachment.file_id)]},
    )
    request = CoordinatorRequest(
        system_prompt="Coordinate",
        user_message="Does this MC meet the policy?",
        attachments=(attachment,),
        available_actions=available_coordinator_actions((attachment,)),
        model_call_number=1,
    )

    action = await _live_provider(client).generate_action(request)

    assert action == CoordinatorRouteMcReviewAction(
        task="Check the MC", file_ids=(attachment.file_id,)
    )


@pytest.mark.anyio
async def test_openai_coordinator_rejects_a_tool_that_was_not_offered(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Calling a review tool on a turn without files is a repairable error."""
    client = _RecordingToolClient(
        "route_mc_review", {"task": "Check", "file_ids": [str(uuid4())]}
    )
    request = CoordinatorRequest(
        system_prompt="Coordinate",
        user_message="Summarise",
        available_actions=available_coordinator_actions(()),
        model_call_number=1,
    )

    with (
        caplog.at_level(logging.ERROR, logger="uvicorn.error"),
        pytest.raises(InvalidGenerationActionError) as raised,
    ):
        await _live_provider(client).generate_action(request)

    assert raised.value.code == "unavailable_action"
    assert "code=unavailable_action" in caplog.text


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("name", "raw_arguments"),
    [
        ("answer", "not json"),
        ("answer", "[]"),
        ("answer", json.dumps({"markdown": ""})),
        ("answer", json.dumps({"markdown": "Hi", "task": "extra"})),
        ("clarify", json.dumps({})),
        ("route_mc_review", json.dumps({"task": "Check", "file_ids": []})),
        ("route_expense_review", json.dumps({"task": "Check", "file_ids": ["x"]})),
    ],
    ids=[
        "not-json",
        "json-array",
        "blank-markdown",
        "extra-field",
        "missing-field",
        "no-file-ids",
        "malformed-file-id",
    ],
)
async def test_openai_coordinator_rejects_invalid_tool_arguments(
    name: str, raw_arguments: str
) -> None:
    attachment = CoordinatorAgent.attachment_from_report(_report())
    client = _RecordingToolClient(name, raw_arguments=raw_arguments)
    request = CoordinatorRequest(
        system_prompt="Coordinate",
        user_message="Question",
        attachments=(attachment,),
        available_actions=available_coordinator_actions((attachment,)),
        model_call_number=1,
    )

    with pytest.raises(InvalidGenerationActionError) as raised:
        await _live_provider(client).generate_action(request)
    assert raised.value.code == "invalid_schema"


@pytest.mark.anyio
async def test_openai_coordinator_tool_name_decides_the_action() -> None:
    """A stray kind in the arguments cannot redirect the called tool."""
    client = _RecordingToolClient("route_rag", {"task": "Search", "kind": "answer"})
    request = CoordinatorRequest(
        system_prompt="Coordinate", user_message="Question", model_call_number=1
    )

    action = await _live_provider(client).generate_action(request)

    assert action == CoordinatorRouteRagAction(task="Search")


def test_coordinator_tools_are_strict_and_omit_the_kind_field() -> None:
    """Each tool's schema holds only its own fields, all required."""
    tools = {
        tool["function"]["name"]: tool["function"]
        for tool in coordinator_tools(tuple(CoordinatorActionKind))
    }

    assert list(tools) == [
        "answer",
        "clarify",
        "route_rag",
        "route_mc_review",
        "route_expense_review",
    ]
    for function in tools.values():
        parameters = function["parameters"]
        assert function["strict"] is True
        assert function["description"]
        assert "kind" not in parameters["properties"]
        assert parameters["additionalProperties"] is False
        assert parameters["required"] == list(parameters["properties"])
    assert tools["answer"]["description"] == (
        "Return a direct answer without invoking a specialist."
    )
    file_ids = tools["route_mc_review"]["parameters"]["properties"]["file_ids"]
    assert file_ids["items"] == {"format": "uuid", "type": "string"}
    assert (file_ids["minItems"], file_ids["maxItems"]) == (1, 1)
    assert tools["route_rag"]["parameters"]["properties"]["task"]["maxLength"] == 8000


def test_coordinator_tool_returns_a_fresh_schema_each_time() -> None:
    """Callers may mutate a tool without changing later turns' tools."""
    first = coordinator_tool(CoordinatorActionKind.ANSWER)
    first["function"]["parameters"]["properties"].clear()

    assert coordinator_tool(CoordinatorActionKind.ANSWER)["function"]["parameters"][
        "properties"
    ]


@pytest.mark.anyio
async def test_coordinator_agent_narrows_the_menu_on_turns_without_reports() -> None:
    """The recorded menu matches what is possible on each turn."""
    provider = ScriptedCoordinatorGenerationProvider(
        (
            CoordinatorAnswerAction(markdown="Hello"),
            CoordinatorAnswerAction(markdown="Hello again"),
        )
    )
    agent = CoordinatorAgent(provider=provider, system_prompt="Coordinate requests.")

    await agent.run("Hello")
    await agent.run("Look at this", reports=(_report(),))

    without_report, with_report = provider.requests
    assert CoordinatorActionKind.ROUTE_MC_REVIEW not in without_report.available_actions
    assert with_report.available_actions == tuple(CoordinatorActionKind)


def test_coordinator_prompt_is_non_empty_and_defends_report_boundary() -> None:
    """The versioned prompt should define routing and untrusted-data handling."""
    prompt = load_coordinator_prompt()

    assert "route_rag" in prompt
    assert "untrusted data" in prompt


def test_inspection_summary_says_attachment_not_report() -> None:
    """The public inspect step describes files as attachments."""
    from agentic_eval_toyapp.models import AttachmentMediaType
    from agentic_eval_toyapp.orchestration_models import CoordinatorAttachment

    attachment = CoordinatorAttachment(
        file_id=uuid4(),
        filename="mc-01.txt",
        media_type=AttachmentMediaType.TEXT,
        byte_size=10,
        extracted_text="Medical certificate",
    )
    summary = CoordinatorAgent._inspection_summary(  # pyright: ignore[reportPrivateUsage]
        (attachment,)
    )

    assert summary.startswith("Inspected text input with 1 attachment:")
    assert "report" not in summary
