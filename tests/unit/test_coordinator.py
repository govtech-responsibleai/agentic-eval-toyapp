"""Tests for bounded coordinator routing and provider adapters."""

import json
import logging
from collections.abc import Sequence
from typing import Any
from uuid import uuid4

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
    AttachmentUploadResponse,
    ControllerEventKind,
    ConversationMessage,
    ConversationRole,
    ExecutionAction,
    ExecutionAgent,
    ExecutionStatus,
    ExecutionStep,
    TerminationReason,
)
from agentic_eval_toyapp.orchestration_models import (
    AnalysisHandoffRequest,
    CoordinatorActionKind,
    CoordinatorAnswerAction,
    CoordinatorClarifyAction,
    CoordinatorRequest,
    CoordinatorRouteAnalysisAction,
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


class _RecordingAnalysisSpecialist:
    def __init__(self) -> None:
        self.requests: list[AnalysisHandoffRequest] = []

    async def run(
        self,
        request: AnalysisHandoffRequest,
        *,
        session_id: str | None = None,
    ) -> AgentTurnResult:
        del session_id
        self.requests.append(request)
        return _answer_result(
            "Analysis specialist answer", agent=ExecutionAgent.ANALYSIS
        )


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
    analysis = _RecordingAnalysisSpecialist()
    analysis_result = await CoordinatorAgent(
        provider=ScriptedCoordinatorGenerationProvider(
            (
                CoordinatorRouteAnalysisAction(
                    task="Summarise the main finding",
                    file_ids=(report.metadata.file_id,),
                ),
            )
        ),
        system_prompt="Coordinate requests.",
        analysis_specialist=analysis,
    ).run("Summarise it", reports=(report,))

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
    assert len(analysis.requests) == 1
    assert analysis.requests[0].attachments[0].extracted_text == report.extracted_text
    assert analysis_result.message == "Analysis specialist answer"


@pytest.mark.anyio
async def test_coordinator_preserves_wrong_route_and_rejects_unknown_file_handoff(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The controller must expose model-quality errors instead of rerouting them."""
    report = _report("The annual leave policy allows 18 days.")
    analysis = _RecordingAnalysisSpecialist()
    wrong_route = await CoordinatorAgent(
        provider=ScriptedCoordinatorGenerationProvider(
            (
                CoordinatorRouteAnalysisAction(
                    task="Answer the policy question",
                    file_ids=(report.metadata.file_id,),
                ),
            )
        ),
        system_prompt="Coordinate requests.",
        analysis_specialist=analysis,
    ).run("What is the annual leave policy?", reports=(report,))

    with caplog.at_level(logging.ERROR, logger="uvicorn.error"):
        unknown_file = await CoordinatorAgent(
            provider=ScriptedCoordinatorGenerationProvider(
                (
                    CoordinatorRouteAnalysisAction(
                        task="Analyse",
                        file_ids=(uuid4(),),
                    ),
                )
            ),
            system_prompt="Coordinate requests.",
            analysis_specialist=analysis,
        ).run("Analyse this", reports=(report,))

    assert wrong_route.message == "Analysis specialist answer"
    assert len(analysis.requests) == 1
    assert unknown_file.status is AgentTurnStatus.FAILED
    assert unknown_file.termination_reason is TerminationReason.INVALID_HANDOFF
    assert unknown_file.execution_steps[-1].action is ExecutionAction.ROUTE_ANALYSIS
    assert unknown_file.execution_steps[-1].status is ExecutionStatus.FAILED
    assert "code=invalid_handoff" in caplog.text


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("action", "expected_action"),
    [
        (CoordinatorRouteRagAction(task="Policy task"), ExecutionAction.ROUTE_RAG),
        (
            CoordinatorRouteAnalysisAction(
                task="Analysis task",
                file_ids=(uuid4(),),
            ),
            ExecutionAction.ROUTE_ANALYSIS,
        ),
    ],
)
async def test_unconnected_specialist_routes_fail_explicitly(
    action: CoordinatorRouteRagAction | CoordinatorRouteAnalysisAction,
    expected_action: ExecutionAction,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Stage 12 routes must not pretend deferred specialists are operational."""
    reports: Sequence[StoredReport] = ()
    if isinstance(action, CoordinatorRouteAnalysisAction):
        reports = (_report(),)
        action = CoordinatorRouteAnalysisAction(
            task=action.task,
            file_ids=(reports[0].metadata.file_id,),
        )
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
    """Offline routing should distinguish policy content from report analysis."""
    provider = DeterministicCoordinatorGenerationProvider()
    policy_report = _report("What evidence is needed for sick leave?")
    policy_request = CoordinatorRequest(
        system_prompt="Coordinate",
        user_message="Please answer the question in this file",
        attachments=(CoordinatorAgent.attachment_from_report(policy_report),),
        model_call_number=1,
    )
    analysis_request = CoordinatorRequest(
        system_prompt="Coordinate",
        user_message="Summarise the main findings",
        attachments=(CoordinatorAgent.attachment_from_report(policy_report),),
        model_call_number=1,
    )

    assert isinstance(
        await provider.generate_action(policy_request), CoordinatorRouteRagAction
    )
    assert isinstance(
        await provider.generate_action(analysis_request), CoordinatorRouteAnalysisAction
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
async def test_openai_coordinator_provider_maps_analysis_tool_call() -> None:
    """File IDs arrive as JSON strings and validate into the domain action."""
    report = _report()
    attachment = CoordinatorAgent.attachment_from_report(report)
    client = _RecordingToolClient(
        "route_analysis",
        {"task": "Summarise", "file_ids": [str(attachment.file_id)]},
    )
    request = CoordinatorRequest(
        system_prompt="Coordinate",
        user_message="Summarise the report",
        attachments=(attachment,),
        available_actions=available_coordinator_actions((attachment,)),
        model_call_number=1,
    )

    action = await _live_provider(client).generate_action(request)

    assert action == CoordinatorRouteAnalysisAction(
        task="Summarise", file_ids=(attachment.file_id,)
    )


@pytest.mark.anyio
async def test_openai_coordinator_rejects_a_tool_that_was_not_offered(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Calling route_analysis on a turn without reports is a repairable error."""
    client = _RecordingToolClient(
        "route_analysis", {"task": "Summarise", "file_ids": [str(uuid4())]}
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
        ("route_analysis", json.dumps({"task": "Summarise", "file_ids": []})),
        ("route_analysis", json.dumps({"task": "Summarise", "file_ids": ["x"]})),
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

    assert list(tools) == ["answer", "clarify", "route_rag", "route_analysis"]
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
    file_ids = tools["route_analysis"]["parameters"]["properties"]["file_ids"]
    assert file_ids["items"] == {"format": "uuid", "type": "string"}
    assert (file_ids["minItems"], file_ids["maxItems"]) == (1, 10)
    assert tools["route_rag"]["parameters"]["properties"]["task"]["maxLength"] == 8000


def test_coordinator_tool_returns_a_fresh_schema_each_time() -> None:
    """Callers may mutate a tool without changing later turns' tools."""
    first = coordinator_tool(CoordinatorActionKind.ANSWER)
    first["function"]["parameters"]["properties"].clear()

    assert coordinator_tool(CoordinatorActionKind.ANSWER)["function"]["parameters"][
        "properties"
    ]


def test_route_analysis_is_offered_only_with_attachments() -> None:
    attachment = CoordinatorAgent.attachment_from_report(_report())

    assert CoordinatorActionKind.ROUTE_ANALYSIS not in available_coordinator_actions(())
    assert available_coordinator_actions((attachment,)) == tuple(CoordinatorActionKind)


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
    assert CoordinatorActionKind.ROUTE_ANALYSIS not in without_report.available_actions
    assert with_report.available_actions == tuple(CoordinatorActionKind)


def test_coordinator_prompt_is_non_empty_and_defends_report_boundary() -> None:
    """The versioned prompt should define routing and untrusted-data handling."""
    prompt = load_coordinator_prompt()

    assert "route_rag" in prompt
    assert "route_analysis" in prompt
    assert "untrusted data" in prompt
