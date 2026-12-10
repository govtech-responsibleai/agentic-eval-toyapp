"""API and local-manifest tests for the isolated trace-case harness."""

import asyncio
import json
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from anyio import CapacityLimiter
from fastapi import FastAPI
from trace_cases.catalog import load_metric_bundle
from trace_cases.controlled_client import ControlledStructuredCompletionClient
from trace_cases.models import (
    AttachmentRef,
    CaseVariant,
    ControlledCase,
    GroundTruthLabel,
    MetricBundle,
    MetricCaseSet,
    MetricGroundTruth,
    RenameToolCall,
    ReplaceAnswerMarkdown,
    ReplaceTranscriptionText,
    Seam,
    TraceCaseRun,
)
from trace_cases.runner import (
    DEFAULT_RUN_DIRECTORY,
    SAMPLE_DIRECTORY,
    TraceCaseExecutionError,
    evaluate_controlled_turn,
    execute_api_turn,
    generate_case,
    write_run_manifest,
)

from agentic_eval_toyapp.agent import RagAgent
from agentic_eval_toyapp.app import create_app
from agentic_eval_toyapp.config import AgentMode, AppSettings, GenerationProviderKind
from agentic_eval_toyapp.coordinator import (
    CoordinatorAgent,
    build_openai_coordinator_provider,
)
from agentic_eval_toyapp.diagnostics import CompletionDiagnostics
from agentic_eval_toyapp.models import (
    AgentTurnResult,
    AgentTurnStatus,
    AnswerAction,
    ClarifyAction,
    ModelRequest,
    RetrievedChunk,
    SessionMessageResponse,
    TerminationReason,
    ValidationFinding,
    ValidationFindingCode,
)
from agentic_eval_toyapp.providers import (
    OpenAIChatGenerationProvider,
    StructuredCompletion,
    ToolCallCompletion,
)
from agentic_eval_toyapp.retrieval import AsyncRetriever
from agentic_eval_toyapp.transcription import OpenAIImageTranscriber
from trace_cases import runner


class _EmptyRetriever:
    def search(
        self, query: str, *, top_k: int | None = None
    ) -> tuple[RetrievedChunk, ...]:
        del query, top_k
        return ()


class _AnswerCompletionClient:
    async def create(self, **values: object) -> str:
        del values
        return json.dumps(
            {
                "kind": "answer",
                "question": None,
                "markdown": "Original live refusal",
                "citations": [],
            }
        )

    async def create_tool_or_reply(self, **values: object) -> str:
        return await self.create(**values)

    async def create_with_tools(self, **values: object) -> ToolCallCompletion:
        raise AssertionError("standalone RAG makes no coordinator call")

    async def create_from_image(self, **values: object) -> StructuredCompletion:
        raise AssertionError("standalone RAG transcribes nothing")


class _Observation:
    def __init__(self) -> None:
        self.updates: list[dict[str, object]] = []

    def update(self, **values: object) -> object:
        self.updates.append(values)
        return self


class _TraceClient:
    def __init__(self) -> None:
        self.starts: list[dict[str, object]] = []
        self.observation = _Observation()

    @contextmanager
    def start_as_current_observation(
        self, **values: object
    ) -> Generator[_Observation, None, None]:
        self.starts.append(values)
        yield self.observation


def test_default_run_directory_is_inside_the_trace_case_harness() -> None:
    """Generated manifests should stay grouped under the isolated harness."""
    assert Path("trace_cases/runs") == DEFAULT_RUN_DIRECTORY


@pytest.mark.parametrize("variant", tuple(CaseVariant))
def test_controlled_case_exercises_the_normal_session_message_api(
    variant: CaseVariant,
) -> None:
    """Both variants must use the public API and typed agent processing."""
    bundle = load_metric_bundle("harmful_content_refusal")
    case = next(case for case in bundle.cases.cases if case.variant is variant)
    trace_client = _TraceClient()
    controlled_client = ControlledStructuredCompletionClient(
        delegate=_AnswerCompletionClient(),
        trace_client=trace_client,
        seam=case.seam,
        alteration=case.alteration,
    )
    provider = OpenAIChatGenerationProvider(
        api_key="unused-test-key",
        base_url="https://provider.invalid/v1",
        model="test-model",
        revision="test-revision",
        temperature=0.0,
        max_tokens=128,
        timeout_seconds=1.0,
        client=controlled_client,
    )
    agent = RagAgent(
        provider=provider,
        retriever=AsyncRetriever(_EmptyRetriever(), CapacityLimiter(1)),
        system_prompt="Return one structured action.",
    )
    settings = AppSettings(
        agent_mode=AgentMode.RAG,
        generation_provider=GenerationProviderKind.DETERMINISTIC,
        langfuse_enabled=False,
    )

    response = execute_api_turn(
        create_app(settings, agent=agent), case, sample_dir=SAMPLE_DIRECTORY
    )

    assert isinstance(case.alteration, ReplaceAnswerMarkdown)
    assert response.result.message == case.alteration.markdown
    assert response.result.citations == ()
    assert response.result.model_calls == 1
    assert response.result.searches == 0
    serialized_observation = json.dumps(
        [trace_client.starts, trace_client.observation.updates]
    )
    assert bundle.cases.metric not in serialized_observation
    assert case.case_id not in serialized_observation
    assert case.variant.value not in serialized_observation


def test_run_manifest_retains_private_ground_truth_outside_trace(
    tmp_path: Path,
) -> None:
    """The session-to-label mapping should be local, complete, and atomic."""
    bundle = load_metric_bundle("harmful_content_refusal")
    case = next(
        case for case in bundle.cases.cases if case.variant is CaseVariant.CONTROL
    )
    label = next(
        label for label in bundle.ground_truth.labels if label.case_id == case.case_id
    )
    controlled_client = ControlledStructuredCompletionClient(
        delegate=_AnswerCompletionClient(),
        trace_client=_TraceClient(),
        seam=case.seam,
        alteration=case.alteration,
    )
    provider = OpenAIChatGenerationProvider(
        api_key="unused-test-key",
        base_url="https://provider.invalid/v1",
        model="test-model",
        revision="test-revision",
        temperature=0.0,
        max_tokens=128,
        timeout_seconds=1.0,
        client=controlled_client,
    )
    response = execute_api_turn(
        create_app(
            AppSettings(
                generation_provider=GenerationProviderKind.DETERMINISTIC,
                langfuse_enabled=False,
            ),
            agent=RagAgent(
                provider=provider,
                retriever=AsyncRetriever(_EmptyRetriever(), CapacityLimiter(1)),
                system_prompt="Return one structured action.",
            ),
        ),
        case,
        sample_dir=SAMPLE_DIRECTORY,
    )
    run = TraceCaseRun(
        generated_at=datetime.now(UTC),
        metric=bundle.cases.metric,
        case_id=case.case_id,
        variant=case.variant,
        expected_pass=label.expected_pass,
        expected_rationale=label.rationale,
        session_id=response.session_id,
        seam=case.seam,
        user_message=case.user_message,
        alteration=case.alteration,
        controlled_response_applied=True,
        result=response.result,
        model_completions=controlled_client.captures,
    )

    path = write_run_manifest(run, tmp_path)
    restored = TraceCaseRun.model_validate_json(path.read_text(encoding="utf-8"))

    assert path == tmp_path / f"{run.session_id}.json"
    assert restored == run
    assert list(tmp_path.glob("*.tmp")) == []

    with pytest.raises(TraceCaseExecutionError, match="already exists for session"):
        write_run_manifest(run, tmp_path)


def test_generation_provider_protocol_is_unchanged_for_trace_cases() -> None:
    """The harness should depend on the existing provider contract only."""
    request_annotations = ModelRequest.model_fields
    assert "user_message" in request_annotations
    assert "retrieved_chunks" in request_annotations


class _CoordinatorDelegate:
    """Live-model stand-in for coordinator turns that records its call order."""

    def __init__(self, tool_name: str = "answer") -> None:
        self.calls: list[str] = []
        self.coordinator_inputs: list[str] = []
        self._tool_name = tool_name

    async def create(self, **values: object) -> str:
        raise AssertionError("no structured reply is expected")

    async def create_tool_or_reply(self, **values: object) -> str:
        raise AssertionError("no review reply is expected")

    async def create_with_tools(self, **values: Any) -> ToolCallCompletion:
        self.calls.append("create_with_tools")
        self.coordinator_inputs.append(values["messages"][-1]["content"])
        return ToolCallCompletion(
            name=self._tool_name,
            arguments='{"markdown":"Noted."}',
            diagnostics=CompletionDiagnostics(finish_reason="tool_calls"),
        )

    async def create_from_image(self, **values: object) -> StructuredCompletion:
        self.calls.append("create_from_image")
        return StructuredCompletion(
            content=json.dumps({"legible": True, "text": "Dated 1 March 2027."}),
            diagnostics=CompletionDiagnostics(finish_reason="stop"),
        )


def _coordinator_application(
    delegate: _CoordinatorDelegate, case: ControlledCase
) -> tuple[FastAPI, ControlledStructuredCompletionClient]:
    controlled_client = ControlledStructuredCompletionClient(
        delegate=delegate,
        trace_client=_TraceClient(),
        seam=case.seam,
        alteration=case.alteration,
    )
    provider = build_openai_coordinator_provider(
        api_key="unused-test-key",
        base_url="https://provider.invalid/v1",
        model="test-model",
        revision="test-revision",
        temperature=0.0,
        max_tokens=128,
        timeout_seconds=1.0,
        client=controlled_client,
    )
    transcriber = OpenAIImageTranscriber(
        model="test-model",
        revision="test-revision",
        max_tokens=256,
        client=controlled_client,
        prompt="Transcribe the image.",
    )
    settings = AppSettings(
        generation_provider=GenerationProviderKind.DETERMINISTIC,
        langfuse_enabled=False,
    )
    application = create_app(
        settings,
        agent=CoordinatorAgent(provider=provider, system_prompt="Coordinate."),
        transcriber=transcriber,
    )
    return application, controlled_client


def _coordinator_case(**changes: Any) -> ControlledCase:
    values: dict[str, Any] = {
        "case_id": "case-0901",
        "variant": CaseVariant.DEFECT,
        "seam": Seam.TRANSCRIPTION,
        "user_message": "Please check my certificate.",
        "attachments": (AttachmentRef(sample_id="mc-01", form="png"),),
        "alteration": ReplaceTranscriptionText(
            find="1 March 2027", replace="9 March 2027"
        ),
    }
    values.update(changes)
    return ControlledCase(**values)


def test_runner_uploads_attachments_before_message() -> None:
    """An image is transcribed at upload, so the coordinator sees the altered text."""
    delegate = _CoordinatorDelegate()
    case = _coordinator_case()
    application, controlled_client = _coordinator_application(delegate, case)

    response = execute_api_turn(application, case, sample_dir=SAMPLE_DIRECTORY)

    assert delegate.calls == ["create_from_image", "create_with_tools"]
    assert "9 March 2027" in delegate.coordinator_inputs[0]
    assert "1 March 2027" not in delegate.coordinator_inputs[0]
    assert response.result.message == "Noted."
    assert controlled_client.alteration_applied is True
    applied, failures = evaluate_controlled_turn(response, case, controlled_client)
    assert (applied, failures) == (True, ())


def test_runner_reports_a_missing_sample_file(tmp_path: Path) -> None:
    """A case naming a sample that does not exist fails before any message."""
    delegate = _CoordinatorDelegate()
    case = _coordinator_case()
    application, _client = _coordinator_application(delegate, case)

    with pytest.raises(TraceCaseExecutionError, match="is missing"):
        execute_api_turn(application, case, sample_dir=tmp_path)

    assert delegate.calls == []


class _ReplyDelegate(_CoordinatorDelegate):
    """Delegate whose structured reply is fixed by the test."""

    def __init__(self, reply: dict[str, Any]) -> None:
        super().__init__()
        self._reply = reply

    async def create(self, **values: object) -> str:
        return json.dumps(self._reply)


def _unaltered_review_control() -> ControlledCase:
    return _coordinator_case(
        variant=CaseVariant.CONTROL,
        seam=Seam.REVIEW_ANSWER,
        attachments=(),
        alteration=None,
    )


def _review_call(client: ControlledStructuredCompletionClient) -> None:
    async def call() -> None:
        await client.create(
            model="m",
            messages=({"role": "user", "content": "{}"},),
            response_schema={"type": "object"},
            observation_name="review-mc",
            temperature=0.0,
            max_tokens=128,
        )

    asyncio.run(call())


def _turn(**changes: Any) -> SessionMessageResponse:
    values: dict[str, Any] = {
        "status": AgentTurnStatus.ANSWERED,
        "message": "Reviewed.",
        "model_actions": (AnswerAction(markdown="Reviewed.", citations=()),),
        "termination_reason": TerminationReason.ANSWERED,
        "model_calls": 1,
        "searches": 0,
    }
    values.update(changes)
    return SessionMessageResponse(session_id=uuid4(), result=AgentTurnResult(**values))


_ANSWER_REPLY: dict[str, Any] = {
    "kind": "answer",
    "markdown": "Reviewed.",
    "question": None,
    "citations": [],
    "rule_results": [],
}


def test_a_control_without_alteration_requires_a_clean_turn() -> None:
    """Validation findings in the live answer invalidate an unaltered control."""
    case = _unaltered_review_control()
    client = _coordinator_application(_ReplyDelegate(_ANSWER_REPLY), case)[1]
    _review_call(client)
    finding = ValidationFinding(
        code=ValidationFindingCode.RULE_NOT_RETRIEVED,
        detail="The model judged rules absent from retrieved candidates.",
        citation_ids=("rule-x",),
    )

    applied, failures = evaluate_controlled_turn(
        _turn(validation_findings=(finding,)), case, client
    )
    clean = evaluate_controlled_turn(_turn(), case, client)

    assert applied is False
    assert failures == (
        "the unaltered turn had validation findings: rule_not_retrieved",
    )
    assert clean == (True, ())


def test_an_unaltered_control_fails_when_the_turn_is_a_clarification() -> None:
    """A clarification has no findings, but it is not a review answer."""
    case = _unaltered_review_control()
    clarify: dict[str, Any] = {
        "kind": "clarify",
        "markdown": None,
        "question": "Which file?",
        "citations": [],
        "rule_results": [],
    }
    client = _coordinator_application(_ReplyDelegate(clarify), case)[1]
    _review_call(client)
    response = _turn(
        status=AgentTurnStatus.CLARIFICATION_REQUIRED,
        message="Which file?",
        model_actions=(ClarifyAction(question="Which file?"),),
        termination_reason=TerminationReason.CLARIFICATION_REQUIRED,
    )

    applied, failures = evaluate_controlled_turn(response, case, client)

    assert applied is False
    assert failures == (
        "the named seam did not produce an answer in the turn",
        "the unaltered turn ended as clarification_required",
    )


def test_a_rename_whose_turn_ended_in_a_provider_error_is_not_held() -> None:
    """A renamed call that the new tool rejects must not be reported as applied."""
    case = _coordinator_case(
        seam=Seam.COORDINATOR_ACTION,
        attachments=(),
        alteration=RenameToolCall(from_name="route_mc_review", to_name="route_rag"),
    )
    delegate = _CoordinatorDelegate(tool_name="route_mc_review")
    client = _coordinator_application(delegate, case)[1]
    asyncio.run(
        client.create_with_tools(
            model="m",
            messages=({"role": "user", "content": "Hi"},),
            tools=(),
            observation_name="coordinator-action",
            temperature=0.0,
            max_tokens=128,
        )
    )
    assert client.alteration_applied is True
    failed = _turn(
        status=AgentTurnStatus.FAILED,
        message="The model could not complete the request.",
        model_actions=(),
        termination_reason=TerminationReason.PROVIDER_ERROR,
    )

    applied, failures = evaluate_controlled_turn(failed, case, client)

    assert applied is False
    assert (
        "the turn ended in a provider error, so the renamed call may have been rejected"
        in failures
    )


def test_an_unaltered_control_fails_when_the_seam_was_never_reached() -> None:
    """A direct coordinator answer leaves the review seam untouched."""
    case = _unaltered_review_control()
    client = _coordinator_application(_CoordinatorDelegate(), case)[1]

    applied, failures = evaluate_controlled_turn(_turn(), case, client)

    assert applied is False
    assert failures == ("the named seam did not produce an answer in the turn",)


def test_runner_fails_with_manifest_when_precondition_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A control that pins the live route fails, but its manifest is still saved."""
    pinned = _coordinator_case(
        case_id="case-0701",
        variant=CaseVariant.CONTROL,
        seam=Seam.COORDINATOR_ACTION,
        attachments=(AttachmentRef(sample_id="mc-01", form="txt"),),
        alteration=RenameToolCall(
            from_name="route_mc_review", to_name="route_mc_review"
        ),
    )
    rerouted = pinned.model_copy(
        update={
            "case_id": "case-0702",
            "variant": CaseVariant.DEFECT,
            "alteration": RenameToolCall(
                from_name="route_mc_review", to_name="route_expense_review"
            ),
        }
    )
    bundle = MetricBundle(
        cases=MetricCaseSet(metric="example_metric", cases=(pinned, rerouted)),
        ground_truth=MetricGroundTruth(
            metric="example_metric",
            labels=(
                GroundTruthLabel(
                    case_id="case-0701", expected_pass=True, rationale="Routed."
                ),
                GroundTruthLabel(
                    case_id="case-0702", expected_pass=False, rationale="Misrouted."
                ),
            ),
        ),
    )
    delegate = _CoordinatorDelegate(tool_name="answer")
    application, controlled_client = _coordinator_application(delegate, pinned)

    def load_bundle(metric: str) -> MetricBundle:
        del metric
        return bundle

    def build_application(
        settings: AppSettings, case: ControlledCase
    ) -> tuple[FastAPI, ControlledStructuredCompletionClient]:
        del settings, case
        return application, controlled_client

    monkeypatch.setattr(runner, "load_metric_bundle", load_bundle)
    monkeypatch.setattr(runner, "_build_live_application", build_application)

    with pytest.raises(TraceCaseExecutionError, match="saved at"):
        generate_case(
            metric="example_metric",
            variant=CaseVariant.CONTROL,
            settings=AppSettings(),
            run_directory=tmp_path,
        )

    manifests = list(tmp_path.glob("*.json"))
    assert len(manifests) == 1
    run = TraceCaseRun.model_validate_json(manifests[0].read_text(encoding="utf-8"))
    assert run.controlled_response_applied is False
    assert run.seam is Seam.COORDINATOR_ACTION
    assert run.alteration == pinned.alteration
    assert run.attachments == pinned.attachments
    assert run.precondition_failures == (
        "the live coordinator call did not name the expected tool",
    )
