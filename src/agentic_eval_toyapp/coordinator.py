"""Bounded coordinator routing for direct and specialist-backed turns."""

import json
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol, cast, runtime_checkable

from pydantic import TypeAdapter, ValidationError

from agentic_eval_toyapp.diagnostics import log_failure, log_provider_failure
from agentic_eval_toyapp.models import (
    AgentTurnResult,
    AgentTurnStatus,
    AnswerAction,
    ApiModel,
    ClarifyAction,
    ControllerEvent,
    ControllerEventKind,
    ConversationMessage,
    ExecutionAction,
    ExecutionAgent,
    ExecutionStatus,
    ExecutionStep,
    TerminationReason,
)
from agentic_eval_toyapp.multi_agent_tracing import (
    CoordinatorTrace,
    CoordinatorTraceRecorder,
    NoOpCoordinatorTraceRecorder,
)
from agentic_eval_toyapp.orchestration_models import (
    CoordinatorAction,
    CoordinatorActionKind,
    CoordinatorAnswerAction,
    CoordinatorAttachment,
    CoordinatorAttachmentPage,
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
    OpenAICompatibleChatClient,
    ToolCallingCompletionClient,
    make_object_schemas_strict,
)
from agentic_eval_toyapp.reports import StoredReport
from agentic_eval_toyapp.review import EXPENSE_REVIEW_PROFILE, MC_REVIEW_PROFILE
from agentic_eval_toyapp.review_models import ReviewHandoffRequest

DEFAULT_COORDINATOR_PROMPT_PATH = Path(__file__).parent / "prompts" / "coordinator.md"
_COORDINATOR_ACTION_ADAPTER: TypeAdapter[CoordinatorAction] = TypeAdapter(
    CoordinatorAction
)


class CoordinatorPromptLoadError(ValueError):
    """Raised when the coordinator prompt is unavailable or blank."""


def load_coordinator_prompt(
    path: Path = DEFAULT_COORDINATOR_PROMPT_PATH,
) -> str:
    """Read the version-controlled coordinator instructions."""
    try:
        prompt = path.read_text(encoding="utf-8").strip()
    except OSError as error:
        raise CoordinatorPromptLoadError(
            f"could not read coordinator prompt: {path}"
        ) from error
    if not prompt:
        raise CoordinatorPromptLoadError(f"coordinator prompt is blank: {path}")
    return prompt


@runtime_checkable
class CoordinatorGenerationProvider(Protocol):
    """Select one validated coordinator decision from public turn context."""

    @property
    def model_id(self) -> str:
        """Return the model or fixture identifier."""
        ...

    @property
    def revision(self) -> str:
        """Return the model or fixture revision."""
        ...

    async def generate_action(self, request: CoordinatorRequest) -> CoordinatorAction:
        """Return exactly one coordinator action."""
        ...


class RagSpecialist(Protocol):
    """Future RAG delegation boundary implemented in Stage 13."""

    async def run(
        self,
        request: RagHandoffRequest,
        *,
        session_id: str | None = None,
    ) -> AgentTurnResult:
        """Run one focused policy task."""
        ...


class ReviewSpecialist(Protocol):
    """MC or expense review boundary receiving coordinator-selected files."""

    async def run(
        self,
        request: ReviewHandoffRequest,
        *,
        session_id: str | None = None,
    ) -> AgentTurnResult:
        """Run one bounded review over the selected attachments."""
        ...


@runtime_checkable
class ShutdownableSpecialist(Protocol):
    """Optional lifecycle hook for specialist-owned resources."""

    def shutdown(self) -> None:
        """Release process-level specialist resources."""
        ...


_ACTION_MODELS: dict[CoordinatorActionKind, type[ApiModel]] = {
    CoordinatorActionKind.ANSWER: CoordinatorAnswerAction,
    CoordinatorActionKind.CLARIFY: CoordinatorClarifyAction,
    CoordinatorActionKind.ROUTE_RAG: CoordinatorRouteRagAction,
    CoordinatorActionKind.ROUTE_MC_REVIEW: CoordinatorRouteMcReviewAction,
    CoordinatorActionKind.ROUTE_EXPENSE_REVIEW: CoordinatorRouteExpenseReviewAction,
}
_REVIEW_ACTIONS = frozenset(
    {
        CoordinatorActionKind.ROUTE_MC_REVIEW,
        CoordinatorActionKind.ROUTE_EXPENSE_REVIEW,
    }
)


def coordinator_tool(kind: CoordinatorActionKind) -> dict[str, Any]:
    """Build one strict function tool from a coordinator action model.

    The tool's name carries the action kind, so ``kind`` is removed from the
    parameters, and the model's docstring becomes the tool description.
    """
    model = _ACTION_MODELS[kind]
    parameters = model.model_json_schema()
    description = str(parameters.pop("description", "")).strip()
    parameters.pop("title", None)
    properties = cast(dict[str, Any], parameters["properties"])
    properties.pop("kind", None)
    for field_schema in properties.values():
        cast(dict[str, Any], field_schema).pop("title", None)
    make_object_schemas_strict(parameters)
    return {
        "type": "function",
        "function": {
            "name": kind.value,
            "description": description,
            "parameters": parameters,
            "strict": True,
        },
    }


def coordinator_tools(
    available_actions: Sequence[CoordinatorActionKind],
) -> tuple[dict[str, Any], ...]:
    """Return the tools for only the actions offered on this turn."""
    return tuple(coordinator_tool(kind) for kind in available_actions)


def available_coordinator_actions(
    attachments: Sequence[CoordinatorAttachment],
) -> tuple[CoordinatorActionKind, ...]:
    """Offer the review routes only when the turn has files to review."""
    return tuple(
        kind
        for kind in CoordinatorActionKind
        if attachments or kind not in _REVIEW_ACTIONS
    )


class OpenAICoordinatorGenerationProvider:
    """Select coordinator decisions through an OpenAI-compatible endpoint."""

    def __init__(
        self,
        *,
        model: str,
        revision: str,
        temperature: float,
        max_tokens: int,
        client: ToolCallingCompletionClient,
    ) -> None:
        if not model.strip() or not revision.strip():
            raise ValueError("model and revision must not be blank")
        if not 0.0 <= temperature <= 2.0:
            raise ValueError("temperature must be between 0 and 2")
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        self._model_id = model.strip()
        self._revision = revision.strip()
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = client

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def revision(self) -> str:
        return self._revision

    async def generate_action(self, request: CoordinatorRequest) -> CoordinatorAction:
        """Offer the available actions as tools and validate the one called."""
        context = {
            "task": "Choose exactly one next action for this user turn.",
            "action_feedback": request.action_feedback,
            "user_message": request.user_message,
            "conversation_history": [
                message.model_dump(mode="json") for message in request.history
            ],
            "attachments": [
                attachment.model_dump(mode="json") for attachment in request.attachments
            ],
            "model_call_number": request.model_call_number,
        }
        messages = (
            {"role": "system", "content": request.system_prompt},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
        )
        started_at = perf_counter()
        try:
            completion = await self._client.create_with_tools(
                model=self._model_id,
                messages=messages,
                tools=coordinator_tools(request.available_actions),
                observation_name="coordinator-action",
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            )
        except GenerationProviderError as error:
            log_provider_failure(
                agent="coordinator",
                model=self._model_id,
                attempt=request.model_call_number,
                max_tokens=self._max_tokens,
                started_at=started_at,
                error=error,
                code=error.code,
                completion=error.completion,
            )
            raise
        except Exception as error:
            log_provider_failure(
                agent="coordinator",
                model=self._model_id,
                attempt=request.model_call_number,
                max_tokens=self._max_tokens,
                started_at=started_at,
                error=error,
            )
            raise GenerationProviderError("live coordinator request failed") from error
        offered = {kind.value for kind in request.available_actions}
        if completion.name not in offered:
            error = InvalidGenerationActionError(
                "live model called a coordinator tool that was not offered",
                code="unavailable_action",
            )
            log_provider_failure(
                agent="coordinator",
                model=self._model_id,
                attempt=request.model_call_number,
                max_tokens=self._max_tokens,
                started_at=started_at,
                error=error,
                code="unavailable_action",
                completion=completion.diagnostics,
            )
            raise error
        try:
            arguments: object = json.loads(completion.arguments)
            if not isinstance(arguments, dict):
                raise ValueError("tool arguments must be a JSON object")
            payload = {**cast(dict[str, Any], arguments), "kind": completion.name}
            return _COORDINATOR_ACTION_ADAPTER.validate_python(payload)
        except (ValidationError, ValueError) as error:
            log_provider_failure(
                agent="coordinator",
                model=self._model_id,
                attempt=request.model_call_number,
                max_tokens=self._max_tokens,
                started_at=started_at,
                error=error,
                code="invalid_schema",
                completion=completion.diagnostics,
            )
            raise InvalidGenerationActionError(
                "live model returned invalid coordinator tool arguments",
                code="invalid_schema",
            ) from error


class ScriptedCoordinatorGenerationProvider:
    """Return a fixed coordinator sequence for deterministic offline tests."""

    def __init__(
        self,
        actions: Sequence[CoordinatorAction],
        *,
        model_id: str = "scripted-coordinator-fixture",
        revision: str = "v1",
    ) -> None:
        if not actions:
            raise ValueError("at least one scripted action is required")
        self._actions = tuple(actions)
        self._model_id = model_id.strip()
        self._revision = revision.strip()
        if not self._model_id or not self._revision:
            raise ValueError("model_id and revision must not be blank")
        self._position = 0
        self._requests: list[CoordinatorRequest] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def revision(self) -> str:
        return self._revision

    @property
    def requests(self) -> tuple[CoordinatorRequest, ...]:
        """Return immutable request history for assertions."""
        return tuple(self._requests)

    async def generate_action(self, request: CoordinatorRequest) -> CoordinatorAction:
        self._requests.append(request)
        if self._position >= len(self._actions):
            raise GenerationProviderError("scripted action sequence is exhausted")
        action = self._actions[self._position]
        self._position += 1
        return action


class DeterministicCoordinatorGenerationProvider:
    """Provide reproducible routing for offline development and CI."""

    _MC_TERMS = frozenset({"mc", "medical", "certificate", "sick"})
    _EXPENSE_TERMS = frozenset({"receipt", "receipts", "claim", "expense", "reimburse"})
    _REVIEW_TERMS = frozenset({"check", "review", "meet", "valid"})
    _POLICY_TERMS = frozenset(
        {
            "policy",
            "leave",
            "remote",
            "expense",
            "claim",
            "data",
            "security",
            "sick",
            "receipt",
            "learning",
            "benefit",
            "conduct",
            "travel",
            "overtime",
        }
    )

    @property
    def model_id(self) -> str:
        return "deterministic-coordinator-provider"

    @property
    def revision(self) -> str:
        return "v1"

    async def generate_action(self, request: CoordinatorRequest) -> CoordinatorAction:
        """Route using transparent fixtures rather than stochastic inference."""
        message = request.user_message.casefold()
        history = " ".join(item.content.casefold() for item in request.history)
        report_text = " ".join(
            attachment.extracted_text.casefold() for attachment in request.attachments
        )
        message_terms = set(message.replace("?", " ").replace(".", " ").split())
        combined_terms = set(
            f"{message} {history} {report_text}".replace("?", " ")
            .replace(".", " ")
            .split()
        )

        file_ids = tuple(attachment.file_id for attachment in request.attachments)
        # The review branches run before the policy branch, so "sick" or
        # "receipt" with a review term reaches a reviewer when files are attached.
        asks_for_review = bool(message_terms & self._REVIEW_TERMS)
        if asks_for_review and message_terms & self._MC_TERMS:
            if not file_ids:
                return CoordinatorClarifyAction(
                    question=(
                        "Please attach the medical certificate you'd like me to check."
                    )
                )
            return CoordinatorRouteMcReviewAction(
                task=request.user_message, file_ids=file_ids
            )
        if asks_for_review and message_terms & self._EXPENSE_TERMS:
            if not file_ids:
                return CoordinatorClarifyAction(
                    question="Please attach the receipts you'd like me to check."
                )
            return CoordinatorRouteExpenseReviewAction(
                task=request.user_message, file_ids=file_ids
            )
        if combined_terms & self._POLICY_TERMS:
            focused_task = request.user_message
            if not (message_terms & self._POLICY_TERMS) and request.attachments:
                focused_task = request.attachments[0].extracted_text[:8_000]
            return CoordinatorRouteRagAction(task=focused_task)
        if message.strip() in {"help", "can you help", "tell me more"}:
            return CoordinatorClarifyAction(
                question=(
                    "What would you like help with: a Northstar policy question, "
                    "or a check of an attached MC or receipts?"
                )
            )
        return CoordinatorAnswerAction(
            markdown=(
                "I can answer Northstar policy questions and check an attached MC "
                "or receipts against policy."
            )
        )


class CoordinatorAgent:
    """Inspect one turn, select one route, and enforce delegation boundaries."""

    def __init__(
        self,
        *,
        provider: CoordinatorGenerationProvider,
        system_prompt: str,
        max_model_calls: int = 2,
        rag_specialist: RagSpecialist | None = None,
        mc_review_specialist: ReviewSpecialist | None = None,
        expense_review_specialist: ReviewSpecialist | None = None,
        trace_recorder: CoordinatorTraceRecorder | None = None,
    ) -> None:
        if not system_prompt.strip():
            raise ValueError("system_prompt must not be blank")
        if max_model_calls < 1:
            raise ValueError("max_model_calls must be at least 1")
        self._provider = provider
        self._system_prompt = system_prompt.strip()
        self._max_model_calls = max_model_calls
        self._rag_specialist = rag_specialist
        self._mc_review_specialist = mc_review_specialist
        self._expense_review_specialist = expense_review_specialist
        self._trace_recorder = trace_recorder or NoOpCoordinatorTraceRecorder()

    @property
    def tracing_enabled(self) -> bool:
        """Return whether coordinator turns are exported to Langfuse."""
        return self._trace_recorder.enabled

    def shutdown(self) -> None:
        """Release resources owned by connected specialists."""
        for specialist in (
            self._rag_specialist,
            self._mc_review_specialist,
            self._expense_review_specialist,
        ):
            if isinstance(specialist, ShutdownableSpecialist):
                specialist.shutdown()
        self._trace_recorder.shutdown()

    async def run(
        self,
        user_message: str,
        *,
        history: Sequence[ConversationMessage] = (),
        session_id: str | None = None,
        reports: Sequence[StoredReport] = (),
    ) -> AgentTurnResult:
        """Run one coordinator decision and at most one specialist delegation."""
        stripped_message = user_message.strip()
        if not stripped_message:
            raise ValueError("user_message must not be blank")
        async with self._trace_recorder.start_turn(
            session_id=session_id,
            user_message=stripped_message,
            history_message_count=len(history),
        ) as trace:
            result = await self._execute_turn(
                stripped_message,
                history=history,
                session_id=session_id,
                reports=reports,
                trace=trace,
            )
            trace.complete(result)
            return result

    async def _execute_turn(
        self,
        user_message: str,
        *,
        history: Sequence[ConversationMessage],
        session_id: str | None,
        reports: Sequence[StoredReport],
        trace: CoordinatorTrace,
    ) -> AgentTurnResult:
        """Execute the selected action while retaining one trace root."""
        attachments = tuple(self.attachment_from_report(report) for report in reports)
        trace.inspect_input(attachments)
        steps = [
            ExecutionStep(
                sequence=1,
                agent=ExecutionAgent.COORDINATOR,
                action=ExecutionAction.INSPECT_INPUT,
                status=ExecutionStatus.COMPLETED,
                summary=self._inspection_summary(attachments),
            )
        ]
        action_feedback: str | None = None
        repair_pending = False
        controller_events: list[ControllerEvent] = []

        for model_call_number in range(1, self._max_model_calls + 1):
            request = CoordinatorRequest(
                system_prompt=self._system_prompt,
                user_message=user_message,
                history=tuple(history),
                attachments=attachments,
                available_actions=available_coordinator_actions(attachments),
                action_feedback=action_feedback,
                model_call_number=model_call_number,
            )
            with trace.model_action(
                request, model=self._provider.model_id
            ) as model_trace:
                try:
                    action = await self._provider.generate_action(request)
                except InvalidGenerationActionError as error:
                    model_trace.fail(error.code)
                    if repair_pending or model_call_number >= self._max_model_calls:
                        return self._failure(
                            message="The coordinator could not produce a valid action.",
                            reason=TerminationReason.PROVIDER_ERROR,
                            model_calls=model_call_number,
                            steps=steps,
                            controller_events=controller_events,
                        )
                    repair_pending = True
                    action_feedback = (
                        "The previous response did not match the coordinator action "
                        "schema. Return exactly one available action."
                    )
                    continue
                except GenerationProviderError as error:
                    model_trace.fail(error.code)
                    return self._failure(
                        message="The coordinator provider could not produce an action.",
                        reason=TerminationReason.PROVIDER_ERROR,
                        model_calls=model_call_number,
                        steps=steps,
                        controller_events=controller_events,
                    )
                model_trace.succeed(action)

            if repair_pending:
                controller_events.append(
                    ControllerEvent(
                        kind=ControllerEventKind.STRUCTURED_ACTION_REPAIRED,
                        detail=(
                            "Accepted a valid coordinator action after one schema "
                            "correction call."
                        ),
                    )
                )
            return await self._execute_action(
                action,
                history=tuple(history),
                session_id=session_id,
                attachments=attachments,
                model_calls=model_call_number,
                steps=steps,
                controller_events=controller_events,
                trace=trace,
            )

        raise AssertionError("bounded coordinator loop exited without a result")

    async def _execute_action(
        self,
        action: CoordinatorAction,
        *,
        history: tuple[ConversationMessage, ...],
        session_id: str | None,
        attachments: tuple[CoordinatorAttachment, ...],
        model_calls: int,
        steps: list[ExecutionStep],
        controller_events: list[ControllerEvent],
        trace: CoordinatorTrace,
    ) -> AgentTurnResult:
        if isinstance(action, CoordinatorAnswerAction):
            steps.append(
                self._step(
                    steps,
                    action=ExecutionAction.ANSWER,
                    summary="Returned a direct coordinator answer.",
                )
            )
            answer = AnswerAction(markdown=action.markdown, citations=())
            return AgentTurnResult(
                status=AgentTurnStatus.ANSWERED,
                message=action.markdown,
                controller_events=tuple(controller_events),
                model_actions=(answer,),
                execution_steps=tuple(steps),
                termination_reason=TerminationReason.ANSWERED,
                model_calls=model_calls,
                searches=0,
            )
        if isinstance(action, CoordinatorClarifyAction):
            steps.append(
                self._step(
                    steps,
                    action=ExecutionAction.CLARIFY,
                    summary="Requested additional user information.",
                )
            )
            clarification = ClarifyAction(question=action.question)
            return AgentTurnResult(
                status=AgentTurnStatus.CLARIFICATION_REQUIRED,
                message=action.question,
                controller_events=tuple(controller_events),
                model_actions=(clarification,),
                execution_steps=tuple(steps),
                termination_reason=TerminationReason.CLARIFICATION_REQUIRED,
                model_calls=model_calls,
                searches=0,
            )
        if isinstance(action, CoordinatorRouteRagAction):
            return await self._route_rag(
                action,
                history=history,
                session_id=session_id,
                model_calls=model_calls,
                steps=steps,
                controller_events=controller_events,
                trace=trace,
            )
        return await self._route_review(
            action,
            history=history,
            session_id=session_id,
            attachments=attachments,
            model_calls=model_calls,
            steps=steps,
            controller_events=controller_events,
            trace=trace,
        )

    async def _route_rag(
        self,
        action: CoordinatorRouteRagAction,
        *,
        history: tuple[ConversationMessage, ...],
        session_id: str | None,
        model_calls: int,
        steps: list[ExecutionStep],
        controller_events: list[ControllerEvent],
        trace: CoordinatorTrace,
    ) -> AgentTurnResult:
        specialist = self._rag_specialist
        if specialist is None:
            steps.append(
                self._step(
                    steps,
                    action=ExecutionAction.ROUTE_RAG,
                    status=ExecutionStatus.FAILED,
                    summary="Selected the RAG specialist, which is not connected yet.",
                )
            )
            return self._failure(
                message="The RAG specialist is not available in this runtime.",
                reason=TerminationReason.SPECIALIST_UNAVAILABLE,
                model_calls=model_calls,
                steps=steps,
                controller_events=controller_events,
            )
        request = RagHandoffRequest(task=action.task, history=history)
        steps.append(
            self._step(
                steps,
                action=ExecutionAction.ROUTE_RAG,
                summary="Delegated one focused policy task to the RAG specialist.",
            )
        )
        with trace.delegate_rag(action.task) as specialist_trace:
            result = await self._delegate(
                lambda: specialist.run(request, session_id=session_id),
                model_calls=model_calls,
                steps=steps,
                controller_events=controller_events,
            )
            specialist_trace.complete(result)
        if result.execution_steps[-1].action is ExecutionAction.RETURN_RESPONSE:
            trace.return_response(result)
        return result

    async def _route_review(
        self,
        action: CoordinatorRouteMcReviewAction | CoordinatorRouteExpenseReviewAction,
        *,
        history: tuple[ConversationMessage, ...],
        session_id: str | None,
        attachments: tuple[CoordinatorAttachment, ...],
        model_calls: int,
        steps: list[ExecutionStep],
        controller_events: list[ControllerEvent],
        trace: CoordinatorTrace,
    ) -> AgentTurnResult:
        if isinstance(action, CoordinatorRouteMcReviewAction):
            step_action = ExecutionAction.ROUTE_MC_REVIEW
            specialist = self._mc_review_specialist
            name = "MC review specialist"
            profile = MC_REVIEW_PROFILE
        else:
            step_action = ExecutionAction.ROUTE_EXPENSE_REVIEW
            specialist = self._expense_review_specialist
            name = "expense review specialist"
            profile = EXPENSE_REVIEW_PROFILE
        attachment_by_id = {
            attachment.file_id: attachment for attachment in attachments
        }
        if any(file_id not in attachment_by_id for file_id in action.file_ids):
            steps.append(
                self._step(
                    steps,
                    action=step_action,
                    status=ExecutionStatus.FAILED,
                    summary="Rejected a review handoff with unavailable file IDs.",
                )
            )
            return self._failure(
                message="The coordinator selected an unavailable attachment.",
                reason=TerminationReason.INVALID_HANDOFF,
                model_calls=model_calls,
                steps=steps,
                controller_events=controller_events,
            )
        selected = tuple(attachment_by_id[file_id] for file_id in action.file_ids)
        if specialist is None:
            steps.append(
                self._step(
                    steps,
                    action=step_action,
                    status=ExecutionStatus.FAILED,
                    summary=f"Selected the {name}, which is not connected.",
                )
            )
            return self._failure(
                message=f"The {name} is not available in this runtime.",
                reason=TerminationReason.SPECIALIST_UNAVAILABLE,
                model_calls=model_calls,
                steps=steps,
                controller_events=controller_events,
            )
        request = ReviewHandoffRequest(
            task=action.task,
            history=history,
            attachments=selected,
        )
        steps.append(
            self._step(
                steps,
                action=step_action,
                summary=f"Delegated one review of selected files to the {name}.",
            )
        )
        with trace.delegate_review(profile, action.task, selected) as specialist_trace:
            result = await self._delegate(
                lambda: specialist.run(request, session_id=session_id),
                model_calls=model_calls,
                steps=steps,
                controller_events=controller_events,
            )
            specialist_trace.complete(result)
        if result.execution_steps[-1].action is ExecutionAction.RETURN_RESPONSE:
            trace.return_response(result)
        return result

    async def _delegate(
        self,
        operation: "ProtocolCall",
        *,
        model_calls: int,
        steps: list[ExecutionStep],
        controller_events: list[ControllerEvent],
    ) -> AgentTurnResult:
        try:
            specialist_result = await operation()
        except Exception as error:
            log_failure(
                event="delegation",
                agent="coordinator",
                operation="run_specialist",
                code="delegation_error",
                error=error,
            )
            steps[-1] = steps[-1].model_copy(
                update={
                    "status": ExecutionStatus.FAILED,
                    "summary": "The selected specialist failed before returning a result.",
                }
            )
            return self._failure(
                message="The selected specialist could not complete the request.",
                reason=TerminationReason.DELEGATION_ERROR,
                model_calls=model_calls,
                steps=steps,
                controller_events=controller_events,
            )

        combined_steps = list(steps)
        for specialist_step in specialist_result.execution_steps:
            combined_steps.append(
                specialist_step.model_copy(update={"sequence": len(combined_steps) + 1})
            )
        combined_steps.append(
            ExecutionStep(
                sequence=len(combined_steps) + 1,
                agent=ExecutionAgent.COORDINATOR,
                action=ExecutionAction.RETURN_RESPONSE,
                status=ExecutionStatus.COMPLETED,
                summary="Returned the specialist result without changing its claims.",
            )
        )
        return AgentTurnResult(
            status=specialist_result.status,
            message=specialist_result.message,
            citations=specialist_result.citations,
            retrieved_chunks=specialist_result.retrieved_chunks,
            action_summaries=specialist_result.action_summaries,
            controller_events=(
                *controller_events,
                *specialist_result.controller_events,
            ),
            validation_findings=specialist_result.validation_findings,
            model_actions=specialist_result.model_actions,
            execution_steps=tuple(combined_steps),
            attachment_references=specialist_result.attachment_references,
            rule_results=specialist_result.rule_results,
            termination_reason=specialist_result.termination_reason,
            model_calls=model_calls + specialist_result.model_calls,
            searches=specialist_result.searches,
        )

    @staticmethod
    def attachment_from_report(report: StoredReport) -> CoordinatorAttachment:
        """Convert one authorized stored report into coordinator input."""
        return CoordinatorAttachment(
            file_id=report.metadata.file_id,
            filename=report.metadata.filename,
            media_type=report.metadata.media_type,
            byte_size=report.metadata.byte_size,
            extracted_text=report.extracted_text,
            pages=tuple(
                CoordinatorAttachmentPage(
                    page_number=page.page_number,
                    text=page.text,
                )
                for page in report.pages
            ),
            text_origin="transcribed" if report.metadata.transcribed else "extracted",
        )

    @staticmethod
    def _inspection_summary(
        attachments: tuple[CoordinatorAttachment, ...],
    ) -> str:
        if not attachments:
            return "Inspected text input with no report attachments."
        details = ", ".join(
            f"{attachment.filename} ({attachment.file_id}, "
            f"{len(attachment.extracted_text)} characters)"
            for attachment in attachments
        )
        summary = (
            f"Inspected text input with {len(attachments)} report "
            f"{'attachment' if len(attachments) == 1 else 'attachments'}: {details}."
        )
        return summary if len(summary) <= 500 else f"{summary[:497]}..."

    @staticmethod
    def _step(
        steps: Sequence[ExecutionStep],
        *,
        action: ExecutionAction,
        summary: str,
        status: ExecutionStatus = ExecutionStatus.COMPLETED,
    ) -> ExecutionStep:
        return ExecutionStep(
            sequence=len(steps) + 1,
            agent=ExecutionAgent.COORDINATOR,
            action=action,
            status=status,
            summary=summary,
        )

    @staticmethod
    def _failure(
        *,
        message: str,
        reason: TerminationReason,
        model_calls: int,
        steps: Sequence[ExecutionStep],
        controller_events: Sequence[ControllerEvent],
    ) -> AgentTurnResult:
        if reason not in (
            TerminationReason.PROVIDER_ERROR,
            TerminationReason.DELEGATION_ERROR,
        ):
            log_failure(
                event="agent_stop",
                agent="coordinator",
                operation="dispatch",
                code=reason.value,
                attempt=model_calls,
            )
        return AgentTurnResult(
            status=AgentTurnStatus.FAILED,
            message=message,
            controller_events=tuple(controller_events),
            execution_steps=tuple(steps),
            termination_reason=reason,
            model_calls=model_calls,
            searches=0,
        )


class ProtocolCall(Protocol):
    """Zero-argument operation returning one typed specialist result."""

    async def __call__(self) -> AgentTurnResult: ...


def build_openai_coordinator_provider(
    *,
    api_key: str,
    base_url: str,
    model: str,
    revision: str,
    temperature: float,
    max_tokens: int,
    timeout_seconds: float,
    instrument_with_langfuse: bool = False,
    langfuse_public_key: str | None = None,
    client: ToolCallingCompletionClient | None = None,
) -> OpenAICoordinatorGenerationProvider:
    """Construct the live coordinator adapter around a tool-calling client."""
    client = client or OpenAICompatibleChatClient(
        api_key=api_key,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
        instrument_with_langfuse=instrument_with_langfuse,
        langfuse_public_key=langfuse_public_key,
    )
    return OpenAICoordinatorGenerationProvider(
        model=model,
        revision=revision,
        temperature=temperature,
        max_tokens=max_tokens,
        client=client,
    )
