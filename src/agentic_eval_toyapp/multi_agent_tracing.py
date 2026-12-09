"""One coordinator-owned Langfuse trace for each submitted chat turn."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Generator, Mapping
from contextlib import (
    AbstractAsyncContextManager,
    AbstractContextManager,
    asynccontextmanager,
    contextmanager,
)
from contextvars import ContextVar
from typing import Any, Protocol

from langfuse import Langfuse, propagate_attributes
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from agentic_eval_toyapp.analysis_models import AnalysisModelRequest
from agentic_eval_toyapp.diagnostics import (
    log_trace_observation,
)
from agentic_eval_toyapp.models import AgentTurnResult, ValidationFinding
from agentic_eval_toyapp.orchestration_models import (
    CoordinatorAttachment,
    CoordinatorRequest,
)
from agentic_eval_toyapp.report_sources import SourceBlock
from agentic_eval_toyapp.tracing import (
    LangfuseTraceRecorder,
    LangfuseTurnTrace,
    NoOpTurnTrace,
    TurnTrace,
)


class ActionObservation(Protocol):
    """Record the effective structured action from one model invocation."""

    def succeed(self, action: BaseModel) -> None: ...

    def fail(self, code: str) -> None: ...


class AnalysisTrace(Protocol):
    """Observations owned by one selected report-analysis delegation."""

    def inspect_content(self, blocks: tuple[SourceBlock, ...]) -> None: ...

    def model_action(
        self, request: AnalysisModelRequest, *, model: str
    ) -> AbstractContextManager[ActionObservation]: ...

    def record_validation(
        self,
        *,
        reference_count: int,
        findings: tuple[ValidationFinding, ...],
    ) -> None: ...

    def complete(self, result: AgentTurnResult) -> None: ...


class CoordinatorTrace(Protocol):
    """Public coordinator steps under a single output-bearing turn root."""

    def inspect_input(self, attachments: tuple[CoordinatorAttachment, ...]) -> None: ...

    def model_action(
        self, request: CoordinatorRequest, *, model: str
    ) -> AbstractContextManager[ActionObservation]: ...

    def delegate_rag(self, task: str) -> AbstractContextManager[TurnTrace]: ...

    def delegate_analysis(
        self, task: str, attachments: tuple[CoordinatorAttachment, ...]
    ) -> AbstractContextManager[AnalysisTrace]: ...

    def return_response(self, result: AgentTurnResult) -> None: ...

    def complete(self, result: AgentTurnResult) -> None: ...


class CoordinatorTraceRecorder(Protocol):
    """Coordinator tracing dependency; disabled implementation is network-free."""

    @property
    def enabled(self) -> bool: ...

    def start_turn(
        self, *, session_id: str | None, user_message: str, history_message_count: int
    ) -> AbstractAsyncContextManager[CoordinatorTrace]: ...

    def shutdown(self) -> None: ...


class _NoOpActionObservation:
    def succeed(self, action: BaseModel) -> None:
        del action

    def fail(self, code: str) -> None:
        del code


class _NoOpAnalysisTrace:
    def inspect_content(self, blocks: tuple[SourceBlock, ...]) -> None:
        del blocks

    @contextmanager
    def model_action(
        self, request: AnalysisModelRequest, *, model: str
    ) -> Generator[ActionObservation]:
        del request, model
        yield _NoOpActionObservation()

    def record_validation(
        self, *, reference_count: int, findings: tuple[ValidationFinding, ...]
    ) -> None:
        del reference_count, findings

    def complete(self, result: AgentTurnResult) -> None:
        del result


class _NoOpCoordinatorTrace:
    def inspect_input(self, attachments: tuple[CoordinatorAttachment, ...]) -> None:
        del attachments

    @contextmanager
    def model_action(
        self, request: CoordinatorRequest, *, model: str
    ) -> Generator[ActionObservation]:
        del request, model
        yield _NoOpActionObservation()

    @contextmanager
    def delegate_rag(self, task: str) -> Generator[TurnTrace]:
        del task
        yield NoOpTurnTrace()

    @contextmanager
    def delegate_analysis(
        self, task: str, attachments: tuple[CoordinatorAttachment, ...]
    ) -> Generator[AnalysisTrace]:
        del task, attachments
        yield _NoOpAnalysisTrace()

    def return_response(self, result: AgentTurnResult) -> None:
        del result

    def complete(self, result: AgentTurnResult) -> None:
        del result


class NoOpCoordinatorTraceRecorder:
    @property
    def enabled(self) -> bool:
        return False

    @asynccontextmanager
    async def start_turn(
        self, *, session_id: str | None, user_message: str, history_message_count: int
    ) -> AsyncGenerator[CoordinatorTrace]:
        del session_id, user_message, history_message_count
        yield _NoOpCoordinatorTrace()

    def shutdown(self) -> None:
        return None


_ACTIVE_RAG_TRACE: ContextVar[TurnTrace | None] = ContextVar(
    "toyapp_active_delegated_rag_trace", default=None
)
_ACTIVE_ANALYSIS_TRACE: ContextVar[AnalysisTrace | None] = ContextVar(
    "toyapp_active_analysis_trace", default=None
)


def delegated_rag_trace() -> TurnTrace | None:
    """Return the active nested trace without creating another root."""
    return _ACTIVE_RAG_TRACE.get()


def analysis_trace() -> AnalysisTrace:
    """Return the active nested report trace for the current turn."""
    return _ACTIVE_ANALYSIS_TRACE.get() or _NoOpAnalysisTrace()


class _LangfuseActionObservation:
    def __init__(self, observation: Any) -> None:
        self._observation = observation

    def succeed(self, action: BaseModel) -> None:
        self._observation.update(output=action.model_dump(mode="json"))

    def fail(self, code: str) -> None:
        self._observation.update(
            output={"error_code": code}, level="ERROR", status_message=code
        )


@contextmanager
def _wrapping_span(
    client: Langfuse, *, name: str, input_data: Mapping[str, object]
) -> Generator[ActionObservation]:
    """Wrap one model call so its outcome is recorded next to the generation.

    The Langfuse OpenAI drop-in records the call itself as a child generation.
    It cannot see a reply that the app later rejects, because the API call
    succeeded, so this span records that failure. It is a plain span, not an
    agent, so METIS credits the generation's tools to the enclosing agent.
    """
    with client.start_as_current_observation(
        name=name, as_type="span", input=dict(input_data)
    ) as observation:
        yield _LangfuseActionObservation(observation)


def _attachment_metadata(attachment: CoordinatorAttachment) -> dict[str, object]:
    return {
        "file_id": str(attachment.file_id),
        "filename": attachment.filename,
        "media_type": attachment.media_type.value,
        "byte_size": attachment.byte_size,
        "extracted_characters": len(attachment.extracted_text),
    }


class _LangfuseDelegatedRagTrace(LangfuseTurnTrace):
    """Reuse the single-agent span shapes beneath ``delegate-rag``."""


class _LangfuseAnalysisTrace:
    def __init__(self, *, client: Langfuse, observation: Any) -> None:
        self._client = client
        self._observation = observation

    def inspect_content(self, blocks: tuple[SourceBlock, ...]) -> None:
        with self._client.start_as_current_observation(
            name="inspect-content",
            as_type="span",
            input={"source_count": len(blocks)},
        ) as observation:
            observation.update(
                output={
                    "sources": [
                        {
                            "file_id": str(block.file_id),
                            "locator": block.locator.model_dump(mode="json"),
                            "characters": len(block.text),
                        }
                        for block in blocks
                    ]
                }
            )

    @contextmanager
    def model_action(
        self, request: AnalysisModelRequest, *, model: str
    ) -> Generator[ActionObservation]:
        del model
        with _wrapping_span(
            self._client,
            name="select-analysis",
            input_data={
                "source_count": len(request.blocks),
                "history_message_count": len(request.history),
                "model_call_number": request.model_call_number,
            },
        ) as observation:
            yield observation

    def record_validation(
        self, *, reference_count: int, findings: tuple[ValidationFinding, ...]
    ) -> None:
        with self._client.start_as_current_observation(
            name="validate-report-references",
            as_type="evaluator",
            input={"declared_reference_count": reference_count},
        ) as observation:
            observation.update(
                output=[finding.model_dump(mode="json") for finding in findings],
                metadata={"finding_count": len(findings)},
            )

    def complete(self, result: AgentTurnResult) -> None:
        self._observation.update(
            output=result.message,
            metadata={
                "status": result.status.value,
                "termination_reason": result.termination_reason.value,
                "report_reference_count": len(result.report_references),
            },
        )


class _LangfuseCoordinatorTrace:
    def __init__(
        self,
        *,
        client: Langfuse,
        root: Any,
    ) -> None:
        self._client = client
        self._root = root

    def inspect_input(self, attachments: tuple[CoordinatorAttachment, ...]) -> None:
        with self._client.start_as_current_observation(
            name="inspect-input",
            as_type="span",
            input={"attachment_count": len(attachments)},
        ) as observation:
            log_trace_observation(
                event="started",
                name="inspect-input",
                trace_id=self._client.get_current_trace_id(),
                observation_id=self._client.get_current_observation_id(),
            )
            observation.update(
                output={"attachments": [_attachment_metadata(a) for a in attachments]}
            )

    @contextmanager
    def model_action(
        self, request: CoordinatorRequest, *, model: str
    ) -> Generator[ActionObservation]:
        del model
        with _wrapping_span(
            self._client,
            name="select-route",
            input_data={
                "available_actions": [
                    action.value for action in request.available_actions
                ],
                "attachment_count": len(request.attachments),
                "history_message_count": len(request.history),
                "model_call_number": request.model_call_number,
            },
        ) as observation:
            yield observation

    @contextmanager
    def delegate_rag(self, task: str) -> Generator[TurnTrace]:
        with self._client.start_as_current_observation(
            name="delegate-rag", as_type="agent", input={"task": task}
        ) as observation:
            trace = _LangfuseDelegatedRagTrace(
                client=self._client,
                root_observation=observation,
            )
            token = _ACTIVE_RAG_TRACE.set(trace)
            try:
                yield trace
            finally:
                _ACTIVE_RAG_TRACE.reset(token)

    @contextmanager
    def delegate_analysis(
        self, task: str, attachments: tuple[CoordinatorAttachment, ...]
    ) -> Generator[AnalysisTrace]:
        with self._client.start_as_current_observation(
            name="delegate-analysis",
            as_type="agent",
            input={
                "task": task,
                "attachments": [_attachment_metadata(a) for a in attachments],
            },
        ) as observation:
            trace = _LangfuseAnalysisTrace(client=self._client, observation=observation)
            token = _ACTIVE_ANALYSIS_TRACE.set(trace)
            try:
                yield trace
            finally:
                _ACTIVE_ANALYSIS_TRACE.reset(token)

    def return_response(self, result: AgentTurnResult) -> None:
        with self._client.start_as_current_observation(
            name="return-response",
            as_type="span",
            input={"specialist_status": result.status.value},
        ) as observation:
            observation.update(output=result.message)

    def complete(self, result: AgentTurnResult) -> None:
        self._root.update(
            output=result.message,
            metadata={
                "status": result.status.value,
                "termination_reason": result.termination_reason.value,
                "model_calls": result.model_calls,
                "searches": result.searches,
                "execution_steps": [
                    step.model_dump(mode="json") for step in result.execution_steps
                ],
                "validation_findings": [
                    finding.model_dump(mode="json")
                    for finding in result.validation_findings
                ],
            },
        )


class LangfuseCoordinatorTraceRecorder:
    """Emit one root per submitted coordinator turn and nested specialist work."""

    def __init__(
        self,
        *,
        include_report_text: bool = False,
        client: Langfuse | None = None,
        public_key: str,
        secret_key: str,
        base_url: str,
        environment: str,
        release: str,
        base_metadata: Mapping[str, str],
        flush_on_turn: bool = True,
    ) -> None:
        self._recorder = LangfuseTraceRecorder(
            include_report_text=include_report_text,
            public_key=public_key,
            secret_key=secret_key,
            base_url=base_url,
            environment=environment,
            release=release,
            base_metadata=base_metadata,
            flush_on_turn=flush_on_turn,
            client=client,
        )
        self._include_report_text = include_report_text
        self._base_metadata = dict(base_metadata)
        self._release = release
        self._flush_on_turn = flush_on_turn

    @property
    def enabled(self) -> bool:
        return True

    @property
    def client(self) -> Langfuse:
        """Expose the configured SDK for opt-in v4 retrieval checks."""
        return self._recorder.client

    def shutdown(self) -> None:
        self._recorder.shutdown()

    @asynccontextmanager
    async def start_turn(
        self, *, session_id: str | None, user_message: str, history_message_count: int
    ) -> AsyncGenerator[CoordinatorTrace]:
        with (
            propagate_attributes(
                session_id=session_id or "unscoped-direct-call",
                trace_name="agent-turn",
                metadata=self._base_metadata,
                version=self._release,
                tags=["agentic-eval-toyapp", "coordinator"],
            ),
            self._recorder.client.start_as_current_observation(
                name="agent-turn",
                as_type="agent",
                input=user_message,
                metadata={
                    "history_message_count": history_message_count,
                    "report_text_exported": self._include_report_text,
                },
            ) as root,
        ):
            trace_id = self._recorder.client.get_current_trace_id()
            root_id = self._recorder.client.get_current_observation_id()
            log_trace_observation(
                event="started",
                name="agent-turn",
                trace_id=trace_id,
                observation_id=root_id,
            )
            trace = _LangfuseCoordinatorTrace(client=self._recorder.client, root=root)
            try:
                yield trace
            except Exception:
                root.update(level="ERROR", status_message="unhandled_agent_error")
                raise
        if self._flush_on_turn:
            # The flush is a blocking network call, so keep it off the event loop.
            await run_in_threadpool(self._recorder.flush)
            log_trace_observation(
                event="flush_attempted",
                name="agent-turn",
                trace_id=trace_id,
                observation_id=root_id,
            )
