"""Shared review specialist that checks MCs or receipts against policy rules."""

import json
import logging
import re
from collections import Counter
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Literal, Protocol, cast, runtime_checkable
from uuid import UUID

from pydantic import ConfigDict, ValidationError, model_validator

from agentic_eval_toyapp.citation_validation import citation_findings
from agentic_eval_toyapp.clock import Clock
from agentic_eval_toyapp.diagnostics import (
    CompletionDiagnostics,
    log_failure,
    log_provider_failure,
)
from agentic_eval_toyapp.models import (
    SEARCH_TOOL_NAME,
    AgentAction,
    AgentActionKind,
    AgentActionSummary,
    AgentTurnResult,
    AgentTurnStatus,
    AnswerAction,
    AttachmentReference,
    ClarifyAction,
    ControllerEvent,
    ControllerEventKind,
    ExecutionAction,
    ExecutionAgent,
    ExecutionStatus,
    ExecutionStep,
    NonEmptyString,
    PageLocator,
    RetrievedChunk,
    RuleOutcome,
    RuleResult,
    SearchAction,
    SectionLocator,
    TerminationReason,
    ValidationFinding,
    ValidationFindingCode,
)
from agentic_eval_toyapp.multi_agent_tracing import review_trace
from agentic_eval_toyapp.providers import (
    GenerationProviderError,
    InvalidGenerationActionError,
    StructuredCompletion,
    ToolCallCompletion,
    ToolOrReplyCompletionClient,
    make_object_schemas_strict,
    search_tool,
    unpack_completion,
)
from agentic_eval_toyapp.report_sources import SourceBlock, source_blocks
from agentic_eval_toyapp.retrieval import AsyncSearcher
from agentic_eval_toyapp.review_models import (
    ReviewAction,
    ReviewAnswerAction,
    ReviewClarifyAction,
    ReviewHandoffRequest,
    ReviewKind,
    ReviewModelRequest,
)
from agentic_eval_toyapp.structured_models import NullableOmittedAsNone

_PROMPT_DIRECTORY = Path(__file__).parent / "prompts"
_WHITESPACE_RUN = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class ReviewProfile:
    """Everything that differs between the MC and the expense review."""

    kind: ReviewKind
    execution_agent: ExecutionAgent
    observation_name: str
    delegate_name: str
    prompt_path: Path
    deterministic_query: str


MC_REVIEW_PROFILE = ReviewProfile(
    kind=ReviewKind.MC,
    execution_agent=ExecutionAgent.MC_REVIEW,
    observation_name="review-mc",
    delegate_name="delegate-mc-review",
    prompt_path=_PROMPT_DIRECTORY / "mc_review.md",
    deterministic_query="medical certificate requirements for sick leave",
)
EXPENSE_REVIEW_PROFILE = ReviewProfile(
    kind=ReviewKind.EXPENSE,
    execution_agent=ExecutionAgent.EXPENSE_REVIEW,
    observation_name="review-expense",
    delegate_name="delegate-expense-review",
    prompt_path=_PROMPT_DIRECTORY / "expense_review.md",
    deterministic_query="expense claim receipt rules",
)


def load_review_prompt(profile: ReviewProfile) -> str:
    """Read the profile's version-controlled prompt, or fail at startup."""
    try:
        prompt = profile.prompt_path.read_text(encoding="utf-8").strip()
    except OSError as error:
        raise ValueError(f"could not read review prompt: {profile.kind}") from error
    if not prompt:
        raise ValueError(f"review prompt is blank: {profile.kind}")
    return prompt


@runtime_checkable
class ReviewGenerationProvider(Protocol):
    """Select one validated review action for the current context."""

    @property
    def model_id(self) -> str: ...

    @property
    def revision(self) -> str: ...

    async def generate_action(self, request: ReviewModelRequest) -> ReviewAction: ...


class _FlatRuleResult(NullableOmittedAsNone):
    """Gateway-friendly rule result, with evidence spread over flat fields.

    Evidence is present only when ``file_id`` is set. Without it, every other
    evidence field must be null.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    rule: NonEmptyString
    outcome: RuleOutcome
    file_id: UUID | None
    locator_kind: Literal["page", "section"] | None
    page_number: int | None
    section: str | None
    excerpt: str | None

    @model_validator(mode="after")
    def validate_evidence(self) -> "_FlatRuleResult":
        if self.file_id is None:
            if any(
                value is not None
                for value in (
                    self.locator_kind,
                    self.page_number,
                    self.section,
                    self.excerpt,
                )
            ):
                raise ValueError("evidence fields require a file_id")
            return self
        if self.locator_kind == "page":
            if (
                self.page_number is None
                or self.page_number < 1
                or self.section is not None
            ):
                raise ValueError("page locator requires only a positive page number")
        elif self.locator_kind == "section":
            if not self.section or not self.section.strip():
                raise ValueError("section locator requires a section name")
            if self.page_number is not None:
                raise ValueError("section locator cannot set a page number")
        else:
            raise ValueError("evidence requires a locator kind")
        if self.excerpt is None or not self.excerpt.strip():
            raise ValueError("evidence requires an excerpt")
        return self

    def to_domain_result(self) -> RuleResult:
        evidence: AttachmentReference | None = None
        if self.file_id is not None:
            locator = (
                PageLocator(page_number=cast(int, self.page_number))
                if self.locator_kind == "page"
                else SectionLocator(section=cast(str, self.section))
            )
            evidence = AttachmentReference(
                file_id=self.file_id,
                locator=locator,
                excerpt=cast(str, self.excerpt),
            )
        return RuleResult(rule=self.rule, outcome=self.outcome, evidence=evidence)


class _FlatReviewAction(NullableOmittedAsNone):
    """Flat strict reply schema for an answer or a clarifying question.

    Search is a tool call, so it is never a structured reply.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: AgentActionKind
    markdown: str | None
    question: str | None
    citations: tuple[str, ...]
    rule_results: tuple[_FlatRuleResult, ...]

    @model_validator(mode="after")
    def validate_reply_fields(self) -> "_FlatReviewAction":
        if self.kind is AgentActionKind.SEARCH:
            raise ValueError("search is a tool call, not a structured reply")
        if self.kind is AgentActionKind.CLARIFY:
            if not self.question or self.markdown is not None:
                raise ValueError("clarify requires only question")
            if self.citations or self.rule_results:
                raise ValueError("clarify cannot declare citations or rule results")
        elif not self.markdown or self.question is not None:
            raise ValueError("answer requires only markdown, citations and rules")
        return self

    def to_domain_action(self) -> ReviewAnswerAction | ReviewClarifyAction:
        if self.kind is AgentActionKind.CLARIFY:
            return ReviewClarifyAction(
                kind="clarify", question=cast(str, self.question)
            )
        return ReviewAnswerAction(
            kind="answer",
            markdown=cast(str, self.markdown),
            citations=self.citations,
            rule_results=tuple(rule.to_domain_result() for rule in self.rule_results),
        )


def _review_reply_schema() -> dict[str, Any]:
    schema = _FlatReviewAction.model_json_schema()
    make_object_schemas_strict(schema)
    return schema


_RESPONSE_FIELD_RULES = {
    "answer": ("Set markdown, citations and rule_results; set question to null."),
    "clarify": (
        "Set question; set markdown to null, and citations and rule_results to []."
    ),
    "rule_result": (
        "Set rule to a retrieved passage ID and outcome to met, not_met or "
        "cannot_tell. For evidence, set file_id, locator_kind, page_number or "
        "section, and an exact excerpt from that block. Without evidence, set "
        "all five evidence fields to null."
    ),
}


class OpenAIReviewGenerationProvider:
    """Select review actions through an OpenAI-compatible model."""

    def __init__(
        self,
        *,
        model: str,
        revision: str,
        temperature: float,
        max_tokens: int,
        observation_name: str,
        client: ToolOrReplyCompletionClient,
    ) -> None:
        if not model.strip() or not revision.strip():
            raise ValueError("model and revision must not be blank")
        if not observation_name.strip():
            raise ValueError("observation_name must not be blank")
        if not 0.0 <= temperature <= 2.0 or max_tokens < 1:
            raise ValueError("invalid model generation settings")
        self._model_id = model.strip()
        self._revision = revision.strip()
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._observation_name = observation_name.strip()
        self._client = client
        self._reply_schema = _review_reply_schema()

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def revision(self) -> str:
        return self._revision

    async def generate_action(self, request: ReviewModelRequest) -> ReviewAction:
        """Ask the model for one action and validate what it chose."""
        search_offered = AgentActionKind.SEARCH in request.available_actions
        reply_kinds = tuple(
            action
            for action in request.available_actions
            if action is not AgentActionKind.SEARCH
        )
        messages = (
            {"role": "system", "content": request.system_prompt},
            {
                "role": "user",
                "content": json.dumps(self._context(request), ensure_ascii=False),
            },
        )
        started_at = perf_counter()
        try:
            completion = await self._complete(
                messages, search_offered=search_offered, reply_kinds=reply_kinds
            )
        except GenerationProviderError as error:
            log_provider_failure(
                agent=self._observation_name,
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
                agent=self._observation_name,
                model=self._model_id,
                attempt=request.model_call_number,
                max_tokens=self._max_tokens,
                started_at=started_at,
                error=error,
            )
            raise GenerationProviderError("live review request failed") from error
        if isinstance(completion, ToolCallCompletion):
            return self._search_action(
                completion,
                search_offered=search_offered,
                request=request,
                started_at=started_at,
            )
        content, diagnostics = unpack_completion(completion)
        try:
            reply = _FlatReviewAction.model_validate_json(content)
            action = reply.to_domain_action()
        except (ValidationError, ValueError) as error:
            raise self._invalid_action(
                "live model returned an invalid review action",
                code="invalid_schema",
                request=request,
                started_at=started_at,
                completion=diagnostics,
                cause=error,
            ) from error
        if reply.kind not in reply_kinds:
            raise self._invalid_action(
                "live model returned an unavailable review action",
                code="unavailable_action",
                request=request,
                started_at=started_at,
                completion=diagnostics,
            )
        return action

    @staticmethod
    def _context(request: ReviewModelRequest) -> dict[str, object]:
        """Build the user message, keeping the key order stable for the model."""
        context: dict[str, object] = {"task": request.task}
        # The repair feedback appears only on the call that follows an invalid
        # action, so every other call carries exactly the documented keys.
        if request.action_feedback is not None:
            context["action_feedback"] = request.action_feedback
        context.update(
            {
                "review_date": request.review_date.isoformat(),
                "today_note": "Use review_date as today's date in Singapore.",
                "conversation_history": [
                    message.model_dump(mode="json") for message in request.history
                ],
                "attachment_blocks": [
                    {
                        "file_id": str(block.file_id),
                        "filename": block.filename,
                        "text_origin": block.text_origin,
                        "locator": block.locator.model_dump(mode="json"),
                        "text": block.text,
                    }
                    for block in request.blocks
                ],
                "retrieval": {
                    "attempted": request.retrieval_attempted,
                    "remaining_searches": request.remaining_searches,
                    "default_top_k": request.default_top_k,
                    "maximum_top_k": 8,
                    "allowed_citation_ids": [
                        chunk.chunk_id for chunk in request.retrieved_chunks
                    ],
                    "chunks": [
                        chunk.model_dump(mode="json")
                        for chunk in request.retrieved_chunks
                    ],
                },
                "response_field_rules": _RESPONSE_FIELD_RULES,
                "model_call_number": request.model_call_number,
            }
        )
        return context

    async def _complete(
        self,
        messages: tuple[dict[str, str], ...],
        *,
        search_offered: bool,
        reply_kinds: tuple[AgentActionKind, ...],
    ) -> str | StructuredCompletion | ToolCallCompletion:
        """Offer the search tool only on calls where search is available."""
        response_schema = deepcopy(self._reply_schema)
        definitions = cast(dict[str, Any], response_schema["$defs"])
        action_kind = cast(dict[str, Any], definitions["AgentActionKind"])
        action_kind["enum"] = [action.value for action in reply_kinds]
        if not search_offered:
            return await self._client.create(
                model=self._model_id,
                messages=messages,
                response_schema=response_schema,
                observation_name=self._observation_name,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            )
        return await self._client.create_tool_or_reply(
            model=self._model_id,
            messages=messages,
            tools=(search_tool(),),
            response_schema=response_schema,
            observation_name=self._observation_name,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )

    def _search_action(
        self,
        completion: ToolCallCompletion,
        *,
        search_offered: bool,
        request: ReviewModelRequest,
        started_at: float,
    ) -> SearchAction:
        """Validate the search tool call in the app, as policy Q&A does."""
        if not search_offered or completion.name != SEARCH_TOOL_NAME:
            raise self._invalid_action(
                "live model called a tool that was not offered",
                code="unavailable_action",
                request=request,
                started_at=started_at,
                completion=completion.diagnostics,
            )
        try:
            return SearchAction.model_validate_json(completion.arguments)
        except ValidationError as error:
            raise self._invalid_action(
                "live model returned invalid search tool arguments",
                code="invalid_schema",
                request=request,
                started_at=started_at,
                completion=completion.diagnostics,
                cause=error,
            ) from error

    def _invalid_action(
        self,
        message: str,
        *,
        code: str,
        request: ReviewModelRequest,
        started_at: float,
        completion: CompletionDiagnostics | None,
        cause: Exception | None = None,
    ) -> InvalidGenerationActionError:
        """Log a repairable model mistake and return the error to raise."""
        error = InvalidGenerationActionError(message, code=code, completion=completion)
        log_provider_failure(
            agent=self._observation_name,
            model=self._model_id,
            attempt=request.model_call_number,
            max_tokens=self._max_tokens,
            started_at=started_at,
            error=cause or error,
            code=code,
            completion=completion,
        )
        return error


class ScriptedReviewGenerationProvider:
    """Return a fixed review action sequence for deterministic offline tests."""

    def __init__(
        self,
        actions: Sequence[ReviewAction],
        *,
        model_id: str = "scripted-review-fixture",
        revision: str = "v1",
    ) -> None:
        if not actions:
            raise ValueError("at least one scripted action is required")
        self._actions = tuple(actions)
        self._model_id = model_id
        self._revision = revision
        self._position = 0
        self._requests: list[ReviewModelRequest] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def revision(self) -> str:
        return self._revision

    @property
    def requests(self) -> tuple[ReviewModelRequest, ...]:
        """Return the requests received so far, for test assertions."""
        return tuple(self._requests)

    async def generate_action(self, request: ReviewModelRequest) -> ReviewAction:
        self._requests.append(request)
        if self._position >= len(self._actions):
            raise GenerationProviderError("scripted review sequence is exhausted")
        action = self._actions[self._position]
        self._position += 1
        return action


class DeterministicReviewGenerationProvider:
    """Search the profile's fixed query once, then report every rule as unknown.

    This provider exercises the loop without a model, so it never judges a
    rule. Every result is ``cannot_tell``, with the opening of the first
    block as its evidence.
    """

    def __init__(self, profile: ReviewProfile) -> None:
        self._profile = profile

    @property
    def model_id(self) -> str:
        return f"deterministic-{self._profile.observation_name}-provider"

    @property
    def revision(self) -> str:
        return "v1"

    async def generate_action(self, request: ReviewModelRequest) -> ReviewAction:
        if (
            not request.retrieval_attempted
            and AgentActionKind.SEARCH in request.available_actions
        ):
            return SearchAction(query=self._profile.deterministic_query, top_k=3)
        chunk_ids = tuple(chunk.chunk_id for chunk in request.retrieved_chunks)
        if not chunk_ids:
            return ReviewAnswerAction(
                kind="answer",
                markdown="No policy rules were retrieved, so none could be checked.",
                citations=(),
            )
        first_block = request.blocks[0]
        evidence = AttachmentReference(
            file_id=first_block.file_id,
            locator=first_block.locator,
            excerpt=first_block.text.strip()[:80],
        )
        listed = ", ".join(f"[{chunk_id}]" for chunk_id in chunk_ids)
        return ReviewAnswerAction(
            kind="answer",
            markdown=(
                "These rules were retrieved, but this offline provider cannot "
                f"tell whether the attachment meets them: {listed}."
            ),
            citations=chunk_ids,
            rule_results=tuple(
                RuleResult(
                    rule=chunk_id,
                    outcome=RuleOutcome.CANNOT_TELL,
                    evidence=evidence,
                )
                for chunk_id in chunk_ids[:24]
            ),
        )


def _normalise_whitespace(text: str) -> str:
    """Collapse each run of Unicode whitespace to one space and trim the ends."""
    return _WHITESPACE_RUN.sub(" ", text).strip()


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    return f"{count} {singular if count == 1 else plural or singular + 's'}"


class ReviewAgent:
    """Check attachments against retrieved rules within strict per-turn limits.

    The loop deliberately repeats the policy Q&A mechanics, so a trace reader
    sees the same schema repair, search budget, repeated-query rejection and
    stop reasons in both flows.
    """

    _FAILED_SEARCH_SUMMARIES = {
        TerminationReason.RETRIEVAL_ERROR: "Knowledge-base retrieval failed.",
        TerminationReason.REPEATED_SEARCH: "Rejected a repeated review search.",
        TerminationReason.SEARCH_LIMIT: (
            "Rejected a review search after the search budget was exhausted."
        ),
    }

    def __init__(
        self,
        *,
        profile: ReviewProfile,
        provider: ReviewGenerationProvider,
        retriever: AsyncSearcher,
        clock: Clock,
        system_prompt: str,
        max_model_calls: int = 4,
        max_searches: int = 2,
        retrieval_top_k: int = 3,
    ) -> None:
        if not system_prompt.strip():
            raise ValueError("system_prompt must not be blank")
        if max_model_calls < 1:
            raise ValueError("max_model_calls must be at least 1")
        if max_searches < 1:
            raise ValueError("max_searches must be at least 1")
        if not 1 <= retrieval_top_k <= 8:
            raise ValueError("retrieval_top_k must be between 1 and 8")
        self._profile = profile
        self._provider = provider
        self._retriever = retriever
        self._clock = clock
        self._system_prompt = system_prompt.strip()
        self._max_model_calls = max_model_calls
        self._max_searches = max_searches
        self._retrieval_top_k = retrieval_top_k

    @property
    def profile(self) -> ReviewProfile:
        """Return the review profile this agent runs."""
        return self._profile

    @property
    def model_id(self) -> str:
        """Identify the provider used by the review loop in nested traces."""
        return self._provider.model_id

    async def run(
        self,
        request: ReviewHandoffRequest,
        *,
        session_id: str | None = None,
    ) -> AgentTurnResult:
        """Run one bounded review over the attachments in the handoff."""
        del session_id  # The coordinator owns the active trace context.
        blocks = source_blocks(request.attachments)
        steps: list[ExecutionStep] = []
        if not blocks:
            # Defensive: every attachment carries non-blank text, so this only
            # guards against a future source format that yields no blocks.
            question = "Please attach a document with readable text."
            steps.append(self._step(1, ExecutionAction.CLARIFY, question))
            return AgentTurnResult(
                status=AgentTurnStatus.CLARIFICATION_REQUIRED,
                message=question,
                model_actions=(ClarifyAction(question=question),),
                execution_steps=tuple(steps),
                termination_reason=TerminationReason.CLARIFICATION_REQUIRED,
                model_calls=0,
                searches=0,
            )

        trace = review_trace()
        trace.inspect_content(blocks)
        steps.append(
            self._step(
                1,
                ExecutionAction.INSPECT_CONTENT,
                (
                    f"Inspected {_plural(len(request.attachments), 'attachment')} "
                    f"with {_plural(len(blocks), 'source block')}."
                ),
            )
        )
        review_date = self._clock.today()

        model_calls = 0
        searches = 0
        seen_queries: set[str] = set()
        retrieved_by_id: dict[str, RetrievedChunk] = {}
        summaries: list[AgentActionSummary] = []
        controller_events: list[ControllerEvent] = []
        model_actions: list[AgentAction] = []
        search_disabled = False
        action_feedback: str | None = None
        repair_used = False
        repair_pending = False

        def failure(message: str, reason: TerminationReason) -> AgentTurnResult:
            return self._failure(
                message=message,
                reason=reason,
                model_calls=model_calls,
                searches=searches,
                retrieved_chunks=tuple(retrieved_by_id.values()),
                summaries=tuple(summaries),
                controller_events=tuple(controller_events),
                model_actions=tuple(model_actions),
                steps=tuple(steps),
            )

        while model_calls < self._max_model_calls:
            model_calls += 1
            remaining_searches = max(self._max_searches - searches, 0)
            available_actions = tuple(
                action
                for action in AgentActionKind
                if not (
                    action is AgentActionKind.SEARCH
                    and (remaining_searches == 0 or search_disabled)
                )
            )
            model_request = ReviewModelRequest(
                system_prompt=self._system_prompt,
                task=request.task,
                review_date=review_date,
                history=request.history,
                blocks=blocks,
                retrieved_chunks=tuple(retrieved_by_id.values()),
                retrieval_attempted=searches > 0,
                action_feedback=action_feedback,
                available_actions=available_actions,
                model_call_number=model_calls,
                remaining_searches=remaining_searches,
                default_top_k=self._retrieval_top_k,
            )
            try:
                with trace.model_action(
                    model_request, model=self._provider.model_id
                ) as model_observation:
                    try:
                        action = await self._provider.generate_action(model_request)
                    except InvalidGenerationActionError:
                        model_observation.fail("invalid_structured_action")
                        raise
                    except GenerationProviderError:
                        model_observation.fail("generation_provider_error")
                        raise
                    else:
                        model_observation.succeed(action)
            except InvalidGenerationActionError:
                if repair_used or model_calls >= self._max_model_calls:
                    return failure(
                        "The review provider could not produce a valid action.",
                        TerminationReason.PROVIDER_ERROR,
                    )
                repair_used = True
                repair_pending = True
                action_feedback = (
                    "The previous response was not a valid action. Call "
                    f"{SEARCH_TOOL_NAME} if it is offered, or return one reply "
                    "that matches the response schema."
                )
                continue
            except GenerationProviderError:
                return failure(
                    "The review provider could not produce an action.",
                    TerminationReason.PROVIDER_ERROR,
                )

            if repair_pending:
                controller_events.append(
                    ControllerEvent(
                        kind=ControllerEventKind.STRUCTURED_ACTION_REPAIRED,
                        detail="Accepted a valid action after one schema correction call.",
                    )
                )
                repair_pending = False
                action_feedback = None

            if isinstance(action, SearchAction):
                model_actions.append(action)
                if searches >= self._max_searches:
                    return failure(
                        "The search limit was reached before an answer was produced.",
                        TerminationReason.SEARCH_LIMIT,
                    )
                normalised_query = " ".join(action.query.casefold().split())
                if normalised_query in seen_queries:
                    if model_calls >= self._max_model_calls:
                        return failure(
                            "The agent repeated a search and stopped safely.",
                            TerminationReason.REPEATED_SEARCH,
                        )
                    search_disabled = True
                    controller_events.append(
                        ControllerEvent(
                            kind=ControllerEventKind.REPEATED_SEARCH_REJECTED,
                            detail=(
                                "Rejected a repeated normalized search query without "
                                "executing retrieval."
                            ),
                        )
                    )
                    action_feedback = (
                        "The previous search action repeated a query already used "
                        "in this turn. Use the existing retrieval results and choose "
                        "either answer or clarify."
                    )
                    continue
                seen_queries.add(normalised_query)
                searches += 1
                try:
                    results = await self._retriever.search(
                        action.query, top_k=action.top_k
                    )
                except Exception as error:
                    log_failure(
                        event="retrieval",
                        agent=self._profile.execution_agent.value,
                        operation=SEARCH_TOOL_NAME,
                        code="retrieval_error",
                        attempt=searches,
                        error=error,
                    )
                    trace.record_search(
                        query=action.query,
                        top_k=action.top_k,
                        results=None,
                        error_code="retrieval_error",
                    )
                    return failure(
                        "The knowledge-base search failed.",
                        TerminationReason.RETRIEVAL_ERROR,
                    )
                trace.record_search(
                    query=action.query, top_k=action.top_k, results=results
                )
                detail = (
                    f"Retrieved {_plural(len(results), 'chunk')} "
                    f"with top_k={action.top_k}."
                )
                summaries.append(
                    AgentActionSummary(action=AgentActionKind.SEARCH, detail=detail)
                )
                steps.append(self._step(len(steps) + 1, ExecutionAction.SEARCH, detail))
                for result in results:
                    retrieved_by_id.setdefault(result.chunk_id, result)
                continue

            if isinstance(action, ReviewClarifyAction):
                clarification = ClarifyAction(question=action.question)
                model_actions.append(clarification)
                trace.record_clarification(action.question)
                detail = "Returned a clarification question."
                summaries.append(
                    AgentActionSummary(action=AgentActionKind.CLARIFY, detail=detail)
                )
                steps.append(
                    self._step(len(steps) + 1, ExecutionAction.CLARIFY, detail)
                )
                return AgentTurnResult(
                    status=AgentTurnStatus.CLARIFICATION_REQUIRED,
                    message=action.question,
                    retrieved_chunks=tuple(retrieved_by_id.values()),
                    action_summaries=tuple(summaries),
                    controller_events=tuple(controller_events),
                    model_actions=tuple(model_actions),
                    execution_steps=tuple(steps),
                    termination_reason=TerminationReason.CLARIFICATION_REQUIRED,
                    model_calls=model_calls,
                    searches=searches,
                )

            model_actions.append(
                AnswerAction(markdown=action.markdown, citations=action.citations)
            )
            rule_results, rule_findings = self._validate_rule_results(
                action.rule_results, retrieved_ids=retrieved_by_id, blocks=blocks
            )
            findings = (
                citation_findings(
                    markdown=action.markdown,
                    citations=action.citations,
                    retrieved_ids=retrieved_by_id.keys(),
                )
                + rule_findings
            )
            trace.record_validation(
                citations=action.citations,
                candidate_ids=tuple(retrieved_by_id),
                rule_results=action.rule_results,
                findings=findings,
            )
            if findings:
                log_failure(
                    event="validation",
                    agent=self._profile.execution_agent.value,
                    operation="validate_review",
                    code="review_inconsistency",
                    level=logging.WARNING,
                    attempt=model_calls,
                    finding_codes=tuple(finding.code.value for finding in findings),
                )
            detail = (
                f"Returned {_plural(len(rule_results), 'rule result')} with "
                f"{_plural(len(action.citations), 'citation')}."
            )
            summaries.append(
                AgentActionSummary(action=AgentActionKind.ANSWER, detail=detail)
            )
            steps.append(self._step(len(steps) + 1, ExecutionAction.ANSWER, detail))
            return AgentTurnResult(
                status=AgentTurnStatus.ANSWERED,
                message=action.markdown,
                citations=action.citations,
                retrieved_chunks=tuple(retrieved_by_id.values()),
                action_summaries=tuple(summaries),
                controller_events=tuple(controller_events),
                validation_findings=findings,
                model_actions=tuple(model_actions),
                execution_steps=tuple(steps),
                rule_results=rule_results,
                termination_reason=TerminationReason.ANSWERED,
                model_calls=model_calls,
                searches=searches,
            )

        return failure(
            "The model-call limit was reached before the turn completed.",
            TerminationReason.MODEL_CALL_LIMIT,
        )

    @staticmethod
    def _validate_rule_results(
        rule_results: tuple[RuleResult, ...],
        *,
        retrieved_ids: dict[str, RetrievedChunk],
        blocks: tuple[SourceBlock, ...],
    ) -> tuple[tuple[RuleResult, ...], tuple[ValidationFinding, ...]]:
        """Flag doubtful rule results, keeping each one for evaluators to see.

        Only evidence that does not match the attachment is removed. The rule
        result itself stays, so the model's claim remains visible.
        """
        findings: list[ValidationFinding] = []
        counts = Counter(rule.rule for rule in rule_results)
        duplicates = tuple(rule for rule, count in counts.items() if count > 1)
        if duplicates:
            findings.append(
                ValidationFinding(
                    code=ValidationFindingCode.DUPLICATE_RULE_RESULT,
                    detail="The model returned more than one result for a rule.",
                    citation_ids=duplicates,
                )
            )
        not_retrieved = tuple(
            dict.fromkeys(
                rule.rule for rule in rule_results if rule.rule not in retrieved_ids
            )
        )
        if not_retrieved:
            findings.append(
                ValidationFinding(
                    code=ValidationFindingCode.RULE_NOT_RETRIEVED,
                    detail="The model judged rules absent from retrieved candidates.",
                    citation_ids=not_retrieved,
                )
            )
        kept: list[RuleResult] = []
        for rule in rule_results:
            evidence = rule.evidence
            if evidence is None:
                kept.append(rule)
                continue
            matching = tuple(
                block
                for block in blocks
                if block.file_id == evidence.file_id
                and block.locator == evidence.locator
            )
            excerpt = _normalise_whitespace(evidence.excerpt)
            if not matching:
                findings.append(
                    ValidationFinding(
                        code=ValidationFindingCode.REPORT_REFERENCE_INVALID,
                        detail=(
                            "A rule result's evidence named a file or locator "
                            "that is not in the attachments."
                        ),
                        citation_ids=(rule.rule,),
                    )
                )
            elif not any(
                excerpt in _normalise_whitespace(block.text) for block in matching
            ):
                findings.append(
                    ValidationFinding(
                        code=ValidationFindingCode.REPORT_EXCERPT_NOT_FOUND,
                        detail=(
                            "A rule result's excerpt did not match its "
                            "attachment locator."
                        ),
                        citation_ids=(rule.rule,),
                    )
                )
            else:
                kept.append(rule)
                continue
            kept.append(rule.model_copy(update={"evidence": None}))
        return tuple(kept), tuple(findings)

    def _step(
        self,
        sequence: int,
        action: ExecutionAction,
        summary: str,
        *,
        status: ExecutionStatus = ExecutionStatus.COMPLETED,
    ) -> ExecutionStep:
        return ExecutionStep(
            sequence=sequence,
            agent=self._profile.execution_agent,
            action=action,
            status=status,
            summary=summary,
        )

    def _failure(
        self,
        *,
        message: str,
        reason: TerminationReason,
        model_calls: int,
        searches: int,
        retrieved_chunks: tuple[RetrievedChunk, ...],
        summaries: tuple[AgentActionSummary, ...],
        controller_events: tuple[ControllerEvent, ...],
        model_actions: tuple[AgentAction, ...],
        steps: tuple[ExecutionStep, ...],
    ) -> AgentTurnResult:
        """Build one safe failure result without internal exception details."""
        if reason not in (
            TerminationReason.PROVIDER_ERROR,
            TerminationReason.RETRIEVAL_ERROR,
        ):
            log_failure(
                event="agent_stop",
                agent=self._profile.execution_agent.value,
                operation="execute_review",
                code=reason.value,
                attempt=model_calls,
            )
        failed_search_summary = self._FAILED_SEARCH_SUMMARIES.get(reason)
        if failed_search_summary is not None:
            steps = (
                *steps,
                self._step(
                    len(steps) + 1,
                    ExecutionAction.SEARCH,
                    failed_search_summary,
                    status=ExecutionStatus.FAILED,
                ),
            )
        return AgentTurnResult(
            status=AgentTurnStatus.FAILED,
            message=message,
            retrieved_chunks=retrieved_chunks,
            action_summaries=summaries,
            controller_events=controller_events,
            model_actions=model_actions,
            execution_steps=steps,
            termination_reason=reason,
            model_calls=model_calls,
            searches=searches,
        )
