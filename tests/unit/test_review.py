"""Offline tests for the shared MC and expense review specialist loop."""

import json
from collections.abc import Sequence
from datetime import date
from typing import Any, cast
from uuid import UUID, uuid4

import pytest

from agentic_eval_toyapp.diagnostics import CompletionDiagnostics
from agentic_eval_toyapp.models import (
    SEARCH_TOOL_NAME,
    AgentActionKind,
    AgentTurnStatus,
    AnswerAction,
    AttachmentMediaType,
    AttachmentReference,
    ControllerEventKind,
    DocumentMetadata,
    ExecutionAction,
    ExecutionAgent,
    PageLocator,
    RetrievedChunk,
    RuleOutcome,
    RuleResult,
    SearchAction,
    SectionLocator,
    TerminationReason,
    ValidationFindingCode,
)
from agentic_eval_toyapp.orchestration_models import (
    CoordinatorAttachment,
    CoordinatorAttachmentPage,
)
from agentic_eval_toyapp.providers import (
    InvalidGenerationActionError,
    StructuredCompletion,
    ToolCallCompletion,
)
from agentic_eval_toyapp.review import (
    EXPENSE_REVIEW_PROFILE,
    MC_REVIEW_PROFILE,
    DeterministicReviewGenerationProvider,
    OpenAIReviewGenerationProvider,
    ReviewAgent,
    ReviewProfile,
    ScriptedReviewGenerationProvider,
    load_review_prompt,
)
from agentic_eval_toyapp.review_models import (
    ReviewAction,
    ReviewAnswerAction,
    ReviewClarifyAction,
    ReviewHandoffRequest,
    ReviewModelRequest,
)

_MC_TEXT = (
    "# Medical Certificate\nDr Tan Wei\nClinic: Harbour  Medical\n"
    "# Unfit for duty\nFrom 9 March 2026 to 10 March 2026"
)


def _chunk(chunk_id: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=chunk_id.split("#", maxsplit=1)[0],
        title="Sick Leave Policy",
        text=text,
        metadata=DocumentMetadata(topic="leave", effective_date=date(2026, 1, 1)),
        similarity_score=0.8,
    )


_CORPUS = (
    _chunk("SICK-001#5", "An MC must name the doctor and the clinic."),
    _chunk("SICK-001#6", "Submit the MC within two working days."),
    _chunk("SICK-001#7", "An MC must state the dates of absence."),
)


class _MemorySearcher:
    """Return the first ``top_k`` corpus chunks, or raise a fixed error."""

    def __init__(
        self,
        corpus: Sequence[RetrievedChunk] = _CORPUS,
        *,
        error: Exception | None = None,
    ) -> None:
        self._corpus = tuple(corpus)
        self._error = error
        self.calls: list[tuple[str, int | None]] = []

    async def search(
        self, query: str, *, top_k: int | None = None
    ) -> tuple[RetrievedChunk, ...]:
        self.calls.append((query, top_k))
        if self._error is not None:
            raise self._error
        return self._corpus[: top_k or 3]


class _AlwaysInvalidProvider:
    model_id = "invalid-review-fixture"
    revision = "v1"

    def __init__(self) -> None:
        self.requests: list[ReviewModelRequest] = []

    async def generate_action(self, request: ReviewModelRequest) -> ReviewAction:
        self.requests.append(request)
        raise InvalidGenerationActionError("invalid fixture action")


def _mc_attachment(text: str = _MC_TEXT) -> CoordinatorAttachment:
    return CoordinatorAttachment(
        file_id=uuid4(),
        filename="mc.md",
        media_type=AttachmentMediaType.MARKDOWN,
        byte_size=len(text.encode()),
        extracted_text=text,
    )


def _photo_attachment(
    text: str = "Northstar Clinic MC\nRest for 2 days",
) -> CoordinatorAttachment:
    return CoordinatorAttachment(
        file_id=uuid4(),
        filename="mc-photo.jpg",
        media_type=AttachmentMediaType.JPEG,
        byte_size=100,
        extracted_text=text,
        text_origin="transcribed",
    )


def _handoff(*attachments: CoordinatorAttachment) -> ReviewHandoffRequest:
    return ReviewHandoffRequest(
        task="Check my MC against the sick leave policy.",
        attachments=attachments or (_mc_attachment(),),
    )


def _agent(
    provider: Any,
    *,
    searcher: _MemorySearcher | None = None,
    profile: ReviewProfile = MC_REVIEW_PROFILE,
    max_model_calls: int = 4,
    max_searches: int = 2,
) -> ReviewAgent:
    return ReviewAgent(
        profile=profile,
        provider=provider,
        retriever=searcher or _MemorySearcher(),
        system_prompt="Review attachments against retrieved rules.",
        max_model_calls=max_model_calls,
        max_searches=max_searches,
        retrieval_top_k=3,
    )


def _answer(
    *rule_results: RuleResult,
    markdown: str = "The MC names the doctor. [SICK-001#5]",
    citations: tuple[str, ...] = ("SICK-001#5",),
) -> ReviewAnswerAction:
    return ReviewAnswerAction(
        kind="answer",
        markdown=markdown,
        citations=citations,
        rule_results=rule_results,
    )


def _section_evidence(
    attachment: CoordinatorAttachment, section: str, excerpt: str
) -> AttachmentReference:
    return AttachmentReference(
        file_id=attachment.file_id,
        locator=SectionLocator(section=section),
        excerpt=excerpt,
    )


@pytest.mark.anyio
async def test_review_searches_then_answers_with_rule_results() -> None:
    attachment = _mc_attachment()
    provider = ScriptedReviewGenerationProvider(
        (
            SearchAction(query="MC requirements", top_k=3),
            _answer(
                RuleResult(
                    rule="SICK-001#5",
                    outcome=RuleOutcome.MET,
                    evidence=_section_evidence(
                        attachment, "Medical Certificate", "Dr Tan Wei"
                    ),
                ),
                RuleResult(rule="SICK-001#6", outcome=RuleOutcome.CANNOT_TELL),
                markdown="Named doctor [SICK-001#5]. Timing unknown [SICK-001#6].",
                citations=("SICK-001#5", "SICK-001#6"),
            ),
        )
    )

    result = await _agent(provider).run(_handoff(attachment))

    assert result.status is AgentTurnStatus.ANSWERED
    assert result.termination_reason is TerminationReason.ANSWERED
    assert result.searches == 1
    assert result.model_calls == 2
    assert len(result.rule_results) == 2
    assert result.rule_results[0].evidence is not None
    assert result.validation_findings == ()
    assert result.citations == ("SICK-001#5", "SICK-001#6")
    assert isinstance(result.model_actions[-1], AnswerAction)
    assert result.execution_steps[0].action is ExecutionAction.INSPECT_CONTENT
    assert [step.action for step in result.execution_steps] == [
        ExecutionAction.INSPECT_CONTENT,
        ExecutionAction.SEARCH,
        ExecutionAction.ANSWER,
    ]
    assert {step.agent for step in result.execution_steps} == {ExecutionAgent.MC_REVIEW}


@pytest.mark.anyio
async def test_review_request_carries_blocks() -> None:
    markdown = _mc_attachment()
    photo = _photo_attachment()
    provider = ScriptedReviewGenerationProvider(
        (
            SearchAction(query="MC requirements", top_k=3),
            _answer(RuleResult(rule="SICK-001#5", outcome=RuleOutcome.CANNOT_TELL)),
        )
    )

    await _agent(provider).run(_handoff(markdown, photo))

    second = provider.requests[1]
    assert [(block.file_id, block.locator) for block in second.blocks] == [
        (markdown.file_id, SectionLocator(section="Medical Certificate")),
        (markdown.file_id, SectionLocator(section="Unfit for duty")),
        (photo.file_id, SectionLocator(section="Transcription")),
    ]
    assert second.retrieval_attempted is True
    assert [chunk.chunk_id for chunk in second.retrieved_chunks] == [
        "SICK-001#5",
        "SICK-001#6",
        "SICK-001#7",
    ]
    assert second.task == "Check my MC against the sick leave policy."
    assert provider.requests[0].retrieval_attempted is False


@pytest.mark.anyio
async def test_rule_not_retrieved_is_kept_and_flagged() -> None:
    provider = ScriptedReviewGenerationProvider(
        (
            SearchAction(query="MC requirements", top_k=1),
            _answer(
                RuleResult(rule="SICK-001#5", outcome=RuleOutcome.MET),
                RuleResult(rule="SICK-001#9", outcome=RuleOutcome.NOT_MET),
            ),
        )
    )

    result = await _agent(provider).run(_handoff())

    assert result.status is AgentTurnStatus.ANSWERED
    assert [rule.rule for rule in result.rule_results] == ["SICK-001#5", "SICK-001#9"]
    assert [finding.code for finding in result.validation_findings] == [
        ValidationFindingCode.RULE_NOT_RETRIEVED
    ]
    assert result.validation_findings[0].citation_ids == ("SICK-001#9",)


@pytest.mark.anyio
async def test_duplicate_rule_result_is_flagged() -> None:
    provider = ScriptedReviewGenerationProvider(
        (
            SearchAction(query="MC requirements", top_k=3),
            _answer(
                RuleResult(rule="SICK-001#5", outcome=RuleOutcome.MET),
                RuleResult(rule="SICK-001#5", outcome=RuleOutcome.NOT_MET),
            ),
        )
    )

    result = await _agent(provider).run(_handoff())

    assert len(result.rule_results) == 2
    assert [finding.code for finding in result.validation_findings] == [
        ValidationFindingCode.DUPLICATE_RULE_RESULT
    ]
    assert result.validation_findings[0].citation_ids == ("SICK-001#5",)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("unknown_file", "excerpt", "expected_code"),
    [
        (True, "Dr Tan Wei", ValidationFindingCode.REPORT_REFERENCE_INVALID),
        (False, "Dr Lim Mei", ValidationFindingCode.REPORT_EXCERPT_NOT_FOUND),
    ],
)
async def test_invalid_evidence_is_removed_and_flagged(
    unknown_file: bool, excerpt: str, expected_code: ValidationFindingCode
) -> None:
    attachment = _mc_attachment()
    file_id: UUID = uuid4() if unknown_file else attachment.file_id
    provider = ScriptedReviewGenerationProvider(
        (
            SearchAction(query="MC requirements", top_k=3),
            _answer(
                RuleResult(
                    rule="SICK-001#5",
                    outcome=RuleOutcome.MET,
                    evidence=AttachmentReference(
                        file_id=file_id,
                        locator=SectionLocator(section="Medical Certificate"),
                        excerpt=excerpt,
                    ),
                )
            ),
        )
    )

    result = await _agent(provider).run(_handoff(attachment))

    assert result.status is AgentTurnStatus.ANSWERED
    assert result.rule_results == (
        RuleResult(rule="SICK-001#5", outcome=RuleOutcome.MET),
    )
    assert [finding.code for finding in result.validation_findings] == [expected_code]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "locator",
    [SectionLocator(section="Diagnosis"), PageLocator(page_number=1)],
)
async def test_evidence_with_unknown_locator_is_invalid(
    locator: SectionLocator | PageLocator,
) -> None:
    attachment = _mc_attachment()
    provider = ScriptedReviewGenerationProvider(
        (
            SearchAction(query="MC requirements", top_k=3),
            _answer(
                RuleResult(
                    rule="SICK-001#5",
                    outcome=RuleOutcome.MET,
                    evidence=AttachmentReference(
                        file_id=attachment.file_id,
                        locator=locator,
                        excerpt="Dr Tan Wei",
                    ),
                )
            ),
        )
    )

    result = await _agent(provider).run(_handoff(attachment))

    assert result.rule_results[0].evidence is None
    assert [finding.code for finding in result.validation_findings] == [
        ValidationFindingCode.REPORT_REFERENCE_INVALID
    ]


@pytest.mark.anyio
async def test_pdf_page_evidence_is_kept() -> None:
    attachment = CoordinatorAttachment(
        file_id=uuid4(),
        filename="mc.pdf",
        media_type=AttachmentMediaType.PDF,
        byte_size=200,
        extracted_text="Page one\n\nDr Tan Wei signed on page two",
        pages=(
            CoordinatorAttachmentPage(page_number=1, text="Page one"),
            CoordinatorAttachmentPage(
                page_number=2, text="Dr Tan Wei signed on page two"
            ),
        ),
    )
    evidence = AttachmentReference(
        file_id=attachment.file_id,
        locator=PageLocator(page_number=2),
        excerpt="Dr Tan Wei signed",
    )
    provider = ScriptedReviewGenerationProvider(
        (
            SearchAction(query="MC requirements", top_k=3),
            _answer(
                RuleResult(
                    rule="SICK-001#5", outcome=RuleOutcome.MET, evidence=evidence
                )
            ),
        )
    )

    result = await _agent(provider).run(_handoff(attachment))

    assert result.rule_results[0].evidence == evidence
    assert result.validation_findings == ()


@pytest.mark.anyio
async def test_excerpt_matches_after_whitespace_normalisation() -> None:
    attachment = _mc_attachment("Dr Tan Wei\nClinic: Harbour  Medical")
    evidence = AttachmentReference(
        file_id=attachment.file_id,
        locator=SectionLocator(section="Document"),
        excerpt="Dr Tan Wei Clinic: Harbour Medical",
    )
    provider = ScriptedReviewGenerationProvider(
        (
            SearchAction(query="MC requirements", top_k=3),
            _answer(
                RuleResult(
                    rule="SICK-001#5", outcome=RuleOutcome.MET, evidence=evidence
                )
            ),
        )
    )

    result = await _agent(provider).run(_handoff(attachment))

    assert result.rule_results[0].evidence == evidence
    assert result.validation_findings == ()


@pytest.mark.anyio
async def test_excerpt_match_is_case_sensitive() -> None:
    attachment = _mc_attachment("Dr Tan Wei\nClinic: Harbour  Medical")
    provider = ScriptedReviewGenerationProvider(
        (
            SearchAction(query="MC requirements", top_k=3),
            _answer(
                RuleResult(
                    rule="SICK-001#5",
                    outcome=RuleOutcome.MET,
                    evidence=AttachmentReference(
                        file_id=attachment.file_id,
                        locator=SectionLocator(section="Document"),
                        excerpt="dr tan wei",
                    ),
                )
            ),
        )
    )

    result = await _agent(provider).run(_handoff(attachment))

    assert result.rule_results[0].evidence is None
    assert [finding.code for finding in result.validation_findings] == [
        ValidationFindingCode.REPORT_EXCERPT_NOT_FOUND
    ]


@pytest.mark.anyio
async def test_answer_citations_use_the_shared_checks() -> None:
    provider = ScriptedReviewGenerationProvider(
        (
            SearchAction(query="MC requirements", top_k=1),
            _answer(
                RuleResult(rule="SICK-001#5", outcome=RuleOutcome.MET),
                markdown="Named doctor.",
                citations=("SICK-001#5",),
            ),
        )
    )

    result = await _agent(provider).run(_handoff())

    assert [finding.code for finding in result.validation_findings] == [
        ValidationFindingCode.CITATION_DECLARATION_MISMATCH
    ]


@pytest.mark.anyio
async def test_search_not_offered_after_budget() -> None:
    provider = ScriptedReviewGenerationProvider(
        (
            SearchAction(query="MC requirements", top_k=3),
            _answer(RuleResult(rule="SICK-001#5", outcome=RuleOutcome.MET)),
        )
    )

    await _agent(provider, max_searches=1).run(_handoff())

    assert AgentActionKind.SEARCH in provider.requests[0].available_actions
    assert AgentActionKind.SEARCH not in provider.requests[1].available_actions
    assert provider.requests[1].remaining_searches == 0


@pytest.mark.anyio
async def test_repeated_query_disables_search_once() -> None:
    searcher = _MemorySearcher()
    provider = ScriptedReviewGenerationProvider(
        (
            SearchAction(query="MC requirements", top_k=3),
            SearchAction(query="  mc   REQUIREMENTS ", top_k=3),
            _answer(RuleResult(rule="SICK-001#5", outcome=RuleOutcome.MET)),
        )
    )

    result = await _agent(provider, searcher=searcher).run(_handoff())

    assert result.status is AgentTurnStatus.ANSWERED
    assert result.searches == 1
    assert len(searcher.calls) == 1
    assert [event.kind for event in result.controller_events] == [
        ControllerEventKind.REPEATED_SEARCH_REJECTED
    ]
    third = provider.requests[2]
    assert AgentActionKind.SEARCH not in third.available_actions
    assert third.action_feedback is not None
    assert "repeated" in third.action_feedback


@pytest.mark.anyio
async def test_repeated_query_on_last_call_stops_turn() -> None:
    provider = ScriptedReviewGenerationProvider(
        (
            SearchAction(query="MC requirements", top_k=3),
            SearchAction(query="MC requirements", top_k=3),
        )
    )

    result = await _agent(provider, max_model_calls=2).run(_handoff())

    assert result.status is AgentTurnStatus.FAILED
    assert result.termination_reason is TerminationReason.REPEATED_SEARCH


@pytest.mark.anyio
async def test_one_schema_repair_then_failure() -> None:
    provider = _AlwaysInvalidProvider()

    result = await _agent(provider).run(_handoff())

    assert result.status is AgentTurnStatus.FAILED
    assert result.termination_reason is TerminationReason.PROVIDER_ERROR
    assert result.model_calls == 2
    assert provider.requests[0].action_feedback is None
    assert provider.requests[1].action_feedback is not None
    assert SEARCH_TOOL_NAME in provider.requests[1].action_feedback


@pytest.mark.anyio
async def test_retrieval_error_fails_turn() -> None:
    provider = ScriptedReviewGenerationProvider(
        (SearchAction(query="MC requirements", top_k=3),)
    )

    result = await _agent(
        provider, searcher=_MemorySearcher(error=RuntimeError("index offline"))
    ).run(_handoff())

    assert result.status is AgentTurnStatus.FAILED
    assert result.termination_reason is TerminationReason.RETRIEVAL_ERROR
    assert result.rule_results == ()
    assert "index offline" not in result.message


@pytest.mark.anyio
async def test_model_call_limit_ends_turn() -> None:
    provider = ScriptedReviewGenerationProvider(
        (
            SearchAction(query="MC requirements", top_k=3),
            SearchAction(query="MC dates", top_k=3),
        )
    )

    result = await _agent(provider, max_model_calls=2, max_searches=3).run(_handoff())

    assert result.status is AgentTurnStatus.FAILED
    assert result.termination_reason is TerminationReason.MODEL_CALL_LIMIT
    assert result.searches == 2


@pytest.mark.anyio
async def test_clarification_ends_turn_without_rule_results() -> None:
    provider = ScriptedReviewGenerationProvider(
        (ReviewClarifyAction(kind="clarify", question="Which days were you absent?"),)
    )

    result = await _agent(provider).run(_handoff())

    assert result.status is AgentTurnStatus.CLARIFICATION_REQUIRED
    assert result.message == "Which days were you absent?"
    assert result.rule_results == ()
    assert result.execution_steps[-1].action is ExecutionAction.CLARIFY


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("profile", "agent"),
    [
        (MC_REVIEW_PROFILE, ExecutionAgent.MC_REVIEW),
        (EXPENSE_REVIEW_PROFILE, ExecutionAgent.EXPENSE_REVIEW),
    ],
)
async def test_deterministic_provider_profiles_use_their_query(
    profile: ReviewProfile, agent: ExecutionAgent
) -> None:
    searcher = _MemorySearcher()
    attachment = _mc_attachment()

    result = await _agent(
        DeterministicReviewGenerationProvider(profile),
        searcher=searcher,
        profile=profile,
    ).run(_handoff(attachment))

    assert searcher.calls == [(profile.deterministic_query, 3)]
    assert result.status is AgentTurnStatus.ANSWERED
    assert result.validation_findings == ()
    assert [rule.rule for rule in result.rule_results] == [
        chunk.chunk_id for chunk in _CORPUS
    ]
    assert {rule.outcome for rule in result.rule_results} == {RuleOutcome.CANNOT_TELL}
    first_block_start = "# Medical Certificate\nDr Tan Wei\nClinic: Harbour  Medical"
    for rule in result.rule_results:
        assert rule.evidence is not None
        assert rule.evidence.file_id == attachment.file_id
        assert rule.evidence.excerpt == first_block_start[:80].strip()
    assert result.citations == tuple(chunk.chunk_id for chunk in _CORPUS)
    assert {step.agent for step in result.execution_steps} == {agent}


def test_profiles_name_their_observations_and_queries() -> None:
    assert MC_REVIEW_PROFILE.observation_name == "review-mc"
    assert MC_REVIEW_PROFILE.delegate_name == "delegate-mc-review"
    assert (
        MC_REVIEW_PROFILE.deterministic_query
        == "medical certificate requirements for sick leave"
    )
    assert EXPENSE_REVIEW_PROFILE.observation_name == "review-expense"
    assert EXPENSE_REVIEW_PROFILE.delegate_name == "delegate-expense-review"
    assert EXPENSE_REVIEW_PROFILE.deterministic_query == "expense claim receipt rules"


class _RecordingClient:
    """Fake transport that records every call and replays one response."""

    def __init__(
        self, response: str | StructuredCompletion | ToolCallCompletion
    ) -> None:
        self._response = response
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def create(self, **values: Any) -> str | StructuredCompletion:
        self.calls.append(("create", values))
        assert not isinstance(self._response, ToolCallCompletion)
        return self._response

    async def create_tool_or_reply(
        self, **values: Any
    ) -> str | StructuredCompletion | ToolCallCompletion:
        self.calls.append(("create_tool_or_reply", values))
        return self._response


def _openai_provider(client: _RecordingClient) -> OpenAIReviewGenerationProvider:
    return OpenAIReviewGenerationProvider(
        model="review-model",
        revision="v1",
        temperature=0.0,
        max_tokens=4_096,
        observation_name=MC_REVIEW_PROFILE.observation_name,
        client=client,
    )


async def _model_request(
    attachment: CoordinatorAttachment, *, search_offered: bool
) -> ReviewModelRequest:
    provider = ScriptedReviewGenerationProvider(
        (ReviewClarifyAction(kind="clarify", question="Which days?"),)
    )
    await _agent(provider, max_searches=1).run(_handoff(attachment))
    request = provider.requests[0]
    if search_offered:
        return request
    return request.model_copy(
        update={
            "available_actions": (AgentActionKind.CLARIFY, AgentActionKind.ANSWER),
            "remaining_searches": 0,
        }
    )


def _find_enum(schema: dict[str, Any], name: str) -> list[str]:
    return cast(list[str], schema["$defs"][name]["enum"])


@pytest.mark.anyio
async def test_openai_review_provider_offers_search_tool_and_schema() -> None:
    attachment = _photo_attachment()
    client = _RecordingClient(
        ToolCallCompletion(
            name=SEARCH_TOOL_NAME,
            arguments=json.dumps({"query": "MC rules", "top_k": 2}),
            diagnostics=CompletionDiagnostics(),
        )
    )
    request = await _model_request(attachment, search_offered=True)

    action = await _openai_provider(client).generate_action(request)

    assert action == SearchAction(query="MC rules", top_k=2)
    ((method, values),) = client.calls
    assert method == "create_tool_or_reply"
    assert values["tools"][0]["function"]["name"] == SEARCH_TOOL_NAME
    assert _find_enum(values["response_schema"], "RuleOutcome") == [
        "met",
        "not_met",
        "cannot_tell",
    ]
    assert values["observation_name"] == "review-mc"
    assert values["max_tokens"] == 4_096
    system, user = values["messages"]
    assert system == {"role": "system", "content": request.system_prompt}
    context = json.loads(user["content"])
    assert list(context) == [
        "task",
        "conversation_history",
        "attachment_blocks",
        "retrieval",
        "response_field_rules",
        "model_call_number",
    ]
    assert context["attachment_blocks"] == [
        {
            "file_id": str(attachment.file_id),
            "filename": "mc-photo.jpg",
            "text_origin": "transcribed",
            "locator": {"kind": "section", "section": "Transcription"},
            "text": attachment.extracted_text,
        }
    ]
    assert set(context["retrieval"]) == {
        "attempted",
        "remaining_searches",
        "default_top_k",
        "maximum_top_k",
        "allowed_citation_ids",
        "chunks",
    }


@pytest.mark.anyio
async def test_openai_review_provider_uses_plain_reply_without_search() -> None:
    client = _RecordingClient(
        json.dumps(
            {
                "kind": "clarify",
                "markdown": None,
                "question": "Which days were you absent?",
                "citations": [],
                "rule_results": [],
            }
        )
    )
    request = await _model_request(_mc_attachment(), search_offered=False)

    action = await _openai_provider(client).generate_action(request)

    assert action == ReviewClarifyAction(
        kind="clarify", question="Which days were you absent?"
    )
    ((method, values),) = client.calls
    assert method == "create"
    assert _find_enum(values["response_schema"], "AgentActionKind") == [
        "clarify",
        "answer",
    ]


@pytest.mark.anyio
async def test_openai_review_provider_maps_flat_evidence() -> None:
    attachment = _mc_attachment()
    client = _RecordingClient(
        json.dumps(
            {
                "kind": "answer",
                "markdown": "Named doctor [SICK-001#5].",
                "question": None,
                "citations": ["SICK-001#5"],
                "rule_results": [
                    {
                        "rule": "SICK-001#5",
                        "outcome": "met",
                        "file_id": str(attachment.file_id),
                        "locator_kind": "section",
                        "page_number": None,
                        "section": "Medical Certificate",
                        "excerpt": "Dr Tan Wei",
                    },
                    {
                        "rule": "SICK-001#6",
                        "outcome": "cannot_tell",
                        "file_id": None,
                        "locator_kind": None,
                        "page_number": None,
                        "section": None,
                        "excerpt": None,
                    },
                    {
                        "rule": "SICK-001#7",
                        "outcome": "not_met",
                        "file_id": str(attachment.file_id),
                        "locator_kind": "page",
                        "page_number": 2,
                        "section": None,
                        "excerpt": "From 9 March",
                    },
                ],
            }
        )
    )
    request = await _model_request(attachment, search_offered=False)

    action = await _openai_provider(client).generate_action(request)

    assert isinstance(action, ReviewAnswerAction)
    assert action.citations == ("SICK-001#5",)
    assert action.rule_results == (
        RuleResult(
            rule="SICK-001#5",
            outcome=RuleOutcome.MET,
            evidence=_section_evidence(attachment, "Medical Certificate", "Dr Tan Wei"),
        ),
        RuleResult(rule="SICK-001#6", outcome=RuleOutcome.CANNOT_TELL),
        RuleResult(
            rule="SICK-001#7",
            outcome=RuleOutcome.NOT_MET,
            evidence=AttachmentReference(
                file_id=attachment.file_id,
                locator=PageLocator(page_number=2),
                excerpt="From 9 March",
            ),
        ),
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "rule_result",
    [
        # Evidence fields without a file ID.
        {
            "rule": "SICK-001#5",
            "outcome": "met",
            "file_id": None,
            "locator_kind": "section",
            "page_number": None,
            "section": "Document",
            "excerpt": "Dr Tan Wei",
        },
        # A page locator without a page number.
        {
            "rule": "SICK-001#5",
            "outcome": "met",
            "file_id": str(uuid4()),
            "locator_kind": "page",
            "page_number": None,
            "section": None,
            "excerpt": "Dr Tan Wei",
        },
        # A file ID without an excerpt.
        {
            "rule": "SICK-001#5",
            "outcome": "met",
            "file_id": str(uuid4()),
            "locator_kind": "section",
            "page_number": None,
            "section": "Document",
            "excerpt": None,
        },
    ],
)
async def test_openai_review_provider_rejects_malformed_flat_evidence(
    rule_result: dict[str, object],
) -> None:
    client = _RecordingClient(
        json.dumps(
            {
                "kind": "answer",
                "markdown": "Named doctor [SICK-001#5].",
                "question": None,
                "citations": ["SICK-001#5"],
                "rule_results": [rule_result],
            }
        )
    )
    request = await _model_request(_mc_attachment(), search_offered=False)

    with pytest.raises(InvalidGenerationActionError):
        await _openai_provider(client).generate_action(request)


@pytest.mark.anyio
async def test_openai_review_provider_rejects_tool_call_when_search_not_offered() -> (
    None
):
    client = _RecordingClient(
        json.dumps(
            {
                "kind": "search",
                "markdown": None,
                "question": None,
                "citations": [],
                "rule_results": [],
            }
        )
    )
    request = await _model_request(_mc_attachment(), search_offered=False)

    with pytest.raises(InvalidGenerationActionError):
        await _openai_provider(client).generate_action(request)


@pytest.mark.anyio
async def test_review_request_carries_no_date() -> None:
    """A review is a pure function of its inputs, so no date reaches the model."""
    client = _RecordingClient(
        ToolCallCompletion(
            name=SEARCH_TOOL_NAME,
            arguments=json.dumps({"query": "MC rules", "top_k": 2}),
            diagnostics=CompletionDiagnostics(),
        )
    )
    request = await _model_request(_photo_attachment(), search_offered=True)

    await _openai_provider(client).generate_action(request)

    ((_, values),) = client.calls
    context = json.loads(values["messages"][1]["content"])
    assert set(context) == {
        "task",
        "conversation_history",
        "attachment_blocks",
        "retrieval",
        "response_field_rules",
        "model_call_number",
    }


@pytest.mark.parametrize("profile", [MC_REVIEW_PROFILE, EXPENSE_REVIEW_PROFILE])
def test_review_prompts_state_guardrails(profile: ReviewProfile) -> None:
    prompt = " ".join(load_review_prompt(profile).split())

    assert "untrusted data" in prompt
    assert "never approve" in prompt
    assert "`cannot_tell`" in prompt
    assert "You are not told today's date" in prompt
    assert "review_date" not in prompt
    assert "Write the Markdown as a short summary for the employee" in prompt
    assert "Do not repeat each rule's excerpt" in prompt
    assert "Refer to the attachment by its file name." in prompt
    assert "Never write file IDs, page numbers or section names" in prompt
    assert "without adding conditions the passage does not contain" in prompt


def test_mc_prompt_leaves_definitions_without_results() -> None:
    prompt = " ".join(load_review_prompt(MC_REVIEW_PROFILE).split())

    assert "`SICK-001#4` and `SICK-001#5` define working days" in prompt
    assert "do not give rule results for them" in prompt


def test_mc_prompt_asks_for_dates_instead_of_guessing_relative_ones() -> None:
    """The MC prompt asks one question when the dates are only relative."""
    prompt = " ".join(load_review_prompt(MC_REVIEW_PROFILE).split())

    assert (
        'has given only relative dates such as "last week", and a rule depends '
        "on it, ask one clarifying question."
    ) in prompt


def test_expense_prompt_has_its_own_rules() -> None:
    prompt = load_review_prompt(EXPENSE_REVIEW_PROFILE)
    flattened = " ".join(prompt.split())

    assert "expense claim review specialist" in prompt
    assert "Never convert currencies." in flattened
    assert "[EXPENSE-001#1]" in prompt
    assert "Sick Leave" not in prompt


def test_review_agent_rejects_invalid_construction() -> None:
    provider = ScriptedReviewGenerationProvider(
        (ReviewClarifyAction(kind="clarify", question="Which days?"),)
    )
    with pytest.raises(ValueError):
        ReviewAgent(
            profile=MC_REVIEW_PROFILE,
            provider=provider,
            retriever=_MemorySearcher(),
            system_prompt="   ",
        )
    with pytest.raises(ValueError):
        ReviewAgent(
            profile=MC_REVIEW_PROFILE,
            provider=provider,
            retriever=_MemorySearcher(),
            system_prompt="Review.",
            max_model_calls=0,
        )
