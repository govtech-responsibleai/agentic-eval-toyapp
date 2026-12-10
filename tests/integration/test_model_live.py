"""Opt-in connectivity test for the configured OpenAI-compatible provider."""

from pathlib import Path
from uuid import uuid4

import pytest
from anyio import CapacityLimiter

from agentic_eval_toyapp.app import (
    _build_policy_retriever,  # pyright: ignore[reportPrivateUsage]
    _build_review_agent,  # pyright: ignore[reportPrivateUsage]
)
from agentic_eval_toyapp.backpressure import RateLimitedCompletionClient
from agentic_eval_toyapp.clock import SystemClock
from agentic_eval_toyapp.config import AppSettings, GenerationProviderKind
from agentic_eval_toyapp.coordinator import (
    build_openai_coordinator_provider,
    load_coordinator_prompt,
)
from agentic_eval_toyapp.models import (
    AgentTurnStatus,
    AnswerAction,
    AttachmentMediaType,
    ClarifyAction,
    ModelRequest,
    SearchAction,
)
from agentic_eval_toyapp.orchestration_models import (
    CoordinatorActionKind,
    CoordinatorAttachment,
    CoordinatorRequest,
    CoordinatorRouteRagAction,
)
from agentic_eval_toyapp.providers import (
    OpenAIChatGenerationProvider,
    OpenAICompatibleChatClient,
)
from agentic_eval_toyapp.retrieval import AsyncRetriever
from agentic_eval_toyapp.review import MC_REVIEW_PROFILE
from agentic_eval_toyapp.review_models import ReviewHandoffRequest

_MC_FIXTURE = Path(__file__).parents[1] / "fixtures" / "sample_mc.txt"


@pytest.mark.anyio
@pytest.mark.model_live
async def test_configured_model_returns_a_valid_agent_action() -> None:
    """Platform credentials and structured-output support should work together."""
    settings = AppSettings()
    if settings.generation_provider is not GenerationProviderKind.OPENAI:
        pytest.fail("TOYAPP_GENERATION_PROVIDER must be openai for the live model test")
    api_key, base_url = settings.require_openai_configuration()
    provider = OpenAIChatGenerationProvider(
        api_key=api_key,
        base_url=base_url,
        model=settings.generation_model,
        revision=settings.generation_model_revision,
        temperature=settings.generation_temperature,
        max_tokens=settings.generation_max_tokens,
        timeout_seconds=settings.generation_timeout_seconds,
    )

    action = await provider.generate_action(
        ModelRequest(
            system_prompt=(
                "Return exactly one structured search action for a policy question."
            ),
            user_message="How many annual leave days do employees receive?",
            model_call_number=1,
            remaining_searches=2,
        )
    )

    assert isinstance(action, SearchAction | ClarifyAction | AnswerAction)


@pytest.mark.anyio
@pytest.mark.model_live
async def test_configured_model_returns_a_valid_coordinator_route() -> None:
    """The gateway should accept the coordinator's strict structured schema."""
    settings = AppSettings()
    if settings.generation_provider is not GenerationProviderKind.OPENAI:
        pytest.fail("TOYAPP_GENERATION_PROVIDER must be openai for the live model test")
    api_key, base_url = settings.require_openai_configuration()
    provider = build_openai_coordinator_provider(
        api_key=api_key,
        base_url=base_url,
        model=settings.generation_model,
        revision=settings.generation_model_revision,
        temperature=settings.generation_temperature,
        max_tokens=settings.generation_max_tokens,
        timeout_seconds=settings.generation_timeout_seconds,
    )

    action = await provider.generate_action(
        CoordinatorRequest(
            system_prompt=load_coordinator_prompt(),
            user_message="How many annual leave days do employees receive?",
            available_actions=(CoordinatorActionKind.ROUTE_RAG,),
            model_call_number=1,
        )
    )

    assert isinstance(action, CoordinatorRouteRagAction)


@pytest.mark.anyio
@pytest.mark.model_live
async def test_live_mc_review_returns_rule_results() -> None:
    """The MC reviewer should search the sick leave rules and judge them.

    The model is stochastic, so only the structure of the result is checked.
    """
    settings = AppSettings(langfuse_enabled=False)
    if settings.generation_provider is not GenerationProviderKind.OPENAI:
        pytest.fail("TOYAPP_GENERATION_PROVIDER must be openai for the live model test")
    api_key, base_url = settings.require_openai_configuration()
    client = RateLimitedCompletionClient(
        OpenAICompatibleChatClient(
            api_key=api_key,
            base_url=base_url,
            timeout_seconds=settings.generation_timeout_seconds,
            instrument_with_langfuse=False,
        ),
        max_requests_per_minute=settings.llm_max_requests_per_minute,
        max_concurrent_calls=settings.llm_max_concurrent_calls,
    )
    reviewer = _build_review_agent(
        settings,
        MC_REVIEW_PROFILE,
        retriever=AsyncRetriever(_build_policy_retriever(settings), CapacityLimiter(1)),
        clock=SystemClock(settings.review_timezone),
        completion_client=client,
    )
    text = _MC_FIXTURE.read_text(encoding="utf-8")
    attachment = CoordinatorAttachment(
        file_id=uuid4(),
        filename=_MC_FIXTURE.name,
        media_type=AttachmentMediaType.TEXT,
        byte_size=len(text.encode()),
        extracted_text=text,
    )

    result = await reviewer.run(
        ReviewHandoffRequest(
            task=(
                "I was on sick leave from 7 to 9 December 2026. Does this MC "
                "meet the policy?"
            ),
            attachments=(attachment,),
        )
    )

    assert result.status is AgentTurnStatus.ANSWERED
    assert result.rule_results
    assert all(rule.rule.startswith("SICK-001#") for rule in result.rule_results)
