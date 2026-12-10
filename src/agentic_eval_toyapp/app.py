"""FastAPI application, dependency wiring, and versioned target endpoints."""

import hashlib
import logging
from collections.abc import AsyncGenerator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from functools import partial
from pathlib import Path
from threading import Lock
from typing import Annotated, Generic, TypeVar
from uuid import UUID

from anyio import CapacityLimiter, to_thread
from fastapi import FastAPI, File, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool

from agentic_eval_toyapp import __version__
from agentic_eval_toyapp.agent import RagAgent, RagSpecialistAdapter, load_system_prompt
from agentic_eval_toyapp.backpressure import (
    RETRY_AFTER_SECONDS,
    RateLimitedCompletionClient,
    ServerBusyError,
    TurnAdmission,
)
from agentic_eval_toyapp.config import (
    MAX_ATTACHMENTS_PER_MESSAGE,
    AgentMode,
    AppSettings,
    GenerationProviderKind,
    SessionStoreBackend,
    get_settings,
)
from agentic_eval_toyapp.coordinator import (
    CoordinatorAgent,
    DeterministicCoordinatorGenerationProvider,
    build_openai_coordinator_provider,
    load_coordinator_prompt,
)
from agentic_eval_toyapp.demo import load_demos, seed_demo
from agentic_eval_toyapp.diagnostics import (
    classify_external_error,
    diagnostic_context,
    log_failure,
    log_process_memory,
    log_storage_event,
)
from agentic_eval_toyapp.embeddings import SentenceTransformerEmbeddingProvider
from agentic_eval_toyapp.images import (
    NormalisedImage,
    UnsupportedImageFormatError,
    is_image_filename,
)
from agentic_eval_toyapp.models import (
    AgentActionKind,
    AttachmentListResponse,
    AttachmentUploadResponse,
    CapabilityResponse,
    CheckStatus,
    ErrorResponse,
    FeatureAvailability,
    HealthResponse,
    ReadinessCheck,
    ReadinessResponse,
    ReadinessStatus,
    SessionMessageRequest,
    SessionMessageResponse,
    SessionResponse,
)
from agentic_eval_toyapp.multi_agent_tracing import (
    CoordinatorTraceRecorder,
    LangfuseCoordinatorTraceRecorder,
    NoOpCoordinatorTraceRecorder,
)
from agentic_eval_toyapp.orchestration_models import CoordinatorActionKind
from agentic_eval_toyapp.policies import PolicyCorpusResponse, policy_corpus
from agentic_eval_toyapp.providers import (
    ChatCompletionClient,
    ExtractiveGenerationProvider,
    GenerationProvider,
    GenerationProviderError,
    ImageCompletionClient,
    OpenAIChatGenerationProvider,
    OpenAICompatibleChatClient,
    ToolOrReplyCompletionClient,
)
from agentic_eval_toyapp.redis_memory import (
    RedisMemoryGuard,
    StorageBudgetUnavailableError,
    StorageCapacityError,
    StorageUnavailableError,
)
from agentic_eval_toyapp.reports import (
    AttachmentUnreadableError,
    InMemoryReportStore,
    ProcessedReport,
    RedisReportStore,
    ReportAttachmentLimitError,
    ReportCapacityError,
    ReportNotFoundError,
    ReportProcessingError,
    ReportProcessor,
    ReportStore,
    ReportStoreBusyError,
    ReportStoreUnavailableError,
    ReportTooLargeError,
    ScannedPdfError,
    UnsupportedReportTypeError,
    processed_from_transcription,
    sanitise_filename,
)
from agentic_eval_toyapp.retrieval import (
    AsyncRetriever,
    FaissRetriever,
    corpus_sha256,
    load_corpus,
)
from agentic_eval_toyapp.review import (
    EXPENSE_REVIEW_PROFILE,
    MC_REVIEW_PROFILE,
    DeterministicReviewGenerationProvider,
    OpenAIReviewGenerationProvider,
    ReviewAgent,
    ReviewGenerationProvider,
    ReviewProfile,
    load_review_prompt,
)
from agentic_eval_toyapp.session_export import export_session
from agentic_eval_toyapp.session_memory import SessionMemoryLedger
from agentic_eval_toyapp.sessions import (
    AgentRunner,
    InMemorySessionStore,
    RedisSessionStore,
    SessionBusyError,
    SessionNotFoundError,
    SessionReadOnlyError,
    SessionStore,
    SessionStoreUnavailableError,
)
from agentic_eval_toyapp.tracing import (
    LangfuseTraceRecorder,
    NoOpTraceRecorder,
    TraceExportError,
    TraceRecorder,
)
from agentic_eval_toyapp.transcription import (
    DeterministicImageTranscriber,
    ImageTranscriber,
    LangfuseTranscriptionTraceRecorder,
    NoOpTranscriptionTraceRecorder,
    OpenAIImageTranscriber,
    Transcription,
    TranscriptionTraceRecorder,
    load_transcription_prompt,
)

API_PREFIX = "/api/v1"
PACKAGE_DIRECTORY = Path(__file__).parent
STATIC_DIRECTORY = PACKAGE_DIRECTORY / "static"
TEMPLATE_DIRECTORY = PACKAGE_DIRECTORY / "templates"
TEMPLATES = Jinja2Templates(directory=str(TEMPLATE_DIRECTORY))
_PAGE_SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; "
        "connect-src 'self'; img-src 'self'; base-uri 'none'; "
        "frame-ancestors 'none'; form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
}
BROWSER_ASSET_VERSION = hashlib.sha256(
    (STATIC_DIRECTORY / "app.js").read_bytes()
    + (STATIC_DIRECTORY / "policies.js").read_bytes()
    + (STATIC_DIRECTORY / "style.css").read_bytes()
).hexdigest()[:12]
LOGGER = logging.getLogger("uvicorn.error")
# Decoding a photo near the pixel cap can briefly take hundreds of megabytes,
# even with the JPEG draft mode, and a PNG is always decoded at full size. The
# process has about 500 MiB of headroom on the workshop instance, so images are
# decoded one at a time.
IMAGE_DECODE_CONCURRENCY = 1


_T = TypeVar("_T")


class AgentInitialisationError(RuntimeError):
    """Raised when the configured RAG dependencies cannot be initialised."""


class TranscriptionUnavailableError(RuntimeError):
    """Raised when an uploaded image cannot be transcribed right now."""

    def __init__(self, *, truncated: bool = False) -> None:
        super().__init__("image transcription unavailable")
        # Set when the model ran out of output tokens, where a retry fails again.
        self.truncated = truncated


def _was_truncated(error: GenerationProviderError | None) -> bool:
    """Return whether the model's reply stopped at the output token limit."""
    return (
        error is not None
        and error.completion is not None
        and error.completion.finish_reason == "length"
    )


class _Lazy(Generic[_T]):
    """Build one dependency on first use, at most once per process."""

    def __init__(self, factory: Callable[[], _T]) -> None:
        self._factory = factory
        self._value: _T | None = None
        self._lock = Lock()

    @property
    def built(self) -> _T | None:
        """Return the dependency if it has been built, without building it."""
        return self._value

    def get(self) -> _T:
        """Return the dependency, building it now if this is the first use."""
        if self._value is not None:
            return self._value
        with self._lock:
            if self._value is None:
                self._value = self._factory()
            return self._value


class _SharedCompletionClient:
    """Hold the one rate-limited model client that every live call shares.

    The agent and the image transcriber both take their client from here, so
    the process has one pacing clock and one concurrency limit, as
    docs/rate-limits.md describes. Nothing is built until a live caller asks,
    which keeps deterministic mode free of any OpenAI client.
    """

    def __init__(self, settings: AppSettings) -> None:
        self._client = _Lazy(
            lambda: _build_completion_client(
                settings, instrument_with_langfuse=settings.langfuse_enabled
            )
        )

    def get(self) -> RateLimitedCompletionClient:
        """Return the shared client, building it on the first call."""
        return self._client.get()


class _AgentResolver:
    """Initialise the default agent once without work at module import time."""

    def __init__(
        self,
        *,
        agent: AgentRunner | None,
        factory: Callable[[], AgentRunner] | None,
    ) -> None:
        if (agent is None) == (factory is None):
            raise ValueError("provide exactly one of agent or agent_factory")
        self._agent = agent
        self._factory = factory
        self._lock = Lock()
        self._retrieval_limiter: CapacityLimiter | None = None

    def bind_retrieval_limiter(self, limiter: CapacityLimiter) -> None:
        """Record the lifespan-owned limiter used by the default agent."""
        self._retrieval_limiter = limiter

    def require_retrieval_limiter(self) -> CapacityLimiter:
        """Return the bound limiter or fail rather than create a second slot."""
        if self._retrieval_limiter is None:
            raise RuntimeError("retrieval limiter is not bound; run the lifespan")
        return self._retrieval_limiter

    def get(self) -> AgentRunner:
        """Return the injected agent or initialise the default exactly once."""
        if self._agent is not None:
            return self._agent
        with self._lock:
            if self._agent is not None:
                return self._agent
            if self._factory is None:  # Defensive; constructor rejects this state.
                raise AgentInitialisationError("agent factory is unavailable")
            try:
                candidate = self._factory()
            except Exception as error:
                category, status_code = classify_external_error(error)
                log_failure(
                    event="startup",
                    agent="runtime",
                    operation="initialise_agent",
                    code=(
                        "configuration_error"
                        if isinstance(error, ValueError)
                        else category
                        if category != "unexpected_error"
                        else "initialisation_error"
                    ),
                    status_code=status_code,
                    error=error,
                )
                safe_cause: Exception = (
                    ValueError("invalid agent configuration")
                    if isinstance(error, ValueError)
                    else RuntimeError("agent initialisation failed")
                )
                raise AgentInitialisationError(
                    "agent dependencies could not be initialised"
                ) from safe_cause
            self._agent = candidate
            return candidate

    def shutdown(self) -> None:
        """Release the agent's tracing resources, if it has been initialised.

        This is the one place the final Langfuse flush happens when
        `TOYAPP_LANGFUSE_FLUSH_ON_TURN=false`: the recorder's `shutdown()` drains
        the SDK's background queue.
        """
        # Intentional: `AgentRunner` has no `shutdown()`, so only the two agent
        # types known to own a trace recorder are closed. An injected custom
        # runner owns its own resources and its caller must close them.
        if isinstance(self._agent, (RagAgent, CoordinatorAgent)):
            self._agent.shutdown()


def _build_completion_client(
    settings: AppSettings,
    *,
    instrument_with_langfuse: bool,
) -> RateLimitedCompletionClient:
    """Build the one rate-limited client that every live agent call shares."""
    api_key, base_url = settings.require_openai_configuration()
    langfuse_public_key: str | None = None
    if instrument_with_langfuse:
        langfuse_public_key, _secret_key, _base_url = (
            settings.require_langfuse_configuration()
        )
    return RateLimitedCompletionClient(
        OpenAICompatibleChatClient(
            api_key=api_key,
            base_url=base_url,
            timeout_seconds=settings.generation_timeout_seconds,
            instrument_with_langfuse=instrument_with_langfuse,
            langfuse_public_key=langfuse_public_key,
        ),
        max_requests_per_minute=settings.llm_max_requests_per_minute,
        max_concurrent_calls=settings.llm_max_concurrent_calls,
    )


def _build_generation_provider(
    settings: AppSettings,
    *,
    instrument_with_langfuse: bool | None = None,
    completion_client: ToolOrReplyCompletionClient | None = None,
) -> GenerationProvider:
    """Construct the explicitly selected process-level generation provider."""
    if settings.generation_provider is GenerationProviderKind.DETERMINISTIC:
        return ExtractiveGenerationProvider()
    api_key, base_url = settings.require_openai_configuration()
    tracing_enabled = (
        settings.langfuse_enabled
        if instrument_with_langfuse is None
        else instrument_with_langfuse
    )
    completion_client = completion_client or _build_completion_client(
        settings, instrument_with_langfuse=tracing_enabled
    )
    return OpenAIChatGenerationProvider(
        api_key=api_key,
        base_url=base_url,
        model=settings.generation_model,
        revision=settings.generation_model_revision,
        temperature=settings.generation_temperature,
        max_tokens=settings.generation_max_tokens,
        timeout_seconds=settings.generation_timeout_seconds,
        instrument_with_langfuse=tracing_enabled,
        client=completion_client,
    )


def _build_trace_recorder(
    settings: AppSettings,
    *,
    provider: GenerationProvider,
    retriever: FaissRetriever,
    system_prompt: str,
) -> TraceRecorder:
    """Build explicit opt-in tracing with immutable runtime provenance."""
    if not settings.langfuse_enabled:
        return NoOpTraceRecorder()
    public_key, secret_key, base_url = settings.require_langfuse_configuration()
    metadata = retriever.metadata
    return LangfuseTraceRecorder(
        public_key=public_key,
        secret_key=secret_key,
        base_url=base_url,
        environment=settings.langfuse_environment,
        release=__version__,
        flush_on_turn=settings.langfuse_flush_on_turn,
        base_metadata={
            "application": "agentic-eval-toyapp",
            "app_version": __version__,
            "generation_model": provider.model_id,
            "generation_model_revision": provider.revision,
            "embedding_model": metadata.embedding_model_id,
            "embedding_model_revision": metadata.embedding_model_revision,
            "faiss_index": metadata.index_type,
            "corpus_version": metadata.corpus_version,
            "corpus_sha256": metadata.corpus_sha256,
            "prompt_sha256": hashlib.sha256(system_prompt.encode()).hexdigest(),
        },
    )


def _build_policy_retriever(settings: AppSettings) -> FaissRetriever:
    """Load the embedding model and index the policy corpus."""
    embedding_provider = SentenceTransformerEmbeddingProvider(
        model_id=settings.embedding_model_id,
        revision=settings.embedding_model_revision,
        device=settings.embedding_device,
        cache_dir=settings.embedding_cache_dir,
        local_files_only=settings.embedding_local_files_only,
    )
    return FaissRetriever(
        corpus=load_corpus(),
        embedding_provider=embedding_provider,
        default_top_k=settings.retrieval_top_k,
        minimum_similarity=settings.retrieval_min_similarity,
    )


def _build_review_agent(
    settings: AppSettings,
    profile: ReviewProfile,
    *,
    retriever: AsyncRetriever,
    completion_client: ChatCompletionClient | None,
) -> ReviewAgent:
    """Construct one review specialist for the MC or the expense profile.

    Deterministic mode passes no ``completion_client``, so the reviewer uses
    the offline provider and never builds a model client.
    """
    provider: ReviewGenerationProvider
    if completion_client is None:
        provider = DeterministicReviewGenerationProvider(profile)
    else:
        provider = OpenAIReviewGenerationProvider(
            model=settings.generation_model,
            revision=settings.generation_model_revision,
            temperature=settings.generation_temperature,
            max_tokens=settings.review_max_output_tokens,
            observation_name=profile.observation_name,
            client=completion_client,
        )
    return ReviewAgent(
        profile=profile,
        provider=provider,
        retriever=retriever,
        system_prompt=load_review_prompt(profile),
        max_model_calls=settings.review_max_model_calls,
        max_searches=settings.review_max_searches,
        retrieval_top_k=settings.retrieval_top_k,
    )


def _build_rag_agent(
    settings: AppSettings,
    retrieval_limiter: CapacityLimiter,
    *,
    trace_export_enabled: bool | None = None,
    completion_client: ToolOrReplyCompletionClient | None = None,
    retriever: FaissRetriever | None = None,
) -> RagAgent:
    """Construct the configured RAG provider, retriever, and tracing boundary.

    Pass ``retriever`` to share one loaded index with other specialists;
    without it the agent builds its own.
    """
    export_traces = (
        settings.langfuse_enabled
        if trace_export_enabled is None
        else trace_export_enabled
    )
    generation_provider = _build_generation_provider(
        settings,
        instrument_with_langfuse=export_traces,
        completion_client=completion_client,
    )
    if retriever is None:
        retriever = _build_policy_retriever(settings)
    system_prompt = load_system_prompt()
    trace_recorder = (
        _build_trace_recorder(
            settings,
            provider=generation_provider,
            retriever=retriever,
            system_prompt=system_prompt,
        )
        if export_traces
        else NoOpTraceRecorder()
    )
    return RagAgent(
        provider=generation_provider,
        retriever=AsyncRetriever(retriever, retrieval_limiter),
        system_prompt=system_prompt,
        max_model_calls=settings.agent_max_model_calls,
        max_searches=settings.agent_max_searches,
        retrieval_top_k=settings.retrieval_top_k,
        trace_recorder=trace_recorder,
    )


def build_coordinator_agent(
    settings: AppSettings,
    retrieval_limiter: CapacityLimiter,
    *,
    completion_client: ChatCompletionClient | None = None,
) -> CoordinatorAgent:
    """Construct the coordinator with the RAG and the two review specialists.

    Pass ``completion_client`` to share one client with other callers, such as
    the image transcriber; without it the coordinator builds its own.
    """
    if settings.generation_provider is GenerationProviderKind.DETERMINISTIC:
        completion_client = None
        provider = DeterministicCoordinatorGenerationProvider()
    else:
        api_key, base_url = settings.require_openai_configuration()
        # One client, so one pacing clock and one semaphore, serves the
        # coordinator, the RAG specialist and both review specialists. The
        # Langfuse OpenAI drop-in records each of their calls as a generation.
        completion_client = completion_client or _build_completion_client(
            settings, instrument_with_langfuse=settings.langfuse_enabled
        )
        provider = build_openai_coordinator_provider(
            api_key=api_key,
            base_url=base_url,
            model=settings.generation_model,
            revision=settings.generation_model_revision,
            temperature=settings.generation_temperature,
            max_tokens=settings.generation_max_tokens,
            timeout_seconds=settings.generation_timeout_seconds,
            client=completion_client,
        )
    # One index serves the RAG specialist and both reviewers, so the embedding
    # model loads once. Both reviewers share one retrieval wrapper as well.
    policy_retriever = _build_policy_retriever(settings)
    rag_agent = _build_rag_agent(
        settings,
        retrieval_limiter,
        trace_export_enabled=False,
        completion_client=completion_client,
        retriever=policy_retriever,
    )
    rag_specialist = RagSpecialistAdapter(rag_agent)
    review_retriever = AsyncRetriever(policy_retriever, retrieval_limiter)
    mc_review_specialist = _build_review_agent(
        settings,
        MC_REVIEW_PROFILE,
        retriever=review_retriever,
        completion_client=completion_client,
    )
    expense_review_specialist = _build_review_agent(
        settings,
        EXPENSE_REVIEW_PROFILE,
        retriever=review_retriever,
        completion_client=completion_client,
    )
    trace_recorder: CoordinatorTraceRecorder = NoOpCoordinatorTraceRecorder()
    if settings.langfuse_enabled:
        public_key, secret_key, langfuse_url = settings.require_langfuse_configuration()
        corpus = load_corpus()
        trace_recorder = LangfuseCoordinatorTraceRecorder(
            public_key=public_key,
            secret_key=secret_key,
            base_url=langfuse_url,
            environment=settings.langfuse_environment,
            release=__version__,
            flush_on_turn=settings.langfuse_flush_on_turn,
            base_metadata={
                "application": "agentic-eval-toyapp",
                "app_version": __version__,
                "generation_model": provider.model_id,
                "generation_model_revision": provider.revision,
                "embedding_model": settings.embedding_model_id,
                "embedding_model_revision": settings.embedding_model_revision,
                "corpus_version": corpus.version,
                "corpus_sha256": corpus_sha256(corpus),
                "coordinator_prompt_sha256": hashlib.sha256(
                    load_coordinator_prompt().encode()
                ).hexdigest(),
                "mc_review_prompt_sha256": hashlib.sha256(
                    load_review_prompt(MC_REVIEW_PROFILE).encode()
                ).hexdigest(),
                "expense_review_prompt_sha256": hashlib.sha256(
                    load_review_prompt(EXPENSE_REVIEW_PROFILE).encode()
                ).hexdigest(),
            },
        )
    return CoordinatorAgent(
        provider=provider,
        system_prompt=load_coordinator_prompt(),
        max_model_calls=settings.coordinator_max_model_calls,
        rag_specialist=rag_specialist,
        mc_review_specialist=mc_review_specialist,
        expense_review_specialist=expense_review_specialist,
        trace_recorder=trace_recorder,
    )


def _build_default_agent(
    settings: AppSettings,
    retrieval_limiter: CapacityLimiter,
    shared_client: _SharedCompletionClient,
) -> AgentRunner:
    """Construct the explicitly selected top-level agent runtime."""
    completion_client = (
        None
        if settings.generation_provider is GenerationProviderKind.DETERMINISTIC
        else shared_client.get()
    )
    if settings.agent_mode is AgentMode.COORDINATOR:
        return build_coordinator_agent(
            settings, retrieval_limiter, completion_client=completion_client
        )
    return _build_rag_agent(
        settings, retrieval_limiter, completion_client=completion_client
    )


def build_transcriber(
    settings: AppSettings,
    *,
    completion_client: ImageCompletionClient | None = None,
) -> ImageTranscriber:
    """Construct the image transcriber that matches the generation provider.

    Pass ``completion_client`` to share one client with other callers, such as
    the coordinator; without it a live transcriber builds its own.
    """
    if settings.generation_provider is GenerationProviderKind.DETERMINISTIC:
        return DeterministicImageTranscriber()
    return OpenAIImageTranscriber(
        model=settings.generation_model,
        revision=settings.generation_model_revision,
        max_tokens=settings.transcription_max_output_tokens,
        client=completion_client
        or _build_completion_client(
            settings, instrument_with_langfuse=settings.langfuse_enabled
        ),
        prompt=load_transcription_prompt(),
    )


def _build_transcription_trace_recorder(
    settings: AppSettings,
) -> TranscriptionTraceRecorder:
    """Trace transcriptions only when Langfuse tracing is turned on."""
    if not settings.langfuse_enabled:
        return NoOpTranscriptionTraceRecorder()
    public_key, secret_key, base_url = settings.require_langfuse_configuration()
    return LangfuseTranscriptionTraceRecorder(
        public_key=public_key,
        secret_key=secret_key,
        base_url=base_url,
        environment=settings.langfuse_environment,
        release=__version__,
        base_metadata={
            "application": "agentic-eval-toyapp",
            "app_version": __version__,
            "generation_model": settings.generation_model,
            "generation_model_revision": settings.generation_model_revision,
            "transcription_prompt_sha256": hashlib.sha256(
                load_transcription_prompt().encode()
            ).hexdigest(),
        },
    )


def _build_memory_guard(settings: AppSettings) -> RedisMemoryGuard:
    """Construct the stateless guard that keeps Redis under its memory budget."""
    return RedisMemoryGuard(
        key_prefix=settings.redis_key_prefix,
        high_water=settings.redis_memory_high_water,
        budget_bytes=settings.redis_memory_budget_bytes,
    )


def _build_session_store(
    settings: AppSettings,
    memory_guard: RedisMemoryGuard,
    ledger: SessionMemoryLedger | None,
) -> SessionStore:
    """Construct the explicitly selected conversation-session backend."""
    if settings.session_store_backend is SessionStoreBackend.MEMORY:
        return InMemorySessionStore(max_turns=settings.session_max_turns, ledger=ledger)
    return RedisSessionStore.from_url(
        settings.require_redis_configuration(),
        max_turns=settings.session_max_turns,
        key_prefix=settings.redis_key_prefix,
        socket_timeout_seconds=settings.redis_socket_timeout_seconds,
        lock_timeout_seconds=settings.redis_lock_timeout_seconds,
        lock_blocking_timeout_seconds=(settings.redis_lock_blocking_timeout_seconds),
        idle_ttl_seconds=settings.session_idle_ttl_seconds,
        memory_guard=memory_guard,
    )


def _build_report_store(
    settings: AppSettings,
    memory_guard: RedisMemoryGuard,
    ledger: SessionMemoryLedger | None,
) -> ReportStore:
    """Construct the report backend selected with conversation persistence."""
    if settings.session_store_backend is SessionStoreBackend.MEMORY:
        return InMemoryReportStore(
            max_reports_per_session=settings.upload_max_files_per_session,
            ledger=ledger,
        )
    return RedisReportStore.from_url(
        settings.require_redis_configuration(),
        max_reports_per_session=settings.upload_max_files_per_session,
        key_prefix=settings.redis_key_prefix,
        socket_timeout_seconds=settings.redis_socket_timeout_seconds,
        lock_timeout_seconds=settings.redis_lock_timeout_seconds,
        lock_blocking_timeout_seconds=(settings.redis_lock_blocking_timeout_seconds),
        report_load_concurrency=settings.report_load_concurrency,
        idle_ttl_seconds=settings.session_idle_ttl_seconds,
        memory_guard=memory_guard,
    )


def _public_error(
    *,
    status_code: int,
    code: str,
    message: str,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    error = ErrorResponse(code=code, message=message)
    return JSONResponse(
        status_code=status_code,
        content=error.model_dump(mode="json"),
        headers=headers,
    )


async def _handle_session_not_found(
    _request: Request, _error: Exception
) -> JSONResponse:
    return _public_error(
        status_code=404,
        code="session_not_found",
        message="The requested session was not found.",
    )


async def _handle_session_store_unavailable(
    _request: Request, _error: Exception
) -> JSONResponse:
    return _public_error(
        status_code=503,
        code="session_store_unavailable",
        message="The conversation session store is temporarily unavailable.",
    )


async def _handle_session_busy(_request: Request, _error: Exception) -> JSONResponse:
    return _public_error(
        status_code=409,
        code="session_busy",
        message="Another request is currently updating this session.",
    )


async def _handle_session_read_only(
    _request: Request, _error: Exception
) -> JSONResponse:
    return _public_error(
        status_code=409,
        code="session_read_only",
        message="This session is read-only and cannot be modified.",
    )


async def _handle_attachment_store_unavailable(
    _request: Request, _error: Exception
) -> JSONResponse:
    return _public_error(
        status_code=503,
        code="attachment_store_unavailable",
        message="The file store is temporarily unavailable.",
    )


async def _handle_attachment_store_busy(
    _request: Request, _error: Exception
) -> JSONResponse:
    return _public_error(
        status_code=409,
        code="attachment_store_busy",
        message="Another request is currently updating this session's files.",
    )


async def _handle_storage_capacity(
    _request: Request, _error: Exception
) -> JSONResponse:
    # Same public shape as turn admission: the service is at capacity, not down.
    return _public_error(
        status_code=503,
        code="server_busy",
        message="The service is at capacity. Retry the request shortly.",
        headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
    )


async def _handle_storage_unavailable(
    _request: Request, _error: Exception
) -> JSONResponse:
    return _public_error(
        status_code=503,
        code="session_store_unavailable",
        message="The conversation session store is temporarily unavailable.",
    )


async def _handle_agent_initialisation_error(
    _request: Request, _error: Exception
) -> JSONResponse:
    return _public_error(
        status_code=503,
        code="agent_unavailable",
        message="The configured agent runtime is not ready.",
    )


async def _handle_server_busy(_request: Request, _error: Exception) -> JSONResponse:
    return _public_error(
        status_code=503,
        code="server_busy",
        message="The service is at capacity. Retry the request shortly.",
        headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
    )


async def _handle_trace_export_error(
    _request: Request, _error: Exception
) -> JSONResponse:
    return _public_error(
        status_code=503,
        code="trace_export_failed",
        message=(
            "The turn ran but its trace could not be exported to Langfuse. "
            "Treat the trace as incomplete."
        ),
    )


async def _handle_request_validation_error(
    request: Request, error: Exception
) -> JSONResponse:
    # The schema caps file_ids at the per-message limit, so a message with too
    # many files fails here before the handler's own limit check. It gets the
    # same error code either way, even when the body has other errors, because
    # the file limit is the clearer problem.
    if isinstance(error, RequestValidationError) and any(
        item.get("type") == "too_long"
        and tuple(item.get("loc", ())) == ("body", "file_ids")
        for item in error.errors()
    ):
        log_failure(
            event="message",
            agent="api",
            operation="resolve_attachments",
            code="too_many_attachments",
            level=logging.WARNING,
        )
        return await _handle_attachment_limit(request, error)
    return _public_error(
        status_code=422,
        code="invalid_request",
        message="The request did not match the API schema.",
    )


async def _handle_attachment_not_found(
    _request: Request, _error: Exception
) -> JSONResponse:
    return _public_error(
        status_code=404,
        code="attachment_not_found",
        message="The requested file was not found for this session.",
    )


async def _handle_unsupported_attachment_type(
    _request: Request, _error: Exception
) -> JSONResponse:
    return _public_error(
        status_code=415,
        code="unsupported_file_type",
        message="The uploaded file type is not supported.",
    )


async def _handle_attachment_too_large(
    _request: Request, _error: Exception
) -> JSONResponse:
    return _public_error(
        status_code=413,
        code="attachment_too_large",
        message="The uploaded file exceeds an accepted processing limit.",
    )


async def _handle_attachment_processing_error(
    _request: Request, _error: Exception
) -> JSONResponse:
    return _public_error(
        status_code=422,
        code="attachment_processing_failed",
        message="The uploaded file could not be processed.",
    )


async def _handle_unsupported_image_format(
    _request: Request, _error: Exception
) -> JSONResponse:
    return _public_error(
        status_code=415,
        code="unsupported_file_type",
        message=(
            "HEIC and HEIF photos are not supported. Upload a JPEG or PNG instead."
        ),
    )


async def _handle_scanned_pdf(_request: Request, _error: Exception) -> JSONResponse:
    # Same code and status as other processing failures, but the message
    # points to the image path, which can read a scanned page.
    return _public_error(
        status_code=422,
        code="attachment_processing_failed",
        message=(
            "The uploaded PDF has no extractable text, so it may be a scan. "
            "Upload a photo or screenshot of its pages instead."
        ),
    )


async def _handle_attachment_unreadable(
    _request: Request, _error: Exception
) -> JSONResponse:
    return _public_error(
        status_code=422,
        code="attachment_unreadable",
        message=(
            "The text in the uploaded image could not be read. "
            "Upload a sharper, well-lit photo or a screenshot."
        ),
    )


async def _handle_transcription_unavailable(
    _request: Request, error: Exception
) -> JSONResponse:
    # A reply cut off at the token limit fails the same way on every retry,
    # because transcription runs at temperature zero, so the message points at
    # the image instead.
    if isinstance(error, TranscriptionUnavailableError) and error.truncated:
        message = (
            "The image may hold too much text to transcribe. "
            "Upload a smaller part of the document."
        )
    else:
        message = "The image could not be transcribed right now. Retry the upload."
    return _public_error(
        status_code=503, code="transcription_unavailable", message=message
    )


async def _handle_attachment_capacity_error(
    _request: Request, _error: Exception
) -> JSONResponse:
    return _public_error(
        status_code=409,
        code="attachment_capacity_reached",
        message="This session cannot retain additional files.",
    )


async def _handle_attachment_limit(
    _request: Request, _error: Exception
) -> JSONResponse:
    return _public_error(
        status_code=422,
        code="too_many_attachments",
        message="The message references too many files.",
    )


def create_app(
    settings: AppSettings | None = None,
    *,
    session_store: SessionStore | None = None,
    agent: AgentRunner | None = None,
    agent_factory: Callable[[], AgentRunner] | None = None,
    report_processor: ReportProcessor | None = None,
    report_store: ReportStore | None = None,
    transcriber: ImageTranscriber | None = None,
    transcription_trace_recorder: TranscriptionTraceRecorder | None = None,
) -> FastAPI:
    """Construct an application with explicit, injectable dependencies."""
    resolved_settings = settings or get_settings()
    memory_guard = _build_memory_guard(resolved_settings)
    # One ledger counts a process-local session's turns and reports together,
    # expires sessions past the idle TTL, and evicts idle sessions to stay
    # under the in-memory budget.
    memory_ledger = SessionMemoryLedger(
        budget_bytes=resolved_settings.session_memory_budget_bytes,
        idle_ttl_seconds=resolved_settings.session_idle_ttl_seconds,
    )
    # Eviction must remove a session from both stores, so the ledger is only
    # used when the app builds both; an injected store opts out entirely.
    shared_ledger = (
        memory_ledger if session_store is None and report_store is None else None
    )
    resolved_store = session_store or _build_session_store(
        resolved_settings, memory_guard, shared_ledger
    )
    resolved_report_processor = report_processor or ReportProcessor(
        max_bytes=resolved_settings.upload_max_bytes,
        max_pdf_pages=resolved_settings.upload_max_pdf_pages,
        max_extracted_characters=(resolved_settings.upload_max_extracted_characters),
        max_image_bytes=resolved_settings.upload_max_image_bytes,
    )
    resolved_report_store = report_store or _build_report_store(
        resolved_settings, memory_guard, shared_ledger
    )
    demos = load_demos()
    # The corpus is immutable, so the policy view is built once at startup. This
    # reads only the JSON file and never builds the retriever or embeddings.
    policies = policy_corpus(load_corpus())

    async def _purge_leftover_reports(session_id: UUID) -> None:
        try:
            removed = await resolved_report_store.purge(session_id)
        except ReportStoreUnavailableError:
            # Cleanup is best effort; the leftovers keep their idle TTL.
            return
        if removed:
            log_storage_event(
                event="orphan_cleanup",
                session_id=str(session_id),
                reason="session_missing",
                bytes_freed=0,
                reports_removed=removed,
            )

    async def access_session(session_id: UUID) -> SessionResponse:
        """Load a session and renew the idle expiry of everything it owns.

        A missing session key means the session is gone, even when Redis kept
        some of its report keys; those leftovers are removed before the 404.
        """
        try:
            session = await resolved_store.get(session_id)
        except SessionNotFoundError:
            await _purge_leftover_reports(session_id)
            raise
        if not session.read_only:
            await resolved_report_store.touch(session_id)
        return session

    # Chat turns and image transcriptions draw on the same cap, so a burst of
    # uploads is refused in the same way as a burst of messages.
    admission = TurnAdmission(resolved_settings.max_pending_turns)
    shared_client = _SharedCompletionClient(resolved_settings)
    # Decoding happens before admission, as the plan orders it, so this limit
    # is what bounds decode memory when many images arrive at once. The
    # adapter anyio returns here binds to the event loop on first use.
    image_decode_limiter = CapacityLimiter(IMAGE_DECODE_CONCURRENCY)
    resolver: _AgentResolver

    def default_agent_factory() -> AgentRunner:
        return _build_default_agent(
            resolved_settings, resolver.require_retrieval_limiter(), shared_client
        )

    lazy_transcriber: _Lazy[ImageTranscriber] = _Lazy(
        (lambda: transcriber)
        if transcriber is not None
        else (
            lambda: build_transcriber(
                resolved_settings,
                completion_client=(
                    None
                    if resolved_settings.generation_provider
                    is GenerationProviderKind.DETERMINISTIC
                    else shared_client.get()
                ),
            )
        )
    )
    lazy_transcription_recorder: _Lazy[TranscriptionTraceRecorder] = _Lazy(
        (lambda: transcription_trace_recorder)
        if transcription_trace_recorder is not None
        else (lambda: _build_transcription_trace_recorder(resolved_settings))
    )

    def resolve_transcription() -> tuple[ImageTranscriber, TranscriptionTraceRecorder]:
        """Return the transcriber and its recorder, or refuse the upload."""
        try:
            return lazy_transcriber.get(), lazy_transcription_recorder.get()
        except Exception as error:
            log_failure(
                event="upload",
                agent="runtime",
                operation="initialise_transcriber",
                code="transcription_unavailable",
                error=error,
            )
            raise TranscriptionUnavailableError from None

    async def transcribe_image(
        session_id: UUID, filename: str, image: NormalisedImage
    ) -> Transcription:
        """Run the one transcription call under an admission slot and a trace."""
        resolved_transcriber, recorder = resolve_transcription()
        if not admission.try_acquire():
            log_failure(
                event="upload",
                agent="api",
                operation="admit_transcription",
                code="server_busy",
                level=logging.WARNING,
                status_code=503,
            )
            raise ServerBusyError
        try:
            failure: GenerationProviderError | None = None
            with recorder.start(session_id, filename) as trace:
                try:
                    transcription = await resolved_transcriber.transcribe(
                        image, filename=filename
                    )
                except GenerationProviderError as error:
                    # The error is raised after the trace closes. Raising it
                    # inside would make the recorder replace this status with
                    # its own unhandled-error status.
                    trace.fail("transcription_unavailable")
                    failure = error
                else:
                    trace.complete(transcription)
                    return transcription
            raise TranscriptionUnavailableError(
                truncated=_was_truncated(failure)
            ) from None
        finally:
            admission.release()

    async def process_image_upload(
        session_id: UUID, file: UploadFile
    ) -> ProcessedReport:
        """Validate, normalise and transcribe one image; nothing is stored here."""
        filename = file.filename or ""
        try:
            # A full session refuses the file anyway, so the check comes before
            # the decode slot and the model call are spent on it. The store
            # stays the final authority when the file is added.
            stored = await resolved_report_store.list_for_session(session_id)
            if len(stored) >= resolved_report_store.max_reports_per_session:
                raise ReportCapacityError("session report capacity reached")
            content = await file.read(resolved_report_processor.max_image_bytes + 1)
            image = await to_thread.run_sync(
                partial(
                    resolved_report_processor.prepare_image,
                    filename=filename,
                    media_type=file.content_type or "",
                    content=content,
                ),
                limiter=image_decode_limiter,
            )
        finally:
            await file.close()
        display_name = sanitise_filename(filename)
        transcription = await transcribe_image(session_id, display_name, image)
        return processed_from_transcription(
            filename=display_name,
            image=image,
            transcription=transcription,
            max_extracted_characters=resolved_report_processor.max_extracted_characters,
        )

    if agent is None and agent_factory is None:
        agent_factory = default_agent_factory
    resolver = _AgentResolver(agent=agent, factory=agent_factory)

    @asynccontextmanager
    async def lifespan(_application: FastAPI) -> AsyncGenerator[None, None]:
        """Finish RAG initialisation before the server accepts requests."""
        async with AsyncExitStack() as stack:
            # Redis connection pools are bound to this loop, so the stores build
            # their clients here and close them last, after the agent's flush.
            await resolved_store.open()
            stack.push_async_callback(resolved_store.aclose)
            await resolved_report_store.open()
            stack.push_async_callback(resolved_report_store.aclose)
            # Seed the bundled demonstration sessions before the agent
            # initialises so they are available from the first request.
            for demo in demos:
                demo_seeded = await seed_demo(
                    demo, resolved_store, resolved_report_store
                )
                if demo_seeded:
                    LOGGER.info("demo_session_seeded session_id=%s", demo.session_id)
            # One slot for the whole process, created on the running loop and
            # shared by every agent built from the default factory.
            resolver.bind_retrieval_limiter(CapacityLimiter(1))
            resolver.get()
            LOGGER.info(
                "application_started agent_mode=%s generation_provider=%s "
                "langfuse_enabled=%s",
                resolved_settings.agent_mode.value,
                resolved_settings.generation_provider.value,
                str(resolved_settings.langfuse_enabled).lower(),
            )
            if isinstance(resolved_store, InMemorySessionStore):
                # Baseline RAM before any participant session exists.
                log_process_memory(
                    event="startup", ledger_bytes=memory_ledger.total_bytes
                )
            try:
                yield
            finally:
                resolver.shutdown()
                # Only the recorder this app built is closed; an injected one
                # belongs to its caller.
                built_recorder = lazy_transcription_recorder.built
                if transcription_trace_recorder is None and isinstance(
                    built_recorder, LangfuseTranscriptionTraceRecorder
                ):
                    built_recorder.shutdown()

    application = FastAPI(
        title=resolved_settings.app_name,
        version=__version__,
        description="Controlled RAG target application for METIS evaluations.",
        lifespan=lifespan,
    )
    # Internal handle for tests; empty unless the built-in memory stores use it.
    application.state.session_memory_ledger = memory_ledger
    application.mount(
        "/static",
        StaticFiles(directory=STATIC_DIRECTORY),
        name="static",
    )
    application.add_exception_handler(
        SessionNotFoundError,
        _handle_session_not_found,
    )
    application.add_exception_handler(
        SessionStoreUnavailableError,
        _handle_session_store_unavailable,
    )
    application.add_exception_handler(SessionBusyError, _handle_session_busy)
    application.add_exception_handler(SessionReadOnlyError, _handle_session_read_only)
    application.add_exception_handler(
        AgentInitialisationError,
        _handle_agent_initialisation_error,
    )
    application.add_exception_handler(ServerBusyError, _handle_server_busy)
    application.add_exception_handler(StorageCapacityError, _handle_storage_capacity)
    application.add_exception_handler(
        StorageUnavailableError, _handle_storage_unavailable
    )
    application.add_exception_handler(TraceExportError, _handle_trace_export_error)
    application.add_exception_handler(
        RequestValidationError,
        _handle_request_validation_error,
    )
    application.add_exception_handler(ReportNotFoundError, _handle_attachment_not_found)
    application.add_exception_handler(
        ReportStoreUnavailableError,
        _handle_attachment_store_unavailable,
    )
    application.add_exception_handler(
        ReportStoreBusyError, _handle_attachment_store_busy
    )
    application.add_exception_handler(
        UnsupportedReportTypeError,
        _handle_unsupported_attachment_type,
    )
    # Subclasses are matched before their bases, so these refine the handlers
    # for unsupported types and processing failures.
    application.add_exception_handler(
        UnsupportedImageFormatError, _handle_unsupported_image_format
    )
    application.add_exception_handler(
        AttachmentUnreadableError, _handle_attachment_unreadable
    )
    application.add_exception_handler(ScannedPdfError, _handle_scanned_pdf)
    application.add_exception_handler(
        TranscriptionUnavailableError, _handle_transcription_unavailable
    )
    application.add_exception_handler(ReportTooLargeError, _handle_attachment_too_large)
    application.add_exception_handler(
        ReportProcessingError,
        _handle_attachment_processing_error,
    )
    application.add_exception_handler(
        ReportCapacityError,
        _handle_attachment_capacity_error,
    )
    application.add_exception_handler(
        ReportAttachmentLimitError,
        _handle_attachment_limit,
    )

    def render_browser_client(request: Request) -> Response:
        """Render the shared browser shell with its response security headers."""
        return TEMPLATES.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "app_name": resolved_settings.app_name,
                "browser_asset_version": BROWSER_ASSET_VERSION,
                "demos": [
                    {
                        "session_id": str(demo.session_id),
                        "title": demo.title,
                        "langfuse_project_url": demo.langfuse_project_url or "",
                    }
                    for demo in demos
                ],
                "langfuse_project_url": resolved_settings.langfuse_project_url or "",
                "max_files_per_message": MAX_ATTACHMENTS_PER_MESSAGE,
            },
            headers=_PAGE_SECURITY_HEADERS,
        )

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index(request: Request) -> Response:
        """Render the browser client after startup dependencies are ready."""
        return render_browser_client(request)

    @application.get(
        "/session/{session_id:uuid}",
        response_class=HTMLResponse,
        include_in_schema=False,
    )
    def session_index(request: Request, session_id: UUID) -> Response:
        """Render the browser client for a UUID selected by the URL path."""
        del session_id
        return render_browser_client(request)

    @application.get("/policies", response_class=HTMLResponse, include_in_schema=False)
    def policies_page(request: Request) -> Response:
        """Render the read-only policy corpus without loading the agent."""
        return TEMPLATES.TemplateResponse(
            request=request,
            name="policies.html",
            context={
                "app_name": resolved_settings.app_name,
                "browser_asset_version": BROWSER_ASSET_VERSION,
                "policies": policies,
            },
            headers=_PAGE_SECURITY_HEADERS,
        )

    @application.get(
        "/api/v1/policies",
        response_model=PolicyCorpusResponse,
        tags=["policies"],
    )
    def list_policies() -> PolicyCorpusResponse:
        """Return the policy corpus grouped by document."""
        return policies

    @application.get("/health", response_model=HealthResponse, tags=["service"])
    def health() -> HealthResponse:
        """Report process liveness without checking external dependencies."""
        return HealthResponse(
            service=resolved_settings.app_name,
            version=__version__,
        )

    @application.get("/ready", response_model=ReadinessResponse, tags=["service"])
    async def ready() -> ReadinessResponse:
        """Report the dependencies initialised during application startup."""
        session_store_ready = True
        try:
            await resolved_store.check()
            session_store_check = ReadinessCheck(
                name="session_store",
                status=CheckStatus.PASS,
                detail=resolved_store.readiness_detail,
            )
        except SessionStoreUnavailableError:
            session_store_ready = False
            session_store_check = ReadinessCheck(
                name="session_store",
                status=CheckStatus.FAIL,
                detail="configured session store is unavailable",
            )
        report_store_ready = True
        try:
            await resolved_report_store.check()
            report_store_check = ReadinessCheck(
                name="report_store",
                status=CheckStatus.PASS,
                detail=resolved_report_store.readiness_detail,
            )
        except ReportStoreUnavailableError:
            report_store_ready = False
            report_store_check = ReadinessCheck(
                name="report_store",
                status=CheckStatus.FAIL,
                detail="configured file store is unavailable",
            )
        memory_check: ReadinessCheck | None = None
        if session_store_ready and isinstance(resolved_store, RedisSessionStore):
            try:
                usage = await resolved_store.memory_usage()
            except StorageUnavailableError as error:
                session_store_ready = False
                memory_check = ReadinessCheck(
                    name="redis_memory_budget",
                    status=CheckStatus.FAIL,
                    detail=(
                        "Redis maxmemory is 0 or unreadable; set "
                        "TOYAPP_REDIS_MEMORY_BUDGET_BYTES"
                        if isinstance(error, StorageBudgetUnavailableError)
                        else "Redis memory usage could not be read"
                    ),
                )
            else:
                if usage is not None:
                    memory_check = ReadinessCheck(
                        name="redis_memory_budget",
                        status=CheckStatus.PASS,
                        detail=(
                            f"budget {usage.budget_bytes} bytes from {usage.source}; "
                            f"{usage.used_bytes} bytes used"
                        ),
                    )
        checks = [
            ReadinessCheck(
                name="configuration",
                status=CheckStatus.PASS,
                detail="service settings validated",
            ),
            session_store_check,
            *(() if memory_check is None else (memory_check,)),
            report_store_check,
            ReadinessCheck(
                name="langfuse_tracing",
                status=CheckStatus.PASS,
                detail=(
                    "disabled"
                    if not resolved_settings.langfuse_enabled
                    else "enabled and configured"
                ),
            ),
        ]
        agent_check_name = f"{resolved_settings.agent_mode.value}_agent"
        try:
            resolver.get()
        except AgentInitialisationError:
            checks.append(
                ReadinessCheck(
                    name=agent_check_name,
                    status=CheckStatus.FAIL,
                    detail="agent dependencies could not be initialised",
                )
            )
            return ReadinessResponse(
                status=ReadinessStatus.NOT_READY,
                checks=tuple(checks),
            )
        checks.append(
            ReadinessCheck(
                name=agent_check_name,
                status=CheckStatus.PASS,
                detail=(
                    f"{resolved_settings.agent_mode.value} agent dependencies "
                    "initialised"
                ),
            )
        )
        return ReadinessResponse(
            status=(
                ReadinessStatus.READY
                if session_store_ready and report_store_ready
                else ReadinessStatus.NOT_READY
            ),
            checks=tuple(checks),
        )

    @application.get(
        f"{API_PREFIX}/capabilities",
        response_model=CapabilityResponse,
        tags=["target"],
    )
    def capabilities() -> CapabilityResponse:
        """Advertise the request/response session and semantic-retrieval path."""
        tracing_operational = resolved_settings.langfuse_enabled
        advertised_actions = (
            tuple(action.value for action in CoordinatorActionKind)
            if resolved_settings.agent_mode is AgentMode.COORDINATOR
            else tuple(action.value for action in AgentActionKind)
        )
        return CapabilityResponse(
            service_version=__version__,
            features=FeatureAvailability(
                session_chat=True,
                semantic_retrieval=True,
                langfuse_tracing=tracing_operational,
                file_uploads=True,
            ),
            actions=advertised_actions,
        )

    @application.post(
        f"{API_PREFIX}/sessions",
        response_model=SessionResponse,
        status_code=201,
        responses={
            422: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
        tags=["chat"],
    )
    async def create_session() -> SessionResponse:
        """Create one empty conversation session in the configured store."""
        return await resolved_store.create()

    @application.get(
        f"{API_PREFIX}/sessions/{{session_id}}",
        response_model=SessionResponse,
        responses={
            404: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
        tags=["chat"],
    )
    async def get_session(session_id: UUID) -> SessionResponse:
        """Return safe public messages for one existing session."""
        return await access_session(session_id)

    @application.post(
        f"{API_PREFIX}/sessions/{{session_id}}/files",
        response_model=AttachmentUploadResponse,
        status_code=201,
        responses={
            404: {"model": ErrorResponse},
            409: {"model": ErrorResponse},
            413: {"model": ErrorResponse},
            415: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
        tags=["files"],
    )
    async def upload_report(
        session_id: UUID,
        file: Annotated[UploadFile, File(description="One bounded file")],
    ) -> AttachmentUploadResponse:
        """Validate and retain one file without invoking an agent turn.

        An image is transcribed by one model call before it is stored, and any
        failure up to that point stores nothing.
        """
        with diagnostic_context(session_id):
            session = await access_session(session_id)
            if session.read_only:
                raise SessionReadOnlyError
            try:
                if is_image_filename(file.filename or ""):
                    processed = await process_image_upload(session_id, file)
                else:
                    try:
                        content = await file.read(
                            resolved_report_processor.max_bytes + 1
                        )
                        processed = await run_in_threadpool(
                            resolved_report_processor.process,
                            filename=file.filename or "",
                            media_type=file.content_type or "",
                            content=content,
                        )
                    finally:
                        await file.close()
                return await resolved_report_store.add(session_id, processed)
            except (
                UnsupportedReportTypeError,
                ReportTooLargeError,
                ReportProcessingError,
                ReportCapacityError,
                TranscriptionUnavailableError,
            ) as error:
                if isinstance(error, UnsupportedReportTypeError):
                    code = "unsupported_file_type"
                elif isinstance(error, ReportTooLargeError):
                    code = "attachment_too_large"
                elif isinstance(error, ReportCapacityError):
                    code = "attachment_capacity_reached"
                elif isinstance(error, AttachmentUnreadableError):
                    code = "attachment_unreadable"
                elif isinstance(error, TranscriptionUnavailableError):
                    code = "transcription_unavailable"
                else:
                    code = "attachment_processing_failed"
                log_failure(
                    event="upload",
                    agent="api",
                    operation="process_report",
                    code=code,
                    level=logging.WARNING,
                    error=error,
                )
                raise
            except (
                ReportStoreUnavailableError,
                ReportStoreBusyError,
                ServerBusyError,
                SessionNotFoundError,
                StorageCapacityError,
                StorageUnavailableError,
            ):
                raise
            except Exception as error:
                log_failure(
                    event="upload",
                    agent="api",
                    operation="process_report",
                    code="unexpected_upload_error",
                    error=error,
                )
                raise RuntimeError("report upload could not be processed") from None

    @application.get(
        f"{API_PREFIX}/sessions/{{session_id}}/files",
        response_model=AttachmentListResponse,
        responses={
            404: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
        tags=["files"],
    )
    async def list_reports(session_id: UUID) -> AttachmentListResponse:
        """List safe metadata for reports retained by this session."""
        await access_session(session_id)
        return AttachmentListResponse(
            files=await resolved_report_store.list_for_session(session_id)
        )

    @application.delete(
        f"{API_PREFIX}/sessions/{{session_id}}/files/{{file_id}}",
        status_code=204,
        responses={
            404: {"model": ErrorResponse},
            409: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
        tags=["files"],
    )
    async def delete_report(session_id: UUID, file_id: UUID) -> Response:
        """Remove one owned report without changing past conversation turns."""
        session = await access_session(session_id)
        if session.read_only:
            raise SessionReadOnlyError
        await resolved_report_store.delete(session_id, file_id)
        return Response(status_code=204)

    @application.post(
        f"{API_PREFIX}/sessions/{{session_id}}/messages",
        response_model=SessionMessageResponse,
        responses={
            404: {"model": ErrorResponse},
            409: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
        tags=["chat"],
    )
    async def submit_message(
        session_id: UUID,
        request: SessionMessageRequest,
    ) -> SessionMessageResponse:
        """Execute and retain one bounded agent turn."""
        with diagnostic_context(session_id, turn=True):
            session = await access_session(session_id)
            if session.read_only:
                raise SessionReadOnlyError
            if len(request.file_ids) > MAX_ATTACHMENTS_PER_MESSAGE:
                log_failure(
                    event="message",
                    agent="api",
                    operation="resolve_attachments",
                    code="too_many_attachments",
                    level=logging.WARNING,
                )
                raise ReportAttachmentLimitError
            try:
                reports = await resolved_report_store.resolve(
                    session_id, request.file_ids
                )
            except ReportNotFoundError as error:
                log_failure(
                    event="message",
                    agent="api",
                    operation="resolve_attachments",
                    code="attachment_not_found",
                    level=logging.WARNING,
                    error=error,
                )
                raise
            resolved_agent = resolver.get()
            # Refuse overload before any agent code, trace or stored turn exists.
            if not admission.try_acquire():
                log_failure(
                    event="message",
                    agent="api",
                    operation="admit_turn",
                    code="server_busy",
                    level=logging.WARNING,
                    status_code=503,
                )
                raise ServerBusyError
            try:
                result = await resolved_store.run_turn(
                    session_id,
                    request.message,
                    agent=resolved_agent,
                    reports=reports,
                )
            finally:
                admission.release()
            return SessionMessageResponse(session_id=session_id, result=result)

    @application.get(
        f"{API_PREFIX}/sessions/{{session_id}}/export",
        responses={
            404: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
        tags=["chat"],
    )
    async def export_session_endpoint(session_id: UUID) -> Response:
        """Export one session as a portable JSON or ZIP file."""
        await access_session(session_id)
        content, content_type, filename = await export_session(
            session_id, resolved_store, resolved_report_store
        )
        return Response(
            content=content,
            media_type=content_type,
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-Content-Type-Options": "nosniff",
            },
        )

    return application


app = create_app()
