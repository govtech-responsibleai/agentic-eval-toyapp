"""Tests for typed application configuration."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from agentic_eval_toyapp.config import (
    AgentMode,
    AppSettings,
    GenerationProviderKind,
    LogLevel,
    SessionStoreBackend,
)

_SETTING_ENV_VARS = (
    "TOYAPP_APP_NAME",
    "TOYAPP_HOST",
    "TOYAPP_PORT",
    "TOYAPP_LOG_LEVEL",
    "TOYAPP_EMBEDDING_MODEL_ID",
    "TOYAPP_EMBEDDING_MODEL_REVISION",
    "TOYAPP_EMBEDDING_CACHE_DIR",
    "TOYAPP_EMBEDDING_LOCAL_FILES_ONLY",
    "TOYAPP_EMBEDDING_DEVICE",
    "TOYAPP_RETRIEVAL_TOP_K",
    "TOYAPP_RETRIEVAL_MIN_SIMILARITY",
    "TOYAPP_AGENT_MAX_MODEL_CALLS",
    "TOYAPP_AGENT_MAX_SEARCHES",
    "TOYAPP_AGENT_MODE",
    "TOYAPP_COORDINATOR_MAX_MODEL_CALLS",
    "TOYAPP_ANALYSIS_MAX_OUTPUT_TOKENS",
    "TOYAPP_REVIEW_MAX_SEARCHES",
    "TOYAPP_REVIEW_MAX_MODEL_CALLS",
    "TOYAPP_REVIEW_MAX_OUTPUT_TOKENS",
    "TOYAPP_REVIEW_TIMEZONE",
    "TOYAPP_GENERATION_PROVIDER",
    "TOYAPP_GENERATION_MODEL",
    "TOYAPP_GENERATION_MODEL_REVISION",
    "TOYAPP_GENERATION_TEMPERATURE",
    "TOYAPP_GENERATION_MAX_TOKENS",
    "TOYAPP_GENERATION_TIMEOUT_SECONDS",
    "TOYAPP_OPENAI_API_KEY",
    "TOYAPP_OPENAI_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "TOYAPP_LANGFUSE_ENABLED",
    "TOYAPP_LANGFUSE_PUBLIC_KEY",
    "TOYAPP_LANGFUSE_SECRET_KEY",
    "TOYAPP_LANGFUSE_BASE_URL",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_BASE_URL",
    "TOYAPP_LANGFUSE_PROJECT_URL",
    "TOYAPP_LANGFUSE_ENVIRONMENT",
    "TOYAPP_LANGFUSE_FLUSH_ON_TURN",
    "TOYAPP_SESSION_MAX_TURNS",
    "TOYAPP_SESSION_STORE_BACKEND",
    "TOYAPP_REDIS_URL",
    "REDIS_URL",
    "TOYAPP_REDIS_KEY_PREFIX",
    "TOYAPP_REDIS_SOCKET_TIMEOUT_SECONDS",
    "TOYAPP_REDIS_LOCK_TIMEOUT_SECONDS",
    "TOYAPP_REDIS_LOCK_BLOCKING_TIMEOUT_SECONDS",
    "TOYAPP_UPLOAD_MAX_BYTES",
    "TOYAPP_UPLOAD_MAX_PDF_PAGES",
    "TOYAPP_UPLOAD_MAX_EXTRACTED_CHARACTERS",
    "TOYAPP_UPLOAD_MAX_FILES_PER_MESSAGE",
    "TOYAPP_UPLOAD_MAX_REPORTS_PER_SESSION",
    "TOYAPP_MAX_PENDING_TURNS",
    "TOYAPP_LLM_MAX_REQUESTS_PER_MINUTE",
    "TOYAPP_LLM_MAX_CONCURRENT_CALLS",
)


@pytest.fixture(autouse=True)
def isolate_settings_sources(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Prevent a developer's environment or `.env` file affecting tests."""
    monkeypatch.chdir(tmp_path)
    for variable in _SETTING_ENV_VARS:
        monkeypatch.delenv(variable, raising=False)


def test_settings_defaults_select_the_live_runtime_without_storing_credentials() -> (
    None
):
    """Normal app traffic should default to live generation with no fake key."""
    settings = AppSettings()

    assert settings.app_name == "Northstar Policy & Report Assistant"
    assert settings.host == "127.0.0.1"
    assert settings.port == 8000
    assert settings.log_level is LogLevel.INFO
    assert settings.embedding_model_id == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.embedding_model_revision == (
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    )
    assert settings.embedding_local_files_only is False
    assert settings.embedding_device == "cpu"
    assert settings.retrieval_top_k == 3
    assert settings.retrieval_min_similarity == 0.25
    assert settings.agent_max_model_calls == 4
    assert settings.agent_max_searches == 2
    assert settings.agent_mode is AgentMode.COORDINATOR
    assert settings.coordinator_max_model_calls == 2
    assert settings.analysis_max_output_tokens == 16_384
    assert settings.generation_provider is GenerationProviderKind.OPENAI
    assert settings.generation_model == "gpt-5.6-luna"
    assert settings.generation_model_revision == "provider-managed"
    assert settings.generation_temperature == 0.0
    assert settings.generation_max_tokens == 1_024
    assert settings.generation_timeout_seconds == 90.0
    assert settings.openai_api_key is None
    assert settings.openai_base_url is None
    assert settings.langfuse_enabled is False
    assert settings.langfuse_public_key is None
    assert settings.langfuse_secret_key is None
    assert settings.langfuse_base_url is None
    assert settings.langfuse_environment == "development"
    assert settings.langfuse_flush_on_turn is True
    assert settings.session_max_turns == 10
    assert settings.session_store_backend is SessionStoreBackend.MEMORY
    assert settings.redis_url is None
    assert settings.redis_key_prefix == "agentic-eval-toyapp"
    assert settings.redis_socket_timeout_seconds == 5.0
    assert settings.redis_lock_timeout_seconds == 1_800.0
    assert settings.redis_lock_blocking_timeout_seconds == 10.0
    assert settings.upload_max_bytes == 5 * 1024 * 1024
    assert settings.upload_max_pdf_pages == 50
    assert settings.upload_max_extracted_characters == 100_000
    assert settings.upload_max_files_per_message == 1
    assert settings.upload_max_reports_per_session == 10
    assert settings.report_load_concurrency == 4
    assert settings.session_idle_ttl_seconds == 30 * 24 * 60 * 60
    assert settings.redis_memory_high_water == 0.75
    assert settings.redis_memory_budget_bytes is None


def test_settings_load_prefixed_environment_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only TOYAPP-prefixed values should override defaults."""
    monkeypatch.setenv("TOYAPP_APP_NAME", "  Evaluation Target  ")
    monkeypatch.setenv("TOYAPP_HOST", "0.0.0.0")
    monkeypatch.setenv("TOYAPP_PORT", "9000")
    monkeypatch.setenv("TOYAPP_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("TOYAPP_EMBEDDING_DEVICE", "mps")
    monkeypatch.setenv("TOYAPP_EMBEDDING_LOCAL_FILES_ONLY", "true")
    monkeypatch.setenv("TOYAPP_RETRIEVAL_TOP_K", "5")
    monkeypatch.setenv("TOYAPP_RETRIEVAL_MIN_SIMILARITY", "0.4")
    monkeypatch.setenv("TOYAPP_AGENT_MAX_MODEL_CALLS", "4")
    monkeypatch.setenv("TOYAPP_AGENT_MAX_SEARCHES", "1")
    monkeypatch.setenv("TOYAPP_AGENT_MODE", "coordinator")
    monkeypatch.setenv("TOYAPP_COORDINATOR_MAX_MODEL_CALLS", "3")
    monkeypatch.setenv("TOYAPP_ANALYSIS_MAX_OUTPUT_TOKENS", "3072")
    monkeypatch.setenv("TOYAPP_GENERATION_PROVIDER", "deterministic")
    monkeypatch.setenv("TOYAPP_GENERATION_MODEL", "platform-model")
    monkeypatch.setenv("TOYAPP_GENERATION_MODEL_REVISION", "revision-7")
    monkeypatch.setenv("TOYAPP_GENERATION_TEMPERATURE", "0.2")
    monkeypatch.setenv("TOYAPP_GENERATION_MAX_TOKENS", "512")
    monkeypatch.setenv("TOYAPP_GENERATION_TIMEOUT_SECONDS", "45")
    monkeypatch.setenv("OPENAI_API_KEY", "secret-value")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://platform.example/v1/")
    monkeypatch.setenv("TOYAPP_LANGFUSE_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public-value")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "secret-value")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://langfuse.example/")
    monkeypatch.setenv("TOYAPP_LANGFUSE_ENVIRONMENT", "test")
    monkeypatch.setenv("TOYAPP_LANGFUSE_FLUSH_ON_TURN", "false")
    monkeypatch.setenv("TOYAPP_SESSION_MAX_TURNS", "20")
    monkeypatch.setenv("TOYAPP_SESSION_STORE_BACKEND", "redis")
    monkeypatch.setenv("REDIS_URL", "rediss://user:private@redis.example:6380/0")
    monkeypatch.setenv("TOYAPP_REDIS_KEY_PREFIX", "test-target")
    monkeypatch.setenv("TOYAPP_REDIS_SOCKET_TIMEOUT_SECONDS", "4")
    monkeypatch.setenv("TOYAPP_REDIS_LOCK_TIMEOUT_SECONDS", "1200")
    monkeypatch.setenv("TOYAPP_REDIS_LOCK_BLOCKING_TIMEOUT_SECONDS", "8")
    monkeypatch.setenv("TOYAPP_UPLOAD_MAX_BYTES", "4096")
    monkeypatch.setenv("TOYAPP_UPLOAD_MAX_PDF_PAGES", "25")
    monkeypatch.setenv("TOYAPP_UPLOAD_MAX_EXTRACTED_CHARACTERS", "50000")
    monkeypatch.setenv("TOYAPP_UPLOAD_MAX_FILES_PER_MESSAGE", "2")
    monkeypatch.setenv("TOYAPP_UPLOAD_MAX_REPORTS_PER_SESSION", "15")

    settings = AppSettings()

    assert settings.app_name == "Evaluation Target"
    assert settings.host == "0.0.0.0"
    assert settings.port == 9000
    assert settings.log_level is LogLevel.DEBUG
    assert settings.embedding_device == "mps"
    assert settings.embedding_local_files_only is True
    assert settings.retrieval_top_k == 5
    assert settings.retrieval_min_similarity == 0.4
    assert settings.agent_max_model_calls == 4
    assert settings.agent_max_searches == 1
    assert settings.agent_mode is AgentMode.COORDINATOR
    assert settings.coordinator_max_model_calls == 3
    assert settings.analysis_max_output_tokens == 3_072
    assert settings.generation_provider is GenerationProviderKind.DETERMINISTIC
    assert settings.generation_model == "platform-model"
    assert settings.generation_model_revision == "revision-7"
    assert settings.generation_temperature == 0.2
    assert settings.generation_max_tokens == 512
    assert settings.generation_timeout_seconds == 45.0
    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == "secret-value"
    assert settings.openai_base_url == "https://platform.example/v1"
    assert settings.langfuse_enabled is True
    assert settings.langfuse_public_key is not None
    assert settings.langfuse_public_key.get_secret_value() == "public-value"
    assert settings.langfuse_secret_key is not None
    assert settings.langfuse_secret_key.get_secret_value() == "secret-value"
    assert settings.langfuse_base_url == "https://langfuse.example"
    assert settings.langfuse_environment == "test"
    assert settings.langfuse_flush_on_turn is False
    assert settings.session_max_turns == 20
    assert settings.session_store_backend is SessionStoreBackend.REDIS
    assert settings.redis_url is not None
    assert settings.redis_url.get_secret_value() == (
        "rediss://user:private@redis.example:6380/0"
    )
    assert settings.redis_key_prefix == "test-target"
    assert settings.redis_socket_timeout_seconds == 4.0
    assert settings.redis_lock_timeout_seconds == 1_200.0
    assert settings.redis_lock_blocking_timeout_seconds == 8.0
    assert settings.upload_max_bytes == 4096
    assert settings.upload_max_pdf_pages == 25
    assert settings.upload_max_extracted_characters == 50_000
    assert settings.upload_max_files_per_message == 2
    assert settings.upload_max_reports_per_session == 15


def test_standalone_rag_mode_remains_explicitly_selectable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Switching the default must not remove the standalone traced RAG path."""
    monkeypatch.setenv("TOYAPP_AGENT_MODE", "rag")

    assert AppSettings().agent_mode is AgentMode.RAG


def test_live_configuration_requires_both_shared_openai_values() -> None:
    """Live startup must fail clearly instead of silently selecting a fake."""
    settings = AppSettings()

    with pytest.raises(ValueError, match="OPENAI_API_KEY and OPENAI_BASE_URL"):
        settings.require_openai_configuration()


def test_live_configuration_returns_secrets_without_exposing_them_in_repr() -> None:
    """Provider wiring can consume credentials while settings mask the key."""
    settings = AppSettings.model_validate(
        {
            "openai_api_key": "private-key",
            "openai_base_url": "https://platform.example/v1/",
        }
    )

    assert settings.require_openai_configuration() == (
        "private-key",
        "https://platform.example/v1",
    )
    assert "private-key" not in repr(settings)


def test_langfuse_configuration_requires_all_values_when_enabled() -> None:
    """Tracing must not silently start with a partially configured exporter."""
    settings = AppSettings(langfuse_enabled=True)

    with pytest.raises(
        ValueError,
        match=("LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL"),
    ):
        settings.require_langfuse_configuration()


def test_langfuse_configuration_masks_secrets_and_normalises_url() -> None:
    """Runtime wiring may consume credentials without exposing them in repr."""
    settings = AppSettings.model_validate(
        {
            "langfuse_enabled": True,
            "langfuse_public_key": "public-key",
            "langfuse_secret_key": "private-secret",
            "langfuse_base_url": "https://langfuse.example/",
        }
    )

    assert settings.require_langfuse_configuration() == (
        "public-key",
        "private-secret",
        "https://langfuse.example",
    )
    assert "private-secret" not in repr(settings)


def test_redis_configuration_requires_and_masks_a_supported_url() -> None:
    """Persistent storage must reject missing/unsafe URLs and mask credentials."""
    with pytest.raises(ValueError, match="REDIS_URL"):
        AppSettings().require_redis_configuration()
    with pytest.raises(ValueError, match="redis:// or rediss://"):
        AppSettings.model_validate(
            {"redis_url": "https://redis.example"}
        ).require_redis_configuration()

    settings = AppSettings.model_validate(
        {"redis_url": "rediss://user:private@redis.example:6380/0"}
    )
    assert settings.require_redis_configuration() == (
        "rediss://user:private@redis.example:6380/0"
    )
    assert "private" not in repr(settings)


@pytest.mark.parametrize("port", [0, 65536])
def test_settings_reject_out_of_range_ports(port: int) -> None:
    """TCP ports must stay within the valid range."""
    with pytest.raises(ValidationError):
        AppSettings.model_validate({"port": port})


@pytest.mark.parametrize(
    "field",
    [
        "app_name",
        "host",
        "embedding_model_id",
        "embedding_model_revision",
        "embedding_device",
        "generation_model",
        "generation_model_revision",
        "langfuse_environment",
        "redis_key_prefix",
    ],
)
def test_settings_reject_blank_required_text(field: str) -> None:
    """Whitespace-only service identifiers and hosts are invalid."""
    with pytest.raises(ValidationError):
        AppSettings.model_validate({field: "   "})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("retrieval_top_k", 0),
        ("retrieval_top_k", 9),
        ("retrieval_min_similarity", -1.01),
        ("retrieval_min_similarity", 1.01),
        ("retrieval_min_similarity", float("nan")),
        ("agent_max_model_calls", 0),
        ("agent_max_searches", 0),
        ("coordinator_max_model_calls", 0),
        ("coordinator_max_model_calls", 5),
        ("generation_temperature", -0.01),
        ("generation_temperature", 2.01),
        ("generation_max_tokens", 0),
        ("analysis_max_output_tokens", 0),
        ("analysis_max_output_tokens", 16_385),
        ("review_max_searches", 0),
        ("review_max_searches", 4),
        ("review_max_model_calls", 1),
        ("review_max_model_calls", 6),
        ("review_max_output_tokens", 255),
        ("review_max_output_tokens", 16_385),
        ("generation_timeout_seconds", 0),
        ("session_max_turns", 0),
        ("session_max_turns", 101),
        ("redis_socket_timeout_seconds", 0),
        ("redis_socket_timeout_seconds", 31),
        ("redis_lock_timeout_seconds", 0),
        ("redis_lock_timeout_seconds", 3_601),
        ("redis_lock_blocking_timeout_seconds", -1),
        ("redis_lock_blocking_timeout_seconds", 61),
        ("upload_max_bytes", 0),
        ("upload_max_pdf_pages", 0),
        ("upload_max_extracted_characters", 0),
        ("upload_max_files_per_message", 0),
        ("upload_max_files_per_message", 11),
        ("upload_max_reports_per_session", 0),
        ("upload_max_reports_per_session", 101),
        ("max_pending_turns", 0),
        ("llm_max_requests_per_minute", 0),
        ("llm_max_concurrent_calls", 0),
        ("report_load_concurrency", 0),
        ("session_idle_ttl_seconds", 59),
        ("redis_memory_high_water", 0),
        ("redis_memory_high_water", 1.01),
        ("redis_memory_budget_bytes", 0),
        ("max_pending_turns", -1),
    ],
)
def test_settings_reject_invalid_retrieval_values(field: str, value: float) -> None:
    """Retrieval limits must stay within their mathematical domains."""
    with pytest.raises(ValidationError):
        AppSettings.model_validate({field: value})


def test_review_settings_default_to_the_documented_values() -> None:
    settings = AppSettings()

    assert settings.review_max_searches == 2
    assert settings.review_max_model_calls == 4
    assert settings.review_max_output_tokens == 4_096
    assert settings.review_timezone == "Asia/Singapore"


def test_review_settings_read_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TOYAPP_REVIEW_MAX_SEARCHES", "3")
    monkeypatch.setenv("TOYAPP_REVIEW_MAX_MODEL_CALLS", "5")
    monkeypatch.setenv("TOYAPP_REVIEW_MAX_OUTPUT_TOKENS", "8192")
    monkeypatch.setenv("TOYAPP_REVIEW_TIMEZONE", " UTC ")

    settings = AppSettings()

    assert settings.review_max_searches == 3
    assert settings.review_max_model_calls == 5
    assert settings.review_max_output_tokens == 8_192
    assert settings.review_timezone == "UTC"


@pytest.mark.parametrize("timezone", ["Mars/Olympus_Mons", "   ", "Asia"])
def test_review_timezone_rejects_unknown_zones(timezone: str) -> None:
    with pytest.raises(ValidationError, match="timezone"):
        AppSettings.model_validate({"review_timezone": timezone})


def test_backpressure_settings_default_to_the_documented_values() -> None:
    settings = AppSettings()

    assert settings.max_pending_turns == 128
    assert settings.llm_max_requests_per_minute == 180
    assert settings.llm_max_concurrent_calls == 16


def test_backpressure_settings_accept_one_and_read_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TOYAPP_MAX_PENDING_TURNS", "1")
    monkeypatch.setenv("TOYAPP_LLM_MAX_REQUESTS_PER_MINUTE", "450")
    monkeypatch.setenv("TOYAPP_LLM_MAX_CONCURRENT_CALLS", "1")

    settings = AppSettings()

    assert settings.max_pending_turns == 1
    assert settings.llm_max_requests_per_minute == 450
    assert settings.llm_max_concurrent_calls == 1


def test_report_load_concurrency_reads_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TOYAPP_REPORT_LOAD_CONCURRENCY", "1")

    assert AppSettings().report_load_concurrency == 1


def test_session_idle_ttl_reads_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TOYAPP_SESSION_IDLE_TTL_SECONDS", "60")

    assert AppSettings().session_idle_ttl_seconds == 60


def test_redis_memory_settings_read_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TOYAPP_REDIS_MEMORY_HIGH_WATER", "1")
    monkeypatch.setenv("TOYAPP_REDIS_MEMORY_BUDGET_BYTES", "268435456")

    settings = AppSettings()

    assert settings.redis_memory_high_water == 1.0
    assert settings.redis_memory_budget_bytes == 268_435_456


def test_langfuse_project_url_defaults_to_unset() -> None:
    assert AppSettings().langfuse_project_url is None


def test_langfuse_project_url_is_trimmed_and_loaded_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "TOYAPP_LANGFUSE_PROJECT_URL", " https://langfuse.example/project/abc/ "
    )

    assert AppSettings().langfuse_project_url == "https://langfuse.example/project/abc"


def test_blank_langfuse_project_url_is_treated_as_unset() -> None:
    assert AppSettings(langfuse_project_url="   ").langfuse_project_url is None


@pytest.mark.parametrize("value", ["javascript:alert(1)", "langfuse.example/project"])
def test_langfuse_project_url_rejects_non_http_values(value: str) -> None:
    with pytest.raises(ValueError, match="http"):
        AppSettings(langfuse_project_url=value)


def test_session_memory_budget_defaults_to_768_mib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The in-memory budget has a fixed default and reads its env variable."""
    assert AppSettings().session_memory_budget_bytes == 768 * 1024 * 1024
    monkeypatch.setenv("TOYAPP_SESSION_MEMORY_BUDGET_BYTES", "1048576")

    assert AppSettings().session_memory_budget_bytes == 1_048_576


@pytest.mark.parametrize("value", ["0", "-1"])
def test_session_memory_budget_rejects_non_positive_values(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """A budget below one byte would refuse every write."""
    monkeypatch.setenv("TOYAPP_SESSION_MEMORY_BUDGET_BYTES", value)

    with pytest.raises(ValidationError):
        AppSettings()


def test_settings_ignore_removed_include_report_text_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing deployments may still set the removed variable, so it is ignored."""
    monkeypatch.setenv("TOYAPP_LANGFUSE_INCLUDE_REPORT_TEXT", "true")

    settings = AppSettings()

    assert not hasattr(settings, "langfuse_include_report_text")
