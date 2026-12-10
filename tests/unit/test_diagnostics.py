"""Safe classification and correlation of operational failures."""

import logging
import ssl
import threading
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from anyio import CapacityLimiter
from httpx2 import Request, Response
from openai import APIStatusError

from agentic_eval_toyapp.diagnostics import (
    CompletionDiagnostics,
    classify_external_error,
    diagnostic_context,
    log_failure,
    log_process_memory,
    log_trace_observation,
    peak_rss_bytes,
    read_rss_bytes,
)
from agentic_eval_toyapp.models import RetrievedChunk
from agentic_eval_toyapp.retrieval import AsyncRetriever


def test_missing_or_malformed_provider_usage_remains_unknown() -> None:
    """Gateway extensions must not inject text or invalid counts into logs."""
    response = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="private\nforged-event")],
        usage=SimpleNamespace(
            prompt_tokens=-1,
            completion_tokens=True,
            total_tokens="99",
            completion_tokens_details=SimpleNamespace(reasoning_tokens=2.5),
        ),
    )

    assert CompletionDiagnostics.from_response(response) == CompletionDiagnostics(
        finish_reason="other"
    )
    assert CompletionDiagnostics.from_response(SimpleNamespace(choices=[])) == (
        CompletionDiagnostics()
    )


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, "authentication_error"),
        (403, "authentication_error"),
        (429, "rate_limited"),
        (503, "provider_server_error"),
        (400, "provider_http_error"),
    ],
)
def test_http_status_is_classified_without_response_body(
    status: int, expected: str
) -> None:
    """The model gateway's status is useful; its body may contain secrets."""
    response = Response(
        status,
        request=Request("POST", "https://provider.example/v1/chat/completions"),
    )
    error = APIStatusError("private response body", response=response, body=None)

    assert classify_external_error(error) == (expected, status)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (TimeoutError("private timeout detail"), "timeout"),
        (ssl.SSLError("private certificate detail"), "tls_error"),
        (PermissionError("private CA path"), "permission_error"),
        (ConnectionError("private endpoint"), "connection_error"),
        (RuntimeError("private upstream detail"), "unexpected_error"),
    ],
)
def test_non_http_failures_are_classified_by_type(
    error: Exception, expected: str
) -> None:
    """No exception text is needed to identify common infrastructure failures."""
    assert classify_external_error(error) == (expected, None)


def test_wrapped_tls_error_is_classified_without_logging_private_cause() -> None:
    """OpenAI may wrap the underlying certificate error."""
    error = RuntimeError("private gateway message")
    error.__cause__ = ssl.SSLError("private CA detail")

    assert classify_external_error(error) == ("tls_error", None)


def test_wrapped_provider_status_retains_safe_status_category() -> None:
    """A wrapper must not hide a rate-limit status from diagnostics."""
    response = Response(
        429,
        request=Request("POST", "https://provider.example/v1/chat/completions"),
    )
    wrapped = RuntimeError("private gateway response")
    wrapped.__cause__ = APIStatusError(
        "private response body", response=response, body=None
    )

    assert classify_external_error(wrapped) == ("rate_limited", 429)


def test_log_context_correlates_a_turn_then_resets_without_leaking_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Nested failures share IDs; a later request cannot inherit them."""
    session_id = uuid4()
    secret = "api-key-and-report-content-must-not-appear"
    with caplog.at_level(logging.ERROR, logger="uvicorn.error"):
        with diagnostic_context(session_id, turn=True) as context:
            log_failure(
                event="provider_call",
                agent="review-mc",
                operation="generate_action",
                code="timeout",
                model="platform-model",
                attempt=2,
                max_tokens=1024,
                elapsed_ms=1200,
                error=RuntimeError(secret),
            )
        log_failure(
            event="startup",
            agent="runtime",
            operation="initialise_agent",
            code="initialisation_error",
        )

    first, second = caplog.records
    assert str(session_id) in first.message
    assert context.turn_id in first.message
    assert "agent=review-mc" in first.message
    assert "attempt=2" in first.message
    assert "max_tokens=1024" in first.message
    assert "elapsed_ms=1200" in first.message
    assert "exception_type=RuntimeError" in first.message
    assert secret not in caplog.text
    assert "session_id=- turn_id=-" in second.message


def test_log_model_identifier_is_bounded_and_single_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Configuration values must not be able to inject another log event."""
    with caplog.at_level(logging.ERROR, logger="uvicorn.error"):
        log_failure(
            event="provider_call",
            agent="rag",
            operation="generate_action",
            code="invalid_schema",
            model="model\nforged-line" + "x" * 200,
        )

    message = caplog.records[0].message
    assert "\n" not in message
    assert "model=model_forged-line" in message
    assert len(message.split("model=", 1)[1].split(" ", 1)[0]) <= 80


def test_trace_correlation_log_contains_ids_but_no_report_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session_id = uuid4()
    with (
        caplog.at_level(logging.INFO, logger="uvicorn.error"),
        diagnostic_context(session_id, turn=True),
    ):
        log_trace_observation(
            event="started",
            name="inspect-input",
            trace_id="a" * 32,
            observation_id="b" * 16,
        )

    message = caplog.records[0].message
    assert str(session_id) in message
    assert "trace_id=" + "a" * 32 in message
    assert "observation_id=" + "b" * 16 in message
    assert "name=inspect-input" in message
    assert "report_text" not in message


class _LoggingRetriever:
    """Emit a diagnostic from inside the retrieval worker thread."""

    def __init__(self) -> None:
        self.thread_id: int | None = None

    def search(
        self, query: str, *, top_k: int | None = None
    ) -> tuple[RetrievedChunk, ...]:
        del query, top_k
        self.thread_id = threading.get_ident()
        log_failure(
            event="retrieval",
            agent="rag",
            operation="thread_probe",
            code="thread_probe",
        )
        return ()


@pytest.mark.anyio
async def test_diagnostic_context_survives_the_retrieval_thread_hop(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Logs written in the worker thread must keep the request's safe IDs."""
    session_id = uuid4()
    retriever = _LoggingRetriever()

    with caplog.at_level(logging.DEBUG), diagnostic_context(session_id, turn=True):
        await AsyncRetriever(retriever, CapacityLimiter(1)).search("question", top_k=1)

    assert retriever.thread_id != threading.get_ident()
    probe = [r.getMessage() for r in caplog.records if "thread_probe" in r.getMessage()]
    assert len(probe) == 1
    assert f"session_id={session_id}" in probe[0]
    assert "turn_id=-" not in probe[0]


def test_read_rss_bytes_parses_vmrss_in_kib(tmp_path: Path) -> None:
    """VmRSS is reported in KiB and returned in bytes."""
    status = tmp_path / "status"
    status.write_text("Name:\tpython\nVmRSS:\t  2048 kB\nThreads:\t4\n")

    assert read_rss_bytes(status) == 2048 * 1024


def test_read_rss_bytes_is_none_without_proc(tmp_path: Path) -> None:
    """On macOS or a missing file, current RSS is unknown rather than wrong."""
    assert read_rss_bytes(tmp_path / "missing") is None
    malformed = tmp_path / "status"
    malformed.write_text("VmRSS:\tlots\n")
    assert read_rss_bytes(malformed) is None


def test_peak_rss_bytes_converts_platform_units() -> None:
    """ru_maxrss is KiB on Linux and bytes on macOS."""
    assert peak_rss_bytes(1_000, platform="linux") == 1_024_000
    assert peak_rss_bytes(1_000, platform="darwin") == 1_000
    measured = peak_rss_bytes()
    assert measured is not None and measured > 0


def test_log_process_memory_emits_numbers_only(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The memory line carries sizes and a sanitised event name."""
    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        log_process_memory(event="startup", ledger_bytes=42)

    [message] = [r.getMessage() for r in caplog.records if "toyapp_memory" in r.message]
    assert message.startswith("toyapp_memory event=startup rss_bytes=")
    assert message.endswith(" ledger_bytes=42")
