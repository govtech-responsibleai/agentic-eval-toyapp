"""Safe operational diagnostics for agent requests.

Only fixed categories and bounded operational identifiers enter log messages.
Exception messages, model prompts, completions, and report contents do not.
"""

import logging
import re
import ssl
import sys
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, cast
from uuid import UUID, uuid4

from openai import APIConnectionError, APIStatusError, APITimeoutError

LOGGER = logging.getLogger("uvicorn.error")
_SAFE_IDENTIFIER = re.compile(r"[^A-Za-z0-9._/-]")


@dataclass(frozen=True, slots=True)
class DiagnosticContext:
    """Identifiers shared by nested operations in one API request."""

    session_id: str = "-"
    turn_id: str = "-"


@dataclass(frozen=True, slots=True)
class CompletionDiagnostics:
    """Safe, optional metadata from one structured completion response."""

    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None

    @classmethod
    def from_response(cls, response: Any) -> "CompletionDiagnostics":
        """Read only allowlisted values from an OpenAI-compatible response."""
        choices: Any = getattr(response, "choices", None)
        first_choice: Any = (
            cast(Any, choices[0])
            if isinstance(choices, (list, tuple)) and choices
            else None
        )
        raw_reason = getattr(first_choice, "finish_reason", None)
        finish_reason = (
            raw_reason
            if isinstance(raw_reason, str)
            and raw_reason
            in {"stop", "length", "content_filter", "tool_calls", "function_call"}
            else "other"
            if raw_reason is not None
            else None
        )
        usage: Any = getattr(response, "usage", None)
        details: Any = getattr(usage, "completion_tokens_details", None)
        return cls(
            finish_reason=finish_reason,
            input_tokens=_safe_token_count(getattr(usage, "prompt_tokens", None)),
            output_tokens=_safe_token_count(getattr(usage, "completion_tokens", None)),
            reasoning_tokens=_safe_token_count(
                getattr(details, "reasoning_tokens", None)
            ),
            total_tokens=_safe_token_count(getattr(usage, "total_tokens", None)),
        )


def _safe_token_count(value: object) -> int | None:
    """Reject malformed or implausible upstream values before logging."""
    return value if type(value) is int and 0 <= value <= 1_000_000_000 else None


_CONTEXT: ContextVar[DiagnosticContext | None] = ContextVar(
    "toyapp_diagnostic_context", default=None
)


@contextmanager
def diagnostic_context(
    session_id: UUID, *, turn: bool = False
) -> Generator[DiagnosticContext, None, None]:
    """Bind safe IDs for an upload or one completed-message attempt."""
    context = DiagnosticContext(
        session_id=str(session_id),
        turn_id=str(uuid4()) if turn else "-",
    )
    token = _CONTEXT.set(context)
    try:
        yield context
    finally:
        _CONTEXT.reset(token)


def _safe_identifier(value: str | None) -> str:
    if not value:
        return "-"
    return _SAFE_IDENTIFIER.sub("_", value[:80])


def elapsed_milliseconds(started_at: float) -> int:
    """Return a non-negative elapsed duration without exposing wall-clock time."""
    return max(0, round((perf_counter() - started_at) * 1000))


def classify_external_error(error: BaseException) -> tuple[str, int | None]:
    """Classify SDK failures using types/status, never exception text."""
    causes: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and len(causes) < 8:
        if any(current is seen for seen in causes):
            break
        causes.append(current)
        current = current.__cause__ or current.__context__

    if any(isinstance(cause, (APITimeoutError, TimeoutError)) for cause in causes):
        return "timeout", None
    if any(isinstance(cause, ssl.SSLError) for cause in causes):
        return "tls_error", None
    if any(isinstance(cause, PermissionError) for cause in causes):
        return "permission_error", None
    status_error = next(
        (cause for cause in causes if isinstance(cause, APIStatusError)), None
    )
    if status_error is not None:
        status = status_error.status_code
        if status in (401, 403):
            return "authentication_error", status
        if status == 429:
            return "rate_limited", status
        if status >= 500:
            return "provider_server_error", status
        return "provider_http_error", status
    if isinstance(error, APIConnectionError) or any(
        isinstance(cause, ConnectionError) for cause in causes
    ):
        return "connection_error", None
    return "unexpected_error", None


def log_failure(
    *,
    event: str,
    agent: str,
    operation: str,
    code: str,
    level: int = logging.ERROR,
    model: str | None = None,
    attempt: int | None = None,
    max_tokens: int | None = None,
    elapsed_ms: int | None = None,
    status_code: int | None = None,
    error: BaseException | None = None,
    finding_codes: tuple[str, ...] = (),
    completion: CompletionDiagnostics | None = None,
) -> None:
    """Emit one grep-friendly event using safe, fixed operational fields."""
    context = _CONTEXT.get() or DiagnosticContext()
    completion = completion or CompletionDiagnostics()
    LOGGER.log(
        level,
        "toyapp_failure event=%s session_id=%s turn_id=%s agent=%s "
        "operation=%s code=%s model=%s attempt=%s max_tokens=%s "
        "elapsed_ms=%s status_code=%s exception_type=%s finding_codes=%s "
        "finish_reason=%s input_tokens=%s output_tokens=%s reasoning_tokens=%s "
        "total_tokens=%s",
        _safe_identifier(event),
        context.session_id,
        context.turn_id,
        _safe_identifier(agent),
        _safe_identifier(operation),
        _safe_identifier(code),
        _safe_identifier(model),
        attempt if attempt is not None else "-",
        max_tokens if max_tokens is not None else "-",
        elapsed_ms if elapsed_ms is not None else "-",
        status_code if status_code is not None else "-",
        type(error).__name__ if error is not None else "-",
        ",".join(_safe_identifier(code) for code in finding_codes)
        if finding_codes
        else "-",
        completion.finish_reason or "-",
        completion.input_tokens if completion.input_tokens is not None else "-",
        completion.output_tokens if completion.output_tokens is not None else "-",
        completion.reasoning_tokens if completion.reasoning_tokens is not None else "-",
        completion.total_tokens if completion.total_tokens is not None else "-",
    )


def log_trace_observation(
    *, event: str, name: str, trace_id: str | None, observation_id: str | None
) -> None:
    """Log only correlation IDs; observation creation is not delivery proof."""
    context = _CONTEXT.get() or DiagnosticContext()
    LOGGER.info(
        "toyapp_trace event=%s session_id=%s turn_id=%s trace_id=%s "
        "observation_id=%s name=%s",
        _safe_identifier(event),
        context.session_id,
        context.turn_id,
        _safe_identifier(trace_id),
        _safe_identifier(observation_id),
        _safe_identifier(name),
    )


def log_retrieval_contention(*, queue_depth: int, wait_ms: int) -> None:
    """Log a search that waited for the retrieval slot; never the query text."""
    context = _CONTEXT.get() or DiagnosticContext()
    LOGGER.info(
        "toyapp_retrieval event=slot_wait session_id=%s turn_id=%s "
        "queue_depth=%s wait_ms=%s",
        context.session_id,
        context.turn_id,
        queue_depth,
        wait_ms,
    )


def log_provider_failure(
    *,
    agent: str,
    model: str,
    attempt: int,
    max_tokens: int,
    started_at: float,
    error: BaseException,
    code: str | None = None,
    completion: CompletionDiagnostics | None = None,
) -> None:
    """Emit exactly one classified event for a failed live provider call."""
    classified_code, status_code = classify_external_error(error)
    log_failure(
        event="provider_call",
        agent=agent,
        operation="generate_action",
        code=code or classified_code,
        model=model,
        attempt=attempt,
        max_tokens=max_tokens,
        elapsed_ms=elapsed_milliseconds(started_at),
        status_code=status_code,
        error=error,
        completion=completion or getattr(error, "completion", None),
    )


def log_storage_event(
    *,
    event: str,
    session_id: str,
    reason: str,
    bytes_freed: int,
    reports_removed: int,
) -> None:
    """Log one session removed from Redis; never any stored content."""
    LOGGER.info(
        "toyapp_storage event=%s session_id=%s reason=%s bytes_freed=%s "
        "reports_removed=%s",
        _safe_identifier(event),
        _safe_identifier(session_id),
        _safe_identifier(reason),
        bytes_freed,
        reports_removed,
    )


_PROC_STATUS = Path("/proc/self/status")


def read_rss_bytes(status_path: Path = _PROC_STATUS) -> int | None:
    """Return current resident memory from `/proc`, or None where unavailable."""
    try:
        status = status_path.read_text(encoding="ascii", errors="replace")
    except OSError:
        return None
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            fields = line.split()
            if len(fields) >= 2 and fields[1].isdigit():
                return int(fields[1]) * 1024
    return None


def peak_rss_bytes(
    max_rss: int | None = None, *, platform: str = sys.platform
) -> int | None:
    """Return peak resident memory; `ru_maxrss` is KiB on Linux, bytes on macOS."""
    if max_rss is None:
        try:
            import resource
        except ImportError:  # pragma: no cover - not available on Windows
            return None
        max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return max_rss if platform == "darwin" else max_rss * 1024


def log_process_memory(*, event: str, ledger_bytes: int) -> None:
    """Log process RAM next to the session estimate; never any content."""
    LOGGER.info(
        "toyapp_memory event=%s rss_bytes=%s peak_rss_bytes=%s ledger_bytes=%s",
        _safe_identifier(event),
        read_rss_bytes(),
        peak_rss_bytes(),
        ledger_bytes,
    )


def log_report_text_export(*, exported: bool) -> None:
    """Say once at startup whether traces will carry uploaded report text."""
    LOGGER.info(
        "toyapp_trace event=report_text_policy report_text=%s setting=%s",
        "exported" if exported else "redacted",
        "TOYAPP_LANGFUSE_INCLUDE_REPORT_TEXT",
    )
