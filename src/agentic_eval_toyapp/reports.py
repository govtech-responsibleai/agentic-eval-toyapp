"""Bounded report extraction and memory or Redis-backed storage."""

import base64
import binascii
import hashlib
from collections import defaultdict
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import PurePath
from threading import Lock
from typing import TYPE_CHECKING, Literal, Protocol, cast
from uuid import UUID, uuid4

import anyio
from anyio import to_thread
from pydantic import BaseModel, ConfigDict, Field
from pypdf import PdfReader
from redis.asyncio import Redis
from redis.exceptions import LockError, RedisError

from agentic_eval_toyapp.diagnostics import log_storage_event
from agentic_eval_toyapp.models import AttachmentMediaType, AttachmentUploadResponse
from agentic_eval_toyapp.redis_memory import (
    KEY_OVERHEAD_BYTES,
    RedisMemoryClient,
    RedisMemoryGuard,
    estimate_report_bytes,
)
from agentic_eval_toyapp.session_memory import (
    SessionMemoryLedger,
    SessionNotFoundError,
    report_footprint,
)

if TYPE_CHECKING:
    # Both modules import this one for its exceptions, so importing them here
    # at run time would be circular.
    from agentic_eval_toyapp.images import NormalisedImage
    from agentic_eval_toyapp.transcription import Transcription


class UnsupportedReportTypeError(ValueError):
    """Raised when filename, media type, or file signature is unsupported."""


class ReportTooLargeError(ValueError):
    """Raised when a report exceeds an accepted resource bound."""


class ReportProcessingError(ValueError):
    """Raised when a supported report cannot yield safe usable text."""


class ScannedPdfError(ReportProcessingError):
    """Raised when a PDF has pages but none of them contains extractable text."""


class AttachmentUnreadableError(ReportProcessingError):
    """Raised when the model reports that an uploaded image cannot be read."""


class ReportNotFoundError(LookupError):
    """Raised for both missing and cross-session report references."""


class ReportCapacityError(RuntimeError):
    """Raised when a session has reached its retained-report bound."""


class ReportAttachmentLimitError(ValueError):
    """Raised when one message references too many reports."""


class ReportStoreUnavailableError(RuntimeError):
    """Raised when the configured persistent report store is unavailable."""


class ReportStoreBusyError(RuntimeError):
    """Raised when another worker holds a report mutation lock too long."""


@dataclass(frozen=True, slots=True)
class ExtractedPage:
    """Text extracted from one one-indexed PDF page."""

    page_number: int
    text: str


@dataclass(frozen=True, slots=True)
class ProcessedReport:
    """Validated report content before a session-scoped ID is allocated."""

    filename: str
    media_type: AttachmentMediaType
    byte_size: int
    original_bytes: bytes = field(repr=False)
    extracted_text: str
    sha256: str
    page_count: int | None = None
    pages: tuple[ExtractedPage, ...] = ()
    transcribed: bool = False


@dataclass(frozen=True, slots=True)
class StoredReport:
    """Immutable original and extracted content retained for one session."""

    metadata: AttachmentUploadResponse
    original_bytes: bytes = field(repr=False)
    extracted_text: str
    pages: tuple[ExtractedPage, ...] = ()


class ReportStore(Protocol):
    """Storage boundary required by session-scoped report routes."""

    @property
    def max_reports_per_session(self) -> int:
        """Return the maximum retained reports for one session."""
        ...

    @property
    def readiness_detail(self) -> str:
        """Return a non-sensitive description of the configured backend."""
        ...

    async def open(self) -> None:
        """Acquire loop-bound resources; call from the running event loop."""
        ...

    async def aclose(self) -> None:
        """Release resources acquired by `open`."""
        ...

    async def check(self) -> None:
        """Raise when the backing store cannot serve requests."""
        ...

    async def add(
        self, session_id: UUID, report: ProcessedReport
    ) -> AttachmentUploadResponse:
        """Persist one processed report under its owning session."""
        ...

    async def list_for_session(
        self, session_id: UUID
    ) -> tuple[AttachmentUploadResponse, ...]:
        """Return safe metadata for a session's reports in upload order."""
        ...

    async def delete(self, session_id: UUID, file_id: UUID) -> None:
        """Delete one report owned by the supplied session."""
        ...

    async def resolve(
        self,
        session_id: UUID,
        file_ids: Sequence[UUID],
    ) -> tuple[StoredReport, ...]:
        """Resolve selected reports only for their owning session."""
        ...

    async def touch(self, session_id: UUID) -> None:
        """Renew the idle expiry of every report the session owns."""
        ...

    async def resolve_available(self, session_id: UUID) -> tuple[StoredReport, ...]:
        """Return every report whose content still exists, in upload order."""
        ...

    async def purge(self, session_id: UUID) -> int:
        """Remove every report left behind by a session that no longer exists."""
        ...


def sanitise_filename(filename: str) -> str:
    """Return a display-only basename without accepting control characters."""
    candidate = filename.replace("\\", "/").rsplit("/", maxsplit=1)[-1].strip()
    if not candidate or len(candidate) > 255:
        raise UnsupportedReportTypeError("filename is missing or too long")
    if any(ord(character) < 32 for character in candidate):
        raise UnsupportedReportTypeError("filename contains control characters")
    return candidate


def _normalise_text(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


class ReportProcessor:
    """Validate untrusted report bytes and deterministically extract text."""

    _MEDIA_TYPES_BY_SUFFIX: dict[str, frozenset[str]] = {
        ".txt": frozenset({AttachmentMediaType.TEXT.value}),
        ".md": frozenset(
            {
                AttachmentMediaType.MARKDOWN.value,
                "text/x-markdown",
                AttachmentMediaType.TEXT.value,
            }
        ),
        ".pdf": frozenset({AttachmentMediaType.PDF.value}),
    }

    def __init__(
        self,
        *,
        max_bytes: int,
        max_pdf_pages: int,
        max_extracted_characters: int,
        max_image_bytes: int = 12 * 1024 * 1024,
    ) -> None:
        if min(max_bytes, max_pdf_pages, max_extracted_characters, max_image_bytes) < 1:
            raise ValueError("report processing limits must be positive")
        self._max_bytes = max_bytes
        self._max_pdf_pages = max_pdf_pages
        self._max_extracted_characters = max_extracted_characters
        self._max_image_bytes = max_image_bytes

    @property
    def max_bytes(self) -> int:
        """Return the maximum accepted raw upload size."""
        return self._max_bytes

    @property
    def max_image_bytes(self) -> int:
        """Return the maximum accepted raw image upload size."""
        return self._max_image_bytes

    @property
    def max_extracted_characters(self) -> int:
        """Return the maximum length of extracted or transcribed text."""
        return self._max_extracted_characters

    def prepare_image(
        self,
        *,
        filename: str,
        media_type: str,
        content: bytes,
    ) -> "NormalisedImage":
        """Validate and normalise one image before it is transcribed.

        This only decodes and re-encodes; the model call happens afterwards,
        outside the worker thread, so a slow call never holds a thread.
        """
        from agentic_eval_toyapp.images import normalise_image

        safe_filename = self._safe_filename(filename)
        if len(content) > self._max_image_bytes:
            raise ReportTooLargeError("image exceeds the byte limit")
        return normalise_image(
            filename=safe_filename, media_type=media_type, content=content
        )

    def process(
        self,
        *,
        filename: str,
        media_type: str,
        content: bytes,
    ) -> ProcessedReport:
        """Return bounded original bytes, metadata, and extracted content."""
        safe_filename = self._safe_filename(filename)
        normalised_media_type = media_type.partition(";")[0].strip().lower()
        suffix = PurePath(safe_filename).suffix.lower()
        accepted_media_types = self._MEDIA_TYPES_BY_SUFFIX.get(suffix)
        if (
            accepted_media_types is None
            or normalised_media_type not in accepted_media_types
        ):
            raise UnsupportedReportTypeError(
                "filename extension and media type are not a supported pair"
            )
        if not content:
            raise ReportProcessingError("report is empty")
        if len(content) > self._max_bytes:
            raise ReportTooLargeError("report exceeds the byte limit")

        digest = hashlib.sha256(content).hexdigest()
        if suffix == ".pdf":
            if not content.startswith(b"%PDF-"):
                raise UnsupportedReportTypeError("PDF signature is missing")
            text, page_count, pages = self._extract_pdf(content)
            selected_media_type = AttachmentMediaType.PDF
        else:
            text = self._extract_utf8(content)
            page_count = None
            pages = ()
            selected_media_type = (
                AttachmentMediaType.MARKDOWN
                if suffix == ".md"
                else AttachmentMediaType.TEXT
            )

        return ProcessedReport(
            filename=safe_filename,
            media_type=selected_media_type,
            byte_size=len(content),
            original_bytes=bytes(content),
            extracted_text=text,
            sha256=digest,
            page_count=page_count,
            pages=pages,
        )

    @staticmethod
    def _safe_filename(filename: str) -> str:
        return sanitise_filename(filename)

    def _extract_utf8(self, content: bytes) -> str:
        try:
            decoded = content.decode("utf-8-sig", errors="strict")
        except UnicodeDecodeError as error:
            raise ReportProcessingError("text report is not valid UTF-8") from error
        return self._normalise_and_bound(decoded)

    def _extract_pdf(
        self,
        content: bytes,
    ) -> tuple[str, int, tuple[ExtractedPage, ...]]:
        try:
            reader = PdfReader(BytesIO(content), strict=True)
            if reader.is_encrypted:
                raise ReportProcessingError("encrypted PDFs are not supported")
            page_count = len(reader.pages)
            if page_count < 1:
                raise ReportProcessingError("PDF contains no pages")
            if page_count > self._max_pdf_pages:
                raise ReportTooLargeError("PDF exceeds the page limit")

            pages: list[ExtractedPage] = []
            total_characters = 0
            for page_number, page in enumerate(reader.pages, start=1):
                page_text = self._normalise_text(page.extract_text() or "")
                if not page_text:
                    continue
                total_characters += len(page_text)
                if total_characters > self._max_extracted_characters:
                    raise ReportTooLargeError(
                        "report exceeds the extracted-character limit"
                    )
                pages.append(ExtractedPage(page_number=page_number, text=page_text))
        except (ReportProcessingError, ReportTooLargeError):
            raise
        except Exception as error:
            raise ReportProcessingError("PDF could not be parsed") from error

        if not pages:
            raise ScannedPdfError("PDF contains no extractable text")
        text = "\n\n".join(page.text for page in pages)
        return text, page_count, tuple(pages)

    def _normalise_and_bound(self, text: str) -> str:
        normalised = self._normalise_text(text)
        if not normalised:
            raise ReportProcessingError("report contains no usable text")
        if len(normalised) > self._max_extracted_characters:
            raise ReportTooLargeError("report exceeds the extracted-character limit")
        return normalised

    @staticmethod
    def _normalise_text(text: str) -> str:
        return _normalise_text(text)


def processed_from_transcription(
    *,
    filename: str,
    image: "NormalisedImage",
    transcription: "Transcription",
    max_extracted_characters: int,
) -> ProcessedReport:
    """Store a normalised image with its transcription as its extracted text.

    An illegible image is refused rather than stored with blank text, because a
    file without text would give the analysis nothing to work from.
    """
    if not transcription.legible:
        raise AttachmentUnreadableError("image text could not be read")
    text = _normalise_text(transcription.text)
    if not text:
        raise AttachmentUnreadableError("image text could not be read")
    if len(text) > max_extracted_characters:
        raise ReportTooLargeError("report exceeds the extracted-character limit")
    return ProcessedReport(
        filename=sanitise_filename(filename),
        media_type=image.media_type,
        byte_size=len(image.data),
        original_bytes=image.data,
        extracted_text=text,
        sha256=hashlib.sha256(image.data).hexdigest(),
        transcribed=True,
    )


def _stored_report_bytes(report: StoredReport) -> int:
    return report_footprint(
        report.original_bytes,
        report.extracted_text,
        (page.text for page in report.pages),
    )


class InMemoryReportStore:
    """Retain bounded complete reports and enforce session ownership.

    With a ledger, each added report's original bytes, extracted text and page
    text count towards its session's size, and a deletion subtracts the same
    amount. Adding a report first makes room under the ledger's budget, and
    evicting a session removes all of its reports. Seeded reports are never
    counted.
    """

    def __init__(
        self,
        *,
        max_reports_per_session: int,
        id_factory: Callable[[], UUID] = uuid4,
        ledger: SessionMemoryLedger | None = None,
    ) -> None:
        if max_reports_per_session < 1:
            raise ValueError("max_reports_per_session must be at least 1")
        self._max_reports_per_session = max_reports_per_session
        self._id_factory = id_factory
        self._records: dict[UUID, StoredReport] = {}
        self._owners: dict[UUID, UUID] = {}
        self._session_file_ids: dict[UUID, list[UUID]] = defaultdict(list)
        self._lock = Lock()
        self._ledger = ledger
        if ledger is not None:
            ledger.bind_report_store(self._remove_session_reports)

    @property
    def max_reports_per_session(self) -> int:
        """Return the maximum retained reports for one session."""
        return self._max_reports_per_session

    @property
    def readiness_detail(self) -> str:
        """Describe the process-local store without exposing internal state."""
        return (
            f"retains up to {self.max_reports_per_session} complete reports per session"
        )

    async def open(self) -> None:
        """The process-local store has no loop-bound resources."""

    async def aclose(self) -> None:
        """The process-local store has nothing to release."""

    async def check(self) -> None:
        """The process-local store has no external dependency to check."""

    async def add(
        self, session_id: UUID, report: ProcessedReport
    ) -> AttachmentUploadResponse:
        """Allocate a globally unique file ID and retain the complete report."""
        if self._ledger is not None:
            with self._lock:
                self._check_capacity(session_id)
            # Extraction ran without a lock, so the session may have been
            # evicted meanwhile; storing now would leave unowned reports.
            if not self._ledger.is_tracked(session_id):
                raise SessionNotFoundError
            # Make room without this store's lock; eviction takes it.
            self._ledger.ensure_room(
                report_footprint(
                    report.original_bytes,
                    report.extracted_text,
                    (page.text for page in report.pages),
                ),
                current_session=session_id,
            )
        with self._lock:
            self._check_capacity(session_id)
            session_file_ids = self._session_file_ids[session_id]

            file_id: UUID | None = None
            for _ in range(100):
                candidate = self._id_factory()
                if candidate not in self._records:
                    file_id = candidate
                    break
            if file_id is None:
                raise RuntimeError("could not allocate a unique file ID")

            metadata = AttachmentUploadResponse(
                file_id=file_id,
                filename=report.filename,
                media_type=report.media_type,
                byte_size=report.byte_size,
                extracted_text_length=len(report.extracted_text),
                sha256=report.sha256,
                page_count=report.page_count,
                transcribed=report.transcribed,
            )
            stored = StoredReport(
                metadata=metadata,
                original_bytes=report.original_bytes,
                extracted_text=report.extracted_text,
                pages=report.pages,
            )
            self._records[file_id] = stored
            self._owners[file_id] = session_id
            session_file_ids.append(file_id)
            if self._ledger is not None:
                self._ledger.adjust(
                    session_id, report_delta=_stored_report_bytes(stored)
                )
            return metadata

    def _check_capacity(self, session_id: UUID) -> None:
        if len(self._session_file_ids.get(session_id, ())) >= (
            self._max_reports_per_session
        ):
            raise ReportCapacityError("session report capacity reached")

    def _remove_session_reports(self, session_id: UUID) -> int:
        """Drop every report a session owns and return how many there were."""
        with self._lock:
            file_ids = self._session_file_ids.pop(session_id, [])
            for file_id in file_ids:
                del self._records[file_id]
                del self._owners[file_id]
            return len(file_ids)

    async def list_for_session(
        self, session_id: UUID
    ) -> tuple[AttachmentUploadResponse, ...]:
        """List retained report metadata in upload order, without report text."""
        with self._lock:
            return tuple(
                self._records[file_id].metadata
                for file_id in self._session_file_ids.get(session_id, ())
            )

    async def delete(self, session_id: UUID, file_id: UUID) -> None:
        """Remove one owned report's original bytes, metadata, and extracted text."""
        with self._lock:
            if self._owners.get(file_id) != session_id:
                raise ReportNotFoundError from None
            removed = self._records.pop(file_id)
            del self._owners[file_id]
            if self._ledger is not None:
                self._ledger.adjust(
                    session_id, report_delta=-_stored_report_bytes(removed)
                )
            self._session_file_ids[session_id].remove(file_id)

    async def resolve(
        self,
        session_id: UUID,
        file_ids: Sequence[UUID],
    ) -> tuple[StoredReport, ...]:
        """Resolve reports only when every ID belongs to the requesting session."""
        with self._lock:
            resolved: list[StoredReport] = []
            for file_id in file_ids:
                if self._owners.get(file_id) != session_id:
                    raise ReportNotFoundError from None
                resolved.append(self._records[file_id])
            return tuple(resolved)

    async def touch(self, session_id: UUID) -> None:
        """Process-local reports have no idle expiry to renew."""
        del session_id

    async def resolve_available(self, session_id: UUID) -> tuple[StoredReport, ...]:
        """Process-local reports cannot lose their content independently."""
        with self._lock:
            return tuple(
                self._records[file_id]
                for file_id in self._session_file_ids.get(session_id, ())
            )

    async def purge(self, session_id: UUID) -> int:
        """Remove reports left by a session that no longer exists.

        Eviction removes a session's reports with it, so this normally finds
        nothing; it guards against reports outliving their session.
        """
        return self._remove_session_reports(session_id)

    def seed(
        self,
        session_id: UUID,
        reports: Sequence[StoredReport],
    ) -> None:
        """Insert reports with predetermined IDs; fail on any collision.

        Intended for deterministic startup seeding.  Not part of the
        ``ReportStore`` protocol.
        """
        with self._lock:
            for report in reports:
                if report.metadata.file_id in self._records:
                    raise ReportCapacityError(
                        f"file_id collision: {report.metadata.file_id} "
                        f"already exists in the report store"
                    )
            for report in reports:
                fid = report.metadata.file_id
                self._records[fid] = report
                self._owners[fid] = session_id
                self._session_file_ids[session_id].append(fid)


class _RedisReportLock(Protocol):
    """Subset of the redis.asyncio distributed lock used by the report store."""

    async def acquire(self) -> bool:
        """Acquire the configured lock within its blocking timeout."""
        ...

    async def release(self) -> None:
        """Release a lock owned by this client."""
        ...


class _RedisReportPipeline(Protocol):
    """Subset of a redis.asyncio MULTI/EXEC pipeline; commands buffer locally."""

    def zadd(self, name: str, mapping: Mapping[str, float]) -> object:
        """Queue a sorted-set score update."""
        ...

    def hset(self, name: str, key: str, value: str) -> object:
        """Queue one hash field write."""
        ...

    def hdel(self, name: str, *keys: str) -> object:
        """Queue removal of hash fields."""
        ...

    def zrem(self, name: str, *values: str) -> object:
        """Queue removal of sorted-set members."""
        ...

    def set(self, name: str, value: str, *, ex: int | None = None) -> object:
        """Queue one string write, with an expiry in seconds when given."""
        ...

    def expire(self, name: str, time: int) -> object:
        """Queue a TTL reset; Redis ignores it when the key does not exist."""
        ...

    def delete(self, *names: str) -> object:
        """Queue removal of the named keys."""
        ...

    async def execute(self) -> list[object]:
        """Apply every queued command atomically, or raise and apply none."""
        ...


class _RedisReportClient(RedisMemoryClient, Protocol):
    """Small redis.asyncio surface kept injectable for offline tests."""

    async def ping(self) -> bool:
        """Check connectivity to the Redis service."""
        ...

    async def get(self, name: str) -> str | bytes | None:
        """Return one serialized report index or report content value."""
        ...

    def pipeline(self, transaction: bool = True) -> _RedisReportPipeline:
        """Return a pipeline that wraps its commands in MULTI/EXEC."""
        ...

    def lock(
        self,
        name: str,
        *,
        timeout: float,
        blocking_timeout: float,
    ) -> _RedisReportLock:
        """Return a distributed lock for one session's reports."""
        ...

    async def aclose(self) -> None:
        """Close the client and its connection pool."""
        ...


_REPORT_PAYLOAD_VERSION = 2


class _StoredPagePayload(BaseModel):
    """One persisted PDF page; strict so booleans are not accepted as numbers."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    page_number: int = Field(ge=1)
    text: str = Field(min_length=1)


class _ReportIndexPayload(BaseModel):
    """Per-session report metadata in upload order, without any content."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[2]
    reports: tuple[AttachmentUploadResponse, ...]


class _ReportContentPayload(BaseModel):
    """One report's original bytes and extracted text, keyed by its file ID."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[2]
    file_id: UUID
    original_content_base64: str
    extracted_text: str = Field(min_length=1)
    pages: tuple[_StoredPagePayload, ...]


class RedisReportStore:
    """Persist report metadata and each report's content under separate keys.

    `<prefix>:reports:<session>:index` holds every report's public metadata in
    upload order and decides ownership. `<prefix>:report:<session>:<file>`
    holds one report's original bytes, extracted text and pages. Listing reads
    only the index, and resolving reads only the requested content keys, so a
    request never loads reports it does not use. Mutations hold a per-session
    distributed lock and write their keys in one MULTI/EXEC transaction.

    Every write of a session's report keys sets the idle TTL with `SET ... EX`
    and `touch` renews all of them together. Seeded demo reports are written
    without a TTL; callers do not touch read-only sessions.

    Redis calls and lock waits are awaited on the event loop. Only the JSON
    and base64 work on content values, which can reach several megabytes, runs
    in a worker thread. Content loads are bounded by `report_load_concurrency`
    so concurrent requests cannot hold unbounded report content in memory.
    A store built by `from_url` creates its loop-bound client in `open()` and
    closes it in `aclose()`; a client passed in is owned by the caller.
    """

    _PAYLOAD_VERSION = _REPORT_PAYLOAD_VERSION

    def __init__(
        self,
        client: _RedisReportClient | None = None,
        *,
        client_factory: Callable[[], _RedisReportClient] | None = None,
        max_reports_per_session: int,
        key_prefix: str = "agentic-eval-toyapp",
        lock_timeout_seconds: float = 1_800.0,
        lock_blocking_timeout_seconds: float = 10.0,
        report_load_concurrency: int = 4,
        idle_ttl_seconds: int = 2_592_000,
        memory_guard: RedisMemoryGuard | None = None,
        id_factory: Callable[[], UUID] = uuid4,
    ) -> None:
        if (client is None) == (client_factory is None):
            raise ValueError("provide exactly one of client or client_factory")
        if max_reports_per_session < 1:
            raise ValueError("max_reports_per_session must be at least 1")
        normalised_key_prefix = key_prefix.strip().rstrip(":")
        if not normalised_key_prefix:
            raise ValueError("key_prefix must not be blank")
        if lock_timeout_seconds <= 0:
            raise ValueError("lock_timeout_seconds must be positive")
        if lock_blocking_timeout_seconds < 0:
            raise ValueError("lock_blocking_timeout_seconds must not be negative")
        if report_load_concurrency < 1:
            raise ValueError("report_load_concurrency must be at least 1")
        if idle_ttl_seconds < 1:
            raise ValueError("idle_ttl_seconds must be at least 1")
        self._client = client
        self._client_factory = client_factory
        self._owns_client = False
        self._max_reports_per_session = max_reports_per_session
        self._key_prefix = normalised_key_prefix
        self._lock_timeout_seconds = lock_timeout_seconds
        self._lock_blocking_timeout_seconds = lock_blocking_timeout_seconds
        self._idle_ttl_seconds = idle_ttl_seconds
        self._memory_guard = memory_guard
        self._id_factory = id_factory
        # anyio's semaphore binds to an event loop on first use, so building it
        # here does not require a running loop.
        self._load_semaphore = anyio.Semaphore(report_load_concurrency)

    @classmethod
    def from_url(
        cls,
        url: str,
        *,
        max_reports_per_session: int,
        key_prefix: str = "agentic-eval-toyapp",
        socket_timeout_seconds: float = 5.0,
        lock_timeout_seconds: float = 1_800.0,
        lock_blocking_timeout_seconds: float = 10.0,
        report_load_concurrency: int = 4,
        idle_ttl_seconds: int = 2_592_000,
        memory_guard: RedisMemoryGuard | None = None,
    ) -> "RedisReportStore":
        """Describe a Redis client that `open()` creates on the running loop."""

        def build_client() -> _RedisReportClient:
            client = Redis.from_url(  # pyright: ignore[reportUnknownMemberType]
                url,
                decode_responses=True,
                socket_connect_timeout=socket_timeout_seconds,
                socket_timeout=socket_timeout_seconds,
            )
            return cast(_RedisReportClient, client)

        return cls(
            client_factory=build_client,
            max_reports_per_session=max_reports_per_session,
            key_prefix=key_prefix,
            lock_timeout_seconds=lock_timeout_seconds,
            lock_blocking_timeout_seconds=lock_blocking_timeout_seconds,
            report_load_concurrency=report_load_concurrency,
            idle_ttl_seconds=idle_ttl_seconds,
            memory_guard=memory_guard,
        )

    @property
    def max_reports_per_session(self) -> int:
        """Return the maximum retained reports for one session."""
        return self._max_reports_per_session

    @property
    def readiness_detail(self) -> str:
        """Describe Redis persistence without exposing its connection URL."""
        return (
            "Redis reachable; retains original and extracted content for up to "
            f"{self.max_reports_per_session} reports per session"
        )

    async def open(self) -> None:
        """Create the loop-bound client once; later calls change nothing."""
        if self._client is None and self._client_factory is not None:
            self._client = self._client_factory()
            self._owns_client = True

    async def aclose(self) -> None:
        """Close a client this store created; an injected client is left open."""
        client, self._client = self._client, None
        owned, self._owns_client = self._owns_client, False
        if client is not None and owned:
            try:
                await client.aclose()
            except RedisError as error:
                raise ReportStoreUnavailableError(
                    "Redis client could not be closed"
                ) from error

    def _require_client(self) -> _RedisReportClient:
        if self._client is None:
            raise ReportStoreUnavailableError(
                "Redis client is not open; run the application lifespan"
            )
        return self._client

    async def check(self) -> None:
        """Verify Redis connectivity without reading application data."""
        client = self._require_client()
        try:
            if not await client.ping():
                raise ReportStoreUnavailableError("Redis ping did not succeed")
        except RedisError as error:
            raise ReportStoreUnavailableError("Redis is unavailable") from error

    async def add(
        self, session_id: UUID, report: ProcessedReport
    ) -> AttachmentUploadResponse:
        """Persist one report's content and index entry in one transaction."""
        async with self._session_lock(session_id):
            index = await self._read_index(session_id)
            if len(index) >= self.max_reports_per_session:
                raise ReportCapacityError("session report capacity reached")
            existing_ids = {metadata.file_id for metadata in index}
            file_id: UUID | None = None
            for _ in range(100):
                candidate = self._id_factory()
                if candidate not in existing_ids:
                    file_id = candidate
                    break
            if file_id is None:
                raise RuntimeError("could not allocate a unique file ID")
            metadata = AttachmentUploadResponse(
                file_id=file_id,
                filename=report.filename,
                media_type=report.media_type,
                byte_size=report.byte_size,
                extracted_text_length=len(report.extracted_text),
                sha256=report.sha256,
                page_count=report.page_count,
                transcribed=report.transcribed,
            )
            stored = StoredReport(
                metadata=metadata,
                original_bytes=report.original_bytes,
                extracted_text=report.extracted_text,
                pages=report.pages,
            )
            content = await to_thread.run_sync(self._serialize_content, stored)
            updated_index = (*index, metadata)
            index_payload = self._serialize_index(updated_index)
            if self._memory_guard is not None:
                await self._memory_guard.ensure_room(
                    self._require_client(),
                    incoming_bytes=len(content)
                    + len(index_payload)
                    + KEY_OVERHEAD_BYTES,
                    current_session=session_id,
                )
            pipeline = self._require_client().pipeline(transaction=True)
            pipeline.set(
                self._content_key(session_id, file_id),
                content,
                ex=self._idle_ttl_seconds,
            )
            pipeline.set(
                self._index_key(session_id),
                index_payload,
                ex=self._idle_ttl_seconds,
            )
            self._track_size(pipeline, session_id, updated_index)
            await self._execute(pipeline)
            return metadata

    async def list_for_session(
        self, session_id: UUID
    ) -> tuple[AttachmentUploadResponse, ...]:
        """List report metadata from the index without loading any content."""
        return await self._read_index(session_id)

    async def delete(self, session_id: UUID, file_id: UUID) -> None:
        """Delete one report's content and index entry from its owning session."""
        async with self._session_lock(session_id):
            index = await self._read_index(session_id)
            retained = tuple(
                metadata for metadata in index if metadata.file_id != file_id
            )
            if len(retained) == len(index):
                raise ReportNotFoundError from None
            pipeline = self._require_client().pipeline(transaction=True)
            pipeline.delete(self._content_key(session_id, file_id))
            if retained:
                pipeline.set(
                    self._index_key(session_id),
                    self._serialize_index(retained),
                    ex=self._idle_ttl_seconds,
                )
            else:
                pipeline.delete(self._index_key(session_id))
            self._track_size(pipeline, session_id, retained)
            await self._execute(pipeline)

    async def resolve(
        self,
        session_id: UUID,
        file_ids: Sequence[UUID],
    ) -> tuple[StoredReport, ...]:
        """Load only the requested reports, after checking session ownership."""
        if not file_ids:
            return ()
        metadata_by_id = {
            metadata.file_id: metadata
            for metadata in await self._read_index(session_id)
        }
        if any(file_id not in metadata_by_id for file_id in file_ids):
            raise ReportNotFoundError from None
        loaded: dict[UUID, StoredReport] = {}
        for file_id in file_ids:
            if file_id not in loaded:
                report = await self._read_content(session_id, metadata_by_id[file_id])
                if report is None:
                    await self._prune(session_id, (file_id,))
                    raise ReportNotFoundError from None
                loaded[file_id] = report
        return tuple(loaded[file_id] for file_id in file_ids)

    async def resolve_available(self, session_id: UUID) -> tuple[StoredReport, ...]:
        """Load every report that still has content; prune the rest.

        Used by export: one report Redis already removed must not cost the
        user every other file in the session.
        """
        available: list[StoredReport] = []
        missing: list[UUID] = []
        for metadata in await self._read_index(session_id):
            report = await self._read_content(session_id, metadata)
            if report is None:
                missing.append(metadata.file_id)
            else:
                available.append(report)
        if missing:
            await self._prune(session_id, tuple(missing))
        return tuple(available)

    async def purge(self, session_id: UUID) -> int:
        """Delete the index, every listed content key, and the bookkeeping.

        Called when the session key is gone. A corrupt index cannot list its
        content keys; those keep their idle TTL and expire on their own.
        """
        try:
            index = await self._read_index(session_id)
        except ReportStoreUnavailableError:
            index = ()
        pipeline = self._require_client().pipeline(transaction=True)
        pipeline.delete(
            self._index_key(session_id),
            *(self._content_key(session_id, m.file_id) for m in index),
        )
        if self._memory_guard is not None:
            self._memory_guard.forget_session(pipeline, session_id)
        await self._execute(pipeline)
        return len(index)

    async def _prune(self, session_id: UUID, file_ids: tuple[UUID, ...]) -> None:
        """Drop index entries whose content Redis removed; treat them as deleted."""
        async with self._session_lock(session_id):
            index = await self._read_index(session_id)
            retained = tuple(m for m in index if m.file_id not in file_ids)
            if len(retained) == len(index):
                return
            pipeline = self._require_client().pipeline(transaction=True)
            if retained:
                pipeline.set(
                    self._index_key(session_id),
                    self._serialize_index(retained),
                    ex=self._idle_ttl_seconds,
                )
            else:
                pipeline.delete(self._index_key(session_id))
            self._track_size(pipeline, session_id, retained)
            await self._execute(pipeline)
        log_storage_event(
            event="report_pruned",
            session_id=str(session_id),
            reason="content_missing",
            bytes_freed=0,
            reports_removed=len(index) - len(retained),
        )

    async def touch(self, session_id: UUID) -> None:
        """Renew the idle TTL of the index and every content key in one EXEC.

        Only the small index is read. `EXPIRE` never creates a key, so a report
        removed concurrently is not resurrected; a concurrent `add` writes its
        own keys with the TTL.
        """
        index = await self._read_index(session_id)
        if not index:
            return
        pipeline = self._require_client().pipeline(transaction=True)
        pipeline.expire(self._index_key(session_id), self._idle_ttl_seconds)
        for metadata in index:
            pipeline.expire(
                self._content_key(session_id, metadata.file_id),
                self._idle_ttl_seconds,
            )
        await self._execute(pipeline)

    async def seed(
        self,
        session_id: UUID,
        reports: Sequence[StoredReport],
    ) -> None:
        """Write predetermined reports if no data exists for this session.

        Intended for deterministic startup seeding.  Not part of the
        ``ReportStore`` protocol.
        """
        if await self._read_index(session_id):
            raise ReportStoreUnavailableError(
                "report store already contains data for the demo session"
            )
        if not reports:
            return
        pipeline = self._require_client().pipeline(transaction=True)
        for report in reports:
            content = await to_thread.run_sync(self._serialize_content, report)
            pipeline.set(
                self._content_key(session_id, report.metadata.file_id), content
            )
        pipeline.set(
            self._index_key(session_id),
            self._serialize_index(tuple(report.metadata for report in reports)),
        )
        await self._execute(pipeline)

    def _track_size(
        self,
        pipeline: _RedisReportPipeline,
        session_id: UUID,
        index: tuple[AttachmentUploadResponse, ...],
    ) -> None:
        """Queue the session's estimated report size, or its removal when empty."""
        guard = self._memory_guard
        if guard is None:
            return
        if not index:
            guard.forget_reports(pipeline, session_id)
            return
        total = KEY_OVERHEAD_BYTES + len(self._serialize_index(index))
        total += sum(
            estimate_report_bytes(
                byte_size=metadata.byte_size,
                extracted_text_length=metadata.extracted_text_length,
                has_pages=metadata.media_type is AttachmentMediaType.PDF,
            )
            for metadata in index
        )
        guard.track(pipeline, session_id, reports_bytes=total)

    def _index_key(self, session_id: UUID) -> str:
        return f"{self._key_prefix}:reports:{session_id}:index"

    def _content_key(self, session_id: UUID, file_id: UUID) -> str:
        return f"{self._key_prefix}:report:{session_id}:{file_id}"

    def _lock_key(self, session_id: UUID) -> str:
        return f"{self._key_prefix}:reports:{session_id}:mutation-lock"

    async def _get(self, key: str) -> str | None:
        client = self._require_client()
        try:
            raw = await client.get(key)
        except RedisError as error:
            raise ReportStoreUnavailableError("Redis is unavailable") from error
        if isinstance(raw, bytes):
            try:
                return raw.decode("utf-8")
            except UnicodeDecodeError as error:
                raise ReportStoreUnavailableError(
                    "Redis contains invalid report data"
                ) from error
        return raw

    async def _read_index(
        self, session_id: UUID
    ) -> tuple[AttachmentUploadResponse, ...]:
        raw = await self._get(self._index_key(session_id))
        if raw is None:
            return ()
        # The index is metadata only, so it is parsed on the event loop.
        return self._deserialize_index(raw)

    async def _read_content(
        self, session_id: UUID, metadata: AttachmentUploadResponse
    ) -> StoredReport | None:
        """Load one report, or None when its content key no longer exists."""
        async with self._load_semaphore:
            raw = await self._get(self._content_key(session_id, metadata.file_id))
            if raw is None:
                return None
            return await to_thread.run_sync(self._deserialize_content, raw, metadata)

    @staticmethod
    async def _execute(pipeline: _RedisReportPipeline) -> None:
        try:
            await pipeline.execute()
        except RedisError as error:
            raise ReportStoreUnavailableError("Redis is unavailable") from error

    @asynccontextmanager
    async def _session_lock(self, session_id: UUID) -> AsyncGenerator[None, None]:
        client = self._require_client()
        try:
            lock = client.lock(
                self._lock_key(session_id),
                timeout=self._lock_timeout_seconds,
                blocking_timeout=self._lock_blocking_timeout_seconds,
            )
            acquired = await lock.acquire()
        except (LockError, RedisError) as error:
            raise ReportStoreUnavailableError("Redis locking is unavailable") from error
        if not acquired:
            raise ReportStoreBusyError
        try:
            yield
        finally:
            try:
                # Shielded so a cancelled request still frees the distributed lock.
                with anyio.CancelScope(shield=True):
                    await lock.release()
            except (LockError, RedisError) as error:
                raise ReportStoreUnavailableError(
                    "Redis report lock could not be released"
                ) from error

    def _serialize_index(self, reports: tuple[AttachmentUploadResponse, ...]) -> str:
        return _ReportIndexPayload(
            version=_REPORT_PAYLOAD_VERSION, reports=reports
        ).model_dump_json()

    def _deserialize_index(self, raw: str) -> tuple[AttachmentUploadResponse, ...]:
        try:
            payload = _ReportIndexPayload.model_validate_json(raw)
            if len(payload.reports) > self.max_reports_per_session:
                raise ValueError("report capacity exceeded in stored data")
            if len({metadata.file_id for metadata in payload.reports}) != len(
                payload.reports
            ):
                raise ValueError("duplicate stored file ID")
        except ValueError as error:
            raise ReportStoreUnavailableError(
                "Redis contains invalid report data"
            ) from error
        return payload.reports

    @staticmethod
    def _serialize_content(report: StoredReport) -> str:
        return _ReportContentPayload(
            version=_REPORT_PAYLOAD_VERSION,
            file_id=report.metadata.file_id,
            original_content_base64=base64.b64encode(report.original_bytes).decode(
                "ascii"
            ),
            extracted_text=report.extracted_text,
            pages=tuple(
                _StoredPagePayload(page_number=page.page_number, text=page.text)
                for page in report.pages
            ),
        ).model_dump_json()

    def _deserialize_content(
        self, raw: str, metadata: AttachmentUploadResponse
    ) -> StoredReport:
        try:
            payload = _ReportContentPayload.model_validate_json(raw)
            if payload.file_id != metadata.file_id:
                raise ValueError("stored content belongs to another file ID")
            original_bytes = base64.b64decode(
                payload.original_content_base64, validate=True
            )
            pages = tuple(
                ExtractedPage(page_number=page.page_number, text=page.text)
                for page in payload.pages
            )
            self._validate_stored_report(
                metadata=metadata,
                original_bytes=original_bytes,
                extracted_text=payload.extracted_text,
                pages=pages,
            )
        except (binascii.Error, ValueError) as error:
            raise ReportStoreUnavailableError(
                "Redis contains invalid report data"
            ) from error
        return StoredReport(
            metadata=metadata,
            original_bytes=original_bytes,
            extracted_text=payload.extracted_text,
            pages=pages,
        )

    @staticmethod
    def _validate_stored_report(
        *,
        metadata: AttachmentUploadResponse,
        original_bytes: bytes,
        extracted_text: str,
        pages: Sequence[ExtractedPage],
    ) -> None:
        if metadata.byte_size != len(original_bytes):
            raise ValueError("stored original content size does not match metadata")
        if metadata.sha256 != hashlib.sha256(original_bytes).hexdigest():
            raise ValueError("stored original content hash does not match metadata")
        if metadata.extracted_text_length != len(extracted_text):
            raise ValueError("stored extracted text length does not match metadata")
        if metadata.media_type is AttachmentMediaType.PDF:
            if not pages or metadata.page_count is None:
                raise ValueError("stored PDF pages are missing")
            if any(page.page_number > metadata.page_count for page in pages):
                raise ValueError("stored PDF page exceeds page count")
            if extracted_text != "\n\n".join(page.text for page in pages):
                raise ValueError("stored PDF text does not match its pages")
        elif pages:
            raise ValueError("stored non-PDF report contains pages")
        # The metadata model already ties `transcribed` to JPEG. This checks
        # that the stored bytes really are the JPEG the transcription came from.
        if metadata.transcribed and not original_bytes.startswith(b"\xff\xd8\xff"):
            raise ValueError("stored transcribed image is not a JPEG")
