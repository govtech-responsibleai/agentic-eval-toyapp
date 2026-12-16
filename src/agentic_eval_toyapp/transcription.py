"""Turn one uploaded image into text with a single model call, and trace it."""

from collections.abc import Generator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol, Self
from uuid import UUID

from langfuse import Langfuse, propagate_attributes
from pydantic import ValidationError, model_validator

from agentic_eval_toyapp.diagnostics import log_provider_failure
from agentic_eval_toyapp.images import NormalisedImage
from agentic_eval_toyapp.models import ApiModel
from agentic_eval_toyapp.providers import (
    GenerationProviderError,
    ImageCompletionClient,
    InvalidGenerationActionError,
)

DEFAULT_TRANSCRIPTION_PROMPT_PATH = (
    Path(__file__).parent / "prompts" / "transcription.md"
)
TRANSCRIPTION_OBSERVATION_NAME = "transcribe-attachment"

# The schema the gateway check in decision record 0003 confirmed: strict
# structured output with exactly these two fields, sent alongside an image.
TRANSCRIPTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "legible": {"type": "boolean"},
        "text": {"type": "string"},
    },
    "required": ["legible", "text"],
    "additionalProperties": False,
}

# The filename is deliberately left out of the instruction. It is chosen by
# the uploader, so it is one more place to hide instructions for the model.
_INSTRUCTION = "Transcribe the document in this image."


class Transcription(ApiModel):
    """The model's reading of one image."""

    legible: bool
    text: str

    @model_validator(mode="after")
    def validate_legible_text(self) -> Self:
        """A legible image must yield some text, or it is not really legible."""
        if self.legible and not self.text.strip():
            raise ValueError("a legible transcription requires text")
        return self


def load_transcription_prompt(
    path: Path = DEFAULT_TRANSCRIPTION_PROMPT_PATH,
) -> str:
    """Load the fixed transcription instructions, or fail loudly."""
    try:
        prompt = path.read_text(encoding="utf-8").strip()
    except OSError as error:
        raise ValueError("could not read transcription prompt") from error
    if not prompt:
        raise ValueError("transcription prompt must not be blank")
    return prompt


class ImageTranscriber(Protocol):
    """Transcribe one normalised image into text."""

    @property
    def model_id(self) -> str:
        """Return the model or fixture that reads the images."""
        ...

    async def transcribe(
        self, image: NormalisedImage, *, filename: str
    ) -> Transcription:
        """Return the image's text, or raise ``GenerationProviderError``."""
        ...


class OpenAIImageTranscriber:
    """Transcribe images through the shared OpenAI-compatible client."""

    def __init__(
        self,
        *,
        model: str,
        revision: str,
        max_tokens: int,
        client: ImageCompletionClient,
        prompt: str,
    ) -> None:
        if not model.strip() or not revision.strip():
            raise ValueError("model and revision must not be blank")
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if not prompt.strip():
            raise ValueError("prompt must not be blank")
        self._model_id = model.strip()
        self._revision = revision.strip()
        self._max_tokens = max_tokens
        self._client = client
        self._prompt = prompt

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def revision(self) -> str:
        return self._revision

    async def transcribe(
        self, image: NormalisedImage, *, filename: str
    ) -> Transcription:
        """Make one model call and validate its reply against the schema."""
        del filename
        started_at = perf_counter()
        try:
            completion = await self._client.create_from_image(
                model=self._model_id,
                system_prompt=self._prompt,
                instruction=_INSTRUCTION,
                image_data_url=image.data_url(),
                response_schema=TRANSCRIPTION_SCHEMA,
                observation_name=TRANSCRIPTION_OBSERVATION_NAME,
                # Copying text has one right answer, so sampling is turned off.
                temperature=0.0,
                max_tokens=self._max_tokens,
            )
        except GenerationProviderError as error:
            self._log_failure(error, started_at=started_at, code=error.code)
            raise
        except Exception as error:
            self._log_failure(error, started_at=started_at)
            raise GenerationProviderError("live model request failed") from error
        try:
            return Transcription.model_validate_json(completion.content)
        except ValidationError as error:
            invalid = InvalidGenerationActionError(
                "live model returned an invalid transcription",
                code="invalid_schema",
                completion=completion.diagnostics,
            )
            self._log_failure(error, started_at=started_at, code="invalid_schema")
            raise invalid from error

    def _log_failure(
        self, error: Exception, *, started_at: float, code: str | None = None
    ) -> None:
        log_provider_failure(
            agent="transcription",
            model=self._model_id,
            attempt=1,
            max_tokens=self._max_tokens,
            started_at=started_at,
            error=error,
            code=code,
        )


class ScriptedImageTranscriber:
    """Return or raise a fixed sequence of outcomes for offline tests."""

    def __init__(
        self,
        results: Sequence[Transcription | Exception],
        *,
        model_id: str = "scripted-transcription-fixture",
    ) -> None:
        self._results = tuple(results)
        self._model_id = model_id
        self._position = 0
        self._filenames: list[str] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def filenames(self) -> tuple[str, ...]:
        """Return the filename of every image the transcriber was asked to read."""
        return tuple(self._filenames)

    async def transcribe(
        self, image: NormalisedImage, *, filename: str
    ) -> Transcription:
        del image
        self._filenames.append(filename)
        if self._position >= len(self._results):
            raise GenerationProviderError(
                "scripted transcription sequence is exhausted"
            )
        result = self._results[self._position]
        self._position += 1
        if isinstance(result, Exception):
            raise result
        return result


class DeterministicImageTranscriber:
    """Return fixed text without a model, for deterministic mode."""

    @property
    def model_id(self) -> str:
        return "deterministic-transcriber"

    async def transcribe(
        self, image: NormalisedImage, *, filename: str
    ) -> Transcription:
        del image
        return Transcription(
            legible=True, text=f"Deterministic transcription of {filename}."
        )


class TranscriptionTrace(Protocol):
    """The outcome of one traced transcription."""

    def complete(self, t: Transcription) -> None:
        """Record the transcription as the trace output."""
        ...

    def fail(self, code: str) -> None:
        """Record a public error code as the trace outcome."""
        ...


class TranscriptionTraceRecorder(Protocol):
    """Open one trace around each transcription call."""

    def start(
        self, session_id: UUID, filename: str
    ) -> AbstractContextManager[TranscriptionTrace]:
        """Open the trace; the model call made inside it is recorded beneath it."""
        ...


class _NoOpTranscriptionTrace:
    def complete(self, t: Transcription) -> None:
        del t

    def fail(self, code: str) -> None:
        del code


class NoOpTranscriptionTraceRecorder:
    """Record nothing; used whenever Langfuse tracing is off."""

    @contextmanager
    def start(self, session_id: UUID, filename: str) -> Generator[TranscriptionTrace]:
        del session_id, filename
        yield _NoOpTranscriptionTrace()


class _LangfuseTranscriptionTrace:
    def __init__(self, observation: Any) -> None:
        self._observation = observation

    def complete(self, t: Transcription) -> None:
        self._observation.update(output=t.model_dump(mode="json"))

    def fail(self, code: str) -> None:
        self._observation.update(
            output={"error_code": code}, level="ERROR", status_message=code
        )


class LangfuseTranscriptionTraceRecorder:
    """Emit one `transcribe-attachment` trace per image, in the upload's session.

    The trace is not flushed per upload, because flushing is a blocking network
    call and this context manager runs on the event loop. The SDK's background
    exporter sends it within seconds, and `shutdown` sends anything left.
    """

    def __init__(
        self,
        *,
        client: Langfuse | None = None,
        public_key: str,
        secret_key: str,
        base_url: str,
        environment: str,
        release: str,
        base_metadata: Mapping[str, str],
    ) -> None:
        # The SDK shares one exporter per public key, so this client and the
        # coordinator's client send through the same queue.
        self._client = client or Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            base_url=base_url,
            environment=environment,
            release=release,
        )
        self._release = release
        self._base_metadata = dict(base_metadata)

    @contextmanager
    def start(self, session_id: UUID, filename: str) -> Generator[TranscriptionTrace]:
        # The session ID is attached the same way as for chat turns, so the
        # image and its transcription appear in the same Langfuse session.
        with (
            propagate_attributes(
                session_id=str(session_id),
                trace_name=TRANSCRIPTION_OBSERVATION_NAME,
                metadata=self._base_metadata,
                version=self._release,
                tags=["agentic-eval-toyapp", "transcription"],
            ),
            self._client.start_as_current_observation(
                name=TRANSCRIPTION_OBSERVATION_NAME,
                as_type="span",
                input={"filename": filename},
            ) as root,
        ):
            try:
                yield _LangfuseTranscriptionTrace(root)
            except Exception:
                root.update(
                    level="ERROR", status_message="unhandled_transcription_error"
                )
                raise

    def shutdown(self) -> None:
        """Send any queued observations before the process exits."""
        self._client.shutdown()
