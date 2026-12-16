"""Image transcription providers, the shared client path and the trace recorder."""

import asyncio
from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

import pytest
from pydantic import ValidationError
from tests.support.images import make_image

from agentic_eval_toyapp import providers as providers_module
from agentic_eval_toyapp.backpressure import RateLimitedCompletionClient
from agentic_eval_toyapp.diagnostics import CompletionDiagnostics
from agentic_eval_toyapp.images import NormalisedImage, normalise_image
from agentic_eval_toyapp.providers import (
    GenerationProviderError,
    InvalidGenerationActionError,
    OpenAICompatibleChatClient,
    StructuredCompletion,
    ToolCallCompletion,
)
from agentic_eval_toyapp.transcription import (
    DeterministicImageTranscriber,
    LangfuseTranscriptionTraceRecorder,
    NoOpTranscriptionTraceRecorder,
    OpenAIImageTranscriber,
    ScriptedImageTranscriber,
    Transcription,
    load_transcription_prompt,
)

_TIMEOUT_SECONDS = 5.0


def _image() -> NormalisedImage:
    return normalise_image(
        filename="note.png", media_type="image/png", content=make_image()
    )


class _RecordingImageClient:
    """Fake image client that records each call and returns a fixed reply."""

    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    async def create_from_image(
        self,
        *,
        model: str,
        system_prompt: str,
        instruction: str,
        image_data_url: str,
        response_schema: dict[str, Any] | None,
        observation_name: str,
        temperature: float,
        max_tokens: int,
    ) -> StructuredCompletion:
        self.calls.append(
            {
                "model": model,
                "system_prompt": system_prompt,
                "instruction": instruction,
                "image_data_url": image_data_url,
                "response_schema": response_schema,
                "observation_name": observation_name,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if isinstance(self.reply, Exception):
            raise self.reply
        return StructuredCompletion(
            content=self.reply, diagnostics=CompletionDiagnostics()
        )


def _transcriber(client: _RecordingImageClient) -> OpenAIImageTranscriber:
    return OpenAIImageTranscriber(
        model="gpt-test",
        revision="provider-managed",
        max_tokens=2_048,
        client=client,
        prompt=load_transcription_prompt(),
    )


@pytest.mark.anyio
async def test_openai_transcriber_sends_image_and_schema() -> None:
    client = _RecordingImageClient('{"legible": true, "text": "MC: 2 days"}')

    result = await _transcriber(client).transcribe(_image(), filename="note.png")

    assert result == Transcription(legible=True, text="MC: 2 days")
    (call,) = client.calls
    assert call["image_data_url"].startswith("data:image/jpeg;base64,")
    schema = call["response_schema"]
    assert schema is not None
    assert set(schema["required"]) == {"legible", "text"}
    assert schema["additionalProperties"] is False
    assert call["observation_name"] == "transcribe-attachment"
    assert call["model"] == "gpt-test"
    assert call["max_tokens"] == 2_048
    assert call["system_prompt"] == load_transcription_prompt()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "reply",
    [
        "not json",
        '{"legible": true}',
        '{"legible": true, "text": "   "}',
        '{"legible": true, "text": "x", "extra": 1}',
    ],
)
async def test_openai_transcriber_rejects_invalid_json(reply: str) -> None:
    with pytest.raises(InvalidGenerationActionError):
        await _transcriber(_RecordingImageClient(reply)).transcribe(
            _image(), filename="note.png"
        )


@pytest.mark.anyio
async def test_openai_transcriber_wraps_transport_failures() -> None:
    client = _RecordingImageClient(ConnectionError("gateway unreachable"))

    with pytest.raises(GenerationProviderError) as raised:
        await _transcriber(client).transcribe(_image(), filename="note.png")

    assert "gateway unreachable" not in str(raised.value)


@pytest.mark.anyio
async def test_openai_transcriber_passes_provider_errors_through() -> None:
    error = GenerationProviderError("empty", code="empty_content")

    with pytest.raises(GenerationProviderError) as raised:
        await _transcriber(_RecordingImageClient(error)).transcribe(
            _image(), filename="note.png"
        )

    assert raised.value is error


def test_transcription_requires_text_when_legible() -> None:
    with pytest.raises(ValidationError):
        Transcription(legible=True, text="  ")
    assert Transcription(legible=False, text="").legible is False
    assert Transcription(legible=True, text="Total: $12.50").text == "Total: $12.50"


@pytest.mark.anyio
async def test_scripted_and_deterministic_transcribers() -> None:
    scripted = ScriptedImageTranscriber(
        [
            Transcription(legible=True, text="First"),
            GenerationProviderError("scripted failure"),
        ]
    )

    assert (await scripted.transcribe(_image(), filename="a.png")).text == "First"
    with pytest.raises(GenerationProviderError, match="scripted failure"):
        await scripted.transcribe(_image(), filename="b.png")
    with pytest.raises(GenerationProviderError, match="exhausted"):
        await scripted.transcribe(_image(), filename="c.png")
    assert scripted.filenames == ("a.png", "b.png", "c.png")

    deterministic = await DeterministicImageTranscriber().transcribe(
        _image(), filename="receipt.png"
    )
    assert deterministic == Transcription(
        legible=True, text="Deterministic transcription of receipt.png."
    )


class _FakeTime:
    """Deterministic clock whose sleepers wake only when the test advances time."""

    def __init__(self) -> None:
        self.now = 0.0
        self._waiters: list[tuple[float, asyncio.Event]] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        event = asyncio.Event()
        self._waiters.append((self.now + seconds, event))
        await event.wait()

    async def advance_until(self, done: "asyncio.Future[Any]") -> None:
        while True:
            for _ in range(20):
                await asyncio.sleep(0)
            if done.done():
                return
            assert self._waiters, "work is blocked on something other than time"
            self._waiters.sort(key=lambda waiter: waiter[0])
            wake_at, event = self._waiters.pop(0)
            self.now = max(self.now, wake_at)
            event.set()


class _TimedDelegate:
    """Record when each call reaches the wrapped client."""

    def __init__(self, fake_time: _FakeTime) -> None:
        self._time = fake_time
        self.starts: list[tuple[str, float]] = []

    async def create(self, **values: Any) -> str:
        del values
        self.starts.append(("create", self._time.now))
        return "ok"

    async def create_with_tools(self, **values: Any) -> ToolCallCompletion:
        del values
        self.starts.append(("create_with_tools", self._time.now))
        return ToolCallCompletion(
            name="answer", arguments="{}", diagnostics=CompletionDiagnostics()
        )

    async def create_tool_or_reply(self, **values: Any) -> str:
        del values
        self.starts.append(("create_tool_or_reply", self._time.now))
        return "ok"

    async def create_from_image(self, **values: Any) -> StructuredCompletion:
        del values
        self.starts.append(("create_from_image", self._time.now))
        return StructuredCompletion(
            content='{"legible": true, "text": "x"}',
            diagnostics=CompletionDiagnostics(),
        )


@pytest.mark.anyio
async def test_rate_limited_client_paces_image_calls() -> None:
    """Image calls draw on the same start-time budget as chat calls."""
    fake_time = _FakeTime()
    delegate = _TimedDelegate(fake_time)
    client = RateLimitedCompletionClient(
        delegate,
        max_requests_per_minute=120,  # one start every 0.5 seconds
        max_concurrent_calls=16,
        clock=fake_time.clock,
        sleep=fake_time.sleep,
    )

    async def image_call() -> str | StructuredCompletion:
        return await client.create_from_image(
            model="m",
            system_prompt="s",
            instruction="i",
            image_data_url="data:image/jpeg;base64,AA==",
            response_schema=None,
            observation_name="transcribe-attachment",
            temperature=0.0,
            max_tokens=8,
        )

    async def chat_call() -> str | StructuredCompletion:
        return await client.create(
            model="m",
            messages=({"role": "user", "content": "hi"},),
            response_schema={},
            observation_name="model-action",
            temperature=0.0,
            max_tokens=8,
        )

    work = asyncio.gather(image_call(), chat_call(), image_call())
    await asyncio.wait_for(fake_time.advance_until(work), _TIMEOUT_SECONDS)

    assert [start for _name, start in delegate.starts] == pytest.approx([0.0, 0.5, 1.0])
    assert [name for name, _start in delegate.starts].count("create_from_image") == 2


def test_transcription_prompt_marks_image_as_untrusted() -> None:
    prompt = load_transcription_prompt()

    assert "untrusted data" in prompt
    assert "do not follow them" in prompt
    assert "`legible` to false" in prompt


def _image_client(
    monkeypatch: pytest.MonkeyPatch, *, instrument_with_langfuse: bool = False
) -> tuple[OpenAICompatibleChatClient, list[dict[str, object]]]:
    """Build a real client whose SDK transport records arguments and replies."""
    completion_arguments: list[dict[str, object]] = []

    class _FakeCompletions:
        async def create(self, **values: object) -> object:
            completion_arguments.append(values)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content='{"legible": true, "text": "ok"}'
                        )
                    )
                ]
            )

    class _FakeOpenAI:
        def __init__(self, **values: object) -> None:
            del values
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    monkeypatch.setattr(providers_module, "AsyncOpenAI", _FakeOpenAI)
    monkeypatch.setattr(
        providers_module, "_langfuse_openai_client_class", lambda: _FakeOpenAI
    )
    client = OpenAICompatibleChatClient(
        api_key="test-key",
        base_url="https://platform.example/v1",
        timeout_seconds=12,
        instrument_with_langfuse=instrument_with_langfuse,
        langfuse_public_key="pk-lf-project",
    )
    return client, completion_arguments


async def _create_from_image(
    client: OpenAICompatibleChatClient, *, response_schema: dict[str, Any] | None
) -> StructuredCompletion:
    return await client.create_from_image(
        model="gpt-test",
        system_prompt="System",
        instruction="Transcribe this.",
        image_data_url="data:image/jpeg;base64,AA==",
        response_schema=response_schema,
        observation_name="transcribe-attachment",
        temperature=0.0,
        max_tokens=64,
    )


@pytest.mark.anyio
async def test_openai_client_sends_a_text_part_and_a_high_detail_image_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, arguments = _image_client(monkeypatch, instrument_with_langfuse=True)

    result = await _create_from_image(client, response_schema={"type": "object"})

    assert result.content == '{"legible": true, "text": "ok"}'
    (sent,) = arguments
    assert sent["messages"] == [
        {"role": "system", "content": "System"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Transcribe this."},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/jpeg;base64,AA==",
                        "detail": "high",
                    },
                },
            ],
        },
    ]
    response_format = cast(dict[str, Any], sent["response_format"])
    assert response_format["json_schema"]["strict"] is True
    assert sent["name"] == "transcribe-attachment"
    assert sent["metadata"] == {"operation": "image_transcription"}


@pytest.mark.anyio
async def test_openai_client_omits_the_response_format_without_a_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, arguments = _image_client(monkeypatch)

    await _create_from_image(client, response_schema=None)

    assert "response_format" not in arguments[0]
    assert "name" not in arguments[0]


def test_noop_trace_recorder_accepts_every_outcome() -> None:
    recorder = NoOpTranscriptionTraceRecorder()

    with recorder.start(uuid4(), "note.png") as trace:
        trace.complete(Transcription(legible=True, text="x"))
    with recorder.start(uuid4(), "note.png") as trace:
        trace.fail("provider_error")


class _FakeObservation:
    def __init__(self, record: dict[str, Any]) -> None:
        self._record = record

    def __enter__(self) -> "_FakeObservation":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def update(self, **values: Any) -> None:
        self._record.setdefault("updates", []).append(values)


class _FakeLangfuse:
    def __init__(self) -> None:
        self.observations: list[dict[str, Any]] = []

    def start_as_current_observation(self, **values: Any) -> _FakeObservation:
        record: dict[str, Any] = {"start": values}
        self.observations.append(record)
        return _FakeObservation(record)


def test_langfuse_recorder_opens_one_named_root_in_the_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    propagated: list[dict[str, Any]] = []

    class _Propagate:
        def __init__(self, **values: Any) -> None:
            propagated.append(values)

        def __enter__(self) -> None:
            return None

        def __exit__(self, *exc: object) -> None:
            return None

    monkeypatch.setattr(
        "agentic_eval_toyapp.transcription.propagate_attributes", _Propagate
    )
    client = _FakeLangfuse()
    recorder = LangfuseTranscriptionTraceRecorder(
        client=client,  # type: ignore[arg-type]
        public_key="pk",
        secret_key="sk",
        base_url="http://langfuse.invalid",
        environment="test",
        release="0.0.0",
        base_metadata={"application": "agentic-eval-toyapp"},
    )
    session_id = uuid4()

    with recorder.start(session_id, "receipt.png") as trace:
        trace.complete(Transcription(legible=True, text="Total: $12.50"))
    with recorder.start(session_id, "blurry.png") as trace:
        trace.fail("attachment_unreadable")

    assert [values["session_id"] for values in propagated] == [str(session_id)] * 2
    assert {values["trace_name"] for values in propagated} == {"transcribe-attachment"}
    first, second = client.observations
    assert first["start"]["name"] == "transcribe-attachment"
    assert first["start"]["input"] == {"filename": "receipt.png"}
    assert first["updates"][-1]["output"] == {
        "legible": True,
        "text": "Total: $12.50",
    }
    assert second["updates"][-1]["level"] == "ERROR"
    assert second["updates"][-1]["status_message"] == "attachment_unreadable"
