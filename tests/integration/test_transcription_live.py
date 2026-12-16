"""Opt-in check that the real transcriber reads the gateway probe image."""

import pytest
from scripts.check_gateway_images import PROBE_MARKERS, render_probe_image

from agentic_eval_toyapp.backpressure import RateLimitedCompletionClient
from agentic_eval_toyapp.config import AppSettings
from agentic_eval_toyapp.images import normalise_image
from agentic_eval_toyapp.providers import OpenAICompatibleChatClient
from agentic_eval_toyapp.transcription import (
    OpenAIImageTranscriber,
    load_transcription_prompt,
)


@pytest.mark.anyio
@pytest.mark.model_live
async def test_live_transcription_reads_probe_image() -> None:
    """The full upload path, from PNG to normalised JPEG to text, finds both markers."""
    settings = AppSettings()
    api_key, base_url = settings.require_openai_configuration()
    client = RateLimitedCompletionClient(
        OpenAICompatibleChatClient(
            api_key=api_key,
            base_url=base_url,
            timeout_seconds=settings.generation_timeout_seconds,
        ),
        max_requests_per_minute=settings.llm_max_requests_per_minute,
        max_concurrent_calls=settings.llm_max_concurrent_calls,
    )
    transcriber = OpenAIImageTranscriber(
        model=settings.generation_model,
        revision=settings.generation_model_revision,
        max_tokens=settings.transcription_max_output_tokens,
        client=client,
        prompt=load_transcription_prompt(),
    )
    image = normalise_image(
        filename="probe.png",
        media_type="image/png",
        content=render_probe_image(image_format="PNG"),
    )

    transcription = await transcriber.transcribe(image, filename="probe.png")

    assert transcription.legible
    for marker in PROBE_MARKERS:
        assert marker in transcription.text
