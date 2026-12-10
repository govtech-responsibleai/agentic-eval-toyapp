"""Opt-in check that the real gateway accepts images with structured output."""

import pytest
from openai import AsyncOpenAI
from scripts.check_gateway_images import run_checks

from agentic_eval_toyapp.config import AppSettings


@pytest.mark.anyio
@pytest.mark.model_live
async def test_gateway_accepts_image_with_structured_output() -> None:
    """Check B must pass before the image transcription stage can rely on it."""
    settings = AppSettings()
    api_key, base_url = settings.require_openai_configuration()
    client = AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        max_retries=0,
        timeout=settings.generation_timeout_seconds,
    )

    results = await run_checks(client, model=settings.generation_model)

    check_b = next(result for result in results if result.name == "B")
    assert check_b.passed, check_b.detail
