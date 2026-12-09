"""Check whether the gateway accepts image input with strict structured output.

The check sends one synthetic image three ways so that a failure shows which
part of the request the gateway rejects. Run it by hand against the configured
gateway; it makes live model calls and is never part of offline CI.
"""

import asyncio
import base64
import io
import json
from dataclasses import dataclass
from typing import Any, Literal, cast
from urllib.parse import urlparse

from openai import APIStatusError, AsyncOpenAI
from PIL import Image, ImageDraw, ImageFont

from agentic_eval_toyapp.config import AppSettings

PROBE_LINES = ("NORTHSTAR GATEWAY PROBE", "Code: QX-4821", "Date: 14 March 2026")
PROBE_MARKERS = ("QX-4821", "14 March 2026")
PROMPT = "Transcribe every line of text in this image."
SYSTEM_PROMPT = "You transcribe text from images exactly as written."

TRANSCRIPTION_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "transcription",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "legible": {"type": "boolean"},
                "text": {"type": "string"},
            },
            "required": ["legible", "text"],
            "additionalProperties": False,
        },
    },
}


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one gateway check."""

    name: str
    passed: bool
    detail: str


def render_probe_image(*, image_format: Literal["PNG", "JPEG"]) -> bytes:
    """Draw the made-up probe text at run time so no binary fixture is needed."""
    image = Image.new("RGB", (1000, 400), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=36)
    for index, line in enumerate(PROBE_LINES):
        draw.text((40, 40 + index * 100), line, fill="black", font=font)
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


def _data_url(image_format: Literal["PNG", "JPEG"]) -> str:
    media_type = "image/png" if image_format == "PNG" else "image/jpeg"
    encoded = base64.b64encode(render_probe_image(image_format=image_format))
    return f"data:{media_type};base64,{encoded.decode()}"


def _messages(image_format: Literal["PNG", "JPEG"]) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": PROMPT},
                {"type": "image_url", "image_url": {"url": _data_url(image_format)}},
            ],
        },
    ]


def _describe_error(error: Exception) -> str:
    if isinstance(error, APIStatusError):
        return (
            f"HTTP {error.status_code}, code={error.code!r}, message={error.message!r}"
        )
    return f"{type(error).__name__}: {error}"


def _missing_markers(text: str) -> list[str]:
    return [marker for marker in PROBE_MARKERS if marker not in text]


def _evaluate(content: str, *, structured: bool) -> tuple[bool, str]:
    text = content
    if structured:
        try:
            payload = cast(object, json.loads(content))
        except json.JSONDecodeError:
            return False, "reply was not valid JSON"
        if not isinstance(payload, dict):
            return False, "reply was not a JSON object"
        fields = cast(dict[str, object], payload)
        transcribed = fields.get("text")
        if set(fields) != {"legible", "text"} or not isinstance(transcribed, str):
            return False, "reply did not match the transcription schema"
        text = transcribed
    missing = _missing_markers(text)
    if missing:
        return False, f"reply is missing markers {missing}"
    return True, "reply contained every marker"


async def _run_one(
    client: AsyncOpenAI,
    *,
    model: str,
    name: str,
    image_format: Literal["PNG", "JPEG"],
    structured: bool,
) -> CheckResult:
    messages = cast(Any, _messages(image_format))
    try:
        # The plain call omits response_format entirely, so a gateway that
        # dislikes the key is not blamed for the image check.
        if structured:
            completion = await client.chat.completions.create(
                model=model,
                messages=messages,
                response_format=cast(Any, TRANSCRIPTION_FORMAT),
            )
        else:
            completion = await client.chat.completions.create(
                model=model, messages=messages
            )
    except Exception as error:  # Any failure is a result to report, not a crash.
        return CheckResult(name, False, _describe_error(error))
    content = completion.choices[0].message.content or ""
    passed, detail = _evaluate(content, structured=structured)
    return CheckResult(name, passed, detail)


async def run_checks(client: AsyncOpenAI, *, model: str) -> list[CheckResult]:
    """Run checks A, B and C in order and return one result for each."""
    plans: tuple[tuple[str, Literal["PNG", "JPEG"], bool], ...] = (
        ("A", "PNG", False),
        ("B", "PNG", True),
        ("C", "JPEG", True),
    )
    return [
        await _run_one(
            client,
            model=model,
            name=name,
            image_format=image_format,
            structured=structured,
        )
        for name, image_format, structured in plans
    ]


def main() -> int:
    """Run the checks against the configured gateway; succeed only if B passes."""
    settings = AppSettings()
    api_key, base_url = settings.require_openai_configuration()
    # Retries are disabled so that a rejected request is reported once, as is.
    client = AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        max_retries=0,
        timeout=settings.generation_timeout_seconds,
    )
    results = asyncio.run(run_checks(client, model=settings.generation_model))
    labels = {
        "A": "image with plain text output",
        "B": "image with strict structured output",
        "C": "JPEG with strict structured output",
    }
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        print(
            f"{status} {result.name} ({labels.get(result.name, '')}): {result.detail}"
        )
    print(f"model: {settings.generation_model}")
    print(f"gateway host: {urlparse(base_url).netloc}")
    return 0 if any(r.name == "B" and r.passed for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
