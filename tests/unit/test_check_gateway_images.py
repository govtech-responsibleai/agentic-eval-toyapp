"""Offline tests for the gateway image check script."""

import io
import json
from types import SimpleNamespace
from typing import Any, cast

import pytest
from openai import AsyncOpenAI
from PIL import Image
from scripts import check_gateway_images
from scripts.check_gateway_images import (
    PROBE_MARKERS,
    CheckResult,
    render_probe_image,
    run_checks,
)

ALL_MARKERS = " ".join(PROBE_MARKERS)


def _completion(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


class _FakeCompletions:
    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return _completion(self.replies[len(self.calls) - 1])


class _FakeClient:
    def __init__(self, replies: list[str]) -> None:
        self.completions = _FakeCompletions(replies)
        self.chat = SimpleNamespace(completions=self.completions)


def _structured(text: str) -> str:
    return json.dumps({"legible": True, "text": text})


def test_probe_image_is_valid_png_and_jpeg() -> None:
    for image_format in ("PNG", "JPEG"):
        data = render_probe_image(image_format=image_format)  # type: ignore[arg-type]
        with Image.open(io.BytesIO(data)) as image:
            assert image.format == image_format
            assert image.size == (1000, 400)


@pytest.mark.anyio
async def test_run_checks_reports_each_check() -> None:
    fake = _FakeClient([ALL_MARKERS, _structured(ALL_MARKERS), _structured("nope")])

    results = await run_checks(cast(AsyncOpenAI, fake), model="test-model")

    assert [result.name for result in results] == ["A", "B", "C"]
    assert [result.passed for result in results] == [True, True, False]
    a_call, b_call, c_call = fake.completions.calls
    assert "response_format" not in a_call
    assert b_call["response_format"]["type"] == "json_schema"
    assert b_call["response_format"]["json_schema"]["strict"] is True
    assert "response_format" in c_call
    assert b_call["model"] == "test-model"
    url = b_call["messages"][1]["content"][1]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert c_call["messages"][1]["content"][1]["image_url"]["url"].startswith(
        "data:image/jpeg;base64,"
    )


@pytest.mark.anyio
async def test_run_checks_records_a_failed_call_without_raising() -> None:
    class _Boom:
        async def create(self, **_: Any) -> None:
            raise RuntimeError("gateway said no")

    fake = SimpleNamespace(chat=SimpleNamespace(completions=_Boom()))

    results = await run_checks(cast(AsyncOpenAI, fake), model="m")

    assert [result.passed for result in results] == [False, False, False]
    assert "gateway said no" in results[0].detail


def test_main_exit_code_follows_check_b(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-value")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.example/v1")

    async def fake_run_checks(client: AsyncOpenAI, *, model: str) -> list[CheckResult]:
        return [
            CheckResult("A", True, "ok"),
            CheckResult("B", False, "rejected"),
            CheckResult("C", True, "ok"),
        ]

    monkeypatch.setattr(check_gateway_images, "run_checks", fake_run_checks)

    assert check_gateway_images.main() == 1
    output = capsys.readouterr().out
    assert "gateway.example" in output
    assert "sk-secret-value" not in output

    async def all_pass(client: AsyncOpenAI, *, model: str) -> list[CheckResult]:
        return [CheckResult(name, True, "ok") for name in "ABC"]

    monkeypatch.setattr(check_gateway_images, "run_checks", all_pass)
    assert check_gateway_images.main() == 0
