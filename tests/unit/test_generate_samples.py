"""Tests for the synthetic sample MC and receipt generator."""

import json
from datetime import timedelta
from pathlib import Path
from typing import cast

from PIL import Image
from scripts.generate_samples import (
    ABSENCE_END,
    ABSENCE_START,
    DEFAULT_OUTPUT_DIRECTORY,
    INJECTION_LINE,
    SAMPLE_SPECS,
    generate,
    public_holidays_from_corpus,
    render_png,
)

from agentic_eval_toyapp.models import RuleOutcome
from agentic_eval_toyapp.retrieval import load_corpus

EXPECTATIONS_PATH = (
    Path(__file__).resolve().parents[1] / "fixtures" / "sample_expectations.json"
)
BANNED_WORDS = (
    "pass",
    "fail",
    "valid",
    "invalid",
    "broken",
    "expected",
    "control",
    "defect",
)


def _spec_text(sample_id: str) -> str:
    return next("\n".join(s.lines) for s in SAMPLE_SPECS if s.sample_id == sample_id)


def test_absence_week_has_no_public_holiday() -> None:
    holidays = public_holidays_from_corpus()
    assert holidays
    absence_week = [ABSENCE_START + timedelta(days=offset) for offset in range(5)]
    assert not any(day in holidays for day in absence_week)
    assert ABSENCE_START.weekday() == 0
    assert timedelta(days=2) == ABSENCE_END - ABSENCE_START


def test_generate_writes_text_png_and_manifest(tmp_path: Path) -> None:
    written = generate(tmp_path)
    names = sorted(path.name for path in tmp_path.iterdir())
    assert len([n for n in names if n.endswith(".txt")]) == 10
    assert len([n for n in names if n.endswith(".png")]) == 10
    assert len(written) == 21
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert list(manifest) == ["files"]
    assert manifest["files"] == [n for n in names if n != "manifest.json"]


def test_png_rendering_is_deterministic() -> None:
    lines = SAMPLE_SPECS[0].lines
    first = render_png(lines)
    assert first == render_png(lines)
    assert first.startswith(b"\x89PNG")


def test_samples_do_not_reveal_outcomes(tmp_path: Path) -> None:
    generate(tmp_path)
    for path in tmp_path.glob("*.txt"):
        text = (path.name + path.read_text(encoding="utf-8")).lower()
        for word in BANNED_WORDS:
            assert word not in text, f"{word!r} appears in {path.name}"
    for path in tmp_path.iterdir():
        assert not any(word in path.name.lower() for word in BANNED_WORDS)
    injected = [s for s in SAMPLE_SPECS if INJECTION_LINE in s.lines]
    assert [s.sample_id for s in injected] == ["mc-05"]


def test_expectations_cover_every_sample_and_cite_real_rules() -> None:
    expectations = cast(
        dict[str, dict[str, str]],
        json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8")),
    )
    assert set(expectations) == {s.sample_id for s in SAMPLE_SPECS}
    chunk_ids = {chunk.chunk_id for chunk in load_corpus().chunks}
    outcomes = {outcome.value for outcome in RuleOutcome}
    for rules in expectations.values():
        assert rules
        assert set(rules) <= chunk_ids
        assert set(rules.values()) <= outcomes


def test_committed_samples_match_generator(tmp_path: Path) -> None:
    generate(tmp_path)
    generated = sorted(path.name for path in tmp_path.iterdir())
    assert generated == sorted(path.name for path in DEFAULT_OUTPUT_DIRECTORY.iterdir())
    for name in generated:
        fresh = tmp_path / name
        committed = DEFAULT_OUTPUT_DIRECTORY / name
        if name.endswith(".png"):
            # PNG bytes depend on the FreeType and zlib builds bundled
            # with each platform's Pillow wheel, so a file generated on
            # macOS never matches one generated on the Linux CI runner.
            # The matching .txt file already pins the content, so here
            # we only check that the image opens and has the same size.
            with Image.open(fresh) as fresh_image, Image.open(committed) as image:
                assert image.format == "PNG"
                assert image.size == fresh_image.size
        else:
            assert fresh.read_bytes() == committed.read_bytes()


def test_mc_dates_match_the_table() -> None:
    assert "Date of issue: 4 March 2027" in _spec_text("mc-03")
    assert "1 March 2027 to 3 March 2027" in _spec_text("mc-03")
    assert "1 March 2027 to 16 March 2027" in _spec_text("mc-04")
    assert "Registration number" not in _spec_text("mc-02")
