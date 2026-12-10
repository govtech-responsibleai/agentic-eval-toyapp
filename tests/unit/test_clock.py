"""Tests for the review date clocks."""

from datetime import UTC, date, datetime, tzinfo

import pytest

import agentic_eval_toyapp.clock as clock_module
from agentic_eval_toyapp.clock import Clock, FixedClock, SystemClock


class _EveningUtcDatetime(datetime):
    """Pretend the current instant is 2026-03-09 at 20:00 UTC."""

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> "_EveningUtcDatetime":
        instant = cls(2026, 3, 9, 20, 0, tzinfo=UTC)
        return instant if tz is None else instant.astimezone(tz)


def test_system_clock_uses_configured_timezone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """20:00 UTC is already the next morning in Singapore, eight hours ahead."""
    monkeypatch.setattr(clock_module, "datetime", _EveningUtcDatetime)

    assert SystemClock("Asia/Singapore").today() == date(2026, 3, 10)
    assert SystemClock("UTC").today() == date(2026, 3, 9)


@pytest.mark.parametrize(
    "timezone", ["Mars/Olympus_Mons", "", "../etc/passwd", "Asia", "America"]
)
def test_system_clock_rejects_unknown_zone(timezone: str) -> None:
    with pytest.raises(ValueError, match="timezone"):
        SystemClock(timezone)


def test_fixed_clock_returns_its_day_and_satisfies_the_protocol() -> None:
    clock: Clock = FixedClock(date(2026, 3, 10))

    assert clock.today() == date(2026, 3, 10)
