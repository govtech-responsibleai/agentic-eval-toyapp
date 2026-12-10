"""Today's date for review specialists, in a configured timezone."""

from datetime import date, datetime
from typing import Protocol
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


class Clock(Protocol):
    """Source of the calendar date that a review treats as today."""

    def today(self) -> date:
        """Return the current calendar date."""
        ...


class SystemClock:
    """Read the date from the system clock in one named IANA timezone.

    The date depends on the timezone, because the server may run in UTC while
    employees are in Singapore, eight hours ahead.
    """

    def __init__(self, timezone: str) -> None:
        # A tzdata directory name such as "Asia" raises IsADirectoryError, an
        # OSError, so it is caught too and reported as an unknown zone.
        try:
            self._zone = ZoneInfo(timezone)
        except (ZoneInfoNotFoundError, ValueError, OSError) as error:
            raise ValueError(f"unknown timezone: {timezone!r}") from error

    def today(self) -> date:
        return datetime.now(self._zone).date()


class FixedClock:
    """Return one fixed date, for deterministic tests."""

    def __init__(self, day: date) -> None:
        self._day = day

    def today(self) -> date:
        return self._day
