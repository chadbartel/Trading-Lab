"""US equity market timezone helpers and SOLID Alpaca market-clock gating."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import date, datetime, time, timedelta
from typing import Any, Protocol, runtime_checkable
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict

from trading_lab.config import TradingLabSettings
from trading_lab.execution.broker import build_alpaca_trading_client

logger = logging.getLogger(__name__)

MARKET_TIMEZONE_NAME = "America/New_York"
MARKET_TIMEZONE = ZoneInfo(MARKET_TIMEZONE_NAME)
REGULAR_MARKET_OPEN = time(9, 30)
REGULAR_MARKET_CLOSE = time(16, 0)


def resolve_market_timezone(tz_name: str = MARKET_TIMEZONE_NAME) -> ZoneInfo:
    """Resolve an IANA timezone name to a stdlib ZoneInfo object."""
    return ZoneInfo(tz_name)


def is_us_market_weekday(dt: datetime, tz: ZoneInfo = MARKET_TIMEZONE) -> bool:
    """Return True iff dt falls on Monday..Friday (weekday < 5) in America/New_York."""
    if dt.tzinfo is None:
        raise ValueError("is_us_market_weekday requires a timezone-aware datetime.")
    return dt.astimezone(tz).weekday() < 5


def market_date_str(dt: datetime, tz: ZoneInfo = MARKET_TIMEZONE) -> str:
    """Return the YYYY-MM-DD market trading date evaluated in America/New_York."""
    if dt.tzinfo is None:
        raise ValueError("market_date_str requires a timezone-aware datetime.")
    return dt.astimezone(tz).strftime("%Y-%m-%d")


class MarketClockStatus(BaseModel):
    """Strict Pydantic v2 snapshot of US equity market open/closed state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    is_open: bool
    timestamp: datetime
    next_open: datetime
    next_close: datetime


class MarketClockGateResult(BaseModel):
    """Structured decision emitted by MarketClockGate before trade evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    allowed: bool
    reason: str
    clock: MarketClockStatus | None = None


@runtime_checkable
class MarketClockPort(Protocol):
    """Port for querying authoritative market open/closed status."""

    def get_clock(self) -> MarketClockStatus:
        """Return the current market clock status."""
        ...


class AlpacaMarketClockAdapter:
    """Queries Alpaca's /v2/clock via the existing paper-only TradingClient pattern."""

    def __init__(
        self,
        settings: TradingLabSettings,
        *,
        client_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._settings = settings
        self._client_factory = client_factory or (
            lambda: build_alpaca_trading_client(self._settings)
        )

    def get_clock(self) -> MarketClockStatus:
        """Fetch live market clock state from Alpaca Paper API."""
        client = self._client_factory()
        raw_clock = client.get_clock()
        if isinstance(raw_clock, dict):
            return MarketClockStatus(
                is_open=bool(raw_clock["is_open"]),
                timestamp=raw_clock["timestamp"],
                next_open=raw_clock["next_open"],
                next_close=raw_clock["next_close"],
            )
        return MarketClockStatus(
            is_open=bool(raw_clock.is_open),
            timestamp=raw_clock.timestamp,
            next_open=raw_clock.next_open,
            next_close=raw_clock.next_close,
        )


class LocalMarketClockAdapter:
    """Fallback America/New_York regular-session clock when Alpaca keys are unset."""

    def __init__(
        self,
        *,
        timezone: ZoneInfo = MARKET_TIMEZONE,
        now_provider: Callable[[], datetime] | None = None,
    ) -> None:
        self._tz = timezone
        self._now_provider = now_provider or (lambda: datetime.now(self._tz))

    def get_clock(self) -> MarketClockStatus:
        """Evaluate regular Mon-Fri 09:30-16:00 America/New_York session locally."""
        now = self._now_provider()
        now = now.replace(tzinfo=self._tz) if now.tzinfo is None else now.astimezone(self._tz)

        today_open = datetime.combine(now.date(), REGULAR_MARKET_OPEN, tzinfo=self._tz)
        today_close = datetime.combine(now.date(), REGULAR_MARKET_CLOSE, tzinfo=self._tz)
        is_weekday = now.weekday() < 5
        is_open = is_weekday and (today_open <= now < today_close)

        if is_open:
            next_open = self._next_weekday_open(now.date() + timedelta(days=1))
            next_close = today_close
        elif is_weekday and now < today_open:
            next_open = today_open
            next_close = today_close
        else:
            next_open = self._next_weekday_open(now.date() + timedelta(days=1))
            next_close = datetime.combine(
                next_open.date(), REGULAR_MARKET_CLOSE, tzinfo=self._tz
            )

        return MarketClockStatus(
            is_open=is_open,
            timestamp=now,
            next_open=next_open,
            next_close=next_close,
        )

    def _next_weekday_open(self, start_date: date) -> datetime:
        day = start_date
        while day.weekday() >= 5:
            day += timedelta(days=1)
        return datetime.combine(day, REGULAR_MARKET_OPEN, tzinfo=self._tz)


class MarketClockGate:
    """Fail-closed pre-cycle gate preventing LLM thesis or order runs when market is closed."""

    def __init__(
        self,
        clock_port: MarketClockPort,
        *,
        require_market_open: bool = True,
    ) -> None:
        self._clock_port = clock_port
        self._require_market_open = require_market_open

    @property
    def require_market_open(self) -> bool:
        """Whether market-open enforcement is active."""
        return self._require_market_open

    def check(self) -> MarketClockGateResult:
        """Check whether the current cycle is permitted to evaluate and trade."""
        if not self._require_market_open:
            logger.info(
                "market_clock_gate_bypassed require_market_open=false",
                extra={"event": "market_clock_gate_bypassed", "require_market_open": False},
            )
            return MarketClockGateResult(
                allowed=True,
                reason="market_clock_gate_bypassed",
                clock=None,
            )

        try:
            status = self._clock_port.get_clock()
        except Exception as exc:
            logger.warning(
                "market_clock_unavailable failing closed: %s",
                exc,
                extra={
                    "event": "market_clock_unavailable",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
            return MarketClockGateResult(
                allowed=False,
                reason="market_clock_error",
                clock=None,
            )

        if not status.is_open:
            logger.info(
                "market_closed timestamp=%s next_open=%s next_close=%s",
                status.timestamp.isoformat(),
                status.next_open.isoformat(),
                status.next_close.isoformat(),
                extra={
                    "event": "market_closed",
                    "is_open": False,
                    "timestamp": status.timestamp.isoformat(),
                    "next_open": status.next_open.isoformat(),
                    "next_close": status.next_close.isoformat(),
                },
            )
            return MarketClockGateResult(
                allowed=False,
                reason="market_closed",
                clock=status,
            )

        return MarketClockGateResult(
            allowed=True,
            reason="market_open",
            clock=status,
        )


def build_market_clock_port(settings: TradingLabSettings) -> MarketClockPort:
    """Select AlpacaMarketClockAdapter when Alpaca keys exist, else America/New_York local clock."""
    if settings.alpaca_configured:
        return AlpacaMarketClockAdapter(settings)
    return LocalMarketClockAdapter(timezone=resolve_market_timezone(settings.scheduler_timezone))


def build_market_clock_gate(
    settings: TradingLabSettings,
    *,
    clock_port: MarketClockPort | None = None,
) -> MarketClockGate:
    """Construct the MarketClockGate wired to settings and the active MarketClockPort."""
    port = clock_port or build_market_clock_port(settings)
    return MarketClockGate(
        clock_port=port,
        require_market_open=settings.require_market_open,
    )
