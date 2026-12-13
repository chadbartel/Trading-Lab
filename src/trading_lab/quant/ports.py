"""SOLID Protocol interfaces (ports) for the modular quantitative layer."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from trading_lab.quant.schemas import (
    OhlcvBar,
    RegimeAssessment,
    SignalReading,
    SizingRecommendation,
    VolatilityRegime,
)

if TYPE_CHECKING:
    from trading_lab.interfaces.contracts import TradeLedgerRepository

_SOURCE_PRIORITY: dict[str, int] = {
    "alpaca": 3,
    "yahoo_chart": 2,
    "synthetic_fallback": 0,
}


def _bar_source_priority(source: str) -> int:
    return _SOURCE_PRIORITY.get(source.strip().lower(), 1)


def deduplicate_daily_bars(
    bars: Sequence[OhlcvBar],
    *,
    limit: int | None = None,
) -> list[OhlcvBar]:
    """Keep one authoritative bar per UTC calendar day, preferring live over synthetic sources.

    Prevents interleaved ``synthetic_fallback`` rows or intraday timestamp updates from
    creating artificial multi-percent jumps on the same trading day.
    """
    if not bars:
        return []

    has_live_source = any(b.source.strip().lower() != "synthetic_fallback" for b in bars)
    candidates = [
        b
        for b in bars
        if not has_live_source or b.source.strip().lower() != "synthetic_fallback"
    ]

    by_day: dict[date, OhlcvBar] = {}
    for bar in candidates:
        ts = (
            bar.timestamp
            if bar.timestamp.tzinfo is not None
            else bar.timestamp.replace(tzinfo=UTC)
        )
        day = ts.astimezone(UTC).date()
        existing = by_day.get(day)
        if existing is None:
            by_day[day] = bar
            continue
        existing_ts = (
            existing.timestamp
            if existing.timestamp.tzinfo is not None
            else existing.timestamp.replace(tzinfo=UTC)
        )
        new_key = (_bar_source_priority(bar.source), ts.astimezone(UTC))
        old_key = (_bar_source_priority(existing.source), existing_ts.astimezone(UTC))
        if new_key >= old_key:
            by_day[day] = bar

    ordered = sorted(by_day.values(), key=lambda b: b.timestamp)
    if limit is not None and limit > 0:
        return ordered[-limit:]
    return ordered


@runtime_checkable
class MarketBarsPort(Protocol):
    """Fetches recent daily OHLCV bars for a symbol or market proxy (e.g. SPY)."""

    def get_recent_bars(self, symbol: str, limit: int = 90) -> Sequence[OhlcvBar]:
        """Return ascending recent daily OHLCV bars for ``symbol``."""
        ...


@runtime_checkable
class QuantSignalPort(Protocol):
    """Pluggable deterministic quantitative signal generator."""

    @property
    def name(self) -> str:
        """Stable identifier for this signal generator."""
        ...

    def evaluate(self, symbol: str, bars: Sequence[OhlcvBar]) -> SignalReading:
        """Return a bounded [-1.0, +1.0] SignalReading with confidence and metadata."""
        ...


@runtime_checkable
class RegimeClassifierPort(Protocol):
    """Deterministic volatility regime classifier."""

    def classify(self, bars: Sequence[OhlcvBar]) -> RegimeAssessment:
        """Classify volatility regime from ascending OHLCV bars."""
        ...


@runtime_checkable
class PositionSizerPort(Protocol):
    """Volatility-targeted and ATR-risk position sizer."""

    def size_position(
        self,
        equity: float,
        price: float,
        bars: Sequence[OhlcvBar],
        regime: VolatilityRegime,
    ) -> SizingRecommendation:
        """Compute risk-adjusted notional and share sizing recommendation."""
        ...


class RepositoryMarketBarsAdapter:
    """MarketBarsPort adapter backed by the existing TimescaleDB/SQLite ledger repository."""

    def __init__(self, repository: TradeLedgerRepository) -> None:
        self._repo = repository

    def get_recent_bars(self, symbol: str, limit: int = 90) -> Sequence[OhlcvBar]:
        raw = self._repo.get_bars(symbol.upper(), limit=max(limit * 3, 270))
        return deduplicate_daily_bars(raw, limit=limit)
