"""SOLID Protocol interfaces (ports) for the modular quantitative layer."""

from __future__ import annotations

from collections.abc import Sequence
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
        return self._repo.get_bars(symbol.upper(), limit=limit)
