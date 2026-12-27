"""SOLID Protocol interfaces and typed exceptions for the Step Functions trading pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from trading_lab.domain.models import Bar
from trading_lab.schemas import (
    AccountSnapshot,
    ApprovedOrder,
    BrokerOrderSubmission,
    EmailNotificationPayload,
    RiskGateOutput,
    SheetTradeDecisionRow,
    SignalEvaluationOutput,
    SignalProposal,
    StateStorePutItem,
)


class RetryableNetworkError(RuntimeError):
    """Raised on transient upstream HTTP/broker/network failures for Step Functions retries."""


class ConfigurationError(RuntimeError):
    """Raised on invalid or non-paper trading configuration."""


class StateStoreError(RuntimeError):
    """Raised when state-store-service calls fail."""


class EventPublishError(RuntimeError):
    """Raised when publishing an event to shared-event-bus fails."""


class ParameterLookupError(RuntimeError):
    """Raised when reading an SSM parameter fails."""


class ClockReading(BaseModel):
    """Immutable market clock status returned by MarketClockPort."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    is_open: bool
    timestamp: datetime
    next_open: datetime | None = None
    next_close: datetime | None = None
    source: str = "local_regular_session"


@runtime_checkable
class MarketClockPort(Protocol):
    """Port for querying authoritative US equity market clock state."""

    def get_clock(self) -> ClockReading:
        """Fetch current market open/closed state."""
        ...


@runtime_checkable
class MarketDataPort(Protocol):
    """Port for loading daily OHLCV bars for a watchlist symbol."""

    def get_daily_bars(self, symbol: str, *, limit: int = 90) -> Sequence[Bar]:
        """Return ascending daily OHLCV bars for symbol."""
        ...


@runtime_checkable
class SignalGeneratorPort(Protocol):
    """Port for computing a structured trade proposal from OHLCV bars."""

    def evaluate_symbol(
        self,
        symbol: str,
        bars: Sequence[Bar],
    ) -> SignalProposal:
        """Compute quantitative regime and signal proposal for a symbol."""
        ...


@runtime_checkable
class PortfolioReadPort(Protocol):
    """Strictly read-only port for fetching current account equity, cash, and positions."""

    def get_account_snapshot(self) -> AccountSnapshot:
        """Return current read-only account snapshot."""
        ...


@runtime_checkable
class RiskEnginePort(Protocol):
    """Port for deterministic portfolio and pre-trade risk evaluation."""

    def evaluate(
        self,
        signal_output: SignalEvaluationOutput,
        account: AccountSnapshot,
        *,
        existing_order_keys: set[str],
    ) -> RiskGateOutput:
        """Approve or reject candidate proposals under deterministic guardrails."""
        ...


@runtime_checkable
class BrokerExecutionPort(Protocol):
    """Write-capable broker port used exclusively by the ExecuteOrders stage."""

    @property
    def mode(self) -> str:
        """Execution backend mode identifier (alpaca_paper or virtual_ledger)."""
        ...

    def submit_order(self, order: ApprovedOrder) -> BrokerOrderSubmission:
        """Submit a paper-only order using order.idempotency_key."""
        ...


@runtime_checkable
class StateStorePort(Protocol):
    """Port wrapping state-store-service SigV4 Function URL operations."""

    def get_item(
        self,
        *,
        namespace: str,
        entity_type: str,
        item_id: str,
    ) -> dict[str, Any] | None:
        """Fetch a single item payload if present, else None."""
        ...

    def put_item(
        self,
        *,
        namespace: str,
        entity_type: str,
        item: StateStorePutItem,
    ) -> bool:
        """Persist a single state item."""
        ...

    def batch_exists(
        self,
        *,
        namespace: str,
        entity_type: str,
        item_ids: Sequence[str],
    ) -> set[str]:
        """Return subset of item_ids already persisted."""
        ...

    def batch_put(
        self,
        *,
        namespace: str,
        entity_type: str,
        items: Sequence[StateStorePutItem],
    ) -> int:
        """Persist multiple items and return stored_count."""
        ...


@runtime_checkable
class NotifierPort(Protocol):
    """Port for publishing notification.email.requested events to shared-event-bus."""

    def send_email_notification(self, payload: EmailNotificationPayload) -> str:
        """Publish an email notification event and return the SNS MessageId."""
        ...


@runtime_checkable
class ParameterStorePort(Protocol):
    """Port for reading AWS SSM Parameter Store values."""

    def get_parameter(self, name: str, *, with_decryption: bool = False) -> str:
        """Return parameter string value."""
        ...


@runtime_checkable
class TradeSheetLoggerPort(Protocol):
    """Non-blocking port for append-only Google Sheets trade and decision logging."""

    def log_decisions_and_trades(
        self,
        rows: Sequence[SheetTradeDecisionRow],
    ) -> None:
        """Append a batch of executed trade and quant/risk gate rows."""
        ...
