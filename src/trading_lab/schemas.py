"""Strict Pydantic v2 stage payload and integration contracts for Step Functions orchestration.

This module uses only Python stdlib and Pydantic v2 so Lambda handlers stay lightweight
and run directly against the shared ``shared-pydantic-py314-arm64`` Lambda Layer.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, field_validator

from trading_lab.quant.schemas import VolatilityRegime

TradeSide = Literal["BUY", "SELL"]
SheetDecisionStatus = Literal[
    "EXECUTED",
    "QUANT_BLOCKED",
    "RISK_BLOCKED",
    "ORDER_FAILED",
    "SKIPPED",
]
SheetExecutionMode = Literal["PAPER", "SHADOW", "LIVE"]

MARKET_TIMEZONE = ZoneInfo("America/New_York")


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as ISO-8601 with trailing 'Z'."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def to_et_iso(iso_timestamp: str | None = None) -> str:
    """Convert an ISO-8601 timestamp (or current UTC) to America/New_York ISO-8601."""
    if iso_timestamp is None or not iso_timestamp.strip():
        dt = datetime.now(UTC)
    else:
        cleaned = iso_timestamp.strip()
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(MARKET_TIMEZONE).isoformat()


def build_order_idempotency_key(
    *,
    run_id: str,
    session_date: str,
    symbol: str,
    side: TradeSide,
) -> str:
    """Derive a deterministic, broker-safe idempotency key for an order submission.

    Keys are <= 48 characters, alphanumeric plus hyphens, and deterministic across
    Step Functions retries so duplicate order submissions cannot occur.
    """
    normalized_run = run_id.strip()
    normalized_date = session_date.strip()
    normalized_symbol = symbol.strip().upper()
    normalized_side = side.strip().upper()
    material = f"{normalized_date}:{normalized_run}:{normalized_symbol}:{normalized_side}"
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()[:12]
    compact_date = normalized_date.replace("-", "")
    return f"tl-{compact_date}-{normalized_symbol}-{normalized_side}-{digest}"


class RunContext(BaseModel):
    """Input payload accepted by the CheckMarketClock entry stage."""

    model_config = ConfigDict(extra="ignore")

    run_id: str = Field(
        default_factory=lambda: str(uuid4()),
        min_length=1,
        max_length=128,
        description="Unique workflow execution correlation ID.",
    )
    trigger_source: str = Field(
        default="eventbridge-scheduler",
        min_length=1,
        max_length=64,
        description="Logical trigger source (eventbridge-scheduler, manual, test).",
    )
    wait_seconds_override: int | None = Field(
        default=None,
        ge=0,
        le=900,
        description="Optional post-open volatility settle wait override in seconds.",
    )
    force_market_open: bool = Field(
        default=False,
        description="Optional test flag to bypass market-closed gating in dry-run tests.",
    )


class MarketClockOutput(BaseModel):
    """Output emitted by CheckMarketClock and evaluated by IsMarketOpen Choice state."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., min_length=1, max_length=128)
    market_open: bool = Field(..., description="Whether the US equity market is open.")
    session_date: str = Field(
        ...,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="US equity market date (YYYY-MM-DD in America/New_York).",
    )
    wait_seconds: int = Field(
        default=0,
        ge=0,
        le=900,
        description="Optional post-open settle delay consumed by WaitForVolatilitySettle.",
    )
    checked_at_utc: str = Field(default_factory=utc_now_iso)
    clock_source: str = Field(default="local_regular_session", min_length=1, max_length=64)
    reason: str = Field(default="market_open", min_length=1, max_length=128)
    next_open: str | None = Field(default=None)
    next_close: str | None = Field(default=None)


class RegimeDiagnostics(BaseModel):
    """Compact deterministic volatility regime diagnostics passed across stages."""

    model_config = ConfigDict(extra="forbid")

    proxy_symbol: str = Field(default="SPY", min_length=1, max_length=16)
    regime: VolatilityRegime
    realized_vol_20d: float = Field(ge=0.0)
    baseline_vol_60d: float = Field(ge=0.0)
    vol_ratio: float = Field(ge=0.0)
    atr_14: float = Field(ge=0.0)
    latest_daily_return: float = 0.0
    latest_return_zscore: float = 0.0
    outlier_triggered: bool = False
    bars_used: int = Field(ge=0)


class SignalProposal(BaseModel):
    """Structured candidate trade proposal computed for a single watchlist symbol."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(..., min_length=1, max_length=16)
    side: Literal["BUY", "SELL", "HOLD"]
    composite_score: float = Field(ge=-1.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    latest_price: float = Field(gt=0.0)
    regime: VolatilityRegime
    realized_vol_20d: float = Field(ge=0.0)
    baseline_vol_60d: float = Field(ge=0.0)
    vol_ratio: float = Field(ge=0.0)
    atr_14: float = Field(ge=0.0)
    signal_breakdown: dict[str, float] = Field(default_factory=dict)
    rationale: str = Field(default="", max_length=512)


class SignalEvaluationOutput(BaseModel):
    """Output emitted by EvaluateSignals and consumed by RunRiskGate."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., min_length=1, max_length=128)
    session_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    evaluated_at_utc: str = Field(default_factory=utc_now_iso)
    market_regime: VolatilityRegime
    regime_diagnostics: RegimeDiagnostics
    watchlist: list[str] = Field(default_factory=list)
    proposals: list[SignalProposal] = Field(default_factory=list)


class ApprovedOrder(BaseModel):
    """Risk-approved order payload passed from RunRiskGate to ExecuteOrders."""

    model_config = ConfigDict(extra="forbid")

    idempotency_key: str = Field(..., min_length=8, max_length=64)
    symbol: str = Field(..., min_length=1, max_length=16)
    side: TradeSide
    quantity: float = Field(gt=0.0)
    reference_price: float = Field(gt=0.0)
    notional: float = Field(gt=0.0)
    stop_loss_price: float | None = Field(default=None, gt=0.0)
    stop_loss_pct: float | None = Field(default=None, gt=0.0, lt=1.0)
    regime: VolatilityRegime
    regime_multiplier: float = Field(gt=0.0, le=1.0)
    vol_target_multiplier: float = Field(ge=0.0)
    composite_score: float = Field(ge=-1.0, le=1.0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    realized_vol_20d: float | None = Field(default=None, ge=0.0)
    baseline_vol_60d: float | None = Field(default=None, ge=0.0)
    vol_ratio: float | None = Field(default=None, ge=0.0)
    atr_14: float | None = Field(default=None, ge=0.0)
    signal_breakdown: dict[str, float] = Field(default_factory=dict)
    paper_only: bool = Field(default=True)
    reason: str = Field(default="", max_length=512)


class RejectedProposal(BaseModel):
    """Audit record for a candidate proposal rejected by deterministic risk guardrails."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(..., min_length=1, max_length=16)
    requested_side: Literal["BUY", "SELL", "HOLD"]
    rule_code: str = Field(..., min_length=1, max_length=64)
    reason: str = Field(..., min_length=1, max_length=512)


class RiskGateOutput(BaseModel):
    """Output emitted by RunRiskGate and evaluated by HasApprovedOrders Choice state."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., min_length=1, max_length=128)
    session_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    evaluated_at_utc: str = Field(default_factory=utc_now_iso)
    market_regime: VolatilityRegime
    regime_diagnostics: RegimeDiagnostics | None = Field(default=None)
    portfolio_equity: float = Field(ge=0.0)
    portfolio_cash: float = Field(ge=0.0)
    daily_drawdown_pct: float = Field(ge=0.0)
    approved_orders: list[ApprovedOrder] = Field(default_factory=list)
    rejected_reasons: list[RejectedProposal] = Field(default_factory=list)


class ExecutedOrderRecord(BaseModel):
    """Outcome record for a single order processed by ExecuteOrders."""

    model_config = ConfigDict(extra="forbid")

    idempotency_key: str = Field(..., min_length=8, max_length=64)
    broker_mode: str = Field(..., min_length=1, max_length=32)
    broker_order_id: str = Field(..., min_length=1, max_length=128)
    symbol: str = Field(..., min_length=1, max_length=16)
    side: TradeSide
    quantity: float = Field(ge=0.0)
    fill_price: float = Field(gt=0.0)
    notional: float = Field(ge=0.0)
    stop_loss_price: float | None = Field(default=None)
    status: Literal["submitted", "filled", "deduplicated", "rejected"]
    deduplicated: bool = Field(default=False)
    message: str = Field(default="", max_length=512)


class OrderExecutionOutput(BaseModel):
    """Terminal output emitted by ExecuteOrders."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., min_length=1, max_length=128)
    session_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    executed_at_utc: str = Field(default_factory=utc_now_iso)
    broker_mode: str = Field(..., min_length=1, max_length=32)
    submitted_count: int = Field(ge=0)
    deduplicated_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    state_persisted: bool = Field(default=False)
    notification_sent: bool = Field(default=False)
    executions: list[ExecutedOrderRecord] = Field(default_factory=list)


class BrokerPosition(BaseModel):
    """Read-only position view used by RunRiskGate."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(..., min_length=1, max_length=16)
    quantity: float = Field(ge=0.0)
    market_value: float = Field(ge=0.0)
    avg_entry_price: float = Field(ge=0.0)


class AccountSnapshot(BaseModel):
    """Read-only portfolio valuation used by RunRiskGate."""

    model_config = ConfigDict(extra="forbid")

    equity: float = Field(gt=0.0)
    cash: float = Field(ge=0.0)
    daily_drawdown_pct: float = Field(default=0.0, ge=0.0)
    positions: dict[str, BrokerPosition] = Field(default_factory=dict)
    broker_mode: str = Field(default="virtual_ledger", min_length=1, max_length=32)


class BrokerOrderSubmission(BaseModel):
    """Broker response returned by BrokerExecutionPort.submit_order."""

    model_config = ConfigDict(extra="forbid")

    broker_mode: str = Field(..., min_length=1, max_length=32)
    broker_order_id: str = Field(..., min_length=1, max_length=128)
    status: Literal["submitted", "filled", "deduplicated", "rejected"]
    fill_price: float = Field(gt=0.0)
    filled_quantity: float = Field(ge=0.0)
    message: str = Field(default="", max_length=512)


class StateStorePutItem(BaseModel):
    """Item entry written to state-store-service via batch_put or put_item."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(..., min_length=1, max_length=512)
    payload: dict[str, Any] = Field(default_factory=dict)
    ttl_epoch: int | None = Field(default=None, ge=1)


class EmailNotificationPayload(BaseModel):
    """Payload contract matching email-dispatcher's EmailNotificationPayload."""

    model_config = ConfigDict(extra="forbid")

    subject: str = Field(..., min_length=1)
    body: str = Field(..., min_length=1)
    body_format: Literal["text", "markdown", "html"] = "text"
    to: list[str] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("subject", "body")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field must not be empty or whitespace.")
        return value


class EventEnvelope(BaseModel):
    """Shared SNS event bus envelope matching aws-shared-infra EVENT_CONTRACT.md."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    event_id: str = Field(..., min_length=1, max_length=128)
    timestamp: str = Field(..., min_length=1)
    source: str = Field(..., min_length=1, max_length=128)
    event_type: str = Field(..., min_length=1, max_length=128)
    schema_version: str = Field(default="1.0", min_length=1, max_length=32)
    data: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def create(
        cls,
        *,
        source: str,
        event_type: str,
        data: dict[str, Any],
        schema_version: str = "1.0",
        event_id: str | None = None,
        timestamp: str | None = None,
    ) -> EventEnvelope:
        """Create a compliant EventEnvelope with UUIDv4 and UTC timestamp defaults."""
        return cls(
            event_id=event_id or str(uuid4()),
            timestamp=timestamp or utc_now_iso(),
            source=source,
            event_type=event_type,
            schema_version=schema_version,
            data=dict(data),
        )


class SheetTradeDecisionRow(BaseModel):
    """Append-only Google Sheets row capturing executed trades and quant/risk gate decisions."""

    model_config = ConfigDict(extra="forbid")

    # Context & timing
    run_id: str = Field(..., min_length=1, max_length=128)
    event_timestamp_et: str = Field(..., min_length=1, max_length=64)
    session_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    stage_name: str = Field(..., min_length=1, max_length=64)
    execution_mode: SheetExecutionMode = "PAPER"
    broker_mode: str = Field(default="", max_length=32)
    ticker: str = Field(..., min_length=1, max_length=16)
    idempotency_key: str = Field(default="", max_length=64)

    # Decision & quant/risk gating
    decision_status: SheetDecisionStatus
    blocked_by_quant: bool
    block_gate: str = Field(default="", max_length=64)
    block_reasons: str = Field(default="", max_length=1024)

    # Real quantitative & signal features from Trading-Lab
    market_regime: str = Field(..., min_length=1, max_length=32)
    market_proxy_symbol: str = Field(default="", max_length=16)
    market_proxy_vol_ratio: float | None = Field(default=None)
    market_proxy_return_zscore: float | None = Field(default=None)
    market_outlier_triggered: bool | None = Field(default=None)
    symbol_regime: str = Field(default="", max_length=32)
    composite_score: float | None = Field(default=None)
    confidence: float | None = Field(default=None)
    signal_breakdown: str = Field(default="", max_length=1024)
    latest_price: float | None = Field(default=None)
    realized_vol_20d: float | None = Field(default=None)
    baseline_vol_60d: float | None = Field(default=None)
    vol_ratio: float | None = Field(default=None)
    atr_14: float | None = Field(default=None)
    regime_multiplier: float | None = Field(default=None)
    vol_target_multiplier: float | None = Field(default=None)
    stop_loss_price: float | None = Field(default=None)
    stop_loss_pct: float | None = Field(default=None)

    # Execution & portfolio details (cleanly blank for blocked candidates)
    order_id: str = Field(default="", max_length=128)
    side: str = Field(default="", max_length=16)
    order_type: str = Field(default="", max_length=32)
    requested_qty: float | None = Field(default=None)
    filled_qty: float | None = Field(default=None)
    requested_notional: float | None = Field(default=None)
    filled_avg_price: float | None = Field(default=None)
    order_status: str = Field(default="", max_length=32)
    slippage_bps: float | None = Field(default=None)
    portfolio_equity: float | None = Field(default=None)
    buying_power: float | None = Field(default=None)
    daily_drawdown_pct: float | None = Field(default=None)
    realized_pnl: float | None = Field(default=None)
    rationale: str = Field(default="", max_length=1024)
