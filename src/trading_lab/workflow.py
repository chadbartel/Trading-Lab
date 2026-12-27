"""SOLID stage services for the AWS Step Functions Standard trading workflow.

Each stage service owns one cohesive responsibility and communicates strictly through
Pydantic v2 models (``trading_lab.schemas``) and injected ``Protocol`` ports
(``trading_lab.ports``).
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from zoneinfo import ZoneInfo

from trading_lab.domain.models import Bar
from trading_lab.ports import (
    BrokerExecutionPort,
    ConfigurationError,
    MarketClockPort,
    MarketDataPort,
    NotifierPort,
    PortfolioReadPort,
    RiskEnginePort,
    SignalGeneratorPort,
    StateStorePort,
    TradeSheetLoggerPort,
)
from trading_lab.quant.ports import deduplicate_daily_bars
from trading_lab.quant.regime import RealizedVolRegimeClassifier
from trading_lab.quant.schemas import VolatilityRegime
from trading_lab.quant.signals import (
    CompositeQuantEvaluator,
    MeanReversionSignalGenerator,
    MomentumSignalGenerator,
)
from trading_lab.quant.sizing import REGIME_MULTIPLIERS
from trading_lab.schemas import (
    AccountSnapshot,
    ApprovedOrder,
    EmailNotificationPayload,
    ExecutedOrderRecord,
    MarketClockOutput,
    OrderExecutionOutput,
    RegimeDiagnostics,
    RejectedProposal,
    RiskGateOutput,
    RunContext,
    SheetDecisionStatus,
    SheetExecutionMode,
    SheetTradeDecisionRow,
    SignalEvaluationOutput,
    SignalProposal,
    StateStorePutItem,
    build_order_idempotency_key,
    to_et_iso,
    utc_now_iso,
)

logger = logging.getLogger(__name__)

MARKET_TIMEZONE = ZoneInfo("America/New_York")
STATE_STORE_TTL_SECONDS = 90 * 86_400
_EPS = 1e-12

QUANT_GATE_RULE_CODES = frozenset(
    {
        "RULE_STRESS_REGIME_BLOCKED",
        "RULE_NEGATIVE_SIGNAL",
        "RULE_LOW_CONFIDENCE",
        "RULE_ZERO_SIZED_NOTIONAL",
    }
)
RISK_GATE_RULE_CODES = frozenset(
    {
        "RULE_DAILY_DRAWDOWN_KILLSWITCH",
        "RULE_MAX_POSITION_CAP",
        "RULE_MAX_PORTFOLIO_EXPOSURE",
        "RULE_INSUFFICIENT_CASH",
        "RULE_NO_OPEN_POSITION",
        "RULE_TICKER_NOT_ALLOWED",
        "RULE_INVALID_STOP_LOSS",
        "RULE_PAPER_ONLY_VIOLATION",
    }
)


def classify_rejection(rule_code: str) -> tuple[SheetDecisionStatus, bool, str]:
    """Map deterministic risk-gate rule_code to (decision_status, blocked_by_quant, block_gate)."""
    normalized = rule_code.strip().upper()
    if normalized in QUANT_GATE_RULE_CODES:
        return ("QUANT_BLOCKED", True, "quant_gate")
    if normalized in RISK_GATE_RULE_CODES:
        return ("RISK_BLOCKED", False, "risk_gate")
    if normalized == "RULE_DUPLICATE_RUN_ORDER":
        return ("SKIPPED", False, "idempotency_gate")
    if normalized == "HOLD_NO_ACTION":
        return ("SKIPPED", False, "signal_filter")
    return ("RISK_BLOCKED", False, "risk_gate")


def _format_signal_breakdown(breakdown: Mapping[str, float]) -> str:
    if not breakdown:
        return ""
    return json.dumps(
        {str(k): round(float(v), 6) for k, v in sorted(breakdown.items())},
        separators=(",", ":"),
        sort_keys=True,
    )


def _resolve_execution_mode(paper_only: bool) -> SheetExecutionMode:
    return "PAPER" if paper_only else "LIVE"


def build_rejected_sheet_rows(
    signal_output: SignalEvaluationOutput,
    risk_output: RiskGateOutput,
    *,
    paper_only: bool = True,
) -> list[SheetTradeDecisionRow]:
    """Build append-only sheet rows for every blocked/skipped proposal in RunRiskGate."""
    proposals_by_symbol: dict[str, SignalProposal] = {
        p.symbol.upper(): p for p in signal_output.proposals
    }
    diagnostics = signal_output.regime_diagnostics
    timestamp_et = to_et_iso(risk_output.evaluated_at_utc)
    execution_mode = _resolve_execution_mode(paper_only)

    rows: list[SheetTradeDecisionRow] = []
    for rejected in risk_output.rejected_reasons:
        sym = rejected.symbol.upper()
        proposal = proposals_by_symbol.get(sym)
        decision_status, blocked_by_quant, block_gate = classify_rejection(rejected.rule_code)
        idempotency_key = (
            build_order_idempotency_key(
                run_id=risk_output.run_id,
                session_date=risk_output.session_date,
                symbol=sym,
                side=rejected.requested_side,
            )
            if rejected.requested_side in ("BUY", "SELL")
            else ""
        )
        rows.append(
            SheetTradeDecisionRow(
                run_id=risk_output.run_id,
                event_timestamp_et=timestamp_et,
                session_date=risk_output.session_date,
                stage_name="RunRiskGate",
                execution_mode=execution_mode,
                broker_mode="",
                ticker=sym,
                idempotency_key=idempotency_key,
                decision_status=decision_status,
                blocked_by_quant=blocked_by_quant,
                block_gate=block_gate,
                block_reasons=f"{rejected.rule_code}: {rejected.reason}",
                market_regime=risk_output.market_regime.value,
                market_proxy_symbol=diagnostics.proxy_symbol,
                market_proxy_vol_ratio=diagnostics.vol_ratio,
                market_proxy_return_zscore=diagnostics.latest_return_zscore,
                market_outlier_triggered=diagnostics.outlier_triggered,
                symbol_regime=proposal.regime.value if proposal else "",
                composite_score=proposal.composite_score if proposal else None,
                confidence=proposal.confidence if proposal else None,
                signal_breakdown=(
                    _format_signal_breakdown(proposal.signal_breakdown) if proposal else ""
                ),
                latest_price=proposal.latest_price if proposal else None,
                realized_vol_20d=proposal.realized_vol_20d if proposal else None,
                baseline_vol_60d=proposal.baseline_vol_60d if proposal else None,
                vol_ratio=proposal.vol_ratio if proposal else None,
                atr_14=proposal.atr_14 if proposal else None,
                regime_multiplier=(
                    REGIME_MULTIPLIERS.get(proposal.regime, 1.0) if proposal else None
                ),
                vol_target_multiplier=None,
                stop_loss_price=None,
                stop_loss_pct=None,
                order_id="",
                side=rejected.requested_side,
                order_type="",
                requested_qty=None,
                filled_qty=None,
                requested_notional=None,
                filled_avg_price=None,
                order_status="",
                slippage_bps=None,
                portfolio_equity=risk_output.portfolio_equity,
                buying_power=risk_output.portfolio_cash,
                daily_drawdown_pct=risk_output.daily_drawdown_pct,
                realized_pnl=None,
                rationale=proposal.rationale if proposal else "",
            )
        )
    return rows


def build_executed_sheet_rows(
    risk_output: RiskGateOutput,
    execution_output: OrderExecutionOutput,
    canonical_orders: Sequence[ApprovedOrder],
    *,
    paper_only: bool = True,
) -> list[SheetTradeDecisionRow]:
    """Build append-only sheet rows for every order processed in ExecuteOrders."""
    orders_by_key: dict[str, ApprovedOrder] = {
        order.idempotency_key: order for order in canonical_orders
    }
    diagnostics = risk_output.regime_diagnostics
    timestamp_et = to_et_iso(execution_output.executed_at_utc)
    execution_mode = _resolve_execution_mode(paper_only)

    rows: list[SheetTradeDecisionRow] = []
    for record in execution_output.executions:
        order = orders_by_key.get(record.idempotency_key)
        if record.status in ("submitted", "filled"):
            decision_status: SheetDecisionStatus = "EXECUTED"
            block_gate = ""
            block_reasons = ""
        elif record.status == "deduplicated":
            decision_status = "SKIPPED"
            block_gate = "idempotency_gate"
            block_reasons = record.message
        else:
            decision_status = "ORDER_FAILED"
            block_gate = "broker_execution"
            block_reasons = record.message

        slippage_bps: float | None = None
        if (
            decision_status == "EXECUTED"
            and order is not None
            and order.reference_price > _EPS
        ):
            direction = 1.0 if order.side == "BUY" else -1.0
            slippage_bps = round(
                ((record.fill_price - order.reference_price) / order.reference_price)
                * 10_000.0
                * direction,
                4,
            )

        rows.append(
            SheetTradeDecisionRow(
                run_id=execution_output.run_id,
                event_timestamp_et=timestamp_et,
                session_date=execution_output.session_date,
                stage_name="ExecuteOrders",
                execution_mode=execution_mode,
                broker_mode=record.broker_mode,
                ticker=record.symbol.upper(),
                idempotency_key=record.idempotency_key,
                decision_status=decision_status,
                blocked_by_quant=False,
                block_gate=block_gate,
                block_reasons=block_reasons,
                market_regime=risk_output.market_regime.value,
                market_proxy_symbol=diagnostics.proxy_symbol if diagnostics else "",
                market_proxy_vol_ratio=diagnostics.vol_ratio if diagnostics else None,
                market_proxy_return_zscore=(
                    diagnostics.latest_return_zscore if diagnostics else None
                ),
                market_outlier_triggered=(
                    diagnostics.outlier_triggered if diagnostics else None
                ),
                symbol_regime=order.regime.value if order else "",
                composite_score=order.composite_score if order else None,
                confidence=order.confidence if order else None,
                signal_breakdown=(
                    _format_signal_breakdown(order.signal_breakdown) if order else ""
                ),
                latest_price=order.reference_price if order else record.fill_price,
                realized_vol_20d=order.realized_vol_20d if order else None,
                baseline_vol_60d=order.baseline_vol_60d if order else None,
                vol_ratio=order.vol_ratio if order else None,
                atr_14=order.atr_14 if order else None,
                regime_multiplier=order.regime_multiplier if order else None,
                vol_target_multiplier=order.vol_target_multiplier if order else None,
                stop_loss_price=order.stop_loss_price if order else record.stop_loss_price,
                stop_loss_pct=order.stop_loss_pct if order else None,
                order_id=record.broker_order_id,
                side=record.side,
                order_type="market",
                requested_qty=order.quantity if order else record.quantity,
                filled_qty=record.quantity,
                requested_notional=order.notional if order else record.notional,
                filled_avg_price=record.fill_price,
                order_status=record.status,
                slippage_bps=slippage_bps,
                portfolio_equity=risk_output.portfolio_equity,
                buying_power=risk_output.portfolio_cash,
                daily_drawdown_pct=risk_output.daily_drawdown_pct,
                realized_pnl=None,
                rationale=(order.reason if order and order.reason else record.message),
            )
        )
    return rows


def _parse_bool_env(raw: str | None, *, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    cleaned = raw.strip().lower()
    if cleaned in {"1", "true", "yes"}:
        return True
    if cleaned in {"0", "false", "no"}:
        return False
    return default


def _parse_float_env(raw: str | None, *, default: float) -> float:
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


def _parse_int_env(raw: str | None, *, default: int) -> int:
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _parse_watchlist(raw: str) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for token in raw.split(","):
        sym = token.strip().upper()
        if sym and sym not in seen:
            seen.add(sym)
            result.append(sym)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class WorkflowConfig:
    """Lightweight stdlib-only runtime configuration for Step Functions Lambda stages."""

    service_slug: str = "trading-lab"
    paper_only: bool = True
    market_timezone: str = "America/New_York"
    require_market_open: bool = True
    post_open_wait_seconds: int = 0
    watchlist: tuple[str, ...] = ("AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "SPY")
    benchmark_symbol: str = "SPY"
    lookback_bars: int = 90
    allow_synthetic_fallback: bool = True
    buy_signal_threshold: float = 0.15
    sell_signal_threshold: float = 0.15
    min_signal_confidence: float = 0.35
    max_position_pct: float = 0.05
    max_total_exposure_pct: float = 0.50
    default_stop_loss_pct: float = 0.03
    min_stop_loss_pct: float = 0.005
    max_stop_loss_pct: float = 0.15
    daily_drawdown_limit_pct: float = 0.03
    quant_target_annual_vol: float = 0.15
    quant_risk_per_trade: float = 0.01
    outlier_sigma_threshold: float = 3.0
    initial_cash: float = 100_000.0
    state_store_namespace: str = "trading-lab"
    state_store_url: str = ""
    shared_events_topic_arn: str = ""
    enable_execution_summary_email: bool = False
    google_sheets_logging_enabled: bool = False
    dry_run: bool = False
    order_execution_enabled: bool = False
    config_ssm_prefix: str = "/trading-lab/config"
    execution_ssm_prefix: str = "/trading-lab/execution"
    alpaca_paper_base_url: str = "https://paper-api.alpaca.markets"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> WorkflowConfig:
        """Load WorkflowConfig from environment variables with safe paper-trading defaults."""
        source = os.environ if env is None else env
        watchlist = _parse_watchlist(
            source.get("TICKER_ALLOWLIST", "AAPL,MSFT,NVDA,AMZN,GOOGL,SPY")
        )
        return cls(
            service_slug=source.get("SERVICE_SLUG", "trading-lab").strip() or "trading-lab",
            paper_only=_parse_bool_env(source.get("PAPER_ONLY"), default=True),
            market_timezone=source.get("MARKET_TIMEZONE", "America/New_York").strip()
            or "America/New_York",
            require_market_open=_parse_bool_env(source.get("REQUIRE_MARKET_OPEN"), default=True),
            post_open_wait_seconds=max(
                0,
                min(900, _parse_int_env(source.get("POST_OPEN_WAIT_SECONDS"), default=0)),
            ),
            watchlist=watchlist or ("AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "SPY"),
            benchmark_symbol=source.get("BENCHMARK_SYMBOL", "SPY").strip().upper() or "SPY",
            lookback_bars=max(60, _parse_int_env(source.get("LOOKBACK_BARS"), default=90)),
            allow_synthetic_fallback=_parse_bool_env(
                source.get("ALLOW_SYNTHETIC_FALLBACK"), default=True
            ),
            buy_signal_threshold=_parse_float_env(
                source.get("BUY_SIGNAL_THRESHOLD"), default=0.15
            ),
            sell_signal_threshold=_parse_float_env(
                source.get("SELL_SIGNAL_THRESHOLD"), default=0.15
            ),
            min_signal_confidence=_parse_float_env(
                source.get("MIN_SIGNAL_CONFIDENCE"), default=0.35
            ),
            max_position_pct=_parse_float_env(source.get("MAX_POSITION_PCT"), default=0.05),
            max_total_exposure_pct=_parse_float_env(
                source.get("MAX_TOTAL_EXPOSURE_PCT"), default=0.50
            ),
            default_stop_loss_pct=_parse_float_env(
                source.get("DEFAULT_STOP_LOSS_PCT"), default=0.03
            ),
            min_stop_loss_pct=_parse_float_env(source.get("MIN_STOP_LOSS_PCT"), default=0.005),
            max_stop_loss_pct=_parse_float_env(source.get("MAX_STOP_LOSS_PCT"), default=0.15),
            daily_drawdown_limit_pct=_parse_float_env(
                source.get("DAILY_DRAWDOWN_LIMIT_PCT"), default=0.03
            ),
            quant_target_annual_vol=_parse_float_env(
                source.get("QUANT_TARGET_ANNUAL_VOL"), default=0.15
            ),
            quant_risk_per_trade=_parse_float_env(
                source.get("QUANT_RISK_PER_TRADE"), default=0.01
            ),
            outlier_sigma_threshold=_parse_float_env(
                source.get("OUTLIER_SIGMA_THRESHOLD"), default=3.0
            ),
            initial_cash=_parse_float_env(source.get("INITIAL_CASH"), default=100_000.0),
            state_store_namespace=source.get("STATE_STORE_NAMESPACE", "trading-lab").strip()
            or "trading-lab",
            state_store_url=source.get("STATE_STORE_URL", "").strip(),
            shared_events_topic_arn=source.get("SHARED_EVENTS_TOPIC_ARN", "").strip(),
            enable_execution_summary_email=_parse_bool_env(
                source.get("ENABLE_EXECUTION_SUMMARY_EMAIL"), default=False
            ),
            google_sheets_logging_enabled=_parse_bool_env(
                source.get("GOOGLE_SHEETS_LOGGING_ENABLED"), default=False
            ),
            dry_run=_parse_bool_env(source.get("DRY_RUN"), default=False),
            order_execution_enabled=_parse_bool_env(
                source.get("ORDER_EXECUTION_ENABLED"), default=False
            ),
            config_ssm_prefix=source.get("CONFIG_SSM_PREFIX", "/trading-lab/config").strip()
            or "/trading-lab/config",
            execution_ssm_prefix=source.get(
                "EXECUTION_SSM_PREFIX", "/trading-lab/execution"
            ).strip()
            or "/trading-lab/execution",
            alpaca_paper_base_url=source.get(
                "ALPACA_PAPER_BASE_URL", "https://paper-api.alpaca.markets"
            ).strip()
            or "https://paper-api.alpaca.markets",
        )


class MarketClockStageService:
    """Stage 1 service: CheckMarketClock."""

    def __init__(
        self,
        *,
        clock_port: MarketClockPort,
        config: WorkflowConfig,
    ) -> None:
        self._clock_port = clock_port
        self._config = config
        self._tz = ZoneInfo(config.market_timezone)

    def check_clock(self, context: RunContext) -> MarketClockOutput:
        """Query market clock and return typed state for IsMarketOpen Choice routing."""
        reading = self._clock_port.get_clock()
        market_dt = reading.timestamp.astimezone(self._tz)
        session_date = market_dt.strftime("%Y-%m-%d")

        effective_open = reading.is_open or context.force_market_open or (
            not self._config.require_market_open
        )
        wait_seconds = 0
        if effective_open:
            wait_seconds = (
                context.wait_seconds_override
                if context.wait_seconds_override is not None
                else self._config.post_open_wait_seconds
            )

        reason = (
            "market_open"
            if reading.is_open
            else ("forced_open" if effective_open else "market_closed")
        )
        return MarketClockOutput(
            run_id=context.run_id,
            market_open=effective_open,
            session_date=session_date,
            wait_seconds=wait_seconds,
            checked_at_utc=utc_now_iso(),
            clock_source=reading.source,
            reason=reason,
            next_open=reading.next_open.isoformat() if reading.next_open else None,
            next_close=reading.next_close.isoformat() if reading.next_close else None,
        )


class QuantitativeSignalGenerator:
    """Default SignalGeneratorPort combining regime classifier and composite quant evaluator."""

    def __init__(self, *, config: WorkflowConfig) -> None:
        self._config = config
        self._regime_classifier = RealizedVolRegimeClassifier(
            outlier_sigma_threshold=config.outlier_sigma_threshold
        )
        self._evaluator = CompositeQuantEvaluator(
            signals=[MomentumSignalGenerator(), MeanReversionSignalGenerator()],
            weights={"momentum": 0.70, "mean_reversion": 0.30},
        )

    def evaluate_symbol(self, symbol: str, bars: Sequence[Bar]) -> SignalProposal:
        sym = symbol.upper()
        deduped = deduplicate_daily_bars(bars)
        if not deduped:
            raise ValueError(f"No valid OHLCV bars available for symbol '{sym}'.")

        assessment = self._regime_classifier.classify(deduped)
        composite = self._evaluator.evaluate(sym, deduped)
        latest_price = round(float(deduped[-1].close), 4)

        if (
            composite.composite_score >= self._config.buy_signal_threshold
            and composite.composite_confidence >= self._config.min_signal_confidence
        ):
            side: str = "BUY"
            rationale = (
                f"Bullish quant composite {composite.composite_score:+.3f} "
                f"(conf={composite.composite_confidence:.2f}, regime={assessment.regime.value})."
            )
        elif (
            composite.composite_score <= -self._config.sell_signal_threshold
            and composite.composite_confidence >= self._config.min_signal_confidence
        ):
            side = "SELL"
            rationale = (
                f"Bearish quant composite {composite.composite_score:+.3f} "
                f"(conf={composite.composite_confidence:.2f}, regime={assessment.regime.value})."
            )
        else:
            side = "HOLD"
            rationale = (
                f"Neutral quant composite {composite.composite_score:+.3f} "
                f"(conf={composite.composite_confidence:.2f}, regime={assessment.regime.value})."
            )

        return SignalProposal(
            symbol=sym,
            side=side,  # type: ignore[arg-type]
            composite_score=composite.composite_score,
            confidence=composite.composite_confidence,
            latest_price=latest_price,
            regime=assessment.regime,
            realized_vol_20d=assessment.realized_vol_20d,
            baseline_vol_60d=assessment.baseline_vol_60d,
            vol_ratio=assessment.vol_ratio,
            atr_14=assessment.atr_14,
            signal_breakdown=composite.breakdown_map(),
            rationale=rationale,
        )


class SignalEvaluationStageService:
    """Stage 2 service: EvaluateSignals (batched across configured watchlist)."""

    def __init__(
        self,
        *,
        market_data_port: MarketDataPort,
        signal_generator: SignalGeneratorPort,
        config: WorkflowConfig,
    ) -> None:
        self._market_data = market_data_port
        self._signal_generator = signal_generator
        self._config = config
        self._regime_classifier = RealizedVolRegimeClassifier(
            outlier_sigma_threshold=config.outlier_sigma_threshold
        )

    def evaluate_signals(self, clock_output: MarketClockOutput) -> SignalEvaluationOutput:
        """Load watchlist market data, classify volatility regime, and build trade proposals."""
        bars_by_symbol: dict[str, list[Bar]] = {}
        symbols_to_load = list(
            dict.fromkeys([self._config.benchmark_symbol, *self._config.watchlist])
        )
        for symbol in symbols_to_load:
            raw_bars = self._market_data.get_daily_bars(
                symbol,
                limit=self._config.lookback_bars,
            )
            bars_by_symbol[symbol] = deduplicate_daily_bars(raw_bars)

        proxy_bars = bars_by_symbol.get(self._config.benchmark_symbol, [])
        proxy_assessment = self._regime_classifier.classify(proxy_bars)
        regime_diagnostics = RegimeDiagnostics(
            proxy_symbol=self._config.benchmark_symbol,
            regime=proxy_assessment.regime,
            realized_vol_20d=proxy_assessment.realized_vol_20d,
            baseline_vol_60d=proxy_assessment.baseline_vol_60d,
            vol_ratio=proxy_assessment.vol_ratio,
            atr_14=proxy_assessment.atr_14,
            latest_daily_return=proxy_assessment.latest_daily_return,
            latest_return_zscore=proxy_assessment.latest_return_zscore,
            outlier_triggered=proxy_assessment.outlier_triggered,
            bars_used=proxy_assessment.bars_used,
        )

        proposals: list[SignalProposal] = []
        for symbol in self._config.watchlist:
            bars = bars_by_symbol.get(symbol, [])
            if not bars:
                logger.warning("Skipping symbol %s with zero market bars.", symbol)
                continue
            proposals.append(self._signal_generator.evaluate_symbol(symbol, bars))

        return SignalEvaluationOutput(
            run_id=clock_output.run_id,
            session_date=clock_output.session_date,
            evaluated_at_utc=utc_now_iso(),
            market_regime=proxy_assessment.regime,
            regime_diagnostics=regime_diagnostics,
            watchlist=list(self._config.watchlist),
            proposals=proposals,
        )


class DeterministicWorkflowRiskEngine:
    """Deterministic portfolio/risk guardrail engine implementing RiskEnginePort."""

    def __init__(self, *, config: WorkflowConfig) -> None:
        self._config = config

    def evaluate(
        self,
        signal_output: SignalEvaluationOutput,
        account: AccountSnapshot,
        *,
        existing_order_keys: set[str],
    ) -> RiskGateOutput:
        approved: list[ApprovedOrder] = []
        rejected: list[RejectedProposal] = []

        if not self._config.paper_only:
            for proposal in signal_output.proposals:
                rejected.append(
                    RejectedProposal(
                        symbol=proposal.symbol,
                        requested_side=proposal.side,
                        rule_code="RULE_PAPER_ONLY_VIOLATION",
                        reason="PAPER_ONLY must be True; live trading is strictly prohibited.",
                    )
                )
            return RiskGateOutput(
                run_id=signal_output.run_id,
                session_date=signal_output.session_date,
                market_regime=signal_output.market_regime,
                regime_diagnostics=signal_output.regime_diagnostics,
                portfolio_equity=account.equity,
                portfolio_cash=account.cash,
                daily_drawdown_pct=account.daily_drawdown_pct,
                approved_orders=[],
                rejected_reasons=rejected,
            )

        allowlist = set(self._config.watchlist)
        equity = float(account.equity)
        remaining_cash = float(account.cash)
        drawdown = float(account.daily_drawdown_pct)
        existing_exposure = sum(pos.market_value for pos in account.positions.values())
        cumulative_new_exposure = 0.0
        max_total_exposure = equity * self._config.max_total_exposure_pct

        for proposal in signal_output.proposals:
            sym = proposal.symbol.upper()

            if sym not in allowlist:
                rejected.append(
                    RejectedProposal(
                        symbol=sym,
                        requested_side=proposal.side,
                        rule_code="RULE_TICKER_NOT_ALLOWED",
                        reason=f"Symbol {sym} is outside configured allowlist.",
                    )
                )
                continue

            if proposal.side == "HOLD":
                rejected.append(
                    RejectedProposal(
                        symbol=sym,
                        requested_side="HOLD",
                        rule_code="HOLD_NO_ACTION",
                        reason="Signal is HOLD; no order generated.",
                    )
                )
                continue

            idempotency_key = build_order_idempotency_key(
                run_id=signal_output.run_id,
                session_date=signal_output.session_date,
                symbol=sym,
                side=proposal.side,
            )
            if idempotency_key in existing_order_keys:
                rejected.append(
                    RejectedProposal(
                        symbol=sym,
                        requested_side=proposal.side,
                        rule_code="RULE_DUPLICATE_RUN_ORDER",
                        reason=f"Order idempotency key '{idempotency_key}' was already recorded.",
                    )
                )
                continue

            if proposal.confidence < self._config.min_signal_confidence:
                rejected.append(
                    RejectedProposal(
                        symbol=sym,
                        requested_side=proposal.side,
                        rule_code="RULE_LOW_CONFIDENCE",
                        reason=(
                            f"Signal confidence {proposal.confidence:.2f} below threshold "
                            f"{self._config.min_signal_confidence:.2f}."
                        ),
                    )
                )
                continue

            position = account.positions.get(sym)

            # Risk-reducing SELL exits bypass drawdown/stress BUY halts.
            if proposal.side == "SELL":
                if position is None or position.quantity <= 0:
                    rejected.append(
                        RejectedProposal(
                            symbol=sym,
                            requested_side="SELL",
                            rule_code="RULE_NO_OPEN_POSITION",
                            reason=f"Cannot SELL {sym}; no open position exists.",
                        )
                    )
                    continue
                notional = round(position.quantity * proposal.latest_price, 4)
                approved.append(
                    ApprovedOrder(
                        idempotency_key=idempotency_key,
                        symbol=sym,
                        side="SELL",
                        quantity=round(position.quantity, 6),
                        reference_price=proposal.latest_price,
                        notional=notional,
                        stop_loss_price=None,
                        stop_loss_pct=None,
                        regime=proposal.regime,
                        regime_multiplier=REGIME_MULTIPLIERS.get(proposal.regime, 1.0),
                        vol_target_multiplier=1.0,
                        composite_score=proposal.composite_score,
                        confidence=proposal.confidence,
                        realized_vol_20d=proposal.realized_vol_20d,
                        baseline_vol_60d=proposal.baseline_vol_60d,
                        vol_ratio=proposal.vol_ratio,
                        atr_14=proposal.atr_14,
                        signal_breakdown=dict(proposal.signal_breakdown),
                        paper_only=True,
                        reason=f"Approved risk-reducing exit of {position.quantity:.4f} {sym}.",
                    )
                )
                continue

            # BUY guardrails
            if not math.isfinite(drawdown) or drawdown >= self._config.daily_drawdown_limit_pct:
                rejected.append(
                    RejectedProposal(
                        symbol=sym,
                        requested_side="BUY",
                        rule_code="RULE_DAILY_DRAWDOWN_KILLSWITCH",
                        reason=(
                            f"Daily drawdown {drawdown * 100:.2f}% >= limit "
                            f"{self._config.daily_drawdown_limit_pct * 100:.2f}%."
                        ),
                    )
                )
                continue

            effective_regime = (
                VolatilityRegime.STRESS
                if (
                    signal_output.market_regime == VolatilityRegime.STRESS
                    or proposal.regime == VolatilityRegime.STRESS
                )
                else (
                    VolatilityRegime.ELEVATED_VOL
                    if (
                        signal_output.market_regime == VolatilityRegime.ELEVATED_VOL
                        or proposal.regime == VolatilityRegime.ELEVATED_VOL
                    )
                    else VolatilityRegime.NORMAL
                )
            )

            if effective_regime == VolatilityRegime.STRESS:
                rejected.append(
                    RejectedProposal(
                        symbol=sym,
                        requested_side="BUY",
                        rule_code="RULE_STRESS_REGIME_BLOCKED",
                        reason=f"New BUY orders blocked during STRESS regime for {sym}.",
                    )
                )
                continue

            if proposal.composite_score <= 0.0:
                rejected.append(
                    RejectedProposal(
                        symbol=sym,
                        requested_side="BUY",
                        rule_code="RULE_NEGATIVE_SIGNAL",
                        reason=f"Composite score {proposal.composite_score:+.3f} is not bullish.",
                    )
                )
                continue

            regime_mult = REGIME_MULTIPLIERS.get(effective_regime, 1.0)
            base_notional = equity * self._config.max_position_pct
            if proposal.realized_vol_20d > _EPS:
                raw_vol_mult = self._config.quant_target_annual_vol / proposal.realized_vol_20d
                vol_mult = max(0.25, min(1.25, raw_vol_mult))
            else:
                vol_mult = 1.0

            vol_targeted_notional = base_notional * vol_mult * regime_mult
            if proposal.atr_14 > _EPS:
                atr_shares = (equity * self._config.quant_risk_per_trade) / (2.0 * proposal.atr_14)
                atr_risk_notional = atr_shares * proposal.latest_price * regime_mult
            else:
                atr_risk_notional = vol_targeted_notional

            single_pos_cap = equity * self._config.max_position_pct
            existing_symbol_value = position.market_value if position else 0.0
            symbol_headroom = max(0.0, single_pos_cap - existing_symbol_value)
            if symbol_headroom <= 1.0:
                rejected.append(
                    RejectedProposal(
                        symbol=sym,
                        requested_side="BUY",
                        rule_code="RULE_MAX_POSITION_CAP",
                        reason=(
                            f"Existing position ${existing_symbol_value:,.2f} already meets "
                            f"{self._config.max_position_pct * 100:.1f}% single-position cap."
                        ),
                    )
                )
                continue

            portfolio_headroom = max(
                0.0, max_total_exposure - (existing_exposure + cumulative_new_exposure)
            )
            if portfolio_headroom <= 1.0:
                rejected.append(
                    RejectedProposal(
                        symbol=sym,
                        requested_side="BUY",
                        rule_code="RULE_MAX_PORTFOLIO_EXPOSURE",
                        reason=(
                            f"Total portfolio exposure cap "
                            f"({self._config.max_total_exposure_pct * 100:.0f}%) reached."
                        ),
                    )
                )
                continue

            sized_notional = round(
                min(vol_targeted_notional, atr_risk_notional, symbol_headroom, portfolio_headroom),
                4,
            )
            if sized_notional <= 1.0:
                rejected.append(
                    RejectedProposal(
                        symbol=sym,
                        requested_side="BUY",
                        rule_code="RULE_ZERO_SIZED_NOTIONAL",
                        reason="Volatility-targeted sizing produced negligible order notional.",
                    )
                )
                continue

            if sized_notional > remaining_cash + 1e-4:
                rejected.append(
                    RejectedProposal(
                        symbol=sym,
                        requested_side="BUY",
                        rule_code="RULE_INSUFFICIENT_CASH",
                        reason=(
                            f"Sized notional ${sized_notional:,.2f} exceeds remaining cash "
                            f"${remaining_cash:,.2f}."
                        ),
                    )
                )
                continue

            stop_pct = self._config.default_stop_loss_pct
            if not (self._config.min_stop_loss_pct <= stop_pct <= self._config.max_stop_loss_pct):
                rejected.append(
                    RejectedProposal(
                        symbol=sym,
                        requested_side="BUY",
                        rule_code="RULE_INVALID_STOP_LOSS",
                        reason="Configured default_stop_loss_pct outside safe bounds.",
                    )
                )
                continue

            stop_loss_price = round(proposal.latest_price * (1.0 - stop_pct), 4)
            qty = round(sized_notional / proposal.latest_price, 6)
            remaining_cash = round(remaining_cash - sized_notional, 4)
            cumulative_new_exposure += sized_notional

            approved.append(
                ApprovedOrder(
                    idempotency_key=idempotency_key,
                    symbol=sym,
                    side="BUY",
                    quantity=qty,
                    reference_price=proposal.latest_price,
                    notional=sized_notional,
                    stop_loss_price=stop_loss_price,
                    stop_loss_pct=stop_pct,
                    regime=effective_regime,
                    regime_multiplier=regime_mult,
                    vol_target_multiplier=round(vol_mult, 6),
                    composite_score=proposal.composite_score,
                    confidence=proposal.confidence,
                    realized_vol_20d=proposal.realized_vol_20d,
                    baseline_vol_60d=proposal.baseline_vol_60d,
                    vol_ratio=proposal.vol_ratio,
                    atr_14=proposal.atr_14,
                    signal_breakdown=dict(proposal.signal_breakdown),
                    paper_only=True,
                    reason=(
                        f"Approved vol-targeted BUY {qty:.4f} {sym} (~${sized_notional:,.2f}) "
                        f"under {effective_regime.value} (mult={regime_mult:.2f}) "
                        f"with stop-loss ${stop_loss_price:,.2f}."
                    ),
                )
            )

        return RiskGateOutput(
            run_id=signal_output.run_id,
            session_date=signal_output.session_date,
            evaluated_at_utc=utc_now_iso(),
            market_regime=signal_output.market_regime,
            regime_diagnostics=signal_output.regime_diagnostics,
            portfolio_equity=equity,
            portfolio_cash=float(account.cash),
            daily_drawdown_pct=drawdown,
            approved_orders=approved,
            rejected_reasons=rejected,
        )


class RiskGateStageService:
    """Stage 3 service: RunRiskGate (read-only portfolio & duplicate-run checks)."""

    def __init__(
        self,
        *,
        portfolio_port: PortfolioReadPort,
        risk_engine: RiskEnginePort,
        state_store: StateStorePort,
        config: WorkflowConfig,
        sheet_logger: TradeSheetLoggerPort | None = None,
    ) -> None:
        self._portfolio_port = portfolio_port
        self._risk_engine = risk_engine
        self._state_store = state_store
        self._config = config
        self._sheet_logger = sheet_logger

    def run_risk_gate(self, signal_output: SignalEvaluationOutput) -> RiskGateOutput:
        """Evaluate proposals against deterministic risk guardrails and duplicate-run state."""
        account = self._portfolio_port.get_account_snapshot()

        candidate_keys = [
            build_order_idempotency_key(
                run_id=signal_output.run_id,
                session_date=signal_output.session_date,
                symbol=proposal.symbol,
                side=proposal.side,
            )
            for proposal in signal_output.proposals
            if proposal.side in ("BUY", "SELL")
        ]

        existing_keys: set[str] = set()
        if candidate_keys:
            existing_keys = self._state_store.batch_exists(
                namespace=self._config.state_store_namespace,
                entity_type="order_execution",
                item_ids=candidate_keys,
            )

        prior_run = self._state_store.get_item(
            namespace=self._config.state_store_namespace,
            entity_type="session_run",
            item_id=f"{signal_output.session_date}:{signal_output.run_id}",
        )
        if prior_run is not None:
            existing_keys.update(candidate_keys)

        risk_output = self._risk_engine.evaluate(
            signal_output,
            account,
            existing_order_keys=existing_keys,
        )

        if (
            self._sheet_logger is not None
            and not self._config.dry_run
            and risk_output.rejected_reasons
        ):
            try:
                rows = build_rejected_sheet_rows(
                    signal_output,
                    risk_output,
                    paper_only=self._config.paper_only,
                )
                if rows:
                    self._sheet_logger.log_decisions_and_trades(rows)
            except Exception as exc:
                logger.warning(
                    "Non-blocking Google Sheets logging failed in RunRiskGate: %s: %s",
                    type(exc).__name__,
                    exc,
                )

        return risk_output


class OrderExecutionStageService:
    """Stage 4 service: ExecuteOrders (idempotent broker submission + state persistence)."""

    def __init__(
        self,
        *,
        broker_port: BrokerExecutionPort,
        state_store: StateStorePort,
        notifier: NotifierPort,
        config: WorkflowConfig,
        sheet_logger: TradeSheetLoggerPort | None = None,
    ) -> None:
        self._broker_port = broker_port
        self._state_store = state_store
        self._notifier = notifier
        self._config = config
        self._sheet_logger = sheet_logger

    def execute_orders(self, risk_output: RiskGateOutput) -> OrderExecutionOutput:
        """Submit approved orders idempotently and persist execution state."""
        if not self._config.paper_only:
            raise ConfigurationError("PAPER_ONLY must be True in ExecuteOrders.")
        if not self._config.order_execution_enabled:
            raise ConfigurationError("ORDER_EXECUTION_ENABLED must be True in ExecuteOrders.")

        canonical_orders: list[ApprovedOrder] = []
        for order in risk_output.approved_orders:
            expected_key = build_order_idempotency_key(
                run_id=risk_output.run_id,
                session_date=risk_output.session_date,
                symbol=order.symbol,
                side=order.side,
            )
            canonical_orders.append(
                order.model_copy(update={"idempotency_key": expected_key})
            )

        all_keys = [order.idempotency_key for order in canonical_orders]
        already_executed = self._state_store.batch_exists(
            namespace=self._config.state_store_namespace,
            entity_type="order_execution",
            item_ids=all_keys,
        )

        executions: list[ExecutedOrderRecord] = []
        items_to_persist: list[StateStorePutItem] = []
        ttl_epoch = int(time.time()) + STATE_STORE_TTL_SECONDS

        submitted_count = 0
        deduplicated_count = 0
        failed_count = 0

        for order in canonical_orders:
            if order.idempotency_key in already_executed:
                deduplicated_count += 1
                executions.append(
                    ExecutedOrderRecord(
                        idempotency_key=order.idempotency_key,
                        broker_mode=self._broker_port.mode,
                        broker_order_id=order.idempotency_key,
                        symbol=order.symbol,
                        side=order.side,
                        quantity=0.0,
                        fill_price=order.reference_price,
                        notional=0.0,
                        stop_loss_price=order.stop_loss_price,
                        status="deduplicated",
                        deduplicated=True,
                        message="Skipped duplicate order already recorded in state store.",
                    )
                )
                continue

            submission = self._broker_port.submit_order(order)
            is_dedup = submission.status == "deduplicated"
            if is_dedup:
                deduplicated_count += 1
            elif submission.status == "rejected":
                failed_count += 1
            else:
                submitted_count += 1

            record = ExecutedOrderRecord(
                idempotency_key=order.idempotency_key,
                broker_mode=submission.broker_mode,
                broker_order_id=submission.broker_order_id,
                symbol=order.symbol,
                side=order.side,
                quantity=submission.filled_quantity,
                fill_price=submission.fill_price,
                notional=round(submission.filled_quantity * submission.fill_price, 4),
                stop_loss_price=order.stop_loss_price,
                status=submission.status,
                deduplicated=is_dedup,
                message=submission.message,
            )
            executions.append(record)
            items_to_persist.append(
                StateStorePutItem(
                    item_id=order.idempotency_key,
                    payload=record.model_dump(mode="json"),
                    ttl_epoch=ttl_epoch,
                )
            )

        state_persisted = False
        if items_to_persist:
            stored = self._state_store.batch_put(
                namespace=self._config.state_store_namespace,
                entity_type="order_execution",
                items=items_to_persist,
            )
            state_persisted = stored > 0

        run_stored = self._state_store.put_item(
            namespace=self._config.state_store_namespace,
            entity_type="session_run",
            item=StateStorePutItem(
                item_id=f"{risk_output.session_date}:{risk_output.run_id}",
                payload={
                    "run_id": risk_output.run_id,
                    "session_date": risk_output.session_date,
                    "submitted_count": submitted_count,
                    "deduplicated_count": deduplicated_count,
                    "failed_count": failed_count,
                    "executed_at_utc": utc_now_iso(),
                },
                ttl_epoch=ttl_epoch,
            ),
        )
        state_persisted = state_persisted or run_stored

        notification_sent = False
        if self._config.enable_execution_summary_email and executions:
            lines = [
                f"Trading-Lab Paper Execution Summary ({risk_output.session_date})",
                f"Run ID: {risk_output.run_id}",
                f"Market Regime: {risk_output.market_regime.value}",
                f"Broker Mode: {self._broker_port.mode}",
                f"Submitted: {submitted_count} | Deduplicated: {deduplicated_count} | "
                f"Failed: {failed_count}",
                "",
            ]
            for item in executions:
                lines.append(
                    f"- {item.side} {item.quantity:.4f} {item.symbol} @ ${item.fill_price:,.2f} "
                    f"[{item.status}] (key={item.idempotency_key})"
                )
            self._notifier.send_email_notification(
                EmailNotificationPayload(
                    subject=(
                        f"[Trading-Lab] {risk_output.session_date}: "
                        f"{submitted_count} paper order(s) executed"
                    ),
                    body="\n".join(lines),
                    body_format="text",
                    metadata={
                        "service": self._config.service_slug,
                        "run_id": risk_output.run_id,
                        "session_date": risk_output.session_date,
                        "submitted_count": submitted_count,
                    },
                )
            )
            notification_sent = True

        output = OrderExecutionOutput(
            run_id=risk_output.run_id,
            session_date=risk_output.session_date,
            executed_at_utc=utc_now_iso(),
            broker_mode=self._broker_port.mode,
            submitted_count=submitted_count,
            deduplicated_count=deduplicated_count,
            failed_count=failed_count,
            state_persisted=state_persisted,
            notification_sent=notification_sent,
            executions=executions,
        )

        if (
            self._sheet_logger is not None
            and not self._config.dry_run
            and executions
        ):
            try:
                rows = build_executed_sheet_rows(
                    risk_output,
                    output,
                    canonical_orders,
                    paper_only=self._config.paper_only,
                )
                if rows:
                    self._sheet_logger.log_decisions_and_trades(rows)
            except Exception as exc:
                logger.warning(
                    "Non-blocking Google Sheets logging failed in ExecuteOrders: %s: %s",
                    type(exc).__name__,
                    exc,
                )

        return output
