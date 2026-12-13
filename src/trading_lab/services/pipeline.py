"""End-to-end autonomous paper-trading cycle orchestrator."""

from __future__ import annotations

import asyncio
import logging

from trading_lab.config import TradingLabSettings
from trading_lab.domain.models import (
    CycleSummary,
    OrderRequest,
    PortfolioSnapshot,
    PositionRecord,
    ReflectionReport,
    RiskDecision,
    TradeAction,
    utc_now,
)
from trading_lab.interfaces.contracts import (
    BrokerExecutor,
    LLMThesisEngine,
    MarketDataProvider,
    NewsProvider,
    QuantitativeAnalyzer,
    ReflectionService,
    RiskGate,
    TradeLedgerRepository,
)
from trading_lab.quant.schemas import ShadowEvaluationRecord
from trading_lab.quant.shadow import ShadowQuantObserver
from trading_lab.scheduler.market_clock import (
    MarketClockGate,
    market_date_str,
    resolve_market_timezone,
)

logger = logging.getLogger(__name__)


class TradingPipelineOrchestrator:
    """Coordinates ingest -> quant -> LLM thesis -> RiskGate -> broker -> ledger -> snapshot."""

    def __init__(
        self,
        *,
        settings: TradingLabSettings,
        market_data: MarketDataProvider,
        news_provider: NewsProvider,
        quant_analyzer: QuantitativeAnalyzer,
        llm_engine: LLMThesisEngine,
        risk_gate: RiskGate,
        broker: BrokerExecutor,
        repository: TradeLedgerRepository,
        reflection_service: ReflectionService,
        shadow_observer: ShadowQuantObserver | None = None,
        market_clock_gate: MarketClockGate | None = None,
    ) -> None:
        self._settings = settings
        self._market_data = market_data
        self._news = news_provider
        self._quant = quant_analyzer
        self._llm = llm_engine
        self._risk_gate = risk_gate
        self._broker = broker
        self._repo = repository
        self._reflection = reflection_service
        self._shadow_observer = shadow_observer
        self._market_clock_gate = market_clock_gate
        self._lock = asyncio.Lock()

    async def run_trading_cycle(self) -> CycleSummary:
        async with self._lock:
            return await self._run_trading_cycle_locked()

    async def _run_trading_cycle_locked(self) -> CycleSummary:
        started_at = utc_now()
        if self._market_clock_gate is not None:
            gate_result = await asyncio.to_thread(self._market_clock_gate.check)
            if not gate_result.allowed:
                return CycleSummary(
                    started_at=started_at,
                    finished_at=utc_now(),
                    broker_mode=self._broker.mode,
                    symbols_processed=[],
                    theses_generated=0,
                    decisions_approved=0,
                    decisions_rejected=0,
                    orders_executed=0,
                    snapshot=self._repo.get_latest_snapshot(),
                    skipped=True,
                    skip_reason=gate_result.reason,
                    next_open=(
                        gate_result.clock.next_open if gate_result.clock is not None else None
                    ),
                )

        allowlist = self._settings.allowlist_symbols
        benchmark = self._settings.benchmark_symbol.upper()
        ingest_symbols = list(dict.fromkeys([*allowlist, benchmark]))

        bars_by_symbol = {}
        latest_prices: dict[str, float] = {}

        for symbol in ingest_symbols:
            bars = await self._market_data.get_daily_bars(
                symbol, limit=self._settings.lookback_bars
            )
            self._repo.upsert_bars(bars)
            bars_by_symbol[symbol] = bars
            if bars:
                latest_prices[symbol] = float(bars[-1].close)

        spy_price = latest_prices.get(benchmark, 500.0)
        initial_spy = self._repo.get_initial_spy_price()
        if initial_spy is None or initial_spy <= 0:
            self._repo.set_initial_spy_price(spy_price)
            initial_spy = spy_price

        heuristics = self._repo.get_latest_heuristics()

        theses_generated = 0
        decisions_approved = 0
        decisions_rejected = 0
        orders_executed = 0

        for symbol in allowlist:
            bars = bars_by_symbol.get(symbol, [])
            if len(bars) < 50:
                logger.warning("Skipping %s: insufficient bars (%d)", symbol, len(bars))
                continue

            indicators = self._quant.compute_indicators(symbol, bars)
            news = await self._news.get_recent_news(symbol, limit=5)

            positions = await self._broker.get_positions(latest_prices)
            pos_map: dict[str, PositionRecord] = {p.symbol: p for p in positions}
            current_position = pos_map.get(symbol)
            cash = await self._broker.get_account_cash()

            current_snapshot = self._build_snapshot(
                cash=cash,
                positions=positions,
                spy_price=spy_price,
                initial_spy=initial_spy,
            )

            thesis = await self._llm.generate_thesis(
                indicators=indicators,
                news=news,
                heuristics=heuristics,
                current_position=current_position,
            )
            self._repo.save_thesis(thesis)
            theses_generated += 1

            decision = self._risk_gate.evaluate(
                thesis=thesis,
                indicators=indicators,
                snapshot=current_snapshot,
                current_position=current_position,
                broker_mode=self._broker.mode,
            )

            # Evaluate quant layer (non-blocking in shadow mode; tightening-only in active mode).
            quant_eval: ShadowEvaluationRecord | None = None
            if self._shadow_observer is not None:
                try:
                    quant_eval = self._shadow_observer.observe(
                        thesis=thesis,
                        decision=decision,
                        equity=current_snapshot.equity,
                        price=indicators.latest_close,
                    )
                except Exception as exc:
                    logger.warning(
                        "Non-blocking quant observer error for %s: %s",
                        symbol,
                        exc,
                    )

            effective_decision = self._apply_active_quant_gate(
                decision=decision,
                quant_eval=quant_eval,
                reference_price=indicators.latest_close,
            )
            self._repo.save_risk_decision(effective_decision)

            if effective_decision.approved:
                decisions_approved += 1
                order_req = OrderRequest(
                    thesis_id=thesis.id,
                    risk_decision_id=effective_decision.id,
                    symbol=symbol,
                    action=thesis.action,
                    quantity=effective_decision.approved_quantity,
                    reference_price=indicators.latest_close,
                    stop_loss_price=effective_decision.approved_stop_loss_price,
                    stop_loss_pct=thesis.stop_loss_pct,
                    paper_only=self._settings.paper_only,
                )
                execution = await self._broker.execute_order(order_req)
                self._repo.save_execution(execution)
                if execution.status in {"filled", "submitted", "accepted", "new"}:
                    orders_executed += 1
            elif effective_decision.rule_code != "HOLD_NO_ACTION":
                decisions_rejected += 1

        final_positions = await self._broker.get_positions(latest_prices)
        final_cash = await self._broker.get_account_cash()
        final_snapshot = self._build_snapshot(
            cash=final_cash,
            positions=final_positions,
            spy_price=spy_price,
            initial_spy=initial_spy,
        )
        self._repo.save_snapshot(final_snapshot)

        return CycleSummary(
            started_at=started_at,
            finished_at=utc_now(),
            broker_mode=self._broker.mode,
            symbols_processed=allowlist,
            theses_generated=theses_generated,
            decisions_approved=decisions_approved,
            decisions_rejected=decisions_rejected,
            orders_executed=orders_executed,
            snapshot=final_snapshot,
        )

    async def run_weekly_reflection(self, window_days: int = 7) -> ReflectionReport:
        async with self._lock:
            return await self._reflection.run_weekly_reflection(window_days=window_days)

    def _apply_active_quant_gate(
        self,
        *,
        decision: RiskDecision,
        quant_eval: ShadowEvaluationRecord | None,
        reference_price: float,
    ) -> RiskDecision:
        """Apply tightening-only quant gate/sizing when QUANT_GATE_MODE='active'.

        DeterministicRiskGate remains the immutable safety authority: this method can
        never approve a rejected decision, block a risk-reducing SELL, remove stop-losses,
        or increase position size above RiskGate's approved cap.
        """
        if self._settings.quant_gate_mode != "active":
            return decision
        if quant_eval is None or not decision.approved:
            return decision
        if decision.requested_action != TradeAction.BUY:
            return decision

        if not quant_eval.shadow_approved or quant_eval.shadow_notional <= 0.0:
            return decision.model_copy(
                update={
                    "approved": False,
                    "rule_code": "RULE_QUANT_GATE_BLOCKED",
                    "reason": f"Active quant gate blocked BUY: {quant_eval.shadow_reason}",
                    "approved_quantity": 0.0,
                    "approved_stop_loss_price": None,
                }
            )

        if (
            reference_price > 0.0
            and quant_eval.shadow_notional < decision.requested_notional - 1e-4
        ):
            capped_notional = round(quant_eval.shadow_notional, 4)
            scaled_qty = min(
                decision.approved_quantity,
                round(capped_notional / reference_price, 6),
            )
            if scaled_qty <= 0.0:
                return decision.model_copy(
                    update={
                        "approved": False,
                        "rule_code": "RULE_QUANT_GATE_BLOCKED",
                        "reason": "Active quant sizing reduced BUY quantity to zero.",
                        "approved_quantity": 0.0,
                        "approved_stop_loss_price": None,
                    }
                )
            return decision.model_copy(
                update={
                    "rule_code": "APPROVED_QUANT_SIZED",
                    "reason": (
                        f"Active quant gate sized BUY {decision.symbol} from "
                        f"${decision.requested_notional:,.2f} to ${capped_notional:,.2f} "
                        f"({quant_eval.volatility_regime.value}, "
                        f"score={quant_eval.composite_score:+.2f}); "
                        f"mandatory stop-loss preserved at "
                        f"${decision.approved_stop_loss_price:,.2f}."
                        if decision.approved_stop_loss_price is not None
                        else f"Active quant gate sized BUY {decision.symbol} to "
                        f"${capped_notional:,.2f}."
                    ),
                    "requested_notional": capped_notional,
                    "approved_quantity": scaled_qty,
                }
            )

        return decision

    def _build_snapshot(
        self,
        *,
        cash: float,
        positions: list[PositionRecord],
        spy_price: float,
        initial_spy: float,
    ) -> PortfolioSnapshot:
        now = utc_now()
        positions_value = round(sum(p.market_value for p in positions), 4)
        equity = round(cash + positions_value, 4)

        market_tz = resolve_market_timezone(self._settings.scheduler_timezone)
        day_str = market_date_str(now, tz=market_tz)
        day_anchor = self._repo.get_day_anchor(day_str, equity)

        daily_return_pct = (
            round((equity - day_anchor) / day_anchor, 6) if day_anchor > 0 else 0.0
        )
        daily_drawdown_pct = (
            round(max(0.0, (day_anchor - equity) / day_anchor), 6) if day_anchor > 0 else 0.0
        )

        spy_ratio = (spy_price / initial_spy) if initial_spy > 0 else 1.0
        spy_benchmark_equity = round(self._settings.initial_cash * spy_ratio, 4)
        port_total_ret = (equity / self._settings.initial_cash) - 1.0
        spy_total_ret = spy_ratio - 1.0
        alpha_vs_spy_pct = round(port_total_ret - spy_total_ret, 6)

        return PortfolioSnapshot(
            timestamp=now,
            equity=equity,
            cash=round(cash, 4),
            positions_value=positions_value,
            daily_return_pct=daily_return_pct,
            daily_drawdown_pct=daily_drawdown_pct,
            spy_price=round(spy_price, 4),
            spy_benchmark_equity=spy_benchmark_equity,
            alpha_vs_spy_pct=alpha_vs_spy_pct,
            broker_mode=self._broker.mode,
        )
