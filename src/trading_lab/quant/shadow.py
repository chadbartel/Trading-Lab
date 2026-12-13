"""Non-blocking shadow-mode quantitative observer for live qwen3 decisions."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from trading_lab.config import TradingLabSettings
from trading_lab.domain.models import RiskDecision, TradeAction, TradeThesis, utc_now
from trading_lab.quant.ports import (
    MarketBarsPort,
    PositionSizerPort,
    RegimeClassifierPort,
)
from trading_lab.quant.schemas import ShadowEvaluationRecord, VolatilityRegime
from trading_lab.quant.signals import CompositeQuantEvaluator

if TYPE_CHECKING:
    from trading_lab.interfaces.contracts import TradeLedgerRepository

logger = logging.getLogger(__name__)

_REGIME_SEVERITY: dict[VolatilityRegime, int] = {
    VolatilityRegime.NORMAL: 0,
    VolatilityRegime.ELEVATED_VOL: 1,
    VolatilityRegime.STRESS: 2,
}


def _stricter_regime(
    primary: VolatilityRegime,
    proxy: VolatilityRegime | None,
) -> VolatilityRegime:
    if proxy is None:
        return primary
    if _REGIME_SEVERITY[proxy] > _REGIME_SEVERITY[primary]:
        return proxy
    return primary


class ShadowQuantObserver:
    """Evaluates quant regime/signals/sizing in strict non-blocking shadow mode.

    When ``QUANT_GATE_MODE="shadow"``, any exception inside bar lookup, math, or persistence
    is caught and logged as a warning so live ``qwen3`` decisions and paper orders are never
    delayed, altered, or aborted.
    """

    def __init__(
        self,
        *,
        settings: TradingLabSettings,
        bars_port: MarketBarsPort,
        regime_classifier: RegimeClassifierPort,
        composite_evaluator: CompositeQuantEvaluator,
        position_sizer: PositionSizerPort,
        repository: TradeLedgerRepository,
        min_buy_composite_score: float = -0.15,
    ) -> None:
        self._settings = settings
        self._bars_port = bars_port
        self._regime_classifier = regime_classifier
        self._composite_evaluator = composite_evaluator
        self._position_sizer = position_sizer
        self._repo = repository
        self._min_buy_composite_score = float(min_buy_composite_score)

    def observe(
        self,
        *,
        thesis: TradeThesis,
        decision: RiskDecision,
        equity: float,
        price: float,
    ) -> ShadowEvaluationRecord | None:
        """Run shadow quant evaluation inside a strict non-blocking try/except boundary."""
        try:
            return self._evaluate_and_persist(
                thesis=thesis,
                decision=decision,
                equity=equity,
                price=price,
            )
        except Exception as exc:
            logger.warning(
                "ShadowQuantObserver failed for %s (thesis=%s, mode=%s): %s — "
                "live paper-trading loop unaffected.",
                thesis.symbol,
                thesis.id,
                self._settings.quant_gate_mode,
                exc,
            )
            return None

    def _evaluate_and_persist(
        self,
        *,
        thesis: TradeThesis,
        decision: RiskDecision,
        equity: float,
        price: float,
    ) -> ShadowEvaluationRecord:
        symbol = thesis.symbol.upper()
        proxy_symbol = self._settings.benchmark_symbol.upper()
        bar_limit = max(self._settings.lookback_bars, 90)

        bars = list(self._bars_port.get_recent_bars(symbol, limit=bar_limit))
        symbol_regime = self._regime_classifier.classify(bars)

        proxy_regime: VolatilityRegime | None = None
        if proxy_symbol == symbol:
            proxy_regime = symbol_regime.regime
        else:
            try:
                proxy_bars = list(self._bars_port.get_recent_bars(proxy_symbol, limit=bar_limit))
                if proxy_bars:
                    proxy_regime = self._regime_classifier.classify(proxy_bars).regime
            except Exception as proxy_exc:
                logger.warning(
                    "ShadowQuantObserver proxy bar fetch failed for %s: %s",
                    proxy_symbol,
                    proxy_exc,
                )

        effective_regime = _stricter_regime(symbol_regime.regime, proxy_regime)
        composite = self._composite_evaluator.evaluate(symbol, bars)
        sizing = self._position_sizer.size_position(
            equity=equity,
            price=price,
            bars=bars,
            regime=effective_regime,
        )

        shadow_approved, shadow_notional, shadow_reason = self._compute_shadow_decision(
            thesis=thesis,
            decision=decision,
            effective_regime=effective_regime,
            composite_score=composite.composite_score,
            recommended_notional=sizing.recommended_notional,
            equity=equity,
        )

        record = ShadowEvaluationRecord(
            evaluated_at=utc_now(),
            symbol=symbol,
            thesis_id=thesis.id,
            risk_decision_id=decision.id,
            gate_mode=self._settings.quant_gate_mode,
            live_action=thesis.action.value,
            live_approved=decision.approved,
            live_notional=round(decision.requested_notional, 4),
            volatility_regime=effective_regime,
            realized_vol_20d=symbol_regime.realized_vol_20d,
            baseline_vol_60d=symbol_regime.baseline_vol_60d,
            atr_14=symbol_regime.atr_14,
            composite_score=composite.composite_score,
            composite_confidence=composite.composite_confidence,
            signal_breakdown=composite.breakdown_map(),
            shadow_approved=shadow_approved,
            shadow_notional=round(shadow_notional, 4),
            shadow_reason=shadow_reason,
            market_proxy_symbol=proxy_symbol,
            market_proxy_regime=proxy_regime,
        )
        self._repo.save_shadow_evaluation(record)
        return record

    def _compute_shadow_decision(
        self,
        *,
        thesis: TradeThesis,
        decision: RiskDecision,
        effective_regime: VolatilityRegime,
        composite_score: float,
        recommended_notional: float,
        equity: float,
    ) -> tuple[bool, float, str]:
        if thesis.action == TradeAction.HOLD:
            return False, 0.0, "HOLD thesis — no shadow order."

        if not decision.approved:
            return (
                False,
                0.0,
                f"Live RiskGate rejected ({decision.rule_code}); shadow also rejects.",
            )

        if thesis.action == TradeAction.SELL:
            return (
                True,
                decision.requested_notional,
                "Risk-reducing SELL exit approved in shadow mode.",
            )

        # BUY evaluation in shadow mode.
        if effective_regime == VolatilityRegime.STRESS:
            return (
                False,
                0.0,
                "Shadow gate blocks BUY during STRESS volatility regime.",
            )

        if composite_score < self._min_buy_composite_score:
            return (
                False,
                0.0,
                (
                    f"Shadow gate blocks BUY: composite score {composite_score:+.2f} "
                    f"below floor {self._min_buy_composite_score:+.2f}."
                ),
            )

        max_allowed = max(0.0, equity * self._settings.max_position_pct)
        capped_notional = min(recommended_notional, max_allowed)
        if capped_notional <= 0.0:
            return False, 0.0, "Shadow vol-targeted notional is zero."

        return (
            True,
            capped_notional,
            (
                f"Shadow BUY approved in {effective_regime.value} regime "
                f"(score={composite_score:+.2f}, vol-targeted=${capped_notional:,.2f})."
            ),
        )
