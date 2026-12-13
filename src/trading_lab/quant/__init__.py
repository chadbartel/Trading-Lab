"""Modular shadow-mode quantitative analysis and outlier guardrail package."""

from __future__ import annotations

from typing import TYPE_CHECKING

from trading_lab.config import TradingLabSettings
from trading_lab.quant.guardrails import (
    OutlierGuardrailService,
    WeightClampResult,
    WeightDriftClamper,
)
from trading_lab.quant.ports import (
    MarketBarsPort,
    PositionSizerPort,
    QuantSignalPort,
    RegimeClassifierPort,
    RepositoryMarketBarsAdapter,
    deduplicate_daily_bars,
)
from trading_lab.quant.regime import RealizedVolRegimeClassifier
from trading_lab.quant.schemas import (
    CompositeQuantResult,
    OhlcvBar,
    OutlierAnalysisResult,
    ReflectionGuardrailAudit,
    RegimeAssessment,
    ReturnObservation,
    ShadowEvaluationRecord,
    SignalReading,
    SizingRecommendation,
    VolatilityRegime,
)
from trading_lab.quant.shadow import ShadowQuantObserver
from trading_lab.quant.signals import (
    CompositeQuantEvaluator,
    MeanReversionSignalGenerator,
    MomentumSignalGenerator,
)
from trading_lab.quant.sizing import VolatilityTargetPositionSizer

if TYPE_CHECKING:
    from trading_lab.interfaces.contracts import TradeLedgerRepository


def build_shadow_quant_observer(
    *,
    settings: TradingLabSettings,
    repository: TradeLedgerRepository,
    bars_port: MarketBarsPort | None = None,
) -> ShadowQuantObserver:
    """Construct the default dependency-injected ShadowQuantObserver stack."""
    effective_bars_port = bars_port or RepositoryMarketBarsAdapter(repository)
    regime_classifier = RealizedVolRegimeClassifier(
        outlier_sigma_threshold=settings.outlier_sigma_threshold,
    )
    composite_evaluator = CompositeQuantEvaluator(
        signals=[
            MomentumSignalGenerator(),
            MeanReversionSignalGenerator(),
        ],
        weights={
            "momentum": 0.60,
            "mean_reversion": 0.40,
        },
    )
    position_sizer = VolatilityTargetPositionSizer(
        target_annual_vol=settings.quant_target_annual_vol,
        risk_per_trade=settings.quant_risk_per_trade,
        base_position_pct=settings.max_position_pct,
    )
    return ShadowQuantObserver(
        settings=settings,
        bars_port=effective_bars_port,
        regime_classifier=regime_classifier,
        composite_evaluator=composite_evaluator,
        position_sizer=position_sizer,
        repository=repository,
    )


__all__ = [
    "CompositeQuantEvaluator",
    "CompositeQuantResult",
    "MarketBarsPort",
    "MeanReversionSignalGenerator",
    "MomentumSignalGenerator",
    "OhlcvBar",
    "OutlierAnalysisResult",
    "OutlierGuardrailService",
    "PositionSizerPort",
    "QuantSignalPort",
    "RealizedVolRegimeClassifier",
    "ReflectionGuardrailAudit",
    "RegimeAssessment",
    "RegimeClassifierPort",
    "RepositoryMarketBarsAdapter",
    "ReturnObservation",
    "ShadowEvaluationRecord",
    "ShadowQuantObserver",
    "SignalReading",
    "SizingRecommendation",
    "VolatilityRegime",
    "VolatilityTargetPositionSizer",
    "WeightClampResult",
    "WeightDriftClamper",
    "build_shadow_quant_observer",
    "deduplicate_daily_bars",
]
