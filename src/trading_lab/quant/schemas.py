"""Typed Pydantic schemas for the modular shadow-mode quantitative layer."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field

from trading_lab.domain.models import Bar, new_id, utc_now

# Reuse the canonical Bar model so existing OHLCV records satisfy quant ports directly.
OhlcvBar = Bar


class VolatilityRegime(StrEnum):
    """Market volatility regime classification."""

    NORMAL = "NORMAL"
    ELEVATED_VOL = "ELEVATED_VOL"
    STRESS = "STRESS"


class SignalReading(BaseModel):
    """Normalized output produced by a pluggable QuantSignalPort."""

    signal_name: str
    symbol: str
    score: float = Field(ge=-1.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    metadata: dict[str, float] = Field(default_factory=dict)


class CompositeQuantResult(BaseModel):
    """Aggregated weighted score and per-signal breakdown from CompositeQuantEvaluator."""

    symbol: str
    composite_score: float = Field(ge=-1.0, le=1.0)
    composite_confidence: float = Field(ge=0.0, le=1.0)
    signals: list[SignalReading] = Field(default_factory=list)
    weights: dict[str, float] = Field(default_factory=dict)

    def breakdown_map(self) -> dict[str, float]:
        """Return compact mapping of signal_name -> bounded score."""
        return {reading.signal_name: reading.score for reading in self.signals}


class RegimeAssessment(BaseModel):
    """Deterministic volatility regime and shock diagnostics."""

    regime: VolatilityRegime
    realized_vol_20d: float = Field(ge=0.0)
    baseline_vol_60d: float = Field(ge=0.0)
    vol_ratio: float = Field(ge=0.0)
    atr_14: float = Field(ge=0.0)
    latest_daily_return: float = 0.0
    latest_return_zscore: float = 0.0
    outlier_triggered: bool = False
    bars_used: int = Field(ge=0)


class SizingRecommendation(BaseModel):
    """Volatility-targeted and ATR-risk position sizing recommendation."""

    regime: VolatilityRegime
    regime_multiplier: float = Field(gt=0.0, le=1.0)
    vol_target_multiplier: float = Field(ge=0.0)
    vol_targeted_notional: float = Field(ge=0.0)
    atr_risk_notional: float = Field(ge=0.0)
    recommended_notional: float = Field(ge=0.0)
    recommended_quantity: float = Field(ge=0.0)
    realized_vol_20d: float = Field(ge=0.0)
    atr_14: float = Field(ge=0.0)


class ShadowEvaluationRecord(BaseModel):
    """Persisted side-by-side record comparing live qwen3 vs shadow quant decisions."""

    id: str = Field(default_factory=new_id)
    evaluated_at: datetime = Field(default_factory=utc_now)
    symbol: str
    thesis_id: str
    risk_decision_id: str | None = None
    gate_mode: str = "shadow"
    live_action: str
    live_approved: bool
    live_notional: float = 0.0
    volatility_regime: VolatilityRegime
    realized_vol_20d: float = 0.0
    baseline_vol_60d: float = 0.0
    atr_14: float = 0.0
    composite_score: float = Field(default=0.0, ge=-1.0, le=1.0)
    composite_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    signal_breakdown: dict[str, float] = Field(default_factory=dict)
    shadow_approved: bool
    shadow_notional: float = 0.0
    shadow_reason: str = ""
    market_proxy_symbol: str = "SPY"
    market_proxy_regime: VolatilityRegime | None = None


class ReturnObservation(BaseModel):
    """Single return observation annotated with exogenous black-swan outlier diagnostics."""

    timestamp: datetime
    label: str
    raw_return: float
    rolling_daily_vol: float = Field(ge=0.0)
    z_score: float = 0.0
    is_exogenous_outlier: bool = False
    winsorized_return: float = 0.0


class OutlierAnalysisResult(BaseModel):
    """Deterministic pre-processing output passed to weekly reflection."""

    sigma_threshold: float = Field(gt=0.0)
    rolling_daily_vol: float = Field(ge=0.0)
    observations: list[ReturnObservation] = Field(default_factory=list)
    outlier_count: int = Field(default=0, ge=0)
    raw_return_pct: float = 0.0
    winsorized_return_pct: float = 0.0
    raw_pnl_dollars: float = 0.0
    winsorized_pnl_dollars: float = 0.0


class ReflectionGuardrailAudit(BaseModel):
    """Additive persistence record capturing outlier & weight-clamping counts per reflection."""

    reflection_id: str
    created_at: datetime = Field(default_factory=utc_now)
    outlier_events_count: int = Field(default=0, ge=0)
    clamped_weights_count: int = Field(default=0, ge=0)
    clamped_weight_keys: list[str] = Field(default_factory=list)
    raw_return_pct: float = 0.0
    winsorized_return_pct: float = 0.0
    outlier_sigma_threshold: float = 3.0
    max_weekly_weight_delta: float = 0.10
