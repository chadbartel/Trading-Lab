"""Volatility-targeted and ATR-risk deterministic position sizer."""

from __future__ import annotations

import math
from collections.abc import Sequence

from trading_lab.quant.regime import (
    annualized_realized_vol,
    compute_daily_returns,
    compute_wilder_atr,
    sort_bars,
)
from trading_lab.quant.schemas import OhlcvBar, SizingRecommendation, VolatilityRegime

_EPS = 1e-12

REGIME_MULTIPLIERS: dict[VolatilityRegime, float] = {
    VolatilityRegime.NORMAL: 1.0,
    VolatilityRegime.ELEVATED_VOL: 0.6,
    VolatilityRegime.STRESS: 0.25,
}


class VolatilityTargetPositionSizer:
    """Combines vol-target sizing, 2*ATR risk sizing, and regime multipliers."""

    def __init__(
        self,
        *,
        target_annual_vol: float = 0.15,
        risk_per_trade: float = 0.01,
        base_position_pct: float = 0.05,
        min_vol_multiplier: float = 0.25,
        max_vol_multiplier: float = 1.25,
        vol_window: int = 20,
        atr_period: int = 14,
    ) -> None:
        self._target_annual_vol = float(target_annual_vol)
        self._risk_per_trade = float(risk_per_trade)
        self._base_position_pct = float(base_position_pct)
        self._min_vol_multiplier = float(min_vol_multiplier)
        self._max_vol_multiplier = float(max_vol_multiplier)
        self._vol_window = vol_window
        self._atr_period = atr_period

    def size_position(
        self,
        equity: float,
        price: float,
        bars: Sequence[OhlcvBar],
        regime: VolatilityRegime,
    ) -> SizingRecommendation:
        regime_mult = REGIME_MULTIPLIERS.get(regime, 1.0)
        if (
            not math.isfinite(equity)
            or not math.isfinite(price)
            or equity <= 0.0
            or price <= 0.0
        ):
            return SizingRecommendation(
                regime=regime,
                regime_multiplier=regime_mult,
                vol_target_multiplier=0.0,
                vol_targeted_notional=0.0,
                atr_risk_notional=0.0,
                recommended_notional=0.0,
                recommended_quantity=0.0,
                realized_vol_20d=0.0,
                atr_14=0.0,
            )

        ordered = sort_bars(bars)
        closes = [float(b.close) for b in ordered]
        returns = compute_daily_returns(closes)
        realized_vol = annualized_realized_vol(returns[-self._vol_window :])
        atr_14 = compute_wilder_atr(ordered, period=self._atr_period)

        base_notional = equity * self._base_position_pct

        if realized_vol > _EPS:
            raw_vol_mult = self._target_annual_vol / realized_vol
            vol_mult = max(self._min_vol_multiplier, min(self._max_vol_multiplier, raw_vol_mult))
        else:
            vol_mult = 1.0

        vol_targeted_notional = base_notional * vol_mult * regime_mult

        if atr_14 > _EPS:
            atr_shares = (equity * self._risk_per_trade) / (2.0 * atr_14)
            atr_risk_notional = atr_shares * price * regime_mult
        else:
            atr_risk_notional = vol_targeted_notional

        max_cap_notional = base_notional * self._max_vol_multiplier * regime_mult
        recommended_notional = min(vol_targeted_notional, atr_risk_notional, max_cap_notional)
        recommended_notional = max(0.0, recommended_notional)
        recommended_qty = recommended_notional / price if price > _EPS else 0.0

        return SizingRecommendation(
            regime=regime,
            regime_multiplier=regime_mult,
            vol_target_multiplier=round(vol_mult, 6),
            vol_targeted_notional=round(vol_targeted_notional, 4),
            atr_risk_notional=round(atr_risk_notional, 4),
            recommended_notional=round(recommended_notional, 4),
            recommended_quantity=round(recommended_qty, 6),
            realized_vol_20d=round(realized_vol, 6),
            atr_14=round(atr_14, 6),
        )
