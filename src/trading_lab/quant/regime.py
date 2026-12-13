"""Deterministic realized-volatility regime classifier and OHLCV math helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence

from trading_lab.quant.schemas import OhlcvBar, RegimeAssessment, VolatilityRegime

TRADING_DAYS_PER_YEAR = 252.0
_EPS = 1e-12


def sort_bars(bars: Sequence[OhlcvBar]) -> list[OhlcvBar]:
    """Return bars sorted ascending by timestamp."""
    return sorted(bars, key=lambda b: b.timestamp)


def compute_daily_returns(closes: Sequence[float]) -> list[float]:
    """Compute simple daily returns (C_t - C_{t-1}) / C_{t-1} for valid positive closes."""
    returns: list[float] = []
    for idx in range(1, len(closes)):
        prev = float(closes[idx - 1])
        curr = float(closes[idx])
        if math.isfinite(prev) and math.isfinite(curr) and prev > 0.0:
            returns.append((curr - prev) / prev)
    return returns


def sample_std(values: Sequence[float]) -> float:
    """Compute sample standard deviation (ddof=1), returning 0.0 when fewer than 2 values."""
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / float(n)
    variance = sum((v - mean) ** 2 for v in values) / float(n - 1)
    if not math.isfinite(variance) or variance <= 0.0:
        return 0.0
    return math.sqrt(variance)


def annualized_realized_vol(returns: Sequence[float]) -> float:
    """Compute annualized realized volatility std(returns) * sqrt(252)."""
    daily_std = sample_std(returns)
    return daily_std * math.sqrt(TRADING_DAYS_PER_YEAR)


def compute_wilder_atr(bars: Sequence[OhlcvBar], period: int = 14) -> float:
    """Compute 14-day Wilder ATR with TR = max(H-L, |H-prev_C|, |L-prev_C|)."""
    ordered = sort_bars(bars)
    if len(ordered) < 2:
        return 0.0

    true_ranges: list[float] = []
    for idx in range(1, len(ordered)):
        high = float(ordered[idx].high)
        low = float(ordered[idx].low)
        prev_close = float(ordered[idx - 1].close)
        if not all(math.isfinite(x) for x in (high, low, prev_close)):
            continue
        tr = max(
            high - low,
            abs(high - prev_close),
            abs(low - prev_close),
        )
        true_ranges.append(max(0.0, tr))

    if not true_ranges:
        return 0.0

    eff_period = min(period, len(true_ranges))
    atr = sum(true_ranges[:eff_period]) / float(eff_period)
    for tr in true_ranges[eff_period:]:
        atr = ((atr * (eff_period - 1)) + tr) / float(eff_period)
    return atr if math.isfinite(atr) else 0.0


class RealizedVolRegimeClassifier:
    """Classifies NORMAL, ELEVATED_VOL, and STRESS volatility regimes deterministically."""

    def __init__(
        self,
        *,
        outlier_sigma_threshold: float = 3.0,
        elevated_ratio_threshold: float = 1.25,
        stress_ratio_threshold: float = 1.75,
        short_window: int = 20,
        baseline_window: int = 60,
        atr_period: int = 14,
    ) -> None:
        self._outlier_sigma_threshold = float(outlier_sigma_threshold)
        self._elevated_ratio_threshold = float(elevated_ratio_threshold)
        self._stress_ratio_threshold = float(stress_ratio_threshold)
        self._short_window = short_window
        self._baseline_window = baseline_window
        self._atr_period = atr_period

    def classify(self, bars: Sequence[OhlcvBar]) -> RegimeAssessment:
        ordered = sort_bars(bars)
        bars_used = len(ordered)
        if bars_used < 3:
            return RegimeAssessment(
                regime=VolatilityRegime.NORMAL,
                realized_vol_20d=0.0,
                baseline_vol_60d=0.0,
                vol_ratio=1.0,
                atr_14=compute_wilder_atr(ordered, period=self._atr_period),
                latest_daily_return=0.0,
                latest_return_zscore=0.0,
                outlier_triggered=False,
                bars_used=bars_used,
            )

        closes = [float(b.close) for b in ordered]
        returns = compute_daily_returns(closes)
        if len(returns) < 2:
            return RegimeAssessment(
                regime=VolatilityRegime.NORMAL,
                realized_vol_20d=0.0,
                baseline_vol_60d=0.0,
                vol_ratio=1.0,
                atr_14=compute_wilder_atr(ordered, period=self._atr_period),
                latest_daily_return=returns[-1] if returns else 0.0,
                latest_return_zscore=0.0,
                outlier_triggered=False,
                bars_used=bars_used,
            )

        short_returns = returns[-self._short_window :]
        realized_vol_20d = annualized_realized_vol(short_returns)

        # Use a non-overlapping trailing baseline (up to 60 days preceding the 20d window)
        # when enough history exists so sustained vol spikes are not masked by self-inclusion.
        if len(returns) >= self._short_window + 15:
            prior_returns = returns[: -self._short_window]
            baseline_returns = prior_returns[-self._baseline_window :]
        else:
            baseline_returns = returns[-self._baseline_window :]
        baseline_vol_60d = annualized_realized_vol(baseline_returns)

        # Ignore sub-10bps annualized rounding noise when computing vol ratio.
        vol_floor = 1e-3
        if realized_vol_20d < vol_floor and baseline_vol_60d < vol_floor:
            vol_ratio = 1.0
        elif baseline_vol_60d >= vol_floor:
            vol_ratio = realized_vol_20d / baseline_vol_60d
        else:
            vol_ratio = self._stress_ratio_threshold + 1.0

        # Evaluate latest single-day return vs trailing 20d distribution (excluding shock day).
        latest_return = returns[-1]
        prior_20_returns = returns[-(self._short_window + 1) : -1]
        ref_window = prior_20_returns if len(prior_20_returns) >= 5 else baseline_returns
        prior_daily_std = sample_std(ref_window)
        prior_daily_mean = (
            sum(ref_window) / float(len(ref_window)) if ref_window else 0.0
        )
        # Apply a 1bp daily vol floor so constant-drift rounding jitter never triggers STRESS.
        effective_daily_std = max(prior_daily_std, 1e-4)
        latest_return_zscore = (
            (latest_return - prior_daily_mean) / effective_daily_std
            if ref_window
            else 0.0
        )

        outlier_triggered = abs(latest_return_zscore) > self._outlier_sigma_threshold

        if outlier_triggered or vol_ratio > self._stress_ratio_threshold:
            regime = VolatilityRegime.STRESS
        elif vol_ratio >= self._elevated_ratio_threshold:
            regime = VolatilityRegime.ELEVATED_VOL
        else:
            regime = VolatilityRegime.NORMAL

        atr_14 = compute_wilder_atr(ordered, period=self._atr_period)

        return RegimeAssessment(
            regime=regime,
            realized_vol_20d=round(realized_vol_20d, 6),
            baseline_vol_60d=round(baseline_vol_60d, 6),
            vol_ratio=round(vol_ratio, 6),
            atr_14=round(atr_14, 6),
            latest_daily_return=round(latest_return, 6),
            latest_return_zscore=round(latest_return_zscore, 4),
            outlier_triggered=outlier_triggered,
            bars_used=bars_used,
        )
