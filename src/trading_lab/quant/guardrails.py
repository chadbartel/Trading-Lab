"""Black-swan outlier guardrails and weekly heuristic weight drift clamper."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from datetime import datetime

from pydantic import BaseModel, Field

from trading_lab.domain.models import HeuristicWeights, PortfolioSnapshot, utc_now
from trading_lab.quant.regime import compute_daily_returns, sample_std, sort_bars
from trading_lab.quant.schemas import OhlcvBar, OutlierAnalysisResult, ReturnObservation

logger = logging.getLogger(__name__)

_EPS = 1e-12

_WEIGHT_KEYS: tuple[str, ...] = (
    "momentum_weight",
    "trend_weight",
    "mean_reversion_weight",
    "news_sentiment_weight",
    "volatility_penalty_weight",
)


class WeightClampResult(BaseModel):
    """Result of deterministic weekly heuristic weight drift clamping."""

    weights: HeuristicWeights
    clamped_keys: list[str] = Field(default_factory=list)
    proposed_weights: dict[str, float] = Field(default_factory=dict)
    applied_deltas: dict[str, float] = Field(default_factory=dict)
    was_clamped: bool = False


class OutlierGuardrailService:
    """Detects exogenous >N-sigma return shocks and winsorizes P&L for weekly reflection."""

    def __init__(
        self,
        *,
        sigma_threshold: float = 3.0,
        vol_window: int = 20,
    ) -> None:
        self._sigma_threshold = max(0.5, float(sigma_threshold))
        self._vol_window = max(5, int(vol_window))

    @property
    def sigma_threshold(self) -> float:
        return self._sigma_threshold

    def analyze_returns(
        self,
        observations: Sequence[tuple[datetime, str, float]],
        *,
        baseline_equity: float = 100000.0,
        fallback_daily_vol: float = 0.0,
        prior_returns: Sequence[float] = (),
    ) -> OutlierAnalysisResult:
        """Evaluate each return against rolling 20-day volatility and winsorize >N-sigma shocks."""
        history = [float(r) for r in prior_returns if math.isfinite(r)]
        fallback_vol = (
            float(fallback_daily_vol)
            if math.isfinite(fallback_daily_vol) and fallback_daily_vol > 0.0
            else 0.0
        )

        annotated: list[ReturnObservation] = []
        raw_factor = 1.0
        win_factor = 1.0
        last_sigma = fallback_vol

        for ts, label, raw_ret in observations:
            ret = float(raw_ret) if math.isfinite(raw_ret) else 0.0
            window = history[-self._vol_window :]
            sigma = sample_std(window) if len(window) >= 5 else 0.0
            if sigma <= _EPS:
                sigma = fallback_vol
            last_sigma = sigma

            if sigma > _EPS:
                z_score = ret / sigma
                is_outlier = abs(z_score) > self._sigma_threshold
                cap = self._sigma_threshold * sigma
                winsorized = max(-cap, min(cap, ret)) if is_outlier else ret
            else:
                z_score = 0.0
                is_outlier = False
                winsorized = ret

            annotated.append(
                ReturnObservation(
                    timestamp=ts,
                    label=label,
                    raw_return=round(ret, 6),
                    rolling_daily_vol=round(sigma, 6),
                    z_score=round(z_score, 4),
                    is_exogenous_outlier=is_outlier,
                    winsorized_return=round(winsorized, 6),
                )
            )
            raw_factor *= max(0.0, 1.0 + ret)
            win_factor *= max(0.0, 1.0 + winsorized)
            # Append winsorized return so a single tail shock does not mask subsequent days.
            history.append(winsorized)

        raw_return_pct = raw_factor - 1.0
        winsorized_return_pct = win_factor - 1.0
        safe_equity = (
            float(baseline_equity)
            if math.isfinite(baseline_equity) and baseline_equity > 0.0
            else 0.0
        )
        outlier_count = sum(1 for obs in annotated if obs.is_exogenous_outlier)

        return OutlierAnalysisResult(
            sigma_threshold=self._sigma_threshold,
            rolling_daily_vol=round(last_sigma, 6),
            observations=annotated,
            outlier_count=outlier_count,
            raw_return_pct=round(raw_return_pct, 6),
            winsorized_return_pct=round(winsorized_return_pct, 6),
            raw_pnl_dollars=round(safe_equity * raw_return_pct, 2),
            winsorized_pnl_dollars=round(safe_equity * winsorized_return_pct, 2),
        )

    def analyze_snapshots(
        self,
        snapshots: Sequence[PortfolioSnapshot],
        *,
        window_cutoff: datetime | None = None,
        benchmark_bars: Sequence[OhlcvBar] = (),
        initial_cash: float = 100000.0,
    ) -> OutlierAnalysisResult:
        """Compute rolling-vol outlier analysis across portfolio snapshots."""
        ordered_snaps = sorted(snapshots, key=lambda s: s.timestamp)

        fallback_vol = 0.0
        if benchmark_bars:
            ordered_bars = sort_bars(benchmark_bars)
            bar_returns = compute_daily_returns([float(b.close) for b in ordered_bars])
            if len(bar_returns) >= 2:
                fallback_vol = sample_std(bar_returns[-self._vol_window :])

        if not ordered_snaps:
            return OutlierAnalysisResult(
                sigma_threshold=self._sigma_threshold,
                rolling_daily_vol=round(fallback_vol, 6),
                observations=[],
                outlier_count=0,
                raw_return_pct=0.0,
                winsorized_return_pct=0.0,
                raw_pnl_dollars=0.0,
                winsorized_pnl_dollars=0.0,
            )

        prior_returns: list[float] = []
        window_obs: list[tuple[datetime, str, float]] = []
        baseline_equity = initial_cash

        if len(ordered_snaps) == 1:
            only = ordered_snaps[0]
            ret = (only.equity / initial_cash) - 1.0 if initial_cash > 0 else 0.0
            window_obs.append((only.timestamp, only.timestamp.strftime("%Y-%m-%d"), ret))
        else:
            for idx in range(1, len(ordered_snaps)):
                prev = ordered_snaps[idx - 1]
                curr = ordered_snaps[idx]
                ret = (curr.equity - prev.equity) / prev.equity if prev.equity > 0 else 0.0
                if window_cutoff is not None and curr.timestamp < window_cutoff:
                    prior_returns.append(ret)
                else:
                    if not window_obs:
                        baseline_equity = prev.equity if prev.equity > 0 else initial_cash
                    window_obs.append(
                        (curr.timestamp, curr.timestamp.strftime("%Y-%m-%d"), ret)
                    )

            # Fallback if all snapshots precede cutoff: evaluate the final interval.
            if not window_obs:
                prev, curr = ordered_snaps[-2], ordered_snaps[-1]
                baseline_equity = prev.equity if prev.equity > 0 else initial_cash
                ret = (curr.equity - prev.equity) / prev.equity if prev.equity > 0 else 0.0
                window_obs.append((curr.timestamp, curr.timestamp.strftime("%Y-%m-%d"), ret))

        return self.analyze_returns(
            window_obs,
            baseline_equity=baseline_equity,
            fallback_daily_vol=fallback_vol,
            prior_returns=prior_returns,
        )


class WeightDriftClamper:
    """Clamps weekly qwen3 heuristic weight shifts to ±max_weekly_delta within hard bounds."""

    def __init__(
        self,
        *,
        max_weekly_delta: float = 0.10,
        min_weight: float = 0.05,
        max_weight: float = 0.70,
    ) -> None:
        self._max_weekly_delta = max(0.001, float(max_weekly_delta))
        self._min_weight = float(min_weight)
        self._max_weight = float(max_weight)

    @property
    def max_weekly_delta(self) -> float:
        return self._max_weekly_delta

    def clamp(
        self,
        *,
        previous: HeuristicWeights,
        proposed: Mapping[str, float],
        version: int,
        notes: str,
    ) -> WeightClampResult:
        """Clamp proposed weights to ±max_weekly_delta and [min_weight, max_weight], sum=1.0."""
        prev_map = previous.weight_map()
        low: dict[str, float] = {}
        high: dict[str, float] = {}
        proposed_clean: dict[str, float] = {}
        box_clamped: dict[str, float] = {}
        clamped_keys: list[str] = []

        for key in _WEIGHT_KEYS:
            prev_val = float(prev_map[key])
            low_k = max(self._min_weight, prev_val - self._max_weekly_delta)
            high_k = min(self._max_weight, prev_val + self._max_weekly_delta)
            # Guard in case previous weights came from an older out-of-range record.
            if low_k > high_k:
                low_k = self._min_weight
                high_k = self._max_weight
            low[key] = low_k
            high[key] = high_k

            raw_val = proposed.get(key, prev_val)
            try:
                num = float(raw_val)
                if not math.isfinite(num):
                    num = prev_val
            except (TypeError, ValueError):
                num = prev_val
            proposed_clean[key] = round(num, 6)

            clipped = max(low_k, min(high_k, num))
            box_clamped[key] = clipped
            if abs(clipped - num) > 1e-9:
                clamped_keys.append(key)

        projected = self._project_box_simplex(box_clamped, low, high)

        # Also flag any key whose final projected delta hit the weekly delta ceiling
        # when its raw proposal tried to move further in that direction.
        for key in _WEIGHT_KEYS:
            if key not in clamped_keys:
                delta_proposed = proposed_clean[key] - prev_map[key]
                delta_final = projected[key] - prev_map[key]
                if abs(delta_proposed) > self._max_weekly_delta + 1e-6 and (
                    abs(delta_proposed - delta_final) > 1e-6
                ):
                    clamped_keys.append(key)

        if clamped_keys:
            logger.warning(
                "WeightDriftClamper clamped weekly heuristic proposal on keys %s "
                "(max_weekly_delta=%.2f, bounds=[%.2f, %.2f]): proposed=%s -> applied=%s",
                clamped_keys,
                self._max_weekly_delta,
                self._min_weight,
                self._max_weight,
                proposed_clean,
                projected,
            )

        weights = HeuristicWeights(
            version=version,
            created_at=utc_now(),
            notes=notes,
            **projected,
        )
        applied_deltas = {
            key: round(projected[key] - prev_map[key], 4) for key in _WEIGHT_KEYS
        }
        return WeightClampResult(
            weights=weights,
            clamped_keys=clamped_keys,
            proposed_weights=proposed_clean,
            applied_deltas=applied_deltas,
            was_clamped=bool(clamped_keys),
        )

    @staticmethod
    def _project_box_simplex(
        target: Mapping[str, float],
        low: Mapping[str, float],
        high: Mapping[str, float],
    ) -> dict[str, float]:
        """Euclidean projection onto {w : sum(w) = 1.0 and low[k] <= w[k] <= high[k]}."""
        keys = tuple(target.keys())
        lo_lam = min(target[k] - high[k] for k in keys) - 1.0
        hi_lam = max(target[k] - low[k] for k in keys) + 1.0

        for _ in range(70):
            mid = 0.5 * (lo_lam + hi_lam)
            total = sum(min(high[k], max(low[k], target[k] - mid)) for k in keys)
            if total > 1.0:
                lo_lam = mid
            else:
                hi_lam = mid

        lam = 0.5 * (lo_lam + hi_lam)
        exact = {k: min(high[k], max(low[k], target[k] - lam)) for k in keys}
        rounded = {k: round(v, 4) for k, v in exact.items()}

        # Absorb any 0.0001 rounding residual into a key that remains strictly inside [low, high].
        residual = round(1.0 - sum(rounded.values()), 4)
        if abs(residual) > 1e-9:
            step = 0.0001 if residual > 0 else -0.0001
            remaining = int(round(abs(residual) / 0.0001))
            ordered_keys = sorted(
                keys,
                key=lambda k: (high[k] - rounded[k]) if step > 0 else (rounded[k] - low[k]),
                reverse=True,
            )
            for _ in range(remaining):
                adjusted = False
                for key in ordered_keys:
                    candidate = round(rounded[key] + step, 4)
                    if low[key] - 1e-6 <= candidate <= high[key] + 1e-6:
                        rounded[key] = candidate
                        adjusted = True
                        break
                if not adjusted:
                    break

        return rounded
