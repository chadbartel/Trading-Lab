"""Pluggable quantitative signal generators and composite evaluator."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from trading_lab.quant.ports import QuantSignalPort
from trading_lab.quant.regime import sample_std, sort_bars
from trading_lab.quant.schemas import CompositeQuantResult, OhlcvBar, SignalReading

_EPS = 1e-12


def _clamp_unit(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(-1.0, min(1.0, value))


class MomentumSignalGenerator:
    """Combines 20d vs 50d SMA trend alignment and 20d return momentum into [-1.0, +1.0]."""

    @property
    def name(self) -> str:
        return "momentum"

    def evaluate(self, symbol: str, bars: Sequence[OhlcvBar]) -> SignalReading:
        sym = symbol.upper()
        ordered = sort_bars(bars)
        closes = [float(b.close) for b in ordered if math.isfinite(b.close) and b.close > 0.0]

        if len(closes) < 21:
            return SignalReading(
                signal_name=self.name,
                symbol=sym,
                score=0.0,
                confidence=0.0,
                metadata={"bars_count": float(len(closes))},
            )

        sma_20 = sum(closes[-20:]) / 20.0
        has_full_50 = len(closes) >= 50
        sma_50 = sum(closes[-50:]) / 50.0 if has_full_50 else sum(closes) / float(len(closes))
        sma_spread_pct = (sma_20 - sma_50) / sma_50 if sma_50 > _EPS else 0.0
        return_20d_pct = (closes[-1] - closes[-21]) / closes[-21] if closes[-21] > _EPS else 0.0

        # Smoothly map trend spread and 20-day return into [-1.0, +1.0].
        trend_component = math.tanh(sma_spread_pct * 15.0)
        momentum_component = math.tanh(return_20d_pct * 8.0)
        raw_score = 0.55 * trend_component + 0.45 * momentum_component
        score = round(_clamp_unit(raw_score), 4)

        base_conf = 1.0 if has_full_50 else len(closes) / 50.0
        # Higher confidence when trend alignment and 20-day return agree in direction.
        agreement = 1.0 if (trend_component * momentum_component) >= 0.0 else 0.65
        confidence = round(max(0.0, min(1.0, base_conf * agreement)), 4)

        return SignalReading(
            signal_name=self.name,
            symbol=sym,
            score=score,
            confidence=confidence,
            metadata={
                "sma_20": round(sma_20, 4),
                "sma_50": round(sma_50, 4),
                "sma_spread_pct": round(sma_spread_pct, 6),
                "return_20d_pct": round(return_20d_pct, 6),
            },
        )


class MeanReversionSignalGenerator:
    """Computes 20-day close z-score and maps overextended moves to contrarian [-1.0, +1.0]."""

    def __init__(self, *, window: int = 20, scale: float = 2.0) -> None:
        self._window = max(5, window)
        self._scale = max(0.5, float(scale))

    @property
    def name(self) -> str:
        return "mean_reversion"

    def evaluate(self, symbol: str, bars: Sequence[OhlcvBar]) -> SignalReading:
        sym = symbol.upper()
        ordered = sort_bars(bars)
        closes = [float(b.close) for b in ordered if math.isfinite(b.close) and b.close > 0.0]

        if len(closes) < self._window:
            return SignalReading(
                signal_name=self.name,
                symbol=sym,
                score=0.0,
                confidence=0.0,
                metadata={"bars_count": float(len(closes))},
            )

        window_closes = closes[-self._window :]
        sma_20 = sum(window_closes) / float(self._window)
        std_20 = sample_std(window_closes)

        if std_20 <= _EPS:
            return SignalReading(
                signal_name=self.name,
                symbol=sym,
                score=0.0,
                confidence=0.0,
                metadata={
                    "sma_20": round(sma_20, 4),
                    "std_20": 0.0,
                    "z_score_20d": 0.0,
                },
            )

        z_score = (closes[-1] - sma_20) / std_20
        # Overextended rally (+z) -> negative contrarian score; oversold drop (-z) -> positive.
        score = round(_clamp_unit(-math.tanh(z_score / self._scale)), 4)
        confidence = round(max(0.0, min(1.0, abs(z_score) / 2.5)), 4)

        return SignalReading(
            signal_name=self.name,
            symbol=sym,
            score=score,
            confidence=confidence,
            metadata={
                "sma_20": round(sma_20, 4),
                "std_20": round(std_20, 6),
                "z_score_20d": round(z_score, 4),
            },
        )


class CompositeQuantEvaluator:
    """Aggregates registered QuantSignalPort instances into a weighted composite score."""

    def __init__(
        self,
        signals: Sequence[QuantSignalPort],
        weights: Mapping[str, float] | None = None,
    ) -> None:
        self._signals = list(signals)
        self._raw_weights = dict(weights) if weights is not None else {}

    def evaluate(self, symbol: str, bars: Sequence[OhlcvBar]) -> CompositeQuantResult:
        sym = symbol.upper()
        if not self._signals:
            return CompositeQuantResult(
                symbol=sym,
                composite_score=0.0,
                composite_confidence=0.0,
                signals=[],
                weights={},
            )

        readings = [signal.evaluate(sym, bars) for signal in self._signals]
        raw_weights = {
            r.signal_name: max(0.0, float(self._raw_weights.get(r.signal_name, 1.0)))
            for r in readings
        }
        total_weight = sum(raw_weights.values())
        if total_weight <= _EPS:
            norm_weights = {r.signal_name: 1.0 / float(len(readings)) for r in readings}
        else:
            norm_weights = {k: v / total_weight for k, v in raw_weights.items()}

        weighted_score = sum(r.score * norm_weights[r.signal_name] for r in readings)
        weighted_conf = sum(r.confidence * norm_weights[r.signal_name] for r in readings)

        return CompositeQuantResult(
            symbol=sym,
            composite_score=round(_clamp_unit(weighted_score), 4),
            composite_confidence=round(max(0.0, min(1.0, weighted_conf)), 4),
            signals=readings,
            weights={k: round(v, 4) for k, v in norm_weights.items()},
        )
