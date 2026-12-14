"""Stage 2 Lambda handler: EvaluateSignals (strictly read-only)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from trading_lab.adapters import (
    FallbackSyncMarketDataAdapter,
    SyntheticSyncMarketDataAdapter,
    YahooChartSyncMarketDataAdapter,
)
from trading_lab.ports import MarketDataPort, SignalGeneratorPort
from trading_lab.schemas import MarketClockOutput
from trading_lab.workflow import (
    QuantitativeSignalGenerator,
    SignalEvaluationStageService,
    WorkflowConfig,
)


def _build_default_market_data_port(config: WorkflowConfig) -> MarketDataPort:
    fallback = SyntheticSyncMarketDataAdapter() if config.allow_synthetic_fallback else None
    return FallbackSyncMarketDataAdapter(
        primary=YahooChartSyncMarketDataAdapter(),
        fallback=fallback,
        min_bars=60,
    )


def handle_evaluate_signals(
    event: Mapping[str, Any],
    *,
    market_data_port: MarketDataPort | None = None,
    signal_generator: SignalGeneratorPort | None = None,
    config: WorkflowConfig | None = None,
) -> dict[str, Any]:
    """Execute EvaluateSignals stage with explicit dependency injection."""
    resolved_config = config or WorkflowConfig.from_env()
    clock_output = MarketClockOutput.model_validate(dict(event))
    resolved_market_data = market_data_port or _build_default_market_data_port(resolved_config)
    resolved_signal_gen = signal_generator or QuantitativeSignalGenerator(config=resolved_config)
    service = SignalEvaluationStageService(
        market_data_port=resolved_market_data,
        signal_generator=resolved_signal_gen,
        config=resolved_config,
    )
    output = service.evaluate_signals(clock_output)
    return output.model_dump(mode="json")


def lambda_handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """AWS Lambda entrypoint for the EvaluateSignals Step Functions task."""
    return handle_evaluate_signals(event)
