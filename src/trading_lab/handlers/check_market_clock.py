"""Stage 1 Lambda handler: CheckMarketClock (strictly read-only)."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from typing import Any
from zoneinfo import ZoneInfo

from trading_lab.adapters import (
    AlpacaRestClockAdapter,
    CachedSSMParameterStore,
    LocalRegularSessionClockAdapter,
)
from trading_lab.ports import MarketClockPort, ParameterLookupError, ParameterStorePort
from trading_lab.schemas import RunContext
from trading_lab.workflow import MarketClockStageService, WorkflowConfig

logger = logging.getLogger(__name__)


def _build_default_clock_port(
    config: WorkflowConfig,
    *,
    param_store: ParameterStorePort | None = None,
) -> MarketClockPort:
    """Select read-only Alpaca clock if credentials are available in SSM, else local clock."""
    clock_ssm_prefix = os.getenv("CLOCK_SSM_PREFIX", "").strip().rstrip("/")
    if clock_ssm_prefix:
        store = param_store or CachedSSMParameterStore()
        try:
            api_key = store.get_parameter(
                f"{clock_ssm_prefix}/alpaca-api-key", with_decryption=True
            )
            secret_key = store.get_parameter(
                f"{clock_ssm_prefix}/alpaca-secret-key", with_decryption=True
            )
            if api_key.strip() and secret_key.strip():
                return AlpacaRestClockAdapter(
                    api_key=api_key,
                    secret_key=secret_key,
                    base_url=config.alpaca_paper_base_url,
                )
        except ParameterLookupError:
            logger.info(
                "Clock SSM parameters not configured under '%s'; using local session clock.",
                clock_ssm_prefix,
            )

    return LocalRegularSessionClockAdapter(timezone=ZoneInfo(config.market_timezone))


def handle_check_market_clock(
    event: Mapping[str, Any] | None,
    *,
    clock_port: MarketClockPort | None = None,
    config: WorkflowConfig | None = None,
) -> dict[str, Any]:
    """Execute CheckMarketClock stage with explicit dependency injection."""
    resolved_config = config or WorkflowConfig.from_env()
    resolved_clock = clock_port or _build_default_clock_port(resolved_config)
    context = RunContext.model_validate(dict(event or {}))
    service = MarketClockStageService(clock_port=resolved_clock, config=resolved_config)
    output = service.check_clock(context)
    return output.model_dump(mode="json")


def lambda_handler(event: dict[str, Any] | None, context: Any = None) -> dict[str, Any]:
    """AWS Lambda entrypoint for the CheckMarketClock Step Functions task."""
    return handle_check_market_clock(event)
