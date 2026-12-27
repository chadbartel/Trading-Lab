"""Stage 4 Lambda handler: ExecuteOrders (sole stage authorized to submit orders)."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from trading_lab.adapters import (
    AlpacaRestBrokerExecutionAdapter,
    CachedSSMParameterStore,
    GoogleSheetsTradeLogger,
    NoOpNotifierAdapter,
    NoOpStateStoreAdapter,
    NoOpTradeSheetLogger,
    SigV4StateStoreAdapter,
    SnsNotifierAdapter,
    VirtualBrokerExecutionAdapter,
)
from trading_lab.ports import (
    BrokerExecutionPort,
    NotifierPort,
    ParameterLookupError,
    ParameterStorePort,
    StateStorePort,
    TradeSheetLoggerPort,
)
from trading_lab.schemas import RiskGateOutput
from trading_lab.workflow import OrderExecutionStageService, WorkflowConfig

logger = logging.getLogger(__name__)


def _build_default_broker_port(
    config: WorkflowConfig,
    *,
    param_store: ParameterStorePort | None = None,
) -> BrokerExecutionPort:
    """Resolve Alpaca Paper broker from execution SSM SecureStrings, else Virtual Ledger."""
    prefix = config.execution_ssm_prefix.strip().rstrip("/")
    if prefix:
        store = param_store or CachedSSMParameterStore()
        try:
            api_key = store.get_parameter(f"{prefix}/alpaca-api-key", with_decryption=True)
            secret_key = store.get_parameter(f"{prefix}/alpaca-secret-key", with_decryption=True)
            if api_key.strip() and secret_key.strip():
                return AlpacaRestBrokerExecutionAdapter(
                    api_key=api_key,
                    secret_key=secret_key,
                    base_url=config.alpaca_paper_base_url,
                    paper_only=config.paper_only,
                )
        except ParameterLookupError:
            logger.info(
                "Execution SSM parameters not configured under '%s'; using virtual_ledger broker.",
                prefix,
            )

    return VirtualBrokerExecutionAdapter(paper_only=config.paper_only)


def _build_default_state_store(config: WorkflowConfig) -> StateStorePort:
    if config.state_store_url:
        return SigV4StateStoreAdapter(state_store_url=config.state_store_url)
    return NoOpStateStoreAdapter()


def _build_default_notifier(config: WorkflowConfig) -> NotifierPort:
    if config.enable_execution_summary_email and config.shared_events_topic_arn:
        return SnsNotifierAdapter(
            topic_arn=config.shared_events_topic_arn,
            source=config.service_slug,
        )
    return NoOpNotifierAdapter()


def _build_default_sheet_logger(config: WorkflowConfig) -> TradeSheetLoggerPort:
    if config.google_sheets_logging_enabled:
        return GoogleSheetsTradeLogger.from_env(dry_run=config.dry_run)
    return NoOpTradeSheetLogger()


def handle_execute_orders(
    event: Mapping[str, Any],
    *,
    broker_port: BrokerExecutionPort | None = None,
    state_store: StateStorePort | None = None,
    notifier: NotifierPort | None = None,
    sheet_logger: TradeSheetLoggerPort | None = None,
    config: WorkflowConfig | None = None,
) -> dict[str, Any]:
    """Execute ExecuteOrders stage with explicit dependency injection."""
    resolved_config = config or WorkflowConfig.from_env()
    risk_output = RiskGateOutput.model_validate(dict(event))
    resolved_broker = broker_port or _build_default_broker_port(resolved_config)
    resolved_state_store = state_store or _build_default_state_store(resolved_config)
    resolved_notifier = notifier or _build_default_notifier(resolved_config)
    resolved_sheet_logger = sheet_logger or _build_default_sheet_logger(resolved_config)
    service = OrderExecutionStageService(
        broker_port=resolved_broker,
        state_store=resolved_state_store,
        notifier=resolved_notifier,
        config=resolved_config,
        sheet_logger=resolved_sheet_logger,
    )
    output = service.execute_orders(risk_output)
    return output.model_dump(mode="json")


def lambda_handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """AWS Lambda entrypoint for the ExecuteOrders Step Functions task."""
    return handle_execute_orders(event)
