"""Stage 3 Lambda handler: RunRiskGate (strictly read-only with respect to order placement)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from trading_lab.adapters import (
    GoogleSheetsTradeLogger,
    NoOpStateStoreAdapter,
    NoOpTradeSheetLogger,
    SigV4StateStoreAdapter,
    VirtualPortfolioReadAdapter,
)
from trading_lab.ports import (
    PortfolioReadPort,
    RiskEnginePort,
    StateStorePort,
    TradeSheetLoggerPort,
)
from trading_lab.schemas import SignalEvaluationOutput
from trading_lab.workflow import (
    DeterministicWorkflowRiskEngine,
    RiskGateStageService,
    WorkflowConfig,
)


def _build_default_state_store(config: WorkflowConfig) -> StateStorePort:
    if config.state_store_url:
        return SigV4StateStoreAdapter(state_store_url=config.state_store_url)
    return NoOpStateStoreAdapter()


def _build_default_sheet_logger(config: WorkflowConfig) -> TradeSheetLoggerPort:
    if config.google_sheets_logging_enabled:
        return GoogleSheetsTradeLogger.from_env(dry_run=config.dry_run)
    return NoOpTradeSheetLogger()


def handle_run_risk_gate(
    event: Mapping[str, Any],
    *,
    portfolio_port: PortfolioReadPort | None = None,
    risk_engine: RiskEnginePort | None = None,
    state_store: StateStorePort | None = None,
    sheet_logger: TradeSheetLoggerPort | None = None,
    config: WorkflowConfig | None = None,
) -> dict[str, Any]:
    """Execute RunRiskGate stage with explicit dependency injection."""
    resolved_config = config or WorkflowConfig.from_env()
    signal_output = SignalEvaluationOutput.model_validate(dict(event))
    resolved_state_store = state_store or _build_default_state_store(resolved_config)
    resolved_portfolio = portfolio_port or VirtualPortfolioReadAdapter(
        initial_cash=resolved_config.initial_cash,
        state_store=resolved_state_store,
        namespace=resolved_config.state_store_namespace,
    )
    resolved_engine = risk_engine or DeterministicWorkflowRiskEngine(config=resolved_config)
    resolved_sheet_logger = sheet_logger or _build_default_sheet_logger(resolved_config)
    service = RiskGateStageService(
        portfolio_port=resolved_portfolio,
        risk_engine=resolved_engine,
        state_store=resolved_state_store,
        config=resolved_config,
        sheet_logger=resolved_sheet_logger,
    )
    output = service.run_risk_gate(signal_output)
    return output.model_dump(mode="json")


def lambda_handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """AWS Lambda entrypoint for the RunRiskGate Step Functions task."""
    return handle_run_risk_gate(event)
