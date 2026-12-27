"""Unit tests for non-blocking Google Sheets trade and decision logging."""

from __future__ import annotations

import json
import logging
from dataclasses import replace

import pytest
from google_drive_client import RemoteServiceError
from google_drive_client.testing import FakeGoogleDriveClient

from tests.conftest import (
    InMemoryStateStore,
    RecordingNotifierPort,
    StubBrokerExecutionPort,
    StubPortfolioReadPort,
)
from trading_lab.adapters.google_sheets_logger import (
    DEFAULT_SHEETS_DECISIONS_TAB,
    DEFAULT_SHEETS_DOC_KEY,
    DEFAULT_SHEETS_SERVICE_NAME,
    DEFAULT_SHEETS_TITLE,
    GoogleSheetsTradeLogger,
)
from trading_lab.handlers.execute_orders import handle_execute_orders
from trading_lab.handlers.run_risk_gate import handle_run_risk_gate
from trading_lab.ports import TradeSheetLoggerPort
from trading_lab.schemas import (
    AccountSnapshot,
    ApprovedOrder,
    BrokerOrderSubmission,
    RiskGateOutput,
    SignalEvaluationOutput,
    StateStorePutItem,
)
from trading_lab.workflow import WorkflowConfig


class _RejectingBrokerPort:
    """Stub broker that rejects submitted orders to test ORDER_FAILED sheet logging."""

    @property
    def mode(self) -> str:
        return "alpaca_paper"

    def submit_order(self, order: ApprovedOrder) -> BrokerOrderSubmission:
        return BrokerOrderSubmission(
            broker_mode=self.mode,
            broker_order_id=f"rej-{order.symbol}",
            status="rejected",
            fill_price=order.reference_price,
            filled_quantity=0.0,
            message="Broker rejected order: insufficient margin.",
        )


def test_google_sheets_trade_logger_satisfies_protocol(
    google_sheets_trade_logger: GoogleSheetsTradeLogger,
) -> None:
    assert isinstance(google_sheets_trade_logger, TradeSheetLoggerPort)


def test_executed_trades_batch_into_single_append_rows_with_full_features(
    sample_executed_risk_output: RiskGateOutput,
    stub_broker_port: StubBrokerExecutionPort,
    in_memory_state_store: InMemoryStateStore,
    recording_notifier: RecordingNotifierPort,
    workflow_config: WorkflowConfig,
    fake_google_drive_client: FakeGoogleDriveClient,
    google_sheets_trade_logger: GoogleSheetsTradeLogger,
) -> None:
    result = handle_execute_orders(
        sample_executed_risk_output.model_dump(mode="json"),
        broker_port=stub_broker_port,
        state_store=in_memory_state_store,
        notifier=recording_notifier,
        sheet_logger=google_sheets_trade_logger,
        config=workflow_config,
    )

    assert result["submitted_count"] == 2
    assert len(fake_google_drive_client.calls) == 1

    call = fake_google_drive_client.calls[0]
    assert call.action == "append_rows"
    assert call.payload["service_name"] == DEFAULT_SHEETS_SERVICE_NAME
    assert call.payload["doc_key"] == DEFAULT_SHEETS_DOC_KEY
    assert call.payload["tab_name"] == DEFAULT_SHEETS_DECISIONS_TAB
    assert call.payload["create_if_missing"] is True
    assert call.payload["title"] == DEFAULT_SHEETS_TITLE
    assert call.payload["value_input_option"] == "RAW"

    rows = fake_google_drive_client.rows_by_tab[
        (
            DEFAULT_SHEETS_SERVICE_NAME,
            DEFAULT_SHEETS_DOC_KEY,
            DEFAULT_SHEETS_DECISIONS_TAB,
        )
    ]
    assert len(rows) == 2

    aapl_row = rows[0]
    assert aapl_row["run_id"] == "run-exec-001"
    assert aapl_row["session_date"] == "2026-03-16"
    assert aapl_row["stage_name"] == "ExecuteOrders"
    assert aapl_row["execution_mode"] == "PAPER"
    assert aapl_row["broker_mode"] == "virtual_ledger"
    assert aapl_row["ticker"] == "AAPL"
    assert aapl_row["decision_status"] == "EXECUTED"
    assert aapl_row["blocked_by_quant"] is False
    assert aapl_row["block_gate"] == ""
    assert aapl_row["block_reasons"] == ""
    assert aapl_row["event_timestamp_et"].endswith(("-04:00", "-05:00"))
    assert aapl_row["market_regime"] == "NORMAL"
    assert aapl_row["market_proxy_symbol"] == "SPY"
    assert aapl_row["market_proxy_vol_ratio"] == pytest.approx(0.9404)
    assert aapl_row["symbol_regime"] == "NORMAL"
    assert aapl_row["composite_score"] == pytest.approx(0.62)
    assert aapl_row["confidence"] == pytest.approx(0.81)
    assert json.loads(aapl_row["signal_breakdown"]) == {
        "mean_reversion": 0.22,
        "momentum": 0.78,
    }
    assert aapl_row["realized_vol_20d"] == pytest.approx(0.18)
    assert aapl_row["atr_14"] == pytest.approx(3.10)
    assert aapl_row["order_id"].startswith("stub-")
    assert aapl_row["side"] == "BUY"
    assert aapl_row["order_type"] == "market"
    assert aapl_row["requested_qty"] == pytest.approx(18.5)
    assert aapl_row["filled_qty"] == pytest.approx(18.5)
    assert aapl_row["requested_notional"] == pytest.approx(4_162.5)
    assert aapl_row["filled_avg_price"] == pytest.approx(225.0)
    assert aapl_row["order_status"] == "filled"
    assert aapl_row["slippage_bps"] == pytest.approx(0.0)
    assert aapl_row["portfolio_equity"] == pytest.approx(100_000.0)
    assert aapl_row["buying_power"] == pytest.approx(92_000.0)


def test_quant_blocked_and_risk_blocked_decisions_batch_with_blank_order_fields(
    sample_mixed_signal_output: SignalEvaluationOutput,
    sample_account_snapshot: AccountSnapshot,
    in_memory_state_store: InMemoryStateStore,
    workflow_config: WorkflowConfig,
    fake_google_drive_client: FakeGoogleDriveClient,
    google_sheets_trade_logger: GoogleSheetsTradeLogger,
) -> None:
    cfg = replace(workflow_config, watchlist=("AAPL", "MSFT", "NVDA", "SPY"))
    result = handle_run_risk_gate(
        sample_mixed_signal_output.model_dump(mode="json"),
        portfolio_port=StubPortfolioReadPort(sample_account_snapshot),
        state_store=in_memory_state_store,
        sheet_logger=google_sheets_trade_logger,
        config=cfg,
    )

    assert len(result["approved_orders"]) == 1
    assert result["approved_orders"][0]["symbol"] == "AAPL"
    assert len(result["rejected_reasons"]) == 3

    # All 3 blocked candidates batched into a single append_rows call
    assert len(fake_google_drive_client.calls) == 1
    call = fake_google_drive_client.calls[0]
    assert call.payload["service_name"] == "trading-lab"
    assert call.payload["doc_key"] == "trade-history"
    assert call.payload["tab_name"] == "decisions_and_trades"
    assert call.payload["create_if_missing"] is True

    rows = fake_google_drive_client.rows_by_tab[
        ("trading-lab", "trade-history", "decisions_and_trades")
    ]
    assert len(rows) == 3
    rows_by_ticker = {row["ticker"]: row for row in rows}

    # NVDA blocked by STRESS volatility regime -> QUANT_BLOCKED
    nvda = rows_by_ticker["NVDA"]
    assert nvda["stage_name"] == "RunRiskGate"
    assert nvda["decision_status"] == "QUANT_BLOCKED"
    assert nvda["blocked_by_quant"] is True
    assert nvda["block_gate"] == "quant_gate"
    assert "RULE_STRESS_REGIME_BLOCKED" in nvda["block_reasons"]
    assert nvda["realized_vol_20d"] == pytest.approx(0.58)
    assert nvda["vol_ratio"] == pytest.approx(2.0)
    assert nvda["composite_score"] == pytest.approx(0.45)
    assert nvda["order_id"] == ""
    assert nvda["order_type"] == ""
    assert nvda["order_status"] == ""
    assert nvda["requested_qty"] is None
    assert nvda["filled_qty"] is None
    assert nvda["filled_avg_price"] is None

    # SPY blocked by low confidence -> QUANT_BLOCKED
    spy = rows_by_ticker["SPY"]
    assert spy["decision_status"] == "QUANT_BLOCKED"
    assert spy["blocked_by_quant"] is True
    assert spy["block_gate"] == "quant_gate"
    assert "RULE_LOW_CONFIDENCE" in spy["block_reasons"]
    assert spy["confidence"] == pytest.approx(0.20)
    assert spy["order_id"] == ""

    # MSFT blocked by single-position exposure cap -> RISK_BLOCKED
    msft = rows_by_ticker["MSFT"]
    assert msft["decision_status"] == "RISK_BLOCKED"
    assert msft["blocked_by_quant"] is False
    assert msft["block_gate"] == "risk_gate"
    assert "RULE_MAX_POSITION_CAP" in msft["block_reasons"]
    assert msft["portfolio_equity"] == pytest.approx(100_000.0)
    assert msft["buying_power"] == pytest.approx(92_000.0)
    assert msft["order_id"] == ""


def test_order_failed_and_deduplicated_statuses_logged_accurately(
    sample_executed_risk_output: RiskGateOutput,
    in_memory_state_store: InMemoryStateStore,
    recording_notifier: RecordingNotifierPort,
    workflow_config: WorkflowConfig,
    fake_google_drive_client: FakeGoogleDriveClient,
    google_sheets_trade_logger: GoogleSheetsTradeLogger,
) -> None:
    # Mark first order (AAPL) as already executed in state store
    first_key = sample_executed_risk_output.approved_orders[0].idempotency_key
    in_memory_state_store.put_item(
        namespace=workflow_config.state_store_namespace,
        entity_type="order_execution",
        item=StateStorePutItem(item_id=first_key, payload={"status": "filled"}),
    )

    result = handle_execute_orders(
        sample_executed_risk_output.model_dump(mode="json"),
        broker_port=_RejectingBrokerPort(),
        state_store=in_memory_state_store,
        notifier=recording_notifier,
        sheet_logger=google_sheets_trade_logger,
        config=workflow_config,
    )

    assert result["deduplicated_count"] == 1
    assert result["failed_count"] == 1
    rows = fake_google_drive_client.rows_by_tab[
        ("trading-lab", "trade-history", "decisions_and_trades")
    ]
    by_ticker = {row["ticker"]: row for row in rows}
    assert by_ticker["AAPL"]["decision_status"] == "SKIPPED"
    assert by_ticker["AAPL"]["block_gate"] == "idempotency_gate"
    assert by_ticker["SPY"]["decision_status"] == "ORDER_FAILED"
    assert by_ticker["SPY"]["block_gate"] == "broker_execution"
    assert "insufficient margin" in by_ticker["SPY"]["block_reasons"]


def test_sheets_outage_is_non_blocking_for_risk_gate_and_execute_orders(
    sample_mixed_signal_output: SignalEvaluationOutput,
    sample_account_snapshot: AccountSnapshot,
    stub_broker_port: StubBrokerExecutionPort,
    in_memory_state_store: InMemoryStateStore,
    recording_notifier: RecordingNotifierPort,
    workflow_config: WorkflowConfig,
    fake_google_drive_client: FakeGoogleDriveClient,
    google_sheets_trade_logger: GoogleSheetsTradeLogger,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = replace(workflow_config, watchlist=("AAPL", "MSFT", "NVDA", "SPY"))

    # Inject failure for RunRiskGate sheet write
    fake_google_drive_client.fail_next(
        RemoteServiceError(
            "Quota exceeded",
            error_code="RATE_LIMIT_EXCEEDED",
            action="append_rows",
        )
    )
    with caplog.at_level(logging.WARNING):
        risk_result = handle_run_risk_gate(
            sample_mixed_signal_output.model_dump(mode="json"),
            portfolio_port=StubPortfolioReadPort(sample_account_snapshot),
            state_store=in_memory_state_store,
            sheet_logger=google_sheets_trade_logger,
            config=cfg,
        )

    assert len(risk_result["approved_orders"]) == 1
    assert "google_sheets_logging_failed" in caplog.text

    # Inject failure for ExecuteOrders sheet write
    caplog.clear()
    fake_google_drive_client.fail_next(
        RemoteServiceError(
            "Upstream Google API 503",
            error_code="UPSTREAM_UNAVAILABLE",
            action="append_rows",
        )
    )
    with caplog.at_level(logging.WARNING):
        exec_result = handle_execute_orders(
            risk_result,
            broker_port=stub_broker_port,
            state_store=in_memory_state_store,
            notifier=recording_notifier,
            sheet_logger=google_sheets_trade_logger,
            config=cfg,
        )

    # Order execution and state persistence succeed completely unimpeded
    assert exec_result["submitted_count"] == 1
    assert exec_result["state_persisted"] is True
    assert len(stub_broker_port.submitted_orders) == 1
    assert "google_sheets_logging_failed" in caplog.text


def test_disabled_env_and_dry_run_skip_google_sheets_writes(
    sample_executed_risk_output: RiskGateOutput,
    stub_broker_port: StubBrokerExecutionPort,
    in_memory_state_store: InMemoryStateStore,
    recording_notifier: RecordingNotifierPort,
    workflow_config: WorkflowConfig,
    fake_google_drive_client: FakeGoogleDriveClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_SHEETS_LOGGING_ENABLED", "false")
    disabled_logger = GoogleSheetsTradeLogger.from_env(client=fake_google_drive_client)
    assert disabled_logger.enabled is False

    handle_execute_orders(
        sample_executed_risk_output.model_dump(mode="json"),
        broker_port=stub_broker_port,
        state_store=in_memory_state_store,
        notifier=recording_notifier,
        sheet_logger=disabled_logger,
        config=workflow_config,
    )
    assert len(fake_google_drive_client.calls) == 0

    # Dry-run on logger skips writes even when enabled
    dry_run_logger = GoogleSheetsTradeLogger(
        client=fake_google_drive_client,
        enabled=True,
        dry_run=True,
    )
    handle_execute_orders(
        sample_executed_risk_output.model_dump(mode="json"),
        broker_port=stub_broker_port,
        state_store=InMemoryStateStore(),
        notifier=recording_notifier,
        sheet_logger=dry_run_logger,
        config=workflow_config,
    )
    assert len(fake_google_drive_client.calls) == 0

    # Dry-run on WorkflowConfig skips stage logging
    enabled_logger = GoogleSheetsTradeLogger(client=fake_google_drive_client, enabled=True)
    dry_cfg = replace(workflow_config, dry_run=True)
    handle_execute_orders(
        sample_executed_risk_output.model_dump(mode="json"),
        broker_port=stub_broker_port,
        state_store=InMemoryStateStore(),
        notifier=recording_notifier,
        sheet_logger=enabled_logger,
        config=dry_cfg,
    )
    assert len(fake_google_drive_client.calls) == 0
