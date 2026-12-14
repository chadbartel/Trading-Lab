"""Unit tests for the 4 Step Functions stage handlers and SOLID workflow services."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from tests.conftest import (
    FailingWorkflowClockPort,
    InMemoryStateStore,
    RecordingNotifierPort,
    StubBrokerExecutionPort,
    StubPortfolioReadPort,
    StubWorkflowClockPort,
    StubWorkflowMarketDataPort,
    make_bars,
)
from trading_lab.domain.models import Bar
from trading_lab.handlers.check_market_clock import handle_check_market_clock
from trading_lab.handlers.evaluate_signals import handle_evaluate_signals
from trading_lab.handlers.execute_orders import handle_execute_orders
from trading_lab.handlers.run_risk_gate import handle_run_risk_gate
from trading_lab.ports import ConfigurationError, RetryableNetworkError
from trading_lab.quant.schemas import VolatilityRegime
from trading_lab.schemas import (
    AccountSnapshot,
    ApprovedOrder,
    RegimeDiagnostics,
    RiskGateOutput,
    SignalEvaluationOutput,
    SignalProposal,
    StateStorePutItem,
    build_order_idempotency_key,
)
from trading_lab.workflow import WorkflowConfig


class TestCheckMarketClockStage:
    """Stage 1: CheckMarketClock handler tests."""

    def test_market_open_returns_typed_payload_with_zero_default_wait(
        self,
        sample_run_context_event: dict[str, Any],
        workflow_open_clock_port: StubWorkflowClockPort,
        workflow_config: WorkflowConfig,
    ) -> None:
        result = handle_check_market_clock(
            sample_run_context_event,
            clock_port=workflow_open_clock_port,
            config=workflow_config,
        )

        assert result["run_id"] == "run-20260316-001"
        assert result["market_open"] is True
        assert result["session_date"] == "2026-03-16"
        assert result["wait_seconds"] == 0
        assert result["reason"] == "market_open"
        assert workflow_open_clock_port.call_count == 1

    def test_market_open_respects_post_open_wait_seconds_and_override(
        self,
        workflow_open_clock_port: StubWorkflowClockPort,
        workflow_config: WorkflowConfig,
    ) -> None:
        cfg_with_wait = replace(workflow_config, post_open_wait_seconds=180)
        result = handle_check_market_clock(
            {"run_id": "run-wait-1"},
            clock_port=workflow_open_clock_port,
            config=cfg_with_wait,
        )
        assert result["market_open"] is True
        assert result["wait_seconds"] == 180

        overridden = handle_check_market_clock(
            {"run_id": "run-wait-2", "wait_seconds_override": 45},
            clock_port=workflow_open_clock_port,
            config=cfg_with_wait,
        )
        assert overridden["wait_seconds"] == 45

    def test_market_closed_returns_false_and_zero_wait(
        self,
        sample_run_context_event: dict[str, Any],
        workflow_closed_clock_port: StubWorkflowClockPort,
        workflow_config: WorkflowConfig,
    ) -> None:
        cfg_with_wait = replace(workflow_config, post_open_wait_seconds=120)
        result = handle_check_market_clock(
            sample_run_context_event,
            clock_port=workflow_closed_clock_port,
            config=cfg_with_wait,
        )

        assert result["market_open"] is False
        assert result["session_date"] == "2026-01-19"
        assert result["wait_seconds"] == 0
        assert result["reason"] == "market_closed"

    def test_transient_clock_failure_propagates_retryable_error(
        self,
        sample_run_context_event: dict[str, Any],
        workflow_config: WorkflowConfig,
    ) -> None:
        failing_clock = FailingWorkflowClockPort()
        with pytest.raises(RetryableNetworkError, match="Simulated transient clock outage"):
            handle_check_market_clock(
                sample_run_context_event,
                clock_port=failing_clock,
                config=workflow_config,
            )


class TestEvaluateSignalsStage:
    """Stage 2: EvaluateSignals batched watchlist and regime classification tests."""

    def test_evaluates_normal_regime_and_generates_bullish_proposal(
        self,
        sample_clock_open_event: dict[str, Any],
        calm_bars: list[Bar],
        trending_up_bars: list[Bar],
        workflow_config: WorkflowConfig,
    ) -> None:
        spy_bars = [b.model_copy(update={"symbol": "SPY"}) for b in calm_bars]
        msft_bars = [b.model_copy(update={"symbol": "MSFT"}) for b in calm_bars]
        market_data = StubWorkflowMarketDataPort(
            {"AAPL": trending_up_bars, "MSFT": msft_bars, "SPY": spy_bars}
        )

        result = handle_evaluate_signals(
            sample_clock_open_event,
            market_data_port=market_data,
            config=workflow_config,
        )

        assert result["run_id"] == sample_clock_open_event["run_id"]
        assert result["session_date"] == "2026-03-16"
        assert result["market_regime"] == VolatilityRegime.NORMAL.value
        assert result["regime_diagnostics"]["proxy_symbol"] == "SPY"
        assert len(result["proposals"]) == 3

        aapl = next(p for p in result["proposals"] if p["symbol"] == "AAPL")
        assert aapl["side"] == "BUY"
        assert aapl["composite_score"] > 0.0
        assert "momentum" in aapl["signal_breakdown"]
        assert "mean_reversion" in aapl["signal_breakdown"]

    def test_classifies_elevated_vol_and_stress_regimes(
        self,
        sample_clock_open_event: dict[str, Any],
        elevated_vol_bars: list[Bar],
        stress_vol_bars: list[Bar],
        workflow_config: WorkflowConfig,
    ) -> None:
        elevated_spy = [b.model_copy(update={"symbol": "SPY"}) for b in elevated_vol_bars]
        elevated_data = StubWorkflowMarketDataPort(
            {"AAPL": elevated_vol_bars, "MSFT": elevated_vol_bars, "SPY": elevated_spy}
        )
        elevated_res = handle_evaluate_signals(
            sample_clock_open_event,
            market_data_port=elevated_data,
            config=workflow_config,
        )
        assert elevated_res["market_regime"] == VolatilityRegime.ELEVATED_VOL.value

        stress_spy = [b.model_copy(update={"symbol": "SPY"}) for b in stress_vol_bars]
        stress_data = StubWorkflowMarketDataPort(
            {"AAPL": stress_vol_bars, "MSFT": stress_vol_bars, "SPY": stress_spy}
        )
        stress_res = handle_evaluate_signals(
            sample_clock_open_event,
            market_data_port=stress_data,
            config=workflow_config,
        )
        assert stress_res["market_regime"] == VolatilityRegime.STRESS.value


class TestRunRiskGateStage:
    """Stage 3: RunRiskGate deterministic guardrails and duplicate-run tests."""

    @staticmethod
    def _make_signal_event(
        *,
        market_regime: VolatilityRegime = VolatilityRegime.NORMAL,
        proposals: list[SignalProposal],
        run_id: str = "run-20260316-001",
    ) -> dict[str, Any]:
        return SignalEvaluationOutput(
            run_id=run_id,
            session_date="2026-03-16",
            market_regime=market_regime,
            regime_diagnostics=RegimeDiagnostics(
                proxy_symbol="SPY",
                regime=market_regime,
                realized_vol_20d=0.16,
                baseline_vol_60d=0.15,
                vol_ratio=1.06,
                atr_14=3.0,
                bars_used=90,
            ),
            watchlist=["AAPL", "MSFT", "SPY"],
            proposals=proposals,
        ).model_dump(mode="json")

    def test_approves_vol_targeted_buy_with_stop_loss_and_idempotency_key(
        self,
        sample_account_snapshot: AccountSnapshot,
        in_memory_state_store: InMemoryStateStore,
        workflow_config: WorkflowConfig,
    ) -> None:
        event = self._make_signal_event(
            market_regime=VolatilityRegime.NORMAL,
            proposals=[
                SignalProposal(
                    symbol="AAPL",
                    side="BUY",
                    composite_score=0.45,
                    confidence=0.80,
                    latest_price=200.0,
                    regime=VolatilityRegime.NORMAL,
                    realized_vol_20d=0.18,
                    baseline_vol_60d=0.16,
                    vol_ratio=1.12,
                    atr_14=3.0,
                )
            ],
        )

        result = handle_run_risk_gate(
            event,
            portfolio_port=StubPortfolioReadPort(sample_account_snapshot),
            state_store=in_memory_state_store,
            config=workflow_config,
        )

        assert len(result["approved_orders"]) == 1
        assert result["rejected_reasons"] == []
        order = result["approved_orders"][0]
        assert order["symbol"] == "AAPL"
        assert order["side"] == "BUY"
        assert order["paper_only"] is True
        assert order["stop_loss_price"] == pytest.approx(194.0)
        assert order["notional"] <= 5000.0
        assert order["idempotency_key"] == build_order_idempotency_key(
            run_id="run-20260316-001",
            session_date="2026-03-16",
            symbol="AAPL",
            side="BUY",
        )

    def test_scales_buy_in_elevated_vol_and_blocks_buy_in_stress_while_allowing_sell(
        self,
        sample_account_snapshot: AccountSnapshot,
        in_memory_state_store: InMemoryStateStore,
        workflow_config: WorkflowConfig,
    ) -> None:
        buy_proposal = SignalProposal(
            symbol="AAPL",
            side="BUY",
            composite_score=0.50,
            confidence=0.82,
            latest_price=200.0,
            regime=VolatilityRegime.ELEVATED_VOL,
            realized_vol_20d=0.15,
            baseline_vol_60d=0.11,
            vol_ratio=1.36,
            atr_14=2.0,
        )
        elevated_res = handle_run_risk_gate(
            self._make_signal_event(
                market_regime=VolatilityRegime.ELEVATED_VOL,
                proposals=[buy_proposal],
            ),
            portfolio_port=StubPortfolioReadPort(sample_account_snapshot),
            state_store=in_memory_state_store,
            config=workflow_config,
        )
        assert len(elevated_res["approved_orders"]) == 1
        assert elevated_res["approved_orders"][0]["regime_multiplier"] == pytest.approx(0.6)
        assert elevated_res["approved_orders"][0]["notional"] <= 3000.0

        # In STRESS regime: BUY blocked, risk-reducing SELL on held MSFT approved.
        stress_res = handle_run_risk_gate(
            self._make_signal_event(
                market_regime=VolatilityRegime.STRESS,
                proposals=[
                    buy_proposal.model_copy(update={"regime": VolatilityRegime.STRESS}),
                    SignalProposal(
                        symbol="MSFT",
                        side="SELL",
                        composite_score=-0.42,
                        confidence=0.75,
                        latest_price=410.0,
                        regime=VolatilityRegime.STRESS,
                        realized_vol_20d=0.35,
                        baseline_vol_60d=0.15,
                        vol_ratio=2.33,
                        atr_14=8.0,
                    ),
                ],
            ),
            portfolio_port=StubPortfolioReadPort(sample_account_snapshot),
            state_store=in_memory_state_store,
            config=workflow_config,
        )
        assert [o["symbol"] for o in stress_res["approved_orders"]] == ["MSFT"]
        assert stress_res["approved_orders"][0]["side"] == "SELL"
        assert stress_res["rejected_reasons"][0]["rule_code"] == "RULE_STRESS_REGIME_BLOCKED"

    def test_enforces_drawdown_killswitch_and_duplicate_run_rejection(
        self,
        sample_account_snapshot: AccountSnapshot,
        in_memory_state_store: InMemoryStateStore,
        workflow_config: WorkflowConfig,
    ) -> None:
        proposal = SignalProposal(
            symbol="AAPL",
            side="BUY",
            composite_score=0.50,
            confidence=0.80,
            latest_price=200.0,
            regime=VolatilityRegime.NORMAL,
            realized_vol_20d=0.15,
            baseline_vol_60d=0.15,
            vol_ratio=1.0,
            atr_14=2.5,
        )
        event = self._make_signal_event(proposals=[proposal])

        # Drawdown kill-switch
        breached_account = sample_account_snapshot.model_copy(update={"daily_drawdown_pct": 0.035})
        dd_res = handle_run_risk_gate(
            event,
            portfolio_port=StubPortfolioReadPort(breached_account),
            state_store=in_memory_state_store,
            config=workflow_config,
        )
        assert dd_res["approved_orders"] == []
        assert dd_res["rejected_reasons"][0]["rule_code"] == "RULE_DAILY_DRAWDOWN_KILLSWITCH"

        # Duplicate-run protection via state store
        in_memory_state_store.put_item(
            namespace="trading-lab",
            entity_type="session_run",
            item=StateStorePutItem(
                item_id="2026-03-16:run-20260316-001",
                payload={"submitted_count": 1},
            ),
        )
        dup_res = handle_run_risk_gate(
            event,
            portfolio_port=StubPortfolioReadPort(sample_account_snapshot),
            state_store=in_memory_state_store,
            config=workflow_config,
        )
        assert dup_res["approved_orders"] == []
        assert dup_res["rejected_reasons"][0]["rule_code"] == "RULE_DUPLICATE_RUN_ORDER"


class TestExecuteOrdersStage:
    """Stage 4: ExecuteOrders idempotency, state persistence, and guardrail tests."""

    @staticmethod
    def _make_risk_event() -> dict[str, Any]:
        key = build_order_idempotency_key(
            run_id="run-20260316-001",
            session_date="2026-03-16",
            symbol="AAPL",
            side="BUY",
        )
        return RiskGateOutput(
            run_id="run-20260316-001",
            session_date="2026-03-16",
            market_regime=VolatilityRegime.NORMAL,
            portfolio_equity=100_000.0,
            portfolio_cash=92_000.0,
            daily_drawdown_pct=0.0,
            approved_orders=[
                ApprovedOrder(
                    idempotency_key=key,
                    symbol="AAPL",
                    side="BUY",
                    quantity=20.0,
                    reference_price=200.0,
                    notional=4000.0,
                    stop_loss_price=194.0,
                    stop_loss_pct=0.03,
                    regime=VolatilityRegime.NORMAL,
                    regime_multiplier=1.0,
                    vol_target_multiplier=1.0,
                    composite_score=0.45,
                    paper_only=True,
                )
            ],
            rejected_reasons=[],
        ).model_dump(mode="json")

    def test_idempotent_retry_never_double_submits_order(
        self,
        stub_broker_port: StubBrokerExecutionPort,
        in_memory_state_store: InMemoryStateStore,
        recording_notifier: RecordingNotifierPort,
        workflow_config: WorkflowConfig,
    ) -> None:
        cfg = replace(workflow_config, enable_execution_summary_email=True)
        risk_event = self._make_risk_event()

        first = handle_execute_orders(
            risk_event,
            broker_port=stub_broker_port,
            state_store=in_memory_state_store,
            notifier=recording_notifier,
            config=cfg,
        )
        assert first["submitted_count"] == 1
        assert first["deduplicated_count"] == 0
        assert first["state_persisted"] is True
        assert first["notification_sent"] is True
        assert len(stub_broker_port.submitted_orders) == 1
        assert len(recording_notifier.sent_payloads) == 1

        # Simulate Step Functions retry with identical input payload
        retry = handle_execute_orders(
            risk_event,
            broker_port=stub_broker_port,
            state_store=in_memory_state_store,
            notifier=recording_notifier,
            config=cfg,
        )
        assert retry["submitted_count"] == 0
        assert retry["deduplicated_count"] == 1
        assert retry["executions"][0]["status"] == "deduplicated"
        assert retry["executions"][0]["deduplicated"] is True
        # Broker MUST NOT be invoked a second time
        assert len(stub_broker_port.submitted_orders) == 1

    def test_refuses_execution_when_order_execution_flag_disabled(
        self,
        stub_broker_port: StubBrokerExecutionPort,
        in_memory_state_store: InMemoryStateStore,
        recording_notifier: RecordingNotifierPort,
        workflow_config: WorkflowConfig,
    ) -> None:
        disabled_cfg = replace(workflow_config, order_execution_enabled=False)
        with pytest.raises(ConfigurationError, match="ORDER_EXECUTION_ENABLED"):
            handle_execute_orders(
                self._make_risk_event(),
                broker_port=stub_broker_port,
                state_store=in_memory_state_store,
                notifier=recording_notifier,
                config=disabled_cfg,
            )

    def test_full_four_stage_pipeline_handoff_end_to_end(
        self,
        sample_run_context_event: dict[str, Any],
        workflow_open_clock_port: StubWorkflowClockPort,
        calm_bars: list[Bar],
        sample_account_snapshot: AccountSnapshot,
        stub_broker_port: StubBrokerExecutionPort,
        in_memory_state_store: InMemoryStateStore,
        recording_notifier: RecordingNotifierPort,
        workflow_config: WorkflowConfig,
    ) -> None:
        uptrend_aapl = make_bars("AAPL", [100.0 * (1.004**i) for i in range(80)], spread_pct=0.005)
        spy_bars = [b.model_copy(update={"symbol": "SPY"}) for b in calm_bars]
        msft_bars = [b.model_copy(update={"symbol": "MSFT"}) for b in calm_bars]
        market_data = StubWorkflowMarketDataPort(
            {"AAPL": uptrend_aapl, "MSFT": msft_bars, "SPY": spy_bars}
        )

        s1 = handle_check_market_clock(
            sample_run_context_event,
            clock_port=workflow_open_clock_port,
            config=workflow_config,
        )
        assert s1["market_open"] is True

        s2 = handle_evaluate_signals(
            s1,
            market_data_port=market_data,
            config=workflow_config,
        )
        assert s2["market_regime"] == VolatilityRegime.NORMAL.value

        s3 = handle_run_risk_gate(
            s2,
            portfolio_port=StubPortfolioReadPort(sample_account_snapshot),
            state_store=in_memory_state_store,
            config=workflow_config,
        )
        assert len(s3["approved_orders"]) >= 1

        s4 = handle_execute_orders(
            s3,
            broker_port=stub_broker_port,
            state_store=in_memory_state_store,
            notifier=recording_notifier,
            config=workflow_config,
        )
        assert s4["submitted_count"] == len(s3["approved_orders"])
        assert s4["deduplicated_count"] == 0


def test_lambda_handlers_import_without_homelab_only_dependencies() -> None:
    """Guard against Lambda Runtime.ImportModuleError when homelab-only packages are absent."""
    import subprocess
    import sys

    script = (
        "import importlib, sys\n"
        "blocked = ("
        "'pydantic_settings', 'fastapi', 'sqlalchemy', 'psycopg', "
        "'apscheduler', 'alpaca', 'httpx', 'feedparser', 'jinja2', 'uvicorn'"
        ")\n"
        "for mod in blocked:\n"
        "    sys.modules[mod] = None\n"
        "for handler in ("
        "'trading_lab.handlers.check_market_clock', "
        "'trading_lab.handlers.evaluate_signals', "
        "'trading_lab.handlers.run_risk_gate', "
        "'trading_lab.handlers.execute_orders'"
        "):\n"
        "    mod = importlib.import_module(handler)\n"
        "    assert callable(mod.lambda_handler)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lambda handler import leaked homelab dep:\n{proc.stderr}"
