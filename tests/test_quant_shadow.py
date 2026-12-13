"""Unit and integration tests for the modular shadow-mode quantitative layer."""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
import pytest

from tests.conftest import (
    FailingMarketBarsPort,
    StubMarketBarsPort,
    make_bars,
    make_mock_ollama_transport,
    make_thesis,
)
from trading_lab.analytics.quantitative import DeterministicQuantitativeAnalyzer
from trading_lab.domain.models import RiskDecision, TradeAction
from trading_lab.execution.broker import VirtualLedgerBrokerExecutor
from trading_lab.llm.ollama_engine import OllamaThesisEngine
from trading_lab.providers.market_data import SyntheticMarketDataProvider
from trading_lab.providers.news import SyntheticNewsProvider
from trading_lab.quant import (
    CompositeQuantEvaluator,
    MarketBarsPort,
    MeanReversionSignalGenerator,
    MomentumSignalGenerator,
    PositionSizerPort,
    QuantSignalPort,
    RealizedVolRegimeClassifier,
    RegimeClassifierPort,
    ShadowQuantObserver,
    VolatilityRegime,
    VolatilityTargetPositionSizer,
    build_shadow_quant_observer,
)
from trading_lab.risk.gate import DeterministicRiskGate
from trading_lab.services.pipeline import TradingPipelineOrchestrator
from trading_lab.services.reflection import WeeklyReflectionService


def test_protocol_conformance(stub_bars_port) -> None:
    assert isinstance(stub_bars_port, MarketBarsPort)
    assert isinstance(MomentumSignalGenerator(), QuantSignalPort)
    assert isinstance(MeanReversionSignalGenerator(), QuantSignalPort)
    assert isinstance(RealizedVolRegimeClassifier(), RegimeClassifierPort)
    assert isinstance(VolatilityTargetPositionSizer(), PositionSizerPort)


def test_regime_classifier_distinguishes_normal_elevated_and_stress(
    calm_bars,
    elevated_vol_bars,
    stress_vol_bars,
    black_swan_bars,
) -> None:
    classifier = RealizedVolRegimeClassifier(outlier_sigma_threshold=3.0)

    normal = classifier.classify(calm_bars)
    assert normal.regime == VolatilityRegime.NORMAL
    assert normal.vol_ratio < 1.25
    assert normal.outlier_triggered is False
    assert normal.atr_14 > 0.0

    elevated = classifier.classify(elevated_vol_bars)
    assert elevated.regime == VolatilityRegime.ELEVATED_VOL
    assert 1.25 <= elevated.vol_ratio <= 1.75
    assert elevated.outlier_triggered is False

    stress_vol = classifier.classify(stress_vol_bars)
    assert stress_vol.regime == VolatilityRegime.STRESS
    assert stress_vol.vol_ratio > 1.75

    stress_shock = classifier.classify(black_swan_bars)
    assert stress_shock.regime == VolatilityRegime.STRESS
    assert stress_shock.outlier_triggered is True
    assert abs(stress_shock.latest_return_zscore) > 3.0


def test_regime_classifier_handles_short_history_gracefully() -> None:
    classifier = RealizedVolRegimeClassifier()
    short = make_bars("AAPL", [100.0, 101.0])
    assessment = classifier.classify(short)
    assert assessment.regime == VolatilityRegime.NORMAL
    assert assessment.bars_used == 2


def test_signal_generators_bounded_and_directional(
    trending_up_bars,
    trending_down_bars,
    overbought_bars,
    oversold_bars,
) -> None:
    mom = MomentumSignalGenerator()
    mr = MeanReversionSignalGenerator()

    up_reading = mom.evaluate("AAPL", trending_up_bars)
    down_reading = mom.evaluate("AAPL", trending_down_bars)
    assert -1.0 <= up_reading.score <= 1.0
    assert -1.0 <= down_reading.score <= 1.0
    assert up_reading.score > 0.3
    assert down_reading.score < -0.3
    assert 0.0 <= up_reading.confidence <= 1.0

    ob_reading = mr.evaluate("AAPL", overbought_bars)
    os_reading = mr.evaluate("AAPL", oversold_bars)
    assert -1.0 <= ob_reading.score <= 1.0
    assert -1.0 <= os_reading.score <= 1.0
    assert ob_reading.score < -0.5  # contrarian short bias on extreme rally
    assert os_reading.score > 0.5  # contrarian long bias on extreme drop
    assert ob_reading.metadata["z_score_20d"] > 2.0
    assert os_reading.metadata["z_score_20d"] < -2.0


def test_signal_generators_handle_insufficient_bars_gracefully() -> None:
    short = make_bars("AAPL", [100.0 + i for i in range(10)])
    mom_res = MomentumSignalGenerator().evaluate("AAPL", short)
    mr_res = MeanReversionSignalGenerator().evaluate("AAPL", short)

    assert mom_res.score == 0.0
    assert mom_res.confidence == 0.0
    assert mr_res.score == 0.0
    assert mr_res.confidence == 0.0

    composite = CompositeQuantEvaluator(
        signals=[MomentumSignalGenerator(), MeanReversionSignalGenerator()],
        weights={"momentum": 0.6, "mean_reversion": 0.4},
    ).evaluate("AAPL", short)
    assert composite.composite_score == 0.0
    assert set(composite.breakdown_map().keys()) == {"momentum", "mean_reversion"}


def test_composite_quant_evaluator_aggregates_weighted_signals(trending_up_bars) -> None:
    evaluator = CompositeQuantEvaluator(
        signals=[MomentumSignalGenerator(), MeanReversionSignalGenerator()],
        weights={"momentum": 0.75, "mean_reversion": 0.25},
    )
    result = evaluator.evaluate("AAPL", trending_up_bars)
    assert -1.0 <= result.composite_score <= 1.0
    assert 0.0 <= result.composite_confidence <= 1.0
    assert len(result.signals) == 2
    assert set(result.weights.keys()) == {"momentum", "mean_reversion"}
    assert sum(result.weights.values()) == pytest.approx(1.0, abs=1e-4)


def test_position_sizer_shrinks_on_vol_and_atr_spikes_and_respects_caps(
    calm_bars,
    stress_vol_bars,
) -> None:
    sizer = VolatilityTargetPositionSizer(
        target_annual_vol=0.15,
        risk_per_trade=0.01,
        base_position_pct=0.05,
    )
    equity = 100_000.0
    price = 200.0

    calm_normal = sizer.size_position(equity, price, calm_bars, VolatilityRegime.NORMAL)
    calm_elevated = sizer.size_position(equity, price, calm_bars, VolatilityRegime.ELEVATED_VOL)
    calm_stress = sizer.size_position(equity, price, calm_bars, VolatilityRegime.STRESS)
    spike_stress = sizer.size_position(equity, price, stress_vol_bars, VolatilityRegime.STRESS)

    # Volatility multiplier clamped to [0.25, 1.25].
    assert 0.25 <= calm_normal.vol_target_multiplier <= 1.25
    assert calm_normal.regime_multiplier == pytest.approx(1.0)
    assert calm_elevated.regime_multiplier == pytest.approx(0.6)
    assert calm_stress.regime_multiplier == pytest.approx(0.25)

    # Regime escalation and vol/ATR spike strictly reduce exposure.
    assert calm_normal.recommended_notional > calm_elevated.recommended_notional
    assert calm_elevated.recommended_notional > calm_stress.recommended_notional
    assert calm_normal.recommended_notional > spike_stress.recommended_notional
    assert spike_stress.recommended_notional > 0.0
    # Respects upper notional cap (1.25 * 5% = 6.25% of equity in NORMAL).
    assert calm_normal.recommended_notional <= equity * 0.05 * 1.25 + 1e-4


def test_shadow_observer_records_shadow_evaluation_and_blocks_in_stress(
    settings,
    repo,
    trending_up_bars,
    black_swan_bars,
    sample_buy_thesis,
    sample_approved_buy_decision,
) -> None:
    spy_calm = [b.model_copy(update={"symbol": "SPY"}) for b in trending_up_bars]
    normal_port = StubMarketBarsPort({"AAPL": trending_up_bars, "SPY": spy_calm})
    observer = build_shadow_quant_observer(
        settings=settings,
        repository=repo,
        bars_port=normal_port,
    )

    rec = observer.observe(
        thesis=sample_buy_thesis,
        decision=sample_approved_buy_decision,
        equity=100_000.0,
        price=trending_up_bars[-1].close,
    )
    assert rec is not None
    assert rec.gate_mode == "shadow"
    assert rec.symbol == "AAPL"
    assert rec.thesis_id == sample_buy_thesis.id
    assert rec.risk_decision_id == sample_approved_buy_decision.id
    assert rec.volatility_regime == VolatilityRegime.NORMAL
    assert rec.shadow_approved is True
    assert rec.shadow_notional > 0.0

    # Under black-swan shock, shadow blocks BUY while live decision remains untouched.
    stress_port = StubMarketBarsPort({"AAPL": black_swan_bars, "SPY": spy_calm})
    stress_observer = build_shadow_quant_observer(
        settings=settings,
        repository=repo,
        bars_port=stress_port,
    )
    stress_rec = stress_observer.observe(
        thesis=sample_buy_thesis,
        decision=sample_approved_buy_decision,
        equity=100_000.0,
        price=black_swan_bars[-1].close,
    )
    assert stress_rec is not None
    assert stress_rec.volatility_regime == VolatilityRegime.STRESS
    assert stress_rec.shadow_approved is False
    assert stress_rec.shadow_notional == 0.0

    stored = repo.list_shadow_evaluations(limit=10)
    assert len(stored) == 2


def test_shadow_observer_never_disrupts_on_bars_port_exception(
    settings,
    repo,
    failing_bars_port,
    sample_buy_thesis,
    sample_approved_buy_decision,
    caplog,
) -> None:
    observer = ShadowQuantObserver(
        settings=settings,
        bars_port=failing_bars_port,
        regime_classifier=RealizedVolRegimeClassifier(),
        composite_evaluator=CompositeQuantEvaluator(
            [MomentumSignalGenerator(), MeanReversionSignalGenerator()]
        ),
        position_sizer=VolatilityTargetPositionSizer(),
        repository=repo,
    )
    with caplog.at_level(logging.WARNING):
        result = observer.observe(
            thesis=sample_buy_thesis,
            decision=sample_approved_buy_decision,
            equity=100_000.0,
            price=200.0,
        )
    assert result is None
    assert "ShadowQuantObserver failed" in caplog.text
    assert repo.list_shadow_evaluations() == []


@pytest.mark.asyncio
async def test_live_pipeline_executes_uninterrupted_when_shadow_port_raises(
    settings,
    repo,
) -> None:
    """Critical Isolation Rule: failing shadow quant port must NEVER disrupt live qwen3 loop."""

    def buy_aapl_handler(body: dict[str, Any]) -> httpx.Response:
        user_msg = json.loads(body["messages"][-1]["content"])
        sym = user_msg.get("symbol", "AAPL")
        payload = (
            {
                "action": "BUY",
                "confidence": 0.85,
                "sentiment_score": 0.7,
                "target_position_pct": 0.04,
                "stop_loss_pct": 0.03,
                "catalyst_summary": "Strong trend.",
                "rationale": "Live BUY must succeed even when shadow observer fails.",
            }
            if sym == "AAPL"
            else {
                "action": "HOLD",
                "confidence": 0.55,
                "sentiment_score": 0.0,
                "target_position_pct": 0.0,
                "stop_loss_pct": 0.03,
                "catalyst_summary": "Neutral.",
                "rationale": "Hold.",
            }
        )
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": json.dumps(payload)}},
        )

    llm = OllamaThesisEngine(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        transport=make_mock_ollama_transport(buy_aapl_handler),
    )
    broker = VirtualLedgerBrokerExecutor(
        repository=repo,
        initial_cash=settings.initial_cash,
        paper_only=settings.paper_only,
    )
    broken_observer = build_shadow_quant_observer(
        settings=settings,
        repository=repo,
        bars_port=FailingMarketBarsPort("TimescaleDB timeout"),
    )
    orchestrator = TradingPipelineOrchestrator(
        settings=settings,
        market_data=SyntheticMarketDataProvider(),
        news_provider=SyntheticNewsProvider(),
        quant_analyzer=DeterministicQuantitativeAnalyzer(),
        llm_engine=llm,
        risk_gate=DeterministicRiskGate(settings),
        broker=broker,
        repository=repo,
        reflection_service=WeeklyReflectionService(
            settings=settings,
            repository=repo,
            llm_engine=llm,
        ),
        shadow_observer=broken_observer,
    )

    summary = await orchestrator.run_trading_cycle()
    assert summary.theses_generated == 4
    assert summary.decisions_approved == 1
    assert summary.orders_executed == 1
    assert repo.get_position("AAPL") is not None
    assert repo.list_shadow_evaluations() == []


def test_fastapi_quant_shadow_summary_endpoint_and_dashboard(test_client) -> None:
    # Before any cycle runs, endpoint returns 200 with safe defaults.
    initial = test_client.get("/api/quant/shadow-summary")
    assert initial.status_code == 200
    init_data = initial.json()
    assert init_data["quant_gate_mode"] == "shadow"
    assert init_data["latest_volatility_regime"] in {"NORMAL", "ELEVATED_VOL", "STRESS"}
    assert init_data["shadow_evaluation_count"] == 0
    assert init_data["reflection_guardrails"]["outlier_events_count"] == 0
    assert init_data["reflection_guardrails"]["clamped_weight_updates_count"] == 0

    # Run a live trading cycle and a weekly reflection.
    cycle_resp = test_client.post("/api/cycles/run")
    assert cycle_resp.status_code == 200
    assert cycle_resp.json()["orders_executed"] == 1

    ref_resp = test_client.post("/api/reflections/run")
    assert ref_resp.status_code == 200

    # Shadow summary now reflects recorded evaluations and reflection audits.
    after = test_client.get("/api/quant/shadow-summary")
    assert after.status_code == 200
    data = after.json()
    assert data["quant_gate_mode"] == "shadow"
    assert data["latest_volatility_regime"] in {"NORMAL", "ELEVATED_VOL", "STRESS"}
    assert data["shadow_evaluation_count"] == 4
    assert len(data["recent_evaluations"]) == 4
    first_eval = data["recent_evaluations"][0]
    for key in (
        "symbol",
        "thesis_id",
        "live_action",
        "live_approved",
        "volatility_regime",
        "composite_score",
        "shadow_approved",
        "shadow_notional",
    ):
        assert key in first_eval
    assert data["reflection_guardrails"]["recent_reflections_checked"] == 1

    # Dashboard HTML renders the shadow panel while preserving required health markers.
    dash = test_client.get("/")
    assert dash.status_code == 200
    assert "Trading Lab — Autonomous Paper-Trading Dashboard" in dash.text
    assert 'data-trading-lab-health="ok"' in dash.text
    assert "Quantitative Shadow Layer" in dash.text
    assert "MODE: SHADOW" in dash.text


def test_shadow_observer_sell_and_rejected_paths(settings, repo, stub_bars_port) -> None:
    observer = build_shadow_quant_observer(
        settings=settings,
        repository=repo,
        bars_port=stub_bars_port,
    )
    sell_thesis = make_thesis(symbol="AAPL", action=TradeAction.SELL, confidence=0.8)
    sell_decision = RiskDecision(
        thesis_id=sell_thesis.id,
        symbol="AAPL",
        requested_action=TradeAction.SELL,
        approved=True,
        rule_code="APPROVED",
        reason="Exit open position",
        requested_notional=3500.0,
        approved_quantity=17.5,
        portfolio_equity=100000.0,
        daily_drawdown_pct=0.0,
    )
    rec = observer.observe(
        thesis=sell_thesis,
        decision=sell_decision,
        equity=100000.0,
        price=200.0,
    )
    assert rec is not None
    assert rec.shadow_approved is True
    assert rec.shadow_notional == pytest.approx(3500.0)
