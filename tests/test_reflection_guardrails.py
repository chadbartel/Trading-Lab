"""Unit and integration tests for black-swan outlier guardrails and weight drift clamping."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from tests.conftest import make_mock_ollama_transport
from trading_lab.domain.models import HeuristicWeights, PortfolioSnapshot
from trading_lab.llm.ollama_engine import OllamaThesisEngine
from trading_lab.quant.guardrails import OutlierGuardrailService, WeightDriftClamper
from trading_lab.services.reflection import WeeklyReflectionService


def test_outlier_guardrail_flags_3sigma_shocks_and_winsorizes_pnl() -> None:
    service = OutlierGuardrailService(sigma_threshold=3.0, vol_window=20)
    base = datetime(2026, 6, 1, 20, 0, tzinfo=UTC)

    # 20 calm prior trading days (~0.5% daily moves -> sample std ~0.00513).
    prior_returns = [0.005 if i % 2 == 0 else -0.005 for i in range(20)]
    observations = [
        (base + timedelta(days=1), "2026-06-02", 0.004),
        (base + timedelta(days=2), "2026-06-03", -0.095),  # exogenous ~-18.5 sigma shock
        (base + timedelta(days=3), "2026-06-04", 0.003),
    ]

    result = service.analyze_returns(
        observations,
        baseline_equity=100_000.0,
        prior_returns=prior_returns,
    )

    assert result.outlier_count == 1
    assert result.observations[0].is_exogenous_outlier is False
    assert result.observations[1].is_exogenous_outlier is True
    assert result.observations[2].is_exogenous_outlier is False

    # Winsorized return clips the -9.5% shock to -3.0 * sigma (~ -1.54%), far less severe than raw.
    shock_obs = result.observations[1]
    assert shock_obs.z_score < -3.0
    assert shock_obs.winsorized_return == pytest.approx(
        -3.0 * shock_obs.rolling_daily_vol,
        abs=1e-5,
    )
    assert result.raw_return_pct < -0.08
    assert result.winsorized_return_pct > -0.02
    assert result.winsorized_pnl_dollars > result.raw_pnl_dollars + 5000.0


def test_weight_drift_clamper_caps_extreme_shifts_and_preserves_bounds(
    sample_heuristics,
    extreme_conservative_weight_proposal,
    caplog,
) -> None:
    clamper = WeightDriftClamper(
        max_weekly_delta=0.10,
        min_weight=0.05,
        max_weight=0.70,
    )

    with caplog.at_level(logging.WARNING):
        result = clamper.clamp(
            previous=sample_heuristics,
            proposed=extreme_conservative_weight_proposal,
            version=2,
            notes="Clamped extreme conservative shift",
        )

    assert result.was_clamped is True
    assert "volatility_penalty_weight" in result.clamped_keys
    assert "momentum_weight" in result.clamped_keys
    assert "WeightDriftClamper clamped" in caplog.text

    prev_map = sample_heuristics.weight_map()
    new_map = result.weights.weight_map()
    assert sum(new_map.values()) == pytest.approx(1.0, abs=1e-4)

    for key, new_val in new_map.items():
        assert 0.05 <= new_val <= 0.70
        assert abs(new_val - prev_map[key]) <= 0.10 + 1e-4

    # Volatility penalty started at 0.10 and proposed 0.90; must not exceed 0.20 (+0.10 cap).
    assert new_map["volatility_penalty_weight"] <= 0.20 + 1e-4


def test_weight_drift_clamper_allows_small_valid_shifts_unclamped(
    sample_heuristics,
) -> None:
    clamper = WeightDriftClamper(max_weekly_delta=0.10, min_weight=0.05, max_weight=0.70)
    small_proposal = {
        "momentum_weight": 0.32,
        "trend_weight": 0.27,
        "mean_reversion_weight": 0.16,
        "news_sentiment_weight": 0.15,
        "volatility_penalty_weight": 0.10,
    }
    result = clamper.clamp(
        previous=sample_heuristics,
        proposed=small_proposal,
        version=2,
        notes="Minor adjustment",
    )
    assert result.was_clamped is False
    assert result.clamped_keys == []
    assert result.weights.weight_map() == pytest.approx(small_proposal, abs=1e-4)


def test_weight_drift_clamper_handles_non_finite_values_safely() -> None:
    prev = HeuristicWeights(version=1)
    clamper = WeightDriftClamper(max_weekly_delta=0.10, min_weight=0.05, max_weight=0.70)
    result = clamper.clamp(
        previous=prev,
        proposed={
            "momentum_weight": float("nan"),
            "trend_weight": float("inf"),
            "mean_reversion_weight": 0.20,
            "news_sentiment_weight": 0.15,
            "volatility_penalty_weight": 0.10,
        },
        version=2,
        notes="Sanitized non-finite proposal",
    )
    new_map = result.weights.weight_map()
    assert sum(new_map.values()) == pytest.approx(1.0, abs=1e-4)
    for key, val in new_map.items():
        assert 0.05 <= val <= 0.70
        assert abs(val - prev.weight_map()[key]) <= 0.10 + 1e-4


@pytest.mark.asyncio
async def test_weekly_reflection_passes_raw_and_winsorized_pnl_and_clamps_weights(
    settings,
    repo,
    calm_bars,
    extreme_conservative_weight_proposal,
) -> None:
    # Seed calm SPY bars so rolling 20-day daily vol (~0.35%) is established.
    spy_bars = [b.model_copy(update={"symbol": "SPY"}) for b in calm_bars]
    repo.upsert_bars(spy_bars)

    now = datetime.now(UTC)
    # Seed snapshots over the past 5 days including one exogenous -8% single-day crash.
    equities = [100_000.0, 100_300.0, 92_276.0, 92_550.0, 92_800.0]
    for offset, eq in enumerate(equities):
        repo.save_snapshot(
            PortfolioSnapshot(
                timestamp=now - timedelta(days=5 - offset),
                equity=eq,
                cash=eq,
                positions_value=0.0,
                daily_return_pct=0.0,
                daily_drawdown_pct=0.0,
                spy_price=500.0,
                spy_benchmark_equity=100_000.0,
                alpha_vs_spy_pct=0.0,
            )
        )

    captured_prompts: list[dict[str, Any]] = []

    def reflection_handler(body: dict[str, Any]) -> httpx.Response:
        captured_prompts.append(
            {
                "system": body["messages"][0]["content"],
                "user": json.loads(body["messages"][-1]["content"]),
            }
        )
        content = json.dumps(
            {
                "summary": "Severe exogenous drop detected; evaluated normal-regime quality.",
                "lessons_learned": ["Do not over-react to exogenous tail shocks."],
                "notes": "Panicked weight shift test.",
                "suggested_weights": extreme_conservative_weight_proposal,
            }
        )
        return httpx.Response(200, json={"message": {"role": "assistant", "content": content}})

    llm = OllamaThesisEngine(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        transport=make_mock_ollama_transport(reflection_handler),
    )
    svc = WeeklyReflectionService(settings=settings, repository=repo, llm_engine=llm)
    report = await svc.run_weekly_reflection(window_days=7)

    # Verify prompt received BOTH raw and winsorized P&L plus exogenous outlier guidance.
    assert len(captured_prompts) == 1
    sys_prompt = captured_prompts[0]["system"]
    user_ctx = captured_prompts[0]["user"]
    assert "winsorized" in sys_prompt.lower()
    assert user_ctx["outlier_events_count"] >= 1
    assert user_ctx["raw_return_pct"] < user_ctx["winsorized_return_pct"]
    assert user_ctx["raw_pnl_dollars"] < user_ctx["winsorized_pnl_dollars"]
    assert any(obs["is_exogenous_outlier"] for obs in user_ctx["exogenous_outliers"])
    assert "winsorized" in user_ctx["outlier_guidance"].lower()

    # Verify post-processor clamped extreme weight reductions to +/- 0.10.
    prev_map = report.previous_weights.weight_map()
    new_map = report.updated_weights.weight_map()
    for key, val in new_map.items():
        assert 0.05 <= val <= 0.70
        assert abs(val - prev_map[key]) <= settings.max_weekly_weight_delta + 1e-4

    assert report.outlier_events_count >= 1
    assert report.clamped_weights_count >= 1

    # Verify additive reflection_guardrail_audits table persisted and enriched list_reflections.
    audits = repo.list_reflection_guardrail_audits(limit=5)
    assert len(audits) == 1
    assert audits[0].reflection_id == report.id
    assert audits[0].outlier_events_count >= 1
    assert audits[0].clamped_weights_count >= 1

    reloaded = repo.list_reflections(limit=5)
    assert len(reloaded) == 1
    assert reloaded[0].outlier_events_count == audits[0].outlier_events_count
    assert reloaded[0].clamped_weights_count == audits[0].clamped_weights_count
