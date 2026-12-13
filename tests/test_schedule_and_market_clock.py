"""Unit and integration tests for Mon-Fri America/New_York scheduling and MarketClockGate."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from apscheduler.triggers.cron import CronTrigger
from pydantic import ValidationError

from tests.conftest import FailingMarketClockPort, StubMarketClockPort
from trading_lab.analytics.quantitative import DeterministicQuantitativeAnalyzer
from trading_lab.config import TradingLabSettings
from trading_lab.execution.broker import VirtualLedgerBrokerExecutor
from trading_lab.interfaces.contracts import BrokerExecutor, LLMThesisEngine
from trading_lab.providers.market_data import SyntheticMarketDataProvider
from trading_lab.providers.news import SyntheticNewsProvider
from trading_lab.risk.gate import DeterministicRiskGate, PaperOnlyViolationError
from trading_lab.scheduler.market_clock import (
    MARKET_TIMEZONE,
    AlpacaMarketClockAdapter,
    LocalMarketClockAdapter,
    MarketClockGate,
    MarketClockPort,
    MarketClockStatus,
    build_market_clock_port,
    is_us_market_weekday,
    market_date_str,
)
from trading_lab.scheduler.runner import TradingScheduler
from trading_lab.services.pipeline import TradingPipelineOrchestrator
from trading_lab.services.reflection import WeeklyReflectionService


def _collect_fire_times_for_week(
    trigger: CronTrigger,
    week_start: datetime,
    *,
    days: int = 7,
) -> list[datetime]:
    """Collect all trigger fire times within [week_start, week_start + days)."""
    end = week_start + timedelta(days=days)
    fired: list[datetime] = []
    cursor = week_start
    while True:
        nxt = trigger.get_next_fire_time(None, cursor)
        if nxt is None or nxt >= end:
            break
        fired.append(nxt)
        cursor = nxt + timedelta(seconds=1)
    return fired


class _SpyLLMEngine(LLMThesisEngine):
    """Spy LLM engine that fails or counts calls to prove qwen3 is never called when closed."""

    def __init__(self) -> None:
        self.thesis_calls = 0

    async def generate_thesis(self, indicators, news, heuristics, current_position=None):
        self.thesis_calls += 1
        raise AssertionError("qwen3 LLM thesis engine must not be called when market is closed")

    async def generate_reflection(self, context):
        return {}, False

    async def check_health(self):
        return {"status": "ok"}


class _SpyBroker(BrokerExecutor):
    """Spy broker that counts order submissions to prove no orders execute when closed."""

    def __init__(self) -> None:
        self.execute_calls = 0

    @property
    def mode(self) -> str:
        return "virtual_ledger"

    async def execute_order(self, order):
        self.execute_calls += 1
        raise AssertionError("Broker execute_order must not be called when market is closed")

    async def get_account_cash(self) -> float:
        return 100000.0

    async def get_positions(self, latest_prices):
        return []


def test_default_settings_use_explicit_weekday_names_and_new_york_tz() -> None:
    cfg = TradingLabSettings()
    assert cfg.scheduler_timezone == "America/New_York"
    assert cfg.scheduler_market_cron == "*/30 9-16 * * mon-fri"
    assert cfg.scheduler_reflection_cron == "0 10 * * sat"
    assert cfg.require_market_open is True

    with pytest.raises(ValidationError):
        TradingLabSettings(scheduler_timezone="Mars/Olympus_Mons")


@pytest.mark.parametrize("season", ["est", "edt"])
def test_market_cron_fires_mon_through_fri_only_across_est_and_edt(
    season: str,
    market_cron_trigger: CronTrigger,
    est_week_datetimes: dict[str, datetime],
    edt_week_datetimes: dict[str, datetime],
    market_timezone: ZoneInfo,
) -> None:
    week = est_week_datetimes if season == "est" else edt_week_datetimes
    # Start Sunday 00:00 ET so the 7-day window spans Sunday through Saturday.
    sunday_start = (week["monday"] - timedelta(days=1)).replace(hour=0, minute=0)
    fire_times = _collect_fire_times_for_week(market_cron_trigger, sunday_start, days=7)

    assert len(fire_times) == 5 * 16  # 5 weekdays * 16 half-hour slots (09:00..16:30 ET)

    local_times = [dt.astimezone(market_timezone) for dt in fire_times]
    fired_weekdays = {dt.weekday() for dt in local_times}
    assert fired_weekdays == {0, 1, 2, 3, 4}
    assert 0 in fired_weekdays  # Monday MUST be included
    assert 5 not in fired_weekdays  # Saturday MUST be excluded
    assert 6 not in fired_weekdays  # Sunday MUST be excluded

    expected_offset = timedelta(hours=-5) if season == "est" else timedelta(hours=-4)
    assert all(dt.utcoffset() == expected_offset for dt in local_times)
    assert all(9 <= dt.hour <= 16 for dt in local_times)


def test_reflection_cron_fires_saturday_morning_new_york(
    reflection_cron_trigger: CronTrigger,
    est_week_datetimes: dict[str, datetime],
    market_timezone: ZoneInfo,
) -> None:
    sunday_start = (est_week_datetimes["monday"] - timedelta(days=1)).replace(hour=0, minute=0)
    fire_times = _collect_fire_times_for_week(reflection_cron_trigger, sunday_start, days=7)

    assert len(fire_times) == 1
    fired_et = fire_times[0].astimezone(market_timezone)
    assert fired_et.weekday() == 5  # Saturday
    assert fired_et.hour == 10
    assert fired_et.minute == 0


def test_us_market_weekday_and_date_boundary_prevent_utc_rollover(
    est_week_datetimes: dict[str, datetime],
    edt_week_datetimes: dict[str, datetime],
) -> None:
    for week in (est_week_datetimes, edt_week_datetimes):
        for day in ("monday", "tuesday", "wednesday", "thursday", "friday"):
            assert is_us_market_weekday(week[day]) is True
        assert is_us_market_weekday(week["saturday"]) is False
        assert is_us_market_weekday(week["sunday"]) is False

    # Monday 20:30 EST is Tuesday 01:30 UTC; in America/New_York it is still Monday 2026-01-05.
    monday_evening_utc = datetime(2026, 1, 6, 1, 30, tzinfo=UTC)
    assert is_us_market_weekday(monday_evening_utc) is True
    assert market_date_str(monday_evening_utc) == "2026-01-05"

    # Saturday 00:30 EDT is Saturday 04:30 UTC; must not be treated as a market weekday.
    saturday_early_utc = datetime(2026, 7, 11, 4, 30, tzinfo=UTC)
    assert is_us_market_weekday(saturday_early_utc) is False
    assert market_date_str(saturday_early_utc) == "2026-07-11"


def test_market_clock_status_is_strict_pydantic_model(market_timezone: ZoneInfo) -> None:
    ts = datetime(2026, 1, 5, 10, 0, tzinfo=market_timezone)
    with pytest.raises(ValidationError):
        MarketClockStatus(
            is_open=True,
            timestamp=ts,
            next_open=ts + timedelta(days=1),
            next_close=ts + timedelta(hours=6),
            unexpected_field="boom",  # type: ignore[call-arg]
        )


def test_market_clock_gate_allows_when_open(
    open_market_clock_port: StubMarketClockPort,
) -> None:
    assert isinstance(open_market_clock_port, MarketClockPort)
    gate = MarketClockGate(clock_port=open_market_clock_port, require_market_open=True)
    result = gate.check()

    assert result.allowed is True
    assert result.reason == "market_open"
    assert result.clock is not None
    assert result.clock.is_open is True
    assert open_market_clock_port.call_count == 1


def test_market_clock_gate_skips_and_logs_structured_message_when_closed(
    closed_market_clock_port: StubMarketClockPort,
    caplog: pytest.LogCaptureFixture,
) -> None:
    gate = MarketClockGate(clock_port=closed_market_clock_port, require_market_open=True)
    with caplog.at_level(logging.INFO, logger="trading_lab.scheduler.market_clock"):
        result = gate.check()

    assert result.allowed is False
    assert result.reason == "market_closed"
    assert result.clock is not None
    assert result.clock.is_open is False
    assert any(
        "market_closed" in rec.getMessage()
        and result.clock.next_open.isoformat() in rec.getMessage()
        for rec in caplog.records
    )


def test_market_clock_gate_fails_closed_on_adapter_exception(
    failing_market_clock_port: FailingMarketClockPort,
    caplog: pytest.LogCaptureFixture,
) -> None:
    gate = MarketClockGate(clock_port=failing_market_clock_port, require_market_open=True)
    with caplog.at_level(logging.WARNING, logger="trading_lab.scheduler.market_clock"):
        result = gate.check()

    assert result.allowed is False
    assert result.reason == "market_clock_error"
    assert result.clock is None
    assert failing_market_clock_port.call_count == 1
    assert any(
        rec.levelno == logging.WARNING and "market_clock_unavailable" in rec.getMessage()
        for rec in caplog.records
    )


def test_market_clock_gate_can_be_disabled_via_require_market_open_flag(
    closed_market_clock_port: StubMarketClockPort,
) -> None:
    gate = MarketClockGate(clock_port=closed_market_clock_port, require_market_open=False)
    result = gate.check()

    assert result.allowed is True
    assert result.reason == "market_clock_gate_bypassed"
    assert closed_market_clock_port.call_count == 0


def test_alpaca_market_clock_adapter_parses_clock_and_enforces_paper_only(
    settings: TradingLabSettings,
    market_timezone: ZoneInfo,
) -> None:
    now_et = datetime(2026, 1, 5, 11, 0, tzinfo=market_timezone)
    next_open = datetime(2026, 1, 6, 9, 30, tzinfo=market_timezone)
    next_close = datetime(2026, 1, 5, 16, 0, tzinfo=market_timezone)

    class FakeTradingClient:
        def get_clock(self):
            return SimpleNamespace(
                is_open=True,
                timestamp=now_et,
                next_open=next_open,
                next_close=next_close,
            )

    alpaca_settings = settings.model_copy(
        update={
            "alpaca_api_key": "PK_TEST",
            "alpaca_secret_key": "SK_TEST",
        }
    )
    adapter = AlpacaMarketClockAdapter(
        alpaca_settings,
        client_factory=FakeTradingClient,
    )
    status = adapter.get_clock()
    assert status.is_open is True
    assert status.timestamp == now_et
    assert status.next_open == next_open
    assert status.next_close == next_close

    assert isinstance(build_market_clock_port(alpaca_settings), AlpacaMarketClockAdapter)
    assert isinstance(build_market_clock_port(settings), LocalMarketClockAdapter)

    # Non-paper URL must be blocked when constructing the default TradingClient.
    live_settings = alpaca_settings.model_copy(
        update={"alpaca_paper_base_url": "https://api.alpaca.markets"}
    )
    unsafe_adapter = AlpacaMarketClockAdapter(live_settings)
    with pytest.raises(PaperOnlyViolationError):
        unsafe_adapter.get_clock()


def test_local_market_clock_adapter_respects_mon_fri_regular_hours(
    est_week_datetimes: dict[str, datetime],
) -> None:
    # Monday 10:00 ET -> open
    open_clock = LocalMarketClockAdapter(
        timezone=MARKET_TIMEZONE,
        now_provider=lambda: est_week_datetimes["monday"],
    ).get_clock()
    assert open_clock.is_open is True

    # Saturday 10:00 ET -> closed, next_open is Monday 09:30 ET
    sat_clock = LocalMarketClockAdapter(
        timezone=MARKET_TIMEZONE,
        now_provider=lambda: est_week_datetimes["saturday"],
    ).get_clock()
    assert sat_clock.is_open is False
    assert sat_clock.next_open.weekday() == 0
    assert sat_clock.next_open.hour == 9
    assert sat_clock.next_open.minute == 30


@pytest.mark.asyncio
async def test_pipeline_skips_llm_and_orders_when_market_closed_or_clock_errors(
    settings: TradingLabSettings,
    repo,
    closed_market_clock_port: StubMarketClockPort,
    failing_market_clock_port: FailingMarketClockPort,
) -> None:
    spy_llm = _SpyLLMEngine()
    spy_broker = _SpyBroker()

    closed_orchestrator = TradingPipelineOrchestrator(
        settings=settings,
        market_data=SyntheticMarketDataProvider(),
        news_provider=SyntheticNewsProvider(),
        quant_analyzer=DeterministicQuantitativeAnalyzer(),
        llm_engine=spy_llm,
        risk_gate=DeterministicRiskGate(settings),
        broker=spy_broker,
        repository=repo,
        reflection_service=WeeklyReflectionService(
            settings=settings, repository=repo, llm_engine=spy_llm
        ),
        market_clock_gate=MarketClockGate(
            clock_port=closed_market_clock_port,
            require_market_open=True,
        ),
    )

    scheduler = TradingScheduler(
        settings=settings.model_copy(update={"scheduler_enabled": True}),
        orchestrator=closed_orchestrator,
        repository=repo,
    )
    await scheduler.run_market_job()

    assert spy_llm.thesis_calls == 0
    assert spy_broker.execute_calls == 0
    runs = repo.list_scheduler_runs()
    assert len(runs) == 1
    assert runs[0].status == "skipped"
    assert "market_closed" in runs[0].summary
    assert "2026-01-20T09:30:00-05:00" in runs[0].summary

    # Fail-closed when Alpaca clock API raises an exception.
    failing_orchestrator = TradingPipelineOrchestrator(
        settings=settings,
        market_data=SyntheticMarketDataProvider(),
        news_provider=SyntheticNewsProvider(),
        quant_analyzer=DeterministicQuantitativeAnalyzer(),
        llm_engine=spy_llm,
        risk_gate=DeterministicRiskGate(settings),
        broker=spy_broker,
        repository=repo,
        reflection_service=WeeklyReflectionService(
            settings=settings, repository=repo, llm_engine=spy_llm
        ),
        market_clock_gate=MarketClockGate(
            clock_port=failing_market_clock_port,
            require_market_open=True,
        ),
    )
    summary = await failing_orchestrator.run_trading_cycle()
    assert summary.skipped is True
    assert summary.skip_reason == "market_clock_error"
    assert summary.theses_generated == 0
    assert summary.orders_executed == 0
    assert spy_llm.thesis_calls == 0
    assert spy_broker.execute_calls == 0


@pytest.mark.asyncio
async def test_pipeline_runs_normally_when_market_open(
    settings: TradingLabSettings,
    repo,
    open_market_clock_port: StubMarketClockPort,
) -> None:
    import json

    import httpx

    from tests.conftest import make_mock_ollama_transport
    from trading_lab.llm.ollama_engine import OllamaThesisEngine

    def hold_handler(_body):
        payload = {
            "action": "HOLD",
            "confidence": 0.55,
            "sentiment_score": 0.0,
            "target_position_pct": 0.0,
            "stop_loss_pct": 0.03,
            "catalyst_summary": "Balanced tape.",
            "rationale": "Wait for breakout.",
        }
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": json.dumps(payload)}},
        )

    llm = OllamaThesisEngine(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        transport=make_mock_ollama_transport(hold_handler),
    )
    broker = VirtualLedgerBrokerExecutor(repository=repo, initial_cash=settings.initial_cash)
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
            settings=settings, repository=repo, llm_engine=llm
        ),
        market_clock_gate=MarketClockGate(
            clock_port=open_market_clock_port,
            require_market_open=True,
        ),
    )

    summary = await orchestrator.run_trading_cycle()
    assert summary.skipped is False
    assert summary.skip_reason is None
    assert summary.theses_generated == len(settings.allowlist_symbols)
    assert summary.snapshot is not None
