"""Shared pytest fixtures for Trading Lab unit and integration tests."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from apscheduler.triggers.cron import CronTrigger
from fastapi.testclient import TestClient

from trading_lab.analytics.quantitative import DeterministicQuantitativeAnalyzer
from trading_lab.config import TradingLabSettings
from trading_lab.domain.models import (
    Bar,
    HeuristicWeights,
    NewsArticle,
    PortfolioSnapshot,
    RiskDecision,
    TechnicalIndicators,
    TradeAction,
    TradeThesis,
)
from trading_lab.execution.broker import VirtualLedgerBrokerExecutor
from trading_lab.llm.ollama_engine import OllamaThesisEngine
from trading_lab.persistence.repository import TimescaleTradeLedgerRepository
from trading_lab.providers.market_data import SyntheticMarketDataProvider
from trading_lab.providers.news import SyntheticNewsProvider
from trading_lab.quant import OhlcvBar, build_shadow_quant_observer
from trading_lab.risk.gate import DeterministicRiskGate
from trading_lab.scheduler.market_clock import (
    MARKET_TIMEZONE,
    MarketClockGate,
    MarketClockStatus,
)
from trading_lab.scheduler.runner import build_cron_trigger
from trading_lab.services.pipeline import TradingPipelineOrchestrator
from trading_lab.services.reflection import WeeklyReflectionService
from trading_lab.web.app import create_app


def make_bars(
    symbol: str,
    closes: list[float],
    *,
    spread_pct: float = 0.01,
    start_dt: datetime | None = None,
) -> list[Bar]:
    """Generate deterministic ascending daily OHLCV bars from a list of close prices."""
    base = start_dt or (datetime(2026, 1, 2, 20, 0, tzinfo=UTC))
    bars: list[Bar] = []
    for idx, close in enumerate(closes):
        open_p = closes[idx - 1] if idx > 0 else close
        high_p = max(open_p, close) * (1.0 + spread_pct)
        low_p = min(open_p, close) * (1.0 - spread_pct)
        bars.append(
            Bar(
                symbol=symbol.upper(),
                timestamp=base + timedelta(days=idx),
                open=round(open_p, 4),
                high=round(high_p, 4),
                low=round(low_p, 4),
                close=round(close, 4),
                volume=10_000_000.0 + idx * 1000.0,
                source="test_fixture",
            )
        )
    return bars


def make_bars_from_returns(
    symbol: str,
    daily_returns: Sequence[float],
    *,
    start_price: float = 100.0,
    spread_pct: float = 0.005,
    start_dt: datetime | None = None,
) -> list[Bar]:
    """Generate deterministic OHLCV bars from a sequence of simple daily returns."""
    closes = [float(start_price)]
    for ret in daily_returns:
        closes.append(max(1.0, closes[-1] * (1.0 + float(ret))))
    return make_bars(symbol, closes, spread_pct=spread_pct, start_dt=start_dt)


class StubMarketBarsPort:
    """In-memory stub implementing MarketBarsPort for deterministic unit tests."""

    def __init__(self, bars_by_symbol: dict[str, list[OhlcvBar]]) -> None:
        self._bars = {k.upper(): list(v) for k, v in bars_by_symbol.items()}

    def get_recent_bars(self, symbol: str, limit: int = 90) -> Sequence[OhlcvBar]:
        return self._bars.get(symbol.upper(), [])[-limit:]


class FailingMarketBarsPort:
    """Stub MarketBarsPort that always raises to test non-blocking shadow isolation."""

    def __init__(self, error_message: str = "Simulated market data outage") -> None:
        self._error_message = error_message

    def get_recent_bars(self, symbol: str, limit: int = 90) -> Sequence[OhlcvBar]:
        raise RuntimeError(f"{self._error_message} ({symbol})")


class StubMarketClockPort:
    """In-memory stub implementing MarketClockPort for deterministic clock-gate tests."""

    def __init__(self, status: MarketClockStatus) -> None:
        self._status = status
        self.call_count = 0

    def get_clock(self) -> MarketClockStatus:
        self.call_count += 1
        return self._status


class FailingMarketClockPort:
    """Stub MarketClockPort that raises a transient error to test fail-closed behavior."""

    def __init__(self, exc: Exception | None = None) -> None:
        self._exc = exc or ConnectionError("Simulated Alpaca /v2/clock timeout")
        self.call_count = 0

    def get_clock(self) -> MarketClockStatus:
        self.call_count += 1
        raise self._exc


@pytest.fixture()
def market_timezone() -> ZoneInfo:
    """Authoritative US equity market timezone (America/New_York)."""
    return MARKET_TIMEZONE


@pytest.fixture()
def est_week_datetimes(market_timezone: ZoneInfo) -> dict[str, datetime]:
    """Frozen Monday-Sunday 10:00 AM datetimes during EST (UTC-5, Jan 2026)."""
    monday = datetime(2026, 1, 5, 10, 0, tzinfo=market_timezone)
    names = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    return {name: monday + timedelta(days=offset) for offset, name in enumerate(names)}


@pytest.fixture()
def edt_week_datetimes(market_timezone: ZoneInfo) -> dict[str, datetime]:
    """Frozen Monday-Sunday 10:00 AM datetimes during EDT (UTC-4, Jul 2026)."""
    monday = datetime(2026, 7, 6, 10, 0, tzinfo=market_timezone)
    names = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    return {name: monday + timedelta(days=offset) for offset, name in enumerate(names)}


@pytest.fixture()
def open_market_clock_port(market_timezone: ZoneInfo) -> StubMarketClockPort:
    """Fake MarketClockPort reporting an open regular US equity session."""
    return StubMarketClockPort(
        MarketClockStatus(
            is_open=True,
            timestamp=datetime(2026, 1, 5, 10, 30, tzinfo=market_timezone),
            next_open=datetime(2026, 1, 6, 9, 30, tzinfo=market_timezone),
            next_close=datetime(2026, 1, 5, 16, 0, tzinfo=market_timezone),
        )
    )


@pytest.fixture()
def closed_market_clock_port(market_timezone: ZoneInfo) -> StubMarketClockPort:
    """Fake MarketClockPort reporting a closed US market holiday/weekend."""
    return StubMarketClockPort(
        MarketClockStatus(
            is_open=False,
            timestamp=datetime(2026, 1, 19, 10, 30, tzinfo=market_timezone),
            next_open=datetime(2026, 1, 20, 9, 30, tzinfo=market_timezone),
            next_close=datetime(2026, 1, 20, 16, 0, tzinfo=market_timezone),
        )
    )


@pytest.fixture()
def failing_market_clock_port() -> FailingMarketClockPort:
    """Fake MarketClockPort raising a transient network error."""
    return FailingMarketClockPort()


@pytest.fixture()
def market_cron_trigger(
    settings: TradingLabSettings,
    market_timezone: ZoneInfo,
) -> CronTrigger:
    """Configured weekday market-hours APScheduler CronTrigger in America/New_York."""
    return build_cron_trigger(settings.scheduler_market_cron, timezone=market_timezone)


@pytest.fixture()
def reflection_cron_trigger(
    settings: TradingLabSettings,
    market_timezone: ZoneInfo,
) -> CronTrigger:
    """Configured weekend reflection APScheduler CronTrigger in America/New_York."""
    return build_cron_trigger(settings.scheduler_reflection_cron, timezone=market_timezone)


@pytest.fixture()
def calm_bars() -> list[Bar]:
    """90-day steady low-volatility series (~0.4% alternating daily moves)."""
    pattern = [0.004, -0.003, 0.0035, -0.0025]
    returns = [pattern[i % len(pattern)] for i in range(89)]
    return make_bars_from_returns("AAPL", returns, start_price=200.0, spread_pct=0.004)


@pytest.fixture()
def elevated_vol_bars() -> list[Bar]:
    """90-day series: 69 calm baseline days (0.5%) followed by 20 elevated days (~0.75%)."""
    baseline = [0.005 if i % 2 == 0 else -0.005 for i in range(69)]
    elevated = [0.0075 if i % 2 == 0 else -0.0075 for i in range(20)]
    return make_bars_from_returns(
        "AAPL",
        baseline + elevated,
        start_price=200.0,
        spread_pct=0.012,
    )


@pytest.fixture()
def stress_vol_bars() -> list[Bar]:
    """90-day series: 69 calm baseline days (0.5%) followed by 20 high-vol days (1.5%)."""
    baseline = [0.005 if i % 2 == 0 else -0.005 for i in range(69)]
    stress = [0.015 if i % 2 == 0 else -0.015 for i in range(20)]
    return make_bars_from_returns(
        "AAPL",
        baseline + stress,
        start_price=200.0,
        spread_pct=0.03,
    )


@pytest.fixture()
def black_swan_bars() -> list[Bar]:
    """90-day calm series ending with an exogenous -8% single-day black-swan shock."""
    calm = [0.004 if i % 2 == 0 else -0.004 for i in range(88)]
    return make_bars_from_returns(
        "AAPL",
        [*calm, -0.08],
        start_price=200.0,
        spread_pct=0.005,
    )


@pytest.fixture()
def trending_up_bars() -> list[Bar]:
    """80-day steady uptrend series."""
    closes = [100.0 * (1.004**i) for i in range(80)]
    return make_bars("AAPL", closes, spread_pct=0.006)


@pytest.fixture()
def trending_down_bars() -> list[Bar]:
    """80-day steady downtrend series."""
    closes = [200.0 * (0.995**i) for i in range(80)]
    return make_bars("AAPL", closes, spread_pct=0.006)


@pytest.fixture()
def overbought_bars() -> list[Bar]:
    """60-day range-bound series ending with an overextended +10% spike above 20d SMA."""
    closes = [100.0 + (0.5 if i % 2 == 0 else -0.5) for i in range(59)]
    closes.append(112.0)
    return make_bars("AAPL", closes, spread_pct=0.005)


@pytest.fixture()
def oversold_bars() -> list[Bar]:
    """60-day range-bound series ending with an overextended -10% drop below 20d SMA."""
    closes = [100.0 + (0.5 if i % 2 == 0 else -0.5) for i in range(59)]
    closes.append(88.0)
    return make_bars("AAPL", closes, spread_pct=0.005)


@pytest.fixture()
def stub_bars_port(calm_bars: list[Bar]) -> StubMarketBarsPort:
    """Stub MarketBarsPort populated with calm AAPL and SPY series."""
    spy_bars = [b.model_copy(update={"symbol": "SPY"}) for b in calm_bars]
    return StubMarketBarsPort({"AAPL": calm_bars, "SPY": spy_bars})


@pytest.fixture()
def failing_bars_port() -> FailingMarketBarsPort:
    """Stub MarketBarsPort that always raises RuntimeError."""
    return FailingMarketBarsPort()


@pytest.fixture()
def sample_buy_thesis() -> TradeThesis:
    return make_thesis(symbol="AAPL", action=TradeAction.BUY, confidence=0.82)


@pytest.fixture()
def sample_approved_buy_decision(sample_buy_thesis: TradeThesis) -> RiskDecision:
    return RiskDecision(
        thesis_id=sample_buy_thesis.id,
        symbol="AAPL",
        requested_action=TradeAction.BUY,
        approved=True,
        rule_code="APPROVED",
        reason="Approved BUY 20.0000 AAPL (~$4,000.00) with mandatory stop-loss.",
        requested_notional=4000.0,
        approved_quantity=20.0,
        approved_stop_loss_price=194.0,
        portfolio_equity=100000.0,
        daily_drawdown_pct=0.0,
    )


@pytest.fixture()
def extreme_conservative_weight_proposal() -> dict[str, float]:
    """Simulated panicked qwen3 weekly reflection proposal slashing risk signals."""
    return {
        "momentum_weight": 0.01,
        "trend_weight": 0.02,
        "mean_reversion_weight": 0.05,
        "news_sentiment_weight": 0.02,
        "volatility_penalty_weight": 0.90,
    }


@pytest.fixture()
def settings(tmp_path: Path) -> TradingLabSettings:
    """Isolated settings backed by in-memory SQLite and temp directories."""
    return TradingLabSettings(
        database_url="sqlite:///:memory:",
        ollama_base_url="http://mock-ollama:11434",
        ollama_model="huihui_ai/qwen3-abliterated:8b-v2",
        ollama_timeout_seconds=10.0,
        alpaca_api_key="",
        alpaca_secret_key="",
        paper_only=True,
        ticker_allowlist="AAPL,MSFT,NVDA,SPY",
        benchmark_symbol="SPY",
        max_position_pct=0.05,
        default_stop_loss_pct=0.03,
        min_stop_loss_pct=0.005,
        max_stop_loss_pct=0.15,
        min_confidence=0.55,
        daily_drawdown_limit_pct=0.03,
        initial_cash=100000.0,
        scheduler_enabled=False,
        log_dir=str(tmp_path / "logs"),
        artifacts_dir=str(tmp_path / "artifacts"),
    )


@pytest.fixture()
def repo(settings: TradingLabSettings) -> TimescaleTradeLedgerRepository:
    """Initialized in-memory SQLite ledger repository."""
    repository = TimescaleTradeLedgerRepository(settings.database_url)
    repository.init_schema()
    return repository


@pytest.fixture()
def sample_indicators() -> TechnicalIndicators:
    return TechnicalIndicators(
        symbol="AAPL",
        as_of=datetime(2026, 6, 1, 20, 0, tzinfo=UTC),
        latest_close=200.0,
        rsi_14=58.5,
        atr_14=3.25,
        sma_20=195.0,
        sma_50=188.0,
        ema_12=197.5,
        ema_26=193.0,
        volatility_20d=0.22,
        daily_return_pct=0.012,
        momentum_20d_pct=0.045,
        trend_regime="bullish",
        quant_score=0.42,
        bars_count=90,
    )


@pytest.fixture()
def sample_news() -> list[NewsArticle]:
    return [
        NewsArticle(
            symbol="AAPL",
            title="Apple expands enterprise AI services adoption",
            summary="Strong recurring services revenue growth reported.",
            source="test_rss",
            published_at=datetime(2026, 6, 1, 15, 0, tzinfo=UTC),
        )
    ]


@pytest.fixture()
def sample_heuristics() -> HeuristicWeights:
    return HeuristicWeights(version=1)


@pytest.fixture()
def sample_snapshot() -> PortfolioSnapshot:
    return PortfolioSnapshot(
        timestamp=datetime(2026, 6, 1, 20, 0, tzinfo=UTC),
        equity=100000.0,
        cash=100000.0,
        positions_value=0.0,
        daily_return_pct=0.0,
        daily_drawdown_pct=0.0,
        spy_price=580.0,
        spy_benchmark_equity=100000.0,
        alpha_vs_spy_pct=0.0,
        broker_mode="virtual_ledger",
    )


def make_thesis(
    *,
    symbol: str = "AAPL",
    action: TradeAction = TradeAction.BUY,
    confidence: float = 0.80,
    target_position_pct: float = 0.04,
    stop_loss_pct: float | None = 0.03,
) -> TradeThesis:
    return TradeThesis(
        symbol=symbol,
        action=action,
        confidence=confidence,
        sentiment_score=0.6,
        target_position_pct=target_position_pct,
        stop_loss_pct=stop_loss_pct,
        catalyst_summary="Strong technical trend and positive catalyst.",
        rationale="EMA-12 above EMA-26 with healthy RSI and volume.",
        model_name="huihui_ai/qwen3-abliterated:8b-v2",
        heuristics_version=1,
    )


def make_mock_ollama_transport(
    chat_handler,
    models: list[str] | None = None,
) -> httpx.MockTransport:
    """Create an httpx.MockTransport servicing /api/chat and /api/tags."""
    installed = models or ["huihui_ai/qwen3-abliterated:8b-v2"]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/api/tags"):
            return httpx.Response(
                200,
                json={"models": [{"name": m} for m in installed]},
            )
        if request.url.path.endswith("/api/chat"):
            body: dict[str, Any] = json.loads(request.content.decode("utf-8"))
            return chat_handler(body)
        return httpx.Response(404, json={"error": "not found"})

    return httpx.MockTransport(handler)


@pytest.fixture()
def test_client(
    settings: TradingLabSettings,
    repo: TimescaleTradeLedgerRepository,
    open_market_clock_port: StubMarketClockPort,
):
    """FastAPI TestClient wired to synthetic providers and a deterministic mock Ollama."""

    def chat_handler(body: dict[str, Any]) -> httpx.Response:
        user_msg = json.loads(body["messages"][-1]["content"])
        if "window_days" in user_msg:
            content = json.dumps(
                {
                    "summary": "Portfolio stayed disciplined against SPY.",
                    "lessons_learned": ["Tight stops preserved capital."],
                    "notes": "Slightly boost trend weight.",
                    "suggested_weights": {
                        "momentum_weight": 0.30,
                        "trend_weight": 0.30,
                        "mean_reversion_weight": 0.15,
                        "news_sentiment_weight": 0.15,
                        "volatility_penalty_weight": 0.10,
                    },
                }
            )
        else:
            sym = user_msg.get("symbol", "AAPL")
            if sym == "AAPL":
                payload = {
                    "action": "BUY",
                    "confidence": 0.82,
                    "sentiment_score": 0.65,
                    "target_position_pct": 0.04,
                    "stop_loss_pct": 0.03,
                    "catalyst_summary": "Positive momentum and services growth.",
                    "rationale": "Favorable deterministic quant profile.",
                }
            elif sym == "NVDA":
                # Deliberately oversized (> 5%) to verify RiskGate rejection end-to-end.
                payload = {
                    "action": "BUY",
                    "confidence": 0.85,
                    "sentiment_score": 0.70,
                    "target_position_pct": 0.09,
                    "stop_loss_pct": 0.03,
                    "catalyst_summary": "High conviction AI demand.",
                    "rationale": "Oversized request should be rejected by RiskGate.",
                }
            else:
                payload = {
                    "action": "HOLD",
                    "confidence": 0.60,
                    "sentiment_score": 0.10,
                    "target_position_pct": 0.0,
                    "stop_loss_pct": 0.03,
                    "catalyst_summary": "Neutral setup.",
                    "rationale": "Await clearer signal.",
                }
            content = json.dumps(payload)
        return httpx.Response(200, json={"message": {"role": "assistant", "content": content}})

    transport = make_mock_ollama_transport(chat_handler)
    llm = OllamaThesisEngine(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout_seconds=settings.ollama_timeout_seconds,
        transport=transport,
    )
    broker = VirtualLedgerBrokerExecutor(
        repository=repo,
        initial_cash=settings.initial_cash,
        paper_only=settings.paper_only,
    )
    reflection = WeeklyReflectionService(settings=settings, repository=repo, llm_engine=llm)
    shadow_observer = build_shadow_quant_observer(settings=settings, repository=repo)
    market_clock_gate = MarketClockGate(
        clock_port=open_market_clock_port,
        require_market_open=settings.require_market_open,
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
        reflection_service=reflection,
        shadow_observer=shadow_observer,
        market_clock_gate=market_clock_gate,
    )
    app = create_app(
        settings=settings,
        repository=repo,
        orchestrator=orchestrator,
        llm_engine=llm,
    )
    with TestClient(app) as client:
        yield client


def _build_test_app_with_settings(
    cfg: TradingLabSettings,
    repo: TimescaleTradeLedgerRepository,
    open_market_clock_port: StubMarketClockPort,
):
    def chat_handler(body: dict[str, Any]) -> httpx.Response:
        user_msg = json.loads(body["messages"][-1]["content"])
        if "window_days" in user_msg:
            content = json.dumps(
                {
                    "summary": "Auth test reflection.",
                    "lessons_learned": ["Stay disciplined."],
                    "notes": "Keep balanced weights.",
                    "suggested_weights": {
                        "momentum_weight": 0.30,
                        "trend_weight": 0.25,
                        "mean_reversion_weight": 0.20,
                        "news_sentiment_weight": 0.15,
                        "volatility_penalty_weight": 0.10,
                    },
                }
            )
        else:
            content = json.dumps(
                {
                    "action": "HOLD",
                    "confidence": 0.60,
                    "sentiment_score": 0.0,
                    "target_position_pct": 0.0,
                    "stop_loss_pct": 0.03,
                    "catalyst_summary": "Neutral setup.",
                    "rationale": "Auth test hold.",
                }
            )
        return httpx.Response(200, json={"message": {"role": "assistant", "content": content}})

    transport = make_mock_ollama_transport(chat_handler)
    llm = OllamaThesisEngine(
        base_url=cfg.ollama_base_url,
        model=cfg.ollama_model,
        timeout_seconds=cfg.ollama_timeout_seconds,
        transport=transport,
    )
    broker = VirtualLedgerBrokerExecutor(
        repository=repo,
        initial_cash=cfg.initial_cash,
        paper_only=cfg.paper_only,
    )
    reflection = WeeklyReflectionService(settings=cfg, repository=repo, llm_engine=llm)
    shadow_observer = build_shadow_quant_observer(settings=cfg, repository=repo)
    market_clock_gate = MarketClockGate(
        clock_port=open_market_clock_port,
        require_market_open=cfg.require_market_open,
    )
    orchestrator = TradingPipelineOrchestrator(
        settings=cfg,
        market_data=SyntheticMarketDataProvider(),
        news_provider=SyntheticNewsProvider(),
        quant_analyzer=DeterministicQuantitativeAnalyzer(),
        llm_engine=llm,
        risk_gate=DeterministicRiskGate(cfg),
        broker=broker,
        repository=repo,
        reflection_service=reflection,
        shadow_observer=shadow_observer,
        market_clock_gate=market_clock_gate,
    )
    return create_app(
        settings=cfg,
        repository=repo,
        orchestrator=orchestrator,
        llm_engine=llm,
    )


@pytest.fixture()
def auth_credentials() -> tuple[str, str]:
    """Synthetic Basic Auth username/password pair for unit tests."""
    return ("test-admin", "s3cr3t-p@ss-with:colon")


@pytest.fixture()
def authenticated_test_client(
    settings: TradingLabSettings,
    repo: TimescaleTradeLedgerRepository,
    open_market_clock_port: StubMarketClockPort,
    auth_credentials: tuple[str, str],
):
    """FastAPI TestClient with HTTP Basic Auth enabled and valid synthetic credentials."""
    username, password = auth_credentials
    authed_cfg = settings.model_copy(
        update={
            "dashboard_auth_enabled": True,
            "dashboard_auth_username": username,
            "dashboard_auth_password": password,
        }
    )
    app = _build_test_app_with_settings(authed_cfg, repo, open_market_clock_port)
    with TestClient(app) as client:
        yield client


@pytest.fixture()
def fail_closed_auth_test_client(
    settings: TradingLabSettings,
    repo: TimescaleTradeLedgerRepository,
    open_market_clock_port: StubMarketClockPort,
):
    """FastAPI TestClient with auth enabled but missing credentials (fail-closed mode)."""
    unconfigured_cfg = settings.model_copy(
        update={
            "dashboard_auth_enabled": True,
            "dashboard_auth_username": "",
            "dashboard_auth_password": "",
        }
    )
    app = _build_test_app_with_settings(unconfigured_cfg, repo, open_market_clock_port)
    with TestClient(app) as client:
        yield client


# ---------------------------------------------------------------------------
# Step Functions & AWS CDK v2 centralized fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def aws_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide dummy AWS credentials for moto and SigV4 unit tests."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_SECURITY_TOKEN", "testing")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-west-2")
    monkeypatch.setenv("AWS_REGION", "us-west-2")


class StubWorkflowClockPort:
    """In-memory stub implementing trading_lab.ports.MarketClockPort."""

    def __init__(self, reading: Any) -> None:
        self._reading = reading
        self.call_count = 0

    def get_clock(self) -> Any:
        self.call_count += 1
        return self._reading


class FailingWorkflowClockPort:
    """Stub MarketClockPort raising RetryableNetworkError."""

    def __init__(self, error: Exception | None = None) -> None:
        from trading_lab.ports import RetryableNetworkError

        self._error = error or RetryableNetworkError("Simulated transient clock outage")
        self.call_count = 0

    def get_clock(self) -> Any:
        self.call_count += 1
        raise self._error


class StubWorkflowMarketDataPort:
    """In-memory stub implementing trading_lab.ports.MarketDataPort."""

    def __init__(self, bars_by_symbol: dict[str, list[Bar]]) -> None:
        self._bars = {k.upper(): list(v) for k, v in bars_by_symbol.items()}

    def get_daily_bars(self, symbol: str, *, limit: int = 90) -> Sequence[Bar]:
        return self._bars.get(symbol.upper(), [])[-limit:]


class StubPortfolioReadPort:
    """In-memory read-only portfolio snapshot stub."""

    def __init__(self, snapshot: Any) -> None:
        self._snapshot = snapshot

    def get_account_snapshot(self) -> Any:
        return self._snapshot


class StubBrokerExecutionPort:
    """In-memory broker execution stub recording submitted orders."""

    def __init__(self, *, mode: str = "virtual_ledger") -> None:
        self._mode = mode
        self.submitted_orders: list[Any] = []

    @property
    def mode(self) -> str:
        return self._mode

    def submit_order(self, order: Any) -> Any:
        from trading_lab.schemas import BrokerOrderSubmission

        self.submitted_orders.append(order)
        return BrokerOrderSubmission(
            broker_mode=self._mode,
            broker_order_id=f"stub-{order.idempotency_key}",
            status="filled",
            fill_price=order.reference_price,
            filled_quantity=order.quantity,
            message=f"Stub filled {order.side} {order.symbol}.",
        )


class InMemoryStateStore:
    """In-memory stub implementing trading_lab.ports.StateStorePort."""

    def __init__(self) -> None:
        self.items: dict[tuple[str, str, str], dict[str, Any]] = {}

    def get_item(
        self,
        *,
        namespace: str,
        entity_type: str,
        item_id: str,
    ) -> dict[str, Any] | None:
        return self.items.get((namespace, entity_type, item_id))

    def put_item(
        self,
        *,
        namespace: str,
        entity_type: str,
        item: Any,
    ) -> bool:
        self.items[(namespace, entity_type, item.item_id)] = dict(item.payload)
        return True

    def batch_exists(
        self,
        *,
        namespace: str,
        entity_type: str,
        item_ids: Sequence[str],
    ) -> set[str]:
        return {
            item_id
            for item_id in item_ids
            if (namespace, entity_type, item_id) in self.items
        }

    def batch_put(
        self,
        *,
        namespace: str,
        entity_type: str,
        items: Sequence[Any],
    ) -> int:
        for item in items:
            self.items[(namespace, entity_type, item.item_id)] = dict(item.payload)
        return len(items)


class RecordingNotifierPort:
    """In-memory notifier stub recording emitted EmailNotificationPayload objects."""

    def __init__(self) -> None:
        self.sent_payloads: list[Any] = []

    def send_email_notification(self, payload: Any) -> str:
        self.sent_payloads.append(payload)
        return f"msg-{len(self.sent_payloads)}"


@pytest.fixture()
def workflow_config() -> Any:
    """Default WorkflowConfig for deterministic Step Functions stage tests."""
    from trading_lab.workflow import WorkflowConfig

    return WorkflowConfig(
        service_slug="trading-lab",
        paper_only=True,
        watchlist=("AAPL", "MSFT", "SPY"),
        benchmark_symbol="SPY",
        post_open_wait_seconds=0,
        order_execution_enabled=True,
        enable_execution_summary_email=False,
    )


@pytest.fixture()
def workflow_open_clock_port(market_timezone: ZoneInfo) -> StubWorkflowClockPort:
    """Clock port reporting an open US equity market session."""
    from trading_lab.ports import ClockReading

    return StubWorkflowClockPort(
        ClockReading(
            is_open=True,
            timestamp=datetime(2026, 3, 16, 9, 35, tzinfo=market_timezone),
            next_open=datetime(2026, 3, 17, 9, 30, tzinfo=market_timezone),
            next_close=datetime(2026, 3, 16, 16, 0, tzinfo=market_timezone),
            source="alpaca_paper_clock",
        )
    )


@pytest.fixture()
def workflow_closed_clock_port(market_timezone: ZoneInfo) -> StubWorkflowClockPort:
    """Clock port reporting a closed US market holiday."""
    from trading_lab.ports import ClockReading

    return StubWorkflowClockPort(
        ClockReading(
            is_open=False,
            timestamp=datetime(2026, 1, 19, 9, 35, tzinfo=market_timezone),
            next_open=datetime(2026, 1, 20, 9, 30, tzinfo=market_timezone),
            next_close=datetime(2026, 1, 20, 16, 0, tzinfo=market_timezone),
            source="alpaca_paper_clock",
        )
    )


@pytest.fixture()
def in_memory_state_store() -> InMemoryStateStore:
    """Fresh in-memory StateStorePort fixture."""
    return InMemoryStateStore()


@pytest.fixture()
def stub_broker_port() -> StubBrokerExecutionPort:
    """Fresh StubBrokerExecutionPort fixture."""
    return StubBrokerExecutionPort()


@pytest.fixture()
def recording_notifier() -> RecordingNotifierPort:
    """Fresh RecordingNotifierPort fixture."""
    return RecordingNotifierPort()


@pytest.fixture()
def sample_run_context_event() -> dict[str, Any]:
    """Sample Step Functions entry event payload."""
    return {
        "run_id": "run-20260316-001",
        "trigger_source": "eventbridge-scheduler",
    }


@pytest.fixture()
def sample_clock_open_event() -> dict[str, Any]:
    """Sample CheckMarketClock output event for an open session."""
    return {
        "run_id": "run-20260316-001",
        "market_open": True,
        "session_date": "2026-03-16",
        "wait_seconds": 0,
        "checked_at_utc": "2026-03-16T13:35:00Z",
        "clock_source": "alpaca_paper_clock",
        "reason": "market_open",
        "next_open": "2026-03-17T09:30:00-04:00",
        "next_close": "2026-03-16T16:00:00-04:00",
    }


@pytest.fixture()
def sample_account_snapshot() -> Any:
    """Default read-only $100k paper portfolio snapshot."""
    from trading_lab.schemas import AccountSnapshot, BrokerPosition

    return AccountSnapshot(
        equity=100_000.0,
        cash=92_000.0,
        daily_drawdown_pct=0.005,
        positions={
            "MSFT": BrokerPosition(
                symbol="MSFT",
                quantity=20.0,
                market_value=8_000.0,
                avg_entry_price=400.0,
            )
        },
        broker_mode="virtual_ledger",
    )


@pytest.fixture(scope="session")
def trading_pipeline_template() -> Any:
    """Synthesized CDK Template for TradingPipelineStack using cdk.json context."""
    import aws_cdk as cdk
    from aws_cdk.assertions import Template

    from infra.app import TradingPipelineStack

    cdk_json = json.loads(
        (Path(__file__).resolve().parents[1] / "cdk.json").read_text(encoding="utf-8")
    )
    context = dict(cdk_json["context"])
    app = cdk.App(context=context)
    stack = TradingPipelineStack(
        app,
        "trading-lab-stack",
        service_name=str(context["service_name"]),
        service_slug=str(context["service_slug"]),
        package_name=str(context["package_name"]),
        python_version=str(context["python_version"]),
        shared_sns_topic_arn_ssm_param=str(context["shared_sns_topic_arn_ssm_param"]),
        shared_pydantic_layer_arn_ssm_param=str(
            context["shared_pydantic_layer_arn_ssm_param"]
        ),
        state_store_url_ssm_param=str(context["state_store_url_ssm_param"]),
        state_store_arn_ssm_param=str(context["state_store_arn_ssm_param"]),
        reserved_concurrency=int(str(context["reserved_concurrency"])),
        schedule_expression=str(context["schedule_expression"]),
        schedule_timezone=str(context["schedule_timezone"]),
        post_open_wait_seconds=int(str(context["post_open_wait_seconds"])),
        ticker_allowlist=str(context["ticker_allowlist"]),
        benchmark_symbol=str(context["benchmark_symbol"]),
        enable_execution_summary_email=str(
            context["enable_execution_summary_email"]
        ).lower()
        == "true",
        env=cdk.Environment(region=str(context["aws_region"])),
        synthesizer=cdk.DefaultStackSynthesizer(
            qualifier=str(context["@aws-cdk/core:bootstrapQualifier"])
        ),
    )
    return Template.from_stack(stack)


@pytest.fixture(scope="session")
def trading_pipeline_asl_definition(trading_pipeline_template: Any) -> dict[str, Any]:
    """Parsed Amazon States Language JSON definition from the synthesized state machine."""
    state_machines = trading_pipeline_template.find_resources(
        "AWS::StepFunctions::StateMachine"
    )
    assert len(state_machines) == 1
    sm = next(iter(state_machines.values()))
    defn_raw = sm["Properties"]["DefinitionString"]
    if isinstance(defn_raw, str):
        return dict(json.loads(defn_raw))
    parts = defn_raw["Fn::Join"][1]
    materialized = "".join(
        part if isinstance(part, str) else "<CFN_TOKEN>" for part in parts
    )
    return dict(json.loads(materialized))


@pytest.fixture()
def fake_google_drive_client() -> Any:
    """In-memory FakeGoogleDriveClient from google-drive-client for zero-mock sheet tests."""
    from google_drive_client.testing import FakeGoogleDriveClient

    return FakeGoogleDriveClient()


@pytest.fixture()
def google_sheets_trade_logger(fake_google_drive_client: Any) -> Any:
    """GoogleSheetsTradeLogger wired to FakeGoogleDriveClient with default Trading Lab config."""
    from trading_lab.adapters.google_sheets_logger import GoogleSheetsTradeLogger

    return GoogleSheetsTradeLogger(client=fake_google_drive_client)


@pytest.fixture()
def sample_regime_diagnostics() -> Any:
    """Representative SPY RegimeDiagnostics for Google Sheets and RiskGate tests."""
    from trading_lab.quant.schemas import VolatilityRegime
    from trading_lab.schemas import RegimeDiagnostics

    return RegimeDiagnostics(
        proxy_symbol="SPY",
        regime=VolatilityRegime.NORMAL,
        realized_vol_20d=0.142,
        baseline_vol_60d=0.151,
        vol_ratio=0.9404,
        atr_14=4.25,
        latest_daily_return=0.0042,
        latest_return_zscore=0.35,
        outlier_triggered=False,
        bars_used=80,
    )


@pytest.fixture()
def sample_mixed_signal_output(sample_regime_diagnostics: Any) -> Any:
    """SignalEvaluationOutput containing approved, quant-blocked, and risk-blocked candidates."""
    from trading_lab.quant.schemas import VolatilityRegime
    from trading_lab.schemas import SignalEvaluationOutput, SignalProposal

    return SignalEvaluationOutput(
        run_id="run-sheets-001",
        session_date="2026-03-16",
        evaluated_at_utc="2026-03-16T14:00:00Z",
        market_regime=VolatilityRegime.NORMAL,
        regime_diagnostics=sample_regime_diagnostics,
        watchlist=["AAPL", "MSFT", "NVDA", "SPY"],
        proposals=[
            SignalProposal(
                symbol="AAPL",
                side="BUY",
                composite_score=0.62,
                confidence=0.81,
                latest_price=225.0,
                regime=VolatilityRegime.NORMAL,
                realized_vol_20d=0.18,
                baseline_vol_60d=0.20,
                vol_ratio=0.90,
                atr_14=3.10,
                signal_breakdown={"mean_reversion": 0.22, "momentum": 0.78},
                rationale="Strong momentum breakout under normal volatility.",
            ),
            SignalProposal(
                symbol="NVDA",
                side="BUY",
                composite_score=0.45,
                confidence=0.72,
                latest_price=135.0,
                regime=VolatilityRegime.STRESS,
                realized_vol_20d=0.58,
                baseline_vol_60d=0.29,
                vol_ratio=2.00,
                atr_14=6.40,
                signal_breakdown={"mean_reversion": 0.15, "momentum": 0.57},
                rationale="Bullish trend during stress volatility spike.",
            ),
            SignalProposal(
                symbol="MSFT",
                side="BUY",
                composite_score=0.50,
                confidence=0.75,
                latest_price=420.0,
                regime=VolatilityRegime.NORMAL,
                realized_vol_20d=0.16,
                baseline_vol_60d=0.17,
                vol_ratio=0.94,
                atr_14=5.20,
                signal_breakdown={"mean_reversion": 0.10, "momentum": 0.65},
                rationale="Already at single-position exposure cap.",
            ),
            SignalProposal(
                symbol="SPY",
                side="BUY",
                composite_score=0.30,
                confidence=0.20,
                latest_price=585.0,
                regime=VolatilityRegime.NORMAL,
                realized_vol_20d=0.14,
                baseline_vol_60d=0.15,
                vol_ratio=0.93,
                atr_14=4.10,
                signal_breakdown={"mean_reversion": 0.05, "momentum": 0.40},
                rationale="Low confidence candidate.",
            ),
        ],
    )


@pytest.fixture()
def sample_executed_risk_output(sample_regime_diagnostics: Any) -> Any:
    """RiskGateOutput containing two approved orders with full quant features."""
    from trading_lab.quant.schemas import VolatilityRegime
    from trading_lab.schemas import ApprovedOrder, RiskGateOutput, build_order_idempotency_key

    return RiskGateOutput(
        run_id="run-exec-001",
        session_date="2026-03-16",
        evaluated_at_utc="2026-03-16T14:01:00Z",
        market_regime=VolatilityRegime.NORMAL,
        regime_diagnostics=sample_regime_diagnostics,
        portfolio_equity=100_000.0,
        portfolio_cash=92_000.0,
        daily_drawdown_pct=0.005,
        approved_orders=[
            ApprovedOrder(
                idempotency_key=build_order_idempotency_key(
                    run_id="run-exec-001",
                    session_date="2026-03-16",
                    symbol="AAPL",
                    side="BUY",
                ),
                symbol="AAPL",
                side="BUY",
                quantity=18.5,
                reference_price=225.0,
                notional=4_162.5,
                stop_loss_price=218.25,
                stop_loss_pct=0.03,
                regime=VolatilityRegime.NORMAL,
                regime_multiplier=1.0,
                vol_target_multiplier=0.833333,
                composite_score=0.62,
                confidence=0.81,
                realized_vol_20d=0.18,
                baseline_vol_60d=0.20,
                vol_ratio=0.90,
                atr_14=3.10,
                signal_breakdown={"mean_reversion": 0.22, "momentum": 0.78},
                paper_only=True,
                reason="Approved vol-targeted BUY 18.5000 AAPL.",
            ),
            ApprovedOrder(
                idempotency_key=build_order_idempotency_key(
                    run_id="run-exec-001",
                    session_date="2026-03-16",
                    symbol="SPY",
                    side="BUY",
                ),
                symbol="SPY",
                side="BUY",
                quantity=8.0,
                reference_price=585.0,
                notional=4_680.0,
                stop_loss_price=567.45,
                stop_loss_pct=0.03,
                regime=VolatilityRegime.NORMAL,
                regime_multiplier=1.0,
                vol_target_multiplier=1.056338,
                composite_score=0.41,
                confidence=0.70,
                realized_vol_20d=0.142,
                baseline_vol_60d=0.151,
                vol_ratio=0.9404,
                atr_14=4.25,
                signal_breakdown={"mean_reversion": 0.12, "momentum": 0.53},
                paper_only=True,
                reason="Approved vol-targeted BUY 8.0000 SPY.",
            ),
        ],
        rejected_reasons=[],
    )
