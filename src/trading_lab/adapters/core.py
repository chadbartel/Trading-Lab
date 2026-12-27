"""Pure-stdlib, Pydantic v2, and boto3 adapters for the Step Functions trading pipeline.

No heavy homelab-only packages (FastAPI, SQLAlchemy, psycopg, alpaca-py, httpx) are
imported here so Lambda handlers package cleanly with the shared Pydantic Python 3.14 layer.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from datetime import time as dt_time
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import boto3
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.exceptions import BotoCoreError, ClientError
from botocore.session import Session as BotocoreSession

from trading_lab.domain.models import Bar
from trading_lab.ports import (
    ClockReading,
    ConfigurationError,
    EventPublishError,
    ParameterLookupError,
    RetryableNetworkError,
    StateStoreError,
    StateStorePort,
)
from trading_lab.quant.ports import deduplicate_daily_bars
from trading_lab.schemas import (
    AccountSnapshot,
    ApprovedOrder,
    BrokerOrderSubmission,
    EmailNotificationPayload,
    EventEnvelope,
    StateStorePutItem,
)

logger = logging.getLogger(__name__)

MARKET_TIMEZONE = ZoneInfo("America/New_York")
REGULAR_MARKET_OPEN = dt_time(9, 30)
REGULAR_MARKET_CLOSE = dt_time(16, 0)
DEFAULT_HTTP_TIMEOUT_SECONDS: float = 15.0
DEFAULT_SSM_TTL_SECONDS: float = 300.0
RETRYABLE_HTTP_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
ALPACA_PAPER_HOST = "paper-api.alpaca.markets"
DEFAULT_ANCHOR_PRICES: dict[str, float] = {
    "AAPL": 225.0,
    "MSFT": 420.0,
    "NVDA": 135.0,
    "AMZN": 205.0,
    "GOOGL": 175.0,
    "SPY": 585.0,
}


@dataclass(frozen=True, slots=True)
class HttpResponse:
    """Minimal immutable HTTP response returned by an injectable transport."""

    status_code: int
    body: bytes
    headers: Mapping[str, str]


HttpTransport = Callable[[urllib.request.Request, float], HttpResponse]


def default_http_transport(
    request: urllib.request.Request,
    timeout_seconds: float,
) -> HttpResponse:
    """Execute an HTTP request via Python stdlib urllib.request."""
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            headers = {k.lower(): v for k, v in response.headers.items()}
            return HttpResponse(
                status_code=int(response.status),
                body=response.read(),
                headers=headers,
            )
    except urllib.error.HTTPError as exc:
        error_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        error_body = exc.read() if exc.fp is not None else b""
        return HttpResponse(
            status_code=int(exc.code),
            body=error_body,
            headers=error_headers,
        )


def assert_paper_alpaca_url(raw_url: str) -> str:
    """Enforce strictly https://paper-api.alpaca.markets to make live trading unreachable."""
    cleaned = raw_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    hostname = (parsed.hostname or "").lower()
    if parsed.scheme.lower() != "https" or hostname != ALPACA_PAPER_HOST:
        raise ConfigurationError(
            "Paper-only guardrail violated: Alpaca URL must target https://paper-api.alpaca.markets."
        )
    return cleaned


def _parse_iso_datetime(raw: str) -> datetime:
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


class CachedSSMParameterStore:
    """TTL-cached AWS SSM Parameter Store adapter (Standard tier)."""

    def __init__(
        self,
        *,
        ssm_client: Any | None = None,
        ttl_seconds: float = DEFAULT_SSM_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if ttl_seconds < 0:
            raise ValueError("ttl_seconds must be non-negative.")
        self._ssm_client = ssm_client
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._cache: dict[tuple[str, bool], tuple[str, float]] = {}

    def _client(self) -> Any:
        if self._ssm_client is None:
            self._ssm_client = boto3.client("ssm")
        return self._ssm_client

    def clear_cache(self) -> None:
        """Evict all cached SSM values."""
        self._cache.clear()

    def get_parameter(self, name: str, *, with_decryption: bool = False) -> str:
        """Fetch an SSM parameter with in-memory TTL caching."""
        cache_key = (name, with_decryption)
        now = self._clock()
        cached = self._cache.get(cache_key)
        if cached is not None:
            cached_value, expires_at = cached
            if now < expires_at:
                return cached_value

        try:
            response: dict[str, Any] = self._client().get_parameter(
                Name=name,
                WithDecryption=with_decryption,
            )
            value = str(response["Parameter"]["Value"])
        except (ClientError, BotoCoreError, KeyError) as exc:
            raise ParameterLookupError(f"Failed to read SSM parameter '{name}'.") from exc

        self._cache[cache_key] = (value, now + self._ttl_seconds)
        return value


class SigV4StateStoreAdapter:
    """AWS SigV4-signed HTTP client for the shared state-store-service Function URL."""

    def __init__(
        self,
        *,
        state_store_url: str,
        region_name: str | None = None,
        botocore_session: Any | None = None,
        timeout_seconds: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
        transport: HttpTransport = default_http_transport,
    ) -> None:
        cleaned_url = state_store_url.strip()
        if not cleaned_url:
            raise ValueError("state_store_url must be a non-empty Function URL.")
        self._state_store_url = cleaned_url
        self._region_name = (
            region_name.strip()
            if region_name and region_name.strip()
            else os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "us-west-2"
        )
        self._botocore_session = botocore_session
        self._timeout_seconds = timeout_seconds
        self._transport = transport

    def _get_frozen_credentials(self) -> Any:
        session = self._botocore_session or BotocoreSession()
        credentials = session.get_credentials()
        if credentials is None:
            raise StateStoreError("AWS credentials are unavailable for SigV4 signing.")
        return credentials.get_frozen_credentials()

    def _post_signed_json(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        body_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        content_sha256 = hashlib.sha256(body_bytes).hexdigest()

        aws_request = AWSRequest(
            method="POST",
            url=self._state_store_url,
            data=body_bytes,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "x-amz-content-sha256": content_sha256,
            },
        )
        credentials = self._get_frozen_credentials()
        SigV4Auth(credentials, "lambda", self._region_name).add_auth(aws_request)

        prepared_headers = {str(k): str(v) for k, v in aws_request.headers.items()}
        request = urllib.request.Request(
            url=self._state_store_url,
            data=body_bytes,
            headers=prepared_headers,
            method="POST",
        )

        try:
            response = self._transport(request, self._timeout_seconds)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RetryableNetworkError(
                "Transient network error calling state-store-service."
            ) from exc

        if response.status_code in RETRYABLE_HTTP_STATUS_CODES:
            raise RetryableNetworkError(
                f"state-store-service transient HTTP {response.status_code}."
            )
        if response.status_code != 200:
            raise StateStoreError(
                f"state-store-service returned HTTP {response.status_code}."
            )

        try:
            decoded: Any = json.loads(response.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise StateStoreError("Malformed JSON response from state-store-service.") from exc

        if not isinstance(decoded, dict):
            raise StateStoreError("Unexpected JSON structure from state-store-service.")
        return decoded

    def get_item(
        self,
        *,
        namespace: str,
        entity_type: str,
        item_id: str,
    ) -> dict[str, Any] | None:
        """Fetch a single item payload from state-store-service."""
        response = self._post_signed_json(
            {
                "action": "get_item",
                "namespace": namespace,
                "entity_type": entity_type,
                "item_id": item_id,
            }
        )
        if not response.get("found"):
            return None
        item = response.get("item")
        if isinstance(item, Mapping):
            payload = item.get("payload")
            if isinstance(payload, dict):
                return payload
        return None

    def put_item(
        self,
        *,
        namespace: str,
        entity_type: str,
        item: StateStorePutItem,
    ) -> bool:
        """Persist a single item via put_item."""
        body: dict[str, Any] = {
            "action": "put_item",
            "namespace": namespace,
            "entity_type": entity_type,
            "item_id": item.item_id,
            "payload": item.payload,
        }
        if item.ttl_epoch is not None:
            body["ttl_epoch"] = item.ttl_epoch
        response = self._post_signed_json(body)
        return response.get("status") == "ok"

    def batch_exists(
        self,
        *,
        namespace: str,
        entity_type: str,
        item_ids: Sequence[str],
    ) -> set[str]:
        """Return item IDs that already exist in state-store-service."""
        deduped_ids = list(
            dict.fromkeys(item_id.strip() for item_id in item_ids if item_id.strip())
        )
        if not deduped_ids:
            return set()

        response = self._post_signed_json(
            {
                "action": "batch_exists",
                "namespace": namespace,
                "entity_type": entity_type,
                "item_ids": deduped_ids,
            }
        )
        raw_existing = response.get("existing_ids")
        if not isinstance(raw_existing, list):
            raise StateStoreError("state-store-service batch_exists missing 'existing_ids'.")
        return {str(item_id) for item_id in raw_existing}

    def batch_put(
        self,
        *,
        namespace: str,
        entity_type: str,
        items: Sequence[StateStorePutItem],
    ) -> int:
        """Persist items in bulk via batch_put."""
        if not items:
            return 0
        serialized_items: list[dict[str, Any]] = []
        for item in items:
            entry: dict[str, Any] = {"item_id": item.item_id, "payload": item.payload}
            if item.ttl_epoch is not None:
                entry["ttl_epoch"] = item.ttl_epoch
            serialized_items.append(entry)

        response = self._post_signed_json(
            {
                "action": "batch_put",
                "namespace": namespace,
                "entity_type": entity_type,
                "items": serialized_items,
            }
        )
        raw_count = response.get("stored_count")
        if not isinstance(raw_count, int):
            raise StateStoreError("state-store-service batch_put missing 'stored_count'.")
        return raw_count


class NoOpStateStoreAdapter:
    """In-memory null-object state store used when STATE_STORE_URL is not configured."""

    def get_item(
        self,
        *,
        namespace: str,
        entity_type: str,
        item_id: str,
    ) -> dict[str, Any] | None:
        return None

    def put_item(
        self,
        *,
        namespace: str,
        entity_type: str,
        item: StateStorePutItem,
    ) -> bool:
        return False

    def batch_exists(
        self,
        *,
        namespace: str,
        entity_type: str,
        item_ids: Sequence[str],
    ) -> set[str]:
        return set()

    def batch_put(
        self,
        *,
        namespace: str,
        entity_type: str,
        items: Sequence[StateStorePutItem],
    ) -> int:
        return 0


class SnsNotifierAdapter:
    """Publishes notification.email.requested events to shared-event-bus with free attributes."""

    def __init__(
        self,
        *,
        topic_arn: str,
        source: str = "trading-lab",
        sns_client: Any | None = None,
    ) -> None:
        cleaned_arn = topic_arn.strip()
        if not cleaned_arn:
            raise ValueError("topic_arn must be a non-empty SNS topic ARN.")
        self._topic_arn = cleaned_arn
        self._source = source.strip() or "trading-lab"
        self._sns_client = sns_client

    def _client(self) -> Any:
        if self._sns_client is None:
            self._sns_client = boto3.client("sns")
        return self._sns_client

    def send_email_notification(self, payload: EmailNotificationPayload) -> str:
        """Publish an EventEnvelope with String MessageAttributes for $0 SNS filtering."""
        envelope = EventEnvelope.create(
            source=self._source,
            event_type="notification.email.requested",
            data=payload.model_dump(exclude_none=True),
        )
        message_attributes = {
            "event_type": {"DataType": "String", "StringValue": envelope.event_type},
            "source": {"DataType": "String", "StringValue": envelope.source},
            "schema_version": {"DataType": "String", "StringValue": envelope.schema_version},
        }
        try:
            response: dict[str, Any] = self._client().publish(
                TopicArn=self._topic_arn,
                Message=envelope.model_dump_json(),
                MessageAttributes=message_attributes,
            )
            return str(response["MessageId"])
        except (ClientError, BotoCoreError, KeyError) as exc:
            raise EventPublishError(
                f"Failed to publish '{envelope.event_type}' ({envelope.event_id}) to SNS."
            ) from exc


class NoOpNotifierAdapter:
    """No-op notifier when execution summary emails are disabled."""

    def send_email_notification(self, payload: EmailNotificationPayload) -> str:
        return "noop"


class LocalRegularSessionClockAdapter:
    """Deterministic Mon-Fri 09:30-16:00 America/New_York clock fallback."""

    def __init__(
        self,
        *,
        timezone: ZoneInfo = MARKET_TIMEZONE,
        now_provider: Callable[[], datetime] | None = None,
    ) -> None:
        self._tz = timezone
        self._now_provider = now_provider or (lambda: datetime.now(self._tz))

    def get_clock(self) -> ClockReading:
        now = self._now_provider()
        now = now.replace(tzinfo=self._tz) if now.tzinfo is None else now.astimezone(self._tz)

        today_open = datetime.combine(now.date(), REGULAR_MARKET_OPEN, tzinfo=self._tz)
        today_close = datetime.combine(now.date(), REGULAR_MARKET_CLOSE, tzinfo=self._tz)
        is_weekday = now.weekday() < 5
        is_open = is_weekday and (today_open <= now < today_close)

        if is_open:
            next_open = self._next_weekday_open(now.date() + timedelta(days=1))
            next_close = today_close
        elif is_weekday and now < today_open:
            next_open = today_open
            next_close = today_close
        else:
            next_open = self._next_weekday_open(now.date() + timedelta(days=1))
            next_close = datetime.combine(next_open.date(), REGULAR_MARKET_CLOSE, tzinfo=self._tz)

        return ClockReading(
            is_open=is_open,
            timestamp=now,
            next_open=next_open,
            next_close=next_close,
            source="local_regular_session",
        )

    def _next_weekday_open(self, start_date: Any) -> datetime:
        day = start_date
        while day.weekday() >= 5:
            day += timedelta(days=1)
        return datetime.combine(day, REGULAR_MARKET_OPEN, tzinfo=self._tz)


class AlpacaRestClockAdapter:
    """Strictly read-only Alpaca Paper /v2/clock client using stdlib urllib.request."""

    def __init__(
        self,
        *,
        api_key: str,
        secret_key: str,
        base_url: str = "https://paper-api.alpaca.markets",
        timeout_seconds: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
        transport: HttpTransport = default_http_transport,
    ) -> None:
        self._base_url = assert_paper_alpaca_url(base_url)
        self._api_key = api_key.strip()
        self._secret_key = secret_key.strip()
        if not self._api_key or not self._secret_key:
            raise ConfigurationError(
                "Alpaca API credentials are required for AlpacaRestClockAdapter."
            )
        self._timeout_seconds = timeout_seconds
        self._transport = transport

    def get_clock(self) -> ClockReading:
        request = urllib.request.Request(
            url=f"{self._base_url}/v2/clock",
            headers={
                "APCA-API-KEY-ID": self._api_key,
                "APCA-API-SECRET-KEY": self._secret_key,
                "Accept": "application/json",
            },
            method="GET",
        )
        try:
            response = self._transport(request, self._timeout_seconds)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RetryableNetworkError(
                "Transient network error querying Alpaca /v2/clock."
            ) from exc

        if response.status_code in RETRYABLE_HTTP_STATUS_CODES:
            raise RetryableNetworkError(
                f"Alpaca /v2/clock returned retryable HTTP {response.status_code}."
            )
        if response.status_code != 200:
            raise RuntimeError(f"Alpaca /v2/clock returned HTTP {response.status_code}.")

        try:
            payload: dict[str, Any] = json.loads(response.body.decode("utf-8"))
            return ClockReading(
                is_open=bool(payload["is_open"]),
                timestamp=_parse_iso_datetime(str(payload["timestamp"])),
                next_open=_parse_iso_datetime(str(payload["next_open"])),
                next_close=_parse_iso_datetime(str(payload["next_close"])),
                source="alpaca_paper_clock",
            )
        except (KeyError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("Malformed payload returned by Alpaca /v2/clock.") from exc


class YahooChartSyncMarketDataAdapter:
    """Pure-stdlib synchronous Yahoo Finance v8 chart bar loader for Lambda stages."""

    CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=6mo&interval=1d"

    def __init__(
        self,
        *,
        timeout_seconds: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
        transport: HttpTransport = default_http_transport,
    ) -> None:
        self._timeout_seconds = timeout_seconds
        self._transport = transport

    def get_daily_bars(self, symbol: str, *, limit: int = 90) -> Sequence[Bar]:
        sym = symbol.upper()
        url = self.CHART_URL.format(symbol=urllib.parse.quote(sym, safe=""))
        request = urllib.request.Request(
            url=url,
            headers={
                "User-Agent": "TradingLabStepFunctions/0.2 (+https://github.com/chadbartel/Trading-Lab)",
                "Accept": "application/json",
            },
            method="GET",
        )
        try:
            response = self._transport(request, self._timeout_seconds)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RetryableNetworkError(f"Transient network error loading bars for {sym}.") from exc

        if response.status_code in RETRYABLE_HTTP_STATUS_CODES:
            raise RetryableNetworkError(
                f"Yahoo chart returned retryable HTTP {response.status_code} for {sym}."
            )
        if response.status_code != 200:
            raise RuntimeError(f"Yahoo chart returned HTTP {response.status_code} for {sym}.")

        try:
            payload: dict[str, Any] = json.loads(response.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Malformed JSON from Yahoo chart for {sym}.") from exc

        results = payload.get("chart", {}).get("result") or []
        if not results:
            return []
        result = results[0]
        timestamps = result.get("timestamp") or []
        quotes = (result.get("indicators", {}).get("quote") or [{}])[0]
        opens = quotes.get("open") or []
        highs = quotes.get("high") or []
        lows = quotes.get("low") or []
        closes = quotes.get("close") or []
        volumes = quotes.get("volume") or []

        bars: list[Bar] = []
        for idx, ts in enumerate(timestamps):
            if idx >= len(closes) or closes[idx] is None:
                continue
            close_val = float(closes[idx])
            if close_val <= 0:
                continue
            open_val = (
                float(opens[idx])
                if idx < len(opens) and opens[idx] is not None
                else close_val
            )
            high_val = (
                float(highs[idx])
                if idx < len(highs) and highs[idx] is not None
                else max(open_val, close_val)
            )
            low_val = (
                float(lows[idx])
                if idx < len(lows) and lows[idx] is not None
                else min(open_val, close_val)
            )
            vol_val = (
                float(volumes[idx])
                if idx < len(volumes) and volumes[idx] is not None
                else 0.0
            )
            bars.append(
                Bar(
                    symbol=sym,
                    timestamp=datetime.fromtimestamp(int(ts), tz=UTC),
                    open=round(open_val, 4),
                    high=round(max(high_val, open_val, close_val), 4),
                    low=round(min(low_val, open_val, close_val), 4),
                    close=round(close_val, 4),
                    volume=vol_val,
                    source="yahoo_chart",
                )
            )
        deduped = deduplicate_daily_bars(bars)
        return deduped[-limit:]


class SyntheticSyncMarketDataAdapter:
    """Deterministic offline OHLCV bar generator for local testing and fallback."""

    def __init__(self, *, as_of: datetime | None = None) -> None:
        self._as_of = as_of

    def get_daily_bars(self, symbol: str, *, limit: int = 90) -> Sequence[Bar]:
        sym = symbol.upper()
        count = max(limit, 65)
        digest = hashlib.sha256(sym.encode("utf-8")).hexdigest()
        seed = int(digest[:12], 16)
        rng = random.Random(seed)

        base_price = DEFAULT_ANCHOR_PRICES.get(sym, 100.0 + (seed % 250))
        drift = rng.uniform(-0.0003, 0.0012)
        vol = rng.uniform(0.008, 0.022)

        end_date = (self._as_of or datetime.now(UTC)).replace(
            hour=20, minute=0, second=0, microsecond=0
        )
        dates: list[datetime] = []
        cursor = end_date
        while len(dates) < count:
            if cursor.weekday() < 5:
                dates.append(cursor)
            cursor -= timedelta(days=1)
        dates.reverse()

        price = base_price
        bars: list[Bar] = []
        for dt in dates:
            ret = drift + rng.gauss(0.0, vol)
            open_p = price
            close_p = max(1.0, open_p * (1.0 + ret))
            intraday_spread = abs(rng.gauss(0.0, vol * 0.6)) + 0.002
            high_p = max(open_p, close_p) * (1.0 + intraday_spread)
            low_p = max(0.5, min(open_p, close_p) * (1.0 - intraday_spread))
            volume = float(int(rng.uniform(15_000_000, 65_000_000)))
            bars.append(
                Bar(
                    symbol=sym,
                    timestamp=dt,
                    open=round(open_p, 4),
                    high=round(high_p, 4),
                    low=round(low_p, 4),
                    close=round(close_p, 4),
                    volume=volume,
                    source="synthetic_fallback",
                )
            )
            price = close_p
        return bars[-limit:]


class FallbackSyncMarketDataAdapter:
    """Tries Yahoo Chart live bars first, optionally falling back to synthetic bars."""

    def __init__(
        self,
        *,
        primary: YahooChartSyncMarketDataAdapter,
        fallback: SyntheticSyncMarketDataAdapter | None = None,
        min_bars: int = 60,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._min_bars = min_bars

    def get_daily_bars(self, symbol: str, *, limit: int = 90) -> Sequence[Bar]:
        sym = symbol.upper()
        try:
            bars = list(self._primary.get_daily_bars(sym, limit=max(limit, self._min_bars)))
            if len(bars) >= self._min_bars:
                return bars[-limit:]
        except RetryableNetworkError:
            if self._fallback is None:
                raise
            logger.warning("Primary market data transient failure for %s; using fallback.", sym)
        except Exception:
            if self._fallback is None:
                raise
            logger.warning("Primary market data error for %s; using fallback.", sym)

        if self._fallback is None:
            raise RetryableNetworkError(f"Insufficient market data bars returned for {sym}.")
        return self._fallback.get_daily_bars(sym, limit=limit)


class VirtualPortfolioReadAdapter:
    """Read-only virtual portfolio snapshot reader backed by optional state-store-service."""

    def __init__(
        self,
        *,
        initial_cash: float = 100_000.0,
        state_store: StateStorePort | None = None,
        namespace: str = "trading-lab",
    ) -> None:
        self._initial_cash = initial_cash
        self._state_store = state_store
        self._namespace = namespace

    def get_account_snapshot(self) -> AccountSnapshot:
        if self._state_store is not None:
            stored = self._state_store.get_item(
                namespace=self._namespace,
                entity_type="portfolio",
                item_id="latest",
            )
            if isinstance(stored, dict):
                try:
                    return AccountSnapshot.model_validate(stored)
                except Exception:
                    logger.warning("Stored portfolio snapshot invalid; falling back to default.")
        return AccountSnapshot(
            equity=self._initial_cash,
            cash=self._initial_cash,
            daily_drawdown_pct=0.0,
            positions={},
            broker_mode="virtual_ledger",
        )


class AlpacaRestBrokerExecutionAdapter:
    """Paper-only Alpaca REST order executor with deterministic client_order_id idempotency."""

    def __init__(
        self,
        *,
        api_key: str,
        secret_key: str,
        base_url: str = "https://paper-api.alpaca.markets",
        paper_only: bool = True,
        timeout_seconds: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
        transport: HttpTransport = default_http_transport,
    ) -> None:
        if not paper_only:
            raise ConfigurationError("PAPER_ONLY must be True; live trading is prohibited.")
        self._base_url = assert_paper_alpaca_url(base_url)
        self._api_key = api_key.strip()
        self._secret_key = secret_key.strip()
        if not self._api_key or not self._secret_key:
            raise ConfigurationError("Alpaca API credentials are required for order submission.")
        self._timeout_seconds = timeout_seconds
        self._transport = transport

    @property
    def mode(self) -> str:
        return "alpaca_paper"

    def submit_order(self, order: ApprovedOrder) -> BrokerOrderSubmission:
        if not order.paper_only:
            raise ConfigurationError("ApprovedOrder.paper_only must be True.")

        payload: dict[str, Any] = {
            "symbol": order.symbol.upper(),
            "side": order.side.lower(),
            "type": "market",
            "time_in_force": "day",
            "client_order_id": order.idempotency_key,
        }
        if order.side == "BUY" and order.stop_loss_price is not None and int(order.quantity) >= 1:
            payload["qty"] = str(int(order.quantity))
            payload["order_class"] = "oto"
            payload["stop_loss"] = {"stop_price": str(round(order.stop_loss_price, 2))}
            submitted_qty = float(int(order.quantity))
        else:
            submitted_qty = round(order.quantity, 4)
            payload["qty"] = str(submitted_qty)

        body_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        request = urllib.request.Request(
            url=f"{self._base_url}/v2/orders",
            data=body_bytes,
            headers={
                "APCA-API-KEY-ID": self._api_key,
                "APCA-API-SECRET-KEY": self._secret_key,
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )

        try:
            response = self._transport(request, self._timeout_seconds)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RetryableNetworkError(
                f"Transient network error submitting order for {order.symbol}."
            ) from exc

        if response.status_code in RETRYABLE_HTTP_STATUS_CODES:
            raise RetryableNetworkError(
                f"Alpaca /v2/orders returned retryable HTTP {response.status_code}."
            )

        # HTTP 422 with duplicate client_order_id is handled idempotently.
        if response.status_code == 422:
            body_text = response.body.decode("utf-8", errors="replace").lower()
            if "client_order_id" in body_text and (
                "unique" in body_text or "duplicate" in body_text
            ):
                return BrokerOrderSubmission(
                    broker_mode=self.mode,
                    broker_order_id=order.idempotency_key,
                    status="deduplicated",
                    fill_price=order.reference_price,
                    filled_quantity=0.0,
                    message="Duplicate client_order_id skipped by broker idempotency.",
                )

        if response.status_code not in {200, 201}:
            raise RuntimeError(
                f"Alpaca /v2/orders rejected submission with HTTP {response.status_code}."
            )

        try:
            data: dict[str, Any] = json.loads(response.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("Malformed JSON returned by Alpaca /v2/orders.") from exc

        raw_fill = data.get("filled_avg_price")
        fill_price = (
            float(str(raw_fill))
            if raw_fill not in (None, "")
            else order.reference_price
        )
        return BrokerOrderSubmission(
            broker_mode=self.mode,
            broker_order_id=str(data.get("id") or order.idempotency_key),
            status="filled" if str(data.get("status", "")).lower() == "filled" else "submitted",
            fill_price=round(fill_price, 4),
            filled_quantity=submitted_qty,
            message="Submitted to Alpaca Paper Trading API.",
        )


class VirtualBrokerExecutionAdapter:
    """Zero-cost deterministic paper broker simulator when Alpaca keys are unset."""

    def __init__(self, *, paper_only: bool = True) -> None:
        if not paper_only:
            raise ConfigurationError("PAPER_ONLY must be True.")

    @property
    def mode(self) -> str:
        return "virtual_ledger"

    def submit_order(self, order: ApprovedOrder) -> BrokerOrderSubmission:
        if not order.paper_only:
            raise ConfigurationError("ApprovedOrder.paper_only must be True.")
        return BrokerOrderSubmission(
            broker_mode=self.mode,
            broker_order_id=f"vl-{order.idempotency_key}",
            status="filled",
            fill_price=round(order.reference_price, 4),
            filled_quantity=round(order.quantity, 6),
            message=f"Simulated virtual {order.side} fill at ${order.reference_price:,.2f}.",
        )
