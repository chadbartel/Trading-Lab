"""Moto and HTTP-transport unit tests for AWS SSM, SNS, SigV4 state-store, and Alpaca adapters."""

from __future__ import annotations

import json
import urllib.request
from typing import Any

import boto3
import pytest
from moto import mock_aws

from trading_lab.adapters import (
    AlpacaRestBrokerExecutionAdapter,
    AlpacaRestClockAdapter,
    CachedSSMParameterStore,
    HttpResponse,
    SigV4StateStoreAdapter,
    SnsNotifierAdapter,
    YahooChartSyncMarketDataAdapter,
)
from trading_lab.ports import (
    ConfigurationError,
    ParameterLookupError,
    RetryableNetworkError,
)
from trading_lab.quant.schemas import VolatilityRegime
from trading_lab.schemas import (
    ApprovedOrder,
    EmailNotificationPayload,
    EventEnvelope,
    StateStorePutItem,
)


@mock_aws
def test_cached_ssm_parameter_store_reads_string_and_secure_string(
    aws_credentials: None,
) -> None:
    ssm_client = boto3.client("ssm", region_name="us-west-2")
    ssm_client.put_parameter(
        Name="/trading-lab/config/watchlist",
        Value="AAPL,MSFT,SPY",
        Type="String",
    )
    ssm_client.put_parameter(
        Name="/trading-lab/execution/alpaca-api-key",
        Value="paper-key-placeholder",
        Type="SecureString",
    )

    clock_val = [100.0]
    store = CachedSSMParameterStore(
        ssm_client=ssm_client,
        ttl_seconds=60.0,
        clock=lambda: clock_val[0],
    )

    assert store.get_parameter("/trading-lab/config/watchlist") == "AAPL,MSFT,SPY"
    assert (
        store.get_parameter("/trading-lab/execution/alpaca-api-key", with_decryption=True)
        == "paper-key-placeholder"
    )

    # Cached value is served within TTL
    ssm_client.put_parameter(
        Name="/trading-lab/config/watchlist",
        Value="AAPL,NVDA",
        Type="String",
        Overwrite=True,
    )
    assert store.get_parameter("/trading-lab/config/watchlist") == "AAPL,MSFT,SPY"

    # After TTL expires, refreshed value is returned
    clock_val[0] = 200.0
    assert store.get_parameter("/trading-lab/config/watchlist") == "AAPL,NVDA"

    with pytest.raises(ParameterLookupError):
        store.get_parameter("/trading-lab/does-not-exist")


@mock_aws
def test_sns_notifier_publishes_email_envelope_with_free_message_attributes(
    aws_credentials: None,
) -> None:
    sns_client = boto3.client("sns", region_name="us-west-2")
    sqs_client = boto3.client("sqs", region_name="us-west-2")

    topic_arn = sns_client.create_topic(Name="shared-event-bus")["TopicArn"]
    queue_url = sqs_client.create_queue(QueueName="email-dispatcher-test")["QueueUrl"]
    queue_arn = sqs_client.get_queue_attributes(
        QueueUrl=queue_url,
        AttributeNames=["QueueArn"],
    )["Attributes"]["QueueArn"]

    sns_client.subscribe(
        TopicArn=topic_arn,
        Protocol="sqs",
        Endpoint=queue_arn,
        Attributes={
            "RawMessageDelivery": "false",
            "FilterPolicy": json.dumps(
                {"event_type": ["notification.email.requested"]}
            ),
        },
    )

    notifier = SnsNotifierAdapter(
        topic_arn=topic_arn,
        source="trading-lab",
        sns_client=sns_client,
    )
    message_id = notifier.send_email_notification(
        EmailNotificationPayload(
            subject="[Trading-Lab] Execution Summary",
            body="Submitted 1 paper order.",
            body_format="text",
            metadata={"run_id": "run-123"},
        )
    )
    assert message_id

    messages = sqs_client.receive_message(QueueUrl=queue_url, MaxNumberOfMessages=1)["Messages"]
    assert len(messages) == 1
    sns_wrapper = json.loads(messages[0]["Body"])

    attrs = sns_wrapper["MessageAttributes"]
    assert attrs["event_type"]["Value"] == "notification.email.requested"
    assert attrs["source"]["Value"] == "trading-lab"
    assert attrs["schema_version"]["Value"] == "1.0"

    envelope = EventEnvelope.model_validate_json(sns_wrapper["Message"])
    assert envelope.event_type == "notification.email.requested"
    assert envelope.source == "trading-lab"
    email_payload = EmailNotificationPayload.model_validate(envelope.data)
    assert email_payload.subject == "[Trading-Lab] Execution Summary"
    assert email_payload.metadata["run_id"] == "run-123"


def test_sigv4_state_store_adapter_signs_requests_and_handles_retryable_status(
    aws_credentials: None,
) -> None:
    captured_requests: list[urllib.request.Request] = []

    def fake_transport(req: urllib.request.Request, timeout: float) -> HttpResponse:
        captured_requests.append(req)
        assert req.data is not None
        body = json.loads(req.data.decode("utf-8"))
        action = body["action"]
        if action == "batch_exists":
            resp_body = {"status": "ok", "action": "batch_exists", "existing_ids": ["key-1"]}
        elif action == "batch_put":
            resp_body = {
                "status": "ok",
                "action": "batch_put",
                "stored_count": len(body["items"]),
                "item_ids": [i["item_id"] for i in body["items"]],
            }
        elif action == "get_item":
            resp_body = {
                "status": "ok",
                "action": "get_item",
                "found": True,
                "item": {"payload": {"equity": 100000.0}},
            }
        else:
            resp_body = {"status": "ok", "action": "put_item"}
        return HttpResponse(
            status_code=200,
            body=json.dumps(resp_body).encode("utf-8"),
            headers={"content-type": "application/json"},
        )

    adapter = SigV4StateStoreAdapter(
        state_store_url="https://example.lambda-url.us-west-2.on.aws/",
        region_name="us-west-2",
        transport=fake_transport,
    )

    existing = adapter.batch_exists(
        namespace="trading-lab",
        entity_type="order_execution",
        item_ids=["key-1", "key-2"],
    )
    assert existing == {"key-1"}
    assert adapter.batch_put(
        namespace="trading-lab",
        entity_type="order_execution",
        items=[StateStorePutItem(item_id="key-2", payload={"symbol": "AAPL"})],
    ) == 1
    assert adapter.get_item(
        namespace="trading-lab",
        entity_type="portfolio",
        item_id="latest",
    ) == {"equity": 100000.0}

    # Verify SigV4 authorization headers were attached
    headers_lower = {k.lower(): v for k, v in captured_requests[0].header_items()}
    assert "aws4-hmac-sha256" in headers_lower["authorization"].lower()
    assert "x-amz-date" in headers_lower
    assert "x-amz-content-sha256" in headers_lower

    # Verify 503 maps to RetryableNetworkError for Step Functions Retry
    failing_adapter = SigV4StateStoreAdapter(
        state_store_url="https://example.lambda-url.us-west-2.on.aws/",
        region_name="us-west-2",
        transport=lambda req, timeout: HttpResponse(503, b"service unavailable", {}),
    )
    with pytest.raises(RetryableNetworkError):
        failing_adapter.batch_exists(
            namespace="trading-lab",
            entity_type="order_execution",
            item_ids=["key-1"],
        )


def test_alpaca_rest_clock_and_execution_adapters_enforce_paper_only_and_idempotency() -> None:
    with pytest.raises(ConfigurationError, match="Paper-only"):
        AlpacaRestClockAdapter(
            api_key="dummy-key",
            secret_key="dummy-secret",
            base_url="https://api.alpaca.markets",
        )

    clock_adapter = AlpacaRestClockAdapter(
        api_key="dummy-key",
        secret_key="dummy-secret",
        transport=lambda req, timeout: HttpResponse(
            status_code=200,
            body=json.dumps(
                {
                    "is_open": True,
                    "timestamp": "2026-03-16T14:00:00Z",
                    "next_open": "2026-03-17T13:30:00Z",
                    "next_close": "2026-03-16T20:00:00Z",
                }
            ).encode("utf-8"),
            headers={},
        ),
    )
    reading = clock_adapter.get_clock()
    assert reading.is_open is True
    assert reading.source == "alpaca_paper_clock"

    # Transient 503 raises RetryableNetworkError without leaking secrets
    failing_clock = AlpacaRestClockAdapter(
        api_key="SUPER_SECRET_KEY_VALUE",
        secret_key="SUPER_SECRET_TOKEN_VALUE",
        transport=lambda req, timeout: HttpResponse(503, b"upstream down", {}),
    )
    with pytest.raises(RetryableNetworkError) as exc_info:
        failing_clock.get_clock()
    assert "SUPER_SECRET" not in str(exc_info.value)

    # Order execution sends client_order_id and handles duplicate 422 idempotently
    submitted_payloads: list[dict[str, Any]] = []

    def order_transport(req: urllib.request.Request, timeout: float) -> HttpResponse:
        assert req.data is not None
        submitted_payloads.append(json.loads(req.data.decode("utf-8")))
        if len(submitted_payloads) == 1:
            return HttpResponse(
                201,
                json.dumps({"id": "alpaca-ord-1", "status": "accepted"}).encode("utf-8"),
                {},
            )
        return HttpResponse(
            422,
            json.dumps({"message": "client_order_id must be unique"}).encode("utf-8"),
            {},
        )

    exec_adapter = AlpacaRestBrokerExecutionAdapter(
        api_key="dummy-key",
        secret_key="dummy-secret",
        transport=order_transport,
    )
    order = ApprovedOrder(
        idempotency_key="tl-20260316-AAPL-BUY-abcdef012345",
        symbol="AAPL",
        side="BUY",
        quantity=10.0,
        reference_price=200.0,
        notional=2000.0,
        stop_loss_price=194.0,
        stop_loss_pct=0.03,
        regime=VolatilityRegime.NORMAL,
        regime_multiplier=1.0,
        vol_target_multiplier=1.0,
        composite_score=0.4,
        paper_only=True,
    )

    first = exec_adapter.submit_order(order)
    assert first.status == "submitted"
    assert submitted_payloads[0]["client_order_id"] == order.idempotency_key
    assert submitted_payloads[0]["order_class"] == "oto"

    second = exec_adapter.submit_order(order)
    assert second.status == "deduplicated"
    assert second.filled_quantity == 0.0


def test_yahoo_chart_sync_adapter_parses_bars_and_raises_retryable_on_429() -> None:
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [1735689600, 1735776000],
                    "indicators": {
                        "quote": [
                            {
                                "open": [200.0, 202.0],
                                "high": [203.0, 205.0],
                                "low": [199.0, 201.0],
                                "close": [202.0, 204.5],
                                "volume": [10000000, 11000000],
                            }
                        ]
                    },
                }
            ]
        }
    }
    adapter = YahooChartSyncMarketDataAdapter(
        transport=lambda req, timeout: HttpResponse(
            200,
            json.dumps(payload).encode("utf-8"),
            {},
        )
    )
    bars = adapter.get_daily_bars("AAPL", limit=90)
    assert len(bars) == 2
    assert bars[-1].close == 204.5
    assert bars[-1].source == "yahoo_chart"

    throttled = YahooChartSyncMarketDataAdapter(
        transport=lambda req, timeout: HttpResponse(429, b"rate limited", {})
    )
    with pytest.raises(RetryableNetworkError):
        throttled.get_daily_bars("AAPL", limit=90)
