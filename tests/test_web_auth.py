"""Unit tests for fail-closed HTTP Basic Auth on the Trading-Lab web dashboard and API."""

from __future__ import annotations

import base64

import pytest
from fastapi.testclient import TestClient


def _basic_header(username: str, password: str) -> dict[str, str]:
    encoded = base64.b64encode(f"{username}:{password}".encode()).decode("ascii")
    return {"Authorization": f"Basic {encoded}"}


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/"),
        ("GET", "/api/status"),
        ("GET", "/api/portfolio"),
        ("GET", "/api/positions"),
        ("GET", "/api/quant/shadow-summary"),
        ("GET", "/openapi.json"),
        ("POST", "/api/cycles/run"),
        ("POST", "/api/reflections/run"),
    ],
)
def test_unauthenticated_requests_are_rejected_with_basic_challenge(
    authenticated_test_client: TestClient,
    method: str,
    path: str,
) -> None:
    response = authenticated_test_client.request(method, path)
    assert response.status_code == 401
    assert response.headers.get("www-authenticate") == 'Basic realm="Trading Lab", charset="UTF-8"'
    assert response.headers.get("cache-control") == "no-store"


@pytest.mark.parametrize(
    "headers",
    [
        {"Authorization": "Bearer some-token"},
        {"Authorization": "Basic not-valid-base64!!!"},
        {"Authorization": "Basic " + base64.b64encode(b"nocolon").decode("ascii")},
        _basic_header("wrong-user", "s3cr3t-p@ss-with:colon"),
        _basic_header("test-admin", "wrong-password"),
    ],
)
def test_invalid_or_malformed_credentials_return_401(
    authenticated_test_client: TestClient,
    headers: dict[str, str],
) -> None:
    response = authenticated_test_client.post("/api/cycles/run", headers=headers)
    assert response.status_code == 401
    assert "Basic realm=" in response.headers.get("www-authenticate", "")


def test_valid_basic_auth_allows_dashboard_and_operational_triggers(
    authenticated_test_client: TestClient,
    auth_credentials: tuple[str, str],
) -> None:
    headers = _basic_header(*auth_credentials)

    dash = authenticated_test_client.get("/", headers=headers)
    assert dash.status_code == 200
    assert 'data-trading-lab-health="ok"' in dash.text

    status = authenticated_test_client.get("/api/status", headers=headers)
    assert status.status_code == 200
    assert status.json()["status"] == "ok"

    cycle = authenticated_test_client.post("/api/cycles/run", headers=headers)
    assert cycle.status_code == 200
    assert cycle.json()["skipped"] is False

    reflection = authenticated_test_client.post("/api/reflections/run", headers=headers)
    assert reflection.status_code == 200
    assert "updated_weights" in reflection.json()


def test_health_endpoint_remains_accessible_for_container_probes(
    authenticated_test_client: TestClient,
) -> None:
    response = authenticated_test_client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_fail_closed_when_auth_enabled_without_configured_credentials(
    fail_closed_auth_test_client: TestClient,
) -> None:
    dash = fail_closed_auth_test_client.get("/")
    assert dash.status_code == 503
    assert "credentials are not configured" in dash.json()["detail"].lower()

    cycle = fail_closed_auth_test_client.post("/api/cycles/run")
    assert cycle.status_code == 503

    # Healthcheck still succeeds so container doesn't flap while vault creds are seeded
    health = fail_closed_auth_test_client.get("/health")
    assert health.status_code == 200
