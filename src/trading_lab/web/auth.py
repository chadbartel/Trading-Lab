"""Fail-closed HTTP Basic Auth ASGI middleware for the Trading-Lab web dashboard and API."""

from __future__ import annotations

import base64
import binascii
import json
import secrets
from collections.abc import Iterable, MutableMapping
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

DEFAULT_AUTH_REALM = "Trading Lab"
DEFAULT_EXEMPT_PATHS = frozenset({"/health"})


def _extract_basic_credentials(auth_header: str) -> tuple[str, str] | None:
    """Decode an HTTP Authorization: Basic header into (username, password), or None."""
    scheme, _, token = auth_header.strip().partition(" ")
    if scheme.lower() != "basic" or not token.strip():
        return None
    try:
        decoded = base64.b64decode(token.strip(), validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return None
    if ":" not in decoded:
        return None
    username, password = decoded.split(":", 1)
    return username, password


def _get_header(scope: Scope, header_name: bytes) -> str | None:
    """Return the first decoded HTTP header value matching header_name (lowercase bytes)."""
    for raw_key, raw_val in scope.get("headers", ()):
        if raw_key.lower() == header_name:
            try:
                return str(raw_val.decode("latin-1"))
            except UnicodeDecodeError:
                return None
    return None


async def _send_json_error(
    send: Send,
    *,
    status_code: int,
    detail: str,
    www_authenticate: str | None = None,
) -> None:
    body = json.dumps({"detail": detail}).encode("utf-8")
    headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
        (b"cache-control", b"no-store"),
    ]
    if www_authenticate:
        headers.append((b"www-authenticate", www_authenticate.encode("ascii")))

    start_message: MutableMapping[str, Any] = {
        "type": "http.response.start",
        "status": status_code,
        "headers": headers,
    }
    body_message: Message = {
        "type": "http.response.body",
        "body": body,
        "more_body": False,
    }
    await send(start_message)
    await send(body_message)


class DashboardBasicAuthMiddleware:
    """Pure ASGI middleware enforcing fail-closed HTTP Basic Authentication.

    - Exempts strictly ``exempt_paths`` (default ``/health`` for Docker/Ansible probes).
    - Protects ``/``, OpenAPI docs, and all ``/api/*`` endpoints (including cycle and
      reflection triggers).
    - Fails closed with HTTP 503 if enabled without non-empty username and password.
    - Uses constant-time ``secrets.compare_digest`` for both username and password.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        username: str,
        password: str,
        enabled: bool = True,
        realm: str = DEFAULT_AUTH_REALM,
        exempt_paths: Iterable[str] = DEFAULT_EXEMPT_PATHS,
    ) -> None:
        self._app = app
        self._username = username.strip()
        self._password = password
        self._enabled = enabled
        self._realm = realm.replace('"', "")
        self._exempt_paths = frozenset(exempt_paths)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        path = str(scope.get("path") or "")
        if path in self._exempt_paths:
            await self._app(scope, receive, send)
            return

        active = self._enabled or bool(self._username or self._password)
        if not active:
            await self._app(scope, receive, send)
            return

        if not self._username or not self._password:
            await _send_json_error(
                send,
                status_code=503,
                detail="Dashboard authentication is enabled but credentials are not configured.",
            )
            return

        challenge = f'Basic realm="{self._realm}", charset="UTF-8"'
        auth_header = _get_header(scope, b"authorization")
        if not auth_header:
            await _send_json_error(
                send,
                status_code=401,
                detail="Authentication required.",
                www_authenticate=challenge,
            )
            return

        parsed = _extract_basic_credentials(auth_header)
        if parsed is None:
            await _send_json_error(
                send,
                status_code=401,
                detail="Invalid authentication credentials.",
                www_authenticate=challenge,
            )
            return

        provided_user, provided_pass = parsed
        user_ok = secrets.compare_digest(
            provided_user.encode("utf-8"),
            self._username.encode("utf-8"),
        )
        pass_ok = secrets.compare_digest(
            provided_pass.encode("utf-8"),
            self._password.encode("utf-8"),
        )
        if not (user_ok and pass_ok):
            await _send_json_error(
                send,
                status_code=401,
                detail="Invalid authentication credentials.",
                www_authenticate=challenge,
            )
            return

        await self._app(scope, receive, send)
