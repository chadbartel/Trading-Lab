"""Non-blocking Google Sheets historical trade and decision logger via google-drive-client."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass

from google_drive_client import (
    AwsLambdaGoogleDriveClient,
    GoogleDriveClientError,
    GoogleDriveClientPort,
)

from trading_lab.schemas import SheetTradeDecisionRow

logger = logging.getLogger(__name__)

DEFAULT_SHEETS_ENABLED = True
DEFAULT_SHEETS_SERVICE_NAME = "trading-lab"
DEFAULT_SHEETS_DOC_KEY = "trade-history"
DEFAULT_SHEETS_TITLE = "Trading Lab - Trade & Decision History"
DEFAULT_SHEETS_DECISIONS_TAB = "decisions_and_trades"


def _parse_bool_env(name: str, *, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    cleaned = raw.strip().lower()
    if cleaned in {"1", "true", "yes", "on"}:
        return True
    if cleaned in {"0", "false", "no", "off"}:
        return False
    return default


@dataclass(frozen=True, slots=True)
class GoogleSheetsConfig:
    """Declarative sheet and tab routing configuration for Trading Lab."""

    enabled: bool = DEFAULT_SHEETS_ENABLED
    service_name: str = DEFAULT_SHEETS_SERVICE_NAME
    doc_key: str = DEFAULT_SHEETS_DOC_KEY
    title: str = DEFAULT_SHEETS_TITLE
    decisions_tab: str = DEFAULT_SHEETS_DECISIONS_TAB

    @classmethod
    def from_env(cls) -> GoogleSheetsConfig:
        """Build sheet configuration from CDK-injected environment variables."""
        return cls(
            enabled=_parse_bool_env(
                "GOOGLE_SHEETS_LOGGING_ENABLED",
                default=DEFAULT_SHEETS_ENABLED,
            ),
            service_name=(
                os.getenv("GOOGLE_SHEETS_SERVICE_NAME", DEFAULT_SHEETS_SERVICE_NAME).strip()
                or DEFAULT_SHEETS_SERVICE_NAME
            ),
            doc_key=(
                os.getenv("GOOGLE_SHEETS_DOC_KEY", DEFAULT_SHEETS_DOC_KEY).strip()
                or DEFAULT_SHEETS_DOC_KEY
            ),
            title=(
                os.getenv("GOOGLE_SHEETS_TITLE", DEFAULT_SHEETS_TITLE).strip()
                or DEFAULT_SHEETS_TITLE
            ),
            decisions_tab=(
                os.getenv("GOOGLE_SHEETS_DECISIONS_TAB", DEFAULT_SHEETS_DECISIONS_TAB).strip()
                or DEFAULT_SHEETS_DECISIONS_TAB
            ),
        )


class NoOpTradeSheetLogger:
    """No-op TradeSheetLoggerPort used when Google Sheets logging is disabled."""

    def log_decisions_and_trades(self, rows: Sequence[SheetTradeDecisionRow]) -> None:
        _ = rows


class GoogleSheetsTradeLogger:
    """Append-only, strictly non-blocking TradeSheetLoggerPort backed by google-drive-client."""

    def __init__(
        self,
        *,
        client: GoogleDriveClientPort,
        config: GoogleSheetsConfig | None = None,
        enabled: bool | None = None,
        dry_run: bool = False,
    ) -> None:
        self._client = client
        self._config = config or GoogleSheetsConfig()
        self._enabled = self._config.enabled if enabled is None else enabled
        self._dry_run = dry_run

    @classmethod
    def from_env(
        cls,
        *,
        client: GoogleDriveClientPort | None = None,
        dry_run: bool = False,
    ) -> GoogleSheetsTradeLogger:
        """Instantiate GoogleSheetsTradeLogger from environment variables."""
        config = GoogleSheetsConfig.from_env()
        active_client: GoogleDriveClientPort = (
            client
            if client is not None
            else AwsLambdaGoogleDriveClient.from_env(
                enabled=config.enabled,
                dry_run=dry_run,
            )
        )
        return cls(
            client=active_client,
            config=config,
            enabled=config.enabled,
            dry_run=dry_run,
        )

    @property
    def config(self) -> GoogleSheetsConfig:
        """Return active Google Sheets configuration."""
        return self._config

    @property
    def enabled(self) -> bool:
        """Whether remote Google Sheets logging is enabled."""
        return self._enabled

    def _log_warning(self, *, tab_name: str, row_count: int, exc: Exception) -> None:
        logger.warning(
            json.dumps(
                {
                    "event": "google_sheets_logging_failed",
                    "service_name": self._config.service_name,
                    "doc_key": self._config.doc_key,
                    "tab_name": tab_name,
                    "row_count": row_count,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
                sort_keys=True,
            )
        )

    def _append_batch(
        self,
        *,
        tab_name: str,
        rows: Sequence[SheetTradeDecisionRow],
    ) -> None:
        if not self._enabled or self._dry_run or not rows:
            return

        payload_rows = [row.model_dump(mode="python") for row in rows]

        def _invoke_append() -> None:
            self._client.append_rows(
                service_name=self._config.service_name,
                doc_key=self._config.doc_key,
                tab_name=tab_name,
                rows=payload_rows,
                create_if_missing=True,
                title=self._config.title,
                value_input_option="RAW",
            )

        try:
            if isinstance(self._client, AwsLambdaGoogleDriveClient):
                with self._client.best_effort(
                    on_error=lambda exc: self._log_warning(
                        tab_name=tab_name,
                        row_count=len(payload_rows),
                        exc=exc,
                    )
                ):
                    _invoke_append()
            else:
                _invoke_append()
        except GoogleDriveClientError as exc:
            self._log_warning(tab_name=tab_name, row_count=len(payload_rows), exc=exc)
        except Exception as exc:
            self._log_warning(tab_name=tab_name, row_count=len(payload_rows), exc=exc)

    def log_decisions_and_trades(self, rows: Sequence[SheetTradeDecisionRow]) -> None:
        """Append all trade executions and quant/risk blocked decisions in one batched call."""
        self._append_batch(tab_name=self._config.decisions_tab, rows=rows)
