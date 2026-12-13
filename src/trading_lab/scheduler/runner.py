"""AsyncIOScheduler integration for Trading Lab autonomous cadence."""

from __future__ import annotations

import logging
from typing import Any
from zoneinfo import ZoneInfo

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from trading_lab.config import TradingLabSettings
from trading_lab.domain.models import SchedulerRunRecord, utc_now
from trading_lab.interfaces.contracts import TradeLedgerRepository
from trading_lab.scheduler.market_clock import MARKET_TIMEZONE, resolve_market_timezone
from trading_lab.services.pipeline import TradingPipelineOrchestrator

logger = logging.getLogger(__name__)


def build_cron_trigger(
    cron_expr: str,
    *,
    timezone: str | ZoneInfo = MARKET_TIMEZONE,
) -> CronTrigger:
    """Construct a CronTrigger pinned to an explicit ZoneInfo (default America/New_York)."""
    tz = timezone if isinstance(timezone, ZoneInfo) else resolve_market_timezone(timezone)
    return CronTrigger.from_crontab(cron_expr, timezone=tz)


class TradingScheduler:
    """Manages weekday market-hours trading cycles and weekend reflection jobs."""

    MARKET_JOB_ID = "market_trading_cycle"
    REFLECTION_JOB_ID = "weekend_reflection"

    def __init__(
        self,
        *,
        settings: TradingLabSettings,
        orchestrator: TradingPipelineOrchestrator,
        repository: TradeLedgerRepository,
    ) -> None:
        self._settings = settings
        self._orchestrator = orchestrator
        self._repo = repository
        self._scheduler: AsyncIOScheduler | None = None

    def start(self) -> None:
        if not self._settings.scheduler_enabled:
            logger.info("TradingScheduler disabled via SCHEDULER_ENABLED=False")
            return
        if self._scheduler and self._scheduler.running:
            return

        market_tz = resolve_market_timezone(self._settings.scheduler_timezone)
        scheduler = AsyncIOScheduler(timezone=market_tz)
        scheduler.add_job(
            self.run_market_job,
            trigger=build_cron_trigger(
                self._settings.scheduler_market_cron,
                timezone=market_tz,
            ),
            id=self.MARKET_JOB_ID,
            name="Weekday Market-Hours Trading Cycle",
            replace_existing=True,
            coalesce=True,
            max_instances=1,
        )
        scheduler.add_job(
            self.run_reflection_job,
            trigger=build_cron_trigger(
                self._settings.scheduler_reflection_cron,
                timezone=market_tz,
            ),
            id=self.REFLECTION_JOB_ID,
            name="Weekend Strategy Reflection & Weight Tuning",
            replace_existing=True,
            coalesce=True,
            max_instances=1,
        )
        scheduler.start()
        self._scheduler = scheduler
        logger.info(
            "TradingScheduler started (market=%r, reflection=%r, tz=%s)",
            self._settings.scheduler_market_cron,
            self._settings.scheduler_reflection_cron,
            self._settings.scheduler_timezone,
        )

    def shutdown(self) -> None:
        if self._scheduler and self._scheduler.running:
            self._scheduler.shutdown(wait=False)
            logger.info("TradingScheduler shut down cleanly.")
        self._scheduler = None

    async def run_market_job(self) -> None:
        run = SchedulerRunRecord(job_name=self.MARKET_JOB_ID, status="running")
        self._repo.record_scheduler_run(run)
        try:
            summary = await self._orchestrator.run_trading_cycle()
            run.finished_at = utc_now()
            if summary.skipped:
                next_open_str = (
                    summary.next_open.isoformat() if summary.next_open is not None else "unknown"
                )
                run.status = "skipped"
                run.summary = (
                    f"Skipped market cycle ({summary.skip_reason or 'market_closed'}); "
                    f"next_open={next_open_str}"
                )
            else:
                equity_str = (
                    f"${summary.snapshot.equity:,.2f}"
                    if summary.snapshot is not None
                    else "n/a"
                )
                run.status = "success"
                run.summary = (
                    f"Processed {len(summary.symbols_processed)} symbols, "
                    f"{summary.orders_executed} executed, "
                    f"{summary.decisions_rejected} rejected; equity={equity_str}"
                )
            self._repo.record_scheduler_run(run)
        except Exception as exc:
            logger.exception("Scheduled market trading cycle failed: %s", exc)
            run.finished_at = utc_now()
            run.status = "error"
            run.summary = f"{type(exc).__name__}: {exc}"
            self._repo.record_scheduler_run(run)

    async def run_reflection_job(self) -> None:
        run = SchedulerRunRecord(job_name=self.REFLECTION_JOB_ID, status="running")
        self._repo.record_scheduler_run(run)
        try:
            report = await self._orchestrator.run_weekly_reflection(window_days=7)
            run.finished_at = utc_now()
            run.status = "success"
            run.summary = (
                f"Reflection v{report.updated_weights.version}: "
                f"alpha={report.alpha_vs_spy_pct * 100:+.2f}%, "
                f"fallback={report.fallback_used}"
            )
            self._repo.record_scheduler_run(run)
        except Exception as exc:
            logger.exception("Scheduled weekend reflection failed: %s", exc)
            run.finished_at = utc_now()
            run.status = "error"
            run.summary = f"{type(exc).__name__}: {exc}"
            self._repo.record_scheduler_run(run)

    def status(self) -> dict[str, Any]:
        running = bool(self._scheduler and self._scheduler.running)
        jobs_info: list[dict[str, Any]] = []
        if self._scheduler:
            for job in self._scheduler.get_jobs():
                next_run = getattr(job, "next_run_time", None)
                jobs_info.append(
                    {
                        "id": job.id,
                        "name": job.name,
                        "next_run_time": next_run.isoformat() if next_run else None,
                    }
                )
        return {
            "enabled": self._settings.scheduler_enabled,
            "running": running,
            "timezone": self._settings.scheduler_timezone,
            "market_cron": self._settings.scheduler_market_cron,
            "reflection_cron": self._settings.scheduler_reflection_cron,
            "require_market_open": self._settings.require_market_open,
            "jobs": jobs_info,
        }
