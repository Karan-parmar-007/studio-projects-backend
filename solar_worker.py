"""studio-solar-worker: claim one solar mission at a time and process it.

    python solar_worker.py
"""

from __future__ import annotations

import asyncio
import logging
import signal
from datetime import UTC, datetime, timedelta

from sqlalchemy import text

from app.config import solar_settings
from app.db.garage import delete_prefix, garage_client
from app.db.session import PostgresSession
from app.services.solar.pipeline import MissionFileError, run_mission

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("solar-worker")

IDLE_SECONDS = 2.0
SWEEP_SECONDS = 600


async def claim(session):
    row = (
        await session.execute(
            text(
                """
                UPDATE studio.solar_missions SET status = 'running', locked_at = now(),
                       attempts = attempts + 1, updated_at = now()
                WHERE id = (
                    SELECT id FROM studio.solar_missions
                    WHERE status = 'queued' AND kind <> 'archive' AND run_after <= now()
                    ORDER BY created_at
                    FOR UPDATE SKIP LOCKED LIMIT 1
                )
                RETURNING id, attempts, input_key
                """
            )
        )
    ).mappings().first()
    await session.commit()
    return row


async def fail(session, mission_id, attempts: int, error: str, retry: bool) -> None:
    await session.execute(
        text(
            """
            UPDATE studio.solar_missions SET
                status = CASE WHEN :retry THEN 'queued' ELSE 'failed' END,
                stage = CASE WHEN :retry THEN 'queued' ELSE 'failed' END,
                run_after = now() + make_interval(mins => :backoff),
                error = :error, locked_at = NULL, updated_at = now()
            WHERE id = CAST(:id AS uuid)
            """
        ),
        {
            "id": str(mission_id),
            "retry": retry,
            "backoff": attempts,
            "error": error[:2000],
        },
    )
    await session.commit()


async def sweep(session_factory) -> None:
    async with session_factory() as session:
        rows = (
            await session.execute(
                text(
                    """
                    SELECT id FROM studio.solar_missions
                    WHERE kind = 'upload' AND expires_at IS NOT NULL AND expires_at < now()
                    """
                )
            )
        ).scalars().all()
    for mission_id in rows:
        async with garage_client() as client:
            await delete_prefix(client, f"studio/solar/{mission_id}/")
        async with session_factory() as session:
            await session.execute(
                text("DELETE FROM studio.solar_missions WHERE id = CAST(:id AS uuid)"),
                {"id": str(mission_id)},
            )
            await session.commit()
        logger.info("deleted expired mission %s", mission_id)


async def main() -> None:
    postgres = PostgresSession()
    maker = postgres.sessionmaker
    async with maker() as session:
        await session.execute(
            text(
                "UPDATE studio.solar_missions SET status = 'queued', stage = 'queued', locked_at = NULL "
                "WHERE status = 'running'"
            )
        )
        await session.commit()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            pass
    logger.info("solar worker started")
    next_sweep = datetime.now(UTC)
    while not stop.is_set():
        if datetime.now(UTC) >= next_sweep:
            try:
                await sweep(maker)
            except Exception:
                logger.exception("sweep failed")
            next_sweep = datetime.now(UTC) + timedelta(seconds=SWEEP_SECONDS)
        async with maker() as session:
            job = await claim(session)
        if job is None:
            try:
                await asyncio.wait_for(stop.wait(), IDLE_SECONDS)
            except TimeoutError:
                pass
            continue
        logger.info("mission %s attempt %s", job["id"], job["attempts"])
        try:
            async with garage_client() as client:
                await run_mission(maker, client, job["id"])
        except MissionFileError as exc:
            logger.info("mission %s rejected: %s", job["id"], exc)
            async with maker() as session:
                await fail(session, job["id"], int(job["attempts"]), str(exc), retry=False)
        except Exception as exc:
            logger.exception("mission %s failed", job["id"])
            retry = int(job["attempts"]) < 3
            async with maker() as session:
                await fail(session, job["id"], int(job["attempts"]), f"{type(exc).__name__}: {exc}", retry=retry)
    await postgres.dispose()


if __name__ == "__main__":
    asyncio.run(main())
