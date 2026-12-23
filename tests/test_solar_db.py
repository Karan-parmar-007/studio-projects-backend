"""Database checks. Skipped unless SOLAR_TEST_DB=1 and the solar dev DB is up."""

from __future__ import annotations

import os
import uuid

import pytest
from sqlalchemy import text

pytestmark = pytest.mark.skipif(os.environ.get("SOLAR_TEST_DB") != "1", reason="SOLAR_TEST_DB is not set")


@pytest.fixture
async def session():
    from app.db.session import PostgresSession

    postgres = PostgresSession()
    async with postgres.sessionmaker() as db:
        yield db
    await postgres.dispose()


async def test_bbox_search_and_radius_agree(session):
    mission = (
        await session.execute(text("SELECT id FROM studio.solar_missions WHERE kind = 'archive' LIMIT 1"))
    ).scalar()
    if mission is None:
        pytest.skip("archive mission is not seeded")
    row = (
        await session.execute(
            text(
                """
                SELECT gis.ST_X(pt) AS lon, gis.ST_Y(pt) AS lat
                FROM studio.solar_frames
                WHERE mission_id = CAST(:id AS uuid)
                ORDER BY seq LIMIT 1
                """
            ),
            {"id": str(mission)},
        )
    ).mappings().first()
    lon, lat = float(row["lon"]), float(row["lat"])
    box = (
        await session.execute(
            text(
                """
                SELECT count(*) FROM studio.solar_frames
                WHERE mission_id = CAST(:id AS uuid)
                  AND gis.ST_Intersects(
                        footprint,
                        gis.ST_MakeEnvelope(:min_lon, :min_lat, :max_lon, :max_lat, 4326)
                      )
                """
            ),
            {
                "id": str(mission),
                "min_lon": lon - 0.0002,
                "min_lat": lat - 0.0002,
                "max_lon": lon + 0.0002,
                "max_lat": lat + 0.0002,
            },
        )
    ).scalar()
    near = (
        await session.execute(
            text(
                """
                SELECT count(*) FROM studio.solar_frames
                WHERE mission_id = CAST(:id AS uuid)
                  AND gis.ST_DWithin(
                        pt::gis.geography,
                        CAST(gis.ST_SetSRID(gis.ST_MakePoint(:lon, :lat), 4326) AS gis.geography),
                        80
                      )
                """
            ),
            {"id": str(mission), "lon": lon, "lat": lat},
        )
    ).scalar()
    assert int(box or 0) >= 1
    assert int(near or 0) >= 1


async def test_small_box_plan_uses_an_index(session):
    mission = (
        await session.execute(text("SELECT id FROM studio.solar_missions WHERE kind = 'archive' LIMIT 1"))
    ).scalar()
    if mission is None:
        pytest.skip("archive mission is not seeded")
    plan = await session.scalar(
        text(
            """
            EXPLAIN (FORMAT JSON)
            SELECT f.id FROM studio.solar_frames f
            WHERE f.mission_id = CAST(:id AS uuid)
              AND gis.ST_Intersects(
                    f.footprint,
                    gis.ST_MakeEnvelope(71.90, 27.52, 71.92, 27.54, 4326)
                  )
            """
        ),
        {"id": str(mission)},
    )
    dumped = str(plan)
    assert "Index" in dumped or "Bitmap" in dumped


async def test_two_claims_do_not_return_the_same_mission(session):
    site = (await session.execute(text("SELECT id FROM studio.solar_sites LIMIT 1"))).scalar()
    if site is None:
        pytest.skip("site is not seeded")
    ids = [uuid.uuid4(), uuid.uuid4()]
    for mission_id in ids:
        await session.execute(
            text(
                """
                INSERT INTO studio.solar_missions (id, site_id, kind, name, status, stage)
                VALUES (CAST(:id AS uuid), CAST(:site AS uuid), 'upload', 'claim-test', 'queued', 'queued')
                """
            ),
            {"id": str(mission_id), "site": str(site)},
        )
    await session.commit()

    async def claim():
        from app.db.session import PostgresSession

        postgres = PostgresSession()
        async with postgres.sessionmaker() as db:
            row = (
                await db.execute(
                    text(
                        """
                        UPDATE studio.solar_missions SET status = 'running', locked_at = now()
                        WHERE id = (
                            SELECT id FROM studio.solar_missions
                            WHERE status = 'queued' AND kind = 'upload' AND name = 'claim-test'
                            ORDER BY created_at
                            FOR UPDATE SKIP LOCKED LIMIT 1
                        )
                        RETURNING id
                        """
                    )
                )
            ).scalar()
            await db.commit()
        await postgres.dispose()
        return row

    import asyncio

    first, second = await asyncio.gather(claim(), claim())
    assert first is not None and second is not None
    assert str(first) != str(second)
    await session.execute(text("DELETE FROM studio.solar_missions WHERE name = 'claim-test'"))
    await session.commit()


async def test_deleting_a_mission_removes_frames_and_defects(session):
    site = (await session.execute(text("SELECT id FROM studio.solar_sites LIMIT 1"))).scalar()
    module = (await session.execute(text("SELECT id FROM studio.solar_modules LIMIT 1"))).scalar()
    if site is None or module is None:
        pytest.skip("site is not seeded")
    mission_id = uuid.uuid4()
    frame_id = uuid.uuid4()
    await session.execute(
        text(
            """
            INSERT INTO studio.solar_missions (id, site_id, kind, name, status, stage)
            VALUES (CAST(:id AS uuid), CAST(:site AS uuid), 'upload', 'delete-test', 'ready', 'ready')
            """
        ),
        {"id": str(mission_id), "site": str(site)},
    )
    await session.execute(
        text(
            """
            INSERT INTO studio.solar_frames (id, mission_id, seq, captured_at, pt, footprint, agl_m)
            VALUES (
                CAST(:fid AS uuid), CAST(:mid AS uuid), 1, now(),
                gis.ST_SetSRID(gis.ST_MakePoint(71.91, 27.53), 4326),
                gis.ST_MakeEnvelope(71.91, 27.53, 71.911, 27.531, 4326),
                31.6
            )
            """
        ),
        {"fid": str(frame_id), "mid": str(mission_id)},
    )
    await session.execute(
        text(
            """
            INSERT INTO studio.solar_defects (
                mission_id, module_id, frame_id, severity, delta_t_c, t_max_c, t_ref_c
            ) VALUES (
                CAST(:mid AS uuid), :module, CAST(:fid AS uuid), 'low', 1, 50, 49
            )
            """
        ),
        {"mid": str(mission_id), "module": int(module), "fid": str(frame_id)},
    )
    await session.commit()
    await session.execute(
        text("DELETE FROM studio.solar_missions WHERE id = CAST(:id AS uuid)"),
        {"id": str(mission_id)},
    )
    await session.commit()
    frames = await session.scalar(
        text("SELECT count(*) FROM studio.solar_frames WHERE mission_id = CAST(:id AS uuid)"),
        {"id": str(mission_id)},
    )
    defects = await session.scalar(
        text("SELECT count(*) FROM studio.solar_defects WHERE mission_id = CAST(:id AS uuid)"),
        {"id": str(mission_id)},
    )
    assert int(frames or 0) == 0
    assert int(defects or 0) == 0
