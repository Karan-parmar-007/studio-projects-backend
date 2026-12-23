"""Seed the solar site, archive, demo mission and sample ZIP.

Safe to run again. Uses the same database and Garage settings as the app.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import uuid

from sqlalchemy import text

from app.db.garage import garage_client, put_object
from app.db.session import PostgresSession
from app.services.solar.geometry import lonlat_to_utm, utm_to_lonlat
from tools.solar.simulate import (
    COLS,
    EPSG,
    ORIGIN_LAT,
    ORIGIN_LON,
    ROWS,
    SITE,
    SITE_NAME,
    plant_extent,
    plant_modules,
)

OUT_DIR = os.path.expanduser("~/models/solar/missions")
SAMPLE_KEY = "studio/solar/sample/mission.zip"


def _wkt_polygon(ring: list[tuple[float, float]]) -> str:
    body = ", ".join(f"{lon} {lat}" for lon, lat in ring)
    return f"POLYGON(({body}))"


async def seed_site(session) -> str:
    existing = (
        await session.execute(text("SELECT id FROM studio.solar_sites WHERE slug = :slug"), {"slug": SITE})
    ).scalar()
    if existing:
        return str(existing)
    modules = plant_modules()
    min_e, min_n, max_e, max_n = plant_extent(modules)
    pad = 6.0
    corners_en = [
        (min_e - pad, min_n - pad),
        (max_e + pad, min_n - pad),
        (max_e + pad, max_n + pad),
        (min_e - pad, max_n + pad),
        (min_e - pad, min_n - pad),
    ]
    boundary = [utm_to_lonlat(EPSG, east, north) for east, north in corners_en]
    site_id = uuid.uuid4()
    await session.execute(
        text(
            """
            INSERT INTO studio.solar_sites (id, slug, name, epsg, simulated, boundary)
            VALUES (CAST(:id AS uuid), :slug, :name, :epsg, true, gis.ST_GeomFromText(:wkt, 4326))
            """
        ),
        {
            "id": str(site_id),
            "slug": SITE,
            "name": SITE_NAME,
            "epsg": EPSG,
            "wkt": _wkt_polygon(boundary),
        },
    )
    for module in modules:
        ring = [utm_to_lonlat(EPSG, float(east), float(north)) for east, north in module["corners"]]
        ring.append(ring[0])
        await session.execute(
            text(
                """
                INSERT INTO studio.solar_modules (site_id, row_no, col_no, label, geom)
                VALUES (CAST(:site AS uuid), :row_no, :col_no, :label, gis.ST_GeomFromText(:wkt, 4326))
                """
            ),
            {
                "site": str(site_id),
                "row_no": module["row_no"],
                "col_no": module["col_no"],
                "label": module["label"],
                "wkt": _wkt_polygon(ring),
            },
        )
    await session.commit()
    return str(site_id)


async def seed_mission(session, zip_path: str, kind: str, name: str) -> str:
    site_id = await seed_site(session)
    with open(zip_path, "rb") as handle:
        blob = handle.read()
    existing = (
        await session.execute(
            text(
                "SELECT id FROM studio.solar_missions WHERE kind = :kind AND name = :name ORDER BY created_at DESC LIMIT 1"
            ),
            {"kind": kind, "name": name},
        )
    ).scalar()
    if existing and kind == "demo":
        return str(existing)
    mission_id = uuid.uuid4()
    key = f"studio/solar/{mission_id}/input/mission.zip"
    async with garage_client() as client:
        await put_object(client, key, blob, "application/zip")
    await session.execute(
        text(
            """
            INSERT INTO studio.solar_missions (
                id, site_id, kind, name, status, stage, progress, input_key, input_bytes
            ) VALUES (
                CAST(:id AS uuid), CAST(:site AS uuid), :kind, :name, 'queued', 'queued', 0, :key, :bytes
            )
            """
        ),
        {"id": str(mission_id), "site": site_id, "kind": kind, "name": name, "key": key, "bytes": len(blob)},
    )
    await session.commit()
    return str(mission_id)


async def seed_archive(session, count: int) -> str:
    site_id = await seed_site(session)
    existing = (
        await session.execute(
            text("SELECT id FROM studio.solar_missions WHERE kind = 'archive' LIMIT 1")
        )
    ).scalar()
    if existing:
        n = await session.scalar(
            text("SELECT count(*) FROM studio.solar_frames WHERE mission_id = CAST(:id AS uuid)"),
            {"id": str(existing)},
        )
        if int(n or 0) >= count:
            return str(existing)
        await session.execute(
            text("DELETE FROM studio.solar_missions WHERE id = CAST(:id AS uuid)"),
            {"id": str(existing)},
        )
        await session.commit()
    mission_id = uuid.uuid4()
    await session.execute(
        text(
            """
            INSERT INTO studio.solar_missions (id, site_id, kind, name, status, stage, progress)
            VALUES (CAST(:id AS uuid), CAST(:site AS uuid), 'archive', :name, 'ready', 'ready', 100)
            """
        ),
        {
            "id": str(mission_id),
            "site": site_id,
            "name": f"Index test: {count:,} photo positions",
        },
    )
    origin_e, origin_n = lonlat_to_utm(EPSG, ORIGIN_LON, ORIGIN_LAT)
    # 10 km east-west, 6 km north-south, centred on the plant.
    await session.execute(
        text(
            """
            INSERT INTO studio.solar_frames (
                id, mission_id, seq, captured_at, pt, footprint, agl_m
            )
            SELECT
                gen_random_uuid(),
                CAST(:mission AS uuid),
                g,
                now(),
                gis.ST_SetSRID(gis.ST_MakePoint(lon, lat), 4326),
                gis.ST_MakeEnvelope(lon, lat, lon + :dlon, lat + :dlat, 4326),
                31.6
            FROM generate_series(1, CAST(:count AS integer)) AS g
            CROSS JOIN LATERAL (
                SELECT
                    CAST(:origin_lon AS float8)
                      + ((g % 250) / 249.0 - 0.5) * CAST(:span_lon AS float8) AS lon,
                    CAST(:origin_lat AS float8)
                      + (((g / 250) % 200) / 199.0 - 0.5) * CAST(:span_lat AS float8) AS lat
            ) AS p
            """
        ),
        {
            "mission": str(mission_id),
            "count": count,
            "origin_lon": ORIGIN_LON,
            "origin_lat": ORIGIN_LAT,
            "span_lon": 10_000 / (111_320 * 0.887),
            "span_lat": 6_000 / 110_540,
            "dlon": 27 / (111_320 * 0.887),
            "dlat": 21 / 110_540,
        },
    )
    await session.execute(text("ANALYZE studio.solar_frames"))
    await session.commit()
    return str(mission_id)


async def seed_sample(zip_path: str) -> None:
    with open(zip_path, "rb") as handle:
        blob = handle.read()
    async with garage_client() as client:
        await put_object(client, SAMPLE_KEY, blob, "application/zip")


async def run(args: argparse.Namespace) -> None:
    postgres = PostgresSession()
    try:
        async with postgres.sessionmaker() as session:
            if args.command == "site":
                print(json.dumps({"site_id": await seed_site(session), "modules": ROWS * COLS}))
            elif args.command == "mission":
                mission_id = await seed_mission(session, args.zip, args.kind, os.path.basename(args.zip))
                print(json.dumps({"mission_id": mission_id}))
            elif args.command == "archive":
                print(json.dumps({"mission_id": await seed_archive(session, args.count)}))
            elif args.command == "sample":
                await seed_sample(args.zip)
                print(json.dumps({"key": SAMPLE_KEY}))
            elif args.command == "all":
                site_id = await seed_site(session)
                archive_id = await seed_archive(session, 50000)
                demo_id = await seed_mission(
                    session, os.path.join(OUT_DIR, "full.zip"), "demo", "full.zip"
                )
                await seed_sample(os.path.join(OUT_DIR, "sample.zip"))
                print(json.dumps({"site_id": site_id, "archive_id": archive_id, "demo_id": demo_id}))
    finally:
        await postgres.dispose()


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("site")
    mission = sub.add_parser("mission")
    mission.add_argument("--zip", required=True)
    mission.add_argument("--kind", default="demo")
    archive = sub.add_parser("archive")
    archive.add_argument("--count", type=int, default=50000)
    sample = sub.add_parser("sample")
    sample.add_argument("--zip", required=True)
    sub.add_parser("all")
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
