"""Solar Inspection HTTP service: visibility, GeoJSON reads, upload, media keys.

The API validates, stores and queues. Image work belongs to the solar worker.
This module does not import OpenCV, pyproj or rasterio.
"""

from __future__ import annotations

import io
import json
import logging
import time
import uuid
import zipfile
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from fastapi import UploadFile
from karan_sso import SsoIdentity
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.routes.services import service_switches
from app.api.routes.settings import settings_service
from app.config import solar_settings
from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.db.garage import delete_object, delete_prefix, garage_client, put_object

logger = logging.getLogger(__name__)

PROJECT = "solar"
UPLOAD_CHUNK = 1 << 16
SAMPLE_KEY = "studio/solar/sample/mission.zip"
SEARCH_LIMIT_DEFAULT = 500
SEARCH_LIMIT_MAX = 2000
RADIUS_MAX_M = 5000
MEDIA_KINDS = ("rgb", "thermal", "fused")
KIND_COLUMN = {"rgb": "rgb_key", "thermal": "thermal_key", "fused": "fused_key"}

SEARCH_BBOX_SQL = """
WITH area AS (
    SELECT gis.ST_MakeEnvelope(
        CAST(:min_lon AS float8), CAST(:min_lat AS float8),
        CAST(:max_lon AS float8), CAST(:max_lat AS float8), 4326
    ) AS g
)
SELECT f.id, f.seq, f.captured_at, f.agl_m, gis.ST_AsGeoJSON(f.pt, 7) AS geojson
FROM studio.solar_frames f, area
WHERE f.mission_id = CAST(:mission_id AS uuid)
  AND gis.ST_Intersects(f.footprint, area.g)
ORDER BY f.seq
LIMIT CAST(:limit AS integer)
"""

SEARCH_NEAR_SQL = """
SELECT f.id, f.seq, f.captured_at, f.agl_m, gis.ST_AsGeoJSON(f.pt, 7) AS geojson
FROM studio.solar_frames f
WHERE f.mission_id = CAST(:mission_id AS uuid)
  AND gis.ST_DWithin(
        f.pt::gis.geography,
        CAST(gis.ST_SetSRID(gis.ST_MakePoint(CAST(:lon AS float8), CAST(:lat AS float8)), 4326) AS gis.geography),
        CAST(:radius_m AS float8)
      )
ORDER BY f.seq
LIMIT CAST(:limit AS integer)
"""


def _now() -> datetime:
    return datetime.now(UTC)


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        return value.isoformat()
    return str(value)


def _json(value: Any) -> Any:
    if value is None:
        return {}
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return {}
    return value


def _geom(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        return json.loads(raw)
    return None


def _feature(geometry: dict[str, Any] | None, properties: dict[str, Any], fid: Any = None) -> dict[str, Any]:
    feature: dict[str, Any] = {"type": "Feature", "geometry": geometry, "properties": properties}
    if fid is not None:
        feature["id"] = fid
    return feature


def _collection(features: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    body: dict[str, Any] = {"type": "FeatureCollection", "features": features}
    body.update(extra)
    return body


def utm_zone(epsg: int) -> str:
    if 32601 <= epsg <= 32660:
        return f"{epsg - 32600}N"
    if 32701 <= epsg <= 32760:
        return f"{epsg - 32700}S"
    return str(epsg)


def parse_bbox(raw: str) -> tuple[float, float, float, float]:
    parts = [p.strip() for p in (raw or "").split(",")]
    if len(parts) != 4:
        raise ValidationError("bbox must be minLon,minLat,maxLon,maxLat.")
    try:
        min_lon, min_lat, max_lon, max_lat = (float(p) for p in parts)
    except ValueError as exc:
        raise ValidationError("bbox values must be numbers.") from exc
    _check_lon_lat(min_lon, min_lat)
    _check_lon_lat(max_lon, max_lat)
    if min_lon >= max_lon or min_lat >= max_lat:
        raise ValidationError("bbox is inverted or swapped: min must be less than max.")
    return min_lon, min_lat, max_lon, max_lat


def parse_near(raw: str) -> tuple[float, float]:
    parts = [p.strip() for p in (raw or "").split(",")]
    if len(parts) != 2:
        raise ValidationError("near must be lon,lat.")
    try:
        lon, lat = (float(p) for p in parts)
    except ValueError as exc:
        raise ValidationError("near values must be numbers.") from exc
    _check_lon_lat(lon, lat)
    return lon, lat


def parse_limit(limit: int | None) -> int:
    value = SEARCH_LIMIT_DEFAULT if limit is None else int(limit)
    if value < 1 or value > SEARCH_LIMIT_MAX:
        raise ValidationError(f"limit must be between 1 and {SEARCH_LIMIT_MAX}.")
    return value


def parse_radius(radius_m: float | None) -> float:
    if radius_m is None:
        raise ValidationError("radius_m is required with near.")
    value = float(radius_m)
    if value <= 0 or value > RADIUS_MAX_M:
        raise ValidationError(f"radius_m must be greater than 0 and at most {RADIUS_MAX_M}.")
    return value


def _check_lon_lat(lon: float, lat: float) -> None:
    if not -180 <= lon <= 180:
        raise ValidationError("Longitude must be between -180 and 180.")
    if not -90 <= lat <= 90:
        raise ValidationError("Latitude must be between -90 and 90.")


def _expired(row: dict[str, Any]) -> bool:
    expires = row.get("expires_at")
    if expires is None:
        return False
    if isinstance(expires, str):
        try:
            expires = datetime.fromisoformat(expires)
        except ValueError:
            return False
    if isinstance(expires, datetime):
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=UTC)
        return expires <= _now()
    return False


def is_visible(row: dict[str, Any] | None, identity: SsoIdentity | None) -> bool:
    if row is None:
        return False
    kind = row.get("kind")
    if kind in ("demo", "archive"):
        return True
    if kind == "upload" and identity is not None and row.get("owner_id") == identity.user_id:
        return not _expired(row)
    return False


def mission_view(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(row["id"]),
        "site_id": str(row["site_id"]),
        "kind": row["kind"],
        "name": row["name"],
        "status": row["status"],
        "stage": row["stage"],
        "progress": int(row["progress"] or 0),
        "error": row.get("error"),
        "model": _json(row.get("model")),
        "stats": _json(row.get("stats")),
        "timings": _json(row.get("timings")),
        "flown_at": _iso(row.get("flown_at")),
        "created_at": _iso(row.get("created_at")),
        "expires_at": _iso(row.get("expires_at")),
    }


def _limits() -> dict[str, Any]:
    return {
        "upload_max_mb": solar_settings.SOLAR_UPLOAD_MAX_MB,
        "uploads_per_day": solar_settings.SOLAR_UPLOADS_PER_DAY,
        "upload_ttl_hours": solar_settings.SOLAR_UPLOAD_TTL_HOURS,
        "delta_t_min": solar_settings.SOLAR_DELTA_T_MIN,
        "delta_t_high": solar_settings.SOLAR_DELTA_T_HIGH,
    }


async def _model_health() -> tuple[bool, str]:
    """Read vision status from the gateway /health body. Ignore the HTTP status."""
    url = (solar_settings.SOLAR_GATEWAY_URL or "").strip().rstrip("/")
    if not url:
        return False, "off"
    try:
        async with httpx.AsyncClient(timeout=5, follow_redirects=False) as client:
            response = await client.get(f"{url}/health")
            body = response.json()
    except (httpx.HTTPError, ValueError):
        return False, "offline"
    if not isinstance(body, dict):
        return False, "offline"
    vision = body.get("vision")
    if isinstance(vision, dict):
        status = str(vision.get("status") or "offline")
        return status == "ok", status
    if isinstance(vision, str) and vision.strip():
        return False, vision.strip()
    return False, "offline"


async def status(session: AsyncSession, identity: SsoIdentity | None) -> dict[str, Any]:
    enabled = await service_switches.is_enabled(session, PROJECT)
    model_online, model_status = await _model_health()
    queue_length = 0
    busy = False
    if isinstance(session, AsyncSession):
        queue_length = int(
            await session.scalar(
                text("SELECT count(*) FROM studio.solar_missions WHERE status = 'queued'")
            )
            or 0
        )
        if identity is not None:
            busy = bool(
                await session.scalar(
                    text(
                        """
                        SELECT 1 FROM studio.solar_missions
                        WHERE owner_id = :owner AND kind = 'upload'
                          AND status IN ('queued', 'running')
                        LIMIT 1
                        """
                    ),
                    {"owner": identity.user_id},
                )
            )
    can_upload = bool(enabled and identity is not None and not busy)
    return {
        "enabled": enabled,
        "signed_in": identity is not None,
        "model_online": model_online,
        "model_status": model_status,
        "queue_length": queue_length,
        "can_upload": can_upload,
        "limits": _limits(),
    }


async def get_site(session: AsyncSession, slug: str) -> dict[str, Any]:
    row = (
        await session.execute(
            text(
                """
                SELECT slug, name, epsg, simulated, gis.ST_AsGeoJSON(boundary, 7) AS geojson
                FROM studio.solar_sites
                WHERE slug = :slug
                """
            ),
            {"slug": slug},
        )
    ).mappings().first()
    if row is None:
        raise NotFoundError("That site is not available")
    return {
        "slug": row["slug"],
        "name": row["name"],
        "epsg": int(row["epsg"]),
        "utm_zone": utm_zone(int(row["epsg"])),
        "simulated": bool(row["simulated"]),
        "boundary": _geom(row["geojson"]),
    }


async def site_modules(session: AsyncSession, slug: str) -> dict[str, Any]:
    site = (
        await session.execute(
            text("SELECT id FROM studio.solar_sites WHERE slug = :slug"),
            {"slug": slug},
        )
    ).mappings().first()
    if site is None:
        raise NotFoundError("That site is not available")
    rows = (
        await session.execute(
            text(
                """
                SELECT id, row_no, col_no, label, gis.ST_AsGeoJSON(geom, 7) AS geojson
                FROM studio.solar_modules
                WHERE site_id = CAST(:site_id AS uuid)
                ORDER BY row_no, col_no
                """
            ),
            {"site_id": str(site["id"])},
        )
    ).mappings().all()
    features = [
        _feature(
            _geom(row["geojson"]),
            {"id": int(row["id"]), "row_no": int(row["row_no"]), "col_no": int(row["col_no"]), "label": row["label"]},
            fid=int(row["id"]),
        )
        for row in rows
    ]
    return _collection(features)


async def _mission_row(session: AsyncSession, mission_id: uuid.UUID) -> dict[str, Any] | None:
    row = (
        await session.execute(
            text(
                """
                SELECT id, site_id, owner_id, kind, name, status, stage, progress, error,
                       model, stats, timings, flown_at, created_at, expires_at, input_key
                FROM studio.solar_missions
                WHERE id = CAST(:id AS uuid)
                """
            ),
            {"id": str(mission_id)},
        )
    ).mappings().first()
    return dict(row) if row is not None else None


async def require_visible(
    session: AsyncSession, mission_id: uuid.UUID, identity: SsoIdentity | None
) -> dict[str, Any]:
    row = await _mission_row(session, mission_id)
    if not is_visible(row, identity):
        raise NotFoundError("That mission is not available")
    assert row is not None
    return row


async def list_missions(session: AsyncSession, identity: SsoIdentity | None) -> list[dict[str, Any]]:
    owner = identity.user_id if identity is not None else None
    rows = (
        await session.execute(
            text(
                """
                SELECT id, site_id, owner_id, kind, name, status, stage, progress, error,
                       model, stats, timings, flown_at, created_at, expires_at
                FROM studio.solar_missions
                WHERE kind IN ('demo', 'archive')
                   OR (
                        CAST(:owner AS text) IS NOT NULL
                        AND owner_id = CAST(:owner AS text)
                        AND kind = 'upload'
                        AND (expires_at IS NULL OR expires_at > now())
                      )
                ORDER BY created_at DESC
                """
            ),
            {"owner": owner},
        )
    ).mappings().all()
    return [mission_view(dict(row)) for row in rows]


async def get_mission(
    session: AsyncSession, mission_id: uuid.UUID, identity: SsoIdentity | None
) -> dict[str, Any]:
    return mission_view(await require_visible(session, mission_id, identity))


async def mission_frames(
    session: AsyncSession, mission_id: uuid.UUID, identity: SsoIdentity | None
) -> dict[str, Any]:
    await require_visible(session, mission_id, identity)
    rows = (
        await session.execute(
            text(
                """
                SELECT id, seq, captured_at, agl_m, roll_deg, pitch_deg, yaw_deg,
                       gsd_thermal_cm, gsd_rgb_cm, fix_quality, pair_dt_ms, alignment,
                       gis.ST_AsGeoJSON(footprint, 7) AS geojson
                FROM studio.solar_frames
                WHERE mission_id = CAST(:mission_id AS uuid)
                ORDER BY seq
                """
            ),
            {"mission_id": str(mission_id)},
        )
    ).mappings().all()
    features = [
        _feature(
            _geom(row["geojson"]),
            {
                "id": str(row["id"]),
                "seq": int(row["seq"]),
                "captured_at": _iso(row["captured_at"]),
                "agl_m": row["agl_m"],
                "roll_deg": row["roll_deg"],
                "pitch_deg": row["pitch_deg"],
                "yaw_deg": row["yaw_deg"],
                "gsd_thermal_cm": row["gsd_thermal_cm"],
                "gsd_rgb_cm": row["gsd_rgb_cm"],
                "fix_quality": row["fix_quality"],
                "pair_dt_ms": row["pair_dt_ms"],
                "alignment": _json(row["alignment"]),
            },
            fid=str(row["id"]),
        )
        for row in rows
    ]
    return _collection(features)


async def mission_defects(
    session: AsyncSession,
    mission_id: uuid.UUID,
    identity: SsoIdentity | None,
    severity: str | None,
    label: str | None,
) -> dict[str, Any]:
    await require_visible(session, mission_id, identity)
    if severity is not None and severity not in ("low", "medium", "high"):
        raise ValidationError("severity must be low, medium or high.")
    rows = (
        await session.execute(
            text(
                """
                SELECT d.id, d.module_id, d.frame_id, d.label, d.confidence, d.probs,
                       d.severity, d.delta_t_c, d.t_max_c, d.t_ref_c, d.frames_seen,
                       m.label AS module_label, m.row_no, m.col_no,
                       gis.ST_AsGeoJSON(m.geom, 7) AS geojson
                FROM studio.solar_defects d
                JOIN studio.solar_modules m ON m.id = d.module_id
                WHERE d.mission_id = CAST(:mission_id AS uuid)
                  AND (CAST(:severity AS text) IS NULL OR d.severity = CAST(:severity AS text))
                  AND (CAST(:label AS text) IS NULL OR d.label = CAST(:label AS text))
                ORDER BY d.severity DESC, d.delta_t_c DESC
                """
            ),
            {"mission_id": str(mission_id), "severity": severity, "label": label},
        )
    ).mappings().all()
    features = [
        _feature(
            _geom(row["geojson"]),
            {
                "id": int(row["id"]),
                "module_id": int(row["module_id"]),
                "frame_id": str(row["frame_id"]),
                "module_label": row["module_label"],
                "row_no": int(row["row_no"]),
                "col_no": int(row["col_no"]),
                "label": row["label"],
                "confidence": row["confidence"],
                "probs": _json(row["probs"]),
                "severity": row["severity"],
                "delta_t_c": row["delta_t_c"],
                "t_max_c": row["t_max_c"],
                "t_ref_c": row["t_ref_c"],
                "frames_seen": int(row["frames_seen"] or 1),
            },
            fid=int(row["id"]),
        )
        for row in rows
    ]
    return _collection(features)


def _search_features(rows: list[Any]) -> list[dict[str, Any]]:
    return [
        _feature(
            _geom(row["geojson"]),
            {
                "id": str(row["id"]),
                "seq": int(row["seq"]),
                "captured_at": _iso(row["captured_at"]),
                "agl_m": row["agl_m"],
            },
            fid=str(row["id"]),
        )
        for row in rows
    ]


async def search_frames(
    session: AsyncSession,
    identity: SsoIdentity | None,
    mission_id: uuid.UUID,
    bbox: str | None,
    near: str | None,
    radius_m: float | None,
    limit: int | None,
) -> dict[str, Any]:
    if bool(bbox) == bool(near):
        raise ValidationError("Send either bbox or near, not both.")
    cap = parse_limit(limit)
    fetch = cap + 1
    params: dict[str, Any] = {"mission_id": str(mission_id), "limit": fetch}
    if bbox:
        min_lon, min_lat, max_lon, max_lat = parse_bbox(bbox)
        sql = SEARCH_BBOX_SQL
        params.update(min_lon=min_lon, min_lat=min_lat, max_lon=max_lon, max_lat=max_lat)
    else:
        lon, lat = parse_near(near or "")
        sql = SEARCH_NEAR_SQL
        params.update(lon=lon, lat=lat, radius_m=parse_radius(radius_m))
    await require_visible(session, mission_id, identity)
    started = time.perf_counter()
    rows = (await session.execute(text(sql), params)).mappings().all()
    query_ms = round((time.perf_counter() - started) * 1000, 3)
    truncated = len(rows) > cap
    rows = rows[:cap]
    features = _search_features(rows)
    return _collection(features, count=len(features), truncated=truncated, query_ms=query_ms)


def _plan_nodes(plan: Any) -> list[str]:
    names: list[str] = []

    def walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        kind = node.get("Node Type")
        if isinstance(kind, str):
            names.append(kind)
        for child in node.get("Plans") or []:
            walk(child)

    if isinstance(plan, list) and plan:
        walk(plan[0].get("Plan") if isinstance(plan[0], dict) else None)
    elif isinstance(plan, dict):
        walk(plan.get("Plan", plan))
    return names


def _plan_time(plan: Any) -> float | None:
    if isinstance(plan, list) and plan and isinstance(plan[0], dict):
        value = plan[0].get("Execution Time")
        return float(value) if value is not None else None
    if isinstance(plan, dict) and plan.get("Execution Time") is not None:
        return float(plan["Execution Time"])
    return None


async def _explain_once(session: AsyncSession, sql: str, params: dict[str, Any]) -> dict[str, Any]:
    raw = await session.scalar(text("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + sql), params)
    plan = _json(raw) if not isinstance(raw, (dict, list)) else raw
    if isinstance(raw, str):
        plan = json.loads(raw)
    return {"execution_ms": _plan_time(plan), "node_types": _plan_nodes(plan)}


async def explain_search(session: AsyncSession, mission_id: uuid.UUID, bbox: str) -> dict[str, Any]:
    min_lon, min_lat, max_lon, max_lat = parse_bbox(bbox)
    row = await _mission_row(session, mission_id)
    if row is None or row.get("kind") != "archive":
        raise NotFoundError("That mission is not available")
    params = {
        "mission_id": str(mission_id),
        "min_lon": min_lon,
        "min_lat": min_lat,
        "max_lon": max_lon,
        "max_lat": max_lat,
        "limit": SEARCH_LIMIT_DEFAULT,
    }
    await session.execute(text("SET LOCAL statement_timeout = '3s'"))
    indexed = await _explain_once(session, SEARCH_BBOX_SQL, params)
    await session.execute(text("SET LOCAL enable_indexscan = off"))
    await session.execute(text("SET LOCAL enable_bitmapscan = off"))
    await session.execute(text("SET LOCAL enable_indexonlyscan = off"))
    without_index = await _explain_once(session, SEARCH_BBOX_SQL, params)
    return {"indexed": indexed, "without_index": without_index}


async def frame_media_key(
    session: AsyncSession, frame_id: uuid.UUID, kind: str, identity: SsoIdentity | None
) -> str:
    if kind not in MEDIA_KINDS:
        raise NotFoundError("That image is not available")
    column = KIND_COLUMN[kind]
    row = (
        await session.execute(
            text(
                f"""
                SELECT f.{column} AS object_key, m.id, m.owner_id, m.kind, m.expires_at
                FROM studio.solar_frames f
                JOIN studio.solar_missions m ON m.id = f.mission_id
                WHERE f.id = CAST(:id AS uuid)
                """
            ),
            {"id": str(frame_id)},
        )
    ).mappings().first()
    if row is None or not is_visible(dict(row), identity) or not row["object_key"]:
        raise NotFoundError("That image is not available")
    return str(row["object_key"])


async def defect_media_key(
    session: AsyncSession, defect_id: int, identity: SsoIdentity | None
) -> str:
    row = (
        await session.execute(
            text(
                """
                SELECT d.crop_key AS object_key, m.id, m.owner_id, m.kind, m.expires_at
                FROM studio.solar_defects d
                JOIN studio.solar_missions m ON m.id = d.mission_id
                WHERE d.id = CAST(:id AS bigint)
                """
            ),
            {"id": defect_id},
        )
    ).mappings().first()
    if row is None or not is_visible(dict(row), identity) or not row["object_key"]:
        raise NotFoundError("That image is not available")
    return str(row["object_key"])


async def _read_upload(file: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    size = 0
    while True:
        chunk = await file.read(UPLOAD_CHUNK)
        if not chunk:
            break
        size += len(chunk)
        if size > max_bytes:
            raise ValidationError(f"That file is larger than {max_bytes // (1024 * 1024)} MB.")
        chunks.append(chunk)
    if size == 0:
        raise ValidationError("That file is empty.")
    return b"".join(chunks)


def _fallback_validate_mission_zip(data: bytes) -> dict[str, Any]:
    """ZIP signature, mission.json parse. Site existence is checked against the database."""
    if len(data) < 4 or data[:2] != b"PK":
        raise ValidationError("That file is not a ZIP.")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            try:
                raw = archive.read("mission.json")
            except KeyError as exc:
                raise ValidationError("The ZIP is missing mission.json.") from exc
    except zipfile.BadZipFile as exc:
        raise ValidationError("That file is not a ZIP.") from exc
    try:
        mission = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValidationError("mission.json is not valid JSON.") from exc
    if not isinstance(mission, dict):
        raise ValidationError("mission.json must be an object.")
    site = mission.get("site")
    if not isinstance(site, str) or not site.strip():
        raise ValidationError("mission.json must name a site.")
    return mission


def validate_upload_bytes(data: bytes) -> dict[str, Any]:
    """Validate the ZIP and return mission.json. Package errors become 422s."""
    try:
        from app.services.solar.package import PackageError, validate_mission_zip
    except ImportError:
        return _fallback_validate_mission_zip(data)
    try:
        result = validate_mission_zip(data, max_bytes=solar_settings.SOLAR_UPLOAD_MAX_MB * 1024 * 1024)
    except PackageError as exc:
        raise ValidationError(str(exc)) from exc
    mission = result.get("mission") if isinstance(result, dict) else None
    if isinstance(mission, dict):
        return mission
    return _fallback_validate_mission_zip(data)


async def _known_site(session: AsyncSession, slug: str) -> dict[str, Any]:
    row = (
        await session.execute(
            text("SELECT id, slug, name FROM studio.solar_sites WHERE slug = :slug"),
            {"slug": slug},
        )
    ).mappings().first()
    if row is None:
        raise ValidationError("mission.json names a site that is not available.")
    return dict(row)


def _parse_flown_at(mission: dict[str, Any]) -> datetime | None:
    raw = mission.get("flown_at")
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        value = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value


async def upload(session: AsyncSession, identity: SsoIdentity, file: UploadFile) -> dict[str, Any]:
    await service_switches.assert_open(session, PROJECT)
    data = await _read_upload(file, solar_settings.SOLAR_UPLOAD_MAX_MB * 1024 * 1024)
    mission_meta = validate_upload_bytes(data)
    site = await _known_site(session, str(mission_meta["site"]).strip())
    busy = await session.scalar(
        text(
            """
            SELECT 1 FROM studio.solar_missions
            WHERE owner_id = :owner AND kind = 'upload'
              AND status IN ('queued', 'running')
            LIMIT 1
            """
        ),
        {"owner": identity.user_id},
    )
    if busy:
        raise ConflictError("Wait for the current mission to finish first.")
    subject = f"u:{identity.user_id}"
    await settings_service.take_daily(session, PROJECT, subject, solar_settings.SOLAR_UPLOADS_PER_DAY)

    mission_id = uuid.uuid4()
    key = f"studio/solar/{mission_id}/input/mission.zip"
    filename = (file.filename or "mission.zip").rsplit("/", 1)[-1][:200] or "mission.zip"
    flown_at = _parse_flown_at(mission_meta)
    expires_at = _now() + timedelta(hours=solar_settings.SOLAR_UPLOAD_TTL_HOURS)

    async with garage_client() as client:
        await put_object(client, key, data, "application/zip")
    try:
        await session.execute(
            text(
                """
                INSERT INTO studio.solar_missions (
                    id, site_id, owner_id, kind, name, status, stage, progress,
                    input_key, input_bytes, flown_at, expires_at
                ) VALUES (
                    CAST(:id AS uuid), CAST(:site_id AS uuid), :owner_id, 'upload', :name,
                    'queued', 'queued', 0, :input_key, :input_bytes,
                    CAST(:flown_at AS timestamptz), CAST(:expires_at AS timestamptz)
                )
                """
            ),
            {
                "id": str(mission_id),
                "site_id": str(site["id"]),
                "owner_id": identity.user_id,
                "name": filename,
                "input_key": key,
                "input_bytes": len(data),
                "flown_at": flown_at.isoformat() if flown_at else None,
                "expires_at": expires_at.isoformat(),
            },
        )
        await session.commit()
    except Exception:
        await session.rollback()
        async with garage_client() as client:
            await delete_object(client, key)
        await settings_service.give_back(session, PROJECT, subject)
        raise

    row = await _mission_row(session, mission_id)
    if row is None:
        raise NotFoundError("That mission is not available")
    return mission_view(row)


async def delete_mission(session: AsyncSession, mission_id: uuid.UUID, identity: SsoIdentity) -> None:
    row = await _mission_row(session, mission_id)
    if row is None or row.get("kind") != "upload" or row.get("owner_id") != identity.user_id:
        raise NotFoundError("That mission is not available")
    prefix = f"studio/solar/{mission_id}/"
    async with garage_client() as client:
        await delete_prefix(client, prefix)
    await session.execute(
        text("DELETE FROM studio.solar_missions WHERE id = CAST(:id AS uuid)"),
        {"id": str(mission_id)},
    )
    await session.commit()
