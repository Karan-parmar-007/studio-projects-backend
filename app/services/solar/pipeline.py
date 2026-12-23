"""Process one mission ZIP: sync, align, measure, classify, store."""

from __future__ import annotations

import base64
import csv
import io
import json
import logging
import time
import uuid
import zipfile
from datetime import UTC, datetime

import cv2
import httpx
import numpy as np
from sqlalchemy import text

from app.config import auth_settings, solar_settings
from app.db.garage import put_object
from app.services.solar.geometry import (
    apply_h,
    gsd_m,
    ground_to_image,
    height_above_ground,
    image_to_ground,
    lonlat_to_utm,
    thermal_to_rgb,
    utm_to_lonlat,
)
from app.services.solar.imaging import crop_module, measure_crop, module_inside, refine_to_layout
from app.services.solar.package import PackageError, validate_mission_zip
from app.services.solar.rules import best_label, is_fault, severity_for
from app.services.solar.sync import SyncError, pair_events, sample_pose

logger = logging.getLogger(__name__)

SITE_EPSG = {"bhadla-sim": 32642}


class MissionFileError(ValueError):
    pass


def _read_csv(archive: zipfile.ZipFile, name: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8"))))


def _decode_rgb(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise MissionFileError("An RGB image could not be read.")
    return image


def _decode_thermal(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint16 or image.ndim != 2:
        raise MissionFileError(
            "Thermal images must be 16-bit radiometric. A coloured thermal JPG has no temperatures in it."
        )
    return image


def _jpeg(image: np.ndarray, quality: int = 85) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Could not encode a preview")
    return encoded.tobytes()


def _png(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Could not encode a preview")
    return encoded.tobytes()


def _colour_thermal(thermal_c: np.ndarray, low: float, high: float) -> np.ndarray:
    span = max(high - low, 1e-3)
    scaled = np.clip((thermal_c - low) / span, 0, 1)
    gray = (scaled * 255).astype(np.uint8)
    return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)


async def _progress(session, mission_id, stage: str, progress: int) -> None:
    await session.execute(
        text(
            "UPDATE studio.solar_missions SET stage = :stage, progress = :progress, updated_at = now() "
            "WHERE id = CAST(:id AS uuid)"
        ),
        {"stage": stage, "progress": progress, "id": str(mission_id)},
    )
    await session.commit()


def _probs_dict(result: dict | None, labels: list[str]) -> dict[str, float] | None:
    if not result:
        return None
    raw = result.get("probs")
    if isinstance(raw, dict):
        return {str(name): float(score) for name, score in raw.items()}
    if isinstance(raw, list):
        names = result.get("labels") or labels
        return {str(names[i]): float(raw[i]) for i in range(min(len(names), len(raw)))}
    return None


def _classify(crops: list[np.ndarray]) -> tuple[list[dict] | None, dict, list[str]]:
    from app.services.solar.rules import LABELS

    url = (solar_settings.SOLAR_GATEWAY_URL or "").strip().rstrip("/")
    if not url or not crops:
        return None, {"status": "offline"}, list(LABELS)
    raw = np.stack(crops).astype("<u2").tobytes()
    payload = {
        "dtype": "uint16",
        "height": 40,
        "width": 24,
        "count": len(crops),
        "data": base64.b64encode(raw).decode("ascii"),
    }
    headers = {}
    token = auth_settings.FLOW_TOKEN.strip()
    if token:
        headers["X-Flow-Token"] = token
    last_error = None
    for _attempt in range(2):
        try:
            response = httpx.post(f"{url}/vision/classify", json=payload, headers=headers, timeout=30)
            if response.status_code == 200:
                body = response.json()
                labels = list(body.get("labels") or LABELS)
                return body.get("results") or [], {
                    "status": "ok",
                    "name": body.get("model"),
                    "sha": body.get("sha"),
                }, labels
            last_error = f"status {response.status_code}"
        except httpx.HTTPError as exc:
            last_error = type(exc).__name__
            if isinstance(exc, httpx.ConnectError):
                break
    logger.info("solar model offline: %s", last_error)
    return None, {"status": "offline"}, list(LABELS)


async def run_mission(session_factory, garage, mission_id: uuid.UUID) -> None:
    started = time.perf_counter()
    timings: dict[str, int] = {}

    async with session_factory() as session:
        row = (
            await session.execute(
                text(
                    "SELECT m.id, m.input_key, m.site_id, s.slug, s.epsg "
                    "FROM studio.solar_missions m JOIN studio.solar_sites s ON s.id = m.site_id "
                    "WHERE m.id = CAST(:id AS uuid)"
                ),
                {"id": str(mission_id)},
            )
        ).mappings().first()
        if row is None or not row["input_key"]:
            raise MissionFileError("The mission file is missing.")
        modules = (
            await session.execute(
                text(
                    "SELECT id, row_no, col_no, label, gis.ST_AsGeoJSON(geom) AS geojson "
                    "FROM studio.solar_modules WHERE site_id = CAST(:site AS uuid) ORDER BY row_no, col_no"
                ),
                {"site": str(row["site_id"])},
            )
        ).mappings().all()
        await _progress(session, mission_id, "read", 5)

    mark = time.perf_counter()
    from app.db.garage import download_to_file
    import tempfile
    import os

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "mission.zip")
        await download_to_file(garage, row["input_key"], path)
        with open(path, "rb") as handle:
            blob = handle.read()
        try:
            validate_mission_zip(blob, max_bytes=solar_settings.SOLAR_UPLOAD_MAX_MB * 1024 * 1024)
        except PackageError as exc:
            raise MissionFileError(str(exc)) from exc

        with zipfile.ZipFile(path) as archive:
            camera = json.loads(archive.read("camera.json"))
            events = _read_csv(archive, "events.csv")
            track = _read_csv(archive, "ppk_track.csv")
            attitude = _read_csv(archive, "attitude.csv")
            ranges = _read_csv(archive, "lrf.csv")
            rgb_bytes = {name: archive.read(name) for name in archive.namelist() if name.startswith("rgb/")}
            thermal_bytes = {name: archive.read(name) for name in archive.namelist() if name.startswith("thermal/")}
    timings["read"] = int((time.perf_counter() - mark) * 1000)

    mark = time.perf_counter()
    try:
        pairs, unpaired = pair_events(events)
    except SyncError as exc:
        raise MissionFileError(str(exc)) from exc
    if not pairs:
        raise MissionFileError("No RGB and thermal exposures were close enough in time to pair.")
    timings["sync"] = int((time.perf_counter() - mark) * 1000)

    epsg = int(row["epsg"])
    module_rows = []
    for module in modules:
        geom = json.loads(module["geojson"])
        ring = geom["coordinates"][0][:-1]
        corners = np.array([lonlat_to_utm(epsg, lon, lat) for lon, lat in ring], dtype=np.float64)
        module_rows.append({**dict(module), "corners": corners})
    polygons = [item["corners"] for item in module_rows]

    async with session_factory() as session:
        await _progress(session, mission_id, "sync", 10)

    mark = time.perf_counter()
    frames = []
    thermal_c_values = []
    for pair in pairs:
        rgb = _decode_rgb(rgb_bytes[pair.rgb_file])
        thermal = _decode_thermal(thermal_bytes[pair.thermal_file])
        try:
            rgb_pose = sample_pose(pair.rgb_time, track, attitude, ranges, epsg)
            thermal_pose = sample_pose(pair.thermal_time, track, attitude, ranges, epsg)
        except SyncError as exc:
            raise MissionFileError(str(exc)) from exc
        rgb_h = height_above_ground(rgb_pose["range_m"], rgb_pose["yaw_deg"], rgb_pose["roll_deg"], rgb_pose["pitch_deg"])
        thermal_h = height_above_ground(
            thermal_pose["range_m"], thermal_pose["yaw_deg"], thermal_pose["roll_deg"], thermal_pose["pitch_deg"]
        )
        g_rgb = image_to_ground(
            ground_to_image(
                camera["rgb"],
                (rgb_pose["east"], rgb_pose["north"], rgb_h),
                rgb_pose["yaw_deg"],
                rgb_pose["roll_deg"],
                rgb_pose["pitch_deg"],
            )
        )
        g_thermal = image_to_ground(
            ground_to_image(
                camera["thermal"],
                (thermal_pose["east"], thermal_pose["north"], thermal_h),
                thermal_pose["yaw_deg"],
                thermal_pose["roll_deg"],
                thermal_pose["pitch_deg"],
            )
        )
        pitch_px = 1.08 / max(gsd_m(thermal_h, camera["thermal"]["fx"]), 1e-6)
        g_thermal, align_t = refine_to_layout(thermal, g_thermal, polygons, pitch_px, rgb=False)
        rgb_pitch = 1.08 / max(gsd_m(rgb_h, camera["rgb"]["fx"]), 1e-6)
        g_rgb, align_r = refine_to_layout(rgb, g_rgb, polygons, rgb_pitch, rgb=True)
        scale = float(camera["thermal"].get("scale", 0.01))
        offset = float(camera["thermal"].get("offset_c", -273.15))
        thermal_c = thermal.astype(np.float32) * scale + offset
        thermal_c_values.append(thermal_c)
        frames.append(
            {
                "pair": pair,
                "rgb": rgb,
                "thermal": thermal,
                "thermal_c": thermal_c,
                "g_rgb": g_rgb,
                "g_thermal": g_thermal,
                "rgb_pose": rgb_pose,
                "thermal_pose": thermal_pose,
                "rgb_h": rgb_h,
                "thermal_h": thermal_h,
                "align": {"thermal": align_t, "rgb": align_r},
            }
        )
    timings["align"] = int((time.perf_counter() - mark) * 1000)

    # Rejected frames take the median warp of the frames that locked on.
    for sensor, key in (("thermal", "g_thermal"), ("rgb", "g_rgb")):
        warps = [
            np.asarray(frame["align"][sensor]["warp"], dtype=np.float64)
            for frame in frames
            if frame["align"][sensor].get("warp")
        ]
        if not warps:
            continue
        median = np.median(np.stack(warps), axis=0)
        for frame in frames:
            if frame["align"][sensor]["method"] == "pose_only":
                frame[key] = frame[key] @ np.linalg.inv(median)
                frame["align"][sensor]["method"] = "mission_median"

    async with session_factory() as session:
        await _progress(session, mission_id, "align", 45)

    mark = time.perf_counter()
    observations: dict[int, list[dict]] = {}
    for frame in frames:
        measured = []
        for module in module_rows:
            if not module_inside(frame["g_thermal"], module["corners"], frame["thermal"].shape[1], frame["thermal"].shape[0]):
                continue
            crop_u16 = crop_module(frame["thermal"], frame["g_thermal"], module["corners"])
            crop_c = crop_u16 * float(camera["thermal"].get("scale", 0.01)) + float(
                camera["thermal"].get("offset_c", -273.15)
            )
            t_max, t_median = measure_crop(crop_c)
            measured.append({"module": module, "crop": crop_u16, "t_max": t_max, "t_median": t_median})
        by_row: dict[int, list[float]] = {}
        for item in measured:
            by_row.setdefault(int(item["module"]["row_no"]), []).append(item["t_median"])
        frame_median = float(np.median([item["t_median"] for item in measured])) if measured else 0.0
        for item in measured:
            row_no = int(item["module"]["row_no"])
            peers = [
                other["t_median"]
                for other in measured
                if other is not item and int(other["module"]["row_no"]) == row_no
            ]
            t_ref = float(np.median(peers)) if len(peers) >= 5 else frame_median
            item["t_ref"] = t_ref
            item["delta_t"] = item["t_max"] - t_ref
            observations.setdefault(int(item["module"]["id"]), []).append({**item, "frame": frame})
        frame["measured"] = measured
    timings["measure"] = int((time.perf_counter() - mark) * 1000)

    async with session_factory() as session:
        await _progress(session, mission_id, "measure", 60)

    mark = time.perf_counter()
    model_info = {"status": "offline"}
    classified: dict[int, list[dict[str, float]]] = {}
    any_online = False
    label_order: list[str] = []
    for frame in frames:
        crops = [item["crop"] for item in frame["measured"]]
        results, info, labels = _classify(crops)
        if info.get("status") == "ok":
            any_online = True
            model_info = info
            label_order = labels
        for item, result in zip(frame["measured"], results or [None] * len(frame["measured"])):
            probs = _probs_dict(result, labels)
            if probs:
                classified.setdefault(int(item["module"]["id"]), []).append(probs)
    if not any_online:
        model_info = {"status": "offline"}
    timings["classify"] = int((time.perf_counter() - mark) * 1000)

    async with session_factory() as session:
        await _progress(session, mission_id, "classify", 80)

    mark = time.perf_counter()
    stacked = np.concatenate([values.ravel() for values in thermal_c_values]) if thermal_c_values else np.array([0.0])
    low = float(np.percentile(stacked, 1))
    high = float(np.percentile(stacked, 99))

    defects = []
    for module_id, seen in observations.items():
        best = max(seen, key=lambda item: item["delta_t"])
        probs = None
        rows = classified.get(module_id) or []
        if rows:
            names = label_order or list(rows[0].keys())
            probs = {
                name: float(np.mean([row.get(name, 0.0) for row in rows]))
                for name in names
            }
        if not is_fault(probs, best["delta_t"], solar_settings.SOLAR_DELTA_T_MIN):
            continue
        label, confidence = best_label(probs)
        defects.append(
            {
                "module_id": module_id,
                "frame": best["frame"],
                "label": label,
                "confidence": confidence,
                "probs": probs or {},
                "severity": severity_for(
                    best["delta_t"], solar_settings.SOLAR_DELTA_T_MIN, solar_settings.SOLAR_DELTA_T_HIGH
                ),
                "delta_t": best["delta_t"],
                "t_max": best["t_max"],
                "t_ref": best["t_ref"],
                "frames_seen": len(seen),
                "crop": best["crop"],
            }
        )

    prefix = f"studio/solar/{mission_id}/"
    fault_ids = {int(defect["module_id"]) for defect in defects}
    modules_by_id = {int(module["id"]): module for module in module_rows}
    frame_records = []
    for index, frame in enumerate(frames, start=1):
        seq = int(frame["pair"].seq)
        rgb_preview = frame["rgb"]
        if rgb_preview.shape[1] > 1600:
            scale = 1600 / rgb_preview.shape[1]
            rgb_preview = cv2.resize(rgb_preview, (1600, int(rgb_preview.shape[0] * scale)))
        thermal_png = _colour_thermal(frame["thermal_c"], low, high)
        h_tr = thermal_to_rgb(frame["g_thermal"], frame["g_rgb"])
        warped = cv2.warpPerspective(
            _colour_thermal(frame["thermal_c"], low, high),
            h_tr,
            (frame["rgb"].shape[1], frame["rgb"].shape[0]),
        )
        fused = cv2.addWeighted(frame["rgb"], 0.5, warped, 0.5, 0)
        ground_to_rgb = np.linalg.inv(frame["g_rgb"])
        for module_id in fault_ids:
            module = modules_by_id.get(module_id)
            if module is None:
                continue
            pixels = []
            visible = True
            for east, north in module["corners"]:
                point = ground_to_rgb @ np.array([east, north, 1.0])
                if abs(point[2]) < 1e-12:
                    visible = False
                    break
                pixels.append([point[0] / point[2], point[1] / point[2]])
            if not visible:
                continue
            poly = np.round(np.asarray(pixels)).astype(np.int32)
            if poly[:, 0].max() < 0 or poly[:, 1].max() < 0:
                continue
            if poly[:, 0].min() >= fused.shape[1] or poly[:, 1].min() >= fused.shape[0]:
                continue
            cv2.polylines(fused, [poly], isClosed=True, color=(0, 220, 255), thickness=3)
        if fused.shape[1] > 1600:
            scale = 1600 / fused.shape[1]
            fused = cv2.resize(fused, (1600, int(fused.shape[0] * scale)))
        rgb_key = f"{prefix}frames/{seq:04d}/rgb.jpg"
        thermal_key = f"{prefix}frames/{seq:04d}/thermal.png"
        fused_key = f"{prefix}frames/{seq:04d}/fused.jpg"
        await put_object(garage, rgb_key, _jpeg(rgb_preview), "image/jpeg")
        await put_object(garage, thermal_key, _png(thermal_png), "image/png")
        await put_object(garage, fused_key, _jpeg(fused), "image/jpeg")

        height, width = frame["thermal"].shape
        corners_px = [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)]
        ring = []
        for u, v in corners_px:
            east, north = apply_h(frame["g_thermal"], float(u), float(v))
            lon, lat = utm_to_lonlat(epsg, east, north)
            ring.append([lon, lat])
        ring.append(ring[0])
        lon, lat = utm_to_lonlat(epsg, frame["thermal_pose"]["east"], frame["thermal_pose"]["north"])
        frame_records.append(
            {
                "id": uuid.uuid4(),
                "seq": seq,
                "captured_at": datetime.fromtimestamp(frame["pair"].thermal_time, tz=UTC),
                "lon": lon,
                "lat": lat,
                "ring": ring,
                "agl_m": frame["thermal_h"],
                "roll": frame["thermal_pose"]["roll_deg"],
                "pitch": frame["thermal_pose"]["pitch_deg"],
                "yaw": frame["thermal_pose"]["yaw_deg"],
                "gsd_t": gsd_m(frame["thermal_h"], camera["thermal"]["fx"]) * 100.0,
                "gsd_r": gsd_m(frame["rgb_h"], camera["rgb"]["fx"]) * 100.0,
                "fix": frame["thermal_pose"]["fix_quality"],
                "pair_dt": frame["pair"].pair_dt_ms,
                "rgb_key": rgb_key,
                "thermal_key": thermal_key,
                "fused_key": fused_key,
                "alignment": {
                    "method": frame["align"]["thermal"]["method"],
                    "score": frame["align"]["thermal"]["score"],
                    "shift_px": frame["align"]["thermal"]["shift_px"],
                    "h_thermal_to_rgb": h_tr.reshape(-1).tolist(),
                },
            }
        )

    seq_to_frame = {record["seq"]: record for record in frame_records}
    for defect in defects:
        crop_key = f"{prefix}crops/{defect['module_id']}.png"
        crop_c = defect["crop"] * float(camera["thermal"].get("scale", 0.01)) + float(
            camera["thermal"].get("offset_c", -273.15)
        )
        preview = cv2.resize(_colour_thermal(crop_c, low, high), (96, 160), interpolation=cv2.INTER_NEAREST)
        await put_object(garage, crop_key, _png(preview), "image/png")
        defect["crop_key"] = crop_key
        defect["frame_id"] = seq_to_frame[int(defect["frame"]["pair"].seq)]["id"]

    timings["save"] = int((time.perf_counter() - mark) * 1000)
    timings["total"] = int((time.perf_counter() - started) * 1000)

    async with session_factory() as session:
        await _progress(session, mission_id, "save", 95)

    async with session_factory() as session:
        await session.execute(
            text("DELETE FROM studio.solar_defects WHERE mission_id = CAST(:id AS uuid)"),
            {"id": str(mission_id)},
        )
        await session.execute(
            text("DELETE FROM studio.solar_frames WHERE mission_id = CAST(:id AS uuid)"),
            {"id": str(mission_id)},
        )
        for record in frame_records:
            ring = ", ".join(f"{lon} {lat}" for lon, lat in record["ring"])
            await session.execute(
                text(
                    """
                    INSERT INTO studio.solar_frames (
                        id, mission_id, seq, captured_at, pt, footprint, agl_m, roll_deg, pitch_deg, yaw_deg,
                        gsd_thermal_cm, gsd_rgb_cm, fix_quality, pair_dt_ms, rgb_key, thermal_key, fused_key, alignment
                    ) VALUES (
                        CAST(:id AS uuid), CAST(:mission AS uuid), :seq, CAST(:captured AS timestamptz),
                        gis.ST_SetSRID(gis.ST_MakePoint(:lon, :lat), 4326),
                        gis.ST_GeomFromText(:wkt, 4326),
                        :agl, :roll, :pitch, :yaw, :gsd_t, :gsd_r, :fix, :pair_dt,
                        :rgb_key, :thermal_key, :fused_key, CAST(:alignment AS jsonb)
                    )
                    """
                ),
                {
                    "id": str(record["id"]),
                    "mission": str(mission_id),
                    "seq": record["seq"],
                    "captured": record["captured_at"],
                    "lon": record["lon"],
                    "lat": record["lat"],
                    "wkt": f"POLYGON(({ring}))",
                    "agl": record["agl_m"],
                    "roll": record["roll"],
                    "pitch": record["pitch"],
                    "yaw": record["yaw"],
                    "gsd_t": record["gsd_t"],
                    "gsd_r": record["gsd_r"],
                    "fix": record["fix"],
                    "pair_dt": record["pair_dt"],
                    "rgb_key": record["rgb_key"],
                    "thermal_key": record["thermal_key"],
                    "fused_key": record["fused_key"],
                    "alignment": json.dumps(record["alignment"]),
                },
            )
        for defect in defects:
            await session.execute(
                text(
                    """
                    INSERT INTO studio.solar_defects (
                        mission_id, module_id, frame_id, label, confidence, probs, severity,
                        delta_t_c, t_max_c, t_ref_c, frames_seen, crop_key
                    ) VALUES (
                        CAST(:mission AS uuid), :module_id, CAST(:frame AS uuid), :label, :confidence,
                        CAST(:probs AS jsonb), :severity, :delta, :tmax, :tref, :seen, :crop
                    )
                    """
                ),
                {
                    "mission": str(mission_id),
                    "module_id": defect["module_id"],
                    "frame": str(defect["frame_id"]),
                    "label": defect["label"],
                    "confidence": defect["confidence"],
                    "probs": json.dumps(defect["probs"]),
                    "severity": defect["severity"],
                    "delta": defect["delta_t"],
                    "tmax": defect["t_max"],
                    "tref": defect["t_ref"],
                    "seen": defect["frames_seen"],
                    "crop": defect["crop_key"],
                },
            )
        await session.execute(
            text(
                """
                UPDATE studio.solar_missions SET
                    status = 'ready', stage = 'ready', progress = 100, error = NULL,
                    model = CAST(:model AS jsonb), stats = CAST(:stats AS jsonb),
                    timings = CAST(:timings AS jsonb), updated_at = now()
                WHERE id = CAST(:id AS uuid)
                """
            ),
            {
                "id": str(mission_id),
                "model": json.dumps(model_info),
                "stats": json.dumps(
                    {
                        "pairs": len(frame_records),
                        "unpaired": unpaired,
                        "defects": len(defects),
                        "thermal_c": {"low": low, "high": high},
                        "simulated": True,
                    }
                ),
                "timings": json.dumps(timings),
            },
        )
        await session.commit()
