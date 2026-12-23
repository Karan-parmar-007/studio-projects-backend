"""Pair RGB and thermal exposures and interpolate the flight sensors."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

MAX_PAIR_MS = 250.0
MAX_GAP_S = 0.5


class SyncError(ValueError):
    pass


def parse_time(value: str) -> float:
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()


def format_time(stamp: float) -> str:
    moment = datetime.fromtimestamp(stamp, tz=timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{int(moment.microsecond / 1000):03d}Z"


@dataclass
class Pair:
    seq: int
    rgb_file: str
    thermal_file: str
    rgb_time: float
    thermal_time: float
    pair_dt_ms: float


def pair_events(rows: list[dict]) -> tuple[list[Pair], int]:
    """Nearest unused RGB exposure for each thermal exposure, within 250 ms."""
    rgb = sorted(
        ((parse_time(row["time_utc"]), int(row["seq"]), row["file"]) for row in rows if row["sensor"] == "rgb"),
        key=lambda item: item[0],
    )
    thermal = sorted(
        ((parse_time(row["time_utc"]), int(row["seq"]), row["file"]) for row in rows if row["sensor"] == "thermal"),
        key=lambda item: item[0],
    )
    if not rgb or not thermal:
        raise SyncError("The mission has no RGB and thermal pair.")
    rgb_times = np.array([item[0] for item in rgb], dtype=np.float64)
    used: set[int] = set()
    pairs: list[Pair] = []
    unpaired = 0
    for thermal_time, seq, thermal_file in thermal:
        index = int(np.searchsorted(rgb_times, thermal_time))
        candidates = [i for i in (index - 1, index) if 0 <= i < len(rgb) and i not in used]
        if not candidates:
            unpaired += 1
            continue
        best = min(candidates, key=lambda i: abs(rgb[i][0] - thermal_time))
        delta_ms = abs(rgb[best][0] - thermal_time) * 1000.0
        if delta_ms > MAX_PAIR_MS:
            unpaired += 1
            continue
        used.add(best)
        pairs.append(
            Pair(
                seq=seq,
                rgb_file=rgb[best][2],
                thermal_file=thermal_file,
                rgb_time=rgb[best][0],
                thermal_time=thermal_time,
                pair_dt_ms=delta_ms,
            )
        )
    unpaired += len(rgb) - len(used)
    pairs.sort(key=lambda item: item.seq)
    return pairs, unpaired


def _series(rows: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    ordered = sorted(rows, key=lambda row: parse_time(row["time_utc"]))
    times = np.array([parse_time(row["time_utc"]) for row in ordered], dtype=np.float64)
    values = np.array([float(row[key]) for row in ordered], dtype=np.float64)
    if len(times) < 2:
        raise SyncError(f"{key} needs at least two samples")
    return times, values


def _interp(times: np.ndarray, values: np.ndarray, stamp: float, name: str) -> float:
    if stamp < times[0] - 1e-6 or stamp > times[-1] + 1e-6:
        raise SyncError(f"{name} does not cover the exposure time")
    index = int(np.searchsorted(times, stamp))
    if index <= 0:
        return float(values[0])
    if index >= len(times):
        return float(values[-1])
    left, right = index - 1, index
    gap = times[right] - times[left]
    if gap > MAX_GAP_S:
        raise SyncError(f"{name} has a gap longer than {MAX_GAP_S:.1f} s")
    if gap <= 0:
        return float(values[left])
    weight = (stamp - times[left]) / gap
    return float(values[left] * (1.0 - weight) + values[right] * weight)


def unwrap_degrees(values: np.ndarray) -> np.ndarray:
    return np.unwrap(np.deg2rad(values)) * 180.0 / np.pi


def sample_pose(
    stamp: float,
    track: list[dict],
    attitude: list[dict],
    ranges: list[dict],
    epsg: int,
) -> dict:
    from app.services.solar.geometry import lonlat_to_utm

    easts, norths = [], []
    ordered_track = sorted(track, key=lambda row: parse_time(row["time_utc"]))
    for row in ordered_track:
        east, north = lonlat_to_utm(epsg, float(row["lon"]), float(row["lat"]))
        easts.append(east)
        norths.append(north)
    track_times = np.array([parse_time(row["time_utc"]) for row in ordered_track], dtype=np.float64)
    heights = np.array([float(row["height_m"]) for row in ordered_track], dtype=np.float64)
    fixes = np.array([int(row["fix_q"]) for row in ordered_track], dtype=np.int32)

    yaw_rows = sorted(attitude, key=lambda row: parse_time(row["time_utc"]))
    att_times = np.array([parse_time(row["time_utc"]) for row in yaw_rows], dtype=np.float64)
    rolls = np.array([float(row["roll_deg"]) for row in yaw_rows], dtype=np.float64)
    pitches = np.array([float(row["pitch_deg"]) for row in yaw_rows], dtype=np.float64)
    yaws = unwrap_degrees(np.array([float(row["yaw_deg"]) for row in yaw_rows], dtype=np.float64))

    range_times, range_values = _series(ranges, "range_m")

    index = int(np.searchsorted(track_times, stamp))
    neighbours = [i for i in (index - 1, index) if 0 <= i < len(fixes)]
    fix = int(min(fixes[i] for i in neighbours)) if neighbours else 0

    return {
        "east": _interp(track_times, np.asarray(easts), stamp, "ppk_track"),
        "north": _interp(track_times, np.asarray(norths), stamp, "ppk_track"),
        "height_m": _interp(track_times, heights, stamp, "ppk_track"),
        "roll_deg": _interp(att_times, rolls, stamp, "attitude"),
        "pitch_deg": _interp(att_times, pitches, stamp, "attitude"),
        "yaw_deg": _interp(att_times, yaws, stamp, "attitude") % 360.0,
        "range_m": _interp(range_times, range_values, stamp, "lrf"),
        "fix_quality": fix,
    }
