"""Validate a mission ZIP without OpenCV, so the API process can call it."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import PurePosixPath

MAX_ENTRIES = 120
MAX_UNPACKED = 400 * 1024 * 1024
MAX_PAIRS = 40
THERMAL_MESSAGE = (
    "Thermal images must be 16-bit radiometric. A coloured thermal JPG has no temperatures in it."
)
REQUIRED = ("mission.json", "camera.json", "events.csv", "ppk_track.csv", "attitude.csv", "lrf.csv")


class PackageError(ValueError):
    pass


def _safe_name(name: str) -> str:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or name.startswith("/") or "\\" in name:
        raise PackageError("The ZIP contains an unsafe path.")
    return name


def _tiff_is_uint16_gray(data: bytes) -> bool:
    if len(data) < 8 or data[:2] not in (b"II", b"MM"):
        return False
    endian = "little" if data[:2] == b"II" else "big"
    if int.from_bytes(data[2:4], endian) != 42:
        return False
    offset = int.from_bytes(data[4:8], endian)
    if offset + 2 > len(data):
        return False
    count = int.from_bytes(data[offset : offset + 2], endian)
    cursor = offset + 2
    bits = None
    samples = 1
    for _ in range(count):
        if cursor + 12 > len(data):
            return False
        tag = int.from_bytes(data[cursor : cursor + 2], endian)
        kind = int.from_bytes(data[cursor + 2 : cursor + 4], endian)
        length = int.from_bytes(data[cursor + 4 : cursor + 8], endian)
        raw = data[cursor + 8 : cursor + 12]
        if tag in (258, 277) and kind == 3 and length == 1:
            value = int.from_bytes(raw[:2], endian)
            if tag == 258:
                bits = value
            else:
                samples = value
        cursor += 12
    return bits == 16 and samples == 1


def validate_mission_zip(data: bytes, max_bytes: int = 80 * 1024 * 1024) -> dict:
    if len(data) > max_bytes:
        raise PackageError(f"That file is larger than {max_bytes // (1024 * 1024)} MB.")
    if len(data) < 4 or data[:2] != b"PK":
        raise PackageError("That file is not a ZIP.")
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise PackageError("That file is not a ZIP.") from exc

    with archive:
        infos = archive.infolist()
        if len(infos) > MAX_ENTRIES:
            raise PackageError(f"The ZIP has more than {MAX_ENTRIES} files.")
        unpacked = 0
        names: list[str] = []
        for info in infos:
            name = _safe_name(info.filename)
            if name.endswith("/"):
                continue
            unpacked += info.file_size
            if unpacked > MAX_UNPACKED:
                raise PackageError("The ZIP unpacks to more than 400 MB.")
            names.append(name)
        missing = [name for name in REQUIRED if name not in names]
        if missing:
            raise PackageError("The ZIP is missing " + ", ".join(missing) + ".")

        try:
            mission = json.loads(archive.read("mission.json"))
            camera = json.loads(archive.read("camera.json"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise PackageError("mission.json or camera.json is not valid JSON.") from exc
        if not isinstance(mission, dict) or not str(mission.get("site") or "").strip():
            raise PackageError("mission.json must name a site.")
        if not isinstance(camera, dict) or "rgb" not in camera or "thermal" not in camera:
            raise PackageError("camera.json must describe the RGB and thermal cameras.")

        events = list(csv.DictReader(io.StringIO(archive.read("events.csv").decode("utf-8"))))
        rgb = [row for row in events if row.get("sensor") == "rgb"]
        thermal = [row for row in events if row.get("sensor") == "thermal"]
        if not rgb or not thermal:
            raise PackageError("events.csv must list RGB and thermal exposures.")
        if max(len(rgb), len(thermal)) > MAX_PAIRS:
            raise PackageError(f"A mission may contain at most {MAX_PAIRS} frame pairs.")

        for row in thermal:
            filename = row.get("file") or ""
            if not filename.startswith("thermal/") or filename not in names:
                raise PackageError(THERMAL_MESSAGE)
            if not _tiff_is_uint16_gray(archive.read(filename)):
                raise PackageError(THERMAL_MESSAGE)
        for row in rgb:
            filename = row.get("file") or ""
            if not filename.startswith("rgb/") or filename not in names:
                raise PackageError("events.csv points at a missing RGB image.")

        for required_csv in ("ppk_track.csv", "attitude.csv", "lrf.csv"):
            rows = list(csv.DictReader(io.StringIO(archive.read(required_csv).decode("utf-8"))))
            if len(rows) < 2:
                raise PackageError(f"{required_csv} needs at least two rows.")

    return {"mission": mission, "camera": camera, "pairs": min(len(rgb), len(thermal))}
