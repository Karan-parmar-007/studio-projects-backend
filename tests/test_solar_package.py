import io
import json
import zipfile

import pytest

from app.services.solar.package import THERMAL_MESSAGE, PackageError, validate_mission_zip


def _tiff_uint16() -> bytes:
    # Minimal little-endian TIFF header with BitsPerSample=16 and SamplesPerPixel=1.
    # Not a full image; the validator only reads the directory.
    import struct

    entries = [
        (256, 3, 1, 640),
        (257, 3, 1, 512),
        (258, 3, 1, 16),
        (277, 3, 1, 1),
    ]
    buf = io.BytesIO()
    buf.write(b"II")
    buf.write(struct.pack("<H", 42))
    buf.write(struct.pack("<I", 8))
    buf.write(struct.pack("<H", len(entries)))
    for tag, kind, count, value in entries:
        buf.write(struct.pack("<HHII", tag, kind, count, value))
    buf.write(struct.pack("<I", 0))
    return buf.getvalue()


def _zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buf.getvalue()


def _mission_files(**overrides) -> dict[str, bytes]:
    files = {
        "mission.json": json.dumps({"format": 1, "site": "bhadla-sim", "simulated": True}).encode(),
        "camera.json": json.dumps({"rgb": {}, "thermal": {"scale": 0.01, "offset_c": -273.15}}).encode(),
        "events.csv": b"seq,sensor,time_utc,file\n1,rgb,2026-01-01T00:00:00.000Z,rgb/0001.jpg\n1,thermal,2026-01-01T00:00:00.040Z,thermal/0001.tif\n",
        "ppk_track.csv": b"time_utc,lat,lon,height_m,fix_q,sd_h_m,sd_v_m\n2026-01-01T00:00:00.000Z,27.53,71.91,100,1,0.02,0.03\n2026-01-01T00:00:00.100Z,27.53,71.91,100,1,0.02,0.03\n",
        "attitude.csv": b"time_utc,roll_deg,pitch_deg,yaw_deg\n2026-01-01T00:00:00.000Z,0,0,0\n2026-01-01T00:00:00.100Z,0,0,0\n",
        "lrf.csv": b"time_utc,range_m\n2026-01-01T00:00:00.000Z,31.6\n2026-01-01T00:00:00.100Z,31.6\n",
        "rgb/0001.jpg": b"\xff\xd8\xff",
        "thermal/0001.tif": _tiff_uint16(),
    }
    files.update(overrides)
    return files


def test_valid_package_passes():
    result = validate_mission_zip(_zip(_mission_files()))
    assert result["mission"]["site"] == "bhadla-sim"


def test_path_traversal_is_rejected():
    files = _mission_files()
    files["../secret.txt"] = b"no"
    with pytest.raises(PackageError, match="unsafe"):
        validate_mission_zip(_zip(files))


def test_too_many_entries_are_rejected():
    files = _mission_files()
    for index in range(130):
        files[f"rgb/extra-{index}.jpg"] = b"x"
    with pytest.raises(PackageError, match="more than"):
        validate_mission_zip(_zip(files))


def test_eight_bit_thermal_is_rejected():
    files = _mission_files()
    files["thermal/0001.tif"] = b"\xff\xd8\xff" + b"\x00" * 20
    with pytest.raises(PackageError, match="16-bit radiometric"):
        validate_mission_zip(_zip(files))
    assert "coloured thermal JPG" in THERMAL_MESSAGE


def test_missing_csv_is_rejected():
    files = _mission_files()
    del files["lrf.csv"]
    with pytest.raises(PackageError, match="lrf.csv"):
        validate_mission_zip(_zip(files))
