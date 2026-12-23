"""Build a simulated drone mission over the Bhadla plant.

The plant, the flight and the temperatures are simulated. Each module is a real
infrared crop from the InfraredSolarModules **test** split. The pipeline is not
told the thermal camera mounting error written into truth.json.

Temperature model (assumptions, not a field measurement):
    T = base + offset + k * (gray - median(gray))
k is chosen so the 99th-percentile rise equals a class target:
    No-Anomaly 1-3 C, Cell 12-25, Cell-Multi 10-22, Hot-Spot/Hot-Spot-Multi 15-35,
    Diode/Diode-Multi 8-15, Cracking 6-14, Soiling/Vegetation/Shadowing 4-12,
    Offline-Module 2-4 plus offset +7.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import zipfile
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np

from app.services.solar.geometry import (
    ground_to_image,
    image_to_ground,
    lonlat_to_utm,
    utm_to_lonlat,
)
from app.services.solar.rules import LABELS

SITE = "bhadla-sim"
SITE_NAME = "Simulated plant near Bhadla, Rajasthan"
ORIGIN_LAT = 27.5300
ORIGIN_LON = 71.9100
EPSG = 32642
ROWS = 12
COLS = 48
MOD_W = 1.00
MOD_H = 1.66
GAP = 0.08
ROW_PITCH = 3.5
AGL_M = 31.6
SPEED_MPS = 4.0
LINE_SPACING_M = 13.0
EXPOSURE_M = 6.4
MOUNT_YAW = 0.4
MOUNT_PITCH = 0.3
MOUNT_ROLL = -0.25
ELLIPSOID_H = 230.0  # height_m is above the WGS84 ellipsoid; AGL is separate via LRF

DATA_ROOT = os.path.expanduser("~/models/solar/data/InfraredSolarModules")
SPLIT_PATH = os.path.expanduser("~/models/solar/split.json")
OUT_DIR = os.path.expanduser("~/models/solar/missions")

CAMERAS = {
    "rgb": {
        "width": 2000,
        "height": 1500,
        "fx": 1385.6,
        "fy": 1385.6,
        "cx": 1000.0,
        "cy": 750.0,
        "offset_m": [0.0, 0.0, 0.0],
    },
    "thermal": {
        "width": 640,
        "height": 512,
        "fx": 758.33,
        "fy": 758.33,
        "cx": 320.0,
        "cy": 256.0,
        "offset_m": [0.03, 0.0, 0.0],
        "scale": 0.01,
        "offset_c": -273.15,
        "emissivity": 0.90,
    },
}

RISE = {
    "No-Anomaly": (1.0, 3.0),
    "Cell": (12.0, 25.0),
    "Cell-Multi": (10.0, 22.0),
    "Hot-Spot": (15.0, 35.0),
    "Hot-Spot-Multi": (15.0, 35.0),
    "Diode": (8.0, 15.0),
    "Diode-Multi": (8.0, 15.0),
    "Cracking": (6.0, 14.0),
    "Soiling": (4.0, 12.0),
    "Vegetation": (4.0, 12.0),
    "Shadowing": (4.0, 12.0),
    "Offline-Module": (2.0, 4.0),
}


def plant_modules() -> list[dict]:
    origin_e, origin_n = lonlat_to_utm(EPSG, ORIGIN_LON, ORIGIN_LAT)
    modules = []
    for row in range(1, ROWS + 1):
        for col in range(1, COLS + 1):
            east = origin_e + (col - 1) * (MOD_W + GAP)
            north = origin_n + (row - 1) * ROW_PITCH
            corners = np.array(
                [
                    [east, north],
                    [east + MOD_W, north],
                    [east + MOD_W, north + MOD_H],
                    [east, north + MOD_H],
                ],
                dtype=np.float64,
            )
            modules.append(
                {
                    "row_no": row,
                    "col_no": col,
                    "label": f"R{row:02d}-M{col:02d}",
                    "east": east,
                    "north": north,
                    "corners": corners,
                }
            )
    return modules


def plant_extent(modules: list[dict]) -> tuple[float, float, float, float]:
    easts = [float(c[0]) for m in modules for c in m["corners"]]
    norths = [float(c[1]) for m in modules for c in m["corners"]]
    return min(easts), min(norths), max(easts), max(norths)


def _ensure_split() -> dict:
    if os.path.isfile(SPLIT_PATH):
        with open(SPLIT_PATH, encoding="utf-8") as handle:
            return json.load(handle)
    from tools.solar.train import load_metadata, make_split, write_split

    split = make_split(load_metadata(DATA_ROOT))
    write_split(split)
    with open(SPLIT_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def _load_gray(rel: str) -> np.ndarray:
    path = os.path.join(DATA_ROOT, rel)
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Could not read {path}")
    if image.shape != (40, 24):
        image = cv2.resize(image, (24, 40), interpolation=cv2.INTER_AREA)
    return image.astype(np.float32)


def assign_classes(modules: list[dict], rng: np.random.Generator, test_items: list[dict]) -> None:
    by_class: dict[str, list[dict]] = {name: [] for name in LABELS}
    for item in test_items:
        by_class.setdefault(item["label"], []).append(item)
    fault_classes = [name for name in LABELS if name != "No-Anomaly"]
    for name in fault_classes:
        if len(by_class.get(name) or []) < 2:
            raise RuntimeError(f"Test split has fewer than two {name} images")
    n = len(modules)
    n_fault = max(len(fault_classes) * 2, int(round(0.08 * n)))
    chosen = list(rng.choice(n, size=n_fault, replace=False))
    labels = []
    for name in fault_classes:
        labels.extend([name, name])
    while len(labels) < n_fault:
        labels.append(str(rng.choice(fault_classes)))
    rng.shuffle(labels)
    fault_at = {int(index): labels[i] for i, index in enumerate(chosen)}
    for index, module in enumerate(modules):
        label = fault_at.get(index, "No-Anomaly")
        pool = by_class[label]
        item = pool[int(rng.integers(0, len(pool)))]
        lo, hi = RISE[label]
        module["class"] = label
        module["fault"] = label != "No-Anomaly"
        module["image"] = item["path"]
        module["target_rise_c"] = float(rng.uniform(lo, hi))
        module["offset_c"] = 7.0 if label == "Offline-Module" else 0.0
        module["crop"] = _load_gray(item["path"])


def _celsius_to_u16(celsius: np.ndarray) -> np.ndarray:
    kelvin_centi = np.clip(np.round((celsius + 273.15) * 100.0), 0, 65535)
    return kelvin_centi.astype(np.uint16)


def write_uint16_tiff(path: str, image: np.ndarray) -> None:
    """Uncompressed little-endian 16-bit grayscale TIFF."""
    import struct

    height, width = image.shape
    raw = np.ascontiguousarray(image, dtype="<u2").tobytes()
    # IFD at offset 8, 10 entries, then pixel data.
    entries = [
        (256, 3, 1, width),  # ImageWidth
        (257, 3, 1, height),  # ImageLength
        (258, 3, 1, 16),  # BitsPerSample
        (259, 3, 1, 1),  # Compression none
        (262, 3, 1, 1),  # Photometric min-is-black
        (273, 4, 1, 8 + 2 + 10 * 12 + 4),  # StripOffsets
        (277, 3, 1, 1),  # SamplesPerPixel
        (278, 3, 1, height),  # RowsPerStrip
        (279, 4, 1, len(raw)),  # StripByteCounts
        (339, 3, 1, 1),  # SampleFormat unsigned
    ]
    buf = io.BytesIO()
    buf.write(b"II")
    buf.write(struct.pack("<H", 42))
    buf.write(struct.pack("<I", 8))
    buf.write(struct.pack("<H", len(entries)))
    for tag, kind, count, value in entries:
        buf.write(struct.pack("<HHII", tag, kind, count, value))
    buf.write(struct.pack("<I", 0))
    buf.write(raw)
    with open(path, "wb") as handle:
        handle.write(buf.getvalue())


def _module_patch_bounds(module: dict, min_e: float, max_n: float, res: float) -> tuple[int, int, int, int]:
    """Canvas rows and columns that cover the module polygon, including its edge pixels.

    Sampling a polygon corner must land on the painted module. Stopping at the
    last interior pixel leaves that corner on the cooler gap, and the classifier
    then reads a healthy module as Offline-Module.
    """
    west = (module["east"] - min_e) / res
    east = (module["east"] + MOD_W - min_e) / res
    north = (max_n - (module["north"] + MOD_H)) / res
    south = (max_n - module["north"]) / res
    c0 = int(np.floor(west + 1e-9))
    c1 = int(np.floor(east + 1e-9)) + 1
    r0 = int(np.floor(north + 1e-9))
    r1 = int(np.floor(south + 1e-9)) + 1
    return r0, r1, c0, c1


def build_thermal_canvas(modules: list[dict], rng: np.random.Generator, res: float = 0.04):
    min_e, min_n, max_e, max_n = plant_extent(modules)
    pad = 24.0
    min_e -= pad
    min_n -= pad
    max_e += pad
    max_n += pad
    width = int(np.ceil((max_e - min_e) / res))
    height = int(np.ceil((max_n - min_n) / res))
    yy, xx = np.mgrid[0:height, 0:width]
    ground = 38.0 + 0.6 * np.sin(xx / 40.0) + 0.4 * np.cos(yy / 35.0)
    canvas = ground.astype(np.float32)
    for module in modules:
        crop = module["crop"]
        delta = crop - float(np.median(crop))
        p99 = float(np.percentile(delta, 99))
        k = module["target_rise_c"] / max(p99, 1e-3)
        temps = np.clip(48.0 + module["offset_c"] + k * delta, 20.0, 95.0)
        # Canvas row 0 is the north edge.
        row0, r1, col0, c1 = _module_patch_bounds(module, min_e, max_n, res)
        if row0 < 0 or col0 < 0 or r1 > height or c1 > width or r1 <= row0 or c1 <= col0:
            continue
        patch = cv2.resize(temps.astype(np.float32), (c1 - col0, r1 - row0), interpolation=cv2.INTER_LINEAR)
        canvas[row0:r1, col0:c1] = patch
    canvas += rng.normal(0.0, 0.05, canvas.shape).astype(np.float32)
    return canvas, min_e, max_n, res


def build_rgb_canvas(modules: list[dict], rng: np.random.Generator, res: float = 0.03):
    min_e, min_n, max_e, max_n = plant_extent(modules)
    pad = 24.0
    min_e -= pad
    min_n -= pad
    max_e += pad
    max_n += pad
    width = int(np.ceil((max_e - min_e) / res))
    height = int(np.ceil((max_n - min_n) / res))
    noise = rng.integers(0, 18, (height, width, 3), dtype=np.uint8)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:, :] = (46, 92, 168)  # BGR sand
    canvas = cv2.add(canvas, noise)
    for module in modules:
        row0, r1, col0, c1 = _module_patch_bounds(module, min_e, max_n, res)
        r1, c1 = min(height, r1), min(width, c1)
        row0, col0 = max(0, row0), max(0, col0)
        if r1 <= row0 or c1 <= col0:
            continue
        canvas[row0:r1, col0:c1] = (92, 42, 18)  # dark blue modules
        for x in range(col0 + 2, c1, 4):
            cv2.line(canvas, (x, row0), (x, r1 - 1), (70, 30, 12), 1)
        label = module["class"]
        if label == "Vegetation":
            cv2.rectangle(canvas, (col0 + 2, r1 - 8), (c1 - 2, r1 - 2), (40, 140, 40), -1)
        elif label == "Soiling":
            cv2.rectangle(canvas, (col0 + 3, row0 + 3), (c1 - 3, row0 + 10), (40, 70, 110), -1)
        elif label == "Shadowing":
            cv2.rectangle(canvas, (col0 + 4, row0 + 6), (c1 - 6, r1 - 6), (20, 18, 16), -1)
    return canvas, min_e, max_n, res


def sample_canvas(canvas: np.ndarray, g_image_to_ground: np.ndarray, width: int, height: int, origin) -> np.ndarray:
    min_e, max_n, res = origin
    us, vs = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    ones = np.ones_like(us)
    pix = np.stack([us, vs, ones], axis=0).reshape(3, -1)
    ground = g_image_to_ground @ pix
    east = ground[0] / ground[2]
    north = ground[1] / ground[2]
    map_x = ((east - min_e) / res).astype(np.float32).reshape(height, width)
    map_y = ((max_n - north) / res).astype(np.float32).reshape(height, width)
    return cv2.remap(canvas, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def flight_path(modules: list[dict], pair_limit: int | None) -> list[dict]:
    min_e, min_n, max_e, max_n = plant_extent(modules)
    west = min_e + 6.0
    east = max_e - 6.0
    south = min_n - 4.0
    north = max_n + 4.0
    lines = []
    x = west
    while x <= east + 0.1:
        lines.append(x)
        x += LINE_SPACING_M
    if lines[-1] < east - 1.0:
        lines.append(east)
    shots = []
    heading_north = True
    t = 0.0
    seq = 1
    for line_e in lines:
        ys = np.arange(south, north + 0.1, EXPOSURE_M)
        if not heading_north:
            ys = ys[::-1]
        yaw = 0.0 if heading_north else 180.0
        if shots:
            # Turn: fly east to the next line.
            prev = shots[-1]
            dist = abs(line_e - prev["east"])
            t += dist / SPEED_MPS + 1.0
        for y in ys:
            shots.append({"seq": seq, "east": float(line_e), "north": float(y), "yaw": yaw, "t": t})
            seq += 1
            t += EXPOSURE_M / SPEED_MPS
        heading_north = not heading_north
        if pair_limit is not None and len(shots) >= pair_limit:
            shots = shots[:pair_limit]
            break
    return shots


def _iso(start: datetime, seconds: float) -> str:
    moment = start + timedelta(seconds=float(seconds))
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{int(moment.microsecond / 1000):03d}Z"


def write_mission(name: str, seed: int, pair_limit: int | None) -> dict:
    rng = np.random.default_rng(seed)
    modules = plant_modules()
    split = _ensure_split()
    assign_classes(modules, rng, split["test"])
    thermal_canvas, t_min_e, t_max_n, t_res = build_thermal_canvas(modules, rng)
    rgb_canvas, r_min_e, r_max_n, r_res = build_rgb_canvas(modules, rng)
    shots = flight_path(modules, pair_limit)
    if len(shots) > 40:
        raise RuntimeError(f"Flight has {len(shots)} pairs; the package limit is 40")

    start = datetime(2026, 1, 15, 6, 30, tzinfo=timezone.utc)
    duration = shots[-1]["t"] + 2.0
    folder = os.path.join(OUT_DIR, name)
    os.makedirs(os.path.join(folder, "rgb"), exist_ok=True)
    os.makedirs(os.path.join(folder, "thermal"), exist_ok=True)

    events = []
    truth_frames = []
    rgb_cam = CAMERAS["rgb"]
    thermal_cam = CAMERAS["thermal"]

    for shot in shots:
        rgb_delay = 0.0
        thermal_delay = float(rng.uniform(0.040, 0.120))
        rgb_t = shot["t"] + rgb_delay
        thermal_t = shot["t"] + thermal_delay
        seq = shot["seq"]
        rgb_name = f"rgb/{seq:04d}.jpg"
        thermal_name = f"thermal/{seq:04d}.tif"
        events.append({"seq": seq, "sensor": "rgb", "time_utc": _iso(start, rgb_t), "file": rgb_name})
        events.append({"seq": seq, "sensor": "thermal", "time_utc": _iso(start, thermal_t), "file": thermal_name})

        rgb_east, rgb_north, rgb_yaw = _pose_at(shots, rgb_t)
        thermal_east, thermal_north, thermal_yaw = _pose_at(shots, thermal_t)
        rgb_pose = (rgb_east, rgb_north, AGL_M)
        thermal_true = (thermal_east, thermal_north, AGL_M)
        g_rgb = image_to_ground(ground_to_image(rgb_cam, rgb_pose, rgb_yaw))
        g_thermal = image_to_ground(
            ground_to_image(
                thermal_cam,
                thermal_true,
                thermal_yaw + MOUNT_YAW,
                MOUNT_ROLL,
                MOUNT_PITCH,
            )
        )
        rgb = sample_canvas(rgb_canvas, g_rgb, rgb_cam["width"], rgb_cam["height"], (r_min_e, r_max_n, r_res))
        thermal_c = sample_canvas(
            thermal_canvas, g_thermal, thermal_cam["width"], thermal_cam["height"], (t_min_e, t_max_n, t_res)
        )
        cv2.imwrite(os.path.join(folder, rgb_name), rgb, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        write_uint16_tiff(os.path.join(folder, thermal_name), _celsius_to_u16(thermal_c))
        truth_frames.append(
            {
                "seq": seq,
                "G_rgb": g_rgb.tolist(),
                "G_thermal": g_thermal.tolist(),
                "east": thermal_east,
                "north": thermal_north,
                "yaw": thermal_yaw,
                "rgb_east": rgb_east,
                "rgb_north": rgb_north,
                "rgb_yaw": rgb_yaw,
            }
        )

    # Sensor logs with noise. Reported attitude does not include the mounting error.
    track_rows, att_rows, lrf_rows = [], [], []
    times = np.arange(0.0, duration + 0.05, 0.1)
    for t in times:
        # Interpolate the planned path.
        east, north, yaw = _pose_at(shots, float(t))
        lon, lat = utm_to_lonlat(EPSG, east + float(rng.normal(0, 0.02)), north + float(rng.normal(0, 0.02)))
        track_rows.append(
            {
                "time_utc": _iso(start, float(t)),
                "lat": f"{lat:.8f}",
                "lon": f"{lon:.8f}",
                "height_m": f"{ELLIPSOID_H + AGL_M + float(rng.normal(0, 0.03)):.3f}",
                "fix_q": 1,
                "sd_h_m": "0.02",
                "sd_v_m": "0.03",
            }
        )
    for t in np.arange(0.0, duration + 0.025, 0.05):
        _east, _north, yaw = _pose_at(shots, float(t))
        att_rows.append(
            {
                "time_utc": _iso(start, float(t)),
                "roll_deg": f"{float(rng.normal(0, 0.05)):.3f}",
                "pitch_deg": f"{float(rng.normal(0, 0.05)):.3f}",
                "yaw_deg": f"{(yaw + float(rng.normal(0, 0.05))) % 360.0:.3f}",
            }
        )
    for t in np.arange(0.0, duration + 0.1, 0.2):
        lrf_rows.append(
            {
                "time_utc": _iso(start, float(t)),
                "range_m": f"{AGL_M + float(rng.normal(0, 0.03)):.3f}",
            }
        )

    mission = {
        "format": 1,
        "site": SITE,
        "flown_at": _iso(start, 0.0),
        "simulated": True,
    }
    with open(os.path.join(folder, "mission.json"), "w", encoding="utf-8") as handle:
        json.dump(mission, handle)
        handle.write("\n")
    with open(os.path.join(folder, "camera.json"), "w", encoding="utf-8") as handle:
        json.dump(CAMERAS, handle)
        handle.write("\n")
    _write_csv(os.path.join(folder, "events.csv"), events, ["seq", "sensor", "time_utc", "file"])
    _write_csv(
        os.path.join(folder, "ppk_track.csv"),
        track_rows,
        ["time_utc", "lat", "lon", "height_m", "fix_q", "sd_h_m", "sd_v_m"],
    )
    _write_csv(os.path.join(folder, "attitude.csv"), att_rows, ["time_utc", "roll_deg", "pitch_deg", "yaw_deg"])
    _write_csv(os.path.join(folder, "lrf.csv"), lrf_rows, ["time_utc", "range_m"])

    zip_path = os.path.join(OUT_DIR, f"{name}.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for root, _dirs, files in os.walk(folder):
            for filename in files:
                full = os.path.join(root, filename)
                archive.write(full, os.path.relpath(full, folder))

    truth = {
        "site": SITE,
        "name": name,
        "seed": seed,
        "simulated": True,
        "thermal_crops_are_real": True,
        "mounting_error_deg": {"yaw": MOUNT_YAW, "pitch": MOUNT_PITCH, "roll": MOUNT_ROLL},
        "assumptions": __doc__,
        "modules": {
            module["label"]: {
                "class": module["class"],
                "fault": module["fault"],
                "image": module["image"],
                "target_rise_c": module["target_rise_c"],
                "offset_c": module["offset_c"],
            }
            for module in modules
        },
        "frames": truth_frames,
        "pairs": len(shots),
        "zip": zip_path,
    }
    truth_path = os.path.join(OUT_DIR, f"{name}.truth.json")
    with open(truth_path, "w", encoding="utf-8") as handle:
        json.dump(truth, handle)
        handle.write("\n")
    return {"zip": zip_path, "truth": truth_path, "pairs": len(shots), "bytes": os.path.getsize(zip_path)}


def _pose_at(shots: list[dict], t: float) -> tuple[float, float, float]:
    if t <= shots[0]["t"]:
        return shots[0]["east"], shots[0]["north"], shots[0]["yaw"]
    if t >= shots[-1]["t"]:
        return shots[-1]["east"], shots[-1]["north"], shots[-1]["yaw"]
    for left, right in zip(shots, shots[1:]):
        if left["t"] <= t <= right["t"]:
            span = right["t"] - left["t"]
            w = 0.0 if span <= 0 else (t - left["t"]) / span
            east = left["east"] * (1 - w) + right["east"] * w
            north = left["north"] * (1 - w) + right["north"] * w
            yaw = left["yaw"] if w < 0.5 else right["yaw"]
            return east, north, yaw
    return shots[-1]["east"], shots[-1]["north"], shots[-1]["yaw"]


def _write_csv(path: str, rows: list[dict], fieldnames: list[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate a solar inspection mission")
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pairs", type=int, default=None)
    args = parser.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    result = write_mission(args.name, args.seed, args.pairs)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
