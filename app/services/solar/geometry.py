"""Camera pose to ground homography. Metres in the site UTM zone, ground z = 0.

Heading is clockwise from north. Image top points along the heading when the
camera looks straight down. Roll and pitch are degrees, applied as
R = Rx(pitch) @ Ry(roll) @ R0.
"""

from __future__ import annotations

import math

import numpy as np
from pyproj import Transformer


def _rx(pitch_rad: float) -> np.ndarray:
    c, s = math.cos(pitch_rad), math.sin(pitch_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _ry(roll_rad: float) -> np.ndarray:
    c, s = math.cos(roll_rad), math.sin(roll_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rotation_world_to_camera(yaw_deg: float, roll_deg: float = 0.0, pitch_deg: float = 0.0) -> np.ndarray:
    psi = math.radians(yaw_deg)
    x_axis = np.array([math.cos(psi), -math.sin(psi), 0.0])
    y_axis = np.array([-math.sin(psi), -math.cos(psi), 0.0])
    z_axis = np.array([0.0, 0.0, -1.0])
    r0 = np.vstack([x_axis, y_axis, z_axis])
    return _rx(math.radians(pitch_deg)) @ _ry(math.radians(roll_deg)) @ r0


def camera_matrix(camera: dict) -> np.ndarray:
    return np.array(
        [
            [float(camera["fx"]), 0.0, float(camera["cx"])],
            [0.0, float(camera["fy"]), float(camera["cy"])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def ground_to_image(
    camera: dict,
    centre_enu: tuple[float, float, float],
    yaw_deg: float,
    roll_deg: float = 0.0,
    pitch_deg: float = 0.0,
) -> np.ndarray:
    """3x3 homography: ground (E, N, 1) to image (u, v, 1)."""
    rotation = rotation_world_to_camera(yaw_deg, roll_deg, pitch_deg)
    offset = np.asarray(camera.get("offset_m") or [0.0, 0.0, 0.0], dtype=np.float64)
    centre = np.asarray(centre_enu, dtype=np.float64) + rotation.T @ offset
    ground = np.array(
        [[1.0, 0.0, -centre[0]], [0.0, 1.0, -centre[1]], [0.0, 0.0, -centre[2]]],
        dtype=np.float64,
    )
    return camera_matrix(camera) @ rotation @ ground


def image_to_ground(homography_ground_to_image: np.ndarray) -> np.ndarray:
    return np.linalg.inv(homography_ground_to_image)


def apply_h(homography: np.ndarray, x: float, y: float) -> tuple[float, float]:
    point = homography @ np.array([x, y, 1.0], dtype=np.float64)
    if abs(point[2]) < 1e-12:
        raise ValueError("Homography sent a point to infinity")
    return float(point[0] / point[2]), float(point[1] / point[2])


def pixel_to_ground(image_to_ground_h: np.ndarray, u: float, v: float) -> tuple[float, float]:
    return apply_h(image_to_ground_h, u, v)


def thermal_to_rgb(g_thermal: np.ndarray, g_rgb: np.ndarray) -> np.ndarray:
    """Pixel in the thermal image to the same ground point in the RGB image."""
    return np.linalg.inv(g_rgb) @ g_thermal


def height_above_ground(range_m: float, yaw_deg: float, roll_deg: float, pitch_deg: float) -> float:
    """Laser range along the view axis, converted to height above the ground plane."""
    rotation = rotation_world_to_camera(yaw_deg, roll_deg, pitch_deg)
    view_world = rotation.T @ np.array([0.0, 0.0, 1.0])
    tilt = math.acos(max(-1.0, min(1.0, -float(view_world[2]))))
    return float(range_m) * math.cos(tilt)


def gsd_m(height_m: float, fx: float) -> float:
    return float(height_m) / float(fx)


def transformer_to_utm(epsg: int) -> Transformer:
    return Transformer.from_crs(4326, epsg, always_xy=True)


def transformer_to_wgs(epsg: int) -> Transformer:
    return Transformer.from_crs(epsg, 4326, always_xy=True)


def lonlat_to_utm(epsg: int, lon: float, lat: float) -> tuple[float, float]:
    east, north = transformer_to_utm(epsg).transform(lon, lat)
    return float(east), float(north)


def utm_to_lonlat(epsg: int, east: float, north: float) -> tuple[float, float]:
    lon, lat = transformer_to_wgs(epsg).transform(east, north)
    return float(lon), float(lat)
