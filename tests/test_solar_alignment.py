import cv2
import numpy as np

from app.services.solar.geometry import ground_to_image, image_to_ground
from app.services.solar.imaging import refine_to_layout

CAMERA = {"fx": 758.33, "fy": 758.33, "cx": 320.0, "cy": 256.0, "offset_m": [0, 0, 0]}


def _scene(shift_px: float):
    polygons = []
    for row in range(6):
        for col in range(8):
            east = col * 1.08
            north = row * 3.5
            polygons.append(
                np.array(
                    [[east, north], [east + 1.0, north], [east + 1.0, north + 1.66], [east, north + 1.66]],
                    dtype=np.float64,
                )
            )
    g = image_to_ground(ground_to_image(CAMERA, (4.0, 8.0, 31.6), 0.0))
    image = np.full((512, 640), 40.0, dtype=np.float32)
    h = np.linalg.inv(g)
    for polygon in polygons:
        pixels = []
        for east, north in polygon:
            point = h @ np.array([east, north, 1.0])
            pixels.append([point[0] / point[2] + shift_px, point[1] / point[2]])
        cv2.fillConvexPoly(image, np.round(np.asarray(pixels)).astype(np.int32), 180.0)
    pitch = 1.08 / (31.6 / 758.33)
    return image, g, polygons, pitch


def test_five_pixel_shift_is_recovered():
    image, g, polygons, pitch = _scene(5.0)
    refined, info = refine_to_layout(image, g, polygons, pitch, rgb=False)
    assert info["method"] == "layout_ecc"
    assert abs(info["shift_px"] - 5.0) < 0.5


def test_whole_module_shift_is_rejected():
    _image, _g, _polygons, pitch = _scene(0.0)
    image, g, polygons, pitch = _scene(pitch)
    _refined, info = refine_to_layout(image, g, polygons, pitch, rgb=False)
    assert info["method"] == "pose_only"
