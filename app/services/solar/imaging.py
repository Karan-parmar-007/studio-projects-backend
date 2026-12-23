"""Snap a frame to the plant layout, then crop and measure each module."""

from __future__ import annotations

import math

import cv2
import numpy as np

from app.services.solar.geometry import apply_h, image_to_ground


def _mask(image_shape: tuple[int, int], g_image_to_ground: np.ndarray, polygons: list[np.ndarray]) -> np.ndarray:
    height, width = image_shape
    mask = np.zeros((height, width), dtype=np.float32)
    ground_to_image = np.linalg.inv(g_image_to_ground)
    for polygon in polygons:
        pixels = []
        for east, north in polygon:
            u, v = apply_h(ground_to_image, float(east), float(north))
            pixels.append([u, v])
        cv2.fillConvexPoly(mask, np.round(np.asarray(pixels)).astype(np.int32), 1.0)
    return mask


def refine_to_layout(
    image: np.ndarray,
    g_image_to_ground: np.ndarray,
    polygons: list[np.ndarray],
    module_pitch_px: float,
    rgb: bool,
) -> tuple[np.ndarray, dict]:
    """Return a refined image-to-ground homography and an alignment record."""
    gray = image
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    gray = gray.astype(np.float32)
    if rgb:
        scale = 0.5
        small = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2), interpolation=cv2.INTER_AREA)
        work = 255.0 - small
        # Half-resolution pixel (u, v) is full-resolution pixel (2u, 2v).
        scale_up = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
        mask = _mask(small.shape, g_image_to_ground @ scale_up, polygons)
        pitch = module_pitch_px * scale
    else:
        work = gray
        mask = _mask(gray.shape, g_image_to_ground, polygons)
        pitch = module_pitch_px
        scale = 1.0

    mask = cv2.GaussianBlur(mask, (0, 0), 1.5)
    work = cv2.GaussianBlur(work, (0, 0), 1.5)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        score, warp = cv2.findTransformECC(
            mask,
            work,
            warp,
            cv2.MOTION_EUCLIDEAN,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5),
        )
    except cv2.error:
        return g_image_to_ground, {"method": "pose_only", "score": 0.0, "shift_px": 0.0, "warp": None}

    warp3 = np.eye(3, dtype=np.float64)
    warp3[:2, :] = warp
    if scale != 1.0:
        # Half-resolution warp back to full-resolution pixels.
        scale_down = np.array([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]])
        scale_up = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
        warp3 = scale_up @ warp3 @ scale_down

    height, width = gray.shape
    corners = [(0.0, 0.0), (width - 1.0, 0.0), (0.0, height - 1.0), (width - 1.0, height - 1.0)]
    shift = 0.0
    for u, v in corners:
        moved = apply_h(warp3, u, v)
        shift = max(shift, math.hypot(moved[0] - u, moved[1] - v))
    if score < 0.3 or shift > 0.45 * module_pitch_px:
        return g_image_to_ground, {"method": "pose_only", "score": float(score), "shift_px": float(shift), "warp": None}

    refined = g_image_to_ground @ np.linalg.inv(warp3)
    return refined, {
        "method": "layout_ecc",
        "score": float(score),
        "shift_px": float(shift),
        "warp": warp3.tolist(),
    }


def apply_warp(g_image_to_ground: np.ndarray, warp: np.ndarray) -> np.ndarray:
    return g_image_to_ground @ np.linalg.inv(warp)


def _north_up_corners(corners_en: np.ndarray) -> np.ndarray:
    """Return corners as NW, NE, SE, SW so the crop matches the training images."""
    pts = np.asarray(corners_en, dtype=np.float64)
    north = pts[np.argsort(-pts[:, 1])][:2]
    south = pts[np.argsort(-pts[:, 1])][2:]
    nw, ne = north[np.argsort(north[:, 0])]
    sw, se = south[np.argsort(south[:, 0])]
    return np.asarray([nw, ne, se, sw], dtype=np.float64)


def crop_module(thermal_u16: np.ndarray, g_image_to_ground: np.ndarray, corners_en: np.ndarray) -> np.ndarray:
    """Warp one module to 40 x 24, north at the top. corners_en are four ground corners."""
    ground_to_image = np.linalg.inv(g_image_to_ground)
    source = []
    for east, north in _north_up_corners(corners_en):
        source.append(apply_h(ground_to_image, float(east), float(north)))
    source = np.asarray(source, dtype=np.float32)
    dest = np.array([[0, 0], [23, 0], [23, 39], [0, 39]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(source, dest)
    crop = cv2.warpPerspective(
        thermal_u16.astype(np.float32),
        matrix,
        (24, 40),
        flags=cv2.INTER_LINEAR,
    )
    return crop


def measure_crop(crop_c: np.ndarray) -> tuple[float, float]:
    interior = crop_c[2:-2, 2:-2]
    if interior.size == 0:
        interior = crop_c
    return float(np.percentile(interior, 99)), float(np.median(interior))


def module_inside(g_image_to_ground: np.ndarray, corners_en: np.ndarray, width: int, height: int, margin: float = 3.0) -> bool:
    ground_to_image = np.linalg.inv(g_image_to_ground)
    for east, north in corners_en:
        u, v = apply_h(ground_to_image, float(east), float(north))
        if u < margin or v < margin or u > width - 1 - margin or v > height - 1 - margin:
            return False
    return True
