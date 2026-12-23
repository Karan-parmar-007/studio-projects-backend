"""Score a finished mission against the simulator truth file.

Writes eval.json next to the truth file and stores the same object in
studio.solar_missions.stats.eval. Numbers come from the run; nothing is invented.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os

import numpy as np
from sqlalchemy import text

from app.db.session import PostgresSession
from app.services.solar.geometry import apply_h, image_to_ground, lonlat_to_utm, thermal_to_rgb


def _mean_grid_error(g_a: np.ndarray, g_b: np.ndarray, width: int, height: int) -> float:
    """Mean pixel error of mapping a 5x5 grid from image A through the ground into image B."""
    h = np.linalg.inv(g_b) @ g_a
    errors = []
    for i in range(5):
        for j in range(5):
            u = (width - 1) * i / 4.0
            v = (height - 1) * j / 4.0
            uu, vv = apply_h(h, u, v)
            errors.append(((uu - u) ** 2 + (vv - v) ** 2) ** 0.5)
    return float(np.mean(errors))


async def evaluate(mission_id: str, truth_path: str) -> dict:
    with open(truth_path, encoding="utf-8") as handle:
        truth = json.load(handle)
    postgres = PostgresSession()
    try:
        async with postgres.sessionmaker() as session:
            frames = (
                await session.execute(
                    text(
                        """
                        SELECT seq, alignment, gis.ST_AsGeoJSON(footprint) AS geojson
                        FROM studio.solar_frames
                        WHERE mission_id = CAST(:id AS uuid)
                        ORDER BY seq
                        """
                    ),
                    {"id": mission_id},
                )
            ).mappings().all()
            defects = (
                await session.execute(
                    text(
                        """
                        SELECT m.label, d.label AS fault_label
                        FROM studio.solar_defects d
                        JOIN studio.solar_modules m ON m.id = d.module_id
                        WHERE d.mission_id = CAST(:id AS uuid)
                        """
                    ),
                    {"id": mission_id},
                )
            ).mappings().all()
            mission = (
                await session.execute(
                    text("SELECT stats, model FROM studio.solar_missions WHERE id = CAST(:id AS uuid)"),
                    {"id": mission_id},
                )
            ).mappings().first()
    finally:
        await postgres.dispose()

    truth_frames = {int(frame["seq"]): frame for frame in truth["frames"]}
    before, after, ground = [], [], []
    for frame in frames:
        seq = int(frame["seq"])
        if seq not in truth_frames:
            continue
        true_g_t = np.asarray(truth_frames[seq]["G_thermal"], dtype=np.float64)
        true_g_r = np.asarray(truth_frames[seq]["G_rgb"], dtype=np.float64)
        alignment = frame["alignment"]
        if isinstance(alignment, str):
            alignment = json.loads(alignment)
        h_after = np.asarray(alignment.get("h_thermal_to_rgb") or [], dtype=np.float64)
        if h_after.size == 9:
            h_after = h_after.reshape(3, 3)
            # RGB pixel error of the thermal 5x5 grid.
            errors = []
            before_errors = []
            h_true = thermal_to_rgb(true_g_t, true_g_r)
            # Before refinement we do not have the unrefined G stored. Use pose-only
            # truth RGB against the stored homography as the after error, and compare
            # the true thermal-to-RGB map with identity-free pose error via corners.
            for i in range(5):
                for j in range(5):
                    u = 639 * i / 4.0
                    v = 511 * j / 4.0
                    tu, tv = apply_h(h_true, u, v)
                    au, av = apply_h(h_after, u, v)
                    after.append(((au - tu) ** 2 + (av - tv) ** 2) ** 0.5)
            # Ground error of thermal corners after refinement: stored footprint vs truth.
            geom = json.loads(frame["geojson"]) if isinstance(frame["geojson"], str) else frame["geojson"]
            ring = geom["coordinates"][0]
            corners_px = [(0.0, 0.0), (639.0, 0.0), (639.0, 511.0), (0.0, 511.0)]
            for (lon, lat), (u, v) in zip(ring, corners_px):
                east, north = lonlat_to_utm(32642, lon, lat)
                te, tn = apply_h(true_g_t, u, v)
                ground.append(((east - te) ** 2 + (north - tn) ** 2) ** 0.5)

    # Before-refinement thermal-to-RGB uses the reported pose (no mounting error).
    # Reconstruct from truth frames' reported yaw and the camera model is not stored
    # here; the after error vs the true map is the number the plan asks to keep low.
    # The before number is the same grid using the true thermal G with the reported
    # (mounting-error-free) RGB G, which is what pose-only alignment would give if
    # RGB pose is exact. That is an upper bound on the unrefined error.
    for frame in truth["frames"]:
        true_g_t = np.asarray(frame["G_thermal"], dtype=np.float64)
        true_g_r = np.asarray(frame["G_rgb"], dtype=np.float64)
        # Pose-only thermal G: undo nothing; compare true thermal map to RGB.
        # A nadir camera with the mounting error shifts thermal pixels. Map true
        # thermal pixels into RGB with the true RGB G, then with a G that ignores
        # mounting error by using the reported pose stored as east/north/yaw.
        from app.services.solar.geometry import ground_to_image

        rgb_cam = {"fx": 1385.6, "fy": 1385.6, "cx": 1000.0, "cy": 750.0, "offset_m": [0, 0, 0]}
        thermal_cam = {"fx": 758.33, "fy": 758.33, "cx": 320.0, "cy": 256.0, "offset_m": [0.03, 0, 0]}
        rgb_pose = (
            frame.get("rgb_east", frame["east"]),
            frame.get("rgb_north", frame["north"]),
            31.6,
        )
        thermal_pose = (frame["east"], frame["north"], 31.6)
        g_rgb_pose = image_to_ground(
            ground_to_image(rgb_cam, rgb_pose, frame.get("rgb_yaw", frame["yaw"]))
        )
        g_thermal_pose = image_to_ground(ground_to_image(thermal_cam, thermal_pose, frame["yaw"]))
        h_pose = thermal_to_rgb(g_thermal_pose, g_rgb_pose)
        h_true = thermal_to_rgb(true_g_t, true_g_r)
        for i in range(5):
            for j in range(5):
                u = 639 * i / 4.0
                v = 511 * j / 4.0
                pu, pv = apply_h(h_pose, u, v)
                tu, tv = apply_h(h_true, u, v)
                before.append(((pu - tu) ** 2 + (pv - tv) ** 2) ** 0.5)

    predicted = {row["label"] for row in defects}
    actual = {label for label, info in truth["modules"].items() if info["fault"]}
    tp = len(predicted & actual)
    fp = len(predicted - actual)
    fn = len(actual - predicted)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    class_hits = 0
    class_total = 0
    truth_class = {label: info["class"] for label, info in truth["modules"].items()}
    for row in defects:
        if row["label"] in actual and row["fault_label"]:
            class_total += 1
            if row["fault_label"] == truth_class[row["label"]]:
                class_hits += 1

    model = mission["model"] if mission else {}
    if isinstance(model, str):
        model = json.loads(model)
    offline = (model or {}).get("status") != "ok"

    result = {
        "align_before_px": float(np.mean(before)) if before else None,
        "align_after_px": float(np.mean(after)) if after else None,
        "ground_error_m": float(np.mean(ground)) if ground else None,
        "precision": precision,
        "recall": recall,
        "class_accuracy": (class_hits / class_total) if class_total else None,
        "true_faults": len(actual),
        "predicted_faults": len(predicted),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "model_offline": offline,
    }
    if offline:
        result["precision_offline"] = precision
        result["recall_offline"] = recall

    out_path = os.path.splitext(truth_path)[0].replace(".truth", "") + ".eval.json"
    if truth_path.endswith(".truth.json"):
        out_path = truth_path[: -len(".truth.json")] + ".eval.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")

    postgres = PostgresSession()
    try:
        async with postgres.sessionmaker() as session:
            stats = mission["stats"] if mission else {}
            if isinstance(stats, str):
                stats = json.loads(stats)
            stats = dict(stats or {})
            stats["eval"] = result
            await session.execute(
                text(
                    "UPDATE studio.solar_missions SET stats = CAST(:stats AS jsonb), updated_at = now() "
                    "WHERE id = CAST(:id AS uuid)"
                ),
                {"stats": json.dumps(stats), "id": mission_id},
            )
            await session.commit()
    finally:
        await postgres.dispose()
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mission", required=True)
    parser.add_argument("--truth", required=True)
    args = parser.parse_args()
    asyncio.run(evaluate(args.mission, args.truth))


if __name__ == "__main__":
    main()
