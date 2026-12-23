import math

from app.services.solar.sync import SyncError, pair_events, sample_pose, unwrap_degrees
import numpy as np
import pytest


def test_pairs_nearest_rgb_within_250_ms():
    rows = [
        {"seq": "1", "sensor": "rgb", "time_utc": "2026-01-01T00:00:00.000Z", "file": "rgb/0001.jpg"},
        {"seq": "1", "sensor": "thermal", "time_utc": "2026-01-01T00:00:00.080Z", "file": "thermal/0001.tif"},
        {"seq": "2", "sensor": "thermal", "time_utc": "2026-01-01T00:00:01.000Z", "file": "thermal/0002.tif"},
    ]
    pairs, unpaired = pair_events(rows)
    assert len(pairs) == 1
    assert pairs[0].rgb_file == "rgb/0001.jpg"
    assert unpaired == 1
    assert math.isclose(pairs[0].pair_dt_ms, 80.0, abs_tol=0.01)


def test_events_out_of_order_still_pair():
    rows = [
        {"seq": "2", "sensor": "thermal", "time_utc": "2026-01-01T00:00:01.050Z", "file": "thermal/0002.tif"},
        {"seq": "1", "sensor": "rgb", "time_utc": "2026-01-01T00:00:00.000Z", "file": "rgb/0001.jpg"},
        {"seq": "2", "sensor": "rgb", "time_utc": "2026-01-01T00:00:01.000Z", "file": "rgb/0002.jpg"},
        {"seq": "1", "sensor": "thermal", "time_utc": "2026-01-01T00:00:00.040Z", "file": "thermal/0001.tif"},
    ]
    pairs, unpaired = pair_events(rows)
    assert [pair.seq for pair in pairs] == [1, 2]
    assert unpaired == 0


def test_yaw_unwrap_crosses_north():
    values = unwrap_degrees(np.array([359.0, 1.0]))
    assert values[1] - values[0] == pytest.approx(2.0)


def test_gap_is_rejected():
    track = [
        {"time_utc": "2026-01-01T00:00:00.000Z", "lat": 27.53, "lon": 71.91, "height_m": 100, "fix_q": 1},
        {"time_utc": "2026-01-01T00:00:01.000Z", "lat": 27.53, "lon": 71.91, "height_m": 100, "fix_q": 1},
    ]
    attitude = [
        {"time_utc": "2026-01-01T00:00:00.000Z", "roll_deg": 0, "pitch_deg": 0, "yaw_deg": 0},
        {"time_utc": "2026-01-01T00:00:01.000Z", "roll_deg": 0, "pitch_deg": 0, "yaw_deg": 0},
    ]
    ranges = [
        {"time_utc": "2026-01-01T00:00:00.000Z", "range_m": 31.6},
        {"time_utc": "2026-01-01T00:00:01.000Z", "range_m": 31.6},
    ]
    with pytest.raises(SyncError):
        sample_pose(0.6, track, attitude, ranges, 32642)


def test_linear_track_interpolates():
    track = [
        {"time_utc": "2026-01-01T00:00:00.000Z", "lat": 27.53, "lon": 71.91, "height_m": 100, "fix_q": 1},
        {"time_utc": "2026-01-01T00:00:00.200Z", "lat": 27.5301, "lon": 71.91, "height_m": 102, "fix_q": 1},
    ]
    attitude = [
        {"time_utc": "2026-01-01T00:00:00.000Z", "roll_deg": 0, "pitch_deg": 0, "yaw_deg": 10},
        {"time_utc": "2026-01-01T00:00:00.200Z", "roll_deg": 0, "pitch_deg": 0, "yaw_deg": 10},
    ]
    ranges = [
        {"time_utc": "2026-01-01T00:00:00.000Z", "range_m": 30},
        {"time_utc": "2026-01-01T00:00:00.200Z", "range_m": 32},
    ]
    pose = sample_pose(
        __import__("app.services.solar.sync", fromlist=["parse_time"]).parse_time("2026-01-01T00:00:00.100Z"),
        track,
        attitude,
        ranges,
        32642,
    )
    assert math.isclose(pose["height_m"], 101.0, abs_tol=1e-5)
    assert math.isclose(pose["range_m"], 31.0, abs_tol=1e-5)
    assert pose["fix_quality"] == 1
