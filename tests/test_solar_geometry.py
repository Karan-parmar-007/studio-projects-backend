import math

import numpy as np

from app.services.solar.geometry import ground_to_image, image_to_ground, pixel_to_ground

CAMERA = {"fx": 758.33, "fy": 758.33, "cx": 320.0, "cy": 256.0, "offset_m": [0, 0, 0]}
CENTRE = (0.0, 0.0, 31.6)


def _ground(heading: float, u: float, v: float) -> tuple[float, float]:
    g = image_to_ground(ground_to_image(CAMERA, CENTRE, heading))
    return pixel_to_ground(g, u, v)


def test_nadir_pixel_maps_match_the_hand_check():
    cases = [
        (0, 320, 256, 0.0, 0.0),
        (0, 320 + 758.33, 256, 31.6, 0.0),
        (0, 320, 256 - 758.33, 0.0, 31.6),
        (90, 320 + 758.33, 256, 0.0, -31.6),
        (180, 320, 256 - 758.33, 0.0, -31.6),
    ]
    for heading, u, v, east, north in cases:
        got_e, got_n = _ground(heading, u, v)
        assert math.isclose(got_e, east, abs_tol=1e-6), (heading, u, v, got_e, east)
        assert math.isclose(got_n, north, abs_tol=1e-6), (heading, u, v, got_n, north)


def test_ground_round_trip():
    h = ground_to_image(CAMERA, CENTRE, 35.0, roll_deg=1.0, pitch_deg=-0.5)
    g = image_to_ground(h)
    u, v = 100.0, 200.0
    east, north = pixel_to_ground(g, u, v)
    back = h @ np.array([east, north, 1.0])
    assert math.isclose(back[0] / back[2], u, abs_tol=1e-6)
    assert math.isclose(back[1] / back[2], v, abs_tol=1e-6)
