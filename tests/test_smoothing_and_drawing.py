"""Stage 3 tests: stroke smoothing filters and smart drawing scene."""

from __future__ import annotations

import math

import numpy as np

from kaido_studio.core.models import DrawingStyle, Point2D, RGBAColor, SmoothingMethod
from kaido_studio.drawing.canvas import DrawingScene
from kaido_studio.drawing.smoothing import (
    KalmanFilter2D,
    MovingAverageFilter,
    OneEuroFilter,
    create_point_filter,
)


def test_smoothing_filters_reduce_jitter_while_tracking_motion() -> None:
    rng = np.random.default_rng(42)
    raw_points: list[Point2D] = []
    for i in range(40):
        t = i / 30.0
        true_x = 0.2 + 0.015 * i
        true_y = 0.5 + 0.02 * math.sin(i * 0.4)
        noisy_x = true_x + float(rng.normal(0.0, 0.008))
        noisy_y = true_y + float(rng.normal(0.0, 0.008))
        raw_points.append(Point2D(noisy_x, noisy_y, timestamp=t))

    for method in (
        SmoothingMethod.ONE_EURO,
        SmoothingMethod.KALMAN,
        SmoothingMethod.MOVING_AVERAGE,
    ):
        flt = create_point_filter(method)
        filtered = [flt.filter(pt) for pt in raw_points]
        assert len(filtered) == len(raw_points)
        # Second-order differences (jitter energy) should drop compared to raw
        raw_accel = sum(
            abs(raw_points[i + 2].y - 2 * raw_points[i + 1].y + raw_points[i].y)
            for i in range(len(raw_points) - 2)
        )
        flt_accel = sum(
            abs(filtered[i + 2].y - 2 * filtered[i + 1].y + filtered[i].y)
            for i in range(len(filtered) - 2)
        )
        assert flt_accel < raw_accel * 0.65

    # One Euro responds faster to sudden jump than heavy Moving Average
    euro = OneEuroFilter(min_cutoff=1.4, beta=4.0)
    ma = MovingAverageFilter(window_size=8)
    for i in range(10):
        p = Point2D(0.2, 0.5, timestamp=i / 30.0)
        euro.filter(p)
        ma.filter(p)
    jump = Point2D(0.7, 0.5, timestamp=10 / 30.0)
    euro_out = euro.filter(jump)
    ma_out = ma.filter(jump)
    assert euro_out.x > ma_out.x

    kalman = KalmanFilter2D()
    p0 = kalman.filter(Point2D(0.1, 0.1, timestamp=0.0))
    assert p0.x == 0.1
    kalman.reset()
    assert kalman.filter(Point2D(0.9, 0.9, timestamp=1.0)).x == 0.9


def test_drawing_scene_stroke_undo_redo_and_dark_color_rendering() -> None:
    scene = DrawingScene(min_point_delta=0.001)
    # Very dark navy color that legacy `threshold(gray, 50)` dropped!
    dark_style = DrawingStyle(color=RGBAColor(12, 18, 28, 255), thickness=8, opacity=1.0)
    scene.begin_stroke(Point2D(0.1, 0.5, 0.0), dark_style)
    for step in range(1, 15):
        scene.append_stroke_point(Point2D(0.1 + step * 0.05, 0.5, step / 30.0))
    obj = scene.finish_stroke(auto_correct=False)
    assert obj is not None
    assert len(scene.objects) == 1
    assert scene.can_undo()

    # Render onto bright gray background at two different resolutions (480p and 720p)
    bg_480 = np.full((480, 640, 3), 200, dtype=np.uint8)
    out_480 = scene.render_composite(bg_480)
    assert out_480.shape == (480, 640, 3)
    # Center line pixels must visibly darken from 200 toward (28, 18, 12)
    assert int(out_480[240, 320, 2]) < 50

    bg_720 = np.full((720, 1280, 3), 200, dtype=np.uint8)
    out_720 = scene.render_composite(bg_720)
    assert out_720.shape == (720, 1280, 3)
    assert int(out_720[360, 640, 2]) < 50

    assert scene.undo() is True
    assert len(scene.objects) == 0
    assert scene.can_redo() is True
    assert scene.redo() is True
    assert len(scene.objects) == 1

    assert scene.clear() is True
    assert len(scene.objects) == 0
    assert scene.undo() is True
    assert len(scene.objects) == 1


def test_spatial_eraser_splits_stroke_as_single_undo_step() -> None:
    scene = DrawingScene(min_point_delta=0.001)
    scene.set_filter(MovingAverageFilter(window_size=1))
    style = DrawingStyle(color=RGBAColor(255, 255, 255, 255), thickness=6)
    scene.begin_stroke(Point2D(0.1, 0.5, 0.0), style)
    for i in range(1, 21):
        scene.append_stroke_point(Point2D(0.1 + i * 0.04, 0.5, i / 30.0))
    scene.finish_stroke(auto_correct=False)
    assert len(scene.objects) == 1

    scene.begin_erase_session()
    erased1 = scene.erase_at(Point2D(0.48, 0.5), radius_norm=0.06)
    scene.erase_at(Point2D(0.52, 0.5), radius_norm=0.06)
    scene.end_erase_session()

    assert erased1 is True
    assert len(scene.objects) == 2  # Split cleanly into left & right stroke fragments

    # Single undo restores the whole original unsplit stroke
    assert scene.undo() is True
    assert len(scene.objects) == 1
