"""Stage 4 tests: shape recognition, geometric correction, and object manipulation."""

from __future__ import annotations

import math

import numpy as np

from kaido_studio.core.models import (
    DrawingStyle,
    FreehandStroke,
    GeometricShape,
    Point2D,
    RGBAColor,
    ShapeType,
)
from kaido_studio.drawing.canvas import DrawingScene
from kaido_studio.shapes.manipulator import ShapeManipulator, create_preset_shape
from kaido_studio.shapes.recognizer import ShapeRecognizer


def _stroke(pts: list[tuple[float, float]]) -> FreehandStroke:
    return FreehandStroke(
        points=[Point2D(x, y, i / 30.0) for i, (x, y) in enumerate(pts)],
        style=DrawingStyle(color=RGBAColor(56, 189, 248, 255), thickness=6),
    )


def _interpolate_poly(
    corners: list[tuple[float, float]],
    steps_per_edge: int = 8,
    jitter: float = 0.0025,
) -> list[tuple[float, float]]:
    rng = np.random.default_rng(7)
    out: list[tuple[float, float]] = []
    for i in range(len(corners)):
        ax, ay = corners[i]
        bx, by = corners[(i + 1) % len(corners)]
        for s in range(steps_per_edge):
            t = s / steps_per_edge
            x = ax + (bx - ax) * t + float(rng.normal(0.0, jitter))
            y = ay + (by - ay) * t + float(rng.normal(0.0, jitter))
            out.append((x, y))
    out.append(out[0])
    return out


def test_recognize_line_circle_triangle_square_rectangle_polygon() -> None:
    aspect = 16.0 / 9.0
    rec = ShapeRecognizer(confidence_threshold=0.68, aspect_ratio=aspect)

    # 1. Line
    rng = np.random.default_rng(11)
    line_pts = [(0.2 + 0.03 * i, 0.3 + 0.015 * i + float(rng.normal(0, 0.002))) for i in range(18)]
    res_line = rec.recognize_and_correct(_stroke(line_pts))
    assert res_line is not None and res_line.shape_type == ShapeType.LINE

    # 2. Circle (isotropic visual circle in 16:9)
    circle_pts = []
    r_y = 0.20
    r_x = r_y / aspect
    for i in range(42):
        th = (2 * math.pi * i) / 40.0
        jitter = 1.0 + 0.03 * math.sin(i * 1.7)
        circle_pts.append((0.5 + r_x * jitter * math.cos(th), 0.5 + r_y * jitter * math.sin(th)))
    res_circle = rec.recognize_and_correct(_stroke(circle_pts))
    assert res_circle is not None and res_circle.shape_type == ShapeType.CIRCLE
    assert abs(res_circle.width * aspect - res_circle.height) < 0.02

    # 3. Triangle
    tri_pts = _interpolate_poly([(0.5, 0.2), (0.38, 0.7), (0.62, 0.7)])
    res_tri = rec.recognize_and_correct(_stroke(tri_pts))
    assert res_tri is not None and res_tri.shape_type == ShapeType.TRIANGLE
    assert len(res_tri.vertices) == 3

    # 4. Square (isotropic equal sides)
    half_y = 0.18
    half_x = half_y / aspect
    sq_pts = _interpolate_poly(
        [
            (0.5 - half_x, 0.5 - half_y),
            (0.5 + half_x, 0.5 - half_y),
            (0.5 + half_x, 0.5 + half_y),
            (0.5 - half_x, 0.5 + half_y),
        ]
    )
    res_sq = rec.recognize_and_correct(_stroke(sq_pts))
    assert res_sq is not None and res_sq.shape_type == ShapeType.SQUARE

    # 5. Rectangle (wide 2.2:1)
    rect_pts = _interpolate_poly(
        [
            (0.25, 0.35),
            (0.75, 0.35),
            (0.75, 0.65),
            (0.25, 0.65),
        ]
    )
    res_rect = rec.recognize_and_correct(_stroke(rect_pts))
    assert res_rect is not None and res_rect.shape_type == ShapeType.RECTANGLE

    # 6. Pentagon (5-sided convex polygon)
    pent_corners = []
    for k in range(5):
        ang = -math.pi / 2 + (2 * math.pi * k) / 5.0
        pent_corners.append((0.5 + (0.22 / aspect) * math.cos(ang), 0.5 + 0.22 * math.sin(ang)))
    pent_pts = _interpolate_poly(pent_corners, steps_per_edge=6, jitter=0.001)
    res_pent = rec.recognize_and_correct(_stroke(pent_pts))
    assert res_pent is not None and res_pent.shape_type == ShapeType.POLYGON


def test_artistic_freehand_strokes_are_preserved() -> None:
    rec = ShapeRecognizer(confidence_threshold=0.68, aspect_ratio=16.0 / 9.0)

    # S-curve wave
    wave = [(0.15 + 0.025 * i, 0.5 + 0.15 * math.sin(i * 0.45)) for i in range(28)]
    assert rec.recognize_and_correct(_stroke(wave)) is None

    # Tight spiral doodle (concave / open)
    spiral = []
    for i in range(45):
        t = i * 0.35
        r = 0.015 + 0.004 * i
        spiral.append((0.5 + r * math.cos(t), 0.5 + r * math.sin(t)))
    assert rec.recognize_and_correct(_stroke(spiral)) is None


def test_shape_manipulation_workflow_and_undo() -> None:
    scene = DrawingScene()
    manip = ShapeManipulator()
    style = DrawingStyle(color=RGBAColor(245, 158, 11, 255), thickness=5)
    square = create_preset_shape(ShapeType.SQUARE, Point2D(0.5, 0.5), size=0.25, style=style)
    scene.add_object(square)

    hit = manip.hit_test(scene, Point2D(0.5, 0.5))
    assert isinstance(hit, GeometricShape)
    manip.select_object(scene, hit.id)
    assert hit.selected is True

    # Move, resize, rotate, recolor
    assert manip.move_object(scene, hit.id, 0.1, -0.05) is True
    assert abs(hit.center.x - 0.6) < 1e-6
    assert manip.resize_object(scene, hit.id, 1.5, 1.2) is True
    assert abs(hit.width - hit.height * (9.0 / 16.0)) < 0.02 or hit.width > 0.14
    assert manip.rotate_object(scene, hit.id, 30.0) is True
    assert hit.rotation_deg == 30.0
    assert manip.update_style(scene, hit.id, color=RGBAColor(255, 0, 128), thickness=10) is True
    assert hit.style.thickness == 10

    # Render selection overlay
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    overlay = manip.render_selection_overlay(frame, scene)
    assert np.any(overlay > 0)

    # Delete & undo delete
    assert manip.delete_selected(scene) is True
    assert len(scene.objects) == 0
    assert scene.undo() is True
    assert len(scene.objects) == 1
