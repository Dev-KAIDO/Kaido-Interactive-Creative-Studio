"""Hybrid vector scene graph + cached BGRA raster renderer with undo/redo & spatial eraser."""

from __future__ import annotations

import math
from collections import deque
from copy import deepcopy
from typing import Protocol

import cv2
import numpy as np

from kaido_studio.core.models import (
    DrawingStyle,
    FreehandStroke,
    GeometricShape,
    Point2D,
    SceneObject,
    ShapeType,
)
from kaido_studio.drawing.smoothing import OneEuroFilter, PointFilter


class ShapeRecognizerProtocol(Protocol):
    """Protocol decoupling stroke completion from concrete shape analysis."""

    def recognize_and_correct(self, stroke: FreehandStroke) -> GeometricShape | None: ...


def _point_to_segment_distance(p: Point2D, a: Point2D, b: Point2D) -> float:
    vx, vy = b.x - a.x, b.y - a.y
    wx, wy = p.x - a.x, p.y - a.y
    seg_len_sq = vx * vx + vy * vy
    if seg_len_sq <= 1e-12:
        return math.hypot(wx, wy)
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / seg_len_sq))
    proj_x = a.x + t * vx
    proj_y = a.y + t * vy
    return math.hypot(p.x - proj_x, p.y - proj_y)


def _rotate_point(pt: Point2D, center: Point2D, angle_deg: float) -> Point2D:
    if abs(angle_deg) < 1e-4:
        return pt
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    dx, dy = pt.x - center.x, pt.y - center.y
    return Point2D(center.x + dx * c - dy * s, center.y + dx * s + dy * c, pt.timestamp)


def _shape_polyline_points(shape: GeometricShape) -> list[Point2D]:
    """Compute world-space perimeter points (normalized [0..1]) for a GeometricShape."""
    if shape.shape_type == ShapeType.LINE and shape.line_start and shape.line_end:
        return [shape.line_start, shape.line_end]

    if shape.shape_type in (ShapeType.TRIANGLE, ShapeType.POLYGON) and shape.vertices:
        return [_rotate_point(v, shape.center, shape.rotation_deg) for v in shape.vertices]

    if shape.shape_type in (ShapeType.RECTANGLE, ShapeType.SQUARE):
        hw = shape.width * 0.5
        hh = shape.height * 0.5
        cx, cy = shape.center.x, shape.center.y
        corners = [
            Point2D(cx - hw, cy - hh),
            Point2D(cx + hw, cy - hh),
            Point2D(cx + hw, cy + hh),
            Point2D(cx - hw, cy + hh),
        ]
        return [_rotate_point(pt, shape.center, shape.rotation_deg) for pt in corners]

    if shape.shape_type == ShapeType.CIRCLE:
        rx = shape.width * 0.5
        ry = shape.height * 0.5
        pts: list[Point2D] = []
        for idx in range(48):
            theta = (2.0 * math.pi * idx) / 48.0
            pt = Point2D(
                shape.center.x + rx * math.cos(theta),
                shape.center.y + ry * math.sin(theta),
            )
            pts.append(_rotate_point(pt, shape.center, shape.rotation_deg))
        return pts

    return []


def render_scene_object(canvas_bgra: np.ndarray, obj: SceneObject, width: int, height: int) -> None:
    """Render a FreehandStroke or GeometricShape cleanly onto a BGRA canvas."""
    eff_color = obj.style.effective_color()
    bgra = eff_color.to_bgra()
    thickness = max(1, int(round(obj.style.thickness * (min(width, height) / 720.0))))

    if isinstance(obj, FreehandStroke):
        if not obj.points:
            return
        pts = np.array(
            [[int(round(p.x * width)), int(round(p.y * height))] for p in obj.points],
            dtype=np.int32,
        )
        if len(pts) == 1:
            cv2.circle(canvas_bgra, tuple(pts[0]), max(1, thickness // 2), bgra, -1, cv2.LINE_AA)
            return

        if obj.style.rainbow:
            for idx in range(len(pts) - 1):
                hue = int((idx * 11) % 180)
                hsv = np.uint8([[[hue, 235, 255]]])
                bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
                seg_color = (int(bgr[0]), int(bgr[1]), int(bgr[2]), eff_color.a)
                cv2.line(
                    canvas_bgra,
                    tuple(pts[idx]),
                    tuple(pts[idx + 1]),
                    seg_color,
                    thickness,
                    cv2.LINE_AA,
                )
        else:
            cv2.polylines(
                canvas_bgra,
                [pts],
                isClosed=False,
                color=bgra,
                thickness=thickness,
                lineType=cv2.LINE_AA,
            )
        return

    # GeometricShape rendering
    if obj.shape_type == ShapeType.LINE and obj.line_start and obj.line_end:
        p1 = (int(round(obj.line_start.x * width)), int(round(obj.line_start.y * height)))
        p2 = (int(round(obj.line_end.x * width)), int(round(obj.line_end.y * height)))
        cv2.line(canvas_bgra, p1, p2, bgra, thickness, cv2.LINE_AA)
        return

    if obj.shape_type == ShapeType.CIRCLE and abs(obj.width - obj.height) < 1e-4:
        center = (int(round(obj.center.x * width)), int(round(obj.center.y * height)))
        rx = max(2, int(round(obj.width * 0.5 * width)))
        ry = max(2, int(round(obj.height * 0.5 * height)))
        cv2.ellipse(
            canvas_bgra,
            center,
            (rx, ry),
            obj.rotation_deg,
            0,
            360,
            bgra,
            thickness,
            cv2.LINE_AA,
        )
        return

    poly_pts = _shape_polyline_points(obj)
    if len(poly_pts) >= 2:
        pts = np.array(
            [[int(round(p.x * width)), int(round(p.y * height))] for p in poly_pts],
            dtype=np.int32,
        )
        cv2.polylines(
            canvas_bgra, [pts], isClosed=True, color=bgra, thickness=thickness, lineType=cv2.LINE_AA
        )


class DrawingScene:
    """Manages active air/mouse strokes, committed objects, undo/redo, and cached BGRA rendering."""

    def __init__(self, max_undo_steps: int = 60, min_point_delta: float = 0.0025) -> None:
        self.objects: list[SceneObject] = []
        self.active_stroke: FreehandStroke | None = None
        self.min_point_delta = min_point_delta
        self._filter: PointFilter = OneEuroFilter()
        self._undo_stack: deque[list[SceneObject]] = deque(maxlen=max_undo_steps)
        self._redo_stack: deque[list[SceneObject]] = deque(maxlen=max_undo_steps)
        self._cached_bgra: np.ndarray | None = None
        self._cached_size: tuple[int, int] = (0, 0)
        self._dirty: bool = True
        self._erase_snapshot_taken: bool = False

    def set_filter(self, point_filter: PointFilter) -> None:
        self._filter = point_filter

    def mark_dirty(self) -> None:
        self._dirty = True

    def push_undo_snapshot(self) -> None:
        self._undo_stack.append(deepcopy(self.objects))
        self._redo_stack.clear()

    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        self._redo_stack.append(deepcopy(self.objects))
        self.objects = self._undo_stack.pop()
        self._dirty = True
        return True

    def redo(self) -> bool:
        if not self._redo_stack:
            return False
        self._undo_stack.append(deepcopy(self.objects))
        self.objects = self._redo_stack.pop()
        self._dirty = True
        return True

    def begin_stroke(self, point: Point2D, style: DrawingStyle) -> None:
        self._filter.reset()
        smoothed = self._filter.filter(point)
        self.active_stroke = FreehandStroke(points=[smoothed], style=deepcopy(style))

    def append_stroke_point(self, point: Point2D) -> Point2D | None:
        if self.active_stroke is None:
            return None
        smoothed = self._filter.filter(point)
        last = self.active_stroke.points[-1]
        if last.distance_to(smoothed) >= self.min_point_delta:
            self.active_stroke.points.append(smoothed)
            return smoothed
        return None

    def finish_stroke(
        self,
        recognizer: ShapeRecognizerProtocol | None = None,
        auto_correct: bool = True,
        min_points: int = 2,
    ) -> SceneObject | None:
        if self.active_stroke is None:
            return None
        stroke = self.active_stroke
        self.active_stroke = None
        self._filter.reset()

        if len(stroke.points) < max(1, min_points):
            return None

        self.push_undo_snapshot()
        committed: SceneObject = stroke
        if auto_correct and recognizer is not None:
            corrected = recognizer.recognize_and_correct(stroke)
            if corrected is not None:
                committed = corrected

        self.objects.append(committed)
        self._dirty = True
        return committed

    def cancel_active_stroke(self) -> None:
        self.active_stroke = None
        self._filter.reset()

    def add_object(self, obj: SceneObject) -> None:
        self.push_undo_snapshot()
        self.objects.append(obj)
        self._dirty = True

    def clear(self) -> bool:
        if not self.objects and self.active_stroke is None:
            return False
        self.active_stroke = None
        self.push_undo_snapshot()
        self.objects.clear()
        self._dirty = True
        return True

    def begin_erase_session(self) -> None:
        self._erase_snapshot_taken = False

    def end_erase_session(self) -> None:
        self._erase_snapshot_taken = False

    def erase_at(self, point: Point2D, radius_norm: float) -> bool:
        """
        Erase stroke segments or shapes intersecting (point, radius_norm).

        Splits freehand strokes cleanly when erased in the middle rather than wiping
        the whole stroke or painting opaque black pixels like legacy drawForFingers.py.
        """
        erased_any = False
        new_objects: list[SceneObject] = []

        for obj in self.objects:
            if isinstance(obj, FreehandStroke):
                kept_segments: list[list[Point2D]] = []
                current_seg: list[Point2D] = []
                hit_this_stroke = False

                for idx, pt in enumerate(obj.points):
                    pt_hit = pt.distance_to(point) <= radius_norm
                    seg_hit = (
                        idx > 0
                        and _point_to_segment_distance(point, obj.points[idx - 1], pt)
                        <= radius_norm
                    )
                    if pt_hit or seg_hit:
                        hit_this_stroke = True
                        if len(current_seg) >= 2:
                            kept_segments.append(current_seg)
                        current_seg = []
                    else:
                        current_seg.append(pt)

                if len(current_seg) >= 2:
                    kept_segments.append(current_seg)

                if hit_this_stroke:
                    erased_any = True
                    for seg in kept_segments:
                        new_objects.append(FreehandStroke(points=seg, style=deepcopy(obj.style)))
                else:
                    new_objects.append(obj)
            else:
                if self._shape_hits_eraser(obj, point, radius_norm):
                    erased_any = True
                else:
                    new_objects.append(obj)

        if erased_any:
            if not self._erase_snapshot_taken:
                self.push_undo_snapshot()
                self._erase_snapshot_taken = True
            self.objects = new_objects
            self._dirty = True
        return erased_any

    @staticmethod
    def _shape_hits_eraser(shape: GeometricShape, point: Point2D, radius_norm: float) -> bool:
        if shape.shape_type == ShapeType.LINE and shape.line_start and shape.line_end:
            return (
                _point_to_segment_distance(point, shape.line_start, shape.line_end) <= radius_norm
            )
        pts = _shape_polyline_points(shape)
        if not pts:
            return shape.center.distance_to(point) <= radius_norm
        for idx in range(len(pts)):
            a = pts[idx]
            b = pts[(idx + 1) % len(pts)]
            if _point_to_segment_distance(point, a, b) <= radius_norm:
                return True
        return False

    def get_committed_bgra(self, width: int, height: int) -> np.ndarray:
        """Return cached BGRA raster of committed objects, rebuilding only when dirty."""
        w = max(1, int(width))
        h = max(1, int(height))
        if self._dirty or self._cached_bgra is None or self._cached_size != (w, h):
            layer = np.zeros((h, w, 4), dtype=np.uint8)
            for obj in self.objects:
                render_scene_object(layer, obj, w, h)
            self._cached_bgra = layer
            self._cached_size = (w, h)
            self._dirty = False
        return self._cached_bgra

    def render_composite(self, base_bgr: np.ndarray) -> np.ndarray:
        """Composite committed layer + active live stroke onto base BGR frame."""
        if base_bgr is None or base_bgr.size == 0:
            return base_bgr
        h, w = base_bgr.shape[:2]
        committed = self.get_committed_bgra(w, h)
        if self.active_stroke is not None:
            layer = committed.copy()
            render_scene_object(layer, self.active_stroke, w, h)
        else:
            layer = committed

        alpha = layer[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
        if not np.any(alpha):
            return base_bgr
        fg_bgr = layer[:, :, :3].astype(np.float32)
        bg_bgr = base_bgr.astype(np.float32)
        out = fg_bgr * alpha + bg_bgr * (1.0 - alpha)
        return np.clip(out, 0, 255).astype(np.uint8)
