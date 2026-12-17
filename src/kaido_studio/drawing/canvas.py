"""Hybrid vector scene graph + cached BGRA raster renderer with undo/redo & spatial eraser."""

from __future__ import annotations

import math
from collections import deque
from copy import deepcopy
from typing import Protocol

import cv2
import numpy as np

from kaido_studio.core.models import (
    THREE_D_SHAPE_TYPES,
    BrushStyle,
    DrawingStyle,
    FreehandStroke,
    GeometricShape,
    Point2D,
    SceneObject,
    ShapeType,
)
from kaido_studio.drawing.render_3d import (
    compute_extrude_offset,
    render_3d_shape,
    render_extruded_polyline,
    render_neon_tube_stroke,
)
from kaido_studio.drawing.smoothing import OneEuroFilter, PointFilter


def _build_hsv_lut() -> tuple[tuple[int, int, int], ...]:
    arr = np.zeros((180, 1, 3), dtype=np.uint8)
    arr[:, 0, 0] = np.arange(180, dtype=np.uint8)
    arr[:, 0, 1] = 235
    arr[:, 0, 2] = 255
    bgr = cv2.cvtColor(arr, cv2.COLOR_HSV2BGR)[:, 0, :]
    return tuple((int(b), int(g), int(r)) for b, g, r in bgr)


_RAINBOW_BGR_LUT: tuple[tuple[int, int, int], ...] = _build_hsv_lut()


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


def _rotate_point(
    pt: Point2D,
    center: Point2D,
    angle_deg: float,
    aspect_ratio: float = 1.0,
) -> Point2D:
    if abs(angle_deg) < 1e-4:
        return pt
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    ar = max(0.25, float(aspect_ratio))
    dx_iso = (pt.x - center.x) * ar
    dy_iso = pt.y - center.y
    rx_iso = dx_iso * c - dy_iso * s
    ry_iso = dx_iso * s + dy_iso * c
    return Point2D(center.x + rx_iso / ar, center.y + ry_iso, pt.timestamp)


def _shape_polyline_points(
    shape: GeometricShape,
    aspect_ratio: float = 1.0,
) -> list[Point2D]:
    """Compute world-space perimeter points (normalized [0..1]) for a GeometricShape."""
    if shape.shape_type == ShapeType.LINE and shape.line_start and shape.line_end:
        return [shape.line_start, shape.line_end]

    if shape.shape_type in (ShapeType.TRIANGLE, ShapeType.POLYGON) and shape.vertices:
        return [
            _rotate_point(v, shape.center, shape.rotation_deg, aspect_ratio) for v in shape.vertices
        ]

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
        return [_rotate_point(pt, shape.center, shape.rotation_deg, aspect_ratio) for pt in corners]

    if shape.shape_type in (ShapeType.CIRCLE, ShapeType.ELLIPSE):
        rx = shape.width * 0.5
        ry = shape.height * 0.5
        pts: list[Point2D] = []
        for idx in range(48):
            theta = (2.0 * math.pi * idx) / 48.0
            pt = Point2D(
                shape.center.x + rx * math.cos(theta),
                shape.center.y + ry * math.sin(theta),
            )
            pts.append(_rotate_point(pt, shape.center, shape.rotation_deg, aspect_ratio))
        return pts

    if shape.shape_type == ShapeType.ARROW and shape.vertices:
        return [
            _rotate_point(v, shape.center, shape.rotation_deg, aspect_ratio) for v in shape.vertices
        ]

    if shape.shape_type in THREE_D_SHAPE_TYPES:
        hw = shape.width * 0.52
        hh = shape.height * 0.52
        cx, cy = shape.center.x, shape.center.y
        corners = [
            Point2D(cx - hw, cy - hh),
            Point2D(cx + hw, cy - hh),
            Point2D(cx + hw, cy + hh),
            Point2D(cx - hw, cy + hh),
        ]
        return [_rotate_point(pt, shape.center, shape.rotation_deg, aspect_ratio) for pt in corners]

    return []


def render_scene_object(canvas_bgra: np.ndarray, obj: SceneObject, width: int, height: int) -> None:
    """Render a FreehandStroke or GeometricShape (2D or 3D) cleanly onto a BGRA canvas."""
    eff_color = obj.style.effective_color()
    bgra = eff_color.to_bgra()
    thickness = max(1, int(round(obj.style.thickness * (min(width, height) / 720.0))))
    bstyle = getattr(obj.style, "brush_style", BrushStyle.STANDARD)
    eff_depth = max(
        float(getattr(obj, "depth_3d", 0.0)), float(getattr(obj.style, "depth_3d", 0.0))
    )
    rainbow_lut = _RAINBOW_BGR_LUT if obj.style.rainbow else None

    if isinstance(obj, FreehandStroke):
        if not obj.points:
            return
        pts = np.array(
            [[int(round(p.x * width)), int(round(p.y * height))] for p in obj.points],
            dtype=np.int32,
        )
        if bstyle == BrushStyle.NEON_TUBE_3D:
            render_neon_tube_stroke(
                canvas_bgra, pts, bgra, thickness, closed=False, rainbow_lut=rainbow_lut
            )
            return
        if bstyle == BrushStyle.EXTRUDE_3D or eff_depth > 0.005:
            dx_px, dy_px = compute_extrude_offset(
                width, height, max(0.03, eff_depth), obj.tilt_x, obj.tilt_y
            )
            render_extruded_polyline(
                canvas_bgra,
                pts,
                bgra,
                thickness,
                dx_px,
                dy_px,
                closed=False,
                rainbow_lut=rainbow_lut,
            )
            return

        if len(pts) == 1:
            cv2.circle(canvas_bgra, tuple(pts[0]), max(1, thickness // 2), bgra, -1, cv2.LINE_AA)
            return

        if obj.style.rainbow:
            for idx in range(len(pts) - 1):
                bgr = _RAINBOW_BGR_LUT[(idx * 11) % 180]
                seg_color = (bgr[0], bgr[1], bgr[2], eff_color.a)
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

    # GeometricShape 3D solid rendering
    if obj.shape_type in THREE_D_SHAPE_TYPES:
        render_3d_shape(canvas_bgra, obj, width, height, bgra, thickness)
        return

    # GeometricShape 2D or Extruded 3D / Neon Tube 3D rendering
    is_tube = bstyle == BrushStyle.NEON_TUBE_3D
    is_extruded = (not is_tube) and (bstyle == BrushStyle.EXTRUDE_3D or eff_depth > 0.005)
    if obj.shape_type == ShapeType.LINE and obj.line_start and obj.line_end:
        pts_l = np.array(
            [
                [int(round(obj.line_start.x * width)), int(round(obj.line_start.y * height))],
                [int(round(obj.line_end.x * width)), int(round(obj.line_end.y * height))],
            ],
            dtype=np.int32,
        )
        if is_extruded:
            dx_px, dy_px = compute_extrude_offset(
                width, height, max(0.03, eff_depth), obj.tilt_x, obj.tilt_y
            )
            render_extruded_polyline(
                canvas_bgra,
                pts_l,
                bgra,
                thickness,
                dx_px,
                dy_px,
                closed=False,
                rainbow_lut=rainbow_lut,
            )
        elif is_tube:
            render_neon_tube_stroke(
                canvas_bgra, pts_l, bgra, thickness, closed=False, rainbow_lut=rainbow_lut
            )
        else:
            cv2.line(canvas_bgra, tuple(pts_l[0]), tuple(pts_l[1]), bgra, thickness, cv2.LINE_AA)
        return

    aspect = width / float(max(1, height))
    if obj.shape_type == ShapeType.ARROW and len(obj.vertices) >= 4:
        pts_rot = _shape_polyline_points(obj, aspect_ratio=aspect)
        px_pts = [(int(round(p.x * width)), int(round(p.y * height))) for p in pts_rot]
        if is_extruded:
            dx_px, dy_px = compute_extrude_offset(
                width, height, max(0.03, eff_depth), obj.tilt_x, obj.tilt_y
            )
            for a, b in ((px_pts[0], px_pts[1]), (px_pts[2], px_pts[1]), (px_pts[3], px_pts[1])):
                seg = np.array([a, b], dtype=np.int32)
                render_extruded_polyline(
                    canvas_bgra, seg, bgra, thickness, dx_px, dy_px, closed=False
                )
        else:
            cv2.line(canvas_bgra, px_pts[0], px_pts[1], bgra, thickness, cv2.LINE_AA)
            cv2.line(canvas_bgra, px_pts[2], px_pts[1], bgra, thickness, cv2.LINE_AA)
            cv2.line(canvas_bgra, px_pts[3], px_pts[1], bgra, thickness, cv2.LINE_AA)
        return

    if (
        obj.shape_type in (ShapeType.CIRCLE, ShapeType.ELLIPSE)
        and abs(obj.width - obj.height) < 1e-4
        and abs(aspect - 1.0) < 1e-3
        and not is_extruded
        and not is_tube
    ):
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

    poly_pts = _shape_polyline_points(obj, aspect_ratio=aspect)
    if len(poly_pts) >= 2:
        pts = np.array(
            [[int(round(p.x * width)), int(round(p.y * height))] for p in poly_pts],
            dtype=np.int32,
        )
        if is_extruded:
            dx_px, dy_px = compute_extrude_offset(
                width, height, max(0.03, eff_depth), obj.tilt_x, obj.tilt_y
            )
            render_extruded_polyline(
                canvas_bgra,
                pts,
                bgra,
                thickness,
                dx_px,
                dy_px,
                closed=True,
                rainbow_lut=rainbow_lut,
            )
        elif is_tube:
            render_neon_tube_stroke(
                canvas_bgra, pts, bgra, thickness, closed=True, rainbow_lut=rainbow_lut
            )
        else:
            cv2.polylines(
                canvas_bgra,
                [pts],
                isClosed=True,
                color=bgra,
                thickness=thickness,
                lineType=cv2.LINE_AA,
            )


class DrawingScene:
    """Manages active air/mouse strokes, committed objects, undo/redo, and cached BGRA rendering."""

    def __init__(self, max_undo_steps: int = 60, min_point_delta: float = 0.0025) -> None:
        self.objects: list[SceneObject] = []
        self.active_stroke: FreehandStroke | None = None
        self.min_point_delta = min_point_delta
        self.aspect_ratio: float = 16.0 / 9.0
        self._filter: PointFilter = OneEuroFilter()
        self._undo_stack: deque[list[SceneObject]] = deque(maxlen=max_undo_steps)
        self._redo_stack: deque[list[SceneObject]] = deque(maxlen=max_undo_steps)
        self._cached_bgra: np.ndarray | None = None
        self._cached_size: tuple[int, int] = (0, 0)
        self._committed_roi: tuple[int, int, int, int] | None = None
        self._dirty: bool = True
        self.revision: int = 0
        self._erase_snapshot_taken: bool = False

    def set_filter(self, point_filter: PointFilter) -> None:
        self._filter = point_filter

    def set_aspect_ratio(self, width: int, height: int) -> None:
        if width > 0 and height > 0:
            self.aspect_ratio = float(width) / float(height)

    def mark_dirty(self) -> None:
        self._dirty = True
        self.revision += 1

    def push_undo_snapshot(self) -> None:
        self._undo_stack.append(deepcopy(self.objects))
        self._redo_stack.clear()

    def commit_external_snapshot(self, pre_objects: list[SceneObject]) -> None:
        """Record one logical undo step from a pre-captured scene snapshot."""
        self._undo_stack.append(pre_objects)
        self._redo_stack.clear()
        self.mark_dirty()

    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        self._redo_stack.append(deepcopy(self.objects))
        self.objects = self._undo_stack.pop()
        self.mark_dirty()
        return True

    def redo(self) -> bool:
        if not self._redo_stack:
            return False
        self._undo_stack.append(deepcopy(self.objects))
        self.objects = self._redo_stack.pop()
        self.mark_dirty()
        return True

    def begin_stroke(self, point: Point2D, style: DrawingStyle) -> None:
        self._filter.reset()
        smoothed = self._filter.filter(point)
        self.active_stroke = FreehandStroke(points=[smoothed], style=deepcopy(style))

    def append_stroke_point(
        self, point: Point2D, *, max_jump_delta: float | None = None
    ) -> Point2D | None:
        if self.active_stroke is None:
            return None
        if max_jump_delta is not None and self.active_stroke.points:
            # Measure raw normalized jump before smoothing so tracking glitches break strokes safely
            last_pt = self.active_stroke.points[-1]
            if last_pt.distance_to(point) > max_jump_delta:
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
        self.mark_dirty()
        return committed

    def cancel_active_stroke(self) -> None:
        self.active_stroke = None
        self._filter.reset()

    def add_object(self, obj: SceneObject) -> None:
        self.push_undo_snapshot()
        self.objects.append(obj)
        self.mark_dirty()

    def clear(self) -> bool:
        if not self.objects and self.active_stroke is None:
            return False
        self.active_stroke = None
        self.push_undo_snapshot()
        self.objects.clear()
        self.mark_dirty()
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
                        new_objects.append(
                            FreehandStroke(
                                points=seg,
                                style=deepcopy(obj.style),
                                tilt_x=obj.tilt_x,
                                tilt_y=obj.tilt_y,
                                depth_3d=obj.depth_3d,
                            )
                        )
                else:
                    new_objects.append(obj)
            else:
                if self._shape_hits_eraser(obj, point, radius_norm, aspect_ratio=self.aspect_ratio):
                    erased_any = True
                else:
                    new_objects.append(obj)

        if erased_any:
            if not self._erase_snapshot_taken:
                self.push_undo_snapshot()
                self._erase_snapshot_taken = True
            self.objects = new_objects
            self.mark_dirty()
        return erased_any

    @staticmethod
    def _shape_hits_eraser(
        shape: GeometricShape,
        point: Point2D,
        radius_norm: float,
        aspect_ratio: float = 1.0,
    ) -> bool:
        if shape.shape_type == ShapeType.LINE and shape.line_start and shape.line_end:
            return (
                _point_to_segment_distance(point, shape.line_start, shape.line_end) <= radius_norm
            )
        pts = _shape_polyline_points(shape, aspect_ratio=aspect_ratio)
        if not pts:
            return shape.center.distance_to(point) <= radius_norm
        if len(pts) >= 2 and shape.shape_type == ShapeType.ARROW:
            # Check shaft + arrowhead segments separately rather than closing tail-to-wing
            if len(pts) >= 4:
                for a, b in ((pts[0], pts[1]), (pts[2], pts[1]), (pts[3], pts[1])):
                    if _point_to_segment_distance(point, a, b) <= radius_norm:
                        return True
            return False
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
            if self._cached_bgra is not None and self._cached_size == (w, h):
                layer = self._cached_bgra
                layer.fill(0)
            else:
                layer = np.zeros((h, w, 4), dtype=np.uint8)
            for obj in self.objects:
                render_scene_object(layer, obj, w, h)
            if not self.objects:
                self._committed_roi = None
            else:
                rows = np.flatnonzero(layer[:, :, 3].any(axis=1))
                if rows.size == 0:
                    self._committed_roi = None
                else:
                    cols = np.flatnonzero(layer[:, :, 3].any(axis=0))
                    self._committed_roi = (
                        int(rows[0]),
                        int(rows[-1]) + 1,
                        int(cols[0]),
                        int(cols[-1]) + 1,
                    )
            self._cached_bgra = layer
            self._cached_size = (w, h)
            self._dirty = False
        return self._cached_bgra

    def get_active_roi(
        self,
        width: int,
        height: int,
        preview_shape: GeometricShape | None = None,
        *,
        include_committed: bool = True,
    ) -> tuple[int, int, int, int] | None:
        """Return tight pixel bounding ROI (y0, y1, x0, x1) for non-empty drawing content."""
        if (
            (not include_committed or not self.objects)
            and self.active_stroke is None
            and preview_shape is None
        ):
            return None
        if include_committed:
            self.get_committed_bgra(width, height)
            roi = self._committed_roi
        else:
            roi = None

        def _expand_with_pts(pts: list[Point2D], pad_px: int) -> None:
            nonlocal roi
            if not pts:
                return
            xs = [p.x * width for p in pts]
            ys = [p.y * height for p in pts]
            x0 = max(0, int(math.floor(min(xs))) - pad_px)
            y0 = max(0, int(math.floor(min(ys))) - pad_px)
            x1 = min(width, int(math.ceil(max(xs))) + pad_px)
            y1 = min(height, int(math.ceil(max(ys))) + pad_px)
            if x1 <= x0 or y1 <= y0:
                return
            if roi is None:
                roi = (y0, y1, x0, x1)
            else:
                roi = (min(roi[0], y0), max(roi[1], y1), min(roi[2], x0), max(roi[3], x1))

        if self.active_stroke is not None and self.active_stroke.points:
            st_depth = max(
                float(getattr(self.active_stroke, "depth_3d", 0.0)),
                float(getattr(self.active_stroke.style, "depth_3d", 0.0)),
            )
            depth_pad = int(round(st_depth * min(width, height))) + 8 if st_depth > 0.005 else 0
            pad = (
                max(
                    6,
                    int(round(self.active_stroke.style.thickness * (min(width, height) / 720.0)))
                    + 6,
                )
                + depth_pad
            )
            _expand_with_pts(self.active_stroke.points, pad)

        if preview_shape is not None:
            pad = max(
                6, int(round(preview_shape.style.thickness * (min(width, height) / 720.0))) + 4
            )
            pts = _shape_polyline_points(preview_shape, aspect_ratio=width / float(max(1, height)))
            if pts:
                _expand_with_pts(pts, pad)
            else:
                # Full-bounds fallback if no polyline vertices
                cx, cy = preview_shape.center.x, preview_shape.center.y
                hw, hh = preview_shape.width * 0.5 + 0.02, preview_shape.height * 0.5 + 0.02
                _expand_with_pts([Point2D(cx - hw, cy - hh), Point2D(cx + hw, cy + hh)], pad)

        return roi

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
