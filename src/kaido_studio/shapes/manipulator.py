"""Object selection, transformation (move/resize/rotate/style/delete), and preset shape creation."""

from __future__ import annotations

import cv2
import numpy as np

from kaido_studio.core.models import (
    DrawingStyle,
    FreehandStroke,
    GeometricShape,
    Point2D,
    RGBAColor,
    SceneObject,
    ShapeType,
)
from kaido_studio.drawing.canvas import (
    DrawingScene,
    _point_to_segment_distance,
    _rotate_point,
    _shape_polyline_points,
)


def get_object_bounds(obj: SceneObject) -> tuple[float, float, float, float]:
    """Return axis-aligned center & size (cx, cy, width, height) in normalized [0..1]."""
    if isinstance(obj, FreehandStroke):
        if not obj.points:
            return (0.5, 0.5, 0.04, 0.04)
        xs = [p.x for p in obj.points]
        ys = [p.y for p in obj.points]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        return (
            (min_x + max_x) * 0.5,
            (min_y + max_y) * 0.5,
            max(0.02, max_x - min_x),
            max(0.02, max_y - min_y),
        )

    if obj.shape_type == ShapeType.LINE and obj.line_start and obj.line_end:
        cx = (obj.line_start.x + obj.line_end.x) * 0.5
        cy = (obj.line_start.y + obj.line_end.y) * 0.5
        return (
            cx,
            cy,
            max(0.025, abs(obj.line_end.x - obj.line_start.x)),
            max(0.025, abs(obj.line_end.y - obj.line_start.y)),
        )

    return (obj.center.x, obj.center.y, max(0.02, obj.width), max(0.02, obj.height))


def get_selection_handles(obj: SceneObject) -> dict[str, Point2D]:
    """Return normalized handle locations for a selected SceneObject."""
    cx, cy, w, h = get_object_bounds(obj)
    center = Point2D(cx, cy)
    hw, hh = w * 0.5 + 0.012, h * 0.5 + 0.012
    angle = obj.rotation_deg
    handles = {
        "resize_tl": _rotate_point(Point2D(cx - hw, cy - hh), center, angle),
        "resize_tr": _rotate_point(Point2D(cx + hw, cy - hh), center, angle),
        "resize_br": _rotate_point(Point2D(cx + hw, cy + hh), center, angle),
        "resize_bl": _rotate_point(Point2D(cx - hw, cy + hh), center, angle),
        "rotate": _rotate_point(Point2D(cx, cy - hh - 0.045), center, angle),
    }
    return handles


def create_preset_shape(
    shape_type: ShapeType,
    center: Point2D,
    size: float,
    style: DrawingStyle,
    aspect_ratio: float = 16.0 / 9.0,
) -> GeometricShape:
    """Create a clean preset geometric shape centered at `center`."""
    h = max(0.04, size)
    w = h / max(0.25, aspect_ratio)
    if shape_type == ShapeType.RECTANGLE:
        w *= 1.55

    if shape_type == ShapeType.LINE:
        half_w = w * 0.7
        return GeometricShape(
            shape_type=ShapeType.LINE,
            center=center,
            width=half_w * 2.0,
            height=0.02,
            style=style,
            line_start=Point2D(center.x - half_w, center.y),
            line_end=Point2D(center.x + half_w, center.y),
        )

    if shape_type == ShapeType.TRIANGLE:
        verts = [
            Point2D(center.x, center.y - h * 0.55),
            Point2D(center.x - w * 0.55, center.y + h * 0.45),
            Point2D(center.x + w * 0.55, center.y + h * 0.45),
        ]
        return GeometricShape(
            shape_type=ShapeType.TRIANGLE,
            center=center,
            width=w * 1.1,
            height=h,
            style=style,
            vertices=verts,
        )

    return GeometricShape(
        shape_type=shape_type,
        center=center,
        width=w,
        height=h,
        style=style,
    )


class ShapeManipulator:
    """Selection, hit testing, moving, resizing, rotating, styling, and deletion controller."""

    def get_selected(self, scene: DrawingScene) -> SceneObject | None:
        for obj in reversed(scene.objects):
            if obj.selected:
                return obj
        return None

    def clear_selection(self, scene: DrawingScene) -> None:
        for obj in scene.objects:
            obj.selected = False

    def select_object(self, scene: DrawingScene, obj_id: str | None) -> SceneObject | None:
        selected_obj: SceneObject | None = None
        for obj in scene.objects:
            obj.selected = obj_id is not None and obj.id == obj_id
            if obj.selected:
                selected_obj = obj
        return selected_obj

    def hit_test_handle(
        self,
        obj: SceneObject,
        point: Point2D,
        tolerance: float = 0.028,
    ) -> str | None:
        for name, h_pt in get_selection_handles(obj).items():
            if h_pt.distance_to(point) <= tolerance:
                return name
        return None

    def hit_test(
        self,
        scene: DrawingScene,
        point: Point2D,
        tolerance: float = 0.028,
    ) -> SceneObject | None:
        # Check selected object handles first
        selected = self.get_selected(scene)
        if selected is not None and self.hit_test_handle(selected, point, tolerance) is not None:
            return selected

        for obj in reversed(scene.objects):
            if self._object_contains_or_near(obj, point, tolerance):
                return obj
        return None

    @staticmethod
    def _object_contains_or_near(
        obj: SceneObject,
        point: Point2D,
        tolerance: float,
    ) -> bool:
        if isinstance(obj, FreehandStroke):
            pts = obj.points
            if not pts:
                return False
            if len(pts) == 1:
                return pts[0].distance_to(point) <= tolerance
            for idx in range(len(pts) - 1):
                if _point_to_segment_distance(point, pts[idx], pts[idx + 1]) <= tolerance:
                    return True
            return False

        if obj.shape_type == ShapeType.LINE and obj.line_start and obj.line_end:
            return _point_to_segment_distance(point, obj.line_start, obj.line_end) <= tolerance

        # Perimeter + interior hit test for closed shapes
        poly = _shape_polyline_points(obj)
        if not poly:
            return obj.center.distance_to(point) <= tolerance
        for idx in range(len(poly)):
            a = poly[idx]
            b = poly[(idx + 1) % len(poly)]
            if _point_to_segment_distance(point, a, b) <= tolerance:
                return True

        np_poly = np.array([[p.x * 1000.0, p.y * 1000.0] for p in poly], dtype=np.float32)
        inside = cv2.pointPolygonTest(np_poly, (point.x * 1000.0, point.y * 1000.0), False)
        return inside >= 0

    def move_object(
        self,
        scene: DrawingScene,
        obj_id: str,
        dx: float,
        dy: float,
        record_undo: bool = True,
    ) -> bool:
        obj = self._find(scene, obj_id)
        if obj is None:
            return False
        if record_undo:
            scene.push_undo_snapshot()

        if isinstance(obj, FreehandStroke):
            obj.points = [Point2D(p.x + dx, p.y + dy, p.timestamp) for p in obj.points]
        else:
            obj.center = Point2D(obj.center.x + dx, obj.center.y + dy)
            if obj.line_start:
                obj.line_start = Point2D(obj.line_start.x + dx, obj.line_start.y + dy)
            if obj.line_end:
                obj.line_end = Point2D(obj.line_end.x + dx, obj.line_end.y + dy)
            if obj.vertices:
                obj.vertices = [Point2D(v.x + dx, v.y + dy) for v in obj.vertices]
        scene.mark_dirty()
        return True

    def resize_object(
        self,
        scene: DrawingScene,
        obj_id: str,
        scale_x: float,
        scale_y: float,
        record_undo: bool = True,
    ) -> bool:
        obj = self._find(scene, obj_id)
        if obj is None:
            return False
        if record_undo:
            scene.push_undo_snapshot()

        cx, cy, _, _ = get_object_bounds(obj)
        sx = max(0.15, min(5.0, float(scale_x)))
        sy = max(0.15, min(5.0, float(scale_y)))

        if isinstance(obj, FreehandStroke):
            obj.points = [
                Point2D(cx + (p.x - cx) * sx, cy + (p.y - cy) * sy, p.timestamp) for p in obj.points
            ]
        else:
            if obj.shape_type in (ShapeType.CIRCLE, ShapeType.SQUARE):
                uniform = (sx + sy) * 0.5
                sx = sy = uniform
            obj.width = max(0.02, obj.width * sx)
            obj.height = max(0.02, obj.height * sy)
            if obj.line_start and obj.line_end:
                obj.line_start = Point2D(
                    cx + (obj.line_start.x - cx) * sx,
                    cy + (obj.line_start.y - cy) * sy,
                )
                obj.line_end = Point2D(
                    cx + (obj.line_end.x - cx) * sx,
                    cy + (obj.line_end.y - cy) * sy,
                )
                obj.width = max(0.02, abs(obj.line_end.x - obj.line_start.x))
                obj.height = max(0.02, abs(obj.line_end.y - obj.line_start.y))
            if obj.vertices:
                obj.vertices = [
                    Point2D(cx + (v.x - cx) * sx, cy + (v.y - cy) * sy) for v in obj.vertices
                ]
        scene.mark_dirty()
        return True

    def rotate_object(
        self,
        scene: DrawingScene,
        obj_id: str,
        delta_deg: float,
        record_undo: bool = True,
    ) -> bool:
        obj = self._find(scene, obj_id)
        if obj is None:
            return False
        if record_undo:
            scene.push_undo_snapshot()

        if isinstance(obj, FreehandStroke):
            cx, cy, _, _ = get_object_bounds(obj)
            center = Point2D(cx, cy)
            obj.points = [_rotate_point(p, center, delta_deg) for p in obj.points]
            obj.rotation_deg = (obj.rotation_deg + delta_deg) % 360.0
        elif obj.shape_type == ShapeType.LINE and obj.line_start and obj.line_end:
            obj.line_start = _rotate_point(obj.line_start, obj.center, delta_deg)
            obj.line_end = _rotate_point(obj.line_end, obj.center, delta_deg)
            obj.rotation_deg = (obj.rotation_deg + delta_deg) % 360.0
        else:
            obj.rotation_deg = (obj.rotation_deg + delta_deg) % 360.0
        scene.mark_dirty()
        return True

    def set_object_rotation(
        self,
        scene: DrawingScene,
        obj_id: str,
        angle_deg: float,
        record_undo: bool = True,
    ) -> bool:
        obj = self._find(scene, obj_id)
        if obj is None:
            return False
        delta = angle_deg - obj.rotation_deg
        return self.rotate_object(scene, obj_id, delta, record_undo=record_undo)

    def update_style(
        self,
        scene: DrawingScene,
        obj_id: str,
        *,
        color: RGBAColor | None = None,
        thickness: int | None = None,
        opacity: float | None = None,
    ) -> bool:
        obj = self._find(scene, obj_id)
        if obj is None:
            return False
        scene.push_undo_snapshot()
        if color is not None:
            obj.style.color = color
        if thickness is not None:
            obj.style.thickness = max(1, min(60, int(thickness)))
        if opacity is not None:
            obj.style.opacity = max(0.05, min(1.0, float(opacity)))
        scene.mark_dirty()
        return True

    def delete_selected(self, scene: DrawingScene) -> bool:
        selected = self.get_selected(scene)
        if selected is None:
            return False
        scene.push_undo_snapshot()
        scene.objects = [o for o in scene.objects if o.id != selected.id]
        scene.mark_dirty()
        return True

    @staticmethod
    def _find(scene: DrawingScene, obj_id: str) -> SceneObject | None:
        for obj in scene.objects:
            if obj.id == obj_id:
                return obj
        return None

    def render_selection_overlay(
        self,
        frame_bgr: np.ndarray,
        scene: DrawingScene,
        accent_bgr: tuple[int, int, int] = (248, 189, 56),
    ) -> np.ndarray:
        selected = self.get_selected(scene)
        if selected is None or frame_bgr is None or frame_bgr.size == 0:
            return frame_bgr
        h, w = frame_bgr.shape[:2]
        handles = get_selection_handles(selected)
        tl = handles["resize_tl"]
        tr = handles["resize_tr"]
        br = handles["resize_br"]
        bl = handles["resize_bl"]
        rot = handles["rotate"]

        box_pts = np.array(
            [
                [int(round(tl.x * w)), int(round(tl.y * h))],
                [int(round(tr.x * w)), int(round(tr.y * h))],
                [int(round(br.x * w)), int(round(br.y * h))],
                [int(round(bl.x * w)), int(round(bl.y * h))],
            ],
            dtype=np.int32,
        )
        cv2.polylines(
            frame_bgr, [box_pts], isClosed=True, color=accent_bgr, thickness=2, lineType=cv2.LINE_AA
        )

        top_mid = (
            int(round(((tl.x + tr.x) * 0.5) * w)),
            int(round(((tl.y + tr.y) * 0.5) * h)),
        )
        rot_px = (int(round(rot.x * w)), int(round(rot.y * h)))
        cv2.line(frame_bgr, top_mid, rot_px, accent_bgr, 1, cv2.LINE_AA)
        cv2.circle(frame_bgr, rot_px, 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame_bgr, rot_px, 6, accent_bgr, 2, cv2.LINE_AA)

        for key in ("resize_tl", "resize_tr", "resize_br", "resize_bl"):
            pt = handles[key]
            px = (int(round(pt.x * w)), int(round(pt.y * h)))
            cv2.rectangle(
                frame_bgr,
                (px[0] - 5, px[1] - 5),
                (px[0] + 5, px[1] + 5),
                (255, 255, 255),
                -1,
            )
            cv2.rectangle(
                frame_bgr,
                (px[0] - 5, px[1] - 5),
                (px[0] + 5, px[1] + 5),
                accent_bgr,
                1,
            )
        return frame_bgr
