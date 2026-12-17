"""Object selection, transformation (move/resize/rotate/style/delete), and preset shape creation."""

from __future__ import annotations

import uuid
from copy import deepcopy

import cv2
import numpy as np

from kaido_studio.core.models import (
    THREE_D_SHAPE_TYPES,
    BrushStyle,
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


def get_selection_handles(
    obj: SceneObject,
    aspect_ratio: float = 1.0,
) -> dict[str, Point2D]:
    """Return normalized corner, edge-stretch, and rotation handle locations for an object."""
    cx, cy, w, h = get_object_bounds(obj)
    center = Point2D(cx, cy)
    hw, hh = w * 0.5 + 0.012, h * 0.5 + 0.012
    angle = obj.rotation_deg
    handles = {
        "resize_tl": _rotate_point(Point2D(cx - hw, cy - hh), center, angle, aspect_ratio),
        "resize_tr": _rotate_point(Point2D(cx + hw, cy - hh), center, angle, aspect_ratio),
        "resize_br": _rotate_point(Point2D(cx + hw, cy + hh), center, angle, aspect_ratio),
        "resize_bl": _rotate_point(Point2D(cx - hw, cy + hh), center, angle, aspect_ratio),
        "resize_t": _rotate_point(Point2D(cx, cy - hh), center, angle, aspect_ratio),
        "resize_b": _rotate_point(Point2D(cx, cy + hh), center, angle, aspect_ratio),
        "resize_l": _rotate_point(Point2D(cx - hw, cy), center, angle, aspect_ratio),
        "resize_r": _rotate_point(Point2D(cx + hw, cy), center, angle, aspect_ratio),
        "rotate": _rotate_point(Point2D(cx, cy - hh - 0.045), center, angle, aspect_ratio),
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

    if shape_type == ShapeType.ARROW:
        half_w = w * 0.72
        wing = max(0.032, half_w * 0.34)
        tail = Point2D(center.x - half_w, center.y)
        tip = Point2D(center.x + half_w, center.y)
        wl = Point2D(tip.x - wing, center.y - wing * 0.55)
        wr = Point2D(tip.x - wing, center.y + wing * 0.55)
        return GeometricShape(
            shape_type=ShapeType.ARROW,
            center=center,
            width=half_w * 2.0,
            height=wing * 1.1,
            style=style,
            vertices=[tail, tip, wl, wr],
            line_start=tail,
            line_end=tip,
        )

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

    if shape_type in THREE_D_SHAPE_TYPES:
        return GeometricShape(
            shape_type=shape_type,
            center=center,
            width=w * 1.15,
            height=h * 1.15,
            style=style,
            tilt_x=22.0,
            tilt_y=-28.0,
            depth_3d=max(0.05, style.depth_3d),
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
        aspect_ratio: float = 1.0,
    ) -> str | None:
        for name, h_pt in get_selection_handles(obj, aspect_ratio=aspect_ratio).items():
            if h_pt.distance_to(point) <= tolerance:
                return name
        return None

    def hit_test(
        self,
        scene: DrawingScene,
        point: Point2D,
        tolerance: float = 0.028,
    ) -> SceneObject | None:
        aspect = getattr(scene, "aspect_ratio", 1.0)
        selected = self.get_selected(scene)
        if (
            selected is not None
            and self.hit_test_handle(selected, point, tolerance, aspect_ratio=aspect) is not None
        ):
            return selected

        for obj in reversed(scene.objects):
            if self._object_contains_or_near(obj, point, tolerance, aspect_ratio=aspect):
                return obj
        return None

    @staticmethod
    def _object_contains_or_near(
        obj: SceneObject,
        point: Point2D,
        tolerance: float,
        aspect_ratio: float = 1.0,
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
            if len(pts) >= 3:
                xs = [p.x for p in pts]
                ys = [p.y for p in pts]
                diag = max(0.04, ((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2) ** 0.5)
                if pts[0].distance_to(pts[-1]) <= diag * 0.42:
                    np_poly = np.array(
                        [[p.x * 1000.0, p.y * 1000.0] for p in pts], dtype=np.float32
                    )
                    if (
                        cv2.pointPolygonTest(np_poly, (point.x * 1000.0, point.y * 1000.0), False)
                        >= 0
                    ):
                        return True
            return False

        if obj.shape_type == ShapeType.LINE and obj.line_start and obj.line_end:
            return _point_to_segment_distance(point, obj.line_start, obj.line_end) <= tolerance

        # Perimeter + interior hit test for closed shapes
        poly = _shape_polyline_points(obj, aspect_ratio=aspect_ratio)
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
        *,
        preserve_aspect: bool | None = None,
    ) -> bool:
        obj = self._find(scene, obj_id)
        if obj is None:
            return False
        if record_undo:
            scene.push_undo_snapshot()

        cx, cy, _, _ = get_object_bounds(obj)
        center = Point2D(cx, cy)
        aspect = getattr(scene, "aspect_ratio", 16.0 / 9.0)
        sx = max(0.15, min(5.0, float(scale_x)))
        sy = max(0.15, min(5.0, float(scale_y)))

        lock_aspect = (
            preserve_aspect
            if preserve_aspect is not None
            else (
                not isinstance(obj, FreehandStroke)
                and obj.shape_type in (ShapeType.CIRCLE, ShapeType.SQUARE)
            )
        )

        if isinstance(obj, FreehandStroke):
            ang = obj.rotation_deg
            new_pts: list[Point2D] = []
            for p in obj.points:
                lp = _rotate_point(p, center, -ang, aspect_ratio=aspect)
                sp = Point2D(cx + (lp.x - cx) * sx, cy + (lp.y - cy) * sy, p.timestamp)
                new_pts.append(_rotate_point(sp, center, ang, aspect_ratio=aspect))
            obj.points = new_pts
        else:
            if lock_aspect:
                uniform = (sx + sy) * 0.5
                sx = sy = uniform
            elif abs(sx - sy) > 0.015:
                if obj.shape_type == ShapeType.SQUARE:
                    obj.shape_type = ShapeType.RECTANGLE
                elif obj.shape_type == ShapeType.CIRCLE:
                    obj.shape_type = ShapeType.ELLIPSE

            obj.width = max(0.02, min(1.85, obj.width * sx))
            obj.height = max(0.02, min(1.85, obj.height * sy))
            if obj.line_start and obj.line_end:
                ang = obj.rotation_deg if obj.shape_type != ShapeType.LINE else 0.0
                ls = _rotate_point(obj.line_start, center, -ang, aspect_ratio=aspect)
                le = _rotate_point(obj.line_end, center, -ang, aspect_ratio=aspect)
                ls_s = Point2D(cx + (ls.x - cx) * sx, cy + (ls.y - cy) * sy)
                le_s = Point2D(cx + (le.x - cx) * sx, cy + (le.y - cy) * sy)
                obj.line_start = _rotate_point(ls_s, center, ang, aspect_ratio=aspect)
                obj.line_end = _rotate_point(le_s, center, ang, aspect_ratio=aspect)
                if obj.shape_type == ShapeType.LINE:
                    obj.width = max(0.02, abs(obj.line_end.x - obj.line_start.x))
                    obj.height = max(0.02, abs(obj.line_end.y - obj.line_start.y))
            if obj.vertices:
                obj.vertices = [
                    Point2D(cx + (v.x - cx) * sx, cy + (v.y - cy) * sy) for v in obj.vertices
                ]
                if obj.shape_type == ShapeType.ARROW and len(obj.vertices) >= 2:
                    obj.line_start = obj.vertices[0]
                    obj.line_end = obj.vertices[1]
        scene.mark_dirty()
        return True

    def duplicate_selected(
        self,
        scene: DrawingScene,
        offset: tuple[float, float] = (0.035, 0.035),
    ) -> SceneObject | None:
        """Clone the currently selected stroke or shape cleanly in one undoable step."""
        selected = self.get_selected(scene)
        if selected is None:
            return None
        scene.push_undo_snapshot()
        cloned = deepcopy(selected)
        cloned.id = uuid.uuid4().hex[:10]
        cloned.selected = True
        selected.selected = False
        scene.objects.append(cloned)
        # Keep duplicate within comfortable viewport bounds
        cx, cy, _, _ = get_object_bounds(cloned)
        dx = offset[0] if cx + offset[0] <= 0.94 else -abs(offset[0])
        dy = offset[1] if cy + offset[1] <= 0.94 else -abs(offset[1])
        self.move_object(scene, cloned.id, dx, dy, record_undo=False)
        return cloned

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
            aspect = getattr(scene, "aspect_ratio", 1.0)
            obj.points = [
                _rotate_point(p, center, delta_deg, aspect_ratio=aspect) for p in obj.points
            ]
            obj.rotation_deg = (obj.rotation_deg + delta_deg) % 360.0
        elif obj.shape_type == ShapeType.LINE and obj.line_start and obj.line_end:
            aspect = getattr(scene, "aspect_ratio", 1.0)
            obj.line_start = _rotate_point(
                obj.line_start, obj.center, delta_deg, aspect_ratio=aspect
            )
            obj.line_end = _rotate_point(obj.line_end, obj.center, delta_deg, aspect_ratio=aspect)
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

    def toggle_object_3d(
        self,
        scene: DrawingScene,
        obj_id: str,
        *,
        depth: float = 0.048,
        record_undo: bool = True,
    ) -> bool:
        """Toggle 3D extrusion depth on a 2D stroke or shape smoothly (undoable)."""
        obj = self._find(scene, obj_id)
        if obj is None:
            return False
        if not isinstance(obj, FreehandStroke) and obj.shape_type in THREE_D_SHAPE_TYPES:
            return True
        if record_undo:
            scene.push_undo_snapshot()
        currently_3d = (
            getattr(obj, "depth_3d", 0.0) > 0.005
            or getattr(obj.style, "brush_style", BrushStyle.STANDARD) != BrushStyle.STANDARD
        )
        if currently_3d:
            obj.depth_3d = 0.0
            obj.style.depth_3d = 0.0
            obj.style.brush_style = BrushStyle.STANDARD
        else:
            eff_d = max(0.035, float(depth))
            obj.depth_3d = eff_d
            obj.style.depth_3d = eff_d
            obj.style.brush_style = BrushStyle.EXTRUDE_3D
        scene.mark_dirty()
        return True

    def tilt_object_3d(
        self,
        scene: DrawingScene,
        obj_id: str,
        d_pitch: float = 0.0,
        d_yaw: float = 0.0,
        record_undo: bool = True,
    ) -> bool:
        """Rotate an object in 3D pitch/yaw (automatically enables 3D depth on flat objects)."""
        obj = self._find(scene, obj_id)
        if obj is None:
            return False
        if record_undo:
            scene.push_undo_snapshot()
        if (
            isinstance(obj, FreehandStroke) or obj.shape_type not in THREE_D_SHAPE_TYPES
        ) and getattr(obj, "depth_3d", 0.0) <= 0.005:
            obj.depth_3d = 0.048
            obj.style.depth_3d = 0.048
            obj.style.brush_style = BrushStyle.EXTRUDE_3D
        obj.tilt_x = max(-75.0, min(75.0, obj.tilt_x + float(d_pitch)))
        obj.tilt_y = ((obj.tilt_y + float(d_yaw) + 180.0) % 360.0) - 180.0
        scene.mark_dirty()
        return True

    def flip_object(
        self,
        scene: DrawingScene,
        obj_id: str,
        *,
        horizontal: bool = True,
        record_undo: bool = True,
    ) -> bool:
        """Mirror an object Left/Right (`horizontal=True`) or Up/Down (`horizontal=False`)."""
        obj = self._find(scene, obj_id)
        if obj is None:
            return False
        if record_undo:
            scene.push_undo_snapshot()

        cx, cy, _, _ = get_object_bounds(obj)
        is_3d = (
            (not isinstance(obj, FreehandStroke) and obj.shape_type in THREE_D_SHAPE_TYPES)
            or getattr(obj, "depth_3d", 0.0) > 0.005
            or getattr(obj.style, "brush_style", BrushStyle.STANDARD) != BrushStyle.STANDARD
        )
        if isinstance(obj, FreehandStroke):
            if horizontal:
                obj.points = [Point2D(2.0 * cx - p.x, p.y, p.timestamp) for p in obj.points]
            else:
                obj.points = [Point2D(p.x, 2.0 * cy - p.y, p.timestamp) for p in obj.points]
            obj.rotation_deg = (-obj.rotation_deg) % 360.0
        elif obj.shape_type == ShapeType.LINE and obj.line_start and obj.line_end:
            if horizontal:
                obj.line_start = Point2D(2.0 * cx - obj.line_start.x, obj.line_start.y)
                obj.line_end = Point2D(2.0 * cx - obj.line_end.x, obj.line_end.y)
            else:
                obj.line_start = Point2D(obj.line_start.x, 2.0 * cy - obj.line_start.y)
                obj.line_end = Point2D(obj.line_end.x, 2.0 * cy - obj.line_end.y)
            obj.rotation_deg = (-obj.rotation_deg) % 360.0
        else:
            if obj.vertices:
                ocx, ocy = obj.center.x, obj.center.y
                if horizontal:
                    obj.vertices = [Point2D(2.0 * ocx - v.x, v.y) for v in obj.vertices]
                else:
                    obj.vertices = [Point2D(v.x, 2.0 * ocy - v.y) for v in obj.vertices]
                if obj.shape_type == ShapeType.ARROW and len(obj.vertices) >= 2:
                    obj.line_start = obj.vertices[0]
                    obj.line_end = obj.vertices[1]
            # Exact reflection identity across screen X/Y axes preserves rotated angles cleanly
            obj.rotation_deg = (-obj.rotation_deg) % 360.0

        if is_3d:
            if horizontal:
                obj.tilt_y = -obj.tilt_y
            else:
                obj.tilt_x = -obj.tilt_x
        scene.mark_dirty()
        return True

    def reset_object_orientation(
        self,
        scene: DrawingScene,
        obj_id: str,
        record_undo: bool = True,
    ) -> bool:
        """Reset 2D angle (and default 3D camera angle when 3D) cleanly in one undoable step."""
        obj = self._find(scene, obj_id)
        if obj is None:
            return False
        if record_undo:
            scene.push_undo_snapshot()
        if abs(obj.rotation_deg) > 1e-3:
            self.rotate_object(scene, obj_id, -obj.rotation_deg, record_undo=False)
        obj.rotation_deg = 0.0
        is_3d = (
            (not isinstance(obj, FreehandStroke) and obj.shape_type in THREE_D_SHAPE_TYPES)
            or getattr(obj, "depth_3d", 0.0) > 0.005
            or getattr(obj.style, "brush_style", BrushStyle.STANDARD) != BrushStyle.STANDARD
        )
        if is_3d:
            obj.tilt_x = 22.0
            obj.tilt_y = -28.0
        scene.mark_dirty()
        return True

    def bring_to_front(
        self,
        scene: DrawingScene,
        obj_id: str,
        record_undo: bool = True,
    ) -> bool:
        """Move selected object above all other objects cleanly (undoable)."""
        idx = next((i for i, o in enumerate(scene.objects) if o.id == obj_id), -1)
        if idx < 0 or idx == len(scene.objects) - 1:
            return False
        if record_undo:
            scene.push_undo_snapshot()
        obj = scene.objects.pop(idx)
        scene.objects.append(obj)
        scene.mark_dirty()
        return True

    def send_to_back(
        self,
        scene: DrawingScene,
        obj_id: str,
        record_undo: bool = True,
    ) -> bool:
        """Move selected object behind all other objects cleanly (undoable)."""
        idx = next((i for i, o in enumerate(scene.objects) if o.id == obj_id), -1)
        if idx <= 0:
            return False
        if record_undo:
            scene.push_undo_snapshot()
        obj = scene.objects.pop(idx)
        scene.objects.insert(0, obj)
        scene.mark_dirty()
        return True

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
        *,
        hovered_id: str | None = None,
    ) -> np.ndarray:
        if frame_bgr is None or frame_bgr.size == 0:
            return frame_bgr
        h, w = frame_bgr.shape[:2]
        aspect = w / float(max(1, h))
        selected = self.get_selected(scene)

        if hovered_id is not None and (selected is None or selected.id != hovered_id):
            hov_obj = self._find(scene, hovered_id)
            if hov_obj is not None:
                h_handles = get_selection_handles(hov_obj, aspect_ratio=aspect)
                h_pts = np.array(
                    [
                        [
                            int(round(h_handles[k].x * w)),
                            int(round(h_handles[k].y * h)),
                        ]
                        for k in ("resize_tl", "resize_tr", "resize_br", "resize_bl")
                    ],
                    dtype=np.int32,
                )
                cv2.polylines(
                    frame_bgr,
                    [h_pts],
                    isClosed=True,
                    color=(248, 189, 56),
                    thickness=1,
                    lineType=cv2.LINE_AA,
                )

        if selected is None:
            return frame_bgr
        handles = get_selection_handles(selected, aspect_ratio=aspect)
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

        # Edge stretch pills for independent Horizontal / Vertical resizing
        for key in ("resize_l", "resize_r", "resize_t", "resize_b"):
            pt = handles[key]
            px = (int(round(pt.x * w)), int(round(pt.y * h)))
            cv2.circle(frame_bgr, px, 4, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame_bgr, px, 4, accent_bgr, 1, cv2.LINE_AA)

        is_3d_obj = (
            (
                not isinstance(selected, FreehandStroke)
                and selected.shape_type in THREE_D_SHAPE_TYPES
            )
            or getattr(selected, "depth_3d", 0.0) > 0.005
            or getattr(selected.style, "brush_style", BrushStyle.STANDARD) != BrushStyle.STANDARD
        )
        if is_3d_obj:
            bx = max(8, min(w - 42, int(round(tl.x * w)) + 4))
            by = max(20, min(h - 10, int(round(tl.y * h)) - 8))
            cv2.rectangle(frame_bgr, (bx - 3, by - 13), (bx + 26, by + 3), (14, 20, 34), -1)
            cv2.rectangle(frame_bgr, (bx - 3, by - 13), (bx + 26, by + 3), accent_bgr, 1)
            cv2.putText(
                frame_bgr,
                "3D",
                (bx + 1, by - 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                accent_bgr,
                1,
                cv2.LINE_AA,
            )
        return frame_bgr
