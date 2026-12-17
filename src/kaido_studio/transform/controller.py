"""Reference-based two-hand 2D transformation controller (Move, Scale, Rotate + Undo/Redo)."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass

import cv2
import numpy as np

from kaido_studio.core.models import (
    THREE_D_SHAPE_TYPES,
    BrushStyle,
    FreehandStroke,
    GeometricShape,
    GestureDecision,
    GestureType,
    HandAssignment,
    Point2D,
    SceneObject,
    ShapeType,
    TrackedHand,
)
from kaido_studio.drawing.canvas import DrawingScene
from kaido_studio.drawing.smoothing import OneEuroFilter
from kaido_studio.shapes.manipulator import get_object_bounds

_MIN_HAND_DISTANCE_ISO = 0.04
_MIN_SCALE = 0.20
_MAX_SCALE = 4.50
_MIN_OBJ_DIM = 0.025
_MAX_OBJ_DIM = 1.85


@dataclass(slots=True)
class TransformReference:
    """Initial two-hand anchor frame captured when transformation begins."""

    left_pos: Point2D
    right_pos: Point2D
    midpoint: Point2D
    distance_iso: float
    angle_rad: float
    aspect_ratio: float
    z_diff: float = 0.0
    pitch_ref: float = 0.0


@dataclass(slots=True)
class TransformState:
    """Live telemetry snapshot for UI HUD & visual transformation overlays."""

    mode_active: bool = False
    transforming: bool = False
    paused: bool = False
    selected_id: str | None = None
    left_anchor: Point2D | None = None
    right_anchor: Point2D | None = None
    midpoint: Point2D | None = None
    scale_factor: float = 1.0
    rotation_delta_deg: float = 0.0
    translation: tuple[float, float] = (0.0, 0.0)
    status_text: str = ""


def _wrap_angle_diff(curr_rad: float, prev_rad: float) -> float:
    """Return shortest signed angle delta in (-pi, pi] across the +/-pi boundary."""
    return math.atan2(math.sin(curr_rad - prev_rad), math.cos(curr_rad - prev_rad))


def _transform_point_iso(
    pt: Point2D,
    pivot: Point2D,
    tx: float,
    ty: float,
    scale: float,
    angle_deg: float,
    aspect_ratio: float,
) -> Point2D:
    """Apply uniform isotropic scale + rotation around `pivot`, then normalized translation."""
    ar = max(0.25, float(aspect_ratio))
    dx_iso = (pt.x - pivot.x) * ar * scale
    dy_iso = (pt.y - pivot.y) * scale
    if abs(angle_deg) > 1e-4:
        rad = math.radians(angle_deg)
        c, s = math.cos(rad), math.sin(rad)
        rx_iso = dx_iso * c - dy_iso * s
        ry_iso = dx_iso * s + dy_iso * c
    else:
        rx_iso, ry_iso = dx_iso, dy_iso
    nx = pivot.x + rx_iso / ar + tx
    ny = pivot.y + ry_iso + ty
    return Point2D(nx, ny, timestamp=pt.timestamp)


class TwoHandTransformController:
    """
    Controls real-time 2D object translation, uniform scaling, and rotation using two hands.

    Computes every frame directly from the initial object & reference frame captured when
    dual-hand activation starts, eliminating floating-point accumulation drift and ensuring
    one logical Undo/Redo entry per complete transformation gesture.
    """

    def __init__(
        self,
        *,
        activation_gesture: GestureType = GestureType.PINCH_DRAG,
        smooth_anchors: bool = True,
        min_scale: float = _MIN_SCALE,
        max_scale: float = _MAX_SCALE,
        min_hand_distance_iso: float = _MIN_HAND_DISTANCE_ISO,
        sensitivity: float = 1.0,
        rotation_gain: float = 1.0,
    ) -> None:
        self.activation_gesture = activation_gesture
        self.smooth_anchors = bool(smooth_anchors)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.min_hand_distance_iso = max(0.02, float(min_hand_distance_iso))
        self.sensitivity = max(0.4, min(2.0, float(sensitivity)))
        self.rotation_gain = max(0.5, min(2.5, float(rotation_gain)))

        self._left_filter = OneEuroFilter(min_cutoff=4.5, beta=18.0, d_cutoff=1.0)
        self._right_filter = OneEuroFilter(min_cutoff=4.5, beta=18.0, d_cutoff=1.0)

        self._reference: TransformReference | None = None
        self._initial_object: SceneObject | None = None
        self._pre_scene_objects: list[SceneObject] | None = None
        self._target_index: int = -1
        self._last_raw_angle_rad: float = 0.0
        self._unwrapped_angle_deg: float = 0.0
        self._pinch_drop_streak: int = 0
        self._has_meaningful_change: bool = False
        self.state = TransformState()

    @staticmethod
    def is_transformable(obj: object) -> bool:
        return isinstance(obj, (FreehandStroke, GeometricShape))

    @staticmethod
    def _anchor_for_hand(hand: TrackedHand, decision: GestureDecision | None) -> Point2D:
        if decision is not None and decision.hand is hand and decision.cursor is not None:
            return decision.cursor
        return hand.thumb_tip.lerp(hand.index_tip, 0.5)

    def _filtered_pair(
        self,
        raw_left: Point2D,
        raw_right: Point2D,
    ) -> tuple[Point2D, Point2D]:
        if not self.smooth_anchors:
            return raw_left, raw_right
        return self._left_filter.filter(raw_left), self._right_filter.filter(raw_right)

    @staticmethod
    def _measure_pair(
        left_pt: Point2D,
        right_pt: Point2D,
        aspect_ratio: float,
    ) -> tuple[Point2D, float, float]:
        ar = max(0.25, float(aspect_ratio))
        mid = Point2D((left_pt.x + right_pt.x) * 0.5, (left_pt.y + right_pt.y) * 0.5)
        vx_iso = (right_pt.x - left_pt.x) * ar
        vy_iso = right_pt.y - left_pt.y
        dist = math.hypot(vx_iso, vy_iso)
        ang = math.atan2(vy_iso, vx_iso)
        return mid, dist, ang

    def _decision_for_side(
        self,
        side: str,
        primary: GestureDecision,
        secondary: GestureDecision,
    ) -> GestureDecision | None:
        if primary.hand is not None and primary.hand.handedness == side:
            return primary
        if secondary.hand is not None and secondary.hand.handedness == side:
            return secondary
        return None

    def _is_engaged(self, decision: GestureDecision | None, *, locked: bool = False) -> bool:
        if decision is None or decision.hand is None:
            return False
        if (
            decision.gesture == self.activation_gesture
            or decision.raw_gesture == self.activation_gesture
        ):
            return True
        if self.activation_gesture == GestureType.PINCH_DRAG:
            hand = decision.hand
            open_fingers = (
                hand.finger_states[1]
                and hand.finger_states[2]
                and hand.finger_states[3]
                and hand.finger_states[4]
            )
            if open_fingers:
                return False
            if locked:
                # Stay locked smoothly through natural wrist tilt occlusion until wide release
                return hand.pinch_distance_norm < 0.72
            return hand.pinch_distance_norm <= 0.46 and not (
                hand.finger_states[2] and hand.finger_states[3] and hand.finger_states[4]
            )
        return False

    @staticmethod
    def _hand_z_diff(left_hand: TrackedHand, right_hand: TrackedHand) -> float:
        lz = left_hand.landmarks[9].z if len(left_hand.landmarks) > 9 else 0.0
        rz = right_hand.landmarks[9].z if len(right_hand.landmarks) > 9 else 0.0
        return float(rz - lz)

    @staticmethod
    def _hand_palm_pitch(left_hand: TrackedHand, right_hand: TrackedHand) -> float:
        lp = (
            left_hand.landmarks[9].z - left_hand.landmarks[0].z
            if len(left_hand.landmarks) > 9
            else 0.0
        )
        rp = (
            right_hand.landmarks[9].z - right_hand.landmarks[0].z
            if len(right_hand.landmarks) > 9
            else 0.0
        )
        return float((lp + rp) * 0.5)

    def reset_session(self) -> None:
        """Clear active reference & smoothing state (never alters scene objects)."""
        self._left_filter.reset()
        self._right_filter.reset()
        self._reference = None
        self._initial_object = None
        self._pre_scene_objects = None
        self._target_index = -1
        self._last_raw_angle_rad = 0.0
        self._unwrapped_angle_deg = 0.0
        self._pinch_drop_streak = 0
        self._has_meaningful_change = False

    def commit(self, scene: DrawingScene, *, exit_mode: bool = False) -> bool:
        """Commit an active transformation as one logical Undo/Redo step."""
        committed = False
        if self._pre_scene_objects is not None and self._has_meaningful_change:
            scene.commit_external_snapshot(self._pre_scene_objects)
            committed = True
        self.reset_session()
        if exit_mode:
            self.state = TransformState(mode_active=False)
        else:
            self.state.transforming = False
            self.state.left_anchor = None
            self.state.right_anchor = None
            self.state.midpoint = None
            self.state.scale_factor = 1.0
            self.state.rotation_delta_deg = 0.0
            self.state.translation = (0.0, 0.0)
        return committed

    def cancel(self, scene: DrawingScene) -> bool:
        """Revert an uncommitted active transformation without adding an Undo entry."""
        if self._pre_scene_objects is None:
            self.reset_session()
            self.state.transforming = False
            return False

        selected_id = self._initial_object.id if self._initial_object is not None else None
        scene.objects = deepcopy(self._pre_scene_objects)
        if selected_id is not None:
            for obj in scene.objects:
                obj.selected = obj.id == selected_id
        scene.mark_dirty()
        self.reset_session()
        self.state = TransformState(
            mode_active=self.state.mode_active,
            transforming=False,
            paused=True,
            selected_id=selected_id,
            status_text="Transform Cancelled",
        )
        return True

    def update(
        self,
        *,
        mode_active: bool,
        scene: DrawingScene,
        selected_obj: SceneObject | None,
        assignment: HandAssignment,
        primary_decision: GestureDecision,
        secondary_decision: GestureDecision,
        aspect_ratio: float,
        ui_blocked: bool = False,
    ) -> TransformState:
        """Process current frame's two-hand state inside Transform Mode safely."""
        if not mode_active or selected_obj is None or not self.is_transformable(selected_obj):
            if self._pre_scene_objects is not None:
                self.commit(scene)
            else:
                self.reset_session()
            self.state = TransformState(
                mode_active=bool(mode_active),
                selected_id=selected_obj.id if selected_obj is not None else None,
                status_text="Select an object first" if mode_active else "",
            )
            return self.state

        left_hand = assignment.left_hand
        right_hand = assignment.right_hand
        if left_hand is None or right_hand is None:
            was_active = self._reference is not None
            if self._pre_scene_objects is not None:
                self.commit(scene)
            else:
                self.reset_session()
            self.state = TransformState(
                mode_active=True,
                transforming=False,
                paused=was_active,
                selected_id=selected_obj.id,
                status_text="Paused — show both hands" if was_active else "Show both hands & pinch",
            )
            return self.state

        left_dec = self._decision_for_side("Left", primary_decision, secondary_decision)
        right_dec = self._decision_for_side("Right", primary_decision, secondary_decision)
        raw_left = self._anchor_for_hand(left_hand, left_dec)
        raw_right = self._anchor_for_hand(right_hand, right_dec)

        locked = self._reference is not None
        both_pinched = (
            not ui_blocked
            and self._is_engaged(left_dec, locked=locked)
            and self._is_engaged(right_dec, locked=locked)
        )
        # 3-frame flicker grace when turning wrists in front of camera while both hands stay visible
        if not both_pinched and locked and not ui_blocked and self._pinch_drop_streak < 3:
            self._pinch_drop_streak += 1
            both_pinched = True
        elif both_pinched:
            self._pinch_drop_streak = 0

        if not both_pinched:
            was_active = self._reference is not None
            if self._pre_scene_objects is not None:
                self.commit(scene)
            else:
                self.reset_session()
            mid_preview, _, _ = self._measure_pair(raw_left, raw_right, aspect_ratio)
            self.state = TransformState(
                mode_active=True,
                transforming=False,
                paused=was_active,
                selected_id=selected_obj.id,
                left_anchor=raw_left,
                right_anchor=raw_right,
                midpoint=mid_preview,
                status_text="Pinch both hands to transform",
            )
            return self.state

        # If selection switched mid-stream, commit prior object first
        if self._initial_object is not None and self._initial_object.id != selected_obj.id:
            self.commit(scene)

        # Fresh anchor capture on engagement start
        if self._reference is None or self._initial_object is None:
            self._left_filter.reset()
            self._right_filter.reset()
            f_left, f_right = self._filtered_pair(raw_left, raw_right)
            mid, dist_iso, ang_rad = self._measure_pair(f_left, f_right, aspect_ratio)
            self._reference = TransformReference(
                left_pos=f_left,
                right_pos=f_right,
                midpoint=mid,
                distance_iso=max(dist_iso, self.min_hand_distance_iso),
                angle_rad=ang_rad,
                aspect_ratio=max(0.25, float(aspect_ratio)),
                z_diff=self._hand_z_diff(left_hand, right_hand),
                pitch_ref=self._hand_palm_pitch(left_hand, right_hand),
            )
            self._pre_scene_objects = deepcopy(scene.objects)
            self._initial_object = deepcopy(selected_obj)
            self._target_index = self._find_index(scene, selected_obj.id)
            self._last_raw_angle_rad = ang_rad
            self._unwrapped_angle_deg = 0.0
            self._has_meaningful_change = False

            self.state = TransformState(
                mode_active=True,
                transforming=True,
                paused=False,
                selected_id=selected_obj.id,
                left_anchor=f_left,
                right_anchor=f_right,
                midpoint=mid,
                scale_factor=1.0,
                rotation_delta_deg=0.0,
                translation=(0.0, 0.0),
                status_text="Locked | Scale 1.00x | Rot +0deg",
            )
            return self.state

        # Active transformation: compute everything relative to initial reference state
        f_left, f_right = self._filtered_pair(raw_left, raw_right)
        ref = self._reference
        curr_mid, curr_dist_iso, curr_ang_rad = self._measure_pair(
            f_left, f_right, ref.aspect_ratio
        )

        # 1. Translation delta relative to initial midpoint (clamped gently to canvas)
        dx = curr_mid.x - ref.midpoint.x
        dy = curr_mid.y - ref.midpoint.y
        init_cx, init_cy, init_w, init_h = get_object_bounds(self._initial_object)
        clamped_cx = max(0.02, min(0.98, init_cx + dx))
        clamped_cy = max(0.02, min(0.98, init_cy + dy))
        eff_dx = clamped_cx - init_cx
        eff_dy = clamped_cy - init_cy

        # 2. Uniform scale factor relative to initial hand distance (scaled by user sensitivity)
        sens = max(0.4, min(2.0, float(self.sensitivity)))
        raw_ratio = curr_dist_iso / max(ref.distance_iso, _MIN_HAND_DISTANCE_ISO)
        raw_scale = 1.0 + (raw_ratio - 1.0) * sens
        scale = max(self.min_scale, min(self.max_scale, raw_scale))
        scale = self._clamp_scale_for_object(scale, init_w, init_h)

        # 3. Signed unwrapped angle relative to initial reference line (around +/-180 safe)
        if curr_dist_iso >= _MIN_HAND_DISTANCE_ISO:
            step_rad = _wrap_angle_diff(curr_ang_rad, self._last_raw_angle_rad)
            self._last_raw_angle_rad = curr_ang_rad
            self._unwrapped_angle_deg += math.degrees(step_rad) * sens * self.rotation_gain
        rot_delta_deg = self._unwrapped_angle_deg

        # Depth diff orbits 3D Yaw (tilt_y); palm forward/back slope orbits 3D Pitch (tilt_x)
        d_yaw_3d = (self._hand_z_diff(left_hand, right_hand) - ref.z_diff) * 280.0
        d_pitch_3d = (self._hand_palm_pitch(left_hand, right_hand) - ref.pitch_ref) * 420.0
        updated = self.apply_relative_transform(
            self._initial_object,
            dx=eff_dx,
            dy=eff_dy,
            scale=scale,
            rotation_delta_deg=rot_delta_deg,
            aspect_ratio=ref.aspect_ratio,
            yaw_delta_3d=d_yaw_3d,
            pitch_delta_3d=d_pitch_3d,
        )
        if updated is not None:
            idx = self._target_index
            if not (0 <= idx < len(scene.objects) and scene.objects[idx].id == updated.id):
                idx = self._find_index(scene, updated.id)
                self._target_index = idx
            if 0 <= idx < len(scene.objects):
                scene.objects[idx] = updated
                scene.mark_dirty()

        if (
            abs(eff_dx) > 1e-4
            or abs(eff_dy) > 1e-4
            or abs(scale - 1.0) > 1e-3
            or abs(rot_delta_deg) > 0.25
        ):
            self._has_meaningful_change = True

        self.state = TransformState(
            mode_active=True,
            transforming=True,
            paused=False,
            selected_id=selected_obj.id,
            left_anchor=f_left,
            right_anchor=f_right,
            midpoint=curr_mid,
            scale_factor=scale,
            rotation_delta_deg=rot_delta_deg,
            translation=(eff_dx, eff_dy),
            status_text=f"Scale {scale:.2f}x | Rot {rot_delta_deg:+.0f}deg",
        )
        return self.state

    @staticmethod
    def _find_index(scene: DrawingScene, obj_id: str) -> int:
        for i, item in enumerate(scene.objects):
            if item.id == obj_id:
                return i
        return -1

    @staticmethod
    def _clamp_scale_for_object(scale: float, init_w: float, init_h: float) -> float:
        min_dim = max(1e-4, min(init_w, init_h))
        max_dim = max(1e-4, max(init_w, init_h))
        low = _MIN_OBJ_DIM / min_dim
        high = _MAX_OBJ_DIM / max_dim
        if low > high:
            return scale
        return max(low, min(high, scale))

    @staticmethod
    def apply_relative_transform(
        initial_obj: SceneObject,
        *,
        dx: float,
        dy: float,
        scale: float,
        rotation_delta_deg: float,
        aspect_ratio: float = 16.0 / 9.0,
        yaw_delta_3d: float = 0.0,
        pitch_delta_3d: float = 0.0,
    ) -> SceneObject | None:
        """Pure function transforming a snapshot object cleanly without mutation drift."""
        if not TwoHandTransformController.is_transformable(initial_obj):
            return None

        out = deepcopy(initial_obj)
        init_cx, init_cy, _, _ = get_object_bounds(initial_obj)
        pivot = Point2D(init_cx, init_cy)

        if isinstance(out, FreehandStroke):
            out.points = [
                _transform_point_iso(pt, pivot, dx, dy, scale, rotation_delta_deg, aspect_ratio)
                for pt in out.points
            ]
            out.rotation_deg = (initial_obj.rotation_deg + rotation_delta_deg) % 360.0
            if (
                getattr(initial_obj, "depth_3d", 0.0) > 0.005
                or getattr(initial_obj.style, "brush_style", BrushStyle.STANDARD)
                != BrushStyle.STANDARD
            ):
                out.tilt_y = ((initial_obj.tilt_y + yaw_delta_3d + 180.0) % 360.0) - 180.0
                out.tilt_x = max(-75.0, min(75.0, initial_obj.tilt_x + pitch_delta_3d))
            return out

        # GeometricShape
        if out.shape_type == ShapeType.LINE and out.line_start and out.line_end:
            out.line_start = _transform_point_iso(
                out.line_start, pivot, dx, dy, scale, rotation_delta_deg, aspect_ratio
            )
            out.line_end = _transform_point_iso(
                out.line_end, pivot, dx, dy, scale, rotation_delta_deg, aspect_ratio
            )
            out.center = Point2D(
                (out.line_start.x + out.line_end.x) * 0.5,
                (out.line_start.y + out.line_end.y) * 0.5,
            )
            out.width = max(_MIN_OBJ_DIM, abs(out.line_end.x - out.line_start.x))
            out.height = max(_MIN_OBJ_DIM, abs(out.line_end.y - out.line_start.y))
            out.rotation_deg = (initial_obj.rotation_deg + rotation_delta_deg) % 360.0
            return out

        # Scale & translate center/vertices cleanly; rotation_deg drives unified isotropic rendering
        new_cx = initial_obj.center.x + dx
        new_cy = initial_obj.center.y + dy
        out.center = Point2D(new_cx, new_cy)
        out.width = max(_MIN_OBJ_DIM, min(_MAX_OBJ_DIM, initial_obj.width * scale))
        out.height = max(_MIN_OBJ_DIM, min(_MAX_OBJ_DIM, initial_obj.height * scale))
        out.rotation_deg = (initial_obj.rotation_deg + rotation_delta_deg) % 360.0
        if (
            out.shape_type in THREE_D_SHAPE_TYPES
            or getattr(initial_obj, "depth_3d", 0.0) > 0.005
            or getattr(initial_obj.style, "brush_style", BrushStyle.STANDARD) != BrushStyle.STANDARD
        ):
            out.tilt_y = ((initial_obj.tilt_y + yaw_delta_3d + 180.0) % 360.0) - 180.0
            out.tilt_x = max(-75.0, min(75.0, initial_obj.tilt_x + pitch_delta_3d))

        if out.vertices:
            out.vertices = [
                _transform_point_iso(
                    v,
                    initial_obj.center,
                    dx,
                    dy,
                    scale,
                    0.0,  # DrawingScene already rotates vertices by rotation_deg
                    aspect_ratio,
                )
                for v in initial_obj.vertices
            ]
            if out.shape_type == ShapeType.ARROW and len(out.vertices) >= 2:
                out.line_start = out.vertices[0]
                out.line_end = out.vertices[1]
        return out

    @staticmethod
    def render_overlay(
        frame_bgr: np.ndarray,
        state: TransformState,
        accent_bgr: tuple[int, int, int] = (248, 189, 56),
    ) -> np.ndarray:
        """Render non-cluttered two-hand Transform Mode connector, midpoint & status cues."""
        if not state.mode_active or frame_bgr is None or frame_bgr.size == 0:
            return frame_bgr
        if state.left_anchor is None or state.right_anchor is None:
            return frame_bgr

        h, w = frame_bgr.shape[:2]
        lx = int(round(state.left_anchor.x * w))
        ly = int(round(state.left_anchor.y * h))
        rx = int(round(state.right_anchor.x * w))
        ry = int(round(state.right_anchor.y * h))

        line_col = accent_bgr if state.transforming else (150, 175, 200)
        thickness = 2 if state.transforming else 1
        cv2.line(frame_bgr, (lx, ly), (rx, ry), line_col, thickness, cv2.LINE_AA)

        anchor_r = 10 if state.transforming else 7
        cv2.circle(frame_bgr, (lx, ly), anchor_r, (153, 72, 236), 2, cv2.LINE_AA)
        cv2.circle(frame_bgr, (rx, ry), anchor_r, (248, 189, 56), 2, cv2.LINE_AA)

        if state.midpoint is not None:
            mx = int(round(state.midpoint.x * w))
            my = int(round(state.midpoint.y * h))
            cv2.circle(
                frame_bgr, (mx, my), 6 if state.transforming else 4, line_col, -1, cv2.LINE_AA
            )
            cv2.circle(
                frame_bgr,
                (mx, my),
                11 if state.transforming else 7,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            if state.transforming and state.status_text:
                font = cv2.FONT_HERSHEY_SIMPLEX
                fscale = max(0.42, min(0.65, 0.48 * (min(w, h) / 720.0)))
                (tw, th), baseline = cv2.getTextSize(state.status_text, font, fscale, 1)
                bx = max(16, min(w - tw - 28, mx - tw // 2 - 8))
                by = max(16, min(h - th - baseline - 64, my - th - 24))
                cv2.rectangle(
                    frame_bgr,
                    (bx, by),
                    (bx + tw + 16, by + th + baseline + 10),
                    (12, 16, 26),
                    -1,
                )
                cv2.rectangle(
                    frame_bgr,
                    (bx, by),
                    (bx + tw + 16, by + th + baseline + 10),
                    accent_bgr,
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame_bgr,
                    state.status_text,
                    (bx + 8, by + 5 + th),
                    font,
                    fscale,
                    (245, 250, 255),
                    1,
                    cv2.LINE_AA,
                )
        return frame_bgr
