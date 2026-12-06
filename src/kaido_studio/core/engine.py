"""Thread-safe Creative Studio core engine orchestrating CV, drawing, shapes, and effects."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

from kaido_studio.camera.manager import CameraManager
from kaido_studio.camera_fx.filters import CameraFilterPipeline
from kaido_studio.colors.manager import ColorManager
from kaido_studio.config.settings import SettingsManager, StudioSettings
from kaido_studio.core.events import EventBus
from kaido_studio.core.models import (
    ActionType,
    CameraFilterMode,
    EffectConfig,
    EffectType,
    FrameMetrics,
    GeometricShape,
    GestureDecision,
    GestureType,
    Point2D,
    RGBAColor,
    SceneObject,
    ShapeType,
    SmoothingMethod,
    ToolMode,
)
from kaido_studio.drawing.canvas import DrawingScene, render_scene_object
from kaido_studio.drawing.smoothing import create_point_filter
from kaido_studio.effects.engine import EffectsEngine
from kaido_studio.gestures.recognizer import GestureRecognizer
from kaido_studio.shapes.manipulator import ShapeManipulator, get_object_bounds
from kaido_studio.shapes.recognizer import ShapeRecognizer
from kaido_studio.tracking.hand_tracker import HandTracker

UIHitCallback = Callable[[Point2D, bool], bool]


class StudioEngine:
    """
    Unified, thread-safe orchestrator for Kaido Interactive Creative Studio.

    Decoupled completely from PySide6 so it can be unit-tested headlessly and driven
    from a QThread worker without UI thread blocking.
    """

    def __init__(
        self,
        settings_manager: SettingsManager | None = None,
        camera_manager: CameraManager | None = None,
        hand_tracker: HandTracker | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.events = EventBus()
        self.settings_manager = settings_manager or SettingsManager()
        self.settings: StudioSettings = self.settings_manager.load()

        self.camera = camera_manager or CameraManager(
            device_index=self.settings.camera.device_index,
            width=self.settings.camera.width,
            height=self.settings.camera.height,
            fps=self.settings.camera.fps,
            mirror=self.settings.camera.mirror,
            use_demo_fallback=self.settings.camera.use_demo_fallback,
        )
        self.tracker = hand_tracker or HandTracker(
            max_hands=self.settings.tracking.max_hands,
            min_detection_confidence=self.settings.tracking.min_detection_confidence,
            min_tracking_confidence=self.settings.tracking.min_tracking_confidence,
        )
        self.gestures = GestureRecognizer(deepcopy(self.settings.gestures))
        self.scene = DrawingScene(min_point_delta=0.0022)
        self.shape_recognizer = ShapeRecognizer(
            confidence_threshold=self.settings.drawing.shape_confidence_threshold,
            min_points=self.settings.drawing.min_stroke_points,
        )
        self.shape_manipulator = ShapeManipulator()

        eff_configs = {eff: self.settings.get_effect_config(eff) for eff in EffectType}
        self.effects = EffectsEngine(configs=eff_configs, max_particles=600)
        self.camera_fx = CameraFilterPipeline(
            mode=self.settings.camera.filter_mode,
            intensity=self.settings.camera.filter_intensity,
        )
        self.colors = ColorManager(
            active_hex=self.settings.colors.active_hex,
            opacity=self.settings.colors.opacity,
            brush_size=self.settings.drawing.brush_size,
            eraser_size=self.settings.drawing.eraser_size,
            favorites=list(self.settings.colors.favorites),
        )

        self.active_tool: ToolMode = ToolMode.DRAW
        self.show_landmarks: bool = self.settings.ui.show_landmarks
        self.show_hud: bool = self.settings.ui.show_hud
        self.color_panel_open: bool = False
        self.hand_control_enabled: bool = True

        self._apply_smoothing_settings()

        # Gesture interaction state
        self._gesture_drawing: bool = False
        self._gesture_erasing: bool = False
        self._gesture_grab_id: str | None = None
        self._gesture_grab_handle: str | None = None
        self._gesture_prev_pt: Point2D | None = None
        self._gesture_grab_undo_recorded: bool = False
        self._ui_pinch_consumed: bool = False

        # Pointer / mouse interaction state
        self._mouse_mode_active: str | None = None
        self._mouse_prev_pt: Point2D | None = None
        self._mouse_shape_origin: Point2D | None = None
        self._preview_shape: GeometricShape | None = None
        self._mouse_grab_id: str | None = None
        self._mouse_grab_handle: str | None = None
        self._mouse_grab_undo_recorded: bool = False

        self._last_frame_ts: float = time.monotonic()
        self._fps_ema: float = 0.0
        self._frame_size: tuple[int, int] = (
            self.settings.camera.width,
            self.settings.camera.height,
        )
        self.last_decision: GestureDecision = GestureDecision()
        self.last_metrics: FrameMetrics = FrameMetrics()
        self.last_composited_frame: np.ndarray | None = None
        self._ui_overlay_rects_norm: list[tuple[float, float, float, float]] = []
        self._pending_notifications: list[tuple[str, object]] = []

    def set_ui_overlay_rects(self, rects: list[tuple[float, float, float, float]]) -> None:
        """Thread-safe registration of visible floating panel bounds in normalized [0..1] space."""
        with self._lock:
            self._ui_overlay_rects_norm = list(rects)

    def pop_notifications(self) -> list[tuple[str, object]]:
        """Drain queued thread-safe UI notifications on the main GUI thread."""
        with self._lock:
            out = list(self._pending_notifications)
            self._pending_notifications.clear()
            return out

    def _is_point_over_ui_overlay(self, pt: Point2D) -> bool:
        for x0, y0, x1, y1 in self._ui_overlay_rects_norm:
            if x0 <= pt.x <= x1 and y0 <= pt.y <= y1:
                return True
        return False

    def _apply_smoothing_settings(self) -> None:
        d = self.settings.drawing
        self.scene.set_filter(
            create_point_filter(
                d.smoothing_method,
                one_euro_min_cutoff=d.one_euro_min_cutoff,
                one_euro_beta=d.one_euro_beta,
                one_euro_d_cutoff=d.one_euro_d_cutoff,
                kalman_process_noise=d.kalman_process_noise,
                kalman_measurement_noise=d.kalman_measurement_noise,
                moving_avg_window=d.moving_avg_window,
            )
        )

    def set_smoothing_method(self, method: SmoothingMethod) -> None:
        with self._lock:
            self.settings.drawing.smoothing_method = method
            self._apply_smoothing_settings()

    def set_auto_shape_correction(self, enabled: bool) -> None:
        with self._lock:
            self.settings.drawing.auto_shape_correction = bool(enabled)

    def set_tool(self, tool: ToolMode) -> None:
        with self._lock:
            self.active_tool = tool
            if tool != ToolMode.SELECT:
                self.shape_manipulator.clear_selection(self.scene)
            self.events.emit("tool_changed", tool)

    def set_camera_filter(self, mode: CameraFilterMode, intensity: float | None = None) -> None:
        with self._lock:
            self.camera_fx.set_mode(mode)
            self.settings.camera.filter_mode = mode
            if intensity is not None:
                self.camera_fx.set_intensity(intensity)
                self.settings.camera.filter_intensity = self.camera_fx.intensity

    def set_effect_config(self, effect_type: EffectType, cfg: EffectConfig) -> None:
        with self._lock:
            self.effects.set_config(effect_type, cfg)
            self.settings.set_effect_config(effect_type, cfg)

    def set_effect_enabled(self, effect_type: EffectType, enabled: bool) -> None:
        with self._lock:
            self.effects.set_enabled(effect_type, enabled)
            cfg = self.effects.get_config(effect_type)
            self.settings.set_effect_config(effect_type, cfg)

    def apply_color_to_selection(self) -> bool:
        with self._lock:
            sel = self.shape_manipulator.get_selected(self.scene)
            if sel is None:
                return False
            return self.shape_manipulator.update_style(
                self.scene,
                sel.id,
                color=self.colors.active_color,
                thickness=self.colors.brush_size,
                opacity=self.colors.opacity,
            )

    def step_live_camera(
        self, ui_hit_cb: UIHitCallback | None = None
    ) -> tuple[np.ndarray, FrameMetrics, GestureDecision]:
        """Read next frame from CameraManager and process the full studio pipeline."""
        ok, frame = self.camera.read_frame()
        if not ok or frame is None:
            # Generate fallback synthetic frame to keep workspace responsive
            w, h = self.camera.actual_size()
            frame = np.zeros((max(240, h), max(320, w), 3), dtype=np.uint8)
        return self.process_frame(frame, ui_hit_cb=ui_hit_cb)

    def process_frame(
        self,
        raw_bgr: np.ndarray,
        timestamp: float | None = None,
        ui_hit_cb: UIHitCallback | None = None,
    ) -> tuple[np.ndarray, FrameMetrics, GestureDecision]:
        """Execute full CV + Drawing + FX + Selection compositing pipeline on one BGR frame."""
        now = time.monotonic() if timestamp is None else timestamp
        dt = max(1e-3, min(0.1, now - self._last_frame_ts))
        self._last_frame_ts = now
        inst_fps = 1.0 / dt
        self._fps_ema = (
            inst_fps if self._fps_ema == 0.0 else (0.85 * self._fps_ema + 0.15 * inst_fps)
        )

        h, w = raw_bgr.shape[:2]
        with self._lock:
            self._frame_size = (w, h)
            self.shape_recognizer.set_aspect_ratio(w, h)

            # 1. Run MediaPipe hand tracking on unfiltered natural frame
            hands = (
                self.tracker.process_bgr(raw_bgr, timestamp=now)
                if self.hand_control_enabled
                else []
            )
            primary_hand = hands[0] if hands else None

            # 2. Recognize stabilized gesture
            decision = self.gestures.process(primary_hand, timestamp=now)
            self.last_decision = decision

            # 3. Execute gesture-driven drawing / erase / manipulation / triggers
            if self.hand_control_enabled:
                self._handle_gesture_state(decision, w, h, ui_hit_cb)

            # 4. Process camera visual filter independently of canvas
            filtered_cam = self.camera_fx.process(raw_bgr)

            # 5. Prepare drawing layer (cached committed + active stroke/preview)
            committed_bgra = self.scene.get_committed_bgra(w, h)
            if self.scene.active_stroke is not None or self._preview_shape is not None:
                active_layer = committed_bgra.copy()
                if self.scene.active_stroke is not None:
                    render_scene_object(active_layer, self.scene.active_stroke, w, h)
                if self._preview_shape is not None:
                    render_scene_object(active_layer, self._preview_shape, w, h)
            else:
                active_layer = committed_bgra

            # 6. Composite drawing over filtered camera feed
            composited = _alpha_composite_bgra_over_bgr(filtered_cam, active_layer)

            # 7. Update and composite visual effects
            is_drawing_now = self._gesture_drawing or (self._mouse_mode_active == "draw")
            ctx = self.effects.update(
                dt=dt,
                width=w,
                height=h,
                decision=decision,
                is_drawing=is_drawing_now,
                drawing_layer_bgra=active_layer,
            )
            composited = self.effects.render(composited, ctx)

            # 8. Selection handles & gizmos
            accent_bgr = RGBAColor.from_hex(self.settings.ui.accent_hex).to_bgr()
            composited = self.shape_manipulator.render_selection_overlay(
                composited,
                self.scene,
                accent_bgr=accent_bgr,
            )

            # 9. Hand skeleton & futuristic gesture cursor indicator
            if self.show_landmarks and hands:
                self.tracker.draw_overlay(composited, hands, accent_bgr=accent_bgr)
            if self.show_hud and decision.cursor is not None:
                self._draw_gesture_cursor(composited, decision, w, h, accent_bgr)

            metrics = FrameMetrics(
                fps=round(self._fps_ema, 1),
                camera_active=self.camera.is_opened and not self.camera.is_demo_mode,
                demo_mode=self.camera.is_demo_mode,
                resolution=(w, h),
                hands_detected=len(hands),
                active_gesture=decision.label,
                active_action=decision.action.value,
                active_particles=len(self.effects.particles),
                object_count=len(self.scene.objects),
                status_message=self.camera.last_error,
            )
            self.last_metrics = metrics
            self.last_composited_frame = composited
            return composited, metrics, decision

    def _handle_gesture_state(
        self,
        decision: GestureDecision,
        width: int,
        height: int,
        ui_hit_cb: UIHitCallback | None,
    ) -> None:
        action = decision.action
        cursor = decision.cursor

        # One-shot triggered actions (panel toggles, effect toggle, palm-hold clear)
        if decision.triggered:
            if action == ActionType.TOGGLE_COLOR_PANEL:
                self.color_panel_open = not self.color_panel_open
                self._pending_notifications.append(("toggle_color_panel", self.color_panel_open))
                self.events.emit("toggle_color_panel", self.color_panel_open)
            elif action == ActionType.TOGGLE_EFFECTS:
                enabled = self.effects.toggle_master()
                self._pending_notifications.append(("effects_toggled", enabled))
                self.events.emit("effects_toggled", enabled)
            elif action == ActionType.CLEAR_CANVAS:
                if self.scene.clear():
                    self._pending_notifications.append(("canvas_cleared", None))
                    self.events.emit("canvas_cleared", None)

        # Effective tool mapping for index-finger DRAW pose
        effective_draw = action == ActionType.DRAW and self.active_tool not in (
            ToolMode.ERASER,
            ToolMode.SELECT,
        )
        effective_erase = (action == ActionType.ERASE) or (
            action == ActionType.DRAW and self.active_tool == ToolMode.ERASER
        )

        # Handle Drawing stroke lifecycle
        if effective_draw and cursor is not None:
            if not self._gesture_drawing:
                if decision.raw_gesture == GestureType.DRAW:
                    style = self.colors.build_drawing_style(
                        glow=self.effects.is_enabled(EffectType.NEON_GLOW),
                        rainbow=self.effects.is_enabled(EffectType.RAINBOW_TRAIL),
                    )
                    self.scene.begin_stroke(cursor, style)
                    self._gesture_drawing = True
            elif decision.raw_gesture == GestureType.DRAW:
                self.scene.append_stroke_point(cursor)
        elif self._gesture_drawing:
            self._finish_current_stroke()
            self._gesture_drawing = False

        # Handle Eraser gesture lifecycle
        if effective_erase and cursor is not None:
            if not self._gesture_erasing:
                self.scene.begin_erase_session()
                self._gesture_erasing = True
            rad_norm = self.colors.eraser_size / float(max(240, min(width, height)))
            self.scene.erase_at(cursor, rad_norm)
        elif self._gesture_erasing:
            self.scene.end_erase_session()
            self._gesture_erasing = False

        # Handle Pinch / Grab interaction (UI overlays first, then Scene objects)
        if action == ActionType.GRAB_MOVE and cursor is not None:
            is_press = self._gesture_prev_pt is None and not self._ui_pinch_consumed
            if is_press and (
                self._is_point_over_ui_overlay(cursor)
                or (ui_hit_cb is not None and ui_hit_cb(cursor, True))
            ):
                self._ui_pinch_consumed = True
                self._pending_notifications.append(("gesture_ui_pinch", (cursor, True)))
            elif self._ui_pinch_consumed:
                if ui_hit_cb is not None:
                    ui_hit_cb(cursor, False)
                self._pending_notifications.append(("gesture_ui_pinch", (cursor, False)))
            else:
                self._handle_gesture_object_drag(cursor)
        else:
            self._gesture_grab_id = None
            self._gesture_grab_handle = None
            self._gesture_prev_pt = None
            self._gesture_grab_undo_recorded = False
            self._ui_pinch_consumed = False

    def _finish_current_stroke(self) -> SceneObject | None:
        committed = self.scene.finish_stroke(
            recognizer=self.shape_recognizer,
            auto_correct=self.settings.drawing.auto_shape_correction,
            min_points=self.settings.drawing.min_stroke_points,
        )
        if isinstance(committed, GeometricShape):
            payload = (committed.shape_type.value, committed.confidence)
            self._pending_notifications.append(("shape_recognized", payload))
            self.events.emit("shape_recognized", payload)
        return committed

    def _handle_gesture_object_drag(self, cursor: Point2D) -> None:
        if self._gesture_grab_id is None:
            hit = self.shape_manipulator.hit_test(self.scene, cursor, tolerance=0.036)
            if hit is not None:
                self.shape_manipulator.select_object(self.scene, hit.id)
                self._gesture_grab_id = hit.id
                self._gesture_grab_handle = (
                    self.shape_manipulator.hit_test_handle(hit, cursor, tolerance=0.036) or "body"
                )
                self._gesture_prev_pt = cursor
                self._gesture_grab_undo_recorded = False
            else:
                self._gesture_prev_pt = cursor
            return

        if self._gesture_prev_pt is None:
            self._gesture_prev_pt = cursor
            return

        dx = cursor.x - self._gesture_prev_pt.x
        dy = cursor.y - self._gesture_prev_pt.y
        if abs(dx) < 1e-4 and abs(dy) < 1e-4:
            return

        record = not self._gesture_grab_undo_recorded
        self._apply_drag_transform(
            self._gesture_grab_id,
            self._gesture_grab_handle or "body",
            self._gesture_prev_pt,
            cursor,
            record_undo=record,
        )
        self._gesture_grab_undo_recorded = True
        self._gesture_prev_pt = cursor

    def _apply_drag_transform(
        self,
        obj_id: str,
        handle: str,
        prev_pt: Point2D,
        curr_pt: Point2D,
        record_undo: bool,
    ) -> None:
        if handle == "body":
            self.shape_manipulator.move_object(
                self.scene,
                obj_id,
                curr_pt.x - prev_pt.x,
                curr_pt.y - prev_pt.y,
                record_undo=record_undo,
            )
            return

        obj = self.shape_manipulator._find(self.scene, obj_id)
        if obj is None:
            return
        cx, cy, _, _ = get_object_bounds(obj)
        if handle == "rotate":
            ang = math.degrees(math.atan2(curr_pt.y - cy, curr_pt.x - cx)) + 90.0
            self.shape_manipulator.set_object_rotation(
                self.scene, obj_id, ang, record_undo=record_undo
            )
        elif handle.startswith("resize_"):
            d_prev = max(0.02, math.hypot(prev_pt.x - cx, prev_pt.y - cy))
            d_curr = max(0.02, math.hypot(curr_pt.x - cx, curr_pt.y - cy))
            ratio = max(0.5, min(2.0, d_curr / d_prev))
            self.shape_manipulator.resize_object(
                self.scene, obj_id, ratio, ratio, record_undo=record_undo
            )

    # ------------------------------------------------------------------
    # Mouse / Touch Canvas Interaction (works seamlessly alongside hands)
    # ------------------------------------------------------------------

    def pointer_press(self, norm_pt: Point2D) -> None:
        with self._lock:
            if self.active_tool == ToolMode.DRAW:
                style = self.colors.build_drawing_style(
                    glow=self.effects.is_enabled(EffectType.NEON_GLOW),
                    rainbow=self.effects.is_enabled(EffectType.RAINBOW_TRAIL),
                )
                self.scene.begin_stroke(norm_pt, style)
                self._mouse_mode_active = "draw"
            elif self.active_tool == ToolMode.ERASER:
                self.scene.begin_erase_session()
                rad = self.colors.eraser_size / float(max(240, min(*self._frame_size)))
                self.scene.erase_at(norm_pt, rad)
                self._mouse_mode_active = "erase"
            elif self.active_tool == ToolMode.SELECT:
                hit = self.shape_manipulator.hit_test(self.scene, norm_pt, tolerance=0.03)
                if hit is not None:
                    self.shape_manipulator.select_object(self.scene, hit.id)
                    self._mouse_grab_id = hit.id
                    self._mouse_grab_handle = (
                        self.shape_manipulator.hit_test_handle(hit, norm_pt, tolerance=0.03)
                        or "body"
                    )
                    self._mouse_prev_pt = norm_pt
                    self._mouse_grab_undo_recorded = False
                    self._mouse_mode_active = "select_drag"
                    self.events.emit("selection_changed", hit)
                else:
                    self.shape_manipulator.clear_selection(self.scene)
                    self._mouse_mode_active = None
                    self.events.emit("selection_changed", None)
            else:
                self._mouse_shape_origin = norm_pt
                self._mouse_mode_active = "shape_place"
                self._preview_shape = self._build_drag_shape(norm_pt, norm_pt)

    def pointer_move(self, norm_pt: Point2D) -> None:
        with self._lock:
            if self._mouse_mode_active == "draw":
                self.scene.append_stroke_point(norm_pt)
            elif self._mouse_mode_active == "erase":
                rad = self.colors.eraser_size / float(max(240, min(*self._frame_size)))
                self.scene.erase_at(norm_pt, rad)
            elif (
                self._mouse_mode_active == "select_drag"
                and self._mouse_grab_id
                and self._mouse_prev_pt
            ):
                record = not self._mouse_grab_undo_recorded
                self._apply_drag_transform(
                    self._mouse_grab_id,
                    self._mouse_grab_handle or "body",
                    self._mouse_prev_pt,
                    norm_pt,
                    record_undo=record,
                )
                self._mouse_grab_undo_recorded = True
                self._mouse_prev_pt = norm_pt
            elif self._mouse_mode_active == "shape_place" and self._mouse_shape_origin:
                self._preview_shape = self._build_drag_shape(self._mouse_shape_origin, norm_pt)

    def pointer_release(self, norm_pt: Point2D) -> None:
        with self._lock:
            if self._mouse_mode_active == "draw":
                self._finish_current_stroke()
            elif self._mouse_mode_active == "erase":
                self.scene.end_erase_session()
            elif self._mouse_mode_active == "shape_place" and self._mouse_shape_origin:
                shape = self._build_drag_shape(self._mouse_shape_origin, norm_pt)
                if shape is not None and (shape.width > 0.015 or shape.height > 0.015):
                    self.scene.add_object(shape)
                    self.shape_manipulator.select_object(self.scene, shape.id)
                    self.events.emit("selection_changed", shape)
                self._preview_shape = None
                self._mouse_shape_origin = None
            self._mouse_mode_active = None
            self._mouse_prev_pt = None
            self._mouse_grab_id = None
            self._mouse_grab_handle = None
            self._mouse_grab_undo_recorded = False

    def _build_drag_shape(self, p0: Point2D, p1: Point2D) -> GeometricShape | None:
        style = self.colors.build_drawing_style(
            glow=self.effects.is_enabled(EffectType.NEON_GLOW),
            rainbow=self.effects.is_enabled(EffectType.RAINBOW_TRAIL),
        )
        mapping = {
            ToolMode.SHAPE_LINE: ShapeType.LINE,
            ToolMode.SHAPE_CIRCLE: ShapeType.CIRCLE,
            ToolMode.SHAPE_RECTANGLE: ShapeType.RECTANGLE,
            ToolMode.SHAPE_SQUARE: ShapeType.SQUARE,
            ToolMode.SHAPE_TRIANGLE: ShapeType.TRIANGLE,
        }
        stype = mapping.get(self.active_tool)
        if stype is None:
            return None

        if stype == ShapeType.LINE:
            cx, cy = (p0.x + p1.x) * 0.5, (p0.y + p1.y) * 0.5
            return GeometricShape(
                shape_type=ShapeType.LINE,
                center=Point2D(cx, cy),
                width=max(0.01, abs(p1.x - p0.x)),
                height=max(0.01, abs(p1.y - p0.y)),
                style=style,
                line_start=p0,
                line_end=p1,
            )

        cx = (p0.x + p1.x) * 0.5
        cy = (p0.y + p1.y) * 0.5
        w = max(0.01, abs(p1.x - p0.x))
        h = max(0.01, abs(p1.y - p0.y))
        aspect = max(0.25, self._frame_size[0] / float(max(1, self._frame_size[1])))
        if stype in (ShapeType.SQUARE, ShapeType.CIRCLE):
            side_y = max(h, w * aspect)
            h = side_y
            w = side_y / aspect

        if stype == ShapeType.TRIANGLE:
            verts = [
                Point2D(cx, cy - h * 0.5),
                Point2D(cx - w * 0.5, cy + h * 0.5),
                Point2D(cx + w * 0.5, cy + h * 0.5),
            ]
            return GeometricShape(
                shape_type=ShapeType.TRIANGLE,
                center=Point2D(cx, cy),
                width=w,
                height=h,
                style=style,
                vertices=verts,
            )

        return GeometricShape(
            shape_type=stype,
            center=Point2D(cx, cy),
            width=w,
            height=h,
            style=style,
        )

    def _draw_gesture_cursor(
        self,
        frame: np.ndarray,
        decision: GestureDecision,
        width: int,
        height: int,
        accent_bgr: tuple[int, int, int],
    ) -> None:
        if decision.cursor is None:
            return
        px = int(round(decision.cursor.x * width))
        py = int(round(decision.cursor.y * height))
        if decision.action == ActionType.ERASE or (
            decision.action == ActionType.DRAW and self.active_tool == ToolMode.ERASER
        ):
            rad = max(8, int(round(self.colors.eraser_size * (min(width, height) / 720.0))))
            cv2.circle(frame, (px, py), rad, (235, 235, 245), 2, cv2.LINE_AA)
            return

        col = (
            self.colors.active_color.to_bgr() if decision.action == ActionType.DRAW else accent_bgr
        )
        rad = max(7, int(round(self.colors.brush_size * 0.9)))
        cv2.circle(frame, (px, py), rad, col, 2, cv2.LINE_AA)
        cv2.circle(frame, (px, py), 3, (255, 255, 255), -1, cv2.LINE_AA)
        if 0.0 < decision.stability_progress < 1.0:
            end_angle = int(round(360.0 * decision.stability_progress))
            cv2.ellipse(
                frame,
                (px, py),
                (rad + 6, rad + 6),
                -90,
                0,
                end_angle,
                accent_bgr,
                2,
                cv2.LINE_AA,
            )

    def export_artwork(self, path: Path, transparent_canvas_only: bool = False) -> bool:
        with self._lock:
            w, h = self._frame_size
            if transparent_canvas_only:
                layer = self.scene.get_committed_bgra(w, h)
                return bool(cv2.imwrite(str(path), layer))
            if self.last_composited_frame is not None:
                return bool(cv2.imwrite(str(path), self.last_composited_frame))
            return False

    def shutdown(self) -> None:
        with self._lock:
            try:
                self.settings.colors.active_hex = self.colors.active_color.to_hex()
                self.settings.colors.opacity = self.colors.opacity
                self.settings.colors.favorites = [c.to_hex() for c in self.colors.favorites]
                self.settings.drawing.brush_size = self.colors.brush_size
                self.settings.drawing.eraser_size = self.colors.eraser_size
                self.settings.ui.show_landmarks = self.show_landmarks
                self.settings.ui.show_hud = self.show_hud
                self.settings_manager.save()
            except Exception:
                pass
            self.effects.clear_runtime_particles()
            self.camera.release()
            self.tracker.close()


def _alpha_composite_bgra_over_bgr(base_bgr: np.ndarray, overlay_bgra: np.ndarray) -> np.ndarray:
    alpha = overlay_bgra[:, :, 3:4]
    if not np.any(alpha):
        return base_bgr
    a_norm = alpha.astype(np.float32) * (1.0 / 255.0)
    fg = overlay_bgra[:, :, :3].astype(np.float32)
    bg = base_bgr.astype(np.float32)
    blended = fg * a_norm + bg * (1.0 - a_norm)
    return np.clip(blended, 0, 255).astype(np.uint8)
