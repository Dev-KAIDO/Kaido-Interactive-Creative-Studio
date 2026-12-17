"""Thread-safe Creative Studio core engine orchestrating CV, drawing, shapes, and effects."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from kaido_studio.camera.manager import CameraManager
from kaido_studio.camera_fx.filters import CameraFilterPipeline
from kaido_studio.colors.manager import ColorManager
from kaido_studio.config.settings import (
    CalibrationSettings,
    HandCapabilities,
    SettingsManager,
    StudioSettings,
)
from kaido_studio.core.audio import FeedbackAudioPlayer
from kaido_studio.core.cursor import CursorSnapshot, HandCursorController
from kaido_studio.core.events import EventBus
from kaido_studio.core.logging_config import LogRateLimiter
from kaido_studio.core.models import (
    THREE_D_SHAPE_TYPES,
    ActionType,
    BrushStyle,
    CameraFilterMode,
    DrawingStyle,
    EffectConfig,
    EffectType,
    FrameMetrics,
    FreehandStroke,
    GeometricShape,
    GestureDecision,
    GestureType,
    HandAssignment,
    HandRole,
    PerformanceProfile,
    Point2D,
    RGBAColor,
    SceneObject,
    ShapeType,
    SmoothingMethod,
    ToolMode,
)
from kaido_studio.dark_studio import DarkStudioRenderer
from kaido_studio.drawing.canvas import DrawingScene, _rotate_point, render_scene_object
from kaido_studio.drawing.smoothing import create_point_filter
from kaido_studio.effects.engine import EffectsEngine
from kaido_studio.gestures.recognizer import (
    ACTION_LABELS,
    DualHandGestureCoordinator,
    MappingConflict,
)
from kaido_studio.shapes.manipulator import ShapeManipulator, get_object_bounds
from kaido_studio.shapes.recognizer import ShapeRecognizer
from kaido_studio.tracking.calibration import CalibrationPhase, CalibrationSnapshot, HandCalibrator
from kaido_studio.tracking.hand_tracker import HandAssignmentManager, HandTracker
from kaido_studio.transform import TwoHandTransformController

UIHitCallback = Callable[[Point2D, bool], bool]
DIAG_LOGGER = logging.getLogger("kaido_studio.diagnostic")
LOGGER = logging.getLogger("kaido_studio.core")

PERFORMANCE_PROFILE_CONFIGS: dict[PerformanceProfile, dict[str, int]] = {
    PerformanceProfile.QUALITY: {
        "max_process_width": 1280,
        "model_complexity": 1,
        "glow_downsample": 2,
    },
    PerformanceProfile.BALANCED: {
        "max_process_width": 640,
        "model_complexity": 1,
        "glow_downsample": 2,
    },
    PerformanceProfile.PERFORMANCE: {
        "max_process_width": 480,
        "model_complexity": 0,
        "glow_downsample": 4,
    },
}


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
        self._err_limiter = LogRateLimiter(cooldown_seconds=5.0)
        self._shut_down = False
        self.events = EventBus()
        self.settings_manager = settings_manager or SettingsManager()
        self.settings: StudioSettings = self.settings_manager.load()
        LOGGER.info(
            "StudioEngine initializing (schema=v%d, dual_hand=%s, profile=%s).",
            self.settings.schema_version,
            self.settings.tracking.enable_dual_hand,
            self.settings.tracking.performance_profile.value,
        )

        self.camera = camera_manager or CameraManager(
            device_index=self.settings.camera.device_index,
            width=self.settings.camera.width,
            height=self.settings.camera.height,
            fps=self.settings.camera.fps,
            mirror=self.settings.camera.mirror,
            use_demo_fallback=self.settings.camera.use_demo_fallback,
        )
        max_hands = 2 if self.settings.tracking.enable_dual_hand else 1
        perf_cfg = PERFORMANCE_PROFILE_CONFIGS.get(
            self.settings.tracking.performance_profile,
            PERFORMANCE_PROFILE_CONFIGS[PerformanceProfile.BALANCED],
        )
        if hand_tracker is not None:
            self.tracker = hand_tracker
        else:
            try:
                self.tracker = HandTracker(
                    max_hands=max_hands,
                    min_detection_confidence=self.settings.tracking.min_detection_confidence,
                    min_tracking_confidence=self.settings.tracking.min_tracking_confidence,
                    model_complexity=perf_cfg["model_complexity"],
                    max_process_width=perf_cfg["max_process_width"],
                )
            except Exception as exc:
                LOGGER.exception("Failed creating HandTracker cleanly: %s", exc)

                class _UnavailableLandmarker:
                    available = False
                    init_error = (
                        "Hand tracking initialization failed — mouse drawing remains active."
                    )

                    def detect(self, _rgb):
                        return []

                    def close(self) -> None:
                        pass

                self.tracker = HandTracker(landmarker=_UnavailableLandmarker())

        self.tracking_available: bool = bool(getattr(self.tracker, "is_available", True))
        self.tracking_error: str = str(getattr(self.tracker, "init_error", ""))
        self.hand_assigner = HandAssignmentManager(
            primary_side=self.settings.tracking.primary_hand,
            enable_dual_hand=self.settings.tracking.enable_dual_hand,
        )
        self.gesture_coordinator = DualHandGestureCoordinator(self.settings.gestures)
        # Keep `self.gestures` pointing to primary recognizer for backward compatibility
        self.gestures = self.gesture_coordinator.primary_recognizer
        self.scene = DrawingScene(min_point_delta=0.0022)
        self.shape_recognizer = ShapeRecognizer(
            confidence_threshold=self.settings.drawing.shape_confidence_threshold,
            min_points=self.settings.drawing.min_stroke_points,
            sensitivity=self.settings.drawing.recognition_sensitivity,
            correction_strength=self.settings.drawing.correction_strength,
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
        self.dark_studio_enabled: bool = self.settings.ui.dark_tracking_studio
        self.dark_renderer = DarkStudioRenderer()
        self.transform_controller = TwoHandTransformController(
            min_hand_distance_iso=self.settings.gestures.min_hand_distance,
            sensitivity=self.settings.gestures.transform_sensitivity,
            rotation_gain=self.settings.gestures.transform_rotation_gain,
        )
        self.calibrator = HandCalibrator()
        self.cursor_controller = HandCursorController()
        self._cursor_snap: CursorSnapshot = CursorSnapshot()
        self.audio = FeedbackAudioPlayer(enabled=self.settings.feedback.sound_feedback_enabled)
        self.color_panel_open: bool = False
        self.hand_control_enabled: bool = True

        self._apply_smoothing_settings()
        self._apply_performance_profile()
        self.apply_effects_global_settings()

        # Gesture interaction & stability state
        self._gesture_drawing: bool = False
        self._drawing_owner_role: HandRole | None = None
        self._draw_release_frames: int = 0
        self._gesture_erasing: bool = False
        self._erasing_owner_role: HandRole | None = None
        self._gesture_grab_id: str | None = None
        self._gesture_grab_handle: str | None = None
        self._gesture_prev_pt: Point2D | None = None
        self._gesture_grab_undo_recorded: bool = False
        self._ui_pinch_consumed: bool = False
        self._sec_ui_pinch_active: bool = False
        self._sec_grab_id: str | None = None
        self._sec_grab_handle: str | None = None
        self._sec_prev_pt: Point2D | None = None
        self._sec_grab_undo_recorded: bool = False
        self._last_pinch_end_ts: float = -1e9
        self._prev_pinching: bool = False
        self._side_last_seen: dict[str, float] = {}
        self._side_was_tracked: dict[str, bool] = {"Right": False, "Left": False}
        self._interaction_hint: str = ""
        self._cal_completion_emitted: bool = False
        self._cursor_snap = CursorSnapshot()
        if hasattr(self, "cursor_controller"):
            self.cursor_controller.reset()

        # Pointer / mouse interaction state
        self._mouse_mode_active: str | None = None
        self._mouse_prev_pt: Point2D | None = None
        self._mouse_shape_origin: Point2D | None = None
        self._preview_shape: GeometricShape | None = None
        self._mouse_grab_id: str | None = None
        self._mouse_grab_handle: str | None = None
        self._mouse_grab_undo_recorded: bool = False
        self._mirror_stroke: FreehandStroke | None = None

        self._last_frame_ts: float = time.monotonic()
        self._fps_ema: float = 0.0
        self._frame_size: tuple[int, int] = (
            self.settings.camera.width,
            self.settings.camera.height,
        )
        self.last_assignment: HandAssignment = HandAssignment(
            primary_side=self.settings.tracking.primary_hand,
            secondary_side=self.settings.tracking.secondary_hand,
        )
        self.last_decision: GestureDecision = GestureDecision()
        self.last_secondary_decision: GestureDecision = GestureDecision(
            hand_role=HandRole.SECONDARY
        )
        self.last_metrics: FrameMetrics = FrameMetrics()
        self.last_composited_frame: np.ndarray | None = None
        self._dynamic_bgra: np.ndarray | None = None
        self._prev_dyn_roi: tuple[int, int, int, int] | None = None
        self._ui_overlay_rects_norm: list[tuple[float, float, float, float]] = []
        self._display_avoid_rects_norm: list[tuple[float, float, float, float]] = []
        self._pending_notifications: list[tuple[str, object]] = []
        if self.settings_manager.last_load_warning:
            self._pending_notifications.append(
                ("settings_warning", self.settings_manager.last_load_warning)
            )
        if not self.tracking_available:
            self._pending_notifications.append(
                (
                    "tracking_unavailable",
                    self.tracking_error
                    or "Hand tracking unavailable — mouse & stylus mode active.",
                )
            )

    def set_ui_overlay_rects(self, rects: list[tuple[float, float, float, float]]) -> None:
        """Thread-safe registration of visible floating panel bounds in normalized [0..1] space."""
        with self._lock:
            self._ui_overlay_rects_norm = list(rects)

    def set_display_avoid_rects(self, rects: list[tuple[float, float, float, float]]) -> None:
        """Register visible UI overlay zones that wrist/gesture labels should avoid overlapping."""
        with self._lock:
            self._display_avoid_rects_norm = list(rects)

    def pop_notifications(self) -> list[tuple[str, object]]:
        """Drain queued thread-safe UI notifications on the main GUI thread."""
        with self._lock:
            out = list(self._pending_notifications)
            self._pending_notifications.clear()
            return out

    def evaluate_ui_cursor_dwell(
        self,
        target_key: str | None,
        label: str,
        *,
        allow_repeat: bool = False,
        now: float | None = None,
    ) -> tuple[bool, float]:
        """Thread-safe dwell-selection evaluation invoked by UI thread during hand hover."""
        with self._lock:
            ts = time.monotonic() if now is None else now
            dwell_s = float(getattr(self.settings.gestures, "dwell_select_seconds", 0.75))
            return self.cursor_controller.evaluate_ui_target(
                target_key,
                label,
                dwell_seconds=dwell_s,
                now=ts,
                cooldown_seconds=self.settings.gestures.cooldown_seconds,
                allow_repeat_same_target=allow_repeat,
            )

    def _is_point_over_ui_overlay(self, pt: Point2D) -> bool:
        for x0, y0, x1, y1 in self._ui_overlay_rects_norm:
            if x0 <= pt.x <= x1 and y0 <= pt.y <= y1:
                return True
        return False

    def _apply_smoothing_settings(self) -> None:
        d = self.settings.drawing
        smooth_mult = max(0.5, min(2.0, float(self.settings.calibration.interaction_smoothing)))
        self.scene.set_filter(
            create_point_filter(
                d.smoothing_method,
                one_euro_min_cutoff=max(0.25, d.one_euro_min_cutoff / smooth_mult),
                one_euro_beta=d.one_euro_beta,
                one_euro_d_cutoff=d.one_euro_d_cutoff,
                kalman_process_noise=d.kalman_process_noise,
                kalman_measurement_noise=d.kalman_measurement_noise * smooth_mult,
                moving_avg_window=d.moving_avg_window,
            )
        )

    def set_smoothing_method(self, method: SmoothingMethod) -> None:
        with self._lock:
            self.settings.drawing.smoothing_method = method
            self._apply_smoothing_settings()
        self._apply_performance_profile()
        self.apply_effects_global_settings()

    def set_auto_shape_correction(self, enabled: bool) -> None:
        with self._lock:
            self.settings.drawing.auto_shape_correction = bool(enabled)

    def set_preserve_freehand_mode(self, enabled: bool) -> None:
        with self._lock:
            self.settings.drawing.preserve_freehand_mode = bool(enabled)

    def set_shape_recognition_params(
        self,
        *,
        confidence_threshold: float | None = None,
        sensitivity: float | None = None,
        correction_strength: float | None = None,
    ) -> None:
        with self._lock:
            d = self.settings.drawing
            if confidence_threshold is not None:
                d.shape_confidence_threshold = max(0.3, min(0.98, float(confidence_threshold)))
                self.shape_recognizer.confidence_threshold = d.shape_confidence_threshold
            if sensitivity is not None:
                d.recognition_sensitivity = max(0.5, min(1.5, float(sensitivity)))
                self.shape_recognizer.sensitivity = d.recognition_sensitivity
            if correction_strength is not None:
                d.correction_strength = max(0.25, min(1.0, float(correction_strength)))
                self.shape_recognizer.correction_strength = d.correction_strength

    def nudge_selected(self, dx: float, dy: float) -> bool:
        """Move currently selected object by delta in normalized coordinates."""
        with self._lock:
            sel = self.shape_manipulator.get_selected(self.scene)
            if sel is None:
                return False
            self.shape_manipulator.move_object(self.scene, sel.id, dx, dy, record_undo=True)
            self.events.emit("selection_changed", sel)
            return True

    def rotate_selected_step(self, deg_delta: float) -> bool:
        """Rotate currently selected object by delta degrees cleanly."""
        with self._lock:
            sel = self.shape_manipulator.get_selected(self.scene)
            if sel is None:
                return False
            self.shape_manipulator.rotate_object(self.scene, sel.id, deg_delta, record_undo=True)
            self.events.emit("selection_changed", sel)
            return True

    def revert_selected_shape_to_freehand(self) -> bool:
        """Recover and restore the original freehand stroke for a selected recognized shape."""
        with self._lock:
            sel = self.shape_manipulator.get_selected(self.scene)
            if not isinstance(sel, GeometricShape) or sel.original_stroke is None:
                return False
            self.scene.push_undo_snapshot()
            restored = FreehandStroke(
                points=list(sel.original_stroke.points),
                style=DrawingStyle(
                    color=sel.style.color,
                    thickness=sel.style.thickness,
                    opacity=sel.style.opacity,
                    glow=sel.style.glow,
                    rainbow=sel.style.rainbow,
                ),
                id=sel.id,
                selected=True,
            )
            idx = next((i for i, o in enumerate(self.scene.objects) if o.id == sel.id), -1)
            if idx >= 0:
                self.scene.objects[idx] = restored
            else:
                self.scene.objects.append(restored)
            self.scene.mark_dirty()
            self.events.emit("selection_changed", restored)
            return True

    def _reset_gesture_interaction_state(self) -> None:
        """Clear any in-progress gesture drawing, erasing, or grabbing across role switches."""
        if self._gesture_drawing:
            self._finish_current_stroke()
            self._gesture_drawing = False
        self._draw_release_frames = 0
        self._drawing_owner_role = None
        if self._gesture_erasing:
            self.scene.end_erase_session()
            self._gesture_erasing = False
        self._erasing_owner_role = None
        self._gesture_grab_id = None
        self._gesture_grab_handle = None
        self._gesture_prev_pt = None
        self._gesture_grab_undo_recorded = False
        self._ui_pinch_consumed = False
        self._sec_ui_pinch_active = False
        self._sec_grab_id = None
        self._sec_grab_handle = None
        self._sec_prev_pt = None
        self._sec_grab_undo_recorded = False
        self.transform_controller.commit(self.scene)
        self.cursor_controller.reset()
        self._cursor_snap = CursorSnapshot()
        self.gesture_coordinator.reset()

    def set_dual_hand_enabled(self, enabled: bool) -> None:
        with self._lock:
            dual = bool(enabled)
            self.settings.tracking.enable_dual_hand = dual
            self.settings.tracking.max_hands = 2 if dual else 1
            self.hand_assigner.set_dual_hand_enabled(dual)
            self.tracker.set_max_hands(2 if dual else 1)
            self._reset_gesture_interaction_state()
            self.events.emit("hand_roles_changed", None)

    def set_primary_hand(self, side: str) -> None:
        with self._lock:
            self.settings.tracking.set_primary_hand(side)
            self.hand_assigner.set_primary_side(self.settings.tracking.primary_hand)
            self._reset_gesture_interaction_state()
            self.events.emit("hand_roles_changed", self.settings.tracking.primary_hand)

    def swap_hand_roles(self) -> str:
        with self._lock:
            self.settings.tracking.swap_hand_roles()
            new_primary = self.hand_assigner.swap_roles()
            self._reset_gesture_interaction_state()
            self.events.emit("hand_roles_changed", new_primary)
            return new_primary

    def get_hand_capabilities(self, role: HandRole) -> HandCapabilities:
        with self._lock:
            if role == HandRole.SECONDARY:
                return self.settings.tracking.secondary_capabilities
            return self.settings.tracking.primary_capabilities

    def set_hand_capability(self, role: HandRole, capability: str, enabled: bool) -> None:
        """Enable or disable a hand-control capability cleanly without duplicating gesture logic."""
        with self._lock:
            caps = (
                self.settings.tracking.secondary_capabilities
                if role == HandRole.SECONDARY
                else self.settings.tracking.primary_capabilities
            )
            if not hasattr(caps, capability):
                return
            flag = bool(enabled)
            setattr(caps, capability, flag)

            cap_to_gesture_action: dict[str, tuple[GestureType, ActionType, ActionType]] = {
                "allow_draw": (GestureType.DRAW, ActionType.DRAW, ActionType.CURSOR_SELECT),
                "allow_erase": (GestureType.ERASE, ActionType.ERASE, ActionType.NONE),
                "allow_select": (
                    GestureType.HOVER_SELECT,
                    ActionType.CURSOR_SELECT,
                    ActionType.NONE,
                ),
                "allow_grab_move": (GestureType.PINCH_DRAG, ActionType.GRAB_MOVE, ActionType.NONE),
                "allow_color_panel": (
                    GestureType.COLOR_PANEL,
                    ActionType.TOGGLE_COLOR_PANEL,
                    ActionType.NONE,
                ),
                "allow_transform": (
                    GestureType.EFFECT_TOGGLE,
                    ActionType.TOGGLE_TRANSFORM,
                    ActionType.NONE,
                ),
            }
            if capability in cap_to_gesture_action:
                gtype, on_act, off_act = cap_to_gesture_action[capability]
                cur = self.gesture_coordinator.get_mapping(role, gtype)
                if flag and cur != on_act:
                    # Only auto-bind when previously disabled / default non-conflicting
                    if cur in (ActionType.NONE, ActionType.CURSOR_SELECT):
                        self.gesture_coordinator.set_mapping(role, gtype, on_act)
                elif not flag and cur == on_act:
                    self.gesture_coordinator.set_mapping(role, gtype, off_act)

            self._reset_gesture_interaction_state()
            self.events.emit("hand_roles_changed", role)

    def set_hand_gesture_mapping(
        self,
        role: HandRole,
        gesture: GestureType,
        action: ActionType,
        *,
        prevent_conflicts: bool = True,
    ) -> list[MappingConflict]:
        with self._lock:
            conflicts = self.gesture_coordinator.set_mapping(
                role, gesture, action, prevent_conflicts=prevent_conflicts
            )
            if not conflicts:
                caps = (
                    self.settings.tracking.secondary_capabilities
                    if role == HandRole.SECONDARY
                    else self.settings.tracking.primary_capabilities
                )
                act_cap_map = {
                    ActionType.DRAW: "allow_draw",
                    ActionType.ERASE: "allow_erase",
                    ActionType.TOGGLE_ERASER: "allow_erase",
                    ActionType.CURSOR_SELECT: "allow_select",
                    ActionType.GRAB_MOVE: "allow_grab_move",
                    ActionType.TOGGLE_COLOR_PANEL: "allow_color_panel",
                    ActionType.TOGGLE_TRANSFORM: "allow_transform",
                }
                cap_name = act_cap_map.get(action)
                if cap_name is not None:
                    setattr(caps, cap_name, True)
            self.events.emit("gesture_mappings_changed", role)
            return conflicts

    def apply_control_preset(self, preset: str) -> None:
        """Apply an ergonomic curated hand-control preset without altering visual preferences."""
        key = str(preset or "easy").strip().lower()
        with self._lock:
            self.restore_default_gesture_mappings(None)
            self.settings.tracking.enable_dual_hand = True
            self.hand_assigner.set_dual_hand_enabled(True)
            self.tracker.set_max_hands(2)
            if key == "dual_draw":
                self.settings.tracking.secondary_capabilities = HandCapabilities(
                    allow_draw=True,
                    allow_erase=True,
                    allow_select=True,
                    allow_grab_move=True,
                    allow_color_panel=True,
                    allow_transform=True,
                )
                self.gesture_coordinator.set_mapping(
                    HandRole.SECONDARY, GestureType.DRAW, ActionType.DRAW
                )
                self.gesture_coordinator.set_mapping(
                    HandRole.SECONDARY, GestureType.ERASE, ActionType.TOGGLE_ERASER
                )
            elif key == "pro":
                self.gesture_coordinator.set_mapping(
                    HandRole.PRIMARY, GestureType.ERASE, ActionType.ERASE
                )
            self._reset_gesture_interaction_state()
            self.events.emit("hand_roles_changed", HandRole.PRIMARY)
            self.events.emit("gesture_mappings_changed", None)

    def restore_default_gesture_mappings(self, role: HandRole | None = None) -> None:
        with self._lock:
            self.gesture_coordinator.restore_default_mappings(role)
            if role in (None, HandRole.PRIMARY):
                self.settings.tracking.primary_capabilities = HandCapabilities.for_role(True)
            if role in (None, HandRole.SECONDARY):
                self.settings.tracking.secondary_capabilities = HandCapabilities.for_role(False)
            self.events.emit("gesture_mappings_changed", role)

    def get_mapping_conflicts(self) -> list[MappingConflict]:
        with self._lock:
            return self.gesture_coordinator.get_conflicts(
                dual_hand_enabled=self.settings.tracking.enable_dual_hand
            )

    def start_calibration(self, timestamp: float | None = None) -> CalibrationSnapshot:
        with self._lock:
            self._reset_gesture_interaction_state()
            self._cal_completion_emitted = False
            snap = self.calibrator.start(timestamp=timestamp)
            self.events.emit("calibration_state_changed", snap)
            return snap

    def cancel_calibration(self) -> CalibrationSnapshot:
        with self._lock:
            snap = self.calibrator.cancel()
            self._cal_completion_emitted = False
            self.events.emit("calibration_state_changed", snap)
            return snap

    def apply_calibration_result(
        self,
        cal: CalibrationSettings,
        *,
        recommended_stab: int | None = None,
    ) -> None:
        with self._lock:
            self.settings.calibration = cal
            HandCalibrator.apply_to_settings(cal, self.settings.gestures)
            if recommended_stab is not None:
                self.settings.gestures.stabilization_frames = max(2, min(5, int(recommended_stab)))
            self.gesture_coordinator.update_settings(self.settings.gestures)
            self.transform_controller.min_hand_distance_iso = cal.min_hand_distance
            self._apply_smoothing_settings()
            self.events.emit("calibration_completed", cal)

    def reset_calibration(self) -> CalibrationSettings:
        with self._lock:
            default_cal = HandCalibrator.build_default_settings()
            self.settings.calibration = default_cal
            HandCalibrator.apply_to_settings(default_cal, self.settings.gestures)
            self.settings.gestures.stabilization_frames = 3
            self.gesture_coordinator.update_settings(self.settings.gestures)
            self.transform_controller.min_hand_distance_iso = default_cal.min_hand_distance
            self._apply_smoothing_settings()
            self.calibrator.reset_to_idle()
            self._cal_completion_emitted = False
            self.events.emit("calibration_completed", default_cal)
            return default_cal

    def set_sound_feedback_enabled(self, enabled: bool) -> None:
        with self._lock:
            flag = bool(enabled)
            self.settings.feedback.sound_feedback_enabled = flag
            self.audio.enabled = flag

    def set_tool(self, tool: ToolMode) -> bool:
        with self._lock:
            if tool != ToolMode.TRANSFORM:
                self.transform_controller.commit(self.scene, exit_mode=True)

            if tool == ToolMode.TRANSFORM:
                selected = self.shape_manipulator.get_selected(self.scene)
                if selected is None or not self.transform_controller.is_transformable(selected):
                    self.transform_controller.reset_session()
                    self._pending_notifications.append(
                        ("transform_blocked", "Select an object first to use Transform Mode")
                    )
                    self.audio.play("warn")
                    self.events.emit("tool_changed", self.active_tool)
                    return False
                self._reset_gesture_interaction_state()
                self.transform_controller.state.mode_active = True
                self.transform_controller.state.selected_id = selected.id
                self.audio.play("chime")

            self.active_tool = tool
            if tool not in (ToolMode.SELECT, ToolMode.TRANSFORM):
                self.shape_manipulator.clear_selection(self.scene)
            self.events.emit("tool_changed", tool)
            return True

    def cancel_transform(self) -> bool:
        """Cancel any active uncommitted two-hand transformation and restore original object."""
        with self._lock:
            reverted = self.transform_controller.cancel(self.scene)
            if reverted:
                self.events.emit(
                    "selection_changed", self.shape_manipulator.get_selected(self.scene)
                )
            return reverted

    def undo(self) -> bool:
        with self._lock:
            if self.active_tool == ToolMode.TRANSFORM:
                self.transform_controller.commit(self.scene)
            return self.scene.undo()

    def redo(self) -> bool:
        with self._lock:
            if self.active_tool == ToolMode.TRANSFORM:
                self.transform_controller.commit(self.scene)
            return self.scene.redo()

    def set_camera_filter(self, mode: CameraFilterMode, intensity: float | None = None) -> None:
        with self._lock:
            self.camera_fx.set_mode(mode)
            self.settings.camera.filter_mode = mode
            if intensity is not None:
                self.camera_fx.set_intensity(intensity)
                self.settings.camera.filter_intensity = self.camera_fx.intensity

    def set_dark_studio_enabled(self, enabled: bool) -> bool:
        """Switch seamlessly between Camera Feed mode and Dark Tracking Studio mode."""
        with self._lock:
            flag = bool(enabled)
            if self.dark_studio_enabled != flag:
                self.dark_studio_enabled = flag
                self.settings.ui.dark_tracking_studio = flag
                self.dark_renderer.reset()
                self.events.emit("dark_studio_changed", flag)
            return self.dark_studio_enabled

    def toggle_dark_studio(self) -> bool:
        return self.set_dark_studio_enabled(not self.dark_studio_enabled)

    def set_performance_profile(self, profile: PerformanceProfile) -> None:
        """Apply performance profile tuning without altering core studio features."""
        with self._lock:
            self.settings.tracking.performance_profile = profile
            self._apply_performance_profile()
            self.events.emit("performance_profile_changed", profile)

    def _apply_performance_profile(self) -> None:
        cfg = PERFORMANCE_PROFILE_CONFIGS.get(
            self.settings.tracking.performance_profile,
            PERFORMANCE_PROFILE_CONFIGS[PerformanceProfile.BALANCED],
        )
        set_w = getattr(self.tracker, "set_max_process_width", None)
        if callable(set_w):
            set_w(cfg["max_process_width"])
        set_c = getattr(self.tracker, "set_model_complexity", None)
        if callable(set_c):
            set_c(cfg["model_complexity"])
        self.effects.glow_downsample = cfg["glow_downsample"]

    def apply_effects_global_settings(self) -> None:
        """Apply EffectsGlobalSettings (intensity, density, glow, quality) onto EffectsEngine."""
        with self._lock:
            eg = self.settings.effects_global
            self.effects.master_enabled = bool(eg.master_enabled)
            self.effects.global_intensity = float(eg.intensity)
            self.effects.particle_density = float(eg.particle_density)
            self.effects.glow_strength = float(eg.glow_strength)
            if eg.quality_level == PerformanceProfile.PERFORMANCE:
                self.effects.glow_downsample = 4
                self.effects.dynamic_bloom_stride = 2
            elif eg.quality_level == PerformanceProfile.QUALITY:
                self.effects.glow_downsample = 2
                self.effects.dynamic_bloom_stride = 1
            else:
                perf_cfg = PERFORMANCE_PROFILE_CONFIGS.get(
                    self.settings.tracking.performance_profile,
                    PERFORMANCE_PROFILE_CONFIGS[PerformanceProfile.BALANCED],
                )
                self.effects.glow_downsample = perf_cfg["glow_downsample"]
                self.effects.dynamic_bloom_stride = 2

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

    def set_brush_style(self, brush_style: BrushStyle) -> None:
        with self._lock:
            self.settings.drawing.brush_style = brush_style
            if brush_style != BrushStyle.STANDARD and self.settings.drawing.depth_3d <= 0.005:
                self.settings.drawing.depth_3d = 0.045
            self.events.emit("drawing_style_changed", brush_style)

    def set_depth_3d(self, depth: float) -> None:
        with self._lock:
            self.settings.drawing.depth_3d = max(0.0, min(0.15, float(depth)))

    def set_mirror_draw(self, enabled: bool) -> None:
        with self._lock:
            self.settings.drawing.mirror_draw = bool(enabled)
            if not self.settings.drawing.mirror_draw:
                self._mirror_stroke = None
            self.events.emit("mirror_draw_changed", self.settings.drawing.mirror_draw)

    def toggle_selected_3d(self) -> bool:
        """Toggle 3D extrusion depth on the currently selected stroke or shape."""
        with self._lock:
            sel = self.shape_manipulator.get_selected(self.scene)
            if sel is None:
                return False
            d3 = max(0.035, float(self.settings.drawing.depth_3d))
            ok = self.shape_manipulator.toggle_object_3d(self.scene, sel.id, depth=d3)
            if ok:
                self.events.emit("selection_changed", sel)
            return ok

    def tilt_selected_3d(self, d_pitch: float = 0.0, d_yaw: float = 0.0) -> bool:
        """Tilt/orbit currently selected object cleanly in 3D pitch & yaw."""
        with self._lock:
            sel = self.shape_manipulator.get_selected(self.scene)
            if sel is None:
                return False
            ok = self.shape_manipulator.tilt_object_3d(
                self.scene, sel.id, d_pitch=d_pitch, d_yaw=d_yaw, record_undo=True
            )
            if ok:
                self.events.emit("selection_changed", sel)
            return ok

    def flip_selected(self, *, horizontal: bool = True) -> bool:
        """Flip currently selected stroke or shape Left/Right (`horizontal=True`) or Up/Down."""
        with self._lock:
            sel = self.shape_manipulator.get_selected(self.scene)
            if sel is None:
                return False
            ok = self.shape_manipulator.flip_object(
                self.scene, sel.id, horizontal=horizontal, record_undo=True
            )
            if ok:
                self.events.emit("selection_changed", sel)
            return ok

    def reset_selected_orientation(self) -> bool:
        """Reset rotation (and 3D tilt if 3D) on the currently selected object."""
        with self._lock:
            sel = self.shape_manipulator.get_selected(self.scene)
            if sel is None:
                return False
            ok = self.shape_manipulator.reset_object_orientation(
                self.scene, sel.id, record_undo=True
            )
            if ok:
                self.events.emit("selection_changed", sel)
            return ok

    def scale_selected(self, factor_x: float, factor_y: float | None = None) -> bool:
        """Resize the selected object uniformly (`factor_y is None`) or per-axis cleanly."""
        with self._lock:
            sel = self.shape_manipulator.get_selected(self.scene)
            if sel is None:
                return False
            fy = factor_x if factor_y is None else factor_y
            kw = {} if factor_y is None else {"preserve_aspect": False}
            ok = self.shape_manipulator.resize_object(self.scene, sel.id, factor_x, fy, **kw)
            if ok:
                self.events.emit("selection_changed", sel)
            return ok

    def bring_selected_to_front(self) -> bool:
        """Raise the currently selected object above overlapping objects."""
        with self._lock:
            sel = self.shape_manipulator.get_selected(self.scene)
            if sel is None:
                return False
            return self.shape_manipulator.bring_to_front(self.scene, sel.id, record_undo=True)

    def send_selected_to_back(self) -> bool:
        """Lower the currently selected object behind overlapping objects."""
        with self._lock:
            sel = self.shape_manipulator.get_selected(self.scene)
            if sel is None:
                return False
            return self.shape_manipulator.send_to_back(self.scene, sel.id, record_undo=True)

    def _build_active_style(self) -> DrawingStyle:
        bstyle = self.settings.drawing.brush_style
        d3 = self.settings.drawing.depth_3d if bstyle != BrushStyle.STANDARD else 0.0
        return self.colors.build_drawing_style(
            glow=self.effects.is_enabled(EffectType.NEON_GLOW),
            rainbow=self.effects.is_enabled(EffectType.RAINBOW_TRAIL),
            brush_style=bstyle,
            depth_3d=d3,
        )

    def _begin_stroke_with_mirror(self, pt: Point2D, style: DrawingStyle) -> None:
        self.scene.begin_stroke(pt, style)
        if self.settings.drawing.mirror_draw:
            from copy import deepcopy

            m_pt = Point2D(1.0 - pt.x, pt.y, pt.timestamp)
            self._mirror_stroke = FreehandStroke(
                points=[m_pt],
                style=deepcopy(style),
                tilt_x=20.0,
                tilt_y=26.0,
                depth_3d=style.depth_3d,
            )
        else:
            self._mirror_stroke = None

    def _append_stroke_with_mirror(self, pt: Point2D) -> None:
        self.scene.append_stroke_point(pt)
        if self._mirror_stroke is not None:
            pts = self._mirror_stroke.points
            if not pts or abs((1.0 - pt.x) - pts[-1].x) > 1e-4 or abs(pt.y - pts[-1].y) > 1e-4:
                pts.append(Point2D(1.0 - pt.x, pt.y, pt.timestamp))

    def duplicate_selected(self) -> SceneObject | None:
        """Duplicate the currently selected scene object cleanly in one Undo step."""
        with self._lock:
            cloned = self.shape_manipulator.duplicate_selected(self.scene)
            if cloned is not None:
                self.events.emit("selection_changed", cloned)
            return cloned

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
            self.scene.set_aspect_ratio(w, h)

            # 1. Run MediaPipe hand tracking ONCE on unfiltered natural frame
            try:
                hands = (
                    self.tracker.process_bgr(raw_bgr, timestamp=now, mirrored=self.camera.mirror)
                    if self.hand_control_enabled
                    else []
                )
            except Exception as exc:
                if self._err_limiter.should_log("process_bgr"):
                    LOGGER.warning(
                        "Tracking failure in process_frame (falling back to empty hands): %s", exc
                    )
                hands = []
            assignment = self.hand_assigner.assign(hands)
            self.last_assignment = assignment
            r_lost, l_lost = self._update_tracking_loss(assignment, now)

            # 1b. Hand Calibration sampling (reuses current tracked hands with zero extra CV calls)
            cal_snap = self.calibrator.snapshot()
            if self.calibrator.is_running:
                cal_snap = self.calibrator.process_frame(
                    hands,
                    aspect_ratio=w / float(max(1, h)),
                    timestamp=now,
                )
                if (
                    cal_snap.phase == CalibrationPhase.COMPLETED
                    and cal_snap.result is not None
                    and not self._cal_completion_emitted
                ):
                    self._cal_completion_emitted = True
                    self.apply_calibration_result(
                        cal_snap.result,
                        recommended_stab=cal_snap.recommended_stabilization_frames,
                    )
                    self._pending_notifications.append(("calibration_completed", cal_snap))
                    self.audio.play("confirm", now=now)
                elif (
                    cal_snap.phase == CalibrationPhase.REJECTED and not self._cal_completion_emitted
                ):
                    self._cal_completion_emitted = True
                    self._pending_notifications.append(
                        ("calibration_rejected", cal_snap.rejection_reason)
                    )
                    self.audio.play("warn", now=now)

            # 2. Coordinate stabilized Primary & Secondary hand gestures
            primary_over_ui = False
            if assignment.primary_hand is not None:
                pri_pinch_pt = assignment.primary_hand.thumb_tip.lerp(
                    assignment.primary_hand.index_tip, 0.5
                )
                primary_over_ui = self._is_point_over_ui_overlay(
                    assignment.primary_hand.index_tip
                ) or self._is_point_over_ui_overlay(pri_pinch_pt)

            sec_over_ui = False
            if assignment.secondary_hand is not None:
                sec_pinch_pt = assignment.secondary_hand.thumb_tip.lerp(
                    assignment.secondary_hand.index_tip, 0.5
                )
                sec_over_ui = self._is_point_over_ui_overlay(
                    assignment.secondary_hand.index_tip
                ) or self._is_point_over_ui_overlay(sec_pinch_pt)

            active_canvas_owner = (
                self._drawing_owner_role
                if self._gesture_drawing
                else (self._erasing_owner_role if self._gesture_erasing else None)
            )
            is_transform_mode = self.active_tool == ToolMode.TRANSFORM
            dual = self.gesture_coordinator.process(
                assignment,
                timestamp=now,
                secondary_over_ui=sec_over_ui,
                primary_over_ui=primary_over_ui,
                transform_mode_active=is_transform_mode,
                primary_caps=self.settings.tracking.primary_capabilities,
                secondary_caps=self.settings.tracking.secondary_capabilities,
                active_canvas_owner=active_canvas_owner,
            )
            decision = dual.primary
            sec_decision = dual.secondary
            self.last_decision = decision
            self.last_secondary_decision = sec_decision

            self._interaction_hint = ""
            # 3. Execute gesture-driven drawing / erase / manipulation / triggers
            if self.hand_control_enabled and not self.calibrator.is_running:
                self._process_dual_hand_actions(
                    decision,
                    sec_decision,
                    w,
                    h,
                    ui_hit_cb,
                    assignment=assignment,
                    now=now,
                )
            else:
                self._cursor_snap = CursorSnapshot()

            # 4. Backdrop selection: Dark Studio renders pure #000000 without touching camera pixels
            if self.dark_studio_enabled:
                base_frame = self.dark_renderer.render_backdrop(w, h)
            else:
                try:
                    base_frame = self.camera_fx.process(raw_bgr)
                except Exception as exc:
                    if self._err_limiter.should_log("camera_fx"):
                        LOGGER.warning("Camera filter processing failed: %s", exc)
                    base_frame = raw_bgr

            # 5. Prepare committed drawing layer + reusable tight-ROI dynamic stroke layer
            committed_bgra = self.scene.get_committed_bgra(w, h)
            committed_roi = self.scene._committed_roi
            has_dynamic_drawing = (
                self.scene.active_stroke is not None
                or self._mirror_stroke is not None
                or self._preview_shape is not None
            )

            # 6. Composite committed & live drawing using tight dirty ROIs (zero 3.7MB copy!)
            composited = _alpha_composite_bgra_over_bgr(
                base_frame,
                committed_bgra,
                roi=committed_roi,
                roi_computed=True,
                base_is_black=self.dark_studio_enabled,
                inplace_base=self.dark_studio_enabled,
            )

            dyn_roi: tuple[int, int, int, int] | None = None
            if has_dynamic_drawing:
                if self._dynamic_bgra is None or self._dynamic_bgra.shape != (h, w, 4):
                    self._dynamic_bgra = np.zeros((h, w, 4), dtype=np.uint8)
                elif self._prev_dyn_roi is not None:
                    py0, py1, px0, px1 = self._prev_dyn_roi
                    if py1 <= h and px1 <= w:
                        self._dynamic_bgra[py0:py1, px0:px1].fill(0)
                    else:
                        self._dynamic_bgra.fill(0)
                if self.scene.active_stroke is not None:
                    render_scene_object(self._dynamic_bgra, self.scene.active_stroke, w, h)
                if self._mirror_stroke is not None:
                    render_scene_object(self._dynamic_bgra, self._mirror_stroke, w, h)
                if self._preview_shape is not None:
                    render_scene_object(self._dynamic_bgra, self._preview_shape, w, h)
                dyn_roi = self.scene.get_active_roi(
                    w, h, preview_shape=self._preview_shape, include_committed=False
                )
                if self._mirror_stroke is not None and self._mirror_stroke.points:
                    m_xs = [p.x * w for p in self._mirror_stroke.points]
                    m_ys = [p.y * h for p in self._mirror_stroke.points]
                    mpad = max(
                        10,
                        int(round(self._mirror_stroke.style.thickness * (min(w, h) / 720.0))) + 8,
                    ) + (
                        int(round(self._mirror_stroke.depth_3d * min(w, h))) + 8
                        if self._mirror_stroke.depth_3d > 0.005
                        else 0
                    )
                    my0 = max(0, int(math.floor(min(m_ys))) - mpad)
                    my1 = min(h, int(math.ceil(max(m_ys))) + mpad)
                    mx0 = max(0, int(math.floor(min(m_xs))) - mpad)
                    mx1 = min(w, int(math.ceil(max(m_xs))) + mpad)
                    if my1 > my0 and mx1 > mx0:
                        dyn_roi = (
                            (my0, my1, mx0, mx1)
                            if dyn_roi is None
                            else (
                                min(dyn_roi[0], my0),
                                max(dyn_roi[1], my1),
                                min(dyn_roi[2], mx0),
                                max(dyn_roi[3], mx1),
                            )
                        )
                self._prev_dyn_roi = dyn_roi
                composited = _alpha_composite_bgra_over_bgr(
                    composited,
                    self._dynamic_bgra,
                    roi=dyn_roi,
                    roi_computed=True,
                    base_is_black=(self.dark_studio_enabled and committed_roi is None),
                    inplace_base=(composited is not raw_bgr),
                )
            elif self._prev_dyn_roi is not None and self._dynamic_bgra is not None:
                py0, py1, px0, px1 = self._prev_dyn_roi
                if py1 <= self._dynamic_bgra.shape[0] and px1 <= self._dynamic_bgra.shape[1]:
                    self._dynamic_bgra[py0:py1, px0:px1].fill(0)
                self._prev_dyn_roi = None

            if composited is raw_bgr:
                composited = raw_bgr.copy()

            # 7. Update and composite visual effects (dual committed/dynamic cache prevents FX lag)
            is_drawing_now = self._gesture_drawing or (self._mouse_mode_active == "draw")
            fx_primary = (
                sec_decision
                if self._drawing_owner_role == HandRole.SECONDARY and sec_decision.hand is not None
                else decision
            )
            try:
                ctx = self.effects.update(
                    dt=dt,
                    width=w,
                    height=h,
                    decision=fx_primary,
                    is_drawing=is_drawing_now,
                    drawing_layer_bgra=committed_bgra,
                    secondary_decision=sec_decision,
                    drawing_revision=self.scene.revision if not has_dynamic_drawing else -1,
                    drawing_roi=committed_roi,
                    roi_checked=True,
                    dynamic_layer_bgra=self._dynamic_bgra if has_dynamic_drawing else None,
                    dynamic_roi=dyn_roi if has_dynamic_drawing else None,
                    committed_revision=self.scene.revision,
                    committed_roi=committed_roi,
                )
                composited = self.effects.render(composited, ctx)
            except Exception as exc:
                if self._err_limiter.should_log("effects_render"):
                    LOGGER.warning(
                        "Visual effects render error (continuing frame cleanly): %s", exc
                    )

            # 8. Selection handles & gizmos
            accent_bgr = RGBAColor.from_hex(self.settings.ui.accent_hex).to_bgr()
            composited = self.shape_manipulator.render_selection_overlay(
                composited,
                self.scene,
                accent_bgr=accent_bgr,
                hovered_id=self._cursor_snap.hovered_object_id,
            )

            # 9. Hand skeleton, Transform cues & gesture cursors
            if self.dark_studio_enabled:
                avoid_rects = self._display_avoid_rects_norm or self._ui_overlay_rects_norm
                self.dark_renderer.render_hands(
                    composited,
                    hands,
                    primary_decision=decision,
                    secondary_decision=sec_decision,
                    timestamp=now,
                    show_gestures=self.show_hud,
                    avoid_rects_norm=avoid_rects,
                )
            elif self.show_landmarks and hands:
                self.tracker.draw_overlay(composited, hands, accent_bgr=accent_bgr)
            if self.active_tool == ToolMode.TRANSFORM:
                TwoHandTransformController.render_overlay(
                    composited,
                    self.transform_controller.state,
                    accent_bgr=accent_bgr,
                )
            if self.show_hud:
                if sec_decision.cursor is not None:
                    self._draw_gesture_cursor(
                        composited, sec_decision, w, h, (247, 85, 168), is_secondary=True
                    )
                if decision.cursor is not None:
                    self._draw_gesture_cursor(composited, decision, w, h, accent_bgr)

            t_state = self.transform_controller.state
            p_act_lbl, s_act_lbl = self._resolve_action_labels(
                decision,
                sec_decision,
                dual.conflicts_resolved,
                is_transform_mode=t_state.mode_active,
                is_transforming=t_state.transforming,
                calibrating=self.calibrator.is_running,
            )
            hint_text = self._interaction_hint
            if not hint_text:
                if not self.tracking_available:
                    hint_text = "Hand tracking unavailable — mouse & stylus mode"
                elif r_lost and l_lost:
                    hint_text = "Tracking temporarily lost — reacquiring hands"
                elif r_lost:
                    hint_text = "Right hand tracking lost — reacquiring"
                elif l_lost:
                    hint_text = "Left hand tracking lost — reacquiring"
                elif self.calibrator.is_running:
                    hint_text = cal_snap.message

            active_hand_lbl = self._resolve_active_hand_label(
                assignment,
                decision,
                sec_decision,
                is_transforming=t_state.transforming,
            )
            selected_now = self.shape_manipulator.get_selected(self.scene)
            sel_id = selected_now.id if selected_now is not None else ""
            sel_lbl = (
                selected_now.shape_type.value.replace("_", " ").title()
                if selected_now is not None
                else ""
            )
            sel_is_3d = bool(
                selected_now is not None
                and (
                    (
                        not isinstance(selected_now, FreehandStroke)
                        and selected_now.shape_type in THREE_D_SHAPE_TYPES
                    )
                    or getattr(selected_now, "depth_3d", 0.0) > 0.005
                    or getattr(selected_now.style, "brush_style", BrushStyle.STANDARD)
                    != BrushStyle.STANDARD
                )
            )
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
                right_hand_detected=assignment.right_detected,
                left_hand_detected=assignment.left_detected,
                primary_side=assignment.primary_side,
                secondary_side=assignment.secondary_side,
                secondary_gesture=sec_decision.label,
                dark_studio_active=self.dark_studio_enabled,
                transform_mode_active=t_state.mode_active,
                transform_gesture_active=t_state.transforming,
                transform_scale=t_state.scale_factor,
                transform_rotation_delta=t_state.rotation_delta_deg,
                transform_status=t_state.status_text,
                primary_action_label=p_act_lbl,
                secondary_action_label=s_act_lbl,
                right_tracking_lost=r_lost,
                left_tracking_lost=l_lost,
                calibration_phase=cal_snap.phase.value,
                calibration_progress=cal_snap.progress,
                calibration_message=cal_snap.message,
                interaction_hint=hint_text,
                active_hand_label=active_hand_lbl,
                hand_cursor_norm=self._cursor_snap.point,
                hand_cursor_role=self._cursor_snap.role,
                hand_cursor_hover_label=self._cursor_snap.hover_label,
                hand_cursor_dwell_progress=self._cursor_snap.dwell_progress,
                primary_gesture_key=decision.gesture.value,
                secondary_gesture_key=sec_decision.gesture.value,
                active_tool=self.active_tool.value,
                selected_object_id=sel_id,
                selected_object_label=sel_lbl,
                selected_is_3d=sel_is_3d,
            )
            self.last_metrics = metrics
            self.last_composited_frame = composited
            return composited, metrics, decision

    def _update_tracking_loss(self, assignment: HandAssignment, now: float) -> tuple[bool, bool]:
        """Detect brief accidental tracking dropouts cleanly without retaining stale landmarks."""
        results: list[bool] = []
        show_cue = self.settings.feedback.show_tracking_loss_cue
        grace_end = 1.15 + max(
            0.05, float(getattr(self.settings.gestures, "tracking_loss_grace_seconds", 0.35))
        )
        for side, detected in (
            ("Right", assignment.right_detected),
            ("Left", assignment.left_detected),
        ):
            if detected:
                self._side_last_seen[side] = now
                self._side_was_tracked[side] = True
                results.append(False)
            elif show_cue and self._side_was_tracked.get(side, False):
                lost_age = now - self._side_last_seen.get(side, -1e9)
                if 0.0 <= lost_age <= grace_end:
                    results.append(True)
                else:
                    self._side_was_tracked[side] = False
                    results.append(False)
            else:
                self._side_was_tracked[side] = False
                results.append(False)
        return results[0], results[1]

    def _resolve_active_hand_label(
        self,
        assignment: HandAssignment,
        primary: GestureDecision,
        secondary: GestureDecision,
        *,
        is_transforming: bool,
    ) -> str:
        if is_transforming and assignment.primary_hand and assignment.secondary_hand:
            return "Both Hands (Transform)"
        if self._gesture_drawing or self._gesture_erasing:
            owner = self._drawing_owner_role if self._gesture_drawing else self._erasing_owner_role
            if owner == HandRole.SECONDARY:
                return f"{assignment.secondary_side} (Secondary)"
            if owner == HandRole.PRIMARY:
                return f"{assignment.primary_side} (Primary)"
        if self._gesture_grab_id is not None or self._ui_pinch_consumed:
            return f"{assignment.primary_side} (Primary)"
        if self._sec_grab_id is not None or self._sec_ui_pinch_active:
            return f"{assignment.secondary_side} (Secondary)"
        if primary.hand is not None and secondary.hand is not None:
            if primary.action != ActionType.NONE and secondary.action != ActionType.NONE:
                return "Both Hands"
            if secondary.action != ActionType.NONE and primary.action == ActionType.NONE:
                return f"{assignment.secondary_side} (Secondary)"
            return f"{assignment.primary_side} (Primary)"
        if primary.hand is not None:
            return f"{assignment.primary_side} (Primary)"
        if secondary.hand is not None:
            return f"{assignment.secondary_side} (Secondary)"
        return "None"

    def _resolve_action_labels(
        self,
        primary: GestureDecision,
        secondary: GestureDecision,
        conflicts: list[str],
        *,
        is_transform_mode: bool,
        is_transforming: bool,
        calibrating: bool,
    ) -> tuple[str, str]:
        if calibrating:
            return "Calibrating", ("Calibrating" if secondary.hand else "Idle")
        if is_transform_mode:
            if is_transforming:
                return "Transforming", "Transforming"
            return (
                ("Transform Ready" if primary.hand else "Idle"),
                ("Transform Ready" if secondary.hand else "Idle"),
            )

        if primary.hand is None:
            p_lbl = "Idle"
        elif self._gesture_drawing and self._drawing_owner_role == HandRole.PRIMARY:
            p_lbl = "Drawing Active"
        elif self._gesture_erasing and self._erasing_owner_role == HandRole.PRIMARY:
            p_lbl = "Erasing Active"
        elif self._ui_pinch_consumed:
            p_lbl = "UI Control"
        elif self._gesture_grab_id is not None:
            p_lbl = "Grabbing Object"
        elif (
            primary.action == ActionType.DRAW
            and primary.cursor is not None
            and self._is_point_over_ui_overlay(primary.cursor)
        ):
            p_lbl = "Over UI (Paused)"
        else:
            p_lbl = ACTION_LABELS.get(primary.action, primary.action.value.title())

        if secondary.hand is None:
            s_lbl = "Idle"
        elif any(c.startswith("secondary_canvas") for c in conflicts):
            s_lbl = "Yielded (Primary Active)"
        elif self._gesture_drawing and self._drawing_owner_role == HandRole.SECONDARY:
            s_lbl = "Drawing Active"
        elif self._gesture_erasing and self._erasing_owner_role == HandRole.SECONDARY:
            s_lbl = "Erasing Active"
        elif self._sec_ui_pinch_active:
            s_lbl = "UI Control"
        elif self._sec_grab_id is not None:
            s_lbl = "Grabbing Object"
        else:
            s_lbl = ACTION_LABELS.get(secondary.action, secondary.action.value.title())

        return p_lbl, s_lbl

    def _process_dual_hand_actions(
        self,
        primary: GestureDecision,
        secondary: GestureDecision,
        width: int,
        height: int,
        ui_hit_cb: UIHitCallback | None,
        *,
        assignment: HandAssignment | None = None,
        now: float | None = None,
    ) -> None:
        """Execute coordinated Primary & Secondary actions without duplicate draw/erase logic."""
        ts = time.monotonic() if now is None else now
        if self.active_tool == ToolMode.TRANSFORM:
            self._process_transform_mode_actions(
                primary,
                secondary,
                width,
                height,
                ui_hit_cb,
                assignment=assignment or self.last_assignment,
            )
            return

        if primary.triggered:
            self._dispatch_one_shot_action(primary.action, now=ts)
        if secondary.triggered:
            self._dispatch_one_shot_action(secondary.action, now=ts)

        # Record pinch release BEFORE checking begin_stroke so post-pinch draw guard takes effect
        # immediately on the exact transition frame.
        if self._prev_pinching and (
            primary.gesture != GestureType.PINCH_DRAG
            and secondary.gesture != GestureType.PINCH_DRAG
        ):
            self._last_pinch_end_ts = ts
            self._prev_pinching = False

        # Determine active canvas drawing owner (Primary has priority; Secondary works if allowed)
        can_draw_tool = self.active_tool not in (
            ToolMode.ERASER,
            ToolMode.SELECT,
            ToolMode.TRANSFORM,
        )
        p_draw = primary.action == ActionType.DRAW and can_draw_tool and primary.cursor is not None
        s_draw = (
            secondary.action == ActionType.DRAW and can_draw_tool and secondary.cursor is not None
        )
        draw_dec = primary if p_draw else (secondary if s_draw else None)
        draw_role = HandRole.PRIMARY if p_draw else (HandRole.SECONDARY if s_draw else None)

        if self._gesture_drawing and self._drawing_owner_role != draw_role:
            self._finish_current_stroke()
            self._gesture_drawing = False
            self._drawing_owner_role = None
            self._draw_release_frames = 0

        if draw_dec is not None and draw_dec.cursor is not None:
            if not self._gesture_drawing:
                over_ui = self._is_point_over_ui_overlay(draw_dec.cursor)
                in_pinch_guard = (
                    ts - self._last_pinch_end_ts
                ) < self.settings.gestures.post_pinch_guard_seconds
                if over_ui:
                    self._interaction_hint = "Pointer over UI panel — canvas paused"
                elif draw_dec.raw_gesture == draw_dec.gesture and not in_pinch_guard:
                    style = self._build_active_style()
                    self._begin_stroke_with_mirror(draw_dec.cursor, style)
                    self._gesture_drawing = True
                    self._drawing_owner_role = draw_role
                    self._draw_release_frames = 0
            elif draw_dec.raw_gesture == draw_dec.gesture:
                self._draw_release_frames = 0
                active_st = self.scene.active_stroke
                max_jump = float(getattr(self.settings.drawing, "max_stroke_jump_norm", 0.22))
                if (
                    active_st is not None
                    and active_st.points
                    and active_st.points[-1].distance_to(draw_dec.cursor) > max_jump
                ):
                    # Spatial jump detected (e.g. fast hand teleport): start a separate stroke
                    self._finish_current_stroke()
                    style = self._build_active_style()
                    self._begin_stroke_with_mirror(draw_dec.cursor, style)
                else:
                    self._append_stroke_with_mirror(draw_dec.cursor)
            else:
                self._draw_release_frames += 1
                if self._draw_release_frames >= 2:
                    # Close stroke cleanly on intentional pen-up transitions before stale tail hooks
                    self._finish_current_stroke()
                    self._gesture_drawing = False
                    self._drawing_owner_role = None
                    self._draw_release_frames = 0
        elif self._gesture_drawing:
            self._finish_current_stroke()
            self._gesture_drawing = False
            self._drawing_owner_role = None
            self._draw_release_frames = 0

        # Determine active canvas eraser owner
        p_erase = (
            primary.action == ActionType.ERASE
            or (primary.action == ActionType.DRAW and self.active_tool == ToolMode.ERASER)
        ) and primary.cursor is not None
        s_erase = (
            secondary.action == ActionType.ERASE
            or (secondary.action == ActionType.DRAW and self.active_tool == ToolMode.ERASER)
        ) and secondary.cursor is not None
        erase_dec = primary if p_erase else (secondary if s_erase else None)
        erase_role = HandRole.PRIMARY if p_erase else (HandRole.SECONDARY if s_erase else None)

        if self._gesture_erasing and self._erasing_owner_role != erase_role:
            self.scene.end_erase_session()
            self._gesture_erasing = False
            self._erasing_owner_role = None

        if erase_dec is not None and erase_dec.cursor is not None:
            if not self._gesture_erasing:
                if self._is_point_over_ui_overlay(erase_dec.cursor):
                    self._interaction_hint = "Pointer over UI panel — eraser paused"
                else:
                    self.scene.begin_erase_session()
                    self._gesture_erasing = True
                    self._erasing_owner_role = erase_role
                    rad_norm = self.colors.eraser_size / float(max(240, min(width, height)))
                    self.scene.erase_at(erase_dec.cursor, rad_norm)
            else:
                rad_norm = self.colors.eraser_size / float(max(240, min(width, height)))
                self.scene.erase_at(erase_dec.cursor, rad_norm)
        elif self._gesture_erasing:
            self.scene.end_erase_session()
            self._gesture_erasing = False
            self._erasing_owner_role = None

        # Two-finger (or 1-finger in Select Tool) Cursor: hover, dwell selection & UI interaction
        cursor_dec, cursor_role = self.cursor_controller.resolve_cursor_decision(
            primary,
            secondary,
            allow_point_cursor=(self.active_tool == ToolMode.SELECT),
        )
        if cursor_dec is not None and cursor_dec.cursor is not None:
            over_ui = self._is_point_over_ui_overlay(cursor_dec.cursor)
            confirm_hit = (primary.triggered and primary.action == ActionType.CONFIRM_ACTION) or (
                secondary.triggered and secondary.action == ActionType.CONFIRM_ACTION
            )
            snap = self.cursor_controller.step_canvas(
                cursor_dec,
                cursor_role,
                self.scene,
                self.shape_manipulator,
                over_ui=over_ui,
                dwell_seconds=float(getattr(self.settings.gestures, "dwell_select_seconds", 0.75)),
                now=ts,
                confirm_requested=confirm_hit,
            )
            self._cursor_snap = snap
            if snap.just_confirmed_object is not None:
                obj = snap.just_confirmed_object
                self.events.emit("selection_changed", obj)
                self._pending_notifications.append(
                    ("object_selected_cursor", obj.shape_type.value.title())
                )
                self.audio.play("confirm", now=ts)
            elif snap.hover_label:
                self._interaction_hint = snap.hover_label
        else:
            self.cursor_controller.reset()
            self._cursor_snap = CursorSnapshot()

        # Pinch / Grab interaction for Primary and Secondary (UI panels or non-conflicting canvas)
        self._handle_pinch_for_primary(primary, ui_hit_cb)
        self._handle_pinch_for_secondary(secondary, ui_hit_cb)
        any_pinching = bool(
            self._gesture_grab_id is not None
            or self._ui_pinch_consumed
            or self._sec_grab_id is not None
            or self._sec_ui_pinch_active
            or primary.gesture == GestureType.PINCH_DRAG
            or secondary.gesture == GestureType.PINCH_DRAG
        )
        if self._prev_pinching and not any_pinching:
            self._last_pinch_end_ts = ts
        self._prev_pinching = any_pinching

        if DIAG_LOGGER.isEnabledFor(logging.DEBUG):
            DIAG_LOGGER.debug(
                "Engine draw_owner=%s(active=%s) erase_owner=%s(active=%s) objects=%d",
                self._drawing_owner_role,
                self._gesture_drawing,
                self._erasing_owner_role,
                self._gesture_erasing,
                len(self.scene.objects),
            )

    def _process_transform_mode_actions(
        self,
        primary: GestureDecision,
        secondary: GestureDecision,
        width: int,
        height: int,
        ui_hit_cb: UIHitCallback | None,
        *,
        assignment: HandAssignment,
    ) -> None:
        """Dedicated Transform Mode coordinator: safe UI pinches + two-hand object transform."""
        # Allow clicking UI overlays via pinch when not actively transforming
        p_over_ui = primary.cursor is not None and self._is_point_over_ui_overlay(primary.cursor)
        s_over_ui = secondary.cursor is not None and self._is_point_over_ui_overlay(
            secondary.cursor
        )
        ui_engaged = self._ui_pinch_consumed or self._sec_ui_pinch_active

        if not self.transform_controller.state.transforming and (
            p_over_ui or s_over_ui or ui_engaged
        ):
            if primary.gesture == GestureType.PINCH_DRAG and primary.cursor is not None:
                is_press = not self._ui_pinch_consumed
                if is_press and (
                    p_over_ui or (ui_hit_cb is not None and ui_hit_cb(primary.cursor, True))
                ):
                    self._ui_pinch_consumed = True
                    self._pending_notifications.append(("gesture_ui_pinch", (primary.cursor, True)))
                elif self._ui_pinch_consumed:
                    if ui_hit_cb is not None:
                        ui_hit_cb(primary.cursor, False)
                    self._pending_notifications.append(
                        ("gesture_ui_pinch", (primary.cursor, False))
                    )
            else:
                self._ui_pinch_consumed = False

            if secondary.gesture == GestureType.PINCH_DRAG and secondary.cursor is not None:
                is_press = not self._sec_ui_pinch_active
                if is_press and (
                    s_over_ui or (ui_hit_cb is not None and ui_hit_cb(secondary.cursor, True))
                ):
                    self._sec_ui_pinch_active = True
                    self._pending_notifications.append(
                        ("gesture_ui_pinch", (secondary.cursor, True))
                    )
                elif self._sec_ui_pinch_active:
                    if ui_hit_cb is not None:
                        ui_hit_cb(secondary.cursor, False)
                    self._pending_notifications.append(
                        ("gesture_ui_pinch", (secondary.cursor, False))
                    )
            else:
                self._sec_ui_pinch_active = False
        else:
            self._ui_pinch_consumed = False
            self._sec_ui_pinch_active = False

        if not self.transform_controller.state.transforming:
            if primary.triggered and primary.action in (
                ActionType.TOGGLE_COLOR_PANEL,
                ActionType.TOGGLE_EFFECTS,
            ):
                self._dispatch_one_shot_action(primary.action)
            if secondary.triggered and secondary.action in (
                ActionType.TOGGLE_COLOR_PANEL,
                ActionType.TOGGLE_EFFECTS,
            ):
                self._dispatch_one_shot_action(secondary.action)

        aspect = width / float(max(1, height))
        selected = self.shape_manipulator.get_selected(self.scene)
        ui_blocked = bool(
            self._ui_pinch_consumed or self._sec_ui_pinch_active or p_over_ui or s_over_ui
        )
        self.transform_controller.update(
            mode_active=(self.active_tool == ToolMode.TRANSFORM),
            scene=self.scene,
            selected_obj=selected,
            assignment=assignment,
            primary_decision=primary,
            secondary_decision=secondary,
            aspect_ratio=aspect,
            ui_blocked=ui_blocked,
        )

    def _handle_pinch_for_primary(
        self, decision: GestureDecision, ui_hit_cb: UIHitCallback | None
    ) -> None:
        cursor = decision.cursor
        if decision.action == ActionType.GRAB_MOVE and cursor is not None:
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

    def _handle_pinch_for_secondary(
        self, decision: GestureDecision, ui_hit_cb: UIHitCallback | None
    ) -> None:
        cursor = decision.cursor
        if decision.action == ActionType.GRAB_MOVE and cursor is not None:
            is_press = not self._sec_ui_pinch_active and self._sec_prev_pt is None
            over_ui = self._is_point_over_ui_overlay(cursor)
            if is_press and (over_ui or (ui_hit_cb is not None and ui_hit_cb(cursor, True))):
                self._sec_ui_pinch_active = True
                self._pending_notifications.append(("gesture_ui_pinch", (cursor, True)))
            elif self._sec_ui_pinch_active:
                if ui_hit_cb is not None:
                    ui_hit_cb(cursor, False)
                self._pending_notifications.append(("gesture_ui_pinch", (cursor, False)))
            elif self._gesture_grab_id is None and not self._gesture_drawing:
                if self._sec_grab_id is None:
                    hit = self.shape_manipulator.hit_test(self.scene, cursor, tolerance=0.055)
                    if hit is not None:
                        self.shape_manipulator.select_object(self.scene, hit.id)
                        self._sec_grab_id = hit.id
                        self._sec_grab_handle = (
                            self.shape_manipulator.hit_test_handle(
                                hit,
                                cursor,
                                tolerance=0.064,
                                aspect_ratio=self.scene.aspect_ratio,
                            )
                            or "body"
                        )
                        self._sec_prev_pt = cursor
                        self._sec_grab_undo_recorded = False
                        return
                elif self._sec_prev_pt is not None:
                    dx = cursor.x - self._sec_prev_pt.x
                    dy = cursor.y - self._sec_prev_pt.y
                    if abs(dx) >= 1e-4 or abs(dy) >= 1e-4:
                        self._apply_drag_transform(
                            self._sec_grab_id,
                            self._sec_grab_handle or "body",
                            self._sec_prev_pt,
                            cursor,
                            record_undo=not self._sec_grab_undo_recorded,
                        )
                        self._sec_grab_undo_recorded = True
                        self._sec_prev_pt = cursor
            self._sec_prev_pt = self._sec_prev_pt or cursor
        else:
            self._sec_ui_pinch_active = False
            self._sec_grab_id = None
            self._sec_grab_handle = None
            self._sec_prev_pt = None
            self._sec_grab_undo_recorded = False

    def _dispatch_one_shot_action(self, action: ActionType, *, now: float | None = None) -> None:
        if action == ActionType.TOGGLE_ERASER:
            if self.active_tool == ToolMode.ERASER:
                self.set_tool(ToolMode.DRAW)
                self._pending_notifications.append(("eraser_toggled", False))
                self.events.emit("eraser_toggled", False)
            else:
                self.set_tool(ToolMode.ERASER)
                self._pending_notifications.append(("eraser_toggled", True))
                self.events.emit("eraser_toggled", True)
            self.audio.play("chime", now=now)
        elif action == ActionType.TOGGLE_COLOR_PANEL:
            self.color_panel_open = not self.color_panel_open
            self._pending_notifications.append(("toggle_color_panel", self.color_panel_open))
            self.events.emit("toggle_color_panel", self.color_panel_open)
            self.audio.play("chime", now=now)
        elif action == ActionType.TOGGLE_EFFECTS:
            enabled = self.effects.toggle_master()
            self._pending_notifications.append(("effects_toggled", enabled))
            self.events.emit("effects_toggled", enabled)
            self.audio.play("chime", now=now)
        elif action == ActionType.TOGGLE_TRANSFORM:
            if self.active_tool == ToolMode.TRANSFORM:
                self.set_tool(ToolMode.SELECT)
                self._pending_notifications.append(("transform_toggled", False))
            elif self.set_tool(ToolMode.TRANSFORM):
                self._pending_notifications.append(("transform_toggled", True))
        elif action == ActionType.CONFIRM_ACTION:
            if self.active_tool == ToolMode.TRANSFORM:
                self.transform_controller.commit(self.scene)
            elif self._gesture_drawing:
                self._finish_current_stroke()
                self._gesture_drawing = False
                self._drawing_owner_role = None
            self._pending_notifications.append(("action_confirmed", "Action Confirmed"))
            self.events.emit("action_confirmed", None)
            self.audio.play("confirm", now=now)
        elif action == ActionType.CLEAR_CANVAS:
            if self.scene.clear():
                self._pending_notifications.append(("canvas_cleared", None))
                self.events.emit("canvas_cleared", None)
                self.audio.play("confirm", now=now)

    def _finish_current_stroke(self) -> SceneObject | None:
        auto_correct = (
            self.settings.drawing.auto_shape_correction
            and not self.settings.drawing.preserve_freehand_mode
        )
        committed = self.scene.finish_stroke(
            recognizer=self.shape_recognizer,
            auto_correct=auto_correct,
            min_points=self.settings.drawing.min_stroke_points,
        )
        if isinstance(committed, GeometricShape) and committed.style.depth_3d > 0.005:
            committed.depth_3d = committed.style.depth_3d
        if self._mirror_stroke is not None:
            m_pts = self._mirror_stroke.points
            if len(m_pts) >= max(2, self.settings.drawing.min_stroke_points):
                if committed is not None:
                    self.scene.objects.append(self._mirror_stroke)
                    self.scene.mark_dirty()
            self._mirror_stroke = None
        if isinstance(committed, GeometricShape):
            payload = (committed.shape_type.value, committed.confidence)
            self._pending_notifications.append(("shape_recognized", payload))
            self.events.emit("shape_recognized", payload)
            self.audio.play("confirm")
        return committed

    def _handle_gesture_object_drag(self, cursor: Point2D) -> None:
        if self._gesture_grab_id is None:
            hit = self.shape_manipulator.hit_test(self.scene, cursor, tolerance=0.062)
            if hit is not None:
                self.shape_manipulator.select_object(self.scene, hit.id)
                self._gesture_grab_id = hit.id
                self._gesture_grab_handle = (
                    self.shape_manipulator.hit_test_handle(
                        hit,
                        cursor,
                        tolerance=0.068,
                        aspect_ratio=self.scene.aspect_ratio,
                    )
                    or "body"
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
        center = Point2D(cx, cy)
        aspect = self.scene.aspect_ratio
        if handle == "rotate":
            ang = math.degrees(math.atan2(curr_pt.y - cy, curr_pt.x - cx)) + 90.0
            self.shape_manipulator.set_object_rotation(
                self.scene, obj_id, ang, record_undo=record_undo
            )
            return

        # Rotate pointer into object local frame so H/V stretch follows tilted axes cleanly
        l_prev = _rotate_point(prev_pt, center, -obj.rotation_deg, aspect_ratio=aspect)
        l_curr = _rotate_point(curr_pt, center, -obj.rotation_deg, aspect_ratio=aspect)
        if handle in ("resize_l", "resize_r"):
            dx_p = max(0.015, abs(l_prev.x - cx))
            dx_c = max(0.015, abs(l_curr.x - cx))
            sx = max(0.5, min(2.0, dx_c / dx_p))
            self.shape_manipulator.resize_object(
                self.scene, obj_id, sx, 1.0, record_undo=record_undo, preserve_aspect=False
            )
        elif handle in ("resize_t", "resize_b"):
            dy_p = max(0.015, abs(l_prev.y - cy))
            dy_c = max(0.015, abs(l_curr.y - cy))
            sy = max(0.5, min(2.0, dy_c / dy_p))
            self.shape_manipulator.resize_object(
                self.scene, obj_id, 1.0, sy, record_undo=record_undo, preserve_aspect=False
            )
        elif handle.startswith("resize_"):
            if isinstance(obj, GeometricShape) and obj.shape_type in (
                ShapeType.CIRCLE,
                ShapeType.SQUARE,
            ):
                d_prev = max(0.02, math.hypot(prev_pt.x - cx, prev_pt.y - cy))
                d_curr = max(0.02, math.hypot(curr_pt.x - cx, curr_pt.y - cy))
                ratio = max(0.5, min(2.0, d_curr / d_prev))
                self.shape_manipulator.resize_object(
                    self.scene, obj_id, ratio, ratio, record_undo=record_undo, preserve_aspect=True
                )
            else:
                dx_p = max(0.015, abs(l_prev.x - cx))
                dx_c = max(0.015, abs(l_curr.x - cx))
                dy_p = max(0.015, abs(l_prev.y - cy))
                dy_c = max(0.015, abs(l_curr.y - cy))
                sx = max(0.5, min(2.0, dx_c / dx_p))
                sy = max(0.5, min(2.0, dy_c / dy_p))
                self.shape_manipulator.resize_object(
                    self.scene, obj_id, sx, sy, record_undo=record_undo, preserve_aspect=False
                )

    # ------------------------------------------------------------------
    # Mouse / Touch Canvas Interaction (works seamlessly alongside hands)
    # ------------------------------------------------------------------

    def pointer_press(self, norm_pt: Point2D) -> None:
        with self._lock:
            if self.active_tool == ToolMode.DRAW:
                style = self._build_active_style()
                self._begin_stroke_with_mirror(norm_pt, style)
                self._mouse_mode_active = "draw"
            elif self.active_tool == ToolMode.ERASER:
                self.scene.begin_erase_session()
                rad = self.colors.eraser_size / float(max(240, min(*self._frame_size)))
                self.scene.erase_at(norm_pt, rad)
                self._mouse_mode_active = "erase"
            elif self.active_tool in (ToolMode.SELECT, ToolMode.TRANSFORM):
                hit = self.shape_manipulator.hit_test(self.scene, norm_pt, tolerance=0.036)
                if hit is not None:
                    if self.active_tool == ToolMode.TRANSFORM:
                        self.transform_controller.commit(self.scene)
                    self.shape_manipulator.select_object(self.scene, hit.id)
                    self._mouse_grab_id = hit.id
                    self._mouse_grab_handle = (
                        self.shape_manipulator.hit_test_handle(
                            hit, norm_pt, tolerance=0.036, aspect_ratio=self.scene.aspect_ratio
                        )
                        or "body"
                    )
                    self._mouse_prev_pt = norm_pt
                    self._mouse_grab_undo_recorded = False
                    self._mouse_mode_active = "select_drag"
                    self.events.emit("selection_changed", hit)
                else:
                    if self.active_tool == ToolMode.SELECT:
                        self.shape_manipulator.clear_selection(self.scene)
                        self.events.emit("selection_changed", None)
                    self._mouse_mode_active = None
            else:
                self._mouse_shape_origin = norm_pt
                self._mouse_mode_active = "shape_place"
                self._preview_shape = self._build_drag_shape(norm_pt, norm_pt)

    def pointer_move(self, norm_pt: Point2D) -> None:
        with self._lock:
            if self._mouse_mode_active == "draw":
                self._append_stroke_with_mirror(norm_pt)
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
        style = self._build_active_style()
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
        *,
        is_secondary: bool = False,
    ) -> None:
        if decision.cursor is None:
            return
        px = int(round(decision.cursor.x * width))
        py = int(round(decision.cursor.y * height))
        if is_secondary:
            rad = 10
            cv2.circle(frame, (px, py), rad, accent_bgr, 2, cv2.LINE_AA)
            cv2.circle(frame, (px, py), 2, (255, 255, 255), -1, cv2.LINE_AA)
            if (
                decision.action == ActionType.CURSOR_SELECT
                and self._cursor_snap.role == HandRole.SECONDARY
            ):
                self._draw_cursor_feedback(
                    frame, px, py, rad, accent_bgr, width, height, self._cursor_snap
                )
            return

        if decision.action == ActionType.ERASE or (
            decision.action == ActionType.DRAW and self.active_tool == ToolMode.ERASER
        ):
            rad = max(10, int(round(self.colors.eraser_size * (min(width, height) / 720.0))))
            cv2.circle(frame, (px, py), rad, (248, 113, 113), 2, cv2.LINE_AA)
            cv2.circle(frame, (px, py), max(4, rad - 3), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), 2, (248, 113, 113), -1, cv2.LINE_AA)
            return

        if decision.action == ActionType.CURSOR_SELECT:
            rad = 11
            cv2.circle(frame, (px, py), rad, accent_bgr, 2, cv2.LINE_AA)
            cv2.line(frame, (px - 5, py), (px + 5, py), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.line(frame, (px, py - 5), (px, py + 5), (255, 255, 255), 1, cv2.LINE_AA)
            if self._cursor_snap.role == HandRole.PRIMARY:
                self._draw_cursor_feedback(
                    frame, px, py, rad, accent_bgr, width, height, self._cursor_snap
                )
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

    @staticmethod
    def _draw_cursor_feedback(
        frame: np.ndarray,
        px: int,
        py: int,
        rad: int,
        accent_bgr: tuple[int, int, int],
        width: int,
        height: int,
        snap: CursorSnapshot,
    ) -> None:
        if 0.02 < snap.dwell_progress <= 1.0:
            end_angle = int(round(360.0 * min(1.0, snap.dwell_progress)))
            cv2.ellipse(
                frame,
                (px, py),
                (rad + 6, rad + 6),
                -90,
                0,
                end_angle,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        if snap.hover_label:
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), _ = cv2.getTextSize(snap.hover_label, font, 0.44, 1)
            bx = max(8, min(width - tw - 18, px + 16))
            by = max(th + 14, min(height - 10, py - 14))
            cv2.rectangle(frame, (bx - 6, by - th - 6), (bx + tw + 6, by + 5), (14, 19, 32), -1)
            cv2.rectangle(frame, (bx - 6, by - th - 6), (bx + tw + 6, by + 5), accent_bgr, 1)
            cv2.putText(
                frame, snap.hover_label, (bx, by), font, 0.44, (240, 248, 255), 1, cv2.LINE_AA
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
            if self._shut_down:
                return
            self._shut_down = True
            LOGGER.info("StudioEngine shutting down...")
            try:
                self.settings.colors.active_hex = self.colors.active_color.to_hex()
                self.settings.colors.opacity = self.colors.opacity
                self.settings.colors.favorites = [c.to_hex() for c in self.colors.favorites]
                self.settings.drawing.brush_size = self.colors.brush_size
                self.settings.drawing.eraser_size = self.colors.eraser_size
                self.settings.ui.show_landmarks = self.show_landmarks
                self.settings.ui.show_hud = self.show_hud
                self.settings.ui.dark_tracking_studio = self.dark_studio_enabled
                self.settings_manager.save()
            except Exception as exc:
                LOGGER.warning("Failed persisting settings cleanly on shutdown: %s", exc)

            for step_name, fn in (
                ("audio", self.audio.stop),
                ("effects", self.effects.clear_runtime_particles),
                ("camera", self.camera.release),
                ("tracker", self.tracker.close),
            ):
                try:
                    fn()
                except Exception as exc:
                    LOGGER.warning("Shutdown cleanup error (%s): %s", step_name, exc)
            LOGGER.info("StudioEngine shutdown complete.")


_COMP_TLS = threading.local()


def _get_composite_pool(
    min_pixels: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return thread-local contiguous scratch pools for fast C++ OpenCV alpha compositing."""
    pool = getattr(_COMP_TLS, "pool", None)
    cur_cap = getattr(_COMP_TLS, "cap", 0)
    if pool is None or cur_cap < min_pixels:
        cap = max(min_pixels, 1280 * 720)
        pool = (
            np.empty(cap * 3, dtype=np.uint8),  # fg3
            np.empty(cap, dtype=np.uint8),  # a1
            np.empty(cap * 3, dtype=np.uint8),  # a3
            np.empty(cap * 3, dtype=np.uint8),  # inv3
            np.empty(cap * 3, dtype=np.uint8),  # tmp3
        )
        _COMP_TLS.pool = pool
        _COMP_TLS.cap = cap
    return pool


def _alpha_composite_bgra_over_bgr(
    base_bgr: np.ndarray,
    overlay_bgra: np.ndarray,
    *,
    roi: tuple[int, int, int, int] | None = None,
    roi_computed: bool = False,
    base_is_black: bool = False,
    inplace_base: bool = False,
) -> np.ndarray:
    """
    Fast C++ OpenCV ROI BGRA-over-BGR alpha compositing preserving visual parity.

    Uses thread-local C-contiguous scratch pools + `cv2.multiply(..., scale=1/255)`
    which executes in AVX2 SIMD with `<= 1` LSB difference from float32 reference.
    """
    if not roi_computed:
        alpha_ch = overlay_bgra[:, :, 3]
        rows = np.flatnonzero(alpha_ch.any(axis=1))
        if rows.size == 0:
            return base_bgr
        cols = np.flatnonzero(alpha_ch.any(axis=0))
        roi = (int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1)

    if roi is None:
        return base_bgr

    y0, y1, x0, x1 = roi
    rh = y1 - y0
    rw = x1 - x0
    if rh <= 0 or rw <= 0:
        return base_bgr

    out = base_bgr if inplace_base else base_bgr.copy()
    pixels = rh * rw
    fg3_pool, a1_pool, a3_pool, inv3_pool, tmp3_pool = _get_composite_pool(pixels)
    fg3_c = fg3_pool[: pixels * 3].reshape((rh, rw, 3))
    a1_c = a1_pool[:pixels].reshape((rh, rw))
    a3_c = a3_pool[: pixels * 3].reshape((rh, rw, 3))

    roi_fg = overlay_bgra[y0:y1, x0:x1]
    cv2.cvtColor(roi_fg, cv2.COLOR_BGRA2BGR, dst=fg3_c)
    np.copyto(a1_c, roi_fg[:, :, 3])
    cv2.cvtColor(a1_c, cv2.COLOR_GRAY2BGR, dst=a3_c)

    out_roi = out[y0:y1, x0:x1]
    if base_is_black:
        cv2.multiply(fg3_c, a3_c, dst=out_roi, scale=1.0 / 255.0)
    else:
        inv3_c = inv3_pool[: pixels * 3].reshape((rh, rw, 3))
        tmp3_c = tmp3_pool[: pixels * 3].reshape((rh, rw, 3))
        cv2.bitwise_not(a3_c, dst=inv3_c)
        cv2.multiply(fg3_c, a3_c, dst=tmp3_c, scale=1.0 / 255.0)
        cv2.multiply(out_roi, inv3_c, dst=out_roi, scale=1.0 / 255.0)
        cv2.add(out_roi, tmp3_c, dst=out_roi)
    return out
