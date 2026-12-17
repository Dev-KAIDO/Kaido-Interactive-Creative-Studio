"""Phase 5 tests: gesture customization, hand calibration, interaction feedback, and stability."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PySide6 import QtTest, QtWidgets

from kaido_studio.camera.manager import CameraManager, SyntheticFrameSource
from kaido_studio.config.settings import (
    CalibrationSettings,
    SettingsManager,
)
from kaido_studio.core.engine import StudioEngine
from kaido_studio.core.models import (
    ActionType,
    GestureType,
    HandLandmark,
    HandRole,
    PerformanceProfile,
    Point2D,
    ShapeType,
    ThemeMode,
    ToolMode,
)
from kaido_studio.gestures.recognizer import (
    is_compatible_gesture_action,
    validate_gesture_mappings,
)
from kaido_studio.shapes.manipulator import create_preset_shape
from kaido_studio.tracking.calibration import CalibrationPhase, HandCalibrator
from kaido_studio.tracking.hand_tracker import HandTracker, RawHandDetection
from kaido_studio.ui.main_window import MainWindow
from tests.test_core_config_camera_tracking import _make_hand_landmarks


class _ScriptedLandmarker:
    def __init__(self) -> None:
        self.detections: list[RawHandDetection] = []

    def set_max_hands(self, n: int) -> None:
        pass

    def set_model_complexity(self, c: int) -> None:
        pass

    def detect(self, rgb_image: np.ndarray) -> list[RawHandDetection]:
        return list(self.detections)

    def close(self) -> None:
        pass


def _hand_at(
    side: str,
    dx: float = 0.0,
    dy: float = 0.0,
    *,
    extended: tuple[bool, bool, bool, bool, bool] = (False, True, False, False, False),
    pinch: bool = False,
    conf: float = 0.94,
) -> RawHandDetection:
    base = _make_hand_landmarks(extended=extended, pinch_thumb_index=pinch)
    shifted = [HandLandmark(lm.id, lm.x + dx, lm.y + dy, lm.z) for lm in base]
    return RawHandDetection(side, conf, shifted)


def _make_studio(tmp_path: Path) -> tuple[StudioEngine, _ScriptedLandmarker, Path]:
    cfg_path = tmp_path / "phase5_settings.json"
    cfg = SettingsManager(cfg_path)
    cam = CameraManager(source=SyntheticFrameSource(640, 360), width=640, height=360)
    cam.open()
    stub = _ScriptedLandmarker()
    tracker = HandTracker(landmarker=stub, max_hands=2)
    eng = StudioEngine(settings_manager=cfg, camera_manager=cam, hand_tracker=tracker)
    eng.settings.gestures.stabilization_frames = 2
    eng.gesture_coordinator.update_settings(eng.settings.gestures)
    return eng, stub, cfg_path


def test_gesture_customization_save_reload_restore_and_conflicts(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    eng, _, cfg_path = _make_studio(tmp_path)
    eng.settings.ui.theme = ThemeMode.NEON_CYBER
    eng.settings.tracking.performance_profile = PerformanceProfile.QUALITY

    # 1. Default mappings produce zero conflicts
    assert eng.get_mapping_conflicts() == []

    # 2. Incompatible pairings are rejected cleanly
    ok, msg = is_compatible_gesture_action(GestureType.DRAW, ActionType.CLEAR_CANVAS)
    assert ok is False and "Clear Canvas" in msg
    rejected = eng.set_hand_gesture_mapping(
        HandRole.PRIMARY, GestureType.DRAW, ActionType.CLEAR_CANVAS
    )
    assert len(rejected) == 1
    assert (
        eng.gesture_coordinator.get_mapping(HandRole.PRIMARY, GestureType.DRAW) == ActionType.DRAW
    )

    # 3. Duplicate exclusive action validation (raw dict) vs safe prevention in coordinator
    dup_map = dict(eng.settings.gestures.mappings)
    dup_map[GestureType.COLOR_PANEL.value] = ActionType.ERASE.value
    dup_conflicts = validate_gesture_mappings(dup_map)
    assert any(c.severity == "error" and c.action == ActionType.ERASE for c in dup_conflicts)

    # Interactive UI change on Primary & Secondary combos (verifies QVariant str->Enum decoding)
    win = MainWindow(engine=eng, start_camera_worker=False)
    try:
        cb_p = win.side_panel._mapping_combos[GestureType.EFFECT_TOGGLE]
        idx_tf = cb_p.findData(ActionType.TOGGLE_TRANSFORM)
        assert idx_tf >= 0
        cb_p.setCurrentIndex(idx_tf)
        assert (
            eng.gesture_coordinator.get_mapping(HandRole.PRIMARY, GestureType.EFFECT_TOGGLE)
            == ActionType.TOGGLE_TRANSFORM
        )

        cb_s = win.side_panel._secondary_mapping_combos[GestureType.DRAW]
        idx_er = cb_s.findData(ActionType.TOGGLE_COLOR_PANEL)
        assert idx_er >= 0
        cb_s.setCurrentIndex(idx_er)
        assert (
            eng.gesture_coordinator.get_mapping(HandRole.SECONDARY, GestureType.DRAW)
            == ActionType.TOGGLE_COLOR_PANEL
        )
        # Re-assigning same exclusive action replaces previous holder cleanly -> 0 conflicts left
        assert eng.get_mapping_conflicts() == []
    finally:
        win.close()

    # 4. Save & reload across sessions preserves custom mappings
    eng.settings_manager.save()
    reloaded = SettingsManager(cfg_path).load()
    assert reloaded.schema_version == 3
    assert (
        reloaded.gestures.mappings[GestureType.EFFECT_TOGGLE.value]
        == ActionType.TOGGLE_TRANSFORM.value
    )
    assert (
        reloaded.gestures.secondary_mappings[GestureType.DRAW.value]
        == ActionType.TOGGLE_COLOR_PANEL.value
    )
    assert reloaded.ui.theme == ThemeMode.NEON_CYBER

    # 5. Restore default mappings preserves unrelated theme & performance settings
    eng.restore_default_gesture_mappings()
    assert (
        eng.gesture_coordinator.get_mapping(HandRole.PRIMARY, GestureType.EFFECT_TOGGLE)
        == ActionType.TOGGLE_EFFECTS
    )
    assert (
        eng.gesture_coordinator.get_mapping(HandRole.SECONDARY, GestureType.DRAW)
        == ActionType.CURSOR_SELECT
    )
    assert eng.settings.ui.theme == ThemeMode.NEON_CYBER
    assert eng.settings.tracking.performance_profile == PerformanceProfile.QUALITY

    # 6. v2 -> v3 configuration migration preserves existing preferences
    v2_path = tmp_path / "v2_config.json"
    v2_payload = {
        "schema_version": 2,
        "tracking": {
            "enable_dual_hand": True,
            "primary_hand": "Left",
            "secondary_hand": "Right",
            "performance_profile": "performance",
        },
        "gestures": {
            "pinch_enter_ratio": 0.42,
            "pinch_exit_ratio": 0.56,
            "stabilization_frames": 4,
        },
        "ui": {"theme": "light_glass", "dark_tracking_studio": True},
    }
    v2_path.write_text(json.dumps(v2_payload), encoding="utf-8")
    migrated = SettingsManager(v2_path).load()
    assert migrated.schema_version == 3
    assert migrated.tracking.primary_hand == "Left"
    assert migrated.tracking.performance_profile == PerformanceProfile.PERFORMANCE
    assert abs(migrated.calibration.pinch_enter_ratio - 0.42) < 1e-6
    assert migrated.ui.theme == ThemeMode.LIGHT_GLASS
    assert migrated.ui.dark_tracking_studio is True
    assert migrated.feedback.sound_feedback_enabled is False


def test_hand_calibration_valid_invalid_cancel_reset_and_persistence(tmp_path: Path) -> None:
    eng, stub, cfg_path = _make_studio(tmp_path)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    eng.set_dark_studio_enabled(True)

    # 1. Valid two-step dual-hand calibration
    snap = eng.start_calibration(timestamp=1.0)
    assert snap.phase == CalibrationPhase.STEADY_OPEN

    # Holding hand steady during calibration must NOT draw accidental strokes on canvas!
    for i in range(14):
        stub.detections = [
            _hand_at(
                "Right",
                dx=0.18 + (i % 2) * 0.001,
                extended=(True, True, True, True, True),
                conf=0.95,
            ),
            _hand_at("Left", dx=-0.18, extended=(True, True, True, True, True), conf=0.94),
        ]
        eng.process_frame(frame, timestamp=1.05 + i * 0.04)
    assert len(eng.scene.objects) == 0
    assert eng.scene.active_stroke is None
    assert eng.calibrator.phase == CalibrationPhase.PINCH_POSE

    for i in range(12):
        stub.detections = [
            _hand_at(
                "Right", dx=0.18, extended=(False, True, False, False, False), pinch=True, conf=0.95
            ),
        ]
        eng.process_frame(frame, timestamp=2.0 + i * 0.04)

    assert eng.calibrator.phase == CalibrationPhase.COMPLETED
    assert eng.settings.calibration.calibrated is True
    assert 0.24 <= eng.settings.calibration.pinch_enter_ratio <= 0.52
    assert eng.settings.calibration.min_confidence >= 0.55
    assert (
        abs(
            eng.transform_controller.min_hand_distance_iso
            - eng.settings.calibration.min_hand_distance
        )
        < 1e-6
    )

    # Save & reload calibration
    eng.settings_manager.save()
    reloaded = SettingsManager(cfg_path).load()
    assert reloaded.calibration.calibrated is True
    assert (
        abs(reloaded.calibration.pinch_enter_ratio - eng.settings.calibration.pinch_enter_ratio)
        < 1e-6
    )

    # 2. Cancellation preserves last committed calibration
    saved_pinch = eng.settings.calibration.pinch_enter_ratio
    eng.start_calibration(timestamp=4.0)
    stub.detections = [
        _hand_at("Right", dx=0.18, extended=(False, True, False, False, False), conf=0.92)
    ]
    eng.process_frame(frame, timestamp=4.05)
    cancel_snap = eng.cancel_calibration()
    assert cancel_snap.phase == CalibrationPhase.CANCELLED
    assert eng.settings.calibration.pinch_enter_ratio == saved_pinch

    # 3. Reset calibration restores defaults without touching unrelated settings
    eng.settings.ui.accent_hex = "#A855F7"
    reset_cal = eng.reset_calibration()
    assert reset_cal.calibrated is False
    assert abs(reset_cal.pinch_enter_ratio - CalibrationSettings().pinch_enter_ratio) < 1e-6
    assert eng.settings.ui.accent_hex == "#A855F7"

    # 4. Invalid samples: low confidence rejection
    cal_low = HandCalibrator(open_target_samples=6, pinch_target_samples=6)
    cal_low.start(timestamp=0.0)
    for i in range(15):
        h = HandTracker.build_tracked_hand(
            _hand_at("Right", extended=(True, True, True, True, True), conf=0.40)
        )
        snap_low = cal_low.process_frame([h], timestamp=0.1 + i * 0.05)
    assert snap_low.phase == CalibrationPhase.REJECTED
    assert "confidence" in snap_low.rejection_reason.lower()

    # 5. Invalid samples: excessive RMS jitter rejection
    cal_jitter = HandCalibrator(open_target_samples=6, pinch_target_samples=6)
    cal_jitter.start(timestamp=0.0)
    for i in range(8):
        shift = 0.14 if i % 2 == 0 else -0.14
        h = HandTracker.build_tracked_hand(
            _hand_at(
                "Right", dx=shift, dy=shift, extended=(True, True, True, True, True), conf=0.95
            )
        )
        snap_jit = cal_jitter.process_frame([h], timestamp=0.1 + i * 0.05)
        if snap_jit.phase == CalibrationPhase.REJECTED:
            break
    assert snap_jit.phase == CalibrationPhase.REJECTED
    assert "jitter" in snap_jit.rejection_reason.lower()

    # 6. Invalid samples: never pinching during Pinch step
    cal_nopinch = HandCalibrator(
        open_target_samples=4, pinch_target_samples=4, max_pinch_attempts=8
    )
    cal_nopinch.start(timestamp=0.0)
    for i in range(4):
        h = HandTracker.build_tracked_hand(
            _hand_at("Right", extended=(True, True, True, True, True), conf=0.95)
        )
        cal_nopinch.process_frame([h], timestamp=0.1 + i * 0.04)
    assert cal_nopinch.phase == CalibrationPhase.PINCH_POSE
    for i in range(10):
        h = HandTracker.build_tracked_hand(
            _hand_at("Right", extended=(True, True, True, True, True), conf=0.95)
        )
        snap_np = cal_nopinch.process_frame([h], timestamp=0.5 + i * 0.04)
        if snap_np.phase == CalibrationPhase.REJECTED:
            break
    assert snap_np.phase == CalibrationPhase.REJECTED
    assert "pinch" in snap_np.rejection_reason.lower()
    eng.shutdown()


def test_interaction_feedback_status_tracking_loss_and_audio_default(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    eng, stub, _ = _make_studio(tmp_path)
    # Sound feedback is OFF by default
    assert eng.settings.feedback.sound_feedback_enabled is False
    assert eng.audio.enabled is False
    assert eng.audio.play("chime", now=1.0) is False

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    win = MainWindow(engine=eng, start_camera_worker=False)
    try:
        win.resize(1280, 760)
        win.show()
        QtTest.QTest.qWait(40)

        # 1. Both hands detected -> distinct pose -> action labels rendered without HUD overlap
        for k in range(3):
            stub.detections = [
                _hand_at("Right", dx=0.2, extended=(False, True, False, False, False)),
                _hand_at("Left", dx=-0.2, extended=(False, True, True, False, False)),
            ]
            comp, m, d = eng.process_frame(frame, timestamp=1.0 + k * 0.04)
            win._on_frame_ready(comp, m, d)

        assert m.active_gesture == "Draw (Index)"
        assert m.primary_action_label == "Drawing Active"
        assert m.secondary_gesture == "Select / Hover (2 Fingers)"
        assert m.secondary_action_label == "Select Cursor"
        assert "→ Drawing Active" in win.canvas_view.right_hand_lbl.text()
        assert "Primary" in win.canvas_view.right_hand_lbl.text()
        assert "Secondary" in win.canvas_view.left_hand_lbl.text()

        # Check non-overlapping overlays inside stage
        win.open_calibration_wizard()
        win.canvas_view.show_toast("Calibration Ready")
        QtTest.QTest.qWait(30)
        cal_g = win.calibration_panel.geometry()
        tb_g = win.floating_toolbar.geometry()
        sp_g = win.side_panel.geometry()
        hud_g = win.canvas_view.hud_pill.geometry()
        hp_g = win.canvas_view.hand_status_pill.geometry()
        toast_g = win.canvas_view.toast_pill.geometry()
        assert not cal_g.intersects(tb_g)
        assert not cal_g.intersects(sp_g)
        assert not hud_g.intersects(hp_g)
        assert not toast_g.intersects(hud_g)
        assert not toast_g.intersects(hp_g)

        # Rate limiting suppresses rapid duplicate toast
        assert win.canvas_view.show_toast("Calibration Ready") is False

        # 2. Tracking loss feedback appears briefly on sudden Right disappearance and clears cleanly
        win.calibration_panel._on_close_clicked()
        stub.detections = [_hand_at("Left", dx=-0.2, extended=(False, True, True, False, False))]
        comp_l, m_l, d_l = eng.process_frame(frame, timestamp=1.35)
        win._on_frame_ready(comp_l, m_l, d_l)
        assert m_l.right_hand_detected is False
        assert m_l.right_tracking_lost is True
        assert "Tracking Lost" in win.canvas_view.right_hand_lbl.text()

        # Expires cleanly after > 1.5s absence
        comp_exp, m_exp, d_exp = eng.process_frame(frame, timestamp=3.20)
        win._on_frame_ready(comp_exp, m_exp, d_exp)
        assert m_exp.right_tracking_lost is False
        assert "Not Detected" in win.canvas_view.right_hand_lbl.text()
    finally:
        win.close()


def test_stability_post_pinch_guard_ui_hover_lock_and_transform_toggle(tmp_path: Path) -> None:
    eng, stub, _ = _make_studio(tmp_path)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    eng.settings.gestures.post_pinch_guard_seconds = 0.15

    # 1. UI hover lock prevents accidental drawing behind floating toolbar / panel bounds
    eng.set_ui_overlay_rects([(0.15, 0.02, 0.85, 0.16)])
    for k in range(4):
        stub.detections = [
            RawHandDetection(
                "Right",
                0.96,
                [
                    HandLandmark(
                        lm.id,
                        lm.x,
                        lm.y - 0.30,  # puts index tip near y ~ 0.07 inside top toolbar rect!
                        lm.z,
                    )
                    for lm in _make_hand_landmarks((False, True, False, False, False))
                ],
            )
        ]
        _, m_ui, _ = eng.process_frame(frame, timestamp=1.0 + k * 0.04)
    assert eng._gesture_drawing is False
    assert len(eng.scene.objects) == 0
    assert "Over UI" in m_ui.primary_action_label or "UI" in m_ui.interaction_hint

    # 2. Post-pinch release guard prevents accidental stray dot immediately after releasing pinch
    eng.set_ui_overlay_rects([])
    for k in range(3):
        stub.detections = [_hand_at("Right", pinch=True)]
        eng.process_frame(frame, timestamp=2.0 + k * 0.03)
    assert eng.last_decision.gesture == GestureType.PINCH_DRAG

    # Release to index point within < 0.15s guard window (at +0.02s & +0.05s)
    for k in range(2):
        stub.detections = [_hand_at("Right", extended=(False, True, False, False, False))]
        eng.process_frame(frame, timestamp=2.08 + k * 0.025)
    assert eng.last_decision.gesture == GestureType.DRAW
    assert eng._gesture_drawing is False  # Draw start safely suppressed right after pinch release!

    # Wait past post-pinch guard (> 0.15s) -> Draw begins smoothly
    for k in range(3):
        stub.detections = [
            _hand_at("Right", dx=k * 0.02, extended=(False, True, False, False, False))
        ]
        eng.process_frame(frame, timestamp=2.25 + k * 0.04)
    assert eng._gesture_drawing is True

    # Commit stroke cleanly
    stub.detections = []
    eng.process_frame(frame, timestamp=2.45)

    # 3. Gesture TOGGLE_TRANSFORM safety (blocks when nothing selected, succeeds when selected)
    eng.set_hand_gesture_mapping(
        HandRole.PRIMARY, GestureType.EFFECT_TOGGLE, ActionType.TOGGLE_TRANSFORM
    )
    eng.shape_manipulator.clear_selection(eng.scene)
    for k in range(3):
        stub.detections = [_hand_at("Right", extended=(False, True, True, True, True))]
        eng.process_frame(frame, timestamp=3.0 + k * 0.04)
    assert eng.active_tool != ToolMode.TRANSFORM
    notifs = eng.pop_notifications()
    assert any(kind == "transform_blocked" for kind, _ in notifs)

    # Add & select object, move past cooldown -> TOGGLE_TRANSFORM enters Transform Mode
    shape = create_preset_shape(
        ShapeType.SQUARE, Point2D(0.5, 0.5), 0.2, eng.colors.build_drawing_style(), 16.0 / 9.0
    )
    eng.scene.add_object(shape)
    eng.shape_manipulator.select_object(eng.scene, shape.id)
    stub.detections = []
    for k in range(3):
        eng.process_frame(frame, timestamp=4.0 + k * 0.04)
    for k in range(3):
        stub.detections = [_hand_at("Right", extended=(False, True, True, True, True))]
        eng.process_frame(frame, timestamp=4.2 + k * 0.04)
    assert eng.active_tool == ToolMode.TRANSFORM
    eng.shutdown()
