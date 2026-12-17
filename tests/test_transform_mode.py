"""Phase 3 tests: Two-Hand Transform Mode (Translation, Scale, Rotation, Safety, Undo/Redo, UI)."""

from __future__ import annotations

import math
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from PySide6 import QtTest, QtWidgets

from kaido_studio.camera.manager import CameraManager, SyntheticFrameSource
from kaido_studio.config.settings import SettingsManager
from kaido_studio.core.engine import StudioEngine
from kaido_studio.core.models import (
    DrawingStyle,
    FreehandStroke,
    GeometricShape,
    GestureDecision,
    GestureType,
    HandAssignment,
    HandLandmark,
    HandRole,
    Point2D,
    RGBAColor,
    ShapeType,
    ToolMode,
)
from kaido_studio.drawing.canvas import DrawingScene
from kaido_studio.shapes.manipulator import create_preset_shape
from kaido_studio.tracking.hand_tracker import HandTracker, RawHandDetection
from kaido_studio.transform import TwoHandTransformController
from kaido_studio.ui.main_window import MainWindow
from tests.test_core_config_camera_tracking import _make_hand_landmarks


class _DualScriptLandmarker:
    def __init__(self) -> None:
        self.detections: list[RawHandDetection] = []

    def set_max_hands(self, _n: int) -> None:
        pass

    def detect(self, _rgb: np.ndarray) -> list[RawHandDetection]:
        return list(self.detections)

    def close(self) -> None:
        pass


def _hand_at(
    side: str,
    x: float,
    y: float,
    *,
    extended: tuple[bool, bool, bool, bool, bool] = (False, False, False, False, False),
    pinch: bool = True,
    timestamp: float = 1.0,
) -> tuple[RawHandDetection, HandLandmark]:
    base = _make_hand_landmarks(extended=extended, pinch_thumb_index=pinch)
    cur = base[4].as_point(timestamp).lerp(base[8].as_point(timestamp), 0.5)
    dx = x - cur.x
    dy = y - cur.y
    shifted = [HandLandmark(lm.id, lm.x + dx, lm.y + dy, lm.z) for lm in base]
    raw = RawHandDetection(side, 0.96, shifted)
    return raw, shifted[8]


def _controller_step(
    ctrl: TwoHandTransformController,
    scene: DrawingScene,
    obj: GeometricShape | FreehandStroke | None,
    left_xy: tuple[float, float] | None,
    right_xy: tuple[float, float] | None,
    *,
    left_gesture: GestureType = GestureType.PINCH_DRAG,
    right_gesture: GestureType = GestureType.PINCH_DRAG,
    mode_active: bool = True,
    aspect_ratio: float = 16.0 / 9.0,
    ts: float = 1.0,
) -> None:
    l_hand = None
    r_hand = None
    l_dec = GestureDecision(hand_role=HandRole.SECONDARY, hand_side="Left")
    r_dec = GestureDecision(hand_role=HandRole.PRIMARY, hand_side="Right")

    if left_xy is not None:
        raw_l, _ = _hand_at(
            "Left",
            left_xy[0],
            left_xy[1],
            extended=(False, left_gesture == GestureType.DRAW, False, False, True),
            pinch=(left_gesture == GestureType.PINCH_DRAG),
            timestamp=ts,
        )
        l_hand = HandTracker.build_tracked_hand(raw_l, ts)
        l_hand.role = HandRole.SECONDARY
        l_dec = GestureDecision(
            gesture=left_gesture,
            raw_gesture=left_gesture,
            cursor=Point2D(left_xy[0], left_xy[1], ts),
            hand=l_hand,
            hand_side="Left",
            hand_role=HandRole.SECONDARY,
        )

    if right_xy is not None:
        raw_r, _ = _hand_at(
            "Right",
            right_xy[0],
            right_xy[1],
            extended=(False, right_gesture == GestureType.DRAW, False, False, True),
            pinch=(right_gesture == GestureType.PINCH_DRAG),
            timestamp=ts,
        )
        r_hand = HandTracker.build_tracked_hand(raw_r, ts)
        r_hand.role = HandRole.PRIMARY
        r_dec = GestureDecision(
            gesture=right_gesture,
            raw_gesture=right_gesture,
            cursor=Point2D(right_xy[0], right_xy[1], ts),
            hand=r_hand,
            hand_side="Right",
            hand_role=HandRole.PRIMARY,
        )

    assign = HandAssignment(
        right_hand=r_hand,
        left_hand=l_hand,
        primary_hand=r_hand,
        secondary_hand=l_hand,
    )
    ctrl.update(
        mode_active=mode_active,
        scene=scene,
        selected_obj=obj,
        assignment=assign,
        primary_decision=r_dec,
        secondary_decision=l_dec,
        aspect_ratio=aspect_ratio,
    )


def _sample_scene_rect() -> tuple[DrawingScene, GeometricShape]:
    scene = DrawingScene()
    style = DrawingStyle(color=RGBAColor(56, 189, 248, 255), thickness=6, opacity=0.9)
    rect = GeometricShape(
        shape_type=ShapeType.RECTANGLE,
        center=Point2D(0.5, 0.5),
        width=0.18,
        height=0.14,
        rotation_deg=0.0,
        style=style,
        selected=True,
    )
    scene.objects.append(rect)
    return scene, rect


@pytest.fixture(scope="module")
def qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication(sys.argv)
    return app


def test_translation_preserves_size_and_rotation() -> None:
    scene, rect = _sample_scene_rect()
    ctrl = TwoHandTransformController(smooth_anchors=False)
    orig_w, orig_h, orig_rot = rect.width, rect.height, rect.rotation_deg

    # Capture initial reference at midpoint (0.5, 0.5)
    _controller_step(ctrl, scene, rect, (0.35, 0.5), (0.65, 0.5), ts=1.0)
    # Translate both hands equally by (+0.12, -0.10)
    _controller_step(ctrl, scene, rect, (0.47, 0.40), (0.77, 0.40), ts=1.033)

    cur = scene.objects[0]
    assert isinstance(cur, GeometricShape)
    assert abs(cur.center.x - 0.62) < 1e-5
    assert abs(cur.center.y - 0.40) < 1e-5
    assert abs(cur.width - orig_w) < 1e-6
    assert abs(cur.height - orig_h) < 1e-6
    assert abs(cur.rotation_deg - orig_rot) < 1e-4


def test_scaling_up_down_aspect_preservation_and_limits() -> None:
    scene, rect = _sample_scene_rect()
    ctrl = TwoHandTransformController(smooth_anchors=False, min_scale=0.25, max_scale=3.0)
    init_ratio = rect.width / rect.height

    # Start with hand separation 0.20 (0.40 to 0.60)
    _controller_step(ctrl, scene, rect, (0.40, 0.50), (0.60, 0.50), ts=1.0)

    # Double distance -> 2.0x scale preserving aspect ratio
    _controller_step(ctrl, scene, rect, (0.30, 0.50), (0.70, 0.50), ts=1.033)
    up = scene.objects[0]
    assert isinstance(up, GeometricShape)
    assert abs(up.width / 0.18 - 2.0) < 1e-4
    assert abs((up.width / up.height) - init_ratio) < 1e-5

    # Halve initial distance -> 0.5x scale
    _controller_step(ctrl, scene, rect, (0.45, 0.50), (0.55, 0.50), ts=1.066)
    down = scene.objects[0]
    assert isinstance(down, GeometricShape)
    assert abs(down.width / 0.18 - 0.5) < 1e-4
    assert abs((down.width / down.height) - init_ratio) < 1e-5

    # Extreme stretch capped at max_scale=3.0
    _controller_step(ctrl, scene, rect, (0.05, 0.50), (0.95, 0.50), ts=1.10)
    clamped_max = scene.objects[0]
    assert isinstance(clamped_max, GeometricShape)
    assert abs(clamped_max.width / 0.18 - 3.0) < 1e-4

    # Extreme squeeze capped at min_scale=0.25
    _controller_step(ctrl, scene, rect, (0.495, 0.50), (0.505, 0.50), ts=1.133)
    clamped_min = scene.objects[0]
    assert isinstance(clamped_min, GeometricShape)
    assert abs(clamped_min.width / 0.18 - 0.25) < 1e-4


def test_rotation_cw_ccw_and_180_wrapping_no_jumps() -> None:
    scene, rect = _sample_scene_rect()
    ctrl = TwoHandTransformController(smooth_anchors=False)
    ar = 16.0 / 9.0

    # Place left & right horizontally separated around (0.5, 0.5), isotropic radius = 0.20
    def _pair_at_angle(deg: float) -> tuple[tuple[float, float], tuple[float, float]]:
        rad = math.radians(deg)
        dx = (0.20 / ar) * math.cos(rad)
        dy = 0.20 * math.sin(rad)
        return (0.5 - dx, 0.5 - dy), (0.5 + dx, 0.5 + dy)

    # Start at +170 deg (near +/-180 seam!)
    l0, r0 = _pair_at_angle(170.0)
    _controller_step(ctrl, scene, rect, l0, r0, aspect_ratio=ar, ts=1.0)

    # Rotate +20 deg clockwise across the +180/-180 wrap -> raw atan2 is -170 deg
    l1, r1 = _pair_at_angle(-170.0)
    _controller_step(ctrl, scene, rect, l1, r1, aspect_ratio=ar, ts=1.033)
    assert abs(ctrl.state.rotation_delta_deg - 20.0) < 1e-3
    assert abs(scene.objects[0].rotation_deg - 20.0) < 1e-3

    # Rotate counterclockwise -35 deg back across the boundary -> raw atan2 is +155 deg
    l2, r2 = _pair_at_angle(155.0)
    _controller_step(ctrl, scene, rect, l2, r2, aspect_ratio=ar, ts=1.066)
    assert abs(ctrl.state.rotation_delta_deg - (-15.0)) < 1e-3
    assert abs(scene.objects[0].rotation_deg - 345.0) < 1e-3

    # Hands crossing too close (< _MIN_HAND_DISTANCE_ISO) must hold angle without jump
    _controller_step(ctrl, scene, rect, (0.495, 0.50), (0.505, 0.50), aspect_ratio=ar, ts=1.10)
    assert abs(ctrl.state.rotation_delta_deg - (-15.0)) < 1e-3


def test_combined_transforms_and_all_object_types() -> None:
    ar = 16.0 / 9.0
    style = DrawingStyle(color=RGBAColor(236, 72, 153, 255), thickness=8, opacity=0.75, glow=True)

    objects: list[GeometricShape | FreehandStroke] = [
        FreehandStroke(
            points=[Point2D(0.35, 0.45), Point2D(0.45, 0.50), Point2D(0.55, 0.48)],
            style=deepcopy(style),
            selected=True,
        ),
        create_preset_shape(ShapeType.LINE, Point2D(0.5, 0.5), 0.25, deepcopy(style), ar),
        create_preset_shape(ShapeType.CIRCLE, Point2D(0.5, 0.5), 0.24, deepcopy(style), ar),
        create_preset_shape(ShapeType.SQUARE, Point2D(0.5, 0.5), 0.22, deepcopy(style), ar),
        create_preset_shape(ShapeType.RECTANGLE, Point2D(0.5, 0.5), 0.22, deepcopy(style), ar),
        create_preset_shape(ShapeType.TRIANGLE, Point2D(0.5, 0.5), 0.24, deepcopy(style), ar),
        GeometricShape(
            shape_type=ShapeType.POLYGON,
            center=Point2D(0.5, 0.5),
            width=0.20,
            height=0.20,
            vertices=[
                Point2D(0.5, 0.4),
                Point2D(0.58, 0.47),
                Point2D(0.55, 0.58),
                Point2D(0.45, 0.58),
                Point2D(0.42, 0.47),
            ],
            style=deepcopy(style),
            selected=True,
        ),
    ]

    for idx, obj in enumerate(objects):
        obj.selected = True
        scene = DrawingScene()
        scene.objects.append(obj)
        orig_id = obj.id
        ctrl = TwoHandTransformController(smooth_anchors=False)

        # Capture ref: L=(0.40, 0.50), R=(0.60, 0.50)
        _controller_step(ctrl, scene, obj, (0.40, 0.50), (0.60, 0.50), aspect_ratio=ar, ts=1.0)
        # Simultaneous Translation (+0.1, +0.05), Scale (~1.5x), Rotation (+45 deg)
        rad = math.radians(45.0)
        half_iso = 0.5 * (0.20 * ar) * 1.5
        dx = (half_iso / ar) * math.cos(rad)
        dy = half_iso * math.sin(rad)
        _controller_step(
            ctrl,
            scene,
            obj,
            (0.60 - dx, 0.55 - dy),
            (0.60 + dx, 0.55 + dy),
            aspect_ratio=ar,
            ts=1.05,
        )

        transformed = scene.objects[0]
        assert transformed.id == orig_id
        assert transformed.style.color == style.color
        assert transformed.style.thickness == style.thickness
        assert transformed.style.glow == style.glow
        assert abs(transformed.rotation_deg - 45.0) < 1.5, f"type idx={idx} rotation failed"
        assert ctrl.state.scale_factor > 1.4
        assert abs(ctrl.state.translation[0] - 0.1) < 1e-4
        assert abs(ctrl.state.translation[1] - 0.05) < 1e-4

    # Unsupported object safely rejected without crash
    assert TwoHandTransformController.is_transformable({"bad": "obj"}) is False


def test_interaction_safety_hand_loss_recovery_and_undo_redo(tmp_path: Path) -> None:
    cfg = SettingsManager(tmp_path / "safety_settings.json")
    cam = CameraManager(source=SyntheticFrameSource(640, 360), width=640, height=360)
    cam.open()
    spy = _DualScriptLandmarker()
    tracker = HandTracker(landmarker=spy, max_hands=2)
    engine = StudioEngine(settings_manager=cfg, camera_manager=cam, hand_tracker=tracker)
    engine.settings.gestures.stabilization_frames = 2
    engine.gesture_coordinator.update_settings(engine.settings.gestures)
    blank = np.zeros((360, 640, 3), dtype=np.uint8)

    # 1. Transform Mode MUST NOT start when no object is selected
    assert engine.set_tool(ToolMode.TRANSFORM) is False
    assert engine.active_tool != ToolMode.TRANSFORM

    # Add and select a square, keep a second background shape to verify Z-order preserved
    style = DrawingStyle(color=RGBAColor(56, 189, 248, 255), thickness=6)
    bg_shape = create_preset_shape(ShapeType.CIRCLE, Point2D(0.2, 0.2), 0.15, style)
    target = create_preset_shape(ShapeType.SQUARE, Point2D(0.5, 0.5), 0.22, style)
    engine.scene.add_object(bg_shape)
    engine.scene.add_object(target)
    engine.shape_manipulator.select_object(engine.scene, target.id)
    orig_snapshot = deepcopy(target)

    # Enter Transform Mode safely
    assert engine.set_tool(ToolMode.TRANSFORM) is True
    assert engine.active_tool == ToolMode.TRANSFORM

    # 2. Drawing gesture / Open Palm with both hands MUST NOT activate transform
    raw_l_draw, _ = _hand_at(
        "Left", 0.35, 0.5, extended=(False, True, False, False, False), pinch=False
    )
    raw_r_draw, _ = _hand_at(
        "Right", 0.65, 0.5, extended=(False, True, False, False, False), pinch=False
    )
    spy.detections = [raw_l_draw, raw_r_draw]
    for i in range(3):
        engine.process_frame(blank, timestamp=1.0 + i * 0.033)
    assert engine.transform_controller.state.transforming is False
    assert engine.scene.objects[1].center.distance_to(orig_snapshot.center) < 1e-6

    # 3. Engage intentional dual-pinch & transform over 5 frames (translation + scale)
    for step in range(5):
        span = 0.15 + step * 0.03
        cx = 0.5 + step * 0.02
        rl, _ = _hand_at("Left", cx - span, 0.5, pinch=True)
        rr, _ = _hand_at("Right", cx + span, 0.5, pinch=True)
        spy.detections = [rl, rr]
        engine.process_frame(blank, timestamp=2.0 + step * 0.033)

    assert engine.transform_controller.state.transforming is True
    moved_x = engine.scene.objects[1].center.x
    assert moved_x > 0.53
    assert engine.scene.objects[1].width > orig_snapshot.width

    # 4. Sudden Left-hand disappearance must pause cleanly without jumping object
    rr_only, _ = _hand_at("Right", 0.90, 0.20, pinch=True)
    spy.detections = [rr_only]
    engine.process_frame(blank, timestamp=2.3)
    assert engine.transform_controller.state.transforming is False
    assert engine.transform_controller.state.paused is True
    assert abs(engine.scene.objects[1].center.x - moved_x) < 1e-6  # No jump from single hand move!

    # Wait a beat & verify ONE logical Undo step was created by the ended transform segment!
    assert engine.undo() is True
    assert abs(engine.scene.objects[1].center.x - orig_snapshot.center.x) < 1e-5
    assert abs(engine.scene.objects[1].width - orig_snapshot.width) < 1e-5
    assert engine.redo() is True
    assert abs(engine.scene.objects[1].center.x - moved_x) < 1e-5

    # 5. Tracking recovery at a brand-new position captures fresh reference without jump
    pos_before_recover = engine.scene.objects[1].center.x
    rl_new, _ = _hand_at("Left", 0.20, 0.70, pinch=True)
    rr_new, _ = _hand_at("Right", 0.40, 0.70, pinch=True)
    spy.detections = [rl_new, rr_new]
    for i in range(2):
        engine.process_frame(blank, timestamp=3.0 + i * 0.033)
    assert engine.transform_controller.state.transforming is True
    # Must NOT jump to midpoint (0.30, 0.70) on first lock frame!
    assert abs(engine.scene.objects[1].center.x - pos_before_recover) < 0.01

    # 6. Cancelling active transform reverts cleanly without adding another undo step!
    undo_depth_before_cancel = len(engine.scene._undo_stack)
    rl_mv, _ = _hand_at("Left", 0.35, 0.70, pinch=True)
    rr_mv, _ = _hand_at("Right", 0.55, 0.70, pinch=True)
    spy.detections = [rl_mv, rr_mv]
    engine.process_frame(blank, timestamp=3.1)
    assert engine.scene.objects[1].center.x > pos_before_recover + 0.05
    assert engine.cancel_transform() is True
    assert abs(engine.scene.objects[1].center.x - pos_before_recover) < 1e-5
    assert len(engine.scene._undo_stack) == undo_depth_before_cancel

    # 7. Exiting Transform Mode restores normal drawing without corruption
    assert engine.set_tool(ToolMode.DRAW) is True
    assert engine.active_tool == ToolMode.DRAW
    assert engine.transform_controller.state.mode_active is False
    engine.shutdown()


def test_ui_transform_separation_and_dark_studio_compatibility(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
) -> None:
    cfg = SettingsManager(tmp_path / "ui_transform.json")
    cam = CameraManager(source=SyntheticFrameSource(640, 360), width=640, height=360)
    cam.open()
    spy = _DualScriptLandmarker()
    tracker = HandTracker(landmarker=spy, max_hands=2)
    engine = StudioEngine(settings_manager=cfg, camera_manager=cam, hand_tracker=tracker)
    win = MainWindow(engine=engine, start_camera_worker=False)
    try:
        win.show()
        QtTest.QTest.qWait(40)

        # Clicking Transform button with nothing selected is refused safely
        win.floating_toolbar._tool_buttons[ToolMode.TRANSFORM].click()
        assert win.engine.active_tool == ToolMode.DRAW

        # Place a triangle, leave selected via Select Mode, then enter Transform Mode
        win.side_panel._stamp_shape(ShapeType.TRIANGLE)
        assert win.engine.active_tool == ToolMode.SELECT
        win.floating_toolbar._tool_buttons[ToolMode.TRANSFORM].click()
        assert win.engine.active_tool == ToolMode.TRANSFORM
        assert win.side_panel.enter_transform_btn.isChecked() is True

        # Switch to Dark Tracking Studio while transforming & render overlay
        win.floating_toolbar.dark_studio_btn.click()
        assert win.engine.dark_studio_enabled is True
        frame_dark = np.full((360, 640, 3), 240, dtype=np.uint8)
        rl0, _ = _hand_at("Left", 0.35, 0.50, pinch=True)
        rr0, _ = _hand_at("Right", 0.65, 0.50, pinch=True)
        spy.detections = [rl0, rr0]
        for k in range(3):
            out, metrics, dec = engine.process_frame(frame_dark, timestamp=4.0 + k * 0.033)

        rl1, _ = _hand_at("Left", 0.32, 0.46, pinch=True)
        rr1, _ = _hand_at("Right", 0.72, 0.56, pinch=True)
        spy.detections = [rl1, rr1]
        out, metrics, dec = engine.process_frame(frame_dark, timestamp=4.15)
        win._on_frame_ready(out, metrics, dec)

        assert metrics.dark_studio_active is True
        assert metrics.transform_mode_active is True
        assert metrics.transform_gesture_active is True
        assert "Transform" in win.canvas_view.hud_label.text()
        assert int(out[0:25, 0:25].max()) == 0  # Pure black background preserved in Dark Studio!
    finally:
        win.close()
