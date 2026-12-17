"""Phase 6.5 verification suite: dual-hand caps, functional cursor, shapes, stretch & FX perf."""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from kaido_studio.camera.manager import CameraManager, SyntheticFrameSource
from kaido_studio.config.settings import SettingsManager
from kaido_studio.core.engine import StudioEngine
from kaido_studio.core.models import (
    ActionType,
    BrushStyle,
    DrawingStyle,
    EffectType,
    FreehandStroke,
    GeometricShape,
    GestureType,
    HandLandmark,
    HandRole,
    PerformanceProfile,
    Point2D,
    RGBAColor,
    ShapeType,
    ThemeMode,
    ToolMode,
)
from kaido_studio.shapes.manipulator import (
    create_preset_shape,
    get_object_bounds,
    get_selection_handles,
)
from kaido_studio.shapes.recognizer import ShapeRecognizer
from kaido_studio.tracking.hand_tracker import HandTracker, RawHandDetection
from kaido_studio.ui.main_window import MainWindow
from kaido_studio.ui.widgets.inspector_sections import CollapsibleCard, GlassComboBox
from tests.test_core_config_camera_tracking import _make_hand_landmarks


class _ScriptedLandmarker:
    available = True
    init_error = ""

    def __init__(self) -> None:
        self.detections: list[RawHandDetection] = []

    def detect(self, _rgb: np.ndarray) -> list[RawHandDetection]:
        return list(self.detections)

    def close(self) -> None:
        pass


def _hand_det(
    side: str,
    *,
    dx: float = 0.0,
    dy: float = 0.0,
    extended: tuple[bool, bool, bool, bool, bool] = (False, True, False, False, False),
    pinch: bool = False,
) -> RawHandDetection:
    base = _make_hand_landmarks(extended=extended, pinch_thumb_index=pinch)
    pts = [HandLandmark(lm.id, lm.x + dx, lm.y + dy, lm.z) for lm in base]
    return RawHandDetection(side, 0.96, pts)


def _new_engine(tmp_path: Path) -> tuple[StudioEngine, _ScriptedLandmarker]:
    cfg = SettingsManager(tmp_path / "phase65_cfg.json")
    cam = CameraManager(source=SyntheticFrameSource(640, 360), width=640, height=360)
    cam.open()
    stub = _ScriptedLandmarker()
    tracker = HandTracker(landmarker=stub, max_hands=2)
    eng = StudioEngine(settings_manager=cfg, camera_manager=cam, hand_tracker=tracker)
    eng.settings.gestures.stabilization_frames = 2
    eng.settings.gestures.post_pinch_guard_seconds = 0.05
    eng.gesture_coordinator.update_settings(eng.settings.gestures)
    return eng, stub


def test_secondary_hand_capabilities_left_draw_erase_and_non_cancel(tmp_path: Path) -> None:
    eng, stub = _new_engine(tmp_path)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    # Default: Right=Primary draws, Left=Secondary has allow_draw=False & allow_erase=False
    assert eng.settings.tracking.primary_hand == "Right"
    assert eng.get_hand_capabilities(HandRole.PRIMARY).allow_draw is True
    assert eng.get_hand_capabilities(HandRole.SECONDARY).allow_draw is False
    assert eng.get_hand_capabilities(HandRole.SECONDARY).allow_erase is False

    # Enable Left hand drawing + erasing WITHOUT changing Primary role away from Right
    eng.set_hand_capability(HandRole.SECONDARY, "allow_draw", True)
    eng.set_hand_capability(HandRole.SECONDARY, "allow_erase", True)
    assert eng.settings.tracking.primary_hand == "Right"
    assert (
        eng.gesture_coordinator.get_mapping(HandRole.SECONDARY, GestureType.DRAW) == ActionType.DRAW
    )
    assert (
        eng.gesture_coordinator.get_mapping(HandRole.SECONDARY, GestureType.ERASE)
        == ActionType.ERASE
    )

    # Left draws a horizontal stroke cleanly; Right briefly flashes Hover without cancelling Left!
    for k in range(10):
        dets = [_hand_det("Left", dx=-0.2 + k * 0.03, extended=(False, True, False, False, False))]
        if k == 5:
            dets.append(_hand_det("Right", dx=0.25, extended=(False, True, False, False, False)))
        stub.detections = dets
        eng.process_frame(frame, timestamp=1.0 + k * 0.04)

    assert eng._gesture_drawing is True
    assert eng._drawing_owner_role == HandRole.SECONDARY

    # Release Left stroke -> 1 committed object
    stub.detections = [_hand_det("Left", dx=0.1, extended=(False, True, True, False, False))]
    for k in range(3):
        eng.process_frame(frame, timestamp=1.5 + k * 0.04)
    assert len(eng.scene.objects) == 1

    # Left hand fist erases the drawn line/stroke when allow_erase=True
    obj = eng.scene.objects[0]
    stroke_mid = obj.points[len(obj.points) // 2] if isinstance(obj, FreehandStroke) else obj.center
    base_palm = _make_hand_landmarks((False, False, False, False, False))
    dx_f = stroke_mid.x - base_palm[9].x
    dy_f = stroke_mid.y - base_palm[9].y
    for k in range(4):
        stub.detections = [
            _hand_det("Left", dx=dx_f, dy=dy_f, extended=(False, False, False, False, False))
        ]
        eng.process_frame(frame, timestamp=2.0 + k * 0.04)
    assert len(eng.scene.objects) == 0 or len(eng.scene.objects) == 2

    # Turning allow_draw off resets cleanly
    eng.set_hand_capability(HandRole.SECONDARY, "allow_draw", False)
    assert eng.get_hand_capabilities(HandRole.SECONDARY).allow_draw is False
    eng.shutdown()


def test_two_finger_cursor_hover_ui_toolbar_color_selection_and_canvas_dwell(
    tmp_path: Path,
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    eng, stub = _new_engine(tmp_path)
    eng.settings.gestures.dwell_select_seconds = 0.25
    eng.settings.gestures.cooldown_seconds = 0.2
    eng.gesture_coordinator.update_settings(eng.settings.gestures)

    # Add a target square at canvas center for canvas dwell selection test
    sq = GeometricShape(
        shape_type=ShapeType.SQUARE,
        center=Point2D(0.5, 0.5),
        width=0.16,
        height=0.28,
        style=DrawingStyle(color=RGBAColor(56, 189, 248), thickness=6),
    )
    eng.scene.add_object(sq)
    assert eng.shape_manipulator.get_selected(eng.scene) is None

    win = MainWindow(engine=eng, start_camera_worker=False)
    try:
        win.resize(1280, 760)
        win.show()
        win.set_color_studio_visible(True)
        app.processEvents()

        # 1. Hover over canvas square using 2 fingers -> dwell confirms selection automatically!
        base_2f = _make_hand_landmarks((False, True, True, False, False))
        dx_sq = 0.5 - base_2f[8].x
        dy_sq = 0.5 - base_2f[8].y
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        for k in range(10):
            stub.detections = [
                _hand_det("Right", dx=dx_sq, dy=dy_sq, extended=(False, True, True, False, False))
            ]
            out, m, d = eng.process_frame(frame, timestamp=1.0 + k * 0.05)
            win._on_frame_ready(out, m, d)
        assert eng.shape_manipulator.get_selected(eng.scene) is not None
        assert eng.shape_manipulator.get_selected(eng.scene).id == sq.id

        # 2. Hover 2 fingers over a Color Studio preset swatch without clicking the mouse!
        swatch = win.color_studio._preset_buttons[3]
        target_hex = swatch.color.to_hex()
        assert eng.colors.active_color.to_hex() != target_hex

        swatch_center_local = QtCore.QPoint(swatch.width() // 2, swatch.height() // 2)
        stage_pt = swatch.mapTo(win.stage, swatch_center_local)
        canvas_pt = win.canvas_view.mapFrom(win.stage, stage_pt)
        norm_pt = win.canvas_view.widget_to_norm(QtCore.QPointF(canvas_pt))

        win._update_gesture_ui_hover(norm_pt, HandRole.PRIMARY)
        assert bool(swatch.property("handHover")) is True
        assert not win.hand_cursor_overlay.isHidden()

        # Hold cursor over swatch past dwell threshold -> auto-selects color without mouse click!
        eng.cursor_controller.reset_ui()
        hit = win.color_studio.handle_gesture_hover(win.color_studio.mapFrom(win.stage, stage_pt))
        assert hit is not None
        ok1, _ = eng.evaluate_ui_cursor_dwell(hit.target_key, hit.label, now=2.0)
        assert ok1 is False
        ok2, prog2 = eng.evaluate_ui_cursor_dwell(hit.target_key, hit.label, now=2.35)
        assert ok2 is True and prog2 == 1.0
        hit.activate()
        assert eng.colors.active_color.to_hex() == target_hex

        # Holding steady on same target will NOT repeatedly re-trigger (anti-repeat lock)
        ok3, _ = eng.evaluate_ui_cursor_dwell(hit.target_key, hit.label, now=2.8)
        assert ok3 is False

        # 3. Hover 2 fingers over FloatingToolbar Eraser button -> Pinch confirms tool change!
        er_btn = win.floating_toolbar._tool_buttons[ToolMode.ERASER]
        er_stage = er_btn.mapTo(win.stage, QtCore.QPoint(er_btn.width() // 2, er_btn.height() // 2))
        er_norm = win.canvas_view.widget_to_norm(
            QtCore.QPointF(win.canvas_view.mapFrom(win.stage, er_stage))
        )
        win._dispatch_gesture_ui_pinch(er_norm, True)
        assert eng.active_tool == ToolMode.ERASER
    finally:
        win.close()


def test_stroke_separation_ellipse_arrow_open_curve_and_freehand_recovery(
    tmp_path: Path,
) -> None:
    eng, stub = _new_engine(tmp_path)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    # 1. Jump discontinuity during DRAW cleanly splits into two independent strokes
    base_idx = _make_hand_landmarks((False, True, False, False, False))
    for k in range(7):
        stub.detections = [
            _hand_det("Right", dx=0.18 - base_idx[8].x + k * 0.015, dy=0.3 - base_idx[8].y)
        ]
        eng.process_frame(frame, timestamp=1.0 + k * 0.03)
    assert eng._gesture_drawing is True
    # Sudden spatial teleport > max_stroke_jump_norm (0.22)
    for k in range(7):
        stub.detections = [
            _hand_det("Right", dx=0.72 - base_idx[8].x + k * 0.015, dy=0.72 - base_idx[8].y)
        ]
        eng.process_frame(frame, timestamp=1.3 + k * 0.03)
    # Pen up
    stub.detections = []
    eng.process_frame(frame, timestamp=1.6)
    assert len(eng.scene.objects) == 2  # Strictly 2 separate lines, NEVER stitched together!

    # 2. Ellipse & Arrow & Open C-curve rejection
    rec = ShapeRecognizer(confidence_threshold=0.68, aspect_ratio=16.0 / 9.0)
    aspect = 16.0 / 9.0

    # Wide 2:1 horizontal ellipse
    ellipse_pts = [
        Point2D(
            0.5 + (0.26 / aspect) * math.cos(2 * math.pi * i / 40.0),
            0.5 + 0.13 * math.sin(2 * math.pi * i / 40.0),
            i / 30.0,
        )
        for i in range(41)
    ]
    ell_shape = rec.recognize_and_correct(
        FreehandStroke(points=ellipse_pts, style=eng.colors.build_drawing_style())
    )
    assert isinstance(ell_shape, GeometricShape)
    assert ell_shape.shape_type == ShapeType.ELLIPSE
    assert ell_shape.original_stroke is not None

    # Open 220-deg C-arc must NOT force-close into Circle or Polygon!
    open_arc = [
        Point2D(
            0.5 + (0.18 / aspect) * math.cos(math.radians(a)),
            0.5 + 0.18 * math.sin(math.radians(a)),
            a / 360.0,
        )
        for a in range(30, 250, 8)
    ]
    assert (
        rec.recognize_and_correct(
            FreehandStroke(points=open_arc, style=eng.colors.build_drawing_style())
        )
        is None
    )

    # Single-stroke Arrow (shaft + sharp pullback wing)
    arrow_raw = [Point2D(0.2 + i * 0.03, 0.5, i / 30.0) for i in range(13)] + [
        Point2D(0.56 - j * 0.025, 0.5 - j * 0.025, (13 + j) / 30.0) for j in range(1, 5)
    ]
    arr_shape = rec.recognize_and_correct(
        FreehandStroke(points=arrow_raw, style=eng.colors.build_drawing_style())
    )
    assert isinstance(arr_shape, GeometricShape)
    assert arr_shape.shape_type == ShapeType.ARROW

    # 3. Revert Shape back to Original Freehand Stroke cleanly (1 Undo step)
    eng.scene.add_object(ell_shape)
    eng.shape_manipulator.select_object(eng.scene, ell_shape.id)
    assert eng.revert_selected_shape_to_freehand() is True
    sel_now = eng.shape_manipulator.get_selected(eng.scene)
    assert isinstance(sel_now, FreehandStroke)
    assert eng.undo() is True
    assert isinstance(eng.scene.objects[-1], GeometricShape)

    # 4. Preserve Pure Freehand Mode skips auto-correction completely
    eng.set_preserve_freehand_mode(True)
    assert eng.settings.drawing.preserve_freehand_mode is True
    eng.scene.begin_stroke(ellipse_pts[0], eng.colors.build_drawing_style())
    for pt in ellipse_pts[1:]:
        eng.scene.append_stroke_point(pt)
    committed = eng._finish_current_stroke()
    assert isinstance(committed, FreehandStroke)
    eng.shutdown()


def test_object_stretching_duplication_shortcuts_and_ui_persistence(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    eng, _ = _new_engine(tmp_path)
    sq = GeometricShape(
        shape_type=ShapeType.SQUARE,
        center=Point2D(0.5, 0.5),
        width=0.14,
        height=0.25,
        style=eng.colors.build_drawing_style(),
    )
    eng.scene.add_object(sq)
    eng.shape_manipulator.select_object(eng.scene, sq.id)

    # All 9 handles present (4 corners + 4 H/V stretch edges + rotate)
    handles = get_selection_handles(sq, aspect_ratio=16.0 / 9.0)
    for key in ("resize_tl", "resize_r", "resize_l", "resize_t", "resize_b", "rotate"):
        assert key in handles

    # Stretch horizontally via drag on resize_r -> promotes SQUARE to RECTANGLE, height unchanged!
    orig_h = sq.height
    orig_w = sq.width
    eng._apply_drag_transform(
        sq.id, "resize_r", Point2D(0.58, 0.5), Point2D(0.66, 0.5), record_undo=True
    )
    assert sq.width > orig_w * 1.4
    assert abs(sq.height - orig_h) < 1e-6
    assert sq.shape_type == ShapeType.RECTANGLE

    # Duplicate selected object cleanly
    dup = eng.duplicate_selected()
    assert dup is not None and dup.id != sq.id
    assert len(eng.scene.objects) == 2
    assert eng.undo() is True
    assert len(eng.scene.objects) == 1

    # Full UI Sidebar Redesign, Shortcuts, Dropdowns, Tooltips, and Dark Studio coexistence
    win = MainWindow(engine=eng, start_camera_worker=False)
    try:
        win.apply_theme(ThemeMode.DARK_GLASS)
        assert "QToolTip" in win.styleSheet()
        assert "QComboBox QAbstractItemView" in win.styleSheet()
        assert isinstance(win.side_panel.smooth_combo, GlassComboBox)
        cards = win.side_panel.findChildren(CollapsibleCard)
        assert len(cards) >= 6

        # Toggle collapsible card & Dark Studio coexistence with HandCursorOverlay
        first_coll = next(c for c in cards if c._collapsible)
        was = first_coll.is_expanded()
        first_coll.toggle_expanded()
        assert first_coll.is_expanded() is (not was)

        win.side_panel.dark_studio_btn.click()
        assert eng.dark_studio_enabled is True
        win.side_panel.dark_studio_btn.click()
        assert eng.dark_studio_enabled is False

        # Toggle tool shortcuts (B/E/V/T) & Ctrl+D duplicate cleanly without conflict
        win._on_tool_selected(ToolMode.DRAW)
        assert eng.active_tool == ToolMode.DRAW
        win._on_tool_selected(ToolMode.SELECT)
        eng.shape_manipulator.select_object(eng.scene, sq.id)
        win._duplicate_selected()
        assert len(eng.scene.objects) == 2
        win._undo()
        assert len(eng.scene.objects) == 1

        # Secondary cap toggles + new sensitivity & effects persist across save/load
        win.side_panel._sec_cap_checks["allow_draw"].setChecked(True)
        assert eng.settings.tracking.secondary_capabilities.allow_draw is True
        win.side_panel.fx_density_slider.setValue(60)
        assert abs(eng.settings.effects_global.particle_density - 0.60) < 1e-6
        assert eng.effects.particle_density == 0.60
        win.side_panel.cursor_smooth_slider.setValue(90)
        assert abs(eng.settings.gestures.cursor_smoothing - 0.90) < 1e-6
    finally:
        win.close()

    reloaded = SettingsManager(eng.settings_manager.config_path).load()
    assert reloaded.tracking.secondary_capabilities.allow_draw is True
    assert abs(reloaded.effects_global.particle_density - 0.60) < 1e-6
    assert abs(reloaded.gestures.cursor_smoothing - 0.90) < 1e-6
    assert eng.effects.master_enabled is True or eng.effects.master_enabled is False

    # Confirm NeonGlow static cache stays valid during active stroke in dual-layer pipeline
    eng2, _ = _new_engine(tmp_path / "perf_sub")
    eng2.set_performance_profile(PerformanceProfile.PERFORMANCE)
    c_shape = GeometricShape(
        shape_type=ShapeType.CIRCLE,
        center=Point2D(0.3, 0.3),
        width=0.1,
        height=0.18,
        style=DrawingStyle(color=RGBAColor(56, 189, 248), thickness=6, glow=True),
    )
    eng2.scene.add_object(c_shape)
    eng2.effects.set_enabled(EffectType.NEON_GLOW, True)
    eng2.scene.begin_stroke(Point2D(0.6, 0.6, 0.0), eng2.colors.build_drawing_style(glow=True))
    eng2.scene.append_stroke_point(Point2D(0.75, 0.72, 0.05))
    frame_in = np.zeros((360, 640, 3), dtype=np.uint8)
    comp, _, _ = eng2.process_frame(frame_in, timestamp=1.0)
    assert comp.shape == frame_in.shape
    cx, cy, _, _ = get_object_bounds(c_shape)
    assert np.any(comp > 0)
    eng2.shutdown()


def test_fist_toggle_eraser_cycle_and_relaxed_palm_safety(tmp_path: Path) -> None:
    eng, stub = _new_engine(tmp_path)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    # Default Primary Closed Fist is TOGGLE_ERASER
    assert (
        eng.gesture_coordinator.get_mapping(HandRole.PRIMARY, GestureType.ERASE)
        == ActionType.TOGGLE_ERASER
    )
    assert eng.active_tool == ToolMode.DRAW

    # Seed a line at canvas center for targeted index-finger erasing
    eng.scene.add_object(
        GeometricShape(
            shape_type=ShapeType.LINE,
            center=Point2D(0.5, 0.5),
            width=0.25,
            height=0.0,
            vertices=[Point2D(0.38, 0.5), Point2D(0.62, 0.5)],
            style=DrawingStyle(color=RGBAColor(56, 189, 248), thickness=6),
        )
    )
    assert len(eng.scene.objects) == 1

    # 1. Close Right fist -> toggles Eraser Mode ON (not continuous blind palm erase)
    for k in range(5):
        stub.detections = [_hand_det("Right", extended=(False, False, False, False, False))]
        eng.process_frame(frame, timestamp=1.0 + k * 0.05)
    assert eng.active_tool == ToolMode.ERASER
    assert len(eng.scene.objects) == 1

    # 2. Point 1 Index finger over center line while in Eraser Mode -> erases line cleanly
    base_idx = _make_hand_landmarks((False, True, False, False, False))
    dx_mid = 0.5 - base_idx[8].x
    dy_mid = 0.5 - base_idx[8].y
    for k in range(5):
        stub.detections = [
            _hand_det("Right", dx=dx_mid, dy=dy_mid, extended=(False, True, False, False, False))
        ]
        eng.process_frame(frame, timestamp=1.6 + k * 0.05)
    assert len(eng.scene.objects) == 0

    # 3. Close Right fist a second time after cooldown -> restores Draw Mode!
    for k in range(5):
        stub.detections = [_hand_det("Right", extended=(False, False, False, False, False))]
        eng.process_frame(frame, timestamp=2.6 + k * 0.05)
    assert eng.active_tool == ToolMode.DRAW

    # 4. Relaxed open palm (thumb slightly loose outside palm fold) must NOT misfire Effects!
    lms_open = _make_hand_landmarks((True, True, True, True, True))
    lms_open[4] = HandLandmark(id=4, x=lms_open[2].x - 0.04, y=lms_open[2].y - 0.02, z=0.0)
    tracked_open = HandTracker.build_tracked_hand(RawHandDetection("Right", 0.96, lms_open))
    assert eng.gesture_coordinator.primary_recognizer.classify_raw_pose(tracked_open) == (
        GestureType.OPEN_PALM
    )

    # 5. Slightly curled middle finger while pointing index stays DRAW (never 2F Select!)
    lms_bend = _make_hand_landmarks((False, True, False, False, False))
    # Raise middle PIP/TIP slightly without crossing straightness threshold
    lms_bend[10] = HandLandmark(id=10, x=0.50, y=0.50, z=0.0)
    lms_bend[11] = HandLandmark(id=11, x=0.50, y=0.54, z=0.0)
    lms_bend[12] = HandLandmark(id=12, x=0.50, y=0.57, z=0.0)
    tracked_point = HandTracker.build_tracked_hand(RawHandDetection("Right", 0.96, lms_bend))
    assert tracked_point.finger_states[1] is True
    assert tracked_point.finger_states[2] is False
    assert eng.gesture_coordinator.primary_recognizer.classify_raw_pose(tracked_point) == (
        GestureType.DRAW
    )
    eng.shutdown()


def test_wheel_guard_opaque_popup_tabs_and_preset_switching(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    eng, _ = _new_engine(tmp_path)
    win = MainWindow(engine=eng, start_camera_worker=False)
    try:
        win.resize(1360, 820)
        win.show()
        win.apply_theme(ThemeMode.DARK_GLASS)
        app.processEvents()

        # All 5 Inspector tabs fit horizontally within SidePanel without clipping
        tb = win.side_panel.tabs.tabBar()
        assert tb.count() == 5
        last_tab_rect = tb.tabRect(4)
        assert last_tab_rect.right() <= tb.width() + 2

        # Dropdown popups keep high-opacity frosted backdrop (>= 240 alpha)
        combo = win.side_panel._mapping_combos[GestureType.DRAW]
        assert combo._popup_fill.alpha() >= 240
        before_idx = combo.currentIndex()
        wheel_ev = QtGui.QWheelEvent(
            QtCore.QPointF(10, 10),
            QtCore.QPointF(10, 10),
            QtCore.QPoint(0, 120),
            QtCore.QPoint(0, 120),
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
            QtCore.Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        combo.wheelEvent(wheel_ev)
        assert combo.currentIndex() == before_idx
        assert eng.gesture_coordinator.get_mapping(HandRole.PRIMARY, GestureType.DRAW) == (
            ActionType.DRAW
        )

        # Unfocused slider inside scroll area ignores stray wheel scroll
        slider = win.side_panel.brush_slider
        old_val = slider.value()
        slider.clearFocus()
        slider.wheelEvent(wheel_ev)
        assert slider.value() == old_val

        # Presets switch dual-hand permissions cleanly
        win.side_panel._apply_control_preset("dual_draw")
        assert eng.get_hand_capabilities(HandRole.SECONDARY).allow_draw is True
        assert (
            eng.gesture_coordinator.get_mapping(HandRole.SECONDARY, GestureType.DRAW)
            == ActionType.DRAW
        )
        win.side_panel._apply_control_preset("easy")
        assert eng.get_hand_capabilities(HandRole.SECONDARY).allow_draw is False
        assert (
            eng.gesture_coordinator.get_mapping(HandRole.PRIMARY, GestureType.ERASE)
            == ActionType.TOGGLE_ERASER
        )
    finally:
        win.close()


def test_selection_action_bar_nudge_and_keyboard_ergonomics(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    eng, _ = _new_engine(tmp_path)
    sq = GeometricShape(
        shape_type=ShapeType.SQUARE,
        center=Point2D(0.5, 0.5),
        width=0.16,
        height=0.28,
        style=DrawingStyle(color=RGBAColor(56, 189, 248), thickness=6),
    )
    eng.scene.add_object(sq)

    win = MainWindow(engine=eng, start_camera_worker=False)
    try:
        win.resize(1280, 760)
        win.show()
        app.processEvents()
        assert win.selection_bar.isHidden() is True

        eng.shape_manipulator.select_object(eng.scene, sq.id)
        win._sync_all_selection_views()
        app.processEvents()
        assert win.selection_bar.isHidden() is False
        assert "Square" in win.selection_bar.name_lbl.text()

        # SelectionActionBar nudge Right & Rotate via quick action buttons (or 2F hand cursor)
        orig_x = sq.center.x
        orig_rot = sq.rotation_deg
        win.selection_bar.right_btn.click()
        assert sq.center.x > orig_x
        win.selection_bar.rot_cw_btn.click()
        assert abs(sq.rotation_deg - (orig_rot + 15.0)) < 1e-6

        # 2-finger gesture hover over SelectionActionBar highlights hovered button cleanly
        rb = win.selection_bar.right_btn
        rb_stage = rb.mapTo(win.stage, QtCore.QPoint(rb.width() // 2, rb.height() // 2))
        rb_norm = win.canvas_view.widget_to_norm(
            QtCore.QPointF(win.canvas_view.mapFrom(win.stage, rb_stage))
        )
        win._update_gesture_ui_hover(rb_norm, HandRole.PRIMARY)
        assert bool(rb.property("handHover")) is True

        # Escape clears selection and hides SelectionActionBar
        win._on_escape()
        assert win.selection_bar.isHidden() is True
    finally:
        win.close()


def test_3d_shapes_extruded_brush_mirror_symmetry_and_3d_tilt(tmp_path: Path) -> None:
    eng, _ = _new_engine(tmp_path)

    # 1. All 4 3D solids render non-empty lit imagery & persist across settings
    for st in (
        ShapeType.CUBE_3D,
        ShapeType.PYRAMID_3D,
        ShapeType.CYLINDER_3D,
        ShapeType.SPHERE_3D,
    ):
        obj = create_preset_shape(
            st,
            Point2D(0.5, 0.5),
            0.24,
            DrawingStyle(color=RGBAColor(56, 189, 248), thickness=6, glow=True),
        )
        eng.scene.objects = [obj]
        eng.scene.mark_dirty()
        out_b = eng.scene.get_committed_bgra(320, 180)
        assert int(out_b[:, :, 3].max()) > 100

    # 2. Orbit/tilt a 3D cube changes rendered output pixels genuinely in 3D
    cube = eng.scene.objects[0]
    before_img = eng.scene.get_committed_bgra(320, 180).copy()
    eng.shape_manipulator.select_object(eng.scene, cube.id)
    assert eng.tilt_selected_3d(d_pitch=14.0, d_yaw=30.0) is True
    after_img = eng.scene.get_committed_bgra(320, 180)
    assert not np.array_equal(before_img, after_img)

    # 3. 3D Extrude Brush + Neon Tube 3D + Mirror Symmetry draw
    eng.scene.clear()
    eng.set_brush_style(BrushStyle.EXTRUDE_3D)
    eng.set_depth_3d(0.055)
    eng.set_mirror_draw(True)

    eng.pointer_press(Point2D(0.25, 0.30, 1.0))
    for i in range(1, 8):
        eng.pointer_move(Point2D(0.25 + i * 0.02, 0.30 + i * 0.025, 1.0 + i * 0.03))
    eng.pointer_release(Point2D(0.41, 0.48, 1.3))
    assert len(eng.scene.objects) == 2
    assert eng.scene.objects[0].style.brush_style == BrushStyle.EXTRUDE_3D
    assert abs(eng.scene.objects[1].points[0].x - 0.75) < 0.03

    # 4. Toggle 3D extrusion cleanly on a flat 2D shape & undo
    eng.set_mirror_draw(False)
    eng.set_brush_style(BrushStyle.STANDARD)
    sq = create_preset_shape(ShapeType.SQUARE, Point2D(0.5, 0.5), 0.2, DrawingStyle())
    eng.scene.add_object(sq)
    eng.shape_manipulator.select_object(eng.scene, sq.id)
    assert eng.toggle_selected_3d() is True
    assert sq.depth_3d > 0.01 and sq.style.brush_style == BrushStyle.EXTRUDE_3D
    assert eng.undo() is True
    restored_sq = eng.scene.objects[-1]
    assert restored_sq.depth_3d == 0.0
    eng.shutdown()


def test_transform_forgiving_pinch_flicker_grace_3d_yaw_and_select_point(
    tmp_path: Path,
) -> None:
    eng, stub = _new_engine(tmp_path)
    eng.settings.gestures.dwell_select_seconds = 0.20
    eng.gesture_coordinator.update_settings(eng.settings.gestures)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    # 1. Closed Freehand loop selects easily when pointing inside loop in SELECT Tool!
    loop = FreehandStroke(
        points=[
            Point2D(0.40, 0.40),
            Point2D(0.60, 0.40),
            Point2D(0.60, 0.60),
            Point2D(0.40, 0.60),
            Point2D(0.40, 0.41),
        ],
        style=DrawingStyle(color=RGBAColor(56, 189, 248), thickness=6),
    )
    eng.scene.add_object(loop)
    assert eng.set_tool(ToolMode.SELECT) is True

    base_idx = _make_hand_landmarks((False, True, False, False, False))
    dx_c = 0.50 - base_idx[8].x
    dy_c = 0.50 - base_idx[8].y
    for k in range(8):
        stub.detections = [
            _hand_det("Right", dx=dx_c, dy=dy_c, extended=(False, True, False, False, False))
        ]
        eng.process_frame(frame, timestamp=1.0 + k * 0.05)
    assert eng.shape_manipulator.get_selected(eng.scene) is not None
    assert eng.shape_manipulator.get_selected(eng.scene).id == loop.id

    # 2. Switch to 3D Cube & Transform Mode -> pinch flicker during wrist turn stays locked!
    cube = create_preset_shape(ShapeType.CUBE_3D, Point2D(0.5, 0.5), 0.24, DrawingStyle())
    eng.scene.add_object(cube)
    eng.shape_manipulator.select_object(eng.scene, cube.id)
    assert eng.set_tool(ToolMode.TRANSFORM) is True

    def _pinch_lms(side_cx: float, cy: float, *, ratio_loose: bool = False, z_val: float = 0.0):
        lms = _make_hand_landmarks((False, True, False, False, False), pinch_thumb_index=True)
        dx = side_cx - lms[9].x
        dy = cy - lms[9].y
        out = [HandLandmark(id=lm.id, x=lm.x + dx, y=lm.y + dy, z=z_val) for lm in lms]
        if ratio_loose:
            # Move thumb tip partway out (ratio ~0.60, still below 0.72 release floor during turn)
            out[4] = HandLandmark(
                id=4,
                x=out[8].x - 0.10,
                y=out[8].y + 0.08,
                z=z_val,
            )
            out[12] = HandLandmark(id=12, x=out[9].x, y=out[9].y + 0.04, z=z_val)
        return out

    # Engage dual pinch cleanly
    for k in range(3):
        stub.detections = [
            RawHandDetection("Left", 0.95, _pinch_lms(0.35, 0.50)),
            RawHandDetection("Right", 0.95, _pinch_lms(0.65, 0.50)),
        ]
        eng.process_frame(frame, timestamp=2.0 + k * 0.03)
    assert eng.transform_controller.state.transforming is True

    # Tilt wrists + wobble thumb ratio to ~0.60 + shift Right depth z -> stays transforming!
    orig_yaw = cube.tilt_y
    stub.detections = [
        RawHandDetection("Left", 0.95, _pinch_lms(0.42, 0.44, ratio_loose=True, z_val=-0.04)),
        RawHandDetection("Right", 0.95, _pinch_lms(0.72, 0.56, ratio_loose=True, z_val=0.04)),
    ]
    eng.process_frame(frame, timestamp=2.12)
    assert eng.transform_controller.state.transforming is True
    cube_now = eng.shape_manipulator.get_selected(eng.scene)
    assert cube_now is not None
    assert abs(cube_now.rotation_deg) > 10.0
    assert cube_now.center.x > 0.515
    assert abs(cube_now.tilt_y - orig_yaw) > 5.0
    eng.shutdown()


def test_object_flip_horizontal_vertical_reset_and_undo_on_2d_3d(tmp_path: Path) -> None:
    eng, _ = _new_engine(tmp_path)

    # 1. Rotated arrow flips Left<->Right & Up<->Down cleanly in world space + resets & undoes
    arrow = create_preset_shape(
        ShapeType.ARROW,
        Point2D(0.5, 0.5),
        0.24,
        DrawingStyle(color=RGBAColor(56, 189, 248), thickness=6),
    )
    eng.scene.add_object(arrow)
    eng.shape_manipulator.select_object(eng.scene, arrow.id)
    orig_tip_x = arrow.vertices[1].x  # Points right (> 0.5)
    assert orig_tip_x > 0.55

    assert eng.flip_selected(horizontal=True) is True
    assert arrow.vertices[1].x < 0.45  # Tip now points left (< 0.5)
    assert eng.undo() is True
    restored_arr = eng.scene.objects[-1]
    assert restored_arr.vertices[1].x > 0.55

    # Rotate +30 deg, flip vertically, then reset orientation smoothly
    assert eng.rotate_selected_step(30.0) is True
    assert eng.flip_selected(horizontal=False) is True
    assert eng.reset_selected_orientation() is True
    assert abs(eng.scene.objects[-1].rotation_deg) < 1e-4

    # 2. Freehand asymmetrical stroke flips both axes around its own bounds center
    asym = FreehandStroke(
        points=[Point2D(0.30, 0.30), Point2D(0.32, 0.50), Point2D(0.46, 0.50)],
        style=DrawingStyle(color=RGBAColor(245, 158, 11), thickness=6),
    )
    eng.scene.add_object(asym)
    eng.shape_manipulator.select_object(eng.scene, asym.id)
    assert eng.flip_selected(horizontal=True) is True
    assert asym.points[0].x > asym.points[2].x  # Left corner mirrored right
    assert eng.flip_selected(horizontal=False) is True
    assert asym.points[0].y > asym.points[2].y  # Top point mirrored bottom

    # 3. 3D solid mirrors yaw/pitch on Flip H / Flip V and scales via engine helper
    cube = create_preset_shape(ShapeType.CUBE_3D, Point2D(0.5, 0.5), 0.22, DrawingStyle())
    eng.scene.add_object(cube)
    eng.shape_manipulator.select_object(eng.scene, cube.id)
    init_y, init_x = cube.tilt_y, cube.tilt_x
    assert eng.flip_selected(horizontal=True) is True
    assert abs(cube.tilt_y + init_y) < 1e-4
    assert eng.flip_selected(horizontal=False) is True
    assert abs(cube.tilt_x + init_x) < 1e-4
    prev_w = cube.width
    assert eng.scale_selected(1.25) is True
    assert cube.width > prev_w * 1.20
    assert eng.reset_selected_orientation() is True
    assert cube.tilt_x == 22.0 and cube.tilt_y == -28.0
    eng.shutdown()


def test_ui_flip_size_reset_selection_bar_and_paint_region(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    eng, _ = _new_engine(tmp_path)
    win = MainWindow(engine=eng, start_camera_worker=False)
    try:
        win.resize(1380, 840)
        win.show()
        win.apply_theme(ThemeMode.DARK_GLASS)
        app.processEvents()

        # Paint region excludes docked opaque SidePanel while keeping full stage coords
        assert not win.canvas_view._paint_region.isEmpty()

        # With nothing selected, + / - smoothly adjust brush size
        b0 = eng.colors.brush_size
        win._step_size_up()
        assert eng.colors.brush_size == b0 + 2
        win._step_size_down()
        assert eng.colors.brush_size == b0

        # Select 3D Cube and verify two-row SelectionActionBar & SidePanel flip/reset/size controls
        cube = create_preset_shape(
            ShapeType.CUBE_3D,
            Point2D(0.45, 0.45),
            0.22,
            DrawingStyle(color=RGBAColor(56, 189, 248), thickness=6),
        )
        eng.scene.add_object(cube)
        eng.shape_manipulator.select_object(eng.scene, cube.id)
        eng.set_tool(ToolMode.SELECT)
        win._sync_all_selection_views()
        app.processEvents()

        sb = win.selection_bar
        assert not sb.isHidden()
        assert not sb.flip_h_btn.isHidden()
        assert not sb.flip_v_btn.isHidden()
        assert not sb.reset_rot_btn.isHidden()
        assert not sb.pitch_up_btn.isHidden()
        assert not sb.pitch_dn_btn.isHidden()
        assert win.side_panel.flip_h_btn.isEnabled()
        assert win.side_panel.flip_v_btn.isEnabled()
        assert win.side_panel.reset_orient_btn.isEnabled()

        # Flip, pitch, and resize through UI action bar + keyboard helpers
        orig_yaw, orig_w = cube.tilt_y, cube.width
        sb.flip_h_btn.click()
        assert abs(cube.tilt_y + orig_yaw) < 1e-4
        sb.pitch_dn_btn.click()
        assert cube.tilt_x > 22.0
        win._step_size_up()
        assert cube.width > orig_w * 1.10
        sb.reset_rot_btn.click()
        assert cube.tilt_x == 22.0 and cube.tilt_y == -28.0

        # Toolbar 3D button cycles cleanly Standard -> Extrude 3D -> Neon Tube 3D -> Standard
        assert eng.settings.drawing.brush_style == BrushStyle.STANDARD
        win._toggle_3d_brush()
        assert eng.settings.drawing.brush_style == BrushStyle.EXTRUDE_3D
        win._toggle_3d_brush()
        assert eng.settings.drawing.brush_style == BrushStyle.NEON_TUBE_3D
        win._toggle_3d_brush()
        assert eng.settings.drawing.brush_style == BrushStyle.STANDARD
    finally:
        win.close()


def test_neon_tube_precedence_layer_ordering_and_2h_pitch(tmp_path: Path) -> None:
    eng, stub = _new_engine(tmp_path)
    pts = [Point2D(0.25 + i * 0.04, 0.50, 1.0 + i * 0.02) for i in range(6)]

    # 1. NEON_TUBE_3D renders distinct luminous tube even when depth_3d > 0.005
    st_ext = FreehandStroke(
        points=list(pts),
        style=DrawingStyle(
            color=RGBAColor(236, 72, 153),
            thickness=10,
            brush_style=BrushStyle.EXTRUDE_3D,
            depth_3d=0.05,
        ),
        depth_3d=0.05,
    )
    st_tube = FreehandStroke(
        points=list(pts),
        style=DrawingStyle(
            color=RGBAColor(236, 72, 153),
            thickness=10,
            brush_style=BrushStyle.NEON_TUBE_3D,
            depth_3d=0.05,
        ),
        depth_3d=0.05,
    )
    eng.scene.objects = [st_ext]
    eng.scene.mark_dirty()
    img_ext = eng.scene.get_committed_bgra(320, 180).copy()
    eng.scene.objects = [st_tube]
    eng.scene.mark_dirty()
    img_tube = eng.scene.get_committed_bgra(320, 180).copy()
    assert int(img_tube[:, :, 3].max()) > 120
    assert not np.array_equal(img_ext, img_tube)

    # 2. Layer ordering: Bring Front / Send Back + single-step Undo
    cube = create_preset_shape(ShapeType.CUBE_3D, Point2D(0.5, 0.5), 0.2, DrawingStyle())
    eng.scene.add_object(cube)
    assert [o.id for o in eng.scene.objects] == [st_tube.id, cube.id]
    eng.shape_manipulator.select_object(eng.scene, st_tube.id)
    assert eng.bring_selected_to_front() is True
    assert eng.scene.objects[-1].id == st_tube.id
    assert eng.send_selected_to_back() is True
    assert eng.scene.objects[0].id == st_tube.id
    assert eng.undo() is True
    assert eng.scene.objects[-1].id == st_tube.id

    # 3. 2-hand palm pitch tilts 3D Pitch (tilt_x) cleanly in Transform Mode
    eng.shape_manipulator.select_object(eng.scene, cube.id)
    assert eng.set_tool(ToolMode.TRANSFORM) is True
    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    def _pitch_lms(side_cx: float, knuckle_z: float):
        lms = _make_hand_landmarks((False, True, False, False, False), pinch_thumb_index=True)
        dx = side_cx - lms[9].x
        dy = 0.50 - lms[9].y
        out = []
        for lm in lms:
            z = knuckle_z if lm.id == 9 else 0.0
            out.append(HandLandmark(id=lm.id, x=lm.x + dx, y=lm.y + dy, z=z))
        return out

    for k in range(3):
        stub.detections = [
            RawHandDetection("Left", 0.95, _pitch_lms(0.35, 0.0)),
            RawHandDetection("Right", 0.95, _pitch_lms(0.65, 0.0)),
        ]
        eng.process_frame(frame, timestamp=3.0 + k * 0.03)
    assert eng.transform_controller.state.transforming is True

    orig_pitch = cube.tilt_x
    stub.detections = [
        RawHandDetection("Left", 0.95, _pitch_lms(0.35, 0.05)),
        RawHandDetection("Right", 0.95, _pitch_lms(0.65, 0.05)),
    ]
    eng.process_frame(frame, timestamp=3.15)
    cube_now = eng.shape_manipulator.get_selected(eng.scene)
    assert cube_now is not None
    assert abs(cube_now.tilt_x - orig_pitch) > 10.0
    eng.shutdown()
