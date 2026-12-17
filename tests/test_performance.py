"""Stage 4 performance & visual-parity regression tests for rendering, tracking, and profiles."""

from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6 import QtWidgets

from kaido_studio.camera.manager import CameraManager, SyntheticFrameSource
from kaido_studio.config.settings import SettingsManager
from kaido_studio.core.engine import (
    PERFORMANCE_PROFILE_CONFIGS,
    StudioEngine,
    _alpha_composite_bgra_over_bgr,
)
from kaido_studio.core.models import (
    ActionType,
    DrawingStyle,
    EffectConfig,
    EffectType,
    FreehandStroke,
    GestureDecision,
    GestureType,
    HandAssignment,
    HandLandmark,
    HandRole,
    PerformanceProfile,
    Point2D,
    RGBAColor,
    ShapeType,
    ToolMode,
)
from kaido_studio.dark_studio import DarkStudioRenderer
from kaido_studio.drawing.canvas import DrawingScene
from kaido_studio.shapes.manipulator import create_preset_shape
from kaido_studio.tracking.hand_tracker import HandTracker, RawHandDetection
from kaido_studio.transform import TwoHandTransformController
from kaido_studio.ui.main_window import MainWindow
from tests.test_core_config_camera_tracking import _make_hand_landmarks


def _ref_alpha_float32(base_bgr: np.ndarray, overlay_bgra: np.ndarray) -> np.ndarray:
    alpha = overlay_bgra[:, :, 3:4].astype(np.float32) / 255.0
    fg = overlay_bgra[:, :, :3].astype(np.float32)
    bg = base_bgr.astype(np.float32)
    return np.clip(fg * alpha + bg * (1.0 - alpha), 0.0, 255.0).round().astype(np.uint8)


def test_alpha_composite_roi_parity_dark_and_camera() -> None:
    rng = np.random.default_rng(42)
    bg_cam = rng.integers(15, 220, (360, 640, 3), dtype=np.uint8)
    bg_blk = np.zeros((360, 640, 3), dtype=np.uint8)

    overlay = np.zeros((360, 640, 4), dtype=np.uint8)
    cv2.circle(overlay, (320, 180), 90, (255, 210, 40, 220), 6, cv2.LINE_AA)
    cv2.line(overlay, (120, 90), (500, 270), (200, 80, 240, 180), 4, cv2.LINE_AA)

    ref_cam = _ref_alpha_float32(bg_cam, overlay)
    opt_cam = _alpha_composite_bgra_over_bgr(bg_cam, overlay)
    diff_cam = np.abs(opt_cam.astype(np.int16) - ref_cam.astype(np.int16))
    assert diff_cam.max() <= 1
    assert diff_cam.mean() < 0.05

    ref_blk = _ref_alpha_float32(bg_blk, overlay)
    opt_blk = _alpha_composite_bgra_over_bgr(bg_blk, overlay, base_is_black=True)
    diff_blk = np.abs(opt_blk.astype(np.int16) - ref_blk.astype(np.int16))
    assert diff_blk.max() <= 1
    assert diff_blk.mean() < 0.05

    # Empty ROI returns original array reference with zero copy
    empty_overlay = np.zeros((360, 640, 4), dtype=np.uint8)
    assert _alpha_composite_bgra_over_bgr(bg_cam, empty_overlay) is bg_cam


def test_scene_revision_and_active_roi_tracking() -> None:
    scene = DrawingScene()
    assert scene.revision == 0
    assert scene.get_active_roi(640, 360) is None

    st = FreehandStroke(
        style=DrawingStyle(color=RGBAColor(0, 212, 255), thickness=4, opacity=1.0),
        points=[Point2D(0.25, 0.25), Point2D(0.50, 0.50)],
    )
    scene.add_object(st)
    rev1 = scene.revision
    assert rev1 > 0
    roi = scene.get_active_roi(640, 360)
    assert roi is not None
    y0, y1, x0, x1 = roi
    assert 0 <= y0 < y1 <= 360 and 0 <= x0 < x1 <= 640

    scene.undo()
    assert scene.revision > rev1
    assert scene.get_active_roi(640, 360) is None

    scene.redo()
    assert scene.get_active_roi(640, 360) is not None


def test_neon_glow_cache_reuse_and_visual_output(monkeypatch) -> None:
    from kaido_studio.effects.engine import EffectsEngine

    eng = EffectsEngine(
        configs={
            EffectType.NEON_GLOW: EffectConfig(
                enabled=True,
                color=RGBAColor(0, 212, 255),
                intensity=0.85,
                size=6.0,
            )
        }
    )
    drawing = np.zeros((360, 640, 4), dtype=np.uint8)
    cv2.circle(drawing, (320, 180), 80, (255, 220, 40, 255), 5, cv2.LINE_AA)
    roi = (85, 275, 225, 415)

    blur_calls = 0
    orig_blur = cv2.GaussianBlur

    def _counting_blur(*args, **kwargs):
        nonlocal blur_calls
        blur_calls += 1
        return orig_blur(*args, **kwargs)

    monkeypatch.setattr(cv2, "GaussianBlur", _counting_blur)

    ctx_static = eng.update(
        dt=0.033,
        width=640,
        height=360,
        decision=GestureDecision(),
        is_drawing=False,
        drawing_layer_bgra=drawing,
        drawing_revision=10,
        drawing_roi=roi,
        roi_checked=True,
    )
    out1 = eng.render(np.zeros((360, 640, 3), dtype=np.uint8), ctx_static)
    assert blur_calls == 1
    assert int(out1[180, 320 + 86].max()) > 0  # Halo glow present around circle border

    # Subsequent frames with same revision reuse cached glow crop -> 0 additional GaussianBlurs
    for _ in range(5):
        out_cached = eng.render(np.zeros((360, 640, 3), dtype=np.uint8), ctx_static)
    assert blur_calls == 1
    assert np.array_equal(out_cached, out1)

    # New revision invalidates cache cleanly
    ctx_next = eng.update(
        dt=0.033,
        width=640,
        height=360,
        decision=GestureDecision(),
        is_drawing=False,
        drawing_layer_bgra=drawing,
        drawing_revision=11,
        drawing_roi=roi,
        roi_checked=True,
    )
    eng.render(np.zeros((360, 640, 3), dtype=np.uint8), ctx_next)
    assert blur_calls == 2


def test_dark_studio_and_hand_skeleton_rendering() -> None:
    renderer = DarkStudioRenderer()
    frame = renderer.render_backdrop(640, 360)
    assert frame.shape == (360, 640, 3)
    assert int(frame.max()) == 0

    right_h = HandTracker.build_tracked_hand(
        RawHandDetection("Right", 0.95, _make_hand_landmarks((False, True, False, False, False)))
    )
    left_h = HandTracker.build_tracked_hand(
        RawHandDetection("Left", 0.94, _make_hand_landmarks((False, True, True, False, False)))
    )
    r_dec = GestureDecision(
        gesture=GestureType.DRAW,
        action=ActionType.DRAW,
        cursor=right_h.index_tip,
        hand=right_h,
        hand_role=HandRole.PRIMARY,
    )
    l_dec = GestureDecision(
        gesture=GestureType.HOVER_SELECT,
        action=ActionType.CURSOR_SELECT,
        cursor=left_h.index_tip,
        hand=left_h,
        hand_role=HandRole.SECONDARY,
    )

    renderer.render_hands(
        frame,
        [right_h, left_h],
        primary_decision=r_dec,
        secondary_decision=l_dec,
        timestamp=1.0,
    )
    assert int(frame.max()) > 0

    # Hand disappearance drops skeleton output completely on next backdrop frame
    clean = renderer.render_backdrop(640, 360)
    renderer.render_hands(clean, [], timestamp=1.05)
    assert int(clean.max()) == 0


def test_transform_calculations_low_overhead() -> None:
    scene = DrawingScene()
    style = scene.active_stroke.style if scene.active_stroke else None

    st = style or DrawingStyle(color=RGBAColor(0, 212, 255), thickness=4, opacity=1.0)
    shape = create_preset_shape(ShapeType.SQUARE, Point2D(0.5, 0.5), 0.22, st, 16.0 / 9.0)
    scene.add_object(shape)
    scene.selected_object_id = shape.id

    ctrl = TwoHandTransformController()
    ctrl.state.mode_active = True

    t0 = time.perf_counter()
    for i in range(60):
        dx = 0.04 * (i / 60.0)
        l_base = _make_hand_landmarks((False, False, False, False, False), pinch_thumb_index=True)
        r_base = _make_hand_landmarks((False, False, False, False, False), pinch_thumb_index=True)
        l_lms = [HandLandmark(lm.id, lm.x - (0.16 + dx), lm.y, lm.z) for lm in l_base]
        r_lms = [HandLandmark(lm.id, lm.x + (0.16 + dx), lm.y, lm.z) for lm in r_base]
        lh = HandTracker.build_tracked_hand(RawHandDetection("Left", 0.95, l_lms), mirrored=False)
        rh = HandTracker.build_tracked_hand(RawHandDetection("Right", 0.95, r_lms), mirrored=False)
        assign = HandAssignment(
            right_hand=rh,
            left_hand=lh,
            primary_hand=rh,
            secondary_hand=lh,
            primary_side="Right",
            secondary_side="Left",
        )
        l_dec = GestureDecision(
            gesture=GestureType.PINCH_DRAG,
            action=ActionType.GRAB_MOVE,
            cursor=lh.index_tip.lerp(lh.thumb_tip, 0.5),
            hand=lh,
            hand_role=HandRole.SECONDARY,
        )
        r_dec = GestureDecision(
            gesture=GestureType.PINCH_DRAG,
            action=ActionType.GRAB_MOVE,
            cursor=rh.index_tip.lerp(rh.thumb_tip, 0.5),
            hand=rh,
            hand_role=HandRole.PRIMARY,
        )
        ctrl.update(
            mode_active=True,
            scene=scene,
            selected_obj=shape,
            assignment=assign,
            primary_decision=r_dec,
            secondary_decision=l_dec,
            aspect_ratio=16.0 / 9.0,
        )
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / 60.0
    assert avg_ms < 5.0
    assert ctrl.state.scale_factor > 1.05


def test_hand_tracker_downscales_processing_without_losing_norm_coords() -> None:
    seen_shapes: list[tuple[int, ...]] = []
    seen_complexities: list[int] = []

    class _SpyLandmarker:
        def detect(self, rgb_image: np.ndarray) -> list[RawHandDetection]:
            seen_shapes.append(rgb_image.shape)
            return [
                RawHandDetection(
                    "Right", 0.95, _make_hand_landmarks((False, True, False, False, False))
                )
            ]

        def set_max_hands(self, n: int) -> None:
            pass

        def set_model_complexity(self, c: int) -> None:
            seen_complexities.append(c)

        def close(self) -> None:
            pass

    tracker = HandTracker(landmarker=_SpyLandmarker(), max_process_width=480)
    frame_hd = np.zeros((720, 1280, 3), dtype=np.uint8)
    hands = tracker.process_bgr(frame_hd, timestamp=1.0, mirrored=True)
    assert len(hands) == 1
    assert seen_shapes[-1] == (270, 480, 3)

    tracker.set_max_process_width(640)
    tracker.set_model_complexity(0)
    tracker.process_bgr(frame_hd, timestamp=1.03, mirrored=True)
    assert seen_shapes[-1] == (360, 640, 3)
    assert seen_complexities == [0]


def test_performance_profile_persistence_and_engine_ui_integration(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    cfg_path = tmp_path / "perf_settings.json"
    cfg_mgr = SettingsManager(cfg_path)
    cam = CameraManager(source=SyntheticFrameSource(640, 360), width=640, height=360)
    cam.open()

    class _NoopLandmarker:
        def detect(self, rgb_image: np.ndarray) -> list[RawHandDetection]:
            return []

        def set_max_hands(self, n: int) -> None:
            pass

        def set_model_complexity(self, c: int) -> None:
            self.last_c = c

        def close(self) -> None:
            pass

    lm = _NoopLandmarker()
    tracker = HandTracker(landmarker=lm, max_hands=2)
    engine = StudioEngine(settings_manager=cfg_mgr, camera_manager=cam, hand_tracker=tracker)

    # Default is BALANCED
    assert engine.settings.tracking.performance_profile == PerformanceProfile.BALANCED
    assert (
        engine.tracker.max_process_width
        == PERFORMANCE_PROFILE_CONFIGS[PerformanceProfile.BALANCED]["max_process_width"]
    )

    engine.set_performance_profile(PerformanceProfile.PERFORMANCE)
    assert engine.tracker.max_process_width == 480
    assert engine.effects.glow_downsample == 4
    assert lm.last_c == 0

    # End-to-end frame processing in Camera, Dark Studio, Glow, and Transform
    ok, raw = cam.read_frame()
    assert ok and raw is not None
    engine.set_dark_studio_enabled(True)
    shape = create_preset_shape(
        ShapeType.CIRCLE, Point2D(0.5, 0.5), 0.2, engine.colors.build_drawing_style(), 16.0 / 9.0
    )
    engine.scene.add_object(shape)
    engine.shape_manipulator.select_object(engine.scene, shape.id)
    engine.set_tool(ToolMode.TRANSFORM)

    out, metrics, dec = engine.process_frame(raw, timestamp=1.0)
    assert out.shape == raw.shape
    assert metrics.transform_mode_active
    assert metrics.dark_studio_active

    win = MainWindow(engine=engine, start_camera_worker=False)
    try:
        idx_q = win.side_panel.perf_combo.findData(PerformanceProfile.QUALITY)
        assert idx_q >= 0
        win.side_panel.perf_combo.setCurrentIndex(idx_q)
        assert engine.settings.tracking.performance_profile == PerformanceProfile.QUALITY
        assert engine.tracker.max_process_width == 1280
        win._on_frame_ready(out, metrics, dec)
    finally:
        win.close()

    # Verify persisted to disk across reload
    reloaded = SettingsManager(cfg_path).load()
    assert reloaded.tracking.performance_profile == PerformanceProfile.QUALITY
    assert app is not None
