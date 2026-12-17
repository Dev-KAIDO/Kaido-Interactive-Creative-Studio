"""Phase 2 tests: Dark Tracking Studio pure-black rendering, smoothing, CV pipeline & UI."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtTest, QtWidgets

from kaido_studio.camera.manager import CameraManager, FrameSource, SyntheticFrameSource
from kaido_studio.config.settings import SettingsManager
from kaido_studio.core.engine import StudioEngine
from kaido_studio.core.models import CameraFilterMode, HandLandmark, ThemeMode
from kaido_studio.dark_studio import DarkStudioRenderer
from kaido_studio.tracking.hand_tracker import HandTracker, RawHandDetection
from kaido_studio.ui.main_window import MainWindow
from tests.test_core_config_camera_tracking import _make_hand_landmarks


def _shifted_lms(
    extended: tuple[bool, bool, bool, bool, bool],
    dx: float = 0.0,
    dy: float = 0.0,
    pinch: bool = False,
) -> list[HandLandmark]:
    base = _make_hand_landmarks(extended=extended, pinch_thumb_index=pinch)
    return [HandLandmark(lm.id, lm.x + dx, lm.y + dy, lm.z) for lm in base]


class _TrackingSpyLandmarker:
    """Counts single-pass MediaPipe invocations and serves deterministic landmarks."""

    def __init__(self) -> None:
        self.detections: list[RawHandDetection] = []
        self.detect_calls: int = 0
        self.last_input_shape: tuple[int, ...] | None = None

    def set_max_hands(self, _n: int) -> None:
        pass

    def detect(self, rgb_image: np.ndarray) -> list[RawHandDetection]:
        self.detect_calls += 1
        self.last_input_shape = rgb_image.shape
        return list(self.detections)

    def close(self) -> None:
        pass


class _BrightCameraSource(FrameSource):
    """Non-black synthetic camera source verifying zero camera pixels leak into Dark Studio."""

    def __init__(self, width: int = 640, height: int = 360) -> None:
        self.width = width
        self.height = height
        self._opened = False
        self.read_count = 0

    def open(self) -> bool:
        self._opened = True
        return True

    def is_opened(self) -> bool:
        return self._opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        self.read_count += 1
        frame = np.full((self.height, self.width, 3), (210, 175, 95), dtype=np.uint8)
        return True, frame

    def release(self) -> None:
        self._opened = False

    def actual_size(self) -> tuple[int, int]:
        return (self.width, self.height)


@pytest.fixture(scope="module")
def qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication(sys.argv)
    return app


def _make_engine(
    tmp_path: Path,
    source: FrameSource | None = None,
    width: int = 640,
    height: int = 360,
) -> tuple[StudioEngine, _TrackingSpyLandmarker, SettingsManager]:
    cfg = SettingsManager(tmp_path / "dark_settings.json")
    src = source or _BrightCameraSource(width=width, height=height)
    cam = CameraManager(source=src, width=width, height=height)
    cam.open()
    spy = _TrackingSpyLandmarker()
    tracker = HandTracker(landmarker=spy, max_hands=2)
    engine = StudioEngine(settings_manager=cfg, camera_manager=cam, hand_tracker=tracker)
    engine.settings.gestures.stabilization_frames = 2
    engine.gesture_coordinator.update_settings(engine.settings.gestures)
    engine.effects.master_enabled = False
    engine.set_dark_studio_enabled(True)
    return engine, spy, cfg


def test_1_2_pure_black_backdrop_and_zero_camera_pixels(tmp_path: Path) -> None:
    engine, spy, _ = _make_engine(tmp_path)
    bright_frame = np.full((360, 640, 3), (250, 220, 140), dtype=np.uint8)

    # Even with vivid camera pixels + NEGATIVE/SEPIA filters configured, Dark Studio outputs #000000
    for fmode in (CameraFilterMode.NATURAL, CameraFilterMode.NEGATIVE, CameraFilterMode.SEPIA):
        engine.set_camera_filter(fmode, intensity=1.0)
        out, metrics, _ = engine.process_frame(bright_frame, timestamp=1.0)
        assert metrics.dark_studio_active is True
        assert out.shape == (360, 640, 3)
        assert int(out.max()) == 0
        assert int(out.min()) == 0
    assert spy.detect_calls == 3

    # Switching back to Camera Mode restores live filtered feed & saved filter cleanly
    engine.set_dark_studio_enabled(False)
    cam_out, cam_metrics, _ = engine.process_frame(bright_frame, timestamp=1.1)
    assert cam_metrics.dark_studio_active is False
    assert engine.camera_fx.mode == CameraFilterMode.SEPIA
    assert int(cam_out.max()) > 0
    engine.shutdown()


def test_3_4_camera_worker_and_mediapipe_continue_running_in_dark_studio(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
) -> None:
    src = _BrightCameraSource(640, 360)
    engine, spy, _ = _make_engine(tmp_path, source=src)
    engine.show_hud = False
    spy.detections = [
        RawHandDetection("Right", 0.95, _shifted_lms((False, True, False, False, False), 0.15)),
        RawHandDetection("Left", 0.92, _shifted_lms((False, True, True, False, False), -0.15)),
    ]

    win = MainWindow(engine=engine, start_camera_worker=False)
    try:
        win.show()
        before_reads = src.read_count
        before_detects = spy.detect_calls
        received_dark_flags: list[bool] = []
        win.start_worker()
        assert win._worker is not None
        win._worker.frame_ready.connect(
            lambda _f, m, _d: received_dark_flags.append(m.dark_studio_active)
        )

        timer = QtCore.QElapsedTimer()
        timer.start()
        while len(received_dark_flags) < 3 and timer.elapsed() < 3000:
            time.sleep(0.03)
            qapp.processEvents()

        assert len(received_dark_flags) >= 3
        assert all(received_dark_flags)
        assert (src.read_count - before_reads) >= 3
        # MediaPipe processes each frame strictly once (single-pass architecture preserved)
        assert (spy.detect_calls - before_detects) >= 3
        assert abs((spy.detect_calls - before_detects) - (src.read_count - before_reads)) <= 1
    finally:
        win.close()


def test_5_to_9_right_left_dual_skeletons_distinct_colors_smoothing_and_no_ghosting(
    tmp_path: Path,
) -> None:
    engine, spy, _ = _make_engine(tmp_path)
    engine.show_hud = False
    bright_frame = np.full((360, 640, 3), 255, dtype=np.uint8)

    # Case 5: Right hand alone -> Cyan skeleton rendered on left/right side, BGR B > R
    spy.detections = [
        RawHandDetection("Right", 0.96, _shifted_lms((True, True, True, True, True), dx=0.20))
    ]
    out_r, m_r, _ = engine.process_frame(bright_frame, timestamp=1.0)
    assert m_r.right_hand_detected is True and m_r.left_hand_detected is False
    right_half = out_r[:, 320:]
    left_half = out_r[:, :300]
    assert int(right_half.max()) > 0
    assert int(left_half.max()) == 0
    # Cyan/Blue dominance for Right hand (sum B > sum R)
    assert int(right_half[:, :, 0].sum()) > int(right_half[:, :, 2].sum())

    # Case 6: Left hand alone -> Magenta/Pink skeleton rendered cleanly (R > B on joints)
    spy.detections = [
        RawHandDetection("Left", 0.95, _shifted_lms((True, True, True, True, True), dx=-0.20))
    ]
    out_l, m_l, _ = engine.process_frame(bright_frame, timestamp=1.1)
    assert m_l.left_hand_detected is True and m_l.right_hand_detected is False
    assert int(out_l[:, 340:].max()) == 0
    assert int(out_l[:, :320].max()) > 0

    # Case 7: Both hands together -> Both halves illuminated with distinct colors
    spy.detections = [
        RawHandDetection("Right", 0.96, _shifted_lms((True, True, True, True, True), dx=0.20)),
        RawHandDetection("Left", 0.94, _shifted_lms((True, True, True, True, True), dx=-0.20)),
    ]
    out_both, m_both, _ = engine.process_frame(bright_frame, timestamp=1.2)
    assert m_both.right_hand_detected is True and m_both.left_hand_detected is True
    assert m_both.hands_detected == 2
    assert int(out_both[:, 340:].max()) > 0
    assert int(out_both[:, :300].max()) > 0

    # Case 8 & 9: Immediate disappearance hides skeleton cleanly and resets smoothing filters
    spy.detections = []
    out_gone, m_gone, _ = engine.process_frame(bright_frame, timestamp=1.25)
    assert m_gone.hands_detected == 0
    assert int(out_gone.max()) == 0

    # Re-enter Right hand shifted far left without stale lag from old dx=+0.20 coordinate
    spy.detections = [
        RawHandDetection("Right", 0.96, _shifted_lms((True, True, True, True, True), dx=-0.22))
    ]
    out_reenter, _, _ = engine.process_frame(bright_frame, timestamp=1.30)
    assert int(out_reenter[:, 380:].max()) == 0  # Zero ghost left at old right-side position
    assert int(out_reenter[:, :260].max()) > 0
    engine.shutdown()


def test_skeleton_smoothing_reduces_jitter_without_freezing() -> None:
    renderer = DarkStudioRenderer()
    hand_base = _shifted_lms((False, True, False, False, False), dx=0.0, dy=0.0)
    ys_smoothed: list[int] = []
    for i in range(6):
        jitter_y = 0.008 if i % 2 == 0 else -0.008
        lms = [HandLandmark(lm.id, lm.x, lm.y + jitter_y, lm.z) for lm in hand_base]
        tracked = HandTracker.build_tracked_hand(RawHandDetection("Right", 0.96, lms), i * 0.033)
        pts = renderer._smooth_hand_points(tracked, 1280, 720, timestamp=1.0 + i * 0.033)
        ys_smoothed.append(pts[8][1])
    raw_span = abs(round((hand_base[8].y + 0.008) * 720) - round((hand_base[8].y - 0.008) * 720))
    smoothed_span = max(ys_smoothed) - min(ys_smoothed)
    assert smoothed_span < raw_span


def test_10_dual_hand_drawing_on_dark_studio_black_canvas(tmp_path: Path) -> None:
    engine, spy, _ = _make_engine(tmp_path)
    bright_frame = np.full((360, 640, 3), 255, dtype=np.uint8)

    # Stabilize and draw a diagonal stroke with Primary Right hand in Dark Studio
    for step in range(8):
        dx = -0.15 + step * 0.04
        spy.detections = [
            RawHandDetection("Right", 0.96, _shifted_lms((False, True, False, False, False), dx))
        ]
        engine.process_frame(bright_frame, timestamp=2.0 + step * 0.033)

    # Release to Hover -> commits drawing object cleanly onto dark studio canvas
    spy.detections = [
        RawHandDetection("Right", 0.96, _shifted_lms((False, True, True, False, False), 0.10))
    ]
    for k in range(3):
        out, _, _ = engine.process_frame(bright_frame, timestamp=2.5 + k * 0.033)

    assert len(engine.scene.objects) == 1
    assert engine.scene.undo() is True
    assert len(engine.scene.objects) == 0
    assert engine.scene.redo() is True
    assert len(engine.scene.objects) == 1

    # Verify stroke remains visible in Dark Studio even with zero hands detected
    spy.detections = []
    out_art, metrics_art, _ = engine.process_frame(bright_frame, timestamp=3.0)
    assert metrics_art.hands_detected == 0
    assert int(out_art.max()) > 0
    engine.shutdown()


def test_11_12_ui_toggle_shortcuts_persistence_and_theme_preservation(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "ui_dark_persist.json"
    cfg = SettingsManager(cfg_path)
    cam = CameraManager(source=SyntheticFrameSource(640, 360), width=640, height=360)
    cam.open()
    spy = _TrackingSpyLandmarker()
    spy.detections = [
        RawHandDetection("Right", 0.95, _shifted_lms((False, True, False, False, False), 0.16)),
        RawHandDetection("Left", 0.93, _shifted_lms((False, True, True, False, False), -0.16)),
    ]
    tracker = HandTracker(landmarker=spy, max_hands=2)
    engine = StudioEngine(settings_manager=cfg, camera_manager=cam, hand_tracker=tracker)

    win = MainWindow(engine=engine, start_camera_worker=False)
    win.show()
    QtTest.QTest.qWait(40)

    # Default starts in Camera Mode even in Light Glass theme
    win.apply_theme(ThemeMode.LIGHT_GLASS)
    assert win.engine.dark_studio_enabled is False
    assert win.floating_toolbar.dark_studio_btn.isChecked() is False

    # Click Floating Toolbar Dark Studio button -> switches UI + pure #000000 backdrop
    win.floating_toolbar.dark_studio_btn.click()
    QtTest.QTest.qWait(40)
    assert win.engine.dark_studio_enabled is True
    assert win.side_panel.dark_studio_btn.isChecked() is True
    assert "Dark Tracking Studio" in win.canvas_view.hud_label.text()
    assert win.canvas_view._bg_color.name().lower() == "#000000"

    # Visual verify no camera leak in rendered viewport
    grab = win.canvas_view.grab().toImage().convertToFormat(QtGui.QImage.Format.Format_RGBA8888)
    arr = np.frombuffer(grab.constBits(), dtype=np.uint8).reshape(grab.height(), grab.width(), 4)
    # Corners/background away from HUD pills & skeletons are pure black #000000
    assert int(arr[120:160, 20:60, :3].max()) == 0

    # Inline HUD Camera Mode restore button returns cleanly to Light Glass workspace & camera feed
    win.canvas_view.cam_restore_btn.click()
    QtTest.QTest.qWait(30)
    assert win.engine.dark_studio_enabled is False
    assert win.floating_toolbar.dark_studio_btn.isChecked() is False
    assert win.canvas_view._bg_color.name().lower() != "#000000"

    # Toggle back ON via SidePanel button and verify persistence across restart
    win.side_panel.dark_studio_btn.click()
    assert win.engine.dark_studio_enabled is True
    win.close()

    reloaded = SettingsManager(cfg_path).load()
    assert reloaded.ui.dark_tracking_studio is True
