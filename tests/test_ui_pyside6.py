"""Stage 9 & 10 tests: PySide6 Glassmorphism UI, Color Studio, Themes & CameraWorker."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtTest, QtWidgets

from kaido_studio.camera.manager import CameraManager, SyntheticFrameSource
from kaido_studio.config.settings import SettingsManager
from kaido_studio.core.engine import StudioEngine
from kaido_studio.core.models import CameraFilterMode, Point2D, ThemeMode, ToolMode
from kaido_studio.tracking.hand_tracker import HandTracker, RawHandDetection
from kaido_studio.ui.main_window import MainWindow


class _EmptyLandmarker:
    def detect(self, rgb_image: np.ndarray) -> list[RawHandDetection]:
        return []

    def close(self) -> None:
        pass


@pytest.fixture(scope="module")
def qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication(sys.argv)
    return app


def _make_test_window(tmp_path: Path, start_worker: bool = False) -> MainWindow:
    cfg = SettingsManager(tmp_path / "ui_settings.json")
    cam = CameraManager(source=SyntheticFrameSource(640, 360), width=640, height=360)
    cam.open()
    tracker = HandTracker(landmarker=_EmptyLandmarker())
    engine = StudioEngine(settings_manager=cfg, camera_manager=cam, hand_tracker=tracker)
    return MainWindow(engine=engine, start_camera_worker=start_worker)


def test_mainwindow_toolbar_color_studio_themes_and_visual_grab(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
) -> None:
    win = _make_test_window(tmp_path, start_worker=False)
    win.show()
    QtTest.QTest.qWait(80)

    # 1. Verify initial render is non-blank
    dark_grab = win.grab().toImage()
    assert dark_grab.width() >= 960
    assert dark_grab.height() >= 620
    dark_ptr = dark_grab.convertToFormat(QtGui.QImage.Format.Format_RGBA8888)
    dark_arr = np.frombuffer(dark_ptr.constBits(), dtype=np.uint8).reshape(
        dark_ptr.height(), dark_ptr.width(), 4
    )
    assert np.std(dark_arr[:, :, :3]) > 5.0

    # 2. Switch to Light Glass theme & verify visual theme contrast difference
    win.apply_theme(ThemeMode.LIGHT_GLASS, accent_hex="#0284C7", glass_opacity=0.82)
    QtTest.QTest.qWait(50)
    light_grab = win.grab().toImage().convertToFormat(QtGui.QImage.Format.Format_RGBA8888)
    light_arr = np.frombuffer(light_grab.constBits(), dtype=np.uint8).reshape(
        light_grab.height(), light_grab.width(), 4
    )
    assert float(np.mean(light_arr[:, :, :3])) > float(np.mean(dark_arr[:, :, :3]))

    # Switch to Neon Cyber
    win.apply_theme(ThemeMode.NEON_CYBER)
    assert win.theme_manager.tokens.mode == ThemeMode.NEON_CYBER

    # 3. Toggle Floating Color Studio & test Circular Color Wheel + RGB + Favorites
    QtTest.QTest.mouseClick(win.floating_toolbar.color_btn, QtCore.Qt.MouseButton.LeftButton)
    QtTest.QTest.qWait(30)
    assert win.color_studio.isVisible() is True

    wheel = win.color_studio.wheel
    wheel_center = QtCore.QPointF(wheel.width() * 0.5, wheel.height() * 0.5)
    # Pick right outer ring -> pure red-ish hue=0
    assert (
        wheel.pick_at(QtCore.QPointF(wheel_center.x() + wheel.width() * 0.36, wheel_center.y()))
        is True
    )
    assert win.engine.colors.active_color.r > 200

    # Pin favorite & change opacity
    win.color_studio.pin_fav_btn.click()
    win.color_studio.opacity_slider.setValue(60)
    assert abs(win.engine.colors.opacity - 0.60) < 0.02

    # 4. Tool selection, draw stroke, undo/redo, camera mode cycling, side panel toggle
    win.floating_toolbar._tool_buttons[ToolMode.SHAPE_CIRCLE].click()
    assert win.engine.active_tool == ToolMode.SHAPE_CIRCLE

    win._on_canvas_press(Point2D(0.3, 0.3))
    win._on_canvas_move(Point2D(0.5, 0.6))
    win._on_canvas_release(Point2D(0.5, 0.6))
    assert len(win.engine.scene.objects) == 1

    win.floating_toolbar.undo_btn.click()
    assert len(win.engine.scene.objects) == 0
    win.floating_toolbar.redo_btn.click()
    assert len(win.engine.scene.objects) == 1

    win.floating_toolbar.cam_mode_btn.click()
    assert win.engine.camera_fx.mode == CameraFilterMode.BLACK_AND_WHITE

    win.floating_toolbar.panel_btn.click()
    assert win.side_panel.isVisible() is False
    win.floating_toolbar.panel_btn.click()
    assert win.side_panel.isVisible() is True

    # 5. Dual-hand settings UI & compact hand status indicator pill
    assert win.canvas_view.hand_status_pill.isVisible() is True
    assert "Primary" in win.canvas_view.right_hand_lbl.text()
    assert "Secondary" in win.canvas_view.left_hand_lbl.text()

    win.side_panel.swap_roles_btn.click()
    assert win.engine.settings.tracking.primary_hand == "Left"
    assert "Primary" in win.canvas_view.left_hand_lbl.text()

    win.side_panel.dual_hand_chk.setChecked(False)
    assert win.engine.settings.tracking.enable_dual_hand is False
    win.side_panel.dual_hand_chk.setChecked(True)
    assert win.engine.settings.tracking.enable_dual_hand is True

    win.close()
    assert win.engine.camera.is_opened is False


def test_live_camera_worker_delivers_frames_and_stops_cleanly(
    qapp: QtWidgets.QApplication,
    tmp_path: Path,
) -> None:
    win = _make_test_window(tmp_path, start_worker=True)
    win.show()

    received: list[int] = []
    assert win._worker is not None
    win._worker.frame_ready.connect(lambda _f, m, _d: received.append(m.resolution[0]))

    deadline = QtCore.QElapsedTimer()
    deadline.start()
    while len(received) < 2 and deadline.elapsed() < 3000:
        QtTest.QTest.qWait(40)

    assert len(received) >= 2
    assert received[0] == 640
    win.close()
    assert win._worker is None
