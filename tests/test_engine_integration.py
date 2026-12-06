"""Stage 8.5 integration test: end-to-end StudioEngine pipeline with synthetic hands."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from kaido_studio.camera.manager import CameraManager, SyntheticFrameSource
from kaido_studio.config.settings import SettingsManager
from kaido_studio.core.engine import StudioEngine
from kaido_studio.core.models import (
    CameraFilterMode,
    HandLandmark,
    Point2D,
    ShapeType,
    ToolMode,
)
from kaido_studio.tracking.hand_tracker import HandTracker, RawHandDetection
from tests.test_core_config_camera_tracking import _make_hand_landmarks


class _ScriptedLandmarker:
    def __init__(self) -> None:
        self.next_detections: list[RawHandDetection] = []
        self.closed = False

    def detect(self, rgb_image: np.ndarray) -> list[RawHandDetection]:
        return list(self.next_detections)

    def close(self) -> None:
        self.closed = True


def _circle_hand(cx: float, cy: float, angle: float, r_y: float = 0.16) -> list[HandLandmark]:
    # Move base hand landmarks so index tip (8) traces a clean circle
    lms = _make_hand_landmarks(extended=(False, True, False, False, False))
    dx = cx + (r_y / (16.0 / 9.0)) * math.cos(angle) - lms[8].x
    dy = cy + r_y * math.sin(angle) - lms[8].y
    return [HandLandmark(id=lm.id, x=lm.x + dx, y=lm.y + dy, z=lm.z) for lm in lms]


def test_studio_engine_end_to_end_hand_drawing_shape_and_export(tmp_path: Path) -> None:
    cfg_mgr = SettingsManager(tmp_path / "settings.json")
    cam = CameraManager(source=SyntheticFrameSource(640, 360), width=640, height=360)
    cam.open()
    landmarker = _ScriptedLandmarker()
    tracker = HandTracker(landmarker=landmarker)

    engine = StudioEngine(settings_manager=cfg_mgr, camera_manager=cam, hand_tracker=tracker)
    engine.settings.gestures.stabilization_frames = 2
    engine.gestures.update_settings(engine.settings.gestures)

    # Verify live camera step works cleanly
    live_frame, _, _ = engine.step_live_camera()
    assert live_frame.shape == (360, 640, 3)

    # Trace a circle with index finger at deterministic 30 FPS timestamps
    blank = np.zeros((360, 640, 3), dtype=np.uint8)
    for i in range(36):
        ang = (2.0 * math.pi * i) / 34.0
        landmarker.next_detections = [
            RawHandDetection("Right", 0.96, _circle_hand(0.5, 0.5, ang))
        ]
        composited, metrics, decision = engine.process_frame(
            blank, timestamp=1.0 + i / 30.0
        )
        assert composited.shape == (360, 640, 3)

    # Switch to hover (2 fingers) to finish stroke -> triggers circle auto-correction!
    hover_lms = _make_hand_landmarks(extended=(False, True, True, False, False))
    landmarker.next_detections = [RawHandDetection("Right", 0.96, hover_lms)]
    for k in range(3):
        engine.process_frame(blank, timestamp=3.0 + k / 30.0)

    assert len(engine.scene.objects) == 1
    assert getattr(engine.scene.objects[0], "shape_type", None) == ShapeType.CIRCLE

    # Camera filter mode switches without breaking object state
    engine.set_camera_filter(CameraFilterMode.SEPIA, intensity=0.8)
    composited, metrics, _ = engine.step_live_camera()
    assert composited.shape == (360, 640, 3)

    # Mouse preset shape + export PNG
    engine.set_tool(ToolMode.SHAPE_SQUARE)
    engine.pointer_press(Point2D(0.2, 0.2))
    engine.pointer_move(Point2D(0.35, 0.45))
    engine.pointer_release(Point2D(0.35, 0.45))
    assert len(engine.scene.objects) == 2

    out_png = tmp_path / "studio_export.png"
    assert engine.export_artwork(out_png) is True
    assert out_png.exists() and out_png.stat().st_size > 1000

    # 3-finger gesture toggles color panel
    panel_lms = _make_hand_landmarks(extended=(False, True, True, True, False))
    landmarker.next_detections = [RawHandDetection("Right", 0.95, panel_lms)]
    for k in range(4):
        _, _, d = engine.process_frame(
            np.zeros((360, 640, 3), dtype=np.uint8), timestamp=10.0 + k * 0.05
        )
    assert engine.color_panel_open is True

    engine.shutdown()
    assert landmarker.closed is True
    assert cam.is_opened is False
