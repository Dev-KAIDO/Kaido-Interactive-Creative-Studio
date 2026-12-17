"""Stage 2 tests: core models, settings, camera manager, and hand tracking."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from kaido_studio.camera.manager import CameraManager, SyntheticFrameSource
from kaido_studio.config.settings import SettingsManager
from kaido_studio.core.events import EventBus
from kaido_studio.core.models import EffectType, HandLandmark, RGBAColor
from kaido_studio.tracking.hand_tracker import (
    HandTracker,
    RawHandDetection,
    compute_finger_states,
)


def _make_hand_landmarks(
    extended: tuple[bool, bool, bool, bool, bool] = (False, True, False, False, False),
    rotate_rad: float = 0.0,
    scale: float = 1.0,
    pinch_thumb_index: bool = False,
) -> list[HandLandmark]:
    """Generate realistic 21 hand landmarks in normalized space with optional rotation/scale."""
    coords: list[tuple[float, float]] = [(0.5, 0.8)] + [(0.5, 0.7)] * 20

    # Palm knuckle anchors (wrist=0, index_mcp=5, middle_mcp=9, ring_mcp=13, pinky_mcp=17)
    coords[0] = (0.50, 0.82)
    coords[1] = (0.43, 0.75)
    coords[2] = (0.39, 0.67)
    coords[5] = (0.44, 0.58)
    coords[9] = (0.50, 0.56)
    coords[13] = (0.56, 0.58)
    coords[17] = (0.61, 0.62)

    # Thumb (idx 3, 4)
    if extended[0]:
        coords[3] = (0.33, 0.60)
        coords[4] = (0.28, 0.54)
    else:
        coords[3] = (0.44, 0.63)
        coords[4] = (0.48, 0.62)

    finger_bases = [(5, 0.44, 0.58), (9, 0.50, 0.56), (13, 0.56, 0.58), (17, 0.61, 0.62)]
    for f_idx, (mcp_id, bx, by) in enumerate(finger_bases, start=1):
        if extended[f_idx]:
            coords[mcp_id + 1] = (bx, by - 0.08)
            coords[mcp_id + 2] = (bx, by - 0.14)
            coords[mcp_id + 3] = (bx, by - 0.21)
        else:
            coords[mcp_id + 1] = (bx, by - 0.05)
            coords[mcp_id + 2] = (bx, by + 0.02)
            coords[mcp_id + 3] = (bx, by + 0.06)

    if pinch_thumb_index:
        # Index extended halfway and thumb tip touching index tip.
        coords[6] = (0.43, 0.50)
        coords[7] = (0.41, 0.45)
        coords[8] = (0.40, 0.42)
        coords[3] = (0.39, 0.48)
        coords[4] = (0.405, 0.425)

    cx, cy = 0.5, 0.65
    cos_r, sin_r = math.cos(rotate_rad), math.sin(rotate_rad)
    landmarks: list[HandLandmark] = []
    for idx, (x, y) in enumerate(coords):
        dx = (x - cx) * scale
        dy = (y - cy) * scale
        rx = cx + dx * cos_r - dy * sin_r
        ry = cy + dx * sin_r + dy * cos_r
        landmarks.append(HandLandmark(id=idx, x=rx, y=ry, z=0.0))
    return landmarks


class _FailingSource:
    def open(self) -> bool:
        return False

    def read(self) -> tuple[bool, np.ndarray | None]:
        return False, None

    def release(self) -> None:
        pass

    def is_opened(self) -> bool:
        return False

    def actual_size(self) -> tuple[int, int]:
        return (640, 480)


class _StaticMockSource:
    def __init__(self, frame: np.ndarray) -> None:
        self.frame = frame
        self.opened = False
        self.released = False

    def open(self) -> bool:
        self.opened = True
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.opened:
            return False, None
        return True, self.frame.copy()

    def release(self) -> None:
        self.opened = False
        self.released = True

    def is_opened(self) -> bool:
        return self.opened

    def actual_size(self) -> tuple[int, int]:
        h, w = self.frame.shape[:2]
        return (w, h)


class _StubLandmarker:
    def __init__(self, detections: list[RawHandDetection]) -> None:
        self.detections = detections
        self.closed = False

    def detect(self, rgb_image: np.ndarray) -> list[RawHandDetection]:
        return self.detections

    def close(self) -> None:
        self.closed = True


def test_settings_roundtrip_and_corrupt_recovery(tmp_path: Path) -> None:
    cfg_file = tmp_path / "studio_settings.json"
    mgr = SettingsManager(cfg_file)
    mgr.settings.drawing.brush_size = 14
    mgr.settings.colors.active_hex = "#FF00AA"
    eff = mgr.settings.get_effect_config(EffectType.SPIRAL_PARTICLES)
    eff.particle_count = 9
    mgr.settings.set_effect_config(EffectType.SPIRAL_PARTICLES, eff)
    mgr.save()

    reloaded = SettingsManager(cfg_file).load()
    assert reloaded.drawing.brush_size == 14
    assert reloaded.colors.active_hex == "#FF00AA"
    assert reloaded.get_effect_config(EffectType.SPIRAL_PARTICLES).particle_count == 9

    cfg_file.write_text("{corrupt json!!!", encoding="utf-8")
    recovered = SettingsManager(cfg_file).load()
    assert recovered.drawing.brush_size == 7


def test_color_conversion_and_event_bus() -> None:
    c = RGBAColor.from_hex("#38BDF8", alpha=128)
    assert c.to_rgb() == (56, 189, 248)
    assert c.to_bgr() == (248, 189, 56)
    assert c.to_hex() == "#38BDF8"

    bus = EventBus()
    seen: list[str] = []

    def handler(payload):
        return seen.append(str(payload))

    bus.subscribe("ping", handler)
    bus.emit("ping", "ok")
    bus.unsubscribe("ping", handler)
    bus.emit("ping", "ignored")
    assert seen == ["ok"]


def test_camera_manager_fallback_and_mirror() -> None:
    cam = CameraManager(source=_FailingSource(), width=640, height=480, use_demo_fallback=True)
    assert cam.open() is True
    assert cam.is_demo_mode is True
    ok, frame = cam.read_frame()
    assert ok is True
    assert frame is not None
    assert frame.shape == (480, 640, 3)
    cam.release()
    assert cam.is_opened is False

    # Mirror verification on directional mock frame
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    img[:, :50] = (0, 0, 255)
    mock = _StaticMockSource(img)
    cam_real = CameraManager(source=mock, mirror=True, use_demo_fallback=False)
    assert cam_real.open() is True
    ok, flipped = cam_real.read_frame()
    assert ok and flipped is not None
    # Left red strip moved to right side after mirror flip
    assert tuple(flipped[10, 180]) == (0, 0, 255)
    cam_real.release()
    assert mock.released is True

    syn = SyntheticFrameSource(320, 240)
    assert syn.open() is True
    ok, syn_frame = syn.read()
    assert ok and syn_frame is not None and syn_frame.shape == (240, 320, 3)
    syn.release()


def test_orientation_invariant_finger_detection_and_pinch_scale() -> None:
    for rot in (0.0, math.pi / 2, -math.pi / 3, math.pi):
        lms = _make_hand_landmarks(extended=(False, True, False, False, False), rotate_rad=rot)
        assert compute_finger_states(lms) == (False, True, False, False, False)

        lms_peace = _make_hand_landmarks(extended=(False, True, True, False, False), rotate_rad=rot)
        assert compute_finger_states(lms_peace) == (False, True, True, False, False)

        lms_open = _make_hand_landmarks(extended=(True, True, True, True, True), rotate_rad=rot)
        assert compute_finger_states(lms_open) == (True, True, True, True, True)

    # Scale invariance for pinch ratio
    pinch_small = _make_hand_landmarks(scale=0.5, pinch_thumb_index=True)
    pinch_large = _make_hand_landmarks(scale=1.6, pinch_thumb_index=True)
    h_small = HandTracker.build_tracked_hand(RawHandDetection("Right", 0.95, pinch_small))
    h_large = HandTracker.build_tracked_hand(RawHandDetection("Right", 0.95, pinch_large))
    assert abs(h_small.pinch_distance_norm - h_large.pinch_distance_norm) < 1e-4
    assert h_small.pinch_distance_norm < 0.25


def test_hand_tracker_lifecycle_and_mediapipe_smoke() -> None:
    lms = _make_hand_landmarks(extended=(True, True, True, False, False))
    stub = _StubLandmarker([RawHandDetection("Left", 0.91, lms)])
    with HandTracker(landmarker=stub) as tracker:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        hands = tracker.process_bgr(frame, timestamp=1.0)
        assert len(hands) == 1
        assert hands[0].handedness == "Left"
        assert hands[0].finger_states == (True, True, True, False, False)
        out = tracker.draw_overlay(frame.copy(), hands)
        assert out.shape == frame.shape
    assert stub.closed is True

    # Live MediaPipe smoke test on blank image (no crash, 0 hands)
    with HandTracker(max_hands=1) as mp_tracker:
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        assert mp_tracker.process_bgr(blank) == []
