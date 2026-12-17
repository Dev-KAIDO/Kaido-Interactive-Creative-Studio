"""Phase 1 diagnostic & repair tests: all 14 dual-hand, drawing, mirror, and role-swap cases."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from kaido_studio.camera.manager import CameraManager, SyntheticFrameSource
from kaido_studio.config.settings import GestureSettings, SettingsManager
from kaido_studio.core.engine import StudioEngine
from kaido_studio.core.models import (
    ActionType,
    DrawingStyle,
    GeometricShape,
    GestureType,
    HandLandmark,
    HandRole,
    Point2D,
    RGBAColor,
    ShapeType,
)
from kaido_studio.gestures.recognizer import GestureRecognizer
from kaido_studio.tracking.hand_tracker import (
    HandAssignmentManager,
    HandTracker,
    RawHandDetection,
)
from tests.test_core_config_camera_tracking import _make_hand_landmarks


def _shifted_landmarks(
    extended: tuple[bool, bool, bool, bool, bool],
    dx: float = 0.0,
    dy: float = 0.0,
    pinch: bool = False,
) -> list[HandLandmark]:
    base = _make_hand_landmarks(extended=extended, pinch_thumb_index=pinch)
    return [HandLandmark(lm.id, lm.x + dx, lm.y + dy, lm.z) for lm in base]


def _make_closed_fist_with_close_thumb(dx: float = 0.0) -> list[HandLandmark]:
    """Build a fist where thumb tip touches curled index tip (must be ERASE, not PINCH)."""
    base = _make_hand_landmarks(extended=(False, False, False, False, False))
    # Place thumb tip right beside curled index tip
    out: list[HandLandmark] = []
    for lm in base:
        if lm.id == 4:
            out.append(HandLandmark(4, base[8].x + 0.01 + dx, base[8].y + dx * 0.0, 0.0))
        else:
            out.append(HandLandmark(lm.id, lm.x + dx, lm.y, lm.z))
    return out


class _DualScriptedLandmarker:
    def __init__(self) -> None:
        self.detections: list[RawHandDetection] = []
        self.max_hands_calls: list[int] = []
        self.closed = False

    def set_max_hands(self, n: int) -> None:
        self.max_hands_calls.append(n)

    def detect(self, rgb_image: np.ndarray) -> list[RawHandDetection]:
        return list(self.detections)

    def close(self) -> None:
        self.closed = True


def _build_engine(
    tmp_path: Path, *, mirror: bool = True
) -> tuple[StudioEngine, _DualScriptedLandmarker, Path]:
    cfg_path = tmp_path / "dual_settings.json"
    cfg_mgr = SettingsManager(cfg_path)
    cam = CameraManager(
        source=SyntheticFrameSource(640, 360),
        width=640,
        height=360,
        mirror=mirror,
    )
    cam.open()
    stub = _DualScriptedLandmarker()
    tracker = HandTracker(landmarker=stub, max_hands=2)
    engine = StudioEngine(settings_manager=cfg_mgr, camera_manager=cam, hand_tracker=tracker)
    engine.settings.gestures.stabilization_frames = 2
    engine.gesture_coordinator.update_settings(engine.settings.gestures)
    return engine, stub, cfg_path


def test_1_to_6_single_dual_order_and_disappearance_cases(tmp_path: Path) -> None:
    engine, stub, _ = _build_engine(tmp_path)
    blank = np.zeros((360, 640, 3), dtype=np.uint8)

    # 1. Right hand alone
    stub.detections = [
        RawHandDetection("Right", 0.96, _shifted_landmarks((False, True, False, False, False), 0.2))
    ]
    _, m_r, d_r = engine.process_frame(blank, timestamp=1.0)
    assert m_r.right_hand_detected is True
    assert m_r.left_hand_detected is False
    assert engine.last_assignment.primary_hand is not None
    assert engine.last_assignment.secondary_hand is None

    # 2. Left hand alone (when Right is Primary) -> detected as Left Secondary
    stub.detections = [
        RawHandDetection("Left", 0.95, _shifted_landmarks((False, True, True, False, False), -0.2))
    ]
    _, m_l, _ = engine.process_frame(blank, timestamp=1.05)
    assert m_l.right_hand_detected is False
    assert m_l.left_hand_detected is True
    assert engine.last_assignment.primary_hand is None
    assert engine.last_assignment.secondary_hand is not None

    # 3 & 4. Both hands together, testing BOTH MediaPipe ordering permutations
    r_lms = _shifted_landmarks((False, True, False, False, False), 0.2)
    l_lms = _shifted_landmarks((False, True, True, False, False), -0.2)
    for order in (
        [RawHandDetection("Left", 0.94, l_lms), RawHandDetection("Right", 0.97, r_lms)],
        [RawHandDetection("Right", 0.97, r_lms), RawHandDetection("Left", 0.94, l_lms)],
    ):
        stub.detections = order
        _, m_both, _ = engine.process_frame(blank, timestamp=1.2)
        assert m_both.hands_detected == 2
        assert m_both.right_hand_detected is True
        assert m_both.left_hand_detected is True
        assert engine.last_assignment.primary_hand.handedness == "Right"
        assert engine.last_assignment.secondary_hand.handedness == "Left"

    # 5. Right disappears while Left stays -> Right drops, Left stays Secondary
    stub.detections = [RawHandDetection("Left", 0.94, l_lms)]
    _, m_only_l, _ = engine.process_frame(blank, timestamp=1.3)
    assert m_only_l.right_hand_detected is False
    assert m_only_l.left_hand_detected is True
    assert engine.last_assignment.primary_hand is None
    assert engine.last_assignment.secondary_hand.handedness == "Left"

    # 6. Left disappears while Right stays -> Left drops, Right stays Primary
    stub.detections = [RawHandDetection("Right", 0.97, r_lms)]
    _, m_only_r, _ = engine.process_frame(blank, timestamp=1.4)
    assert m_only_r.right_hand_detected is True
    assert m_only_r.left_hand_detected is False
    assert engine.last_assignment.primary_hand.handedness == "Right"
    assert engine.last_assignment.secondary_hand is None
    engine.shutdown()


def test_7_to_9_draw_with_right_primary_then_left_primary(tmp_path: Path) -> None:
    engine, stub, _ = _build_engine(tmp_path)
    blank = np.zeros((360, 640, 3), dtype=np.uint8)

    # 8. Draw with Right hand as Primary
    for k in range(10):
        stub.detections = [
            RawHandDetection(
                "Right",
                0.96,
                _shifted_landmarks((False, True, False, False, False), dx=0.05 + k * 0.025),
            )
        ]
        engine.process_frame(blank, timestamp=1.0 + k * 0.04)
    # Lift finger (2 fingers) to commit stroke
    stub.detections = [
        RawHandDetection(
            "Right", 0.96, _shifted_landmarks((False, True, True, False, False), dx=0.25)
        )
    ]
    for k in range(3):
        engine.process_frame(blank, timestamp=1.5 + k * 0.04)
    assert len(engine.scene.objects) == 1

    # 7 & 9. Change Primary Hand from Right to Left -> Left hand draws!
    engine.set_primary_hand("Left")
    assert engine.settings.tracking.primary_hand == "Left"
    assert engine.settings.tracking.secondary_hand == "Right"

    for k in range(10):
        stub.detections = [
            RawHandDetection(
                "Left",
                0.95,
                _shifted_landmarks((False, True, False, False, False), dx=-0.2 + k * 0.025),
            )
        ]
        engine.process_frame(blank, timestamp=2.0 + k * 0.04)
    stub.detections = [
        RawHandDetection(
            "Left", 0.95, _shifted_landmarks((False, True, True, False, False), dx=-0.05)
        )
    ]
    for k in range(3):
        engine.process_frame(blank, timestamp=2.5 + k * 0.04)
    assert len(engine.scene.objects) == 2
    engine.shutdown()


def test_10_and_11_secondary_custom_draw_and_simultaneous_gestures(tmp_path: Path) -> None:
    engine, stub, _ = _build_engine(tmp_path)
    blank = np.zeros((360, 640, 3), dtype=np.uint8)

    # 10. Map Secondary (Left) Index Point to DRAW -> Secondary draws when Primary is absent/idle!
    engine.set_hand_gesture_mapping(HandRole.SECONDARY, GestureType.DRAW, ActionType.DRAW)
    for k in range(10):
        stub.detections = [
            RawHandDetection(
                "Left",
                0.94,
                _shifted_landmarks((False, True, False, False, False), dx=-0.25 + k * 0.025),
            )
        ]
        engine.process_frame(blank, timestamp=1.0 + k * 0.04)
    assert engine._drawing_owner_role == HandRole.SECONDARY
    assert engine.scene.active_stroke is not None

    # Finish Left stroke
    stub.detections = [
        RawHandDetection(
            "Left", 0.94, _shifted_landmarks((False, True, True, False, False), dx=-0.1)
        )
    ]
    for k in range(3):
        engine.process_frame(blank, timestamp=1.5 + k * 0.04)
    assert len(engine.scene.objects) == 1

    # 11. Simultaneous different gestures: Right draws while Left opens Color Studio (3 fingers)!
    for k in range(10):
        stub.detections = [
            RawHandDetection(
                "Left", 0.94, _shifted_landmarks((False, True, True, True, False), dx=-0.2)
            ),
            RawHandDetection(
                "Right",
                0.97,
                _shifted_landmarks((False, True, False, False, False), dx=0.05 + k * 0.02),
            ),
        ]
        engine.process_frame(blank, timestamp=2.0 + k * 0.04)
    assert engine.color_panel_open is True
    assert engine._drawing_owner_role == HandRole.PRIMARY
    assert engine.scene.active_stroke is not None
    engine.shutdown()


def test_12_mirror_camera_horizontally_toggle(tmp_path: Path) -> None:
    engine, stub, _ = _build_engine(tmp_path, mirror=True)
    blank = np.zeros((360, 640, 3), dtype=np.uint8)

    # Mirror ON: MediaPipe Right -> physical Right (Primary)
    stub.detections = [
        RawHandDetection(
            "Right", 0.95, _shifted_landmarks((False, True, False, False, False), 0.15)
        )
    ]
    _, m_on, _ = engine.process_frame(blank, timestamp=1.0)
    assert m_on.right_hand_detected is True
    assert m_on.left_hand_detected is False

    # Mirror OFF: physical Right hand unflipped -> MediaPipe reports "Left" -> fixed to Right.
    engine.camera.mirror = False
    stub.detections = [
        RawHandDetection(
            "Left", 0.95, _shifted_landmarks((False, True, False, False, False), -0.15)
        )
    ]
    _, m_off, _ = engine.process_frame(blank, timestamp=1.1)
    assert m_off.right_hand_detected is True
    assert m_off.left_hand_detected is False
    engine.shutdown()


def test_13_and_14_swap_roles_prevents_stale_draw_and_drag_states(tmp_path: Path) -> None:
    engine, stub, _ = _build_engine(tmp_path)
    blank = np.zeros((360, 640, 3), dtype=np.uint8)

    # Add a shape so we can test grab state too
    shape = GeometricShape(
        shape_type=ShapeType.SQUARE,
        center=Point2D(0.5, 0.5),
        width=0.14,
        height=0.22,
        style=DrawingStyle(color=RGBAColor(56, 189, 248), thickness=6),
    )
    engine.scene.add_object(shape)

    # Start active drawing with Right hand
    for k in range(8):
        stub.detections = [
            RawHandDetection(
                "Right",
                0.96,
                _shifted_landmarks((False, True, False, False, False), dx=0.05 + k * 0.02),
            )
        ]
        engine.process_frame(blank, timestamp=1.0 + k * 0.04)
    assert engine._gesture_drawing is True
    assert engine._drawing_owner_role == HandRole.PRIMARY

    # Swap roles mid-stroke -> active stroke must finish cleanly & stale draw state cleared!
    assert engine.swap_hand_roles() == "Left"
    assert engine._gesture_drawing is False
    assert engine._drawing_owner_role is None
    assert engine.scene.active_stroke is None
    assert len(engine.scene.objects) == 2

    # Start pinching/grabbing with Left (new Primary)
    pinch_lms = _shifted_landmarks((False, True, False, False, False), dx=0.0, pinch=True)
    # Move pinch center onto shape (0.5, 0.5)
    dx_shift = 0.5 - (pinch_lms[4].x + pinch_lms[8].x) * 0.5
    dy_shift = 0.5 - (pinch_lms[4].y + pinch_lms[8].y) * 0.5
    pinch_on_shape = [
        HandLandmark(lm.id, lm.x + dx_shift, lm.y + dy_shift, 0.0) for lm in pinch_lms
    ]

    stub.detections = [RawHandDetection("Left", 0.95, pinch_on_shape)]
    for k in range(3):
        engine.process_frame(blank, timestamp=2.0 + k * 0.04)
    assert engine._gesture_grab_id == shape.id

    # Swap roles mid-grab -> stale grab ID MUST be cleared!
    assert engine.swap_hand_roles() == "Right"
    assert engine._gesture_grab_id is None
    assert engine._gesture_prev_pt is None
    engine.shutdown()


def test_closed_fist_not_confused_with_pinch_and_legacy_config_migration(tmp_path: Path) -> None:
    # 1. Closed fist with thumb near curled index tip -> MUST classify as ERASE, NOT PINCH_DRAG!
    rec = GestureRecognizer(GestureSettings(stabilization_frames=2))
    fist_lms = _make_closed_fist_with_close_thumb()
    fist_hand = HandTracker.build_tracked_hand(RawHandDetection("Right", 0.95, fist_lms))
    assert fist_hand.pinch_distance_norm < 0.38
    assert rec.classify_raw_pose(fist_hand) == GestureType.ERASE

    # 2. 3-finger Color Studio works even when thumb is relaxed/extended
    three_relaxed_thumb = _shifted_landmarks((True, True, True, True, False))
    h3 = HandTracker.build_tracked_hand(RawHandDetection("Left", 0.95, three_relaxed_thumb))
    assert rec.classify_raw_pose(h3) == GestureType.COLOR_PANEL

    # 3. Pre-Phase-1 settings.json (with max_hands=1, no schema_version) migrates to Dual-Hand ON!
    legacy_file = tmp_path / "legacy_settings.json"
    legacy_file.write_text(
        '{"tracking": {"max_hands": 1, "primary_hand": "Right"}}', encoding="utf-8"
    )
    loaded = SettingsManager(legacy_file).load()
    assert loaded.tracking.enable_dual_hand is True
    assert loaded.tracking.max_hands == 2

    # Explicit v2 disable stays disabled when persisted
    mgr2 = SettingsManager(legacy_file)
    mgr2.settings.tracking.enable_dual_hand = False
    mgr2.settings.tracking.max_hands = 1
    mgr2.save()
    reloaded2 = SettingsManager(legacy_file).load()
    assert reloaded2.tracking.enable_dual_hand is False
    assert reloaded2.tracking.max_hands == 1


def test_duplicate_label_disambiguation_with_single_prior_palm_and_diagnostics(
    caplog,
) -> None:
    caplog.set_level(logging.DEBUG, logger="kaido_studio.diagnostic")
    assigner = HandAssignmentManager(primary_side="Right", enable_dual_hand=True)
    r_lms = _shifted_landmarks((False, True, False, False, False), dx=0.20)
    l_lms = _shifted_landmarks((False, True, True, False, False), dx=-0.20)

    # Frame 1: only Right present
    r1 = HandTracker.build_tracked_hand(RawHandDetection("Right", 0.92, r_lms))
    a1 = assigner.assign([r1])
    assert a1.right_detected and not a1.left_detected

    # Frame 2: Left enters, MediaPipe noisily labels BOTH as "Right" with Left slightly higher conf
    r2 = HandTracker.build_tracked_hand(RawHandDetection("Right", 0.85, r_lms))
    l2_noisy = HandTracker.build_tracked_hand(RawHandDetection("Right", 0.91, l_lms))
    a2 = assigner.assign([l2_noisy, r2])
    assert a2.right_hand is r2
    assert a2.left_hand is l2_noisy
    assert "Assigner in=2" in caplog.text
