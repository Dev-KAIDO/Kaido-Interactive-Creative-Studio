"""Stage 5 tests: stabilized hand gesture recognition, hysteresis, cooldowns, and mappings."""

from __future__ import annotations

from tests.test_core_config_camera_tracking import _make_hand_landmarks

from kaido_studio.config.settings import GestureSettings
from kaido_studio.core.models import ActionType, GestureType, HandLandmark, TrackedHand
from kaido_studio.gestures.recognizer import GestureRecognizer
from kaido_studio.tracking.hand_tracker import HandTracker, RawHandDetection


def _tracked(
    extended: tuple[bool, bool, bool, bool, bool],
    pinch: bool = False,
    pinch_override: float | None = None,
) -> TrackedHand:
    lms: list[HandLandmark] = _make_hand_landmarks(extended=extended, pinch_thumb_index=pinch)
    hand = HandTracker.build_tracked_hand(RawHandDetection("Right", 0.95, lms))
    if pinch_override is not None:
        hand.pinch_distance_norm = pinch_override
    return hand


def test_gesture_stabilization_prevents_single_frame_glitches() -> None:
    cfg = GestureSettings(stabilization_frames=3, cooldown_seconds=0.8)
    rec = GestureRecognizer(cfg)

    draw_hand = _tracked((False, True, False, False, False))
    panel_hand = _tracked((False, True, True, True, False))

    # Establish stable draw
    rec.process(draw_hand, timestamp=1.0)
    d = rec.process(draw_hand, timestamp=1.03)
    assert d.gesture == GestureType.DRAW
    assert d.action == ActionType.DRAW

    # Single noisy glitch frame of 3-finger panel gesture must NOT trigger!
    glitch = rec.process(panel_hand, timestamp=1.06)
    assert glitch.gesture == GestureType.DRAW
    assert glitch.triggered is False

    # Back to draw -> remains draw
    back = rec.process(draw_hand, timestamp=1.09)
    assert back.gesture == GestureType.DRAW


def test_one_shot_toggle_and_cooldown() -> None:
    cfg = GestureSettings(stabilization_frames=3, cooldown_seconds=1.0)
    rec = GestureRecognizer(cfg)
    panel_hand = _tracked((False, True, True, True, False))
    idle_hand = _tracked((False, True, True, False, False))

    # 3 frames needed to activate COLOR_PANEL
    assert rec.process(panel_hand, timestamp=0.0).triggered is False
    assert rec.process(panel_hand, timestamp=0.1).triggered is False
    d3 = rec.process(panel_hand, timestamp=0.2)
    assert d3.gesture == GestureType.COLOR_PANEL
    assert d3.action == ActionType.TOGGLE_COLOR_PANEL
    assert d3.triggered is True

    # Holding the pose does NOT re-trigger repeatedly
    d4 = rec.process(panel_hand, timestamp=0.3)
    assert d4.triggered is False

    # Switching away and immediately back within cooldown window is blocked
    for t in (0.4, 0.45, 0.5):
        rec.process(idle_hand, timestamp=t)
    for t in (0.6, 0.7, 0.8):
        blocked = rec.process(panel_hand, timestamp=t)
    assert blocked.gesture == GestureType.COLOR_PANEL
    assert blocked.triggered is False

    # After cooldown expires (> 1.0s since 0.2 -> e.g. > 1.25s), toggle fires again
    for t in (1.3, 1.35, 1.4):
        rec.process(idle_hand, timestamp=t)
    res1 = rec.process(panel_hand, timestamp=1.5)
    res2 = rec.process(panel_hand, timestamp=1.55)
    res3 = rec.process(panel_hand, timestamp=1.6)
    assert (res1.triggered or res2.triggered or res3.triggered) is True


def test_pinch_hysteresis_and_configurable_mapping() -> None:
    cfg = GestureSettings(pinch_enter_ratio=0.35, pinch_exit_ratio=0.55, stabilization_frames=2)
    rec = GestureRecognizer(cfg)

    # Enter pinch at ratio 0.30
    enter_hand = _tracked((False, True, False, False, False), pinch_override=0.30)
    rec.process(enter_hand, timestamp=0.0)
    d = rec.process(enter_hand, timestamp=0.05)
    assert d.gesture == GestureType.PINCH_DRAG
    assert d.action == ActionType.GRAB_MOVE

    # Ratio rises to 0.45 (between enter 0.35 and exit 0.55) -> stays pinched!
    mid_hand = _tracked((False, True, False, False, False), pinch_override=0.45)
    assert rec.process(mid_hand, timestamp=0.10).gesture == GestureType.PINCH_DRAG

    # Ratio rises above 0.55 -> exits pinch cleanly
    exit_hand = _tracked((False, True, False, False, False), pinch_override=0.62)
    rec.process(exit_hand, timestamp=0.15)
    assert rec.process(exit_hand, timestamp=0.20).gesture == GestureType.DRAW

    # Custom gesture mapping override
    rec.set_mapping(GestureType.OPEN_PALM, ActionType.CLEAR_CANVAS)
    palm_hand = _tracked((True, True, True, True, True), pinch_override=0.9)
    rec.process(palm_hand, timestamp=2.0)
    rec.process(palm_hand, timestamp=2.1)
    palm_early = rec.process(palm_hand, timestamp=2.2)
    assert palm_early.action == ActionType.CLEAR_CANVAS
    assert palm_early.triggered is False  # Hold timer not elapsed yet
    palm_held = rec.process(palm_hand, timestamp=3.7)
    assert palm_held.triggered is True
