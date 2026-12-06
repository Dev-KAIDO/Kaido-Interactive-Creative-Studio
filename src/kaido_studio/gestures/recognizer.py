"""Scale-invariant hand gesture recognition with hysteresis, stabilization, and cooldowns."""

from __future__ import annotations

import time

from kaido_studio.config.settings import GestureSettings
from kaido_studio.core.models import (
    ActionType,
    GestureDecision,
    GestureType,
    Point2D,
    TrackedHand,
)

ONE_SHOT_ACTIONS = frozenset(
    {
        ActionType.TOGGLE_COLOR_PANEL,
        ActionType.TOGGLE_EFFECTS,
        ActionType.CLEAR_CANVAS,
        ActionType.CONFIRM_ACTION,
    }
)


GESTURE_LABELS: dict[GestureType, str] = {
    GestureType.NONE: "Idle",
    GestureType.DRAW: "Draw (Index)",
    GestureType.HOVER_SELECT: "Select / Hover (2 Fingers)",
    GestureType.PINCH_DRAG: "Pinch / Grab",
    GestureType.ERASE: "Erase (Fist)",
    GestureType.COLOR_PANEL: "Color Studio (3 Fingers)",
    GestureType.EFFECT_TOGGLE: "Toggle Effects (4 Fingers)",
    GestureType.OPEN_PALM: "Open Palm / Energy",
}


class GestureRecognizer:
    """
    Translates TrackedHand landmarks into stabilized GestureDecisions and mapped Actions.

    Uses palm-normalized pinch hysteresis, multi-frame stabilization debouncing,
    and per-action cooldowns to eliminate accidental activations.
    """

    def __init__(self, settings: GestureSettings | None = None) -> None:
        self.settings = settings or GestureSettings()
        self._pinch_active: bool = False
        self._candidate_gesture: GestureType = GestureType.NONE
        self._candidate_frames: int = 0
        self._stable_gesture: GestureType = GestureType.NONE
        self._last_trigger_ts: dict[ActionType, float] = {}
        self._one_shot_consumed: bool = False
        self._palm_hold_start: float | None = None
        self._palm_clear_fired: bool = False

    def reset(self) -> None:
        self._pinch_active = False
        self._candidate_gesture = GestureType.NONE
        self._candidate_frames = 0
        self._stable_gesture = GestureType.NONE
        self._one_shot_consumed = False
        self._palm_hold_start = None
        self._palm_clear_fired = False

    def update_settings(self, settings: GestureSettings) -> None:
        self.settings = settings

    def set_mapping(self, gesture: GestureType, action: ActionType) -> None:
        self.settings.mappings[gesture.value] = action.value

    def get_action_for_gesture(self, gesture: GestureType) -> ActionType:
        raw = self.settings.mappings.get(gesture.value, ActionType.NONE.value)
        try:
            return ActionType(raw)
        except ValueError:
            return ActionType.NONE

    def classify_raw_pose(self, hand: TrackedHand) -> GestureType:
        """Determine instantaneous raw pose with pinch hysteresis (without temporal debounce)."""
        pinch = hand.pinch_distance_norm
        thumb, index, middle, ring, pinky = hand.finger_states

        # Pinch hysteresis prevents flicker at boundary distances
        if self._pinch_active:
            if pinch > self.settings.pinch_exit_ratio:
                self._pinch_active = False
        else:
            # Pinch only valid when middle/ring/pinky are not forming an open palm
            if pinch < self.settings.pinch_enter_ratio and not (middle and ring and pinky):
                self._pinch_active = True

        if self._pinch_active:
            return GestureType.PINCH_DRAG

        # Open Palm (all 5 or 4 fingers + thumb)
        if thumb and index and middle and ring and pinky:
            return GestureType.OPEN_PALM

        # 4 fingers up without thumb -> Toggle Visual Effects
        if not thumb and index and middle and ring and pinky:
            return GestureType.EFFECT_TOGGLE

        # 3 fingers up (index + middle + ring) -> Toggle Color Studio Panel
        if not thumb and index and middle and ring and not pinky:
            return GestureType.COLOR_PANEL

        # 2 fingers up (index + middle) -> Hover / Select Cursor
        if index and middle and not ring and not pinky:
            return GestureType.HOVER_SELECT

        # Index only (thumb relaxed or down, middle/ring/pinky down) -> Draw
        if index and not middle and not ring and not pinky:
            return GestureType.DRAW

        # Closed fist (all fingers down) -> Erase
        if not thumb and not index and not middle and not ring and not pinky:
            return GestureType.ERASE

        return GestureType.NONE

    def process(self, hand: TrackedHand | None, timestamp: float | None = None) -> GestureDecision:
        now = time.monotonic() if timestamp is None else timestamp
        if hand is None:
            self._pinch_active = False
            self._palm_hold_start = None
            self._palm_clear_fired = False
            self._update_stabilizer(GestureType.NONE)
            return GestureDecision(
                gesture=GestureType.NONE,
                action=ActionType.NONE,
                confidence=0.0,
                stability_progress=0.0,
                label="No Hand",
            )

        raw_pose = self.classify_raw_pose(hand)
        # Pinch and Draw respond quickly; toggles/erase use full stabilization buffer
        required_frames = (
            max(1, min(2, self.settings.stabilization_frames))
            if raw_pose in (GestureType.DRAW, GestureType.PINCH_DRAG)
            else max(1, self.settings.stabilization_frames)
        )
        changed = self._update_stabilizer(raw_pose, required_frames)
        if changed:
            self._one_shot_consumed = False
            if self._stable_gesture != GestureType.OPEN_PALM:
                self._palm_hold_start = None
                self._palm_clear_fired = False

        stability_progress = min(1.0, self._candidate_frames / float(required_frames))
        gesture = self._stable_gesture
        action = self.get_action_for_gesture(gesture)
        triggered = False

        # One-shot edge trigger with cooldown protection for toggles
        if action in ONE_SHOT_ACTIONS and gesture == raw_pose:
            last_ts = self._last_trigger_ts.get(action, -1e9)
            if not self._one_shot_consumed and (now - last_ts) >= self.settings.cooldown_seconds:
                triggered = True
                self._one_shot_consumed = True
                self._last_trigger_ts[action] = now

        # Continuous palm hold progress for safe Clear Canvas (if user holds open palm steady)
        hold_progress = stability_progress
        if gesture == GestureType.OPEN_PALM and raw_pose == GestureType.OPEN_PALM:
            if self._palm_hold_start is None:
                self._palm_hold_start = now
            held_for = now - self._palm_hold_start
            hold_req = max(0.3, self.settings.palm_clear_hold_seconds)
            hold_progress = min(1.0, held_for / hold_req)
            if (
                action == ActionType.CLEAR_CANVAS
                and not self._palm_clear_fired
                and held_for >= hold_req
            ):
                last_clear = self._last_trigger_ts.get(ActionType.CLEAR_CANVAS, -1e9)
                if (now - last_clear) >= self.settings.cooldown_seconds:
                    triggered = True
                    self._palm_clear_fired = True
                    self._last_trigger_ts[ActionType.CLEAR_CANVAS] = now
        else:
            self._palm_hold_start = None
            self._palm_clear_fired = False

        cursor = self._select_cursor_point(gesture, hand)
        return GestureDecision(
            gesture=gesture,
            raw_gesture=raw_pose,
            action=action,
            confidence=hand.confidence,
            cursor=cursor,
            secondary=hand.middle_tip,
            pinch_ratio=hand.pinch_distance_norm,
            stability_progress=hold_progress,
            triggered=triggered,
            hand=hand,
            label=GESTURE_LABELS.get(gesture, gesture.value),
        )

    def _update_stabilizer(self, raw_pose: GestureType, required_frames: int = 3) -> bool:
        if raw_pose == self._candidate_gesture:
            self._candidate_frames = min(required_frames + 1, self._candidate_frames + 1)
        else:
            self._candidate_gesture = raw_pose
            self._candidate_frames = 1

        if self._candidate_frames >= required_frames and self._stable_gesture != raw_pose:
            self._stable_gesture = raw_pose
            return True
        return False

    @staticmethod
    def _select_cursor_point(gesture: GestureType, hand: TrackedHand) -> Point2D:
        if gesture == GestureType.PINCH_DRAG:
            return hand.thumb_tip.lerp(hand.index_tip, 0.5)
        if gesture in (GestureType.ERASE, GestureType.OPEN_PALM):
            return hand.palm_center
        return hand.index_tip
