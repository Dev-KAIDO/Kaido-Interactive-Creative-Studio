"""Scale-invariant hand gesture recognition with dual-hand coordination and conflict guards."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field

from kaido_studio.config.settings import (
    GestureSettings,
    HandCapabilities,
    default_gesture_mappings,
    default_secondary_gesture_mappings,
)
from kaido_studio.core.models import (
    ActionType,
    GestureDecision,
    GestureType,
    HandAssignment,
    HandRole,
    Point2D,
    TrackedHand,
)
from kaido_studio.drawing.smoothing import OneEuroFilter

DIAG_LOGGER = logging.getLogger("kaido_studio.diagnostic")

ONE_SHOT_ACTIONS = frozenset(
    {
        ActionType.TOGGLE_ERASER,
        ActionType.TOGGLE_COLOR_PANEL,
        ActionType.TOGGLE_EFFECTS,
        ActionType.TOGGLE_TRANSFORM,
        ActionType.CLEAR_CANVAS,
        ActionType.CONFIRM_ACTION,
    }
)

EXCLUSIVE_SINGLE_HAND_ACTIONS = frozenset(
    {
        ActionType.DRAW,
        ActionType.ERASE,
        ActionType.TOGGLE_ERASER,
        ActionType.GRAB_MOVE,
        ActionType.TOGGLE_COLOR_PANEL,
        ActionType.TOGGLE_EFFECTS,
        ActionType.TOGGLE_TRANSFORM,
        ActionType.CLEAR_CANVAS,
    }
)

WORKSPACE_MUTATING_ACTIONS = frozenset(
    {
        ActionType.DRAW,
        ActionType.ERASE,
        ActionType.GRAB_MOVE,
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

ACTION_LABELS: dict[ActionType, str] = {
    ActionType.NONE: "Idle",
    ActionType.DRAW: "Drawing",
    ActionType.CURSOR_SELECT: "Select Cursor",
    ActionType.GRAB_MOVE: "Grab / UI Pinch",
    ActionType.ERASE: "Erasing (Hold)",
    ActionType.TOGGLE_ERASER: "Eraser Mode Toggle",
    ActionType.TOGGLE_COLOR_PANEL: "Color Panel Toggle",
    ActionType.TOGGLE_EFFECTS: "Effects Toggle",
    ActionType.TOGGLE_TRANSFORM: "Transform Mode Toggle",
    ActionType.SPIRAL_ENERGY: "Spiral Energy",
    ActionType.CLEAR_CANVAS: "Clear Canvas",
    ActionType.CONFIRM_ACTION: "Confirm Selection",
}


@dataclass(frozen=True, slots=True)
class MappingConflict:
    """Validation issue detected in Primary or Secondary gesture-to-action assignments."""

    role: HandRole
    gesture: GestureType
    action: ActionType
    severity: str  # "error" | "warning"
    message: str


def is_compatible_gesture_action(gesture: GestureType, action: ActionType) -> tuple[bool, str]:
    """Check whether a pose-to-action pairing is ergonomically and functionally safe."""
    if gesture == GestureType.NONE and action != ActionType.NONE:
        return False, "Idle pose must remain unbound."
    if action == ActionType.CLEAR_CANVAS and gesture in (
        GestureType.DRAW,
        GestureType.PINCH_DRAG,
        GestureType.HOVER_SELECT,
    ):
        return (
            False,
            f"Clear Canvas cannot be bound to {GESTURE_LABELS.get(gesture, gesture.value)} "
            "(risk of accidental wipe).",
        )
    if gesture == GestureType.OPEN_PALM and action in (
        ActionType.DRAW,
        ActionType.ERASE,
        ActionType.GRAB_MOVE,
    ):
        return (
            False,
            "Open Palm supports toggles, energy, or Clear Canvas—not continuous Draw/Erase.",
        )
    return True, ""


def validate_gesture_mappings(
    primary_mappings: dict[str, str],
    secondary_mappings: dict[str, str] | None = None,
    *,
    dual_hand_enabled: bool = True,
) -> list[MappingConflict]:
    """Return all compatibility or duplicate-action conflicts across configured mappings."""
    conflicts: list[MappingConflict] = []
    role_sets: list[tuple[HandRole, dict[str, str]]] = [(HandRole.PRIMARY, primary_mappings)]
    if dual_hand_enabled and secondary_mappings is not None:
        role_sets.append((HandRole.SECONDARY, secondary_mappings))

    for role, mapping in role_sets:
        seen_actions: dict[ActionType, GestureType] = {}
        role_name = "Primary" if role == HandRole.PRIMARY else "Secondary"
        for g_key, a_val in mapping.items():
            try:
                gtype = GestureType(g_key)
                act = ActionType(a_val)
            except ValueError:
                continue
            ok, reason = is_compatible_gesture_action(gtype, act)
            if not ok:
                conflicts.append(
                    MappingConflict(
                        role=role,
                        gesture=gtype,
                        action=act,
                        severity="error",
                        message=f"{role_name}: {reason}",
                    )
                )
                continue
            if act in EXCLUSIVE_SINGLE_HAND_ACTIONS:
                canon_act = ActionType.ERASE if act == ActionType.TOGGLE_ERASER else act
                if canon_act in seen_actions and seen_actions[canon_act] != gtype:
                    prev_g = GESTURE_LABELS.get(
                        seen_actions[canon_act], seen_actions[canon_act].value
                    )
                    cur_g = GESTURE_LABELS.get(gtype, gtype.value)
                    conflicts.append(
                        MappingConflict(
                            role=role,
                            gesture=gtype,
                            action=act,
                            severity="error",
                            message=(
                                f"{role_name}: '{ACTION_LABELS.get(act, act.value)}' conflicts "
                                f"with {prev_g} (same action family as {cur_g})."
                            ),
                        )
                    )
                else:
                    seen_actions[canon_act] = gtype
    return conflicts


class GestureRecognizer:
    """
    Translates TrackedHand landmarks into stabilized GestureDecisions and mapped Actions.

    Uses palm-normalized pinch hysteresis, multi-frame stabilization debouncing,
    and per-action cooldowns to eliminate accidental activations.
    """

    def __init__(
        self,
        settings: GestureSettings | None = None,
        *,
        mappings_attr: str = "mappings",
        role: HandRole = HandRole.PRIMARY,
    ) -> None:
        self.settings = settings or GestureSettings()
        self._mappings_attr = mappings_attr
        self.role = role
        self._pinch_active: bool = False
        self._candidate_gesture: GestureType = GestureType.NONE
        self._candidate_frames: int = 0
        self._stable_gesture: GestureType = GestureType.NONE
        self._last_trigger_ts: dict[ActionType, float] = {}
        self._one_shot_consumed: bool = False
        self._palm_hold_start: float | None = None
        self._palm_clear_fired: bool = False
        self._cursor_filter = OneEuroFilter(min_cutoff=2.6, beta=8.0, d_cutoff=1.0)
        self._cursor_raw_prev: Point2D | None = None
        self._cursor_smooth_prev: Point2D | None = None

    def reset(self) -> None:
        self._pinch_active = False
        self._candidate_gesture = GestureType.NONE
        self._candidate_frames = 0
        self._stable_gesture = GestureType.NONE
        self._one_shot_consumed = False
        self._palm_hold_start = None
        self._palm_clear_fired = False
        self._cursor_filter.reset()
        self._cursor_raw_prev = None
        self._cursor_smooth_prev = None

    def update_settings(self, settings: GestureSettings) -> None:
        self.settings = settings

    def _active_mappings(self) -> dict[str, str]:
        return getattr(self.settings, self._mappings_attr, self.settings.mappings)

    def set_mapping(
        self,
        gesture: GestureType,
        action: ActionType,
        *,
        prevent_conflicts: bool = True,
    ) -> list[MappingConflict]:
        ok, reason = is_compatible_gesture_action(gesture, action)
        if not ok and prevent_conflicts:
            return [
                MappingConflict(
                    role=self.role,
                    gesture=gesture,
                    action=action,
                    severity="error",
                    message=reason,
                )
            ]

        mappings = self._active_mappings()
        if prevent_conflicts and action in EXCLUSIVE_SINGLE_HAND_ACTIONS:
            eraser_family = {ActionType.ERASE.value, ActionType.TOGGLE_ERASER.value}
            # Reassign uniquely on the same hand rather than silently leaving ambiguous duplicates
            for other_key, other_val in list(mappings.items()):
                if other_key != gesture.value and (
                    other_val == action.value
                    or (action.value in eraser_family and other_val in eraser_family)
                ):
                    fallback_act = (
                        ActionType.CURSOR_SELECT
                        if other_key in (GestureType.DRAW.value, GestureType.HOVER_SELECT.value)
                        else ActionType.NONE
                    )
                    mappings[other_key] = fallback_act.value

        mappings[gesture.value] = action.value
        return []

    def get_action_for_gesture(self, gesture: GestureType) -> ActionType:
        raw = self._active_mappings().get(gesture.value, ActionType.NONE.value)
        try:
            return ActionType(raw)
        except ValueError:
            return ActionType.NONE

    def classify_raw_pose(self, hand: TrackedHand) -> GestureType:
        """Determine instantaneous raw pose with pinch hysteresis (without temporal debounce)."""
        pinch = hand.pinch_distance_norm
        thumb, index, middle, ring, pinky = hand.finger_states

        # Distinguish closed fist from thumb-index pinch so curled fist never triggers Grab
        is_closed_fist_pose = not index and not middle and not ring and not pinky
        index_tucked = False
        if len(hand.landmarks) >= 21:
            idx_tip, idx_mcp = hand.landmarks[8], hand.landmarks[5]
            index_tucked = (
                math.hypot(idx_tip.x - idx_mcp.x, idx_tip.y - idx_mcp.y) < hand.palm_scale * 0.45
            )

        # Pinch hysteresis prevents flicker at boundary distances
        if self._pinch_active:
            if pinch > self.settings.pinch_exit_ratio or (is_closed_fist_pose and index_tucked):
                self._pinch_active = False
        else:
            # Pinch only valid when middle/ring/pinky not open AND hand isn't a tucked fist
            if (
                pinch < self.settings.pinch_enter_ratio
                and not (middle and ring and pinky)
                and not (is_closed_fist_pose and index_tucked)
            ):
                self._pinch_active = True

        if self._pinch_active:
            return GestureType.PINCH_DRAG

        # Open Palm / 4-finger separation: require thumb genuinely folded into palm for 4-finger
        # Effects toggle so a natural open palm never misfires Effects or Draw.
        if index and middle and ring and pinky:
            thumb_folded_in = False
            if not thumb and len(hand.landmarks) >= 21:
                t_tip, m_mcp = hand.landmarks[4], hand.landmarks[9]
                thumb_folded_in = (
                    math.hypot(t_tip.x - m_mcp.x, t_tip.y - m_mcp.y) < hand.palm_scale * 0.62
                )
            elif not thumb:
                thumb_folded_in = True
            return GestureType.EFFECT_TOGGLE if thumb_folded_in else GestureType.OPEN_PALM

        # 3 fingers up (index + middle + ring; tolerant of relaxed thumb) -> Color Studio
        if index and middle and ring and not pinky:
            return GestureType.COLOR_PANEL

        # 2 fingers up (index + middle) -> Hover / Select Cursor
        if index and middle and not ring and not pinky:
            return GestureType.HOVER_SELECT

        # Index only (thumb relaxed or down, middle/ring/pinky down) -> Draw
        if index and not middle and not ring and not pinky:
            return GestureType.DRAW

        # Closed fist (4 fingers curled, thumb not raised into a clear thumbs-up) -> Erase
        if is_closed_fist_pose:
            if not thumb:
                return GestureType.ERASE
            if len(hand.landmarks) >= 21:
                t_tip, m_mcp = hand.landmarks[4], hand.landmarks[9]
                if math.hypot(t_tip.x - m_mcp.x, t_tip.y - m_mcp.y) < hand.palm_scale * 0.58:
                    return GestureType.ERASE

        return GestureType.NONE

    def process(self, hand: TrackedHand | None, timestamp: float | None = None) -> GestureDecision:
        now = time.monotonic() if timestamp is None else timestamp
        if hand is None:
            self._pinch_active = False
            self._palm_hold_start = None
            self._palm_clear_fired = False
            self._cursor_filter.reset()
            self._cursor_raw_prev = None
            self._cursor_smooth_prev = None
            self._update_stabilizer(GestureType.NONE, required_frames=1)
            return GestureDecision(
                gesture=GestureType.NONE,
                action=ActionType.NONE,
                confidence=0.0,
                stability_progress=0.0,
                label="No Hand",
                hand_role=self.role,
            )

        raw_pose = self.classify_raw_pose(hand)
        # Apply sensitivity multiplier safely while keeping Draw/Pinch crisp
        sens = max(0.4, min(2.0, float(getattr(self.settings, "interaction_sensitivity", 1.0))))
        draw_sens = max(0.4, min(2.0, float(getattr(self.settings, "drawing_sensitivity", 1.0))))
        base_stab = max(1, int(round(self.settings.stabilization_frames / sens)))
        if raw_pose == GestureType.DRAW:
            required_frames = 1 if draw_sens >= 1.25 else max(1, min(2, base_stab))
        elif raw_pose == GestureType.PINCH_DRAG:
            required_frames = max(1, min(2, base_stab))
        else:
            required_frames = base_stab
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

        cursor = self._select_cursor_point(gesture, hand, action=action)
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
            hand_side=hand.handedness,
            hand_role=self.role if hand.role == HandRole.NONE else hand.role,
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

    def _select_cursor_point(
        self, gesture: GestureType, hand: TrackedHand, *, action: ActionType = ActionType.NONE
    ) -> Point2D:
        if gesture == GestureType.PINCH_DRAG:
            raw = hand.thumb_tip.lerp(hand.index_tip, 0.5)
        elif gesture in (GestureType.ERASE, GestureType.OPEN_PALM):
            raw = hand.palm_center
        else:
            raw = hand.index_tip

        # Apply configurable cursor smoothing & gain for cursor/hover/UI selection (not Draw)
        if action in (ActionType.CURSOR_SELECT, ActionType.NONE) and gesture != GestureType.DRAW:
            c_smooth = max(0.0, min(1.5, float(getattr(self.settings, "cursor_smoothing", 0.65))))
            c_sens = max(0.4, min(2.0, float(getattr(self.settings, "cursor_sensitivity", 1.0))))
            if c_smooth > 0.01:
                min_c = max(0.8, 3.2 / max(0.35, c_smooth))
                self._cursor_filter.min_cutoff = min_c
                filtered = self._cursor_filter.filter(raw)
                if abs(c_sens - 1.0) > 0.02 and self._cursor_raw_prev is not None:
                    # Subtle relative gain around neutral center for ergonomic reachability
                    nx = 0.5 + (filtered.x - 0.5) * c_sens
                    ny = 0.5 + (filtered.y - 0.5) * c_sens
                    filtered = Point2D(
                        max(0.0, min(1.0, nx)),
                        max(0.0, min(1.0, ny)),
                        timestamp=filtered.timestamp,
                    )
                self._cursor_raw_prev = raw
                self._cursor_smooth_prev = filtered
                return filtered
        else:
            self._cursor_filter.reset()
            self._cursor_raw_prev = None
        return raw


@dataclass(slots=True)
class DualGestureResult:
    """Coordinated gesture output for Primary & Secondary hands with conflict metadata."""

    primary: GestureDecision
    secondary: GestureDecision
    conflicts_resolved: list[str] = field(default_factory=list)


class DualHandGestureCoordinator:
    """
    Coordinates independent Primary and Secondary GestureRecognizers without duplication.

    Enforces:
    - Shared cross-hand cooldown deduplication for one-shot actions.
    - Primary hand priority for workspace canvas mutations (draw/erase/canvas-grab).
    - Non-conflicting secondary UI interaction while Primary hand draws.
    """

    def __init__(self, settings: GestureSettings | None = None) -> None:
        self.settings = settings or GestureSettings()
        self.primary_recognizer = GestureRecognizer(
            self.settings, mappings_attr="mappings", role=HandRole.PRIMARY
        )
        self.secondary_recognizer = GestureRecognizer(
            self.settings, mappings_attr="secondary_mappings", role=HandRole.SECONDARY
        )
        self._global_one_shot_ts: dict[ActionType, float] = {}

    def reset(self) -> None:
        self.primary_recognizer.reset()
        self.secondary_recognizer.reset()

    def update_settings(self, settings: GestureSettings) -> None:
        self.settings = settings
        self.primary_recognizer.update_settings(settings)
        self.secondary_recognizer.update_settings(settings)

    def set_mapping(
        self,
        role: HandRole,
        gesture: GestureType,
        action: ActionType,
        *,
        prevent_conflicts: bool = True,
    ) -> list[MappingConflict]:
        if role == HandRole.SECONDARY:
            return self.secondary_recognizer.set_mapping(
                gesture, action, prevent_conflicts=prevent_conflicts
            )
        return self.primary_recognizer.set_mapping(
            gesture, action, prevent_conflicts=prevent_conflicts
        )

    def get_conflicts(self, *, dual_hand_enabled: bool = True) -> list[MappingConflict]:
        return validate_gesture_mappings(
            self.settings.mappings,
            self.settings.secondary_mappings,
            dual_hand_enabled=dual_hand_enabled,
        )

    def restore_default_mappings(self, role: HandRole | None = None) -> None:
        if role in (None, HandRole.PRIMARY):
            self.settings.mappings = default_gesture_mappings()
        if role in (None, HandRole.SECONDARY):
            self.settings.secondary_mappings = default_secondary_gesture_mappings()
        self.reset()

    def get_mapping(self, role: HandRole, gesture: GestureType) -> ActionType:
        if role == HandRole.SECONDARY:
            return self.secondary_recognizer.get_action_for_gesture(gesture)
        return self.primary_recognizer.get_action_for_gesture(gesture)

    @staticmethod
    def _apply_capabilities(decision: GestureDecision, caps: HandCapabilities | None) -> None:
        if caps is None or decision.action == ActionType.NONE:
            return
        allowed = True
        if decision.action == ActionType.DRAW:
            allowed = caps.allow_draw
        elif decision.action in (ActionType.ERASE, ActionType.TOGGLE_ERASER):
            allowed = caps.allow_erase
        elif decision.action == ActionType.CURSOR_SELECT:
            allowed = caps.allow_select
        elif decision.action == ActionType.GRAB_MOVE:
            allowed = caps.allow_grab_move
        elif decision.action == ActionType.TOGGLE_COLOR_PANEL:
            allowed = caps.allow_color_panel
        elif decision.action == ActionType.TOGGLE_TRANSFORM:
            allowed = caps.allow_transform
        if not allowed:
            decision.action = ActionType.NONE
            decision.triggered = False

    def process(
        self,
        assignment: HandAssignment,
        timestamp: float | None = None,
        *,
        secondary_over_ui: bool = False,
        primary_over_ui: bool = False,
        transform_mode_active: bool = False,
        primary_caps: HandCapabilities | None = None,
        secondary_caps: HandCapabilities | None = None,
        active_canvas_owner: HandRole | None = None,
    ) -> DualGestureResult:
        now = time.monotonic() if timestamp is None else timestamp
        p_dec = self.primary_recognizer.process(assignment.primary_hand, timestamp=now)
        s_dec = self.secondary_recognizer.process(assignment.secondary_hand, timestamp=now)
        if assignment.primary_hand is None:
            p_dec.hand_side = assignment.primary_side
        if assignment.secondary_hand is None:
            s_dec.hand_side = assignment.secondary_side

        self._apply_capabilities(p_dec, primary_caps)
        self._apply_capabilities(s_dec, secondary_caps)

        conflicts: list[str] = []
        cooldown = self.settings.cooldown_seconds

        # 1. Shared one-shot deduplication across both hands
        if p_dec.triggered and p_dec.action in ONE_SHOT_ACTIONS:
            last_g = self._global_one_shot_ts.get(p_dec.action, -1e9)
            if (now - last_g) < cooldown:
                p_dec.triggered = False
                conflicts.append(f"primary_global_cooldown:{p_dec.action.value}")
            else:
                self._global_one_shot_ts[p_dec.action] = now

        if s_dec.triggered and s_dec.action in ONE_SHOT_ACTIONS:
            last_g = self._global_one_shot_ts.get(s_dec.action, -1e9)
            if (p_dec.triggered and p_dec.action == s_dec.action) or (now - last_g) < cooldown:
                s_dec.triggered = False
                conflicts.append(f"duplicate_oneshot_suppressed:{s_dec.action.value}")
            else:
                self._global_one_shot_ts[s_dec.action] = now

        # 2. Prevent conflicting canvas mutations without unnecessarily blocking non-conflicting UI
        #    control or breaking an already-active Secondary stroke.
        if not transform_mode_active:
            if active_canvas_owner == HandRole.SECONDARY and s_dec.action in (
                ActionType.DRAW,
                ActionType.ERASE,
            ):
                if p_dec.action in (ActionType.DRAW, ActionType.ERASE) or (
                    p_dec.action == ActionType.GRAB_MOVE and not primary_over_ui
                ):
                    conflicts.append(
                        f"primary_canvas_yields_to_active_secondary:{p_dec.action.value}"
                    )
                    p_dec.action = ActionType.NONE
            else:
                p_busy_canvas = p_dec.action in WORKSPACE_MUTATING_ACTIONS
                if p_busy_canvas and s_dec.action in (ActionType.DRAW, ActionType.ERASE):
                    conflicts.append(f"secondary_canvas_suppressed:{s_dec.action.value}")
                    s_dec.action = ActionType.NONE
                elif (
                    p_busy_canvas and s_dec.action == ActionType.GRAB_MOVE and not secondary_over_ui
                ):
                    conflicts.append("secondary_canvas_grab_suppressed")
                    s_dec.action = ActionType.NONE

        if DIAG_LOGGER.isEnabledFor(logging.DEBUG):
            DIAG_LOGGER.debug(
                "Gestures P[%s]:%s->%s(trig=%s) S[%s]:%s->%s(trig=%s) conflicts=%s",
                p_dec.hand_side,
                p_dec.gesture.value,
                p_dec.action.value,
                p_dec.triggered,
                s_dec.hand_side,
                s_dec.gesture.value,
                s_dec.action.value,
                s_dec.triggered,
                conflicts,
            )

        return DualGestureResult(
            primary=p_dec,
            secondary=s_dec,
            conflicts_resolved=conflicts,
        )
