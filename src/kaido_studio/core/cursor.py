"""Unified hand cursor controller with canvas object hover, UI hover state, and dwell click."""

from __future__ import annotations

import math
from dataclasses import dataclass

from kaido_studio.core.models import (
    ActionType,
    GestureDecision,
    HandRole,
    Point2D,
    SceneObject,
)
from kaido_studio.drawing.canvas import DrawingScene
from kaido_studio.shapes.manipulator import ShapeManipulator


@dataclass(slots=True)
class CursorSnapshot:
    """Per-frame hand cursor telemetry rendered over workspace & synced to UI panels."""

    point: Point2D | None = None
    role: HandRole = HandRole.NONE
    over_ui: bool = False
    hovered_object_id: str | None = None
    hover_label: str = ""
    dwell_progress: float = 0.0
    just_confirmed_object: SceneObject | None = None


class HandCursorController:
    """
    Single state machine backing the two-finger Hover/Select cursor across canvas & UI panels.

    Features:
    - Canvas shape/stroke hover detection with dwell-to-select & accidental-repeat lock.
    - Re-usable target-key dwell evaluator for floating Qt buttons, swatches, and color wheel.
    """

    def __init__(
        self,
        *,
        dwell_cooldown_seconds: float = 0.85,
        stability_radius_norm: float = 0.026,
    ) -> None:
        self.dwell_cooldown_seconds = float(dwell_cooldown_seconds)
        self.stability_radius_norm = float(
            0.048 if stability_radius_norm in (0.026, 0.036) else stability_radius_norm
        )

        # Canvas dwell state
        self._canvas_target: str | None = None
        self._canvas_anchor: Point2D | None = None
        self._canvas_start_ts: float = 0.0
        self._canvas_locked_target: str | None = None
        self._canvas_last_confirm_ts: float = -1e9

        # UI target dwell state (driven from MainWindow via target keys)
        self._ui_target: str | None = None
        self._ui_start_ts: float = 0.0
        self._ui_locked_target: str | None = None
        self._ui_last_confirm_ts: float = -1e9
        self.ui_hover_label: str = ""
        self.ui_dwell_progress: float = 0.0

    def reset(self) -> None:
        self.reset_canvas()
        self.reset_ui()

    def reset_canvas(self) -> None:
        self._canvas_target = None
        self._canvas_anchor = None
        self._canvas_start_ts = 0.0
        self._canvas_locked_target = None

    def reset_ui(self) -> None:
        self._ui_target = None
        self._ui_start_ts = 0.0
        self._ui_locked_target = None
        self.ui_hover_label = ""
        self.ui_dwell_progress = 0.0

    @staticmethod
    def resolve_cursor_decision(
        primary: GestureDecision,
        secondary: GestureDecision,
        *,
        allow_point_cursor: bool = False,
    ) -> tuple[GestureDecision | None, HandRole]:
        """Select which hand currently drives the active selection cursor."""
        if (
            primary.action == ActionType.CURSOR_SELECT
            and primary.hand is not None
            and primary.cursor is not None
        ):
            return primary, HandRole.PRIMARY
        if (
            secondary.action == ActionType.CURSOR_SELECT
            and secondary.hand is not None
            and secondary.cursor is not None
        ):
            return secondary, HandRole.SECONDARY
        if allow_point_cursor:
            if (
                primary.action == ActionType.DRAW
                and primary.hand is not None
                and primary.cursor is not None
            ):
                return primary, HandRole.PRIMARY
            if (
                secondary.action == ActionType.DRAW
                and secondary.hand is not None
                and secondary.cursor is not None
            ):
                return secondary, HandRole.SECONDARY
        return None, HandRole.NONE

    def step_canvas(
        self,
        decision: GestureDecision | None,
        role: HandRole,
        scene: DrawingScene,
        manipulator: ShapeManipulator,
        *,
        over_ui: bool,
        dwell_seconds: float,
        now: float,
        confirm_requested: bool = False,
    ) -> CursorSnapshot:
        """Evaluate cursor hover + dwell/confirm selection on canvas objects."""
        if decision is None or decision.cursor is None:
            self.reset_canvas()
            return CursorSnapshot()

        pt = decision.cursor
        if over_ui:
            # Yield canvas hover/dwell while pointer rests over floating UI chrome
            self.reset_canvas()
            return CursorSnapshot(
                point=pt,
                role=role,
                over_ui=True,
                hover_label=self.ui_hover_label,
                dwell_progress=self.ui_dwell_progress,
            )

        self.reset_ui()
        hit = manipulator.hit_test(scene, pt, tolerance=0.060)
        if hit is None:
            self.reset_canvas()
            return CursorSnapshot(point=pt, role=role, over_ui=False)

        target_id = hit.id
        already_selected = hit.selected
        name = hit.shape_type.value.title()

        if self._canvas_target != target_id or self._canvas_anchor is None:
            self._canvas_target = target_id
            self._canvas_anchor = pt
            self._canvas_start_ts = now
            if self._canvas_locked_target != target_id:
                self._canvas_locked_target = None
        else:
            dist = math.hypot(pt.x - self._canvas_anchor.x, pt.y - self._canvas_anchor.y)
            if dist > self.stability_radius_norm:
                # Hand moved significantly within object -> recenter stability timer smoothly
                self._canvas_anchor = pt
                self._canvas_start_ts = now

        if confirm_requested and (now - self._canvas_last_confirm_ts) >= 0.35:
            manipulator.select_object(scene, target_id)
            self._canvas_locked_target = target_id
            self._canvas_last_confirm_ts = now
            return CursorSnapshot(
                point=pt,
                role=role,
                hovered_object_id=target_id,
                hover_label=f"Selected {name}",
                dwell_progress=1.0,
                just_confirmed_object=hit,
            )

        if already_selected or self._canvas_locked_target == target_id or dwell_seconds <= 0.05:
            label = f"{name} (Selected)" if already_selected else f"Hover: {name}"
            return CursorSnapshot(
                point=pt,
                role=role,
                hovered_object_id=target_id,
                hover_label=label,
                dwell_progress=0.0,
            )

        elapsed = max(0.0, now - self._canvas_start_ts)
        progress = min(1.0, elapsed / float(dwell_seconds))
        confirmed_obj: SceneObject | None = None
        if elapsed >= dwell_seconds and (
            now - self._canvas_last_confirm_ts >= self.dwell_cooldown_seconds
        ):
            manipulator.select_object(scene, target_id)
            self._canvas_locked_target = target_id
            self._canvas_last_confirm_ts = now
            confirmed_obj = hit

        return CursorSnapshot(
            point=pt,
            role=role,
            hovered_object_id=target_id,
            hover_label=f"Select {name}",
            dwell_progress=progress,
            just_confirmed_object=confirmed_obj,
        )

    def evaluate_ui_target(
        self,
        target_key: str | None,
        label: str,
        *,
        dwell_seconds: float,
        now: float,
        cooldown_seconds: float | None = None,
        allow_repeat_same_target: bool = False,
    ) -> tuple[bool, float]:
        """
        Update UI dwell timer for a Qt button, color swatch, or color-wheel sector.

        Returns `(should_activate, dwell_progress)` while guaranteeing repeated
        unintended activations cannot occur while resting on the same button.
        """
        if not target_key:
            self._ui_target = None
            self._ui_locked_target = None
            self.ui_hover_label = ""
            self.ui_dwell_progress = 0.0
            return False, 0.0

        self.ui_hover_label = label
        if target_key != self._ui_target:
            self._ui_target = target_key
            self._ui_start_ts = now
            self._ui_locked_target = None
            self.ui_dwell_progress = 0.0
            return False, 0.0

        if self._ui_locked_target == target_key and not allow_repeat_same_target:
            self.ui_dwell_progress = 0.0
            return False, 0.0

        if dwell_seconds <= 0.05:
            self.ui_dwell_progress = 0.0
            return False, 0.0

        elapsed = max(0.0, now - self._ui_start_ts)
        progress = min(1.0, elapsed / float(dwell_seconds))
        self.ui_dwell_progress = progress
        cd = self.dwell_cooldown_seconds if cooldown_seconds is None else float(cooldown_seconds)
        if elapsed >= dwell_seconds and (now - self._ui_last_confirm_ts) >= cd:
            self._ui_last_confirm_ts = now
            if allow_repeat_same_target:
                self._ui_start_ts = now
            else:
                self._ui_locked_target = target_key
            self.ui_dwell_progress = 1.0
            return True, 1.0
        return False, progress
