"""Dark Tracking Studio renderer: pure #000000 workspace, One-Euro smoothed skeletons & FX."""

from __future__ import annotations

import cv2
import numpy as np

from kaido_studio.core.models import (
    GestureDecision,
    GestureType,
    HandRole,
    Point2D,
    TrackedHand,
)
from kaido_studio.drawing.smoothing import OneEuroFilter
from kaido_studio.tracking.hand_tracker import HAND_CONNECTIONS

_GESTURE_BADGES: dict[GestureType, str] = {
    GestureType.DRAW: "DRAW",
    GestureType.HOVER_SELECT: "SELECT",
    GestureType.PINCH_DRAG: "GRAB",
    GestureType.ERASE: "ERASE",
    GestureType.COLOR_PANEL: "COLORS",
    GestureType.EFFECT_TOGGLE: "EFFECTS",
    GestureType.OPEN_PALM: "PALM",
}

# Distinct anatomical palettes (BGR) so Right and Left hands stay unmistakable even when swapped.
_RIGHT_STYLE = {
    "glow": (110, 75, 16),
    "bone": (230, 175, 45),
    "joint": (252, 210, 110),
    "tip": (248, 189, 56),  # Cyan #38BDF8
    "core": (255, 255, 255),
}

_LEFT_STYLE = {
    "glow": (75, 32, 115),
    "bone": (175, 95, 225),
    "joint": (215, 150, 245),
    "tip": (153, 72, 236),  # Neon Pink-Violet #EC4899
    "core": (255, 255, 255),
}

_UNKNOWN_STYLE = {
    "glow": (70, 75, 85),
    "bone": (180, 190, 205),
    "joint": (215, 225, 235),
    "tip": (240, 240, 245),
    "core": (255, 255, 255),
}


class DarkStudioRenderer:
    """
    Renders pure black (#000000) tracking studio frames completely isolated from camera pixels.

    Reuses pre-allocated per-joint `OneEuroFilter` instances (21 per anatomical hand side) for
    low-jitter, zero-lag skeleton animation, resetting filters immediately when a hand vanishes.
    """

    def __init__(
        self,
        *,
        min_cutoff: float = 2.2,
        beta: float = 7.0,
        d_cutoff: float = 1.0,
    ) -> None:
        self._min_cutoff = float(min_cutoff)
        self._beta = float(beta)
        self._d_cutoff = float(d_cutoff)
        self._joint_filters: dict[str, list[OneEuroFilter]] = {
            "Right": self._create_hand_filter_pool(),
            "Left": self._create_hand_filter_pool(),
        }
        self._active_sides: set[str] = set()

    def _create_hand_filter_pool(self) -> list[OneEuroFilter]:
        return [
            OneEuroFilter(
                min_cutoff=self._min_cutoff,
                beta=self._beta,
                d_cutoff=self._d_cutoff,
            )
            for _ in range(21)
        ]

    def reset(self) -> None:
        """Clear all landmark smoothing filters (e.g. on mode transition)."""
        for pool in self._joint_filters.values():
            for flt in pool:
                flt.reset()
        self._active_sides.clear()

    def reset_side(self, side: str) -> None:
        """Immediately purge smoothing memory for a single missing hand to prevent ghosting."""
        pool = self._joint_filters.get(side)
        if pool is not None:
            for flt in pool:
                flt.reset()
        self._active_sides.discard(side)

    def sync_missing_hands(self, hands: list[TrackedHand]) -> None:
        """Reset smoother state immediately for any hand side absent in the current frame."""
        present = {h.handedness for h in hands if h.handedness in ("Right", "Left")}
        for side in ("Right", "Left"):
            if side not in present and side in self._active_sides:
                self.reset_side(side)
        self._active_sides = present

    def render_backdrop(self, width: int, height: int) -> np.ndarray:
        """Return a fresh writable pure #000000 BGR canvas without touching any camera pixels."""
        w = max(1, int(width))
        h = max(1, int(height))
        return np.zeros((h, w, 3), dtype=np.uint8)

    def _smooth_hand_points(
        self,
        hand: TrackedHand,
        width: int,
        height: int,
        timestamp: float,
    ) -> list[tuple[int, int]]:
        side = hand.handedness if hand.handedness in self._joint_filters else ""
        pool = self._joint_filters.get(side)
        pts: list[tuple[int, int]] = []
        max_x = max(0, width - 1)
        max_y = max(0, height - 1)
        ts = timestamp if timestamp > 0.0 else hand.timestamp

        for idx, lm in enumerate(hand.landmarks[:21]):
            raw_pt = Point2D(lm.x, lm.y, timestamp=ts)
            if pool is not None and idx < len(pool):
                filtered = pool[idx].filter(raw_pt)
                nx, ny = filtered.x, filtered.y
            else:
                nx, ny = raw_pt.x, raw_pt.y
            px = max(0, min(max_x, int(round(nx * width))))
            py = max(0, min(max_y, int(round(ny * height))))
            pts.append((px, py))
        return pts

    @staticmethod
    def _style_for_side(handedness: str) -> dict[str, tuple[int, int, int]]:
        if handedness == "Right":
            return _RIGHT_STYLE
        if handedness == "Left":
            return _LEFT_STYLE
        return _UNKNOWN_STYLE

    @staticmethod
    def _decision_for_hand(
        hand: TrackedHand,
        primary_decision: GestureDecision | None,
        secondary_decision: GestureDecision | None,
    ) -> GestureDecision | None:
        if hand.role == HandRole.PRIMARY and primary_decision is not None:
            return primary_decision
        if hand.role == HandRole.SECONDARY and secondary_decision is not None:
            return secondary_decision
        for dec in (primary_decision, secondary_decision):
            if dec is not None and dec.hand_side == hand.handedness:
                return dec
        return None

    def render_hands(
        self,
        frame_bgr: np.ndarray,
        hands: list[TrackedHand],
        *,
        primary_decision: GestureDecision | None = None,
        secondary_decision: GestureDecision | None = None,
        timestamp: float = 0.0,
        show_gestures: bool = True,
        avoid_rects_norm: list[tuple[float, float, float, float]] | None = None,
    ) -> np.ndarray:
        """
        Render smoothed 21-point dual-hand skeletons and gesture indicators onto `frame_bgr`.

        Missing hands trigger immediate filter reset and produce zero rendered artifacts.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return frame_bgr

        self.sync_missing_hands(hands)
        if not hands:
            return frame_bgr

        h, w = frame_bgr.shape[:2]
        scale = max(0.75, min(1.6, min(w, h) / 720.0))
        glow_thick = max(3, int(round(4 * scale)))
        bone_thick = max(1, int(round(2 * scale)))

        for hand in hands:
            if len(hand.landmarks) < 21:
                continue
            pts = self._smooth_hand_points(hand, w, h, timestamp)
            style = self._style_for_side(hand.handedness)
            decision = self._decision_for_hand(hand, primary_decision, secondary_decision)

            # 1. Soft outer luminescence pass for bone connections on pure #000000
            for a_idx, b_idx in HAND_CONNECTIONS:
                cv2.line(
                    frame_bgr,
                    pts[a_idx],
                    pts[b_idx],
                    style["glow"],
                    glow_thick,
                    cv2.LINE_AA,
                )

            # 2. Crisp core skeletal links
            for a_idx, b_idx in HAND_CONNECTIONS:
                cv2.line(
                    frame_bgr,
                    pts[a_idx],
                    pts[b_idx],
                    style["bone"],
                    bone_thick,
                    cv2.LINE_AA,
                )

            # 3. Landmark joints (21 points) & distinct fingertips
            base_r = max(2, int(round(3 * scale)))
            tip_r = max(4, int(round(5 * scale)))
            for idx, pt in enumerate(pts):
                if idx in (4, 8, 12, 16, 20):
                    cv2.circle(frame_bgr, pt, tip_r + 2, style["glow"], -1, cv2.LINE_AA)
                    cv2.circle(frame_bgr, pt, tip_r, style["tip"], -1, cv2.LINE_AA)
                    cv2.circle(frame_bgr, pt, max(1, tip_r - 3), style["core"], -1, cv2.LINE_AA)
                else:
                    r = base_r + 1 if idx == 0 else base_r
                    cv2.circle(frame_bgr, pt, r, style["joint"], -1, cv2.LINE_AA)

            # 4. Gesture visual indicator & wrist tag
            if show_gestures:
                self._render_gesture_indicator(
                    frame_bgr,
                    hand,
                    pts,
                    style,
                    decision,
                    w,
                    h,
                    scale,
                    avoid_rects_norm or (),
                )

        return frame_bgr

    @staticmethod
    def _point_in_rects(
        x_px: int,
        y_px: int,
        width: int,
        height: int,
        rects: tuple[tuple[float, float, float, float], ...]
        | list[tuple[float, float, float, float]],
    ) -> bool:
        if not rects:
            return False
        nx = x_px / max(1.0, float(width))
        ny = y_px / max(1.0, float(height))
        for x0, y0, x1, y1 in rects:
            if x0 <= nx <= x1 and y0 <= ny <= y1:
                return True
        return False

    def _render_gesture_indicator(
        self,
        frame_bgr: np.ndarray,
        hand: TrackedHand,
        pts: list[tuple[int, int]],
        style: dict[str, tuple[int, int, int]],
        decision: GestureDecision | None,
        width: int,
        height: int,
        scale: float,
        avoid_rects: tuple[tuple[float, float, float, float], ...]
        | list[tuple[float, float, float, float]],
    ) -> None:
        wrist = pts[0]
        thumb_tip = pts[4]
        index_tip = pts[8]
        palm = pts[9]

        gesture = decision.gesture if decision is not None else GestureType.NONE

        if gesture == GestureType.PINCH_DRAG:
            cv2.line(frame_bgr, thumb_tip, index_tip, style["core"], 2, cv2.LINE_AA)
            mid = ((thumb_tip[0] + index_tip[0]) // 2, (thumb_tip[1] + index_tip[1]) // 2)
            cv2.circle(frame_bgr, mid, max(7, int(round(9 * scale))), style["tip"], 2, cv2.LINE_AA)
        elif gesture == GestureType.DRAW:
            cv2.circle(
                frame_bgr, index_tip, max(8, int(round(10 * scale))), style["tip"], 2, cv2.LINE_AA
            )
        elif gesture == GestureType.ERASE:
            cv2.circle(
                frame_bgr, palm, max(12, int(round(14 * scale))), style["tip"], 2, cv2.LINE_AA
            )
        elif gesture in (GestureType.COLOR_PANEL, GestureType.EFFECT_TOGGLE, GestureType.OPEN_PALM):
            r = max(12, int(round(15 * scale)))
            cv2.circle(frame_bgr, palm, r, style["tip"], 1, cv2.LINE_AA)
            if decision is not None and 0.0 < decision.stability_progress < 1.0:
                end_angle = int(round(360.0 * decision.stability_progress))
                cv2.ellipse(
                    frame_bgr,
                    palm,
                    (r + 4, r + 4),
                    -90,
                    0,
                    end_angle,
                    style["core"],
                    2,
                    cv2.LINE_AA,
                )

        # Compact role + gesture tag anchored below/beside wrist away from floating UI panels
        side_short = (
            "R" if hand.handedness == "Right" else ("L" if hand.handedness == "Left" else "?")
        )
        role_short = (
            "P"
            if hand.role == HandRole.PRIMARY
            else ("S" if hand.role == HandRole.SECONDARY else "-")
        )
        badge_word = _GESTURE_BADGES.get(gesture, "")
        label = f"{side_short}[{role_short}] {badge_word}".strip()

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.44 * scale
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, 1)
        pad_x, pad_y = 7, 4
        box_w = tw + pad_x * 2
        box_h = th + baseline + pad_y * 2

        candidates = (
            (wrist[0] - box_w // 2, wrist[1] + 16),
            (wrist[0] - box_w // 2, max(14, pts[12][1] - box_h - 14)),
            (wrist[0] + 18, wrist[1] - box_h // 2),
            (wrist[0] - box_w - 18, wrist[1] - box_h // 2),
        )
        chosen_x = max(12, min(width - box_w - 12, candidates[0][0]))
        chosen_y = max(12, min(height - box_h - 12, candidates[0][1]))
        for cx, cy in candidates:
            rx = max(12, min(width - box_w - 12, cx))
            ry = max(12, min(height - box_h - 12, cy))
            mid_x = rx + box_w // 2
            mid_y = ry + box_h // 2
            # Skip candidates whose box corners or center fall inside UI overlay panels
            if not (
                self._point_in_rects(rx, ry, width, height, avoid_rects)
                or self._point_in_rects(rx + box_w, ry + box_h, width, height, avoid_rects)
                or self._point_in_rects(mid_x, mid_y, width, height, avoid_rects)
            ):
                chosen_x, chosen_y = rx, ry
                break

        # Subtle semi-translucent pill border & text (keeps #000000 backdrop clean)
        cv2.rectangle(
            frame_bgr,
            (chosen_x, chosen_y),
            (chosen_x + box_w, chosen_y + box_h),
            (10, 12, 16),
            -1,
        )
        cv2.rectangle(
            frame_bgr,
            (chosen_x, chosen_y),
            (chosen_x + box_w, chosen_y + box_h),
            style["bone"],
            1,
            cv2.LINE_AA,
        )
        text_pos = (chosen_x + pad_x, chosen_y + pad_y + th)
        cv2.putText(frame_bgr, label, text_pos, font, font_scale, style["core"], 1, cv2.LINE_AA)
