"""MediaPipe hand tracking engine with orientation-invariant finger analysis and role assignment."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Protocol

import cv2
import mediapipe as mp
import numpy as np

from kaido_studio.core.logging_config import LogRateLimiter
from kaido_studio.core.models import (
    HandAssignment,
    HandLandmark,
    HandRole,
    Point2D,
    TrackedHand,
)

DIAG_LOGGER = logging.getLogger("kaido_studio.diagnostic")
LOGGER = logging.getLogger("kaido_studio.tracking")
_TRACK_ERR_LIMITER = LogRateLimiter(cooldown_seconds=5.0)

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
)


@dataclass(slots=True)
class RawHandDetection:
    """Backend-agnostic raw hand detection output."""

    handedness: str
    confidence: float
    landmarks: list[HandLandmark]


class HandLandmarkerProtocol(Protocol):
    """Protocol enabling deterministic unit testing without live MediaPipe calls."""

    def detect(self, rgb_image: np.ndarray) -> list[RawHandDetection]: ...

    def close(self) -> None: ...


class MediaPipeHandLandmarker:
    """MediaPipe Hands wrapper with configurable max_num_hands and clean resource teardown."""

    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.62,
        min_tracking_confidence: float = 0.55,
        model_complexity: int = 1,
    ) -> None:
        self._mp_hands = mp.solutions.hands
        self._static_image_mode = static_image_mode
        self._max_num_hands = max(1, min(2, int(max_num_hands)))
        self._min_detection_confidence = min_detection_confidence
        self._min_tracking_confidence = min_tracking_confidence
        self._model_complexity = model_complexity
        self.init_error: str = ""
        self.available: bool = False
        self._hands = self._create_hands()

    def _create_hands(self):
        try:
            hands = self._mp_hands.Hands(
                static_image_mode=self._static_image_mode,
                max_num_hands=self._max_num_hands,
                model_complexity=self._model_complexity,
                min_detection_confidence=self._min_detection_confidence,
                min_tracking_confidence=self._min_tracking_confidence,
            )
            self.available = True
            self.init_error = ""
            LOGGER.info(
                "MediaPipe Hands initialized (max_hands=%d, complexity=%d).",
                self._max_num_hands,
                self._model_complexity,
            )
            return hands
        except Exception as exc:
            self.available = False
            self.init_error = (
                "Hand tracking failed to initialize — mouse and stylus mode remains active."
            )
            LOGGER.exception("MediaPipe Hands initialization failed: %s", exc)
            return None

    def set_max_hands(self, max_num_hands: int) -> None:
        target = max(1, min(2, int(max_num_hands)))
        if target == self._max_num_hands and self._hands is not None:
            return
        self.close()
        self._max_num_hands = target
        self._hands = self._create_hands()

    def set_model_complexity(self, model_complexity: int) -> None:
        target = 0 if int(model_complexity) <= 0 else 1
        if target == self._model_complexity and self._hands is not None:
            return
        self.close()
        self._model_complexity = target
        self._hands = self._create_hands()

    def detect(self, rgb_image: np.ndarray) -> list[RawHandDetection]:
        if rgb_image is None or rgb_image.size == 0 or self._hands is None:
            return []
        try:
            result = self._hands.process(rgb_image)
        except Exception as exc:
            if _TRACK_ERR_LIMITER.should_log("mediapipe_detect_exc"):
                LOGGER.warning("MediaPipe detect error (skipping frame): %s", exc)
            return []
        if not result.multi_hand_landmarks:
            return []

        detections: list[RawHandDetection] = []
        handedness_list = result.multi_handedness or []
        for idx, hand_lms in enumerate(result.multi_hand_landmarks):
            label = "Unknown"
            score = 1.0
            if idx < len(handedness_list) and handedness_list[idx].classification:
                cls = handedness_list[idx].classification[0]
                label = str(cls.label or "Unknown")
                score = float(cls.score)

            landmarks = [
                HandLandmark(
                    id=lm_id,
                    x=float(lm.x),
                    y=float(lm.y),
                    z=float(lm.z),
                )
                for lm_id, lm in enumerate(hand_lms.landmark)
            ]
            detections.append(
                RawHandDetection(
                    handedness=label,
                    confidence=score,
                    landmarks=landmarks,
                )
            )
        return detections

    def close(self) -> None:
        if self._hands is not None:
            try:
                self._hands.close()
            except Exception as exc:
                LOGGER.warning("Error closing MediaPipe Hands instance: %s", exc)
            finally:
                self._hands = None  # type: ignore[assignment]
                self.available = False


def normalize_handedness(label: str, *, mirrored: bool = True) -> str:
    """
    Normalize MediaPipe handedness to the user's true physical hand side.

    MediaPipe Hands expects a horizontally flipped (mirrored) selfie frame. When
    `mirrored=False`, Left and Right must be inverted so physical Right stays Right.
    """
    clean = (label or "").strip().capitalize()
    if clean not in ("Right", "Left"):
        return "Unknown"
    if mirrored:
        return clean
    return "Left" if clean == "Right" else "Right"


def _dist2d(a: HandLandmark, b: HandLandmark) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _cos_angle(a: HandLandmark, b: HandLandmark, c: HandLandmark) -> float:
    """Cosine of alignment between vectors (b - a) and (c - b); +1 means straight."""
    v1x, v1y = b.x - a.x, b.y - a.y
    v2x, v2y = c.x - b.x, c.y - b.y
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    return (v1x * v2x + v1y * v2y) / (n1 * n2)


def compute_finger_states(landmarks: list[HandLandmark]) -> tuple[bool, bool, bool, bool, bool]:
    """
    Compute extension state for (thumb, index, middle, ring, pinky).

    Uses orientation-invariant wrist-radial distance ratios and joint alignment
    cosines rather than raw screen-Y/X inequalities from legacy classHand.py.
    """
    if len(landmarks) < 21:
        return (False, False, False, False, False)

    wrist = landmarks[0]
    index_mcp = landmarks[5]
    middle_mcp = landmarks[9]
    pinky_mcp = landmarks[17]
    palm_scale = max(_dist2d(wrist, middle_mcp), 1e-4)

    # Thumb: handedness-agnostic abduction + extension check against palm base.
    thumb_cmc, thumb_mcp, thumb_ip, thumb_tip = (
        landmarks[1],
        landmarks[2],
        landmarks[3],
        landmarks[4],
    )
    tip_to_pinky = _dist2d(thumb_tip, pinky_mcp)
    ip_to_pinky = _dist2d(thumb_ip, pinky_mcp)
    tip_to_index_mcp = _dist2d(thumb_tip, index_mcp)
    thumb_straight = _cos_angle(thumb_cmc, thumb_mcp, thumb_tip)
    thumb_extended = (
        tip_to_pinky > ip_to_pinky * 1.05
        and tip_to_index_mcp > palm_scale * 0.46
        and thumb_straight > 0.15
    )

    finger_triplets = (
        (5, 6, 8),  # Index
        (9, 10, 12),  # Middle
        (13, 14, 16),  # Ring
        (17, 18, 20),  # Pinky
    )
    states: list[bool] = [thumb_extended]
    index_tip_wrist = _dist2d(wrist, landmarks[8])
    for f_pos, (mcp_id, pip_id, tip_id) in enumerate(finger_triplets):
        mcp, pip, tip = landmarks[mcp_id], landmarks[pip_id], landmarks[tip_id]
        dist_tip = _dist2d(wrist, tip)
        dist_pip = _dist2d(wrist, pip)
        dist_mcp = _dist2d(wrist, mcp)
        straightness = _cos_angle(mcp, pip, tip)
        if f_pos == 0:
            is_extended = (
                dist_tip > dist_pip * 1.035 and dist_tip > dist_mcp * 1.20 and straightness > 0.24
            )
        else:
            # Non-index fingers require cleaner straightening so relaxed curled middle fingers
            # while pointing the index finger never falsely trigger 2-finger Select mode.
            is_extended = (
                dist_tip > dist_pip * 1.06 and dist_tip > dist_mcp * 1.24 and straightness > 0.36
            )
            if (
                is_extended
                and f_pos == 1
                and states[1]
                and dist_tip < index_tip_wrist * 0.72
                and straightness < 0.72
            ):
                is_extended = False
        states.append(is_extended)

    return (states[0], states[1], states[2], states[3], states[4])


class HandAssignmentManager:
    """
    Assigns detected hands to Right/Left anatomical sides and Primary/Secondary roles.

    Never depends on MediaPipe's returned list ordering. Uses spatial continuity and
    flicker grace counters to suppress transient single-frame handedness swaps.
    """

    def __init__(
        self,
        *,
        primary_side: str = "Right",
        enable_dual_hand: bool = True,
        handedness_grace_frames: int = 3,
    ) -> None:
        self.enable_dual_hand = bool(enable_dual_hand)
        self.handedness_grace_frames = max(1, int(handedness_grace_frames))
        self.primary_side: str = "Left" if primary_side == "Left" else "Right"
        self.secondary_side: str = "Right" if self.primary_side == "Left" else "Left"

        self._last_palms: dict[str, Point2D] = {}
        self._missing_streak: dict[str, int] = {"Right": 0, "Left": 0}
        self._flip_candidate: dict[str, tuple[str, int]] = {}

    def set_primary_side(self, side: str) -> None:
        norm = "Left" if str(side).strip().capitalize() == "Left" else "Right"
        self.primary_side = norm
        self.secondary_side = "Right" if norm == "Left" else "Left"

    def swap_roles(self) -> str:
        self.set_primary_side(self.secondary_side)
        return self.primary_side

    def set_dual_hand_enabled(self, enabled: bool) -> None:
        self.enable_dual_hand = bool(enabled)

    def reset(self) -> None:
        self._last_palms.clear()
        self._missing_streak = {"Right": 0, "Left": 0}
        self._flip_candidate.clear()

    def assign(self, hands: list[TrackedHand]) -> HandAssignment:
        right_hand: TrackedHand | None = None
        left_hand: TrackedHand | None = None

        if len(hands) == 1:
            h = hands[0]
            resolved_side = self._resolve_single_hand_side(h)
            h.handedness = resolved_side
            if resolved_side == "Right":
                right_hand = h
            elif resolved_side == "Left":
                left_hand = h
        elif len(hands) >= 2:
            right_hand, left_hand = self._resolve_two_hands(hands[:2])

        # Update spatial history & missing streaks
        for side, hand_obj in (("Right", right_hand), ("Left", left_hand)):
            if hand_obj is not None:
                self._last_palms[side] = hand_obj.palm_center
                self._missing_streak[side] = 0
                hand_obj.role = HandRole.NONE
            else:
                self._missing_streak[side] += 1
                if self._missing_streak[side] > 12:
                    self._last_palms.pop(side, None)
                    self._flip_candidate.pop(side, None)

        if self.enable_dual_hand:
            primary = right_hand if self.primary_side == "Right" else left_hand
            secondary = left_hand if self.primary_side == "Right" else right_hand
        else:
            # Single-hand mode: prefer configured primary side, else use the single visible hand
            preferred = right_hand if self.primary_side == "Right" else left_hand
            fallback = left_hand if self.primary_side == "Right" else right_hand
            primary = preferred or fallback
            secondary = None

        if primary is not None:
            primary.role = HandRole.PRIMARY
        if secondary is not None:
            secondary.role = HandRole.SECONDARY

        assignment = HandAssignment(
            right_hand=right_hand,
            left_hand=left_hand,
            primary_hand=primary,
            secondary_hand=secondary,
            primary_side=self.primary_side,
            secondary_side=self.secondary_side,
        )
        if DIAG_LOGGER.isEnabledFor(logging.DEBUG):
            DIAG_LOGGER.debug(
                "Assigner in=%d -> R=%s L=%s | Primary=%s(%s) Secondary=%s(%s)",
                len(hands),
                right_hand is not None,
                left_hand is not None,
                self.primary_side,
                primary is not None,
                self.secondary_side,
                secondary is not None,
            )
        return assignment

    def _resolve_single_hand_side(self, hand: TrackedHand) -> str:
        raw_side = hand.handedness if hand.handedness in ("Right", "Left") else "Unknown"
        if raw_side == "Unknown":
            # Infer from closest persistent palm if recently visible
            best_side = "Unknown"
            best_dist = 0.14
            for side, prev_pt in self._last_palms.items():
                d = hand.palm_center.distance_to(prev_pt)
                if d < best_dist:
                    best_dist = d
                    best_side = side
            return best_side if best_side != "Unknown" else self.primary_side

        other_side = "Left" if raw_side == "Right" else "Right"
        # Suppress sudden low-confidence 1-2 frame handedness flip if same spatial hand stayed put
        prev_other = self._last_palms.get(other_side)
        prev_raw = self._last_palms.get(raw_side)
        raw_far_or_absent = prev_raw is None or (
            self._missing_streak[raw_side] >= 1 and hand.palm_center.distance_to(prev_raw) > 0.14
        )
        if (
            prev_other is not None
            and raw_far_or_absent
            and self._missing_streak[other_side] <= self.handedness_grace_frames
            and hand.confidence < 0.85
            and hand.palm_center.distance_to(prev_other) < 0.055
        ):
            cand, count = self._flip_candidate.get(other_side, (raw_side, 0))
            count = count + 1 if cand == raw_side else 1
            self._flip_candidate[other_side] = (raw_side, count)
            if count < self.handedness_grace_frames:
                return other_side
            self._flip_candidate.pop(other_side, None)
        else:
            self._flip_candidate.pop(raw_side, None)
            self._flip_candidate.pop(other_side, None)

        return raw_side

    def _resolve_two_hands(
        self, pair: list[TrackedHand]
    ) -> tuple[TrackedHand | None, TrackedHand | None]:
        h0, h1 = pair[0], pair[1]
        s0 = h0.handedness if h0.handedness in ("Right", "Left") else "Unknown"
        s1 = h1.handedness if h1.handedness in ("Right", "Left") else "Unknown"

        if s0 == "Right" and s1 == "Left":
            return h0, h1
        if s0 == "Left" and s1 == "Right":
            return h1, h0

        # Disambiguate duplicate or Unknown labels via spatial continuity (even with 1 prior palm)
        prev_r = self._last_palms.get("Right")
        prev_l = self._last_palms.get("Left")
        if prev_r is not None and prev_l is not None:
            cost_0r_1l = h0.palm_center.distance_to(prev_r) + h1.palm_center.distance_to(prev_l)
            cost_1r_0l = h1.palm_center.distance_to(prev_r) + h0.palm_center.distance_to(prev_l)
            if cost_0r_1l <= cost_1r_0l:
                h0.handedness = "Right"
                h1.handedness = "Left"
                return h0, h1
            h1.handedness = "Right"
            h0.handedness = "Left"
            return h1, h0
        if prev_r is not None:
            if h0.palm_center.distance_to(prev_r) <= h1.palm_center.distance_to(prev_r):
                h0.handedness = "Right"
                h1.handedness = "Left"
                return h0, h1
            h1.handedness = "Right"
            h0.handedness = "Left"
            return h1, h0
        if prev_l is not None:
            if h0.palm_center.distance_to(prev_l) <= h1.palm_center.distance_to(prev_l):
                h0.handedness = "Left"
                h1.handedness = "Right"
                return h1, h0
            h1.handedness = "Left"
            h0.handedness = "Right"
            return h0, h1

        # Fallback without prior spatial memory: keep highest confidence on declared side
        if s0 == s1 and s0 in ("Right", "Left"):
            first, second = (h0, h1) if h0.confidence >= h1.confidence else (h1, h0)
            if s0 == "Right":
                first.handedness = "Right"
                second.handedness = "Left"
                return first, second
            first.handedness = "Left"
            second.handedness = "Right"
            return second, first

        # One known + one unknown
        if s0 == "Right":
            h1.handedness = "Left"
            return h0, h1
        if s0 == "Left":
            h1.handedness = "Right"
            return h1, h0
        if s1 == "Right":
            h0.handedness = "Left"
            return h1, h0
        if s1 == "Left":
            h0.handedness = "Right"
            return h0, h1

        h0.handedness = "Right"
        h1.handedness = "Left"
        return h0, h1


class HandTracker:
    """High-level MediaPipe hand tracker producing normalized TrackedHand objects."""

    def __init__(
        self,
        landmarker: HandLandmarkerProtocol | None = None,
        max_hands: int = 2,
        min_detection_confidence: float = 0.62,
        min_tracking_confidence: float = 0.55,
        model_complexity: int = 1,
        max_process_width: int = 640,
    ) -> None:
        self._landmarker: HandLandmarkerProtocol = landmarker or MediaPipeHandLandmarker(
            max_num_hands=max_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            model_complexity=model_complexity,
        )
        self.max_process_width: int = max(0, int(max_process_width))

    @property
    def is_available(self) -> bool:
        return bool(getattr(self._landmarker, "available", True))

    @property
    def init_error(self) -> str:
        return str(getattr(self._landmarker, "init_error", ""))

    def set_max_hands(self, max_hands: int) -> None:
        setter = getattr(self._landmarker, "set_max_hands", None)
        if callable(setter):
            setter(max_hands)

    def set_model_complexity(self, model_complexity: int) -> None:
        setter = getattr(self._landmarker, "set_model_complexity", None)
        if callable(setter):
            setter(model_complexity)

    def set_max_process_width(self, max_width: int) -> None:
        self.max_process_width = max(0, int(max_width))

    def process_bgr(
        self,
        bgr_frame: np.ndarray,
        timestamp: float | None = None,
        *,
        mirrored: bool = True,
    ) -> list[TrackedHand]:
        if bgr_frame is None or bgr_frame.size == 0:
            return []
        h, w = bgr_frame.shape[:2]
        if self.max_process_width > 0 and w > self.max_process_width:
            scale = self.max_process_width / float(w)
            new_w = self.max_process_width
            new_h = max(1, int(round(h * scale)))
            bgr_proc = cv2.resize(bgr_frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            bgr_proc = bgr_frame
        rgb = cv2.cvtColor(bgr_proc, cv2.COLOR_BGR2RGB)
        return self.process_rgb(rgb, timestamp=timestamp, mirrored=mirrored)

    def process_rgb(
        self,
        rgb_frame: np.ndarray,
        timestamp: float | None = None,
        *,
        mirrored: bool = True,
    ) -> list[TrackedHand]:
        ts = time.monotonic() if timestamp is None else timestamp
        try:
            raw_hands = self._landmarker.detect(rgb_frame)
        except Exception as exc:
            if _TRACK_ERR_LIMITER.should_log("landmarker_detect_exc"):
                LOGGER.warning("Hand landmarker detect failure: %s", exc)
            return []
        raw_valid = [raw for raw in raw_hands if len(raw.landmarks) >= 21]
        tracked = [self.build_tracked_hand(raw, ts, mirrored=mirrored) for raw in raw_valid]
        if DIAG_LOGGER.isEnabledFor(logging.DEBUG):
            summary = [
                (
                    raw.handedness,
                    round(raw.confidence, 2),
                    round(h.palm_center.x, 2),
                    round(h.palm_center.y, 2),
                    h.handedness,
                )
                for raw, h in zip(raw_valid, tracked, strict=True)
            ]
            DIAG_LOGGER.debug(
                "MediaPipe raw=%d tracked=%d mirrored=%s details=%s",
                len(raw_hands),
                len(tracked),
                mirrored,
                summary,
            )
        return tracked

    @staticmethod
    def build_tracked_hand(
        raw: RawHandDetection,
        timestamp: float = 0.0,
        *,
        mirrored: bool = True,
    ) -> TrackedHand:
        lms = raw.landmarks
        wrist = lms[0]
        thumb_tip_lm = lms[4]
        index_tip_lm = lms[8]
        middle_mcp_lm = lms[9]
        middle_tip_lm = lms[12]

        palm_scale = max(_dist2d(wrist, middle_mcp_lm), 1e-4)
        pinch_norm = _dist2d(thumb_tip_lm, index_tip_lm) / palm_scale
        finger_states = compute_finger_states(lms)
        handedness = normalize_handedness(raw.handedness, mirrored=mirrored)

        return TrackedHand(
            handedness=handedness,
            confidence=raw.confidence,
            landmarks=lms,
            finger_states=finger_states,
            palm_center=middle_mcp_lm.as_point(timestamp),
            palm_scale=palm_scale,
            pinch_distance_norm=pinch_norm,
            index_tip=index_tip_lm.as_point(timestamp),
            thumb_tip=thumb_tip_lm.as_point(timestamp),
            middle_tip=middle_tip_lm.as_point(timestamp),
            timestamp=timestamp,
        )

    @staticmethod
    def draw_overlay(
        frame: np.ndarray,
        hands: list[TrackedHand],
        accent_bgr: tuple[int, int, int] = (248, 189, 56),
        secondary_bgr: tuple[int, int, int] = (247, 85, 168),
    ) -> np.ndarray:
        """Render futuristic hand skeleton overlay with distinct Primary/Secondary styling."""
        if not hands or frame is None or frame.size == 0:
            return frame
        h, w = frame.shape[:2]
        for hand in hands:
            tip_color = secondary_bgr if hand.role == HandRole.SECONDARY else accent_bgr
            line_color = (180, 175, 225) if hand.role == HandRole.SECONDARY else (190, 210, 230)
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand.landmarks]
            for a_idx, b_idx in HAND_CONNECTIONS:
                cv2.line(frame, pts[a_idx], pts[b_idx], line_color, 1, cv2.LINE_AA)
            for idx, pt in enumerate(pts):
                is_tip = idx in (4, 8, 12, 16, 20)
                radius = 5 if is_tip else 3
                color = tip_color if is_tip else (240, 240, 240)
                cv2.circle(frame, pt, radius, color, -1, cv2.LINE_AA)
        return frame

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> HandTracker:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
