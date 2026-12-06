"""MediaPipe hand tracking engine with orientation-invariant finger analysis."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Protocol

import cv2
import mediapipe as mp
import numpy as np

from kaido_studio.core.models import HandLandmark, TrackedHand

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
    """MediaPipe Hands wrapper with clean resource teardown."""

    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.72,
        min_tracking_confidence: float = 0.65,
        model_complexity: int = 1,
    ) -> None:
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def detect(self, rgb_image: np.ndarray) -> list[RawHandDetection]:
        if rgb_image is None or rgb_image.size == 0:
            return []
        result = self._hands.process(rgb_image)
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
            self._hands.close()
            self._hands = None  # type: ignore[assignment]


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
        and tip_to_index_mcp > palm_scale * 0.40
        and thumb_straight > 0.15
    )

    finger_triplets = (
        (5, 6, 8),  # Index
        (9, 10, 12),  # Middle
        (13, 14, 16),  # Ring
        (17, 18, 20),  # Pinky
    )
    states: list[bool] = [thumb_extended]
    for mcp_id, pip_id, tip_id in finger_triplets:
        mcp, pip, tip = landmarks[mcp_id], landmarks[pip_id], landmarks[tip_id]
        dist_tip = _dist2d(wrist, tip)
        dist_pip = _dist2d(wrist, pip)
        dist_mcp = _dist2d(wrist, mcp)
        straightness = _cos_angle(mcp, pip, tip)
        is_extended = (
            dist_tip > dist_pip * 1.06 and dist_tip > dist_mcp * 1.22 and straightness > 0.25
        )
        states.append(is_extended)

    return (states[0], states[1], states[2], states[3], states[4])


class HandTracker:
    """High-level MediaPipe hand tracker producing normalized TrackedHand objects."""

    def __init__(
        self,
        landmarker: HandLandmarkerProtocol | None = None,
        max_hands: int = 1,
        min_detection_confidence: float = 0.72,
        min_tracking_confidence: float = 0.65,
    ) -> None:
        self._landmarker: HandLandmarkerProtocol = landmarker or MediaPipeHandLandmarker(
            max_num_hands=max_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process_bgr(
        self, bgr_frame: np.ndarray, timestamp: float | None = None
    ) -> list[TrackedHand]:
        if bgr_frame is None or bgr_frame.size == 0:
            return []
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        return self.process_rgb(rgb, timestamp=timestamp)

    def process_rgb(
        self, rgb_frame: np.ndarray, timestamp: float | None = None
    ) -> list[TrackedHand]:
        ts = time.monotonic() if timestamp is None else timestamp
        raw_hands = self._landmarker.detect(rgb_frame)
        return [self.build_tracked_hand(raw, ts) for raw in raw_hands if len(raw.landmarks) >= 21]

    @staticmethod
    def build_tracked_hand(raw: RawHandDetection, timestamp: float = 0.0) -> TrackedHand:
        lms = raw.landmarks
        wrist = lms[0]
        thumb_tip_lm = lms[4]
        index_tip_lm = lms[8]
        middle_mcp_lm = lms[9]
        middle_tip_lm = lms[12]

        palm_scale = max(_dist2d(wrist, middle_mcp_lm), 1e-4)
        pinch_norm = _dist2d(thumb_tip_lm, index_tip_lm) / palm_scale
        finger_states = compute_finger_states(lms)

        return TrackedHand(
            handedness=raw.handedness,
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
    ) -> np.ndarray:
        """Render subtle futuristic hand skeleton overlay directly onto BGR frame."""
        if not hands or frame is None or frame.size == 0:
            return frame
        h, w = frame.shape[:2]
        for hand in hands:
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand.landmarks]
            for a_idx, b_idx in HAND_CONNECTIONS:
                cv2.line(frame, pts[a_idx], pts[b_idx], (190, 210, 230), 1, cv2.LINE_AA)
            for idx, pt in enumerate(pts):
                is_tip = idx in (4, 8, 12, 16, 20)
                radius = 5 if is_tip else 3
                color = accent_bgr if is_tip else (240, 240, 240)
                cv2.circle(frame, pt, radius, color, -1, cv2.LINE_AA)
        return frame

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> HandTracker:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
