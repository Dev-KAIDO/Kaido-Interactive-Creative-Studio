"""Lightweight hand-tracking calibration workflow with sample validation and safe bounds."""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum

from kaido_studio.config.settings import CalibrationSettings, GestureSettings
from kaido_studio.core.models import Point2D, TrackedHand


class CalibrationPhase(str, Enum):
    """Finite state machine phases for interactive hand calibration."""

    IDLE = "idle"
    STEADY_OPEN = "steady_open"
    PINCH_POSE = "pinch_pose"
    COMPLETED = "completed"
    REJECTED = "rejected"
    CANCELLED = "cancelled"


@dataclass(slots=True)
class CalibrationSnapshot:
    """Live telemetry snapshot for calibration dialogs and canvas HUD."""

    phase: CalibrationPhase = CalibrationPhase.IDLE
    progress: float = 0.0
    message: str = "Calibration idle"
    detail: str = ""
    samples_collected: int = 0
    samples_target: int = 0
    live_confidence: float = 0.0
    live_jitter: float = 0.0
    live_pinch_ratio: float = 0.0
    result: CalibrationSettings | None = None
    recommended_stabilization_frames: int = 3
    rejection_reason: str = ""


class HandCalibrator:
    """
    Reuses existing MediaPipe TrackedHand detections to adapt thresholds to the user's setup.

    Measures:
    - Detection confidence reliability
    - Normalized landmark RMS jitter while holding steady
    - Neutral open vs thumb-index pinch ratio contrast
    - Natural dual-hand spatial separation (when two hands are present)
    """

    MIN_CONFIDENCE_SAMPLE = 0.56
    MIN_ACCEPTABLE_AVG_CONFIDENCE = 0.60
    MAX_ACCEPTABLE_RMS_JITTER = 0.045
    MIN_PINCH_CONTRAST = 0.08

    def __init__(
        self,
        *,
        open_target_samples: int = 12,
        pinch_target_samples: int = 10,
        max_pinch_attempts: int = 36,
        phase_timeout_seconds: float = 18.0,
    ) -> None:
        self.open_target_samples = max(4, int(open_target_samples))
        self.pinch_target_samples = max(4, int(pinch_target_samples))
        self.max_pinch_attempts = max(self.pinch_target_samples + 4, int(max_pinch_attempts))
        self.phase_timeout_seconds = max(5.0, float(phase_timeout_seconds))
        self._reset_internal()

    def _reset_internal(self) -> None:
        self.phase: CalibrationPhase = CalibrationPhase.IDLE
        self._phase_start_ts: float = 0.0
        self._open_pinches: list[float] = []
        self._open_confs: list[float] = []
        self._open_tips: list[Point2D] = []
        self._dual_spans: list[float] = []
        self._pinch_ratios: list[float] = []
        self._pinch_confs: list[float] = []
        self._rejected_low_conf: int = 0
        self._pinch_attempts: int = 0
        self._last_conf: float = 0.0
        self._last_pinch: float = 0.0
        self._last_jitter: float = 0.0
        self._result: CalibrationSettings | None = None
        self._recommended_stab: int = 3
        self._rejection_reason: str = ""

    @property
    def is_running(self) -> bool:
        return self.phase in (CalibrationPhase.STEADY_OPEN, CalibrationPhase.PINCH_POSE)

    def start(self, timestamp: float | None = None) -> CalibrationSnapshot:
        """Start or restart the two-step hand calibration procedure."""
        now = time.monotonic() if timestamp is None else timestamp
        self._reset_internal()
        self.phase = CalibrationPhase.STEADY_OPEN
        self._phase_start_ts = now
        return self.snapshot()

    def cancel(self) -> CalibrationSnapshot:
        """Cancel active calibration cleanly without overwriting stored calibration settings."""
        if self.is_running or self.phase == CalibrationPhase.REJECTED:
            self.phase = CalibrationPhase.CANCELLED
        return self.snapshot()

    def reset_to_idle(self) -> CalibrationSnapshot:
        """Clear transient calibration state back to IDLE."""
        self._reset_internal()
        return self.snapshot()

    @staticmethod
    def build_default_settings() -> CalibrationSettings:
        """Return safe uncalibrated baseline values."""
        return CalibrationSettings()

    @staticmethod
    def apply_to_settings(
        calibrated: CalibrationSettings,
        gesture_settings: GestureSettings,
    ) -> CalibrationSettings:
        """Synchronize calibrated values into live GestureSettings cleanly."""
        gesture_settings.pinch_enter_ratio = calibrated.pinch_enter_ratio
        gesture_settings.pinch_exit_ratio = calibrated.pinch_exit_ratio
        gesture_settings.min_hand_distance = calibrated.min_hand_distance
        gesture_settings.interaction_sensitivity = calibrated.interaction_sensitivity
        return calibrated

    def process_frame(
        self,
        hands: list[TrackedHand],
        *,
        aspect_ratio: float = 16.0 / 9.0,
        timestamp: float | None = None,
    ) -> CalibrationSnapshot:
        """Ingest current-frame TrackedHands without invoking additional CV passes."""
        if not self.is_running:
            return self.snapshot()

        now = time.monotonic() if timestamp is None else timestamp
        if (now - self._phase_start_ts) > self.phase_timeout_seconds:
            return self._reject(
                "Calibration timed out — keep one hand clearly visible in good lighting."
            )

        valid_hands = [h for h in hands if len(h.landmarks) >= 21]
        if not valid_hands:
            return self.snapshot()

        # Prefer highest-confidence tracked hand (or Primary if assigned)
        primary_or_best = max(
            valid_hands,
            key=lambda h: (1.0 if h.role.value == "primary" else 0.0, h.confidence),
        )
        self._last_conf = float(primary_or_best.confidence)
        self._last_pinch = float(primary_or_best.pinch_distance_norm)

        if primary_or_best.confidence < self.MIN_CONFIDENCE_SAMPLE:
            self._rejected_low_conf += 1
            if self._rejected_low_conf >= 12:
                return self._reject(
                    "Low tracking confidence (< 56%) — improve lighting or bring hand closer."
                )
            return self.snapshot()

        self._rejected_low_conf = 0

        if self.phase == CalibrationPhase.STEADY_OPEN:
            self._ingest_open_sample(primary_or_best, valid_hands, aspect_ratio)
        elif self.phase == CalibrationPhase.PINCH_POSE:
            self._ingest_pinch_sample(primary_or_best)

        return self.snapshot()

    def _ingest_open_sample(
        self,
        hand: TrackedHand,
        valid_hands: list[TrackedHand],
        aspect_ratio: float,
    ) -> None:
        # Require extended hand pose with separated thumb/index for steady baseline
        if not hand.finger_states[1] and hand.extended_count < 2:
            return
        self._open_pinches.append(float(hand.pinch_distance_norm))
        self._open_confs.append(float(hand.confidence))
        self._open_tips.append(hand.index_tip)

        if len(valid_hands) >= 2:
            ar = max(0.25, float(aspect_ratio))
            h0, h1 = valid_hands[0], valid_hands[1]
            span = math.hypot(
                (h1.palm_center.x - h0.palm_center.x) * ar,
                h1.palm_center.y - h0.palm_center.y,
            )
            if span >= 0.05:
                self._dual_spans.append(span)

        self._last_jitter = self._compute_rms_jitter(self._open_tips)
        if len(self._open_pinches) >= self.open_target_samples:
            if self._last_jitter > self.MAX_ACCEPTABLE_RMS_JITTER:
                self._reject(
                    f"Hand jitter too high ({self._last_jitter:.3f}) — "
                    "hold hand steadier and retry."
                )
                return
            self.phase = CalibrationPhase.PINCH_POSE
            self._phase_start_ts = time.monotonic()

    def _ingest_pinch_sample(self, hand: TrackedHand) -> None:
        self._pinch_attempts += 1
        open_med = statistics.median(self._open_pinches) if self._open_pinches else 0.70
        # Accept sample as a pinch candidate when pinch ratio separates clearly below open pose
        if hand.pinch_distance_norm < max(0.55, open_med * 0.82):
            self._pinch_ratios.append(float(hand.pinch_distance_norm))
            self._pinch_confs.append(float(hand.confidence))

        if len(self._pinch_ratios) >= self.pinch_target_samples:
            self._finalize_calibration()
        elif self._pinch_attempts >= self.max_pinch_attempts:
            self._reject(
                "Pinch separation insufficient — clearly touch thumb tip to index tip and retry."
            )

    def _finalize_calibration(self) -> None:
        all_confs = self._open_confs + self._pinch_confs
        avg_conf = statistics.mean(all_confs) if all_confs else 0.0
        if avg_conf < self.MIN_ACCEPTABLE_AVG_CONFIDENCE:
            self._reject("Average tracking confidence too low for reliable calibration.")
            return

        rms_jitter = self._compute_rms_jitter(self._open_tips)
        if rms_jitter > self.MAX_ACCEPTABLE_RMS_JITTER:
            self._reject(
                f"Measured hand instability ({rms_jitter:.3f}) exceeded threshold — retry steadily."
            )
            return

        open_sorted = sorted(self._open_pinches)
        open_p25 = open_sorted[max(0, min(len(open_sorted) - 1, int(0.25 * len(open_sorted))))]
        open_med = statistics.median(self._open_pinches)
        closed_med = statistics.median(self._pinch_ratios)
        contrast = open_med - closed_med
        if contrast < self.MIN_PINCH_CONTRAST:
            self._reject(
                f"Insufficient open-vs-pinch separation ({contrast:.2f}) — repeat full pinch."
            )
            return

        pinch_enter = max(0.24, min(0.52, closed_med + 0.35 * (open_p25 - closed_med)))
        hysteresis_gap = max(0.12, 0.25 * (open_p25 - closed_med))
        pinch_exit = max(pinch_enter + 0.10, min(0.68, pinch_enter + hysteresis_gap))

        # Clamp confidence safely >= 0.55 so calibration never degrades tracking accuracy
        safe_conf = max(0.55, min(0.72, avg_conf - 0.18))
        smooth_mult = max(0.80, min(1.45, 0.85 + (rms_jitter / 0.025) * 0.45))
        sensitivity = max(0.75, min(1.35, 1.15 - (rms_jitter / 0.03) * 0.30))

        if rms_jitter > 0.016:
            rec_stab = 4
        elif rms_jitter > 0.007:
            rec_stab = 3
        else:
            rec_stab = 2

        min_dist = 0.04
        if len(self._dual_spans) >= 4:
            span_med = statistics.median(self._dual_spans)
            min_dist = max(0.035, min(0.10, 0.35 * span_med))

        self._recommended_stab = rec_stab
        self._last_jitter = rms_jitter
        self._result = CalibrationSettings(
            calibrated=True,
            pinch_enter_ratio=round(pinch_enter, 3),
            pinch_exit_ratio=round(pinch_exit, 3),
            min_hand_distance=round(min_dist, 3),
            min_confidence=round(safe_conf, 3),
            interaction_smoothing=round(smooth_mult, 3),
            interaction_sensitivity=round(sensitivity, 3),
            measured_jitter=round(rms_jitter, 4),
            measured_confidence=round(avg_conf, 3),
            calibrated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        )
        self.phase = CalibrationPhase.COMPLETED

    def _reject(self, reason: str) -> CalibrationSnapshot:
        self.phase = CalibrationPhase.REJECTED
        self._rejection_reason = reason
        self._result = None
        return self.snapshot()

    @staticmethod
    def _compute_rms_jitter(points: list[Point2D]) -> float:
        if len(points) < 2:
            return 0.0
        sq_sum = 0.0
        for a, b in zip(points[:-1], points[1:], strict=True):
            dx = b.x - a.x
            dy = b.y - a.y
            sq_sum += dx * dx + dy * dy
        return math.sqrt(sq_sum / max(1, len(points) - 1))

    def snapshot(self) -> CalibrationSnapshot:
        total = self.open_target_samples + self.pinch_target_samples
        if self.phase == CalibrationPhase.IDLE:
            return CalibrationSnapshot(
                phase=self.phase,
                progress=0.0,
                message="Ready to calibrate hand tracking",
                detail="Run calibration in good lighting for tailored pinch & jitter thresholds.",
            )
        if self.phase == CalibrationPhase.STEADY_OPEN:
            collected = len(self._open_pinches)
            return CalibrationSnapshot(
                phase=self.phase,
                progress=min(0.55, collected / float(total)),
                message="Step 1/2: Hold open or pointing hand steady",
                detail=(
                    f"Measuring landmark stability & relaxed pose "
                    f"({collected}/{self.open_target_samples})..."
                ),
                samples_collected=collected,
                samples_target=self.open_target_samples,
                live_confidence=self._last_conf,
                live_jitter=self._last_jitter,
                live_pinch_ratio=self._last_pinch,
            )
        if self.phase == CalibrationPhase.PINCH_POSE:
            collected = len(self._pinch_ratios)
            prog = min(0.98, (self.open_target_samples + collected) / float(total))
            return CalibrationSnapshot(
                phase=self.phase,
                progress=prog,
                message="Step 2/2: Pinch thumb & index tips together",
                detail=f"Sampling pinch threshold ({collected}/{self.pinch_target_samples})...",
                samples_collected=collected,
                samples_target=self.pinch_target_samples,
                live_confidence=self._last_conf,
                live_jitter=self._last_jitter,
                live_pinch_ratio=self._last_pinch,
            )
        if self.phase == CalibrationPhase.COMPLETED:
            return CalibrationSnapshot(
                phase=self.phase,
                progress=1.0,
                message="Calibration complete!",
                detail=(
                    f"Pinch {self._result.pinch_enter_ratio:.2f} | "
                    f"Conf {self._result.measured_confidence:.0%} | "
                    f"Jitter {self._result.measured_jitter:.4f}"
                    if self._result
                    else "Applied"
                ),
                samples_collected=total,
                samples_target=total,
                live_confidence=self._result.measured_confidence
                if self._result
                else self._last_conf,
                live_jitter=self._result.measured_jitter if self._result else self._last_jitter,
                live_pinch_ratio=self._last_pinch,
                result=self._result,
                recommended_stabilization_frames=self._recommended_stab,
            )
        if self.phase == CalibrationPhase.REJECTED:
            return CalibrationSnapshot(
                phase=self.phase,
                progress=0.0,
                message="Calibration rejected",
                detail=self._rejection_reason,
                live_confidence=self._last_conf,
                live_jitter=self._last_jitter,
                live_pinch_ratio=self._last_pinch,
                rejection_reason=self._rejection_reason,
            )
        return CalibrationSnapshot(
            phase=CalibrationPhase.CANCELLED,
            progress=0.0,
            message="Calibration cancelled",
            detail="Previous hand settings preserved.",
        )
