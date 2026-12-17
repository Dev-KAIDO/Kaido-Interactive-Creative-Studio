"""Hand tracking module exports."""

from kaido_studio.tracking.calibration import (
    CalibrationPhase,
    CalibrationSnapshot,
    HandCalibrator,
)
from kaido_studio.tracking.hand_tracker import (
    HAND_CONNECTIONS,
    HandAssignmentManager,
    HandLandmarkerProtocol,
    HandTracker,
    MediaPipeHandLandmarker,
    RawHandDetection,
    compute_finger_states,
    normalize_handedness,
)

__all__ = [
    "HAND_CONNECTIONS",
    "CalibrationPhase",
    "CalibrationSnapshot",
    "HandAssignmentManager",
    "HandCalibrator",
    "HandLandmarkerProtocol",
    "HandTracker",
    "MediaPipeHandLandmarker",
    "RawHandDetection",
    "compute_finger_states",
    "normalize_handedness",
]
