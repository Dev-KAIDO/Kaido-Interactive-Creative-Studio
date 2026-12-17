"""Gesture recognition module exports."""

from kaido_studio.gestures.recognizer import (
    ACTION_LABELS,
    GESTURE_LABELS,
    DualGestureResult,
    DualHandGestureCoordinator,
    GestureRecognizer,
    MappingConflict,
    is_compatible_gesture_action,
    validate_gesture_mappings,
)

__all__ = [
    "ACTION_LABELS",
    "DualGestureResult",
    "DualHandGestureCoordinator",
    "GESTURE_LABELS",
    "GestureRecognizer",
    "MappingConflict",
    "is_compatible_gesture_action",
    "validate_gesture_mappings",
]
