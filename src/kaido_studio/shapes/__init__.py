"""Shape recognition and interactive object manipulation exports."""

from kaido_studio.shapes.manipulator import (
    ShapeManipulator,
    create_preset_shape,
    get_object_bounds,
    get_selection_handles,
)
from kaido_studio.shapes.recognizer import ShapeRecognizer

__all__ = [
    "ShapeManipulator",
    "ShapeRecognizer",
    "create_preset_shape",
    "get_object_bounds",
    "get_selection_handles",
]
