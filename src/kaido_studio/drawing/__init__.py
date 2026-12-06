"""Smart drawing engine and stroke smoothing exports."""

from kaido_studio.drawing.canvas import DrawingScene, render_scene_object
from kaido_studio.drawing.smoothing import (
    KalmanFilter2D,
    MovingAverageFilter,
    OneEuroFilter,
    PointFilter,
    create_point_filter,
)

__all__ = [
    "DrawingScene",
    "KalmanFilter2D",
    "MovingAverageFilter",
    "OneEuroFilter",
    "PointFilter",
    "create_point_filter",
    "render_scene_object",
]
