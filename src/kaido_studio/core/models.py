"""Core domain models and enums for Kaido Interactive Creative Studio."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from enum import Enum


class ToolMode(str, Enum):
    """Active canvas interaction mode."""

    DRAW = "draw"
    ERASER = "eraser"
    SELECT = "select"
    SHAPE_LINE = "shape_line"
    SHAPE_CIRCLE = "shape_circle"
    SHAPE_RECTANGLE = "shape_rectangle"
    SHAPE_SQUARE = "shape_square"
    SHAPE_TRIANGLE = "shape_triangle"


class ShapeType(str, Enum):
    """Recognized or manually placed scene object geometry types."""

    FREEHAND = "freehand"
    LINE = "line"
    RECTANGLE = "rectangle"
    SQUARE = "square"
    CIRCLE = "circle"
    TRIANGLE = "triangle"
    POLYGON = "polygon"


class GestureType(str, Enum):
    """Semantic hand poses recognized from MediaPipe landmarks."""

    NONE = "none"
    DRAW = "draw"
    HOVER_SELECT = "hover_select"
    PINCH_DRAG = "pinch_drag"
    ERASE = "erase"
    COLOR_PANEL = "color_panel"
    EFFECT_TOGGLE = "effect_toggle"
    OPEN_PALM = "open_palm"


class ActionType(str, Enum):
    """Configurable application actions triggered by hand gestures."""

    NONE = "none"
    DRAW = "draw"
    CURSOR_SELECT = "cursor_select"
    GRAB_MOVE = "grab_move"
    ERASE = "erase"
    TOGGLE_COLOR_PANEL = "toggle_color_panel"
    TOGGLE_EFFECTS = "toggle_effects"
    SPIRAL_ENERGY = "spiral_energy"
    CLEAR_CANVAS = "clear_canvas"
    CONFIRM_ACTION = "confirm_action"


class CameraFilterMode(str, Enum):
    """Real-time camera visual processing modes."""

    NATURAL = "natural"
    BLACK_AND_WHITE = "black_and_white"
    GRAYSCALE = "grayscale"
    NEGATIVE = "negative"
    SEPIA = "sepia"
    EDGE_DETECTION = "edge_detection"
    ARTISTIC = "artistic"


class EffectType(str, Enum):
    """Available real-time visual effects."""

    PARTICLE_TRAIL = "particle_trail"
    NEON_GLOW = "neon_glow"
    RAINBOW_TRAIL = "rainbow_trail"
    MAGIC_AURA = "magic_aura"
    SPIRAL_PARTICLES = "spiral_particles"
    LIGHT_TRAILS = "light_trails"
    HAND_MOVEMENT = "hand_movement"


class ThemeMode(str, Enum):
    """Desktop glassmorphism visual themes."""

    DARK_GLASS = "dark_glass"
    LIGHT_GLASS = "light_glass"
    NEON_CYBER = "neon_cyber"


class SmoothingMethod(str, Enum):
    """Available stroke smoothing filters."""

    ONE_EURO = "one_euro"
    KALMAN = "kalman"
    MOVING_AVERAGE = "moving_average"


@dataclass(frozen=True, slots=True)
class Point2D:
    """Normalized or pixel-space 2D point with optional timestamp."""

    x: float
    y: float
    timestamp: float = 0.0

    def distance_to(self, other: Point2D) -> float:
        return math.hypot(other.x - self.x, other.y - self.y)

    def lerp(self, other: Point2D, t: float) -> Point2D:
        return Point2D(
            x=self.x + (other.x - self.x) * t,
            y=self.y + (other.y - self.y) * t,
            timestamp=self.timestamp + (other.timestamp - self.timestamp) * t,
        )


@dataclass(frozen=True, slots=True)
class RGBAColor:
    """Immutable RGBA color with BGR/hex conversion helpers."""

    r: int
    g: int
    b: int
    a: int = 255

    def __post_init__(self) -> None:
        object.__setattr__(self, "r", max(0, min(255, int(self.r))))
        object.__setattr__(self, "g", max(0, min(255, int(self.g))))
        object.__setattr__(self, "b", max(0, min(255, int(self.b))))
        object.__setattr__(self, "a", max(0, min(255, int(self.a))))

    @classmethod
    def from_hex(cls, hex_color: str, alpha: int = 255) -> RGBAColor:
        cleaned = hex_color.strip().lstrip("#")
        if len(cleaned) == 3:
            cleaned = "".join(ch * 2 for ch in cleaned)
        if len(cleaned) == 8:
            r = int(cleaned[0:2], 16)
            g = int(cleaned[2:4], 16)
            b = int(cleaned[4:6], 16)
            a = int(cleaned[6:8], 16)
            return cls(r, g, b, a)
        if len(cleaned) != 6:
            return cls(56, 189, 248, alpha)
        return cls(
            int(cleaned[0:2], 16),
            int(cleaned[2:4], 16),
            int(cleaned[4:6], 16),
            alpha,
        )

    def to_hex(self, include_alpha: bool = False) -> str:
        if include_alpha:
            return f"#{self.r:02X}{self.g:02X}{self.b:02X}{self.a:02X}"
        return f"#{self.r:02X}{self.g:02X}{self.b:02X}"

    def to_bgr(self) -> tuple[int, int, int]:
        return (self.b, self.g, self.r)

    def to_bgra(self) -> tuple[int, int, int, int]:
        return (self.b, self.g, self.r, self.a)

    def to_rgb(self) -> tuple[int, int, int]:
        return (self.r, self.g, self.b)

    def with_alpha(self, alpha: int) -> RGBAColor:
        return RGBAColor(self.r, self.g, self.b, alpha)


@dataclass(frozen=True, slots=True)
class HandLandmark:
    """Single MediaPipe landmark in normalized [0..1] coordinates."""

    id: int
    x: float
    y: float
    z: float = 0.0

    def as_point(self, timestamp: float = 0.0) -> Point2D:
        return Point2D(self.x, self.y, timestamp=timestamp)


@dataclass(slots=True)
class TrackedHand:
    """Processed hand state with handedness, scale metrics, and finger extension."""

    handedness: str
    confidence: float
    landmarks: list[HandLandmark]
    finger_states: tuple[bool, bool, bool, bool, bool]
    palm_center: Point2D
    palm_scale: float
    pinch_distance_norm: float
    index_tip: Point2D
    thumb_tip: Point2D
    middle_tip: Point2D
    timestamp: float = 0.0

    @property
    def extended_count(self) -> int:
        return sum(1 for state in self.finger_states if state)


@dataclass(slots=True)
class GestureDecision:
    """Stabilized gesture recognition output decoupled from UI actions."""

    gesture: GestureType = GestureType.NONE
    raw_gesture: GestureType = GestureType.NONE
    action: ActionType = ActionType.NONE
    confidence: float = 0.0
    cursor: Point2D | None = None
    secondary: Point2D | None = None
    pinch_ratio: float = 1.0
    stability_progress: float = 0.0
    triggered: bool = False
    hand: TrackedHand | None = None
    label: str = "Idle"


@dataclass(slots=True)
class DrawingStyle:
    """Visual stroke/shape style attributes."""

    color: RGBAColor = field(default_factory=lambda: RGBAColor(56, 189, 248, 255))
    thickness: int = 6
    opacity: float = 1.0
    glow: bool = False
    rainbow: bool = False

    def effective_color(self) -> RGBAColor:
        alpha = max(0, min(255, int(round(self.color.a * max(0.05, min(1.0, self.opacity))))))
        return self.color.with_alpha(alpha)


@dataclass(slots=True)
class FreehandStroke:
    """Committed freehand artistic stroke stored in normalized [0..1] coordinates."""

    points: list[Point2D]
    style: DrawingStyle
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    shape_type: ShapeType = ShapeType.FREEHAND
    rotation_deg: float = 0.0
    selected: bool = False


@dataclass(slots=True)
class GeometricShape:
    """Recognized or inserted geometric vector shape in normalized [0..1] coordinates."""

    shape_type: ShapeType
    center: Point2D
    width: float
    height: float
    style: DrawingStyle
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    rotation_deg: float = 0.0
    vertices: list[Point2D] = field(default_factory=list)
    line_start: Point2D | None = None
    line_end: Point2D | None = None
    confidence: float = 1.0
    selected: bool = False


SceneObject = FreehandStroke | GeometricShape


@dataclass(slots=True)
class EffectConfig:
    """Configurable per-effect visual parameters."""

    enabled: bool = False
    color: RGBAColor = field(default_factory=lambda: RGBAColor(56, 189, 248, 255))
    intensity: float = 0.8
    speed: float = 1.0
    particle_count: int = 4
    size: float = 4.0
    lifetime: float = 0.65
    opacity: float = 0.9


@dataclass(slots=True)
class FrameMetrics:
    """Live telemetry snapshot for UI status display."""

    fps: float = 0.0
    camera_active: bool = False
    demo_mode: bool = False
    resolution: tuple[int, int] = (0, 0)
    hands_detected: int = 0
    active_gesture: str = "Idle"
    active_action: str = "None"
    active_particles: int = 0
    object_count: int = 0
    status_message: str = ""
