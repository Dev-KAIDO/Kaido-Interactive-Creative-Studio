"""Color management system and circular HSV color wheel math."""

from __future__ import annotations

import colorsys
import math

from kaido_studio.core.models import BrushStyle, DrawingStyle, RGBAColor

DEFAULT_PRESET_COLORS: tuple[str, ...] = (
    "#38BDF8",  # Sky Cyan
    "#60A5FA",  # Electric Blue
    "#818CF8",  # Indigo
    "#A855F7",  # Vivid Purple
    "#EC4899",  # Neon Pink
    "#F43F5E",  # Rose Red
    "#EF4444",  # Crimson
    "#F97316",  # Solar Orange
    "#F59E0B",  # Amber Gold
    "#EAB308",  # Bright Yellow
    "#22C55E",  # Emerald
    "#14B8A6",  # Teal
    "#FFFFFF",  # Pure White
    "#94A3B8",  # Cool Slate
    "#1E293B",  # Deep Charcoal
    "#0F172A",  # Midnight
)


def wheel_offset_to_hs(dx: float, dy: float, radius: float) -> tuple[float, float] | None:
    """
    Convert centered offset (dx, dy) inside a circular color wheel into (hue_0_1, sat_0_1).

    Returns None when outside the wheel circle (with small tolerance).
    """
    if radius <= 1e-6:
        return None
    dist = math.hypot(dx, dy)
    if dist > radius * 1.02:
        return None
    sat = min(1.0, dist / radius)
    angle = math.atan2(dy, dx)
    hue = (angle / (2.0 * math.pi)) % 1.0
    return (hue, sat)


def hs_to_wheel_offset(hue: float, saturation: float, radius: float) -> tuple[float, float]:
    """Map (hue_0_1, sat_0_1) back into centered wheel coordinates."""
    ang = hue * 2.0 * math.pi
    r = max(0.0, min(1.0, saturation)) * radius
    return (r * math.cos(ang), r * math.sin(ang))


def hsv_to_rgba(hue: float, saturation: float, value: float, alpha: int = 255) -> RGBAColor:
    r, g, b = colorsys.hsv_to_rgb(
        hue % 1.0, max(0.0, min(1.0, saturation)), max(0.0, min(1.0, value))
    )
    return RGBAColor(int(round(r * 255)), int(round(g * 255)), int(round(b * 255)), alpha)


def rgba_to_hsv(color: RGBAColor) -> tuple[float, float, float]:
    return colorsys.rgb_to_hsv(color.r / 255.0, color.g / 255.0, color.b / 255.0)


class ColorManager:
    """Centralized state for active color, opacity, brush/eraser sizes, presets, and favorites."""

    def __init__(
        self,
        active_hex: str = "#38BDF8",
        opacity: float = 1.0,
        brush_size: int = 7,
        eraser_size: int = 28,
        favorites: list[str] | None = None,
    ) -> None:
        self.active_color: RGBAColor = RGBAColor.from_hex(active_hex)
        self.opacity: float = max(0.05, min(1.0, float(opacity)))
        self.brush_size: int = max(1, min(60, int(brush_size)))
        self.eraser_size: int = max(4, min(120, int(eraser_size)))
        self.presets: list[RGBAColor] = [RGBAColor.from_hex(h) for h in DEFAULT_PRESET_COLORS]
        fav_list = (
            favorites
            if favorites is not None
            else [
                "#38BDF8",
                "#A855F7",
                "#EC4899",
                "#F59E0B",
                "#22C55E",
                "#EF4444",
                "#FFFFFF",
            ]
        )
        self.favorites: list[RGBAColor] = [RGBAColor.from_hex(h) for h in fav_list]
        self.custom_colors: list[RGBAColor] = []
        self.hue, self.saturation, self.value = rgba_to_hsv(self.active_color)

    def set_color(self, color: RGBAColor) -> None:
        self.active_color = color.with_alpha(255)
        self.hue, self.saturation, self.value = rgba_to_hsv(self.active_color)

    def set_hex(self, hex_code: str) -> None:
        self.set_color(RGBAColor.from_hex(hex_code))

    def set_rgb(self, r: int, g: int, b: int) -> None:
        self.set_color(RGBAColor(r, g, b, 255))

    def set_hsv(self, hue: float, saturation: float, value: float | None = None) -> None:
        self.hue = hue % 1.0
        self.saturation = max(0.0, min(1.0, float(saturation)))
        if value is not None:
            self.value = max(0.0, min(1.0, float(value)))
        self.active_color = hsv_to_rgba(self.hue, self.saturation, self.value, 255)

    def set_opacity(self, opacity: float) -> None:
        self.opacity = max(0.05, min(1.0, float(opacity)))

    def set_brush_size(self, size: int) -> None:
        self.brush_size = max(1, min(60, int(size)))

    def set_eraser_size(self, size: int) -> None:
        self.eraser_size = max(4, min(120, int(size)))

    def add_favorite(self, color: RGBAColor | None = None) -> bool:
        target = (color or self.active_color).with_alpha(255)
        target_hex = target.to_hex()
        if any(c.to_hex() == target_hex for c in self.favorites):
            return False
        self.favorites.append(target)
        return True

    def remove_favorite(self, hex_code: str) -> bool:
        norm = RGBAColor.from_hex(hex_code).to_hex()
        before = len(self.favorites)
        self.favorites = [c for c in self.favorites if c.to_hex() != norm]
        return len(self.favorites) < before

    def add_custom_color(self, color: RGBAColor | None = None) -> None:
        target = (color or self.active_color).with_alpha(255)
        target_hex = target.to_hex()
        self.custom_colors = [c for c in self.custom_colors if c.to_hex() != target_hex]
        self.custom_colors.insert(0, target)
        if len(self.custom_colors) > 12:
            self.custom_colors = self.custom_colors[:12]

    def build_drawing_style(
        self,
        glow: bool = False,
        rainbow: bool = False,
        brush_style: BrushStyle = BrushStyle.STANDARD,
        depth_3d: float = 0.0,
    ) -> DrawingStyle:
        eff_depth = float(depth_3d)
        if brush_style != BrushStyle.STANDARD and eff_depth <= 0.001:
            eff_depth = 0.045
        return DrawingStyle(
            color=self.active_color,
            thickness=self.brush_size,
            opacity=self.opacity,
            glow=glow,
            rainbow=rainbow,
            brush_style=brush_style,
            depth_3d=eff_depth,
        )
