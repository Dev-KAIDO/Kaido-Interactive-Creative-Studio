"""Settings schema and JSON configuration manager using Python stdlib dataclasses."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from kaido_studio.core.models import (
    ActionType,
    CameraFilterMode,
    EffectConfig,
    EffectType,
    GestureType,
    RGBAColor,
    SmoothingMethod,
    ThemeMode,
)


def _clamp_int(val: Any, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(val)))
    except (TypeError, ValueError):
        return default


def _clamp_float(val: Any, default: float, lo: float, hi: float) -> float:
    try:
        return max(lo, min(hi, float(val)))
    except (TypeError, ValueError):
        return default


def _parse_enum(enum_cls: type, val: Any, default: Any) -> Any:
    if isinstance(val, enum_cls):
        return val
    try:
        return enum_cls(val)
    except ValueError:
        return default


def default_gesture_mappings() -> dict[str, str]:
    """Return default GestureType -> ActionType string mappings."""
    return {
        GestureType.DRAW.value: ActionType.DRAW.value,
        GestureType.HOVER_SELECT.value: ActionType.CURSOR_SELECT.value,
        GestureType.PINCH_DRAG.value: ActionType.GRAB_MOVE.value,
        GestureType.ERASE.value: ActionType.ERASE.value,
        GestureType.COLOR_PANEL.value: ActionType.TOGGLE_COLOR_PANEL.value,
        GestureType.EFFECT_TOGGLE.value: ActionType.TOGGLE_EFFECTS.value,
        GestureType.OPEN_PALM.value: ActionType.SPIRAL_ENERGY.value,
    }


def default_effect_configs() -> dict[str, dict[str, Any]]:
    """Return sensible, balanced defaults for all visual effects."""
    presets: dict[EffectType, tuple[bool, str, float, float, int, float, float, float]] = {
        EffectType.PARTICLE_TRAIL: (True, "#F59E0B", 0.8, 1.0, 3, 4.0, 0.55, 0.9),
        EffectType.NEON_GLOW: (True, "#38BDF8", 0.75, 1.0, 2, 6.0, 0.6, 0.85),
        EffectType.RAINBOW_TRAIL: (False, "#EC4899", 0.85, 1.2, 4, 5.0, 0.7, 0.9),
        EffectType.MAGIC_AURA: (False, "#A855F7", 0.7, 1.0, 3, 5.0, 0.9, 0.8),
        EffectType.SPIRAL_PARTICLES: (True, "#00D4FF", 0.9, 1.4, 5, 5.0, 0.8, 0.95),
        EffectType.LIGHT_TRAILS: (False, "#FDE047", 0.8, 1.0, 3, 4.5, 0.5, 0.85),
        EffectType.HAND_MOVEMENT: (False, "#22D3EE", 0.85, 1.2, 6, 4.0, 0.65, 0.85),
    }
    out: dict[str, dict[str, Any]] = {}
    for effect_type, cfg_tuple in presets.items():
        enabled, hex_c, intensity, speed, count, size, life, opacity = cfg_tuple
        out[effect_type.value] = {
            "enabled": enabled,
            "color_hex": hex_c,
            "intensity": intensity,
            "speed": speed,
            "particle_count": count,
            "size": size,
            "lifetime": life,
            "opacity": opacity,
        }
    return out


@dataclass
class CameraSettings:
    device_index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    mirror: bool = True
    use_demo_fallback: bool = True
    filter_mode: CameraFilterMode = CameraFilterMode.NATURAL
    filter_intensity: float = 1.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CameraSettings:
        return cls(
            device_index=_clamp_int(data.get("device_index"), 0, 0, 16),
            width=_clamp_int(data.get("width"), 1280, 320, 3840),
            height=_clamp_int(data.get("height"), 720, 240, 2160),
            fps=_clamp_int(data.get("fps"), 30, 5, 120),
            mirror=bool(data.get("mirror", True)),
            use_demo_fallback=bool(data.get("use_demo_fallback", True)),
            filter_mode=_parse_enum(
                CameraFilterMode, data.get("filter_mode"), CameraFilterMode.NATURAL
            ),
            filter_intensity=_clamp_float(data.get("filter_intensity"), 1.0, 0.0, 1.0),
        )


@dataclass
class TrackingSettings:
    max_hands: int = 1
    min_detection_confidence: float = 0.72
    min_tracking_confidence: float = 0.65

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrackingSettings:
        return cls(
            max_hands=_clamp_int(data.get("max_hands"), 1, 1, 2),
            min_detection_confidence=_clamp_float(
                data.get("min_detection_confidence"), 0.72, 0.2, 0.99
            ),
            min_tracking_confidence=_clamp_float(
                data.get("min_tracking_confidence"), 0.65, 0.2, 0.99
            ),
        )


@dataclass
class GestureSettings:
    pinch_enter_ratio: float = 0.38
    pinch_exit_ratio: float = 0.52
    stabilization_frames: int = 3
    cooldown_seconds: float = 0.85
    palm_clear_hold_seconds: float = 1.4
    mappings: dict[str, str] = field(default_factory=default_gesture_mappings)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GestureSettings:
        raw_map = data.get("mappings")
        merged = default_gesture_mappings()
        if isinstance(raw_map, dict):
            for k, v in raw_map.items():
                merged[str(k)] = str(v)
        return cls(
            pinch_enter_ratio=_clamp_float(data.get("pinch_enter_ratio"), 0.38, 0.15, 0.75),
            pinch_exit_ratio=_clamp_float(data.get("pinch_exit_ratio"), 0.52, 0.2, 0.95),
            stabilization_frames=_clamp_int(data.get("stabilization_frames"), 3, 1, 15),
            cooldown_seconds=_clamp_float(data.get("cooldown_seconds"), 0.85, 0.1, 5.0),
            palm_clear_hold_seconds=_clamp_float(
                data.get("palm_clear_hold_seconds"), 1.4, 0.4, 4.0
            ),
            mappings=merged,
        )


@dataclass
class DrawingSettings:
    smoothing_method: SmoothingMethod = SmoothingMethod.ONE_EURO
    one_euro_min_cutoff: float = 1.4
    one_euro_beta: float = 4.0
    one_euro_d_cutoff: float = 1.0
    kalman_process_noise: float = 0.015
    kalman_measurement_noise: float = 0.0004
    moving_avg_window: int = 4
    brush_size: int = 7
    eraser_size: int = 28
    auto_shape_correction: bool = True
    shape_confidence_threshold: float = 0.68
    min_stroke_points: int = 6

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DrawingSettings:
        return cls(
            smoothing_method=_parse_enum(
                SmoothingMethod, data.get("smoothing_method"), SmoothingMethod.ONE_EURO
            ),
            one_euro_min_cutoff=_clamp_float(data.get("one_euro_min_cutoff"), 1.4, 0.1, 10.0),
            one_euro_beta=_clamp_float(data.get("one_euro_beta"), 4.0, 0.0, 20.0),
            one_euro_d_cutoff=_clamp_float(data.get("one_euro_d_cutoff"), 1.0, 0.1, 10.0),
            kalman_process_noise=_clamp_float(
                data.get("kalman_process_noise"), 0.015, 1e-5, 1.0
            ),
            kalman_measurement_noise=_clamp_float(
                data.get("kalman_measurement_noise"), 0.0004, 1e-6, 0.5
            ),
            moving_avg_window=_clamp_int(data.get("moving_avg_window"), 4, 1, 20),
            brush_size=_clamp_int(data.get("brush_size"), 7, 1, 60),
            eraser_size=_clamp_int(data.get("eraser_size"), 28, 4, 120),
            auto_shape_correction=bool(data.get("auto_shape_correction", True)),
            shape_confidence_threshold=_clamp_float(
                data.get("shape_confidence_threshold"), 0.68, 0.3, 0.98
            ),
            min_stroke_points=_clamp_int(data.get("min_stroke_points"), 6, 3, 30),
        )


@dataclass
class ColorSettings:
    active_hex: str = "#38BDF8"
    opacity: float = 1.0
    favorites: list[str] = field(
        default_factory=lambda: [
            "#38BDF8",
            "#A855F7",
            "#EC4899",
            "#F59E0B",
            "#22C55E",
            "#EF4444",
            "#FFFFFF",
        ]
    )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ColorSettings:
        favs = data.get("favorites")
        fav_list = (
            [str(x) for x in favs if isinstance(x, str)]
            if isinstance(favs, list)
            else ColorSettings().favorites
        )
        return cls(
            active_hex=str(data.get("active_hex", "#38BDF8")),
            opacity=_clamp_float(data.get("opacity"), 1.0, 0.05, 1.0),
            favorites=fav_list,
        )


@dataclass
class UISettings:
    theme: ThemeMode = ThemeMode.DARK_GLASS
    glass_opacity: float = 0.78
    accent_hex: str = "#38BDF8"
    show_landmarks: bool = True
    show_hud: bool = True
    side_panel_visible: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UISettings:
        return cls(
            theme=_parse_enum(ThemeMode, data.get("theme"), ThemeMode.DARK_GLASS),
            glass_opacity=_clamp_float(data.get("glass_opacity"), 0.78, 0.35, 0.98),
            accent_hex=str(data.get("accent_hex", "#38BDF8")),
            show_landmarks=bool(data.get("show_landmarks", True)),
            show_hud=bool(data.get("show_hud", True)),
            side_panel_visible=bool(data.get("side_panel_visible", True)),
        )


@dataclass
class StudioSettings:
    """Top-level validated configuration model."""

    camera: CameraSettings = field(default_factory=CameraSettings)
    tracking: TrackingSettings = field(default_factory=TrackingSettings)
    gestures: GestureSettings = field(default_factory=GestureSettings)
    drawing: DrawingSettings = field(default_factory=DrawingSettings)
    colors: ColorSettings = field(default_factory=ColorSettings)
    ui: UISettings = field(default_factory=UISettings)
    effects: dict[str, dict[str, Any]] = field(default_factory=default_effect_configs)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StudioSettings:
        raw_effects = data.get("effects")
        merged_effects = default_effect_configs()
        if isinstance(raw_effects, dict):
            for k, v in raw_effects.items():
                if isinstance(v, dict):
                    base = merged_effects.get(str(k), {})
                    merged_effects[str(k)] = {**base, **v}
        return cls(
            camera=CameraSettings.from_dict(data.get("camera", {}) or {}),
            tracking=TrackingSettings.from_dict(data.get("tracking", {}) or {}),
            gestures=GestureSettings.from_dict(data.get("gestures", {}) or {}),
            drawing=DrawingSettings.from_dict(data.get("drawing", {}) or {}),
            colors=ColorSettings.from_dict(data.get("colors", {}) or {}),
            ui=UISettings.from_dict(data.get("ui", {}) or {}),
            effects=merged_effects,
        )

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["camera"]["filter_mode"] = self.camera.filter_mode.value
        raw["drawing"]["smoothing_method"] = self.drawing.smoothing_method.value
        raw["ui"]["theme"] = self.ui.theme.value
        return raw

    def get_effect_config(self, effect_type: EffectType) -> EffectConfig:
        raw = self.effects.get(effect_type.value, {})
        defaults = default_effect_configs().get(effect_type.value, {})
        merged = {**defaults, **raw}
        return EffectConfig(
            enabled=bool(merged.get("enabled", False)),
            color=RGBAColor.from_hex(str(merged.get("color_hex", "#38BDF8"))),
            intensity=float(merged.get("intensity", 0.8)),
            speed=float(merged.get("speed", 1.0)),
            particle_count=int(merged.get("particle_count", 4)),
            size=float(merged.get("size", 4.0)),
            lifetime=float(merged.get("lifetime", 0.65)),
            opacity=float(merged.get("opacity", 0.9)),
        )

    def set_effect_config(self, effect_type: EffectType, cfg: EffectConfig) -> None:
        self.effects[effect_type.value] = {
            "enabled": cfg.enabled,
            "color_hex": cfg.color.to_hex(),
            "intensity": cfg.intensity,
            "speed": cfg.speed,
            "particle_count": cfg.particle_count,
            "size": cfg.size,
            "lifetime": cfg.lifetime,
            "opacity": cfg.opacity,
        }


class SettingsManager:
    """Loads, validates, and persists StudioSettings to JSON."""

    def __init__(self, config_path: Path | None = None) -> None:
        self.config_path = config_path or (
            Path.home() / ".kaido_creative_studio" / "settings.json"
        )
        self.settings = StudioSettings()

    def load(self) -> StudioSettings:
        if not self.config_path.exists():
            self.settings = StudioSettings()
            return self.settings
        try:
            raw_text = self.config_path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
            if not isinstance(parsed, dict):
                raise ValueError("Invalid settings root object")
            self.settings = StudioSettings.from_dict(parsed)
        except Exception:
            # Recover gracefully from corrupted or partial config files.
            self.settings = StudioSettings()
        return self.settings

    def save(self) -> Path:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.settings.to_dict(), indent=2)
        tmp_path = self.config_path.with_suffix(".json.tmp")
        tmp_path.write_text(payload, encoding="utf-8")
        tmp_path.replace(self.config_path)
        return self.config_path

    def reset(self) -> StudioSettings:
        self.settings = StudioSettings()
        return self.settings
