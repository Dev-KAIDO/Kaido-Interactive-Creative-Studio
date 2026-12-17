"""Settings schema and JSON configuration manager using Python stdlib dataclasses."""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from kaido_studio.core.models import (
    ActionType,
    BrushStyle,
    CameraFilterMode,
    EffectConfig,
    EffectType,
    GestureType,
    PerformanceProfile,
    RGBAColor,
    SmoothingMethod,
    ThemeMode,
)

LOGGER = logging.getLogger("kaido_studio.config")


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
    """Return default Primary Hand GestureType -> ActionType string mappings."""
    return {
        GestureType.DRAW.value: ActionType.DRAW.value,
        GestureType.HOVER_SELECT.value: ActionType.CURSOR_SELECT.value,
        GestureType.PINCH_DRAG.value: ActionType.GRAB_MOVE.value,
        GestureType.ERASE.value: ActionType.TOGGLE_ERASER.value,
        GestureType.COLOR_PANEL.value: ActionType.TOGGLE_COLOR_PANEL.value,
        GestureType.EFFECT_TOGGLE.value: ActionType.TOGGLE_EFFECTS.value,
        GestureType.OPEN_PALM.value: ActionType.SPIRAL_ENERGY.value,
    }


def default_secondary_gesture_mappings() -> dict[str, str]:
    """Return default Secondary Hand mappings focused on panels & FX without draw conflicts."""
    return {
        GestureType.DRAW.value: ActionType.CURSOR_SELECT.value,
        GestureType.HOVER_SELECT.value: ActionType.CURSOR_SELECT.value,
        GestureType.PINCH_DRAG.value: ActionType.GRAB_MOVE.value,
        GestureType.ERASE.value: ActionType.NONE.value,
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


def _normalize_hand_side(val: Any, default: str) -> str:
    s = str(val or "").strip().capitalize()
    if s in ("Right", "Left"):
        return s
    return default


@dataclass
class HandCapabilities:
    """Independent per-role capability permissions (Primary or Secondary hand)."""

    allow_draw: bool = True
    allow_erase: bool = True
    allow_select: bool = True
    allow_grab_move: bool = True
    allow_color_panel: bool = True
    allow_transform: bool = True

    @classmethod
    def for_role(cls, is_primary: bool) -> HandCapabilities:
        if is_primary:
            return cls(
                allow_draw=True,
                allow_erase=True,
                allow_select=True,
                allow_grab_move=True,
                allow_color_panel=True,
                allow_transform=True,
            )
        return cls(
            allow_draw=False,
            allow_erase=False,
            allow_select=True,
            allow_grab_move=True,
            allow_color_panel=True,
            allow_transform=True,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, is_primary: bool) -> HandCapabilities:
        dflt = cls.for_role(is_primary)
        return cls(
            allow_draw=bool(data.get("allow_draw", dflt.allow_draw)),
            allow_erase=bool(data.get("allow_erase", dflt.allow_erase)),
            allow_select=bool(data.get("allow_select", dflt.allow_select)),
            allow_grab_move=bool(data.get("allow_grab_move", dflt.allow_grab_move)),
            allow_color_panel=bool(data.get("allow_color_panel", dflt.allow_color_panel)),
            allow_transform=bool(data.get("allow_transform", dflt.allow_transform)),
        )


@dataclass
class TrackingSettings:
    enable_dual_hand: bool = True
    primary_hand: str = "Right"
    secondary_hand: str = "Left"
    max_hands: int = 2
    min_detection_confidence: float = 0.62
    min_tracking_confidence: float = 0.55
    performance_profile: PerformanceProfile = PerformanceProfile.BALANCED
    primary_capabilities: HandCapabilities = field(
        default_factory=lambda: HandCapabilities.for_role(True)
    )
    secondary_capabilities: HandCapabilities = field(
        default_factory=lambda: HandCapabilities.for_role(False)
    )

    def __post_init__(self) -> None:
        self.primary_hand = _normalize_hand_side(self.primary_hand, "Right")
        self.secondary_hand = "Left" if self.primary_hand == "Right" else "Right"
        self.max_hands = 2 if self.enable_dual_hand else 1

    def set_primary_hand(self, side: str) -> None:
        self.primary_hand = _normalize_hand_side(side, "Right")
        self.secondary_hand = "Left" if self.primary_hand == "Right" else "Right"

    def swap_hand_roles(self) -> None:
        self.set_primary_hand(self.secondary_hand)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, schema_version: int = 2) -> TrackingSettings:
        # Migrate v1 configs (from single-hand era or pre-migration max_hands=1) to Dual-Hand ON
        if schema_version < 2:
            dual = True
        elif "enable_dual_hand" in data:
            dual = bool(data.get("enable_dual_hand", True))
        else:
            dual = _clamp_int(data.get("max_hands"), 2, 1, 2) >= 2
        primary = _normalize_hand_side(data.get("primary_hand"), "Right")
        secondary = "Left" if primary == "Right" else "Right"
        raw_pcaps = data.get("primary_capabilities")
        raw_scaps = data.get("secondary_capabilities")
        pcaps = (
            HandCapabilities.from_dict(raw_pcaps, is_primary=True)
            if isinstance(raw_pcaps, dict)
            else HandCapabilities.for_role(True)
        )
        scaps = (
            HandCapabilities.from_dict(raw_scaps, is_primary=False)
            if isinstance(raw_scaps, dict)
            else HandCapabilities.for_role(False)
        )
        return cls(
            enable_dual_hand=dual,
            primary_hand=primary,
            secondary_hand=secondary,
            max_hands=2 if dual else 1,
            min_detection_confidence=_clamp_float(
                data.get("min_detection_confidence"), 0.62, 0.2, 0.99
            ),
            min_tracking_confidence=_clamp_float(
                data.get("min_tracking_confidence"), 0.55, 0.2, 0.99
            ),
            performance_profile=_parse_enum(
                PerformanceProfile, data.get("performance_profile"), PerformanceProfile.BALANCED
            ),
            primary_capabilities=pcaps,
            secondary_capabilities=scaps,
        )


@dataclass
class GestureSettings:
    pinch_enter_ratio: float = 0.38
    pinch_exit_ratio: float = 0.52
    stabilization_frames: int = 3
    cooldown_seconds: float = 0.85
    palm_clear_hold_seconds: float = 1.4
    post_pinch_guard_seconds: float = 0.12
    interaction_sensitivity: float = 1.0
    cursor_smoothing: float = 0.65
    cursor_sensitivity: float = 1.0
    drawing_sensitivity: float = 1.0
    transform_sensitivity: float = 1.0
    transform_rotation_gain: float = 1.45
    dwell_select_seconds: float = 0.50
    tracking_loss_grace_seconds: float = 0.35
    min_hand_distance: float = 0.04
    mappings: dict[str, str] = field(default_factory=default_gesture_mappings)
    secondary_mappings: dict[str, str] = field(default_factory=default_secondary_gesture_mappings)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GestureSettings:
        raw_primary = data.get("mappings") or data.get("primary_mappings")
        merged_primary = default_gesture_mappings()
        if isinstance(raw_primary, dict):
            for k, v in raw_primary.items():
                merged_primary[str(k)] = str(v)

        raw_secondary = data.get("secondary_mappings")
        merged_secondary = default_secondary_gesture_mappings()
        if isinstance(raw_secondary, dict):
            for k, v in raw_secondary.items():
                merged_secondary[str(k)] = str(v)

        return cls(
            pinch_enter_ratio=_clamp_float(data.get("pinch_enter_ratio"), 0.38, 0.15, 0.75),
            pinch_exit_ratio=_clamp_float(data.get("pinch_exit_ratio"), 0.52, 0.2, 0.95),
            stabilization_frames=_clamp_int(data.get("stabilization_frames"), 3, 1, 15),
            cooldown_seconds=_clamp_float(data.get("cooldown_seconds"), 0.85, 0.1, 5.0),
            palm_clear_hold_seconds=_clamp_float(
                data.get("palm_clear_hold_seconds"), 1.4, 0.4, 4.0
            ),
            post_pinch_guard_seconds=_clamp_float(
                data.get("post_pinch_guard_seconds"), 0.12, 0.0, 0.5
            ),
            interaction_sensitivity=_clamp_float(
                data.get("interaction_sensitivity"), 1.0, 0.4, 2.0
            ),
            cursor_smoothing=_clamp_float(data.get("cursor_smoothing"), 0.65, 0.0, 1.5),
            cursor_sensitivity=_clamp_float(data.get("cursor_sensitivity"), 1.0, 0.4, 2.0),
            drawing_sensitivity=_clamp_float(data.get("drawing_sensitivity"), 1.0, 0.4, 2.0),
            transform_sensitivity=_clamp_float(data.get("transform_sensitivity"), 1.0, 0.4, 2.0),
            transform_rotation_gain=_clamp_float(
                data.get("transform_rotation_gain"), 1.45, 0.5, 2.5
            ),
            dwell_select_seconds=_clamp_float(data.get("dwell_select_seconds"), 0.50, 0.0, 2.5),
            tracking_loss_grace_seconds=_clamp_float(
                data.get("tracking_loss_grace_seconds"), 0.35, 0.05, 1.2
            ),
            min_hand_distance=_clamp_float(data.get("min_hand_distance"), 0.04, 0.02, 0.2),
            mappings=merged_primary,
            secondary_mappings=merged_secondary,
        )


@dataclass
class CalibrationSettings:
    calibrated: bool = False
    pinch_enter_ratio: float = 0.38
    pinch_exit_ratio: float = 0.52
    min_hand_distance: float = 0.04
    min_confidence: float = 0.62
    interaction_smoothing: float = 1.0
    interaction_sensitivity: float = 1.0
    measured_jitter: float = 0.0
    measured_confidence: float = 0.0
    calibrated_at: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationSettings:
        enter_r = _clamp_float(data.get("pinch_enter_ratio"), 0.38, 0.18, 0.65)
        exit_r = _clamp_float(
            data.get("pinch_exit_ratio"), max(0.52, enter_r + 0.12), enter_r + 0.06, 0.85
        )
        return cls(
            calibrated=bool(data.get("calibrated", False)),
            pinch_enter_ratio=enter_r,
            pinch_exit_ratio=exit_r,
            min_hand_distance=_clamp_float(data.get("min_hand_distance"), 0.04, 0.02, 0.2),
            min_confidence=_clamp_float(data.get("min_confidence"), 0.62, 0.50, 0.90),
            interaction_smoothing=_clamp_float(data.get("interaction_smoothing"), 1.0, 0.5, 2.0),
            interaction_sensitivity=_clamp_float(
                data.get("interaction_sensitivity"), 1.0, 0.4, 2.0
            ),
            measured_jitter=_clamp_float(data.get("measured_jitter"), 0.0, 0.0, 1.0),
            measured_confidence=_clamp_float(data.get("measured_confidence"), 0.0, 0.0, 1.0),
            calibrated_at=str(data.get("calibrated_at", "")),
        )


@dataclass
class FeedbackSettings:
    show_gesture_action_hud: bool = True
    show_tracking_loss_cue: bool = True
    show_calibration_hint: bool = False
    sound_feedback_enabled: bool = False
    sound_volume: float = 0.6

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeedbackSettings:
        return cls(
            show_gesture_action_hud=bool(data.get("show_gesture_action_hud", True)),
            show_tracking_loss_cue=bool(data.get("show_tracking_loss_cue", True)),
            show_calibration_hint=bool(data.get("show_calibration_hint", False)),
            sound_feedback_enabled=bool(data.get("sound_feedback_enabled", False)),
            sound_volume=_clamp_float(data.get("sound_volume"), 0.6, 0.1, 1.0),
        )


@dataclass
class DrawingSettings:
    smoothing_method: SmoothingMethod = SmoothingMethod.ONE_EURO
    one_euro_min_cutoff: float = 2.0
    one_euro_beta: float = 7.0
    one_euro_d_cutoff: float = 1.0
    kalman_process_noise: float = 0.015
    kalman_measurement_noise: float = 0.0004
    moving_avg_window: int = 4
    brush_size: int = 7
    eraser_size: int = 28
    auto_shape_correction: bool = True
    preserve_freehand_mode: bool = False
    shape_confidence_threshold: float = 0.68
    recognition_sensitivity: float = 1.0
    correction_strength: float = 1.0
    min_stroke_points: int = 6
    max_stroke_jump_norm: float = 0.22
    brush_style: BrushStyle = BrushStyle.STANDARD
    depth_3d: float = 0.045
    mirror_draw: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DrawingSettings:
        return cls(
            smoothing_method=_parse_enum(
                SmoothingMethod, data.get("smoothing_method"), SmoothingMethod.ONE_EURO
            ),
            one_euro_min_cutoff=_clamp_float(data.get("one_euro_min_cutoff"), 2.0, 0.1, 10.0),
            one_euro_beta=_clamp_float(data.get("one_euro_beta"), 7.0, 0.0, 20.0),
            one_euro_d_cutoff=_clamp_float(data.get("one_euro_d_cutoff"), 1.0, 0.1, 10.0),
            kalman_process_noise=_clamp_float(data.get("kalman_process_noise"), 0.015, 1e-5, 1.0),
            kalman_measurement_noise=_clamp_float(
                data.get("kalman_measurement_noise"), 0.0004, 1e-6, 0.5
            ),
            moving_avg_window=_clamp_int(data.get("moving_avg_window"), 4, 1, 20),
            brush_size=_clamp_int(data.get("brush_size"), 7, 1, 60),
            eraser_size=_clamp_int(data.get("eraser_size"), 28, 4, 120),
            auto_shape_correction=bool(data.get("auto_shape_correction", True)),
            preserve_freehand_mode=bool(data.get("preserve_freehand_mode", False)),
            shape_confidence_threshold=_clamp_float(
                data.get("shape_confidence_threshold"), 0.68, 0.3, 0.98
            ),
            recognition_sensitivity=_clamp_float(
                data.get("recognition_sensitivity"), 1.0, 0.5, 1.5
            ),
            correction_strength=_clamp_float(data.get("correction_strength"), 1.0, 0.25, 1.0),
            min_stroke_points=_clamp_int(data.get("min_stroke_points"), 6, 3, 30),
            max_stroke_jump_norm=_clamp_float(data.get("max_stroke_jump_norm"), 0.22, 0.08, 0.60),
            brush_style=_parse_enum(BrushStyle, data.get("brush_style"), BrushStyle.STANDARD),
            depth_3d=_clamp_float(data.get("depth_3d"), 0.045, 0.0, 0.15),
            mirror_draw=bool(data.get("mirror_draw", False)),
        )


@dataclass
class EffectsGlobalSettings:
    master_enabled: bool = True
    intensity: float = 1.0
    particle_density: float = 1.0
    glow_strength: float = 1.0
    quality_level: PerformanceProfile = PerformanceProfile.BALANCED

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EffectsGlobalSettings:
        return cls(
            master_enabled=bool(data.get("master_enabled", True)),
            intensity=_clamp_float(data.get("intensity"), 1.0, 0.1, 2.0),
            particle_density=_clamp_float(data.get("particle_density"), 1.0, 0.2, 2.0),
            glow_strength=_clamp_float(data.get("glow_strength"), 1.0, 0.1, 2.0),
            quality_level=_parse_enum(
                PerformanceProfile, data.get("quality_level"), PerformanceProfile.BALANCED
            ),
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
    dark_tracking_studio: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UISettings:
        return cls(
            theme=_parse_enum(ThemeMode, data.get("theme"), ThemeMode.DARK_GLASS),
            glass_opacity=_clamp_float(data.get("glass_opacity"), 0.78, 0.35, 0.98),
            accent_hex=str(data.get("accent_hex", "#38BDF8")),
            show_landmarks=bool(data.get("show_landmarks", True)),
            show_hud=bool(data.get("show_hud", True)),
            side_panel_visible=bool(data.get("side_panel_visible", True)),
            dark_tracking_studio=bool(data.get("dark_tracking_studio", False)),
        )


@dataclass
class StudioSettings:
    """Top-level validated configuration model."""

    schema_version: int = 3
    camera: CameraSettings = field(default_factory=CameraSettings)
    tracking: TrackingSettings = field(default_factory=TrackingSettings)
    gestures: GestureSettings = field(default_factory=GestureSettings)
    calibration: CalibrationSettings = field(default_factory=CalibrationSettings)
    feedback: FeedbackSettings = field(default_factory=FeedbackSettings)
    drawing: DrawingSettings = field(default_factory=DrawingSettings)
    effects_global: EffectsGlobalSettings = field(default_factory=EffectsGlobalSettings)
    colors: ColorSettings = field(default_factory=ColorSettings)
    ui: UISettings = field(default_factory=UISettings)
    effects: dict[str, dict[str, Any]] = field(default_factory=default_effect_configs)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StudioSettings:
        raw_ver = data.get("schema_version")
        try:
            ver = int(raw_ver) if raw_ver is not None else 1
        except (TypeError, ValueError):
            ver = 1

        raw_effects = data.get("effects")
        merged_effects = default_effect_configs()
        if isinstance(raw_effects, dict):
            for k, v in raw_effects.items():
                if isinstance(v, dict):
                    base = merged_effects.get(str(k), {})
                    merged_effects[str(k)] = {**base, **v}

        gestures_cfg = GestureSettings.from_dict(data.get("gestures", {}) or {})
        raw_cal = data.get("calibration")
        if isinstance(raw_cal, dict):
            cal_cfg = CalibrationSettings.from_dict(raw_cal)
        else:
            # v1/v2 migration: seed CalibrationSettings cleanly from existing gesture/tracking prefs
            cal_cfg = CalibrationSettings(
                calibrated=False,
                pinch_enter_ratio=gestures_cfg.pinch_enter_ratio,
                pinch_exit_ratio=gestures_cfg.pinch_exit_ratio,
                min_hand_distance=gestures_cfg.min_hand_distance,
                interaction_sensitivity=gestures_cfg.interaction_sensitivity,
            )

        feedback_cfg = FeedbackSettings.from_dict(data.get("feedback", {}) or {})
        return cls(
            schema_version=3,
            camera=CameraSettings.from_dict(data.get("camera", {}) or {}),
            tracking=TrackingSettings.from_dict(data.get("tracking", {}) or {}, schema_version=ver),
            gestures=gestures_cfg,
            calibration=cal_cfg,
            feedback=feedback_cfg,
            drawing=DrawingSettings.from_dict(data.get("drawing", {}) or {}),
            effects_global=EffectsGlobalSettings.from_dict(data.get("effects_global", {}) or {}),
            colors=ColorSettings.from_dict(data.get("colors", {}) or {}),
            ui=UISettings.from_dict(data.get("ui", {}) or {}),
            effects=merged_effects,
        )

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["schema_version"] = 3
        raw["camera"]["filter_mode"] = self.camera.filter_mode.value
        raw["tracking"]["performance_profile"] = self.tracking.performance_profile.value
        raw["drawing"]["smoothing_method"] = self.drawing.smoothing_method.value
        raw["effects_global"]["quality_level"] = self.effects_global.quality_level.value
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
    """Loads, validates, migrates, backs up corrupt JSON, and persists StudioSettings."""

    def __init__(self, config_path: Path | None = None) -> None:
        self.config_path = config_path or (Path.home() / ".kaido_creative_studio" / "settings.json")
        self.settings = StudioSettings()
        self.last_load_warning: str = ""
        self.migrated_from_version: int | None = None

    def load(self) -> StudioSettings:
        self.last_load_warning = ""
        self.migrated_from_version = None
        if not self.config_path.exists():
            LOGGER.info("Settings file not found at %s; using defaults.", self.config_path)
            self.settings = StudioSettings()
            return self.settings
        try:
            raw_text = self.config_path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
            if not isinstance(parsed, dict):
                raise ValueError("Invalid settings root object")
            raw_ver = parsed.get("schema_version")
            try:
                parsed_ver = int(raw_ver) if raw_ver is not None else 1
            except (TypeError, ValueError):
                parsed_ver = 1
            self.settings = StudioSettings.from_dict(parsed)
            if parsed_ver < 3:
                self.migrated_from_version = parsed_ver
                LOGGER.info(
                    "Migrated user settings from schema v%d to v3 (%s).",
                    parsed_ver,
                    self.config_path.name,
                )
        except Exception as exc:
            LOGGER.warning(
                "Corrupted or unreadable settings file (%s): %s. Restoring defaults.",
                self.config_path.name,
                exc,
            )
            try:
                backup_path = self.config_path.with_suffix(".json.corrupt.bak")
                shutil.copy2(self.config_path, backup_path)
            except Exception:
                pass
            self.last_load_warning = (
                "Settings file was invalid or corrupted — defaults restored (backup saved)."
            )
            self.settings = StudioSettings()
        return self.settings

    def save(self) -> Path:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.settings.to_dict(), indent=2)
        tmp_path = self.config_path.with_suffix(".json.tmp")
        tmp_path.write_text(payload, encoding="utf-8")
        tmp_path.replace(self.config_path)
        LOGGER.debug("Saved settings cleanly to %s.", self.config_path.name)
        return self.config_path

    def reset(self) -> StudioSettings:
        self.settings = StudioSettings()
        self.last_load_warning = ""
        self.migrated_from_version = None
        LOGGER.info("Reset settings to defaults.")
        return self.settings
