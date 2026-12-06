"""Extensible real-time visual effects engine with bounded particle pool."""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from kaido_studio.core.models import (
    ActionType,
    EffectConfig,
    EffectType,
    GestureDecision,
    Point2D,
)


@dataclass(slots=True)
class Particle:
    """Delta-time particle upgraded from legacy air_drawing.py & rasngan.py."""

    x: float
    y: float
    vx: float
    vy: float
    size: float
    color_bgr: tuple[int, int, int]
    life: float
    max_life: float
    opacity: float = 0.9
    drag: float = 0.96

    def update(self, dt: float) -> bool:
        self.x += self.vx * dt
        self.y += self.vy * dt
        damp = self.drag ** max(0.2, dt * 60.0)
        self.vx *= damp
        self.vy *= damp
        self.life -= dt
        return self.life > 0.0

    @property
    def life_ratio(self) -> float:
        if self.max_life <= 1e-6:
            return 0.0
        return max(0.0, min(1.0, self.life / self.max_life))


@dataclass(slots=True)
class ShockwaveRing:
    """Expanding radial kinetic pulse for Hand Movement & Magic Aura effects."""

    x: float
    y: float
    radius: float
    max_radius: float
    color_bgr: tuple[int, int, int]
    life: float
    max_life: float
    opacity: float = 0.8

    def update(self, dt: float) -> bool:
        self.life -= dt
        progress = 1.0 - max(0.0, self.life / max(self.max_life, 1e-6))
        self.radius = self.max_radius * progress
        return self.life > 0.0


@dataclass(slots=True)
class EffectContext:
    """Normalized [0..1] per-frame spatial inputs passed to effects."""

    dt: float
    width: int
    height: int
    cursor: Point2D | None
    palm_center: Point2D | None
    is_drawing: bool
    action: ActionType
    hand_speed: float
    drawing_layer_bgra: np.ndarray | None = None


class VisualEffect(Protocol):
    """Plugin interface for independent visual effects."""

    effect_type: EffectType
    config: EffectConfig

    def update(self, ctx: EffectContext, engine: EffectsEngine) -> None: ...

    def render(
        self, frame_bgr: np.ndarray, ctx: EffectContext, engine: EffectsEngine
    ) -> np.ndarray: ...

    def clear(self) -> None: ...


class ParticleTrailEffect:
    """Emits glowing sparks along drawing cursor movement (evolved from air_drawing.py)."""

    effect_type = EffectType.PARTICLE_TRAIL

    def __init__(self, config: EffectConfig) -> None:
        self.config = config

    def clear(self) -> None:
        pass

    def update(self, ctx: EffectContext, engine: EffectsEngine) -> None:
        if not self.config.enabled or ctx.cursor is None:
            return
        if not ctx.is_drawing and ctx.hand_speed < 0.15:
            return
        count = max(1, int(round(self.config.particle_count * self.config.intensity)))
        base_bgr = self.config.color.to_bgr()
        speed_scale = 0.08 * self.config.speed
        for _ in range(count):
            jitter_b = max(0, min(255, base_bgr[0] + random.randint(-25, 25)))
            jitter_g = max(0, min(255, base_bgr[1] + random.randint(-35, 35)))
            jitter_r = max(0, min(255, base_bgr[2] + random.randint(-20, 20)))
            engine.spawn_particle(
                Particle(
                    x=ctx.cursor.x + random.uniform(-0.005, 0.005),
                    y=ctx.cursor.y + random.uniform(-0.005, 0.005),
                    vx=random.uniform(-speed_scale, speed_scale),
                    vy=random.uniform(-speed_scale, speed_scale),
                    size=max(1.5, self.config.size * random.uniform(0.7, 1.3)),
                    color_bgr=(jitter_b, jitter_g, jitter_r),
                    life=self.config.lifetime * random.uniform(0.6, 1.2),
                    max_life=self.config.lifetime,
                    opacity=self.config.opacity,
                )
            )

    def render(
        self, frame_bgr: np.ndarray, ctx: EffectContext, engine: EffectsEngine
    ) -> np.ndarray:
        return frame_bgr


class NeonGlowEffect:
    """Fast half-resolution additive Gaussian bloom around active drawing strokes."""

    effect_type = EffectType.NEON_GLOW

    def __init__(self, config: EffectConfig) -> None:
        self.config = config

    def clear(self) -> None:
        pass

    def update(self, ctx: EffectContext, engine: EffectsEngine) -> None:
        pass

    def render(
        self, frame_bgr: np.ndarray, ctx: EffectContext, engine: EffectsEngine
    ) -> np.ndarray:
        if not self.config.enabled or ctx.drawing_layer_bgra is None:
            return frame_bgr
        layer = ctx.drawing_layer_bgra
        if not np.any(layer[:, :, 3]):
            return frame_bgr

        h, w = frame_bgr.shape[:2]
        small_w, small_h = max(32, w // 2), max(24, h // 2)
        fg_bgr = layer[:, :, :3]
        alpha_mask = layer[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
        premult = (fg_bgr.astype(np.float32) * alpha_mask).astype(np.uint8)
        small = cv2.resize(premult, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
        k = max(5, int(round(9 + self.config.size * 2.0)) | 1)
        blurred_small = cv2.GaussianBlur(small, (k, k), 0)
        glow_full = cv2.resize(blurred_small, (w, h), interpolation=cv2.INTER_LINEAR)
        weight = max(0.05, min(1.4, self.config.intensity * self.config.opacity * 0.95))
        return cv2.addWeighted(frame_bgr, 1.0, glow_full, weight, 0)


class RainbowTrailEffect:
    """HSV-cycling iridescent ribbon + chromatic particles along moving fingertip."""

    effect_type = EffectType.RAINBOW_TRAIL

    def __init__(self, config: EffectConfig) -> None:
        self.config = config
        self._trail: deque[tuple[float, float, float]] = deque(maxlen=28)
        self._hue: float = 0.0

    def clear(self) -> None:
        self._trail.clear()

    def update(self, ctx: EffectContext, engine: EffectsEngine) -> None:
        if not self.config.enabled:
            self._trail.clear()
            return
        self._hue = (self._hue + 140.0 * ctx.dt * self.config.speed) % 180.0
        if ctx.cursor is not None:
            self._trail.append((ctx.cursor.x, ctx.cursor.y, self._hue))
            if ctx.is_drawing or ctx.hand_speed > 0.12:
                bgr = _hsv_to_bgr(int(self._hue), 240, 255)
                for _ in range(max(1, self.config.particle_count // 2)):
                    engine.spawn_particle(
                        Particle(
                            x=ctx.cursor.x,
                            y=ctx.cursor.y,
                            vx=random.uniform(-0.07, 0.07) * self.config.speed,
                            vy=random.uniform(-0.07, 0.07) * self.config.speed,
                            size=max(2.0, self.config.size * 0.9),
                            color_bgr=bgr,
                            life=self.config.lifetime * 0.85,
                            max_life=self.config.lifetime * 0.85,
                            opacity=self.config.opacity,
                        )
                    )
        elif self._trail:
            self._trail.popleft()

    def render(
        self, frame_bgr: np.ndarray, ctx: EffectContext, engine: EffectsEngine
    ) -> np.ndarray:
        if not self.config.enabled or len(self._trail) < 2:
            return frame_bgr
        overlay = frame_bgr.copy()
        pts = list(self._trail)
        n = len(pts)
        for i in range(1, n):
            x1, y1, _ = pts[i - 1]
            x2, y2, hue = pts[i]
            p1 = (int(round(x1 * ctx.width)), int(round(y1 * ctx.height)))
            p2 = (int(round(x2 * ctx.width)), int(round(y2 * ctx.height)))
            t = i / n
            thick = max(2, int(round((2.0 + self.config.size * 1.4) * t)))
            cv2.line(overlay, p1, p2, _hsv_to_bgr(int(hue), 240, 255), thick, cv2.LINE_AA)
        alpha = max(0.05, min(1.0, self.config.opacity * self.config.intensity * 0.8))
        return cv2.addWeighted(overlay, alpha, frame_bgr, 1.0 - alpha, 0)


class MagicAuraEffect:
    """Soft pulsing mystical aura halo and rising embers centered on the palm."""

    effect_type = EffectType.MAGIC_AURA

    def __init__(self, config: EffectConfig) -> None:
        self.config = config
        self._phase: float = 0.0

    def clear(self) -> None:
        self._phase = 0.0

    def update(self, ctx: EffectContext, engine: EffectsEngine) -> None:
        if not self.config.enabled or ctx.palm_center is None:
            return
        self._phase += ctx.dt * 3.5 * self.config.speed
        count = max(1, int(round(self.config.particle_count * 0.6)))
        bgr = self.config.color.to_bgr()
        for _ in range(count):
            ang = random.uniform(0.0, 2.0 * math.pi)
            rad = random.uniform(0.02, 0.065)
            engine.spawn_particle(
                Particle(
                    x=ctx.palm_center.x + rad * math.cos(ang),
                    y=ctx.palm_center.y + rad * math.sin(ang),
                    vx=random.uniform(-0.02, 0.02) * self.config.speed,
                    vy=-random.uniform(0.03, 0.09) * self.config.speed,
                    size=max(2.0, self.config.size * 0.8),
                    color_bgr=bgr,
                    life=self.config.lifetime,
                    max_life=self.config.lifetime,
                    opacity=self.config.opacity * 0.85,
                )
            )

    def render(
        self, frame_bgr: np.ndarray, ctx: EffectContext, engine: EffectsEngine
    ) -> np.ndarray:
        if not self.config.enabled or ctx.palm_center is None:
            return frame_bgr
        overlay = frame_bgr.copy()
        cx = int(round(ctx.palm_center.x * ctx.width))
        cy = int(round(ctx.palm_center.y * ctx.height))
        base_r = int(round(min(ctx.width, ctx.height) * (0.07 + 0.015 * math.sin(self._phase))))
        bgr = self.config.color.to_bgr()
        cv2.circle(overlay, (cx, cy), max(12, base_r), bgr, 2, cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), max(18, int(base_r * 1.35)), bgr, 1, cv2.LINE_AA)
        alpha = max(0.05, min(0.75, self.config.opacity * self.config.intensity * 0.45))
        return cv2.addWeighted(overlay, alpha, frame_bgr, 1.0 - alpha, 0)


class SpiralParticlesEffect:
    """Swirling energy vortex around palm landmark 9 (upgraded from legacy rasngan.py)."""

    effect_type = EffectType.SPIRAL_PARTICLES

    def __init__(self, config: EffectConfig) -> None:
        self.config = config
        self._angle: float = 0.0

    def clear(self) -> None:
        self._angle = 0.0

    def update(self, ctx: EffectContext, engine: EffectsEngine) -> None:
        if not self.config.enabled or ctx.palm_center is None:
            return
        # Activate vigorously on open-palm spiral energy, or softly when hand is present
        active_boost = 1.6 if ctx.action == ActionType.SPIRAL_ENERGY else 0.75
        self._angle += 10.0 * ctx.dt * self.config.speed * active_boost
        orbit_r = 0.045 * (0.85 + 0.3 * self.config.intensity)
        count = max(2, int(round(self.config.particle_count * active_boost)))
        base_bgr = self.config.color.to_bgr()

        for arm in range(2):
            arm_angle = self._angle + arm * math.pi
            ex = ctx.palm_center.x + orbit_r * math.cos(arm_angle)
            ey = ctx.palm_center.y + orbit_r * math.sin(arm_angle)
            tang_vx = -math.sin(arm_angle) * 0.08 * self.config.speed
            tang_vy = math.cos(arm_angle) * 0.08 * self.config.speed
            for _ in range(max(1, count // 2)):
                engine.spawn_particle(
                    Particle(
                        x=ex + random.uniform(-0.004, 0.004),
                        y=ey + random.uniform(-0.004, 0.004),
                        vx=tang_vx + random.uniform(-0.04, 0.04),
                        vy=tang_vy + random.uniform(-0.04, 0.04),
                        size=max(2.0, self.config.size * random.uniform(0.7, 1.3)),
                        color_bgr=(
                            base_bgr[0],
                            max(0, min(255, base_bgr[1] + random.randint(-45, 45))),
                            base_bgr[2],
                        ),
                        life=self.config.lifetime,
                        max_life=self.config.lifetime,
                        opacity=self.config.opacity,
                    )
                )

    def render(
        self, frame_bgr: np.ndarray, ctx: EffectContext, engine: EffectsEngine
    ) -> np.ndarray:
        return frame_bgr


class LightTrailsEffect:
    """Luminous fading streak ribbon following cursor motion."""

    effect_type = EffectType.LIGHT_TRAILS

    def __init__(self, config: EffectConfig) -> None:
        self.config = config
        self._history: deque[tuple[float, float]] = deque(maxlen=22)

    def clear(self) -> None:
        self._history.clear()

    def update(self, ctx: EffectContext, engine: EffectsEngine) -> None:
        if not self.config.enabled:
            self._history.clear()
            return
        if ctx.cursor is not None:
            self._history.append((ctx.cursor.x, ctx.cursor.y))
        elif self._history:
            self._history.popleft()

    def render(
        self, frame_bgr: np.ndarray, ctx: EffectContext, engine: EffectsEngine
    ) -> np.ndarray:
        if not self.config.enabled or len(self._history) < 2:
            return frame_bgr
        overlay = np.zeros_like(frame_bgr)
        pts = list(self._history)
        n = len(pts)
        bgr = self.config.color.to_bgr()
        for i in range(1, n):
            t = i / n
            p1 = (int(round(pts[i - 1][0] * ctx.width)), int(round(pts[i - 1][1] * ctx.height)))
            p2 = (int(round(pts[i][0] * ctx.width)), int(round(pts[i][1] * ctx.height)))
            col = (int(bgr[0] * t), int(bgr[1] * t), int(bgr[2] * t))
            cv2.line(
                overlay, p1, p2, col, max(1, int(round(self.config.size * 1.8 * t))), cv2.LINE_AA
            )
        weight = max(0.1, min(1.2, self.config.intensity * self.config.opacity))
        return cv2.addWeighted(frame_bgr, 1.0, overlay, weight, 0)


class HandMovementEffect:
    """Velocity-reactive kinetic burst & shockwaves triggered by fast hand sweeps."""

    effect_type = EffectType.HAND_MOVEMENT

    def __init__(self, config: EffectConfig) -> None:
        self.config = config
        self._cooldown: float = 0.0

    def clear(self) -> None:
        self._cooldown = 0.0

    def update(self, ctx: EffectContext, engine: EffectsEngine) -> None:
        self._cooldown = max(0.0, self._cooldown - ctx.dt)
        if not self.config.enabled or ctx.palm_center is None:
            return
        if ctx.hand_speed >= 0.45 and self._cooldown <= 0.0:
            self._cooldown = 0.14
            bgr = self.config.color.to_bgr()
            engine.spawn_ring(
                ShockwaveRing(
                    x=ctx.palm_center.x,
                    y=ctx.palm_center.y,
                    radius=0.01,
                    max_radius=0.14 * max(0.5, self.config.intensity),
                    color_bgr=bgr,
                    life=self.config.lifetime * 0.7,
                    max_life=self.config.lifetime * 0.7,
                    opacity=self.config.opacity,
                )
            )
            count = max(3, self.config.particle_count)
            for i in range(count):
                ang = (2.0 * math.pi * i) / count + random.uniform(-0.2, 0.2)
                spd = 0.22 * self.config.speed * random.uniform(0.7, 1.3)
                engine.spawn_particle(
                    Particle(
                        x=ctx.palm_center.x,
                        y=ctx.palm_center.y,
                        vx=spd * math.cos(ang),
                        vy=spd * math.sin(ang),
                        size=max(2.0, self.config.size),
                        color_bgr=bgr,
                        life=self.config.lifetime,
                        max_life=self.config.lifetime,
                        opacity=self.config.opacity,
                    )
                )

    def render(
        self, frame_bgr: np.ndarray, ctx: EffectContext, engine: EffectsEngine
    ) -> np.ndarray:
        return frame_bgr


def _hsv_to_bgr(h: int, s: int, v: int) -> tuple[int, int, int]:
    hsv = np.uint8([[[max(0, min(179, h)), max(0, min(255, s)), max(0, min(255, v))]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


class EffectsEngine:
    """Orchestrates modular effects, bounded particle physics, and fast compositing."""

    def __init__(
        self,
        configs: dict[EffectType, EffectConfig] | None = None,
        max_particles: int = 600,
        max_rings: int = 32,
    ) -> None:
        self.master_enabled: bool = True
        self.max_particles = max(10, int(max_particles))
        self.particles: deque[Particle] = deque(maxlen=self.max_particles)
        self.rings: deque[ShockwaveRing] = deque(maxlen=max(4, int(max_rings)))
        self._prev_cursor: Point2D | None = None
        self._effects: dict[EffectType, VisualEffect] = {}
        self._init_effects(configs or {})

    def _init_effects(self, configs: dict[EffectType, EffectConfig]) -> None:
        classes: dict[EffectType, type] = {
            EffectType.PARTICLE_TRAIL: ParticleTrailEffect,
            EffectType.NEON_GLOW: NeonGlowEffect,
            EffectType.RAINBOW_TRAIL: RainbowTrailEffect,
            EffectType.MAGIC_AURA: MagicAuraEffect,
            EffectType.SPIRAL_PARTICLES: SpiralParticlesEffect,
            EffectType.LIGHT_TRAILS: LightTrailsEffect,
            EffectType.HAND_MOVEMENT: HandMovementEffect,
        }
        for eff_type, cls in classes.items():
            cfg = configs.get(eff_type, EffectConfig(enabled=False))
            self._effects[eff_type] = cls(cfg)

    def get_config(self, effect_type: EffectType) -> EffectConfig:
        return self._effects[effect_type].config

    def set_config(self, effect_type: EffectType, config: EffectConfig) -> None:
        self._effects[effect_type].config = config

    def set_enabled(self, effect_type: EffectType, enabled: bool) -> None:
        self._effects[effect_type].config.enabled = bool(enabled)

    def is_enabled(self, effect_type: EffectType) -> bool:
        return self._effects[effect_type].config.enabled

    def toggle_master(self) -> bool:
        self.master_enabled = not self.master_enabled
        if not self.master_enabled:
            self.clear_runtime_particles()
        return self.master_enabled

    def clear_runtime_particles(self) -> None:
        self.particles.clear()
        self.rings.clear()
        for eff in self._effects.values():
            eff.clear()

    def spawn_particle(self, particle: Particle) -> None:
        self.particles.append(particle)

    def spawn_ring(self, ring: ShockwaveRing) -> None:
        self.rings.append(ring)

    def update(
        self,
        dt: float,
        width: int,
        height: int,
        decision: GestureDecision,
        is_drawing: bool,
        drawing_layer_bgra: np.ndarray | None = None,
    ) -> EffectContext:
        safe_dt = max(1e-4, min(0.1, float(dt)))
        cursor = decision.cursor
        palm_center = decision.hand.palm_center if decision.hand is not None else None
        hand_speed = 0.0
        ref_pt = palm_center or cursor
        if ref_pt is not None and self._prev_cursor is not None:
            hand_speed = ref_pt.distance_to(self._prev_cursor) / safe_dt
        self._prev_cursor = ref_pt

        ctx = EffectContext(
            dt=safe_dt,
            width=width,
            height=height,
            cursor=cursor,
            palm_center=palm_center,
            is_drawing=is_drawing,
            action=decision.action,
            hand_speed=hand_speed,
            drawing_layer_bgra=drawing_layer_bgra,
        )

        # Prune expired particles & rings even when master toggle is off
        alive_particles = deque(
            (p for p in self.particles if p.update(safe_dt)),
            maxlen=self.max_particles,
        )
        self.particles = alive_particles
        self.rings = deque((r for r in self.rings if r.update(safe_dt)), maxlen=self.rings.maxlen)

        if self.master_enabled:
            for effect in self._effects.values():
                effect.update(ctx, self)

        return ctx

    def render(self, frame_bgr: np.ndarray, ctx: EffectContext) -> np.ndarray:
        if not self.master_enabled or frame_bgr is None or frame_bgr.size == 0:
            return frame_bgr

        out = frame_bgr
        for effect in self._effects.values():
            out = effect.render(out, ctx, self)

        if self.particles or self.rings:
            particle_layer = np.zeros_like(out)
            h, w = out.shape[:2]
            scale_px = min(w, h) / 720.0
            for p in self.particles:
                ratio = p.life_ratio
                if ratio <= 0.0:
                    continue
                px = int(round(p.x * w))
                py = int(round(p.y * h))
                if 0 <= px < w and 0 <= py < h:
                    rad = max(1, int(round(p.size * scale_px * (0.4 + 0.6 * ratio))))
                    fade = ratio * p.opacity
                    col = (
                        int(p.color_bgr[0] * fade),
                        int(p.color_bgr[1] * fade),
                        int(p.color_bgr[2] * fade),
                    )
                    cv2.circle(particle_layer, (px, py), rad, col, -1, cv2.LINE_AA)

            for ring in self.rings:
                ratio = max(0.0, ring.life / max(ring.max_life, 1e-6))
                cx = int(round(ring.x * w))
                cy = int(round(ring.y * h))
                rad = max(2, int(round(ring.radius * min(w, h))))
                col = (
                    int(ring.color_bgr[0] * ratio * ring.opacity),
                    int(ring.color_bgr[1] * ratio * ring.opacity),
                    int(ring.color_bgr[2] * ratio * ring.opacity),
                )
                cv2.circle(particle_layer, (cx, cy), rad, col, 2, cv2.LINE_AA)

            out = cv2.add(out, particle_layer)
        return out
