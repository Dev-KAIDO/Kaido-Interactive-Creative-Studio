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
    drawing_revision: int = -1
    drawing_roi: tuple[int, int, int, int] | None = None
    roi_checked: bool = False
    glow_downsample: int = 2
    glow_strength: float = 1.0
    dynamic_layer_bgra: np.ndarray | None = None
    dynamic_roi: tuple[int, int, int, int] | None = None
    committed_revision: int = -1
    committed_roi: tuple[int, int, int, int] | None = None
    dynamic_bloom_stride: int = 1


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
        count = max(
            1,
            int(
                round(self.config.particle_count * self.config.intensity * engine.particle_density)
            ),
        )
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
    """ROI-aware downsampled additive Gaussian bloom with separate static & active-stroke caches."""

    effect_type = EffectType.NEON_GLOW

    def __init__(self, config: EffectConfig) -> None:
        self.config = config
        self._cached_key: tuple[int, int, int, float, int] | None = None
        self._cached_roi: tuple[int, int, int, int] | None = None
        self._cached_glow: np.ndarray | None = None
        self._dyn_frame_idx: int = 0
        self._cached_dyn_roi: tuple[int, int, int, int] | None = None
        self._cached_dyn_glow: np.ndarray | None = None

    def clear(self) -> None:
        self._cached_key = None
        self._cached_roi = None
        self._cached_glow = None
        self._cached_dyn_roi = None
        self._cached_dyn_glow = None

    def update(self, ctx: EffectContext, engine: EffectsEngine) -> None:
        pass

    @staticmethod
    def _compute_bloom_for_roi(
        layer: np.ndarray,
        src_roi: tuple[int, int, int, int],
        w: int,
        h: int,
        k: int,
        ds: int,
    ) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
        pad = k * ds + 6
        y0 = max(0, src_roi[0] - pad)
        y1 = min(h, src_roi[1] + pad)
        x0 = max(0, src_roi[2] - pad)
        x1 = min(w, src_roi[3] + pad)
        cw = x1 - x0
        ch = y1 - y0
        if cw <= 1 or ch <= 1:
            return None

        crop_bgra = layer[y0:y1, x0:x1]
        sw = max(8, cw // ds)
        sh = max(8, ch // ds)
        small_bgra = cv2.resize(crop_bgra, (sw, sh), interpolation=cv2.INTER_LINEAR)
        s_fg = small_bgra[:, :, :3].astype(np.uint16)
        s_a = small_bgra[:, :, 3:4].astype(np.uint16)
        t = s_fg * s_a + 128
        small_premult = ((t + (t >> 8)) >> 8).astype(np.uint8)
        blurred_small = cv2.GaussianBlur(small_premult, (k, k), 0)
        glow_crop = cv2.resize(blurred_small, (cw, ch), interpolation=cv2.INTER_LINEAR)
        return glow_crop, (y0, y1, x0, x1)

    def render(
        self, frame_bgr: np.ndarray, ctx: EffectContext, engine: EffectsEngine
    ) -> np.ndarray:
        if not self.config.enabled or ctx.drawing_layer_bgra is None:
            return frame_bgr

        layer = ctx.drawing_layer_bgra
        h, w = frame_bgr.shape[:2]
        ds = max(2, int(ctx.glow_downsample))
        k = max(5, int(round(9 + self.config.size * (4.0 / ds))) | 1)
        weight = max(
            0.05,
            min(
                1.6,
                self.config.intensity
                * self.config.opacity
                * 0.95
                * engine.global_intensity
                * ctx.glow_strength,
            ),
        )

        # Dual-layer path: reuse cached static bloom while blurring ONLY the live active stroke ROI
        if ctx.committed_revision >= 0 and ctx.dynamic_layer_bgra is not None:
            c_roi = ctx.committed_roi
            if c_roi is not None:
                c_key = (ctx.committed_revision, w, h, round(self.config.size, 3), ds)
                if self._cached_key != c_key or self._cached_glow is None:
                    res = self._compute_bloom_for_roi(layer, c_roi, w, h, k, ds)
                    if res is not None:
                        self._cached_glow, self._cached_roi = res
                        self._cached_key = c_key
                if self._cached_glow is not None and self._cached_roi is not None:
                    y0, y1, x0, x1 = self._cached_roi
                    cv2.addWeighted(
                        frame_bgr[y0:y1, x0:x1],
                        1.0,
                        self._cached_glow,
                        weight,
                        0.0,
                        dst=frame_bgr[y0:y1, x0:x1],
                    )
            else:
                self._cached_key = None
                self._cached_glow = None

            d_roi = ctx.dynamic_roi
            if d_roi is not None:
                stride = max(1, int(ctx.dynamic_bloom_stride))
                self._dyn_frame_idx += 1
                if (
                    self._cached_dyn_glow is None
                    or stride == 1
                    or (self._dyn_frame_idx % stride == 0)
                ):
                    dyn_ds = max(ds, 4)
                    dyn_k = max(5, int(round(9 + self.config.size * (4.0 / dyn_ds))) | 1)
                    d_res = self._compute_bloom_for_roi(
                        ctx.dynamic_layer_bgra, d_roi, w, h, dyn_k, dyn_ds
                    )
                    if d_res is not None:
                        self._cached_dyn_glow, self._cached_dyn_roi = d_res
                if self._cached_dyn_glow is not None and self._cached_dyn_roi is not None:
                    dy0, dy1, dx0, dx1 = self._cached_dyn_roi
                    if (
                        dy1 <= h
                        and dx1 <= w
                        and self._cached_dyn_glow.shape[:2] == (dy1 - dy0, dx1 - dx0)
                    ):
                        cv2.addWeighted(
                            frame_bgr[dy0:dy1, dx0:dx1],
                            1.0,
                            self._cached_dyn_glow,
                            weight,
                            0.0,
                            dst=frame_bgr[dy0:dy1, dx0:dx1],
                        )
            else:
                self._cached_dyn_glow = None
                self._cached_dyn_roi = None
            return frame_bgr

        # Single-layer legacy/direct path (full cache support when drawing_revision >= 0)
        if ctx.roi_checked and ctx.drawing_roi is None:
            self._cached_key = None
            self._cached_glow = None
            return frame_bgr

        cache_key = (ctx.drawing_revision, w, h, round(self.config.size, 3), ds)
        glow_crop: np.ndarray | None = None
        glow_roi: tuple[int, int, int, int] | None = None

        if (
            ctx.drawing_revision >= 0
            and self._cached_key == cache_key
            and self._cached_glow is not None
        ):
            glow_crop = self._cached_glow
            glow_roi = self._cached_roi
        else:
            src_roi = ctx.drawing_roi
            if src_roi is None:
                rows = np.flatnonzero(layer[:, :, 3].any(axis=1))
                if rows.size == 0:
                    return frame_bgr
                cols = np.flatnonzero(layer[:, :, 3].any(axis=0))
                src_roi = (
                    int(rows[0]),
                    int(rows[-1]) + 1,
                    int(cols[0]),
                    int(cols[-1]) + 1,
                )

            res = self._compute_bloom_for_roi(layer, src_roi, w, h, k, ds)
            if res is None:
                return frame_bgr
            glow_crop, glow_roi = res
            if ctx.drawing_revision >= 0:
                self._cached_key = cache_key
                self._cached_roi = glow_roi
                self._cached_glow = glow_crop

        y0, y1, x0, x1 = glow_roi
        cv2.addWeighted(
            frame_bgr[y0:y1, x0:x1],
            1.0,
            glow_crop,
            weight,
            0.0,
            dst=frame_bgr[y0:y1, x0:x1],
        )
        return frame_bgr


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
                cnt = max(
                    1, int(round((self.config.particle_count // 2) * engine.particle_density))
                )
                for _ in range(cnt):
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
        pts = list(self._trail)
        px_pts = [(int(round(x * ctx.width)), int(round(y * ctx.height)), hue) for x, y, hue in pts]
        pad = max(8, int(round(4 + self.config.size * 1.6)))
        xs = [p[0] for p in px_pts]
        ys = [p[1] for p in px_pts]
        x0 = max(0, min(xs) - pad)
        y0 = max(0, min(ys) - pad)
        x1 = min(ctx.width, max(xs) + pad + 1)
        y1 = min(ctx.height, max(ys) + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return frame_bgr

        dst_roi = frame_bgr[y0:y1, x0:x1]
        overlay = dst_roi.copy()
        n = len(px_pts)
        for i in range(1, n):
            p1 = (px_pts[i - 1][0] - x0, px_pts[i - 1][1] - y0)
            p2 = (px_pts[i][0] - x0, px_pts[i][1] - y0)
            hue = px_pts[i][2]
            t = i / n
            thick = max(2, int(round((2.0 + self.config.size * 1.4) * t)))
            cv2.line(overlay, p1, p2, _hsv_to_bgr(int(hue), 240, 255), thick, cv2.LINE_AA)
        alpha = max(
            0.05,
            min(1.0, self.config.opacity * self.config.intensity * engine.global_intensity * 0.8),
        )
        cv2.addWeighted(overlay, alpha, dst_roi, 1.0 - alpha, 0.0, dst=dst_roi)
        return frame_bgr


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
        cx = int(round(ctx.palm_center.x * ctx.width))
        cy = int(round(ctx.palm_center.y * ctx.height))
        base_r = int(round(min(ctx.width, ctx.height) * (0.07 + 0.015 * math.sin(self._phase))))
        r_inner = max(12, base_r)
        r_outer = max(18, int(base_r * 1.35))
        pad = r_outer + 6
        x0 = max(0, cx - pad)
        y0 = max(0, cy - pad)
        x1 = min(ctx.width, cx + pad + 1)
        y1 = min(ctx.height, cy + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return frame_bgr

        dst_roi = frame_bgr[y0:y1, x0:x1]
        overlay = dst_roi.copy()
        bgr = self.config.color.to_bgr()
        lc = (cx - x0, cy - y0)
        cv2.circle(overlay, lc, r_inner, bgr, 2, cv2.LINE_AA)
        cv2.circle(overlay, lc, r_outer, bgr, 1, cv2.LINE_AA)
        alpha = max(
            0.05,
            min(0.75, self.config.opacity * self.config.intensity * engine.global_intensity * 0.45),
        )
        cv2.addWeighted(overlay, alpha, dst_roi, 1.0 - alpha, 0.0, dst=dst_roi)
        return frame_bgr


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
        count = max(
            2, int(round(self.config.particle_count * active_boost * engine.particle_density))
        )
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
        self._overlay_buf: np.ndarray | None = None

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
        pts = list(self._history)
        px_pts = [(int(round(px * ctx.width)), int(round(py * ctx.height))) for px, py in pts]
        pad = max(8, int(round(self.config.size * 2.0 + 4)))
        xs = [p[0] for p in px_pts]
        ys = [p[1] for p in px_pts]
        x0 = max(0, min(xs) - pad)
        y0 = max(0, min(ys) - pad)
        x1 = min(ctx.width, max(xs) + pad + 1)
        y1 = min(ctx.height, max(ys) + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return frame_bgr

        if self._overlay_buf is None or self._overlay_buf.shape != frame_bgr.shape:
            self._overlay_buf = np.zeros_like(frame_bgr)
        else:
            self._overlay_buf[y0:y1, x0:x1].fill(0)
        ov_roi = self._overlay_buf[y0:y1, x0:x1]
        n = len(px_pts)
        bgr = self.config.color.to_bgr()
        for i in range(1, n):
            t = i / n
            p1 = (px_pts[i - 1][0] - x0, px_pts[i - 1][1] - y0)
            p2 = (px_pts[i][0] - x0, px_pts[i][1] - y0)
            col = (int(bgr[0] * t), int(bgr[1] * t), int(bgr[2] * t))
            cv2.line(
                ov_roi, p1, p2, col, max(1, int(round(self.config.size * 1.8 * t))), cv2.LINE_AA
            )
        weight = max(
            0.1, min(1.3, self.config.intensity * self.config.opacity * engine.global_intensity)
        )
        dst_roi = frame_bgr[y0:y1, x0:x1]
        cv2.addWeighted(dst_roi, 1.0, ov_roi, weight, 0.0, dst=dst_roi)
        return frame_bgr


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
            count = max(2, int(round(self.config.particle_count * engine.particle_density)))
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


def _build_hsv_lut_240() -> tuple[tuple[int, int, int], ...]:
    arr = np.zeros((180, 1, 3), dtype=np.uint8)
    arr[:, 0, 0] = np.arange(180, dtype=np.uint8)
    arr[:, 0, 1] = 240
    arr[:, 0, 2] = 255
    bgr = cv2.cvtColor(arr, cv2.COLOR_HSV2BGR)[:, 0, :]
    return tuple((int(b), int(g), int(r)) for b, g, r in bgr)


_HSV_240_LUT: tuple[tuple[int, int, int], ...] = _build_hsv_lut_240()


def _hsv_to_bgr(h: int, s: int, v: int) -> tuple[int, int, int]:
    idx = max(0, min(179, int(h)))
    if s == 240 and v == 255:
        return _HSV_240_LUT[idx]
    hsv = np.uint8([[[idx, max(0, min(255, s)), max(0, min(255, v))]]])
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
        self._particle_buf: np.ndarray | None = None
        self.glow_downsample: int = 2
        self.global_intensity: float = 1.0
        self.particle_density: float = 1.0
        self.glow_strength: float = 1.0
        self.dynamic_bloom_stride: int = 1
        self._init_effects(configs or {})

    def _any_effect_enabled(self) -> bool:
        return any(eff.config.enabled for eff in self._effects.values())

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
        secondary_decision: GestureDecision | None = None,
        *,
        drawing_revision: int = -1,
        drawing_roi: tuple[int, int, int, int] | None = None,
        roi_checked: bool = False,
        dynamic_layer_bgra: np.ndarray | None = None,
        dynamic_roi: tuple[int, int, int, int] | None = None,
        committed_revision: int = -1,
        committed_roi: tuple[int, int, int, int] | None = None,
    ) -> EffectContext:
        safe_dt = max(1e-4, min(0.1, float(dt)))
        any_enabled = self.master_enabled and self._any_effect_enabled()

        # Fast-path exit when FX are completely off and particle pools are already empty
        if not any_enabled and not self.particles and not self.rings:
            self._prev_cursor = None
            return EffectContext(
                dt=safe_dt,
                width=width,
                height=height,
                cursor=decision.cursor,
                palm_center=None,
                is_drawing=is_drawing,
                action=decision.action,
                hand_speed=0.0,
            )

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
            drawing_revision=drawing_revision,
            drawing_roi=drawing_roi,
            roi_checked=roi_checked,
            glow_downsample=self.glow_downsample,
            glow_strength=self.glow_strength,
            dynamic_layer_bgra=dynamic_layer_bgra,
            dynamic_roi=dynamic_roi,
            committed_revision=committed_revision,
            committed_roi=committed_roi,
            dynamic_bloom_stride=self.dynamic_bloom_stride,
        )

        # Prune expired particles & rings in-place cleanly without deque reallocation
        for _ in range(len(self.particles)):
            p = self.particles.popleft()
            if p.update(safe_dt):
                self.particles.append(p)
        for _ in range(len(self.rings)):
            r = self.rings.popleft()
            if r.update(safe_dt):
                self.rings.append(r)

        if any_enabled:
            for effect in self._effects.values():
                effect.update(ctx, self)
            if (
                secondary_decision is not None
                and secondary_decision.hand is not None
                and secondary_decision.action == ActionType.SPIRAL_ENERGY
            ):
                sec_ctx = EffectContext(
                    dt=safe_dt,
                    width=width,
                    height=height,
                    cursor=secondary_decision.cursor,
                    palm_center=secondary_decision.hand.palm_center,
                    is_drawing=False,
                    action=secondary_decision.action,
                    hand_speed=0.0,
                    drawing_layer_bgra=None,
                )
                for eff_type in (EffectType.SPIRAL_PARTICLES, EffectType.MAGIC_AURA):
                    self._effects[eff_type].update(sec_ctx, self)

        return ctx

    def render(self, frame_bgr: np.ndarray, ctx: EffectContext) -> np.ndarray:
        if not self.master_enabled or frame_bgr is None or frame_bgr.size == 0:
            return frame_bgr
        if not self._any_effect_enabled() and not self.particles and not self.rings:
            return frame_bgr

        out = frame_bgr
        for effect in self._effects.values():
            out = effect.render(out, ctx, self)

        if self.particles or self.rings:
            h, w = out.shape[:2]
            scale_px = min(w, h) / 720.0
            min_px, min_py = w, h
            max_px, max_py = 0, 0

            draw_parts: list[tuple[int, int, int, tuple[int, int, int]]] = []
            for p in self.particles:
                ratio = p.life_ratio
                if ratio <= 0.0:
                    continue
                px = int(round(p.x * w))
                py = int(round(p.y * h))
                if 0 <= px < w and 0 <= py < h:
                    rad = max(1, int(round(p.size * scale_px * (0.4 + 0.6 * ratio))))
                    fade = ratio * p.opacity * self.global_intensity
                    col = (
                        min(255, int(p.color_bgr[0] * fade)),
                        min(255, int(p.color_bgr[1] * fade)),
                        min(255, int(p.color_bgr[2] * fade)),
                    )
                    draw_parts.append((px, py, rad, col))
                    min_px = min(min_px, px - rad - 1)
                    min_py = min(min_py, py - rad - 1)
                    max_px = max(max_px, px + rad + 2)
                    max_py = max(max_py, py + rad + 2)

            draw_rings: list[tuple[int, int, int, tuple[int, int, int]]] = []
            for ring in self.rings:
                ratio = max(0.0, ring.life / max(ring.max_life, 1e-6))
                cx = int(round(ring.x * w))
                cy = int(round(ring.y * h))
                rad = max(2, int(round(ring.radius * min(w, h))))
                fade = ratio * ring.opacity * self.global_intensity
                col = (
                    min(255, int(ring.color_bgr[0] * fade)),
                    min(255, int(ring.color_bgr[1] * fade)),
                    min(255, int(ring.color_bgr[2] * fade)),
                )
                draw_rings.append((cx, cy, rad, col))
                min_px = min(min_px, cx - rad - 3)
                min_py = min(min_py, cy - rad - 3)
                max_px = max(max_px, cx + rad + 4)
                max_py = max(max_py, cy + rad + 4)

            if draw_parts or draw_rings:
                x0 = max(0, min_px)
                y0 = max(0, min_py)
                x1 = min(w, max_px)
                y1 = min(h, max_py)
                if x1 > x0 and y1 > y0:
                    if self._particle_buf is None or self._particle_buf.shape != out.shape:
                        self._particle_buf = np.zeros_like(out)
                    else:
                        self._particle_buf[y0:y1, x0:x1].fill(0)
                    p_roi = self._particle_buf[y0:y1, x0:x1]
                    for px, py, rad, col in draw_parts:
                        cv2.circle(p_roi, (px - x0, py - y0), rad, col, -1, cv2.LINE_AA)
                    for cx, cy, rad, col in draw_rings:
                        cv2.circle(p_roi, (cx - x0, cy - y0), rad, col, 2, cv2.LINE_AA)
                    dst_roi = out[y0:y1, x0:x1]
                    cv2.add(dst_roi, p_roi, dst=dst_roi)
        return out
