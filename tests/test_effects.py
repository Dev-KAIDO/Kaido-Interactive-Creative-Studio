"""Stage 6 tests: bounded particle pool, lifetime pruning, and all 7 visual effects."""

from __future__ import annotations

import numpy as np
from tests.test_core_config_camera_tracking import _make_hand_landmarks

from kaido_studio.core.models import (
    ActionType,
    EffectConfig,
    EffectType,
    GestureDecision,
    GestureType,
    Point2D,
    RGBAColor,
)
from kaido_studio.effects.engine import EffectsEngine
from kaido_studio.tracking.hand_tracker import HandTracker, RawHandDetection


def test_particle_pool_is_bounded_and_expires_cleanly() -> None:
    engine = EffectsEngine(max_particles=40)
    engine.set_config(
        EffectType.PARTICLE_TRAIL,
        EffectConfig(
            enabled=True,
            color=RGBAColor(255, 180, 0),
            particle_count=20,
            lifetime=0.2,
        ),
    )
    hand = HandTracker.build_tracked_hand(
        RawHandDetection("Right", 0.95, _make_hand_landmarks((False, True, False, False, False)))
    )
    decision = GestureDecision(
        gesture=GestureType.DRAW,
        action=ActionType.DRAW,
        cursor=Point2D(0.5, 0.5),
        hand=hand,
    )

    for _ in range(10):
        engine.update(dt=0.03, width=640, height=480, decision=decision, is_drawing=True)

    assert len(engine.particles) <= 40

    # Stop drawing & advance time past lifetime -> particles decay to 0!
    idle_decision = GestureDecision()
    for _ in range(10):
        engine.update(dt=0.05, width=640, height=480, decision=idle_decision, is_drawing=False)

    assert len(engine.particles) == 0


def test_all_seven_effects_render_without_shape_changes() -> None:
    configs = {
        eff: EffectConfig(
            enabled=True, color=RGBAColor(0, 212, 255), intensity=0.9, particle_count=4
        )
        for eff in EffectType
    }
    engine = EffectsEngine(configs=configs, max_particles=200)
    hand = HandTracker.build_tracked_hand(
        RawHandDetection("Right", 0.95, _make_hand_landmarks((True, True, True, True, True)))
    )
    drawing_layer = np.zeros((240, 320, 4), dtype=np.uint8)
    drawing_layer[100:120, 100:220] = (255, 200, 40, 255)

    # Frame 1 -> Frame 2 rapid move to trigger HandMovement shockwave
    d1 = GestureDecision(
        gesture=GestureType.OPEN_PALM,
        action=ActionType.SPIRAL_ENERGY,
        cursor=Point2D(0.3, 0.5),
        hand=hand,
    )
    d2 = GestureDecision(
        gesture=GestureType.OPEN_PALM,
        action=ActionType.SPIRAL_ENERGY,
        cursor=Point2D(0.7, 0.5),
        hand=hand,
    )
    hand.palm_center = Point2D(0.3, 0.5)
    engine.update(0.03, 320, 240, d1, is_drawing=True, drawing_layer_bgra=drawing_layer)
    hand.palm_center = Point2D(0.7, 0.5)
    ctx = engine.update(0.03, 320, 240, d2, is_drawing=True, drawing_layer_bgra=drawing_layer)

    base = np.full((240, 320, 3), 40, dtype=np.uint8)
    out = engine.render(base, ctx)
    assert out.shape == (240, 320, 3)
    assert out.dtype == np.uint8
    assert np.any(out > 40)
    # Corners far from particles/drawings stay untouched at 40
    assert tuple(out[0, 0]) == (40, 40, 40)
    assert len(engine.particles) > 0
    assert len(engine.rings) >= 1

    # Master toggle disables effects cleanly
    assert engine.toggle_master() is False
    out_off = engine.render(base, ctx)
    assert np.array_equal(out_off, base)
