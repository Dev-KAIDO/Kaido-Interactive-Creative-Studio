"""Stage 7 & 8 tests: camera visual filters and color management system."""

from __future__ import annotations

import numpy as np

from kaido_studio.camera_fx.filters import CameraFilterPipeline
from kaido_studio.colors.manager import (
    ColorManager,
    hs_to_wheel_offset,
    wheel_offset_to_hs,
)
from kaido_studio.core.models import CameraFilterMode


def test_camera_filters_preserve_shape_and_apply_expected_transforms() -> None:
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[:, :80] = (200, 60, 30)  # Blue-ish left half
    frame[:, 80:] = (40, 210, 230)  # Warm yellow-orange right half

    pipeline = CameraFilterPipeline()
    for mode in CameraFilterMode:
        pipeline.set_mode(mode)
        pipeline.set_intensity(1.0)
        out = pipeline.process(frame)
        assert out.shape == frame.shape
        assert out.dtype == np.uint8

    # Natural returns original pixel values
    pipeline.set_mode(CameraFilterMode.NATURAL)
    assert np.array_equal(pipeline.process(frame), frame)

    # Grayscale has R == G == B
    pipeline.set_mode(CameraFilterMode.GRAYSCALE)
    gray_out = pipeline.process(frame)
    assert np.array_equal(gray_out[:, :, 0], gray_out[:, :, 1])
    assert np.array_equal(gray_out[:, :, 1], gray_out[:, :, 2])

    # Negative inverts frame
    pipeline.set_mode(CameraFilterMode.NEGATIVE)
    neg_out = pipeline.process(frame)
    assert tuple(neg_out[10, 10]) == (55, 195, 225)

    # Intensity = 0.0 restores original frame
    pipeline.set_intensity(0.0)
    assert np.array_equal(pipeline.process(frame), frame)

    # Custom filter extensibility
    pipeline.register_filter(
        "warm_boost", lambda img, t: np.clip(img.astype(int) + 20, 0, 255).astype(np.uint8)
    )
    assert "warm_boost" in pipeline.available_modes()


def test_color_manager_and_circular_wheel_geometry() -> None:
    cm = ColorManager(active_hex="#38BDF8", opacity=0.8, brush_size=10)
    assert cm.active_color.to_hex() == "#38BDF8"
    assert cm.opacity == 0.8

    cm.set_rgb(255, 0, 128)
    assert cm.active_color.to_hex() == "#FF0080"

    assert cm.add_favorite() is True
    assert cm.add_favorite() is False  # Deduplicated
    assert cm.remove_favorite("#FF0080") is True

    # Circular wheel math roundtrip
    assert wheel_offset_to_hs(150.0, 0.0, 100.0) is None
    hs = wheel_offset_to_hs(60.0, 40.0, 100.0)
    assert hs is not None
    dx, dy = hs_to_wheel_offset(hs[0], hs[1], 100.0)
    assert abs(dx - 60.0) < 1e-6
    assert abs(dy - 40.0) < 1e-6

    cm.set_hsv(hs[0], hs[1], 1.0)
    style = cm.build_drawing_style(glow=True)
    assert style.glow is True
    assert style.thickness == 10
    assert style.effective_color().a == int(round(255 * 0.8))
