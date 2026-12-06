"""Modular real-time camera visual filters separated from the drawing canvas."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from kaido_studio.core.models import CameraFilterMode

FilterFn = Callable[[np.ndarray, float], np.ndarray]

_SEPIA_MATRIX = np.array(
    [
        [0.131, 0.534, 0.272],
        [0.168, 0.686, 0.349],
        [0.189, 0.769, 0.393],
    ],
    dtype=np.float32,
)


def _blend_intensity(original: np.ndarray, processed: np.ndarray, intensity: float) -> np.ndarray:
    t = max(0.0, min(1.0, float(intensity)))
    if t >= 0.999:
        return processed
    if t <= 0.001:
        return original
    return cv2.addWeighted(processed, t, original, 1.0 - t, 0)


def filter_natural(frame_bgr: np.ndarray, intensity: float = 1.0) -> np.ndarray:
    return frame_bgr


def filter_grayscale(frame_bgr: np.ndarray, intensity: float = 1.0) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return _blend_intensity(frame_bgr, gray_bgr, intensity)


def filter_black_and_white(frame_bgr: np.ndarray, intensity: float = 1.0) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bw = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw_bgr = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
    return _blend_intensity(frame_bgr, bw_bgr, intensity)


def filter_negative(frame_bgr: np.ndarray, intensity: float = 1.0) -> np.ndarray:
    inv = cv2.bitwise_not(frame_bgr)
    return _blend_intensity(frame_bgr, inv, intensity)


def filter_sepia(frame_bgr: np.ndarray, intensity: float = 1.0) -> np.ndarray:
    sepia = np.clip(frame_bgr.astype(np.float32) @ _SEPIA_MATRIX.T, 0, 255).astype(np.uint8)
    return _blend_intensity(frame_bgr, sepia, intensity)


def filter_edge_detection(frame_bgr: np.ndarray, intensity: float = 1.0) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 55, 145)
    dark_bg = (frame_bgr.astype(np.float32) * 0.22).astype(np.uint8)
    # Neon cyan edge highlight over dimmed feed
    dark_bg[edges > 0] = (255, 220, 60)
    return _blend_intensity(frame_bgr, dark_bg, intensity)


def filter_artistic(frame_bgr: np.ndarray, intensity: float = 1.0) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    small = cv2.resize(frame_bgr, (max(32, w // 2), max(24, h // 2)), interpolation=cv2.INTER_AREA)
    smoothed = cv2.bilateralFilter(small, d=7, sigmaColor=65, sigmaSpace=65)
    # Gentle color quantization + crisp ink contours
    quant = ((smoothed // 24) * 24 + 12).astype(np.uint8)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.adaptiveThreshold(
        cv2.medianBlur(gray, 5),
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        9,
        6,
    )
    cartoon_small = cv2.bitwise_and(quant, quant, mask=edges)
    cartoon = cv2.resize(cartoon_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return _blend_intensity(frame_bgr, cartoon, intensity)


CAMERA_FILTER_LABELS: dict[CameraFilterMode, str] = {
    CameraFilterMode.NATURAL: "Natural",
    CameraFilterMode.BLACK_AND_WHITE: "Black & White",
    CameraFilterMode.GRAYSCALE: "Grayscale",
    CameraFilterMode.NEGATIVE: "Negative",
    CameraFilterMode.SEPIA: "Sepia",
    CameraFilterMode.EDGE_DETECTION: "Edge Detection",
    CameraFilterMode.ARTISTIC: "Artistic Paint",
}


class CameraFilterPipeline:
    """Extensible registry-based real-time camera image processor."""

    def __init__(
        self,
        mode: CameraFilterMode = CameraFilterMode.NATURAL,
        intensity: float = 1.0,
    ) -> None:
        self.mode = mode
        self.intensity = max(0.0, min(1.0, float(intensity)))
        self._registry: dict[str, FilterFn] = {
            CameraFilterMode.NATURAL.value: filter_natural,
            CameraFilterMode.BLACK_AND_WHITE.value: filter_black_and_white,
            CameraFilterMode.GRAYSCALE.value: filter_grayscale,
            CameraFilterMode.NEGATIVE.value: filter_negative,
            CameraFilterMode.SEPIA.value: filter_sepia,
            CameraFilterMode.EDGE_DETECTION.value: filter_edge_detection,
            CameraFilterMode.ARTISTIC.value: filter_artistic,
        }

    def register_filter(self, key: str, fn: FilterFn) -> None:
        self._registry[key] = fn

    def available_modes(self) -> list[str]:
        return list(self._registry.keys())

    def set_mode(self, mode: CameraFilterMode | str) -> None:
        self.mode = mode if isinstance(mode, CameraFilterMode) else CameraFilterMode(mode)

    def set_intensity(self, intensity: float) -> None:
        self.intensity = max(0.0, min(1.0, float(intensity)))

    def process(self, frame_bgr: np.ndarray) -> np.ndarray:
        if frame_bgr is None or frame_bgr.size == 0:
            return frame_bgr
        fn = self._registry.get(self.mode.value, filter_natural)
        out = fn(frame_bgr, self.intensity)
        if out.shape != frame_bgr.shape:
            out = cv2.resize(out, (frame_bgr.shape[1], frame_bgr.shape[0]))
        return out
