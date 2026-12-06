"""Camera capture management with graceful fallback and pluggable sources."""

from __future__ import annotations

import math
import sys
import time
from typing import Protocol

import cv2
import numpy as np


class FrameSource(Protocol):
    """Abstract frame source interface for real cameras, videos, or synthetic mocks."""

    def open(self) -> bool: ...

    def read(self) -> tuple[bool, np.ndarray | None]: ...

    def release(self) -> None: ...

    def is_opened(self) -> bool: ...

    def actual_size(self) -> tuple[int, int]: ...


class OpenCVCameraSource:
    """Thread-safe OpenCV VideoCapture wrapper with Windows backend fallback."""

    def __init__(
        self,
        device_index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ) -> None:
        self.device_index = device_index
        self.requested_width = width
        self.requested_height = height
        self.requested_fps = fps
        self._cap: cv2.VideoCapture | None = None
        self._size: tuple[int, int] = (width, height)

    def open(self) -> bool:
        self.release()
        backends: list[int | None] = []
        if sys.platform.startswith("win") and hasattr(cv2, "CAP_DSHOW"):
            backends.append(int(cv2.CAP_DSHOW))
        backends.append(None)
        if not sys.platform.startswith("win") and hasattr(cv2, "CAP_DSHOW"):
            backends.append(int(cv2.CAP_DSHOW))

        for backend in backends:
            cap = (
                cv2.VideoCapture(self.device_index)
                if backend is None
                else cv2.VideoCapture(self.device_index, backend)
            )
            if not cap or not cap.isOpened():
                if cap is not None:
                    cap.release()
                continue

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.requested_width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.requested_height))
            cap.set(cv2.CAP_PROP_FPS, float(self.requested_fps))
            if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)

            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                h, w = frame.shape[:2]
                self._size = (int(w), int(h))
                self._cap = cap
                return True
            cap.release()

        self._cap = None
        return False

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._cap is None or not self._cap.isOpened():
            return False, None
        ok, frame = self._cap.read()
        if not ok or frame is None or frame.size == 0:
            return False, None
        h, w = frame.shape[:2]
        self._size = (int(w), int(h))
        return True, frame

    def release(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def actual_size(self) -> tuple[int, int]:
        return self._size


class SyntheticFrameSource:
    """Studio-grade synthetic dark backdrop used for demo mode and camera-free tests."""

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = max(320, int(width))
        self.height = max(240, int(height))
        self._opened = False
        self._base_frame: np.ndarray | None = None
        self._t0 = time.monotonic()

    def _build_base(self) -> np.ndarray:
        y_grad = np.linspace(14, 28, self.height, dtype=np.uint8)[:, None]
        x_grad = np.linspace(18, 38, self.width, dtype=np.uint8)[None, :]
        b = np.clip((y_grad * 1.4 + x_grad * 0.9), 0, 255).astype(np.uint8)
        g = np.clip((y_grad * 0.9 + x_grad * 0.6), 0, 255).astype(np.uint8)
        r = np.clip((y_grad * 0.8 + x_grad * 0.5), 0, 255).astype(np.uint8)
        frame = np.dstack([b, g, r])

        # Subtle studio grid lines
        step = 64
        grid_color = (48, 38, 34)
        for x in range(0, self.width, step):
            cv2.line(frame, (x, 0), (x, self.height), grid_color, 1)
        for y in range(0, self.height, step):
            cv2.line(frame, (0, y), (self.width, y), grid_color, 1)
        return frame

    def open(self) -> bool:
        self._base_frame = self._build_base()
        self._opened = True
        self._t0 = time.monotonic()
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._opened or self._base_frame is None:
            return False, None
        frame = self._base_frame.copy()
        elapsed = time.monotonic() - self._t0
        cx = int(self.width * (0.5 + 0.14 * math.sin(elapsed * 0.7)))
        cy = int(self.height * (0.5 + 0.10 * math.cos(elapsed * 0.5)))
        cv2.circle(frame, (cx, cy), 120, (70, 50, 24), -1)
        cv2.GaussianBlur(frame, (51, 51), 0, dst=frame)
        return True, frame

    def release(self) -> None:
        self._opened = False

    def is_opened(self) -> bool:
        return self._opened

    def actual_size(self) -> tuple[int, int]:
        return (self.width, self.height)


class CameraManager:
    """Manages frame acquisition, mirroring, failure recovery, and fallback."""

    def __init__(
        self,
        source: FrameSource | None = None,
        device_index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        mirror: bool = True,
        use_demo_fallback: bool = True,
    ) -> None:
        self.device_index = device_index
        self.width = width
        self.height = height
        self.fps = fps
        self.mirror = mirror
        self.use_demo_fallback = use_demo_fallback

        self._primary_source: FrameSource = source or OpenCVCameraSource(
            device_index=device_index,
            width=width,
            height=height,
            fps=fps,
        )
        self._active_source: FrameSource | None = None
        self._demo_mode = isinstance(self._primary_source, SyntheticFrameSource)
        self.last_error: str = ""
        self._consecutive_failures = 0

    @property
    def is_demo_mode(self) -> bool:
        return self._demo_mode

    @property
    def is_opened(self) -> bool:
        return self._active_source is not None and self._active_source.is_opened()

    def open(self) -> bool:
        self.release()
        self.last_error = ""
        self._consecutive_failures = 0

        if self._primary_source.open():
            self._active_source = self._primary_source
            self._demo_mode = isinstance(self._primary_source, SyntheticFrameSource)
            return True

        self.last_error = f"Camera device {self.device_index} unavailable."
        if self.use_demo_fallback:
            synthetic = SyntheticFrameSource(width=self.width, height=self.height)
            if synthetic.open():
                self._active_source = synthetic
                self._demo_mode = True
                return True

        return False

    def switch_to_demo(self) -> bool:
        self.release()
        synthetic = SyntheticFrameSource(width=self.width, height=self.height)
        synthetic.open()
        self._active_source = synthetic
        self._demo_mode = True
        self.last_error = "Running in Studio Demo backdrop mode."
        return True

    def reconnect_camera(self, device_index: int | None = None) -> bool:
        if device_index is not None:
            self.device_index = device_index
        self._primary_source = OpenCVCameraSource(
            device_index=self.device_index,
            width=self.width,
            height=self.height,
            fps=self.fps,
        )
        return self.open()

    def read_frame(self) -> tuple[bool, np.ndarray | None]:
        if self._active_source is None:
            return False, None

        ok, frame = self._active_source.read()
        if not ok or frame is None:
            self._consecutive_failures += 1
            self.last_error = "Failed to read frame from active camera source."
            if self._consecutive_failures >= 10 and self.use_demo_fallback and not self._demo_mode:
                self.switch_to_demo()
                return self._active_source.read()
            return False, None

        self._consecutive_failures = 0
        if self.mirror and not self._demo_mode:
            frame = cv2.flip(frame, 1)
        return True, frame

    def actual_size(self) -> tuple[int, int]:
        if self._active_source is not None:
            return self._active_source.actual_size()
        return (self.width, self.height)

    def release(self) -> None:
        if self._active_source is not None:
            self._active_source.release()
            self._active_source = None
        if self._primary_source is not None:
            self._primary_source.release()

    def __enter__(self) -> CameraManager:
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.release()
