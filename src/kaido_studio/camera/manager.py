"""Camera capture management with graceful fallback and pluggable sources."""

from __future__ import annotations

import logging
import math
import sys
import threading
import time
from typing import Protocol

import cv2
import numpy as np

from kaido_studio.core.logging_config import LogRateLimiter

LOGGER = logging.getLogger("kaido_studio.camera")
_CAM_ERR_LIMITER = LogRateLimiter(cooldown_seconds=5.0)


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
        self._frame_cond = threading.Condition()
        self._grab_stop = threading.Event()
        self._grab_thread: threading.Thread | None = None
        self._latest_frame: np.ndarray | None = None
        self._latest_seq: int = 0
        self._last_read_seq: int = 0
        self._reader_failed: bool = False
        self.last_open_issue: str = ""
        self.last_open_code: str = "none"

    def open(self) -> bool:
        self.release()
        self.last_open_issue = ""
        self.last_open_code = "none"
        backends: list[int | None] = []
        if sys.platform.startswith("win") and hasattr(cv2, "CAP_DSHOW"):
            backends.append(int(cv2.CAP_DSHOW))
        backends.append(None)
        if not sys.platform.startswith("win") and hasattr(cv2, "CAP_DSHOW"):
            backends.append(int(cv2.CAP_DSHOW))

        opened_any_cap = False
        for backend in backends:
            cap = None
            try:
                cap = (
                    cv2.VideoCapture(self.device_index)
                    if backend is None
                    else cv2.VideoCapture(self.device_index, backend)
                )
                if not cap or not cap.isOpened():
                    if cap is not None:
                        cap.release()
                    continue

                opened_any_cap = True
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.requested_width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.requested_height))
                cap.set(cv2.CAP_PROP_FPS, float(self.requested_fps))
                if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)

                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    h, w = frame.shape[:2]
                    self._size = (int(w), int(h))
                    if (w, h) != (self.requested_width, self.requested_height):
                        LOGGER.info(
                            "Camera %d negotiated resolution %dx%d (requested %dx%d).",
                            self.device_index,
                            w,
                            h,
                            self.requested_width,
                            self.requested_height,
                        )
                    self._cap = cap
                    self._latest_frame = frame
                    self._latest_seq = 1
                    self._last_read_seq = 0
                    self._reader_failed = False
                    self._grab_stop.clear()
                    self._grab_thread = threading.Thread(
                        target=self._capture_loop,
                        name="KaidoCameraGrab",
                        daemon=True,
                    )
                    self._grab_thread.start()
                    LOGGER.info(
                        "Camera %d opened cleanly (%dx%d).",
                        self.device_index,
                        w,
                        h,
                    )
                    return True
                cap.release()
            except Exception as exc:
                LOGGER.warning("Camera open attempt failed (backend=%s): %s", backend, exc)
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass

        if opened_any_cap:
            self.last_open_code = "camera_busy_or_unreadable"
            self.last_open_issue = (
                f"Camera device {self.device_index} opened but returned no frames "
                "(camera may be in use by another application or unsupported mode)."
            )
        else:
            self.last_open_code = "camera_unavailable"
            self.last_open_issue = f"Camera device {self.device_index} not found or already in use."
        LOGGER.warning(self.last_open_issue)
        self._cap = None
        return False

    def _capture_loop(self) -> None:
        consec_failures = 0
        while not self._grab_stop.is_set() and self._cap is not None:
            try:
                ok, frame = self._cap.read()
            except Exception as exc:
                if _CAM_ERR_LIMITER.should_log("cap_read_exc"):
                    LOGGER.warning("Camera grab exception: %s", exc)
                ok, frame = False, None

            if self._grab_stop.is_set():
                break
            if ok and frame is not None and frame.size > 0:
                consec_failures = 0
                h, w = frame.shape[:2]
                with self._frame_cond:
                    self._size = (int(w), int(h))
                    self._latest_frame = frame
                    self._latest_seq += 1
                    self._frame_cond.notify_all()
            else:
                consec_failures += 1
                if consec_failures >= 15:
                    with self._frame_cond:
                        self._reader_failed = True
                        self._frame_cond.notify_all()
                    LOGGER.warning(
                        "Camera %d disconnected or stopped sending frames.", self.device_index
                    )
                    break
                time.sleep(0.005)

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._cap is None or not self._cap.isOpened() or self._reader_failed:
            return False, None
        with self._frame_cond:
            if self._latest_seq == self._last_read_seq:
                self._frame_cond.wait_for(
                    lambda: (
                        self._latest_seq > self._last_read_seq
                        or self._grab_stop.is_set()
                        or self._reader_failed
                    ),
                    timeout=0.15,
                )
            if self._reader_failed or self._grab_stop.is_set() or self._latest_frame is None:
                return False, None
            self._last_read_seq = self._latest_seq
            return True, self._latest_frame

    def release(self) -> None:
        self._grab_stop.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        if self._grab_thread is not None:
            self._grab_thread.join(timeout=3.0)
            self._grab_thread = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception as exc:
                LOGGER.warning("Error releasing camera handle: %s", exc)
            finally:
                self._cap = None
        with self._frame_cond:
            self._latest_frame = None
            self._latest_seq = 0
            self._last_read_seq = 0
            self._reader_failed = False

    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened() and not self._reader_failed

    def actual_size(self) -> tuple[int, int]:
        return self._size


class SyntheticFrameSource:
    """Studio-grade synthetic dark backdrop used for demo mode and camera-free tests."""

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = max(320, int(width))
        self.height = max(240, int(height))
        self._opened = False
        self._base_frame: np.ndarray | None = None
        self._orb_sprite: np.ndarray | None = None
        self._orb_half: int = 180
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
        cv2.GaussianBlur(frame, (5, 5), 0, dst=frame)
        return frame

    def _build_orb_sprite(self) -> np.ndarray:
        size = self._orb_half * 2 + 1
        sprite = np.zeros((size, size, 3), dtype=np.uint8)
        cv2.circle(sprite, (self._orb_half, self._orb_half), 120, (56, 40, 18), -1)
        cv2.GaussianBlur(sprite, (51, 51), 0, dst=sprite)
        return sprite

    def open(self) -> bool:
        self._base_frame = self._build_base()
        self._orb_sprite = self._build_orb_sprite()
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
        if self._orb_sprite is not None:
            half = self._orb_half
            x0 = max(0, cx - half)
            y0 = max(0, cy - half)
            x1 = min(self.width, cx + half + 1)
            y1 = min(self.height, cy + half + 1)
            if x1 > x0 and y1 > y0:
                sx0 = x0 - (cx - half)
                sy0 = y0 - (cy - half)
                sx1 = sx0 + (x1 - x0)
                sy1 = sy0 + (y1 - y0)
                roi = frame[y0:y1, x0:x1]
                cv2.add(roi, self._orb_sprite[sy0:sy1, sx0:sx1], dst=roi)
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
        self.last_error_code: str = "none"
        self._consecutive_failures = 0
        self._lock = threading.RLock()

    @property
    def is_demo_mode(self) -> bool:
        return self._demo_mode

    @property
    def is_opened(self) -> bool:
        with self._lock:
            return self._active_source is not None and self._active_source.is_opened()

    def open(self) -> bool:
        with self._lock:
            self.release()
            self.last_error = ""
            self.last_error_code = "none"
            self._consecutive_failures = 0

            try:
                if self._primary_source.open():
                    self._active_source = self._primary_source
                    self._demo_mode = isinstance(self._primary_source, SyntheticFrameSource)
                    return True
            except Exception as exc:
                LOGGER.warning("Primary camera source raised during open: %s", exc)
                self.last_error = f"Camera device {self.device_index} failed to initialize."
                self.last_error_code = "init_error"

            if not self.last_error:
                self.last_error = str(
                    getattr(
                        self._primary_source,
                        "last_open_issue",
                        f"Camera device {self.device_index} unavailable.",
                    )
                )
                self.last_error_code = str(
                    getattr(self._primary_source, "last_open_code", "camera_unavailable")
                )

            if self.use_demo_fallback:
                synthetic = SyntheticFrameSource(width=self.width, height=self.height)
                if synthetic.open():
                    self._active_source = synthetic
                    self._demo_mode = True
                    LOGGER.info(
                        "Camera %d unavailable (%s) — fell back cleanly to Demo Backdrop.",
                        self.device_index,
                        self.last_error_code,
                    )
                    return True

            return False

    def switch_to_demo(self) -> bool:
        with self._lock:
            self.release()
            synthetic = SyntheticFrameSource(width=self.width, height=self.height)
            synthetic.open()
            self._active_source = synthetic
            self._demo_mode = True
            self.last_error = "Running in Studio Demo backdrop mode."
            self.last_error_code = "demo_mode"
            LOGGER.info("Switched to Studio Demo backdrop mode.")
            return True

    def reconnect_camera(self, device_index: int | None = None) -> bool:
        with self._lock:
            if device_index is not None:
                self.device_index = device_index
            LOGGER.info("Attempting camera reconnect (device=%d)...", self.device_index)
            self._primary_source = OpenCVCameraSource(
                device_index=self.device_index,
                width=self.width,
                height=self.height,
                fps=self.fps,
            )
            return self.open()

    def read_frame(self) -> tuple[bool, np.ndarray | None]:
        with self._lock:
            if self._active_source is None:
                return False, None

            try:
                ok, frame = self._active_source.read()
            except Exception as exc:
                if _CAM_ERR_LIMITER.should_log("mgr_read_exc"):
                    LOGGER.warning("Active camera source read failed: %s", exc)
                ok, frame = False, None

            if not ok or frame is None:
                self._consecutive_failures += 1
                self.last_error_code = "stream_disconnected"
                self.last_error = (
                    "Camera signal interrupted — attempting recovery or Studio Demo fallback."
                )
                if (
                    self._consecutive_failures >= 10
                    and self.use_demo_fallback
                    and not self._demo_mode
                ):
                    LOGGER.warning(
                        "Camera stream lost after %d failed reads; switching to Demo Backdrop.",
                        self._consecutive_failures,
                    )
                    self.switch_to_demo()
                    return self._active_source.read()
                return False, None

            self._consecutive_failures = 0
            if self.mirror and not self._demo_mode:
                frame = cv2.flip(frame, 1)
            return True, frame

    def actual_size(self) -> tuple[int, int]:
        with self._lock:
            if self._active_source is not None:
                return self._active_source.actual_size()
            return (self.width, self.height)

    def release(self) -> None:
        with self._lock:
            if self._active_source is not None:
                try:
                    self._active_source.release()
                finally:
                    self._active_source = None
            if self._primary_source is not None:
                try:
                    self._primary_source.release()
                except Exception:
                    pass

    def __enter__(self) -> CameraManager:
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.release()
