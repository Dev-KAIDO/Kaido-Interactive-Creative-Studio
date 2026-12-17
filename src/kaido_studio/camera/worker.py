"""Non-blocking QThread camera & computer-vision worker with backpressure dropping."""

from __future__ import annotations

import logging
import threading
import time

from PySide6 import QtCore

from kaido_studio.core.engine import StudioEngine, UIHitCallback
from kaido_studio.core.logging_config import LogRateLimiter

LOGGER = logging.getLogger("kaido_studio.worker")
_ERR_LIMITER = LogRateLimiter(cooldown_seconds=5.0)


class CameraWorker(QtCore.QThread):
    """Runs camera acquisition, camera FX, hand tracking, and compositing off the UI thread."""

    frame_ready = QtCore.Signal(object, object, object)  # np.ndarray, FrameMetrics, GestureDecision
    camera_error = QtCore.Signal(str)

    def __init__(
        self,
        engine: StudioEngine,
        ui_hit_cb: UIHitCallback | None = None,
        target_fps: int = 30,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.engine = engine
        self._ui_hit_cb = ui_hit_cb
        self._target_period_ms = max(12, int(round(1000.0 / max(10, target_fps))))
        self._running = threading.Event()
        self._ui_busy = threading.Event()
        self._consecutive_errors = 0

    def mark_frame_consumed(self) -> None:
        self._ui_busy.clear()

    def run(self) -> None:
        self._running.set()
        self._consecutive_errors = 0
        LOGGER.info("CameraWorker thread started.")
        try:
            if not self.engine.camera.is_opened and self._running.is_set():
                opened = self.engine.camera.open()
                if not opened and self._running.is_set():
                    msg = self.engine.camera.last_error or "Camera failed to initialize."
                    LOGGER.warning("CameraWorker startup open failed: %s", msg)
                    self.camera_error.emit(msg)
                elif self.engine.camera.is_demo_mode and self.engine.camera.last_error:
                    self.camera_error.emit(self.engine.camera.last_error)

            while self._running.is_set():
                if not self._ui_busy.is_set():
                    t0 = time.perf_counter()
                    try:
                        frame, metrics, decision = self.engine.step_live_camera(
                            ui_hit_cb=self._ui_hit_cb
                        )
                        if not self._running.is_set():
                            break
                        self._consecutive_errors = 0
                        self._ui_busy.set()
                        self.frame_ready.emit(frame, metrics, decision)
                    except Exception as exc:
                        self._ui_busy.clear()
                        self._consecutive_errors += 1
                        if _ERR_LIMITER.should_log("worker_frame_error"):
                            LOGGER.exception(
                                "CameraWorker step error (streak=%d): %s",
                                self._consecutive_errors,
                                exc,
                            )
                            if self._running.is_set():
                                user_msg = (
                                    "Video processing encountered a temporary error — retrying."
                                    if self._consecutive_errors < 5
                                    else "Video processing paused — check logs or Retry Camera."
                                )
                                self.camera_error.emit(user_msg)
                        if self._consecutive_errors >= 5:
                            backoff_ms = min(600, 60 * (2 ** min(4, self._consecutive_errors - 4)))
                            self.msleep(backoff_ms)
                            continue
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    remaining_ms = self._target_period_ms - int(elapsed_ms)
                    self.msleep(max(1, remaining_ms))
                else:
                    self.msleep(2)
        finally:
            self._running.clear()
            self._ui_busy.clear()
            LOGGER.info("CameraWorker thread stopped cleanly.")

    def stop(self) -> None:
        self._running.clear()
        self._ui_busy.clear()
        if self.isRunning():
            self.wait(10000)
