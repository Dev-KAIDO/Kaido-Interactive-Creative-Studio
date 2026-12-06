"""Non-blocking QThread camera & computer-vision worker with backpressure dropping."""

from __future__ import annotations

import threading

from PySide6 import QtCore

from kaido_studio.core.engine import StudioEngine, UIHitCallback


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

    def mark_frame_consumed(self) -> None:
        self._ui_busy.clear()

    def run(self) -> None:
        self._running.set()
        if not self.engine.camera.is_opened and self._running.is_set():
            opened = self.engine.camera.open()
            if not opened and self._running.is_set():
                self.camera_error.emit(self.engine.camera.last_error or "Camera failed to open.")

        while self._running.is_set():
            if not self._ui_busy.is_set():
                try:
                    frame, metrics, decision = self.engine.step_live_camera(
                        ui_hit_cb=self._ui_hit_cb
                    )
                    if not self._running.is_set():
                        break
                    self._ui_busy.set()
                    self.frame_ready.emit(frame.copy(), metrics, decision)
                except Exception as exc:
                    if self._running.is_set():
                        self.camera_error.emit(str(exc))
                    self._ui_busy.clear()
            self.msleep(self._target_period_ms)

    def stop(self) -> None:
        self._running.clear()
        self._ui_busy.clear()
        if self.isRunning():
            self.wait(10000)
