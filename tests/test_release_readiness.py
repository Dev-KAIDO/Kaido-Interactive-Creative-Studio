"""Phase 6 tests: stability, MediaPipe/camera fallbacks, lifecycle cleanup, logging, and config."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import numpy as np
from PySide6 import QtWidgets

from kaido_studio.camera import worker as worker_mod
from kaido_studio.camera.manager import CameraManager, SyntheticFrameSource
from kaido_studio.camera.worker import CameraWorker
from kaido_studio.config.settings import SettingsManager
from kaido_studio.core.engine import StudioEngine
from kaido_studio.core.logging_config import LogRateLimiter, configure_logging
from kaido_studio.core.models import (
    ActionType,
    CameraFilterMode,
    EffectType,
    GestureType,
    HandRole,
    PerformanceProfile,
    SmoothingMethod,
    ThemeMode,
)
from kaido_studio.tracking.hand_tracker import (
    HandTracker,
    MediaPipeHandLandmarker,
    RawHandDetection,
)
from kaido_studio.ui.main_window import MainWindow


class _FlakySource:
    def __init__(self, fail_after: int = 2) -> None:
        self.fail_after = fail_after
        self.calls = 0
        self.opened = False
        self.released = False

    def open(self) -> bool:
        self.opened = True
        self.calls = 0
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        self.calls += 1
        if self.calls > self.fail_after:
            return False, None
        return True, np.full((360, 640, 3), 24, dtype=np.uint8)

    def release(self) -> None:
        self.opened = False
        self.released = True

    def is_opened(self) -> bool:
        return self.opened

    def actual_size(self) -> tuple[int, int]:
        return (640, 360)


class _BrokenOpenSource:
    last_open_issue = "Camera device 0 not found or already in use."
    last_open_code = "camera_unavailable"

    def open(self) -> bool:
        return False

    def read(self) -> tuple[bool, np.ndarray | None]:
        return False, None

    def release(self) -> None:
        pass

    def is_opened(self) -> bool:
        return False

    def actual_size(self) -> tuple[int, int]:
        return (640, 480)


def test_camera_init_failure_disconnect_recovery_and_error_classification() -> None:
    # 1. Unavailable camera without demo fallback exposes clear classification
    cam_no_fb = CameraManager(source=_BrokenOpenSource(), use_demo_fallback=False)
    assert cam_no_fb.open() is False
    assert cam_no_fb.last_error_code == "camera_unavailable"
    assert "already in use" in cam_no_fb.last_error or "unavailable" in cam_no_fb.last_error

    # 2. Mid-stream camera disconnection triggers automatic Demo Backdrop recovery after 10 fails
    flaky = _FlakySource(fail_after=2)
    cam = CameraManager(source=flaky, width=640, height=360, use_demo_fallback=True, mirror=False)
    assert cam.open() is True
    assert cam.is_demo_mode is False

    ok1, _ = cam.read_frame()
    ok2, _ = cam.read_frame()
    assert ok1 is True and ok2 is True

    # Next 9 reads fail, 10th switches cleanly to Demo Backdrop & returns a valid frame
    for _ in range(9):
        ok_drop, f_drop = cam.read_frame()
        assert ok_drop is False and f_drop is None
    ok_rec, f_rec = cam.read_frame()
    assert ok_rec is True and f_rec is not None and f_rec.shape == (360, 640, 3)
    assert cam.is_demo_mode is True
    assert flaky.released is True
    cam.release()


def test_mediapipe_init_and_runtime_failure_degrade_gracefully(monkeypatch, tmp_path: Path) -> None:
    import mediapipe as mp

    class _BoomHands:
        def __init__(self, *args, **kwargs) -> None:
            raise RuntimeError("Missing tflite asset")

    monkeypatch.setattr(mp.solutions.hands, "Hands", _BoomHands)
    lm = MediaPipeHandLandmarker()
    assert lm.available is False
    assert "failed to initialize" in lm.init_error.lower()
    assert lm.detect(np.zeros((100, 100, 3), dtype=np.uint8)) == []

    # StudioEngine initializes cleanly without crashing when MediaPipe is unavailable
    cfg = SettingsManager(tmp_path / "mp_fail.json")
    cam = CameraManager(source=SyntheticFrameSource(640, 360), width=640, height=360)
    cam.open()
    eng = StudioEngine(settings_manager=cfg, camera_manager=cam)
    assert eng.tracking_available is False
    notifs = eng.pop_notifications()
    assert any(k == "tracking_unavailable" for k, _ in notifs)

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    out, metrics, _ = eng.process_frame(frame, timestamp=1.0)
    assert out.shape == frame.shape
    assert "mouse" in metrics.interaction_hint.lower()
    eng.shutdown()

    # Runtime exception inside detect() is caught cleanly without crashing process_bgr()
    class _RuntimeErrorLandmarker:
        available = True
        init_error = ""

        def detect(self, _rgb) -> list[RawHandDetection]:
            raise ValueError("Corrupted tensor")

        def close(self) -> None:
            pass

    tracker = HandTracker(landmarker=_RuntimeErrorLandmarker())
    assert tracker.process_bgr(frame) == []


def test_full_ten_category_settings_persistence_corrupt_backup_and_migration(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "studio_full.json"
    mgr = SettingsManager(cfg_path)
    s = mgr.settings

    # Mutate all 10 persisted preference categories
    s.camera.device_index = 2
    s.camera.filter_mode = CameraFilterMode.SEPIA
    s.camera.mirror = False
    s.tracking.set_primary_hand("Left")
    s.tracking.enable_dual_hand = True
    s.tracking.performance_profile = PerformanceProfile.PERFORMANCE
    s.gestures.mappings[GestureType.EFFECT_TOGGLE.value] = ActionType.TOGGLE_TRANSFORM.value
    s.gestures.pinch_enter_ratio = 0.44
    s.gestures.interaction_sensitivity = 1.35
    s.calibration.calibrated = True
    s.calibration.measured_confidence = 0.91
    s.drawing.smoothing_method = SmoothingMethod.KALMAN
    s.drawing.brush_size = 15
    eff = s.get_effect_config(EffectType.NEON_GLOW)
    eff.enabled = False
    s.set_effect_config(EffectType.NEON_GLOW, eff)
    s.feedback.sound_feedback_enabled = True
    s.feedback.show_tracking_loss_cue = False
    s.ui.dark_tracking_studio = True
    s.ui.theme = ThemeMode.LIGHT_GLASS
    mgr.save()

    reloaded = SettingsManager(cfg_path).load()
    assert reloaded.schema_version == 3
    assert reloaded.camera.device_index == 2
    assert reloaded.camera.filter_mode == CameraFilterMode.SEPIA
    assert reloaded.camera.mirror is False
    assert reloaded.tracking.primary_hand == "Left"
    assert reloaded.tracking.performance_profile == PerformanceProfile.PERFORMANCE
    assert (
        reloaded.gestures.mappings[GestureType.EFFECT_TOGGLE.value]
        == ActionType.TOGGLE_TRANSFORM.value
    )
    assert abs(reloaded.gestures.pinch_enter_ratio - 0.44) < 1e-6
    assert abs(reloaded.gestures.interaction_sensitivity - 1.35) < 1e-6
    assert reloaded.calibration.calibrated is True
    assert abs(reloaded.calibration.measured_confidence - 0.91) < 1e-6
    assert reloaded.drawing.smoothing_method == SmoothingMethod.KALMAN
    assert reloaded.drawing.brush_size == 15
    assert reloaded.get_effect_config(EffectType.NEON_GLOW).enabled is False
    assert reloaded.feedback.sound_feedback_enabled is True
    assert reloaded.feedback.show_tracking_loss_cue is False
    assert reloaded.ui.dark_tracking_studio is True
    assert reloaded.ui.theme == ThemeMode.LIGHT_GLASS

    # Out-of-range / invalid typed fields clamp safely without dropping valid sibling keys
    partial_bad = tmp_path / "partial_bad.json"
    partial_bad.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "camera": {"width": "bad_int", "filter_mode": "unknown_mode"},
                "drawing": {"brush_size": 9999},
                "ui": {"theme": "neon_cyber"},
            }
        ),
        encoding="utf-8",
    )
    mgr_pb = SettingsManager(partial_bad)
    loaded_pb = mgr_pb.load()
    assert mgr_pb.migrated_from_version == 2
    assert loaded_pb.camera.width == 1280
    assert loaded_pb.camera.filter_mode == CameraFilterMode.NATURAL
    assert loaded_pb.drawing.brush_size == 60
    assert loaded_pb.ui.theme == ThemeMode.NEON_CYBER

    # Corrupt JSON saves backup and surfaces user-safe load warning
    cfg_path.write_text("{broken json!!!", encoding="utf-8")
    corrupt_mgr = SettingsManager(cfg_path)
    recovered = corrupt_mgr.load()
    assert recovered.drawing.brush_size == 7
    assert corrupt_mgr.last_load_warning != ""
    assert cfg_path.with_suffix(".json.corrupt.bak").exists()


def test_rotating_logging_and_rate_limiter_prevent_spam(tmp_path: Path) -> None:
    root_pkg = logging.getLogger("kaido_studio")
    prev_propagate = root_pkg.propagate
    prev_level = root_pkg.level
    try:
        log_file = configure_logging(
            tmp_path / "logs", level="INFO", max_bytes=2048, backup_count=2
        )
        assert log_file is not None
        assert log_file.exists()

        logger = logging.getLogger("kaido_studio.test_logger")
        logger.debug("debug suppressed at INFO")
        logger.info("startup message recorded")
        # Reconfiguring must cleanly replace handlers instead of duplicating lines
        configure_logging(tmp_path / "logs", level="DEBUG", max_bytes=2048, backup_count=2)
        logger.debug("debug recorded after level change")

        for h in root_pkg.handlers:
            h.flush()
        text = log_file.read_text(encoding="utf-8")
        assert "debug suppressed at INFO" not in text
        assert text.count("startup message recorded") == 1
        assert "debug recorded after level change" in text
    finally:
        for h in list(root_pkg.handlers):
            if getattr(h, "_kaido_managed", False):
                root_pkg.removeHandler(h)
                h.close()
        root_pkg.propagate = prev_propagate
        root_pkg.setLevel(prev_level)

    limiter = LogRateLimiter(cooldown_seconds=2.0)
    assert limiter.should_log("k", now=10.0) is True
    assert limiter.should_log("k", now=10.5) is False
    assert limiter.should_log("k", now=12.1) is True


def test_worker_error_backoff_lifecycle_and_idempotent_shutdown(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    # 1. Worker error guard emits user-safe message cleanly without crashing thread
    cfg = SettingsManager(tmp_path / "worker_test.json")
    cam = CameraManager(source=SyntheticFrameSource(640, 360), width=640, height=360)
    cam.open()

    class _NoopLandmarker:
        available = True
        init_error = ""

        def detect(self, _rgb) -> list[RawHandDetection]:
            return []

        def close(self) -> None:
            pass

    eng = StudioEngine(
        settings_manager=cfg, camera_manager=cam, hand_tracker=HandTracker(_NoopLandmarker())
    )
    orig_step = eng.step_live_camera
    calls = [0]

    def _boom_once(**kwargs):
        calls[0] += 1
        if calls[0] <= 2:
            raise RuntimeError("Transient frame failure")
        return orig_step(**kwargs)

    eng.step_live_camera = _boom_once  # type: ignore[method-assign]
    errors: list[str] = []
    frames = [0]

    worker_mod._ERR_LIMITER.reset()
    worker = CameraWorker(eng, target_fps=60)
    worker.camera_error.connect(lambda msg: errors.append(msg))
    worker.frame_ready.connect(
        lambda *_: (frames.__setitem__(0, frames[0] + 1), worker.mark_frame_consumed())
    )
    worker.start()

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and (len(errors) < 1 or frames[0] < 1):
        app.processEvents()
        time.sleep(0.01)
    worker.stop()
    app.processEvents()
    assert worker.isRunning() is False
    assert len(errors) == 1
    assert "RuntimeError" not in errors[0]
    assert frames[0] >= 1

    # 2. MainWindow repeated start_worker / closeEvent leaves zero threads & idempotent shutdown
    eng.step_live_camera = orig_step  # type: ignore[method-assign]
    cam.open()
    win = MainWindow(engine=eng, start_camera_worker=True)
    worker_ref = win._worker
    assert worker_ref is not None
    win.start_worker()  # idempotent when running: must reuse same worker, no duplicate init
    assert win._worker is worker_ref
    eng.set_hand_gesture_mapping(
        HandRole.PRIMARY, GestureType.EFFECT_TOGGLE, ActionType.TOGGLE_TRANSFORM
    )
    for _ in range(8):
        app.processEvents()
        time.sleep(0.01)
    win.close()
    app.processEvents()

    assert win._worker is None
    assert eng.camera.is_opened is False
    eng.shutdown()  # Safe idempotent second call
