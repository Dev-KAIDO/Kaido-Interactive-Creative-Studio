"""Real-time stroke smoothing filters (One Euro, Kalman, Moving Average)."""

from __future__ import annotations

import math
from collections import deque
from typing import Protocol

import numpy as np

from kaido_studio.core.models import Point2D, SmoothingMethod


class PointFilter(Protocol):
    """Unified 2D stream smoother interface."""

    def filter(self, point: Point2D) -> Point2D: ...

    def reset(self) -> None: ...


def _smoothing_alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-5))
    return 1.0 / (1.0 + tau / max(dt, 1e-5))


class OneEuroFilter:
    """
    Adaptive One Euro Filter (Casiez et al., CHI 2012) for low-jitter, low-lag air drawing.

    Low speeds use a tight cutoff (`min_cutoff`) to eliminate hand tremor; fast strokes
    dynamically raise the cutoff proportional to velocity (`beta`), avoiding drag lag.
    """

    def __init__(
        self,
        min_cutoff: float = 2.0,
        beta: float = 7.0,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._prev_raw: Point2D | None = None
        self._prev_filtered: Point2D | None = None
        self._dx: float = 0.0
        self._dy: float = 0.0

    def reset(self) -> None:
        self._prev_raw = None
        self._prev_filtered = None
        self._dx = 0.0
        self._dy = 0.0

    def filter(self, point: Point2D) -> Point2D:
        if self._prev_raw is None or self._prev_filtered is None:
            self._prev_raw = point
            self._prev_filtered = point
            return point

        dt = point.timestamp - self._prev_raw.timestamp
        if dt <= 1e-5:
            dt = 1.0 / 30.0

        # Estimate and smooth velocity components
        raw_dx = (point.x - self._prev_raw.x) / dt
        raw_dy = (point.y - self._prev_raw.y) / dt
        alpha_d = _smoothing_alpha(self.d_cutoff, dt)
        self._dx = alpha_d * raw_dx + (1.0 - alpha_d) * self._dx
        self._dy = alpha_d * raw_dy + (1.0 - alpha_d) * self._dy

        speed = math.hypot(self._dx, self._dy)
        cutoff = self.min_cutoff + self.beta * speed
        alpha = _smoothing_alpha(cutoff, dt)

        fx = alpha * point.x + (1.0 - alpha) * self._prev_filtered.x
        fy = alpha * point.y + (1.0 - alpha) * self._prev_filtered.y

        self._prev_raw = point
        out = Point2D(fx, fy, timestamp=point.timestamp)
        self._prev_filtered = out
        return out


class KalmanFilter2D:
    """Constant-velocity 2D Kalman filter with state [x, y, vx, vy]."""

    def __init__(
        self,
        process_noise: float = 0.015,
        measurement_noise: float = 0.0004,
    ) -> None:
        self.process_noise = float(process_noise)
        self.measurement_noise = float(measurement_noise)
        self._x: np.ndarray | None = None
        self._p: np.ndarray | None = None
        self._last_ts: float = 0.0

    def reset(self) -> None:
        self._x = None
        self._p = None
        self._last_ts = 0.0

    def filter(self, point: Point2D) -> Point2D:
        if self._x is None or self._p is None:
            self._x = np.array([point.x, point.y, 0.0, 0.0], dtype=np.float64)
            self._p = np.eye(4, dtype=np.float64) * 1e-2
            self._last_ts = point.timestamp
            return point

        dt = point.timestamp - self._last_ts
        if dt <= 1e-5:
            dt = 1.0 / 30.0
        self._last_ts = point.timestamp

        f = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        h = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        q = np.eye(4, dtype=np.float64) * (self.process_noise * max(dt, 1e-3))
        r = np.eye(2, dtype=np.float64) * self.measurement_noise

        # Predict
        x_pred = f @ self._x
        p_pred = f @ self._p @ f.T + q

        # Update
        z = np.array([point.x, point.y], dtype=np.float64)
        y = z - (h @ x_pred)
        s = h @ p_pred @ h.T + r
        k = p_pred @ h.T @ np.linalg.inv(s)

        self._x = x_pred + k @ y
        self._p = (np.eye(4, dtype=np.float64) - k @ h) @ p_pred

        return Point2D(float(self._x[0]), float(self._x[1]), timestamp=point.timestamp)


class MovingAverageFilter:
    """Fixed-window sliding average baseline filter."""

    def __init__(self, window_size: int = 4) -> None:
        self.window_size = max(1, int(window_size))
        self._buffer: deque[Point2D] = deque(maxlen=self.window_size)

    def reset(self) -> None:
        self._buffer.clear()

    def filter(self, point: Point2D) -> Point2D:
        self._buffer.append(point)
        n = len(self._buffer)
        avg_x = sum(p.x for p in self._buffer) / n
        avg_y = sum(p.y for p in self._buffer) / n
        return Point2D(avg_x, avg_y, timestamp=point.timestamp)


def create_point_filter(
    method: SmoothingMethod,
    *,
    one_euro_min_cutoff: float = 2.0,
    one_euro_beta: float = 7.0,
    one_euro_d_cutoff: float = 1.0,
    kalman_process_noise: float = 0.015,
    kalman_measurement_noise: float = 0.0004,
    moving_avg_window: int = 4,
) -> PointFilter:
    """Instantiate configured smoothing filter."""
    if method == SmoothingMethod.KALMAN:
        return KalmanFilter2D(
            process_noise=kalman_process_noise,
            measurement_noise=kalman_measurement_noise,
        )
    if method == SmoothingMethod.MOVING_AVERAGE:
        return MovingAverageFilter(window_size=moving_avg_window)
    return OneEuroFilter(
        min_cutoff=one_euro_min_cutoff,
        beta=one_euro_beta,
        d_cutoff=one_euro_d_cutoff,
    )
