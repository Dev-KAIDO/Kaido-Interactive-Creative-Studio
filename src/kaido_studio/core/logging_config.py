"""Centralized rotating logging, rate-limiting, and user-safe diagnostics for Kaido Studio."""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_NAMESPACE = "kaido_studio"
DEFAULT_LOG_DIR = Path.home() / ".kaido_creative_studio" / "logs"
DEFAULT_LOG_FILE = DEFAULT_LOG_DIR / "kaido_studio.log"

_CONFIG_LOCK = threading.Lock()
_ACTIVE_LOG_PATH: Path | None = None


def resolve_log_level(level: str | int | None = None) -> int:
    """Resolve configurable log level from argument, environment, or INFO default."""
    candidate = level if level is not None else os.environ.get("KAIDO_LOG_LEVEL", "INFO")
    if isinstance(candidate, int):
        return candidate
    name = str(candidate or "INFO").strip().upper()
    mapping = {
        "CRITICAL": logging.CRITICAL,
        "ERROR": logging.ERROR,
        "WARNING": logging.WARNING,
        "WARN": logging.WARNING,
        "INFO": logging.INFO,
        "DEBUG": logging.DEBUG,
    }
    return mapping.get(name, logging.INFO)


def configure_logging(
    log_dir: Path | None = None,
    *,
    level: str | int | None = None,
    max_bytes: int = 2 * 1024 * 1024,
    backup_count: int = 4,
    console: bool = True,
) -> Path | None:
    """
    Configure namespace logger with a UTF-8 RotatingFileHandler and optional stderr stream.

    Safe to invoke multiple times (replaces existing managed handlers cleanly without duplicates).
    """
    global _ACTIVE_LOG_PATH
    target_dir = log_dir or DEFAULT_LOG_DIR
    resolved_level = resolve_log_level(level)

    with _CONFIG_LOCK:
        root_pkg_logger = logging.getLogger(LOG_NAMESPACE)
        root_pkg_logger.setLevel(resolved_level)
        root_pkg_logger.propagate = False

        # Close and detach previously installed managed handlers before re-attaching
        for h in list(root_pkg_logger.handlers):
            if getattr(h, "_kaido_managed", False):
                root_pkg_logger.removeHandler(h)
                try:
                    h.close()
                except Exception:
                    pass

        fmt = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        log_file_path: Path | None = None
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            log_file_path = target_dir / "kaido_studio.log"
            file_handler = RotatingFileHandler(
                log_file_path,
                maxBytes=max(1024, int(max_bytes)),
                backupCount=max(1, int(backup_count)),
                encoding="utf-8",
            )
            file_handler.setLevel(resolved_level)
            file_handler.setFormatter(fmt)
            file_handler._kaido_managed = True  # type: ignore[attr-defined]
            root_pkg_logger.addHandler(file_handler)
        except Exception:
            log_file_path = None

        if console:
            stream_handler = logging.StreamHandler(sys.stderr)
            stream_handler.setLevel(max(resolved_level, logging.WARNING))
            stream_handler.setFormatter(fmt)
            stream_handler._kaido_managed = True  # type: ignore[attr-defined]
            root_pkg_logger.addHandler(stream_handler)

        _ACTIVE_LOG_PATH = log_file_path
        return log_file_path


def get_active_log_path() -> Path | None:
    return _ACTIVE_LOG_PATH


class LogRateLimiter:
    """Suppresses duplicate high-frequency error/warning logs inside the real-time frame loop."""

    def __init__(self, cooldown_seconds: float = 5.0) -> None:
        self.cooldown_seconds = max(0.25, float(cooldown_seconds))
        self._last_logged: dict[str, float] = {}
        self._lock = threading.Lock()

    def should_log(self, key: str, *, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        with self._lock:
            prev = self._last_logged.get(key, -1e9)
            if (ts - prev) < self.cooldown_seconds:
                return False
            self._last_logged[key] = ts
            if len(self._last_logged) > 128:
                # Bound key cache size cleanly
                oldest = sorted(self._last_logged.items(), key=lambda kv: kv[1])[:64]
                for k, _ in oldest:
                    self._last_logged.pop(k, None)
            return True

    def reset(self, key: str | None = None) -> None:
        with self._lock:
            if key is None:
                self._last_logged.clear()
            else:
                self._last_logged.pop(key, None)


def install_exception_hook(logger: logging.Logger | None = None) -> None:
    """Route uncaught top-level exceptions into the diagnostic log file."""
    target = logger or logging.getLogger(f"{LOG_NAMESPACE}.runtime")
    prev_hook = sys.excepthook

    def _hook(exc_type, exc_value, exc_tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            prev_hook(exc_type, exc_value, exc_tb)
            return
        target.critical("Unhandled application exception", exc_info=(exc_type, exc_value, exc_tb))
        prev_hook(exc_type, exc_value, exc_tb)

    sys.excepthook = _hook
