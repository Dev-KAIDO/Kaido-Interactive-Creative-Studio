"""Application entry point for Kaido Interactive Creative Studio."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def _ensure_src_on_path() -> None:
    if getattr(sys, "frozen", False):
        return
    src_dir = Path(__file__).resolve().parent / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


def _parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--log-level", default=None, help="Logging level (DEBUG, INFO, WARNING)")
    parser.add_argument(
        "--smoke-ms",
        type=int,
        default=0,
        help="Optional auto-close delay in milliseconds for automated smoke checks.",
    )
    return parser.parse_known_args(argv)


def _resolve_icon_path() -> Path | None:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    for rel in ("assets/app-icon.png", "packaging/kaido_icon.ico"):
        candidate = base / rel
        if candidate.is_file():
            return candidate
    return None


def main(argv: list[str] | None = None) -> int:
    _ensure_src_on_path()
    args, qt_args = _parse_args(sys.argv[1:] if argv is None else argv)

    if sys.platform == "win32":
        import ctypes

        shell32 = getattr(ctypes.windll, "shell32", None)
        if shell32 is not None and hasattr(shell32, "SetCurrentProcessExplicitAppUserModelID"):
            try:
                shell32.SetCurrentProcessExplicitAppUserModelID("Kaido.InteractiveCreativeStudio.1")
            except OSError:
                pass

    from PySide6 import QtCore, QtGui, QtWidgets

    from kaido_studio.core.logging_config import (
        DEFAULT_LOG_FILE,
        configure_logging,
        install_exception_hook,
    )

    log_path = configure_logging(level=args.log_level)
    logger = logging.getLogger("kaido_studio.app")
    install_exception_hook(logger)
    logger.info(
        "Starting Kaido Interactive Creative Studio (frozen=%s, log=%s).",
        getattr(sys, "frozen", False),
        log_path or "stderr",
    )

    QtWidgets.QApplication.setHighDpiScaleFactorRoundingPolicy(
        QtCore.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QtWidgets.QApplication([sys.argv[0], *qt_args])
    app.setApplicationName("Kaido Interactive Creative Studio")
    app.setOrganizationName("Kaido")
    app_icon: QtGui.QIcon | None = None
    icon_path = _resolve_icon_path()
    if icon_path is not None:
        app_icon = QtGui.QIcon(str(icon_path))
        app.setWindowIcon(app_icon)

    try:
        from kaido_studio.ui.main_window import MainWindow

        window = MainWindow(start_camera_worker=True)
        if app_icon is not None:
            window.setWindowIcon(app_icon)
    except Exception as exc:
        logger.critical("Fatal startup failure: %s", exc, exc_info=True)
        QtWidgets.QMessageBox.critical(
            None,
            "Kaido Studio — Startup Error",
            "Kaido Interactive Creative Studio could not initialize required components.\n\n"
            f"Please inspect the diagnostic log for details:\n{log_path or DEFAULT_LOG_FILE}",
        )
        return 1

    window.show()
    if args.smoke_ms and int(args.smoke_ms) > 0:
        QtCore.QTimer.singleShot(int(args.smoke_ms), window.close)

    exit_code = app.exec()
    logger.info("Application exited cleanly (code=%d).", exit_code)
    return int(exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
