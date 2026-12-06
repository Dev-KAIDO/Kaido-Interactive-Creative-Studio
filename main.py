"""Application entry point for Kaido Interactive Creative Studio."""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_src_on_path() -> None:
    src_dir = Path(__file__).resolve().parent / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


def main() -> int:
    _ensure_src_on_path()
    from PySide6 import QtCore, QtWidgets

    from kaido_studio.ui.main_window import MainWindow

    QtWidgets.QApplication.setHighDpiScaleFactorRoundingPolicy(
        QtCore.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("Kaido Interactive Creative Studio")
    app.setOrganizationName("Kaido")

    window = MainWindow(start_camera_worker=True)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
