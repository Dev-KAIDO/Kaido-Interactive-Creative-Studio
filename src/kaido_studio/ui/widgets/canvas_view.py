"""Primary camera workspace canvas widget with accurate normalized coordinate mapping and HUD."""

from __future__ import annotations

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from kaido_studio.core.models import FrameMetrics, Point2D
from kaido_studio.ui.themes import ThemeTokens


class WorkspaceCanvasView(QtWidgets.QWidget):
    """Displays composited studio frames and maps pointer inputs to [0..1] canvas coords."""

    pointer_pressed = QtCore.Signal(object)  # Point2D
    pointer_moved = QtCore.Signal(object)  # Point2D
    pointer_released = QtCore.Signal(object)  # Point2D
    retry_camera_clicked = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("WorkspaceCanvasView")
        self.setMouseTracking(True)
        self._pixmap: QtGui.QPixmap | None = None
        self._image_rect: QtCore.QRect = QtCore.QRect()
        self._bg_color = QtGui.QColor("#0F1522")
        self._metrics = FrameMetrics()
        self._toast_text: str = ""
        self._toast_timer = QtCore.QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._clear_toast)
        self._build_hud()

    def _build_hud(self) -> None:
        # Bottom-left unified HUD status pill (includes inline Retry Camera in demo mode)
        self.hud_pill = QtWidgets.QFrame(self)
        self.hud_pill.setProperty("glass", True)
        hud_lay = QtWidgets.QHBoxLayout(self.hud_pill)
        hud_lay.setContentsMargins(12, 6, 12, 6)
        hud_lay.setSpacing(10)
        self.status_dot = QtWidgets.QLabel("●")
        self.status_dot.setStyleSheet("color: #4ADE80; font-size: 12px;")
        self.hud_label = QtWidgets.QLabel("Initializing Studio...")
        self.hud_label.setStyleSheet("font-size: 12px; font-weight: 600;")
        self.retry_btn = QtWidgets.QPushButton("Retry Camera")
        self.retry_btn.setFixedHeight(24)
        self.retry_btn.clicked.connect(self.retry_camera_clicked.emit)
        self.retry_btn.hide()
        hud_lay.addWidget(self.status_dot)
        hud_lay.addWidget(self.hud_label)
        hud_lay.addWidget(self.retry_btn)
        self.hud_pill.move(16, 16)
        self.hud_pill.adjustSize()

        # Toast notification pill centered above bottom edge
        self.toast_pill = QtWidgets.QFrame(self)
        self.toast_pill.setProperty("glass", True)
        t_lay = QtWidgets.QHBoxLayout(self.toast_pill)
        t_lay.setContentsMargins(14, 7, 14, 7)
        self.toast_lbl = QtWidgets.QLabel("")
        self.toast_lbl.setStyleSheet("font-size: 12px; font-weight: 600;")
        t_lay.addWidget(self.toast_lbl)
        self.toast_pill.hide()

    def apply_theme(self, tokens: ThemeTokens) -> None:
        self._bg_color = QtGui.QColor(tokens.workspace_bg)
        self.update()

    def show_toast(self, message: str, duration_ms: int = 2400) -> None:
        self._toast_text = message
        self.toast_lbl.setText(message)
        self.toast_pill.adjustSize()
        self.toast_pill.show()
        self._position_overlays()
        self._toast_timer.start(duration_ms)

    def _clear_toast(self) -> None:
        self._toast_text = ""
        self.toast_pill.hide()

    def update_frame(self, bgr_frame: np.ndarray, metrics: FrameMetrics) -> None:
        if bgr_frame is None or bgr_frame.size == 0:
            return
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QtGui.QImage(rgb.data, w, h, ch * w, QtGui.QImage.Format.Format_RGB888)
        self._pixmap = QtGui.QPixmap.fromImage(qimg)
        self._metrics = metrics

        if metrics.demo_mode:
            self.status_dot.setStyleSheet("color: #FBBF24; font-size: 12px;")
            cam_tag = "Demo Mode"
            self.retry_btn.show()
        elif metrics.camera_active:
            self.status_dot.setStyleSheet("color: #4ADE80; font-size: 12px;")
            cam_tag = "Live Camera"
            self.retry_btn.hide()
        else:
            self.status_dot.setStyleSheet("color: #F87171; font-size: 12px;")
            cam_tag = "Offline"
            self.retry_btn.show()

        self.hud_label.setText(
            f"{cam_tag}  •  {metrics.fps:.0f} FPS  •  {metrics.active_gesture}  •  "
            f"Obj: {metrics.object_count}  •  Fx: {metrics.active_particles}"
        )
        self.hud_pill.adjustSize()
        self._position_overlays()
        self.update()

    def _compute_image_rect(self) -> QtCore.QRect:
        if self._pixmap is None or self._pixmap.isNull():
            return self.rect()
        scaled_size = self._pixmap.size().scaled(
            self.size(), QtCore.Qt.AspectRatioMode.KeepAspectRatio
        )
        x = (self.width() - scaled_size.width()) // 2
        y = (self.height() - scaled_size.height()) // 2
        return QtCore.QRect(x, y, scaled_size.width(), scaled_size.height())

    def widget_to_norm(self, pos: QtCore.QPointF) -> Point2D:
        rect = self._image_rect if not self._image_rect.isEmpty() else self.rect()
        nx = (pos.x() - rect.x()) / max(1.0, float(rect.width()))
        ny = (pos.y() - rect.y()) / max(1.0, float(rect.height()))
        return Point2D(
            max(0.0, min(1.0, nx)),
            max(0.0, min(1.0, ny)),
            timestamp=QtCore.QDateTime.currentMSecsSinceEpoch() / 1000.0,
        )

    def norm_to_widget(self, pt: Point2D) -> QtCore.QPoint:
        rect = self._image_rect if not self._image_rect.isEmpty() else self.rect()
        return QtCore.QPoint(
            int(round(rect.x() + pt.x * rect.width())),
            int(round(rect.y() + pt.y * rect.height())),
        )

    def _position_overlays(self) -> None:
        self.hud_pill.adjustSize()
        hy = max(14, self.height() - self.hud_pill.height() - 16)
        self.hud_pill.move(16, hy)
        if self.toast_pill.isVisible():
            self.toast_pill.adjustSize()
            tx = max(16, (self.width() - self.toast_pill.width()) // 2)
            ty = max(16, self.height() - self.toast_pill.height() - 62)
            self.toast_pill.move(tx, ty)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._image_rect = self._compute_image_rect()
        self._position_overlays()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), self._bg_color)
        if self._pixmap is not None and not self._pixmap.isNull():
            self._image_rect = self._compute_image_rect()
            painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.drawPixmap(self._image_rect, self._pixmap)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.pointer_pressed.emit(self.widget_to_norm(event.position()))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.buttons() & QtCore.Qt.MouseButton.LeftButton:
            self.pointer_moved.emit(self.widget_to_norm(event.position()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.pointer_released.emit(self.widget_to_norm(event.position()))
            event.accept()
            return
        super().mouseReleaseEvent(event)
