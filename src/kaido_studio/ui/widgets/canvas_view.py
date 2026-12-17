"""Primary camera workspace canvas widget with accurate normalized coordinate mapping and HUD."""

from __future__ import annotations

import time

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
    camera_mode_restore_clicked = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("WorkspaceCanvasView")
        self.setMouseTracking(True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self._pixmap: QtGui.QPixmap | None = None
        self._exclude_rects: list[QtCore.QRect] = []
        self._paint_region: QtGui.QRegion = QtGui.QRegion()
        self._image_rect: QtCore.QRect = QtCore.QRect()
        self._theme_bg_color = QtGui.QColor("#0F1522")
        self._bg_color = QtGui.QColor("#0F1522")
        self._metrics = FrameMetrics()
        self._hand_pill_left_offset: int = 0
        self._hand_pill_right_offset: int = 0
        self._toast_text: str = ""
        self._toast_timer = QtCore.QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._clear_toast)
        self._has_bgr888 = hasattr(QtGui.QImage.Format, "Format_BGR888")
        self._last_cam_state: str = ""
        self._last_hud_text: str = ""
        self._last_r_state: tuple[bool, bool, str, str, str, bool] | None = None
        self._last_l_state: tuple[bool, bool, str, str, str, bool] | None = None
        self._last_layout_key: tuple[int, int, int, int, int, int, int, int, bool] | None = None
        self._show_action_hud: bool = True
        self._last_toast_ts: dict[str, float] = {}
        self._last_pose_key: tuple[str, str, str, bool, bool] | None = None
        self._pose_chips: dict[str, QtWidgets.QLabel] = {}
        self._accent_hex: str = "#38BDF8"
        self._inactive_hand_hex: str = "#94A3B8"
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
        self.cam_restore_btn = QtWidgets.QPushButton("Camera Mode")
        self.cam_restore_btn.setObjectName("btn_hud_restore_camera")
        self.cam_restore_btn.setFixedHeight(24)
        self.cam_restore_btn.clicked.connect(self.camera_mode_restore_clicked.emit)
        self.cam_restore_btn.hide()
        hud_lay.addWidget(self.status_dot)
        hud_lay.addWidget(self.hud_label)
        hud_lay.addWidget(self.retry_btn)
        hud_lay.addWidget(self.cam_restore_btn)
        self.hud_pill.move(16, 16)
        self.hud_pill.adjustSize()

        # Compact Dual-Hand status pill
        self.hand_status_pill = QtWidgets.QFrame(self)
        self.hand_status_pill.setObjectName("HandStatusPill")
        self.hand_status_pill.setProperty("glass", True)
        hp_lay = QtWidgets.QHBoxLayout(self.hand_status_pill)
        hp_lay.setContentsMargins(12, 5, 12, 5)
        hp_lay.setSpacing(10)
        self.right_hand_lbl = QtWidgets.QLabel("○ Right: Not Detected [Primary]")
        self.right_hand_lbl.setStyleSheet("font-size: 11px; font-weight: 600;")
        sep = QtWidgets.QLabel("|")
        sep.setProperty("role", "muted")
        self.left_hand_lbl = QtWidgets.QLabel("○ Left: Not Detected [Secondary]")
        self.left_hand_lbl.setStyleSheet("font-size: 11px; font-weight: 600;")
        hp_lay.addWidget(self.right_hand_lbl)
        hp_lay.addWidget(sep)
        hp_lay.addWidget(self.left_hand_lbl)
        self.hand_status_pill.adjustSize()

        # Toast notification pill centered above bottom edge
        self.toast_pill = QtWidgets.QFrame(self)
        self.toast_pill.setProperty("glass", True)
        t_lay = QtWidgets.QHBoxLayout(self.toast_pill)
        t_lay.setContentsMargins(14, 7, 14, 7)
        self.toast_lbl = QtWidgets.QLabel("")
        self.toast_lbl.setStyleSheet("font-size: 12px; font-weight: 600;")
        t_lay.addWidget(self.toast_lbl)
        self.toast_pill.hide()

        # Live compact Gesture Cheat Strip anchored unobtrusively near top center
        self.gesture_guide_pill = QtWidgets.QFrame(self)
        self.gesture_guide_pill.setObjectName("GestureGuidePill")
        self.gesture_guide_pill.setProperty("glass", True)
        gg_lay = QtWidgets.QHBoxLayout(self.gesture_guide_pill)
        gg_lay.setContentsMargins(10, 4, 10, 4)
        gg_lay.setSpacing(6)
        pose_specs = (
            ("draw", "1F: Draw"),
            ("hover_select", "2F: Select"),
            ("pinch_drag", "Pinch: Grab/Click"),
            ("erase", "Fist: Eraser"),
            ("open_palm", "Palm: Rest"),
        )
        for p_key, p_lbl in pose_specs:
            chip = QtWidgets.QLabel(p_lbl)
            chip.setStyleSheet(
                "font-size: 10px; font-weight: 600; padding: 2px 7px; border-radius: 7px; "
                "color: #CBD5E1; background: rgba(255,255,255,14);"
            )
            self._pose_chips[p_key] = chip
            gg_lay.addWidget(chip)
        self.gesture_guide_pill.adjustSize()

    def apply_theme(self, tokens: ThemeTokens) -> None:
        self._theme_bg_color = QtGui.QColor(tokens.workspace_bg)
        self._accent_hex = tokens.accent
        self._inactive_hand_hex = "#475569" if not tokens.is_dark else "#94A3B8"
        self._last_pose_key = None
        self._last_r_state = None
        self._last_l_state = None
        self._bg_color = (
            QtGui.QColor("#000000") if self._metrics.dark_studio_active else self._theme_bg_color
        )
        text_col = tokens.text_primary
        self.hud_label.setStyleSheet(f"font-size: 12px; font-weight: 600; color: {text_col};")
        self.toast_lbl.setStyleSheet(f"font-size: 12px; font-weight: 600; color: {text_col};")
        self._update_hand_status_pill(self._metrics)
        self.update()

    def set_action_hud_enabled(self, enabled: bool) -> None:
        flag = bool(enabled)
        if self._show_action_hud != flag:
            self._show_action_hud = flag
            self._last_r_state = None
            self._last_l_state = None
            self._last_pose_key = None
            self.gesture_guide_pill.setVisible(flag)
            self._update_hand_status_pill(self._metrics)
            self._update_pose_guide(self._metrics)
            self._position_overlays_if_needed()

    def show_toast(
        self,
        message: str,
        duration_ms: int = 2400,
        *,
        min_repeat_s: float = 1.2,
    ) -> bool:
        now = time.monotonic()
        if (
            now - self._last_toast_ts.get(message, -1e9)
        ) < min_repeat_s and self.toast_pill.isVisible():
            return False
        self._last_toast_ts[message] = now
        self._toast_text = message
        self.toast_lbl.setText(message)
        self.toast_pill.adjustSize()
        self.toast_pill.show()
        self._position_overlays()
        self._toast_timer.start(duration_ms)
        return True

    def _clear_toast(self) -> None:
        self._toast_text = ""
        self.toast_pill.hide()

    def update_frame(self, bgr_frame: np.ndarray, metrics: FrameMetrics) -> None:
        if bgr_frame is None or bgr_frame.size == 0:
            return
        if self._has_bgr888:
            bgr_c = (
                bgr_frame if bgr_frame.flags["C_CONTIGUOUS"] else np.ascontiguousarray(bgr_frame)
            )
            h, w, ch = bgr_c.shape
            qimg = QtGui.QImage(bgr_c.data, w, h, ch * w, QtGui.QImage.Format.Format_BGR888)
            self._pixmap = QtGui.QPixmap.fromImage(qimg)
        else:
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QtGui.QImage(rgb.data, w, h, ch * w, QtGui.QImage.Format.Format_RGB888)
            self._pixmap = QtGui.QPixmap.fromImage(qimg)
        self._metrics = metrics

        if metrics.dark_studio_active:
            cam_state = "dark"
            cam_tag = "Dark Tracking Studio"
        elif metrics.demo_mode:
            cam_state = "demo"
            cam_tag = "Demo Mode"
        elif metrics.camera_active:
            cam_state = "live"
            cam_tag = "Live Camera"
        else:
            cam_state = "offline"
            cam_tag = "Offline"

        if cam_state != self._last_cam_state:
            self._last_cam_state = cam_state
            if cam_state == "dark":
                self._bg_color = QtGui.QColor("#000000")
                self.status_dot.setStyleSheet("color: #38BDF8; font-size: 12px;")
                self.retry_btn.hide()
                self.cam_restore_btn.show()
            elif cam_state == "demo":
                self._bg_color = self._theme_bg_color
                self.status_dot.setStyleSheet("color: #FBBF24; font-size: 12px;")
                self.cam_restore_btn.hide()
                self.retry_btn.show()
            elif cam_state == "live":
                self._bg_color = self._theme_bg_color
                self.status_dot.setStyleSheet("color: #4ADE80; font-size: 12px;")
                self.cam_restore_btn.hide()
                self.retry_btn.hide()
            else:
                self._bg_color = self._theme_bg_color
                self.status_dot.setStyleSheet("color: #F87171; font-size: 12px;")
                self.cam_restore_btn.hide()
                self.retry_btn.show()

        gesture_summary = metrics.active_gesture
        if metrics.transform_mode_active:
            if metrics.transform_gesture_active:
                sc_str = f"{metrics.transform_scale:.2f}x"
                rot_str = f"{metrics.transform_rotation_delta:+.0f}°"
                gesture_summary = f"Transform {sc_str} {rot_str}"
            else:
                gesture_summary = "Transform Ready (Pinch Both Hands)"
        elif gesture_summary in ("No Hand", "Idle") and metrics.secondary_gesture not in (
            "No Hand",
            "Idle",
        ):
            gesture_summary = f"Secondary: {metrics.secondary_gesture}"

        hud_core = (
            f"{cam_tag}  •  {metrics.fps:.0f} FPS  •  {gesture_summary}  •  "
            f"Obj: {metrics.object_count}  •  Fx: {metrics.active_particles}"
        )
        hud_text = (
            f"{hud_core}  •  {metrics.interaction_hint}" if metrics.interaction_hint else hud_core
        )
        if hud_text != self._last_hud_text:
            self._last_hud_text = hud_text
            self.hud_label.setText(hud_text)
            self.hud_pill.adjustSize()

        self._update_hand_status_pill(metrics)
        self._update_pose_guide(metrics)
        self._position_overlays_if_needed()
        if not self._paint_region.isEmpty():
            self.update(self._paint_region)
        else:
            self.update()

    def _update_pose_guide(self, metrics: FrameMetrics) -> None:
        if not self._show_action_hud:
            return
        pose_key = (
            metrics.primary_gesture_key,
            metrics.secondary_gesture_key,
            metrics.active_tool,
            metrics.right_hand_detected,
            metrics.left_hand_detected,
        )
        if pose_key == self._last_pose_key:
            return
        self._last_pose_key = pose_key

        eraser_on = metrics.active_tool == "eraser"
        self._pose_chips["draw"].setText("1F: Erase" if eraser_on else "1F: Draw")
        self._pose_chips["erase"].setText("Fist: Exit Erase" if eraser_on else "Fist: Eraser")

        active_keys = {metrics.primary_gesture_key, metrics.secondary_gesture_key} - {"none", ""}
        is_light = self._theme_bg_color.lightness() > 140
        base_fg = "#1E293B" if is_light else "#CBD5E1"
        base_bg = "rgba(15,23,42,16)" if is_light else "rgba(255,255,255,14)"
        for k, chip in self._pose_chips.items():
            if k in active_keys:
                act_bg = (
                    "rgba(248,113,113,185)"
                    if (k == "erase" or (k == "draw" and eraser_on))
                    else self._accent_hex
                )
                act_fg = (
                    "#FFFFFF"
                    if (k == "erase" or (k == "draw" and eraser_on) or not is_light)
                    else "#FFFFFF"
                )
                chip.setStyleSheet(
                    f"font-size: 10px; font-weight: 700; padding: 2px 8px; border-radius: 7px; "
                    f"color: {act_fg}; background: {act_bg};"
                )
            else:
                chip.setStyleSheet(
                    f"font-size: 10px; font-weight: 600; padding: 2px 7px; border-radius: 7px; "
                    f"color: {base_fg}; background: {base_bg};"
                )
        self.gesture_guide_pill.adjustSize()

    def _update_hand_status_pill(self, metrics: FrameMetrics) -> None:
        r_role = "Primary" if metrics.primary_side == "Right" else "Secondary"
        l_role = "Primary" if metrics.primary_side == "Left" else "Secondary"
        r_gest = metrics.active_gesture if r_role == "Primary" else metrics.secondary_gesture
        l_gest = metrics.active_gesture if l_role == "Primary" else metrics.secondary_gesture
        r_act = (
            metrics.primary_action_label if r_role == "Primary" else metrics.secondary_action_label
        )
        l_act = (
            metrics.primary_action_label if l_role == "Primary" else metrics.secondary_action_label
        )

        r_key = (
            metrics.right_hand_detected,
            metrics.right_tracking_lost,
            r_role,
            r_gest,
            r_act,
            self._show_action_hud,
        )
        l_key = (
            metrics.left_hand_detected,
            metrics.left_tracking_lost,
            l_role,
            l_gest,
            l_act,
            self._show_action_hud,
        )
        changed = False

        if r_key != self._last_r_state:
            self._last_r_state = r_key
            changed = True
            if metrics.right_hand_detected:
                if r_gest in ("No Hand", "Idle"):
                    tag = f"Ready [{r_role}]"
                elif self._show_action_hud and r_act and r_act != "Idle":
                    tag = f"[{r_role}] • {r_gest} → {r_act}"
                else:
                    tag = f"[{r_role}] • {r_gest}"
                self.right_hand_lbl.setText(f"● Right: {tag}")
                r_col = "#38BDF8" if r_role == "Primary" else "#EC4899"
                self.right_hand_lbl.setStyleSheet(
                    f"color: {r_col}; font-size: 11px; font-weight: 700;"
                )
            elif metrics.right_tracking_lost:
                self.right_hand_lbl.setText(f"◐ Right: Tracking Lost [{r_role}]")
                self.right_hand_lbl.setStyleSheet(
                    "color: #FBBF24; font-size: 11px; font-weight: 700;"
                )
            else:
                self.right_hand_lbl.setText(f"○ Right: Not Detected [{r_role}]")
                self.right_hand_lbl.setStyleSheet(
                    f"color: {self._inactive_hand_hex}; font-size: 11px; font-weight: 600;"
                )

        if l_key != self._last_l_state:
            self._last_l_state = l_key
            changed = True
            if metrics.left_hand_detected:
                if l_gest in ("No Hand", "Idle"):
                    tag = f"Ready [{l_role}]"
                elif self._show_action_hud and l_act and l_act != "Idle":
                    tag = f"[{l_role}] • {l_gest} → {l_act}"
                else:
                    tag = f"[{l_role}] • {l_gest}"
                self.left_hand_lbl.setText(f"● Left: {tag}")
                l_col = "#38BDF8" if l_role == "Primary" else "#EC4899"
                self.left_hand_lbl.setStyleSheet(
                    f"color: {l_col}; font-size: 11px; font-weight: 700;"
                )
            elif metrics.left_tracking_lost:
                self.left_hand_lbl.setText(f"◐ Left: Tracking Lost [{l_role}]")
                self.left_hand_lbl.setStyleSheet(
                    "color: #FBBF24; font-size: 11px; font-weight: 700;"
                )
            else:
                self.left_hand_lbl.setText(f"○ Left: Not Detected [{l_role}]")
                self.left_hand_lbl.setStyleSheet(
                    f"color: {self._inactive_hand_hex}; font-size: 11px; font-weight: 600;"
                )

        if changed:
            self.hand_status_pill.adjustSize()

    def _position_overlays_if_needed(self) -> None:
        key = (
            self.width(),
            self.height(),
            self.hud_pill.width(),
            self.hud_pill.height(),
            self.hand_status_pill.width(),
            self.hand_status_pill.height(),
            self._hand_pill_left_offset,
            self._hand_pill_right_offset,
            self.toast_pill.isVisible(),
        )
        if key != self._last_layout_key:
            self._last_layout_key = key
            self._position_overlays()

    def set_hand_pill_offset(self, left_px: int, right_px: int = 0) -> None:
        self._hand_pill_left_offset = max(0, int(left_px))
        self._hand_pill_right_offset = max(0, int(right_px))
        self._position_overlays()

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
        avail_w = max(300, self.width() - self._hand_pill_right_offset)
        right_bound = max(240, avail_w - 16)
        self.hud_pill.setMaximumWidth(right_bound)
        self.hud_pill.adjustSize()
        hy = max(14, self.height() - self.hud_pill.height() - 16)
        self.hud_pill.move(16, hy)

        self.hand_status_pill.setMaximumWidth(right_bound)
        self.hand_status_pill.adjustSize()
        hp_w = self.hand_status_pill.width()
        hp_h = self.hand_status_pill.height()
        if self._hand_pill_left_offset > 0:
            hx = max(self._hand_pill_left_offset, self.hud_pill.x() + self.hud_pill.width() + 12)
            h_y = max(14, self.height() - hp_h - 16)
            if hx + hp_w > right_bound:
                hx = max(self._hand_pill_left_offset, right_bound - hp_w)
                if hx < self.hud_pill.x() + self.hud_pill.width() + 12:
                    h_y = max(14, hy - hp_h - 8)
            self.hand_status_pill.move(hx, h_y)
        else:
            self.hand_status_pill.move(16, max(14, hy - hp_h - 8))

        if self.gesture_guide_pill.isVisible():
            self.gesture_guide_pill.setMaximumWidth(right_bound)
            self.gesture_guide_pill.adjustSize()
            gx = max(16, (avail_w - self.gesture_guide_pill.width()) // 2)
            self.gesture_guide_pill.move(gx, 62)

        if self.toast_pill.isVisible():
            self.toast_pill.setMaximumWidth(right_bound)
            self.toast_pill.adjustSize()
            tx = max(16, (avail_w - self.toast_pill.width()) // 2)
            bottom_bar_y = min(hy, self.hand_status_pill.y())
            ty = max(16, bottom_bar_y - self.toast_pill.height() - 10)
            self.toast_pill.move(tx, ty)

    def set_paint_exclude_rects(self, rects: list[QtCore.QRect]) -> None:
        """Exclude opaque docked side overlays from high-frequency video repaints."""
        self._exclude_rects = [QtCore.QRect(r) for r in rects if not r.isEmpty()]
        self._rebuild_paint_region()

    def _rebuild_paint_region(self) -> None:
        if not self._exclude_rects or self.width() <= 0 or self.height() <= 0:
            self._paint_region = QtGui.QRegion()
            return
        reg = QtGui.QRegion(self.rect())
        for r in self._exclude_rects:
            reg = reg.subtracted(QtGui.QRegion(r))
        self._paint_region = reg

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._image_rect = self._compute_image_rect()
        self._rebuild_paint_region()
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
