"""Compact Dark Glassmorphism Hand Calibration overlay panel synced with StudioEngine."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from kaido_studio.core.models import FrameMetrics
from kaido_studio.tracking.calibration import CalibrationPhase, CalibrationSnapshot
from kaido_studio.ui.themes import ThemeTokens
from kaido_studio.ui.widgets.gesture_ui_bridge import (
    UIHoverHit,
    find_interactive_child,
    trigger_widget_at_point,
    widget_target_identity,
)
from kaido_studio.ui.widgets.glass_panel import GlassPanel
from kaido_studio.ui.widgets.inspector_sections import format_tooltip


class HandCalibrationPanel(GlassPanel):
    """Floating glass wizard guiding the user through non-blocking 2-step hand calibration."""

    start_requested = QtCore.Signal()
    restore_defaults_requested = QtCore.Signal()
    cancel_requested = QtCore.Signal()
    closed_requested = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("HandCalibrationPanel")
        self.setFixedWidth(364)
        self._last_state_key: tuple[str, int, str, str] | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(9)

        hdr = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("Hand Tracking Calibration")
        title.setStyleSheet("font-size: 14px; font-weight: 700;")
        close_btn = QtWidgets.QPushButton("×")
        close_btn.setFixedSize(26, 26)
        close_btn.setStyleSheet("padding: 0px; font-size: 16px; font-weight: 700;")
        close_btn.clicked.connect(self._on_close_clicked)
        hdr.addWidget(title)
        hdr.addStretch()
        hdr.addWidget(close_btn)
        root.addLayout(hdr)

        desc = QtWidgets.QLabel(
            "Adapts pinch sensitivity, landmark smoothing, and two-hand spacing to your "
            "camera distance without lowering tracking reliability."
        )
        desc.setWordWrap(True)
        desc.setProperty("role", "muted")
        root.addWidget(desc)

        status_card = QtWidgets.QFrame()
        status_card.setProperty("glassCard", True)
        sc_lay = QtWidgets.QVBoxLayout(status_card)
        sc_lay.setContentsMargins(10, 8, 10, 8)
        sc_lay.setSpacing(6)

        self.step_lbl = QtWidgets.QLabel("Ready to calibrate hand tracking")
        self.step_lbl.setWordWrap(True)
        self.step_lbl.setStyleSheet("font-size: 12px; font-weight: 700; color: #38BDF8;")
        self.detail_lbl = QtWidgets.QLabel(
            "Step 1: Hold hand open & steady  •  Step 2: Pinch thumb & index."
        )
        self.detail_lbl.setWordWrap(True)
        self.detail_lbl.setProperty("role", "muted")

        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setLayoutDirection(QtCore.Qt.LayoutDirection.LeftToRight)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("0%")
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFixedHeight(20)
        self.progress_bar.setStyleSheet(
            "QProgressBar { border: 1px solid rgba(255,255,255,35); border-radius: 6px; "
            "background: rgba(15,23,42,160); text-align: center; padding: 0px; "
            "font-size: 11px; font-weight: 700; } "
            "QProgressBar::chunk { background-color: #38BDF8; border-radius: 5px; }"
        )

        metrics_row = QtWidgets.QHBoxLayout()
        metrics_row.setSpacing(6)
        self.conf_lbl = QtWidgets.QLabel("Conf: --")
        self.jitter_lbl = QtWidgets.QLabel("Jitter: --")
        self.pinch_lbl = QtWidgets.QLabel("Pinch: --")
        for lbl in (self.conf_lbl, self.jitter_lbl, self.pinch_lbl):
            lbl.setProperty("role", "muted")
            metrics_row.addWidget(lbl)
            metrics_row.addStretch()

        sc_lay.addWidget(self.step_lbl)
        sc_lay.addWidget(self.detail_lbl)
        sc_lay.addWidget(self.progress_bar)
        sc_lay.addLayout(metrics_row)
        root.addWidget(status_card)

        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setSpacing(6)
        self.start_btn = QtWidgets.QPushButton("Start / Restart")
        self.start_btn.setObjectName("btn_cal_restart")
        self.start_btn.setProperty("variant", "primary")
        self.start_btn.setToolTip(
            format_tooltip(
                "Start Hand Calibration",
                "Sample your natural steady hand and pinch range to tune recognition.",
            )
        )
        self.start_btn.clicked.connect(self.start_requested.emit)

        self.defaults_btn = QtWidgets.QPushButton("Defaults")
        self.defaults_btn.setObjectName("btn_cal_defaults")
        self.defaults_btn.setToolTip(
            format_tooltip(
                "Restore Default Calibration",
                "Reset pinch sensitivity, smoothing, and confidence thresholds cleanly.",
            )
        )
        self.defaults_btn.clicked.connect(self.restore_defaults_requested.emit)

        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.setObjectName("btn_cal_cancel")
        self.cancel_btn.clicked.connect(self._on_close_clicked)

        btn_row.addWidget(self.start_btn, 1)
        btn_row.addWidget(self.defaults_btn)
        btn_row.addWidget(self.cancel_btn)
        root.addLayout(btn_row)
        self.adjustSize()

    def _on_close_clicked(self) -> None:
        self.cancel_requested.emit()
        self.hide()
        self.closed_requested.emit()

    def apply_theme(self, tokens: ThemeTokens) -> None:
        self.apply_shadow_color(tokens.shadow_rgba)
        self.progress_bar.setStyleSheet(
            f"QProgressBar {{ border: 1px solid {tokens.border_subtle}; border-radius: 6px; "
            f"background: {tokens.card_bg}; color: {tokens.text_primary}; "
            "text-align: center; padding: 0px; font-size: 11px; font-weight: 700; } "
            f"QProgressBar::chunk {{ background-color: {tokens.accent}; border-radius: 5px; }}"
        )

    def update_from_snapshot(
        self,
        snap: CalibrationSnapshot,
        metrics: FrameMetrics | None = None,
    ) -> None:
        pct = max(0, min(100, int(round(snap.progress * 100))))
        conf_str = f"Conf: {snap.live_confidence:.0%}" if snap.live_confidence > 0.0 else "Conf: --"
        jit_str = f"Jitter: {snap.live_jitter:.4f}" if snap.live_jitter > 0.0 else "Jitter: --"
        pinch_str = (
            f"Pinch: {snap.live_pinch_ratio:.2f}" if snap.live_pinch_ratio > 0.0 else "Pinch: --"
        )
        state_key = (snap.phase.value, pct, snap.message, snap.detail + conf_str + pinch_str)
        if state_key == self._last_state_key:
            return
        self._last_state_key = state_key

        self.progress_bar.setValue(pct)
        self.progress_bar.setFormat(f"{pct}%")
        self.step_lbl.setText(snap.message)
        self.detail_lbl.setText(snap.detail)
        self.conf_lbl.setText(conf_str)
        self.jitter_lbl.setText(jit_str)
        self.pinch_lbl.setText(pinch_str)

        if snap.phase == CalibrationPhase.COMPLETED:
            self.step_lbl.setStyleSheet("font-size: 12px; font-weight: 700; color: #4ADE80;")
            self.cancel_btn.setText("Done")
        elif snap.phase == CalibrationPhase.REJECTED:
            self.step_lbl.setStyleSheet("font-size: 12px; font-weight: 700; color: #F87171;")
            self.cancel_btn.setText("Close")
        elif snap.phase in (CalibrationPhase.STEADY_OPEN, CalibrationPhase.PINCH_POSE):
            self.step_lbl.setStyleSheet("font-size: 12px; font-weight: 700; color: #38BDF8;")
            self.cancel_btn.setText("Cancel")
        else:
            self.step_lbl.setStyleSheet("font-size: 12px; font-weight: 700; color: #CBD5E1;")
            self.cancel_btn.setText("Close")

    def handle_gesture_hover(self, local_pos: QtCore.QPoint) -> UIHoverHit | None:
        if not self.isVisible() or not self.rect().contains(local_pos):
            return None
        child = find_interactive_child(self, local_pos)
        if child is None:
            return None
        t_key, lbl = widget_target_identity(child)
        return UIHoverHit(
            target_key=t_key,
            label=lbl,
            activate=lambda p=QtCore.QPoint(local_pos): self.handle_gesture_point(p, True),
            widget=child,
        )

    def handle_gesture_point(self, local_pos: QtCore.QPoint, is_press: bool) -> bool:
        if not self.isVisible() or not self.rect().contains(local_pos):
            return False
        trigger_widget_at_point(self, local_pos, is_press)
        return True
