"""Floating contextual quick-action dock shown cleanly whenever an object is selected."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from kaido_studio.ui.themes import ThemeTokens
from kaido_studio.ui.widgets.gesture_ui_bridge import (
    UIHoverHit,
    find_interactive_child,
    trigger_widget_at_point,
    widget_target_identity,
)
from kaido_studio.ui.widgets.glass_panel import GlassPanel
from kaido_studio.ui.widgets.inspector_sections import format_tooltip


class SelectionActionBar(GlassPanel):
    """Two-row glass action dock for Move, Size, Flip, Rotate, and 3D Transform."""

    nudge_requested = QtCore.Signal(float, float)
    scale_requested = QtCore.Signal(float)
    flip_requested = QtCore.Signal(bool)  # True = horizontal Left/Right, False = vertical Up/Down
    rotate_requested = QtCore.Signal(float)
    reset_orientation_requested = QtCore.Signal()
    toggle_3d_requested = QtCore.Signal()
    tilt_3d_requested = QtCore.Signal(float, float)
    duplicate_requested = QtCore.Signal()
    transform_toggled = QtCore.Signal()
    delete_requested = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SelectionActionBar")
        self._last_state_key: tuple[str, bool, bool] | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(10, 6, 10, 6)
        outer.setSpacing(5)

        row1 = QtWidgets.QHBoxLayout()
        row1.setSpacing(4)
        row2 = QtWidgets.QHBoxLayout()
        row2.setSpacing(4)

        self.name_lbl = QtWidgets.QLabel("Selected")
        self.name_lbl.setStyleSheet(
            "font-size: 11px; font-weight: 700; color: #38BDF8; padding: 0 4px;"
        )
        row1.addWidget(self.name_lbl)

        self._accent_color = "#38BDF8"

        def _btn(
            target_row: QtWidgets.QHBoxLayout,
            text: str,
            obj_name: str,
            tip_title: str,
            tip_desc: str,
            *,
            shortcut: str | None = None,
            min_w: int = 28,
        ) -> QtWidgets.QPushButton:
            b = QtWidgets.QPushButton(text)
            b.setObjectName(obj_name)
            b.setMinimumSize(min_w, 26)
            b.setFixedHeight(26)
            b.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            b.setAccessibleName(tip_title)
            b.setStyleSheet("padding: 2px 7px; border-radius: 7px; font-size: 11px;")
            b.setToolTip(format_tooltip(tip_title, tip_desc, shortcut=shortcut))
            target_row.addWidget(b)
            return b

        self.left_btn = _btn(
            row1, "◀", "btn_selbar_left", "Move Left", "Nudge shape left.", shortcut="Left"
        )
        self.right_btn = _btn(
            row1, "▶", "btn_selbar_right", "Move Right", "Nudge shape right.", shortcut="Right"
        )
        self.up_btn = _btn(
            row1, "▲", "btn_selbar_up", "Move Up", "Nudge shape upward.", shortcut="Up"
        )
        self.down_btn = _btn(
            row1, "▼", "btn_selbar_down", "Move Down", "Nudge shape downward.", shortcut="Down"
        )

        self.left_btn.clicked.connect(lambda: self.nudge_requested.emit(-0.03, 0.0))
        self.right_btn.clicked.connect(lambda: self.nudge_requested.emit(0.03, 0.0))
        self.up_btn.clicked.connect(lambda: self.nudge_requested.emit(0.0, -0.03))
        self.down_btn.clicked.connect(lambda: self.nudge_requested.emit(0.0, 0.03))

        self.smaller_btn = _btn(
            row1,
            "Size -",
            "btn_selbar_shrink",
            "Shrink Shape",
            "Scale down smoothly by 12%.",
            shortcut="-",
            min_w=48,
        )
        self.larger_btn = _btn(
            row1,
            "Size +",
            "btn_selbar_grow",
            "Enlarge Shape",
            "Scale up smoothly by 12%.",
            shortcut="+",
            min_w=50,
        )
        self.smaller_btn.clicked.connect(lambda: self.scale_requested.emit(0.88))
        self.larger_btn.clicked.connect(lambda: self.scale_requested.emit(1.12))

        self.flip_h_btn = _btn(
            row1,
            "↔ Flip H",
            "btn_selbar_flip_h",
            "Flip Left ↔ Right",
            "Mirror selected object horizontally across its center.",
            shortcut="H",
            min_w=58,
        )
        self.flip_v_btn = _btn(
            row1,
            "↕ Flip V",
            "btn_selbar_flip_v",
            "Flip Up ↕ Down",
            "Mirror selected object vertically across its center.",
            shortcut="F",
            min_w=58,
        )
        self.flip_h_btn.clicked.connect(lambda: self.flip_requested.emit(True))
        self.flip_v_btn.clicked.connect(lambda: self.flip_requested.emit(False))

        self.rot_ccw_btn = _btn(
            row2,
            "-15°",
            "btn_selbar_rot_ccw",
            "Rotate Left",
            "Rotate -15 degrees.",
            shortcut="[",
            min_w=38,
        )
        self.rot_cw_btn = _btn(
            row2,
            "+15°",
            "btn_selbar_rot_cw",
            "Rotate Right",
            "Rotate +15 degrees.",
            shortcut="]",
            min_w=38,
        )
        self.rot_ccw_btn.clicked.connect(lambda: self.rotate_requested.emit(-15.0))
        self.rot_cw_btn.clicked.connect(lambda: self.rotate_requested.emit(15.0))

        self.reset_rot_btn = _btn(
            row2,
            "Reset",
            "btn_selbar_reset_rot",
            "Reset Angle",
            "Level rotation and reset 3D viewing angle.",
            shortcut="R",
            min_w=44,
        )
        self.reset_rot_btn.clicked.connect(self.reset_orientation_requested.emit)

        self.toggle_3d_btn = _btn(
            row2,
            "3D",
            "btn_selbar_toggle_3d",
            "3D Depth Toggle",
            "Convert selected 2D stroke/shape into a volumetric 3D extruded object.",
            min_w=34,
        )
        self.toggle_3d_btn.setCheckable(True)
        self.toggle_3d_btn.clicked.connect(self.toggle_3d_requested.emit)

        self.yaw_left_btn = _btn(
            row2,
            "Y-",
            "btn_selbar_yaw_left",
            "3D Orbit Left",
            "Tilt 3D object left (-15 deg yaw).",
            min_w=30,
        )
        self.yaw_right_btn = _btn(
            row2,
            "Y+",
            "btn_selbar_yaw_right",
            "3D Orbit Right",
            "Tilt 3D object right (+15 deg yaw).",
            min_w=30,
        )
        self.pitch_up_btn = _btn(
            row2,
            "P-",
            "btn_selbar_pitch_up",
            "3D Tilt Up",
            "Tilt 3D object upward (-12 deg pitch).",
            min_w=30,
        )
        self.pitch_dn_btn = _btn(
            row2,
            "P+",
            "btn_selbar_pitch_down",
            "3D Tilt Down",
            "Tilt 3D object downward (+12 deg pitch).",
            min_w=30,
        )
        self.yaw_left_btn.clicked.connect(lambda: self.tilt_3d_requested.emit(0.0, -15.0))
        self.yaw_right_btn.clicked.connect(lambda: self.tilt_3d_requested.emit(0.0, 15.0))
        self.pitch_up_btn.clicked.connect(lambda: self.tilt_3d_requested.emit(-12.0, 0.0))
        self.pitch_dn_btn.clicked.connect(lambda: self.tilt_3d_requested.emit(12.0, 0.0))

        self.dup_btn = _btn(
            row2,
            "Dup",
            "btn_selbar_dup",
            "Duplicate",
            "Create a shifted copy.",
            shortcut="Ctrl+D",
            min_w=38,
        )
        self.dup_btn.clicked.connect(self.duplicate_requested.emit)

        self.transform_btn = _btn(
            row2,
            "2H Transform",
            "btn_selbar_transform",
            "Two-Hand Transform Mode",
            "Move, scale, and rotate smoothly with both hands.",
            shortcut="T or 4",
            min_w=88,
        )
        self.transform_btn.setCheckable(True)
        self.transform_btn.clicked.connect(self.transform_toggled.emit)

        self.del_btn = _btn(
            row2,
            "Delete",
            "btn_selbar_delete",
            "Delete Object",
            "Remove the selected object (Undoable).",
            shortcut="Delete",
            min_w=50,
        )
        self.del_btn.setProperty("variant", "danger")
        self.del_btn.clicked.connect(self.delete_requested.emit)

        row1.addStretch(1)
        row2.addStretch(1)
        outer.addLayout(row1)
        outer.addLayout(row2)
        self.adjustSize()

    def set_selection_state(
        self,
        label: str,
        *,
        in_transform: bool = False,
        is_3d: bool = False,
    ) -> None:
        if not label:
            self._last_state_key = None
            self.hide()
            return
        key = (label, bool(in_transform), bool(is_3d))
        if key == self._last_state_key and not self.isHidden():
            return
        self._last_state_key = key
        self.name_lbl.setText(label)
        self.transform_btn.blockSignals(True)
        self.transform_btn.setChecked(in_transform)
        self.transform_btn.blockSignals(False)
        self.toggle_3d_btn.blockSignals(True)
        self.toggle_3d_btn.setChecked(is_3d)
        self.toggle_3d_btn.blockSignals(False)
        for btn in (self.yaw_left_btn, self.yaw_right_btn, self.pitch_up_btn, self.pitch_dn_btn):
            btn.setVisible(is_3d)
        self.adjustSize()
        if self.isHidden():
            self.show()

    def apply_theme(self, tokens: ThemeTokens) -> None:
        self.apply_shadow_color(tokens.shadow_rgba)
        self._accent_color = tokens.accent
        self.name_lbl.setStyleSheet(
            f"font-size: 11px; font-weight: 700; color: {tokens.accent}; padding: 0 4px;"
        )

    def handle_gesture_hover(self, local_pos: QtCore.QPoint) -> UIHoverHit | None:
        if not self.isVisible() or not self.rect().contains(local_pos):
            return None
        child = find_interactive_child(self, local_pos)
        if child is None:
            return None
        t_key, lbl = widget_target_identity(child)
        # Allow repeating nudge/size steps smoothly via pinch while keeping dwell anti-repeat
        allow_repeat = child in (
            self.left_btn,
            self.right_btn,
            self.up_btn,
            self.down_btn,
            self.smaller_btn,
            self.larger_btn,
            self.rot_ccw_btn,
            self.rot_cw_btn,
            self.yaw_left_btn,
            self.yaw_right_btn,
            self.pitch_up_btn,
            self.pitch_dn_btn,
        )
        return UIHoverHit(
            target_key=t_key,
            label=lbl,
            activate=lambda p=QtCore.QPoint(local_pos): self.handle_gesture_point(p, True),
            widget=child,
            allow_repeat=allow_repeat,
        )

    def handle_gesture_point(self, local_pos: QtCore.QPoint, is_press: bool) -> bool:
        if not self.isVisible() or not self.rect().contains(local_pos):
            return False
        trigger_widget_at_point(self, local_pos, is_press)
        return True
