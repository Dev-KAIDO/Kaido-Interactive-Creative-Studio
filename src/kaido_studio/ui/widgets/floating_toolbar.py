"""Floating glassmorphic quick-access toolbar over the camera workspace."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from kaido_studio.core.models import CameraFilterMode, ToolMode
from kaido_studio.ui.icons import make_icon
from kaido_studio.ui.themes import ThemeTokens
from kaido_studio.ui.widgets.glass_panel import GlassPanel


class FloatingToolbar(GlassPanel):
    """Floating glass dock providing quick access to tools, shapes, colors, effects & modes."""

    tool_selected = QtCore.Signal(object)  # ToolMode
    color_panel_toggled = QtCore.Signal()
    effects_toggled = QtCore.Signal()
    camera_mode_cycled = QtCore.Signal()
    undo_requested = QtCore.Signal()
    redo_requested = QtCore.Signal()
    clear_requested = QtCore.Signal()
    export_requested = QtCore.Signal()
    side_panel_toggled = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("FloatingToolbar")
        self._tool_buttons: dict[ToolMode, QtWidgets.QToolButton] = {}
        self._icon_color = "#F1F5F9"
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(4)

        self._tool_group = QtWidgets.QButtonGroup(self)
        self._tool_group.setExclusive(True)

        tool_specs: list[tuple[ToolMode, str, str]] = [
            (ToolMode.DRAW, "brush", "Freehand & Smart Draw (1)"),
            (ToolMode.ERASER, "eraser", "Eraser (2)"),
            (ToolMode.SELECT, "select", "Select & Transform (3)"),
            (ToolMode.SHAPE_LINE, "line", "Draw Line"),
            (ToolMode.SHAPE_CIRCLE, "circle", "Draw Circle"),
            (ToolMode.SHAPE_SQUARE, "square", "Draw Square"),
            (ToolMode.SHAPE_RECTANGLE, "rectangle", "Draw Rectangle"),
            (ToolMode.SHAPE_TRIANGLE, "triangle", "Draw Triangle"),
        ]
        for mode, icon_name, tip in tool_specs:
            btn = QtWidgets.QToolButton()
            btn.setObjectName(f"tool_{mode.value}")
            btn.setCheckable(True)
            btn.setFixedSize(36, 36)
            btn.setIconSize(QtCore.QSize(19, 19))
            btn.setToolTip(tip)
            btn.setProperty("iconName", icon_name)
            btn.clicked.connect(lambda _=False, m=mode: self.tool_selected.emit(m))
            self._tool_group.addButton(btn)
            self._tool_buttons[mode] = btn
            layout.addWidget(btn)

        self._tool_buttons[ToolMode.DRAW].setChecked(True)
        layout.addWidget(self._divider())

        self.color_btn = QtWidgets.QToolButton()
        self.color_btn.setObjectName("btn_color_studio")
        self.color_btn.setCheckable(True)
        self.color_btn.setFixedSize(38, 36)
        self.color_btn.setIconSize(QtCore.QSize(19, 19))
        self.color_btn.setToolTip("Toggle Color Studio (C / 3 Fingers)")
        self.color_btn.setProperty("iconName", "palette")
        self.color_btn.clicked.connect(self.color_panel_toggled.emit)
        layout.addWidget(self.color_btn)

        self.color_dot = QtWidgets.QFrame(self.color_btn)
        self.color_dot.setFixedSize(10, 10)
        self.color_dot.move(24, 22)
        self.color_dot.setStyleSheet(
            "border-radius: 5px; border: 1px solid #FFFFFF; background: #38BDF8;"
        )

        self.effects_btn = QtWidgets.QToolButton()
        self.effects_btn.setObjectName("btn_effects_toggle")
        self.effects_btn.setCheckable(True)
        self.effects_btn.setChecked(True)
        self.effects_btn.setFixedSize(36, 36)
        self.effects_btn.setIconSize(QtCore.QSize(19, 19))
        self.effects_btn.setToolTip("Toggle Visual Effects (E / 4 Fingers)")
        self.effects_btn.setProperty("iconName", "sparkles")
        self.effects_btn.clicked.connect(self.effects_toggled.emit)
        layout.addWidget(self.effects_btn)

        self.cam_mode_btn = QtWidgets.QToolButton()
        self.cam_mode_btn.setObjectName("btn_camera_mode")
        self.cam_mode_btn.setFixedSize(36, 36)
        self.cam_mode_btn.setIconSize(QtCore.QSize(19, 19))
        self.cam_mode_btn.setToolTip("Cycle Camera Visual Mode (M)")
        self.cam_mode_btn.setProperty("iconName", "camera")
        self.cam_mode_btn.clicked.connect(self.camera_mode_cycled.emit)
        layout.addWidget(self.cam_mode_btn)

        layout.addWidget(self._divider())

        self.undo_btn = self._action_btn(
            "btn_undo", "undo", "Undo (Ctrl+Z)", self.undo_requested.emit
        )
        self.redo_btn = self._action_btn(
            "btn_redo", "redo", "Redo (Ctrl+Shift+Z)", self.redo_requested.emit
        )
        self.clear_btn = self._action_btn(
            "btn_clear", "clear", "Clear Canvas", self.clear_requested.emit
        )
        self.export_btn = self._action_btn(
            "btn_export", "save", "Export Snapshot (Ctrl+S)", self.export_requested.emit
        )
        self.panel_btn = self._action_btn(
            "btn_side_panel",
            "panel",
            "Toggle Side Inspector (Ctrl+/)",
            self.side_panel_toggled.emit,
        )
        self.panel_btn.setCheckable(True)
        self.panel_btn.setChecked(True)

        for btn in (self.undo_btn, self.redo_btn, self.clear_btn, self.export_btn, self.panel_btn):
            layout.addWidget(btn)

    def _action_btn(
        self,
        obj_name: str,
        icon_name: str,
        tip: str,
        slot,
    ) -> QtWidgets.QToolButton:
        btn = QtWidgets.QToolButton()
        btn.setObjectName(obj_name)
        btn.setFixedSize(36, 36)
        btn.setIconSize(QtCore.QSize(19, 19))
        btn.setToolTip(tip)
        btn.setProperty("iconName", icon_name)
        btn.clicked.connect(slot)
        return btn

    @staticmethod
    def _divider() -> QtWidgets.QFrame:
        line = QtWidgets.QFrame()
        line.setFrameShape(QtWidgets.QFrame.Shape.VLine)
        line.setFixedWidth(1)
        line.setFixedHeight(22)
        line.setStyleSheet("background: rgba(148, 163, 184, 70); border: none;")
        return line

    def apply_theme(self, tokens: ThemeTokens) -> None:
        self._icon_color = tokens.icon_color
        self.apply_shadow_color(tokens.shadow_rgba)
        all_btns = list(self._tool_buttons.values()) + [
            self.color_btn,
            self.effects_btn,
            self.cam_mode_btn,
            self.undo_btn,
            self.redo_btn,
            self.clear_btn,
            self.export_btn,
            self.panel_btn,
        ]
        for btn in all_btns:
            icon_name = str(btn.property("iconName") or "sparkles")
            btn.setIcon(make_icon(icon_name, tokens.icon_color, 20))

    def set_active_tool(self, tool: ToolMode) -> None:
        btn = self._tool_buttons.get(tool)
        if btn is not None:
            btn.setChecked(True)

    def set_active_color_hex(self, hex_code: str) -> None:
        self.color_dot.setStyleSheet(
            f"border-radius: 5px; border: 1px solid #FFFFFF; background: {hex_code};"
        )

    def set_camera_mode_tooltip(self, mode: CameraFilterMode) -> None:
        self.cam_mode_btn.setToolTip(
            f"Camera Mode: {mode.value.replace('_', ' ').title()} (Click to cycle)"
        )

    def handle_gesture_point(self, local_pos: QtCore.QPoint, is_press: bool) -> bool:
        if not self.isVisible() or not self.rect().contains(local_pos):
            return False
        if is_press:
            child = self.childAt(local_pos)
            if isinstance(child, QtWidgets.QAbstractButton):
                child.click()
                return True
        return True
