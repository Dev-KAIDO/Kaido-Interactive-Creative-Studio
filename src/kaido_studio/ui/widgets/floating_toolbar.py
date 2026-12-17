"""Floating glassmorphic quick-access toolbar over the camera workspace."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from kaido_studio.core.models import CameraFilterMode, ToolMode
from kaido_studio.ui.icons import make_icon
from kaido_studio.ui.themes import ThemeTokens
from kaido_studio.ui.widgets.gesture_ui_bridge import (
    UIHoverHit,
    find_interactive_child,
    trigger_widget_at_point,
    widget_target_identity,
)
from kaido_studio.ui.widgets.glass_panel import GlassPanel
from kaido_studio.ui.widgets.inspector_sections import format_tooltip


class FloatingToolbar(GlassPanel):
    """Floating glass dock providing quick access to tools, shapes, colors, effects & modes."""

    tool_selected = QtCore.Signal(object)  # ToolMode
    color_panel_toggled = QtCore.Signal()
    effects_toggled = QtCore.Signal()
    brush_3d_toggled = QtCore.Signal()
    mirror_toggled = QtCore.Signal()
    camera_mode_cycled = QtCore.Signal()
    dark_studio_toggled = QtCore.Signal()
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
            (
                ToolMode.DRAW,
                "brush",
                format_tooltip(
                    "Smart Drawing Tool",
                    (
                        "Draw smooth strokes freely in air or with pointer; "
                        "auto-corrects clean geometry."
                    ),
                    shortcut="B or 1",
                    gesture="Index Finger Up",
                ),
            ),
            (
                ToolMode.ERASER,
                "eraser",
                format_tooltip(
                    "Spatial Eraser",
                    "Split strokes or erase shapes cleanly without altering background layers.",
                    shortcut="E or 2",
                    gesture="Closed Fist",
                ),
            ),
            (
                ToolMode.SELECT,
                "select",
                format_tooltip(
                    "Object Select & Resize",
                    (
                        "Select objects, drag corner/edge handles to stretch H/V, "
                        "and rotate cleanly."
                    ),
                    shortcut="V or 3",
                    gesture="2 Fingers Hover / Pinch Grab",
                ),
            ),
            (
                ToolMode.TRANSFORM,
                "transform",
                format_tooltip(
                    "Two-Hand Transform Mode",
                    "Move, scale, and rotate the selected object simultaneously using both hands.",
                    shortcut="T or 4",
                    gesture="Pinch Both Hands",
                ),
            ),
            (
                ToolMode.SHAPE_LINE,
                "line",
                format_tooltip("Insert Line", "Drag to place a straight vector line."),
            ),
            (
                ToolMode.SHAPE_CIRCLE,
                "circle",
                format_tooltip("Insert Circle", "Drag to place an aspect-locked vector circle."),
            ),
            (
                ToolMode.SHAPE_SQUARE,
                "square",
                format_tooltip("Insert Square", "Drag to place an equal-sided vector square."),
            ),
            (
                ToolMode.SHAPE_RECTANGLE,
                "rectangle",
                format_tooltip("Insert Rectangle", "Drag to place an adjustable rectangle."),
            ),
            (
                ToolMode.SHAPE_TRIANGLE,
                "triangle",
                format_tooltip("Insert Triangle", "Drag to place a crisp vector triangle."),
            ),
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
        self.color_btn.setToolTip(
            format_tooltip(
                "Color Studio Palette",
                ("Open floating HSV color wheel, presets, opacity, and hand-selectable swatches."),
                shortcut="C",
                gesture="3 Fingers Up",
            )
        )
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
        self.effects_btn.setToolTip(
            format_tooltip(
                "Visual Effects Engine",
                "Toggle Neon Glow, Particle Trails, Aura, and Spiral Vortex effects.",
                shortcut="X",
                gesture="4 Fingers Up",
            )
        )
        self.effects_btn.setProperty("iconName", "sparkles")
        self.effects_btn.clicked.connect(self.effects_toggled.emit)
        layout.addWidget(self.effects_btn)

        self.brush_3d_btn = QtWidgets.QToolButton()
        self.brush_3d_btn.setObjectName("btn_brush_3d")
        self.brush_3d_btn.setCheckable(True)
        self.brush_3d_btn.setFixedSize(36, 36)
        self.brush_3d_btn.setIconSize(QtCore.QSize(19, 19))
        self.brush_3d_btn.setToolTip(
            format_tooltip(
                "Cycle 3D Brush Style",
                "Cycles Classic 2D -> 3D Extruded Depth -> Luminous 3D Neon Tube.",
                shortcut="G",
            )
        )
        self.brush_3d_btn.setProperty("iconName", "cube_3d")
        self.brush_3d_btn.clicked.connect(self.brush_3d_toggled.emit)
        layout.addWidget(self.brush_3d_btn)

        self.mirror_btn = QtWidgets.QToolButton()
        self.mirror_btn.setObjectName("btn_mirror_draw")
        self.mirror_btn.setCheckable(True)
        self.mirror_btn.setFixedSize(36, 36)
        self.mirror_btn.setIconSize(QtCore.QSize(19, 19))
        self.mirror_btn.setToolTip(
            format_tooltip(
                "Mirror Symmetry Drawing",
                "Draws live horizontally mirrored strokes cleanly across center axis.",
                shortcut="K",
            )
        )
        self.mirror_btn.setProperty("iconName", "symmetry")
        self.mirror_btn.clicked.connect(self.mirror_toggled.emit)
        layout.addWidget(self.mirror_btn)

        self.cam_mode_btn = QtWidgets.QToolButton()
        self.cam_mode_btn.setObjectName("btn_camera_mode")
        self.cam_mode_btn.setFixedSize(36, 36)
        self.cam_mode_btn.setIconSize(QtCore.QSize(19, 19))
        self.cam_mode_btn.setToolTip(
            format_tooltip(
                "Cycle Camera Visual Mode",
                "Switch real-time camera visual styles without affecting hand tracking accuracy.",
                shortcut="M",
            )
        )
        self.cam_mode_btn.setProperty("iconName", "camera")
        self.cam_mode_btn.clicked.connect(self.camera_mode_cycled.emit)
        layout.addWidget(self.cam_mode_btn)

        self.dark_studio_btn = QtWidgets.QToolButton()
        self.dark_studio_btn.setObjectName("btn_dark_studio")
        self.dark_studio_btn.setCheckable(True)
        self.dark_studio_btn.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.dark_studio_btn.setText("Dark Studio")
        self.dark_studio_btn.setFixedHeight(36)
        self.dark_studio_btn.setIconSize(QtCore.QSize(18, 18))
        self.dark_studio_btn.setToolTip(
            format_tooltip(
                "Dark Tracking Studio",
                (
                    "Hide raw camera imagery on #000000 while keeping "
                    "smoothed hand skeletons active."
                ),
                shortcut="D",
            )
        )
        self.dark_studio_btn.setProperty("iconName", "dark_studio")
        self.dark_studio_btn.setStyleSheet("padding: 4px 10px; font-size: 12px; font-weight: 600;")
        self.dark_studio_btn.clicked.connect(self.dark_studio_toggled.emit)
        layout.addWidget(self.dark_studio_btn)

        layout.addWidget(self._divider())

        self.undo_btn = self._action_btn(
            "btn_undo",
            "undo",
            format_tooltip(
                "Undo", "Revert the previous drawing or manipulation action.", shortcut="Ctrl+Z"
            ),
            self.undo_requested.emit,
        )
        self.redo_btn = self._action_btn(
            "btn_redo",
            "redo",
            format_tooltip("Redo", "Re-apply the last undone studio action.", shortcut="Ctrl+Y"),
            self.redo_requested.emit,
        )
        self.clear_btn = self._action_btn(
            "btn_clear",
            "clear",
            format_tooltip(
                "Clear Canvas",
                "Remove all strokes and shapes cleanly (undoable via Ctrl+Z).",
            ),
            self.clear_requested.emit,
        )
        self.export_btn = self._action_btn(
            "btn_export",
            "save",
            format_tooltip(
                "Export PNG Snapshot", "Save the current artwork to Pictures.", shortcut="Ctrl+S"
            ),
            self.export_requested.emit,
        )
        self.panel_btn = self._action_btn(
            "btn_side_panel",
            "panel",
            format_tooltip(
                "Toggle Studio Inspector",
                "Expand or collapse the right-hand controls and settings sidebar.",
                shortcut="Ctrl+/",
            ),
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
            self.brush_3d_btn,
            self.mirror_btn,
            self.cam_mode_btn,
            self.dark_studio_btn,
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
            format_tooltip(
                f"Camera Mode: {mode.value.replace('_', ' ').title()}",
                "Click to cycle to the next real-time visual camera filter.",
                shortcut="M",
            )
        )

    def set_dark_studio_active(self, active: bool) -> None:
        self.dark_studio_btn.blockSignals(True)
        self.dark_studio_btn.setChecked(active)
        self.dark_studio_btn.blockSignals(False)
        if active:
            self.dark_studio_btn.setToolTip(
                format_tooltip(
                    "Dark Tracking Studio ACTIVE",
                    "Raw camera feed hidden. Click to restore normal camera mode.",
                    shortcut="D",
                )
            )
        else:
            self.dark_studio_btn.setToolTip(
                format_tooltip(
                    "Dark Tracking Studio",
                    (
                        "Hide raw camera imagery on #000000 while keeping "
                        "smoothed hand skeletons active."
                    ),
                    shortcut="D",
                )
            )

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
            activate=lambda b=child: (
                b.click() if isinstance(b, QtWidgets.QAbstractButton) else None
            ),
            widget=child,
        )

    def handle_gesture_point(self, local_pos: QtCore.QPoint, is_press: bool) -> bool:
        if not self.isVisible() or not self.rect().contains(local_pos):
            return False
        trigger_widget_at_point(self, local_pos, is_press)
        return True
