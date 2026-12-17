"""Shared PySide6 hand-cursor hover, hit-testing, and pinch/dwell dispatch helpers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PySide6 import QtCore, QtGui, QtWidgets


@dataclass(slots=True)
class UIHoverHit:
    """Result of hit-testing a floating UI panel under the hand cursor."""

    target_key: str
    label: str
    activate: Callable[[], None]
    widget: QtWidgets.QWidget | None = None
    allow_repeat: bool = False


def set_widget_hand_hover(widget: QtWidgets.QWidget | None, hovered: bool) -> None:
    """Update `[handHover="true"]` style property only when its value actually changes."""
    if widget is None:
        return
    prev = bool(widget.property("handHover"))
    flag = bool(hovered)
    if prev == flag:
        return
    widget.setProperty("handHover", flag)
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    widget.update()


def find_interactive_child(
    root: QtWidgets.QWidget, local_pos: QtCore.QPoint
) -> QtWidgets.QWidget | None:
    """Return deepest enabled interactive button, checkbox, or slider under `local_pos`."""
    child = root.childAt(local_pos)
    while child is not None and child is not root:
        if (
            isinstance(child, (QtWidgets.QAbstractButton, QtWidgets.QSlider))
            and child.isEnabled()
            and child.isVisible()
        ):
            return child
        child = child.parentWidget()
    return None


def widget_target_identity(widget: QtWidgets.QWidget) -> tuple[str, str]:
    """Build deterministic `(target_key, short_label)` for UI dwell and cursor HUD."""
    swatch_col = getattr(widget, "color", None)
    if swatch_col is not None and hasattr(swatch_col, "to_hex"):
        hex_c = swatch_col.to_hex()
        return f"swatch:{hex_c}", f"Color {hex_c}"

    obj_name = widget.objectName() or f"w_{id(widget)}"
    text = ""
    if isinstance(widget, QtWidgets.QAbstractButton):
        text = widget.text().strip()
        if not text:
            tip = widget.toolTip().strip()
            text = tip.split("—")[0].split("\n")[0].strip()
    elif isinstance(widget, QtWidgets.QSlider):
        text = "Adjust Slider"

    short = text[:24] if text else obj_name
    return f"ui:{obj_name}", short


def trigger_widget_at_point(
    panel: QtWidgets.QWidget,
    local_pos: QtCore.QPoint,
    is_press: bool,
) -> bool:
    """Activate clicked buttons or drag slider tracks smoothly via hand pinch or dwell."""
    target = find_interactive_child(panel, local_pos)
    if target is None:
        return False
    if isinstance(target, QtWidgets.QAbstractButton):
        if is_press:
            target.click()
        return True
    if isinstance(target, QtWidgets.QSlider):
        w_pos = target.mapFrom(panel, local_pos)
        span = max(1, target.width() - 8)
        ratio = max(0.0, min(1.0, (w_pos.x() - 4) / float(span)))
        val = int(round(target.minimum() + ratio * (target.maximum() - target.minimum())))
        target.setValue(val)
        return True
    return False


class HandCursorOverlay(QtWidgets.QWidget):
    """Non-blocking transparent overlay drawing the hand cursor above floating UI panels."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._pos: QtCore.QPoint | None = None
        self._label: str = ""
        self._dwell: float = 0.0
        self._accent = QtGui.QColor("#38BDF8")
        self.hide()

    def update_cursor(
        self,
        pos: QtCore.QPoint | None,
        label: str = "",
        dwell_progress: float = 0.0,
        *,
        is_secondary: bool = False,
    ) -> None:
        if pos is None:
            if not self.isHidden():
                self._pos = None
                self.hide()
            return
        self._pos = pos
        self._label = label
        self._dwell = max(0.0, min(1.0, float(dwell_progress)))
        self._accent = QtGui.QColor("#EC4899" if is_secondary else "#38BDF8")
        if self.isHidden():
            self.show()
        self.raise_()
        self.update()

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        if self._pos is None:
            return
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        px, py = self._pos.x(), self._pos.y()

        # Crisp crosshair & outer accent ring
        painter.setPen(QtGui.QPen(self._accent, 2.2))
        painter.setBrush(QtGui.QBrush(QtGui.QColor(15, 23, 42, 95)))
        painter.drawEllipse(QtCore.QPointF(px, py), 12.0, 12.0)
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 235), 1.6))
        painter.drawLine(px - 6, py, px + 6, py)
        painter.drawLine(px, py - 6, px, py + 6)

        if self._dwell > 0.02:
            rect = QtCore.QRectF(px - 17.0, py - 17.0, 34.0, 34.0)
            painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 240), 2.5))
            painter.drawArc(rect, 90 * 16, int(round(-360.0 * self._dwell * 16)))

        if self._label:
            font = painter.font()
            font.setPointSize(9)
            font.setBold(True)
            painter.setFont(font)
            fm = QtGui.QFontMetrics(font)
            tw = fm.horizontalAdvance(self._label)
            th = fm.height()
            bx = max(8, min(self.width() - tw - 24, px + 18))
            by = max(th + 12, min(self.height() - 12, py - 14))
            pill = QtCore.QRectF(bx - 8, by - th - 2, tw + 16, th + 8)
            painter.setPen(QtGui.QPen(self._accent, 1.2))
            painter.setBrush(QtGui.QBrush(QtGui.QColor(11, 17, 30, 225)))
            painter.drawRoundedRect(pill, 7.0, 7.0)
            painter.setPen(QtGui.QColor("#F8FAFC"))
            painter.drawText(QtCore.QPointF(bx, by + 1), self._label)
