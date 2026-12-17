"""Reusable Glassmorphism inspector widgets: tooltips, frosted dropdowns, safe sliders & cards."""

from __future__ import annotations

import html

from PySide6 import QtCore, QtGui, QtWidgets

from kaido_studio.ui.icons import make_icon


def format_tooltip(
    title: str,
    explanation: str,
    *,
    shortcut: str | None = None,
    gesture: str | None = None,
) -> str:
    """Format a structured, readable glass tooltip explaining tool, shortcut & gesture."""
    parts = [
        "<div style='min-width:190px; max-width:270px;'>",
        f"<div style='font-weight:700; font-size:12px; color:#38BDF8; margin-bottom:2px;'>"
        f"{html.escape(title)}</div>",
        f"<div style='font-size:11px; line-height:1.35;'>{html.escape(explanation)}</div>",
    ]
    meta: list[str] = []
    if shortcut:
        meta.append(f"<b>Key:</b> {html.escape(shortcut)}")
    if gesture:
        meta.append(f"<b>Gesture:</b> {html.escape(gesture)}")
    if meta:
        parts.append(
            "<div style='font-size:10px; opacity:0.85; margin-top:4px; "
            "border-top:1px solid rgba(148,163,184,70); padding-top:3px;'>"
            + " &nbsp;•&nbsp; ".join(meta)
            + "</div>"
        )
    parts.append("</div>")
    return "".join(parts)


class NoWheelSlider(QtWidgets.QSlider):
    """QSlider that ignores accidental scroll-wheel events when scrolling inspector panels."""

    def __init__(
        self,
        orientation: QtCore.Qt.Orientation = QtCore.Qt.Orientation.Horizontal,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(orientation, parent)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class _PopupBackdropFilter(QtCore.QObject):
    """Paints an anti-aliased opaque-frosted glass frame behind QComboBoxPrivateContainer."""

    def __init__(self, combo: GlassComboBox) -> None:
        super().__init__(combo)
        self._combo = combo

    def eventFilter(self, obj: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if event.type() == QtCore.QEvent.Type.Paint and isinstance(obj, QtWidgets.QWidget):
            painter = QtGui.QPainter(obj)
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
            rect = QtCore.QRectF(obj.rect()).adjusted(1.0, 1.0, -1.0, -1.0)
            path = QtGui.QPainterPath()
            path.addRoundedRect(rect, 11.0, 11.0)
            painter.fillPath(path, self._combo._popup_fill)
            painter.setPen(QtGui.QPen(self._combo._popup_border, 1.3))
            painter.drawPath(path)
            # Top frosted specular highlight
            rim_pen = QtGui.QPen(self._combo._popup_rim, 1.0)
            painter.setPen(rim_pen)
            painter.drawLine(
                QtCore.QPointF(rect.left() + 10.0, rect.top() + 0.5),
                QtCore.QPointF(rect.right() - 10.0, rect.top() + 0.5),
            )
            painter.end()
            return True
        return super().eventFilter(obj, event)


class GlassComboBox(QtWidgets.QComboBox):
    """High-contrast frosted glassmorphic dropdown protected from stray scroll-wheel edits."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._chevron_color = QtGui.QColor("#CBD5E1")
        self._popup_fill = QtGui.QColor(15, 22, 38, 248)
        self._popup_border = QtGui.QColor(56, 189, 248, 175)
        self._popup_rim = QtGui.QColor(255, 255, 255, 55)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)

        view = QtWidgets.QListView(self)
        view.setUniformItemSizes(True)
        view.setSpacing(2)
        view.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        view.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        view.viewport().setAutoFillBackground(False)
        self.setMaxVisibleItems(10)
        self.setView(view)
        self._popup_filter = _PopupBackdropFilter(self)
        self._configure_popup_window()

    def _configure_popup_window(self) -> None:
        popup = self.view().window()
        if popup is not None:
            popup.setWindowFlags(
                QtCore.Qt.WindowType.Popup
                | QtCore.Qt.WindowType.FramelessWindowHint
                | QtCore.Qt.WindowType.NoDropShadowWindowHint
            )
            popup.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
            if popup.layout() is not None:
                popup.layout().setContentsMargins(4, 4, 4, 4)
            popup.installEventFilter(self._popup_filter)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        # Never mutate combo selections when user scrolls past them in an Inspector QScrollArea
        if self.view().isVisible():
            super().wheelEvent(event)
        else:
            event.ignore()

    def showPopup(self) -> None:
        self._configure_popup_window()
        fits_all = self.count() <= self.maxVisibleItems()
        self.view().setVerticalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
            if fits_all
            else QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        super().showPopup()
        popup = self.view().window()
        if popup is not None:
            row_h = 38
            vis_count = min(self.maxVisibleItems(), max(1, self.count()))
            desired_h = vis_count * row_h + 16 if fits_all else popup.height()
            popup.resize(
                max(popup.width(), self.width() + 28),
                max(popup.height(), desired_h),
            )

    def set_icon_color(self, hex_color: str) -> None:
        self._chevron_color = QtGui.QColor(hex_color)
        self.update()

    def set_popup_palette(
        self,
        *,
        is_dark: bool,
        accent_hex: str,
        is_neon: bool = False,
    ) -> None:
        acc = QtGui.QColor(accent_hex)
        if not is_dark:
            self._popup_fill = QtGui.QColor(246, 249, 255, 250)
            self._popup_border = QtGui.QColor(acc.red(), acc.green(), acc.blue(), 190)
            self._popup_rim = QtGui.QColor(255, 255, 255, 235)
        elif is_neon:
            self._popup_fill = QtGui.QColor(18, 14, 42, 248)
            self._popup_border = QtGui.QColor(acc.red(), acc.green(), acc.blue(), 195)
            self._popup_rim = QtGui.QColor(255, 255, 255, 75)
        else:
            self._popup_fill = QtGui.QColor(15, 22, 38, 248)
            self._popup_border = QtGui.QColor(acc.red(), acc.green(), acc.blue(), 175)
            self._popup_rim = QtGui.QColor(255, 255, 255, 58)
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        super().paintEvent(event)
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        cx = self.width() - 14.0
        cy = self.height() * 0.5
        pen = QtGui.QPen(self._chevron_color, 1.7)
        pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(QtCore.Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        path = QtGui.QPainterPath()
        path.moveTo(cx - 4.0, cy - 1.8)
        path.lineTo(cx, cy + 2.2)
        path.lineTo(cx + 4.0, cy - 1.8)
        painter.drawPath(path)


class CollapsibleCard(QtWidgets.QFrame):
    """Compact glass card with icon header and expandable content container."""

    def __init__(
        self,
        title: str,
        *,
        icon_name: str = "sliders",
        collapsible: bool = True,
        expanded: bool = True,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("glassCard", True)
        clean_title = title.replace("&", "+")
        self._title = clean_title
        self._icon_name = icon_name
        self._collapsible = collapsible
        self._expanded = expanded
        self._icon_color = "#CBD5E1"

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(11, 10, 11, 11)
        root.setSpacing(7)

        hdr_row = QtWidgets.QHBoxLayout()
        hdr_row.setContentsMargins(0, 0, 0, 0)
        hdr_row.setSpacing(6)

        self._icon_lbl = QtWidgets.QLabel()
        self._icon_lbl.setFixedSize(16, 16)
        hdr_row.addWidget(self._icon_lbl)

        self.header_btn = QtWidgets.QPushButton(clean_title.upper())
        self.header_btn.setProperty("cardHeader", True)
        self.header_btn.setCursor(
            QtCore.Qt.CursorShape.PointingHandCursor
            if collapsible
            else QtCore.Qt.CursorShape.ArrowCursor
        )
        hdr_row.addWidget(self.header_btn, 1)

        self._chevron_lbl = QtWidgets.QLabel()
        self._chevron_lbl.setFixedSize(14, 14)
        self._chevron_lbl.setVisible(collapsible)
        hdr_row.addWidget(self._chevron_lbl)
        root.addLayout(hdr_row)

        self.body = QtWidgets.QWidget()
        self.body.setObjectName("CardBody")
        self.body_layout = QtWidgets.QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0, 2, 0, 0)
        self.body_layout.setSpacing(7)
        root.addWidget(self.body)

        if collapsible:
            self.header_btn.clicked.connect(self.toggle_expanded)
        self.set_expanded(expanded)
        self.apply_icon_color(self._icon_color)

    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = bool(expanded) if self._collapsible else True
        self.body.setVisible(self._expanded)
        self.apply_icon_color(self._icon_color)

    def toggle_expanded(self) -> None:
        if self._collapsible:
            self.set_expanded(not self._expanded)

    def apply_icon_color(self, hex_color: str) -> None:
        self._icon_color = hex_color
        self._icon_lbl.setPixmap(make_icon(self._icon_name, hex_color, 15).pixmap(15, 15))
        chev_name = "chevron_down" if self._expanded else "chevron_right"
        self._chevron_lbl.setPixmap(make_icon(chev_name, hex_color, 14).pixmap(14, 14))
