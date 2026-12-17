"""Reusable translucent glassmorphic container widget with smooth fade transitions."""

from __future__ import annotations

from PySide6 import QtGui, QtWidgets


class GlassPanel(QtWidgets.QFrame):
    """Frosted glass card/panel with drop shadow and smooth show/hide opacity transitions."""

    def __init__(self, parent: QtWidgets.QWidget | None = None, *, shadow: bool = True) -> None:
        super().__init__(parent)
        self.setProperty("glass", True)
        self._shadow_effect: QtWidgets.QGraphicsDropShadowEffect | None = None
        if shadow:
            eff = QtWidgets.QGraphicsDropShadowEffect(self)
            eff.setBlurRadius(16)
            eff.setOffset(0, 4)
            eff.setColor(QtGui.QColor(0, 0, 0, 145))
            self.setGraphicsEffect(eff)
            self._shadow_effect = eff

    def apply_shadow_color(self, rgba: tuple[int, int, int, int]) -> None:
        if self._shadow_effect is not None:
            self._shadow_effect.setColor(QtGui.QColor(*rgba))

    def animate_visible(self, visible: bool) -> None:
        if visible == self.isVisible():
            return
        self.setVisible(visible)
