"""Floating Glassmorphism Advanced Color Studio with circular HSV wheel and gesture support."""

from __future__ import annotations

import math

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from kaido_studio.colors.manager import (
    ColorManager,
    hs_to_wheel_offset,
    wheel_offset_to_hs,
)
from kaido_studio.core.models import RGBAColor
from kaido_studio.ui.widgets.gesture_ui_bridge import (
    UIHoverHit,
    find_interactive_child,
    trigger_widget_at_point,
    widget_target_identity,
)
from kaido_studio.ui.widgets.glass_panel import GlassPanel
from kaido_studio.ui.widgets.inspector_sections import format_tooltip


class CircularColorWheel(QtWidgets.QWidget):
    """Anti-aliased circular HSV color wheel with live center color preview."""

    color_picked = QtCore.Signal(float, float)  # (hue 0..1, saturation 0..1)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(172, 172)
        self.setMaximumSize(188, 188)
        self._hue: float = 0.55
        self._saturation: float = 0.8
        self._value: float = 1.0
        self._preview_color: RGBAColor = RGBAColor(56, 189, 248, 255)
        self._opacity: float = 1.0
        self._wheel_img: QtGui.QImage | None = None
        self._cached_dim: int = 0
        self._cached_val: float = -1.0
        self._dragging: bool = False
        self._hover_hs: tuple[float, float] | None = None

    def set_state(
        self,
        hue: float,
        saturation: float,
        value: float,
        preview_color: RGBAColor,
        opacity: float,
    ) -> None:
        self._hue = hue % 1.0
        self._saturation = max(0.0, min(1.0, saturation))
        self._value = max(0.05, min(1.0, value))
        self._preview_color = preview_color
        self._opacity = max(0.05, min(1.0, opacity))
        self.update()

    def _ensure_wheel_image(self, dim: int) -> QtGui.QImage:
        if (
            self._wheel_img is not None
            and self._cached_dim == dim
            and abs(self._cached_val - self._value) < 0.01
        ):
            return self._wheel_img

        # Vectorized polar HSV wheel generation (~2ms)
        ys, xs = np.mgrid[0:dim, 0:dim].astype(np.float32)
        c = (dim - 1) * 0.5
        dx = xs - c
        dy = ys - c
        outer_r = dim * 0.46
        inner_r = dim * 0.165
        dist = np.hypot(dx, dy)

        angle = np.arctan2(dy, dx)
        hue = (angle / (2.0 * np.pi)) % 1.0
        # Map saturation smoothly across the ring [inner_r .. outer_r]
        sat = np.clip((dist - inner_r) / max(1.0, outer_r - inner_r), 0.0, 1.0)

        # Convert HSV -> RGB vectorized
        h6 = hue * 6.0
        sector = np.floor(h6).astype(np.int32) % 6
        f = h6 - np.floor(h6)
        v = np.full_like(sat, self._value, dtype=np.float32)
        p = v * (1.0 - sat)
        q = v * (1.0 - f * sat)
        t = v * (1.0 - (1.0 - f) * sat)

        r = np.empty_like(v)
        g = np.empty_like(v)
        b = np.empty_like(v)

        masks = [sector == i for i in range(6)]
        r_vals = (v, q, p, p, t, v)
        g_vals = (t, v, v, q, p, p)
        b_vals = (p, p, t, v, v, q)
        for m, rv, gv, bv in zip(masks, r_vals, g_vals, b_vals, strict=False):
            r[m] = rv[m]
            g[m] = gv[m]
            b[m] = bv[m]

        # Anti-aliased outer edge & inner ring cutout
        alpha = np.clip((outer_r + 1.0 - dist) * 255.0, 0.0, 255.0)
        inner_mask = np.clip((dist - inner_r + 1.0), 0.0, 1.0)
        alpha = (alpha * inner_mask).astype(np.uint8)

        rgba = np.dstack(
            [
                np.clip(r * 255.0, 0, 255).astype(np.uint8),
                np.clip(g * 255.0, 0, 255).astype(np.uint8),
                np.clip(b * 255.0, 0, 255).astype(np.uint8),
                alpha,
            ]
        )
        img = QtGui.QImage(rgba.data, dim, dim, dim * 4, QtGui.QImage.Format.Format_RGBA8888).copy()
        self._wheel_img = img
        self._cached_dim = dim
        self._cached_val = self._value
        return img

    def pick_at(self, pos: QtCore.QPointF) -> bool:
        dim = min(self.width(), self.height())
        cx = self.width() * 0.5
        cy = self.height() * 0.5
        outer_r = dim * 0.46
        inner_r = dim * 0.165
        dx = pos.x() - cx
        dy = pos.y() - cy
        dist = math.hypot(dx, dy)
        if dist < inner_r * 0.9 or dist > outer_r * 1.04:
            return False
        hs = wheel_offset_to_hs(dx, dy, outer_r)
        if hs is None:
            return False
        hue = hs[0]
        sat = max(0.0, min(1.0, (dist - inner_r) / max(1.0, outer_r - inner_r)))
        self._hue = hue
        self._saturation = sat
        self.color_picked.emit(hue, sat)
        self.update()
        return True

    def preview_at(self, pos: QtCore.QPointF) -> tuple[float, float, RGBAColor] | None:
        """Compute hovered wheel `(hue, sat, color)` without mutating active brush color."""
        dim = min(self.width(), self.height())
        cx = self.width() * 0.5
        cy = self.height() * 0.5
        outer_r = dim * 0.46
        inner_r = dim * 0.165
        dx = pos.x() - cx
        dy = pos.y() - cy
        dist = math.hypot(dx, dy)
        if dist < inner_r * 0.9 or dist > outer_r * 1.04:
            self.clear_hover()
            return None
        hs = wheel_offset_to_hs(dx, dy, outer_r)
        if hs is None:
            self.clear_hover()
            return None
        hue = hs[0]
        sat = max(0.0, min(1.0, (dist - inner_r) / max(1.0, outer_r - inner_r)))
        self._hover_hs = (hue, sat)
        self.update()
        col = QtGui.QColor.fromHsvF(hue % 1.0, sat, self._value)
        return hue, sat, RGBAColor(col.red(), col.green(), col.blue(), 255)

    def clear_hover(self) -> None:
        if self._hover_hs is not None:
            self._hover_hs = None
            self.update()

    def apply_hs(self, hue: float, sat: float) -> None:
        self._hue = hue % 1.0
        self._saturation = max(0.0, min(1.0, sat))
        self.color_picked.emit(self._hue, self._saturation)
        self.update()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton and self.pick_at(event.position()):
            self._dragging = True
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._dragging:
            self.pick_at(event.position())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        self._dragging = False
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        dim = min(self.width(), self.height())
        x0 = int((self.width() - dim) * 0.5)
        y0 = int((self.height() - dim) * 0.5)

        img = self._ensure_wheel_image(max(64, dim))
        painter.drawImage(QtCore.QRect(x0, y0, dim, dim), img)

        cx = self.width() * 0.5
        cy = self.height() * 0.5
        outer_r = dim * 0.46
        inner_r = dim * 0.165

        # Center preview circle with frosted halo
        preview_r = inner_r * 0.88
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 190), 2.0))
        qcol = QtGui.QColor(
            self._preview_color.r,
            self._preview_color.g,
            self._preview_color.b,
            int(round(255 * self._opacity)),
        )
        painter.setBrush(QtGui.QBrush(qcol))
        painter.drawEllipse(QtCore.QPointF(cx, cy), preview_r, preview_r)

        # Selection indicator dot inside the color ring
        ring_r = inner_r + self._saturation * (outer_r - inner_r)
        ox, oy = hs_to_wheel_offset(self._hue, 1.0, ring_r)
        dot_pt = QtCore.QPointF(cx + ox, cy + oy)
        painter.setPen(QtGui.QPen(QtGui.QColor(15, 23, 42, 220), 3.0))
        painter.setBrush(QtGui.QBrush(QtGui.QColor(255, 255, 255, 240)))
        painter.drawEllipse(dot_pt, 6.5, 6.5)
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255), 1.5))
        painter.drawEllipse(dot_pt, 6.5, 6.5)

        if self._hover_hs is not None:
            h_hue, h_sat = self._hover_hs
            h_ring = inner_r + h_sat * (outer_r - inner_r)
            hx, hy = hs_to_wheel_offset(h_hue, 1.0, h_ring)
            hov_pt = QtCore.QPointF(cx + hx, cy + hy)
            painter.setPen(QtGui.QPen(QtGui.QColor(56, 189, 248, 245), 2.5))
            painter.setBrush(QtGui.QBrush(QtGui.QColor(56, 189, 248, 85)))
            painter.drawEllipse(hov_pt, 9.0, 9.0)


class _SwatchButton(QtWidgets.QPushButton):
    """Compact rounded swatch button supporting active outline and optional removal."""

    def __init__(
        self, color: RGBAColor, size: int = 24, parent: QtWidgets.QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.color = color
        self.setFixedSize(size, size)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.setToolTip(color.to_hex())
        self.set_selected(False)

    def set_selected(self, selected: bool) -> None:
        border = "2px solid #FFFFFF" if selected else "1px solid rgba(255,255,255,95)"
        self.setStyleSheet(
            f"QPushButton {{ background-color: {self.color.to_hex()}; "
            f"border: {border}; border-radius: {self.width() // 2}px; padding: 0px; }}"
            f"QPushButton:hover, QPushButton[handHover='true'] {{ border: 2.5px solid #38BDF8; }}"
        )


class FloatingColorStudio(GlassPanel):
    """Floating glass Color Studio panel with wheel, RGB sliders, presets & favorites."""

    color_changed = QtCore.Signal()
    apply_to_selected_requested = QtCore.Signal()
    close_requested = QtCore.Signal()

    def __init__(
        self, color_manager: ColorManager, parent: QtWidgets.QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setObjectName("FloatingColorStudio")
        self.colors = color_manager
        self._updating_ui = False
        self.setFixedWidth(310)
        self._build_ui()
        self.sync_from_manager()

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 12)
        layout.setSpacing(8)

        # Header
        header = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("Color Studio")
        title.setStyleSheet("font-size: 14px; font-weight: 700;")
        self.hex_label = QtWidgets.QLabel("#38BDF8")
        self.hex_label.setProperty("role", "muted")
        self.hex_label.setStyleSheet("font-family: Consolas, monospace; font-weight: 700;")
        self.close_btn = QtWidgets.QPushButton("✕")
        self.close_btn.setFixedSize(26, 26)
        self.close_btn.setStyleSheet("padding: 0px; font-size: 12px;")
        self.close_btn.clicked.connect(self.close_requested.emit)
        header.addWidget(title)
        header.addStretch()
        header.addWidget(self.hex_label)
        header.addWidget(self.close_btn)
        layout.addLayout(header)

        # Circular color wheel centered
        wheel_row = QtWidgets.QHBoxLayout()
        wheel_row.addStretch()
        self.wheel = CircularColorWheel()
        self.wheel.setToolTip(
            format_tooltip(
                "Circular HSV Color Wheel",
                "Hover or pinch any ring hue to pick active brush & shape color.",
                gesture="2 Fingers Dwell / Pinch",
            )
        )
        self.wheel.color_picked.connect(self._on_wheel_picked)
        wheel_row.addWidget(self.wheel)
        wheel_row.addStretch()
        layout.addLayout(wheel_row)

        # Brightness (Value) + Opacity + Brush Size sliders
        self.val_slider, self.val_val = self._make_slider_row(
            layout, "Brightness", 10, 100, int(round(self.colors.value * 100)), "%"
        )
        self.val_slider.valueChanged.connect(self._on_val_changed)

        self.opacity_slider, self.opacity_val = self._make_slider_row(
            layout, "Opacity", 5, 100, int(round(self.colors.opacity * 100)), "%"
        )
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)

        self.brush_slider, self.brush_val = self._make_slider_row(
            layout, "Brush Size", 1, 60, self.colors.brush_size, "px"
        )
        self.brush_slider.valueChanged.connect(self._on_brush_changed)

        # RGB Sliders
        rgb_lbl = QtWidgets.QLabel("RGB MIXER")
        rgb_lbl.setProperty("role", "sectionTitle")
        layout.addWidget(rgb_lbl)

        self.r_slider, self.r_val = self._make_slider_row(
            layout, "R", 0, 255, self.colors.active_color.r, ""
        )
        self.g_slider, self.g_val = self._make_slider_row(
            layout, "G", 0, 255, self.colors.active_color.g, ""
        )
        self.b_slider, self.b_val = self._make_slider_row(
            layout, "B", 0, 255, self.colors.active_color.b, ""
        )
        for s in (self.r_slider, self.g_slider, self.b_slider):
            s.valueChanged.connect(self._on_rgb_changed)

        # Presets Grid
        presets_lbl = QtWidgets.QLabel("PRESET PALETTE")
        presets_lbl.setProperty("role", "sectionTitle")
        layout.addWidget(presets_lbl)
        self.presets_grid = QtWidgets.QGridLayout()
        self.presets_grid.setSpacing(6)
        self._preset_buttons: list[_SwatchButton] = []
        for idx, col in enumerate(self.colors.presets):
            btn = _SwatchButton(col, size=24)
            btn.clicked.connect(lambda _=False, c=col: self._select_swatch(c))
            self._preset_buttons.append(btn)
            self.presets_grid.addWidget(btn, idx // 8, idx % 8)
        layout.addLayout(self.presets_grid)

        # Favorites Row + Custom Pin / Picker
        fav_hdr = QtWidgets.QHBoxLayout()
        fav_lbl = QtWidgets.QLabel("FAVORITES")
        fav_lbl.setProperty("role", "sectionTitle")
        self.pin_fav_btn = QtWidgets.QPushButton("+ Pin")
        self.pin_fav_btn.setFixedHeight(24)
        self.pin_fav_btn.clicked.connect(self._on_pin_favorite)
        self.custom_pick_btn = QtWidgets.QPushButton("Custom...")
        self.custom_pick_btn.setFixedHeight(24)
        self.custom_pick_btn.clicked.connect(self._on_custom_dialog)
        fav_hdr.addWidget(fav_lbl)
        fav_hdr.addStretch()
        fav_hdr.addWidget(self.pin_fav_btn)
        fav_hdr.addWidget(self.custom_pick_btn)
        layout.addLayout(fav_hdr)

        self.favorites_row = QtWidgets.QHBoxLayout()
        self.favorites_row.setSpacing(6)
        layout.addLayout(self.favorites_row)
        self._favorite_buttons: list[_SwatchButton] = []
        self._rebuild_favorites()

        # Quick Apply to Selected Shape
        self.apply_sel_btn = QtWidgets.QPushButton("Apply Color to Selected Shape")
        self.apply_sel_btn.setProperty("variant", "primary")
        self.apply_sel_btn.setToolTip(
            format_tooltip(
                "Apply Color to Selected Object",
                "Recolor the currently highlighted canvas shape or stroke.",
            )
        )
        self.apply_sel_btn.clicked.connect(self.apply_to_selected_requested.emit)
        layout.addWidget(self.apply_sel_btn)

    def _make_slider_row(
        self,
        parent_layout: QtWidgets.QVBoxLayout,
        label_text: str,
        minimum: int,
        maximum: int,
        initial: int,
        suffix: str,
    ) -> tuple[QtWidgets.QSlider, QtWidgets.QLabel]:
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(8)
        lbl = QtWidgets.QLabel(label_text)
        lbl.setFixedWidth(68 if len(label_text) > 2 else 16)
        slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setValue(initial)
        val_lbl = QtWidgets.QLabel(f"{initial}{suffix}")
        val_lbl.setFixedWidth(40)
        val_lbl.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
        )
        row.addWidget(lbl)
        row.addWidget(slider, 1)
        row.addWidget(val_lbl)
        parent_layout.addLayout(row)
        return slider, val_lbl

    def _rebuild_favorites(self) -> None:
        while self.favorites_row.count():
            item = self.favorites_row.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._favorite_buttons.clear()
        for col in self.colors.favorites[:8]:
            btn = _SwatchButton(col, size=24)
            btn.clicked.connect(lambda _=False, c=col: self._select_swatch(c))
            self._favorite_buttons.append(btn)
            self.favorites_row.addWidget(btn)
        self.favorites_row.addStretch()

    def _select_swatch(self, col: RGBAColor) -> None:
        self.colors.set_color(col)
        self.sync_from_manager()
        self.color_changed.emit()

    def _on_wheel_picked(self, hue: float, sat: float) -> None:
        if self._updating_ui:
            return
        self.colors.set_hsv(hue, sat, self.colors.value)
        self.sync_from_manager()
        self.color_changed.emit()

    def _on_val_changed(self, value: int) -> None:
        if self._updating_ui:
            return
        self.colors.set_hsv(self.colors.hue, self.colors.saturation, value / 100.0)
        self.sync_from_manager()
        self.color_changed.emit()

    def _on_opacity_changed(self, value: int) -> None:
        if self._updating_ui:
            return
        self.colors.set_opacity(value / 100.0)
        self.sync_from_manager()
        self.color_changed.emit()

    def _on_brush_changed(self, value: int) -> None:
        if self._updating_ui:
            return
        self.colors.set_brush_size(value)
        self.brush_val.setText(f"{value}px")
        self.color_changed.emit()

    def _on_rgb_changed(self, _value: int) -> None:
        if self._updating_ui:
            return
        self.colors.set_rgb(
            self.r_slider.value(),
            self.g_slider.value(),
            self.b_slider.value(),
        )
        self.sync_from_manager()
        self.color_changed.emit()

    def _on_pin_favorite(self) -> None:
        if self.colors.add_favorite():
            self._rebuild_favorites()
            self.sync_from_manager()

    def _on_custom_dialog(self) -> None:
        c = self.colors.active_color
        chosen = QtWidgets.QColorDialog.getColor(
            QtGui.QColor(c.r, c.g, c.b),
            self,
            "Select Custom Studio Color",
        )
        if chosen.isValid():
            rgba = RGBAColor(chosen.red(), chosen.green(), chosen.blue(), 255)
            self.colors.set_color(rgba)
            self.colors.add_custom_color(rgba)
            self.sync_from_manager()
            self.color_changed.emit()

    def sync_from_manager(self) -> None:
        self._updating_ui = True
        try:
            c = self.colors.active_color
            self.hex_label.setText(c.to_hex())
            self.wheel.set_state(
                self.colors.hue,
                self.colors.saturation,
                self.colors.value,
                c,
                self.colors.opacity,
            )
            self.val_slider.setValue(int(round(self.colors.value * 100)))
            self.val_val.setText(f"{int(round(self.colors.value * 100))}%")
            self.opacity_slider.setValue(int(round(self.colors.opacity * 100)))
            self.opacity_val.setText(f"{int(round(self.colors.opacity * 100))}%")
            self.brush_slider.setValue(self.colors.brush_size)
            self.brush_val.setText(f"{self.colors.brush_size}px")
            self.r_slider.setValue(c.r)
            self.r_val.setText(str(c.r))
            self.g_slider.setValue(c.g)
            self.g_val.setText(str(c.g))
            self.b_slider.setValue(c.b)
            self.b_val.setText(str(c.b))

            active_hex = c.to_hex()
            for btn in self._preset_buttons + self._favorite_buttons:
                btn.set_selected(btn.color.to_hex() == active_hex)
        finally:
            self._updating_ui = False

    def handle_gesture_hover(self, local_pos: QtCore.QPoint) -> UIHoverHit | None:
        """Detect hovered wheel sector, swatch, slider, or action button under hand cursor."""
        if not self.isVisible() or not self.rect().contains(local_pos):
            self.wheel.clear_hover()
            return None

        wheel_pt = self.wheel.mapFrom(self, local_pos)
        if self.wheel.rect().contains(wheel_pt):
            preview = self.wheel.preview_at(QtCore.QPointF(wheel_pt))
            if preview is not None:
                hue, sat, rgba = preview
                h_bucket = int(round((hue % 1.0) * 36.0)) % 36
                s_bucket = int(round(sat * 5.0))
                hex_c = rgba.to_hex()
                return UIHoverHit(
                    target_key=f"wheel:{h_bucket}:{s_bucket}",
                    label=f"Pick {hex_c}",
                    activate=lambda hh=hue, ss=sat: self.wheel.apply_hs(hh, ss),
                )
        else:
            self.wheel.clear_hover()

        child = find_interactive_child(self, local_pos)
        if child is not None:
            t_key, lbl = widget_target_identity(child)
            return UIHoverHit(
                target_key=t_key,
                label=lbl,
                activate=lambda p=QtCore.QPoint(local_pos): self.handle_gesture_point(p, True),
                widget=child,
            )
        return None

    def handle_gesture_point(self, local_pos: QtCore.QPoint, is_press: bool) -> bool:
        """Allow hand pinch gestures to pick colors on the wheel, swatches, or sliders."""
        if not self.isVisible() or not self.rect().contains(local_pos):
            return False

        wheel_pt = self.wheel.mapFrom(self, local_pos)
        if self.wheel.rect().contains(wheel_pt):
            if self.wheel.pick_at(QtCore.QPointF(wheel_pt)):
                return True

        trigger_widget_at_point(self, local_pos, is_press)
        return True
