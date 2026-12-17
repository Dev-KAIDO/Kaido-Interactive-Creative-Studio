"""Theme tokens and dynamic PySide6 QSS stylesheet generator."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from PySide6 import QtCore, QtGui

from kaido_studio.core.models import RGBAColor, ThemeMode

_CHECK_IMG_CACHE: dict[str, str] = {}


def _ensure_check_asset(is_dark_check: bool) -> str:
    """Create a tiny cached vector checkmark PNG so QCheckBox shows a real crisp tick."""
    key = "dark" if is_dark_check else "light"
    cached = _CHECK_IMG_CACHE.get(key)
    if cached and Path(cached).exists():
        return cached
    cache_dir = Path.home() / ".kaido_creative_studio" / "cache"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        cache_dir = Path(tempfile.gettempdir()) / "kaido_studio_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"check_{key}.png"
    pm = QtGui.QPixmap(16, 16)
    pm.fill(QtCore.Qt.GlobalColor.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
    col = QtGui.QColor("#07111E" if is_dark_check else "#FFFFFF")
    pen = QtGui.QPen(col, 2.2)
    pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(QtCore.Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.drawPolyline(
        [
            QtCore.QPointF(3.5, 8.2),
            QtCore.QPointF(6.8, 11.4),
            QtCore.QPointF(12.6, 4.6),
        ]
    )
    p.end()
    pm.save(str(out_path), "PNG")
    url_str = out_path.as_posix()
    _CHECK_IMG_CACHE[key] = url_str
    return url_str


@dataclass(frozen=True, slots=True)
class ThemeTokens:
    """Design tokens for a Kaido Studio Glassmorphism theme."""

    mode: ThemeMode
    name: str
    is_dark: bool
    window_bg: str
    workspace_bg: str
    glass_bg: str
    card_bg: str
    card_hover: str
    border_subtle: str
    border_bright: str
    text_primary: str
    text_secondary: str
    text_muted: str
    accent: str
    accent_hover: str
    accent_soft: str
    accent_text: str
    danger: str
    success: str
    warning: str
    shadow_rgba: tuple[int, int, int, int]
    icon_color: str
    popup_bg: str = "rgba(15, 22, 36, 240)"
    divider: str = "rgba(255, 255, 255, 22)"


def _rgba_str(r: int, g: int, b: int, a_float: float) -> str:
    a = max(0, min(255, int(round(a_float * 255))))
    return f"rgba({r}, {g}, {b}, {a})"


def get_theme_tokens(
    mode: ThemeMode,
    *,
    accent_hex: str | None = None,
    glass_opacity: float = 0.78,
) -> ThemeTokens:
    """Resolve theme tokens with optional custom accent color and glass translucency."""
    op = max(0.35, min(0.98, float(glass_opacity)))

    if mode == ThemeMode.LIGHT_GLASS:
        acc = RGBAColor.from_hex(accent_hex or "#0284C7")
        acc_hex = acc.to_hex()
        return ThemeTokens(
            mode=mode,
            name="Light Glass",
            is_dark=False,
            window_bg="#E8EEF6",
            workspace_bg="#DDE5F0",
            glass_bg=_rgba_str(248, 250, 253, min(0.96, op + 0.10)),
            card_bg=_rgba_str(255, 255, 255, 0.76),
            card_hover=_rgba_str(235, 242, 252, 0.94),
            border_subtle="rgba(15, 23, 42, 26)",
            border_bright="rgba(255, 255, 255, 210)",
            text_primary="#0F172A",
            text_secondary="#334155",
            text_muted="#64748B",
            accent=acc_hex,
            accent_hover=_rgba_str(acc.r, acc.g, acc.b, 0.85),
            accent_soft=_rgba_str(acc.r, acc.g, acc.b, 0.16),
            accent_text="#FFFFFF",
            danger="#DC2626",
            success="#16A34A",
            warning="#D97706",
            shadow_rgba=(15, 23, 42, 50),
            icon_color="#0F172A",
            popup_bg="rgba(246, 249, 255, 250)",
            divider="rgba(15, 23, 42, 24)",
        )

    if mode == ThemeMode.NEON_CYBER:
        acc = RGBAColor.from_hex(accent_hex or "#D946EF")
        acc_hex = acc.to_hex()
        return ThemeTokens(
            mode=mode,
            name="Neon Cyber",
            is_dark=True,
            window_bg="#070612",
            workspace_bg="#0B091D",
            glass_bg=_rgba_str(16, 13, 38, op),
            card_bg=_rgba_str(28, 23, 60, 0.72),
            card_hover=_rgba_str(44, 34, 92, 0.88),
            border_subtle=_rgba_str(acc.r, acc.g, acc.b, 0.30),
            border_bright="rgba(34, 211, 238, 120)",
            text_primary="#F8FAFC",
            text_secondary="#CBD5E1",
            text_muted="#94A3B8",
            accent=acc_hex,
            accent_hover=_rgba_str(acc.r, acc.g, acc.b, 0.85),
            accent_soft=_rgba_str(acc.r, acc.g, acc.b, 0.22),
            accent_text="#FFFFFF",
            danger="#FB7185",
            success="#34D399",
            warning="#FBBF24",
            shadow_rgba=(0, 0, 0, 160),
            icon_color="#F8FAFC",
            popup_bg="rgba(18, 14, 42, 248)",
            divider="rgba(217, 70, 239, 48)",
        )

    # Default: Dark Glass
    acc = RGBAColor.from_hex(accent_hex or "#38BDF8")
    acc_hex = acc.to_hex()
    return ThemeTokens(
        mode=ThemeMode.DARK_GLASS,
        name="Dark Glass",
        is_dark=True,
        window_bg="#0A0E17",
        workspace_bg="#0F1522",
        glass_bg=_rgba_str(15, 21, 35, max(0.62, op)),
        card_bg=_rgba_str(26, 35, 56, 0.82),
        card_hover=_rgba_str(40, 54, 84, 0.94),
        border_subtle="rgba(255, 255, 255, 32)",
        border_bright="rgba(255, 255, 255, 72)",
        text_primary="#F1F5F9",
        text_secondary="#CBD5E1",
        text_muted="#94A3B8",
        accent=acc_hex,
        accent_hover=_rgba_str(acc.r, acc.g, acc.b, 0.85),
        accent_soft=_rgba_str(acc.r, acc.g, acc.b, 0.22),
        accent_text="#07111E",
        danger="#F87171",
        success="#4ADE80",
        warning="#FBBF24",
        shadow_rgba=(0, 0, 0, 145),
        icon_color="#F1F5F9",
        popup_bg="rgba(15, 22, 38, 248)",
        divider="rgba(255, 255, 255, 26)",
    )


def build_application_qss(t: ThemeTokens) -> str:
    """Build cohesive PySide6 QSS stylesheet from active ThemeTokens."""
    acc = RGBAColor.from_hex(t.accent)
    # Bright cyan accents take a dark glyph; deeper tones use white
    dark_check = (0.299 * acc.r + 0.587 * acc.g + 0.114 * acc.b) > 155
    check_url = _ensure_check_asset(dark_check)
    disabled_bg = "rgba(15, 23, 42, 14)" if not t.is_dark else "rgba(255, 255, 255, 10)"
    disabled_fg = "rgba(15, 23, 42, 95)" if not t.is_dark else "rgba(148, 163, 184, 115)"
    disabled_bd = "rgba(15, 23, 42, 28)" if not t.is_dark else "rgba(255, 255, 255, 18)"
    chk_border = "rgba(15, 23, 42, 85)" if not t.is_dark else "rgba(255, 255, 255, 92)"
    chk_bg = "rgba(15, 23, 42, 14)" if not t.is_dark else "rgba(255, 255, 255, 14)"
    scroll_handle = "rgba(15, 23, 42, 65)" if not t.is_dark else "rgba(255, 255, 255, 72)"
    return f"""
    QMainWindow, QWidget#StudioRoot {{
        background-color: {t.window_bg};
        color: {t.text_primary};
        font-family: "Segoe UI Variable", "Segoe UI", "Inter", sans-serif;
        font-size: 13px;
    }}

    QWidget#InspectorScrollContent, QWidget#CardBody, QWidget#TransparentPage {{
        background: transparent;
        border: none;
    }}

    QFrame[glass="true"] {{
        background-color: {t.glass_bg};
        border: 1px solid {t.border_subtle};
        border-top-color: {t.border_bright};
        border-radius: 16px;
    }}

    QFrame[glassCard="true"] {{
        background-color: {t.card_bg};
        border: 1px solid {t.border_subtle};
        border-top-color: {t.border_bright};
        border-radius: 13px;
    }}

    QPushButton[cardHeader="true"] {{
        background-color: transparent;
        border: none;
        border-radius: 6px;
        padding: 3px 4px;
        text-align: left;
        color: {t.text_secondary};
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.7px;
    }}

    QPushButton[cardHeader="true"]:hover {{
        background-color: {t.accent_soft};
        color: {t.text_primary};
    }}

    QToolTip {{
        background-color: {t.popup_bg};
        color: {t.text_primary};
        border: 1px solid {t.accent};
        border-top-color: {t.border_bright};
        border-radius: 10px;
        padding: 8px 11px;
        font-size: 12px;
    }}

    QLabel {{
        color: {t.text_primary};
        background: transparent;
    }}

    QLabel[role="muted"] {{
        color: {t.text_muted};
        font-size: 11px;
    }}

    QLabel[role="sectionTitle"] {{
        color: {t.text_secondary};
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.8px;
        text-transform: uppercase;
    }}

    QPushButton {{
        background-color: {t.card_bg};
        color: {t.text_primary};
        border: 1px solid {t.border_subtle};
        border-top-color: {t.border_bright};
        border-radius: 10px;
        padding: 6px 12px;
        font-weight: 600;
    }}

    QPushButton:hover, QPushButton[handHover="true"] {{
        background-color: {t.card_hover};
        border: 1.5px solid {t.accent};
    }}

    QPushButton:pressed {{
        background-color: {t.accent_soft};
        padding-top: 7px;
        padding-bottom: 5px;
    }}

    QPushButton:checked, QPushButton[active="true"] {{
        background-color: {t.accent_soft};
        border: 1.5px solid {t.accent};
        color: {t.text_primary};
    }}

    QPushButton:disabled {{
        background-color: {disabled_bg};
        color: {disabled_fg};
        border: 1px solid {disabled_bd};
    }}

    QPushButton[variant="primary"],
    QScrollArea QPushButton[variant="primary"],
    QFrame[glassCard="true"] QPushButton[variant="primary"] {{
        background: qlineargradient(
            x1:0, y1:0, x2:0, y2:1,
            stop:0 {t.accent}, stop:1 {t.accent_hover}
        );
        color: {t.accent_text};
        border: 1px solid {t.accent};
        border-radius: 10px;
        font-weight: 700;
    }}

    QPushButton[variant="primary"]:hover,
    QScrollArea QPushButton[variant="primary"]:hover {{
        background: {t.accent};
        border: 1.5px solid {t.text_primary};
    }}

    QPushButton[variant="primary"]:pressed,
    QScrollArea QPushButton[variant="primary"]:pressed {{
        background: {t.accent_soft};
        color: {t.text_primary};
    }}

    QPushButton[variant="danger"],
    QScrollArea QPushButton[variant="danger"],
    QFrame[glassCard="true"] QPushButton[variant="danger"] {{
        background-color: rgba(239, 68, 68, 42);
        border: 1px solid {t.danger};
        color: {t.text_primary};
    }}

    QPushButton[variant="danger"]:hover {{
        background-color: rgba(239, 68, 68, 80);
    }}

    QPushButton[variant="danger"]:disabled {{
        background-color: {disabled_bg};
        border: 1px solid {disabled_bd};
        color: {disabled_fg};
    }}

    QToolButton {{
        background-color: transparent;
        color: {t.text_primary};
        border: 1px solid transparent;
        border-radius: 10px;
        padding: 6px;
    }}

    QToolButton:hover, QToolButton[handHover="true"] {{
        background-color: {t.card_hover};
        border: 1.5px solid {t.accent};
    }}

    QToolButton:checked {{
        background-color: {t.accent_soft};
        border: 1.5px solid {t.accent};
    }}

    QTabWidget::pane {{
        border: none;
        background: transparent;
    }}

    QTabBar::tab {{
        background: {t.card_bg};
        color: {t.text_secondary};
        border: 1px solid {t.border_subtle};
        border-radius: 9px;
        padding: 5px 4px;
        margin-right: 2px;
        font-size: 11px;
        font-weight: 600;
    }}

    QTabBar::tab:hover {{
        background: {t.card_hover};
        color: {t.text_primary};
    }}

    QTabBar::tab:selected {{
        background: {t.accent_soft};
        color: {t.text_primary};
        border: 1.5px solid {t.accent};
        font-weight: 700;
    }}

    QSlider::groove:horizontal {{
        height: 6px;
        background: {t.card_bg};
        border: 1px solid {t.border_subtle};
        border-radius: 3px;
    }}

    QSlider::sub-page:horizontal {{
        background: {t.accent};
        border-radius: 3px;
    }}

    QSlider::handle:horizontal {{
        background: {t.text_primary};
        border: 2px solid {t.accent};
        width: 14px;
        height: 14px;
        margin: -5px 0;
        border-radius: 8px;
    }}

    QSlider::handle:horizontal:hover {{
        background: {t.accent};
        border: 2px solid {t.text_primary};
    }}

    QComboBox {{
        background-color: {t.card_bg};
        color: {t.text_primary};
        border: 1px solid {t.border_subtle};
        border-top-color: {t.border_bright};
        border-radius: 9px;
        padding: 6px 28px 6px 11px;
        font-size: 12px;
        font-weight: 600;
        min-height: 18px;
    }}

    QComboBox:hover {{
        background-color: {t.card_hover};
        border-color: {t.accent};
    }}

    QComboBox:on {{
        background-color: {t.card_hover};
        border: 1.5px solid {t.accent};
    }}

    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: center right;
        width: 24px;
        border: none;
        background: transparent;
    }}

    QComboBox::down-arrow {{
        width: 0px;
        height: 0px;
        border: none;
    }}

    QComboBox QAbstractItemView {{
        background-color: transparent;
        color: {t.text_primary};
        border: none;
        padding: 2px;
        outline: 0px;
        selection-background-color: transparent;
    }}

    QComboBox QAbstractItemView::item {{
        min-height: 28px;
        padding: 5px 10px;
        margin: 2px 0px;
        border-radius: 8px;
        color: {t.text_primary};
    }}

    QComboBox QAbstractItemView::item:hover {{
        background-color: {t.card_hover};
    }}

    QComboBox QAbstractItemView::item:selected {{
        background-color: {t.accent_soft};
        color: {t.text_primary};
        border-left: 3px solid {t.accent};
        font-weight: 700;
    }}

    QMenu {{
        background-color: {t.popup_bg};
        color: {t.text_primary};
        border: 1px solid {t.accent};
        border-radius: 10px;
        padding: 6px;
    }}

    QMenu::item {{
        padding: 7px 14px;
        border-radius: 6px;
    }}

    QMenu::item:selected {{
        background-color: {t.accent_soft};
        border-left: 3px solid {t.accent};
    }}

    QCheckBox {{
        spacing: 8px;
        color: {t.text_primary};
    }}

    QCheckBox::indicator {{
        width: 18px;
        height: 18px;
        border-radius: 5px;
        border: 1.5px solid {chk_border};
        background: {chk_bg};
    }}

    QCheckBox::indicator:hover {{
        border-color: {t.accent};
    }}

    QCheckBox::indicator:checked {{
        background: {t.accent};
        border-color: {t.accent};
        image: url({check_url});
    }}

    QScrollArea {{
        background: transparent;
        border: none;
    }}

    QScrollBar:vertical {{
        background: transparent;
        width: 6px;
        margin: 4px 1px;
    }}

    QScrollBar::handle:vertical {{
        background: {scroll_handle};
        border-radius: 3px;
        min-height: 28px;
    }}

    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
        background: transparent;
        border: none;
    }}

    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: transparent;
        border: none;
    }}
    """


class ThemeManager:
    """Holds current ThemeMode, accent override, and glass opacity, and builds ThemeTokens."""

    def __init__(
        self,
        mode: ThemeMode = ThemeMode.DARK_GLASS,
        accent_hex: str | None = None,
        glass_opacity: float = 0.78,
    ) -> None:
        self.mode = mode
        self.accent_hex = accent_hex
        self.glass_opacity = glass_opacity
        self.tokens: ThemeTokens = get_theme_tokens(
            mode, accent_hex=accent_hex, glass_opacity=glass_opacity
        )

    def set_theme(
        self,
        mode: ThemeMode | None = None,
        *,
        accent_hex: str | None = None,
        glass_opacity: float | None = None,
    ) -> ThemeTokens:
        if mode is not None:
            self.mode = mode
        if accent_hex is not None:
            self.accent_hex = accent_hex
        if glass_opacity is not None:
            self.glass_opacity = glass_opacity
        self.tokens = get_theme_tokens(
            self.mode,
            accent_hex=self.accent_hex,
            glass_opacity=self.glass_opacity,
        )
        return self.tokens

    def stylesheet(self) -> str:
        return build_application_qss(self.tokens)
