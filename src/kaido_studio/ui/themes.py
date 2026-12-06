"""Theme tokens and dynamic PySide6 QSS stylesheet generator."""

from __future__ import annotations

from dataclasses import dataclass

from kaido_studio.core.models import RGBAColor, ThemeMode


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
        glass_bg=_rgba_str(15, 21, 35, op),
        card_bg=_rgba_str(26, 35, 56, 0.72),
        card_hover=_rgba_str(38, 50, 78, 0.88),
        border_subtle="rgba(255, 255, 255, 28)",
        border_bright="rgba(255, 255, 255, 58)",
        text_primary="#F1F5F9",
        text_secondary="#CBD5E1",
        text_muted="#94A3B8",
        accent=acc_hex,
        accent_hover=_rgba_str(acc.r, acc.g, acc.b, 0.85),
        accent_soft=_rgba_str(acc.r, acc.g, acc.b, 0.20),
        accent_text="#07111E",
        danger="#F87171",
        success="#4ADE80",
        warning="#FBBF24",
        shadow_rgba=(0, 0, 0, 145),
        icon_color="#F1F5F9",
    )


def build_application_qss(t: ThemeTokens) -> str:
    """Build cohesive PySide6 QSS stylesheet from active ThemeTokens."""
    return f"""
    QMainWindow, QWidget#StudioRoot {{
        background-color: {t.window_bg};
        color: {t.text_primary};
        font-family: "Segoe UI Variable", "Segoe UI", "Inter", sans-serif;
        font-size: 13px;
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
        border-radius: 12px;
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
        border-radius: 10px;
        padding: 6px 12px;
        font-weight: 600;
    }}

    QPushButton:hover {{
        background-color: {t.card_hover};
        border-color: {t.border_bright};
    }}

    QPushButton:pressed {{
        background-color: {t.accent_soft};
    }}

    QPushButton:checked, QPushButton[active="true"] {{
        background-color: {t.accent_soft};
        border: 1.5px solid {t.accent};
        color: {t.text_primary};
    }}

    QPushButton[variant="primary"] {{
        background-color: {t.accent};
        color: {t.accent_text};
        border: none;
    }}

    QPushButton[variant="primary"]:hover {{
        background-color: {t.accent_hover};
    }}

    QPushButton[variant="danger"] {{
        background-color: rgba(239, 68, 68, 42);
        border: 1px solid {t.danger};
        color: {t.text_primary};
    }}

    QToolButton {{
        background-color: transparent;
        color: {t.text_primary};
        border: 1px solid transparent;
        border-radius: 10px;
        padding: 6px;
    }}

    QToolButton:hover {{
        background-color: {t.card_hover};
        border: 1px solid {t.border_subtle};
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
        border-radius: 8px;
        padding: 6px 8px;
        margin-right: 3px;
        font-size: 11px;
        font-weight: 600;
    }}

    QTabBar::tab:selected {{
        background: {t.accent_soft};
        color: {t.text_primary};
        border: 1px solid {t.accent};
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

    QComboBox {{
        background-color: {t.card_bg};
        color: {t.text_primary};
        border: 1px solid {t.border_subtle};
        border-radius: 8px;
        padding: 5px 10px;
    }}

    QComboBox QAbstractItemView {{
        background-color: {t.window_bg};
        color: {t.text_primary};
        selection-background-color: {t.accent_soft};
        border: 1px solid {t.border_subtle};
    }}

    QCheckBox {{
        spacing: 8px;
        color: {t.text_primary};
    }}

    QCheckBox::indicator {{
        width: 18px;
        height: 18px;
        border-radius: 5px;
        border: 1px solid {t.border_bright};
        background: {t.card_bg};
    }}

    QCheckBox::indicator:checked {{
        background: {t.accent};
        border-color: {t.accent};
    }}

    QScrollArea {{
        background: transparent;
        border: none;
    }}

    QScrollBar:vertical {{
        background: transparent;
        width: 6px;
        margin: 4px 0;
    }}

    QScrollBar::handle:vertical {{
        background: {t.border_bright};
        border-radius: 3px;
        min-height: 24px;
    }}

    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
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
