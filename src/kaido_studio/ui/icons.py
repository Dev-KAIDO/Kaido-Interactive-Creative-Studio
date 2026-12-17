"""Crisp SVG-rendered vector icons for PySide6 UI controls."""

from __future__ import annotations

from PySide6 import QtCore, QtGui
from PySide6.QtSvg import QSvgRenderer

_SVG_PATHS: dict[str, str] = {
    "brush": (
        '<path d="M18 3l3 3-9.5 9.5a4 4 0 0 1-2.1 1.1l-3.4.7.7-3.4a4 4 0 0 1 1.1-2.1L18 3z"/>'
        '<path d="M15 6l3 3"/>'
        '<path d="M5 18c-1.5 0-2 1.5-2 3 2 0 4-.5 4-2 0-.6-.4-1-1-1z"/>'
    ),
    "eraser": (
        '<path d="M7 21h13"/>'
        '<path d="M5.5 14.5l7.8-7.8a2.2 2.2 0 0 1 3.1 0l3.9 3.9a2.2 2.2 0 0 1 0 3.1'
        'L13.5 21H7.9l-2.4-2.4a2.9 2.9 0 0 1 0-4.1z"/>'
        '<path d="M9.5 10.5l6 6"/>'
    ),
    "select": '<path d="M5 3l14 7-6 2-2 6-6-15z"/>',
    "transform": (
        '<polyline points="15 3 21 3 21 9"/><polyline points="9 21 3 21 3 15"/>'
        '<line x1="21" y1="3" x2="14" y2="10"/><line x1="3" y1="21" x2="10" y2="14"/>'
        '<rect x="9" y="9" width="6" height="6" rx="1"/>'
    ),
    "line": (
        '<line x1="4" y1="20" x2="20" y2="4"/>'
        '<circle cx="4" cy="20" r="2"/><circle cx="20" cy="4" r="2"/>'
    ),
    "circle": '<circle cx="12" cy="12" r="8"/>',
    "square": '<rect x="5" y="5" width="14" height="14" rx="1.5"/>',
    "rectangle": '<rect x="3" y="6" width="18" height="12" rx="1.5"/>',
    "triangle": '<polygon points="12,4 21,19 3,19"/>',
    "palette": (
        '<path d="M12 3a9 9 0 1 0 0 18 2.2 2.2 0 0 0 2.2-2.2c0-.6-.2-1.1-.6-1.5'
        '-.4-.4-.6-.9-.6-1.5a2 2 0 0 1 2-2h2.2A4.8 4.8 0 0 0 21 12 9 9 0 0 0 12 3z"/>'
        '<circle cx="7.5" cy="10.5" r="1"/><circle cx="10.5" cy="7.5" r="1"/>'
        '<circle cx="15" cy="8" r="1"/>'
    ),
    "sparkles": (
        '<path d="M12 3l1.6 4.4L18 9l-4.4 1.6L12 15l-1.6-4.4L6 9l4.4-1.6L12 3z"/>'
        '<path d="M19 14l.8 2.2L22 17l-2.2.8L19 20l-.8-2.2L16 17l2.2-.8L19 14z"/>'
    ),
    "camera": (
        '<path d="M4 7h3l2-2h6l2 2h3a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V9'
        'a2 2 0 0 1 2-2z"/><circle cx="12" cy="13" r="3.5"/>'
    ),
    "dark_studio": (
        '<rect x="3" y="4" width="18" height="16" rx="3"/>'
        '<circle cx="8.5" cy="11" r="1.4"/><circle cx="15.5" cy="11" r="1.4"/>'
        '<circle cx="12" cy="15.5" r="1.4"/><path d="M8.5 11L12 15.5L15.5 11"/>'
    ),
    "undo": '<path d="M9 14L4 9l5-5"/><path d="M4 9h10.5a5.5 5.5 0 0 1 0 11H11"/>',
    "redo": '<path d="M15 14l5-5-5-5"/><path d="M20 9H9.5a5.5 5.5 0 0 0 0 11H13"/>',
    "clear": (
        '<path d="M3 6h18"/><path d="M8 6V4h8v2"/><path d="M6 6l1 14h10l1-14"/>'
        '<line x1="10" y1="10" x2="10" y2="17"/><line x1="14" y1="10" x2="14" y2="17"/>'
    ),
    "save": (
        '<path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z"/>'
        '<polyline points="17,21 17,13 7,13 7,21"/><polyline points="7,3 7,8 15,8"/>'
    ),
    "panel": (
        '<rect x="3" y="4" width="18" height="16" rx="2"/><line x1="15" y1="4" x2="15" y2="20"/>'
    ),
    "hand": (
        '<path d="M18 11V6a1.5 1.5 0 0 0-3 0v4"/><path d="M15 10V4.5a1.5 1.5 0 0 0-3 0V10"/>'
        '<path d="M12 10V5.5a1.5 1.5 0 0 0-3 0V12"/>'
        '<path d="M9 12v-1.5a1.5 1.5 0 0 0-3 0V15a6 6 0 0 0 12 0v-4z"/>'
    ),
    "theme": (
        '<circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/>'
        '<path d="M4.9 4.9l1.4 1.4"/><path d="M17.7 17.7l1.4 1.4"/>'
        '<path d="M2 12h2"/><path d="M20 12h2"/>'
    ),
    "ellipse": '<ellipse cx="12" cy="12" rx="9" ry="5.5"/>',
    "cube_3d": (
        '<polygon points="12 2 21 7 21 17 12 22 3 17 3 7"/>'
        '<polyline points="3 7 12 12 21 7"/><line x1="12" y1="12" x2="12" y2="22"/>'
    ),
    "sphere_3d": (
        '<circle cx="12" cy="12" r="9"/>'
        '<ellipse cx="12" cy="12" rx="9" ry="3.5"/>'
        '<ellipse cx="12" cy="12" rx="3.5" ry="9"/>'
    ),
    "pyramid_3d": (
        '<polygon points="12 3 21 18 12 21 3 18"/><line x1="12" y1="3" x2="12" y2="21"/>'
    ),
    "cylinder_3d": (
        '<ellipse cx="12" cy="6" rx="7.5" ry="3"/>'
        '<path d="M4.5 6v12c0 1.66 3.36 3 7.5 3s7.5-1.34 7.5-3V6"/>'
    ),
    "symmetry": (
        '<line x1="12" y1="3" x2="12" y2="21" stroke-dasharray="2 2"/>'
        '<polyline points="8 7 4 12 8 17"/><polyline points="16 7 20 12 16 17"/>'
    ),
    "arrow": ('<line x1="5" y1="19" x2="19" y2="5"/><polyline points="10 5 19 5 19 14"/>'),
    "copy": (
        '<rect x="9" y="9" width="11" height="11" rx="2"/>'
        '<path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>'
    ),
    "revert": ('<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><polyline points="3 3 3 8 8 8"/>'),
    "chevron_down": '<polyline points="6 9 12 15 18 9"/>',
    "chevron_right": '<polyline points="9 18 15 12 9 6"/>',
    "keyboard": (
        '<rect x="2" y="5" width="20" height="14" rx="2"/>'
        '<line x1="6" y1="9" x2="6" y2="9"/><line x1="10" y1="9" x2="10" y2="9"/>'
        '<line x1="14" y1="9" x2="14" y2="9"/><line x1="18" y1="9" x2="18" y2="9"/>'
        '<line x1="7" y1="15" x2="17" y2="15"/>'
    ),
    "sliders": (
        '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/>'
        '<line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/>'
        '<line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/>'
        '<line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/>'
        '<line x1="17" y1="16" x2="23" y2="16"/>'
    ),
}


def make_icon(name: str, color_hex: str = "#F1F5F9", size: int = 20) -> QtGui.QIcon:
    """Render crisp stroke-based vector icon from SVG definition."""
    body = _SVG_PATHS.get(name, _SVG_PATHS["sparkles"])
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color_hex}" stroke-width="1.9" '
        f'stroke-linecap="round" stroke-linejoin="round">{body}</svg>'
    )
    renderer = QSvgRenderer(QtCore.QByteArray(svg.encode("utf-8")))
    pixmap = QtGui.QPixmap(size, size)
    pixmap.fill(QtCore.Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(pixmap)
    renderer.render(painter)
    painter.end()
    return QtGui.QIcon(pixmap)
