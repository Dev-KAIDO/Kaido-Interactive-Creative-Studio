"""Main PySide6 Glassmorphism Window integrating all Creative Studio subsystems."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from kaido_studio.camera.worker import CameraWorker
from kaido_studio.core.engine import StudioEngine
from kaido_studio.core.models import (
    CameraFilterMode,
    FrameMetrics,
    GestureDecision,
    Point2D,
    ThemeMode,
    ToolMode,
)
from kaido_studio.ui.themes import ThemeManager
from kaido_studio.ui.widgets.canvas_view import WorkspaceCanvasView
from kaido_studio.ui.widgets.color_studio import FloatingColorStudio
from kaido_studio.ui.widgets.floating_toolbar import FloatingToolbar
from kaido_studio.ui.widgets.side_panel import StudioSidePanel


class MainWindow(QtWidgets.QMainWindow):
    """Kaido Interactive Creative Studio main desktop window."""

    def __init__(
        self,
        engine: StudioEngine | None = None,
        *,
        start_camera_worker: bool = True,
    ) -> None:
        super().__init__()
        self.setObjectName("StudioRoot")
        self.setWindowTitle("Kaido Interactive Creative Studio")
        self.resize(1380, 840)
        self.setMinimumSize(960, 620)

        self.engine = engine or StudioEngine()
        ui_cfg = self.engine.settings.ui
        self.theme_manager = ThemeManager(
            mode=ui_cfg.theme,
            accent_hex=ui_cfg.accent_hex,
            glass_opacity=ui_cfg.glass_opacity,
        )

        self._side_panel_visible: bool = ui_cfg.side_panel_visible
        self._worker: CameraWorker | None = None

        self._build_layout()
        self._connect_signals()
        self._register_shortcuts()
        self.apply_theme(
            ui_cfg.theme,
            accent_hex=ui_cfg.accent_hex,
            glass_opacity=ui_cfg.glass_opacity,
        )

        # Render an immediate initial frame so window is never blank on startup
        self._render_initial_frame()
        self._layout_floating_panels()

        if start_camera_worker:
            self.start_worker()

    def _build_layout(self) -> None:
        self.stage = QtWidgets.QWidget(self)
        self.stage.setObjectName("StudioRoot")
        self.setCentralWidget(self.stage)

        stage_lay = QtWidgets.QVBoxLayout(self.stage)
        stage_lay.setContentsMargins(0, 0, 0, 0)
        stage_lay.setSpacing(0)

        self.canvas_view = WorkspaceCanvasView(self.stage)
        stage_lay.addWidget(self.canvas_view)

        # Floating Glass Overlays parented to stage
        self.floating_toolbar = FloatingToolbar(self.stage)
        self.color_studio = FloatingColorStudio(self.engine.colors, self.stage)
        self.color_studio.hide()
        self.side_panel = StudioSidePanel(self.engine, self.stage)
        self.side_panel.setVisible(self._side_panel_visible)

    def _connect_signals(self) -> None:
        # Canvas pointer events
        self.canvas_view.pointer_pressed.connect(self._on_canvas_press)
        self.canvas_view.pointer_moved.connect(self._on_canvas_move)
        self.canvas_view.pointer_released.connect(self._on_canvas_release)
        self.canvas_view.retry_camera_clicked.connect(self._retry_camera)

        # Floating Toolbar
        self.floating_toolbar.tool_selected.connect(self._on_tool_selected)
        self.floating_toolbar.color_panel_toggled.connect(self.toggle_color_studio)
        self.floating_toolbar.effects_toggled.connect(self._toggle_effects)
        self.floating_toolbar.camera_mode_cycled.connect(self._cycle_camera_mode)
        self.floating_toolbar.undo_requested.connect(self._undo)
        self.floating_toolbar.redo_requested.connect(self._redo)
        self.floating_toolbar.clear_requested.connect(self._clear_canvas)
        self.floating_toolbar.export_requested.connect(self._export_snapshot)
        self.floating_toolbar.side_panel_toggled.connect(self.toggle_side_panel)

        # Floating Color Studio
        self.color_studio.color_changed.connect(self._on_color_updated)
        self.color_studio.apply_to_selected_requested.connect(self._apply_color_to_selected)
        self.color_studio.close_requested.connect(lambda: self.set_color_studio_visible(False))

        # Side Inspector Panel
        self.side_panel.theme_changed.connect(self._on_theme_changed)
        self.side_panel.retry_camera_requested.connect(self._retry_camera)
        self.side_panel.demo_mode_requested.connect(self._switch_to_demo)
        self.side_panel.settings_saved.connect(lambda msg: self.canvas_view.show_toast(msg))
        self.side_panel.open_color_studio_requested.connect(
            lambda: self.set_color_studio_visible(True)
        )

    def _register_shortcuts(self) -> None:
        shortcuts: list[tuple[str, object]] = [
            ("Ctrl+Z", self._undo),
            ("Ctrl+Shift+Z", self._redo),
            ("Ctrl+Y", self._redo),
            ("Ctrl+S", self._export_snapshot),
            ("Ctrl+/", self.toggle_side_panel),
            ("Delete", self._delete_selected),
            ("C", self.toggle_color_studio),
            ("E", self._toggle_effects),
            ("M", self._cycle_camera_mode),
            ("F11", self._toggle_fullscreen),
            ("Escape", self._on_escape),
            ("1", lambda: self._on_tool_selected(ToolMode.DRAW)),
            ("2", lambda: self._on_tool_selected(ToolMode.ERASER)),
            ("3", lambda: self._on_tool_selected(ToolMode.SELECT)),
        ]
        for seq, callback in shortcuts:
            sc = QtGui.QShortcut(QtGui.QKeySequence(seq), self)
            sc.activated.connect(callback)

    def _render_initial_frame(self) -> None:
        w, h = self.engine.camera.actual_size()
        self._last_raw_frame = np.full((max(360, h), max(640, w), 3), (24, 18, 14), dtype=np.uint8)
        frame, metrics, _ = self.engine.process_frame(self._last_raw_frame)
        self.canvas_view.update_frame(frame, metrics)

    def _refresh_if_worker_idle(self) -> None:
        if self._worker is None or not self._worker.isRunning():
            raw = getattr(self, "_last_raw_frame", None)
            if raw is None:
                w, h = self.engine.camera.actual_size()
                raw = np.full((max(360, h), max(640, w), 3), (24, 18, 14), dtype=np.uint8)
            frame, metrics, _ = self.engine.process_frame(raw)
            self.canvas_view.update_frame(frame, metrics)

    def start_worker(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._worker = CameraWorker(
            self.engine,
            target_fps=self.engine.settings.camera.fps,
            parent=self,
        )
        self._worker.frame_ready.connect(self._on_frame_ready)
        self._worker.camera_error.connect(lambda msg: self.canvas_view.show_toast(msg, 3000))
        self._worker.start()

    @QtCore.Slot(object, object, object)
    def _on_frame_ready(
        self,
        frame: np.ndarray,
        metrics: FrameMetrics,
        decision: GestureDecision,
    ) -> None:
        self.canvas_view.update_frame(frame, metrics)
        for kind, payload in self.engine.pop_notifications():
            if kind == "toggle_color_panel":
                self.set_color_studio_visible(bool(payload))
            elif kind == "effects_toggled":
                enabled = bool(payload)
                self.floating_toolbar.effects_btn.setChecked(enabled)
                self.side_panel.master_fx_chk.setChecked(enabled)
                self.canvas_view.show_toast(f"Visual Effects {'Enabled' if enabled else 'Paused'}")
            elif kind == "canvas_cleared":
                self.side_panel.sync_selection_info()
                self.canvas_view.show_toast("Canvas Cleared")
            elif kind == "shape_recognized" and isinstance(payload, tuple):
                shape_name, conf = payload
                self.canvas_view.show_toast(
                    f"Smart Shape: {str(shape_name).title()} ({int(round(float(conf) * 100))}%)"
                )
            elif kind == "gesture_ui_pinch" and isinstance(payload, tuple):
                pt, is_press = payload
                self._dispatch_gesture_ui_pinch(pt, bool(is_press))

        if self._worker is not None:
            self._worker.mark_frame_consumed()

    def _dispatch_gesture_ui_pinch(self, norm_pt: Point2D, is_press: bool) -> None:
        widget_pt = self.canvas_view.norm_to_widget(norm_pt)
        stage_pt = self.canvas_view.mapTo(self.stage, widget_pt)
        for panel in (self.color_studio, self.floating_toolbar):
            if panel.isVisible():
                local = panel.mapFrom(self.stage, stage_pt)
                if panel.rect().contains(local):
                    if panel.handle_gesture_point(local, is_press):
                        return

    def _update_ui_overlay_rects(self) -> None:
        rects: list[tuple[float, float, float, float]] = []
        for panel in (self.color_studio, self.floating_toolbar):
            if panel.isVisible():
                tl = self.canvas_view.widget_to_norm(
                    QtCore.QPointF(self.stage.mapTo(self.canvas_view, panel.pos()))
                )
                br_widget = panel.pos() + QtCore.QPoint(panel.width(), panel.height())
                br = self.canvas_view.widget_to_norm(
                    QtCore.QPointF(self.stage.mapTo(self.canvas_view, br_widget))
                )
                rects.append((tl.x, tl.y, br.x, br.y))
        self.engine.set_ui_overlay_rects(rects)

    def _layout_floating_panels(self) -> None:
        sw = self.stage.width()
        sh = self.stage.height()
        margin = 14

        # Side panel docked cleanly on the right with glass margin
        panel_w = self.side_panel.width()
        if self._side_panel_visible:
            self.side_panel.setGeometry(
                max(margin, sw - panel_w - margin),
                margin,
                panel_w,
                max(260, sh - margin * 2),
            )

        avail_w = sw - (panel_w + margin * 2 if self._side_panel_visible else margin)

        # Floating toolbar centered at top of workspace area
        self.floating_toolbar.adjustSize()
        tb_w = self.floating_toolbar.width()
        tb_h = self.floating_toolbar.height()
        tb_x = max(margin, (avail_w - tb_w) // 2)
        self.floating_toolbar.setGeometry(tb_x, margin, tb_w, tb_h)

        # Floating color studio positioned cleanly on left below toolbar
        self.color_studio.adjustSize()
        cs_w = self.color_studio.width()
        cs_h = min(self.color_studio.sizeHint().height(), max(400, sh - margin * 2 - tb_h - 72))
        self.color_studio.setGeometry(margin, margin + tb_h + 12, cs_w, cs_h)
        self._update_ui_overlay_rects()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._layout_floating_panels()

    # ------------------------------------------------------------------
    # Actions & Handlers
    # ------------------------------------------------------------------

    def _on_canvas_press(self, pt: Point2D) -> None:
        self.engine.pointer_press(pt)
        self.side_panel.sync_selection_info()
        self._refresh_if_worker_idle()

    def _on_canvas_move(self, pt: Point2D) -> None:
        self.engine.pointer_move(pt)
        self._refresh_if_worker_idle()

    def _on_canvas_release(self, pt: Point2D) -> None:
        self.engine.pointer_release(pt)
        self.side_panel.sync_selection_info()
        self._refresh_if_worker_idle()

    def _on_tool_selected(self, tool: ToolMode) -> None:
        self.engine.set_tool(tool)
        self.floating_toolbar.set_active_tool(tool)
        self.side_panel.sync_selection_info()
        self._refresh_if_worker_idle()

    def set_color_studio_visible(self, visible: bool) -> None:
        self.engine.color_panel_open = visible
        if visible:
            self.color_studio.sync_from_manager()
        self.color_studio.animate_visible(visible)
        self.floating_toolbar.color_btn.setChecked(visible)
        self._layout_floating_panels()

    def toggle_color_studio(self) -> None:
        self.set_color_studio_visible(not self.color_studio.isVisible())

    def toggle_side_panel(self) -> None:
        self._side_panel_visible = not self._side_panel_visible
        self.engine.settings.ui.side_panel_visible = self._side_panel_visible
        self.side_panel.setVisible(self._side_panel_visible)
        self.floating_toolbar.panel_btn.setChecked(self._side_panel_visible)
        self._layout_floating_panels()

    def _toggle_effects(self) -> None:
        enabled = self.engine.effects.toggle_master()
        self.floating_toolbar.effects_btn.setChecked(enabled)
        self.side_panel.master_fx_chk.setChecked(enabled)
        self.canvas_view.show_toast(f"Visual Effects {'Enabled' if enabled else 'Paused'}")

    def _cycle_camera_mode(self) -> None:
        modes = list(CameraFilterMode)
        idx = (modes.index(self.engine.camera_fx.mode) + 1) % len(modes)
        next_mode = modes[idx]
        self.engine.set_camera_filter(next_mode)
        self.floating_toolbar.set_camera_mode_tooltip(next_mode)
        self.side_panel.sync_from_engine()
        self.canvas_view.show_toast(f"Camera Mode: {next_mode.value.replace('_', ' ').title()}")

    def _on_color_updated(self) -> None:
        hex_c = self.engine.colors.active_color.to_hex()
        self.floating_toolbar.set_active_color_hex(hex_c)
        self.side_panel.sync_from_engine()

    def _apply_color_to_selected(self) -> None:
        if self.engine.apply_color_to_selection():
            self.canvas_view.show_toast("Updated selected shape style")
        else:
            self.canvas_view.show_toast("Select a shape first to apply color")

    def _undo(self) -> None:
        if self.engine.scene.undo():
            self.side_panel.sync_selection_info()
            self.canvas_view.show_toast("Undo")
            self._refresh_if_worker_idle()

    def _redo(self) -> None:
        if self.engine.scene.redo():
            self.side_panel.sync_selection_info()
            self.canvas_view.show_toast("Redo")
            self._refresh_if_worker_idle()

    def _clear_canvas(self) -> None:
        if self.engine.scene.clear():
            self.side_panel.sync_selection_info()
            self.canvas_view.show_toast("Canvas Cleared")
            self._refresh_if_worker_idle()

    def _delete_selected(self) -> None:
        if self.engine.shape_manipulator.delete_selected(self.engine.scene):
            self.side_panel.sync_selection_info()
            self.canvas_view.show_toast("Deleted Selected Object")
            self._refresh_if_worker_idle()

    def _export_snapshot(self) -> None:
        default_dir = Path.home() / "Pictures"
        default_dir.mkdir(parents=True, exist_ok=True)
        path_str, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Creative Studio Artwork",
            str(default_dir / "kaido_artwork.png"),
            "PNG Image (*.png)",
        )
        if path_str:
            ok = self.engine.export_artwork(Path(path_str))
            self.canvas_view.show_toast("Exported PNG artwork" if ok else "Export failed")

    def _retry_camera(self) -> None:
        if self.engine.camera.reconnect_camera():
            mode = "Demo Backdrop" if self.engine.camera.is_demo_mode else "Live Camera Connected"
            self.canvas_view.show_toast(mode)
        else:
            self.canvas_view.show_toast("Camera still unavailable — using Demo Backdrop")

    def _switch_to_demo(self) -> None:
        self.engine.camera.switch_to_demo()
        self.canvas_view.show_toast("Switched to Studio Demo Backdrop")

    def _toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _on_escape(self) -> None:
        if self.color_studio.isVisible():
            self.set_color_studio_visible(False)
        else:
            self.engine.shape_manipulator.clear_selection(self.engine.scene)
            self.side_panel.sync_selection_info()

    def _on_theme_changed(self, mode: ThemeMode, accent_hex: str, glass_opacity: float) -> None:
        self.apply_theme(mode, accent_hex=accent_hex, glass_opacity=glass_opacity)

    def apply_theme(
        self,
        mode: ThemeMode,
        *,
        accent_hex: str | None = None,
        glass_opacity: float | None = None,
    ) -> None:
        tokens = self.theme_manager.set_theme(
            mode, accent_hex=accent_hex, glass_opacity=glass_opacity
        )
        self.setStyleSheet(self.theme_manager.stylesheet())
        self.floating_toolbar.apply_theme(tokens)
        self.side_panel.apply_theme(tokens)
        self.canvas_view.apply_theme(tokens)
        self.color_studio.apply_shadow_color(tokens.shadow_rgba)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self._worker is not None:
            self._worker.stop()
            self._worker = None
        self.engine.shutdown()
        super().closeEvent(event)
