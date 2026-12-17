"""Main PySide6 Glassmorphism Window integrating all Creative Studio subsystems."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from kaido_studio.camera.worker import CameraWorker
from kaido_studio.core.engine import StudioEngine
from kaido_studio.core.models import (
    THREE_D_SHAPE_TYPES,
    BrushStyle,
    CameraFilterMode,
    FrameMetrics,
    FreehandStroke,
    GestureDecision,
    HandRole,
    Point2D,
    ThemeMode,
    ToolMode,
)
from kaido_studio.ui.themes import ThemeManager
from kaido_studio.ui.widgets.calibration_dialog import HandCalibrationPanel
from kaido_studio.ui.widgets.canvas_view import WorkspaceCanvasView
from kaido_studio.ui.widgets.color_studio import FloatingColorStudio
from kaido_studio.ui.widgets.floating_toolbar import FloatingToolbar
from kaido_studio.ui.widgets.gesture_ui_bridge import HandCursorOverlay, set_widget_hand_hover
from kaido_studio.ui.widgets.selection_bar import SelectionActionBar
from kaido_studio.ui.widgets.side_panel import StudioSidePanel

LOGGER = logging.getLogger("kaido_studio.ui")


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
        self._hovered_ui_widget: QtWidgets.QWidget | None = None

        self._build_layout()
        self._connect_signals()
        self._register_shortcuts()
        self.apply_theme(
            ui_cfg.theme,
            accent_hex=ui_cfg.accent_hex,
            glass_opacity=ui_cfg.glass_opacity,
        )

        # Render an immediate initial frame so window is never blank on startup
        self.canvas_view.set_action_hud_enabled(
            self.engine.settings.feedback.show_gesture_action_hud
        )
        self.floating_toolbar.set_dark_studio_active(self.engine.dark_studio_enabled)
        self.floating_toolbar.brush_3d_btn.setChecked(
            self.engine.settings.drawing.brush_style != BrushStyle.STANDARD
        )
        self.floating_toolbar.mirror_btn.setChecked(self.engine.settings.drawing.mirror_draw)
        self.side_panel.sync_dark_studio(self.engine.dark_studio_enabled)
        self._render_initial_frame()
        self._layout_floating_panels()

        if start_camera_worker:
            self.start_worker()
        else:
            QtCore.QTimer.singleShot(100, self._drain_startup_notifications)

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
        self.calibration_panel = HandCalibrationPanel(self.stage)
        self.calibration_panel.hide()
        self.selection_bar = SelectionActionBar(self.stage)
        self.selection_bar.hide()
        self.hand_cursor_overlay = HandCursorOverlay(self.stage)

    def _connect_signals(self) -> None:
        # Canvas pointer events
        self.canvas_view.pointer_pressed.connect(self._on_canvas_press)
        self.canvas_view.pointer_moved.connect(self._on_canvas_move)
        self.canvas_view.pointer_released.connect(self._on_canvas_release)
        self.canvas_view.retry_camera_clicked.connect(self._retry_camera)
        self.canvas_view.camera_mode_restore_clicked.connect(
            lambda: self._set_dark_studio_enabled(False)
        )

        # Floating Toolbar
        self.floating_toolbar.tool_selected.connect(self._on_tool_selected)
        self.floating_toolbar.color_panel_toggled.connect(self.toggle_color_studio)
        self.floating_toolbar.effects_toggled.connect(self._toggle_effects)
        self.floating_toolbar.brush_3d_toggled.connect(self._toggle_3d_brush)
        self.floating_toolbar.mirror_toggled.connect(self._toggle_mirror_draw)
        self.floating_toolbar.camera_mode_cycled.connect(self._cycle_camera_mode)
        self.floating_toolbar.dark_studio_toggled.connect(self._toggle_dark_studio)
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
        self.side_panel.hand_roles_changed.connect(self._sync_after_panel_action)
        self.side_panel.dark_studio_toggled.connect(self._set_dark_studio_enabled)
        self.side_panel.transform_mode_requested.connect(self._toggle_transform_mode)
        self.side_panel.calibration_requested.connect(self.open_calibration_wizard)
        self.side_panel.feedback_settings_changed.connect(self._sync_feedback_settings)
        self.side_panel.duplicate_selected_requested.connect(self._duplicate_selected)
        self.side_panel.revert_freehand_requested.connect(self._revert_selected_to_freehand)
        self.side_panel.drawing_style_changed.connect(self._sync_brush_buttons)
        self.side_panel.mirror_draw_changed.connect(self._sync_brush_buttons)
        self.side_panel.toggle_selected_3d_requested.connect(self._toggle_selected_3d)
        self.side_panel.tilt_selected_3d_requested.connect(self._tilt_selected_3d)
        self.side_panel.flip_selected_requested.connect(self._flip_selected)
        self.side_panel.reset_orientation_requested.connect(self._reset_selected_orientation)
        self.side_panel.bring_front_requested.connect(self._bring_selected_front)
        self.side_panel.send_back_requested.connect(self._send_selected_back)

        self.calibration_panel.start_requested.connect(self._restart_calibration)
        self.calibration_panel.restore_defaults_requested.connect(self._reset_calibration)
        self.calibration_panel.cancel_requested.connect(self._cancel_calibration)
        self.calibration_panel.closed_requested.connect(self._layout_floating_panels)

        self.selection_bar.nudge_requested.connect(self._nudge_selected)
        self.selection_bar.scale_requested.connect(self._scale_selected)
        self.selection_bar.flip_requested.connect(self._flip_selected)
        self.selection_bar.rotate_requested.connect(self._rotate_selected_step)
        self.selection_bar.reset_orientation_requested.connect(self._reset_selected_orientation)
        self.selection_bar.toggle_3d_requested.connect(self._toggle_selected_3d)
        self.selection_bar.tilt_3d_requested.connect(self._tilt_selected_3d)
        self.selection_bar.duplicate_requested.connect(self._duplicate_selected)
        self.selection_bar.transform_toggled.connect(self._toggle_transform_mode)
        self.selection_bar.delete_requested.connect(self._delete_selected)

    def _register_shortcuts(self) -> None:
        shortcuts: list[tuple[str, object]] = [
            ("Ctrl+Z", self._undo),
            ("Ctrl+Shift+Z", self._redo),
            ("Ctrl+Y", self._redo),
            ("Ctrl+D", self._duplicate_selected),
            ("Ctrl+S", self._export_snapshot),
            ("Ctrl+/", self.toggle_side_panel),
            ("Delete", self._delete_selected),
            ("C", self.toggle_color_studio),
            ("X", self._toggle_effects),
            ("Ctrl+Shift+E", self._toggle_effects),
            ("G", self._toggle_3d_brush),
            ("K", self._toggle_mirror_draw),
            ("M", self._cycle_camera_mode),
            ("D", self._toggle_dark_studio),
            ("F11", self._toggle_fullscreen),
            ("Escape", self._on_escape),
            ("1", lambda: self._on_tool_selected(ToolMode.DRAW)),
            ("B", lambda: self._on_tool_selected(ToolMode.DRAW)),
            ("2", lambda: self._on_tool_selected(ToolMode.ERASER)),
            ("E", lambda: self._on_tool_selected(ToolMode.ERASER)),
            ("3", lambda: self._on_tool_selected(ToolMode.SELECT)),
            ("V", lambda: self._on_tool_selected(ToolMode.SELECT)),
            ("4", lambda: self._on_tool_selected(ToolMode.TRANSFORM)),
            ("T", lambda: self._on_tool_selected(ToolMode.TRANSFORM)),
            ("Left", lambda: self._nudge_selected(-0.02, 0.0)),
            ("Right", lambda: self._nudge_selected(0.02, 0.0)),
            ("Up", lambda: self._nudge_selected(0.0, -0.02)),
            ("Down", lambda: self._nudge_selected(0.0, 0.02)),
            ("Shift+Left", lambda: self._nudge_selected(-0.06, 0.0)),
            ("Shift+Right", lambda: self._nudge_selected(0.06, 0.0)),
            ("Shift+Up", lambda: self._nudge_selected(0.0, -0.06)),
            ("Shift+Down", lambda: self._nudge_selected(0.0, 0.06)),
            ("[", lambda: self._rotate_selected_step(-15.0)),
            ("]", lambda: self._rotate_selected_step(15.0)),
            ("H", lambda: self._flip_selected(True)),
            ("F", lambda: self._flip_selected(False)),
            ("R", self._reset_selected_orientation),
            ("=", self._step_size_up),
            ("+", self._step_size_up),
            ("-", self._step_size_down),
            ("PgUp", self._bring_selected_front),
            ("PgDown", self._send_selected_back),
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
        if self._worker is not None:
            if self._worker.isRunning():
                return
            self._teardown_worker()
        self._worker = CameraWorker(
            self.engine,
            target_fps=self.engine.settings.camera.fps,
            parent=self,
        )
        self._worker.frame_ready.connect(self._on_frame_ready)
        self._worker.camera_error.connect(self._on_worker_error)
        self._worker.start()

    def _teardown_worker(self) -> None:
        if self._worker is not None:
            worker = self._worker
            self._worker = None
            try:
                worker.frame_ready.disconnect(self._on_frame_ready)
            except (RuntimeError, TypeError):
                pass
            try:
                worker.camera_error.disconnect(self._on_worker_error)
            except (RuntimeError, TypeError):
                pass
            worker.stop()
            worker.deleteLater()

    @QtCore.Slot(str)
    def _on_worker_error(self, message: str) -> None:
        self.canvas_view.show_toast(message, 3200)

    def _drain_startup_notifications(self) -> None:
        for kind, payload in self.engine.pop_notifications():
            if kind in ("settings_warning", "tracking_unavailable"):
                self.canvas_view.show_toast(str(payload), 4000)

    @QtCore.Slot(object, object, object)
    def _on_frame_ready(
        self,
        frame: np.ndarray,
        metrics: FrameMetrics,
        decision: GestureDecision,
    ) -> None:
        self._update_gesture_ui_hover(metrics.hand_cursor_norm, metrics.hand_cursor_role)
        self.canvas_view.update_frame(frame, metrics)
        self.side_panel.sync_active_hand_label(metrics.active_hand_label)
        self._sync_selection_bar_from_metrics(metrics)
        if not self.calibration_panel.isHidden():
            self.calibration_panel.update_from_snapshot(self.engine.calibrator.snapshot(), metrics)
        if metrics.transform_gesture_active:
            self.side_panel.sync_selection_info()
        for kind, payload in self.engine.pop_notifications():
            if kind == "toggle_color_panel":
                self.set_color_studio_visible(bool(payload))
            elif kind == "eraser_toggled":
                er_active = bool(payload)
                self.floating_toolbar.set_active_tool(self.engine.active_tool)
                self.side_panel.sync_selection_info()
                self.canvas_view.show_toast(
                    "Eraser Mode Active — Point 1 Finger to Erase (Fist again for Draw)"
                    if er_active
                    else "Draw Mode Restored"
                )
            elif kind == "effects_toggled":
                enabled = bool(payload)
                self.floating_toolbar.effects_btn.setChecked(enabled)
                self.side_panel.master_fx_chk.setChecked(enabled)
                self.canvas_view.show_toast(f"Visual Effects {'Enabled' if enabled else 'Paused'}")
            elif kind == "transform_toggled":
                self.floating_toolbar.set_active_tool(self.engine.active_tool)
                self.side_panel.sync_selection_info()
                self.canvas_view.show_toast(
                    "Transform Mode Active — Pinch Both Hands"
                    if bool(payload)
                    else "Transform Mode Exited"
                )
            elif kind == "object_selected_cursor":
                self.side_panel.sync_selection_info()
                self.canvas_view.show_toast(f"Selected: {payload}")
            elif kind == "action_confirmed":
                self.side_panel.sync_selection_info()
                self.canvas_view.show_toast(str(payload or "Action Confirmed"))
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
            elif kind == "transform_blocked":
                self.floating_toolbar.set_active_tool(self.engine.active_tool)
                self.side_panel.sync_selection_info()
                self.canvas_view.show_toast(str(payload))
            elif kind == "calibration_completed":
                self.side_panel.sync_from_engine()
                self.canvas_view.show_toast("Hand calibration applied")
            elif kind == "calibration_rejected":
                self.canvas_view.show_toast(str(payload), 3200)
            elif kind in ("settings_warning", "tracking_unavailable"):
                self.canvas_view.show_toast(str(payload), 4000)

        if self._worker is not None:
            self._worker.mark_frame_consumed()

    def _clear_gesture_ui_hover(self) -> None:
        if self._hovered_ui_widget is not None:
            set_widget_hand_hover(self._hovered_ui_widget, False)
            self._hovered_ui_widget = None
        self.color_studio.wheel.clear_hover()
        self.hand_cursor_overlay.update_cursor(None)

    def _update_gesture_ui_hover(
        self, norm_pt: Point2D | None, role: HandRole = HandRole.PRIMARY
    ) -> None:
        if norm_pt is None:
            self._clear_gesture_ui_hover()
            return

        widget_pt = self.canvas_view.norm_to_widget(norm_pt)
        stage_pt = self.canvas_view.mapTo(self.stage, widget_pt)
        panels = (
            self.calibration_panel,
            self.color_studio,
            self.floating_toolbar,
            self.selection_bar,
            self.side_panel,
        )
        matched_panel: QtWidgets.QWidget | None = None
        hit = None
        for panel in panels:
            if not panel.isHidden():
                local = panel.mapFrom(self.stage, stage_pt)
                if panel.rect().contains(local):
                    matched_panel = panel
                    hit = panel.handle_gesture_hover(local)
                    break

        if matched_panel is None:
            self._clear_gesture_ui_hover()
            return

        if matched_panel is not self.color_studio:
            self.color_studio.wheel.clear_hover()

        new_widget = hit.widget if hit is not None else None
        if new_widget is not self._hovered_ui_widget:
            set_widget_hand_hover(self._hovered_ui_widget, False)
            self._hovered_ui_widget = new_widget
            set_widget_hand_hover(self._hovered_ui_widget, True)

        if hit is not None:
            activated, progress = self.engine.evaluate_ui_cursor_dwell(
                hit.target_key, hit.label, allow_repeat=hit.allow_repeat
            )
            if activated:
                hit.activate()
                self.engine.audio.play("confirm")
                self.canvas_view.show_toast(f"Selected: {hit.label}", 1600, min_repeat_s=0.6)
            self.hand_cursor_overlay.update_cursor(
                stage_pt,
                hit.label,
                progress,
                is_secondary=(role == HandRole.SECONDARY),
            )
        else:
            self.engine.evaluate_ui_cursor_dwell("ui:panel_bg", "", allow_repeat=False)
            self.hand_cursor_overlay.update_cursor(
                stage_pt,
                "",
                0.0,
                is_secondary=(role == HandRole.SECONDARY),
            )

    def _dispatch_gesture_ui_pinch(self, norm_pt: Point2D, is_press: bool) -> None:
        widget_pt = self.canvas_view.norm_to_widget(norm_pt)
        stage_pt = self.canvas_view.mapTo(self.stage, widget_pt)
        for panel in (
            self.calibration_panel,
            self.color_studio,
            self.floating_toolbar,
            self.selection_bar,
            self.side_panel,
        ):
            if not panel.isHidden():
                local = panel.mapFrom(self.stage, stage_pt)
                if panel.rect().contains(local):
                    if panel.handle_gesture_point(local, is_press):
                        return

    def _update_ui_overlay_rects(self) -> None:
        rects: list[tuple[float, float, float, float]] = []
        for panel in (
            self.calibration_panel,
            self.color_studio,
            self.floating_toolbar,
            self.selection_bar,
            self.side_panel,
        ):
            if not panel.isHidden():
                tl = self.canvas_view.widget_to_norm(
                    QtCore.QPointF(self.canvas_view.mapFrom(self.stage, panel.pos()))
                )
                br_widget = panel.pos() + QtCore.QPoint(panel.width(), panel.height())
                br = self.canvas_view.widget_to_norm(
                    QtCore.QPointF(self.canvas_view.mapFrom(self.stage, br_widget))
                )
                rects.append((tl.x, tl.y, br.x, br.y))
        self.engine.set_ui_overlay_rects(rects)

        avoid_rects = list(rects)
        for overlay in (
            self.canvas_view.hud_pill,
            self.canvas_view.hand_status_pill,
            self.canvas_view.gesture_guide_pill,
        ):
            if not overlay.isHidden():
                parent_ref = overlay.parentWidget()
                top_left_in_canvas = (
                    overlay.pos()
                    if parent_ref is self.canvas_view
                    else self.canvas_view.mapFrom(self.stage, overlay.pos())
                )
                tl = self.canvas_view.widget_to_norm(QtCore.QPointF(top_left_in_canvas))
                br_px = top_left_in_canvas + QtCore.QPoint(overlay.width(), overlay.height())
                br = self.canvas_view.widget_to_norm(QtCore.QPointF(br_px))
                avoid_rects.append((tl.x, tl.y, br.x, br.y))
        self.engine.set_display_avoid_rects(avoid_rects)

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
            sp_in_canvas = QtCore.QRect(
                self.canvas_view.mapFrom(self.stage, self.side_panel.pos()),
                self.side_panel.size(),
            )
            # Keep 6px margin so rounded glass corners still composite smoothly over edges
            self.canvas_view.set_paint_exclude_rects([sp_in_canvas.adjusted(6, 6, -6, -6)])
        else:
            self.canvas_view.set_paint_exclude_rects([])

        avail_w = sw - (panel_w + margin * 2 if self._side_panel_visible else margin)

        # Floating toolbar centered at top of workspace area
        self.floating_toolbar.adjustSize()
        tb_w = self.floating_toolbar.width()
        tb_h = self.floating_toolbar.height()
        tb_x = max(margin, (avail_w - tb_w) // 2)
        self.floating_toolbar.setGeometry(tb_x, margin, tb_w, tb_h)

        # Hand Calibration floating wizard anchored under toolbar without hiding canvas center
        self.calibration_panel.adjustSize()
        cal_w = self.calibration_panel.width()
        cal_h = self.calibration_panel.sizeHint().height()
        cal_x = max(margin, (avail_w - cal_w) // 2)
        self.calibration_panel.setGeometry(cal_x, margin + tb_h + 12, cal_w, cal_h)

        # Floating color studio positioned cleanly on left below toolbar
        self.color_studio.adjustSize()
        cs_w = self.color_studio.width()
        cs_h = min(self.color_studio.sizeHint().height(), max(400, sh - margin * 2 - tb_h - 72))
        self.color_studio.setGeometry(margin, margin + tb_h + 12, cs_w, cs_h)
        # Floating Selection Action Bar centered cleanly above bottom HUD pills (zero overlap)
        if not self.selection_bar.isHidden():
            self.selection_bar.adjustSize()
            sb_w = self.selection_bar.width()
            sb_h = self.selection_bar.height()
            sb_x = max(margin, (avail_w - sb_w) // 2)
            bottom_hud_top = min(
                self.canvas_view.hud_pill.y(),
                self.canvas_view.hand_status_pill.y(),
            )
            if bottom_hud_top <= 0:
                bottom_hud_top = sh - 102
            sb_y = max(margin + tb_h + 44, bottom_hud_top - sb_h - 10)
            self.selection_bar.setGeometry(sb_x, sb_y, sb_w, sb_h)

        right_offset = (panel_w + margin * 2) if self._side_panel_visible else 0
        if not self.color_studio.isHidden():
            self.canvas_view.set_hand_pill_offset(margin + cs_w + 14, right_offset)
        else:
            self.canvas_view.set_hand_pill_offset(0, right_offset)
        self._update_ui_overlay_rects()
        self.hand_cursor_overlay.setGeometry(0, 0, sw, sh)
        self.hand_cursor_overlay.raise_()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._layout_floating_panels()

    # ------------------------------------------------------------------
    # Actions & Handlers
    # ------------------------------------------------------------------

    def _sync_after_panel_action(self) -> None:
        self._sync_all_selection_views()
        self.floating_toolbar.set_active_tool(self.engine.active_tool)
        self._refresh_if_worker_idle()

    def _sync_brush_buttons(self) -> None:
        is_3d_b = self.engine.settings.drawing.brush_style != BrushStyle.STANDARD
        is_mir = self.engine.settings.drawing.mirror_draw
        self.floating_toolbar.brush_3d_btn.blockSignals(True)
        self.floating_toolbar.brush_3d_btn.setChecked(is_3d_b)
        self.floating_toolbar.brush_3d_btn.blockSignals(False)
        self.floating_toolbar.mirror_btn.blockSignals(True)
        self.floating_toolbar.mirror_btn.setChecked(is_mir)
        self.floating_toolbar.mirror_btn.blockSignals(False)

    def _toggle_3d_brush(self) -> None:
        order = (BrushStyle.STANDARD, BrushStyle.EXTRUDE_3D, BrushStyle.NEON_TUBE_3D)
        cur = self.engine.settings.drawing.brush_style
        idx = order.index(cur) if cur in order else 0
        nxt = order[(idx + 1) % len(order)]
        self.engine.set_brush_style(nxt)
        self.side_panel.sync_from_engine()
        self._sync_brush_buttons()
        labels = {
            BrushStyle.STANDARD: "Classic 2D Vector Brush",
            BrushStyle.EXTRUDE_3D: "3D Extruded Depth Brush",
            BrushStyle.NEON_TUBE_3D: "Luminous 3D Neon Tube Brush",
        }
        self.canvas_view.show_toast(labels[nxt])

    def _toggle_mirror_draw(self) -> None:
        nxt = not self.engine.settings.drawing.mirror_draw
        self.engine.set_mirror_draw(nxt)
        self.side_panel.sync_from_engine()
        self._sync_brush_buttons()
        self.canvas_view.show_toast("Mirror Symmetry Drawing ON" if nxt else "Mirror Symmetry OFF")

    def _toggle_selected_3d(self) -> None:
        if self.engine.toggle_selected_3d():
            self._sync_all_selection_views()
            self._refresh_if_worker_idle()

    def _tilt_selected_3d(self, d_pitch: float, d_yaw: float) -> None:
        if self.engine.tilt_selected_3d(d_pitch, d_yaw):
            self._sync_all_selection_views()
            self._refresh_if_worker_idle()

    def _flip_selected(self, horizontal: bool) -> None:
        if self.engine.flip_selected(horizontal=horizontal):
            self._sync_all_selection_views()
            self.canvas_view.show_toast(
                "Flipped Horizontally (Left ↔ Right)"
                if horizontal
                else "Flipped Vertically (Up ↕ Down)"
            )
            self._refresh_if_worker_idle()

    def _reset_selected_orientation(self) -> None:
        if self.engine.reset_selected_orientation():
            self._sync_all_selection_views()
            self.canvas_view.show_toast("Orientation Reset")
            self._refresh_if_worker_idle()

    def _bring_selected_front(self) -> None:
        if self.engine.bring_selected_to_front():
            self.canvas_view.show_toast("Brought to Front")
            self._refresh_if_worker_idle()

    def _send_selected_back(self) -> None:
        if self.engine.send_selected_to_back():
            self.canvas_view.show_toast("Sent to Back")
            self._refresh_if_worker_idle()

    def _step_size_up(self) -> None:
        if self.engine.scale_selected(1.12):
            self._sync_all_selection_views()
            self._refresh_if_worker_idle()
        else:
            nxt = min(60, self.engine.colors.brush_size + 2)
            self.engine.colors.set_brush_size(nxt)
            self.side_panel.sync_from_engine()
            self.canvas_view.show_toast(f"Brush Size: {nxt} px")

    def _step_size_down(self) -> None:
        if self.engine.scale_selected(0.88):
            self._sync_all_selection_views()
            self._refresh_if_worker_idle()
        else:
            nxt = max(1, self.engine.colors.brush_size - 2)
            self.engine.colors.set_brush_size(nxt)
            self.side_panel.sync_from_engine()
            self.canvas_view.show_toast(f"Brush Size: {nxt} px")

    def _sync_all_selection_views(self) -> None:
        self.side_panel.sync_selection_info()
        sel = self.engine.shape_manipulator.get_selected(self.engine.scene)
        was_hidden = self.selection_bar.isHidden()
        if sel is None:
            self.selection_bar.set_selection_state("")
        else:
            is_3d = (
                (not isinstance(sel, FreehandStroke) and sel.shape_type in THREE_D_SHAPE_TYPES)
                or getattr(sel, "depth_3d", 0.0) > 0.005
                or getattr(sel.style, "brush_style", BrushStyle.STANDARD) != BrushStyle.STANDARD
            )
            self.selection_bar.set_selection_state(
                sel.shape_type.value.replace("_", " ").title(),
                in_transform=(self.engine.active_tool == ToolMode.TRANSFORM),
                is_3d=is_3d,
            )
        if was_hidden != self.selection_bar.isHidden():
            self._layout_floating_panels()

    def _sync_selection_bar_from_metrics(self, metrics: FrameMetrics) -> None:
        was_hidden = self.selection_bar.isHidden()
        if not metrics.selected_object_id:
            if not was_hidden:
                self.selection_bar.set_selection_state("")
                self._layout_floating_panels()
            return
        self.selection_bar.set_selection_state(
            metrics.selected_object_label or "Selected",
            in_transform=metrics.transform_mode_active,
            is_3d=metrics.selected_is_3d,
        )
        if was_hidden:
            self._layout_floating_panels()

    def _nudge_selected(self, dx: float, dy: float) -> None:
        if self.engine.nudge_selected(dx, dy):
            self._sync_all_selection_views()
            self._refresh_if_worker_idle()

    def _scale_selected(self, factor: float) -> None:
        if self.engine.scale_selected(factor):
            self._sync_all_selection_views()
            self._refresh_if_worker_idle()

    def _rotate_selected_step(self, deg_delta: float) -> None:
        if self.engine.rotate_selected_step(deg_delta):
            self._sync_all_selection_views()
            self._refresh_if_worker_idle()

    def _on_canvas_press(self, pt: Point2D) -> None:
        self.engine.pointer_press(pt)
        self._sync_all_selection_views()
        self._refresh_if_worker_idle()

    def _on_canvas_move(self, pt: Point2D) -> None:
        self.engine.pointer_move(pt)
        self._refresh_if_worker_idle()

    def _on_canvas_release(self, pt: Point2D) -> None:
        self.engine.pointer_release(pt)
        self._sync_all_selection_views()
        self._refresh_if_worker_idle()

    def _on_tool_selected(self, tool: ToolMode) -> None:
        ok = self.engine.set_tool(tool)
        self.floating_toolbar.set_active_tool(self.engine.active_tool)
        self._sync_all_selection_views()
        if not ok and tool == ToolMode.TRANSFORM:
            self.canvas_view.show_toast("Select an object first to use Transform Mode")
        elif ok and tool == ToolMode.TRANSFORM:
            self.canvas_view.show_toast("Transform Mode Active — Pinch Both Hands to Manipulate")
        self._refresh_if_worker_idle()

    def _toggle_transform_mode(self) -> None:
        target = (
            ToolMode.SELECT if self.engine.active_tool == ToolMode.TRANSFORM else ToolMode.TRANSFORM
        )
        self._on_tool_selected(target)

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
        self._refresh_if_worker_idle()

    def _set_dark_studio_enabled(self, enabled: bool) -> None:
        active = self.engine.set_dark_studio_enabled(enabled)
        self.floating_toolbar.set_dark_studio_active(active)
        self.side_panel.sync_dark_studio(active)
        self.canvas_view.show_toast(
            "Dark Tracking Studio Enabled — Camera Feed Hidden"
            if active
            else "Camera Feed Mode Restored"
        )
        self._refresh_if_worker_idle()

    def _toggle_dark_studio(self) -> None:
        self._set_dark_studio_enabled(not self.engine.dark_studio_enabled)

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
        if self.engine.undo():
            self._sync_all_selection_views()
            self.canvas_view.show_toast("Undo")
            self._refresh_if_worker_idle()

    def _redo(self) -> None:
        if self.engine.redo():
            self._sync_all_selection_views()
            self.canvas_view.show_toast("Redo")
            self._refresh_if_worker_idle()

    def _clear_canvas(self) -> None:
        if self.engine.scene.clear():
            if self.engine.active_tool == ToolMode.TRANSFORM:
                self.engine.set_tool(ToolMode.SELECT)
                self.floating_toolbar.set_active_tool(ToolMode.SELECT)
            self._sync_all_selection_views()
            self.canvas_view.show_toast("Canvas Cleared")
            self._refresh_if_worker_idle()

    def _delete_selected(self) -> None:
        if self.engine.shape_manipulator.delete_selected(self.engine.scene):
            if self.engine.active_tool == ToolMode.TRANSFORM:
                self.engine.set_tool(ToolMode.SELECT)
                self.floating_toolbar.set_active_tool(ToolMode.SELECT)
            self._sync_all_selection_views()
            self.canvas_view.show_toast("Deleted Selected Object")
            self._refresh_if_worker_idle()

    def _duplicate_selected(self) -> None:
        cloned = self.engine.duplicate_selected()
        if cloned is not None:
            self._sync_all_selection_views()
            self.canvas_view.show_toast(f"Duplicated {cloned.shape_type.value.title()}")
            self._refresh_if_worker_idle()

    def _revert_selected_to_freehand(self) -> None:
        if self.engine.revert_selected_shape_to_freehand():
            self._sync_all_selection_views()
            self.canvas_view.show_toast("Restored Original Freehand Stroke")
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
            if self.engine.camera.is_demo_mode:
                msg = self.engine.camera.last_error or "Camera unavailable — using Demo Backdrop"
                self.canvas_view.show_toast(msg, 3200)
            else:
                self.canvas_view.show_toast("Live Camera Connected")
        else:
            err = self.engine.camera.last_error or "Camera unavailable — check connection."
            self.canvas_view.show_toast(err, 3500)

    def _switch_to_demo(self) -> None:
        self.engine.camera.switch_to_demo()
        self.canvas_view.show_toast("Switched to Studio Demo Backdrop")

    def _toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _on_escape(self) -> None:
        if not self.calibration_panel.isHidden():
            self.calibration_panel._on_close_clicked()
        elif self.color_studio.isVisible():
            self.set_color_studio_visible(False)
        elif self.engine.active_tool == ToolMode.TRANSFORM:
            if self.engine.cancel_transform():
                self.canvas_view.show_toast("Transform Cancelled — Original Restored")
            else:
                self._on_tool_selected(ToolMode.SELECT)
            self._sync_all_selection_views()
            self._refresh_if_worker_idle()
        else:
            self.engine.shape_manipulator.clear_selection(self.engine.scene)
            self._sync_all_selection_views()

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
        self.calibration_panel.apply_theme(tokens)
        self.selection_bar.apply_theme(tokens)

    def _sync_feedback_settings(self) -> None:
        self.canvas_view.set_action_hud_enabled(
            self.engine.settings.feedback.show_gesture_action_hud
        )

    def open_calibration_wizard(self) -> None:
        if self.color_studio.isVisible():
            self.set_color_studio_visible(False)
        snap = self.engine.start_calibration()
        self.calibration_panel.update_from_snapshot(snap)
        self.calibration_panel.show()
        self.calibration_panel.raise_()
        self._layout_floating_panels()

    def _restart_calibration(self) -> None:
        snap = self.engine.start_calibration()
        self.calibration_panel.update_from_snapshot(snap)

    def _reset_calibration(self) -> None:
        self.engine.reset_calibration()
        self.side_panel.sync_from_engine()
        self.calibration_panel.update_from_snapshot(self.engine.calibrator.snapshot())
        self.canvas_view.show_toast("Calibration defaults restored")

    def _cancel_calibration(self) -> None:
        snap = self.engine.cancel_calibration()
        self.calibration_panel.update_from_snapshot(snap)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        LOGGER.info("MainWindow closing...")
        self._teardown_worker()
        self.engine.shutdown()
        super().closeEvent(event)
