"""Organized Glass Side Inspector covering Drawing, Shapes, Effects, Camera, Themes & Settings."""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from kaido_studio.camera_fx.filters import CAMERA_FILTER_LABELS
from kaido_studio.core.engine import StudioEngine
from kaido_studio.core.models import (
    ActionType,
    CameraFilterMode,
    EffectType,
    GestureType,
    Point2D,
    RGBAColor,
    ShapeType,
    SmoothingMethod,
    ThemeMode,
    ToolMode,
)
from kaido_studio.shapes.manipulator import create_preset_shape
from kaido_studio.ui.themes import ThemeTokens
from kaido_studio.ui.widgets.glass_panel import GlassPanel

EFFECT_LABELS: dict[EffectType, str] = {
    EffectType.PARTICLE_TRAIL: "Particle Trail",
    EffectType.NEON_GLOW: "Neon Glow",
    EffectType.RAINBOW_TRAIL: "Rainbow Trail",
    EffectType.MAGIC_AURA: "Magic Aura",
    EffectType.SPIRAL_PARTICLES: "Spiral Vortex",
    EffectType.LIGHT_TRAILS: "Light Trails",
    EffectType.HAND_MOVEMENT: "Kinetic Hand Burst",
}


class StudioSidePanel(GlassPanel):
    """Collapsible glass inspector with organized sections for all Creative Studio subsystems."""

    theme_changed = QtCore.Signal(object, object, float)  # ThemeMode, accent_hex, glass_opacity
    retry_camera_requested = QtCore.Signal()
    demo_mode_requested = QtCore.Signal()
    settings_saved = QtCore.Signal(str)
    open_color_studio_requested = QtCore.Signal()

    def __init__(self, engine: StudioEngine, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("StudioSidePanel")
        self.engine = engine
        self.setFixedWidth(352)
        self._effect_widgets: dict[EffectType, dict[str, QtWidgets.QWidget]] = {}
        self._cam_mode_buttons: dict[CameraFilterMode, QtWidgets.QPushButton] = {}
        self._theme_buttons: dict[ThemeMode, QtWidgets.QPushButton] = {}
        self._build_ui()
        self.sync_from_engine()

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        hdr = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("Studio Inspector")
        title.setStyleSheet("font-size: 15px; font-weight: 700;")
        subtitle = QtWidgets.QLabel("KAIDO CREATIVE")
        subtitle.setProperty("role", "sectionTitle")
        hdr.addWidget(title)
        hdr.addStretch()
        hdr.addWidget(subtitle)
        root.addLayout(hdr)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.tabBar().setUsesScrollButtons(False)
        self.tabs.tabBar().setExpanding(True)
        self.tabs.addTab(self._wrap_scroll(self._build_draw_shapes_tab()), "Draw")
        self.tabs.addTab(self._wrap_scroll(self._build_effects_tab()), "Effects")
        self.tabs.addTab(self._wrap_scroll(self._build_camera_tab()), "Camera")
        self.tabs.addTab(self._wrap_scroll(self._build_themes_tab()), "Themes")
        self.tabs.addTab(self._wrap_scroll(self._build_settings_tab()), "Gestures")
        root.addWidget(self.tabs, 1)

    @staticmethod
    def _wrap_scroll(widget: QtWidgets.QWidget) -> QtWidgets.QScrollArea:
        area = QtWidgets.QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        widget.setObjectName("InspectorScrollContent")
        widget.setStyleSheet("QWidget#InspectorScrollContent { background: transparent; }")
        area.setWidget(widget)
        return area

    # ------------------------------------------------------------------
    # Tab 1: Drawing Settings, Shape Stamps & Selected Object Inspector
    # ------------------------------------------------------------------

    def _build_draw_shapes_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setSpacing(10)

        draw_card = self._card("DRAWING SETTINGS")
        dc_lay = draw_card.layout()

        self.brush_slider, self.brush_lbl = self._slider_row(
            dc_lay, "Brush", 1, 60, self.engine.colors.brush_size, "px"
        )
        self.brush_slider.valueChanged.connect(self._on_brush_changed)

        self.eraser_slider, self.eraser_lbl = self._slider_row(
            dc_lay, "Eraser", 6, 100, self.engine.colors.eraser_size, "px"
        )
        self.eraser_slider.valueChanged.connect(self._on_eraser_changed)

        self.opacity_slider, self.opacity_lbl = self._slider_row(
            dc_lay, "Opacity", 5, 100, int(round(self.engine.colors.opacity * 100)), "%"
        )
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)

        smooth_row = QtWidgets.QHBoxLayout()
        smooth_row.addWidget(QtWidgets.QLabel("Smoothing"))
        self.smooth_combo = QtWidgets.QComboBox()
        self.smooth_combo.addItem("One Euro Filter (Recommended)", SmoothingMethod.ONE_EURO)
        self.smooth_combo.addItem("Kalman Filter 2D", SmoothingMethod.KALMAN)
        self.smooth_combo.addItem("Moving Average", SmoothingMethod.MOVING_AVERAGE)
        self.smooth_combo.currentIndexChanged.connect(self._on_smoothing_changed)
        smooth_row.addWidget(self.smooth_combo, 1)
        dc_lay.addLayout(smooth_row)

        self.auto_shape_chk = QtWidgets.QCheckBox("Auto Geometric Shape Correction")
        self.auto_shape_chk.setChecked(self.engine.settings.drawing.auto_shape_correction)
        self.auto_shape_chk.toggled.connect(self.engine.set_auto_shape_correction)
        dc_lay.addWidget(self.auto_shape_chk)

        self.shape_conf_slider, self.shape_conf_lbl = self._slider_row(
            dc_lay,
            "Shape Strict",
            40,
            95,
            int(round(self.engine.settings.drawing.shape_confidence_threshold * 100)),
            "%",
        )
        self.shape_conf_slider.valueChanged.connect(self._on_shape_conf_changed)

        open_col_btn = QtWidgets.QPushButton("Open Color Studio Wheel")
        open_col_btn.setProperty("variant", "primary")
        open_col_btn.clicked.connect(self.open_color_studio_requested.emit)
        dc_lay.addWidget(open_col_btn)
        lay.addWidget(draw_card)

        # Quick Shape Insertion
        shape_card = self._card("QUICK INSERT SHAPES")
        sc_lay = shape_card.layout()
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(6)
        stamps = [
            ("Line", ShapeType.LINE),
            ("Circle", ShapeType.CIRCLE),
            ("Square", ShapeType.SQUARE),
            ("Rectangle", ShapeType.RECTANGLE),
            ("Triangle", ShapeType.TRIANGLE),
        ]
        for idx, (label, stype) in enumerate(stamps):
            btn = QtWidgets.QPushButton(label)
            btn.clicked.connect(lambda _=False, s=stype: self._stamp_shape(s))
            grid.addWidget(btn, idx // 2, idx % 2)
        sc_lay.addLayout(grid)
        lay.addWidget(shape_card)

        # Selected Object Inspector
        sel_card = self._card("SELECTED OBJECT")
        sl_lay = sel_card.layout()
        self.sel_info_lbl = QtWidgets.QLabel("No object selected. Use Select tool or Pinch.")
        self.sel_info_lbl.setWordWrap(True)
        self.sel_info_lbl.setProperty("role", "muted")
        sl_lay.addWidget(self.sel_info_lbl)

        self.sel_rot_slider, self.sel_rot_lbl = self._slider_row(sl_lay, "Rotate", 0, 360, 0, "°")
        self.sel_rot_slider.valueChanged.connect(self._on_selected_rotate)

        sel_actions = QtWidgets.QHBoxLayout()
        scale_up = QtWidgets.QPushButton("Size +")
        scale_up.clicked.connect(lambda: self._scale_selected(1.15))
        scale_dn = QtWidgets.QPushButton("Size -")
        scale_dn.clicked.connect(lambda: self._scale_selected(0.87))
        recolor = QtWidgets.QPushButton("Apply Color")
        recolor.clicked.connect(self.engine.apply_color_to_selection)
        sel_actions.addWidget(scale_up)
        sel_actions.addWidget(scale_dn)
        sel_actions.addWidget(recolor)
        sl_lay.addLayout(sel_actions)

        self.delete_sel_btn = QtWidgets.QPushButton("Delete Selected Object")
        self.delete_sel_btn.setProperty("variant", "danger")
        self.delete_sel_btn.clicked.connect(self._delete_selected)
        sl_lay.addWidget(self.delete_sel_btn)

        lay.addWidget(sel_card)
        lay.addStretch()
        return page

    # ------------------------------------------------------------------
    # Tab 2: Visual Effects Engine Controls
    # ------------------------------------------------------------------

    def _build_effects_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setSpacing(10)

        master_card = self._card("VISUAL EFFECTS ENGINE")
        mc_lay = master_card.layout()
        self.master_fx_chk = QtWidgets.QCheckBox("Enable Real-Time Visual Effects")
        self.master_fx_chk.setChecked(self.engine.effects.master_enabled)
        self.master_fx_chk.toggled.connect(self._on_master_fx_toggled)
        mc_lay.addWidget(self.master_fx_chk)
        lay.addWidget(master_card)

        for eff_type in EffectType:
            cfg = self.engine.effects.get_config(eff_type)
            card = self._card(EFFECT_LABELS[eff_type].upper())
            c_lay = card.layout()

            top_row = QtWidgets.QHBoxLayout()
            chk = QtWidgets.QCheckBox("Enabled")
            chk.setChecked(cfg.enabled)
            chk.toggled.connect(
                lambda checked, et=eff_type: self.engine.set_effect_enabled(et, checked)
            )

            col_btn = QtWidgets.QPushButton("Color")
            col_btn.setFixedWidth(72)
            col_btn.setStyleSheet(
                f"background-color: {cfg.color.to_hex()}; color: #0F172A; font-weight: 700;"
            )
            col_btn.clicked.connect(
                lambda _=False, et=eff_type, b=col_btn: self._pick_effect_color(et, b)
            )
            top_row.addWidget(chk)
            top_row.addStretch()
            top_row.addWidget(col_btn)
            c_lay.addLayout(top_row)

            int_s, int_l = self._slider_row(
                c_lay, "Intensity", 10, 150, int(round(cfg.intensity * 100)), "%"
            )
            spd_s, spd_l = self._slider_row(
                c_lay, "Speed", 20, 250, int(round(cfg.speed * 100)), "%"
            )
            cnt_s, cnt_l = self._slider_row(c_lay, "Count", 1, 20, cfg.particle_count, "")
            sz_s, sz_l = self._slider_row(c_lay, "Size", 1, 14, int(round(cfg.size)), "px")
            life_s, life_l = self._slider_row(
                c_lay, "Lifetime", 15, 200, int(round(cfg.lifetime * 100)), "%"
            )
            op_s, op_l = self._slider_row(
                c_lay, "Opacity", 10, 100, int(round(cfg.opacity * 100)), "%"
            )

            def _bind(
                et: EffectType,
                is_: QtWidgets.QSlider,
                ss_: QtWidgets.QSlider,
                cs_: QtWidgets.QSlider,
                szs_: QtWidgets.QSlider,
                ls_: QtWidgets.QSlider,
                os_: QtWidgets.QSlider,
            ):
                def _apply(_val: int = 0) -> None:
                    cur = self.engine.effects.get_config(et)
                    cur.intensity = is_.value() / 100.0
                    cur.speed = ss_.value() / 100.0
                    cur.particle_count = cs_.value()
                    cur.size = float(szs_.value())
                    cur.lifetime = ls_.value() / 100.0
                    cur.opacity = os_.value() / 100.0
                    self.engine.set_effect_config(et, cur)

                for s in (is_, ss_, cs_, szs_, ls_, os_):
                    s.valueChanged.connect(_apply)

            _bind(eff_type, int_s, spd_s, cnt_s, sz_s, life_s, op_s)
            self._effect_widgets[eff_type] = {"chk": chk, "color_btn": col_btn}
            lay.addWidget(card)

        lay.addStretch()
        return page

    # ------------------------------------------------------------------
    # Tab 3: Camera Visual Modes & Feed Controls
    # ------------------------------------------------------------------

    def _build_camera_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setSpacing(10)

        modes_card = self._card("CAMERA VISUAL MODES")
        mc_lay = modes_card.layout()
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(6)

        for idx, mode in enumerate(CameraFilterMode):
            btn = QtWidgets.QPushButton(CAMERA_FILTER_LABELS[mode].replace("&", "&&"))
            btn.setCheckable(True)
            btn.clicked.connect(lambda _=False, m=mode: self._select_camera_mode(m))
            self._cam_mode_buttons[mode] = btn
            grid.addWidget(btn, idx // 2, idx % 2)
        mc_lay.addLayout(grid)

        self.filter_int_slider, self.filter_int_lbl = self._slider_row(
            mc_lay, "Filter Mix", 0, 100, int(round(self.engine.camera_fx.intensity * 100)), "%"
        )
        self.filter_int_slider.valueChanged.connect(self._on_filter_intensity)
        lay.addWidget(modes_card)

        feed_card = self._card("CAMERA FEED & OVERLAYS")
        fc_lay = feed_card.layout()
        self.mirror_chk = QtWidgets.QCheckBox("Mirror Camera Horizontally")
        self.mirror_chk.setChecked(self.engine.camera.mirror)
        self.mirror_chk.toggled.connect(self._on_mirror_toggled)

        self.landmarks_chk = QtWidgets.QCheckBox("Show Hand Skeleton Landmarks")
        self.landmarks_chk.setChecked(self.engine.show_landmarks)
        self.landmarks_chk.toggled.connect(lambda c: setattr(self.engine, "show_landmarks", c))

        self.hud_chk = QtWidgets.QCheckBox("Show Gesture Cursor && HUD")
        self.hud_chk.setChecked(self.engine.show_hud)
        self.hud_chk.toggled.connect(lambda c: setattr(self.engine, "show_hud", c))

        self.hand_ctrl_chk = QtWidgets.QCheckBox("Enable Hand Gesture Control")
        self.hand_ctrl_chk.setChecked(self.engine.hand_control_enabled)
        self.hand_ctrl_chk.toggled.connect(
            lambda c: setattr(self.engine, "hand_control_enabled", c)
        )

        btn_row = QtWidgets.QHBoxLayout()
        retry_btn = QtWidgets.QPushButton("Reconnect Camera")
        retry_btn.clicked.connect(self.retry_camera_requested.emit)
        demo_btn = QtWidgets.QPushButton("Demo Backdrop")
        demo_btn.clicked.connect(self.demo_mode_requested.emit)
        btn_row.addWidget(retry_btn)
        btn_row.addWidget(demo_btn)

        for w in (self.mirror_chk, self.landmarks_chk, self.hud_chk, self.hand_ctrl_chk):
            fc_lay.addWidget(w)
        fc_lay.addLayout(btn_row)
        lay.addWidget(feed_card)
        lay.addStretch()
        return page

    # ------------------------------------------------------------------
    # Tab 4: Themes & Glass Customization
    # ------------------------------------------------------------------

    def _build_themes_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setSpacing(10)

        theme_card = self._card("INTERFACE THEME")
        tc_lay = theme_card.layout()
        for mode, label in (
            (ThemeMode.DARK_GLASS, "Dark Glass (Obsidian)"),
            (ThemeMode.LIGHT_GLASS, "Light Glass (Frosted)"),
            (ThemeMode.NEON_CYBER, "Neon Cyber (Futuristic)"),
        ):
            btn = QtWidgets.QPushButton(label)
            btn.setCheckable(True)
            btn.clicked.connect(lambda _=False, m=mode: self._apply_theme_choice(mode=m))
            self._theme_buttons[mode] = btn
            tc_lay.addWidget(btn)
        lay.addWidget(theme_card)

        custom_card = self._card("CUSTOMIZATION")
        cc_lay = custom_card.layout()
        acc_lbl = QtWidgets.QLabel("Accent Highlight")
        cc_lay.addWidget(acc_lbl)
        acc_row = QtWidgets.QHBoxLayout()
        for hex_c in ("#38BDF8", "#A855F7", "#EC4899", "#22C55E", "#F59E0B", "#0284C7"):
            b = QtWidgets.QPushButton()
            b.setFixedSize(28, 28)
            b.setStyleSheet(
                f"background-color: {hex_c}; border-radius: 14px; border: 2px solid #FFFFFF;"
            )
            b.clicked.connect(lambda _=False, h=hex_c: self._apply_theme_choice(accent_hex=h))
            acc_row.addWidget(b)
        acc_row.addStretch()
        cc_lay.addLayout(acc_row)

        self.glass_op_slider, self.glass_op_lbl = self._slider_row(
            cc_lay,
            "Glass Alpha",
            40,
            96,
            int(round(self.engine.settings.ui.glass_opacity * 100)),
            "%",
        )
        self.glass_op_slider.valueChanged.connect(
            lambda v: self._apply_theme_choice(glass_opacity=v / 100.0)
        )
        lay.addWidget(custom_card)
        lay.addStretch()
        return page

    # ------------------------------------------------------------------
    # Tab 5: Gestures & Application Settings
    # ------------------------------------------------------------------

    def _build_settings_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setSpacing(10)

        thresh_card = self._card("GESTURE CALIBRATION & STABILIZATION")
        gc_lay = thresh_card.layout()

        self.pinch_slider, _ = self._slider_row(
            gc_lay,
            "Pinch Enter",
            20,
            65,
            int(round(self.engine.settings.gestures.pinch_enter_ratio * 100)),
            "%",
        )
        self.pinch_slider.valueChanged.connect(self._on_gesture_settings_changed)

        self.stab_slider, _ = self._slider_row(
            gc_lay, "Stabilize", 1, 10, self.engine.settings.gestures.stabilization_frames, "f"
        )
        self.stab_slider.valueChanged.connect(self._on_gesture_settings_changed)

        self.cool_slider, _ = self._slider_row(
            gc_lay,
            "Cooldown",
            2,
            30,
            int(round(self.engine.settings.gestures.cooldown_seconds * 10)),
            "ds",
        )
        self.cool_slider.valueChanged.connect(self._on_gesture_settings_changed)
        lay.addWidget(thresh_card)

        map_card = self._card("CONFIGURABLE GESTURE MAPPINGS")
        mp_lay = map_card.layout()
        self._mapping_combos: dict[GestureType, QtWidgets.QComboBox] = {}
        mappable = (
            (GestureType.DRAW, "Index Point"),
            (GestureType.HOVER_SELECT, "2 Fingers"),
            (GestureType.PINCH_DRAG, "Thumb-Index Pinch"),
            (GestureType.ERASE, "Closed Fist"),
            (GestureType.COLOR_PANEL, "3 Fingers"),
            (GestureType.EFFECT_TOGGLE, "4 Fingers"),
            (GestureType.OPEN_PALM, "Open Palm (5)"),
        )
        for gtype, g_label in mappable:
            row = QtWidgets.QHBoxLayout()
            lbl = QtWidgets.QLabel(g_label)
            lbl.setFixedWidth(115)
            combo = QtWidgets.QComboBox()
            for act in ActionType:
                combo.addItem(act.value.replace("_", " ").title(), act)
            cur_act = self.engine.gestures.get_action_for_gesture(gtype)
            idx = combo.findData(cur_act)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            combo.currentIndexChanged.connect(
                lambda _i, gt=gtype, cb=combo: self.engine.gestures.set_mapping(
                    gt, cb.currentData()
                )
            )
            self._mapping_combos[gtype] = combo
            row.addWidget(lbl)
            row.addWidget(combo, 1)
            mp_lay.addLayout(row)
        lay.addWidget(map_card)

        app_card = self._card("SETTINGS PERSISTENCE")
        ac_lay = app_card.layout()
        row = QtWidgets.QHBoxLayout()
        save_btn = QtWidgets.QPushButton("Save Settings")
        save_btn.setProperty("variant", "primary")
        save_btn.clicked.connect(self._save_settings)
        reset_btn = QtWidgets.QPushButton("Reset Defaults")
        reset_btn.clicked.connect(self._reset_settings)
        row.addWidget(save_btn)
        row.addWidget(reset_btn)
        ac_lay.addLayout(row)
        lay.addWidget(app_card)

        lay.addStretch()
        return page

    # ------------------------------------------------------------------
    # Helpers & Slots
    # ------------------------------------------------------------------

    @staticmethod
    def _card(title: str) -> QtWidgets.QFrame:
        frame = QtWidgets.QFrame()
        frame.setProperty("glassCard", True)
        lay = QtWidgets.QVBoxLayout(frame)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)
        lbl = QtWidgets.QLabel(title)
        lbl.setProperty("role", "sectionTitle")
        lay.addWidget(lbl)
        return frame

    @staticmethod
    def _slider_row(
        parent_layout: QtWidgets.QLayout,
        label_text: str,
        minimum: int,
        maximum: int,
        initial: int,
        suffix: str,
    ) -> tuple[QtWidgets.QSlider, QtWidgets.QLabel]:
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        lbl = QtWidgets.QLabel(label_text)
        lbl.setFixedWidth(74)
        slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setValue(initial)
        val_lbl = QtWidgets.QLabel(f"{initial}{suffix}")
        val_lbl.setFixedWidth(42)
        val_lbl.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
        )
        slider.valueChanged.connect(lambda v, vl=val_lbl, s=suffix: vl.setText(f"{v}{s}"))
        row.addWidget(lbl)
        row.addWidget(slider, 1)
        row.addWidget(val_lbl)
        parent_layout.addLayout(row)
        return slider, val_lbl

    def _on_brush_changed(self, value: int) -> None:
        self.engine.colors.set_brush_size(value)

    def _on_eraser_changed(self, value: int) -> None:
        self.engine.colors.set_eraser_size(value)

    def _on_opacity_changed(self, value: int) -> None:
        self.engine.colors.set_opacity(value / 100.0)

    def _on_smoothing_changed(self) -> None:
        method = self.smooth_combo.currentData()
        if isinstance(method, SmoothingMethod):
            self.engine.set_smoothing_method(method)

    def _on_shape_conf_changed(self, value: int) -> None:
        th = value / 100.0
        self.engine.settings.drawing.shape_confidence_threshold = th
        self.engine.shape_recognizer.confidence_threshold = th

    def _stamp_shape(self, shape_type: ShapeType) -> None:
        style = self.engine.colors.build_drawing_style(
            glow=self.engine.effects.is_enabled(EffectType.NEON_GLOW),
            rainbow=self.engine.effects.is_enabled(EffectType.RAINBOW_TRAIL),
        )
        shape = create_preset_shape(
            shape_type,
            Point2D(0.5, 0.5),
            0.26,
            style,
            aspect_ratio=self.engine.shape_recognizer.aspect_ratio,
        )
        self.engine.scene.add_object(shape)
        self.engine.shape_manipulator.select_object(self.engine.scene, shape.id)
        self.engine.set_tool(ToolMode.SELECT)
        self.sync_selection_info()

    def _on_selected_rotate(self, deg: int) -> None:
        sel = self.engine.shape_manipulator.get_selected(self.engine.scene)
        if sel is not None:
            self.engine.shape_manipulator.set_object_rotation(
                self.engine.scene, sel.id, float(deg), record_undo=False
            )

    def _scale_selected(self, factor: float) -> None:
        sel = self.engine.shape_manipulator.get_selected(self.engine.scene)
        if sel is not None:
            self.engine.shape_manipulator.resize_object(self.engine.scene, sel.id, factor, factor)

    def _delete_selected(self) -> None:
        if self.engine.shape_manipulator.delete_selected(self.engine.scene):
            self.sync_selection_info()

    def _on_master_fx_toggled(self, checked: bool) -> None:
        self.engine.effects.master_enabled = checked
        if not checked:
            self.engine.effects.clear_runtime_particles()

    def _pick_effect_color(self, eff_type: EffectType, btn: QtWidgets.QPushButton) -> None:
        cfg = self.engine.effects.get_config(eff_type)
        col = QtWidgets.QColorDialog.getColor(
            QtGui.QColor(cfg.color.r, cfg.color.g, cfg.color.b),
            self,
            f"Choose {EFFECT_LABELS[eff_type]} Color",
        )
        if col.isValid():
            cfg.color = RGBAColor(col.red(), col.green(), col.blue(), 255)
            self.engine.set_effect_config(eff_type, cfg)
            btn.setStyleSheet(
                f"background-color: {cfg.color.to_hex()}; color: #0F172A; font-weight: 700;"
            )

    def _select_camera_mode(self, mode: CameraFilterMode) -> None:
        self.engine.set_camera_filter(mode)
        for m, b in self._cam_mode_buttons.items():
            b.setChecked(m == mode)

    def _on_filter_intensity(self, value: int) -> None:
        self.engine.camera_fx.set_intensity(value / 100.0)
        self.engine.settings.camera.filter_intensity = value / 100.0

    def _on_mirror_toggled(self, checked: bool) -> None:
        self.engine.camera.mirror = checked
        self.engine.settings.camera.mirror = checked

    def _apply_theme_choice(
        self,
        mode: ThemeMode | None = None,
        accent_hex: str | None = None,
        glass_opacity: float | None = None,
    ) -> None:
        ui = self.engine.settings.ui
        new_mode = mode or ui.theme
        if mode is not None and accent_hex is None:
            default_accents = {
                ThemeMode.DARK_GLASS: "#38BDF8",
                ThemeMode.LIGHT_GLASS: "#0284C7",
                ThemeMode.NEON_CYBER: "#D946EF",
            }
            new_acc = default_accents[new_mode]
        else:
            new_acc = accent_hex if accent_hex is not None else ui.accent_hex
        new_op = glass_opacity if glass_opacity is not None else ui.glass_opacity
        ui.theme = new_mode
        ui.accent_hex = new_acc
        ui.glass_opacity = new_op
        for m, b in self._theme_buttons.items():
            b.setChecked(m == new_mode)
        self.theme_changed.emit(new_mode, new_acc, new_op)

    def _on_gesture_settings_changed(self) -> None:
        g = self.engine.settings.gestures
        g.pinch_enter_ratio = self.pinch_slider.value() / 100.0
        g.pinch_exit_ratio = min(0.95, g.pinch_enter_ratio + 0.14)
        g.stabilization_frames = self.stab_slider.value()
        g.cooldown_seconds = self.cool_slider.value() / 10.0
        self.engine.gestures.update_settings(g)

    def _save_settings(self) -> None:
        path = self.engine.settings_manager.save()
        self.settings_saved.emit(f"Settings saved to {path.name}")

    def _reset_settings(self) -> None:
        self.engine.settings = self.engine.settings_manager.reset()
        self.engine.gestures.update_settings(self.engine.settings.gestures)
        self.sync_from_engine()
        self._apply_theme_choice(
            mode=self.engine.settings.ui.theme,
            accent_hex=self.engine.settings.ui.accent_hex,
            glass_opacity=self.engine.settings.ui.glass_opacity,
        )
        self.settings_saved.emit("Settings reset to defaults")

    def sync_from_engine(self) -> None:
        self.brush_slider.setValue(self.engine.colors.brush_size)
        self.eraser_slider.setValue(self.engine.colors.eraser_size)
        self.opacity_slider.setValue(int(round(self.engine.colors.opacity * 100)))
        idx = self.smooth_combo.findData(self.engine.settings.drawing.smoothing_method)
        if idx >= 0:
            self.smooth_combo.setCurrentIndex(idx)
        for m, b in self._cam_mode_buttons.items():
            b.setChecked(m == self.engine.camera_fx.mode)
        for m, b in self._theme_buttons.items():
            b.setChecked(m == self.engine.settings.ui.theme)
        self.master_fx_chk.setChecked(self.engine.effects.master_enabled)
        self.sync_selection_info()

    def sync_selection_info(self) -> None:
        sel = self.engine.shape_manipulator.get_selected(self.engine.scene)
        if sel is None:
            self.sel_info_lbl.setText("No object selected. Use Select tool or Pinch.")
            self.delete_sel_btn.setEnabled(False)
            self.sel_rot_slider.setEnabled(False)
        else:
            name = sel.shape_type.value.title()
            self.sel_info_lbl.setText(f"Selected: {name} (#{sel.id[:6]})")
            self.delete_sel_btn.setEnabled(True)
            self.sel_rot_slider.setEnabled(True)
            self.sel_rot_slider.blockSignals(True)
            self.sel_rot_slider.setValue(int(round(sel.rotation_deg)) % 360)
            self.sel_rot_slider.blockSignals(False)

    def apply_theme(self, tokens: ThemeTokens) -> None:
        self.apply_shadow_color(tokens.shadow_rgba)
