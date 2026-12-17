"""Organized Glass Side Inspector covering Drawing, Shapes, Effects, Camera, Themes & Hands."""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from kaido_studio.camera_fx.filters import CAMERA_FILTER_LABELS
from kaido_studio.core.engine import StudioEngine
from kaido_studio.core.models import (
    THREE_D_SHAPE_TYPES,
    ActionType,
    BrushStyle,
    CameraFilterMode,
    EffectType,
    FreehandStroke,
    GeometricShape,
    GestureType,
    HandRole,
    PerformanceProfile,
    Point2D,
    RGBAColor,
    ShapeType,
    SmoothingMethod,
    ThemeMode,
    ToolMode,
)
from kaido_studio.shapes.manipulator import create_preset_shape
from kaido_studio.ui.icons import make_icon
from kaido_studio.ui.themes import ThemeTokens
from kaido_studio.ui.widgets.gesture_ui_bridge import (
    UIHoverHit,
    find_interactive_child,
    trigger_widget_at_point,
    widget_target_identity,
)
from kaido_studio.ui.widgets.glass_panel import GlassPanel
from kaido_studio.ui.widgets.inspector_sections import (
    CollapsibleCard,
    GlassComboBox,
    NoWheelSlider,
    format_tooltip,
)

ACTION_DISPLAY_NAMES: dict[ActionType, str] = {
    ActionType.NONE: "None (Disabled)",
    ActionType.DRAW: "Draw Stroke",
    ActionType.CURSOR_SELECT: "Select Cursor (Hover / Dwell)",
    ActionType.GRAB_MOVE: "Grab, Move + Click UI (Pinch)",
    ActionType.ERASE: "Hold Fist to Erase",
    ActionType.TOGGLE_ERASER: "Toggle Eraser Mode (Fist)",
    ActionType.TOGGLE_COLOR_PANEL: "Toggle Color Studio",
    ActionType.TOGGLE_EFFECTS: "Toggle Visual Effects",
    ActionType.TOGGLE_TRANSFORM: "Toggle 2-Hand Transform",
    ActionType.SPIRAL_ENERGY: "Spiral Aura Effect",
    ActionType.CLEAR_CANVAS: "Clear Canvas",
    ActionType.CONFIRM_ACTION: "Confirm Selection",
}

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
    hand_roles_changed = QtCore.Signal()
    dark_studio_toggled = QtCore.Signal(bool)
    transform_mode_requested = QtCore.Signal()
    calibration_requested = QtCore.Signal()
    feedback_settings_changed = QtCore.Signal()
    duplicate_selected_requested = QtCore.Signal()
    revert_freehand_requested = QtCore.Signal()
    drawing_style_changed = QtCore.Signal()
    mirror_draw_changed = QtCore.Signal(bool)
    toggle_selected_3d_requested = QtCore.Signal()
    tilt_selected_3d_requested = QtCore.Signal(float, float)
    flip_selected_requested = QtCore.Signal(bool)
    reset_orientation_requested = QtCore.Signal()
    bring_front_requested = QtCore.Signal()
    send_back_requested = QtCore.Signal()

    def __init__(self, engine: StudioEngine, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent, shadow=False)
        self.setObjectName("StudioSidePanel")
        self.engine = engine
        self.setFixedWidth(366)
        self._effect_widgets: dict[EffectType, dict[str, QtWidgets.QWidget]] = {}
        self._cam_mode_buttons: dict[CameraFilterMode, QtWidgets.QPushButton] = {}
        self._theme_buttons: dict[ThemeMode, QtWidgets.QPushButton] = {}
        self._cards: list[CollapsibleCard] = []
        self._combos: list[GlassComboBox] = []
        self._sec_cap_checks: dict[str, QtWidgets.QCheckBox] = {}
        self._last_active_hand_lbl: str = ""
        self._tab_icons: list[str] = ["brush", "sparkles", "camera", "theme", "hand"]
        self._build_ui()
        self.sync_from_engine()

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(9)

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
        self.tabs.tabBar().setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.tabs.setIconSize(QtCore.QSize(13, 13))
        self.tabs.addTab(self._wrap_scroll(self._build_draw_shapes_tab()), "Draw")
        self.tabs.addTab(self._wrap_scroll(self._build_effects_tab()), "FX")
        self.tabs.addTab(self._wrap_scroll(self._build_camera_tab()), "Cam")
        self.tabs.addTab(self._wrap_scroll(self._build_themes_tab()), "Style")
        self.tabs.addTab(self._wrap_scroll(self._build_settings_tab()), "Hands")
        root.addWidget(self.tabs, 1)

    @staticmethod
    def _wrap_scroll(widget: QtWidgets.QWidget) -> QtWidgets.QScrollArea:
        area = QtWidgets.QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        widget.setObjectName("InspectorScrollContent")
        if widget.layout() is not None:
            widget.layout().setContentsMargins(2, 2, 10, 8)
        area.setWidget(widget)
        return area

    def _section_card(
        self,
        title: str,
        *,
        icon_name: str = "sliders",
        collapsible: bool = True,
        expanded: bool = True,
    ) -> CollapsibleCard:
        card = CollapsibleCard(
            title, icon_name=icon_name, collapsible=collapsible, expanded=expanded
        )
        self._cards.append(card)
        return card

    def _glass_combo(self) -> GlassComboBox:
        cb = GlassComboBox()
        self._combos.append(cb)
        return cb

    # ------------------------------------------------------------------
    # Tab 1: Drawing, Shape Correction Controls, Quick Insert & Selection
    # ------------------------------------------------------------------

    def _build_draw_shapes_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setSpacing(10)

        draw_card = self._section_card("Drawing Settings", icon_name="brush", collapsible=False)
        dc_lay = draw_card.body_layout

        self.brush_slider, self.brush_lbl = self._slider_row(
            dc_lay,
            "Brush",
            1,
            60,
            self.engine.colors.brush_size,
            "px",
            tip=format_tooltip(
                "Brush Size", "Stroke thickness in pixels for new paths and shapes."
            ),
        )
        self.brush_slider.valueChanged.connect(self._on_brush_changed)

        self.eraser_slider, self.eraser_lbl = self._slider_row(
            dc_lay,
            "Eraser",
            6,
            100,
            self.engine.colors.eraser_size,
            "px",
            tip=format_tooltip(
                "Spatial Eraser Size",
                "Radius used when erasing strokes or shapes.",
                shortcut="E or 2",
                gesture="Closed Fist",
            ),
        )
        self.eraser_slider.valueChanged.connect(self._on_eraser_changed)

        self.opacity_slider, self.opacity_lbl = self._slider_row(
            dc_lay,
            "Opacity",
            5,
            100,
            int(round(self.engine.colors.opacity * 100)),
            "%",
            tip=format_tooltip("Stroke Opacity", "Alpha translucency for newly drawn strokes."),
        )
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)

        smooth_row = QtWidgets.QHBoxLayout()
        smooth_row.addWidget(QtWidgets.QLabel("Smoothing"))
        self.smooth_combo = self._glass_combo()
        self.smooth_combo.addItem("One Euro Filter (Recommended)", SmoothingMethod.ONE_EURO)
        self.smooth_combo.addItem("Kalman Filter 2D", SmoothingMethod.KALMAN)
        self.smooth_combo.addItem("Moving Average", SmoothingMethod.MOVING_AVERAGE)
        self.smooth_combo.setToolTip(
            format_tooltip(
                "Stroke Smoothing Filter",
                "Reduces webcam hand jitter. One Euro keeps sharp corners crisp without lag.",
            )
        )
        self.smooth_combo.currentIndexChanged.connect(self._on_smoothing_changed)
        smooth_row.addWidget(self.smooth_combo, 1)
        dc_lay.addLayout(smooth_row)

        bstyle_row = QtWidgets.QHBoxLayout()
        bstyle_row.addWidget(QtWidgets.QLabel("Brush Style"))
        self.brush_style_combo = self._glass_combo()
        self.brush_style_combo.setObjectName("combo_brush_style")
        self.brush_style_combo.addItem("Classic 2D Vector", BrushStyle.STANDARD)
        self.brush_style_combo.addItem("3D Extruded Depth", BrushStyle.EXTRUDE_3D)
        self.brush_style_combo.addItem("3D Neon Tube", BrushStyle.NEON_TUBE_3D)
        self.brush_style_combo.setToolTip(
            format_tooltip(
                "3D Brush & Dimension Style",
                "Extrude strokes with 3D beveled walls or draw glowing volumetric 3D tubes.",
                shortcut="G",
            )
        )
        self.brush_style_combo.currentIndexChanged.connect(self._on_brush_style_changed)
        bstyle_row.addWidget(self.brush_style_combo, 1)
        dc_lay.addLayout(bstyle_row)

        self.depth_3d_slider, self.depth_3d_lbl = self._slider_row(
            dc_lay,
            "Depth 3D",
            1,
            15,
            max(1, int(round(self.engine.settings.drawing.depth_3d * 100))),
            "%",
            tip=format_tooltip(
                "3D Extrusion Depth",
                "Thickness of volumetric 3D walls on strokes and extruded shapes.",
            ),
        )
        self.depth_3d_slider.valueChanged.connect(self._on_depth_3d_changed)

        self.mirror_draw_chk = QtWidgets.QCheckBox("Mirror Symmetry Drawing")
        self.mirror_draw_chk.setObjectName("chk_mirror_draw")
        self.mirror_draw_chk.setChecked(self.engine.settings.drawing.mirror_draw)
        self.mirror_draw_chk.setToolTip(
            format_tooltip(
                "Mirror Symmetry Mode",
                "Simultaneously paints a mirrored copy across the vertical center axis.",
                shortcut="K",
            )
        )
        self.mirror_draw_chk.toggled.connect(self._on_mirror_draw_toggled)
        dc_lay.addWidget(self.mirror_draw_chk)

        open_col_btn = QtWidgets.QPushButton("Open Color Studio Wheel")
        open_col_btn.setObjectName("btn_side_open_color")
        open_col_btn.setProperty("variant", "primary")
        open_col_btn.setToolTip(
            format_tooltip(
                "Color Studio Wheel",
                "Open floating HSV color wheel, preset swatches, RGB mixer, and favorites.",
                shortcut="C",
                gesture="3 Fingers Up",
            )
        )
        open_col_btn.clicked.connect(self.open_color_studio_requested.emit)
        dc_lay.addWidget(open_col_btn)
        lay.addWidget(draw_card)

        # Shape Recognition & Correction Tuning
        rec_card = self._section_card(
            "Shape Recognition / Correction", icon_name="circle", expanded=True
        )
        rc_lay = rec_card.body_layout

        self.auto_shape_chk = QtWidgets.QCheckBox("Auto Geometric Shape Correction")
        self.auto_shape_chk.setObjectName("chk_auto_shape_correction")
        self.auto_shape_chk.setChecked(self.engine.settings.drawing.auto_shape_correction)
        self.auto_shape_chk.setToolTip(
            format_tooltip(
                "Automatic Shape Correction",
                (
                    "Snap clean lines, circles, ellipses, squares, rectangles, "
                    "triangles, polygons, and arrows."
                ),
            )
        )
        self.auto_shape_chk.toggled.connect(self.engine.set_auto_shape_correction)
        rc_lay.addWidget(self.auto_shape_chk)

        self.preserve_freehand_chk = QtWidgets.QCheckBox("Preserve Pure Freehand Mode")
        self.preserve_freehand_chk.setObjectName("chk_preserve_freehand")
        self.preserve_freehand_chk.setChecked(self.engine.settings.drawing.preserve_freehand_mode)
        self.preserve_freehand_chk.setToolTip(
            format_tooltip(
                "Preserve Freehand Mode",
                "Lock every stroke as pure freehand artwork without geometric shape conversion.",
            )
        )
        self.preserve_freehand_chk.toggled.connect(self._on_preserve_freehand_toggled)
        rc_lay.addWidget(self.preserve_freehand_chk)

        self.shape_conf_slider, self.shape_conf_lbl = self._slider_row(
            rc_lay,
            "Confidence",
            40,
            95,
            int(round(self.engine.settings.drawing.shape_confidence_threshold * 100)),
            "%",
            tip=format_tooltip(
                "Minimum Shape Confidence",
                (
                    "Higher confidence snaps only clear geometry and "
                    "preserves ambiguous freehand strokes."
                ),
            ),
        )
        self.shape_conf_slider.valueChanged.connect(self._on_shape_params_changed)

        self.rec_sens_slider, self.rec_sens_lbl = self._slider_row(
            rc_lay,
            "Sensitivity",
            50,
            150,
            int(round(self.engine.settings.drawing.recognition_sensitivity * 100)),
            "%",
            tip=format_tooltip(
                "Recognition Sensitivity",
                "Adjusts tolerance for imperfect air-drawn corners and ellipses.",
            ),
        )
        self.rec_sens_slider.valueChanged.connect(self._on_shape_params_changed)

        self.corr_strength_slider, self.corr_strength_lbl = self._slider_row(
            rc_lay,
            "Correction",
            25,
            100,
            int(round(self.engine.settings.drawing.correction_strength * 100)),
            "%",
            tip=format_tooltip(
                "Correction Strength",
                "Controls how decisively recognized contours snap into corrected vectors.",
            ),
        )
        self.corr_strength_slider.valueChanged.connect(self._on_shape_params_changed)
        lay.addWidget(rec_card)

        # Quick Shape Insertion
        shape_card = self._section_card("Quick Insert Shapes", icon_name="square", expanded=False)
        sc_lay = shape_card.body_layout
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(6)
        stamps = [
            ("Line", ShapeType.LINE, "line"),
            ("Circle", ShapeType.CIRCLE, "circle"),
            ("Ellipse", ShapeType.ELLIPSE, "ellipse"),
            ("Square", ShapeType.SQUARE, "square"),
            ("Rectangle", ShapeType.RECTANGLE, "rectangle"),
            ("Triangle", ShapeType.TRIANGLE, "triangle"),
            ("Arrow", ShapeType.ARROW, "arrow"),
            ("3D Cube", ShapeType.CUBE_3D, "cube_3d"),
            ("3D Sphere", ShapeType.SPHERE_3D, "sphere_3d"),
            ("3D Pyramid", ShapeType.PYRAMID_3D, "pyramid_3d"),
            ("3D Cylinder", ShapeType.CYLINDER_3D, "cylinder_3d"),
        ]
        for idx, (label, stype, icon_name) in enumerate(stamps):
            btn = QtWidgets.QPushButton(label)
            btn.setObjectName(f"btn_stamp_{stype.value}")
            btn.setProperty("iconName", icon_name)
            btn.setToolTip(
                format_tooltip(
                    f"Insert {label}",
                    f"Stamp an editable {label.lower()} onto the center of the canvas.",
                )
            )
            btn.clicked.connect(lambda _=False, s=stype: self._stamp_shape(s))
            grid.addWidget(btn, idx // 2, idx % 2)
        sc_lay.addLayout(grid)
        lay.addWidget(shape_card)

        # Selected Object Inspector
        sel_card = self._section_card("Selected Object", icon_name="transform", collapsible=False)
        sl_lay = sel_card.body_layout
        self.sel_info_lbl = QtWidgets.QLabel("No object selected. Use Select (V) or Pinch.")
        self.sel_info_lbl.setWordWrap(True)
        self.sel_info_lbl.setProperty("role", "muted")
        sl_lay.addWidget(self.sel_info_lbl)

        self.sel_rot_slider, self.sel_rot_lbl = self._slider_row(
            sl_lay,
            "Rotate",
            0,
            360,
            0,
            "°",
            tip=format_tooltip("Rotate Object", "Rotate the currently selected stroke or shape."),
        )
        self.sel_rot_slider.valueChanged.connect(self._on_selected_rotate)

        stretch_row = QtWidgets.QHBoxLayout()
        stretch_row.setSpacing(4)
        self.w_plus_btn = QtWidgets.QPushButton("W+")
        self.w_plus_btn.setObjectName("btn_stretch_w_plus")
        self.w_plus_btn.setToolTip(
            format_tooltip(
                "Widen Horizontally", "Stretch object width +15% without changing height."
            )
        )
        self.w_plus_btn.clicked.connect(lambda: self._stretch_selected(1.15, 1.0))

        self.w_minus_btn = QtWidgets.QPushButton("W-")
        self.w_minus_btn.setObjectName("btn_stretch_w_minus")
        self.w_minus_btn.setToolTip(
            format_tooltip(
                "Narrow Horizontally", "Shrink object width -13% without changing height."
            )
        )
        self.w_minus_btn.clicked.connect(lambda: self._stretch_selected(0.87, 1.0))

        self.h_plus_btn = QtWidgets.QPushButton("H+")
        self.h_plus_btn.setObjectName("btn_stretch_h_plus")
        self.h_plus_btn.setToolTip(
            format_tooltip(
                "Stretch Vertically", "Increase object height +15% without changing width."
            )
        )
        self.h_plus_btn.clicked.connect(lambda: self._stretch_selected(1.0, 1.15))

        self.h_minus_btn = QtWidgets.QPushButton("H-")
        self.h_minus_btn.setObjectName("btn_stretch_h_minus")
        self.h_minus_btn.setToolTip(
            format_tooltip(
                "Compact Vertically", "Shrink object height -13% without changing width."
            )
        )
        self.h_minus_btn.clicked.connect(lambda: self._stretch_selected(1.0, 0.87))

        for b in (self.w_plus_btn, self.w_minus_btn, self.h_plus_btn, self.h_minus_btn):
            stretch_row.addWidget(b)
        sl_lay.addLayout(stretch_row)

        sel_actions = QtWidgets.QHBoxLayout()
        scale_up = QtWidgets.QPushButton("Size +")
        scale_up.setToolTip(
            format_tooltip("Scale Up", "Enlarge object uniformly by +15%.", shortcut="+")
        )
        scale_up.clicked.connect(lambda: self._scale_selected(1.15))
        scale_dn = QtWidgets.QPushButton("Size -")
        scale_dn.setToolTip(
            format_tooltip("Scale Down", "Shrink object uniformly by -13%.", shortcut="-")
        )
        scale_dn.clicked.connect(lambda: self._scale_selected(0.87))
        recolor = QtWidgets.QPushButton("Apply Color")
        recolor.setToolTip(
            format_tooltip(
                "Apply Active Color", "Recolor selected object to current Color Studio hue."
            )
        )
        recolor.clicked.connect(self.engine.apply_color_to_selection)
        sel_actions.addWidget(scale_up)
        sel_actions.addWidget(scale_dn)
        sel_actions.addWidget(recolor)
        sl_lay.addLayout(sel_actions)

        flip_row = QtWidgets.QHBoxLayout()
        flip_row.setSpacing(4)
        self.flip_h_btn = QtWidgets.QPushButton("↔ Flip H")
        self.flip_h_btn.setObjectName("btn_flip_h")
        self.flip_h_btn.setToolTip(
            format_tooltip(
                "Flip Left ↔ Right",
                "Mirror selected object horizontally across its center.",
                shortcut="H",
            )
        )
        self.flip_h_btn.clicked.connect(lambda: self.flip_selected_requested.emit(True))

        self.flip_v_btn = QtWidgets.QPushButton("↕ Flip V")
        self.flip_v_btn.setObjectName("btn_flip_v")
        self.flip_v_btn.setToolTip(
            format_tooltip(
                "Flip Up ↕ Down",
                "Mirror selected object vertically across its center.",
                shortcut="F",
            )
        )
        self.flip_v_btn.clicked.connect(lambda: self.flip_selected_requested.emit(False))

        self.reset_orient_btn = QtWidgets.QPushButton("Reset Angle")
        self.reset_orient_btn.setObjectName("btn_reset_orientation")
        self.reset_orient_btn.setToolTip(
            format_tooltip(
                "Reset Rotation & Tilt",
                "Restore level 0 deg orientation (and default 3D isometric angle).",
                shortcut="R",
            )
        )
        self.reset_orient_btn.clicked.connect(self.reset_orientation_requested.emit)
        for b in (self.flip_h_btn, self.flip_v_btn, self.reset_orient_btn):
            b.setStyleSheet("padding: 4px 6px; font-size: 11px;")
            flip_row.addWidget(b)
        sl_lay.addLayout(flip_row)

        layer_row = QtWidgets.QHBoxLayout()
        layer_row.setSpacing(4)
        self.bring_front_btn = QtWidgets.QPushButton("Bring Front")
        self.bring_front_btn.setObjectName("btn_bring_front")
        self.bring_front_btn.setToolTip(
            format_tooltip(
                "Bring to Front",
                "Move selected object above other overlapping layers.",
                shortcut="PgUp",
            )
        )
        self.bring_front_btn.clicked.connect(self.bring_front_requested.emit)
        self.send_back_btn = QtWidgets.QPushButton("Send Back")
        self.send_back_btn.setObjectName("btn_send_back")
        self.send_back_btn.setToolTip(
            format_tooltip(
                "Send to Back",
                "Move selected object behind other overlapping layers.",
                shortcut="PgDown",
            )
        )
        self.send_back_btn.clicked.connect(self.send_back_requested.emit)
        for b in (self.bring_front_btn, self.send_back_btn):
            b.setStyleSheet("padding: 4px 6px; font-size: 11px;")
            layer_row.addWidget(b)
        sl_lay.addLayout(layer_row)

        extra_row = QtWidgets.QHBoxLayout()
        self.dup_sel_btn = QtWidgets.QPushButton("Duplicate")
        self.dup_sel_btn.setObjectName("btn_duplicate_selected")
        self.dup_sel_btn.setToolTip(
            format_tooltip(
                "Duplicate Object",
                "Create an editable clone beside this object.",
                shortcut="Ctrl+D",
            )
        )
        self.dup_sel_btn.clicked.connect(self.duplicate_selected_requested.emit)

        self.revert_freehand_btn = QtWidgets.QPushButton("Restore Freehand")
        self.revert_freehand_btn.setObjectName("btn_revert_freehand")
        self.revert_freehand_btn.setToolTip(
            format_tooltip(
                "Recover Original Stroke",
                "Revert a shape-corrected object back into its raw drawn freehand stroke.",
            )
        )
        self.revert_freehand_btn.clicked.connect(self.revert_freehand_requested.emit)
        extra_row.addWidget(self.dup_sel_btn)
        extra_row.addWidget(self.revert_freehand_btn)
        sl_lay.addLayout(extra_row)

        dim_row = QtWidgets.QHBoxLayout()
        dim_row.setSpacing(4)
        self.toggle_3d_sel_btn = QtWidgets.QPushButton("3D Depth")
        self.toggle_3d_sel_btn.setObjectName("btn_toggle_sel_3d")
        self.toggle_3d_sel_btn.setCheckable(True)
        self.toggle_3d_sel_btn.setToolTip(
            format_tooltip(
                "Extrude / Toggle 3D",
                "Extrude selected 2D stroke or shape into a tiltable 3D solid.",
            )
        )
        self.toggle_3d_sel_btn.clicked.connect(self.toggle_selected_3d_requested.emit)

        self.yaw_minus_btn = QtWidgets.QPushButton("Yaw -")
        self.yaw_minus_btn.clicked.connect(lambda: self.tilt_selected_3d_requested.emit(0.0, -15.0))
        self.yaw_plus_btn = QtWidgets.QPushButton("Yaw +")
        self.yaw_plus_btn.clicked.connect(lambda: self.tilt_selected_3d_requested.emit(0.0, 15.0))
        self.pitch_minus_btn = QtWidgets.QPushButton("Pitch -")
        self.pitch_minus_btn.clicked.connect(
            lambda: self.tilt_selected_3d_requested.emit(-12.0, 0.0)
        )
        self.pitch_plus_btn = QtWidgets.QPushButton("Pitch +")
        self.pitch_plus_btn.clicked.connect(lambda: self.tilt_selected_3d_requested.emit(12.0, 0.0))
        for b in (
            self.toggle_3d_sel_btn,
            self.yaw_minus_btn,
            self.yaw_plus_btn,
            self.pitch_minus_btn,
            self.pitch_plus_btn,
        ):
            b.setStyleSheet("padding: 4px 5px; font-size: 11px;")
            dim_row.addWidget(b)
        sl_lay.addLayout(dim_row)

        self.enter_transform_btn = QtWidgets.QPushButton("Enter Transform Mode (2-Hand)")
        self.enter_transform_btn.setObjectName("btn_side_transform_mode")
        self.enter_transform_btn.setCheckable(True)
        self.enter_transform_btn.setToolTip(
            format_tooltip(
                "Two-Hand Transform Mode",
                "Move, scale, and rotate the selected object continuously with both hands.",
                shortcut="T or 4",
                gesture="Pinch Both Hands",
            )
        )
        self.enter_transform_btn.clicked.connect(self.transform_mode_requested.emit)
        sl_lay.addWidget(self.enter_transform_btn)

        self.delete_sel_btn = QtWidgets.QPushButton("Delete Selected Object")
        self.delete_sel_btn.setProperty("variant", "danger")
        self.delete_sel_btn.setToolTip(
            format_tooltip(
                "Delete Selected", "Remove the selected object cleanly.", shortcut="Delete"
            )
        )
        self.delete_sel_btn.clicked.connect(self._delete_selected)
        sl_lay.addWidget(self.delete_sel_btn)

        lay.addWidget(sel_card)
        lay.addStretch()
        return page

    # ------------------------------------------------------------------
    # Tab 2: Visual Effects Master Tuning + Collapsible Per-Effect Cards
    # ------------------------------------------------------------------

    def _build_effects_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setSpacing(10)

        master_card = self._section_card(
            "Visual Effects Master + Perf", icon_name="sparkles", collapsible=False
        )
        mc_lay = master_card.body_layout

        self.master_fx_chk = QtWidgets.QCheckBox("Enable Real-Time Visual Effects")
        self.master_fx_chk.setChecked(self.engine.effects.master_enabled)
        self.master_fx_chk.setToolTip(
            format_tooltip(
                "Master Effects Switch",
                "Disable to zero out decorative FX overhead while drawing.",
                shortcut="X",
                gesture="4 Fingers Up",
            )
        )
        self.master_fx_chk.toggled.connect(self._on_master_fx_toggled)
        mc_lay.addWidget(self.master_fx_chk)

        eg = self.engine.settings.effects_global
        self.fx_global_int_slider, _ = self._slider_row(
            mc_lay,
            "FX Intensity",
            10,
            200,
            int(round(eg.intensity * 100)),
            "%",
            tip=format_tooltip(
                "Global FX Intensity", "Scales visual brightness/energy across all active effects."
            ),
        )
        self.fx_global_int_slider.valueChanged.connect(self._on_global_fx_changed)

        self.fx_density_slider, _ = self._slider_row(
            mc_lay,
            "Density",
            20,
            200,
            int(round(eg.particle_density * 100)),
            "%",
            tip=format_tooltip(
                "Particle Density", "Lower values preserve high drawing FPS on older CPUs."
            ),
        )
        self.fx_density_slider.valueChanged.connect(self._on_global_fx_changed)

        self.fx_glow_slider, _ = self._slider_row(
            mc_lay,
            "Glow",
            10,
            200,
            int(round(eg.glow_strength * 100)),
            "%",
            tip=format_tooltip(
                "Bloom Glow Strength", "Adjusts Neon Glow bloom intensity over dark/camera layers."
            ),
        )
        self.fx_glow_slider.valueChanged.connect(self._on_global_fx_changed)

        q_row = QtWidgets.QHBoxLayout()
        q_row.addWidget(QtWidgets.QLabel("FX Quality"))
        self.fx_quality_combo = self._glass_combo()
        self.fx_quality_combo.addItem("Performance (Fastest Draw)", PerformanceProfile.PERFORMANCE)
        self.fx_quality_combo.addItem("Balanced (Default)", PerformanceProfile.BALANCED)
        self.fx_quality_combo.addItem("Quality (Full Bloom)", PerformanceProfile.QUALITY)
        q_idx = self.fx_quality_combo.findData(eg.quality_level)
        if q_idx >= 0:
            self.fx_quality_combo.setCurrentIndex(q_idx)
        self.fx_quality_combo.currentIndexChanged.connect(self._on_global_fx_changed)
        q_row.addWidget(self.fx_quality_combo, 1)
        mc_lay.addLayout(q_row)
        lay.addWidget(master_card)

        for eff_type in EffectType:
            cfg = self.engine.effects.get_config(eff_type)
            expanded_default = eff_type in (EffectType.PARTICLE_TRAIL, EffectType.NEON_GLOW)
            card = self._section_card(
                EFFECT_LABELS[eff_type],
                icon_name="sparkles",
                collapsible=True,
                expanded=expanded_default,
            )
            c_lay = card.body_layout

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

            int_s, _ = self._slider_row(
                c_lay, "Intensity", 10, 150, int(round(cfg.intensity * 100)), "%"
            )
            spd_s, _ = self._slider_row(c_lay, "Speed", 20, 250, int(round(cfg.speed * 100)), "%")
            cnt_s, _ = self._slider_row(c_lay, "Count", 1, 20, cfg.particle_count, "")
            sz_s, _ = self._slider_row(c_lay, "Size", 1, 14, int(round(cfg.size)), "px")
            life_s, _ = self._slider_row(
                c_lay, "Lifetime", 15, 200, int(round(cfg.lifetime * 100)), "%"
            )
            op_s, _ = self._slider_row(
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
    # Tab 3: Dark Studio, Camera Visual Modes & Performance Profile
    # ------------------------------------------------------------------

    def _build_camera_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setSpacing(10)

        ds_card = self._section_card(
            "Dark Tracking Studio", icon_name="dark_studio", collapsible=False
        )
        ds_lay = ds_card.body_layout
        self.dark_studio_btn = QtWidgets.QPushButton("Dark Tracking Studio")
        self.dark_studio_btn.setObjectName("btn_side_dark_studio")
        self.dark_studio_btn.setCheckable(True)
        self.dark_studio_btn.setToolTip(
            format_tooltip(
                "Dark Tracking Studio",
                "Hides raw webcam footage behind pure #000000 while keeping hand tracking running.",
                shortcut="D",
            )
        )
        self.dark_studio_btn.clicked.connect(lambda c: self.dark_studio_toggled.emit(bool(c)))
        self.dark_studio_status_lbl = QtWidgets.QLabel(
            "Camera Feed active. Enable to hide raw camera and render black skeleton canvas."
        )
        self.dark_studio_status_lbl.setProperty("role", "muted")
        self.dark_studio_status_lbl.setWordWrap(True)
        ds_lay.addWidget(self.dark_studio_btn)
        ds_lay.addWidget(self.dark_studio_status_lbl)
        lay.addWidget(ds_card)

        modes_card = self._section_card("Camera Visual Modes", icon_name="camera", expanded=True)
        mc_lay = modes_card.body_layout
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(6)

        for idx, mode in enumerate(CameraFilterMode):
            btn = QtWidgets.QPushButton(CAMERA_FILTER_LABELS[mode].replace("&", "&&"))
            btn.setCheckable(True)
            btn.setToolTip(
                format_tooltip(
                    f"Camera Filter: {CAMERA_FILTER_LABELS[mode]}",
                    "Applies real-time image styling to the background feed only.",
                    shortcut="M",
                )
            )
            btn.clicked.connect(lambda _=False, m=mode: self._select_camera_mode(m))
            self._cam_mode_buttons[mode] = btn
            grid.addWidget(btn, idx // 2, idx % 2)
        mc_lay.addLayout(grid)

        self.filter_int_slider, self.filter_int_lbl = self._slider_row(
            mc_lay,
            "Filter Mix",
            0,
            100,
            int(round(self.engine.camera_fx.intensity * 100)),
            "%",
            tip=format_tooltip(
                "Camera Filter Mix", "Blends between Natural feed (0%) and full filter (100%)."
            ),
        )
        self.filter_int_slider.valueChanged.connect(self._on_filter_intensity)
        self.dark_filter_note_lbl = QtWidgets.QLabel(
            "Dark Tracking Studio active — filters resume in Camera Mode."
        )
        self.dark_filter_note_lbl.setProperty("role", "muted")
        self.dark_filter_note_lbl.setWordWrap(True)
        self.dark_filter_note_lbl.hide()
        mc_lay.addWidget(self.dark_filter_note_lbl)
        lay.addWidget(modes_card)

        feed_card = self._section_card("Camera Feed / Overlays", icon_name="sliders", expanded=True)
        fc_lay = feed_card.body_layout
        self.mirror_chk = QtWidgets.QCheckBox("Mirror Camera Horizontally")
        self.mirror_chk.setChecked(self.engine.camera.mirror)
        self.mirror_chk.setToolTip(
            format_tooltip(
                "Mirror Camera",
                ("Selfie orientation; keeps physical Right/Left hand assignment accurate."),
            )
        )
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
        retry_btn.setToolTip(
            format_tooltip("Reconnect Camera", "Re-initialize the physical USB/built-in webcam.")
        )
        retry_btn.clicked.connect(self.retry_camera_requested.emit)
        demo_btn = QtWidgets.QPushButton("Demo Backdrop")
        demo_btn.setToolTip(
            format_tooltip("Switch to Demo Mode", "Run without physical camera hardware.")
        )
        demo_btn.clicked.connect(self.demo_mode_requested.emit)
        btn_row.addWidget(retry_btn)
        btn_row.addWidget(demo_btn)

        for w in (self.mirror_chk, self.landmarks_chk, self.hud_chk, self.hand_ctrl_chk):
            fc_lay.addWidget(w)

        perf_row = QtWidgets.QHBoxLayout()
        perf_lbl = QtWidgets.QLabel("Performance:")
        perf_lbl.setProperty("role", "muted")
        self.perf_combo = self._glass_combo()
        self.perf_combo.addItem("Balanced (Recommended)", PerformanceProfile.BALANCED)
        self.perf_combo.addItem("Quality (Full Res)", PerformanceProfile.QUALITY)
        self.perf_combo.addItem("Performance (High FPS)", PerformanceProfile.PERFORMANCE)
        self.perf_combo.setToolTip(
            format_tooltip(
                "Studio Performance Profile",
                "Trades tracking resolution and glow bloom downsample factor for maximum FPS.",
            )
        )
        cur_prof_idx = self.perf_combo.findData(self.engine.settings.tracking.performance_profile)
        if cur_prof_idx >= 0:
            self.perf_combo.setCurrentIndex(cur_prof_idx)
        self.perf_combo.currentIndexChanged.connect(self._on_performance_profile_changed)
        perf_row.addWidget(perf_lbl)
        perf_row.addWidget(self.perf_combo, 1)
        fc_lay.addLayout(perf_row)
        fc_lay.addLayout(btn_row)
        lay.addWidget(feed_card)
        lay.addStretch()
        return page

    # ------------------------------------------------------------------
    # Tab 4: Themes, Glass Customization & In-App Shortcuts Reference
    # ------------------------------------------------------------------

    def _build_themes_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setSpacing(10)

        theme_card = self._section_card("Interface Theme", icon_name="theme", collapsible=False)
        tc_lay = theme_card.body_layout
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

        custom_card = self._section_card("Glass Customization", icon_name="palette", expanded=True)
        cc_lay = custom_card.body_layout
        acc_lbl = QtWidgets.QLabel("Accent Highlight")
        cc_lay.addWidget(acc_lbl)
        acc_row = QtWidgets.QHBoxLayout()
        for hex_c in ("#38BDF8", "#A855F7", "#EC4899", "#22C55E", "#F59E0B", "#0284C7"):
            b = QtWidgets.QPushButton()
            b.setFixedSize(28, 28)
            b.setToolTip(
                format_tooltip("Accent Color", f"Apply {hex_c} highlight across buttons & cursor.")
            )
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
            tip=format_tooltip(
                "Panel Translucency", "Controls glass surface opacity across floating panels."
            ),
        )
        self.glass_op_slider.valueChanged.connect(
            lambda v: self._apply_theme_choice(glass_opacity=v / 100.0)
        )
        lay.addWidget(custom_card)

        # Keyboard Shortcuts Reference Section
        sc_card = self._section_card("Keyboard Shortcuts", icon_name="keyboard", expanded=True)
        sc_lay = sc_card.body_layout
        shortcuts_rows = [
            ("B / 1", "Smart Draw Tool"),
            ("E / 2", "Spatial Eraser Tool"),
            ("V / 3", "Select & Stretch Tool"),
            ("T / 4", "Two-Hand Transform Mode"),
            ("Ctrl + D", "Duplicate Selected Object"),
            ("G / K", "Cycle 3D Brush / Mirror Draw"),
            ("H / F / R", "Flip H / Flip V / Reset Angle"),
            ("+ / -", "Resize Selected (or Brush)"),
            ("PgUp / PgDn", "Bring Front / Send Back"),
            ("Arrows / [ ]", "Nudge / Rotate Selected"),
            ("C", "Toggle Color Studio"),
            ("X", "Toggle Visual Effects"),
            ("M", "Cycle Camera Visual Mode"),
            ("D", "Toggle Dark Tracking Studio"),
            ("Ctrl + Z / Y", "Undo / Redo"),
            ("Delete", "Delete Selected Object"),
            ("Ctrl + S", "Export Artwork PNG"),
            ("Ctrl + /", "Toggle Right Inspector"),
            ("F11 / Esc", "Fullscreen / Cancel Mode"),
        ]
        for key_str, desc_str in shortcuts_rows:
            row = QtWidgets.QHBoxLayout()
            row.setSpacing(8)
            k_lbl = QtWidgets.QLabel(key_str)
            k_lbl.setFixedWidth(92)
            k_lbl.setStyleSheet(
                "font-family: Consolas, monospace; font-size: 11px; font-weight: 700; "
                "color: #38BDF8;"
            )
            d_lbl = QtWidgets.QLabel(desc_str)
            d_lbl.setProperty("role", "muted")
            row.addWidget(k_lbl)
            row.addWidget(d_lbl, 1)
            sc_lay.addLayout(row)
        lay.addWidget(sc_card)
        lay.addStretch()
        return page

    # ------------------------------------------------------------------
    # Tab 5: Dual-Hand Control, Secondary Capabilities, Calibration & Gestures
    # ------------------------------------------------------------------

    def _build_settings_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setSpacing(10)

        dual_card = self._section_card("Hand Control + Roles", icon_name="hand", collapsible=False)
        dc_lay = dual_card.body_layout

        preset_row = QtWidgets.QHBoxLayout()
        preset_row.setSpacing(5)
        for p_id, p_lbl, p_tip in (
            (
                "easy",
                "Easy Mode",
                "Right draws (1F) / Fist toggles Eraser / Left aids Select + Click.",
            ),
            (
                "dual_draw",
                "Both Draw",
                "Allows BOTH Right and Left hands to draw and erase independently.",
            ),
            (
                "pro",
                "Classic Hold",
                "Closed fist erases while held; standard Pro two-hand isolation.",
            ),
        ):
            pb = QtWidgets.QPushButton(p_lbl)
            pb.setObjectName(f"btn_preset_{p_id}")
            pb.setStyleSheet("padding: 5px 7px; font-size: 11px;")
            pb.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            pb.setToolTip(format_tooltip(f"Preset: {p_lbl}", p_tip))
            pb.clicked.connect(lambda _=False, pid=p_id: self._apply_control_preset(pid))
            preset_row.addWidget(pb)
        dc_lay.addLayout(preset_row)

        self.dual_hand_chk = QtWidgets.QCheckBox("Enable Dual-Hand Tracking (2 Hands)")
        self.dual_hand_chk.setObjectName("chk_dual_hand")
        self.dual_hand_chk.setChecked(self.engine.settings.tracking.enable_dual_hand)
        self.dual_hand_chk.toggled.connect(self._on_dual_hand_toggled)
        dc_lay.addWidget(self.dual_hand_chk)

        role_row = QtWidgets.QHBoxLayout()
        role_row.addWidget(QtWidgets.QLabel("Primary"))
        self.primary_hand_combo = self._glass_combo()
        self.primary_hand_combo.setObjectName("combo_primary_hand")
        self.primary_hand_combo.addItem("Right Hand", "Right")
        self.primary_hand_combo.addItem("Left Hand", "Left")
        p_idx = self.primary_hand_combo.findData(self.engine.settings.tracking.primary_hand)
        if p_idx >= 0:
            self.primary_hand_combo.setCurrentIndex(p_idx)
        self.primary_hand_combo.setToolTip(
            format_tooltip(
                "Primary Controller Hand",
                "Select Right or Left hand as the main drawing and selection controller.",
            )
        )
        self.primary_hand_combo.currentIndexChanged.connect(self._on_primary_hand_changed)
        role_row.addWidget(self.primary_hand_combo, 1)

        self.swap_roles_btn = QtWidgets.QPushButton("Swap Roles")
        self.swap_roles_btn.setObjectName("btn_swap_hand_roles")
        self.swap_roles_btn.setToolTip(
            format_tooltip("Swap Hand Roles", "Swap Primary and Secondary hand roles safely.")
        )
        self.swap_roles_btn.clicked.connect(self._on_swap_hand_roles)
        role_row.addWidget(self.swap_roles_btn)
        dc_lay.addLayout(role_row)

        self.hand_roles_summary = QtWidgets.QLabel()
        self.hand_roles_summary.setProperty("role", "muted")
        dc_lay.addWidget(self.hand_roles_summary)

        self.active_hand_lbl = QtWidgets.QLabel("Active Controller: None")
        self.active_hand_lbl.setObjectName("lbl_active_hand_indicator")
        self.active_hand_lbl.setStyleSheet(
            "font-size: 11px; font-weight: 700; color: #38BDF8; padding: 2px 0px;"
        )
        dc_lay.addWidget(self.active_hand_lbl)

        # Secondary hand permission switches (e.g., turn Left Hand into a full alternate drawer)
        sec_hdr = QtWidgets.QLabel("SECONDARY HAND PERMISSIONS")
        sec_hdr.setProperty("role", "sectionTitle")
        dc_lay.addWidget(sec_hdr)
        cap_grid = QtWidgets.QGridLayout()
        cap_grid.setSpacing(4)
        cap_specs = [
            ("allow_draw", "Secondary Draw", "Allow Secondary hand to draw strokes when free."),
            ("allow_erase", "Secondary Erase", "Allow Secondary hand to erase via fist gesture."),
            ("allow_select", "Cursor / Select", "Allow Secondary hand 2-finger hover cursor."),
            ("allow_grab_move", "Grab / Move", "Allow Secondary pinch-grabbing objects or UI."),
            (
                "allow_color_panel",
                "Color Toggle",
                "Allow Secondary hand to open/close Color Studio.",
            ),
            (
                "allow_transform",
                "Transform Toggle",
                "Allow Secondary hand to trigger Transform Mode.",
            ),
        ]
        for idx, (cap_key, cap_label, cap_tip) in enumerate(cap_specs):
            chk = QtWidgets.QCheckBox(cap_label)
            chk.setObjectName(f"chk_sec_{cap_key}")
            chk.setToolTip(format_tooltip(cap_label, cap_tip))
            chk.toggled.connect(
                lambda checked, k=cap_key: self._on_sec_capability_toggled(k, checked)
            )
            self._sec_cap_checks[cap_key] = chk
            cap_grid.addWidget(chk, idx // 2, idx % 2)
        dc_lay.addLayout(cap_grid)
        lay.addWidget(dual_card)

        calib_card = self._section_card("Hand Calibration", icon_name="sliders", expanded=True)
        cc_lay = calib_card.body_layout
        self.calib_status_lbl = QtWidgets.QLabel()
        self.calib_status_lbl.setWordWrap(True)
        self.calib_status_lbl.setProperty("role", "muted")
        cc_lay.addWidget(self.calib_status_lbl)

        cal_btns = QtWidgets.QHBoxLayout()
        self.calib_btn = QtWidgets.QPushButton("Calibrate Hand...")
        self.calib_btn.setObjectName("btn_run_calibration")
        self.calib_btn.setProperty("variant", "primary")
        self.calib_btn.setToolTip(
            format_tooltip(
                "Run Calibration Wizard", "Measure stable hand confidence and pinch range."
            )
        )
        self.calib_btn.clicked.connect(self.calibration_requested.emit)
        self.calib_defaults_btn = QtWidgets.QPushButton("Reset Defaults")
        self.calib_defaults_btn.setObjectName("btn_reset_calibration")
        self.calib_defaults_btn.clicked.connect(self._on_reset_calibration)
        cal_btns.addWidget(self.calib_btn, 1)
        cal_btns.addWidget(self.calib_defaults_btn)
        cc_lay.addLayout(cal_btns)
        lay.addWidget(calib_card)

        thresh_card = self._section_card(
            "Interaction + Sensitivity", icon_name="sliders", expanded=False
        )
        gc_lay = thresh_card.body_layout
        g = self.engine.settings.gestures

        self.cursor_smooth_slider, _ = self._slider_row(
            gc_lay,
            "Cursor Smth",
            0,
            150,
            int(round(g.cursor_smoothing * 100)),
            "%",
            tip=format_tooltip(
                "Cursor Smoothing",
                "Reduces tremor while aiming 2-finger cursor over buttons/colors.",
            ),
        )
        self.cursor_sens_slider, _ = self._slider_row(
            gc_lay,
            "Cursor Gain",
            40,
            200,
            int(round(g.cursor_sensitivity * 100)),
            "%",
            tip=format_tooltip(
                "Cursor Sensitivity",
                "Scales hand-to-cursor reachability relative to screen center.",
            ),
        )
        self.draw_sens_slider, _ = self._slider_row(
            gc_lay,
            "Draw Agil.",
            40,
            200,
            int(round(g.drawing_sensitivity * 100)),
            "%",
            tip=format_tooltip(
                "Drawing Sensitivity", "Higher values speed up pen-down stroke activation."
            ),
        )
        self.transform_sens_slider, _ = self._slider_row(
            gc_lay,
            "2H Transf.",
            40,
            200,
            int(round(g.transform_sensitivity * 100)),
            "%",
            tip=format_tooltip(
                "Transform Sensitivity", "Adjusts two-hand scaling and rotation responsiveness."
            ),
        )
        self.rot_gain_slider, _ = self._slider_row(
            gc_lay,
            "2H Rot Gain",
            50,
            250,
            int(round(getattr(g, "transform_rotation_gain", 1.45) * 100)),
            "%",
            tip=format_tooltip(
                "Two-Hand Tilt Leverage",
                "Amplifies wrist angle tilt so small hand turns rotate shapes comfortably.",
            ),
        )
        self.dwell_slider, _ = self._slider_row(
            gc_lay,
            "Dwell Click",
            0,
            200,
            int(round(g.dwell_select_seconds * 100)),
            "cs",
            tip=format_tooltip(
                "Dwell Selection Delay",
                "Hold 2 fingers over UI button/color to click without pinching (0 = off).",
            ),
        )
        self.loss_grace_slider, _ = self._slider_row(
            gc_lay,
            "Loss Grace",
            5,
            100,
            int(round(g.tracking_loss_grace_seconds * 100)),
            "cs",
            tip=format_tooltip(
                "Tracking-Loss Grace", "Tolerance window when tracking drops momentarily."
            ),
        )
        self.pinch_slider, _ = self._slider_row(
            gc_lay,
            "Pinch Enter",
            20,
            65,
            int(round(g.pinch_enter_ratio * 100)),
            "%",
            tip=format_tooltip(
                "Pinch Activation Ratio",
                "Normalized thumb-to-index distance to activate grab/click.",
            ),
        )
        self.stab_slider, _ = self._slider_row(
            gc_lay,
            "Stabilize",
            1,
            10,
            g.stabilization_frames,
            "f",
            tip=format_tooltip(
                "Stabilization Frames",
                "Consecutive consistent frames required before switching poses.",
            ),
        )
        self.cool_slider, _ = self._slider_row(
            gc_lay,
            "Cooldown",
            2,
            30,
            int(round(g.cooldown_seconds * 10)),
            "ds",
        )
        self.sens_slider, _ = self._slider_row(
            gc_lay,
            "Overall Sens",
            40,
            180,
            int(round(g.interaction_sensitivity * 100)),
            "%",
        )
        self.guard_slider, _ = self._slider_row(
            gc_lay,
            "Pinch Guard",
            0,
            300,
            int(round(g.post_pinch_guard_seconds * 1000)),
            "ms",
        )
        self.min_dist_slider, _ = self._slider_row(
            gc_lay,
            "Min 2H Span",
            2,
            12,
            int(round(g.min_hand_distance * 100)),
            "%",
        )
        for s in (
            self.cursor_smooth_slider,
            self.cursor_sens_slider,
            self.draw_sens_slider,
            self.transform_sens_slider,
            self.rot_gain_slider,
            self.dwell_slider,
            self.loss_grace_slider,
            self.pinch_slider,
            self.stab_slider,
            self.cool_slider,
            self.sens_slider,
            self.guard_slider,
            self.min_dist_slider,
        ):
            s.valueChanged.connect(self._on_gesture_settings_changed)
        lay.addWidget(thresh_card)

        map_card = self._section_card("Gesture Mapping", icon_name="hand", expanded=True)
        mp_lay = map_card.body_layout

        role_tabs = QtWidgets.QHBoxLayout()
        self._map_role_group = QtWidgets.QButtonGroup(self)
        self.primary_map_btn = QtWidgets.QPushButton("Primary Hand")
        self.primary_map_btn.setCheckable(True)
        self.primary_map_btn.setChecked(True)
        self.secondary_map_btn = QtWidgets.QPushButton("Secondary Hand")
        self.secondary_map_btn.setCheckable(True)
        self._map_role_group.addButton(self.primary_map_btn)
        self._map_role_group.addButton(self.secondary_map_btn)
        self.primary_map_btn.clicked.connect(lambda: self._switch_mapping_editor(0))
        self.secondary_map_btn.clicked.connect(lambda: self._switch_mapping_editor(1))
        role_tabs.addWidget(self.primary_map_btn)
        role_tabs.addWidget(self.secondary_map_btn)
        mp_lay.addLayout(role_tabs)

        self._mapping_stack = QtWidgets.QStackedWidget()
        self._mapping_combos: dict[GestureType, QtWidgets.QComboBox] = {}
        self._secondary_mapping_combos: dict[GestureType, QtWidgets.QComboBox] = {}
        self._mapping_stack.addWidget(
            self._build_mapping_page(HandRole.PRIMARY, self._mapping_combos)
        )
        self._mapping_stack.addWidget(
            self._build_mapping_page(HandRole.SECONDARY, self._secondary_mapping_combos)
        )
        mp_lay.addWidget(self._mapping_stack)

        self.mapping_conflict_lbl = QtWidgets.QLabel("Mappings Valid — No Conflicts")
        self.mapping_conflict_lbl.setWordWrap(True)
        self.mapping_conflict_lbl.setStyleSheet("color: #4ADE80; font-size: 11px;")
        mp_lay.addWidget(self.mapping_conflict_lbl)

        self.restore_map_btn = QtWidgets.QPushButton("Restore Default Mappings")
        self.restore_map_btn.setObjectName("btn_restore_default_mappings")
        self.restore_map_btn.clicked.connect(self._on_restore_default_mappings)
        mp_lay.addWidget(self.restore_map_btn)
        lay.addWidget(map_card)

        fb_card = self._section_card("Visual + Sound Feedback", icon_name="sparkles", expanded=True)
        fb_lay = fb_card.body_layout
        self.action_hud_chk = QtWidgets.QCheckBox("Show Pose → Action Status HUD")
        self.action_hud_chk.setChecked(self.engine.settings.feedback.show_gesture_action_hud)
        self.action_hud_chk.toggled.connect(self._on_feedback_changed)

        self.loss_cue_chk = QtWidgets.QCheckBox("Show Tracking-Loss Cues")
        self.loss_cue_chk.setChecked(self.engine.settings.feedback.show_tracking_loss_cue)
        self.loss_cue_chk.toggled.connect(self._on_feedback_changed)

        self.sound_fx_chk = QtWidgets.QCheckBox("Sound Feedback Chimes (Muted Default)")
        self.sound_fx_chk.setObjectName("chk_sound_feedback")
        self.sound_fx_chk.setChecked(self.engine.settings.feedback.sound_feedback_enabled)
        self.sound_fx_chk.toggled.connect(self._on_feedback_changed)

        for chk in (self.action_hud_chk, self.loss_cue_chk, self.sound_fx_chk):
            fb_lay.addWidget(chk)
        lay.addWidget(fb_card)

        app_card = self._section_card("Settings Persistence", icon_name="save", collapsible=False)
        ac_lay = app_card.body_layout
        row = QtWidgets.QHBoxLayout()
        save_btn = QtWidgets.QPushButton("Save Settings")
        save_btn.setObjectName("btn_save_settings")
        save_btn.setProperty("variant", "primary")
        save_btn.clicked.connect(self._save_settings)
        reset_btn = QtWidgets.QPushButton("Reset Defaults")
        reset_btn.setObjectName("btn_reset_all_settings")
        reset_btn.clicked.connect(self._reset_settings)
        row.addWidget(save_btn)
        row.addWidget(reset_btn)
        ac_lay.addLayout(row)
        lay.addWidget(app_card)

        lay.addStretch()
        return page

    def _build_mapping_page(
        self,
        role: HandRole,
        target_dict: dict[GestureType, QtWidgets.QComboBox],
    ) -> QtWidgets.QWidget:
        container = QtWidgets.QWidget()
        container.setObjectName("TransparentPage")
        vlay = QtWidgets.QVBoxLayout(container)
        vlay.setContentsMargins(0, 4, 0, 0)
        vlay.setSpacing(6)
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
            combo = self._glass_combo()
            for act in ActionType:
                combo.addItem(
                    ACTION_DISPLAY_NAMES.get(act, act.value.replace("_", " ").title()),
                    act,
                )
            cur_act = self.engine.gesture_coordinator.get_mapping(role, gtype)
            idx = combo.findData(cur_act)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            combo.currentIndexChanged.connect(
                lambda _i, r=role, gt=gtype, cb=combo: self._on_mapping_combo_changed(r, gt, cb)
            )
            target_dict[gtype] = combo
            row.addWidget(lbl)
            row.addWidget(combo, 1)
            vlay.addLayout(row)
        return container

    # ------------------------------------------------------------------
    # Slots & Sync Handlers
    # ------------------------------------------------------------------

    def _apply_control_preset(self, preset_id: str) -> None:
        self.engine.apply_control_preset(preset_id)
        self._sync_hand_role_ui()
        self.hand_roles_changed.emit()
        names = {"easy": "Easy Mode", "dual_draw": "Both Hands Draw", "pro": "Classic Hold"}
        self.settings_saved.emit(f"Applied preset: {names.get(preset_id, preset_id)}")

    def _on_sec_capability_toggled(self, capability: str, checked: bool) -> None:
        self.engine.set_hand_capability(HandRole.SECONDARY, capability, bool(checked))
        self._sync_hand_role_ui()
        self.hand_roles_changed.emit()

    def _on_mapping_combo_changed(
        self,
        role: HandRole,
        gesture: GestureType,
        combo: QtWidgets.QComboBox,
    ) -> None:
        raw_val = combo.currentData()
        if raw_val is None:
            return
        try:
            action = raw_val if isinstance(raw_val, ActionType) else ActionType(str(raw_val))
        except ValueError:
            return
        conflicts = self.engine.set_hand_gesture_mapping(role, gesture, action)
        self._sync_hand_role_ui()
        if conflicts:
            msg = conflicts[0].message
            self.mapping_conflict_lbl.setText(msg)
            self.mapping_conflict_lbl.setStyleSheet("color: #F87171; font-size: 11px;")
            self.settings_saved.emit(msg)

    def _on_restore_default_mappings(self) -> None:
        self.engine.restore_default_gesture_mappings()
        self._sync_hand_role_ui()
        self.settings_saved.emit("Restored default gesture mappings")

    def _on_reset_calibration(self) -> None:
        self.engine.reset_calibration()
        self.sync_from_engine()
        self.settings_saved.emit("Calibration restored to defaults")

    def _on_feedback_changed(self) -> None:
        fb = self.engine.settings.feedback
        fb.show_gesture_action_hud = self.action_hud_chk.isChecked()
        fb.show_tracking_loss_cue = self.loss_cue_chk.isChecked()
        self.engine.set_sound_feedback_enabled(self.sound_fx_chk.isChecked())
        self.feedback_settings_changed.emit()

    def _switch_mapping_editor(self, index: int) -> None:
        self._mapping_stack.setCurrentIndex(index)

    @staticmethod
    def _slider_row(
        parent_layout: QtWidgets.QLayout,
        label_text: str,
        minimum: int,
        maximum: int,
        initial: int,
        suffix: str,
        *,
        tip: str = "",
    ) -> tuple[QtWidgets.QSlider, QtWidgets.QLabel]:
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        lbl = QtWidgets.QLabel(label_text)
        lbl.setFixedWidth(74)
        slider = NoWheelSlider(QtCore.Qt.Orientation.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setValue(initial)
        if tip:
            lbl.setToolTip(tip)
            slider.setToolTip(tip)
        val_lbl = QtWidgets.QLabel(f"{initial}{suffix}")
        val_lbl.setFixedWidth(44)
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
        raw = self.smooth_combo.currentData()
        if raw is None:
            return
        try:
            method = raw if isinstance(raw, SmoothingMethod) else SmoothingMethod(str(raw))
            self.engine.set_smoothing_method(method)
        except ValueError:
            pass

    def _on_brush_style_changed(self) -> None:
        raw = self.brush_style_combo.currentData()
        if raw is None:
            return
        try:
            bs = raw if isinstance(raw, BrushStyle) else BrushStyle(str(raw))
            self.engine.set_brush_style(bs)
            self.drawing_style_changed.emit()
        except ValueError:
            pass

    def _on_depth_3d_changed(self, value: int) -> None:
        self.engine.set_depth_3d(value / 100.0)

    def _on_mirror_draw_toggled(self, checked: bool) -> None:
        self.engine.set_mirror_draw(checked)
        self.mirror_draw_changed.emit(bool(checked))

    def _on_preserve_freehand_toggled(self, checked: bool) -> None:
        self.engine.set_preserve_freehand_mode(checked)

    def _on_shape_params_changed(self) -> None:
        self.engine.set_shape_recognition_params(
            confidence_threshold=self.shape_conf_slider.value() / 100.0,
            sensitivity=self.rec_sens_slider.value() / 100.0,
            correction_strength=self.corr_strength_slider.value() / 100.0,
        )

    def _stamp_shape(self, shape_type: ShapeType) -> None:
        style = self.engine._build_active_style()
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
        self.hand_roles_changed.emit()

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

    def _stretch_selected(self, sx: float, sy: float) -> None:
        sel = self.engine.shape_manipulator.get_selected(self.engine.scene)
        if sel is not None:
            self.engine.shape_manipulator.resize_object(
                self.engine.scene, sel.id, sx, sy, preserve_aspect=False
            )
            self.sync_selection_info()

    def _delete_selected(self) -> None:
        if self.engine.shape_manipulator.delete_selected(self.engine.scene):
            if self.engine.active_tool == ToolMode.TRANSFORM:
                self.engine.set_tool(ToolMode.SELECT)
            self.sync_selection_info()
            self.hand_roles_changed.emit()

    def _on_master_fx_toggled(self, checked: bool) -> None:
        self.engine.effects.master_enabled = checked
        self.engine.settings.effects_global.master_enabled = bool(checked)
        if not checked:
            self.engine.effects.clear_runtime_particles()

    def _on_global_fx_changed(self) -> None:
        eg = self.engine.settings.effects_global
        eg.intensity = self.fx_global_int_slider.value() / 100.0
        eg.particle_density = self.fx_density_slider.value() / 100.0
        eg.glow_strength = self.fx_glow_slider.value() / 100.0
        raw_q = self.fx_quality_combo.currentData()
        if raw_q is not None:
            try:
                eg.quality_level = (
                    raw_q
                    if isinstance(raw_q, PerformanceProfile)
                    else PerformanceProfile(str(raw_q))
                )
            except ValueError:
                pass
        sync_fn = getattr(self.engine, "apply_effects_global_settings", None)
        if callable(sync_fn):
            sync_fn()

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
        self._sync_hand_role_ui()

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

    def _on_dual_hand_toggled(self, checked: bool) -> None:
        self.engine.set_dual_hand_enabled(checked)
        self._sync_hand_role_ui()
        self.hand_roles_changed.emit()

    def _on_primary_hand_changed(self) -> None:
        side = str(self.primary_hand_combo.currentData() or "Right")
        self.engine.set_primary_hand(side)
        self._sync_hand_role_ui()
        self.hand_roles_changed.emit()

    def _on_swap_hand_roles(self) -> None:
        self.engine.swap_hand_roles()
        self._sync_hand_role_ui()
        self.hand_roles_changed.emit()
        self.settings_saved.emit(
            f"Swapped Roles: Primary = {self.engine.settings.tracking.primary_hand}"
        )

    def sync_active_hand_label(self, label: str) -> None:
        if label != self._last_active_hand_lbl:
            self._last_active_hand_lbl = label
            self.active_hand_lbl.setText(f"Active Controller: {label or 'None'}")

    def _sync_hand_role_ui(self) -> None:
        tr = self.engine.settings.tracking
        self.dual_hand_chk.blockSignals(True)
        self.dual_hand_chk.setChecked(tr.enable_dual_hand)
        self.dual_hand_chk.blockSignals(False)

        self.primary_hand_combo.blockSignals(True)
        idx = self.primary_hand_combo.findData(tr.primary_hand)
        if idx >= 0:
            self.primary_hand_combo.setCurrentIndex(idx)
        self.primary_hand_combo.blockSignals(False)

        mode_str = "Dual-Hand" if tr.enable_dual_hand else "Single-Hand"
        mir_str = "Mirror ON" if self.engine.camera.mirror else "Mirror OFF"
        self.hand_roles_summary.setText(
            f"{mode_str} • Primary: {tr.primary_hand} | Secondary: {tr.secondary_hand} • {mir_str}"
        )
        self.secondary_map_btn.setEnabled(tr.enable_dual_hand)

        sec_caps = tr.secondary_capabilities
        for cap_key, chk in self._sec_cap_checks.items():
            chk.blockSignals(True)
            chk.setChecked(bool(getattr(sec_caps, cap_key, False)))
            chk.setEnabled(tr.enable_dual_hand)
            chk.blockSignals(False)

        for role, combo_map in (
            (HandRole.PRIMARY, self._mapping_combos),
            (HandRole.SECONDARY, self._secondary_mapping_combos),
        ):
            for gtype, combo in combo_map.items():
                cur_act = self.engine.gesture_coordinator.get_mapping(role, gtype)
                c_idx = combo.findData(cur_act)
                if c_idx >= 0:
                    combo.blockSignals(True)
                    combo.setCurrentIndex(c_idx)
                    combo.blockSignals(False)

        conflicts = self.engine.get_mapping_conflicts()
        if conflicts:
            self.mapping_conflict_lbl.setText(conflicts[0].message)
            self.mapping_conflict_lbl.setStyleSheet("color: #FBBF24; font-size: 11px;")
        else:
            self.mapping_conflict_lbl.setText("Mappings Valid — No Conflicts")
            self.mapping_conflict_lbl.setStyleSheet("color: #4ADE80; font-size: 11px;")

    def _on_gesture_settings_changed(self) -> None:
        g = self.engine.settings.gestures
        g.cursor_smoothing = self.cursor_smooth_slider.value() / 100.0
        g.cursor_sensitivity = self.cursor_sens_slider.value() / 100.0
        g.drawing_sensitivity = self.draw_sens_slider.value() / 100.0
        g.transform_sensitivity = self.transform_sens_slider.value() / 100.0
        g.transform_rotation_gain = self.rot_gain_slider.value() / 100.0
        g.dwell_select_seconds = self.dwell_slider.value() / 100.0
        g.tracking_loss_grace_seconds = self.loss_grace_slider.value() / 100.0
        g.pinch_enter_ratio = self.pinch_slider.value() / 100.0
        g.pinch_exit_ratio = min(0.95, g.pinch_enter_ratio + 0.14)
        g.stabilization_frames = self.stab_slider.value()
        g.cooldown_seconds = self.cool_slider.value() / 10.0
        g.interaction_sensitivity = self.sens_slider.value() / 100.0
        g.post_pinch_guard_seconds = self.guard_slider.value() / 1000.0
        g.min_hand_distance = self.min_dist_slider.value() / 100.0
        self.engine.transform_controller.min_hand_distance_iso = g.min_hand_distance
        self.engine.transform_controller.sensitivity = g.transform_sensitivity
        self.engine.transform_controller.rotation_gain = g.transform_rotation_gain
        self.engine.gesture_coordinator.update_settings(g)

    def sync_calibration_status(self) -> None:
        cal = self.engine.settings.calibration
        if cal.calibrated:
            self.calib_status_lbl.setText(
                f"Calibrated ({cal.calibrated_at})  •  Pinch {cal.pinch_enter_ratio:.2f}  •  "
                f"Conf {cal.measured_confidence:.0%}  •  Jitter {cal.measured_jitter:.4f}"
            )
            self.calib_status_lbl.setStyleSheet("color: #4ADE80; font-size: 11px;")
        else:
            self.calib_status_lbl.setText(
                "Using default thresholds — run Hand Calibration in good lighting."
            )
            self.calib_status_lbl.setStyleSheet("")

    def _save_settings(self) -> None:
        path = self.engine.settings_manager.save()
        self.settings_saved.emit(f"Settings saved to {path.name}")

    def _on_performance_profile_changed(self) -> None:
        raw_val = self.perf_combo.currentData()
        if raw_val is None:
            return
        try:
            prof = (
                raw_val
                if isinstance(raw_val, PerformanceProfile)
                else PerformanceProfile(str(raw_val))
            )
            self.engine.set_performance_profile(prof)
        except ValueError:
            pass

    def _reset_settings(self) -> None:
        self.engine.settings = self.engine.settings_manager.reset()
        tr = self.engine.settings.tracking
        self.engine.hand_assigner.set_primary_side(tr.primary_hand)
        self.engine.hand_assigner.set_dual_hand_enabled(tr.enable_dual_hand)
        self.engine.tracker.set_max_hands(tr.max_hands)
        self.engine.set_performance_profile(tr.performance_profile)
        self.engine.transform_controller.min_hand_distance_iso = (
            self.engine.settings.gestures.min_hand_distance
        )
        self.engine.transform_controller.sensitivity = (
            self.engine.settings.gestures.transform_sensitivity
        )
        self.engine.gesture_coordinator.update_settings(self.engine.settings.gestures)
        self.engine.set_sound_feedback_enabled(self.engine.settings.feedback.sound_feedback_enabled)
        self.engine.set_dark_studio_enabled(self.engine.settings.ui.dark_tracking_studio)
        sync_fn = getattr(self.engine, "apply_effects_global_settings", None)
        if callable(sync_fn):
            sync_fn()
        self.dark_studio_toggled.emit(self.engine.settings.ui.dark_tracking_studio)
        self.sync_from_engine()
        self.feedback_settings_changed.emit()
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

        d = self.engine.settings.drawing
        bs_idx = self.brush_style_combo.findData(d.brush_style)
        if bs_idx >= 0:
            self.brush_style_combo.blockSignals(True)
            self.brush_style_combo.setCurrentIndex(bs_idx)
            self.brush_style_combo.blockSignals(False)
        self.depth_3d_slider.blockSignals(True)
        self.depth_3d_slider.setValue(max(1, int(round(d.depth_3d * 100))))
        self.depth_3d_slider.blockSignals(False)
        self.mirror_draw_chk.blockSignals(True)
        self.mirror_draw_chk.setChecked(d.mirror_draw)
        self.mirror_draw_chk.blockSignals(False)
        self.auto_shape_chk.blockSignals(True)
        self.auto_shape_chk.setChecked(d.auto_shape_correction)
        self.auto_shape_chk.blockSignals(False)
        self.preserve_freehand_chk.blockSignals(True)
        self.preserve_freehand_chk.setChecked(d.preserve_freehand_mode)
        self.preserve_freehand_chk.blockSignals(False)
        for s, val in (
            (self.shape_conf_slider, int(round(d.shape_confidence_threshold * 100))),
            (self.rec_sens_slider, int(round(d.recognition_sensitivity * 100))),
            (self.corr_strength_slider, int(round(d.correction_strength * 100))),
        ):
            s.blockSignals(True)
            s.setValue(val)
            s.blockSignals(False)

        p_idx = self.perf_combo.findData(self.engine.settings.tracking.performance_profile)
        if p_idx >= 0:
            self.perf_combo.blockSignals(True)
            self.perf_combo.setCurrentIndex(p_idx)
            self.perf_combo.blockSignals(False)
        for m, b in self._cam_mode_buttons.items():
            b.setChecked(m == self.engine.camera_fx.mode)
        self.sync_dark_studio(self.engine.dark_studio_enabled)
        for m, b in self._theme_buttons.items():
            b.setChecked(m == self.engine.settings.ui.theme)
        self.master_fx_chk.setChecked(self.engine.effects.master_enabled)

        eg = self.engine.settings.effects_global
        for s, val in (
            (self.fx_global_int_slider, int(round(eg.intensity * 100))),
            (self.fx_density_slider, int(round(eg.particle_density * 100))),
            (self.fx_glow_slider, int(round(eg.glow_strength * 100))),
        ):
            s.blockSignals(True)
            s.setValue(val)
            s.blockSignals(False)
        eq_idx = self.fx_quality_combo.findData(eg.quality_level)
        if eq_idx >= 0:
            self.fx_quality_combo.blockSignals(True)
            self.fx_quality_combo.setCurrentIndex(eq_idx)
            self.fx_quality_combo.blockSignals(False)

        g = self.engine.settings.gestures
        for slider, val in (
            (self.cursor_smooth_slider, int(round(g.cursor_smoothing * 100))),
            (self.cursor_sens_slider, int(round(g.cursor_sensitivity * 100))),
            (self.draw_sens_slider, int(round(g.drawing_sensitivity * 100))),
            (self.transform_sens_slider, int(round(g.transform_sensitivity * 100))),
            (self.rot_gain_slider, int(round(getattr(g, "transform_rotation_gain", 1.45) * 100))),
            (self.dwell_slider, int(round(g.dwell_select_seconds * 100))),
            (self.loss_grace_slider, int(round(g.tracking_loss_grace_seconds * 100))),
            (self.pinch_slider, int(round(g.pinch_enter_ratio * 100))),
            (self.stab_slider, g.stabilization_frames),
            (self.cool_slider, int(round(g.cooldown_seconds * 10))),
            (self.sens_slider, int(round(g.interaction_sensitivity * 100))),
            (self.guard_slider, int(round(g.post_pinch_guard_seconds * 1000))),
            (self.min_dist_slider, int(round(g.min_hand_distance * 100))),
        ):
            slider.blockSignals(True)
            slider.setValue(val)
            slider.blockSignals(False)

        fb = self.engine.settings.feedback
        for chk, val in (
            (self.action_hud_chk, fb.show_gesture_action_hud),
            (self.loss_cue_chk, fb.show_tracking_loss_cue),
            (self.sound_fx_chk, fb.sound_feedback_enabled),
        ):
            chk.blockSignals(True)
            chk.setChecked(val)
            chk.blockSignals(False)

        self.sync_calibration_status()
        self._sync_hand_role_ui()
        self.sync_selection_info()

    def sync_dark_studio(self, active: bool) -> None:
        self.dark_studio_btn.blockSignals(True)
        self.dark_studio_btn.setChecked(active)
        self.dark_studio_btn.setText(
            "Dark Tracking Studio (Active)" if active else "Dark Tracking Studio"
        )
        self.dark_studio_btn.blockSignals(False)
        if active:
            self.dark_studio_status_lbl.setText(
                "ACTIVE: Pure #000000 studio. Camera tracking runs internally; camera feed hidden."
            )
            self.dark_filter_note_lbl.show()
        else:
            self.dark_studio_status_lbl.setText(
                "Camera Feed active. Enable to hide raw camera and render black skeleton canvas."
            )
            self.dark_filter_note_lbl.hide()

    def sync_selection_info(self) -> None:
        sel = self.engine.shape_manipulator.get_selected(self.engine.scene)
        in_transform = self.engine.active_tool == ToolMode.TRANSFORM
        has_sel = sel is not None
        for w in (
            self.w_plus_btn,
            self.w_minus_btn,
            self.h_plus_btn,
            self.h_minus_btn,
            self.flip_h_btn,
            self.flip_v_btn,
            self.reset_orient_btn,
            self.bring_front_btn,
            self.send_back_btn,
            self.dup_sel_btn,
            self.delete_sel_btn,
            self.sel_rot_slider,
            self.enter_transform_btn,
            self.toggle_3d_sel_btn,
            self.yaw_minus_btn,
            self.yaw_plus_btn,
            self.pitch_minus_btn,
            self.pitch_plus_btn,
        ):
            w.setEnabled(has_sel)

        can_revert = isinstance(sel, GeometricShape) and sel.original_stroke is not None
        self.revert_freehand_btn.setEnabled(can_revert)

        if sel is None:
            self.sel_info_lbl.setText("No object selected. Use Select (V) or Pinch.")
            self.enter_transform_btn.setChecked(False)
            self.enter_transform_btn.setText("Enter Transform Mode (2-Hand)")
            self.toggle_3d_sel_btn.setChecked(False)
            self.sel_rot_lbl.setText("0°")
        else:
            name = sel.shape_type.value.replace("_", " ").title()
            mode_tag = " [Transform Active]" if in_transform else ""
            is_3d = (
                (not isinstance(sel, FreehandStroke) and sel.shape_type in THREE_D_SHAPE_TYPES)
                or getattr(sel, "depth_3d", 0.0) > 0.005
                or getattr(sel.style, "brush_style", BrushStyle.STANDARD) != BrushStyle.STANDARD
            )
            self.sel_info_lbl.setText(f"Selected: {name} (#{sel.id[:6]}){mode_tag}")
            self.toggle_3d_sel_btn.blockSignals(True)
            self.toggle_3d_sel_btn.setChecked(is_3d)
            self.toggle_3d_sel_btn.setEnabled(
                isinstance(sel, FreehandStroke) or sel.shape_type not in THREE_D_SHAPE_TYPES
            )
            self.toggle_3d_sel_btn.blockSignals(False)
            for tb in (
                self.yaw_minus_btn,
                self.yaw_plus_btn,
                self.pitch_minus_btn,
                self.pitch_plus_btn,
            ):
                tb.setEnabled(has_sel)
            self.enter_transform_btn.blockSignals(True)
            self.enter_transform_btn.setChecked(in_transform)
            self.enter_transform_btn.setText(
                "Exit Transform Mode" if in_transform else "Enter Transform Mode (2-Hand)"
            )
            self.enter_transform_btn.blockSignals(False)
            rot_val = int(round(sel.rotation_deg)) % 360
            self.sel_rot_slider.blockSignals(True)
            self.sel_rot_slider.setValue(rot_val)
            self.sel_rot_slider.blockSignals(False)
            self.sel_rot_lbl.setText(f"{rot_val}°")

    def apply_theme(self, tokens: ThemeTokens) -> None:
        self.apply_shadow_color(tokens.shadow_rgba)
        for card in self._cards:
            card.apply_icon_color(tokens.text_secondary)
        for cb in self._combos:
            cb.set_icon_color(tokens.text_secondary)
            cb.set_popup_palette(
                is_dark=tokens.is_dark,
                accent_hex=tokens.accent,
                is_neon=(tokens.mode == ThemeMode.NEON_CYBER),
            )
        for idx, icon_name in enumerate(self._tab_icons):
            if idx < self.tabs.count():
                self.tabs.setTabIcon(idx, make_icon(icon_name, tokens.icon_color, 15))
        for stamp_btn in self.findChildren(QtWidgets.QPushButton):
            ic = stamp_btn.property("iconName")
            if ic:
                stamp_btn.setIcon(make_icon(str(ic), tokens.icon_color, 15))

    def handle_gesture_hover(self, local_pos: QtCore.QPoint) -> UIHoverHit | None:
        if not self.isVisible() or not self.rect().contains(local_pos):
            return None
        child = find_interactive_child(self, local_pos)
        if child is None:
            return None
        t_key, lbl = widget_target_identity(child)
        return UIHoverHit(
            target_key=t_key,
            label=lbl,
            activate=lambda p=QtCore.QPoint(local_pos): self.handle_gesture_point(p, True),
            widget=child,
        )

    def handle_gesture_point(self, local_pos: QtCore.QPoint, is_press: bool) -> bool:
        if not self.isVisible() or not self.rect().contains(local_pos):
            return False
        trigger_widget_at_point(self, local_pos, is_press)
        return True
