<div align="center">

<img src="./assets/app-icon.svg" alt="Kaido Interactive Creative Studio Icon" width="96" height="96">

<br>

<img src="./assets/hero-banner.svg" alt="Kaido Interactive Creative Studio Hero Banner" width="100%">

<br><br>

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PySide6](https://img.shields.io/badge/UI-PySide6%20Glassmorphism-41CD52?style=for-the-badge&logo=qt&logoColor=white)](https://doc.qt.io/qtforpython-6/)
[![OpenCV](https://img.shields.io/badge/Vision-OpenCV%204.11%2B-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/Tracking-MediaPipe%20Hands-0097A7?style=for-the-badge&logo=google&logoColor=white)](https://developers.google.com/mediapipe)
[![Platform](https://img.shields.io/badge/Windows-Standalone%20EXE-0078D4?style=for-the-badge&logo=windows&logoColor=white)](#-windows-executable-build)
[![Tests](https://img.shields.io/badge/Pytest-68%20Passed-16A34A?style=for-the-badge&logo=pytest&logoColor=white)](#-testing--verification)
[![Lint](https://img.shields.io/badge/Ruff-Clean-D7FF64?style=for-the-badge&logo=ruff&logoColor=black)](#-testing--verification)

<br>

**Draw in mid-air with both hands. Sculpt lit 3D geometry. Manipulate your canvas in real time inside a Dark Glassmorphism desktop studio powered by MediaPipe Hands, OpenCV, NumPy, and PySide6.**

[Quick Start](#-quick-start) • [Live Showcase](#-live-studio-showcase) • [3D & Dual-Hand Engine](#-key-capabilities) • [Gesture Guide](#-hand-gestures--interactions) • [Architecture](#-modular-architecture) • [Windows Build](#-windows-executable-build)

</div>

---

## ✨ Live Studio Showcase

> All captures below are rendered directly from the live **PySide6 + OpenCV + MediaPipe** desktop compositor across Dark Studio, themes, 3D lighting, and dual-hand Transform telemetry.

<div align="center">

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./assets/screenshots/studio-3d-dark-studio.png" alt="Dark Tracking Studio with 3D Shapes and Dual Hand Skeletons" width="100%">
      <br>
      <sub><b>🌑 Dark Tracking Studio + 3D Geometry</b><br>Pure <code>#000000</code> workspace • Dual 21-landmark skeletons • Sphere, Cube, Pyramid &amp; Neon Tube 3D</sub>
    </td>
    <td width="50%" align="center">
      <img src="./assets/screenshots/studio-dark-glass.png" alt="Dark Glass Theme with Color Studio and 3D Primitives" width="100%">
      <br>
      <sub><b>🎨 Dark Glass + Radial Color Studio</b><br>Glassmorphic HUD • Circular Color Studio • 2-row Quick Selection Bar • Phong-shaded 3D</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="./assets/screenshots/studio-light-glass.png" alt="Light Glass Theme with Flipped 3D Arrow and FX Inspector" width="100%">
      <br>
      <sub><b>❄️ Light Glass Theme + FX Inspector</b><br>Adaptive frosted UI • Flipped Extrude 3D Arrow &amp; Sphere • Real-time FX controls</sub>
    </td>
    <td width="50%" align="center">
      <img src="./assets/screenshots/studio-neon-cyber.png" alt="Neon Cyber Theme with Two-Hand 6-DOF Transform Mode" width="100%">
      <br>
      <sub><b>⚡ Neon Cyber + Two-Hand Transform</b><br>Live 6-DOF dual-hand connector • Live Scale, Roll &amp; 3D Orbit telemetry • Cam FX panel</sub>
    </td>
  </tr>
</table>

</div>

---

## 🚀 Key Capabilities

| System | Highlights |
|---|---|
| **👐 Dual-Hand Control Architecture** | Simultaneous 2-hand 21-landmark tracking via MediaPipe Hands with mirror-aware `HandAssignmentManager`, swappable Primary/Secondary roles, independent per-hand gesture mappings, and optional Hand Calibration wizard (`tracking/calibration.py`). |
| **🧊 3D Creative Studio** | True perspective-projected & Phong/faceted-lit 3D geometry (**Cube 3D**, **Sphere 3D**, **Pyramid 3D**, **Cylinder 3D**), plus **Extrude 3D** and **Neon Tube 3D** dimensional stroke brushes (`drawing/render_3d.py`) alongside smart 2D geometric shape auto-correction. |
| **🪄 Smart Air Drawing & Precision** | Adaptive **One Euro Filter** smoothing, **Mirror Symmetry (`K`)**, automatic recognition & geometric correction for `Line`, `Rectangle`, `Square`, `Circle`, `Ellipse`, `Triangle`, `Polygon`, and `Arrow`, plus object Resize (`+`/`-`), Horizontal/Vertical Flip (`H`/`F`), Z-Order Layers (`PgUp`/`PgDown`), Duplicate (`Ctrl+D`), and single-commit Undo/Redo. |
| **🌀 6-DOF Two-Hand Transform Mode** | Dedicated spatial mode (`T` / `4`) combining midpoint translation, proportional distance scaling, roll rotation, and real-time 3D pitch/yaw tilting—with flicker-grace tracking protection so brief occlusions never cause jumps. |
| **🌑 Dark Tracking Studio (`D`)** | Privacy-first pure `#000000` canvas that keeps MediaPipe tracking active internally while hiding the raw camera feed and rendering smooth dual-hand skeletons, strokes, 3D objects, and particle FX. |
| **🎇 Real-Time Particle FX & Cam Filters** | 7 composable effects (**Particle Trail**, **Neon Glow**, **Rainbow Trail**, **Magic Aura**, **Spiral Particles**, **Light Trails**, **Hand Aura**) paired with 7 camera filters (**Natural**, **Black & White**, **Grayscale**, **Negative**, **Sepia**, **Edge Detection**, **Artistic**). |
| **🪟 Glassmorphism Design & Speed** | 3 unified Glassmorphism themes (**Dark Glass**, **Light Glass**, **Neon Cyber**), compact 2-row Selection Action Bar, custom app icon (`assets/app-icon.svg`), UI-excluded vector/effect compositing, static layer caching, and **Quality / Balanced / Performance** runtime profiles. |

---

## 👋 Hand Gestures & Interactions

<div align="center">
<img src="./assets/gesture-cheatsheet.svg" alt="Hand Gesture Cheatsheet" width="100%">
</div>

<br>

- **Customizable Role & Gesture Mapping**: Open **Inspector → Hands** to assign Primary/Secondary roles, swap left/right dominance, calibrate pinch/smoothing sensitivity, or customize gesture-to-action rules per hand.
- **Anti-Flicker Stabilization**: Temporal stability framing, pinch release hysteresis, per-command cooldowns, and gesture conflict guards prevent accidental mode switching or stray strokes.

---

## 🔷 Intelligent Shapes & Visual Effects

<div align="center">
<img src="./assets/shapes-and-effects.svg" alt="Smart Shapes and Visual Effects Gallery" width="100%">
</div>

---

## 🏗️ Modular Architecture

The legacy monolithic prototypes were refactored into an off-UI threaded PySide6 + OpenCV engine with strict separation of concerns, Pydantic-validated persistent JSON settings, rotating diagnostics, and dirty-region vector/effect caching:

<div align="center">
<img src="./assets/architecture-pipeline.svg" alt="Modular 6-Stage Real-Time Pipeline" width="100%">
</div>

### Package Layout

```text
Creative Studio/
├── main.py                                  # Desktop entry point, CLI flags (--smoke-ms, --log-level), app icon wiring
├── pyproject.toml                           # PEP 621 package metadata, dependencies & Ruff rules
├── requirements.txt                         # Minimal runtime dependency list
├── assets/
│   ├── app-icon.svg & app-icon.png          # Custom obsidian-glass 3D cube & neon stroke app icon (512x512)
│   ├── hero-banner.svg                      # Project showcase banner
│   ├── architecture-pipeline.svg            # 6-stage pipeline diagram
│   ├── gesture-cheatsheet.svg               # Default dual-hand gesture guide
│   ├── shapes-and-effects.svg               # Shape correction & FX overview
│   └── screenshots/                         # Live rendered Dark Glass, Dark Studio 3D, Light Glass & Neon Cyber captures
├── packaging/
│   ├── kaido_icon.ico                       # Multi-resolution Windows executable icon (16px–256px)
│   ├── kaido_studio.spec                    # PyInstaller --onedir Windows bundle specification
│   └── build_windows.ps1                    # Automated Windows executable build script
├── src/kaido_studio/
│   ├── core/                                # StudioEngine orchestrator, Cursor, Audio cues, Models, Logging & Events
│   ├── camera/                              # OpenCV capture manager (DSHOW/fallback) & QThread CameraWorker
│   ├── tracking/                            # MediaPipe Hands dual-hand tracker, assignment & calibration engine
│   ├── gestures/                            # Pinch hysteresis, temporal buffering & DualHandGestureCoordinator
│   ├── drawing/                             # Vector Scene canvas, One Euro/Kalman smoothing & 3D mesh/extrude renderer
│   ├── shapes/                              # Contour recognizer, geometric autocorrector & hit-test manipulator
│   ├── transform/                           # Two-hand 6-DOF Transform controller (translate, scale, roll, yaw/pitch)
│   ├── effects/                             # Particle emitter, Neon Glow, Rainbow, Magic Aura, Spiral & Light Trails
│   ├── camera_fx/                           # Modular 7-mode OpenCV camera filter pipeline
│   ├── colors/                              # Color palette studio manager & harmony presets
│   ├── dark_studio/                         # Pure #000000 Dark Studio frame & smoothed hand skeleton renderer
│   ├── config/                              # Pydantic settings schema, migrations & atomic persistence
│   └── ui/                                  # MainWindow, QSS Glassmorphism themes, vector icons & floating widgets
└── tests/                                   # 15 pytest suites covering tracking, dual-hand, 3D, transform, perf & UI
```

---

## ⚡ Quick Start

### Prerequisites
- **Python 3.10 or 3.11** (Windows, macOS, or Linux desktop)
- **Webcam** (optional for headless smoke runs or unit tests; recommended `1280×720` for live creative interaction)

### 1. Clone & Install

```bash
git clone https://github.com/Dev-KAIDO/Kaido-Interactive-Creative-Studio.git
cd "Kaido-Interactive-Creative-Studio"

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

### 2. Launch the Application

```bash
python main.py
```

#### Useful Runtime Options

```bash
# Quick headless/GUI startup self-check (auto-exits after 3000 ms)
python main.py --smoke-ms 3000 --log-level INFO

# Select a specific camera index or disable audio cues
python main.py --camera 1 --no-audio
```

---

## 📦 Windows Executable Build

A reproducible PyInstaller packaging workflow bundles `main.py`, the custom multi-resolution **Kaido Studio icon** (`packaging/kaido_icon.ico`), MediaPipe Hands model resources, OpenCV binaries, and PySide6 plugins into a standalone `--onedir` desktop build:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File packaging\build_windows.ps1 -Clean
```

Or specify a particular Python 3.10/3.11 interpreter:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File packaging\build_windows.ps1 -PythonExe "C:\Path\To\Python311\python.exe" -Clean
```

Output executable:

```text
dist\KaidoCreativeStudio\KaidoCreativeStudio.exe
```

Smoke-test the compiled `.exe`:

```powershell
Start-Process -FilePath ".\dist\KaidoCreativeStudio\KaidoCreativeStudio.exe" -ArgumentList "--smoke-ms","4500","--log-level","INFO" -Wait -PassThru
```

Diagnostic logs are stored cleanly in `%USERPROFILE%\.kaido_creative_studio\logs\kaido_studio.log` (never uploaded or committed).

---

## ⌨️ Keyboard Shortcuts

| Shortcut | Action |
|---|---|
| `B` / `1` | Switch to **Smart Draw** |
| `E` / `2` | Switch to **Eraser** |
| `V` / `3` | Switch to **Select Object** |
| `T` / `4` | Switch to **Two-Hand Transform** |
| `G` | Cycle **3D Brush Style** (`Standard` → `Extrude 3D` → `Neon Tube 3D`) |
| `K` | Toggle **Mirror Symmetry Drawing** |
| `D` | Toggle **Dark Tracking Studio** |
| `C` | Toggle Floating **Color Studio** |
| `X` or `Ctrl+Shift+E` | Toggle **Visual Effects Engine** |
| `M` | Cycle **Camera Visual Modes** |
| `H` / `F` | **Flip Selected Object** Horizontally / Vertically |
| `+` (`=`) / `-` | Increase / Decrease **Selected Object Size** (or Brush Width) |
| `[` / `]` | Rotate **Selected Object** `-15°` / `+15°` |
| `R` | Reset **Selected Object Orientation & Flip** |
| `Arrow Keys` / `Shift+Arrows` | Nudge **Selected Object** smoothly |
| `PgUp` / `PgDown` | Bring **Selected Object** Forward / Send Backward |
| `Ctrl+D` | Duplicate **Selected Object** |
| `Delete` | Delete **Selected Object** |
| `Ctrl+Z` / `Ctrl+Y` (`Ctrl+Shift+Z`) | **Undo** / **Redo** |
| `Ctrl+S` | Export **Studio Snapshot (PNG)** |
| `Ctrl+/` | Collapse / Expand **Right Studio Inspector** |
| `F11` | Toggle **Fullscreen Mode** |
| `Esc` | Cancel active gesture / clear selection |

---

## 🧪 Testing & Verification

The project enforces strict formatting, linting, stability, 3D rendering, dual-hand coordination, and GUI regression coverage across **Python 3.10 & 3.11**:

```bash
# Run formatting & lint verification
python -m ruff format --check src tests main.py
python -m ruff check src tests main.py

# Run complete automated pytest suite
python -m pytest -v
```

---

<div align="center">

Built with ❤️ and Computer Vision by **[Dev-KAIDO](https://github.com/Dev-KAIDO)**

</div>
