<div align="center">

<img src="./assets/hero-banner.svg" alt="Kaido Interactive Creative Studio Hero Banner" width="100%">

<br><br>

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PySide6](https://img.shields.io/badge/UI-PySide6%20Glassmorphism-41CD52?style=for-the-badge&logo=qt&logoColor=white)](https://doc.qt.io/qtforpython-6/)
[![OpenCV](https://img.shields.io/badge/Vision-OpenCV%204.11%2B-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/Tracking-MediaPipe%20Hands-0097A7?style=for-the-badge&logo=google&logoColor=white)](https://developers.google.com/mediapipe)
[![Tests](https://img.shields.io/badge/Pytest-21%20Passed-16A34A?style=for-the-badge&logo=pytest&logoColor=white)](#-testing--verification)
[![Lint](https://img.shields.io/badge/Ruff-Clean-D7FF64?style=for-the-badge&logo=ruff&logoColor=black)](#-testing--verification)

<h3>🎨 A Real-Time Hand-Gesture Creative Studio — Smart Air Drawing, Shape AI, Particle VFX, Camera Filters &amp; Glassmorphism UI</h3>

<p>
  <a href="#-live-studio-showcase">🖼️ Screenshots</a> ·
  <a href="#-hand-gesture-controls">🖐️ Gestures</a> ·
  <a href="#-smart-drawing--shape-ai">📐 Shape AI &amp; VFX</a> ·
  <a href="#-modular-architecture">🧱 Architecture</a> ·
  <a href="#-quick-start">🚀 Quick Start</a> ·
  <a href="#-keyboard-shortcuts">⌨️ Shortcuts</a>
</p>

</div>

---

> [!IMPORTANT]
> **From Experimental Scripts to a Unified Desktop Studio:** This repository transforms four standalone OpenCV scripts (preserved intact in [`legacy/`](./legacy)) into an engineered, thread-safe, 11-subsystem PySide6 + Computer Vision creative studio with zero external config dependencies (`stdlib dataclasses`).

---

## 🖼️ Live Studio Showcase

<table>
  <tr>
    <td align="center" width="33%">
      <strong>Dark Glass Theme + Color Studio</strong><br><br>
      <img src="./assets/screenshots/studio-dark-glass.png" alt="Kaido Creative Studio Dark Glass Theme with Circular Color Wheel" width="100%">
      <sub>Floating Circular HSV Wheel • Neon Glow • Rasengan Vortex • Live Hand Skeleton</sub>
    </td>
    <td align="center" width="33%">
      <strong>Light Glass Theme + Effects Inspector</strong><br><br>
      <img src="./assets/screenshots/studio-light-glass.png" alt="Kaido Creative Studio Light Glass Theme with Effects Inspector" width="100%">
      <sub>Frosted Alabaster Glass • Per-Effect Parameter Controls • Smart Selection Handles</sub>
    </td>
    <td align="center" width="33%">
      <strong>Neon Cyber Theme + Camera FX</strong><br><br>
      <img src="./assets/screenshots/studio-neon-cyber.png" alt="Kaido Creative Studio Neon Cyber Theme with Camera Visual Modes" width="100%">
      <sub>Cyber Magenta Accents • 7 Camera Visual Modes • Mirror &amp; HUD Toggles</sub>
    </td>
  </tr>
</table>

---

## 🖐️ Hand Gesture Controls

<div align="center">
  <img src="./assets/gesture-cheatsheet.svg" alt="Hand Gesture Controls Cheat Sheet" width="100%">
</div>

<details>
<summary><strong>🎛️ Interactive Gesture Engineering Details (Calibration, Stabilization &amp; Remapping)</strong></summary>
<br>

| Gesture | Pose Signature | Default Action | Stability Guard |
|---|---|---|---|
| **Draw** | Index finger extended only | Smart Air Drawing (or Eraser if Eraser tool active) | Entry debounce + immediate raw-exit stops stray end hooks |
| **Hover / Select** | Index + Middle extended | Pointer cursor &amp; shape selection hover | Temporal stabilization frames (`default: 3`) |
| **Pinch / Grab** | Thumb tip + Index tip pinched | Move, resize, rotate shapes &amp; click floating UI | Palm-scale normalized hysteresis (`enter 0.38 / exit 0.52`) |
| **Erase** | Closed fist (all 5 curled) | Spatial segment-splitting eraser | Single grouped Undo step per continuous erase session |
| **Color Studio** | 3 fingers (Index + Middle + Ring) | Toggle Floating Glass Color Studio | Rising-edge one-shot trigger + cooldown (`0.85s`) |
| **Effects Switch** | 4 fingers (no Thumb) | Master Visual Effects toggle | Rising-edge one-shot trigger + cooldown (`0.85s`) |
| **Open Palm** | All 5 fingers spread | Swirling Spiral Vortex Energy *(or Hold-to-Clear if remapped)* | Configurable hold timer (`1.4s`) prevents accidental wipes |

All finger checks are **orientation-invariant** (radial distance + joint cosine alignment) and **handedness-agnostic** (Left/Right/mirrored safe), and every mapping can be customized live in the **Gestures** tab.

</details>

---

## 📐 Smart Drawing, Shape AI & Visual Effects

<div align="center">
  <img src="./assets/shapes-and-effects.svg" alt="Smart Shape Correction, 7 Visual Effects, and 7 Camera Visual Modes" width="100%">
</div>

### Key Capabilities at a Glance

| Domain | Highlights |
|---|---|
| **Stroke Smoothing** | Switch live between **One Euro Filter** (velocity-adaptive: smooth at rest, zero lag on fast sweeps), **2D Kalman Filter**, and **Moving Average**. |
| **Smart Shape AI** | Isotropic aspect-aware OpenCV contour recognition snaps rough **Lines**, **Circles**, **Triangles**, **Squares**, **Rectangles**, and **Convex Polygons** while preserving expressive freehand waves. |
| **Shape Manipulation** | Select any shape or stroke to **Move**, **Resize** via corner handles, **Rotate** via top stem, **Recolor / Restyle**, or **Delete** with full **Undo / Redo** (`60` snapshots). |
| **7 Real-Time VFX** | Bounded particle pool (`maxlen=600`) with $\Delta t$ physics: **Particle Trail**, **Neon Glow** (half-res bloom), **Rainbow Trail**, **Magic Aura**, **Spiral Particles**, **Light Trails**, and **Kinetic Hand Burst**. |
| **7 Camera Modes** | **Natural**, **Black &amp; White**, **Grayscale**, **Negative**, **Sepia**, **Edge Detection**, and **Artistic Paint** with adjustable mix intensity — computed separately from hand tracking. |
| **Advanced Color Studio** | Anti-aliased circular HSV color wheel with live center preview, RGB mixer, Brightness/Opacity/Brush sliders, 16 presets, pinned favorites, custom picker, and hand-pinch picking. |

---

## 🧱 Modular Architecture

<div align="center">
  <img src="./assets/architecture-pipeline.svg" alt="Kaido Creative Studio Real-Time Architecture Pipeline" width="100%">
</div>

<details>
<summary><strong>🗺️ Explore Live Mermaid Architecture Graph &amp; Package Layout</strong></summary>
<br>

```mermaid
flowchart LR
    CAM["CameraManager (CAP_DSHOW / Demo Fallback)"] --> W["CameraWorker (QThread)"]
    W --> RAW["Unfiltered BGR Frame"]
    RAW --> HT["HandTracker (21 Normalized Landmarks)"]
    HT --> GR["GestureRecognizer (Hysteresis + Cooldown)"]
    GR --> ENG["StudioEngine (Thread-Safe Orchestrator)"]
    RAW --> CFX["CameraFilterPipeline (7 Visual Modes)"]
    ENG --> DRW["DrawingScene (One Euro + Cached BGRA)"]
    ENG --> SHP["ShapeRecognizer &amp; ShapeManipulator"]
    CFX --> COMP["Alpha &amp; Additive Compositor"]
    DRW --> COMP
    SHP --> COMP
    COMP --> VFX["EffectsEngine (600-Particle Pool)"]
    VFX --> UI["PySide6 MainWindow (Glassmorphism + 3 Themes)"]
```

```text
├── main.py                              # Application entry point
├── pyproject.toml                       # Build, pytest, and ruff configuration
├── requirements.txt                     # Runtime & dev dependencies
├── assets/                              # Hero SVG banners, diagrams & live screenshots
├── docs/
│   └── TECHNICAL_ASSESSMENT_AND_ARCHITECTURE.md
├── legacy/                              # Original experimental scripts preserved untouched
│   ├── air_drawing.py
│   ├── classHand.py
│   ├── drawForFingers.py
│   └── rasngan.py
├── src/kaido_studio/
│   ├── core/                            # Domain models, EventBus & StudioEngine
│   ├── config/                          # Stdlib dataclass settings & JSON persistence
│   ├── camera/                          # CameraManager, SyntheticFrameSource & QThread worker
│   ├── tracking/                        # MediaPipe HandTracker & orientation-safe fingers
│   ├── gestures/                        # Stabilized GestureRecognizer, hysteresis & cooldowns
│   ├── drawing/                         # One Euro / Kalman / EMA filters & DrawingScene
│   ├── shapes/                          # Contour shape recognition & interactive manipulation
│   ├── effects/                         # Bounded particle engine & 7 visual effects
│   ├── camera_fx/                       # 7 modular camera visual modes
│   ├── colors/                          # ColorManager & circular HSV wheel math
│   └── ui/                              # PySide6 ThemeManager, SVG icons, MainWindow & Glass widgets
└── tests/                               # 21 automated unit, integration & PySide6 GUI tests
```

</details>

<details>
<summary><strong>🔍 Legacy Scripts Audit — What Changed from <code>legacy/</code> to v1.0</strong></summary>
<br>

| Legacy Script | Limitation Fixed in Kaido Creative Studio |
|---|---|
| `legacy/classHand.py` | Replaced brittle `tip.y < pip.y` and left/right-broken thumb checks with orientation-invariant radial/cosine checks, palm-scale normalization, handedness metadata, and `close()` teardown. |
| `legacy/drawForFingers.py` | Eliminated hardcoded `1280x720` crashes on `640x480` cams, fixed the `not fingers[1]` operator-precedence bug, replaced threshold-50 black masking with true BGRA alpha compositing, and added One Euro smoothing + Undo/Redo. |
| `legacy/air_drawing.py` | Replaced `O(N)` per-frame flat line list with a dirty-flagged cached raster layer + spatial segment-splitting eraser, normalized pinch thresholds by palm scale, and added stabilization + cooldowns to prevent accidental wipes. |
| `legacy/rasngan.py` | Generalized the palm-centered vortex into a delta-time, bounded (`maxlen=600`), multi-arm configurable effect inside an extensible 7-effect engine. |

See [docs/TECHNICAL_ASSESSMENT_AND_ARCHITECTURE.md](./docs/TECHNICAL_ASSESSMENT_AND_ARCHITECTURE.md) for the complete engineering analysis.

</details>

---

## 🚀 Quick Start

### 1. Clone & Install

```powershell
git clone https://github.com/Dev-KAIDO/Kaido-Interactive-Creative-Studio.git
cd Kaido-Interactive-Creative-Studio
python -m pip install -r requirements.txt
```

### 2. Launch the Studio

```powershell
python main.py
```

> [!TIP]
> **No webcam connected?** The studio automatically transitions into an animated **Studio Demo Backdrop** with full mouse drawing, shape stamping, color wheel, themes, and one-click **Retry Camera** recovery.

---

## ⌨️ Keyboard Shortcuts

<details>
<summary><strong>Show Full Keyboard &amp; Mouse Shortcut Map</strong></summary>
<br>

| Shortcut | Action |
|---|---|
| `1` / `2` / `3` | Switch to **Smart Draw** / **Eraser** / **Select &amp; Transform** |
| `C` | Toggle Floating **Color Studio** |
| `E` | Toggle **Visual Effects Engine** |
| `M` | Cycle **Camera Visual Modes** |
| `Ctrl+Z` / `Ctrl+Shift+Z` (`Ctrl+Y`) | **Undo** / **Redo** |
| `Delete` | Delete selected shape or stroke |
| `Ctrl+S` | Export artwork as **PNG** |
| `Ctrl+/` | Collapse / Expand **Studio Inspector** |
| `F11` | Toggle Fullscreen |
| `Escape` | Close Color Studio or clear selection |

</details>

---

## ✅ Testing & Verification

Run the automated test suite and linter (compatible with both **Python 3.10** and **Python 3.11**):

```powershell
python -m pytest -v
python -m ruff check src tests main.py
```

- **21 automated tests** covering core config & corrupt-JSON recovery, camera fallback & mirroring, orientation-invariant hand landmarks, One Euro / Kalman / EMA smoothing, spatial eraser splitting, isotropic shape recognition & manipulation, gesture debouncing & hysteresis, bounded particle lifecycle & all 7 effects, all 7 camera filters, circular color wheel math, full `StudioEngine` integration, PySide6 `MainWindow` widget interactions, Dark/Light theme grab verification, and `CameraWorker` threading.
- **Ruff static check**: zero lint or formatting errors.

---

<div align="center">
  <sub>Built with ❤️ by <a href="https://github.com/Dev-KAIDO"><strong>Dev-KAIDO</strong></a> · Engineered with Python, PySide6, OpenCV &amp; MediaPipe</sub>
</div>
