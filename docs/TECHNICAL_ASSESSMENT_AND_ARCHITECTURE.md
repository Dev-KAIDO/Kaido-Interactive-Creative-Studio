# Technical Assessment & Modular Architecture

## Phase 1: Legacy Code Analysis & Kaido Skills Evaluation

### 1.1 Existing Experimental Scripts Audit

Four baseline experimental Python scripts were inspected and preserved verbatim under `legacy/` for traceability:

| File | Original Purpose | Reusable Strengths | Bugs & Architectural Limitations |
|------|-----------------|--------------------|----------------------------------|
| `legacy/classHand.py` | Reusable `HandDetector` wrapper over `mp.solutions.hands.Hands` | Clean encapsulation idea (`process_image`, `findPosition`, `findPositionFingers`), configurable confidence thresholds | 1. Thumb check `lm[4][1] < lm[3][1]` ignores handedness (fails for non-mirrored or opposite hand).<br>2. `findPositionFingers()` crashes with `IndexError` when no hand is detected.<br>3. Assumes vertical upright hand (`tip.y < pip.y`); fails on rotated hands.<br>4. Discards sub-pixel float coordinates and 3D `z`/handedness.<br>5. No `close()` lifecycle cleanup for MediaPipe resources. |
| `legacy/drawForFingers.py` | Finger-controlled air canvas (`OpenCV` window) | Concept of separate hover/selection mode vs draw mode, color switching via finger combinations, eraser size contrast | 1. Hardcoded `1280x720` `imgCanvas` crashes on cameras defaulting to `640x480` (verified on local hardware).<br>2. Operator-precedence bug `fingers[1] and not fingers[2] or not fingers[1]` causes unintended drawing when index is down.<br>3. Sequential `if` statements (not `elif`) cause overlapping finger masks to overwrite previous colors.<br>4. Binary threshold compositing (`> 50`) drops dark colors and creates aliasing artifacts.<br>5. No stroke smoothing, no undo/redo, no camera error check (`_, frame = cap.read()`). |
| `legacy/air_drawing.py` | Air drawing with glow, draggable text, particles, and open-palm clear | 1. Golden `Particle` spark trail (`life`, `vx`, `vy`, `size`).<br>2. Dual-pass `GaussianBlur` glow composite.<br>3. Interactive draggable object concept (`dragging`, `text_pos`). | 1. Duplicates MediaPipe setup instead of using a shared tracker.<br>2. Flat `points` list connects unrelated strokes with stray lines and redraws `O(N)` segments every frame.<br>3. Raw pixel pinch thresholds (`< 30 px`, `> 40 px`) break with camera distance or resolution.<br>4. Instant single-frame palm clear causes accidental canvas wipes. |
| `legacy/rasngan.py` | Palm-centered swirling energy vortex (`Particle`) | Spiral emitter around landmark `9` (middle finger MCP / palm center) using rotating angle (`angle += 0.5`) | 1. Duplicates `Particle` class from `air_drawing.py`.<br>2. Unbounded particle accumulation risk if emission rate rises.<br>3. Open-palm pose conflicts with `air_drawing.py` clear gesture.<br>4. No delta-time (`dt`) physics scaling or configurable parameters. |

### 1.2 Kaido Skills (`C:\Users\LENOVO\.kaido-skills`) Assessment

The Kaido Skills collection was evaluated for engineering practices directly applicable to a real-time PySide6 + Computer Vision desktop application:

- **Adopted from `code-engineering`**:
  - Strict layered architecture: pure Python/NumPy/OpenCV domain modules have **zero PySide6/Qt imports** and no circular dependencies.
  - Small single-responsibility modules (<300–400 LOC), SOLID interfaces (`FrameSource`, `PointFilter`, `VisualEffect`, `CameraFilter`), and explicit tradeoff documentation.
- **Adopted from `design-desktop`**:
  - Consistent 4px/8px spacing grid, glassmorphic token system (`Dark Glass`, `Light Glass`, `Neon Cyber`), keyboard shortcuts (`Ctrl+Z`, `Ctrl+Shift+Z`, `Delete`, `F11`, `Escape`), custom SVG/vector iconography, OS-safe translucent styling, and `QThread` off-UI camera processing.
- **Adopted from `repair-stability`**:
  - Graceful camera initialization fallback (`SyntheticFrameSource` demo mode + retry action), strict null/frame-read guards, bounded particle pools (`deque(maxlen=600)`), and deterministic teardown (`closeEvent` thread join + `VideoCapture` / MediaPipe release).
- **Adopted from `testing-comprehensive`**:
  - Deterministic unit tests using synthetic frames/landmarks, headless PySide6 widget interaction testing with `QApplication` + `QTest`, and non-blank visual grab verification.
- **Skipped as out-of-scope**: Web/Next.js/Playwright/database/microservices guides in the multi-domain skill repository.

---

## Phase 2: Modular Architecture & Design Tradeoffs

### 2.1 Package Layout

```text
src/kaido_studio/
├── core/            # Domain models, events, StudioEngine orchestrator, compositor
├── config/          # Pydantic-validated settings & JSON persistence
├── camera/          # CameraManager, FrameSource protocol, synthetic fallback, QThread worker
├── tracking/        # MediaPipe HandTracker, handedness, palm-scale metrics, orientation-safe fingers
├── gestures/        # Scale-invariant GestureRecognizer, stabilization buffer, cooldowns, mapping
├── drawing/         # One Euro / Kalman / EMA smoothers, scene graph, undo/redo, cached layer
├── shapes/          # Contour-based shape recognition, geometric correction, selection & manipulation
├── effects/         # Bounded particle engine + 7 configurable effects (trail, glow, rainbow, aura, spiral, light, motion)
├── camera_fx/       # Modular real-time camera visual modes (Natural, B&W, Gray, Negative, Sepia, Edges, Artistic)
├── colors/          # ColorManager, circular HSV wheel math, presets, custom/favorites, opacity & brush state
└── ui/              # PySide6 ThemeManager, GlassPanel, MainWindow, Workspace, FloatingToolbar, SidePanel, ColorStudio
```

### 2.2 Key Engineering Tradeoff Decisions

1. **Stroke Smoothing: One Euro Filter (default) vs Kalman Filter vs Moving Average**
   - *Moving Average / EMA*: Simple and cheap, but suffers from a fixed lag-vs-jitter tradeoff (heavy smoothing lags behind fast strokes; light smoothing leaves jitter at slow speeds).
   - *2D Constant-Velocity Kalman Filter*: Smooths noise well and predicts motion, but introduces overshoot on sharp corners (triangles, squares) and requires tuning process/measurement covariance per FPS.
   - *One Euro Filter (Casiez et al., 2012)*: Adapts its cutoff frequency dynamically to pointer speed — low cutoff at rest/slow speeds (eliminates MediaPipe landmark tremor), high cutoff at fast speeds (near-zero lag). **Decision**: Implement all three behind a shared `PointFilter` protocol so users/tests can compare or switch in Settings, with **One Euro Filter** as the default.

2. **Drawing & Shape Model: Hybrid Vector Scene Graph + Cached Raster vs Pure Raster Canvas**
   - Pure raster (`np.ndarray`) cannot select, move, resize, rotate, or recolor recognized shapes after drawing, and breaks on dynamic camera resolutions.
   - **Decision**: Store all committed strokes and corrected shapes in normalized `[0..1]` scene coordinates (`DrawingScene`), backed by a dirty-flagged cached BGRA raster layer at the active workspace resolution. Active strokes render incrementally (`O(1)` per frame), and full scene re-rasterization only triggers on commit, undo/redo, object transform, or window resize.

3. **Real-Time Concurrency: `QThread` Latest-Frame Producer vs `QTimer` UI-Thread Polling**
   - Polling `cap.read()` and `hands.process()` on the UI thread causes noticeable stutter whenever MediaPipe takes 25–45 ms.
   - **Decision**: Dedicated `CameraWorker(QThread)` executes capture + camera filter + hand tracking off the UI thread and pushes packets via signal/slot with backpressure dropping (`max_pending=1`), keeping UI hover, animations, and rendering responsive at 60 FPS.
