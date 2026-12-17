"""Real-time OpenCV + NumPy 3D geometry & extruded stroke rendering engine."""

from __future__ import annotations

import math

import cv2
import numpy as np

from kaido_studio.core.models import GeometricShape, ShapeType

_LIGHT_DIR = np.array([0.36, -0.58, 0.73], dtype=np.float32)
_LIGHT_DIR /= np.linalg.norm(_LIGHT_DIR)


def _rotation_matrix_3d(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    """Build combined YXZ Euler 3D rotation matrix (yaw -> pitch -> 2D screen roll)."""
    px, py, pz = math.radians(pitch_deg), math.radians(yaw_deg), math.radians(roll_deg)
    cx, sx = math.cos(px), math.sin(px)
    cy, sy = math.cos(py), math.sin(py)
    cz, sz = math.cos(pz), math.sin(pz)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return rz @ rx @ ry


def project_3d_points(
    verts_unit: np.ndarray,
    cx_px: float,
    cy_px: float,
    rx_px: float,
    ry_px: float,
    rz_px: float,
    pitch_deg: float,
    yaw_deg: float,
    roll_deg: float,
    perspective_d: float = 5.6,
) -> tuple[np.ndarray, np.ndarray]:
    """Project local `Nx3` unit coordinates into `(pts_2d_px, pts_3d_rot)` cleanly."""
    rot_m = _rotation_matrix_3d(pitch_deg, yaw_deg, roll_deg)
    scaled = verts_unit.astype(np.float32, copy=True)
    scaled[:, 0] *= rx_px
    scaled[:, 1] *= ry_px
    scaled[:, 2] *= rz_px
    pts_rot = scaled @ rot_m.T
    base_scale = max(24.0, (rx_px + ry_px) * 0.5)
    z_norm = pts_rot[:, 2] / (base_scale * perspective_d)
    persp = 1.0 / np.maximum(0.42, 1.0 - z_norm)
    px = np.round(cx_px + pts_rot[:, 0] * persp).astype(np.int32)
    py = np.round(cy_px + pts_rot[:, 1] * persp).astype(np.int32)
    return np.column_stack([px, py]), pts_rot


def compute_extrude_offset(
    width: int,
    height: int,
    depth_3d: float,
    pitch_deg: float,
    yaw_deg: float,
) -> tuple[int, int]:
    """Compute screen-space directional extrusion offset `(dx, dy)` in pixels."""
    mag = max(4.0, float(depth_3d) * float(min(width, height)))
    yaw_r = math.radians(yaw_deg)
    pitch_r = math.radians(pitch_deg)
    dx = int(round(math.sin(yaw_r) * mag * 0.92))
    dy = int(round(math.sin(pitch_r) * mag * 0.92))
    if dx == 0 and dy == 0:
        dx = max(4, int(round(mag * 0.6)))
        dy = max(4, int(round(mag * 0.6)))
    return dx, dy


def _shade_bgra(
    bgra: tuple[int, int, int, int], shade: float, alpha_scale: float = 1.0
) -> tuple[int, int, int, int]:
    s = max(0.18, min(1.35, float(shade)))
    b = max(0, min(255, int(round(bgra[0] * s))))
    g = max(0, min(255, int(round(bgra[1] * s))))
    r = max(0, min(255, int(round(bgra[2] * s))))
    a = max(18, min(255, int(round(bgra[3] * alpha_scale))))
    return (b, g, r, a)


def _render_polyhedron_faces(
    canvas_bgra: np.ndarray,
    pts_2d: np.ndarray,
    pts_3d: np.ndarray,
    faces: tuple[tuple[int, ...], ...],
    edges: tuple[tuple[int, int], ...],
    bgra: tuple[int, int, int, int],
    thickness: int,
) -> None:
    """Sort 3D faces back-to-front with directional Phong facets and depth-faded edges."""
    cx_poly = float(np.mean(pts_3d, axis=0)[2])
    face_records: list[tuple[float, float, float, tuple[int, ...]]] = []
    for f in faces:
        avg_z = float(np.mean(pts_3d[list(f), 2]))
        v0, v1, v2 = pts_3d[f[0]], pts_3d[f[1]], pts_3d[f[2]]
        normal = np.cross(v1 - v0, v2 - v0)
        n_len = float(np.linalg.norm(normal))
        light_gain = 0.62
        if n_len > 1e-5:
            normal /= n_len
            # Orient normal outward toward viewer half-space for smooth directional shading
            dot = abs(float(np.dot(normal, _LIGHT_DIR)))
            light_gain = 0.34 + 0.88 * (dot**1.15)
        is_front_face = avg_z >= cx_poly - 1e-3
        alpha_sc = 0.44 if is_front_face else 0.18
        face_records.append((avg_z, light_gain, alpha_sc, f))

    face_records.sort(key=lambda rec: rec[0])
    for _, light_gain, alpha_sc, f in face_records:
        poly = pts_2d[list(f)].reshape((-1, 1, 2))
        fill_col = _shade_bgra(bgra, light_gain, alpha_scale=alpha_sc)
        cv2.fillPoly(canvas_bgra, [poly], fill_col, cv2.LINE_AA)

    mean_z = float(np.mean(pts_3d[:, 2]))
    # Draw occluded back wireframe softly first, then bright front edges with specular spine
    for front_pass in (False, True):
        for i0, i1 in edges:
            edge_z = float(pts_3d[i0, 2] + pts_3d[i1, 2]) * 0.5
            is_front = edge_z >= mean_z - 1e-3
            if is_front != front_pass:
                continue
            e_col = _shade_bgra(
                bgra,
                1.18 if is_front else 0.45,
                alpha_scale=1.0 if is_front else 0.40,
            )
            lw = thickness if is_front else max(1, int(round(thickness * 0.52)))
            cv2.line(canvas_bgra, tuple(pts_2d[i0]), tuple(pts_2d[i1]), e_col, lw, cv2.LINE_AA)
            if is_front and thickness >= 4:
                spec = (
                    min(255, e_col[0] + 115),
                    min(255, e_col[1] + 115),
                    min(255, e_col[2] + 115),
                    bgra[3],
                )
                cv2.line(canvas_bgra, tuple(pts_2d[i0]), tuple(pts_2d[i1]), spec, 1, cv2.LINE_AA)


def render_cube_3d(
    canvas_bgra: np.ndarray,
    obj: GeometricShape,
    width: int,
    height: int,
    bgra: tuple[int, int, int, int],
    thickness: int,
) -> None:
    cx = obj.center.x * width
    cy = obj.center.y * height
    rx = max(12.0, obj.width * 0.36 * width)
    ry = max(12.0, obj.height * 0.36 * height)
    rz = (rx + ry) * 0.5
    verts = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ],
        dtype=np.float32,
    )
    pts2d, pts3d = project_3d_points(
        verts, cx, cy, rx, ry, rz, obj.tilt_x, obj.tilt_y, obj.rotation_deg
    )
    faces = (
        (0, 1, 2, 3),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (2, 3, 7, 6),
        (1, 2, 6, 5),
        (0, 3, 7, 4),
    )
    edges = (
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    )
    _render_polyhedron_faces(canvas_bgra, pts2d, pts3d, faces, edges, bgra, thickness)


def render_pyramid_3d(
    canvas_bgra: np.ndarray,
    obj: GeometricShape,
    width: int,
    height: int,
    bgra: tuple[int, int, int, int],
    thickness: int,
) -> None:
    cx = obj.center.x * width
    cy = obj.center.y * height
    rx = max(12.0, obj.width * 0.40 * width)
    ry = max(12.0, obj.height * 0.40 * height)
    rz = (rx + ry) * 0.5
    verts = np.array(
        [
            [-1, 0.85, -1],
            [1, 0.85, -1],
            [1, 0.85, 1],
            [-1, 0.85, 1],
            [0.0, -1.05, 0.0],
        ],
        dtype=np.float32,
    )
    pts2d, pts3d = project_3d_points(
        verts, cx, cy, rx, ry, rz, obj.tilt_x, obj.tilt_y, obj.rotation_deg
    )
    faces = (
        (0, 1, 2, 3),
        (0, 1, 4),
        (1, 2, 4),
        (2, 3, 4),
        (3, 0, 4),
    )
    edges = ((0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4), (2, 4), (3, 4))
    _render_polyhedron_faces(canvas_bgra, pts2d, pts3d, faces, edges, bgra, thickness)


def render_cylinder_3d(
    canvas_bgra: np.ndarray,
    obj: GeometricShape,
    width: int,
    height: int,
    bgra: tuple[int, int, int, int],
    thickness: int,
) -> None:
    cx = obj.center.x * width
    cy = obj.center.y * height
    rx = max(12.0, obj.width * 0.37 * width)
    ry = max(14.0, obj.height * 0.42 * height)
    rz = rx
    n_seg = 24
    thetas = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False, dtype=np.float32)
    top_v = np.column_stack([np.cos(thetas), np.full_like(thetas, -0.85), np.sin(thetas)])
    bot_v = np.column_stack([np.cos(thetas), np.full_like(thetas, 0.85), np.sin(thetas)])
    verts = np.vstack([top_v, bot_v])
    pts2d, pts3d = project_3d_points(
        verts, cx, cy, rx, ry, rz, obj.tilt_x, obj.tilt_y, obj.rotation_deg
    )
    top_2d = pts2d[:n_seg]
    bot_2d = pts2d[n_seg:]
    top_z = float(np.mean(pts3d[:n_seg, 2]))
    bot_z = float(np.mean(pts3d[n_seg:, 2]))

    # Smooth cylindrical specular sheen across side quads sorted back-to-front
    quads: list[tuple[float, float, np.ndarray]] = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        qz = float(pts3d[i, 2] + pts3d[j, 2] + pts3d[n_seg + i, 2] + pts3d[n_seg + j, 2]) * 0.25
        mid_center = (pts3d[i] + pts3d[j] + pts3d[n_seg + i] + pts3d[n_seg + j]) * 0.25
        # Radial normal on curved wall (axis removed via centroid offset)
        axis_mid = (pts3d[:n_seg].mean(axis=0) + pts3d[n_seg:].mean(axis=0)) * 0.5
        radial_n = mid_center - axis_mid
        radial_n[1] *= 0.25
        nlen = float(np.linalg.norm(radial_n)) + 1e-5
        dot_val = float(np.dot(radial_n / nlen, _LIGHT_DIR))
        shade = 0.26 + 0.96 * (max(0.0, 0.5 + 0.5 * dot_val) ** 1.35)
        if qz < 0:
            shade *= 0.72
        poly = np.array([top_2d[i], top_2d[j], bot_2d[j], bot_2d[i]], dtype=np.int32).reshape(
            (-1, 1, 2)
        )
        quads.append((qz, shade, poly))
    quads.sort(key=lambda item: item[0])
    for qz, shade, poly in quads:
        cv2.fillPoly(
            canvas_bgra,
            [poly],
            _shade_bgra(bgra, shade, 0.50 if qz >= 0 else 0.22),
            cv2.LINE_AA,
        )

    cap_order = ((bot_z, bot_2d, 0.55), (top_z, top_2d, 1.08))
    for _, ring_pts, s_gain in sorted(cap_order, key=lambda x: x[0]):
        cv2.fillPoly(
            canvas_bgra,
            [ring_pts.reshape((-1, 1, 2))],
            _shade_bgra(bgra, s_gain, 0.42),
            cv2.LINE_AA,
        )
        cv2.polylines(
            canvas_bgra,
            [ring_pts],
            True,
            _shade_bgra(bgra, s_gain + 0.12, 1.0),
            thickness,
            cv2.LINE_AA,
        )

    # Outer silhouette pillars with subtle specular highlight
    left_i = int(np.argmin(pts2d[:n_seg, 0]))
    right_i = int(np.argmax(pts2d[:n_seg, 0]))
    for idx in (left_i, right_i):
        col = _shade_bgra(bgra, 1.12, 1.0)
        cv2.line(canvas_bgra, tuple(top_2d[idx]), tuple(bot_2d[idx]), col, thickness, cv2.LINE_AA)


def render_sphere_3d(
    canvas_bgra: np.ndarray,
    obj: GeometricShape,
    width: int,
    height: int,
    bgra: tuple[int, int, int, int],
    thickness: int,
) -> None:
    cx = obj.center.x * width
    cy = obj.center.y * height
    rx = max(14.0, obj.width * 0.45 * width)
    ry = max(14.0, obj.height * 0.45 * height)
    rad = int(round((rx + ry) * 0.5))

    # Smooth vectorized per-pixel Phong shading (eliminates concentric contour banding completely)
    x0 = max(0, int(math.floor(cx - rx - 2)))
    y0 = max(0, int(math.floor(cy - ry - 2)))
    x1 = min(width, int(math.ceil(cx + rx + 2)))
    y1 = min(height, int(math.ceil(cy + ry + 2)))
    if x1 > x0 and y1 > y0:
        ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx = xs - cx
        dy = ys - cy
        ang = math.radians(-obj.rotation_deg)
        ca, sa = math.cos(ang), math.sin(ang)
        lx = (dx * ca - dy * sa) / rx
        ly = (dx * sa + dy * ca) / ry
        r2 = lx * lx + ly * ly
        r = np.sqrt(r2)
        aa_mask = np.clip((1.0 - r) * max(rx, ry) * 0.65, 0.0, 1.0)
        nz = np.sqrt(np.maximum(0.0, 1.0 - r2))

        # Directional diffuse + rim Fresnel + tight white glossy highlight
        ndotl = np.maximum(
            0.0, lx * float(_LIGHT_DIR[0]) + ly * float(_LIGHT_DIR[1]) + nz * float(_LIGHT_DIR[2])
        )
        half_v = np.array([0.22, -0.35, 0.91], dtype=np.float32)
        half_v /= np.linalg.norm(half_v)
        ndoth = np.maximum(
            0.0, lx * float(half_v[0]) + ly * float(half_v[1]) + nz * float(half_v[2])
        )
        spec = (ndoth**26) * 1.15
        fresnel = ((1.0 - nz) ** 2.2) * 0.45
        diff = 0.25 + 0.85 * ndotl + fresnel

        patch = canvas_bgra[y0:y1, x0:x1]
        base_a = (bgra[3] / 255.0) * (0.42 + 0.30 * diff + spec * 0.5)
        new_a = np.clip(aa_mask * base_a * 255.0, 0.0, 255.0).astype(np.uint8)
        inside = new_a > 0
        if np.any(inside):
            sb = np.clip(bgra[0] * diff + spec * 245.0, 0.0, 255.0).astype(np.uint8)
            sg = np.clip(bgra[1] * diff + spec * 245.0, 0.0, 255.0).astype(np.uint8)
            sr = np.clip(bgra[2] * diff + spec * 245.0, 0.0, 255.0).astype(np.uint8)
            # Blend smoothly over existing canvas layer inside ROI
            cur_a = patch[:, :, 3].astype(np.float32) / 255.0
            add_a = new_a.astype(np.float32) / 255.0
            out_a = add_a + cur_a * (1.0 - add_a)
            safe_a = np.maximum(1e-4, out_a)
            for ch_idx, src_ch in enumerate((sb, sg, sr)):
                mixed = (
                    src_ch.astype(np.float32) * add_a
                    + patch[:, :, ch_idx].astype(np.float32) * cur_a * (1.0 - add_a)
                ) / safe_a
                patch[:, :, ch_idx] = np.where(
                    inside, np.clip(mixed, 0.0, 255.0).astype(np.uint8), patch[:, :, ch_idx]
                )
            patch[:, :, 3] = np.where(
                inside, np.clip(out_a * 255.0, 0.0, 255.0).astype(np.uint8), patch[:, :, 3]
            )

    # Depth-aware 3D wireframe latitude/longitude arcs hugging sphere surface
    thetas = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False, dtype=np.float32)
    eq = np.column_stack([np.cos(thetas), np.zeros_like(thetas), np.sin(thetas)])
    mer = np.column_stack([np.zeros_like(thetas), np.cos(thetas), np.sin(thetas)])
    for ring_u in (eq, mer):
        pts2d, pts3d = project_3d_points(
            ring_u, cx, cy, rx, ry, rad, obj.tilt_x, obj.tilt_y, obj.rotation_deg, perspective_d=8.5
        )
        front_col = _shade_bgra(bgra, 1.05, 0.65)
        back_col = _shade_bgra(bgra, 0.55, 0.22)
        n_r = len(pts2d)
        for i in range(n_r):
            j = (i + 1) % n_r
            is_f = (pts3d[i, 2] + pts3d[j, 2]) >= 0.0
            cv2.line(
                canvas_bgra,
                tuple(pts2d[i]),
                tuple(pts2d[j]),
                front_col if is_f else back_col,
                max(1, thickness // 2),
                cv2.LINE_AA,
            )

    # Crisp rim outline
    cv2.ellipse(
        canvas_bgra,
        (int(round(cx)), int(round(cy))),
        (int(round(rx)), int(round(ry))),
        obj.rotation_deg,
        0,
        360,
        _shade_bgra(bgra, 1.18, 1.0),
        thickness,
        cv2.LINE_AA,
    )


def render_extruded_polyline(
    canvas_bgra: np.ndarray,
    pts_px: np.ndarray,
    bgra: tuple[int, int, int, int],
    thickness: int,
    dx_px: int,
    dy_px: int,
    *,
    closed: bool = False,
    rainbow_lut: tuple[tuple[int, int, int], ...] | None = None,
) -> None:
    """Render any polyline/stroke/shape with solid volumetric 3D extrusion walls & front bevel."""
    if len(pts_px) < 1:
        return
    steps = max(3, min(5, int(round(math.hypot(dx_px, dy_px) / 4.5))))
    # Thin out hidden back-wall slices on dense freehand curves; the front AA face covers the top
    if len(pts_px) > 48:
        wall_pts = pts_px[::2]
        if not np.array_equal(wall_pts[-1], pts_px[-1]):
            wall_pts = np.vstack([wall_pts, pts_px[-1:]])
    else:
        wall_pts = pts_px
    for layer in range(steps, 0, -1):
        t = layer / float(steps)
        off_x = int(round(dx_px * t))
        off_y = int(round(dy_px * t))
        shifted = wall_pts + np.array([[off_x, off_y]], dtype=np.int32)
        col = _shade_bgra(bgra, 0.34 + (1.0 - t) * 0.40, alpha_scale=0.72)
        if len(shifted) == 1:
            cv2.circle(canvas_bgra, tuple(shifted[0]), max(1, thickness // 2), col, -1, cv2.LINE_8)
        else:
            cv2.polylines(canvas_bgra, [shifted], closed, col, thickness, cv2.LINE_8)

    # Connect crisp corner pillars on geometric polygons or endpoints for freehand curves
    if len(pts_px) >= 2:
        back_pts = pts_px + np.array([[dx_px, dy_px]], dtype=np.int32)
        if closed and len(pts_px) <= 12:
            step_v = 1
        elif closed:
            step_v = max(1, len(pts_px) // 8)
        else:
            step_v = max(1, len(pts_px) - 1)
        rib_col = _shade_bgra(bgra, 0.72, alpha_scale=0.88)
        for idx in range(0, len(pts_px), step_v):
            cv2.line(
                canvas_bgra,
                tuple(pts_px[idx]),
                tuple(back_pts[idx]),
                rib_col,
                max(1, thickness - 1),
                cv2.LINE_AA,
            )

    # Crisp illuminated front face + specular highlight spine
    if len(pts_px) == 1:
        cv2.circle(canvas_bgra, tuple(pts_px[0]), max(2, thickness // 2), bgra, -1, cv2.LINE_AA)
    elif rainbow_lut is not None:
        for idx in range(len(pts_px) - 1):
            bgr = rainbow_lut[(idx * 11) % 180]
            cv2.line(
                canvas_bgra,
                tuple(pts_px[idx]),
                tuple(pts_px[idx + 1]),
                (bgr[0], bgr[1], bgr[2], bgra[3]),
                thickness,
                cv2.LINE_AA,
            )
    else:
        front_col = _shade_bgra(bgra, 1.08, alpha_scale=1.0)
        cv2.polylines(canvas_bgra, [pts_px], closed, front_col, thickness, cv2.LINE_AA)
        if thickness >= 4:
            spec = (
                min(255, bgra[0] + 100),
                min(255, bgra[1] + 100),
                min(255, bgra[2] + 100),
                bgra[3],
            )
            cv2.polylines(canvas_bgra, [pts_px], closed, spec, 1, cv2.LINE_AA)


def render_neon_tube_stroke(
    canvas_bgra: np.ndarray,
    pts_px: np.ndarray,
    bgra: tuple[int, int, int, int],
    thickness: int,
    *,
    closed: bool = False,
    rainbow_lut: tuple[tuple[int, int, int], ...] | None = None,
) -> None:
    """Render volumetric 3D shaded tube with outer halo, body depth, and glossy center core."""
    if len(pts_px) < 1:
        return
    if len(pts_px) == 1:
        cv2.circle(
            canvas_bgra,
            tuple(pts_px[0]),
            max(3, thickness + 3),
            _shade_bgra(bgra, 0.65, 0.42),
            -1,
            cv2.LINE_AA,
        )
        cv2.circle(canvas_bgra, tuple(pts_px[0]), max(2, thickness // 2), bgra, -1, cv2.LINE_AA)
        return

    # Outer volumetric ambient sheath (LINE_8 avoids costly wide-AA edge tables)
    outer_w = max(thickness + 6, int(round(thickness * 1.85)))
    outer_col = _shade_bgra(bgra, 0.55, alpha_scale=0.32)
    cv2.polylines(canvas_bgra, [pts_px], closed, outer_col, outer_w, cv2.LINE_8)

    # Shaded lower cylindrical belly + main color core
    belly = pts_px + np.array([[1, max(1, thickness // 4)]], dtype=np.int32)
    cv2.polylines(
        canvas_bgra, [belly], closed, _shade_bgra(bgra, 0.62, 0.90), thickness, cv2.LINE_AA
    )
    if rainbow_lut is not None:
        for idx in range(len(pts_px) - 1):
            bgr = rainbow_lut[(idx * 11) % 180]
            cv2.line(
                canvas_bgra,
                tuple(pts_px[idx]),
                tuple(pts_px[idx + 1]),
                (bgr[0], bgr[1], bgr[2], bgra[3]),
                thickness,
                cv2.LINE_AA,
            )
    else:
        cv2.polylines(canvas_bgra, [pts_px], closed, bgra, thickness, cv2.LINE_AA)

    # Glossy white cylindrical specular core filament shifted slightly top-left
    hi_pts = pts_px - np.array([[max(1, thickness // 6), max(1, thickness // 6)]], dtype=np.int32)
    hi_w = max(1, thickness // 4)
    cv2.polylines(
        canvas_bgra,
        [hi_pts],
        closed,
        (255, 255, 255, max(140, int(round(bgra[3] * 0.85)))),
        hi_w,
        cv2.LINE_AA,
    )


def render_3d_shape(
    canvas_bgra: np.ndarray,
    obj: GeometricShape,
    width: int,
    height: int,
    bgra: tuple[int, int, int, int],
    thickness: int,
) -> bool:
    """Dispatch dedicated 3D solid primitives; returns True if rendered."""
    if obj.shape_type == ShapeType.CUBE_3D:
        render_cube_3d(canvas_bgra, obj, width, height, bgra, thickness)
        return True
    if obj.shape_type == ShapeType.PYRAMID_3D:
        render_pyramid_3d(canvas_bgra, obj, width, height, bgra, thickness)
        return True
    if obj.shape_type == ShapeType.CYLINDER_3D:
        render_cylinder_3d(canvas_bgra, obj, width, height, bgra, thickness)
        return True
    if obj.shape_type == ShapeType.SPHERE_3D:
        render_sphere_3d(canvas_bgra, obj, width, height, bgra, thickness)
        return True
    return False
