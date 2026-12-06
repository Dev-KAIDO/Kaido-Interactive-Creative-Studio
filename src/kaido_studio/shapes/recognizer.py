"""Contour-based geometric shape recognition and automatic correction."""

from __future__ import annotations

import math
from copy import deepcopy

import cv2
import numpy as np

from kaido_studio.core.models import (
    FreehandStroke,
    GeometricShape,
    Point2D,
    ShapeType,
)


class ShapeRecognizer:
    """
    Analyzes completed air-drawn strokes using isotropic contour geometry.

    Recognizes lines, circles, triangles, squares, rectangles, and convex polygons
    while preserving artistic freehand strokes whose geometry falls below confidence.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.68,
        min_points: int = 6,
        aspect_ratio: float = 16.0 / 9.0,
    ) -> None:
        self.confidence_threshold = float(confidence_threshold)
        self.min_points = int(min_points)
        self.aspect_ratio = max(0.25, float(aspect_ratio))

    def set_aspect_ratio(self, width: int, height: int) -> None:
        if width > 0 and height > 0:
            self.aspect_ratio = float(width) / float(height)

    def recognize_and_correct(self, stroke: FreehandStroke) -> GeometricShape | None:
        pts = stroke.points
        if len(pts) < self.min_points:
            return None

        # Work in isotropic coordinates (y in [0..1], x scaled by aspect_ratio)
        iso = np.array([[p.x * self.aspect_ratio, p.y] for p in pts], dtype=np.float64)
        diffs = np.diff(iso, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        arc_len = float(np.sum(seg_lens))
        if arc_len < 0.06:
            return None

        min_xy = iso.min(axis=0)
        max_xy = iso.max(axis=0)
        bbox_w, bbox_h = float(max_xy[0] - min_xy[0]), float(max_xy[1] - min_xy[1])
        diag = math.hypot(bbox_w, bbox_h)
        if diag < 0.045:
            return None

        end_dist = float(np.hypot(*(iso[-1] - iso[0])))
        closure_ratio = end_dist / max(diag, 1e-6)

        # 1. Check open straight line first
        line_shape = self._try_recognize_line(stroke, iso, arc_len, end_dist)
        if line_shape is not None and line_shape.confidence >= self.confidence_threshold:
            return line_shape

        # 2. Require near-closed path for closed geometric shapes
        if closure_ratio > 0.44:
            return None

        return self._try_recognize_closed_shape(stroke, iso, diag)

    def _try_recognize_line(
        self,
        stroke: FreehandStroke,
        iso: np.ndarray,
        arc_len: float,
        end_dist: float,
    ) -> GeometricShape | None:
        if end_dist < 0.07:
            return None
        straightness = end_dist / max(arc_len, 1e-6)
        if straightness < 0.86:
            return None

        p0 = iso[0]
        p1 = iso[-1]
        v = p1 - p0
        v_norm = np.hypot(v[0], v[1])
        if v_norm < 1e-6:
            return None
        unit = v / v_norm
        rel = iso - p0
        perp = np.abs(rel[:, 0] * unit[1] - rel[:, 1] * unit[0])
        max_dev_ratio = float(np.max(perp)) / v_norm
        rms_dev_ratio = float(np.sqrt(np.mean(perp**2))) / v_norm

        if max_dev_ratio > 0.09 or rms_dev_ratio > 0.045:
            return None

        confidence = max(0.0, min(1.0, 0.55 * straightness + 0.45 * (1.0 - rms_dev_ratio / 0.05)))
        if confidence < self.confidence_threshold:
            return None

        # Fit cleaner endpoints by projecting onto best-fit line direction
        mean_pt = iso.mean(axis=0)
        centered = iso - mean_pt
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        direction = eigvecs[:, int(np.argmax(eigvals))]
        if np.dot(direction, unit) < 0:
            direction = -direction
        proj = centered @ direction
        start_iso = mean_pt + direction * float(np.min(proj))
        end_iso = mean_pt + direction * float(np.max(proj))

        start_norm = Point2D(float(start_iso[0] / self.aspect_ratio), float(start_iso[1]))
        end_norm = Point2D(float(end_iso[0] / self.aspect_ratio), float(end_iso[1]))
        center = Point2D((start_norm.x + end_norm.x) * 0.5, (start_norm.y + end_norm.y) * 0.5)

        return GeometricShape(
            shape_type=ShapeType.LINE,
            center=center,
            width=abs(end_norm.x - start_norm.x),
            height=abs(end_norm.y - start_norm.y),
            style=deepcopy(stroke.style),
            line_start=start_norm,
            line_end=end_norm,
            confidence=confidence,
        )

    def _try_recognize_closed_shape(
        self,
        stroke: FreehandStroke,
        iso: np.ndarray,
        diag: float,
    ) -> GeometricShape | None:
        # Scale isotropic coords into integer space for OpenCV contour geometry
        scale = 500.0
        cnt = np.round(iso * scale).astype(np.int32).reshape(-1, 1, 2)
        area = abs(float(cv2.contourArea(cnt)))
        perimeter = float(cv2.arcLength(cnt, True))
        if area < 180.0 or perimeter < 40.0:
            return None

        hull = cv2.convexHull(cnt)
        hull_area = abs(float(cv2.contourArea(hull)))
        if hull_area <= 1e-6:
            return None
        solidity = area / hull_area
        if solidity < 0.72:
            # Artistic wavy shapes, stars, scribbles, or concave loops preserved as freehand
            return None

        # Compute centroid & radial variance for circle validation
        moments = cv2.moments(cnt)
        if moments["m00"] <= 1e-6:
            return None
        cx_px = moments["m10"] / moments["m00"]
        cy_px = moments["m01"] / moments["m00"]
        pts_px = cnt.reshape(-1, 2).astype(np.float64)
        radii = np.hypot(pts_px[:, 0] - cx_px, pts_px[:, 1] - cy_px)
        mean_r = float(np.mean(radii))
        if mean_r < 5.0:
            return None
        radial_cv = float(np.std(radii)) / mean_r
        hull_perim = float(cv2.arcLength(hull, True))
        circularity = (4.0 * math.pi * hull_area) / max(hull_perim * hull_perim, 1e-6)

        # Polygon approximation on convex hull first to distinguish crisp polygons (3-6 sides)
        # from curved circles (which require >=7 vertices at fine epsilon).
        fine_approx = cv2.approxPolyDP(hull, 0.022 * hull_perim, True)

        # Circle classification when contour is curved (>=7 fine vertices) or strongly circular
        is_curved = len(fine_approx) >= 7
        if is_curved and radial_cv < 0.145 and circularity > 0.76:
            circle_conf = max(
                0.0,
                min(1.0, 0.55 * (1.0 - radial_cv / 0.22) + 0.45 * min(1.0, circularity / 0.92)),
            )
            if circle_conf >= self.confidence_threshold:
                diam_iso = (2.0 * mean_r) / scale
                return GeometricShape(
                    shape_type=ShapeType.CIRCLE,
                    center=Point2D((cx_px / scale) / self.aspect_ratio, cy_px / scale),
                    width=diam_iso / self.aspect_ratio,
                    height=diam_iso,
                    style=deepcopy(stroke.style),
                    confidence=circle_conf,
                )

        best_approx = None
        for eps_factor in (0.032, 0.042, 0.055):
            cand = cv2.approxPolyDP(hull, eps_factor * hull_perim, True)
            if 3 <= len(cand) <= 8:
                best_approx = cand
                if len(cand) in (3, 4, 5, 6):
                    break

        if best_approx is None:
            return None

        approx_area = abs(float(cv2.contourArea(best_approx)))
        if approx_area <= 1e-6:
            return None
        area_match = min(area, approx_area) / max(area, approx_area)
        if area_match < 0.76:
            return None

        # Fallback circle check for coarse circles whose polygon has high radial uniformity
        if len(best_approx) >= 6 and radial_cv < 0.075 and circularity > 0.88:
            diam_iso = (2.0 * mean_r) / scale
            return GeometricShape(
                shape_type=ShapeType.CIRCLE,
                center=Point2D((cx_px / scale) / self.aspect_ratio, cy_px / scale),
                width=diam_iso / self.aspect_ratio,
                height=diam_iso,
                style=deepcopy(stroke.style),
                confidence=0.85,
            )

        n_verts = len(best_approx)
        if n_verts == 3:
            return self._build_triangle(stroke, best_approx, scale, area_match)
        if n_verts == 4:
            return self._build_quad(stroke, cnt, best_approx, scale, area_match)
        return self._build_polygon(stroke, best_approx, scale, area_match)

    def _build_triangle(
        self,
        stroke: FreehandStroke,
        approx: np.ndarray,
        scale: float,
        area_match: float,
    ) -> GeometricShape | None:
        verts_px = approx.reshape(-1, 2).astype(np.float64)
        # Validate non-degenerate corner angles
        angles = _polygon_angles_deg(verts_px)
        if min(angles) < 16.0:
            return None
        conf = max(0.0, min(1.0, 0.7 * area_match + 0.3))
        if conf < self.confidence_threshold:
            return None
        verts_norm = [
            Point2D(float((vx / scale) / self.aspect_ratio), float(vy / scale))
            for vx, vy in verts_px
        ]
        cx = sum(v.x for v in verts_norm) / 3.0
        cy = sum(v.y for v in verts_norm) / 3.0
        xs = [v.x for v in verts_norm]
        ys = [v.y for v in verts_norm]
        return GeometricShape(
            shape_type=ShapeType.TRIANGLE,
            center=Point2D(cx, cy),
            width=max(xs) - min(xs),
            height=max(ys) - min(ys),
            style=deepcopy(stroke.style),
            vertices=verts_norm,
            confidence=conf,
        )

    def _build_quad(
        self,
        stroke: FreehandStroke,
        cnt: np.ndarray,
        approx: np.ndarray,
        scale: float,
        area_match: float,
    ) -> GeometricShape | None:
        verts_px = approx.reshape(-1, 2).astype(np.float64)
        angles = _polygon_angles_deg(verts_px)
        mean_right_err = sum(abs(a - 90.0) for a in angles) / 4.0
        if mean_right_err > 24.0:
            # Irregular convex quadrilateral -> preserve as general polygon if clean
            return self._build_polygon(stroke, approx, scale, area_match)

        rect = cv2.minAreaRect(cnt)
        (rcx, rcy), (rw, rh), angle = rect
        if rw < 5.0 or rh < 5.0:
            return None

        # Normalize angle to [-45, 45] and swap rw/rh accordingly
        if angle < -45.0:
            angle += 90.0
            rw, rh = rh, rw
        elif angle > 45.0:
            angle -= 90.0
            rw, rh = rh, rw
        if abs(angle) < 10.0:
            angle = 0.0

        rect_area = rw * rh
        rect_match = min(abs(float(cv2.contourArea(cnt))), rect_area) / max(
            abs(float(cv2.contourArea(cnt))), rect_area, 1e-6
        )
        if rect_match < 0.74:
            return None

        aspect_quad = min(rw, rh) / max(rw, rh)
        is_square = aspect_quad >= 0.82
        shape_type = ShapeType.SQUARE if is_square else ShapeType.RECTANGLE
        if is_square:
            side = (rw + rh) * 0.5
            rw, rh = side, side

        conf = max(0.0, min(1.0, 0.55 * rect_match + 0.45 * max(0.0, 1.0 - mean_right_err / 35.0)))
        if conf < self.confidence_threshold:
            return None

        return GeometricShape(
            shape_type=shape_type,
            center=Point2D(float((rcx / scale) / self.aspect_ratio), float(rcy / scale)),
            width=float((rw / scale) / self.aspect_ratio),
            height=float(rh / scale),
            rotation_deg=float(angle),
            style=deepcopy(stroke.style),
            confidence=conf,
        )

    def _build_polygon(
        self,
        stroke: FreehandStroke,
        approx: np.ndarray,
        scale: float,
        area_match: float,
    ) -> GeometricShape | None:
        if not cv2.isContourConvex(approx):
            return None
        conf = max(0.0, min(1.0, 0.72 * area_match + 0.25))
        if conf < self.confidence_threshold:
            return None
        verts_px = approx.reshape(-1, 2).astype(np.float64)
        verts_norm = [
            Point2D(float((vx / scale) / self.aspect_ratio), float(vy / scale))
            for vx, vy in verts_px
        ]
        cx = sum(v.x for v in verts_norm) / len(verts_norm)
        cy = sum(v.y for v in verts_norm) / len(verts_norm)
        xs = [v.x for v in verts_norm]
        ys = [v.y for v in verts_norm]
        return GeometricShape(
            shape_type=ShapeType.POLYGON,
            center=Point2D(cx, cy),
            width=max(xs) - min(xs),
            height=max(ys) - min(ys),
            style=deepcopy(stroke.style),
            vertices=verts_norm,
            confidence=conf,
        )


def _polygon_angles_deg(verts: np.ndarray) -> list[float]:
    n = len(verts)
    angles: list[float] = []
    for i in range(n):
        p_prev = verts[(i - 1) % n]
        p_curr = verts[i]
        p_next = verts[(i + 1) % n]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        denom = float(np.hypot(*v1) * np.hypot(*v2))
        if denom <= 1e-8:
            angles.append(0.0)
            continue
        cos_a = max(-1.0, min(1.0, float(np.dot(v1, v2) / denom)))
        angles.append(math.degrees(math.acos(cos_a)))
    return angles
