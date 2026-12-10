"""Court line detection, homography estimation, and filtered NCAA jump-shot heatmap.

Provides an independent, reusable module for:
1. Detecting hardwood/court floor boundaries and painted court lines.
2. Solving and refining the projective image-to-2D-court homography (NCAA 50x47 ft).
3. Projecting players' feet onto the 2D court and tracking live movement.
4. Querying and rendering the filtered minimaxir NCAA jump-shot probability mesh
   (with dunks, layups, hooks, tip shots, and deep non-jump heaves filtered out).
5. Running standalone (`run_court_homography`) or embedded inside `model.run_live`.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
HEATMAP_PATH = ROOT / "models" / "ncaa_jumpshot_heatmap.npz"

COURT_WIDTH_FT = 50.0
HALF_COURT_LEN_FT = 47.0
RIM_X_FT = 25.0
RIM_Y_FT = 5.25
THREE_PT_RADIUS_FT = 22.146  # Modern NCAA men's 3-point radius (22 ft 1.75 in)
THREE_PT_CORNER_X_FT = 3.333
KEY_HALF_WIDTH_FT = 6.0  # 12 ft NCAA lane: x in [19, 31]
KEY_LEN_FT = 19.0
MAX_JUMP_SHOT_RANGE_FT = 28.0


def ncaa_court_polylines(three_pt_r: float = THREE_PT_RADIUS_FT) -> list[np.ndarray]:
    """Return standard NCAA half-court line segments in feet (x in [0, 50], y in [0, 47])."""
    lines = [
        np.array([[0.0, 0.0], [50.0, 0.0], [50.0, 47.0], [0.0, 47.0], [0.0, 0.0]], dtype=np.float32),
        np.array([[19.0, 0.0], [19.0, 19.0], [31.0, 19.0], [31.0, 0.0], [19.0, 0.0]], dtype=np.float32),
    ]
    ang_top = np.linspace(0.0, np.pi, 48)
    lines.append(
        np.column_stack([25.0 + 6.0 * np.cos(ang_top), 19.0 + 6.0 * np.sin(ang_top)]).astype(np.float32)
    )
    dx = 25.0 - THREE_PT_CORNER_X_FT
    dy = float(np.sqrt(max(0.0, three_pt_r * three_pt_r - dx * dx)))
    theta0 = float(np.arctan2(dy, -dx))
    theta1 = float(np.arctan2(dy, dx))
    arc_t = np.linspace(theta1, theta0, 72)
    arc = np.column_stack([25.0 + three_pt_r * np.cos(arc_t), 5.25 + three_pt_r * np.sin(arc_t)])
    lines.append(
        np.vstack([[50.0 - THREE_PT_CORNER_X_FT, 0.0], arc, [THREE_PT_CORNER_X_FT, 0.0]]).astype(np.float32)
    )
    lines.append(np.array([[22.0, 4.0], [28.0, 4.0]], dtype=np.float32))
    return lines


def court_zone_label(x_ft: float, y_ft: float) -> tuple[str, float]:
    """Return human-readable court zone and rim distance in feet."""
    dx = float(x_ft) - RIM_X_FT
    dy = float(y_ft) - RIM_Y_FT
    dist = float(np.hypot(dx, dy))
    if y_ft < 3.5:
        return "Baseline / Out", dist
    if dist > MAX_JUMP_SHOT_RANGE_FT:
        return "Deep / Out-of-Range", dist
    is_corner = y_ft <= 9.85 and (x_ft <= THREE_PT_CORNER_X_FT or x_ft >= 50.0 - THREE_PT_CORNER_X_FT)
    if dist >= THREE_PT_RADIUS_FT - 0.35 or is_corner:
        if y_ft <= 10.5:
            return "Corner 3PT", dist
        if abs(dx) >= 12.0:
            return "Wing 3PT", dist
        return "Top Key 3PT", dist
    if 19.0 <= x_ft <= 31.0 and y_ft <= 19.5:
        if y_ft >= 17.5:
            return "Free Throw Line", dist
        return "Paint / Short Jumper", dist
    if y_ft >= 17.0 and abs(dx) <= 8.5 and dist <= 18.0:
        return "Free Throw / Elbow", dist
    if dist <= 15.5:
        return "Short Mid-Range", dist
    return "Long Mid-Range", dist


class JumpShotHeatmap:
    """Filtered NCAA jump-shot spatial probability mesh derived from minimaxir data."""

    def __init__(self, path: Path | str = HEATMAP_PATH):
        self.path = Path(path)
        if self.path.is_file():
            data = np.load(self.path, allow_pickle=False)
            self.make_prob = data["make_prob"].astype(np.float32)
            self.jump_density = data["jump_density"].astype(np.float32)
            self.x_edges = data["x_edges"].astype(np.float32)
            self.y_edges = data["y_edges"].astype(np.float32)
        else:
            # Analytic fallback matching empirical NCAA jump-shot radial profile
            ny, nx = 94, 100
            self.x_edges = np.linspace(0.0, COURT_WIDTH_FT, nx + 1, dtype=np.float32)
            self.y_edges = np.linspace(0.0, HALF_COURT_LEN_FT, ny + 1, dtype=np.float32)
            yy, xx = np.meshgrid(
                0.5 * (self.y_edges[:-1] + self.y_edges[1:]),
                0.5 * (self.x_edges[:-1] + self.x_edges[1:]),
                indexing="ij",
            )
            dist = np.hypot(xx - RIM_X_FT, yy - RIM_Y_FT)
            base = 0.43 - 0.006 * np.minimum(dist, 14.0) - 0.0015 * np.maximum(0.0, dist - 14.0)
            drop = np.maximum(0.0, dist - 24.5) * 0.032
            fade = np.clip(1.0 - np.maximum(0.0, dist - 27.5) / 4.5, 0.15, 1.0)
            p = np.clip((base - drop) * fade, 0.05, 0.45)
            p = np.where(yy < 3.8, p * 0.58, p)
            self.make_prob = p.astype(np.float32)
            self.jump_density = np.clip(1.0 - dist / 30.0, 0.0, 1.0).astype(np.float32)

        self.ny, self.nx = self.make_prob.shape
        self._color_mesh_bgr = self._build_court_mesh_image()
        self._canvas_cache: dict[tuple[int, int], np.ndarray] = {}

    def query(self, x_ft: float, y_ft: float) -> float:
        """Bilinearly interpolate expected jump-shot make probability in [0.05, 0.50]."""
        fx = float(np.clip(x_ft / COURT_WIDTH_FT, 0.0, 0.9999)) * (self.nx - 1)
        fy = float(np.clip(y_ft / HALF_COURT_LEN_FT, 0.0, 0.9999)) * (self.ny - 1)
        x0 = int(np.floor(fx))
        y0 = int(np.floor(fy))
        x1 = min(self.nx - 1, x0 + 1)
        y1 = min(self.ny - 1, y0 + 1)
        tx = fx - x0
        ty = fy - y0
        p00 = float(self.make_prob[y0, x0])
        p10 = float(self.make_prob[y0, x1])
        p01 = float(self.make_prob[y1, x0])
        p11 = float(self.make_prob[y1, x1])
        val = (1 - ty) * ((1 - tx) * p00 + tx * p10) + ty * ((1 - tx) * p01 + tx * p11)
        return float(np.clip(val, 0.05, 0.55))

    def _build_court_mesh_image(self) -> np.ndarray:
        """Pre-render smooth jump-shot heatmap gradient over a dark slate court."""
        yy, xx = np.meshgrid(
            np.linspace(0.25, HALF_COURT_LEN_FT - 0.25, self.ny),
            np.linspace(0.25, COURT_WIDTH_FT - 0.25, self.nx),
            indexing="ij",
        )
        dist = np.hypot(xx - RIM_X_FT, yy - RIM_Y_FT)
        # Smooth alpha mask showing valid jump-shot area (filters out deep ranged heaves & under-basket noise)
        range_alpha = np.clip((MAX_JUMP_SHOT_RANGE_FT + 1.5 - dist) / 3.5, 0.0, 1.0)
        behind_alpha = np.clip((yy - 2.0) / 2.0, 0.15, 1.0)
        alpha = (0.72 * range_alpha * behind_alpha).astype(np.float32)

        # Normalize jump-shot make range (~15%..43%) to vibrant Turbo colormap
        norm = np.clip((self.make_prob - 0.16) / 0.26, 0.0, 1.0)
        u8 = (norm * 255.0).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO).astype(np.float32)
        bg = np.full_like(heat_bgr, (28.0, 32.0, 40.0))
        blended = (alpha[..., None] * heat_bgr + (1.0 - alpha[..., None]) * bg).astype(np.uint8)
        # Flip vertically so baseline y=0 is at bottom of top-down minimap
        return blended[::-1].copy()

    def render_canvas(self, width_px: int = 340, height_px: int = 320) -> np.ndarray:
        """Render the top-down NCAA half-court canvas with heatmap mesh and crisp court lines."""
        key = (int(width_px), int(height_px))
        cached = self._canvas_cache.get(key)
        if cached is not None:
            return cached.copy()
        canvas = cv2.resize(self._color_mesh_bgr, (width_px, height_px), interpolation=cv2.INTER_LINEAR)

        def to_px(pt):
            px = int(round((float(pt[0]) / COURT_WIDTH_FT) * (width_px - 1)))
            py = int(round((1.0 - float(pt[1]) / HALF_COURT_LEN_FT) * (height_px - 1)))
            return (px, py)

        line_col = (232, 238, 246)
        for poly in ncaa_court_polylines(THREE_PT_RADIUS_FT):
            pts = np.array([to_px(p) for p in poly], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, line_col, 1, cv2.LINE_AA)
        # Rim ring & backboard highlight
        cv2.line(canvas, to_px((22.0, 4.0)), to_px((28.0, 4.0)), (255, 255, 255), 2, cv2.LINE_AA)
        rim_px = to_px((RIM_X_FT, RIM_Y_FT))
        rim_r_px = max(3, int(round(0.75 / COURT_WIDTH_FT * width_px)))
        cv2.circle(canvas, rim_px, rim_r_px, (0, 165, 255), 2, cv2.LINE_AA)
        self._canvas_cache[key] = canvas
        return canvas.copy()


def extract_floor_and_lines(
    frame: np.ndarray,
    person_boxes: Iterable[tuple[float, float, float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    """Segment hardwood/painted court floor and extract crisp dark/white court-line edges."""
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2Lab).astype(np.float32)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    p_mask = np.zeros((h, w), dtype=np.uint8)
    if person_boxes:
        for bx1, by1, bx2, by2 in person_boxes:
            cv2.rectangle(
                p_mask,
                (max(0, int(bx1 - 6)), max(0, int(by1 - 6))),
                (min(w, int(bx2 + 6)), min(h, int(by2 + 6))),
                255,
                -1,
            )

    a_ch = lab[:, :, 1] - 128.0
    b_ch = lab[:, :, 2] - 128.0
    paint_red = ((a_ch > 24.0) & (a_ch > 0.95 * b_ch)).astype(np.uint8) * 255
    paint_blue = ((b_ch < -16.0) & (lab[:, :, 0] > 40.0)).astype(np.uint8) * 255
    paint_green = ((a_ch < -18.0) & (lab[:, :, 0] > 40.0)).astype(np.uint8) * 255

    wood = cv2.inRange(hsv, (6, 18, 90), (34, 215, 255))
    court_raw = cv2.bitwise_or(wood, cv2.bitwise_or(paint_red, cv2.bitwise_or(paint_blue, paint_green)))
    court_raw[: int(0.24 * h), :] = 0
    court_filled = cv2.bitwise_or(court_raw, p_mask)
    court_filled = cv2.morphologyEx(court_filled, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    court_filled = cv2.morphologyEx(court_filled, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(court_filled)
    floor_mask = np.zeros((h, w), dtype=np.uint8)
    bot_thresh = int(0.60 * h)
    for lid in range(1, num_l):
        _x, y, _bw, bh, area = stats[lid]
        if area > 0.03 * h * w and (y + bh) >= bot_thresh:
            floor_mask[labels == lid] = 255
    if floor_mask.sum() < 0.05 * h * w:
        floor_mask[int(0.42 * h) :, :] = 255
    floor_inner = cv2.erode(floor_mask, np.ones((9, 9), np.uint8))

    k = max(9, int(round(min(h, w) * 0.015)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bh_map = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    th_map = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    paint_any = cv2.bitwise_or(paint_red, cv2.bitwise_or(paint_blue, paint_green))
    paint_closed = cv2.morphologyEx(paint_any, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    paint_grad = cv2.morphologyEx(paint_closed, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    paint_inner = cv2.erode(paint_closed, np.ones((19, 19), np.uint8))
    th_clean = th_map.copy()
    th_clean[paint_inner > 0] = 0
    resp = np.maximum(
        np.maximum(bh_map, (0.75 * th_clean).astype(np.uint8)),
        (0.75 * paint_grad).astype(np.uint8),
    )
    resp[floor_inner == 0] = 0
    resp[p_mask > 0] = 0

    vals = resp[floor_inner > 0]
    thresh = max(14, int(np.percentile(vals, 90))) if vals.size > 100 else 20
    edges = (resp >= thresh).astype(np.uint8) * 255
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return floor_mask, edges, (paint_red, paint_blue, paint_green), p_mask


def _line_from_pts(pts: np.ndarray) -> tuple[float, float, float]:
    vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    a, b = -float(vy), float(vx)
    c = -(a * float(x0) + b * float(y0))
    return a, b, c


def _intersect(L1: tuple[float, float, float], L2: tuple[float, float, float]) -> np.ndarray | None:
    a1, b1, c1 = L1
    a2, b2, c2 = L2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-5:
        return None
    return np.array([(b1 * c2 - b2 * c1) / det, (c1 * a2 - c2 * a1) / det], dtype=np.float32)


def _painted_key_candidates(
    frame: np.ndarray,
    floor_mask: np.ndarray,
    paint_masks: tuple[np.ndarray, np.ndarray, np.ndarray],
    p_mask: np.ndarray,
):
    h, w = frame.shape[:2]
    cands = []
    for raw_mask in paint_masks:
        m = cv2.bitwise_and(raw_mask, floor_mask)
        if m.sum() < 0.010 * 255 * h * w:
            continue
        k_close = max(21, int(round(min(h, w) * 0.032)) | 1)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k_close, k_close), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sorted(cnts, key=cv2.contourArea, reverse=True)[:2]:
            if cv2.contourArea(cnt) < 0.012 * h * w:
                continue
            hull = cv2.convexHull(cnt)[:, 0, :].astype(np.float32)
            # Sample boundary points excluding image edges and upper person occlusion
            pts = []
            pts_loose = []
            margin = 8
            for i in range(len(hull)):
                p1, p2 = hull[i], hull[(i + 1) % len(hull)]
                if (p1[0] <= margin and p2[0] <= margin) or (p1[0] >= w - 1 - margin and p2[0] >= w - 1 - margin):
                    continue
                if (p1[1] <= margin and p2[1] <= margin) or (p1[1] >= h - 1 - margin and p2[1] >= h - 1 - margin):
                    continue
                n_s = max(2, int(np.linalg.norm(p2 - p1) / 3.0))
                for t in np.linspace(0, 1, n_s, endpoint=False):
                    p = (1 - t) * p1 + t * p2
                    ix, iy = int(round(p[0])), int(round(p[1]))
                    if margin <= ix <= w - 1 - margin and margin <= iy <= h - 1 - margin:
                        pts_loose.append(p)
                        if p_mask[iy, ix] == 0:
                            pts.append(p)
            use_pts = pts if len(pts) >= 24 else pts_loose
            if len(use_pts) < 16:
                continue
            pts_arr = np.array(use_pts, dtype=np.float32)
            rem = pts_arr.copy()
            lines = []
            rng = np.random.default_rng(0)
            tol = max(4.5, 0.006 * max(h, w))
            for _ in range(4):
                if len(rem) < 6:
                    break
                best_inl, best_cnt = None, 0
                n_rem = len(rem)
                i1s = rng.integers(0, n_rem, size=160)
                i2s = rng.integers(0, n_rem, size=160)
                diffs = rem[i2s] - rem[i1s]
                norms = np.linalg.norm(diffs, axis=1)
                valid_pairs = np.where((i1s != i2s) & (norms >= 15.0))[0]
                if len(valid_pairs) > 0:
                    p1_v = rem[i1s[valid_pairs]]
                    d_v = diffs[valid_pairs] / norms[valid_pairs, None]
                    a_v = -d_v[:, 1]
                    b_v = d_v[:, 0]
                    c_v = -(a_v * p1_v[:, 0] + b_v * p1_v[:, 1])
                    dists_m = np.abs(a_v[:, None] * rem[None, :, 0] + b_v[:, None] * rem[None, :, 1] + c_v[:, None])
                    inl_m = dists_m < tol
                    cnts_v = inl_m.sum(axis=1)
                    best_k = int(np.argmax(cnts_v))
                    best_cnt = int(cnts_v[best_k])
                    best_inl = inl_m[best_k]
                if best_inl is None or best_cnt < 6:
                    break
                in_pts = rem[best_inl]
                L = _line_from_pts(in_pts)
                lines.append((L, in_pts.mean(axis=0), best_cnt))
                rem = rem[~best_inl]

            center = pts_arr.mean(axis=0)
            if len(lines) == 4:
                lines.sort(key=lambda item: np.arctan2(item[1][1] - center[1], item[1][0] - center[0]))
                corners = []
                ok = True
                for i in range(4):
                    pt = _intersect(lines[i][0], lines[(i + 1) % 4][0])
                    if pt is None or abs(pt[0]) > 2.5 * w or abs(pt[1]) > 2.5 * h:
                        ok = False
                        break
                    corners.append(pt)
                if ok:
                    cands.append(("quad", np.array(corners, dtype=np.float32), m))
            if len(lines) >= 3:
                use_lines = lines[:3]
                for mid_idx in range(3):
                    o1, o2 = [i for i in range(3) if i != mid_idx]
                    p1 = _intersect(use_lines[mid_idx][0], use_lines[o1][0])
                    p2 = _intersect(use_lines[mid_idx][0], use_lines[o2][0])
                    if p1 is None or p2 is None:
                        continue
                    if not (-0.4 * w < p1[0] < 1.4 * w and -0.4 * h < p1[1] < 1.4 * h):
                        continue
                    if not (-0.4 * w < p2[0] < 1.4 * w and -0.4 * h < p2[1] < 1.4 * h):
                        continue
                    d1 = use_lines[o1][1] - p1
                    d2 = use_lines[o2][1] - p2
                    n1, n2 = float(np.linalg.norm(d1)), float(np.linalg.norm(d2))
                    if n1 < 10.0 or n2 < 10.0:
                        continue
                    d1 /= n1
                    d2 /= n2
                    base_w = max(20.0, float(np.linalg.norm(p2 - p1)))
                    for scale in np.linspace(0.75, 2.8, 16):
                        q1 = p1 + d1 * (base_w * scale)
                        q2 = p2 + d2 * (base_w * scale)
                        cands.append(("partial3", np.array([p1, p2, q2, q1], dtype=np.float32), m))
    return cands


def _line_lattice_candidates(edges: np.ndarray, floor_mask: np.ndarray):
    """Fallback rectangle proposals from floor line segments for unpainted courts."""
    h, w = edges.shape[:2]
    raw_lines = cv2.HoughLinesP(
        edges,
        rho=1.5,
        theta=np.pi / 180.0,
        threshold=max(40, int(0.06 * w)),
        minLineLength=max(45, int(0.08 * w)),
        maxLineGap=24,
    )
    if raw_lines is None or len(raw_lines) < 4:
        return []
    segs = []
    for x1, y1, x2, y2 in raw_lines.reshape(-1, 4):
        dx, dy = float(x2 - x1), float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length < 35.0:
            continue
        ang = float(np.degrees(np.arctan2(dy, dx))) % 180.0
        pts = np.array([[x1, y1], [x2, y2]], dtype=np.float32)
        L = _line_from_pts(pts)
        segs.append((L, np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2)]), ang, length))
    if len(segs) < 4:
        return []
    segs.sort(key=lambda s: s[3], reverse=True)
    segs = segs[:18]

    # Cluster into dominant two distinct angle bands (>20 deg apart)
    clusters = []
    for s in segs:
        placed = False
        for cl in clusters:
            ang_ref = cl[0][2]
            diff = min(abs(s[2] - ang_ref), 180.0 - abs(s[2] - ang_ref))
            if diff < 22.0:
                cl.append(s)
                placed = True
                break
        if not placed:
            clusters.append([s])
    clusters.sort(key=lambda cl: sum(x[3] for x in cl), reverse=True)
    if len(clusters) < 2:
        return []
    g1, g2 = clusters[0], clusters[1]
    cands = []
    for i in range(min(5, len(g1))):
        for j in range(i + 1, min(6, len(g1))):
            if np.linalg.norm(g1[i][1] - g1[j][1]) < 0.08 * min(w, h):
                continue
            for k in range(min(5, len(g2))):
                for m in range(k + 1, min(6, len(g2))):
                    if np.linalg.norm(g2[k][1] - g2[m][1]) < 0.08 * min(w, h):
                        continue
                    pts = []
                    ok = True
                    for La, Lb in ((g1[i][0], g2[k][0]), (g1[i][0], g2[m][0]), (g1[j][0], g2[m][0]), (g1[j][0], g2[k][0])):
                        p = _intersect(La, Lb)
                        if p is None or abs(p[0]) > 2.5 * w or abs(p[1]) > 2.5 * h:
                            ok = False
                            break
                        pts.append(p)
                    if ok:
                        cands.append(("quad", np.array(pts, dtype=np.float32), floor_mask))
                    if len(cands) >= 24:
                        return cands
    return cands


def _is_valid_homography(H_c2i: np.ndarray) -> bool:
    check_pts = np.array([[19, 0], [31, 0], [31, 19], [19, 19], [25, 19], [25, 5.25]], dtype=np.float64)
    hom = np.column_stack([check_pts, np.ones(len(check_pts))]) @ H_c2i.T
    if np.any(hom[:, 2] <= 0.05):
        return False
    uv = hom[:4, :2] / hom[:4, 2:3]
    x, y = uv[:, 0], uv[:, 1]
    signed_area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    if signed_area >= -200.0:
        return False
    edges = np.roll(uv, -1, axis=0) - uv
    cross = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    return bool(np.all(cross < 0))


def solve_court_homography(
    frame: np.ndarray,
    rim: dict | None = None,
    person_boxes: Iterable[tuple[float, float, float, float]] | None = None,
):
    """Estimate image<->court homographies (H_img_to_court, H_court_to_img) and Chamfer error."""
    h0, w0 = frame.shape[:2]
    max_dim = max(h0, w0)
    work_scale = 560.0 / max_dim if max_dim > 560 else 1.0
    if work_scale < 1.0:
        ww = max(64, int(round(w0 * work_scale)))
        wh = max(64, int(round(h0 * work_scale)))
        work = cv2.resize(frame, (ww, wh), interpolation=cv2.INTER_AREA)
        scaled_boxes = [
            (b[0] * work_scale, b[1] * work_scale, b[2] * work_scale, b[3] * work_scale)
            for b in (person_boxes or ())
        ]
        scaled_rim = (
            {
                "cx": rim["cx"] * work_scale,
                "cy": rim["cy"] * work_scale,
                "radius": rim["radius"] * work_scale,
            }
            if rim is not None
            else None
        )
    else:
        work = frame
        scaled_boxes = person_boxes
        scaled_rim = rim
    h, w = work.shape[:2]
    floor_mask, edges, paint_masks, p_mask = extract_floor_and_lines(work, scaled_boxes)
    inv_edges = cv2.bitwise_not(edges)
    dist_map = cv2.distanceTransform(inv_edges, cv2.DIST_L2, 3)

    cands = _painted_key_candidates(work, floor_mask, paint_masks, p_mask)
    painted_mode = bool(cands)
    if not cands:
        cands = _line_lattice_candidates(edges, floor_mask)
    if not cands:
        if work_scale < 1.0:
            edges = cv2.resize(edges, (w0, h0), interpolation=cv2.INTER_NEAREST)
            floor_mask = cv2.resize(floor_mask, (w0, h0), interpolation=cv2.INTER_NEAREST)
        return None, 999.0, edges, floor_mask

    key_world = np.array([[19.0, 0.0], [31.0, 0.0], [31.0, 19.0], [19.0, 19.0]], dtype=np.float32)
    tpl_lines = ncaa_court_polylines(THREE_PT_RADIUS_FT)
    tpl_pts = []
    for poly in tpl_lines[1:4]:
        for i in range(len(poly) - 1):
            p1, p2 = poly[i], poly[i + 1]
            n_s = max(2, int(np.linalg.norm(p2 - p1) * 1.5))
            for t in np.linspace(0, 1, n_s, endpoint=False):
                tpl_pts.append((1 - t) * p1 + t * p2)
    tpl_pts = np.array(tpl_pts, dtype=np.float32)

    gx, gy = np.meshgrid(np.linspace(20.5, 29.5, 6), np.linspace(1.5, 17.5, 8))
    key_interior = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float32)
    bx_g, by_g = np.meshgrid(np.linspace(21.0, 29.0, 5), np.linspace(-5.5, -2.8, 4))
    behind_base_pts = np.column_stack([bx_g.ravel(), by_g.ravel()]).astype(np.float32)
    ft_x, ft_y = np.meshgrid(np.linspace(21.5, 28.5, 5), np.linspace(20.5, 25.0, 5))
    ft_wood_pts = np.column_stack([ft_x.ravel(), ft_y.ravel()]).astype(np.float32)
    ax, ay = np.meshgrid(np.linspace(17.0, 33.0, 7), np.linspace(19.5, 27.0, 5))
    ahead_pts = np.column_stack([ax.ravel(), ay.ravel()]).astype(np.float32)

    def _behind_base_ok(H_mat, kmask):
        if not painted_mode:
            return True
        b_proj = cv2.perspectiveTransform(behind_base_pts.reshape(-1, 1, 2), H_mat).reshape(-1, 2)
        b_in = (b_proj[:, 0] >= 0) & (b_proj[:, 0] < w) & (b_proj[:, 1] >= 0) & (b_proj[:, 1] < h)
        if b_in.sum() >= 4:
            b_px = b_proj[b_in].astype(int)
            if float(np.mean(kmask[b_px[:, 1], b_px[:, 0]] > 0)) > 0.45:
                return False
        return True

    best_H = None
    best_score = 1e9
    for kind, q, key_mask in cands:
        for q_ord in (q, q[::-1]):
            shifts = range(4) if kind == "quad" else [0, 2]
            for shift in shifts:
                img_pts = np.roll(q_ord, shift, axis=0)
                H_c2i, _ = cv2.findHomography(key_world, img_pts)
                if H_c2i is None or not _is_valid_homography(H_c2i):
                    continue
                k_proj = cv2.perspectiveTransform(key_interior.reshape(-1, 1, 2), H_c2i).reshape(-1, 2)
                k_in = (k_proj[:, 0] >= 0) & (k_proj[:, 0] < w) & (k_proj[:, 1] >= 0) & (k_proj[:, 1] < h)
                if k_in.sum() < 10:
                    continue
                k_px = k_proj[k_in].astype(int)
                paint_occ = float(np.mean(key_mask[k_px[:, 1], k_px[:, 0]] > 0))
                if painted_mode and paint_occ < 0.62:
                    continue

                ft_bonus = 0.0
                if painted_mode:
                    if not _behind_base_ok(H_c2i, key_mask):
                        continue
                    ft_proj = cv2.perspectiveTransform(ft_wood_pts.reshape(-1, 1, 2), H_c2i).reshape(-1, 2)
                    ft_in = (ft_proj[:, 0] >= 0) & (ft_proj[:, 0] < w) & (ft_proj[:, 1] >= 0) & (ft_proj[:, 1] < h)
                    if ft_in.sum() >= 4:
                        ft_px = ft_proj[ft_in].astype(int)
                        ft_p = float(np.mean(key_mask[ft_px[:, 1], ft_px[:, 0]] > 0))
                        if ft_p > 0.35:
                            continue
                        ft_on_fl = float(np.mean(floor_mask[ft_px[:, 1], ft_px[:, 0]] > 0))
                        if ft_on_fl < 0.40:
                            continue
                        ft_bonus = 2.5 * ft_on_fl
                    else:
                        # Penalize orientations that push the entire open court & FT circle off-screen
                        ft_bonus = -5.0

                ah_proj = cv2.perspectiveTransform(ahead_pts.reshape(-1, 1, 2), H_c2i).reshape(-1, 2)
                ah_in = (
                    (ah_proj[:, 0] >= 0)
                    & (ah_proj[:, 0] < w)
                    & (ah_proj[:, 1] >= int(0.24 * h))
                    & (ah_proj[:, 1] < h)
                )
                ahead_floor = (
                    float(np.mean(floor_mask[ah_proj[ah_in, 1].astype(int), ah_proj[ah_in, 0].astype(int)] > 0))
                    if ah_in.sum() >= 2
                    else 0.5
                )
                if ah_in.sum() >= 2 and ahead_floor < 0.45:
                    continue

                proj = cv2.perspectiveTransform(tpl_pts.reshape(-1, 1, 2), H_c2i).reshape(-1, 2)
                inside = (
                    (proj[:, 0] >= 2)
                    & (proj[:, 0] < w - 2)
                    & (proj[:, 1] >= int(0.24 * h))
                    & (proj[:, 1] < h - 2)
                )
                if inside.sum() < 40:
                    continue
                px = proj[inside].astype(int)
                on_floor = float(np.mean(floor_mask[px[:, 1], px[:, 0]] > 0))
                if on_floor < 0.72:
                    continue
                dists = dist_map[px[:, 1], px[:, 0]]
                chamfer = float(np.mean(np.minimum(dists, 20.0)))
                rim_pen = 0.0
                if scaled_rim is not None and scaled_rim["cy"] < 0.52 * h:
                    bp = cv2.perspectiveTransform(np.array([[[RIM_X_FT, RIM_Y_FT]]], dtype=np.float32), H_c2i)[0, 0]
                    if bp[1] <= scaled_rim["cy"]:
                        rim_pen += 22.0
                    rim_pen += min(15.0, abs(bp[0] - scaled_rim["cx"]) / max(w, 1) * 18.0)
                score = chamfer + rim_pen - 1.5 * paint_occ - 2.0 * ahead_floor - ft_bonus
                if score < best_score:
                    best_score = score
                    best_H = (np.linalg.inv(H_c2i), H_c2i, key_mask)

    if best_H is None:
        return None, 999.0, edges, floor_mask

    H_i2c, H_c2i, best_key_mask = best_H
    edge_yx = np.column_stack(np.where(edges > 0))
    if len(edge_yx) > 50:
        edge_xy = edge_yx[:, ::-1].astype(np.float32)
        sub_edges = edge_xy[::max(1, len(edge_xy) // 1500)] if len(edge_xy) > 1500 else edge_xy
        for rad in (14.0, 8.0):
            proj = cv2.perspectiveTransform(tpl_pts.reshape(-1, 1, 2), H_c2i).reshape(-1, 2)
            inside = (
                (proj[:, 0] >= 4)
                & (proj[:, 0] < w - 4)
                & (proj[:, 1] >= int(0.24 * h))
                & (proj[:, 1] < h - 4)
            )
            if inside.sum() < 30:
                break
            src_w = tpl_pts[inside]
            prj_i = proj[inside]
            d2 = np.sum((prj_i[:, None, :] - sub_edges[None, :, :]) ** 2, axis=2)
            nn_idx = np.argmin(d2, axis=1)
            nn_dist = np.sqrt(d2[np.arange(len(prj_i)), nn_idx])
            keep = nn_dist < rad
            if keep.sum() >= 25:
                H_ref, _ = cv2.findHomography(src_w[keep], sub_edges[nn_idx[keep]], cv2.RANSAC, 3.5)
                if H_ref is not None and _is_valid_homography(H_ref) and _behind_base_ok(H_ref, best_key_mask):
                    k_proj = cv2.perspectiveTransform(key_interior.reshape(-1, 1, 2), H_ref).reshape(-1, 2)
                    k_in = (k_proj[:, 0] >= 0) & (k_proj[:, 0] < w) & (k_proj[:, 1] >= 0) & (k_proj[:, 1] < h)
                    if k_in.sum() >= 10:
                        k_px = k_proj[k_in].astype(int)
                        if (not painted_mode) or float(np.mean(best_key_mask[k_px[:, 1], k_px[:, 0]] > 0)) >= 0.62:
                            proj2 = cv2.perspectiveTransform(tpl_pts.reshape(-1, 1, 2), H_ref).reshape(-1, 2)
                            ins2 = (
                                (proj2[:, 0] >= 2)
                                & (proj2[:, 0] < w - 2)
                                & (proj2[:, 1] >= int(0.24 * h))
                                & (proj2[:, 1] < h - 2)
                            )
                            if ins2.sum() >= 30:
                                px2 = proj2[ins2].astype(int)
                                if float(np.mean(floor_mask[px2[:, 1], px2[:, 0]] > 0)) >= 0.72:
                                    H_c2i = H_ref
                                    H_i2c = np.linalg.inv(H_c2i)
                                    best_score = float(np.mean(np.minimum(dist_map[px2[:, 1], px2[:, 0]], 20.0)))

    H_c2i = _normalize_homography_sign(H_c2i)
    H_i2c = np.linalg.inv(H_c2i)

    if work_scale < 1.0:
        S_up = np.diag([1.0 / work_scale, 1.0 / work_scale, 1.0])
        H_c2i = _normalize_homography_sign(S_up @ H_c2i)
        H_i2c = np.linalg.inv(H_c2i)
        best_score = float(best_score) / work_scale
        edges = cv2.resize(edges, (w0, h0), interpolation=cv2.INTER_NEAREST)
        floor_mask = cv2.resize(floor_mask, (w0, h0), interpolation=cv2.INTER_NEAREST)

    return (H_i2c, H_c2i), float(best_score), edges, floor_mask


def _normalize_homography_sign(H_c2i: np.ndarray) -> np.ndarray:
    """Scale homography safely so the NCAA key center always keeps positive projective depth."""
    norm = float(np.linalg.norm(H_c2i))
    H = (H_c2i / norm) if norm > 1e-8 else H_c2i.copy()
    w_key = float(H[2, 0] * 25.0 + H[2, 1] * 9.5 + H[2, 2])
    if w_key < 0.0:
        H = -H
    return H


def _refine_homography_local(
    frame: np.ndarray,
    H_c2i_prev: np.ndarray,
    person_boxes: Iterable[tuple[float, float, float, float]] | None = None,
):
    """Fast local ICP line-tracking refinement seeded from the previous frame's homography."""
    h0, w0 = frame.shape[:2]
    max_dim = max(h0, w0)
    work_scale = 560.0 / max_dim if max_dim > 560 else 1.0
    if work_scale < 1.0:
        ww = max(64, int(round(w0 * work_scale)))
        wh = max(64, int(round(h0 * work_scale)))
        work = cv2.resize(frame, (ww, wh), interpolation=cv2.INTER_AREA)
        scaled_boxes = [
            (b[0] * work_scale, b[1] * work_scale, b[2] * work_scale, b[3] * work_scale)
            for b in (person_boxes or ())
        ]
        S_down = np.diag([work_scale, work_scale, 1.0])
        H_cur = S_down @ H_c2i_prev
    else:
        work = frame
        scaled_boxes = person_boxes
        H_cur = H_c2i_prev.copy()

    h, w = work.shape[:2]
    floor_mask, edges, _pmasks, _ = extract_floor_and_lines(work, scaled_boxes)
    edge_yx = np.column_stack(np.where(edges > 0))
    if len(edge_yx) < 40 or not _is_valid_homography(H_cur):
        return None, 999.0

    inv_edges = cv2.bitwise_not(edges)
    dist_map = cv2.distanceTransform(inv_edges, cv2.DIST_L2, 3)
    tpl_lines = ncaa_court_polylines(THREE_PT_RADIUS_FT)
    tpl_pts = []
    for poly in tpl_lines[1:4]:
        for i in range(len(poly) - 1):
            p1, p2 = poly[i], poly[i + 1]
            n_s = max(2, int(np.linalg.norm(p2 - p1) * 1.4))
            for t in np.linspace(0, 1, n_s, endpoint=False):
                tpl_pts.append((1 - t) * p1 + t * p2)
    tpl_pts = np.array(tpl_pts, dtype=np.float32)

    edge_xy = edge_yx[:, ::-1].astype(np.float32)
    sub_edges = edge_xy[::max(1, len(edge_xy) // 1200)] if len(edge_xy) > 1200 else edge_xy
    best_err = 999.0
    for rad in (16.0, 9.0):
        proj = cv2.perspectiveTransform(tpl_pts.reshape(-1, 1, 2), H_cur).reshape(-1, 2)
        inside = (
            (proj[:, 0] >= 4)
            & (proj[:, 0] < w - 4)
            & (proj[:, 1] >= int(0.24 * h))
            & (proj[:, 1] < h - 4)
        )
        if inside.sum() < 28:
            break
        src_w = tpl_pts[inside]
        prj_i = proj[inside]
        d2 = np.sum((prj_i[:, None, :] - sub_edges[None, :, :]) ** 2, axis=2)
        nn_idx = np.argmin(d2, axis=1)
        nn_dist = np.sqrt(d2[np.arange(len(prj_i)), nn_idx])
        keep = nn_dist < rad
        if keep.sum() >= 22:
            H_ref, _ = cv2.findHomography(src_w[keep], sub_edges[nn_idx[keep]], cv2.RANSAC, 3.0)
            if H_ref is not None and _is_valid_homography(H_ref):
                proj2 = cv2.perspectiveTransform(tpl_pts.reshape(-1, 1, 2), H_ref).reshape(-1, 2)
                ins2 = (
                    (proj2[:, 0] >= 2)
                    & (proj2[:, 0] < w - 2)
                    & (proj2[:, 1] >= int(0.24 * h))
                    & (proj2[:, 1] < h - 2)
                )
                if ins2.sum() >= 28:
                    px2 = proj2[ins2].astype(int)
                    if float(np.mean(floor_mask[px2[:, 1], px2[:, 0]] > 0)) >= 0.65:
                        H_cur = H_ref
                        best_err = float(np.mean(np.minimum(dist_map[px2[:, 1], px2[:, 0]], 20.0)))

    if best_err >= 900.0:
        proj_chk = cv2.perspectiveTransform(tpl_pts.reshape(-1, 1, 2), H_cur).reshape(-1, 2)
        ins_chk = (
            (proj_chk[:, 0] >= 2)
            & (proj_chk[:, 0] < w - 2)
            & (proj_chk[:, 1] >= int(0.24 * h))
            & (proj_chk[:, 1] < h - 2)
        )
        if ins_chk.sum() >= 25:
            px_chk = proj_chk[ins_chk].astype(int)
            best_err = float(np.mean(np.minimum(dist_map[px_chk[:, 1], px_chk[:, 0]], 20.0)))

    H_cur = _normalize_homography_sign(H_cur)
    if work_scale < 1.0:
        S_up = np.diag([1.0 / work_scale, 1.0 / work_scale, 1.0])
        H_cur = _normalize_homography_sign(S_up @ H_cur)
        best_err = float(best_err) / work_scale
    return (np.linalg.inv(H_cur), H_cur), float(best_err)


def draw_court_overlay(frame: np.ndarray, H_c2i: np.ndarray, color=(0, 240, 165), thickness: int = 2) -> None:
    """Draw projected NCAA court lines (key, FT arc, 3-pt arc, backboard) clipped safely in P^2."""
    h, w_img = frame.shape[:2]
    for idx, poly in enumerate(ncaa_court_polylines(THREE_PT_RADIUS_FT)):
        if idx == 0:
            continue
        for i in range(len(poly) - 1):
            p1 = np.array([poly[i, 0], poly[i, 1], 1.0], dtype=np.float64)
            p2 = np.array([poly[i + 1, 0], poly[i + 1, 1], 1.0], dtype=np.float64)
            q1, q2 = H_c2i @ p1, H_c2i @ p2
            w_min = 0.08
            if q1[2] < w_min and q2[2] < w_min:
                continue
            if q1[2] < w_min:
                q1 = q1 + ((w_min - q1[2]) / (q2[2] - q1[2])) * (q2 - q1)
            elif q2[2] < w_min:
                q2 = q2 + ((w_min - q2[2]) / (q1[2] - q2[2])) * (q1 - q2)
            u1, v1 = q1[0] / q1[2], q1[1] / q1[2]
            u2, v2 = q2[0] / q2[2], q2[1] / q2[2]
            if max(abs(u1), abs(u2)) < 4 * w_img and max(abs(v1), abs(v2)) < 4 * h:
                cv2.line(frame, (int(round(u1)), int(round(v1))), (int(round(u2)), int(round(v2))), color, thickness, cv2.LINE_AA)


def _foot_pixel_from_pose(pose: dict | None, box: tuple[float, float, float, float] | None = None) -> tuple[float, float] | None:
    if pose is not None:
        kps, cf = pose.get("kps"), pose.get("conf")
        pbox = pose.get("box", box)
        body_h = max(20.0, float(pbox[3] - pbox[1])) if pbox is not None else 200.0
        if kps is not None and cf is not None:
            pts = [kps[idx] for idx in (15, 16) if cf[idx] >= 0.18]
            if pts:
                avg = np.mean(pts, axis=0)
                foot_y = float(avg[1] + 0.020 * body_h)
                if pbox is not None:
                    foot_y = min(foot_y, float(pbox[3]) + 0.02 * body_h)
                return (float(avg[0]), foot_y)
            knees = [kps[idx] for idx in (13, 14) if cf[idx] >= 0.22]
            if knees:
                avg_k = np.mean(knees, axis=0)
                est_y = float(avg_k[1] + 0.23 * body_h)
                if pbox is not None:
                    est_y = min(est_y, float(pbox[3]))
                return (float(avg_k[0]), est_y)
        box = pbox
    if box is not None:
        return (0.5 * float(box[0] + box[2]), float(box[3]))
    return None


def _project_img_to_court(H_i2c: np.ndarray, uv: tuple[float, float]) -> tuple[float, float] | None:
    """Project one pixel point to court coordinates safely (handles projective sign/horizon)."""
    u, v = float(uv[0]), float(uv[1])
    den = float(H_i2c[2, 0] * u + H_i2c[2, 1] * v + H_i2c[2, 2])
    if abs(den) <= 1e-5:
        return None
    x_ft = float((H_i2c[0, 0] * u + H_i2c[0, 1] * v + H_i2c[0, 2]) / den)
    y_ft = float((H_i2c[1, 0] * u + H_i2c[1, 1] * v + H_i2c[1, 2]) / den)
    return x_ft, y_ft


def _blend_homographies_via_key(H_c2i_new: np.ndarray, H_c2i_old: np.ndarray, weight_new: float = 0.55):
    """Smooth two homographies geometrically via key corner correspondences (preserves projectivity)."""
    H_new_n = _normalize_homography_sign(H_c2i_new)
    H_old_n = _normalize_homography_sign(H_c2i_old)
    key_world = np.array([[19.0, 0.0], [31.0, 0.0], [31.0, 19.0], [19.0, 19.0]], dtype=np.float32)
    c_new = cv2.perspectiveTransform(key_world.reshape(-1, 1, 2), H_new_n).reshape(-1, 2)
    c_old = cv2.perspectiveTransform(key_world.reshape(-1, 1, 2), H_old_n).reshape(-1, 2)
    drift = float(np.max(np.linalg.norm(c_new - c_old, axis=1)))
    if drift > 65.0:
        return np.linalg.inv(H_new_n), H_new_n
    c_blend = float(weight_new) * c_new + (1.0 - float(weight_new)) * c_old
    H_blend, _ = cv2.findHomography(key_world, c_blend.astype(np.float32))
    if H_blend is None or not _is_valid_homography(H_blend):
        return np.linalg.inv(H_new_n), H_new_n
    H_blend = _normalize_homography_sign(H_blend)
    return np.linalg.inv(H_blend), H_blend


class CourtHomographyTracker:
    """Temporal court homography tracker with player projection and jump-shot heatmap lookup."""

    def __init__(self, heatmap_path: Path | str = HEATMAP_PATH):
        self.heatmap = JumpShotHeatmap(heatmap_path)
        self.H_i2c: np.ndarray | None = None
        self.H_c2i: np.ndarray | None = None
        self.chamfer_err: float = 999.0
        self.locked: bool = False
        self.prev_gray_small: np.ndarray | None = None
        self.ref_gray_small: np.ndarray | None = None
        self.bad_solves: int = 0
        self.frame_count: int = 0
        self.shooter_court: tuple[float, float] | None = None
        self.trail: deque[tuple[float, float]] = deque(maxlen=45)
        self.last_edges: np.ndarray | None = None
        self.other_players_court: list[tuple[float, float]] = []

    def reset(self):
        self.H_i2c = None
        self.H_c2i = None
        self.chamfer_err = 999.0
        self.locked = False
        self.prev_gray_small = None
        self.ref_gray_small = None
        self.bad_solves = 0
        self.shooter_court = None
        self.trail.clear()
        self.other_players_court = []

    def _camera_moved(self, frame: np.ndarray) -> bool:
        small = cv2.GaussianBlur(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90)), (5, 5), 0)
        if self.prev_gray_small is None:
            self.prev_gray_small = small
            self.ref_gray_small = small
            return True
        # Detect both sudden camera shakes and slow continuous camera pans relative to locked keyframe
        diff_prev = float(np.mean(np.abs(small[:45].astype(np.float32) - self.prev_gray_small[:45].astype(np.float32))))
        diff_ref = (
            float(np.mean(np.abs(small[:45].astype(np.float32) - self.ref_gray_small[:45].astype(np.float32))))
            if self.ref_gray_small is not None
            else 0.0
        )
        self.prev_gray_small = small
        moved = diff_prev > 7.5 or diff_ref > 11.5
        if moved:
            self.ref_gray_small = small
        return moved

    def update(
        self,
        frame: np.ndarray,
        rim: dict | None = None,
        poses: list[dict] | None = None,
        shooter_box: tuple[float, float, float, float] | None = None,
        shooter_pose: dict | None = None,
        det_people: list[tuple[float, float, float, float]] | None = None,
        recalibrate_every: int = 24,
        freeze_shooter: bool = False,
        allow_solve: bool = True,
    ) -> dict:
        """Track court lines via fast local ICP + throttled global solves, and project player smoothly."""
        self.frame_count += 1
        pboxes = [p["box"] for p in (poses or [])]
        if det_people:
            for pb in det_people:
                if not any(abs(pb[0] - q[0]) < 20 and abs(pb[1] - q[1]) < 20 for q in pboxes):
                    pboxes.append(pb)

        moved = self._camera_moved(frame)
        if self.H_i2c is None:
            # Obey caller's allow_solve schedule directly so cadence checks never cancel each other out
            need_solve = bool(allow_solve)
        else:
            need_solve = bool(allow_solve) and (
                moved
                or (not self.locked)
                or (self.frame_count % max(1, recalibrate_every) == 0)
            )
        if need_solve:
            scale = 1280.0 / max(frame.shape[1], frame.shape[0], 1)
            res = None
            norm_err = 999.0
            force_global = (self.frame_count % max(1, recalibrate_every) == 0)
            # Fast local ICP edge-tracking from previous lock avoids slow global search & tracks panning courts
            if self.H_c2i is not None and not moved and not force_global:
                res_loc, err_loc = _refine_homography_local(frame, self.H_c2i, person_boxes=pboxes)
                if res_loc is not None and err_loc * scale < 11.5:
                    res = res_loc
                    norm_err = err_loc * scale
            if res is None:
                res_glob, err_glob, edges, _fmask = solve_court_homography(frame, rim=rim, person_boxes=pboxes)
                self.last_edges = edges
                if res_glob is not None:
                    res = res_glob
                    norm_err = err_glob * scale
                elif self.H_c2i is not None and not moved:
                    res_loc, err_loc = _refine_homography_local(frame, self.H_c2i, person_boxes=pboxes)
                    if res_loc is not None and err_loc * scale < 18.0:
                        res = res_loc
                        norm_err = err_loc * scale

            if res is not None and norm_err < 20.0:
                H_i2c_new, H_c2i_new = res
                if self.H_c2i is not None and not moved and norm_err <= max(14.0, self.chamfer_err * 1.45):
                    self.H_i2c, self.H_c2i = _blend_homographies_via_key(H_c2i_new, self.H_c2i, weight_new=0.55)
                    self.chamfer_err = 0.5 * norm_err + 0.5 * self.chamfer_err
                else:
                    self.H_i2c = H_i2c_new
                    self.H_c2i = H_c2i_new
                    self.chamfer_err = norm_err
                self.locked = True
                self.bad_solves = 0
                if self.prev_gray_small is not None:
                    self.ref_gray_small = self.prev_gray_small
            else:
                self.bad_solves += 1
                if moved or self.bad_solves >= 4:
                    self.locked = False

        pos_info = {
            "locked": self.locked,
            "chamfer_err": float(self.chamfer_err),
            "court_xy": self.shooter_court,
            "zone": None,
            "dist_ft": None,
            "heatmap_prob": None,
            "foot_px": None,
        }
        if self.H_i2c is None:
            return pos_info

        # Match shooter pose cleanly (IoU / center distance) instead of brittle float tuple equality
        s_pose = shooter_pose
        if s_pose is None and poses and shooter_box is not None:
            sb = shooter_box
            scx, scy = 0.5 * (sb[0] + sb[2]), 0.5 * (sb[1] + sb[3])
            best_d = 1e9
            for p in poses:
                pb = p["box"]
                if pb == sb:
                    s_pose = p
                    break
                pcx, pcy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
                d_c = float(np.hypot(pcx - scx, pcy - scy))
                if d_c < best_d and d_c < max(60.0, 0.45 * max(sb[3] - sb[1], 1.0)):
                    best_d = d_c
                    s_pose = p
        if s_pose is None and poses:
            s_pose = poses[0]
        fallback_box = shooter_box if shooter_box is not None else (pboxes[0] if pboxes else None)
        foot_px = _foot_pixel_from_pose(s_pose, fallback_box)
        pos_info["foot_px"] = foot_px

        if foot_px is not None and not freeze_shooter:
            proj_pt = _project_img_to_court(self.H_i2c, foot_px)
            if proj_pt is not None:
                px_ft, py_ft = proj_pt
                if -5.0 <= px_ft <= COURT_WIDTH_FT + 5.0 and -5.0 <= py_ft <= HALF_COURT_LEN_FT + 5.0:
                    cx_c = float(np.clip(px_ft, 0.2, COURT_WIDTH_FT - 0.2))
                    cy_c = float(np.clip(py_ft, 0.2, HALF_COURT_LEN_FT - 0.2))
                    if self.shooter_court is None:
                        self.shooter_court = (cx_c, cy_c)
                    else:
                        step_ft = float(np.hypot(cx_c - self.shooter_court[0], cy_c - self.shooter_court[1]))
                        alpha_pos = 0.78 if step_ft >= 0.7 else (0.58 if step_ft >= 0.22 else 0.36)
                        sx = alpha_pos * cx_c + (1.0 - alpha_pos) * self.shooter_court[0]
                        sy = alpha_pos * cy_c + (1.0 - alpha_pos) * self.shooter_court[1]
                        self.shooter_court = (sx, sy)
                    if not self.trail or np.hypot(self.shooter_court[0] - self.trail[-1][0], self.shooter_court[1] - self.trail[-1][1]) >= 0.30:
                        self.trail.append(self.shooter_court)

        # Project other players on court as muted secondary dots
        others = []
        for p in (poses or []):
            if s_pose is not None and (p is s_pose or (s_pose.get("box") is not None and p.get("box") == s_pose.get("box"))):
                continue
            fp = _foot_pixel_from_pose(p, p.get("box"))
            if fp is None:
                continue
            q = _project_img_to_court(self.H_i2c, fp)
            if q is not None and 0.0 <= q[0] <= COURT_WIDTH_FT and 0.0 <= q[1] <= HALF_COURT_LEN_FT:
                others.append((float(q[0]), float(q[1])))
        self.other_players_court = others

        if self.shooter_court is not None:
            x_ft, y_ft = self.shooter_court
            zone, dist_ft = court_zone_label(x_ft, y_ft)
            h_prob = self.heatmap.query(x_ft, y_ft)
            pos_info["court_xy"] = self.shooter_court
            pos_info["zone"] = zone
            pos_info["dist_ft"] = dist_ft
            pos_info["heatmap_prob"] = h_prob
        return pos_info

    def render_minimap(
        self,
        width_px: int = 310,
        height_px: int = 292,
        pos_info: dict | None = None,
    ) -> np.ndarray:
        """Render top-down court with filtered jump-shot gradient, live dot, trail, and zone %."""
        canvas = self.heatmap.render_canvas(width_px=width_px, height_px=height_px)

        def to_px(pt: tuple[float, float]) -> tuple[int, int]:
            px = int(np.clip(round((pt[0] / COURT_WIDTH_FT) * (width_px - 1)), 0, width_px - 1))
            py = int(np.clip(round((1.0 - pt[1] / HALF_COURT_LEN_FT) * (height_px - 1)), 0, height_px - 1))
            return (px, py)

        # Other players (subtle slate dots)
        for ox, oy in self.other_players_court:
            cv2.circle(canvas, to_px((ox, oy)), 4, (175, 185, 195), -1, cv2.LINE_AA)

        # Movement trail
        if len(self.trail) >= 2:
            t_pts = list(self.trail)
            for i in range(1, len(t_pts)):
                frac = i / len(t_pts)
                col = (int(40 + 180 * frac), int(180 + 75 * frac), int(255 * frac))
                cv2.line(canvas, to_px(t_pts[i - 1]), to_px(t_pts[i]), col, 2, cv2.LINE_AA)

        # Active shooter moving dot
        if self.shooter_court is not None:
            sp = to_px(self.shooter_court)
            cv2.circle(canvas, sp, 10, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(canvas, sp, 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, sp, 4, (0, 210, 255), -1, cv2.LINE_AA)

        # Header & bottom info bar
        cv2.rectangle(canvas, (0, 0), (width_px, 24), (14, 18, 24), -1)
        status_txt = "COURT LOCKED" if self.locked else "COURT SEARCHING"
        status_col = (90, 235, 140) if self.locked else (80, 190, 255)
        cv2.putText(canvas, f"HOMOGRAPHY | {status_txt}", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, status_col, 1, cv2.LINE_AA)

        # Compact jump-shot heatmap legend bar (16% -> 42%)
        lx0, lx1, ly0, ly1 = width_px - 92, width_px - 10, 8, 16
        grad = np.linspace(0, 255, lx1 - lx0, dtype=np.uint8)[None, :]
        grad_bgr = cv2.applyColorMap(grad, cv2.COLORMAP_TURBO)
        canvas[ly0:ly1, lx0:lx1] = grad_bgr
        cv2.rectangle(canvas, (lx0, ly0), (lx1, ly1), (180, 190, 200), 1)

        if pos_info and pos_info.get("court_xy") is not None:
            cx, cy = pos_info["court_xy"]
            dist = pos_info.get("dist_ft") or 0.0
            hp = pos_info.get("heatmap_prob")
            zone = pos_info.get("zone") or ""
            cv2.rectangle(canvas, (0, height_px - 36), (width_px, height_px), (14, 18, 24), -1)
            cv2.putText(
                canvas,
                f"({cx:.1f},{cy:.1f})ft  {dist:.1f}ft  {zone}",
                (8, height_px - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (215, 224, 235),
                1,
                cv2.LINE_AA,
            )
            if hp is not None:
                cv2.putText(
                    canvas,
                    f"JUMP-SHOT HEATMAP PRIOR: {hp:.1%}",
                    (8, height_px - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (0, 235, 255),
                    1,
                    cv2.LINE_AA,
                )
        return canvas


def run_court_homography(
    source: int | str | Path = 0,
    seconds: float | None = 30.0,
    pose_weights: str = "yolo26n-pose.pt",
    pose_imgsz: int = 480,
    out_video: str | Path | None = None,
    display: bool = True,
):
    """Standalone court-line homography + live moving player dot + minimaxir jump-shot heatmap demo."""
    from ultralytics import YOLO
    import model

    dev = model.training_device()
    pose_m = YOLO(model._resolve_weights(pose_weights))
    tracker = CourtHomographyTracker()

    src = int(source) if isinstance(source, int) else str(source)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    writer = None
    t0 = cv2.getTickCount() / cv2.getTickFrequency()
    frame_idx = 0
    last_info = None
    try:
        while True:
            ok, raw = cap.read()
            if not ok:
                break
            now = cv2.getTickCount() / cv2.getTickFrequency()
            if seconds is not None and now - t0 >= seconds:
                break

            h0, w0 = raw.shape[:2]
            scale = 960.0 / max(w0, h0)
            frame = cv2.resize(raw, (int(round(w0 * scale)), int(round(h0 * scale))))
            pr = pose_m.predict(frame, conf=0.25, imgsz=pose_imgsz, device=dev, verbose=False)[0]
            poses = model._extract_poses(pr)
            allow_s = (frame_idx < 3) or tracker.locked or (frame_idx % 4 == 0)
            info = tracker.update(frame, poses=poses, allow_solve=allow_s)
            last_info = info

            vis = frame.copy()
            if tracker.H_c2i is not None:
                draw_court_overlay(vis, tracker.H_c2i)
            if info.get("foot_px") is not None:
                fx, fy = int(info["foot_px"][0]), int(info["foot_px"][1])
                cv2.circle(vis, (fx, fy), 8, (0, 225, 255), -1, cv2.LINE_AA)

            map_h = min(vis.shape[0], 520)
            map_w = max(280, int(round(map_h * COURT_WIDTH_FT / HALF_COURT_LEN_FT)))
            minimap = tracker.render_minimap(width_px=map_w, height_px=map_h, pos_info=info)
            if map_h < vis.shape[0]:
                pad_col = np.full((vis.shape[0], map_w, 3), (18, 22, 28), dtype=np.uint8)
                y_off = (vis.shape[0] - map_h) // 2
                pad_col[y_off:y_off + map_h] = minimap
                minimap = pad_col
            combined = np.hstack([vis, minimap])

            if out_video is not None:
                if writer is None:
                    out_p = Path(out_video)
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    fps_out = cap.get(cv2.CAP_PROP_FPS) or 30.0
                    writer = cv2.VideoWriter(
                        str(out_p),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        min(30.0, float(fps_out)),
                        (combined.shape[1], combined.shape[0]),
                    )
                writer.write(combined)

            if display:
                cv2.imshow("Court Homography & Jump-Shot Heatmap", combined)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
    return {"frames": frame_idx, "last_info": last_info, "trail": list(tracker.trail)}
