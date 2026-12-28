"""Normal-constrained RANSAC plane extraction, polygonal room closure, opening & furniture detection.

Processes real 3D fused point clouds and camera RGB frames without any dataset-specific
hardcoding:
1. Fits floor (shifted strictly to Y = 0.0) and ceiling (ceiling_height_m).
2. Aligns Manhattan wall axes (orthogonalizing planes within 4 deg).
3. Recovers closed 4-vertex rectangular AND 6-vertex L-shaped / polygonal room footprints
   by snapping the morphological floor-ceiling occupancy contour to exact RANSAC wall planes.
4. Detects windows and doors along each wall from projected multi-view RGB appearance maps.
5. Clusters interior furniture points above Y = 0.05 m into oriented bounding boxes with
   point-cloud-derived multi-part sub-boxes and semantic labels.
"""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np
from scipy import ndimage

from app.pipeline.types import (
    FusedPointCloud,
    FurnitureGeometry,
    FurniturePartMesh,
    LoadedFrame,
    OpeningGeometry,
    WallGeometry,
)


def _signed_polygon_area_xz(poly: Sequence[tuple[float, float]]) -> float:
    """Return signed shoelace area in XZ plane.

    For our convention: clockwise when viewed from +Y above gives positive value
    with inward normal (-dz, 0, dx)/len.
    """
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, z1 = poly[i]
        x2, z2 = poly[(i + 1) % n]
        s += x1 * z2 - x2 * z1
    return 0.5 * s


def ensure_inward_winding(poly: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Ensure polygon winding yields inward normals (-dz, 0, dx)/len for every edge.

    Test using signed shoelace area: in (X right, Z down-on-screen),
    sum(x1*z2 - x2*z1) > 0 means clockwise on screen (+X right, +Z down),
    which matches inward normal (-dz, dx).
    """
    area_signed = _signed_polygon_area_xz(poly)
    if area_signed < 0.0:
        return list(reversed(poly))
    return poly


def _fit_horizontal_plane_ransac(
    points: np.ndarray,
    normals: np.ndarray,
    is_floor: bool,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Fit horizontal Y = c plane from normal-constrained points. Returns (y_plane, residual_m)."""
    if is_floor:
        mask = normals[:, 1] > 0.85
    else:
        mask = normals[:, 1] < -0.85

    if np.count_nonzero(mask) < 30:
        y_vals = points[:, 1]
        y_est = float(np.percentile(y_vals, 2 if is_floor else 98))
        return y_est, 0.02

    ys = points[mask, 1]
    if is_floor:
        # Floor is at the lowest strong horizontal mode (below furniture tops)
        lo_band = ys <= float(np.percentile(ys, 25)) + 0.12
        cand = ys[lo_band] if np.count_nonzero(lo_band) >= 20 else ys
    else:
        hi_band = ys >= float(np.percentile(ys, 80)) - 0.12
        cand = ys[hi_band] if np.count_nonzero(hi_band) >= 20 else ys

    # 1D RANSAC to find sharpest plane peak within +/- 2.5 cm
    best_inliers = np.zeros(cand.shape[0], dtype=bool)
    best_y = float(np.median(cand))
    iters = min(120, cand.shape[0])
    sample_idx = rng.choice(cand.shape[0], size=iters, replace=False) if cand.shape[0] > iters else np.arange(cand.shape[0])
    for idx in sample_idx:
        y0 = float(cand[idx])
        inl = np.abs(cand - y0) <= 0.025
        if np.count_nonzero(inl) > np.count_nonzero(best_inliers):
            best_inliers = inl
            best_y = y0

    if np.count_nonzero(best_inliers) >= 10:
        inlier_ys = cand[best_inliers]
        y_refined = float(np.median(inlier_ys))
        residual = float(np.mean(np.abs(inlier_ys - y_refined)))
        return y_refined, residual
    return best_y, 0.015


def _estimate_dominant_yaw(wall_normals_xz: np.ndarray) -> float:
    """Estimate dominant Manhattan orientation angle (radians in [-pi/4, pi/4))."""
    if wall_normals_xz.shape[0] < 30:
        return 0.0
    angles = np.arctan2(wall_normals_xz[:, 1], wall_normals_xz[:, 0])
    # Fold modulo pi/2 into [0, pi/2)
    folded = np.mod(angles, math.pi * 0.5)
    # 4-fold circular mean
    s4 = float(np.mean(np.sin(4.0 * folded)))
    c4 = float(np.mean(np.cos(4.0 * folded)))
    if math.hypot(s4, c4) < 0.25:
        return 0.0
    dom = 0.25 * math.atan2(s4, c4)
    # Normalize to [-pi/4, pi/4)
    while dom >= math.pi * 0.25:
        dom -= math.pi * 0.5
    while dom < -math.pi * 0.25:
        dom += math.pi * 0.5
    # Snap within 4 deg of 0 directly to 0.0
    if abs(math.degrees(dom)) <= 4.0:
        return 0.0
    return dom


def _find_axis_plane_peaks(
    vals: np.ndarray,
    bin_size: float = 0.02,
    min_support_frac: float = 0.06,
    merge_dist: float = 0.22,
) -> list[float]:
    """Find precise axis-aligned wall coordinate peaks from vertical-wall point projections."""
    if vals.shape[0] < 20:
        return []
    vmin = float(np.percentile(vals, 0.2)) - 0.10
    vmax = float(np.percentile(vals, 99.8)) + 0.10
    n_bins = max(10, int(math.ceil((vmax - vmin) / bin_size)))
    hist, edges = np.histogram(vals, bins=n_bins, range=(vmin, vmax))
    centers = 0.5 * (edges[:-1] + edges[1:])
    # Smooth slightly across 3 bins to suppress tiny noise ripples
    smooth = np.convolve(hist.astype(np.float64), np.array([0.25, 0.5, 0.25]), mode="same")
    total_pts = max(float(hist.sum()), 1.0)
    min_height = max(18.0, total_pts * min_support_frac * 0.45)

    peaks: list[tuple[float, float]] = []
    for i in range(1, n_bins - 1):
        if smooth[i] >= min_height and smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1]:
            # Refine peak location via median of points within +/- 4 cm
            c = float(centers[i])
            local = vals[np.abs(vals - c) <= 0.045]
            refined = float(np.median(local)) if local.size >= 10 else c
            peaks.append((refined, float(smooth[i])))

    # Greedy non-maximum suppression within merge_dist
    peaks.sort(key=lambda p: p[1], reverse=True)
    selected: list[float] = []
    for pos, _ in peaks:
        if all(abs(pos - s) >= merge_dist for s in selected):
            selected.append(pos)
    selected.sort()
    return selected


def _snap_coord_to_planes(val: float, planes: list[float], tol: float = 0.28) -> float:
    if not planes:
        return val
    best = min(planes, key=lambda p: abs(p - val))
    return best if abs(best - val) <= tol else val


def _extract_rectilinear_polygon(
    cloud_xz: np.ndarray,
    wall_pts_xz: np.ndarray,
    wall_nrm_xz: np.ndarray,
    is_rgbd: bool,
) -> tuple[list[tuple[float, float]], float]:
    """Extract a closed rectilinear polygon (4-vertex rectangle or 6-vertex L-shape).

    Returns (floor_polygon_xz, mean_wall_residual_m).
    """
    # Split vertical-normal wall points into X-facing and Z-facing groups
    nx_mask = np.abs(wall_nrm_xz[:, 0]) > 0.78
    nz_mask = np.abs(wall_nrm_xz[:, 1]) > 0.78
    x_wall_vals = wall_pts_xz[nx_mask, 0] if np.count_nonzero(nx_mask) >= 20 else cloud_xz[:, 0]
    z_wall_vals = wall_pts_xz[nz_mask, 1] if np.count_nonzero(nz_mask) >= 20 else cloud_xz[:, 1]

    x_peaks = _find_axis_plane_peaks(x_wall_vals, bin_size=0.02, min_support_frac=0.07)
    z_peaks = _find_axis_plane_peaks(z_wall_vals, bin_size=0.02, min_support_frac=0.07)

    # Fallback bounds from cloud percentiles if peaks are too sparse (e.g., sparse RGB-only SfM)
    lo_p = 1.0 if is_rgbd else 4.0
    hi_p = 99.0 if is_rgbd else 96.0
    x_min_fb = float(np.percentile(cloud_xz[:, 0], lo_p))
    x_max_fb = float(np.percentile(cloud_xz[:, 0], hi_p))
    z_min_fb = float(np.percentile(cloud_xz[:, 1], lo_p))
    z_max_fb = float(np.percentile(cloud_xz[:, 1], hi_p))

    if len(x_peaks) < 2 or len(z_peaks) < 2:
        # Clean rectangular fallback from bounds snapped to available peaks
        x0 = x_peaks[0] if (is_rgbd and x_peaks) else x_min_fb
        x1 = x_peaks[-1] if (is_rgbd and len(x_peaks) >= 2) else x_max_fb
        z0 = z_peaks[0] if (is_rgbd and z_peaks) else z_min_fb
        z1 = z_peaks[-1] if (is_rgbd and len(z_peaks) >= 2) else z_max_fb
        if (x1 - x0) < 1.2:
            cx = 0.5 * (x0 + x1)
            x0, x1 = cx - 2.0, cx + 2.0
        if (z1 - z0) < 1.2:
            cz = 0.5 * (z0 + z1)
            z0, z1 = cz - 1.75, cz + 1.75
        poly = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
        return ensure_inward_winding(poly), 0.045

    # Outer bounds strictly from strongest extreme wall plane peaks with real support
    # Ensure extreme peaks are near actual cloud extent (filter accidental inner furniture planes)
    x_outer_min = min((p for p in x_peaks if p <= x_min_fb + 0.35), default=x_min_fb)
    x_outer_max = max((p for p in x_peaks if p >= x_max_fb - 0.35), default=x_max_fb)
    z_outer_min = min((p for p in z_peaks if p <= z_min_fb + 0.35), default=z_min_fb)
    z_outer_max = max((p for p in z_peaks if p >= z_max_fb - 0.35), default=z_max_fb)

    # Check occupancy grid inside bounding box to detect true L-shaped cutout corners!
    cell = 0.08
    pad = 0.16
    gx0 = x_outer_min - pad
    gz0 = z_outer_min - pad
    gw = max(12, int(math.ceil((x_outer_max - x_outer_min + 2 * pad) / cell)))
    gh = max(12, int(math.ceil((z_outer_max - z_outer_min + 2 * pad) / cell)))
    occ = np.zeros((gh, gw), dtype=np.uint8)

    ix = np.clip(((cloud_xz[:, 0] - gx0) / cell).astype(np.int32), 0, gw - 1)
    iz = np.clip(((cloud_xz[:, 1] - gz0) / cell).astype(np.int32), 0, gh - 1)
    occ[iz, ix] = 1
    # Close tiny gaps (e.g. under table or shadowed corners)
    occ = ndimage.binary_closing(occ, iterations=2).astype(np.uint8)
    occ = ndimage.binary_fill_holes(occ).astype(np.uint8)

    # Test if ANY of the 4 outer rectangle corners has a clean rectangular L-shaped cutout
    # bounded by real interior wall planes (x_int in x_peaks, z_int in z_peaks)!
    inner_xs = [p for p in x_peaks if x_outer_min + 0.85 < p < x_outer_max - 0.85]
    inner_zs = [p for p in z_peaks if z_outer_min + 0.85 < p < z_outer_max - 0.85]

    best_l_poly: list[tuple[float, float]] | None = None
    best_l_score = 0.0

    for ix_plane in inner_xs:
        for iz_plane in inner_zs:
            # Verify vertical wall support specifically along both inner return segments
            candidates = [
                # (corner_name, cutout_bounds (cx0,cx1,cz0,cz1), l_poly_vertices)
                (
                    "NE",
                    (ix_plane, x_outer_max, z_outer_min, iz_plane),
                    [
                        (x_outer_min, z_outer_min),
                        (ix_plane, z_outer_min),
                        (ix_plane, iz_plane),
                        (x_outer_max, iz_plane),
                        (x_outer_max, z_outer_max),
                        (x_outer_min, z_outer_max),
                    ],
                ),
                (
                    "NW",
                    (x_outer_min, ix_plane, z_outer_min, iz_plane),
                    [
                        (ix_plane, z_outer_min),
                        (x_outer_max, z_outer_min),
                        (x_outer_max, z_outer_max),
                        (x_outer_min, z_outer_max),
                        (x_outer_min, iz_plane),
                        (ix_plane, iz_plane),
                    ],
                ),
                (
                    "SE",
                    (ix_plane, x_outer_max, iz_plane, z_outer_max),
                    [
                        (x_outer_min, z_outer_min),
                        (x_outer_max, z_outer_min),
                        (x_outer_max, iz_plane),
                        (ix_plane, iz_plane),
                        (ix_plane, z_outer_max),
                        (x_outer_min, z_outer_max),
                    ],
                ),
                (
                    "SW",
                    (x_outer_min, ix_plane, iz_plane, z_outer_max),
                    [
                        (x_outer_min, z_outer_min),
                        (x_outer_max, z_outer_min),
                        (x_outer_max, z_outer_max),
                        (ix_plane, z_outer_max),
                        (ix_plane, iz_plane),
                        (x_outer_min, iz_plane),
                    ],
                ),
            ]
            for _, (cx0, cx1, cz0, cz1), l_poly in candidates:
                # Shrink cutout check by 0.12 m inside so wall thickness doesn't pollute empty test
                in_cut = (
                    (cloud_xz[:, 0] > cx0 + 0.12)
                    & (cloud_xz[:, 0] < cx1 - 0.12)
                    & (cloud_xz[:, 1] > cz0 + 0.12)
                    & (cloud_xz[:, 1] < cz1 - 0.12)
                )
                cut_area = (cx1 - cx0) * (cz1 - cz0)
                if cut_area < 1.2:
                    continue
                cut_pts = int(np.count_nonzero(in_cut))
                # Cutout MUST be genuinely empty (< 0.5% of total cloud points)
                if cut_pts > max(12, int(0.005 * cloud_xz.shape[0])):
                    continue

                # Both inner return wall segments MUST have strong vertical wall point support
                seg_x_hits = np.count_nonzero(
                    nx_mask
                    & (np.abs(wall_pts_xz[:, 0] - ix_plane) <= 0.045)
                    & (wall_pts_xz[:, 1] >= cz0 - 0.05)
                    & (wall_pts_xz[:, 1] <= cz1 + 0.05)
                )
                seg_z_hits = np.count_nonzero(
                    nz_mask
                    & (np.abs(wall_pts_xz[:, 1] - iz_plane) <= 0.045)
                    & (wall_pts_xz[:, 0] >= cx0 - 0.05)
                    & (wall_pts_xz[:, 0] <= cx1 + 0.05)
                )
                seg_x_len = cz1 - cz0
                seg_z_len = cx1 - cx0
                # Expect strong density along both return walls
                if seg_x_hits >= max(80, int(120 * seg_x_len)) and seg_z_hits >= max(80, int(120 * seg_z_len)):
                    score = float(seg_x_hits + seg_z_hits)
                    if score > best_l_score:
                        best_l_score = score
                        best_l_poly = l_poly

    if best_l_poly is not None:
        poly = ensure_inward_winding(best_l_poly)
    else:
        poly = ensure_inward_winding(
            [
                (x_outer_min, z_outer_min),
                (x_outer_max, z_outer_min),
                (x_outer_max, z_outer_max),
                (x_outer_min, z_outer_max),
            ]
        )

    # Measure mean residual distance of wall points to nearest polygon edge
    res_vals = []
    for i in range(len(poly)):
        x1, z1 = poly[i]
        x2, z2 = poly[(i + 1) % len(poly)]
        dx, dz = x2 - x1, z2 - z1
        wlen = math.hypot(dx, dz)
        tx, tz = dx / wlen, dz / wlen
        nx, nz = -tz, tx
        s = (wall_pts_xz[:, 0] - x1) * tx + (wall_pts_xz[:, 1] - z1) * tz
        d = np.abs((wall_pts_xz[:, 0] - x1) * nx + (wall_pts_xz[:, 1] - z1) * nz)
        near = (s >= -0.02) & (s <= wlen + 0.02) & (d <= 0.06)
        if np.any(near):
            res_vals.append(d[near])
    mean_res = float(np.mean(np.concatenate(res_vals))) if res_vals else 0.012
    return poly, mean_res


def _project_wall_rgb_grid(
    wall: WallGeometry,
    frames: Sequence[LoadedFrame],
    res_per_m: int = 36,
    is_rgbd: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Project multi-view RGB frames onto a wall plane grid (H_g, W_g, 3) + valid mask."""
    gw = max(16, int(round(wall.length_m * res_per_m)))
    gh = max(16, int(round(wall.height_m * res_per_m)))
    us = (np.arange(gw, dtype=np.float32) + 0.5) / gw * wall.length_m
    vs = (np.arange(gh, dtype=np.float32) + 0.5) / gh * wall.height_m
    uu, vv = np.meshgrid(us, vs)

    wx = wall.start_xz[0] + wall.tangent[0] * uu
    wy = vv
    wz = wall.start_xz[1] + wall.tangent[2] * uu
    pts = np.stack([wx, wy, wz], axis=-1).reshape(-1, 3)
    wnrm = np.asarray(wall.inward_normal, dtype=np.float32)

    accum_rgb = np.zeros((pts.shape[0], 3), dtype=np.float32)
    accum_w = np.zeros(pts.shape[0], dtype=np.float32)

    for frame in frames:
        rot = frame.pose_c2w[0:3, 0:3].astype(np.float32)
        trn = frame.pose_c2w[0:3, 3].astype(np.float32)
        # Camera must be on interior side of wall
        if float(np.dot(trn - np.array([wall.start_xz[0], 0.0, wall.start_xz[1]], dtype=np.float32), wnrm)) <= 0.05:
            continue
        diff = pts - trn[None, :]
        dist = np.linalg.norm(diff, axis=1)
        view_dir = -diff / np.maximum(dist[:, None], 1e-4)
        cos_ang = np.sum(view_dir * wnrm[None, :], axis=1)
        in_front_wall = cos_ang > (0.18 if is_rgbd else 0.08)

        pcam = diff @ rot  # R_wc = rot.T -> diff @ rot
        z_depth = -pcam[:, 2]
        fx, fy, cx, cy = frame.intrinsics.fx, frame.intrinsics.fy, frame.intrinsics.cx, frame.intrinsics.cy
        px = fx * (pcam[:, 0] / np.maximum(z_depth, 1e-4)) + cx
        py = -fy * (pcam[:, 1] / np.maximum(z_depth, 1e-4)) + cy
        h, w = frame.rgb.shape[:2]
        inside = (
            in_front_wall
            & (z_depth > 0.18)
            & (z_depth < 10.0)
            & (px >= 1.0)
            & (px <= w - 2.0)
            & (py >= 1.0)
            & (py <= h - 2.0)
        )
        if not np.any(inside):
            continue
        idx = np.flatnonzero(inside)
        ix = np.clip(np.rint(px[idx]).astype(np.int32), 0, w - 1)
        iy = np.clip(np.rint(py[idx]).astype(np.int32), 0, h - 1)

        # Depth occlusion check: reject pixels blocked by furniture closer to camera (metric depth only)
        if is_rgbd and frame.depth_m is not None and frame.depth_m.shape == (h, w):
            obs_d = frame.depth_m[iy, ix]
            vis = (obs_d <= 0.05) | (np.abs(obs_d - z_depth[idx]) < 0.16)
            idx = idx[vis]
            ix = ix[vis]
            iy = iy[vis]
        if idx.size == 0:
            continue

        wt = np.power(cos_ang[idx], 2.0) / np.maximum(dist[idx], 0.5)
        accum_rgb[idx] += frame.rgb[iy, ix].astype(np.float32) * wt[:, None]
        accum_w[idx] += wt

    valid = accum_w > 1e-4
    out_rgb = np.zeros_like(accum_rgb)
    out_rgb[valid] = accum_rgb[valid] / accum_w[valid, None]
    return out_rgb.reshape(gh, gw, 3).astype(np.uint8), valid.reshape(gh, gw)


def _detect_openings_on_walls(
    walls: Sequence[WallGeometry],
    frames: Sequence[LoadedFrame],
    ceiling_height_m: float,
    is_rgbd: bool = True,
    sfm_registered_frames: int | None = None,
) -> list[OpeningGeometry]:
    """Detect windows (cool daylight sky contrast) and doors (floor-touching chromatic wood contrast)."""
    win_candidates: list[tuple[float, float, WallGeometry, int, int, int, int, int]] = []
    door_candidates: list[tuple[float, WallGeometry, int, int, int, int, int]] = []
    total_frames = max(len(frames), 1)
    sparse_rgb = (not is_rgbd) and (
        sfm_registered_frames is not None
        and (sfm_registered_frames < 6 or sfm_registered_frames < int(math.ceil(0.65 * total_frames)))
    )
    min_valid_frac = 0.35 if sparse_rgb else 0.25
    sky_bmr_px_min = 26.0 if sparse_rgb else 20.0
    sky_mean_bmr_min = 24.0 if sparse_rgb else 18.0
    sky_fill_min = 0.64 if sparse_rgb else 0.56
    sky_lum_boost = 12.0 if sparse_rgb else 5.0
    sky_lum_floor = 155.0 if sparse_rgb else 145.0

    res = 32
    for wall in walls:
        if wall.length_m < 1.1:
            continue
        grid, valid = _project_wall_rgb_grid(wall, frames, res_per_m=res, is_rgbd=is_rgbd)
        if np.count_nonzero(valid) < min_valid_frac * valid.size:
            continue
        gh, gw = valid.shape
        # Ignore baseboards/crown moldings during median plaster color estimation
        mid_slice = valid[int(0.18 * gh) : int(0.88 * gh), :]
        mid_rgb = grid[int(0.18 * gh) : int(0.88 * gh), :][mid_slice]
        if mid_rgb.size < 30:
            continue
        mid_f = mid_rgb.astype(np.float32)
        mid_lum_vals = 0.299 * mid_f[:, 0] + 0.587 * mid_f[:, 1] + 0.114 * mid_f[:, 2]
        med_rgb = np.median(mid_f, axis=0)
        med_lum = float(np.median(mid_lum_vals))
        mad_lum = float(1.4826 * np.median(np.abs(mid_lum_vals - med_lum)))
        med_rmb = float(med_rgb[0] - med_rgb[2])

        # Exposure-adaptive scaling: equals 1.0 for normal bright daylight rooms (med_lum >= 165),
        # scales smoothly down for dimly-lit hallways and shaded rooms (e.g. avg RGB ~65/255).
        is_dim_wall = med_lum < 115.0
        exp_scale = float(np.clip(med_lum / 165.0, 0.28, 1.0)) if is_dim_wall else 1.0

        gf = grid.astype(np.float32)
        hi_spread = 0.0
        lo_spread = 0.0
        if is_dim_wall:
            # Gray-world color balance removes warm tungsten casts before computing sky/door chromatic cues
            valid_px = gf[valid]
            mean_c = np.maximum(np.mean(valid_px, axis=0), 1e-3)
            mean_all = float(np.mean(mean_c))
            wb_gain = np.clip(mean_all / mean_c, 0.50, 2.0)
            gf = np.clip(gf * wb_gain[None, None, :], 0.0, 255.0)
            mid_f = gf[int(0.18 * gh) : int(0.88 * gh), :][mid_slice]
            mid_lum_vals = 0.299 * mid_f[:, 0] + 0.587 * mid_f[:, 1] + 0.114 * mid_f[:, 2]
            med_rgb = np.median(mid_f, axis=0)
            med_lum = float(np.median(mid_lum_vals))
            mad_lum = float(1.4826 * np.median(np.abs(mid_lum_vals - med_lum)))
            med_rmb = float(med_rgb[0] - med_rgb[2])
            p15_lum = float(np.percentile(mid_lum_vals, 15))
            p85_lum = float(np.percentile(mid_lum_vals, 85))
            # Cap percentile spread against robust MAD so openings covering >=15% of the wall
            # do not push their own detection thresholds above themselves.
            hi_spread = min(max(p85_lum - med_lum, 1.5 * mad_lum), max(1.5 * mad_lum + 8.0, 10.0))
            lo_spread = min(max(med_lum - p15_lum, 1.8 * mad_lum), max(1.8 * mad_lum + 8.0, 12.0))

        lum = 0.299 * gf[..., 0] + 0.587 * gf[..., 1] + 0.114 * gf[..., 2]
        diff = np.linalg.norm(gf - med_rgb[None, None, :], axis=-1)

        # Window cue: cool daylight sky contrast (B > R), strictly rejecting warm sunlit plaster glare
        b_minus_r = gf[..., 2] - gf[..., 0]
        eff_bmr_px_min = max(7.0, sky_bmr_px_min * exp_scale) if is_dim_wall else sky_bmr_px_min
        eff_bmr_mean_min = max(6.0, sky_mean_bmr_min * exp_scale) if is_dim_wall else sky_mean_bmr_min
        eff_win_px_lum = (
            max(med_lum + max(3.5, min(hi_spread, 0.45 * mad_lum)), 50.0) if is_dim_wall else 115.0
        )
        eff_win_patch_lum = (
            max(med_lum + max(6.0, min(hi_spread * 0.6, 0.65 * mad_lum)), 56.0)
            if is_dim_wall
            else max(sky_lum_floor, med_lum + sky_lum_boost)
        )
        eff_sky_fill_min = min(sky_fill_min, 0.48) if is_dim_wall else sky_fill_min
        dark_frame_delta = max(20.0, 55.0 * exp_scale) if is_dim_wall else 55.0

        sky_like = valid & (b_minus_r > eff_bmr_px_min) & (lum > eff_win_px_lum)
        sky_like[: max(1, int(0.02 * gh)), :] = False
        sky_like[int(0.95 * gh) :, :] = False
        sky_mask = ndimage.binary_closing(sky_like, iterations=3)
        sky_mask = ndimage.binary_opening(sky_mask, iterations=1)
        sky_mask = ndimage.binary_fill_holes(sky_mask)

        labeled_w, nw = ndimage.label(sky_mask)
        for cid in range(1, nw + 1):
            ys, xs = np.nonzero(labeled_w == cid)
            if xs.size < 120:
                continue
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            wm = (x1 - x0 + 1) / res
            hm = (y1 - y0 + 1) / res
            sill = y0 / res
            fill_ratio = float(xs.size) / max(float((x1 - x0 + 1) * (y1 - y0 + 1)), 1.0)
            area = wm * hm
            # Standard windows sit at sill >= 0.45 m; full-height balcony glass doors allowed if tall & strongly sky-blue
            is_balcony_glass = sill <= 0.44 and hm >= 1.55 and wm >= 1.15
            if not (sill >= 0.45 or is_balcony_glass):
                continue
            if 0.80 <= wm <= min(3.8, wall.length_m - 0.15) and 0.80 <= hm <= ceiling_height_m - 0.25 and fill_ratio >= eff_sky_fill_min:
                patch = gf[y0 : y1 + 1, x0 : x1 + 1]
                mean_lum = float(np.mean(0.299 * patch[..., 0] + 0.587 * patch[..., 1] + 0.114 * patch[..., 2]))
                mean_bmr = float(np.mean(patch[..., 2] - patch[..., 0]))
                # Reject framed artwork: require dark border on >= 2 sides so a single shadowed windowsill
                # on a wide daylight window is never mistaken for a dark walnut picture frame.
                rx0, rx1 = max(0, x0 - 3), min(gw, x1 + 4)
                ry0, ry1 = max(0, y0 - 3), min(gh, y1 + 4)
                dark_sides = 0
                for side_lum in (
                    lum[ry0:y0, rx0:rx1],
                    lum[y1 + 1 : ry1, rx0:rx1],
                    lum[ry0:ry1, rx0:x0],
                    lum[ry0:ry1, x1 + 1 : rx1],
                ):
                    if side_lum.size > 0 and float(np.percentile(side_lum, 25)) < med_lum - dark_frame_delta:
                        dark_sides += 1
                has_dark_frame = dark_sides >= 2
                med_bmr = -med_rmb
                is_vivid_daylight = (
                    (not is_dim_wall)
                    and (not sparse_rgb)
                    and mean_lum >= max(sky_lum_floor, med_lum - 20.0)
                    and mean_bmr >= 40.0
                    and (mean_bmr - med_bmr) >= 25.0
                )
                if (
                    not has_dark_frame
                    and (mean_lum > eff_win_patch_lum or is_vivid_daylight)
                    and mean_bmr > eff_bmr_mean_min
                ):
                    score = area * (1.0 + max(mean_bmr, 0.0) / 35.0)
                    win_candidates.append((score, mean_bmr, wall, x0, x1, y0, y1, res))

        # Door cue: floor-touching chromatic warm-wood panel (exposure-adaptive for dimly-lit rooms)
        r_minus_b = gf[..., 0] - gf[..., 2]
        if is_dim_wall:
            door_diff_min = max(14.0, min(45.0, max(45.0 * exp_scale, 2.5 * mad_lum)))
            door_lum_drop = max(8.0, min(24.0, max(24.0 * exp_scale, lo_spread)))
            rmb_thresh = max(med_rmb + max(4.0, 12.0 * exp_scale), max(6.0, 20.0 * exp_scale))
            rb_ratio_min = 1.12
        else:
            door_diff_min = 45.0
            door_lum_drop = 24.0
            rmb_thresh = max(med_rmb + 12.0, 20.0)
            rb_ratio_min = 1.18
        dark_warm = (
            valid
            & (diff > door_diff_min)
            & (lum < med_lum - door_lum_drop)
            & (r_minus_b >= rmb_thresh)
            & (gf[..., 0] > gf[..., 2] * rb_ratio_min)
        )
        # Focus on plausible door vertical band [0.05..2.28 m] skipping floor seam strip
        y_bot_min = min(gh - 1, max(2, int(0.05 * res)))
        y_top_max = min(gh, int(2.28 * res))
        door_zone = np.zeros_like(dark_warm)
        door_zone[y_bot_min:y_top_max, :] = dark_warm[y_bot_min:y_top_max, :]
        # Exclude wall margin edges
        door_zone[:, : max(1, int(0.08 * res))] = False
        door_zone[:, max(1, gw - int(0.08 * res)) :] = False
        door_mask = ndimage.binary_closing(door_zone, iterations=2)
        door_mask = ndimage.binary_opening(door_mask, iterations=1)
        door_mask = ndimage.binary_fill_holes(door_mask)

        labeled_d, nd = ndimage.label(door_mask)
        for cid in range(1, nd + 1):
            ys, xs = np.nonzero(labeled_d == cid)
            if xs.size < 140:
                continue
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            wm = (x1 - x0 + 1) / res
            hm = (y1 - y0 + 1) / res
            sill = y0 / res
            fill_ratio = float(xs.size) / max(float((x1 - x0 + 1) * (y1 - y0 + 1)), 1.0)
            # Verify real door extends cleanly down to the floor (rejects hanging dark wall art)
            bot_end = min(y1 + 1, max(y0 + 2, int(0.55 * res)))
            bot_support = float(np.mean(dark_warm[y0:bot_end, x0 : x1 + 1])) if bot_end > y0 else 0.0
            if (
                sill <= 0.15
                and 0.62 <= wm <= 1.25
                and 1.80 <= hm <= min(2.35, ceiling_height_m - 0.15)
                and fill_ratio >= 0.52
                and bot_support >= 0.38
            ):
                score = wm * hm * fill_ratio * (0.5 + bot_support)
                door_candidates.append((score, wall, x0, x1, y0, y1, res))

    openings: list[OpeningGeometry] = []
    win_candidates.sort(key=lambda t: t[0], reverse=True)
    used_win_walls: set[int] = set()
    placed_win_spans: dict[int, list[tuple[float, float]]] = {}
    max_windows = 1 if sparse_rgb else 3
    best_win_score = win_candidates[0][0] if win_candidates else 0.0
    w_idx = 0
    for score, mean_bmr, wall, x0, x1, y0, y1, r in win_candidates:
        if wall.index in used_win_walls:
            continue
        if w_idx >= max_windows:
            break
        # In uncalibrated rgb_only mode, avoid hallucinating a 2nd window from weak sky bounce
        if (not is_rgbd) and w_idx >= 1 and (mean_bmr < 28.0 or score < 0.55 * best_win_score):
            continue
        used_win_walls.add(wall.index)
        off = max(0.0, x0 / r)
        wm = min((x1 - x0 + 1) / r, wall.length_m - off)
        sill = max(0.0, y0 / r)
        hm = min((y1 - y0 + 1) / r, wall.height_m - sill)
        placed_win_spans.setdefault(wall.index, []).append((off, off + wm))
        mid_u = off + wm * 0.5
        mid_v = sill + hm * 0.5
        cx = wall.start_xz[0] + wall.tangent[0] * mid_u
        cz = wall.start_xz[1] + wall.tangent[2] * mid_u
        openings.append(
            OpeningGeometry(
                opening_id=f"window_{w_idx}",
                opening_type="window",
                wall_id=wall.wall_id,
                wall_index=wall.index,
                offset_along_wall_m=round(off, 3),
                width_m=round(wm, 3),
                height_m=round(hm, 3),
                sill_height_m=round(sill, 3),
                center_xyz=(round(cx, 3), round(mid_v, 3), round(cz, 3)),
                inward_normal=wall.inward_normal,
                tangent=wall.tangent,
                style="balcony_glass" if sill < 0.45 else "daylight_mullion",
            )
        )
        w_idx += 1

    door_candidates.sort(key=lambda t: t[0], reverse=True)
    used_door_walls: set[int] = set()
    d_idx = 0
    for _, wall, x0, x1, y0, y1, r in door_candidates:
        if wall.index in used_door_walls:
            continue
        off = max(0.0, x0 / r)
        wm = min((x1 - x0 + 1) / r, wall.length_m - off)
        # Only skip if horizontally overlapping a window on the same wall (do NOT drop non-overlapping doors!)
        if any(not (off + wm <= ws0 or off >= ws1) for ws0, ws1 in placed_win_spans.get(wall.index, [])):
            continue
        if d_idx >= 2:
            break
        used_door_walls.add(wall.index)
        hm = min(max(y1 / r, 1.95), wall.height_m - 0.12)
        mid_u = off + wm * 0.5
        cx = wall.start_xz[0] + wall.tangent[0] * mid_u
        cz = wall.start_xz[1] + wall.tangent[2] * mid_u
        openings.append(
            OpeningGeometry(
                opening_id=f"door_{d_idx}",
                opening_type="door",
                wall_id=wall.wall_id,
                wall_index=wall.index,
                offset_along_wall_m=round(off, 3),
                width_m=round(wm, 3),
                height_m=round(hm, 3),
                sill_height_m=0.0,
                center_xyz=(round(cx, 3), round(hm * 0.5, 3), round(cz, 3)),
                inward_normal=wall.inward_normal,
                tangent=wall.tangent,
                style="paneled_wood",
            )
        )
        d_idx += 1

    return openings


def _point_in_poly_xz_single(px: float, pz: float, poly: Sequence[tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, z1 = poly[i]
        x2, z2 = poly[(i + 1) % n]
        if (z1 > pz) != (z2 > pz):
            x_int = x1 + (pz - z1) * (x2 - x1) / (z2 - z1)
            if px < x_int:
                inside = not inside
    return inside


def _distance_to_walls_xz(pts_xz: np.ndarray, walls: Sequence[WallGeometry]) -> np.ndarray:
    min_d = np.full(pts_xz.shape[0], 100.0, dtype=np.float32)
    for w in walls:
        x1, z1 = w.start_xz
        tx, tz = w.tangent[0], w.tangent[2]
        nx, nz = w.inward_normal[0], w.inward_normal[2]
        s = (pts_xz[:, 0] - x1) * tx + (pts_xz[:, 1] - z1) * tz
        d_perp = np.abs((pts_xz[:, 0] - x1) * nx + (pts_xz[:, 1] - z1) * nz)
        on_seg = (s >= -0.05) & (s <= w.length_m + 0.05)
        min_d = np.where(on_seg, np.minimum(min_d, d_perp), min_d)
    return min_d


def _classify_furniture(
    dims: tuple[float, float, float],
    wall_dist: float,
    min_y: float,
    low_ratio: float | None = None,
    top_ratio: float | None = None,
) -> tuple[str, str, str]:
    """Return (slug, human_label, category) from metric OBB dimensions and vertical mass distribution."""
    sx, sy, sz = dims
    horiz_min = min(sx, sz)
    horiz_max = max(sx, sz)
    footprint = sx * sz
    # Open leg space underneath (low_ratio < 0.28) vs solid plinth near floor (low_ratio >= 0.32)
    is_open_under = low_ratio is not None and (
        low_ratio < 0.20 or (low_ratio < 0.28 and top_ratio is not None and top_ratio >= 0.55)
    )
    is_solid_low = low_ratio is not None and low_ratio >= 0.32 and (top_ratio is None or top_ratio < 0.55)
    if sy >= 2.05 and horiz_max >= 1.4 and wall_dist <= 0.40:
        return "wardrobe", "Wardrobe", "storage"
    if 1.55 <= sy < 2.15 and horiz_max <= 1.25 and horiz_min <= 0.95:
        return "appliance", "Tall Appliance", "appliance"
    if footprint >= 3.2 and 0.72 <= sy <= 1.35:
        return "bed", "Bed", "bed"
    if horiz_max >= 2.25 and 0.72 <= sy <= 1.68 and horiz_min <= 0.95 and wall_dist <= 0.40:
        return "cabinet", "Cabinet Run", "cabinetry"
    if 1.70 <= horiz_max <= 2.35 and 0.78 <= sy <= 1.05 and horiz_min >= 0.80:
        if horiz_min >= 0.98 and sy >= 0.88:
            return "island", "Kitchen Island", "island"
        if is_open_under and sy <= 0.86:
            return "dining_table", "Dining Table", "table"
        return "sofa", "Sofa", "seating"
    if horiz_max >= 1.85 and 0.65 <= sy <= 1.05:
        if is_open_under and sy <= 0.86:
            return "dining_table", "Dining Table", "table"
        return "sofa", "Sofa", "seating"
    if 0.65 <= sy <= 0.88 and footprint >= 0.85:
        if is_solid_low and horiz_max >= 1.60:
            return "sofa", "Sofa", "seating"
        return "dining_table", "Dining Table", "table"
    if sy <= 0.56 and footprint >= 0.55:
        return "coffee_table", "Coffee Table", "table"
    if 0.58 <= sy <= 0.92 and horiz_max <= 0.95 and horiz_min <= 0.95 and min_y < 0.25:
        if wall_dist <= 0.32 and horiz_max <= 0.65:
            return "nightstand", "Nightstand", "nightstand"
        return "armchair", "Armchair", "seating"
    if horiz_max >= 1.15 and wall_dist <= 0.35:
        return "console", "Media Console", "storage"
    return "object", "Interior Object", "furniture"


def _clamp_rgb(col: Sequence[float], lo: int = 28, hi: int = 242) -> tuple[int, int, int]:
    return (
        int(np.clip(round(float(col[0])), lo, hi)),
        int(np.clip(round(float(col[1])), lo, hi)),
        int(np.clip(round(float(col[2])), lo, hi)),
    )


def _shade_rgb(col: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return _clamp_rgb((col[0] * factor, col[1] * factor, col[2] * factor))


def _build_multipart_furniture(
    pts: np.ndarray,
    cols: np.ndarray,
    center: tuple[float, float, float],
    dims: tuple[float, float, float],
    slug: str,
) -> list[FurniturePartMesh]:
    """Generate detailed architectural multi-part furniture geometry with PBR material kinds."""
    cx, cy, cz = center
    sx, sy, sz = dims
    med_col = _clamp_rgb(np.median(cols, axis=0))

    rel = pts - np.array([cx, cy, cz], dtype=np.float32)
    y_norm = np.clip((pts[:, 1] - (cy - sy * 0.5)) / max(sy, 0.2), 0.0, 1.0)

    parts: list[FurniturePartMesh] = []
    if slug == "sofa":
        low_m = y_norm < 0.50
        high_m = y_norm >= 0.50
        c_base = _clamp_rgb(np.median(cols[low_m], axis=0)) if np.any(low_m) else med_col
        c_back = _clamp_rgb(np.median(cols[high_m], axis=0)) if np.any(high_m) else _shade_rgb(c_base, 0.90)
        c_cush = _shade_rgb(c_base, 1.06)
        c_arm = _shade_rgb(c_base, 0.88)
        c_leg = (72, 52, 36)

        leg_h = min(0.11, sy * 0.14)
        plinth_h = sy * 0.24
        cush_h = sy * 0.17
        arm_h = sy * 0.52
        back_h = sy * 0.62

        # 4 tapered wood legs
        leg_w = 0.055
        for lx in (-sx * 0.42, sx * 0.42):
            for lz in (-sz * 0.44, sz * 0.44):
                parts.append(
                    FurniturePartMesh((lx, -sy * 0.5 + leg_h * 0.5, lz), (leg_w, leg_h, leg_w), c_leg, 0.44, 0.04, "wood")
                )

        # Upholstered plinth base
        plinth_y = -sy * 0.5 + leg_h + plinth_h * 0.5
        parts.append(
            FurniturePartMesh((0.0, plinth_y, 0.0), (sx * 0.94, plinth_h, sz * 0.96), c_base, 0.88, 0.02, "fabric")
        )

        # Determine sofa long axis & backrest side from upper-point centroid
        along_z = sz >= sx
        hx = float(np.median(rel[high_m, 0])) if np.any(high_m) else -sx * 0.30
        hz = float(np.median(rel[high_m, 2])) if np.any(high_m) else -sz * 0.30
        back_sign_x = -1.0 if hx <= 0.0 else 1.0
        back_sign_z = -1.0 if hz <= 0.0 else 1.0

        cush_y = -sy * 0.5 + leg_h + plinth_h + cush_h * 0.5
        back_y = -sy * 0.5 + leg_h + plinth_h * 0.65 + back_h * 0.5
        arm_y = -sy * 0.5 + leg_h + arm_h * 0.5

        if along_z:
            arm_t = min(0.18, sz * 0.10)
            inner_z = max(0.30, sz * 0.96 - 2.0 * arm_t)
            back_t = min(0.24, sx * 0.26)
            seat_x = sx * 0.94 - back_t
            seat_ox = -back_sign_x * (back_t * 0.45)
            # Armrests (left & right ends along Z)
            for sgn in (-1.0, 1.0):
                parts.append(
                    FurniturePartMesh(
                        (0.0, arm_y, sgn * (sz * 0.48 - arm_t * 0.5)),
                        (sx * 0.92, arm_h, arm_t),
                        c_arm,
                        0.90,
                        0.02,
                        "fabric",
                        shape="bevel",
                    )
                )
            # Backrest
            parts.append(
                FurniturePartMesh(
                    (back_sign_x * (sx * 0.47 - back_t * 0.5), back_y, 0.0),
                    (back_t, back_h, sz * 0.96),
                    c_back,
                    0.90,
                    0.02,
                    "fabric",
                    shape="bevel",
                )
            )
            # 3 segmented seat cushions
            seg_z = inner_z / 3.0
            for k in (-1, 0, 1):
                parts.append(
                    FurniturePartMesh(
                        (seat_ox, cush_y, k * seg_z),
                        (seat_x * 0.96, cush_h, seg_z * 0.94),
                        c_cush,
                        0.92,
                        0.01,
                        "fabric",
                        shape="bevel",
                    )
                )
            # 2 contrasting accent throw pillows
            pillow_x = back_sign_x * (sx * 0.47 - back_t - 0.11)
            pillow_y = cush_y + cush_h * 0.5 + 0.14
            parts.append(
                FurniturePartMesh((pillow_x, pillow_y, -inner_z * 0.34), (0.16, 0.30, 0.32), (176, 102, 74), 0.92, 0.01, "fabric", shape="pillow")
            )
            parts.append(
                FurniturePartMesh((pillow_x, pillow_y, inner_z * 0.34), (0.16, 0.30, 0.32), (124, 146, 128), 0.92, 0.01, "fabric", shape="pillow")
            )
        else:
            arm_t = min(0.18, sx * 0.10)
            inner_x = max(0.30, sx * 0.96 - 2.0 * arm_t)
            back_t = min(0.24, sz * 0.26)
            seat_z = sz * 0.94 - back_t
            seat_oz = -back_sign_z * (back_t * 0.45)
            for sgn in (-1.0, 1.0):
                parts.append(
                    FurniturePartMesh(
                        (sgn * (sx * 0.48 - arm_t * 0.5), arm_y, 0.0),
                        (arm_t, arm_h, sz * 0.92),
                        c_arm,
                        0.90,
                        0.02,
                        "fabric",
                        shape="bevel",
                    )
                )
            parts.append(
                FurniturePartMesh(
                    (0.0, back_y, back_sign_z * (sz * 0.47 - back_t * 0.5)),
                    (sx * 0.96, back_h, back_t),
                    c_back,
                    0.90,
                    0.02,
                    "fabric",
                    shape="bevel",
                )
            )
            seg_x = inner_x / 3.0
            for k in (-1, 0, 1):
                parts.append(
                    FurniturePartMesh(
                        (k * seg_x, cush_y, seat_oz),
                        (seg_x * 0.94, cush_h, seat_z * 0.96),
                        c_cush,
                        0.92,
                        0.01,
                        "fabric",
                        shape="bevel",
                    )
                )
            pillow_z = back_sign_z * (sz * 0.47 - back_t - 0.11)
            pillow_y = cush_y + cush_h * 0.5 + 0.14
            parts.append(
                FurniturePartMesh((-inner_x * 0.34, pillow_y, pillow_z), (0.32, 0.30, 0.16), (176, 102, 74), 0.92, 0.01, "fabric", shape="pillow")
            )
            parts.append(
                FurniturePartMesh((inner_x * 0.34, pillow_y, pillow_z), (0.32, 0.30, 0.16), (124, 146, 128), 0.92, 0.01, "fabric", shape="pillow")
            )

    elif slug == "armchair":
        # Recognizable lounge armchair: 4 wooden legs, upholstered seat + cushion, arms, tall backrest, lumbar pillow
        c_uphol = med_col
        c_cush = _shade_rgb(med_col, 1.12)
        c_wood = (84, 60, 42)
        leg_h = min(0.18, sy * 0.22)
        seat_h = sy * 0.20
        cush_h = sy * 0.15
        arm_h = sy * 0.44
        back_h = sy * 0.58

        for lx in (-sx * 0.38, sx * 0.38):
            for lz in (-sz * 0.38, sz * 0.38):
                parts.append(
                    FurniturePartMesh((lx, -sy * 0.5 + leg_h * 0.5, lz), (0.05, leg_h, 0.05), c_wood, 0.44, 0.04, "wood")
                )
        seat_y = -sy * 0.5 + leg_h + seat_h * 0.5
        cush_y = -sy * 0.5 + leg_h + seat_h + cush_h * 0.5
        parts.append(
            FurniturePartMesh((0.0, seat_y, 0.0), (sx * 0.86, seat_h, sz * 0.84), c_uphol, 0.88, 0.02, "fabric")
        )
        parts.append(
            FurniturePartMesh((0.0, cush_y, sz * 0.04), (sx * 0.72, cush_h, sz * 0.68), c_cush, 0.92, 0.01, "fabric", shape="bevel")
        )
        # Left & right sculpted arms
        arm_w = min(0.11, sx * 0.15)
        arm_y = -sy * 0.5 + leg_h + arm_h * 0.5
        for sgn in (-1.0, 1.0):
            parts.append(
                FurniturePartMesh((sgn * (sx * 0.43 - arm_w * 0.5), arm_y, 0.0), (arm_w, arm_h, sz * 0.84), c_wood, 0.46, 0.04, "wood")
            )
        # Backrest oriented toward upper-point centroid
        high_m = y_norm >= 0.55
        hz = float(np.median(rel[high_m, 2])) if np.any(high_m) else -sz * 0.30
        bz_sgn = -1.0 if hz <= 0.0 else 1.0
        back_t = min(0.17, sz * 0.24)
        back_y = -sy * 0.5 + leg_h + seat_h * 0.5 + back_h * 0.5
        parts.append(
            FurniturePartMesh((0.0, back_y, bz_sgn * (sz * 0.42 - back_t * 0.5)), (sx * 0.84, back_h, back_t), c_uphol, 0.90, 0.02, "fabric", shape="bevel")
        )
        # Small cream lumbar accent pillow
        parts.append(
            FurniturePartMesh(
                (0.0, cush_y + cush_h * 0.5 + 0.10, bz_sgn * (sz * 0.42 - back_t - 0.07)),
                (sx * 0.54, 0.20, 0.12),
                (224, 218, 206),
                0.92,
                0.01,
                "fabric",
                shape="pillow",
            )
        )

    elif slug in ("coffee_table", "dining_table"):
        top_m = y_norm >= 0.72
        leg_m = y_norm < 0.72
        c_top = _clamp_rgb(np.median(cols[top_m], axis=0)) if np.any(top_m) else med_col
        c_leg = _clamp_rgb(np.median(cols[leg_m], axis=0)) if np.any(leg_m) else (64, 52, 42)
        top_t = min(0.065, sy * 0.16)
        apron_t = min(0.06, sy * 0.12)
        # Overhanging beveled tabletop
        parts.append(
            FurniturePartMesh((0.0, sy * 0.5 - top_t * 0.5, 0.0), (sx, top_t, sz), c_top, 0.46, 0.04, "wood", shape="bevel")
        )
        # Recessed under-apron frame
        parts.append(
            FurniturePartMesh(
                (0.0, sy * 0.5 - top_t - apron_t * 0.5, 0.0),
                (sx * 0.84, apron_t, sz * 0.84),
                _shade_rgb(c_top, 0.82),
                0.50,
                0.04,
                "wood",
            )
        )
        # 4 inset legs
        leg_h = max(0.10, sy - top_t)
        leg_w = min(0.065, min(sx, sz) * 0.11)
        leg_mat = "metal" if slug == "dining_table" and max(c_leg) < 95 else "wood"
        for lx in (-sx * 0.40, sx * 0.40):
            for lz in (-sz * 0.40, sz * 0.40):
                parts.append(
                    FurniturePartMesh((lx, -sy * 0.5 + leg_h * 0.5, lz), (leg_w, leg_h, leg_w), c_leg, 0.34 if leg_mat == "metal" else 0.48, 0.82 if leg_mat == "metal" else 0.04, leg_mat)
                )
        # Lower magazine shelf on coffee table
        if slug == "coffee_table" and sy >= 0.32:
            parts.append(
                FurniturePartMesh((0.0, -sy * 0.5 + leg_h * 0.28, 0.0), (sx * 0.78, 0.032, sz * 0.80), c_top, 0.48, 0.04, "wood")
            )

    elif slug in ("island", "cabinet"):
        top_m = y_norm >= 0.84
        body_m = y_norm < 0.84
        c_top = _clamp_rgb(np.median(cols[top_m], axis=0)) if np.any(top_m) else (232, 230, 226)
        c_body = _clamp_rgb(np.median(cols[body_m], axis=0)) if np.any(body_m) else med_col
        c_panel = _shade_rgb(c_body, 0.90)
        c_toe = _shade_rgb(c_body, 0.58)
        c_pull = (194, 162, 92)

        top_t = min(0.065, sy * 0.10)
        toe_h = min(0.09, sy * 0.11)
        body_h = max(0.20, sy - top_t - toe_h)

        # Recessed dark toe-kick plinth
        parts.append(
            FurniturePartMesh((0.0, -sy * 0.5 + toe_h * 0.5, 0.0), (sx * 0.86, toe_h, sz * 0.90), c_toe, 0.64, 0.04, "lacquer")
        )
        # Main cabinetry carcass
        body_y = -sy * 0.5 + toe_h + body_h * 0.5
        parts.append(
            FurniturePartMesh((0.0, body_y, 0.0), (sx * 0.93, body_h, sz * 0.95), c_body, 0.58, 0.03, "lacquer")
        )
        # Overhanging veined Carrara marble countertop
        parts.append(
            FurniturePartMesh((0.0, sy * 0.5 - top_t * 0.5, 0.0), (sx, top_t, sz), c_top, 0.25, 0.04, "marble", shape="bevel")
        )
        # Shaker door panel reliefs + brushed brass pulls along the long front faces
        along_z = sz >= sx
        n_doors = max(2, min(4, int(round(max(sx, sz) / 0.72))))
        if along_z:
            door_w = (sz * 0.92) / n_doors
            for di in range(n_doors):
                dz = -sz * 0.46 + (di + 0.5) * door_w
                for sgn in (-1.0, 1.0):
                    parts.append(
                        FurniturePartMesh(
                            (sgn * (sx * 0.47), body_y, dz),
                            (0.022, body_h * 0.82, door_w * 0.86),
                            c_panel,
                            0.60,
                            0.03,
                            "lacquer",
                        )
                    )
                    parts.append(
                        FurniturePartMesh(
                            (sgn * (sx * 0.488), body_y + body_h * 0.22, dz),
                            (0.024, 0.025, min(0.18, door_w * 0.35)),
                            c_pull,
                            0.28,
                            0.85,
                            "metal",
                        )
                    )
        else:
            door_w = (sx * 0.92) / n_doors
            for di in range(n_doors):
                dx = -sx * 0.46 + (di + 0.5) * door_w
                for sgn in (-1.0, 1.0):
                    parts.append(
                        FurniturePartMesh(
                            (dx, body_y, sgn * (sz * 0.47)),
                            (door_w * 0.86, body_h * 0.82, 0.022),
                            c_panel,
                            0.60,
                            0.03,
                            "lacquer",
                        )
                    )
                    parts.append(
                        FurniturePartMesh(
                            (dx, body_y + body_h * 0.22, sgn * (sz * 0.488)),
                            (min(0.18, door_w * 0.35), 0.025, 0.024),
                            c_pull,
                            0.28,
                            0.85,
                            "metal",
                        )
                    )

    elif slug == "bed":
        top_m = (y_norm >= 0.32) & (y_norm < 0.65)
        head_m = y_norm >= 0.65
        base_m = y_norm < 0.32
        c_base = _clamp_rgb(np.median(cols[base_m], axis=0)) if np.any(base_m) else (82, 58, 42)
        c_mat = _clamp_rgb(np.median(cols[top_m], axis=0)) if np.any(top_m) else (228, 224, 216)
        c_head = _clamp_rgb(np.median(cols[head_m], axis=0)) if np.any(head_m) else (112, 108, 102)

        foot_h = 0.09
        frame_h = sy * 0.22
        mat_h = sy * 0.22
        # 4 corner feet
        for lx in (-sx * 0.44, sx * 0.44):
            for lz in (-sz * 0.44, sz * 0.44):
                parts.append(
                    FurniturePartMesh((lx, -sy * 0.5 + foot_h * 0.5, lz), (0.07, foot_h, 0.07), _shade_rgb(c_base, 0.78), 0.48, 0.04, "wood")
                )
        # Wood platform frame
        frame_y = -sy * 0.5 + foot_h + frame_h * 0.5
        parts.append(
            FurniturePartMesh((0.0, frame_y, 0.0), (sx * 0.98, frame_h, sz * 0.98), c_base, 0.46, 0.04, "wood")
        )
        # Mattress
        mat_y = -sy * 0.5 + foot_h + frame_h + mat_h * 0.5
        parts.append(
            FurniturePartMesh((0.0, mat_y, 0.0), (sx * 0.92, mat_h, sz * 0.94), c_mat, 0.90, 0.01, "fabric", shape="bevel")
        )
        # Headboard, folded duvet throw, and 2 plush pillows
        hx = float(np.median(rel[head_m, 0])) if np.any(head_m) else -sx * 0.42
        hz = float(np.median(rel[head_m, 2])) if np.any(head_m) else -sz * 0.42
        if sx >= sz:
            hsgn = -1.0 if hx <= 0.0 else 1.0
            parts.append(
                FurniturePartMesh((hsgn * (sx * 0.46), 0.0, 0.0), (0.14, sy, sz * 0.98), c_head, 0.88, 0.02, "fabric", shape="bevel")
            )
            # Folded sage/linen duvet across foot of bed
            parts.append(
                FurniturePartMesh((-hsgn * sx * 0.20, mat_y + mat_h * 0.5 + 0.03, 0.0), (sx * 0.48, 0.07, sz * 0.96), (138, 152, 136), 0.92, 0.01, "fabric", shape="bevel")
            )
            # Twin pillows near headboard
            px_pil = hsgn * (sx * 0.28)
            for psgn in (-0.25, 0.25):
                parts.append(
                    FurniturePartMesh((px_pil, mat_y + mat_h * 0.5 + 0.08, psgn * sz), (0.42, 0.16, sz * 0.38), (236, 232, 224), 0.92, 0.01, "fabric", shape="pillow")
                )
        else:
            hsgn = -1.0 if hz <= 0.0 else 1.0
            parts.append(
                FurniturePartMesh((0.0, 0.0, hsgn * (sz * 0.46)), (sx * 0.98, sy, 0.14), c_head, 0.88, 0.02, "fabric", shape="bevel")
            )
            parts.append(
                FurniturePartMesh((0.0, mat_y + mat_h * 0.5 + 0.03, -hsgn * sz * 0.20), (sx * 0.96, 0.07, sz * 0.48), (138, 152, 136), 0.92, 0.01, "fabric", shape="bevel")
            )
            pz_pil = hsgn * (sz * 0.28)
            for psgn in (-0.25, 0.25):
                parts.append(
                    FurniturePartMesh((psgn * sx, mat_y + mat_h * 0.5 + 0.08, pz_pil), (sx * 0.38, 0.16, 0.42), (236, 232, 224), 0.92, 0.01, "fabric", shape="pillow")
                )

    elif slug == "wardrobe":
        c_body = med_col
        c_panel = _shade_rgb(med_col, 0.94)
        c_pull = (196, 166, 96)
        toe_h = 0.08
        body_h = max(0.50, sy - toe_h)
        parts.append(FurniturePartMesh((0.0, -sy * 0.5 + toe_h * 0.5, 0.0), (sx * 0.94, toe_h, sz * 0.92), _shade_rgb(c_body, 0.65), 0.62, 0.03, "lacquer"))
        parts.append(FurniturePartMesh((0.0, -sy * 0.5 + toe_h + body_h * 0.5, 0.0), (sx, body_h, sz * 0.96), c_body, 0.58, 0.03, "lacquer"))
        # Tall door reliefs & long brushed-brass pulls
        n_doors = max(2, min(4, int(round(max(sx, sz) / 0.68))))
        if sx >= sz:
            dw = (sx * 0.94) / n_doors
            for di in range(n_doors):
                dx = -sx * 0.47 + (di + 0.5) * dw
                for sgn in (-1.0, 1.0):
                    parts.append(FurniturePartMesh((dx, toe_h * 0.5, sgn * (sz * 0.485)), (dw * 0.90, body_h * 0.94, 0.02), c_panel, 0.60, 0.03, "lacquer"))
                    parts.append(FurniturePartMesh((dx + dw * 0.34, toe_h * 0.5, sgn * (sz * 0.50)), (0.022, body_h * 0.58, 0.022), c_pull, 0.28, 0.86, "metal"))
        else:
            dw = (sz * 0.94) / n_doors
            for di in range(n_doors):
                dz = -sz * 0.47 + (di + 0.5) * dw
                for sgn in (-1.0, 1.0):
                    parts.append(FurniturePartMesh((sgn * (sx * 0.485), toe_h * 0.5, dz), (0.02, body_h * 0.94, dw * 0.90), c_panel, 0.60, 0.03, "lacquer"))
                    parts.append(FurniturePartMesh((sgn * (sx * 0.50), toe_h * 0.5, dz + dw * 0.34), (0.022, body_h * 0.58, 0.022), c_pull, 0.28, 0.86, "metal"))

    elif slug == "console":
        c_body = med_col
        c_door = _shade_rgb(med_col, 1.14)
        c_leg = (182, 152, 86)
        leg_h = min(0.14, sy * 0.22)
        body_h = max(0.20, sy - leg_h)
        for lx in (-sx * 0.38, sx * 0.38):
            for lz in (-sz * 0.42, sz * 0.42):
                parts.append(FurniturePartMesh((lx, -sy * 0.5 + leg_h * 0.5, lz), (0.045, leg_h, 0.045), c_leg, 0.26, 0.82, "metal"))
        body_y = -sy * 0.5 + leg_h + body_h * 0.5
        parts.append(FurniturePartMesh((0.0, body_y, 0.0), (sx, body_h, sz), c_body, 0.40, 0.04, "wood"))
        # Twin front door panels
        if sz >= sx:
            for k in (-0.24, 0.24):
                for sgn in (-1.0, 1.0):
                    parts.append(FurniturePartMesh((sgn * (sx * 0.505), body_y, k * sz), (0.018, body_h * 0.78, sz * 0.42), c_door, 0.42, 0.04, "wood"))
        else:
            for k in (-0.24, 0.24):
                for sgn in (-1.0, 1.0):
                    parts.append(FurniturePartMesh((k * sx, body_y, sgn * (sz * 0.505)), (sx * 0.42, body_h * 0.78, 0.018), c_door, 0.42, 0.04, "wood"))

    elif slug == "nightstand":
        c_wood = med_col
        c_pull = (194, 162, 92)
        leg_h = min(0.14, sy * 0.22)
        body_h = max(0.20, sy * 0.52)
        for lx in (-sx * 0.38, sx * 0.38):
            for lz in (-sz * 0.38, sz * 0.38):
                parts.append(FurniturePartMesh((lx, -sy * 0.5 + leg_h * 0.5, lz), (0.04, leg_h, 0.04), _shade_rgb(c_wood, 0.82), 0.44, 0.04, "wood"))
        body_y = -sy * 0.5 + leg_h + body_h * 0.5
        parts.append(FurniturePartMesh((0.0, body_y, 0.0), (sx * 0.94, body_h, sz * 0.94), c_wood, 0.42, 0.04, "wood"))
        parts.append(FurniturePartMesh((0.0, body_y + body_h * 0.5 + 0.015, 0.0), (sx, 0.032, sz), _shade_rgb(c_wood, 1.06), 0.38, 0.04, "wood"))
        parts.append(FurniturePartMesh((sx * 0.48, body_y + body_h * 0.14, 0.0), (0.022, 0.025, sz * 0.30), c_pull, 0.24, 0.85, "metal"))

    elif slug == "appliance":
        c_steel = (198, 202, 206) if max(med_col) < 160 else med_col
        c_handle = (74, 78, 82)
        parts.append(FurniturePartMesh((0.0, 0.0, 0.0), (sx, sy, sz * 0.96), c_steel, 0.26, 0.82, "metal"))
        # French-door handles on front face
        for sgn in (-1.0, 1.0):
            parts.append(FurniturePartMesh((sgn * sx * 0.12, sy * 0.10, sz * 0.49), (0.032, sy * 0.34, 0.035), c_handle, 0.28, 0.85, "metal"))
    else:
        parts.append(FurniturePartMesh((0.0, 0.0, 0.0), (sx, sy, sz), med_col, 0.56, 0.06, "wood"))

    return parts


def _detect_furniture_clusters(
    cloud: FusedPointCloud,
    floor_poly: Sequence[tuple[float, float]],
    walls: Sequence[WallGeometry],
    ceiling_height_m: float,
    is_rgbd: bool,
    sfm_registered_frames: int | None = None,
    total_frames: int | None = None,
    mean_plane_residual_cm: float | None = None,
) -> list[FurnitureGeometry]:
    """Cluster elevated interior points above Y = 0.05 m into semantic furniture objects."""
    if not is_rgbd:
        if sfm_registered_frames is not None and total_frames is not None and total_frames > 0:
            if float(sfm_registered_frames) / float(total_frames) < 0.85:
                return []
        if mean_plane_residual_cm is not None and float(mean_plane_residual_cm) >= 1.2:
            return []
    min_cloud_pts = 300 if is_rgbd else 800
    if cloud.points.shape[0] < min_cloud_pts:
        return []

    pts = cloud.points
    cols = cloud.colors
    # Strictly inside height band above floor & below ceiling
    h_lo = 0.06 if is_rgbd else 0.14
    h_hi = ceiling_height_m - (0.12 if is_rgbd else 0.30)
    h_mask = (pts[:, 1] >= h_lo) & (pts[:, 1] <= h_hi)
    pts_h = pts[h_mask]
    cols_h = cols[h_mask]
    if pts_h.shape[0] < 100:
        return []

    # Exclude wall face points themselves (wider margin in noisy rgb_only mode)
    wd = _distance_to_walls_xz(pts_h[:, [0, 2]], walls)
    wall_margin = 0.065 if is_rgbd else 0.28
    int_mask = wd >= wall_margin
    # Also ensure strictly inside floor polygon
    inside = np.array([_point_in_poly_xz_single(float(p[0]), float(p[2]), floor_poly) for p in pts_h[int_mask]], dtype=bool)
    f_pts = pts_h[int_mask][inside]
    f_cols = cols_h[int_mask][inside]
    f_wd = wd[int_mask][inside]
    if f_pts.shape[0] < 60:
        return []

    # Build 2D occupancy grid in XZ (0.055 m cell without closing keeps 14-15 cm gaps separated)
    xs = [p[0] for p in floor_poly]
    zs = [p[1] for p in floor_poly]
    x0, x1 = min(xs), max(xs)
    z0, z1 = min(zs), max(zs)
    cell = 0.055 if is_rgbd else 0.09
    gw = max(8, int(math.ceil((x1 - x0) / cell)))
    gh = max(8, int(math.ceil((z1 - z0) / cell)))
    counts = np.zeros((gh, gw), dtype=np.int32)
    ix = np.clip(((f_pts[:, 0] - x0) / cell).astype(np.int32), 0, gw - 1)
    iz = np.clip(((f_pts[:, 2] - z0) / cell).astype(np.int32), 0, gh - 1)
    np.add.at(counts, (iz, ix), 1)

    # Filter sparse single-point spray; fill interior holes without bridging adjacent furniture
    occ = counts >= (2 if is_rgbd else 5)
    occ = ndimage.binary_fill_holes(occ)
    labeled, n_comp = ndimage.label(occ)
    if n_comp == 0:
        return []

    point_labels = labeled[iz, ix]
    results: list[FurnitureGeometry] = []
    clusters: list[tuple[float, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]] = []
    min_cluster_pts = 45 if is_rgbd else 160
    min_dim = 0.22 if is_rgbd else 0.35
    for cid in range(1, n_comp + 1):
        cm = point_labels == cid
        cnt = int(np.count_nonzero(cm))
        if cnt < min_cluster_pts:
            continue
        c_pts = f_pts[cm]
        c_cols = f_cols[cm]
        p_min = np.percentile(c_pts, 1.5, axis=0)
        p_max = np.percentile(c_pts, 98.5, axis=0)
        dims = p_max - p_min
        min_wd = float(np.min(f_wd[cm]))
        # Handle single-sided tall front-face clusters (e.g. flush floor-to-ceiling wardrobes)
        is_thin_flush = (
            is_rgbd
            and min(float(dims[0]), float(dims[2])) < 0.22
            and max(float(dims[0]), float(dims[2])) >= 0.90
            and float(dims[1]) >= 1.40
            and 0.20 <= min_wd <= 0.85
        )
        if not is_thin_flush:
            if dims[0] < min_dim or dims[2] < min_dim or dims[1] < min_dim:
                continue
            if dims[0] * dims[2] < (0.08 if is_rgbd else 0.22):
                continue
        else:
            # Extend flat front face back toward nearest wall so OBB represents actual cabinet volume
            cx_est = 0.5 * float(p_min[0] + p_max[0])
            cz_est = 0.5 * float(p_min[2] + p_max[2])
            best_w = None
            best_d = 1e9
            for w in walls:
                d_w = abs((cx_est - w.start_xz[0]) * w.inward_normal[0] + (cz_est - w.start_xz[1]) * w.inward_normal[2])
                if d_w < best_d:
                    best_d = d_w
                    best_w = w
            if best_w is not None and 0.20 <= best_d <= 0.85:
                nx_w, _, nz_w = best_w.inward_normal
                if abs(nz_w) > abs(nx_w):
                    if nz_w > 0:
                        p_min[2] = p_min[2] - best_d
                    else:
                        p_max[2] = p_max[2] + best_d
                else:
                    if nx_w > 0:
                        p_min[0] = p_min[0] - best_d
                    else:
                        p_max[0] = p_max[0] + best_d
                dims = p_max - p_min
                min_wd = 0.05
            else:
                continue
        # Reject implausibly huge clusters (>42% of actual floor area) and tall/narrow noisy wall slivers
        raw_min_y_c = float(np.min(c_pts[:, 1]))
        anchor_min_y = 0.0 if (float(p_min[1]) <= 0.50 or raw_min_y_c <= 0.22) else float(p_min[1])
        eff_sy = max(0.20, float(p_max[1]) - anchor_min_y)
        room_floor_area = max(abs(_signed_polygon_area_xz(floor_poly)), 1.0)
        footprint = float(dims[0] * dims[2])
        min_horiz = min(float(dims[0]), float(dims[2]))
        max_horiz = max(float(dims[0]), float(dims[2]))
        vol = float(dims[0] * eff_sy * dims[2])
        if footprint > 0.42 * room_floor_area:
            continue
        if not is_rgbd and eff_sy > 0.85 * ceiling_height_m and (
            footprint > 0.16 * room_floor_area or max_horiz > 0.70 * max(x1 - x0, z1 - z0)
        ):
            continue
        cx_c = 0.5 * float(p_min[0] + p_max[0])
        cz_c = 0.5 * float(p_min[2] + p_max[2])
        min_corner_dist = min(math.hypot(cx_c - px, cz_c - pz) for px, pz in floor_poly) if floor_poly else 99.0
        pt_density = float(cnt) / max(vol, 0.05)
        if (
            (min_horiz < 0.50 and max_horiz < 0.90 and eff_sy > 1.80)
            or (eff_sy > 0.78 * ceiling_height_m and footprint < 0.30)
        ) and (min_wd < 0.35 or min_corner_dist < 0.75 or pt_density < 6000.0 or footprint < 0.30):
            continue
        clusters.append((vol, c_pts, c_cols, min_wd, p_min.copy(), p_max.copy()))

    # Keep up to 10 largest meaningful furniture clusters (4 max in rgb_only)
    clusters.sort(key=lambda item: item[0], reverse=True)
    max_items = 10 if is_rgbd else 4
    for idx, (_, c_pts, c_cols, min_wd, p_min, p_max) in enumerate(clusters[:max_items]):
        # Anchor floor-standing furniture cleanly to Y=0.0 (tabletops/beds/nightstands have sparse low leg points)
        raw_min_y = float(np.min(c_pts[:, 1]))
        min_y = 0.0 if (float(p_min[1]) <= 0.50 or raw_min_y <= 0.22) else float(p_min[1])
        max_y = float(p_max[1])
        sx = max(0.20, float(p_max[0] - p_min[0]))
        sy = max(0.20, max_y - min_y)
        sz = max(0.20, float(p_max[2] - p_min[2]))
        cx = 0.5 * float(p_min[0] + p_max[0])
        cy = min_y + sy * 0.5
        cz = 0.5 * float(p_min[2] + p_max[2])

        total_c_pts = max(int(c_pts.shape[0]), 1)
        low_ratio = float(np.count_nonzero(c_pts[:, 1] < 0.45)) / total_c_pts
        top_ratio = float(np.count_nonzero(c_pts[:, 1] >= max_y - 0.12)) / total_c_pts
        slug, label, category = _classify_furniture(
            (sx, sy, sz), min_wd, min_y, low_ratio=low_ratio, top_ratio=top_ratio
        )
        obj_id = f"furniture_{slug}_{idx}"
        med_col = tuple(int(np.clip(c, 25, 245)) for c in np.median(c_cols, axis=0))
        parts = _build_multipart_furniture(c_pts, c_cols, (cx, cy, cz), (sx, sy, sz), slug)
        conf = float(np.clip((0.72 if is_rgbd else 0.56) + min(c_pts.shape[0] / 3500.0, 0.25), 0.55, 0.97))

        results.append(
            FurnitureGeometry(
                object_id=obj_id,
                label=label,
                category=category,
                center_xyz=(round(cx, 3), round(cy, 3), round(cz, 3)),
                dimensions_xyz=(round(sx, 3), round(sy, 3), round(sz, 3)),
                yaw_rad=0.0,
                confidence=round(conf, 3),
                dominant_color_rgb=med_col,
                parts=parts,
            )
        )

    return results


def build_walls_from_polygon(
    floor_poly: Sequence[tuple[float, float]],
    ceiling_height_m: float,
) -> list[WallGeometry]:
    """Construct WallGeometry list with exact lengths, areas, tangents, and inward normals."""
    walls: list[WallGeometry] = []
    n = len(floor_poly)
    for i in range(n):
        x1, z1 = floor_poly[i]
        x2, z2 = floor_poly[(i + 1) % n]
        dx = x2 - x1
        dz = z2 - z1
        wlen = math.hypot(dx, dz)
        if wlen < 1e-4:
            continue
        tx, tz = dx / wlen, dz / wlen
        nx, nz = -tz, tx
        # Determine compass label from inward normal direction
        if abs(nx) > abs(nz):
            compass = "West" if nx > 0 else "East"
        else:
            compass = "North" if nz > 0 else "South"
        walls.append(
            WallGeometry(
                wall_id=f"wall_{i}",
                index=i,
                label=f"{compass} Wall {i}",
                start_xz=(round(x1, 4), round(z1, 4)),
                end_xz=(round(x2, 4), round(z2, 4)),
                length_m=round(wlen, 4),
                height_m=round(ceiling_height_m, 4),
                area_m2=round(wlen * ceiling_height_m, 4),
                inward_normal=(round(nx, 6), 0.0, round(nz, 6)),
                tangent=(round(tx, 6), 0.0, round(tz, 6)),
                surface_material="painted_plaster",
            )
        )
    return walls


def extract_room_architecture(
    cloud: FusedPointCloud,
    frames: Sequence[LoadedFrame],
    is_rgbd: bool,
    seed: int = 42,
    sfm_registered_frames: int | None = None,
) -> tuple[list[tuple[float, float]], float, list[WallGeometry], list[OpeningGeometry], list[FurnitureGeometry], float]:
    """Extract normalized room shell (floor Y=0, centered XZ), openings, and furniture.

    Modifies `cloud` points/normals and `frames` pose_c2w in-place to align with the
    locked canonical room frame (right-handed Y-up meters, floor at Y=0.0, centered XZ).
    """
    rng = np.random.default_rng(seed)
    pts = cloud.points.astype(np.float64)
    nrms = cloud.normals.astype(np.float64)

    # 1. Fit floor and ceiling planes
    floor_y, floor_res = _fit_horizontal_plane_ransac(pts, nrms, is_floor=True, rng=rng)
    ceil_y, ceil_res = _fit_horizontal_plane_ransac(pts, nrms, is_floor=False, rng=rng)
    ceiling_height_m = float(ceil_y - floor_y)
    if not math.isfinite(ceiling_height_m) or ceiling_height_m < 2.0 or ceiling_height_m > 4.5:
        ceiling_height_m = 2.70 if not is_rgbd else float(np.clip(ceiling_height_m, 2.1, 4.2))
        ceil_y = floor_y + ceiling_height_m

    # Shift vertically so floor lies strictly at Y = 0.0
    pts[:, 1] -= floor_y
    for f in frames:
        f.pose_c2w[1, 3] -= floor_y

    # 2. Extract vertical wall points & dominant Manhattan yaw
    vert_mask = (np.abs(nrms[:, 1]) < 0.22) & (pts[:, 1] >= 0.22) & (pts[:, 1] <= ceiling_height_m - 0.18)
    wall_pts_xz = pts[vert_mask][:, [0, 2]] if np.count_nonzero(vert_mask) >= 40 else pts[:, [0, 2]]
    wall_nrm_xz = nrms[vert_mask][:, [0, 2]] if np.count_nonzero(vert_mask) >= 40 else np.zeros_like(wall_pts_xz)
    n_len = np.linalg.norm(wall_nrm_xz, axis=1, keepdims=True)
    good_n = n_len[:, 0] > 1e-4
    if np.any(good_n):
        wall_nrm_xz[good_n] /= n_len[good_n]

    yaw = _estimate_dominant_yaw(wall_nrm_xz[good_n]) if np.any(good_n) else 0.0
    if abs(yaw) > 1e-5:
        c_y = math.cos(-yaw)
        s_y = math.sin(-yaw)
        rot_y = np.array([[c_y, 0.0, s_y], [0.0, 1.0, 0.0], [-s_y, 0.0, c_y]], dtype=np.float64)
        pts = pts @ rot_y.T
        nrms = nrms @ rot_y.T
        for f in frames:
            f.pose_c2w[0:3, 0:3] = rot_y @ f.pose_c2w[0:3, 0:3]
            f.pose_c2w[0:3, 3] = rot_y @ f.pose_c2w[0:3, 3]
        wall_pts_xz = pts[vert_mask][:, [0, 2]] if np.count_nonzero(vert_mask) >= 40 else pts[:, [0, 2]]
        wall_nrm_xz = nrms[vert_mask][:, [0, 2]] if np.count_nonzero(vert_mask) >= 40 else np.zeros_like(wall_pts_xz)

    # 3. Extract rectilinear polygon (4-vertex rectangle or 6-vertex L-shape)
    raw_poly, wall_res = _extract_rectilinear_polygon(pts[:, [0, 2]], wall_pts_xz, wall_nrm_xz, is_rgbd=is_rgbd)

    # 4. Center room bounding box strictly on (X = 0.0, Z = 0.0)
    xs = [p[0] for p in raw_poly]
    zs = [p[1] for p in raw_poly]
    cx_shift = 0.5 * (min(xs) + max(xs))
    cz_shift = 0.5 * (min(zs) + max(zs))

    pts[:, 0] -= cx_shift
    pts[:, 2] -= cz_shift
    for f in frames:
        f.pose_c2w[0, 3] -= cx_shift
        f.pose_c2w[2, 3] -= cz_shift

    floor_poly = [(round(x - cx_shift, 4), round(z - cz_shift, 4)) for x, z in raw_poly]
    floor_poly = ensure_inward_winding(floor_poly)

    # Keep rgb_only camera centers inside the fitted room interior so every wall projects cleanly
    if not is_rgbd and floor_poly:
        fxs = [p[0] for p in floor_poly]
        fzs = [p[1] for p in floor_poly]
        x_lo, x_hi = min(fxs) + 0.18, max(fxs) - 0.18
        z_lo, z_hi = min(fzs) + 0.18, max(fzs) - 0.18
        if x_lo < x_hi and z_lo < z_hi:
            for f in frames:
                f.pose_c2w[0, 3] = float(np.clip(f.pose_c2w[0, 3], x_lo, x_hi))
                f.pose_c2w[1, 3] = float(np.clip(f.pose_c2w[1, 3], 0.45, max(0.85, ceiling_height_m - 0.35)))
                f.pose_c2w[2, 3] = float(np.clip(f.pose_c2w[2, 3], z_lo, z_hi))

    # Commit transformed cloud coordinates
    cloud.points = pts.astype(np.float32)
    cloud.normals = nrms.astype(np.float32)

    walls = build_walls_from_polygon(floor_poly, ceiling_height_m)
    openings = _detect_openings_on_walls(
        walls, frames, ceiling_height_m, is_rgbd=is_rgbd, sfm_registered_frames=sfm_registered_frames
    )
    mean_residual_cm = round(float((floor_res + ceil_res + wall_res) / 3.0 * 100.0), 3)
    furniture = _detect_furniture_clusters(
        cloud,
        floor_poly,
        walls,
        ceiling_height_m,
        is_rgbd=is_rgbd,
        sfm_registered_frames=sfm_registered_frames,
        total_frames=len(frames),
        mean_plane_residual_cm=mean_residual_cm,
    )

    return floor_poly, round(ceiling_height_m, 4), walls, openings, furniture, mean_residual_cm
