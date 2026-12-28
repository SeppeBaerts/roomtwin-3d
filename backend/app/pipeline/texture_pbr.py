"""Multi-view projective UV texture baking, PBR map synthesis, and light portal estimation.

For every architectural surface (floor, ceiling, wall_0..N):
1. Projects every texel in 3D world space back into all capture camera views using
   K * T_wc * P_world (OpenGL +X right, +Y up, -Z forward convention).
2. Validates depth-buffer visibility (occlusion rejection) and grazing angle cosine.
3. Blends views smoothly with cosine-power weighting and inpaints any occluded holes
   via OpenCV Telea inpainting.
4. Synthesizes real tangent-space normal maps (Scharr gradients), glTF 2.0 metallicRoughness
   maps (green=roughness, blue=metallic), and baked corner/contact ambient occlusion maps.
5. Estimates daylight window LightPortal entries conforming to contracts/measurements.schema.json.
"""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np
from scipy import ndimage

from app.pipeline.types import (
    FurnitureGeometry,
    LightPortal,
    LoadedFrame,
    OpeningGeometry,
    PBRMaterialMaps,
    WallGeometry,
)


def _inpaint_holes(
    rgb: np.ndarray,
    valid_mask: np.ndarray,
    fallback_color: tuple[int, int, int],
    is_floor: bool = False,
    is_rgbd: bool = True,
) -> np.ndarray:
    """Fill unobserved texels cleanly using glare-trimmed interior floor medians and subtle organic variation."""
    if np.all(valid_mask):
        return rgb
    if not np.any(valid_mask):
        out = np.empty_like(rgb)
        out[..., 0] = fallback_color[0]
        out[..., 1] = fallback_color[1]
        out[..., 2] = fallback_color[2]
        return out

    if is_floor:
        h, w = valid_mask.shape
        # Prefer interior observed floor pixels (exclude 2% wall/window border margin when sufficiently populated)
        by = max(1, int(h * 0.02))
        bx = max(1, int(w * 0.02))
        interior_mask = valid_mask.copy()
        if h > 2 * by and w > 2 * bx:
            interior_mask[:by, :] = False
            interior_mask[h - by :, :] = False
            interior_mask[:, :bx] = False
            interior_mask[:, w - bx :] = False
        tone_mask = interior_mask if int(np.count_nonzero(interior_mask)) >= 64 else valid_mask

        valid_px = rgb[tone_mask].astype(np.float32)
        lum_all = 0.299 * valid_px[:, 0] + 0.587 * valid_px[:, 1] + 0.114 * valid_px[:, 2]
        # Strictly exclude top 15% brightest specular/window glare pixels and bottom 15% deepest shadows
        p15, p85 = float(np.percentile(lum_all, 15)), float(np.percentile(lum_all, 85))
        mid = valid_px[(lum_all >= p15) & (lum_all <= p85)]
        global_tone = np.median(mid if mid.size > 0 else valid_px, axis=0).astype(np.float32)
        global_lum = float(0.299 * global_tone[0] + 0.587 * global_tone[1] + 0.114 * global_tone[2])
        if (not is_rgbd) and global_lum > 215.0:
            global_tone = np.asarray(fallback_color, dtype=np.float32)
            global_lum = float(0.299 * global_tone[0] + 0.587 * global_tone[1] + 0.114 * global_tone[2])

        hole_bool = ~valid_mask
        labeled, n_holes = ndimage.label(hole_bool)
        slices = ndimage.find_objects(labeled)
        local_tone_map = np.broadcast_to(global_tone[None, None, :], (h, w, 3)).copy()
        large_hole_mask = np.zeros((h, w), dtype=bool)
        small_rgbd_hole_mask = np.zeros((h, w), dtype=bool)
        ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        pad = 14
        total_px = max(float(h * w), 1.0)

        for cid in range(1, n_holes + 1):
            sl = slices[cid - 1]
            if sl is None:
                continue
            y0 = max(0, sl[0].start - pad)
            y1 = min(h, sl[0].stop + pad)
            x0 = max(0, sl[1].start - pad)
            x1 = min(w, sl[1].stop + pad)
            sub_hole = (labeled[y0:y1, x0:x1] == cid).astype(np.uint8)
            hole_area_frac = float(np.count_nonzero(sub_hole)) / total_px
            is_large_hole = hole_area_frac >= 0.04
            is_small_rgbd = is_rgbd and hole_area_frac < 0.12
            if is_small_rgbd:
                small_rgbd_hole_mask[y0:y1, x0:x1] |= sub_hole > 0
            elif hole_area_frac >= 0.02:
                large_hole_mask[y0:y1, x0:x1] |= sub_hole > 0

            sub_valid = valid_mask[y0:y1, x0:x1]
            dilated = cv2.dilate(sub_hole, ring_kernel, iterations=1) > 0
            ring = dilated & sub_valid
            if np.count_nonzero(ring) >= 8:
                ring_px = rgb[y0:y1, x0:x1][ring].astype(np.float32)
                ring_lum = 0.299 * ring_px[:, 0] + 0.587 * ring_px[:, 1] + 0.114 * ring_px[:, 2]
                # Exclude darkest 20% contact shadows AND top 15% brightest glare/window border bleed
                lo_cut = float(np.percentile(ring_lum, 20))
                hi_cut = float(np.percentile(ring_lum, 85))
                trimmed = ring_px[(ring_lum >= lo_cut) & (ring_lum <= hi_cut)]
                hole_tone = np.median(trimmed if trimmed.size > 0 else ring_px, axis=0).astype(np.float32)
                hole_lum = float(0.299 * hole_tone[0] + 0.587 * hole_tone[1] + 0.114 * hole_tone[2])
                if not is_rgbd:
                    if is_large_hole:
                        if hole_lum > min(215.0, global_lum + 18.0) or hole_lum > 220.0:
                            hole_tone = global_tone
                        else:
                            hole_tone = 0.75 * global_tone + 0.25 * hole_tone
                    elif hole_lum > max(global_lum + 34.0, 220.0):
                        hole_tone = global_tone
            else:
                hole_tone = global_tone
            local_tone_map[y0:y1, x0:x1][sub_hole > 0] = hole_tone

        # Subtle organic variation only inside large non-RGB-D or huge (>=12%) unobserved floor regions
        if np.any(large_hole_mask):
            rng = np.random.default_rng(7919)
            gh_c, gw_c = max(8, h // 32), max(8, w // 32)
            coarse = cv2.resize(
                rng.normal(0.0, 1.0, (gh_c, gw_c)).astype(np.float32),
                (w, h),
                interpolation=cv2.INTER_CUBIC,
            )
            gh_g, gw_g = max(12, h // 6), max(8, w // 48)
            grain = cv2.resize(
                rng.normal(0.0, 1.0, (gh_g, gw_g)).astype(np.float32),
                (w, h),
                interpolation=cv2.INTER_LINEAR,
            )
            var_field = np.clip(0.55 * coarse + 0.45 * grain, -2.0, 2.0) * 5.0
            local_tone_map[large_hole_mask] = np.clip(
                local_tone_map[large_hole_mask] + var_field[large_hole_mask, None],
                0.0,
                255.0,
            )

        hole_mask = hole_bool.astype(np.uint8)
        dist = cv2.distanceTransform(hole_mask, cv2.DIST_L2, 3)
        filled = rgb.copy().astype(np.float32)
        filled[hole_bool] = local_tone_map[hole_bool]

        # For small/medium RGB-D occluded floor footprints (< 12% area), run Telea directly from
        # observed borders so travertine tile grout and rug tone continue seamlessly without flat patches
        if np.any(small_rgbd_hole_mask):
            small_u8 = small_rgbd_hole_mask.astype(np.uint8) * 255
            src_bgr = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            telea_rgb = cv2.cvtColor(
                cv2.inpaint(src_bgr, small_u8, inpaintRadius=5, flags=cv2.INPAINT_TELEA),
                cv2.COLOR_BGR2RGB,
            ).astype(np.float32)
            # Soften deep Voronoi ridge artifacts (> 10 px from perimeter) while keeping crisp grout entry near edges
            telea_soft = cv2.GaussianBlur(telea_rgb, (0, 0), sigmaX=4.5)
            w_soft = np.clip((dist - 6.0) / 14.0, 0.0, 1.0)[..., None]
            telea_mixed = telea_rgb * (1.0 - w_soft) + telea_soft * w_soft
            w_ring = (0.78 * np.clip((dist - 10.0) / 30.0, 0.0, 1.0))[..., None]
            small_blended = telea_mixed * (1.0 - w_ring) + local_tone_map * w_ring
            filled = np.where(small_rgbd_hole_mask[..., None], small_blended, filled)

        # Smooth remaining non-small hole boundary seams (distance <= 4 px) with Telea inpainting
        rem_hole = hole_bool & (~small_rgbd_hole_mask)
        if np.any(rem_hole):
            rem_mask = rem_hole.astype(np.uint8)
            tiny_seam = (rem_mask * (dist <= 4.0).astype(np.uint8)) * 255
            if np.any(tiny_seam):
                bgr = cv2.cvtColor(np.clip(filled, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                inpainted = cv2.cvtColor(
                    cv2.inpaint(bgr, tiny_seam, inpaintRadius=3, flags=cv2.INPAINT_TELEA), cv2.COLOR_BGR2RGB
                )
                filled = inpainted.astype(np.float32)
            alpha = np.clip((dist - 2.0) / 10.0, 0.0, 1.0)[..., None]
            filled = np.where(rem_hole[..., None], filled * (1.0 - alpha) + local_tone_map * alpha, filled)
        return np.clip(np.rint(filled), 0, 255).astype(np.uint8)

    hole_mask = (~valid_mask).astype(np.uint8) * 255
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    inpainted = cv2.inpaint(bgr, hole_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    return cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)


def _apply_gentle_unsharp(rgb: np.ndarray, amount: float = 0.16) -> np.ndarray:
    """Apply a subtle unsharp mask so baked wood planks, tile grout, and wall art stay crisp."""
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(rgb, 1.0 + amount, blurred, -amount, 0)


def _project_and_bake_grid(
    pts_world: np.ndarray,
    normal_world: tuple[float, float, float],
    frames: Sequence[LoadedFrame],
    shape_hw: tuple[int, int],
    fallback_rgb: tuple[int, int, int],
    is_floor: bool = False,
    depth_tol_m: float = 0.16,
    is_rgbd: bool = True,
    apply_sharpen: bool = True,
) -> tuple[np.ndarray, float]:
    """Project (H*W, 3) world texels into all cameras using bilinear sampling and blend best visible views."""
    h, w = shape_hw
    n_pts = pts_world.shape[0]
    nrm = np.asarray(normal_world, dtype=np.float32)

    accum_rgb = np.zeros((n_pts, 3), dtype=np.float32)
    accum_w = np.zeros(n_pts, dtype=np.float32)
    best_w = np.zeros(n_pts, dtype=np.float32)
    best_rgb = np.zeros((n_pts, 3), dtype=np.float32)

    pts_ref = pts_world[0]
    for frame in frames:
        rot = frame.pose_c2w[0:3, 0:3].astype(np.float32)
        trn = frame.pose_c2w[0:3, 3].astype(np.float32)

        # Fast plane-side reject: all points lie on one plane, so if camera is behind plane skip entire frame
        if float(np.dot(trn - pts_ref, nrm)) <= 0.05:
            continue

        diff = pts_world - trn[None, :]
        pcam = diff @ rot  # R_wc = R_c2w.T -> diff @ R_c2w
        z_depth = -pcam[:, 2]
        in_z = (z_depth > 0.15) & (z_depth < 11.0)
        if not np.any(in_z):
            continue

        z_idx = np.flatnonzero(in_z)
        pcam_z = pcam[z_idx]
        zd_z = z_depth[z_idx]
        fx, fy, cx, cy = frame.intrinsics.fx, frame.intrinsics.fy, frame.intrinsics.cx, frame.intrinsics.cy
        px_z = fx * (pcam_z[:, 0] / zd_z) + cx
        py_z = -fy * (pcam_z[:, 1] / zd_z) + cy

        fh, fw = frame.rgb.shape[:2]
        in_img = (px_z >= 1.0) & (px_z <= fw - 2.0) & (py_z >= 1.0) & (py_z <= fh - 2.0)
        if not np.any(in_img):
            continue

        idx = z_idx[in_img]
        px_sel = px_z[in_img]
        py_sel = py_z[in_img]
        zd_sel = zd_z[in_img]

        diff_sel = diff[idx]
        dist_sel = np.linalg.norm(diff_sel, axis=1)
        cos_sel = -np.sum(diff_sel * nrm[None, :], axis=1) / np.maximum(dist_sel, 1e-4)
        if is_rgbd:
            min_cos = 0.08 if is_floor else 0.14
        else:
            min_cos = 0.04 if is_floor else 0.07
        facing = cos_sel > min_cos
        if not np.any(facing):
            continue

        idx = idx[facing]
        px_sel = px_sel[facing]
        py_sel = py_sel[facing]
        zd_sel = zd_sel[facing]
        dist_sel = dist_sel[facing]
        cos_sel = cos_sel[facing]

        # Visibility / occlusion consistency check against metric depth buffer (RGB-D only)
        if is_rgbd and frame.depth_m is not None and frame.depth_m.shape == (fh, fw):
            ix = np.clip(np.rint(px_sel).astype(np.int32), 0, fw - 1)
            iy = np.clip(np.rint(py_sel).astype(np.int32), 0, fh - 1)
            obs_d = frame.depth_m[iy, ix]
            vis = (obs_d <= 0.05) | (np.abs(obs_d - zd_sel) <= depth_tol_m)
            idx = idx[vis]
            px_sel = px_sel[vis]
            py_sel = py_sel[vis]
            dist_sel = dist_sel[vis]
            cos_sel = cos_sel[vis]
            if idx.size == 0:
                continue

        # Smooth bilinear sampling via cv2.remap in 2D blocks (stays well below OpenCV SHRT_MAX=32767)
        n_sel = idx.size
        cols_r = 256
        rows_r = (n_sel + cols_r - 1) // cols_r
        pad_n = rows_r * cols_r
        map_x = np.zeros(pad_n, dtype=np.float32)
        map_y = np.zeros(pad_n, dtype=np.float32)
        map_x[:n_sel] = px_sel
        map_y[:n_sel] = py_sel
        remapped = cv2.remap(
            frame.rgb,
            map_x.reshape(rows_r, cols_r),
            map_y.reshape(rows_r, cols_r),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        sample_rgb = remapped.reshape(-1, 3)[:n_sel].astype(np.float32)

        wt = np.power(cos_sel, 3.0) / np.maximum(dist_sel * 0.5 + 0.5, 0.5)

        accum_rgb[idx] += sample_rgb * wt[:, None]
        accum_w[idx] += wt
        better = wt > best_w[idx]
        if np.any(better):
            b_idx = idx[better]
            best_w[b_idx] = wt[better]
            best_rgb[b_idx] = sample_rgb[better]

    valid = accum_w > 1e-4
    coverage_pct = float(np.count_nonzero(valid) / max(n_pts, 1) * 100.0)
    blended = np.zeros((n_pts, 3), dtype=np.float32)
    # 65% cosine-weighted multi-view blend + 35% sharpest best view for crisp detail
    blended[valid] = 0.65 * (accum_rgb[valid] / accum_w[valid, None]) + 0.35 * best_rgb[valid]
    rgb_u8 = np.clip(np.rint(blended), 0, 255).astype(np.uint8).reshape(h, w, 3)
    rgb_clean = _inpaint_holes(rgb_u8, valid.reshape(h, w), fallback_rgb, is_floor=is_floor, is_rgbd=is_rgbd)
    if apply_sharpen and coverage_pct >= 15.0:
        rgb_clean = _apply_gentle_unsharp(rgb_clean, amount=0.16)
    return rgb_clean, round(coverage_pct, 2)


def _synthesize_normal_map(base_color: np.ndarray, strength: float = 1.65) -> np.ndarray:
    """Synthesize tangent-space RGB normal map from base color luminance gradients."""
    gray = cv2.cvtColor(base_color, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    # Slight denoise to suppress JPEG block edges before Scharr derivatives
    gray = cv2.GaussianBlur(gray, (3, 3), 0.7)
    dx = cv2.Scharr(gray, cv2.CV_32F, 1, 0) * (strength / 16.0)
    dy = cv2.Scharr(gray, cv2.CV_32F, 0, 1) * (strength / 16.0)

    nx = -dx
    ny = dy
    nz = np.ones_like(gray)
    length = np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-5)
    nx /= length
    ny /= length
    nz /= length

    nmap = np.empty((*gray.shape, 3), dtype=np.uint8)
    nmap[..., 0] = np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    nmap[..., 1] = np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    nmap[..., 2] = np.clip((nz * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    return nmap


def _synthesize_metallic_roughness(
    base_color: np.ndarray,
    base_roughness: float,
    base_metallic: float = 0.03,
) -> np.ndarray:
    """Synthesize glTF 2.0 metallicRoughness texture (G=roughness, B=metallic)."""
    h, w = base_color.shape[:2]
    gray = cv2.cvtColor(base_color, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    lap_norm = np.clip(lap * 4.5, 0.0, 1.0)
    # High micro-texture (grout, seams, weave) slightly rougher than smooth planks/plaster
    rough = np.clip(base_roughness + 0.14 * (lap_norm - 0.35), 0.12, 0.96)
    metal = np.full((h, w), np.clip(base_metallic, 0.0, 0.95), dtype=np.float32)

    mr = np.zeros((h, w, 3), dtype=np.uint8)
    mr[..., 0] = 255  # unused by glTF metallicRoughness; keep white
    mr[..., 1] = np.clip(rough * 255.0, 0, 255).astype(np.uint8)
    mr[..., 2] = np.clip(metal * 255.0, 0, 255).astype(np.uint8)
    return mr


def _synthesize_wall_ao(shape_hw: tuple[int, int], *, is_ceiling: bool = False) -> np.ndarray:
    """Bake soft smoothstep floor/ceiling/corner ambient occlusion map (R=G=B=AO)."""
    h, w = shape_hw
    us = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    vs = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    edge_u = np.minimum(us, 1.0 - us)
    tu = np.clip(edge_u / 0.18, 0.0, 1.0)
    su = tu * tu * (3.0 - 2.0 * tu)
    ao_u = 0.70 + 0.30 * su
    if is_ceiling:
        edge_v = np.minimum(vs, 1.0 - vs)
        tv = np.clip(edge_v / 0.20, 0.0, 1.0)
        sv = tv * tv * (3.0 - 2.0 * tv)
        ao_v = 0.70 + 0.30 * sv
    else:
        # glTF v=0 (row 0) is ceiling, v=1 (row h-1) is floor; slightly deeper floor bounce crease
        t_ceil = np.clip(vs / 0.18, 0.0, 1.0)
        s_ceil = t_ceil * t_ceil * (3.0 - 2.0 * t_ceil)
        t_floor = np.clip((1.0 - vs) / 0.22, 0.0, 1.0)
        s_floor = t_floor * t_floor * (3.0 - 2.0 * t_floor)
        ao_v = (0.72 + 0.28 * s_ceil) * (0.64 + 0.36 * s_floor)
    ao = np.clip(ao_u * ao_v, 0.54, 1.0)
    ao_u8 = (ao * 255.0).astype(np.uint8)
    return np.repeat(ao_u8[..., None], 3, axis=-1)


def _synthesize_floor_ao(
    shape_hw: tuple[int, int],
    bounds_xz: tuple[float, float, float, float],
    furniture: Sequence[FurnitureGeometry],
) -> np.ndarray:
    """Bake soft smoothstep floor border and furniture contact shadow ambient occlusion map."""
    h, w = shape_hw
    x0, x1, z0, z1 = bounds_xz
    xs = np.linspace(x0, x1, w, dtype=np.float32)[None, :]
    zs = np.linspace(z0, z1, h, dtype=np.float32)[:, None]
    d_border = np.minimum(np.minimum(xs - x0, x1 - xs), np.minimum(zs - z0, z1 - zs))
    tb = np.clip(d_border / 0.56, 0.0, 1.0)
    sb = tb * tb * (3.0 - 2.0 * tb)
    ao = 0.68 + 0.32 * sb
    for furn in furniture:
        fcx, _, fcz = furn.center_xyz
        fsx, _, fsz = furn.dimensions_xyz
        dx = np.maximum(np.abs(xs - fcx) - fsx * 0.5, 0.0)
        dz = np.maximum(np.abs(zs - fcz) - fsz * 0.5, 0.0)
        dist = np.sqrt(dx * dx + dz * dz)
        tf = np.clip(dist / 0.38, 0.0, 1.0)
        sf = tf * tf * (3.0 - 2.0 * tf)
        ao *= 0.58 + 0.42 * sf
    ao_u8 = (np.clip(ao, 0.42, 1.0) * 255.0).astype(np.uint8)
    return np.repeat(ao_u8[..., None], 3, axis=-1)


def bake_room_pbr_maps(
    floor_poly: Sequence[tuple[float, float]],
    ceiling_height_m: float,
    walls: Sequence[WallGeometry],
    furniture: Sequence[FurnitureGeometry],
    frames: Sequence[LoadedFrame],
    tex_size: int = 1024,
    is_rgbd: bool = True,
) -> tuple[dict[str, PBRMaterialMaps], float]:
    """Bake projective multi-view PBR texture sets for floor, ceiling, and every wall."""
    maps: dict[str, PBRMaterialMaps] = {}
    coverages: list[float] = []

    xs = [p[0] for p in floor_poly]
    zs = [p[1] for p in floor_poly]
    x0, x1 = min(xs), max(xs)
    z0, z1 = min(zs), max(zs)

    # 1. Floor PBR maps (UV u -> X, v -> Z)
    fh = tex_size
    fw = tex_size
    fx_grid = np.linspace(x0, x1, fw, dtype=np.float32)
    fz_grid = np.linspace(z0, z1, fh, dtype=np.float32)
    xx, zz = np.meshgrid(fx_grid, fz_grid)
    floor_pts = np.stack([xx, np.zeros_like(xx), zz], axis=-1).reshape(-1, 3)
    floor_base, floor_cov = _project_and_bake_grid(
        floor_pts,
        (0.0, 1.0, 0.0),
        frames,
        (fh, fw),
        (168, 134, 96),
        is_floor=True,
        depth_tol_m=0.09,
        is_rgbd=is_rgbd,
        apply_sharpen=True,
    )
    maps["floor"] = PBRMaterialMaps(
        name="floor",
        base_color=floor_base,
        normal_map=_synthesize_normal_map(floor_base, strength=2.2),
        metallic_roughness=_synthesize_metallic_roughness(floor_base, base_roughness=0.46, base_metallic=0.04),
        occlusion=_synthesize_floor_ao((fh, fw), (x0, x1, z0, z1), furniture),
        coverage_pct=floor_cov,
    )
    coverages.append(floor_cov)

    # 2. Ceiling PBR maps
    c_tex = max(256, tex_size // 2)
    cx_grid = np.linspace(x0, x1, c_tex, dtype=np.float32)
    cz_grid = np.linspace(z0, z1, c_tex, dtype=np.float32)
    cxx, czz = np.meshgrid(cx_grid, cz_grid)
    ceil_pts = np.stack([cxx, np.full_like(cxx, ceiling_height_m), czz], axis=-1).reshape(-1, 3)
    ceil_base, ceil_cov = _project_and_bake_grid(
        ceil_pts,
        (0.0, -1.0, 0.0),
        frames,
        (c_tex, c_tex),
        (232, 230, 224),
        is_rgbd=is_rgbd,
        apply_sharpen=False,
    )
    maps["ceiling"] = PBRMaterialMaps(
        name="ceiling",
        base_color=ceil_base,
        normal_map=_synthesize_normal_map(ceil_base, strength=0.9),
        metallic_roughness=_synthesize_metallic_roughness(ceil_base, base_roughness=0.90, base_metallic=0.01),
        occlusion=_synthesize_wall_ao((c_tex, c_tex), is_ceiling=True),
        coverage_pct=ceil_cov,
    )
    coverages.append(ceil_cov)

    # 3. Individual wall PBR maps (1024x512 at tex_size=1024)
    for wall in walls:
        wh = tex_size // 2
        ww = min(tex_size, max(384, int(round(wh * max(wall.length_m / max(wall.height_m, 1.0), 0.75)))))
        us = np.linspace(0.0, wall.length_m, ww, dtype=np.float32)
        # Standard glTF 2.0: v=0 is TOP row of image! Map row 0 -> Y = ceiling_height_m, row H-1 -> Y = 0.0
        vs = np.linspace(wall.height_m, 0.0, wh, dtype=np.float32)
        uu, vv = np.meshgrid(us, vs)
        wx = wall.start_xz[0] + wall.tangent[0] * uu
        wy = vv
        wz = wall.start_xz[1] + wall.tangent[2] * uu
        w_pts = np.stack([wx, wy, wz], axis=-1).reshape(-1, 3)
        w_base, w_cov = _project_and_bake_grid(
            w_pts,
            wall.inward_normal,
            frames,
            (wh, ww),
            (218, 212, 202),
            is_rgbd=is_rgbd,
            apply_sharpen=True,
        )
        maps[wall.wall_id] = PBRMaterialMaps(
            name=wall.wall_id,
            base_color=w_base,
            normal_map=_synthesize_normal_map(w_base, strength=1.45),
            metallic_roughness=_synthesize_metallic_roughness(w_base, base_roughness=0.80, base_metallic=0.02),
            occlusion=_synthesize_wall_ao((wh, ww)),
            coverage_pct=w_cov,
        )
        coverages.append(w_cov)

    mean_cov = round(float(np.mean(coverages)), 2) if coverages else 0.0
    return maps, mean_cov


def estimate_light_portals(
    openings: Sequence[OpeningGeometry],
    ceiling_height_m: float,
) -> list[LightPortal]:
    """Emit physically-scaled light portals from detected windows (or warm overhead fallback)."""
    portals: list[LightPortal] = []
    idx = 0
    for op in openings:
        if op.opening_type != "window":
            continue
        nx, ny, nz = op.inward_normal
        px = op.center_xyz[0] + nx * 0.08
        py = op.center_xyz[1]
        pz = op.center_xyz[2] + nz * 0.08
        area = max(op.width_m * op.height_m, 0.4)
        intensity = float(np.clip(1.6 + area * 0.75, 1.8, 5.5))
        portals.append(
            LightPortal(
                portal_id=f"portal_window_{idx}",
                position_xyz=(px, py, pz),
                inward_normal=(nx, ny, nz),
                width_m=op.width_m,
                height_m=op.height_m,
                intensity=intensity,
                color_kelvin=5600.0,
            )
        )
        idx += 1

    if not portals:
        portals.append(
            LightPortal(
                portal_id="portal_overhead_0",
                position_xyz=(0.0, round(ceiling_height_m - 0.12, 3), 0.0),
                inward_normal=(0.0, -1.0, 0.0),
                width_m=1.2,
                height_m=1.2,
                intensity=2.4,
                color_kelvin=3500.0,
            )
        )
    return portals
