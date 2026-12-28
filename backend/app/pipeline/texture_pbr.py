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
) -> np.ndarray:
    """Fill unobserved texels cleanly without smearing furniture-edge shadow artifacts."""
    if np.all(valid_mask):
        return rgb
    if not np.any(valid_mask):
        out = np.empty_like(rgb)
        out[..., 0] = fallback_color[0]
        out[..., 1] = fallback_color[1]
        out[..., 2] = fallback_color[2]
        return out

    if is_floor:
        # Compute clean base fill from visible floor texels (exclude rug/dark outliers via median)
        valid_px = rgb[valid_mask].astype(np.float32)
        lum = 0.299 * valid_px[:, 0] + 0.587 * valid_px[:, 1] + 0.114 * valid_px[:, 2]
        # Prefer mid-bright hardwood/tile pixels over dark contact shadows or bright white rug glare
        p20, p82 = float(np.percentile(lum, 20)), float(np.percentile(lum, 82))
        mid = valid_px[(lum >= p20) & (lum <= p82)]
        base_tone = np.median(mid if mid.size > 0 else valid_px, axis=0)

        # Tiny gaps (< 5 px from valid floor) get crisp Telea inpaint; large occluded furniture
        # footprints smoothly fade to the clean floor base tone so furniture shadows don't smear!
        hole_mask = (~valid_mask).astype(np.uint8)
        dist = cv2.distanceTransform(hole_mask, cv2.DIST_L2, 3)
        filled = rgb.copy().astype(np.float32)
        filled[~valid_mask] = base_tone
        # Smooth tiny boundary seam (distance <= 4 px)
        tiny_seam = hole_mask.astype(np.uint8) * (dist <= 4.0).astype(np.uint8) * 255
        if np.any(tiny_seam):
            bgr = cv2.cvtColor(np.clip(filled, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            inpainted = cv2.cvtColor(cv2.inpaint(bgr, tiny_seam, inpaintRadius=3, flags=cv2.INPAINT_TELEA), cv2.COLOR_BGR2RGB)
            filled = inpainted.astype(np.float32)
        # Softly blend large hole interior back toward clean floor base tone + subtle grain
        alpha = np.clip((dist - 2.0) / 14.0, 0.0, 1.0)[..., None]
        filled = np.where((~valid_mask)[..., None], filled * (1.0 - alpha) + base_tone[None, None, :] * alpha, filled)
        return np.clip(np.rint(filled), 0, 255).astype(np.uint8)

    hole_mask = (~valid_mask).astype(np.uint8) * 255
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    inpainted = cv2.inpaint(bgr, hole_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    return cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)


def _project_and_bake_grid(
    pts_world: np.ndarray,
    normal_world: tuple[float, float, float],
    frames: Sequence[LoadedFrame],
    shape_hw: tuple[int, int],
    fallback_rgb: tuple[int, int, int],
    is_floor: bool = False,
    depth_tol_m: float = 0.16,
) -> tuple[np.ndarray, float]:
    """Project (H*W, 3) world texels into all cameras and blend best visible views."""
    h, w = shape_hw
    n_pts = pts_world.shape[0]
    nrm = np.asarray(normal_world, dtype=np.float32)

    accum_rgb = np.zeros((n_pts, 3), dtype=np.float32)
    accum_w = np.zeros(n_pts, dtype=np.float32)
    best_w = np.zeros(n_pts, dtype=np.float32)
    best_rgb = np.zeros((n_pts, 3), dtype=np.float32)

    for frame in frames:
        rot = frame.pose_c2w[0:3, 0:3].astype(np.float32)
        trn = frame.pose_c2w[0:3, 3].astype(np.float32)

        diff = pts_world - trn[None, :]
        dist = np.linalg.norm(diff, axis=1)
        view_dir = -diff / np.maximum(dist[:, None], 1e-4)
        cos_ang = np.sum(view_dir * nrm[None, :], axis=1)
        # Require camera facing the front side of the surface
        min_cos = 0.08 if is_floor else 0.14
        facing = cos_ang > min_cos
        if not np.any(facing):
            continue

        pcam = diff @ rot  # R_wc = R_c2w.T -> diff @ R_c2w
        z_depth = -pcam[:, 2]
        fx, fy, cx, cy = frame.intrinsics.fx, frame.intrinsics.fy, frame.intrinsics.cx, frame.intrinsics.cy
        px = fx * (pcam[:, 0] / np.maximum(z_depth, 1e-4)) + cx
        py = -fy * (pcam[:, 1] / np.maximum(z_depth, 1e-4)) + cy

        fh, fw = frame.rgb.shape[:2]
        inside = (
            facing
            & (z_depth > 0.15)
            & (z_depth < 9.0)
            & (px >= 1.0)
            & (px <= fw - 2.0)
            & (py >= 1.0)
            & (py <= fh - 2.0)
        )
        if not np.any(inside):
            continue

        idx = np.flatnonzero(inside)
        ix = np.clip(np.rint(px[idx]).astype(np.int32), 0, fw - 1)
        iy = np.clip(np.rint(py[idx]).astype(np.int32), 0, fh - 1)

        # Visibility / occlusion consistency check against frame depth buffer
        if frame.depth_m is not None and frame.depth_m.shape == (fh, fw):
            obs_d = frame.depth_m[iy, ix]
            vis = (obs_d <= 0.05) | (np.abs(obs_d - z_depth[idx]) <= depth_tol_m)
            idx = idx[vis]
            ix = ix[vis]
            iy = iy[vis]
            if idx.size == 0:
                continue

        sample_rgb = frame.rgb[iy, ix].astype(np.float32)
        wt = np.power(cos_ang[idx], 3.0) / np.maximum(dist[idx] * 0.5 + 0.5, 0.5)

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
    rgb_clean = _inpaint_holes(rgb_u8, valid.reshape(h, w), fallback_rgb, is_floor=is_floor)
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


def _synthesize_wall_ao(shape_hw: tuple[int, int]) -> np.ndarray:
    """Bake soft floor/ceiling/corner ambient occlusion map (R=G=B=AO)."""
    h, w = shape_hw
    us = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    vs = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    edge_u = np.minimum(us, 1.0 - us)
    edge_v = np.minimum(vs, 1.0 - vs)
    ao_u = 0.78 + 0.22 * np.clip(edge_u / 0.14, 0.0, 1.0)
    ao_v = 0.74 + 0.26 * np.clip(edge_v / 0.16, 0.0, 1.0)
    ao = np.clip(ao_u * ao_v, 0.60, 1.0)
    ao_u8 = (ao * 255.0).astype(np.uint8)
    return np.repeat(ao_u8[..., None], 3, axis=-1)


def _synthesize_floor_ao(
    shape_hw: tuple[int, int],
    bounds_xz: tuple[float, float, float, float],
    furniture: Sequence[FurnitureGeometry],
) -> np.ndarray:
    """Bake floor border + furniture contact shadow ambient occlusion map."""
    h, w = shape_hw
    x0, x1, z0, z1 = bounds_xz
    xs = np.linspace(x0, x1, w, dtype=np.float32)[None, :]
    zs = np.linspace(z0, z1, h, dtype=np.float32)[:, None]
    d_border = np.minimum(np.minimum(xs - x0, x1 - xs), np.minimum(zs - z0, z1 - zs))
    ao = 0.76 + 0.24 * np.clip(d_border / 0.48, 0.0, 1.0)
    for furn in furniture:
        fcx, _, fcz = furn.center_xyz
        fsx, _, fsz = furn.dimensions_xyz
        dx = np.maximum(np.abs(xs - fcx) - fsx * 0.5, 0.0)
        dz = np.maximum(np.abs(zs - fcz) - fsz * 0.5, 0.0)
        dist = np.sqrt(dx * dx + dz * dz)
        ao *= 0.66 + 0.34 * np.clip(dist / 0.34, 0.0, 1.0)
    ao_u8 = (np.clip(ao, 0.48, 1.0) * 255.0).astype(np.uint8)
    return np.repeat(ao_u8[..., None], 3, axis=-1)


def bake_room_pbr_maps(
    floor_poly: Sequence[tuple[float, float]],
    ceiling_height_m: float,
    walls: Sequence[WallGeometry],
    furniture: Sequence[FurnitureGeometry],
    frames: Sequence[LoadedFrame],
    tex_size: int = 512,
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
        ceil_pts, (0.0, -1.0, 0.0), frames, (c_tex, c_tex), (232, 230, 224)
    )
    maps["ceiling"] = PBRMaterialMaps(
        name="ceiling",
        base_color=ceil_base,
        normal_map=_synthesize_normal_map(ceil_base, strength=0.9),
        metallic_roughness=_synthesize_metallic_roughness(ceil_base, base_roughness=0.90, base_metallic=0.01),
        occlusion=_synthesize_wall_ao((c_tex, c_tex)),
        coverage_pct=ceil_cov,
    )
    coverages.append(ceil_cov)

    # 3. Individual wall PBR maps
    for wall in walls:
        wh = tex_size // 2
        ww = min(tex_size, max(256, int(round(wh * max(wall.length_m / max(wall.height_m, 1.0), 0.75)))))
        us = np.linspace(0.0, wall.length_m, ww, dtype=np.float32)
        # Note: PNG row 0 is top (glTF flipY=false uses UV v=0 at top or bottom depending on exporter)
        # Standard glTF 2.0: v=0 is TOP row of image! Map row 0 -> Y = ceiling_height_m, row H-1 -> Y = 0.0
        vs = np.linspace(wall.height_m, 0.0, wh, dtype=np.float32)
        uu, vv = np.meshgrid(us, vs)
        wx = wall.start_xz[0] + wall.tangent[0] * uu
        wy = vv
        wz = wall.start_xz[1] + wall.tangent[2] * uu
        w_pts = np.stack([wx, wy, wz], axis=-1).reshape(-1, 3)
        w_base, w_cov = _project_and_bake_grid(
            w_pts, wall.inward_normal, frames, (wh, ww), (218, 212, 202)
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
