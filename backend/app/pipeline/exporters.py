"""Multi-format 3D & 2D artifact exporters for RoomTwin 3D.

Exports:
1. room.glb          - Spec-exact binary glTF 2.0 with embedded PNG PBR maps (baseColor,
                       normal, metallicRoughness, occlusion), doubleSided=false inward
                       normals for Dollhouse cutaway, and exact semantic node names/extras.
2. room.ply          - Dense colored point cloud with normals (x,y,z,nx,ny,nz,r,g,b).
3. room.usdz         - Apple AR Quick Look USDZ (uncompressed ZIP_STORED with strict
                       64-byte aligned payloads per Pixar USDZ spec) + embedded textures.
4. floorplan.svg     - Architectural 2D metric blueprint (strictly zero emojis).
5. measurements.json - Validated against contracts/measurements.schema.json.
"""

from __future__ import annotations

import io
import json
import math
import struct
import xml.sax.saxutils as saxutils
import zipfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from app.pipeline.types import FusedPointCloud, FurnitureGeometry, OpeningGeometry, PBRMaterialMaps, RoomScene, WallGeometry


def _png_bytes(arr_rgb: np.ndarray, compress_level: int = 6) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr_rgb.astype(np.uint8)).save(buf, format="PNG", compress_level=compress_level)
    return buf.getvalue()


def _jpeg_bytes(arr_rgb: np.ndarray, quality: int = 88) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr_rgb.astype(np.uint8)).save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def _ear_clip_triangulate_xz(poly: Sequence[tuple[float, float]]) -> list[tuple[int, int, int]]:
    """Ear-clipping triangulation for simple (including concave L-shaped) 2D polygons."""
    n = len(poly)
    if n < 3:
        return []
    if n == 3:
        return [(0, 1, 2)]

    # Compute signed area: >0 means CW in (X right, Z down), so invert orientation check
    signed_area = sum(
        poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1] for i in range(n)
    )
    orient_sign = 1.0 if signed_area >= 0.0 else -1.0

    def cross2(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def pt_in_tri(
        p: tuple[float, float],
        a: tuple[float, float],
        b: tuple[float, float],
        c: tuple[float, float],
    ) -> bool:
        c1 = cross2(a, b, p) * orient_sign
        c2 = cross2(b, c, p) * orient_sign
        c3 = cross2(c, a, p) * orient_sign
        return c1 >= -1e-7 and c2 >= -1e-7 and c3 >= -1e-7

    verts = list(range(n))
    tris: list[tuple[int, int, int]] = []
    guard = n * n + 10
    while len(verts) > 3 and guard > 0:
        guard -= 1
        found = False
        m = len(verts)
        for i in range(m):
            i_prev = verts[(i - 1) % m]
            i_curr = verts[i]
            i_next = verts[(i + 1) % m]
            a, b, c = poly[i_prev], poly[i_curr], poly[i_next]
            if cross2(a, b, c) * orient_sign <= 1e-7:
                continue
            has_inside = False
            for j in range(m):
                idx = verts[j]
                if idx in (i_prev, i_curr, i_next):
                    continue
                if pt_in_tri(poly[idx], a, b, c):
                    has_inside = True
                    break
            if not has_inside:
                tris.append((i_prev, i_curr, i_next))
                verts.pop(i)
                found = True
                break
        if not found:
            break
    if len(verts) == 3:
        tris.append((verts[0], verts[1], verts[2]))
    return tris


def _check_finite_mesh(positions: np.ndarray, normals: np.ndarray, uvs: np.ndarray) -> None:
    if not np.all(np.isfinite(positions)):
        raise ValueError("Mesh contains non-finite vertex positions.")
    if not np.all(np.isfinite(normals)):
        raise ValueError("Mesh contains non-finite vertex normals.")
    if not np.all(np.isfinite(uvs)):
        raise ValueError("Mesh contains non-finite UV coordinates.")


def _make_box_geometry(
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    uv_scale_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return outward-facing (positions, normals, uvs, indices) for an axis-aligned box."""
    cx, cy, cz = center
    sx, sy, sz = float(size[0]), float(size[1]), float(size[2])
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    if uv_scale_m is not None and uv_scale_m > 1e-4:
        inv_s = 1.0 / float(uv_scale_m)
        uv_z = [(0.0, sy * inv_s), (sx * inv_s, sy * inv_s), (sx * inv_s, 0.0), (0.0, 0.0)]
        uv_x = [(0.0, sy * inv_s), (sz * inv_s, sy * inv_s), (sz * inv_s, 0.0), (0.0, 0.0)]
        uv_y = [(0.0, sz * inv_s), (sx * inv_s, sz * inv_s), (sx * inv_s, 0.0), (0.0, 0.0)]
    else:
        uv_unit = [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)]
        uv_z = uv_x = uv_y = uv_unit

    faces = [
        # (4 corners CCW looking from outside, outward normal, face_uvs)
        ([(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)], (0.0, 0.0, 1.0), uv_z),
        ([(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)], (0.0, 0.0, -1.0), uv_z),
        ([(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)], (1.0, 0.0, 0.0), uv_x),
        ([(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)], (-1.0, 0.0, 0.0), uv_x),
        ([(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)], (0.0, 1.0, 0.0), uv_y),
        ([(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)], (0.0, -1.0, 0.0), uv_y),
    ]
    pos, nrm, uvs, idxs = [], [], [], []
    base = 0
    for corners, norm, f_uvs in faces:
        for (x, y, z), (u, v) in zip(corners, f_uvs):
            pos.append([cx + x, cy + y, cz + z])
            nrm.append(list(norm))
            uvs.append([u, v])
        idxs.extend([base, base + 1, base + 2, base, base + 2, base + 3])
        base += 4
    return (
        np.asarray(pos, dtype=np.float32),
        np.asarray(nrm, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(idxs, dtype=np.uint32),
    )


def _make_beveled_box_geometry(
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    bevel_frac: float = 0.20,
    pillow_bulge: float = 0.0,
    uv_scale_m: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return outward-facing chamfered/pillowed box geometry (~108 tris) for soft cushions and tabletops."""
    cx, cy, cz = center
    sx, sy, sz = max(float(size[0]), 0.01), max(float(size[1]), 0.01), max(float(size[2]), 0.01)
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    min_h = min(hx, hy, hz)
    radius = float(np.clip(min_h * bevel_frac, 0.004, min_h * 0.44))
    core_x = max(hx - radius, 0.0)
    core_y = max(hy - radius, 0.0)
    core_z = max(hz - radius, 0.0)
    inv_s = 1.0 / max(float(uv_scale_m), 0.10)

    def _round_point_and_normal(px: float, py: float, pz: float, face_n: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
        qx = float(np.clip(px, -core_x, core_x))
        qy = float(np.clip(py, -core_y, core_y))
        qz = float(np.clip(pz, -core_z, core_z))
        dx, dy, dz = px - qx, py - qy, pz - qz
        dlen = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dlen > 1e-6:
            nx, ny, nz = dx / dlen, dy / dlen, dz / dlen
            rx, ry, rz = qx + nx * radius, qy + ny * radius, qz + nz * radius
        else:
            nx, ny, nz = face_n
            rx, ry, rz = px, py, pz
        return np.array([rx, ry, rz], dtype=np.float32), np.array([nx, ny, nz], dtype=np.float32)

    def _axis_samples(h: float, c: float) -> list[float]:
        # 4 samples per axis -> 3x3 quads (18 tris) per face = 108 tris total
        if c <= 1e-4:
            return [-h, -h * 0.35, h * 0.35, h]
        return [-h, -c, c, h]

    xs = _axis_samples(hx, core_x)
    ys = _axis_samples(hy, core_y)
    zs = _axis_samples(hz, core_z)

    # Each face defined by (fixed_axis, sign, u_samples, v_samples, u_len, v_len)
    face_specs = [
        (2, 1.0, xs, ys, sx, sy),    # +Z
        (2, -1.0, xs[::-1], ys, sx, sy),  # -Z
        (0, 1.0, zs[::-1], ys, sz, sy),   # +X
        (0, -1.0, zs, ys, sz, sy),        # -X
        (1, 1.0, xs, zs[::-1], sx, sz),   # +Y
        (1, -1.0, xs, zs, sx, sz),        # -Y
    ]

    pos_list: list[list[float]] = []
    nrm_list: list[list[float]] = []
    uv_list: list[list[float]] = []
    idx_list: list[int] = []
    base = 0
    bulge_amp = float(pillow_bulge) * min_h if pillow_bulge > 0.0 else 0.0

    for fixed_axis, sgn, u_vals, v_vals, u_len, v_len in face_specs:
        face_n_arr = [0.0, 0.0, 0.0]
        face_n_arr[fixed_axis] = sgn
        face_n = (face_n_arr[0], face_n_arr[1], face_n_arr[2])
        half_fixed = [hx, hy, hz][fixed_axis]
        half_u = max(u_len * 0.5, 1e-5)
        half_v = max(v_len * 0.5, 1e-5)

        grid_pts: list[np.ndarray] = []
        grid_nrm: list[np.ndarray] = []
        for iv, vv in enumerate(v_vals):
            for iu, uu in enumerate(u_vals):
                if fixed_axis == 2:
                    px, py, pz = uu, vv, sgn * half_fixed
                elif fixed_axis == 0:
                    px, py, pz = sgn * half_fixed, vv, uu
                else:
                    px, py, pz = uu, sgn * half_fixed, vv

                rp, rn = _round_point_and_normal(px, py, pz, face_n)
                # Subtle organic crown bulge on cushion/pillow interior vertices
                if bulge_amp > 0.0 and 0 < iu < 3 and 0 < iv < 3:
                    fu = math.cos((uu / half_u) * math.pi * 0.45)
                    fv = math.cos((vv / half_v) * math.pi * 0.45)
                    rp[fixed_axis] += sgn * bulge_amp * max(fu * fv, 0.0)
                    # Gently tilt normal outward toward pillow crown slope
                    du_slope = (uu / half_u) * (bulge_amp / half_u) * 0.65
                    dv_slope = (vv / half_v) * (bulge_amp / half_v) * 0.65
                    if fixed_axis == 2:
                        rn = rn + np.array([du_slope, dv_slope, 0.0], dtype=np.float32)
                    elif fixed_axis == 0:
                        rn = rn + np.array([0.0, dv_slope, du_slope], dtype=np.float32)
                    else:
                        rn = rn + np.array([du_slope, 0.0, dv_slope], dtype=np.float32)
                    rn_len = float(np.linalg.norm(rn))
                    if rn_len > 1e-6:
                        rn = rn / rn_len

                grid_pts.append(rp)
                grid_nrm.append(rn)
                u_coord = (uu + half_u) * inv_s
                v_coord = (vv + half_v) * inv_s
                pos_list.append([cx + float(rp[0]), cy + float(rp[1]), cz + float(rp[2])])
                nrm_list.append([float(rn[0]), float(rn[1]), float(rn[2])])
                uv_list.append([u_coord, v_coord])

        # Build 3x3 quads and guarantee outward CCW winding against vertex normals
        for iv in range(3):
            for iu in range(3):
                a = base + iv * 4 + iu
                b = a + 1
                c = a + 5
                d = a + 4
                for i0, i1, i2 in ((a, b, c), (a, c, d)):
                    p0 = grid_pts[i0 - base]
                    p1 = grid_pts[i1 - base]
                    p2 = grid_pts[i2 - base]
                    avg_n = grid_nrm[i0 - base] + grid_nrm[i1 - base] + grid_nrm[i2 - base]
                    tri_n = np.cross(p1 - p0, p2 - p0)
                    if float(np.dot(tri_n, avg_n)) >= 0.0:
                        idx_list.extend([i0, i1, i2])
                    else:
                        idx_list.extend([i0, i2, i1])
        base += 16

    return (
        np.asarray(pos_list, dtype=np.float32),
        np.asarray(nrm_list, dtype=np.float32),
        np.asarray(uv_list, dtype=np.float32),
        np.asarray(idx_list, dtype=np.uint32),
    )


def _make_oriented_box_geometry(
    center: tuple[float, float, float],
    tangent: tuple[float, float, float],
    inward_normal: tuple[float, float, float],
    size_tny: tuple[float, float, float],
    uv_scale_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return outward-facing (positions, normals, uvs, indices) for a 3D box aligned with (tangent, +Y, normal).

    size_tny = (length_along_tangent, height_along_y, depth_along_inward_normal).
    """
    cx, cy, cz = center
    t_vec = np.asarray(tangent, dtype=np.float32)
    t_vec = t_vec / max(float(np.linalg.norm(t_vec)), 1e-6)
    y_vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    n_vec = np.asarray(inward_normal, dtype=np.float32)
    n_vec = n_vec / max(float(np.linalg.norm(n_vec)), 1e-6)
    # Ensure right-handed basis (t x y == n); flip tangent sign if needed for consistent outward winding
    if float(np.dot(np.cross(t_vec, y_vec), n_vec)) < 0.0:
        t_vec = -t_vec

    ht, hy, hn = size_tny[0] * 0.5, size_tny[1] * 0.5, size_tny[2] * 0.5
    local_pos, local_nrm, uvs, idxs = _make_box_geometry(
        (0.0, 0.0, 0.0), (ht * 2.0, hy * 2.0, hn * 2.0), uv_scale_m=uv_scale_m
    )
    # Map local (x, y, z) -> (t_vec, y_vec, n_vec)
    basis = np.stack([t_vec, y_vec, n_vec], axis=1)  # 3x3
    world_pos = local_pos @ basis.T + np.array([cx, cy, cz], dtype=np.float32)
    world_nrm = local_nrm @ basis.T
    return world_pos.astype(np.float32), world_nrm.astype(np.float32), uvs, idxs


def _make_cylinder_geometry(
    center: tuple[float, float, float],
    radius_top: float,
    radius_bot: float,
    height: float,
    segments: int = 12,
    cap_top: bool = True,
    cap_bot: bool = True,
    uv_scale_m: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return outward-facing (positions, normals, uvs, indices) for a Y-aligned cylinder or frustum."""
    cx, cy, cz = center
    rt = max(float(radius_top), 0.002)
    rb = max(float(radius_bot), 0.002)
    hh = max(float(height), 0.002) * 0.5
    segs = max(6, int(segments))
    inv_s = 1.0 / max(float(uv_scale_m), 0.10)

    pos_l: list[list[float]] = []
    nrm_l: list[list[float]] = []
    uv_l: list[list[float]] = []
    idx_l: list[int] = []

    slope_y = (rb - rt) / max(height, 1e-4)
    side_base = 0
    for i in range(segs + 1):
        u_frac = float(i) / float(segs)
        ang = u_frac * 2.0 * math.pi
        ca, sa = math.cos(ang), math.sin(ang)
        nlen = math.sqrt(1.0 + slope_y * slope_y)
        nx, ny, nz = ca / nlen, slope_y / nlen, sa / nlen
        u_coord = u_frac * math.pi * (rt + rb) * inv_s
        # Bottom vertex (v=height*inv_s), top vertex (v=0)
        pos_l.append([cx + rb * ca, cy - hh, cz + rb * sa])
        nrm_l.append([nx, ny, nz])
        uv_l.append([u_coord, height * inv_s])
        pos_l.append([cx + rt * ca, cy + hh, cz + rt * sa])
        nrm_l.append([nx, ny, nz])
        uv_l.append([u_coord, 0.0])

    for i in range(segs):
        b0 = side_base + i * 2
        t0 = b0 + 1
        b1 = b0 + 2
        t1 = b0 + 3
        # Outward CCW looking from outside (+r) toward origin
        idx_l.extend([b0, t0, t1, b0, t1, b1])

    if cap_top and rt > 0.003:
        c_idx = len(pos_l)
        pos_l.append([cx, cy + hh, cz])
        nrm_l.append([0.0, 1.0, 0.0])
        uv_l.append([0.5, 0.5])
        ring_start = len(pos_l)
        for i in range(segs + 1):
            ang = (float(i) / float(segs)) * 2.0 * math.pi
            ca, sa = math.cos(ang), math.sin(ang)
            pos_l.append([cx + rt * ca, cy + hh, cz + rt * sa])
            nrm_l.append([0.0, 1.0, 0.0])
            uv_l.append([0.5 + 0.5 * ca, 0.5 + 0.5 * sa])
        for i in range(segs):
            idx_l.extend([c_idx, ring_start + i + 1, ring_start + i])

    if cap_bot and rb > 0.003:
        c_idx = len(pos_l)
        pos_l.append([cx, cy - hh, cz])
        nrm_l.append([0.0, -1.0, 0.0])
        uv_l.append([0.5, 0.5])
        ring_start = len(pos_l)
        for i in range(segs + 1):
            ang = (float(i) / float(segs)) * 2.0 * math.pi
            ca, sa = math.cos(ang), math.sin(ang)
            pos_l.append([cx + rb * ca, cy - hh, cz + rb * sa])
            nrm_l.append([0.0, -1.0, 0.0])
            uv_l.append([0.5 + 0.5 * ca, 0.5 + 0.5 * sa])
        for i in range(segs):
            idx_l.extend([c_idx, ring_start + i, ring_start + i + 1])

    return (
        np.asarray(pos_l, dtype=np.float32),
        np.asarray(nrm_l, dtype=np.float32),
        np.asarray(uv_l, dtype=np.float32),
        np.asarray(idx_l, dtype=np.uint32),
    )


def _make_sphere_geometry(
    center: tuple[float, float, float],
    radius: float,
    lat_segs: int = 8,
    lon_segs: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return smooth outward-facing UV sphere geometry for warm alabaster pendant globes."""
    cx, cy, cz = center
    r = max(float(radius), 0.005)
    lats = max(4, int(lat_segs))
    lons = max(6, int(lon_segs))
    pos_l: list[list[float]] = []
    nrm_l: list[list[float]] = []
    uv_l: list[list[float]] = []
    idx_l: list[int] = []

    for iy in range(lats + 1):
        vf = float(iy) / float(lats)
        phi = vf * math.pi
        sp, cp = math.sin(phi), math.cos(phi)
        for ix in range(lons + 1):
            uf = float(ix) / float(lons)
            theta = uf * 2.0 * math.pi
            nx = sp * math.cos(theta)
            ny = cp
            nz = sp * math.sin(theta)
            pos_l.append([cx + r * nx, cy + r * ny, cz + r * nz])
            nrm_l.append([nx, ny, nz])
            uv_l.append([uf, vf])

    stride = lons + 1
    for iy in range(lats):
        for ix in range(lons):
            a = iy * stride + ix
            b = a + 1
            c = a + stride + 1
            d = a + stride
            if iy != 0:
                idx_l.extend([a, b, c])
            if iy != lats - 1:
                idx_l.extend([a, c, d])

    return (
        np.asarray(pos_l, dtype=np.float32),
        np.asarray(nrm_l, dtype=np.float32),
        np.asarray(uv_l, dtype=np.float32),
        np.asarray(idx_l, dtype=np.uint32),
    )


def _make_pleated_curtain_geometry(
    center_base_y: tuple[float, float, float],
    tangent: tuple[float, float, float],
    inward_normal: tuple[float, float, float],
    width_m: float,
    height_m: float,
    pleats: int = 3,
    pleat_depth_m: float = 0.028,
    cols: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return single-sided inward-facing pleated vertical drape panel geometry."""
    cx, y_bot, cz = center_base_y
    t_vec = np.asarray(tangent, dtype=np.float32)
    t_vec = t_vec / max(float(np.linalg.norm(t_vec)), 1e-6)
    y_vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    n_vec = np.asarray(inward_normal, dtype=np.float32)
    n_vec = n_vec / max(float(np.linalg.norm(n_vec)), 1e-6)
    if float(np.dot(np.cross(t_vec, y_vec), n_vec)) < 0.0:
        t_vec = -t_vec

    hw = max(float(width_m), 0.06) * 0.5
    h = max(float(height_m), 0.20)
    nc = max(6, int(cols))
    pos_l: list[list[float]] = []
    nrm_l: list[list[float]] = []
    uv_l: list[list[float]] = []
    idx_l: list[int] = []

    freq = float(pleats) * 2.0 * math.pi
    for row_i, y_off in enumerate((0.0, h)):
        v_coord = 1.0 if row_i == 0 else 0.0
        # Slight relaxed fullness flare toward bottom hem
        amp = pleat_depth_m * (1.12 if row_i == 0 else 0.88)
        for ci in range(nc + 1):
            u_frac = float(ci) / float(nc)
            u_m = (u_frac - 0.5) * (2.0 * hw)
            phase = u_frac * freq
            n_off = amp * (0.5 + 0.5 * math.sin(phase))
            d_wave = (amp * 0.5 * freq / max(width_m, 0.06)) * math.cos(phase)
            pt = np.array([cx, y_bot + y_off, cz], dtype=np.float32) + t_vec * u_m + n_vec * n_off
            # Softly tilt normal with pleat fold (weight clamped so folds stay silky-soft)
            rn = n_vec - t_vec * (float(np.clip(d_wave, -0.85, 0.85)) * 0.55)
            rn = rn / max(float(np.linalg.norm(rn)), 1e-6)
            pos_l.append([float(pt[0]), float(pt[1]), float(pt[2])])
            nrm_l.append([float(rn[0]), float(rn[1]), float(rn[2])])
            uv_l.append([u_frac * width_m * 1.4, v_coord * h * 0.9])

    stride = nc + 1
    for ci in range(nc):
        b0 = ci
        b1 = ci + 1
        t0 = stride + ci
        t1 = stride + ci + 1
        # Verify outward inward-normal CCW winding
        p0 = np.asarray(pos_l[b0], dtype=np.float32)
        p1 = np.asarray(pos_l[b1], dtype=np.float32)
        p2 = np.asarray(pos_l[t1], dtype=np.float32)
        if float(np.dot(np.cross(p1 - p0, p2 - p0), n_vec)) >= 0.0:
            idx_l.extend([b0, b1, t1, b0, t1, t0])
        else:
            idx_l.extend([b0, t1, b1, b0, t0, t1])

    return (
        np.asarray(pos_l, dtype=np.float32),
        np.asarray(nrm_l, dtype=np.float32),
        np.asarray(uv_l, dtype=np.float32),
        np.asarray(idx_l, dtype=np.uint32),
    )


def _tileable_value_noise(size: int, grid_u: int, grid_v: int, seed: int) -> np.ndarray:
    """Generate smooth periodic tileable 2D value noise in [0, 1] using quintic smoothstep."""
    rng = np.random.default_rng(seed)
    gu = max(2, int(grid_u))
    gv = max(2, int(grid_v))
    lat = rng.random((gv, gu), dtype=np.float32)

    us = np.linspace(0.0, float(gu), size, endpoint=False, dtype=np.float32)
    vs = np.linspace(0.0, float(gv), size, endpoint=False, dtype=np.float32)
    u0 = np.floor(us).astype(np.int32) % gu
    v0 = np.floor(vs).astype(np.int32) % gv
    u1 = (u0 + 1) % gu
    v1 = (v0 + 1) % gv
    fu = us - np.floor(us)
    fv = vs - np.floor(vs)
    # Smoothstep curve for seamless derivative-free organic interpolation
    su = fu * fu * (3.0 - 2.0 * fu)
    sv = fv * fv * (3.0 - 2.0 * fv)

    c00 = lat[v0[:, None], u0[None, :]]
    c10 = lat[v0[:, None], u1[None, :]]
    c01 = lat[v1[:, None], u0[None, :]]
    c11 = lat[v1[:, None], u1[None, :]]
    top = c00 + (c10 - c00) * su[None, :]
    bot = c01 + (c11 - c01) * su[None, :]
    return (top + (bot - top) * sv[:, None]).astype(np.float32)


def _tileable_fbm(
    size: int,
    octaves: Sequence[tuple[int, int, float]],
    seed: int,
) -> np.ndarray:
    """Combine multiple periodic value-noise octaves `(grid_u, grid_v, weight)` normalized to [0, 1]."""
    acc = np.zeros((size, size), dtype=np.float32)
    w_sum = 0.0
    for oi, (gu, gv, weight) in enumerate(octaves):
        acc += _tileable_value_noise(size, gu, gv, seed + oi * 101) * float(weight)
        w_sum += float(weight)
    if w_sum > 1e-6:
        acc /= w_sum
    lo = float(acc.min())
    hi = float(acc.max())
    if hi - lo > 1e-5:
        acc = (acc - lo) / (hi - lo)
    else:
        acc.fill(0.5)
    return acc


def _canonical_proc_kind(kind: str) -> str:
    if kind in ("cabinet", "matte", "lacquer"):
        return "lacquer"
    if kind in ("marble", "stone"):
        return "marble"
    if kind in ("fabric", "wood", "metal", "sky_daylight"):
        return kind
    return "lacquer"


def _synthesize_procedural_pbr_maps(
    kind: str,
    color_rgb: tuple[int, int, int],
    roughness: float,
    metallic: float,
    size: int = 128,
) -> PBRMaterialMaps:
    """Generate compact tileable organic matte PBR maps using multi-octave value noise/fBM (zero sine stripes)."""
    canon = _canonical_proc_kind(kind)
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    base_col = np.array(color_rgb, dtype=np.float32)
    seed_base = (color_rgb[0] * 73 + color_rgb[1] * 151 + color_rgb[2] * 283) % 10000

    if canon == "sky_daylight":
        # Vivid natural daylight sky gradient: crisp cerulean top (v=0) to warm bright horizon (v=1)
        sky_top = np.array([110.0, 174.0, 238.0], dtype=np.float32)
        sky_mid = np.array([168.0, 210.0, 245.0], dtype=np.float32)
        sky_bot = np.array([228.0, 238.0, 246.0], dtype=np.float32)
        t_top = np.clip(v / 0.55, 0.0, 1.0)[..., None]
        t_bot = np.clip((v - 0.55) / 0.45, 0.0, 1.0)[..., None]
        grad = np.where(
            v[..., None] < 0.55,
            sky_top * (1.0 - t_top) + sky_mid * t_top,
            sky_mid * (1.0 - t_bot) + sky_bot * t_bot,
        )
        # Soft sunlit high-altitude cloud wisps via low-frequency fBM
        cloud = _tileable_fbm(size, [(3, 2, 0.55), (6, 4, 0.30), (12, 8, 0.15)], seed=42)
        wisp = np.clip((cloud - 0.48) * 1.85, 0.0, 1.0)[..., None] * (1.0 - 0.35 * v[..., None])
        grad = np.clip(grad + wisp * np.array([18.0, 20.0, 22.0], dtype=np.float32), 0, 255).astype(np.uint8)
        nrm = np.full((size, size, 3), [128, 128, 255], dtype=np.uint8)
        mr = np.full((size, size, 3), [255, 230, 0], dtype=np.uint8)
        ao = np.full((size, size, 3), 255, dtype=np.uint8)
        return PBRMaterialMaps("window_sky_daylight", grad, nrm, mr, ao)

    if canon == "fabric":
        # Soft matte woven boucle/linen: fine organic diffuse speckle, silky-low normal relief, zero stripes/plaid
        coarse = _tileable_fbm(size, [(6, 6, 0.45), (14, 14, 0.35), (28, 28, 0.20)], seed=seed_base + 11)
        speckle = _tileable_value_noise(size, 52, 52, seed=seed_base + 37)
        h_field = 0.65 * coarse + 0.35 * speckle
        shade = 0.980 + 0.040 * (h_field - 0.5)  # ~4% subtle organic variation
        albedo = np.clip(base_col[None, None, :] * shade[..., None], 16, 252).astype(np.uint8)
        n_strength = 0.13
        r_var = 0.04
        r_target = float(np.clip(roughness, 0.85, 0.92))
        m_target = float(np.clip(metallic, 0.0, 0.04))
    elif canon == "wood":
        # Natural warm oak/walnut grain: gentle elongated organic fBM along primary axis, zero corrugated lines
        warp = _tileable_fbm(size, [(3, 3, 0.60), (6, 6, 0.40)], seed=seed_base + 23)
        grain_a = _tileable_fbm(size, [(4, 24, 0.55), (8, 42, 0.30), (16, 64, 0.15)], seed=seed_base + 53)
        grain_b = _tileable_fbm(size, [(3, 14, 0.70), (6, 28, 0.30)], seed=seed_base + 89)
        # Softly blend grain layers modulated by low-frequency organic warp (no periodic sine waves)
        h_field = np.clip(0.55 * grain_a + 0.30 * grain_b + 0.15 * warp, 0.0, 1.0)
        shade = 0.975 + 0.050 * (h_field - 0.5)  # ~5% subtle warm grain variation
        albedo = np.clip(base_col[None, None, :] * shade[..., None], 14, 248).astype(np.uint8)
        n_strength = 0.32
        r_var = 0.05
        r_target = float(np.clip(roughness, 0.42, 0.56))
        m_target = float(np.clip(metallic, 0.0, 0.08))
    elif canon == "marble":
        # Soft organic wispy veins using domain-warped low-frequency periodic fBM
        wx = _tileable_fbm(size, [(3, 3, 0.55), (6, 6, 0.30), (12, 12, 0.15)], seed=seed_base + 131)
        wy = _tileable_fbm(size, [(4, 4, 0.55), (8, 8, 0.30), (14, 14, 0.15)], seed=seed_base + 193)
        base_f = _tileable_fbm(size, [(3, 3, 0.50), (7, 7, 0.35), (15, 15, 0.15)], seed=seed_base + 241)
        ridge = np.abs((0.55 * wx + 0.45 * wy) - 0.50) * 2.0
        vein = np.power(np.clip(1.0 - ridge * 2.4, 0.0, 1.0), 2.8)
        h_field = np.clip(0.75 * base_f + 0.25 * (1.0 - vein), 0.0, 1.0)
        vein_col = np.array([176.0, 178.0, 182.0], dtype=np.float32)
        base_mod = base_col[None, None, :] * (0.985 + 0.030 * (base_f[..., None] - 0.5))
        albedo = np.clip(
            base_mod * (1.0 - 0.24 * vein[..., None]) + vein_col[None, None, :] * (0.24 * vein[..., None]),
            24,
            252,
        ).astype(np.uint8)
        n_strength = 0.22
        r_var = 0.04
        r_target = float(np.clip(roughness, 0.22, 0.32))
        m_target = float(np.clip(metallic, 0.02, 0.08))
    elif canon == "metal":
        # Fine subtle brushed steel/brass micro-grain with zero banding
        brush = _tileable_fbm(size, [(6, 48, 0.50), (12, 64, 0.30), (24, 64, 0.20)], seed=seed_base + 307)
        h_field = brush
        shade = 0.986 + 0.028 * (h_field - 0.5)  # ~2.8% micro-grain variation
        albedo = np.clip(base_col[None, None, :] * shade[..., None], 24, 250).astype(np.uint8)
        n_strength = 0.20
        r_var = 0.04
        r_target = float(np.clip(roughness, 0.25, 0.36))
        m_target = float(np.clip(metallic, 0.78, 0.88))
    else:
        # Near-smooth architectural satin lacquer (subtle 1.5% micro-variation)
        micro = _tileable_fbm(size, [(5, 5, 0.45), (12, 12, 0.35), (28, 28, 0.20)], seed=seed_base + 401)
        h_field = micro
        shade = 0.992 + 0.016 * (h_field - 0.5)  # ~1.6% micro-variation
        albedo = np.clip(base_col[None, None, :] * shade[..., None], 18, 250).astype(np.uint8)
        n_strength = 0.20
        r_var = 0.025
        r_target = float(np.clip(roughness, 0.55, 0.65))
        m_target = float(np.clip(metallic, 0.0, 0.06))

    # Synthesize gentle tangent-space normal from smooth organic height field
    gx = np.roll(h_field, -1, axis=1) - np.roll(h_field, 1, axis=1)
    gy = np.roll(h_field, -1, axis=0) - np.roll(h_field, 1, axis=0)
    nx = -gx * n_strength
    ny = gy * n_strength
    nz = np.ones_like(h_field)
    ln = np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-5)
    nrm = np.empty((size, size, 3), dtype=np.uint8)
    nrm[..., 0] = np.clip((nx / ln * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    nrm[..., 1] = np.clip((ny / ln * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    nrm[..., 2] = np.clip((nz / ln * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)

    r_map = np.clip(r_target + r_var * (0.5 - h_field), 0.14, 0.96)
    mr = np.zeros((size, size, 3), dtype=np.uint8)
    mr[..., 0] = 255
    mr[..., 1] = np.clip(r_map * 255.0, 0, 255).astype(np.uint8)
    mr[..., 2] = int(np.clip(m_target * 255.0, 0, 245))

    ao_val = np.clip((0.95 + 0.05 * h_field) * 255.0, 210, 255).astype(np.uint8)
    ao = np.repeat(ao_val[..., None], 3, axis=-1)
    return PBRMaterialMaps(f"proc_{canon}", albedo, nrm, mr, ao)


def _merge_boxes(
    boxes: Sequence[tuple[tuple[float, float, float], tuple[float, float, float]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pos_l, nrm_l, uv_l, idx_l = [], [], [], []
    offset = 0
    for c, s in boxes:
        p, n, u, i = _make_box_geometry(c, s)
        pos_l.append(p)
        nrm_l.append(n)
        uv_l.append(u)
        idx_l.append(i + offset)
        offset += p.shape[0]
    return (
        np.concatenate(pos_l, axis=0),
        np.concatenate(nrm_l, axis=0),
        np.concatenate(uv_l, axis=0),
        np.concatenate(idx_l, axis=0),
    )


def _srgb_to_linear(c_srgb: float) -> float:
    """Convert normalized sRGB channel [0, 1] to linear RGB per IEC 61966-2-1 (glTF 2.0 & USD spec)."""
    c = min(1.0, max(0.0, float(c_srgb)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _linear_to_srgb(c_lin: float) -> float:
    """Convert normalized linear RGB channel [0, 1] back to sRGB [0, 1]."""
    c = min(1.0, max(0.0, float(c_lin)))
    return c * 12.92 if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055


class _GLBBuilder:
    """Minimal, spec-compliant binary glTF 2.0 builder with embedded PNG PBR textures."""

    def __init__(self) -> None:
        self._bin = bytearray()
        self._buffer_views: list[dict[str, Any]] = []
        self._accessors: list[dict[str, Any]] = []
        self._images: list[dict[str, Any]] = []
        self._textures: list[dict[str, Any]] = []
        self._samplers: list[dict[str, Any]] = [
            {
                "magFilter": 9729,  # LINEAR
                "minFilter": 9987,  # LINEAR_MIPMAP_LINEAR
                "wrapS": 33071,  # CLAMP_TO_EDGE
                "wrapT": 33071,  # CLAMP_TO_EDGE
            },
            {
                "magFilter": 9729,  # LINEAR
                "minFilter": 9987,  # LINEAR_MIPMAP_LINEAR
                "wrapS": 10497,  # REPEAT (for tileable procedural furniture PBR textures)
                "wrapT": 10497,  # REPEAT
            },
        ]
        self._materials: list[dict[str, Any]] = []
        self._meshes: list[dict[str, Any]] = []
        self._nodes: list[dict[str, Any]] = []
        self._proc_tex_cache: dict[str, tuple[int, int, int, int]] = {}
        self._proc_mat_cache: dict[tuple[str, tuple[int, int, int], int, int], int] = {}

    def _align4(self) -> None:
        rem = len(self._bin) % 4
        if rem:
            self._bin.extend(b"\x00" * (4 - rem))

    def _add_buffer_view(self, data: bytes, target: int | None = None) -> int:
        self._align4()
        offset = len(self._bin)
        self._bin.extend(data)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if target is not None:
            bv["target"] = target
        idx = len(self._buffer_views)
        self._buffer_views.append(bv)
        return idx

    def _add_accessor(self, arr: np.ndarray, comp_type: int, acc_type: str, target: int, compute_minmax: bool = False) -> int:
        bv_idx = self._add_buffer_view(arr.tobytes(order="C"), target=target)
        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "byteOffset": 0,
            "componentType": comp_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if compute_minmax:
            acc["min"] = [float(v) for v in arr.min(axis=0)]
            acc["max"] = [float(v) for v in arr.max(axis=0)]
        idx = len(self._accessors)
        self._accessors.append(acc)
        return idx

    def add_png_texture(self, rgb_u8: np.ndarray, sampler: int = 0) -> int:
        raw = _png_bytes(rgb_u8, compress_level=6)
        bv_idx = self._add_buffer_view(raw)
        img_idx = len(self._images)
        self._images.append({"bufferView": bv_idx, "mimeType": "image/png"})
        tex_idx = len(self._textures)
        self._textures.append({"sampler": sampler, "source": img_idx})
        return tex_idx

    def add_jpeg_texture(self, rgb_u8: np.ndarray, sampler: int = 0, quality: int = 88) -> int:
        raw = _jpeg_bytes(rgb_u8, quality=quality)
        bv_idx = self._add_buffer_view(raw)
        img_idx = len(self._images)
        self._images.append({"bufferView": bv_idx, "mimeType": "image/jpeg"})
        tex_idx = len(self._textures)
        self._textures.append({"sampler": sampler, "source": img_idx})
        return tex_idx

    def add_pbr_material(
        self,
        pbr: PBRMaterialMaps,
        double_sided: bool = False,
        sampler: int = 0,
        emissive_factor: tuple[float, float, float] | None = None,
        use_jpeg_base_color: bool = False,
        material_name: str | None = None,
    ) -> int:
        def _cap_dim(arr: np.ndarray, max_dim: int) -> np.ndarray:
            h, w = arr.shape[:2]
            if max(h, w) <= max_dim:
                return arr
            scale = float(max_dim) / float(max(h, w))
            nw = max(16, int(round(w * scale)))
            nh = max(16, int(round(h * scale)))
            return np.asarray(Image.fromarray(arr).resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.uint8)

        if use_jpeg_base_color:
            base_tex = self.add_jpeg_texture(pbr.base_color, sampler=sampler, quality=88)
            norm_tex = self.add_png_texture(_cap_dim(pbr.normal_map, 512), sampler=sampler)
            mr_tex = self.add_png_texture(_cap_dim(pbr.metallic_roughness, 256), sampler=sampler)
            occ_tex = self.add_png_texture(_cap_dim(pbr.occlusion, 256), sampler=sampler)
        else:
            base_tex = self.add_png_texture(pbr.base_color, sampler=sampler)
            norm_tex = self.add_png_texture(pbr.normal_map, sampler=sampler)
            mr_tex = self.add_png_texture(pbr.metallic_roughness, sampler=sampler)
            occ_tex = self.add_png_texture(pbr.occlusion, sampler=sampler)
        mat: dict[str, Any] = {
            "name": material_name if material_name is not None else f"mat_{pbr.name}",
            "doubleSided": bool(double_sided),
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": base_tex},
                "metallicRoughnessTexture": {"index": mr_tex},
                "metallicFactor": 1.0,
                "roughnessFactor": 1.0,
            },
            "normalTexture": {"index": norm_tex, "scale": 1.0},
            "occlusionTexture": {"index": occ_tex, "strength": 0.85},
        }
        if emissive_factor is not None:
            mat["emissiveTexture"] = {"index": base_tex}
            mat["emissiveFactor"] = [round(float(c), 4) for c in emissive_factor]
        idx = len(self._materials)
        self._materials.append(mat)
        return idx

    def _get_or_create_neutral_proc_textures(self, canon: str) -> tuple[int, int, int, int]:
        """Bake ONE shared neutral white/grayscale fBM swatch texture set per canonical material kind."""
        if canon in self._proc_tex_cache:
            return self._proc_tex_cache[canon]
        # Centered at (245, 245, 245) so subtle organic variation multiplies cleanly with exact baseColorFactor
        ref_r = {"fabric": 0.88, "wood": 0.48, "marble": 0.27, "metal": 0.30, "lacquer": 0.60}.get(canon, 0.60)
        pbr = _synthesize_procedural_pbr_maps(canon, (245, 245, 245), ref_r, 0.0, size=128)
        # Re-normalize MR green around 245/255 and blue to 255 so per-material factors set exact roughness/metallic
        g_raw = pbr.metallic_roughness[..., 1].astype(np.float32)
        g_centered = np.clip(245.0 + (g_raw - float(np.mean(g_raw))) * 0.85, 224.0, 255.0).astype(np.uint8)
        mr_neutral = np.empty_like(pbr.metallic_roughness)
        mr_neutral[..., 0] = 255
        mr_neutral[..., 1] = g_centered
        mr_neutral[..., 2] = 255
        base_tex = self.add_png_texture(pbr.base_color, sampler=1)
        norm_tex = self.add_png_texture(pbr.normal_map, sampler=1)
        mr_tex = self.add_png_texture(mr_neutral, sampler=1)
        occ_tex = self.add_png_texture(pbr.occlusion, sampler=1)
        tex_tuple = (base_tex, norm_tex, mr_tex, occ_tex)
        self._proc_tex_cache[canon] = tex_tuple
        return tex_tuple

    def add_procedural_pbr_material(
        self,
        name: str,
        kind: str,
        color_rgb: tuple[int, int, int],
        roughness: float = 0.60,
        metallic: float = 0.04,
        double_sided: bool = False,
        emissive_factor: tuple[float, float, float] | None = None,
        material_name: str | None = None,
    ) -> int:
        canon = _canonical_proc_kind(kind)
        if emissive_factor is not None or canon == "sky_daylight":
            pbr = _synthesize_procedural_pbr_maps(canon, color_rgb, roughness, metallic, size=128)
            pbr.name = name
            return self.add_pbr_material(
                pbr,
                double_sided=double_sided,
                sampler=1,
                emissive_factor=emissive_factor,
                material_name=material_name,
            )

        rgb_exact = (
            int(min(255, max(0, round(float(color_rgb[0]))))),
            int(min(255, max(0, round(float(color_rgb[1]))))),
            int(min(255, max(0, round(float(color_rgb[2]))))),
        )
        r_key = int(round(float(np.clip(roughness, 0.05, 1.0)) * 100))
        m_key = int(round(float(np.clip(metallic, 0.0, 1.0)) * 100))
        key = (canon, rgb_exact, r_key, m_key)
        if key in self._proc_mat_cache:
            return self._proc_mat_cache[key]

        base_tex, norm_tex, mr_tex, occ_tex = self._get_or_create_neutral_proc_textures(canon)
        # Convert exact unquantized sRGB furniture color to glTF 2.0 linear baseColorFactor
        base_factor = [round(_srgb_to_linear(c / 255.0), 5) for c in rgb_exact] + [1.0]
        # Compensate slightly for neutral MR texture green channel centered at 245/255
        r_fac = round(float(np.clip(roughness / (245.0 / 255.0), 0.08, 1.0)), 4)
        m_fac = round(float(np.clip(metallic, 0.0, 1.0)), 4)
        mat: dict[str, Any] = {
            "name": material_name if material_name is not None else f"mat_{name}",
            "doubleSided": bool(double_sided),
            "pbrMetallicRoughness": {
                "baseColorFactor": base_factor,
                "baseColorTexture": {"index": base_tex},
                "metallicRoughnessTexture": {"index": mr_tex},
                "metallicFactor": m_fac,
                "roughnessFactor": r_fac,
            },
            "normalTexture": {"index": norm_tex, "scale": 1.0},
            "occlusionTexture": {"index": occ_tex, "strength": 0.85},
        }
        idx = len(self._materials)
        self._materials.append(mat)
        self._proc_mat_cache[key] = idx
        return idx

    def add_solid_material(
        self,
        name: str,
        rgba: tuple[float, float, float, float],
        roughness: float = 0.55,
        metallic: float = 0.04,
        alpha_blend: bool = False,
        double_sided: bool = False,
        emissive_factor: tuple[float, float, float] | None = None,
    ) -> int:
        mat: dict[str, Any] = {
            "name": name,
            "doubleSided": bool(double_sided),
            "pbrMetallicRoughness": {
                "baseColorFactor": [round(float(c), 4) for c in rgba],
                "metallicFactor": round(float(metallic), 4),
                "roughnessFactor": round(float(roughness), 4),
            },
        }
        if alpha_blend:
            mat["alphaMode"] = "BLEND"
        if emissive_factor is not None:
            mat["emissiveFactor"] = [round(float(c), 4) for c in emissive_factor]
        idx = len(self._materials)
        self._materials.append(mat)
        return idx

    def add_mesh_node(
        self,
        name: str,
        positions: np.ndarray,
        normals: np.ndarray,
        uvs: np.ndarray,
        indices: np.ndarray,
        material_idx: int,
        extras: dict[str, Any] | None = None,
    ) -> int:
        _check_finite_mesh(positions, normals, uvs)
        pos_f = np.ascontiguousarray(positions, dtype=np.float32)
        nrm_f = np.ascontiguousarray(normals, dtype=np.float32)
        uv_f = np.ascontiguousarray(uvs, dtype=np.float32)
        idx_u = np.ascontiguousarray(indices, dtype=np.uint32)

        acc_pos = self._add_accessor(pos_f, 5126, "VEC3", 34962, compute_minmax=True)
        acc_nrm = self._add_accessor(nrm_f, 5126, "VEC3", 34962)
        acc_uv = self._add_accessor(uv_f, 5126, "VEC2", 34962)
        acc_idx = self._add_accessor(idx_u, 5125, "SCALAR", 34963)

        mesh_idx = len(self._meshes)
        self._meshes.append(
            {
                "name": name,
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": acc_pos,
                            "NORMAL": acc_nrm,
                            "TEXCOORD_0": acc_uv,
                        },
                        "indices": acc_idx,
                        "material": material_idx,
                    }
                ],
            }
        )
        node: dict[str, Any] = {"name": name, "mesh": mesh_idx}
        if extras is not None:
            node["extras"] = extras
        node_idx = len(self._nodes)
        self._nodes.append(node)
        return node_idx

    def add_multipart_mesh_node(
        self,
        name: str,
        primitives_data: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]],
        extras: dict[str, Any] | None = None,
    ) -> int:
        prims = []
        for pos, nrm, uv, idxs, mat_idx in primitives_data:
            _check_finite_mesh(pos, nrm, uv)
            acc_pos = self._add_accessor(np.ascontiguousarray(pos, np.float32), 5126, "VEC3", 34962, compute_minmax=True)
            acc_nrm = self._add_accessor(np.ascontiguousarray(nrm, np.float32), 5126, "VEC3", 34962)
            acc_uv = self._add_accessor(np.ascontiguousarray(uv, np.float32), 5126, "VEC2", 34962)
            acc_idx = self._add_accessor(np.ascontiguousarray(idxs, np.uint32), 5125, "SCALAR", 34963)
            prims.append(
                {
                    "attributes": {"POSITION": acc_pos, "NORMAL": acc_nrm, "TEXCOORD_0": acc_uv},
                    "indices": acc_idx,
                    "material": mat_idx,
                }
            )
        mesh_idx = len(self._meshes)
        self._meshes.append({"name": name, "primitives": prims})
        node: dict[str, Any] = {"name": name, "mesh": mesh_idx}
        if extras is not None:
            node["extras"] = extras
        node_idx = len(self._nodes)
        self._nodes.append(node)
        return node_idx

    def build(self, root_name: str, root_extras: dict[str, Any], child_indices: list[int]) -> bytes:
        root_idx = len(self._nodes)
        self._nodes.append(
            {
                "name": root_name,
                "children": child_indices,
                "extras": root_extras,
            }
        )
        gltf: dict[str, Any] = {
            "asset": {"version": "2.0", "generator": "RoomTwin-3D-Engine/1.0.0"},
            "scene": 0,
            "scenes": [{"name": "RoomScene", "nodes": [root_idx]}],
            "nodes": self._nodes,
            "meshes": self._meshes,
            "materials": self._materials,
            "textures": self._textures,
            "images": self._images,
            "samplers": self._samplers,
            "accessors": self._accessors,
            "bufferViews": self._buffer_views,
            "buffers": [{"byteLength": len(self._bin)}],
        }
        # Omit empty arrays per glTF 2.0 best practices
        for key in ("textures", "images", "samplers"):
            if not gltf[key]:
                del gltf[key]

        json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
        # Pad JSON chunk with ASCII spaces to 4-byte boundary
        j_pad = (4 - (len(json_bytes) % 4)) % 4
        if j_pad:
            json_bytes += b" " * j_pad

        # Pad BIN chunk with zero bytes to 4-byte boundary
        b_pad = (4 - (len(self._bin) % 4)) % 4
        if b_pad:
            self._bin.extend(b"\x00" * b_pad)

        total_length = 12 + 8 + len(json_bytes) + 8 + len(self._bin)
        header = struct.pack("<III", 0x46546C67, 2, total_length)  # magic 'glTF', version 2
        j_header = struct.pack("<II", len(json_bytes), 0x4E4F534A)  # 'JSON'
        b_header = struct.pack("<II", len(self._bin), 0x004E4942)  # 'BIN\x00'
        return header + j_header + json_bytes + b_header + bytes(self._bin)


def _export_room_glb(scene: RoomScene, out_path: Path, measurements: dict[str, Any]) -> tuple[int, int]:
    """Export binary glTF 2.0 room.glb and return (vertex_count, triangle_count)."""
    builder = _GLBBuilder()
    children: list[int] = []
    vert_total = 0
    tri_total = 0

    poly = scene.floor_polygon_xz
    ceil_h = scene.ceiling_height_m
    xs = [p[0] for p in poly]
    zs = [p[1] for p in poly]
    x0, x1 = min(xs), max(xs)
    z0, z1 = min(zs), max(zs)
    span_x = max(x1 - x0, 0.01)
    span_z = max(z1 - z0, 0.01)
    tris = _ear_clip_triangulate_xz(poly)

    # 1. Floor (Y = 0.0, inward normal +Y, CCW viewed from +Y)
    f_pos = np.array([[x, 0.0, z] for x, z in poly], dtype=np.float32)
    f_nrm = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (len(poly), 1))
    f_uv = np.array([[(x - x0) / span_x, (z - z0) / span_z] for x, z in poly], dtype=np.float32)
    f_idx: list[int] = []
    for a, b, c in tris:
        pa, pb, pc = f_pos[a], f_pos[b], f_pos[c]
        cross_y = float(np.cross(pb - pa, pc - pa)[1])
        if cross_y >= 0.0:
            f_idx.extend([a, b, c])
        else:
            f_idx.extend([a, c, b])
    f_idx_arr = np.asarray(f_idx, dtype=np.uint32)
    f_mat = (
        builder.add_pbr_material(scene.surface_maps["floor"], double_sided=False, use_jpeg_base_color=True)
        if "floor" in scene.surface_maps
        else builder.add_solid_material("mat_floor", (0.68, 0.54, 0.39, 1.0), roughness=0.45)
    )
    children.append(
        builder.add_mesh_node(
            "floor",
            f_pos,
            f_nrm,
            f_uv,
            f_idx_arr,
            f_mat,
            extras={
                "entity_type": "floor",
                "area_m2": measurements["summary"]["floor_area_m2"],
            },
        )
    )
    vert_total += len(f_pos)
    tri_total += len(f_idx_arr) // 3

    # 2. Ceiling (Y = ceil_h, inward normal -Y)
    c_pos = np.array([[x, ceil_h, z] for x, z in poly], dtype=np.float32)
    c_nrm = np.tile(np.array([[0.0, -1.0, 0.0]], dtype=np.float32), (len(poly), 1))
    c_uv = np.array([[(x - x0) / span_x, (z - z0) / span_z] for x, z in poly], dtype=np.float32)
    c_idx: list[int] = []
    for a, b, c in tris:
        pa, pb, pc = c_pos[a], c_pos[b], c_pos[c]
        cross_y = float(np.cross(pb - pa, pc - pa)[1])
        if cross_y <= 0.0:
            c_idx.extend([a, b, c])
        else:
            c_idx.extend([a, c, b])
    c_idx_arr = np.asarray(c_idx, dtype=np.uint32)
    c_mat = (
        builder.add_pbr_material(scene.surface_maps["ceiling"], double_sided=False, use_jpeg_base_color=True)
        if "ceiling" in scene.surface_maps
        else builder.add_solid_material("mat_ceiling", (0.91, 0.90, 0.88, 1.0), roughness=0.90)
    )
    children.append(
        builder.add_mesh_node(
            "ceiling",
            c_pos,
            c_nrm,
            c_uv,
            c_idx_arr,
            c_mat,
            extras={
                "entity_type": "ceiling",
                "area_m2": measurements["summary"]["floor_area_m2"],
                "height_m": measurements["summary"]["ceiling_height_m"],
            },
        )
    )
    vert_total += len(c_pos)
    tri_total += len(c_idx_arr) // 3

    # 3. Structural Walls (doubleSided=false, inward-facing CCW winding!)
    for wall in scene.walls:
        x1, z1 = wall.start_xz
        x2, z2 = wall.end_xz
        p0 = np.array([x1, 0.0, z1], dtype=np.float32)
        p1 = np.array([x2, 0.0, z2], dtype=np.float32)
        p2 = np.array([x2, ceil_h, z2], dtype=np.float32)
        p3 = np.array([x1, ceil_h, z1], dtype=np.float32)
        w_pos = np.stack([p0, p1, p2, p3], axis=0)
        wnrm = np.asarray(wall.inward_normal, dtype=np.float32)
        w_nrm = np.tile(wnrm[None, :], (4, 1))
        # Match texture_pbr.py: row 0 (v=0) is ceiling Y=ceil_h; row H-1 (v=1) is floor Y=0
        w_uv = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
        # Verify triangle normal agrees with inward_normal
        tri_n = np.cross(p1 - p0, p2 - p0)
        if float(np.dot(tri_n, wnrm)) >= 0.0:
            w_idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
        else:
            w_idx = np.array([0, 2, 1, 0, 3, 2], dtype=np.uint32)

        w_mat = (
            builder.add_pbr_material(scene.surface_maps[wall.wall_id], double_sided=False, use_jpeg_base_color=True)
            if wall.wall_id in scene.surface_maps
            else builder.add_solid_material(f"mat_{wall.wall_id}", (0.86, 0.84, 0.80, 1.0), roughness=0.84)
        )
        children.append(
            builder.add_mesh_node(
                wall.wall_id,
                w_pos,
                w_nrm,
                w_uv,
                w_idx,
                w_mat,
                extras={
                    "entity_type": "wall",
                    "entity_id": wall.wall_id,
                    "length_m": wall.length_m,
                    "height_m": wall.height_m,
                    "area_m2": wall.area_m2,
                    "inward_normal": list(wall.inward_normal),
                },
            )
        )
        vert_total += 4
        tri_total += 2

    # 4. 3D Architectural Trim (Baseboards + Dollhouse Wall Top-Caps)
    trim_mat = builder.add_procedural_pbr_material("trim_baseboard", "lacquer", (238, 236, 230), roughness=0.58, metallic=0.02)
    cap_mat = builder.add_procedural_pbr_material("wall_top_cap", "lacquer", (222, 218, 210), roughness=0.60, metallic=0.02)
    base_d = max(0.010, ceil_h * 0.0056)  # ~0.015 m at 2.70 m ceiling
    base_h = max(0.060, ceil_h * 0.035)   # ~0.095 m
    cap_thick = max(0.060, ceil_h * 0.0444)  # ~0.120 m architectural wall thickness
    cap_h = max(0.025, ceil_h * 0.016)       # ~0.043 m cap height

    doors_by_wall: dict[int, list[tuple[float, float]]] = {}
    for op in scene.openings:
        if op.opening_type == "door":
            doors_by_wall.setdefault(op.wall_index, []).append(
                (op.offset_along_wall_m, op.offset_along_wall_m + op.width_m)
            )

    for wall in scene.walls:
        x1, z1 = wall.start_xz
        tx, _, tz = wall.tangent
        nx, _, nz = wall.inward_normal

        # 4a. 3D Baseboard segments (split around floor-touching doors)
        door_spans = sorted(doors_by_wall.get(wall.index, []))
        segs: list[tuple[float, float]] = []
        cursor = 0.0
        for d0, d1 in door_spans:
            if d0 > cursor + 0.05:
                segs.append((cursor, min(d0, wall.length_m)))
            cursor = max(cursor, d1)
        if wall.length_m > cursor + 0.05:
            segs.append((cursor, wall.length_m))

        bb_prims = []
        for s0, s1 in segs:
            seg_len = s1 - s0
            mid_u = 0.5 * (s0 + s1)
            bc = (
                x1 + tx * mid_u + nx * (base_d * 0.5),
                base_h * 0.5,
                z1 + tz * mid_u + nz * (base_d * 0.5),
            )
            b_pos, b_nrm, b_uv, b_idx = _make_oriented_box_geometry(
                bc, wall.tangent, wall.inward_normal, (seg_len, base_h, base_d), uv_scale_m=0.85
            )
            bb_prims.append((b_pos, b_nrm, b_uv, b_idx, trim_mat))
            vert_total += len(b_pos)
            tri_total += len(b_idx) // 3

        if bb_prims:
            children.append(
                builder.add_multipart_mesh_node(
                    f"trim_baseboard_{wall.index}",
                    bb_prims,
                    extras={"entity_type": "trim", "wall_id": wall.wall_id},
                )
            )

        # 4b. 3D Dollhouse Wall Top-Cap (0.12 m thick slab at Y = ceil_h so walls never look paper-thin)
        mid_u = wall.length_m * 0.5
        cap_c = (
            x1 + tx * mid_u - nx * (cap_thick * 0.5),
            ceil_h - cap_h * 0.5,
            z1 + tz * mid_u - nz * (cap_thick * 0.5),
        )
        c_pos_b, c_nrm_b, c_uv_b, c_idx_b = _make_oriented_box_geometry(
            cap_c, wall.tangent, wall.inward_normal, (wall.length_m + cap_thick, cap_h, cap_thick), uv_scale_m=0.85
        )
        children.append(
            builder.add_mesh_node(
                f"trim_wall_cap_{wall.index}",
                c_pos_b,
                c_nrm_b,
                c_uv_b,
                c_idx_b,
                cap_mat,
                extras={"entity_type": "trim", "wall_id": wall.wall_id},
            )
        )
        vert_total += len(c_pos_b)
        tri_total += len(c_idx_b) // 3

    # 5. Deep Recessed 3D Architectural Openings (Windows with sky backdrop/mullions/sill, Doors with casing/panels/handle)
    glass_mat = builder.add_solid_material(
        "mat_window_glass",
        (0.84, 0.93, 0.98, 0.22),
        roughness=0.06,
        metallic=0.14,
        alpha_blend=True,
        double_sided=False,
    )
    sky_mat = builder.add_procedural_pbr_material(
        "window_sky_daylight",
        "sky_daylight",
        (168, 210, 245),
        roughness=0.90,
        metallic=0.0,
        double_sided=False,
        emissive_factor=(0.34, 0.40, 0.46),
        material_name="window_sky_daylight",
    )
    casing_mat = builder.add_procedural_pbr_material("opening_casing", "lacquer", (242, 240, 235), roughness=0.58, metallic=0.02)
    mullion_mat = builder.add_procedural_pbr_material("window_mullion", "lacquer", (236, 234, 230), roughness=0.58, metallic=0.04)
    door_wood_mat = builder.add_procedural_pbr_material("door_walnut", "wood", (116, 80, 54), roughness=0.46, metallic=0.04)
    door_panel_mat = builder.add_procedural_pbr_material("door_walnut_panel", "wood", (96, 65, 43), roughness=0.50, metallic=0.04)
    handle_brass_mat = builder.add_procedural_pbr_material("door_handle_brass", "metal", (204, 174, 102), roughness=0.28, metallic=0.86)

    curtain_linen_mat = builder.add_procedural_pbr_material(
        "window_curtain_linen",
        "fabric",
        (238, 234, 226),
        roughness=0.90,
        metallic=0.0,
        double_sided=False,
    )
    fixture_brass_mat = builder.add_procedural_pbr_material(
        "fixture_brass",
        "metal",
        (78, 66, 50),
        roughness=0.32,
        metallic=0.84,
        double_sided=False,
    )
    wall_by_id = {w.wall_id: w for w in scene.walls}
    curtain_idx = 0

    for op in scene.openings:
        tx, _, tz = op.tangent
        nx, _, nz = op.inward_normal
        cx, cy, cz = op.center_xyz
        hw = op.width_m * 0.5
        hh = op.height_m * 0.5

        if op.opening_type == "window":
            w_prims = []
            # Single-sided inward-facing daylight sky backing plane (named window_sky_* for mood tinting & cutaway)
            # Tuck edges cleanly behind the solid casing/sill so zero wall/foliage sliver shows
            sky_push = 0.006
            sky_hw = max(0.05, hw - 0.005)
            sky_bot = max(0.01, cy - hh - 0.024)
            sky_top = min(ceil_h - 0.01, cy + hh - 0.004)
            sp0 = np.array([cx - tx * sky_hw + nx * sky_push, sky_bot, cz - tz * sky_hw + nz * sky_push], dtype=np.float32)
            sp1 = np.array([cx + tx * sky_hw + nx * sky_push, sky_bot, cz + tz * sky_hw + nz * sky_push], dtype=np.float32)
            sp2 = np.array([cx + tx * sky_hw + nx * sky_push, sky_top, cz + tz * sky_hw + nz * sky_push], dtype=np.float32)
            sp3 = np.array([cx - tx * sky_hw + nx * sky_push, sky_top, cz - tz * sky_hw + nz * sky_push], dtype=np.float32)
            s_pos = np.stack([sp0, sp1, sp2, sp3], axis=0)
            s_nrm = np.tile(np.asarray(op.inward_normal, dtype=np.float32)[None, :], (4, 1))
            s_uv = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
            tri_n = np.cross(sp1 - sp0, sp2 - sp0)
            s_idx = np.array([0, 1, 2, 0, 2, 3] if float(np.dot(tri_n, op.inward_normal)) >= 0.0 else [0, 2, 1, 0, 3, 2], dtype=np.uint32)
            sky_suffix = op.opening_id.removeprefix("window_")
            children.append(
                builder.add_mesh_node(
                    f"window_sky_{sky_suffix}",
                    s_pos,
                    s_nrm,
                    s_uv,
                    s_idx,
                    sky_mat,
                    extras={
                        "entity_type": "window_sky",
                        "opening_id": op.opening_id,
                        "wall_id": op.wall_id,
                    },
                )
            )
            vert_total += 4
            tri_total += 2

            # Outer 3D casing frame (left, right, top, bottom)
            frame_w = min(0.055, op.width_m * 0.08)
            frame_d = 0.036
            fd_off = frame_d * 0.5
            frame_boxes = [
                # Left & right vertical jambs
                ((cx - tx * (hw - frame_w * 0.5) + nx * fd_off, cy, cz - tz * (hw - frame_w * 0.5) + nz * fd_off), (frame_w, op.height_m + frame_w * 0.6, frame_d), casing_mat),
                ((cx + tx * (hw - frame_w * 0.5) + nx * fd_off, cy, cz + tz * (hw - frame_w * 0.5) + nz * fd_off), (frame_w, op.height_m + frame_w * 0.6, frame_d), casing_mat),
                # Top header
                ((cx + nx * fd_off, cy + hh + frame_w * 0.25, cz + nz * fd_off), (op.width_m + frame_w * 0.8, frame_w, frame_d), casing_mat),
                # Protruding 3D window sill (seals bottom sky edge cleanly with zero bleed)
                ((cx + nx * 0.038, cy - hh - 0.008, cz + nz * 0.038), (op.width_m + 0.095, 0.040, 0.076), casing_mat),
                # Central vertical mullion & horizontal transom mullion
                ((cx + nx * 0.016, cy, cz + nz * 0.016), (0.028, op.height_m - frame_w, 0.024), mullion_mat),
                ((cx + nx * 0.016, cy + hh * 0.18, cz + nz * 0.016), (op.width_m - frame_w, 0.026, 0.024), mullion_mat),
            ]
            # Add extra vertical mullions for wide windows (> 1.8 m)
            if op.width_m >= 1.85:
                for off_m in (-op.width_m * 0.25, op.width_m * 0.25):
                    frame_boxes.append(
                        ((cx + tx * off_m + nx * 0.016, cy, cz + tz * off_m + nz * 0.016), (0.024, op.height_m - frame_w, 0.022), mullion_mat)
                    )
            for fc, fsz, fmat in frame_boxes:
                fp, fn, fu, fi = _make_oriented_box_geometry(fc, op.tangent, op.inward_normal, fsz, uv_scale_m=0.85)
                w_prims.append((fp, fn, fu, fi, fmat))
                vert_total += len(fp)
                tri_total += len(fi) // 3

            # Single-sided inward translucent reflective glazing plane in front of sky backdrop
            g_push = 0.022
            gp0 = np.array([cx - tx * (hw - frame_w) + nx * g_push, cy - (hh - frame_w * 0.5), cz - tz * (hw - frame_w) + nz * g_push], dtype=np.float32)
            gp1 = np.array([cx + tx * (hw - frame_w) + nx * g_push, cy - (hh - frame_w * 0.5), cz + tz * (hw - frame_w) + nz * g_push], dtype=np.float32)
            gp2 = np.array([cx + tx * (hw - frame_w) + nx * g_push, cy + (hh - frame_w * 0.5), cz + tz * (hw - frame_w) + nz * g_push], dtype=np.float32)
            gp3 = np.array([cx - tx * (hw - frame_w) + nx * g_push, cy + (hh - frame_w * 0.5), cz - tz * (hw - frame_w) + nz * g_push], dtype=np.float32)
            g_pos = np.stack([gp0, gp1, gp2, gp3], axis=0)
            w_prims.append((g_pos, s_nrm, s_uv, s_idx, glass_mat))
            vert_total += 4
            tri_total += 2

            extras = {
                "entity_type": "window",
                "entity_id": op.opening_id,
                "wall_id": op.wall_id,
                "width_m": op.width_m,
                "height_m": op.height_m,
                "sill_height_m": op.sill_height_m,
            }
            children.append(builder.add_multipart_mesh_node(op.opening_id, w_prims, extras=extras))

            # Soft pleated architectural window drapes & brass rod (tied to parent wall_id for cutaway)
            parent_wall = wall_by_id.get(op.wall_id)
            if parent_wall is not None and op.width_m >= 0.65:
                wx0, wz0 = parent_wall.start_xz
                wlen = parent_wall.length_m
                u_win_l = op.offset_along_wall_m
                u_win_r = op.offset_along_wall_m + op.width_m
                drape_w = 0.24
                overlap = 0.055
                rod_y = min(ceil_h - 0.08, cy + hh + 0.14)
                drape_bot = 0.02 if op.sill_height_m <= 0.88 else max(0.02, op.sill_height_m - 0.10)
                drape_h = max(0.45, rod_y - drape_bot)
                c_push = 0.062

                c_prims = []
                panel_spans = [
                    (max(0.04, u_win_l + overlap - drape_w), min(wlen - 0.04, u_win_l + overlap)),
                    (max(0.04, u_win_r - overlap), min(wlen - 0.04, u_win_r - overlap + drape_w)),
                ]
                rod_u0 = max(0.03, panel_spans[0][0] - 0.03)
                rod_u1 = min(wlen - 0.03, panel_spans[1][1] + 0.03)
                if rod_u1 - rod_u0 >= 0.45:
                    rod_mid = 0.5 * (rod_u0 + rod_u1)
                    rc = (
                        wx0 + tx * rod_mid + nx * (c_push + 0.012),
                        rod_y,
                        wz0 + tz * rod_mid + nz * (c_push + 0.012),
                    )
                    rp, rn, ru, ri = _make_oriented_box_geometry(
                        rc, op.tangent, op.inward_normal, (rod_u1 - rod_u0, 0.018, 0.018), uv_scale_m=0.8
                    )
                    c_prims.append((rp, rn, ru, ri, fixture_brass_mat))
                    vert_total += len(rp)
                    tri_total += len(ri) // 3

                for p_u0, p_u1 in panel_spans:
                    pw = p_u1 - p_u0
                    if pw < 0.09:
                        continue
                    pm = 0.5 * (p_u0 + p_u1)
                    pc = (
                        wx0 + tx * pm + nx * c_push,
                        drape_bot,
                        wz0 + tz * pm + nz * c_push,
                    )
                    cp, cn, cu, ci = _make_pleated_curtain_geometry(
                        pc, op.tangent, op.inward_normal, pw, drape_h, pleats=3, pleat_depth_m=0.026, cols=12
                    )
                    c_prims.append((cp, cn, cu, ci, curtain_linen_mat))
                    vert_total += len(cp)
                    tri_total += len(ci) // 3

                if c_prims:
                    curtain_name = f"trim_curtain_{op.wall_id}_{curtain_idx}"
                    children.append(
                        builder.add_multipart_mesh_node(
                            curtain_name,
                            c_prims,
                            extras={
                                "entity_type": "curtain",
                                "wall_id": op.wall_id,
                                "opening_id": op.opening_id,
                            },
                        )
                    )
                    curtain_idx += 1
        else:
            d_prims = []
            jamb_w = 0.065
            jamb_d = 0.038
            leaf_d = 0.030
            door_boxes = [
                # Left & right casing jambs + top header
                ((cx - tx * (hw + jamb_w * 0.35) + nx * (jamb_d * 0.5), cy, cz - tz * (hw + jamb_w * 0.35) + nz * (jamb_d * 0.5)), (jamb_w, op.height_m + jamb_w * 0.5, jamb_d), casing_mat),
                ((cx + tx * (hw + jamb_w * 0.35) + nx * (jamb_d * 0.5), cy, cz + tz * (hw + jamb_w * 0.35) + nz * (jamb_d * 0.5)), (jamb_w, op.height_m + jamb_w * 0.5, jamb_d), casing_mat),
                ((cx + nx * (jamb_d * 0.5), cy + hh + jamb_w * 0.35, cz + nz * (jamb_d * 0.5)), (op.width_m + jamb_w * 1.4, jamb_w, jamb_d), casing_mat),
                # Main textured wood door leaf
                ((cx + nx * (leaf_d * 0.5), cy, cz + nz * (leaf_d * 0.5)), (op.width_m, op.height_m, leaf_d), door_wood_mat),
                # Upper & lower architectural recessed/raised panel reliefs
                ((cx + nx * (leaf_d + 0.004), cy + hh * 0.34, cz + nz * (leaf_d + 0.004)), (op.width_m * 0.68, op.height_m * 0.36, 0.010), door_panel_mat),
                ((cx + nx * (leaf_d + 0.004), cy - hh * 0.38, cz + nz * (leaf_d + 0.004)), (op.width_m * 0.68, op.height_m * 0.32, 0.010), door_panel_mat),
                # Metallic backplate & horizontal lever handle at Y = 0.98 m
                ((cx + tx * (hw * 0.72) + nx * (leaf_d + 0.010), min(0.98, op.height_m * 0.48), cz + tz * (hw * 0.72) + nz * (leaf_d + 0.010)), (0.042, 0.14, 0.012), handle_brass_mat),
                ((cx + tx * (hw * 0.62) + nx * (leaf_d + 0.042), min(0.98, op.height_m * 0.48), cz + tz * (hw * 0.62) + nz * (leaf_d + 0.042)), (0.125, 0.022, 0.022), handle_brass_mat),
            ]
            for dc, dsz, dmat in door_boxes:
                dp, dn, du, di = _make_oriented_box_geometry(dc, op.tangent, op.inward_normal, dsz, uv_scale_m=0.85)
                d_prims.append((dp, dn, du, di, dmat))
                vert_total += len(dp)
                tri_total += len(di) // 3

            extras = {
                "entity_type": "door",
                "entity_id": op.opening_id,
                "wall_id": op.wall_id,
                "width_m": op.width_m,
                "height_m": op.height_m,
            }
            children.append(builder.add_multipart_mesh_node(op.opening_id, d_prims, extras=extras))

    # 6. Multi-part Semantic Furniture Meshes with Organic Deduplicated PBR Materials & Beveled Cushions
    for furn in scene.furniture:
        fcx, fcy, fcz = furn.center_xyz
        prims = []
        if furn.parts:
            for pi, part in enumerate(furn.parts):
                ox, oy, oz = part.offset_xyz
                kind = getattr(part, "material_kind", "generic")
                if kind == "generic":
                    if part.metallic >= 0.50:
                        kind = "metal"
                    elif part.roughness >= 0.80:
                        kind = "fabric"
                    elif part.roughness <= 0.25:
                        kind = "marble"
                    else:
                        kind = "wood"
                shape = getattr(part, "shape", "box")
                part_center = (fcx + ox, fcy + oy, fcz + oz)
                if shape == "pillow":
                    p_size = part.size_xyz
                    p_center = part_center
                    p_bevel = 0.38
                    p_bulge = 0.14
                    if (furn.category == "bed" or furn.object_id.startswith("furniture_bed_")) and (
                        p_size[1] < min(p_size[0], p_size[2])
                    ):
                        new_h = p_size[1] * 0.78
                        p_center = (part_center[0], part_center[1] - (p_size[1] - new_h) * 0.5, part_center[2])
                        p_size = (p_size[0] * 1.06, new_h, p_size[2] * 1.06)
                        p_bevel = 0.44
                        p_bulge = 0.22
                    p_pos, p_nrm, p_uv, p_idx = _make_beveled_box_geometry(
                        p_center, p_size, bevel_frac=p_bevel, pillow_bulge=p_bulge, uv_scale_m=0.75
                    )
                elif shape == "bevel":
                    bulge = 0.025 if kind == "fabric" else 0.0
                    bevel_f = 0.24 if kind == "fabric" else 0.16
                    p_pos, p_nrm, p_uv, p_idx = _make_beveled_box_geometry(
                        part_center, part.size_xyz, bevel_frac=bevel_f, pillow_bulge=bulge, uv_scale_m=0.85
                    )
                else:
                    p_pos, p_nrm, p_uv, p_idx = _make_box_geometry(
                        part_center, part.size_xyz, uv_scale_m=0.85
                    )
                mat_i = builder.add_procedural_pbr_material(
                    f"{furn.object_id}_p{pi}",
                    kind,
                    part.color_rgb,
                    roughness=part.roughness,
                    metallic=part.metallic,
                )
                prims.append((p_pos, p_nrm, p_uv, p_idx, mat_i))
                vert_total += len(p_pos)
                tri_total += len(p_idx) // 3
        else:
            p_pos, p_nrm, p_uv, p_idx = _make_box_geometry(furn.center_xyz, furn.dimensions_xyz, uv_scale_m=0.85)
            mat_i = builder.add_procedural_pbr_material(
                furn.object_id, "wood", furn.dominant_color_rgb, roughness=0.50, metallic=0.04
            )
            prims.append((p_pos, p_nrm, p_uv, p_idx, mat_i))
            vert_total += len(p_pos)
            tri_total += len(p_idx) // 3

        children.append(
            builder.add_multipart_mesh_node(
                furn.object_id,
                prims,
                extras={
                    "entity_type": "furniture",
                    "entity_id": furn.object_id,
                    "label": furn.label,
                    "dimensions_xyz": list(furn.dimensions_xyz),
                },
            )
        )

    # 7. Architectural Interior Light Fixtures (pendants, nightstand table lamps, sofa/studio floor lamp)
    # Dedicated warm 2700K emissive alabaster glass material modulated by mood presets in web viewer
    lamp_bulb_mat = builder.add_solid_material(
        "interior_lamp_bulb",
        (1.0, 0.93, 0.78, 1.0),
        roughness=0.26,
        metallic=0.0,
        double_sided=False,
        emissive_factor=(0.95, 0.76, 0.46),
    )

    def _pt_in_poly_xz(px: float, pz: float) -> bool:
        inside = False
        n_p = len(poly)
        for i in range(n_p):
            ax, az = poly[i]
            bx, bz = poly[(i + 1) % n_p]
            if (az > pz) != (bz > pz):
                denom = (bz - az) if abs(bz - az) > 1e-9 else 1e-9
                if px < ax + (pz - az) * (bx - ax) / denom:
                    inside = not inside
        return inside

    def _is_clear_floor_spot(px: float, pz: float, margin_wall: float = 0.24, margin_furn: float = 0.16) -> bool:
        if not _pt_in_poly_xz(px, pz):
            return False
        for w in scene.walls:
            wx1, wz1 = w.start_xz
            wx2, wz2 = w.end_xz
            edx, edz = wx2 - wx1, wz2 - wz1
            elen2 = edx * edx + edz * edz
            t = 0.0 if elen2 < 1e-9 else max(0.0, min(1.0, ((px - wx1) * edx + (pz - wz1) * edz) / elen2))
            if math.hypot(px - (wx1 + t * edx), pz - (wz1 + t * edz)) < margin_wall:
                return False
        for other in scene.furniture:
            ocx, _, ocz = other.center_xyz
            osx, _, osz = other.dimensions_xyz
            if abs(px - ocx) < osx * 0.5 + margin_furn and abs(pz - ocz) < osz * 0.5 + margin_furn:
                return False
        return True

    pendant_idx = 0
    table_lamp_idx = 0
    floor_lamp_idx = 0

    for furn in scene.furniture:
        fcx, fcy, fcz = furn.center_xyz
        fsx, fsy, fsz = furn.dimensions_xyz
        furn_top_y = fcy + fsy * 0.5
        oid = furn.object_id.lower()
        cat = furn.category.lower()

        # 7a. Ceiling-mounted architectural pendants over kitchen islands, dining tables, or desks
        is_pendant_host = (
            cat == "island"
            or "island" in oid
            or "dining_table" in oid
            or furn.label.lower() == "dining table"
            or "desk" in oid
        )
        if is_pendant_host and ceil_h >= 2.10:
            drop_len = min(0.62, max(0.32, ceil_h - (furn_top_y + 0.68)))
            stem_bot_y = ceil_h - drop_len
            globe_y = stem_bot_y - 0.065
            major_x = fsx >= fsz
            major_span = fsx if major_x else fsz
            if major_span >= 1.40:
                offs = (-min(0.46, major_span * 0.24), min(0.46, major_span * 0.24))
            else:
                offs = (0.0,)
            p_prims = []
            for off in offs:
                lx = fcx + (off if major_x else 0.0)
                lz = fcz + (0.0 if major_x else off)
                # Canopy disc at ceiling
                for gp, gn, gu, gi, gmat in (
                    (*_make_cylinder_geometry((lx, ceil_h - 0.015, lz), 0.065, 0.065, 0.030, segments=12), fixture_brass_mat),
                    (*_make_cylinder_geometry((lx, ceil_h - drop_len * 0.5, lz), 0.010, 0.010, drop_len, segments=8, cap_top=False, cap_bot=False), fixture_brass_mat),
                    (*_make_cylinder_geometry((lx, stem_bot_y + 0.012, lz), 0.032, 0.130, 0.068, segments=12), fixture_brass_mat),
                    (*_make_sphere_geometry((lx, globe_y, lz), 0.105, lat_segs=8, lon_segs=12), lamp_bulb_mat),
                ):
                    p_prims.append((gp, gn, gu, gi, gmat))
                    vert_total += len(gp)
                    tri_total += len(gi) // 3
            children.append(
                builder.add_multipart_mesh_node(
                    f"fixture_pendant_{pendant_idx}",
                    p_prims,
                    extras={
                        "entity_type": "fixture",
                        "fixture_type": "pendant",
                        "mount": "ceiling",
                        "parent_furniture_id": furn.object_id,
                    },
                )
            )
            pendant_idx += 1

        # 7b. Sculpted warm table lamps on detected nightstands
        if cat == "nightstand" or "nightstand" in oid:
            t_prims = []
            base_h = 0.026
            stem_h = 0.21
            shade_h = 0.17
            for gp, gn, gu, gi, gmat in (
                (*_make_cylinder_geometry((fcx, furn_top_y + base_h * 0.5, fcz), 0.070, 0.078, base_h, segments=12), fixture_brass_mat),
                (*_make_cylinder_geometry((fcx, furn_top_y + base_h + stem_h * 0.5, fcz), 0.012, 0.014, stem_h, segments=8, cap_top=False, cap_bot=False), fixture_brass_mat),
                (*_make_cylinder_geometry((fcx, furn_top_y + base_h + stem_h + shade_h * 0.35, fcz), 0.112, 0.132, shade_h, segments=12), lamp_bulb_mat),
                (*_make_cylinder_geometry((fcx, furn_top_y + base_h + stem_h + shade_h * 0.35 + shade_h * 0.5 + 0.008, fcz), 0.020, 0.026, 0.016, segments=8), fixture_brass_mat),
            ):
                t_prims.append((gp, gn, gu, gi, gmat))
                vert_total += len(gp)
                tri_total += len(gi) // 3
            children.append(
                builder.add_multipart_mesh_node(
                    f"fixture_lamp_table_{table_lamp_idx}",
                    t_prims,
                    extras={
                        "entity_type": "fixture",
                        "fixture_type": "table_lamp",
                        "mount": "furniture",
                        "parent_furniture_id": furn.object_id,
                    },
                )
            )
            table_lamp_idx += 1

    # 7c. Sleek brass-and-alabaster floor lamp tucked gracefully beside detected sofa (or armchair fallback)
    floor_lamp_host = next(
        (f for f in scene.furniture if "sofa" in f.object_id.lower()),
        None,
    )
    if floor_lamp_host is None:
        floor_lamp_host = next(
            (f for f in scene.furniture if "armchair" in f.object_id.lower() or f.category.lower() == "seating"),
            None,
        )
    if floor_lamp_host is not None and floor_lamp_idx == 0:
        hcx, _, hcz = floor_lamp_host.center_xyz
        hsx, _, hsz = floor_lamp_host.dimensions_xyz
        hx_off = hsx * 0.5 + 0.28
        hz_off = hsz * 0.5 + 0.28
        candidates = [
            (hcx, hcz - hz_off),
            (hcx, hcz + hz_off),
            (hcx - hx_off, hcz),
            (hcx + hx_off, hcz),
            (hcx + hx_off * 0.85, hcz - hz_off * 0.85),
            (hcx - hx_off * 0.85, hcz - hz_off * 0.85),
            (hcx + hx_off * 0.85, hcz + hz_off * 0.85),
            (hcx - hx_off * 0.85, hcz + hz_off * 0.85),
        ]
        chosen_spot = next(((px, pz) for px, pz in candidates if _is_clear_floor_spot(px, pz)), None)
        if chosen_spot is not None:
            lx, lz = chosen_spot
            pole_h = min(1.46, max(1.18, ceil_h - 0.65))
            shade_h = 0.27
            shade_y = pole_h + 0.02
            fl_prims = []
            for gp, gn, gu, gi, gmat in (
                (*_make_cylinder_geometry((lx, 0.016, lz), 0.135, 0.145, 0.032, segments=14), fixture_brass_mat),
                (*_make_cylinder_geometry((lx, 0.032 + pole_h * 0.5, lz), 0.012, 0.014, pole_h, segments=8, cap_top=False, cap_bot=False), fixture_brass_mat),
                (*_make_cylinder_geometry((lx, shade_y, lz), 0.155, 0.185, shade_h, segments=14), lamp_bulb_mat),
                (*_make_cylinder_geometry((lx, shade_y + shade_h * 0.5 + 0.008, lz), 0.024, 0.030, 0.016, segments=10), fixture_brass_mat),
            ):
                fl_prims.append((gp, gn, gu, gi, gmat))
                vert_total += len(gp)
                tri_total += len(gi) // 3
            children.append(
                builder.add_multipart_mesh_node(
                    f"fixture_lamp_floor_{floor_lamp_idx}",
                    fl_prims,
                    extras={
                        "entity_type": "fixture",
                        "fixture_type": "floor_lamp",
                        "mount": "floor",
                        "parent_furniture_id": floor_lamp_host.object_id,
                    },
                )
            )
            floor_lamp_idx += 1

    glb_bytes = builder.build(
        root_name="room_root",
        root_extras={
            "room_id": scene.room_id,
            "units": "meters",
            "ceiling_height_m": round(ceil_h, 4),
        },
        child_indices=children,
    )
    out_path.write_bytes(glb_bytes)
    return vert_total, tri_total


def _export_room_ply(cloud: FusedPointCloud, out_path: Path) -> None:
    """Export binary little-endian PLY point cloud with normals and RGB colors."""
    n = cloud.points.shape[0]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    if n == 0:
        out_path.write_bytes(header)
        return
    dtype = np.dtype(
        [
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ]
    )
    buf = np.empty(n, dtype=dtype)
    pts = np.nan_to_num(cloud.points, nan=0.0, posinf=0.0, neginf=0.0)
    nrms = np.nan_to_num(cloud.normals, nan=0.0, posinf=0.0, neginf=0.0)
    buf["x"] = pts[:, 0]
    buf["y"] = pts[:, 1]
    buf["z"] = pts[:, 2]
    buf["nx"] = nrms[:, 0]
    buf["ny"] = nrms[:, 1]
    buf["nz"] = nrms[:, 2]
    buf["red"] = cloud.colors[:, 0]
    buf["green"] = cloud.colors[:, 1]
    buf["blue"] = cloud.colors[:, 2]
    out_path.write_bytes(header + buf.tobytes())


def _write_usdz_64byte_aligned(out_path: Path, entries: list[tuple[str, bytes]]) -> None:
    """Write a spec-compliant uncompressed USDZ archive with 64-byte aligned file payloads.

    Per Pixar USDZ specification:
    - Compression method MUST be ZIP_STORED (0).
    - Every file payload offset inside the archive MUST be a multiple of 64 bytes.
    """
    buf = io.BytesIO()
    central_records: list[bytes] = []

    for filename, payload in entries:
        fn_bytes = filename.encode("utf-8")
        crc = zipfile.crc32(payload) & 0xFFFFFFFF
        size = len(payload)
        local_header_offset = buf.tell()

        # Local file header without extra field is 30 + len(fn_bytes)
        base_data_offset = local_header_offset + 30 + len(fn_bytes)
        pad_needed = (64 - (base_data_offset % 64)) % 64
        # USDZ uses extra field ID 0x1986 with 2-byte length header (+4 bytes total if used)
        if pad_needed == 0:
            extra = b""
        elif pad_needed >= 4:
            extra = struct.pack("<HH", 0x1986, pad_needed - 4) + b"\x00" * (pad_needed - 4)
        else:
            # Bump to next 64-byte boundary so we can hold the 4-byte extra header
            new_pad = pad_needed + 64
            extra = struct.pack("<HH", 0x1986, new_pad - 4) + b"\x00" * (new_pad - 4)

        local_hdr = struct.pack(
            "<IHHHHHIIIHH",
            0x04034B50,  # local file header signature
            20,  # version needed to extract
            0,  # flags
            0,  # compression: ZIP_STORED
            0,  # mod time
            0,  # mod date
            crc,
            size,
            size,
            len(fn_bytes),
            len(extra),
        )
        buf.write(local_hdr)
        buf.write(fn_bytes)
        buf.write(extra)
        # Assert alignment invariant
        assert buf.tell() % 64 == 0, f"USDZ payload not 64-byte aligned for {filename}: {buf.tell()}"
        buf.write(payload)

        cd_hdr = struct.pack(
            "<IHHHHHHIIIHHHHHII",
            0x02014B50,  # central directory signature
            20,  # version made by
            20,  # version needed
            0,  # flags
            0,  # compression
            0,  # mod time
            0,  # mod date
            crc,
            size,
            size,
            len(fn_bytes),
            0,  # extra len
            0,  # comment len
            0,  # disk start
            0,  # internal attrs
            0,  # external attrs
            local_header_offset,
        )
        central_records.append(cd_hdr + fn_bytes)

    cd_offset = buf.tell()
    for rec in central_records:
        buf.write(rec)
    cd_size = buf.tell() - cd_offset

    eocd = struct.pack(
        "<IHHHHIIH",
        0x06054B50,
        0,
        0,
        len(entries),
        len(entries),
        cd_size,
        cd_offset,
        0,
    )
    buf.write(eocd)
    out_path.write_bytes(buf.getvalue())


def _usda_mesh_block(
    name: str,
    positions: np.ndarray,
    uvs: np.ndarray,
    indices: np.ndarray,
    mat_path: str,
) -> str:
    pts_str = ", ".join(f"({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})" for p in positions)
    uv_str = ", ".join(f"({u[0]:.4f}, {1.0 - u[1]:.4f})" for u in uvs)
    fc_str = ", ".join("3" for _ in range(len(indices) // 3))
    idx_str = ", ".join(str(int(i)) for i in indices)
    return f'''
        def Mesh "{name}" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            rel material:binding = <{mat_path}>
            int[] faceVertexCounts = [{fc_str}]
            int[] faceVertexIndices = [{idx_str}]
            point3f[] points = [{pts_str}]
            texCoord2f[] primvars:st = [{uv_str}] (
                interpolation = "vertex"
            )
            uniform token subdivisionScheme = "none"
        }}'''


def _export_room_usdz(scene: RoomScene, out_path: Path) -> None:
    """Export Apple AR Quick Look compatible room.usdz with embedded textures."""
    poly = scene.floor_polygon_xz
    ceil_h = scene.ceiling_height_m
    xs = [p[0] for p in poly]
    zs = [p[1] for p in poly]
    x0, x1 = min(xs), max(xs)
    z0, z1 = min(zs), max(zs)
    span_x = max(x1 - x0, 0.01)
    span_z = max(z1 - z0, 0.01)
    tris = _ear_clip_triangulate_xz(poly)

    texture_entries: list[tuple[str, bytes]] = []
    mat_blocks: list[str] = []
    mesh_blocks: list[str] = []

    def add_textured_mat(name: str, pbr: PBRMaterialMaps) -> str:
        rel_path = f"textures/{name}.png"
        texture_entries.append((rel_path, _png_bytes(pbr.base_color)))
        mat_blocks.append(f'''
        def Material "mat_{name}"
        {{
            token outputs:surface.connect = </Room/Looks/mat_{name}/PBRShader.outputs:surface>
            def Shader "PBRShader"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </Room/Looks/mat_{name}/DiffuseTex.outputs:rgb>
                float inputs:roughness = 0.65
                float inputs:metallic = 0.03
                token outputs:surface
            }}
            def Shader "DiffuseTex"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @{rel_path}@
                float2 inputs:st.connect = </Room/Looks/mat_{name}/PrimvarReader.outputs:result>
                float3 outputs:rgb
            }}
            def Shader "PrimvarReader"
            {{
                uniform token info:id = "UsdPrimvarReader_float2"
                token inputs:varname = "st"
                float2 outputs:result
            }}
        }}''')
        return f"/Room/Looks/mat_{name}"

    def add_color_mat(name: str, rgb: tuple[float, float, float], opacity: float = 1.0, roughness: float = 0.6) -> str:
        mat_blocks.append(f'''
        def Material "mat_{name}"
        {{
            token outputs:surface.connect = </Room/Looks/mat_{name}/PBRShader.outputs:surface>
            def Shader "PBRShader"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = ({rgb[0]:.4f}, {rgb[1]:.4f}, {rgb[2]:.4f})
                float inputs:roughness = {roughness:.3f}
                float inputs:metallic = 0.04
                float inputs:opacity = {opacity:.3f}
                token outputs:surface
            }}
        }}''')
        return f"/Room/Looks/mat_{name}"

    # Floor (inward normal +Y, matching GLB winding)
    f_pos = np.array([[x, 0.0, z] for x, z in poly], dtype=np.float32)
    f_uv = np.array([[(x - x0) / span_x, (z - z0) / span_z] for x, z in poly], dtype=np.float32)
    f_idx_list: list[int] = []
    for a, b, c in tris:
        pa, pb, pc = f_pos[a], f_pos[b], f_pos[c]
        cross_y = float(np.cross(pb - pa, pc - pa)[1])
        if cross_y >= 0.0:
            f_idx_list.extend([a, b, c])
        else:
            f_idx_list.extend([a, c, b])
    f_idx = np.asarray(f_idx_list, dtype=np.uint32)
    f_mat = add_textured_mat("floor", scene.surface_maps["floor"]) if "floor" in scene.surface_maps else add_color_mat("floor", (0.68, 0.54, 0.39))
    mesh_blocks.append(_usda_mesh_block("floor", f_pos, f_uv, f_idx, f_mat))

    # Walls (inward winding verified against inward_normal, matching GLB)
    for w in scene.walls:
        x1w, z1w = w.start_xz
        x2w, z2w = w.end_xz
        p0 = np.array([x1w, 0.0, z1w], dtype=np.float32)
        p1 = np.array([x2w, 0.0, z2w], dtype=np.float32)
        p2 = np.array([x2w, ceil_h, z2w], dtype=np.float32)
        p3 = np.array([x1w, ceil_h, z1w], dtype=np.float32)
        w_pos = np.stack([p0, p1, p2, p3], axis=0)
        w_uv = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
        wnrm = np.asarray(w.inward_normal, dtype=np.float32)
        tri_n = np.cross(p1 - p0, p2 - p0)
        w_idx = np.array([0, 1, 2, 0, 2, 3] if float(np.dot(tri_n, wnrm)) >= 0.0 else [0, 2, 1, 0, 3, 2], dtype=np.uint32)
        w_mat = add_textured_mat(w.wall_id, scene.surface_maps[w.wall_id]) if w.wall_id in scene.surface_maps else add_color_mat(w.wall_id, (0.86, 0.84, 0.80))
        mesh_blocks.append(_usda_mesh_block(w.wall_id, w_pos, w_uv, w_idx, w_mat))

    # Openings (windows with translucent glazing, doors with walnut wood finish)
    win_mat_path: str | None = None
    door_mat_path: str | None = None
    for op in scene.openings:
        tx, _, tz = op.tangent
        nx, _, nz = op.inward_normal
        cx, cy, cz = op.center_xyz
        hw = op.width_m * 0.5
        hh = op.height_m * 0.5
        push = 0.015
        p0 = np.array([cx - tx * hw + nx * push, cy - hh, cz - tz * hw + nz * push], dtype=np.float32)
        p1 = np.array([cx + tx * hw + nx * push, cy - hh, cz + tz * hw + nz * push], dtype=np.float32)
        p2 = np.array([cx + tx * hw + nx * push, cy + hh, cz + tz * hw + nz * push], dtype=np.float32)
        p3 = np.array([cx - tx * hw + nx * push, cy + hh, cz - tz * hw + nz * push], dtype=np.float32)
        op_pos = np.stack([p0, p1, p2, p3], axis=0)
        op_uv = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
        tri_n = np.cross(p1 - p0, p2 - p0)
        op_idx = np.array(
            [0, 1, 2, 0, 2, 3] if float(np.dot(tri_n, op.inward_normal)) >= 0.0 else [0, 2, 1, 0, 3, 2],
            dtype=np.uint32,
        )
        if op.opening_type == "window":
            if win_mat_path is None:
                win_mat_path = add_color_mat("window_glass", (0.82, 0.91, 0.96), opacity=0.28, roughness=0.08)
            mesh_blocks.append(_usda_mesh_block(op.opening_id, op_pos, op_uv, op_idx, win_mat_path))
        else:
            if door_mat_path is None:
                door_mat_path = add_color_mat("door_wood", (0.44, 0.30, 0.20), opacity=1.0, roughness=0.44)
            mesh_blocks.append(_usda_mesh_block(op.opening_id, op_pos, op_uv, op_idx, door_mat_path))

    # Furniture boxes (exact unquantized sRGB-to-linear matching GLB baseColorFactor)
    for furn in scene.furniture:
        p_pos, _, p_uv, p_idx = _make_box_geometry(furn.center_xyz, furn.dimensions_xyz)
        r, g, b = furn.dominant_color_rgb
        fmat = add_color_mat(
            furn.object_id,
            (_srgb_to_linear(r / 255.0), _srgb_to_linear(g / 255.0), _srgb_to_linear(b / 255.0)),
        )
        mesh_blocks.append(_usda_mesh_block(furn.object_id, p_pos, p_uv, p_idx, fmat))

    usda = f'''#usda 1.0
(
    defaultPrim = "Room"
    metersPerUnit = 1
    upAxis = "Y"
)

def Xform "Room"
{{
    def Scope "Looks"
    {{{"".join(mat_blocks)}
    }}
    def Xform "Geometry"
    {{{"".join(mesh_blocks)}
    }}
}}
'''
    # USDZ spec requires primary .usda file first in archive
    entries: list[tuple[str, bytes]] = [("room.usda", usda.encode("utf-8"))]
    entries.extend(texture_entries)
    _write_usdz_64byte_aligned(out_path, entries)


def _export_floorplan_svg(scene: RoomScene, measurements: dict[str, Any], out_path: Path) -> None:
    """Export crisp zero-emoji architectural 2D metric blueprint SVG."""
    poly = scene.floor_polygon_xz
    xs = [p[0] for p in poly]
    zs = [p[1] for p in poly]
    min_x, max_x = min(xs), max(xs)
    min_z, max_z = min(zs), max(zs)
    room_w = max(max_x - min_x, 0.5)
    room_d = max(max_z - min_z, 0.5)

    svg_w, svg_h = 920, 680
    pad_x, pad_top, pad_bottom = 110, 100, 115
    draw_w = svg_w - 2 * pad_x
    draw_h = svg_h - pad_top - pad_bottom
    px_per_m = min(draw_w / room_w, draw_h / room_d) * 0.88

    cx_svg = svg_w * 0.5
    cy_svg = pad_top + draw_h * 0.5
    mid_x = 0.5 * (min_x + max_x)
    mid_z = 0.5 * (min_z + max_z)

    def to_svg(x: float, z: float) -> tuple[float, float]:
        return cx_svg + (x - mid_x) * px_per_m, cy_svg + (z - mid_z) * px_per_m

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {svg_w} {svg_h}" width="{svg_w}" height="{svg_h}">',
        '<rect width="100%" height="100%" fill="#f7f5f0"/>',
        '<defs>',
        '  <pattern id="grid" width="24" height="24" patternUnits="userSpaceOnUse">',
        '    <path d="M 24 0 L 0 0 0 24" fill="none" stroke="#e5e0d5" stroke-width="0.7"/>',
        '  </pattern>',
        '</defs>',
        f'<rect x="24" y="24" width="{svg_w - 48}" height="{svg_h - 48}" fill="url(#grid)" stroke="#c7bfb0" stroke-width="1.2"/>',
    ]

    # Header text
    summary = measurements["summary"]
    safe_title = saxutils.escape(scene.room_id.replace("_", " ").upper())
    cal_label = "METRIC CALIBRATED" if scene.scale_calibrated else "ESTIMATED PRIOR"
    parts.append(f'<text x="44" y="56" font-family="ui-monospace, SFMono-Regular, monospace" font-size="18" font-weight="700" fill="#1e242b">{safe_title}</text>')
    parts.append(
        f'<text x="44" y="76" font-family="ui-monospace, SFMono-Regular, monospace" font-size="11" fill="#525b66">'
        f'AREA {summary["floor_area_m2"]:.2f} m2  |  PERIMETER {summary["perimeter_m"]:.2f} m  |  '
        f'CEILING {summary["ceiling_height_m"]:.2f} m  |  VOLUME {summary["volume_m3"]:.2f} m3  |  {cal_label}</text>'
    )

    # Room floor polygon fill
    poly_pts = " ".join(f"{to_svg(x, z)[0]:.1f},{to_svg(x, z)[1]:.1f}" for x, z in poly)
    parts.append(f'<polygon points="{poly_pts}" fill="#efeae0" stroke="#1e242b" stroke-width="6" stroke-linejoin="miter"/>')
    parts.append(f'<polygon points="{poly_pts}" fill="none" stroke="#f7f5f0" stroke-width="1.5" stroke-linejoin="miter"/>')

    # Furniture footprints
    for furn in scene.furniture:
        fx, _, fz = furn.center_xyz
        sx, _, sz = furn.dimensions_xyz
        x_l, y_t = to_svg(fx - sx * 0.5, fz - sz * 0.5)
        w_px = sx * px_per_m
        h_px = sz * px_per_m
        safe_lbl = saxutils.escape(furn.label)
        parts.append(
            f'<rect x="{x_l:.1f}" y="{y_t:.1f}" width="{w_px:.1f}" height="{h_px:.1f}" '
            f'rx="3" fill="#dcd6ca" fill-opacity="0.72" stroke="#5b636c" stroke-width="1.2"/>'
        )
        font_sz = 9 if min(w_px, h_px) < 48 else 10
        parts.append(
            f'<text x="{x_l + w_px * 0.5:.1f}" y="{y_t + h_px * 0.5 + 3:.1f}" text-anchor="middle" '
            f'font-family="ui-sans-serif, system-ui, sans-serif" font-size="{font_sz}" fill="#2b333c">{safe_lbl}</text>'
        )

    # Openings (windows as cyan triple-glazing lines, doors as crisp swing arcs)
    for op in scene.openings:
        tx, _, tz = op.tangent
        nx, _, nz = op.inward_normal
        cx, _, cz = op.center_xyz
        hw = op.width_m * 0.5
        a_svg = to_svg(cx - tx * hw, cz - tz * hw)
        b_svg = to_svg(cx + tx * hw, cz + tz * hw)
        if op.opening_type == "window":
            parts.append(
                f'<line x1="{a_svg[0]:.1f}" y1="{a_svg[1]:.1f}" x2="{b_svg[0]:.1f}" y2="{b_svg[1]:.1f}" '
                f'stroke="#f7f5f0" stroke-width="8"/>'
            )
            parts.append(
                f'<line x1="{a_svg[0]:.1f}" y1="{a_svg[1]:.1f}" x2="{b_svg[0]:.1f}" y2="{b_svg[1]:.1f}" '
                f'stroke="#2a7c99" stroke-width="2.5"/>'
            )
        else:
            # Door gap + leaf line + quarter-circle swing arc inward
            swing_x = (cx - tx * hw) + nx * op.width_m
            swing_z = (cz - tz * hw) + nz * op.width_m
            s_svg = to_svg(swing_x, swing_z)
            r_px = op.width_m * px_per_m
            parts.append(
                f'<line x1="{a_svg[0]:.1f}" y1="{a_svg[1]:.1f}" x2="{b_svg[0]:.1f}" y2="{b_svg[1]:.1f}" '
                f'stroke="#efeae0" stroke-width="8"/>'
            )
            parts.append(
                f'<line x1="{a_svg[0]:.1f}" y1="{a_svg[1]:.1f}" x2="{s_svg[0]:.1f}" y2="{s_svg[1]:.1f}" '
                f'stroke="#7c4e2d" stroke-width="2.2"/>'
            )
            # Determine sweep flag cleanly via cross product in SVG coords
            v1x, v1y = b_svg[0] - a_svg[0], b_svg[1] - a_svg[1]
            v2x, v2y = s_svg[0] - a_svg[0], s_svg[1] - a_svg[1]
            sweep = 1 if (v1x * v2y - v1y * v2x) >= 0 else 0
            parts.append(
                f'<path d="M {b_svg[0]:.1f} {b_svg[1]:.1f} A {r_px:.1f} {r_px:.1f} 0 0 {sweep} {s_svg[0]:.1f} {s_svg[1]:.1f}" '
                f'fill="none" stroke="#7c4e2d" stroke-width="1.2" stroke-dasharray="4,3"/>'
            )

    # Wall dimension callouts outside each wall segment
    for w in scene.walls:
        mx = 0.5 * (w.start_xz[0] + w.end_xz[0])
        mz = 0.5 * (w.start_xz[1] + w.end_xz[1])
        # Push label outward (opposite inward normal)
        ox = mx - w.inward_normal[0] * 0.34
        oz = mz - w.inward_normal[2] * 0.34
        lx, ly = to_svg(ox, oz)
        parts.append(
            f'<rect x="{lx - 28:.1f}" y="{ly - 9:.1f}" width="56" height="17" rx="3" fill="#f7f5f0" stroke="#c7bfb0" stroke-width="0.8"/>'
        )
        parts.append(
            f'<text x="{lx:.1f}" y="{ly + 3:.1f}" text-anchor="middle" '
            f'font-family="ui-monospace, SFMono-Regular, monospace" font-size="10" font-weight="600" fill="#1e242b">{w.length_m:.2f} m</text>'
        )

    # 1.0 m scale bar
    sb_x = 48.0
    sb_y = float(svg_h - 48)
    sb_len = px_per_m * 1.0
    parts.append(f'<line x1="{sb_x:.1f}" y1="{sb_y:.1f}" x2="{sb_x + sb_len:.1f}" y2="{sb_y:.1f}" stroke="#1e242b" stroke-width="2.5"/>')
    parts.append(f'<line x1="{sb_x:.1f}" y1="{sb_y - 5:.1f}" x2="{sb_x:.1f}" y2="{sb_y + 5:.1f}" stroke="#1e242b" stroke-width="1.8"/>')
    parts.append(f'<line x1="{sb_x + sb_len:.1f}" y1="{sb_y - 5:.1f}" x2="{sb_x + sb_len:.1f}" y2="{sb_y + 5:.1f}" stroke="#1e242b" stroke-width="1.8"/>')
    parts.append(
        f'<text x="{sb_x + sb_len * 0.5:.1f}" y="{sb_y - 9:.1f}" text-anchor="middle" '
        f'font-family="ui-monospace, SFMono-Regular, monospace" font-size="10" fill="#1e242b">1.00 m</text>'
    )

    # Minimal North arrow (pure SVG vector)
    nx_c, ny_c = svg_w - 64, 62
    parts.append(f'<circle cx="{nx_c}" cy="{ny_c}" r="18" fill="none" stroke="#525b66" stroke-width="1"/>')
    parts.append(f'<polygon points="{nx_c},{ny_c - 12} {nx_c - 5},{ny_c + 6} {nx_c},{ny_c + 2} {nx_c + 5},{ny_c + 6}" fill="#1e242b"/>')
    parts.append(
        f'<text x="{nx_c}" y="{ny_c + 29}" text-anchor="middle" '
        f'font-family="ui-monospace, SFMono-Regular, monospace" font-size="9" font-weight="700" fill="#525b66">N</text>'
    )

    parts.append("</svg>")
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def export_all_artifacts(
    scene: RoomScene,
    measurements: dict[str, Any],
    artifacts_dir: Path,
) -> dict[str, Any]:
    """Write all 5 core artifacts + standalone texture PNGs inside artifacts_dir."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    textures_dir = artifacts_dir / "textures"
    textures_dir.mkdir(parents=True, exist_ok=True)

    # Save standalone baked PBR textures for inspection & debug tooling
    texture_files: list[str] = []
    for name, pbr in scene.surface_maps.items():
        base_f = f"{name}_basecolor.png"
        norm_f = f"{name}_normal.png"
        mr_f = f"{name}_mr.png"
        occ_f = f"{name}_ao.png"
        Image.fromarray(pbr.base_color).save(textures_dir / base_f, format="PNG", compress_level=1)
        Image.fromarray(pbr.normal_map).save(textures_dir / norm_f, format="PNG", compress_level=1)
        Image.fromarray(pbr.metallic_roughness).save(textures_dir / mr_f, format="PNG", compress_level=1)
        Image.fromarray(pbr.occlusion).save(textures_dir / occ_f, format="PNG", compress_level=1)
        texture_files.extend([base_f, norm_f, mr_f, occ_f])

    glb_path = artifacts_dir / "room.glb"
    usdz_path = artifacts_dir / "room.usdz"
    ply_path = artifacts_dir / "room.ply"
    svg_path = artifacts_dir / "floorplan.svg"
    json_path = artifacts_dir / "measurements.json"

    _save_scene_metadata(scene, artifacts_dir / "scene_metadata.json")
    vert_count, tri_count = _export_room_glb(scene, glb_path, measurements)
    _export_room_ply(scene.point_cloud, ply_path)
    _export_room_usdz(scene, usdz_path)
    _export_floorplan_svg(scene, measurements, svg_path)
    json_path.write_text(json.dumps(measurements, indent=2), encoding="utf-8")

    return {
        "mesh_vertex_count": vert_count,
        "mesh_triangle_count": tri_count,
        "texture_files": texture_files,
    }


def _save_scene_metadata(scene: RoomScene, meta_path: Path) -> None:
    """Persist visual geometry metadata so /calibrate-scale preserves colors and multi-part meshes."""
    payload: dict[str, Any] = {
        "walls": {
            w.wall_id: {"label": w.label, "surface_material": w.surface_material}
            for w in scene.walls
        },
        "openings": {
            op.opening_id: {"style": op.style}
            for op in scene.openings
        },
        "furniture": {
            f.object_id: {
                "dominant_color_rgb": [int(c) for c in f.dominant_color_rgb],
                "parts": [
                    {
                        "offset_xyz": [float(v) for v in p.offset_xyz],
                        "size_xyz": [float(v) for v in p.size_xyz],
                        "color_rgb": [int(c) for c in p.color_rgb],
                        "roughness": float(p.roughness),
                        "metallic": float(p.metallic),
                        "material_kind": str(getattr(p, "material_kind", "generic")),
                        "shape": str(getattr(p, "shape", "box")),
                    }
                    for p in f.parts
                ],
            }
            for f in scene.furniture
        },
    }
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def rebuild_artifacts_from_scaled_measurements(
    artifacts_dir: Path,
    measurements: dict[str, Any],
    ratio: float,
    *,
    ratio_y: float | None = None,
) -> None:
    """Rescale room.ply + textures-backed RoomScene shell and re-export all 5 artifacts cleanly."""
    from app.pipeline.plane_extraction import build_walls_from_polygon
    from app.pipeline.types import FurnitureGeometry, FurniturePartMesh, LightPortal, OpeningGeometry, PBRMaterialMaps

    r_xz = float(ratio)
    r_y = float(ratio_y) if ratio_y is not None else r_xz

    meta_path = artifacts_dir / "scene_metadata.json"
    scene_meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            scene_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            scene_meta = {}

    # Load existing textures from artifacts_dir/textures/ with closed file handles
    textures_dir = artifacts_dir / "textures"
    surface_maps: dict[str, PBRMaterialMaps] = {}
    if textures_dir.is_dir():
        for base_path in sorted(textures_dir.glob("*_basecolor.png")):
            surf_name = base_path.name[: -len("_basecolor.png")]
            norm_path = textures_dir / f"{surf_name}_normal.png"
            mr_path = textures_dir / f"{surf_name}_mr.png"
            ao_path = textures_dir / f"{surf_name}_ao.png"
            if norm_path.is_file() and mr_path.is_file() and ao_path.is_file():
                with Image.open(base_path) as im_b:
                    base_arr = np.asarray(im_b.convert("RGB"), dtype=np.uint8).copy()
                with Image.open(norm_path) as im_n:
                    norm_arr = np.asarray(im_n.convert("RGB"), dtype=np.uint8).copy()
                with Image.open(mr_path) as im_m:
                    mr_arr = np.asarray(im_m.convert("RGB"), dtype=np.uint8).copy()
                with Image.open(ao_path) as im_a:
                    ao_arr = np.asarray(im_a.convert("RGB"), dtype=np.uint8).copy()
                surface_maps[surf_name] = PBRMaterialMaps(
                    name=surf_name,
                    base_color=base_arr,
                    normal_map=norm_arr,
                    metallic_roughness=mr_arr,
                    occlusion=ao_arr,
                )

    # Read & rescale PLY point cloud (XZ by r_xz, Y by r_y)
    ply_path = artifacts_dir / "room.ply"
    cloud = _read_ply_rescale(ply_path, r_xz, ratio_y=r_y) if ply_path.is_file() else FusedPointCloud(
        np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
    )

    poly = [(float(p[0]), float(p[1])) for p in measurements["floor_polygon_xz"]]
    ceil_h = float(measurements["summary"]["ceiling_height_m"])
    walls = build_walls_from_polygon(poly, ceil_h)
    wall_meta = scene_meta.get("walls", {})
    for w in walls:
        wm = wall_meta.get(w.wall_id)
        if wm:
            w.label = str(wm.get("label", w.label))
            w.surface_material = str(wm.get("surface_material", w.surface_material))
    wall_map = {w.wall_id: w for w in walls}

    op_meta = scene_meta.get("openings", {})
    openings: list[OpeningGeometry] = []
    for op in measurements.get("openings", []):
        w = wall_map.get(op["wall_id"])
        if w is None:
            continue
        style = str(op_meta.get(op["opening_id"], {}).get("style", "standard"))
        openings.append(
            OpeningGeometry(
                opening_id=op["opening_id"],
                opening_type=op["opening_type"],
                wall_id=op["wall_id"],
                wall_index=w.index,
                offset_along_wall_m=float(op["offset_along_wall_m"]),
                width_m=float(op["width_m"]),
                height_m=float(op["height_m"]),
                sill_height_m=float(op["sill_height_m"]),
                center_xyz=(float(op["center_xyz"][0]), float(op["center_xyz"][1]), float(op["center_xyz"][2])),
                inward_normal=w.inward_normal,
                tangent=w.tangent,
                style=style,
            )
        )

    furn_meta = scene_meta.get("furniture", {})
    furniture: list[FurnitureGeometry] = []
    for f in measurements.get("furniture", []):
        fm = furn_meta.get(f["object_id"], {})
        dom_col_raw = fm.get("dominant_color_rgb", [145, 138, 128])
        dom_col = (int(dom_col_raw[0]), int(dom_col_raw[1]), int(dom_col_raw[2]))
        scaled_parts: list[FurniturePartMesh] = []
        for p in fm.get("parts", []):
            off = p["offset_xyz"]
            sz = p["size_xyz"]
            col = p["color_rgb"]
            scaled_parts.append(
                FurniturePartMesh(
                    offset_xyz=(float(off[0]) * r_xz, float(off[1]) * r_y, float(off[2]) * r_xz),
                    size_xyz=(max(float(sz[0]) * r_xz, 0.01), max(float(sz[1]) * r_y, 0.01), max(float(sz[2]) * r_xz, 0.01)),
                    color_rgb=(int(col[0]), int(col[1]), int(col[2])),
                    roughness=float(p.get("roughness", 0.72)),
                    metallic=float(p.get("metallic", 0.04)),
                    material_kind=str(p.get("material_kind", "generic")),
                    shape=str(p.get("shape", "box")),
                )
            )
        furniture.append(
            FurnitureGeometry(
                object_id=f["object_id"],
                label=f["label"],
                category=f["category"],
                center_xyz=(float(f["center_xyz"][0]), float(f["center_xyz"][1]), float(f["center_xyz"][2])),
                dimensions_xyz=(float(f["dimensions_xyz"][0]), float(f["dimensions_xyz"][1]), float(f["dimensions_xyz"][2])),
                yaw_rad=float(f["yaw_rad"]),
                confidence=float(f["confidence"]),
                dominant_color_rgb=dom_col,
                parts=scaled_parts,
            )
        )

    portals = [
        LightPortal(
            portal_id=lp["portal_id"],
            position_xyz=tuple(lp["position_xyz"]),
            inward_normal=tuple(lp["inward_normal"]),
            width_m=float(lp["width_m"]),
            height_m=float(lp["height_m"]),
            intensity=float(lp["intensity"]),
            color_kelvin=float(lp["color_kelvin"]),
        )
        for lp in measurements.get("light_portals", [])
    ]

    scene = RoomScene(
        room_id=measurements["room_id"],
        sensor_mode=measurements["accuracy_estimate"]["mode"],
        floor_polygon_xz=poly,
        ceiling_height_m=ceil_h,
        walls=walls,
        openings=openings,
        furniture=furniture,
        point_cloud=cloud,
        frames=[],
        scale_calibrated=True,
        scale_factor=float(measurements.get("scale_factor", 1.0)),
        light_portals=portals,
        surface_maps=surface_maps,
        pbr_maps_generated=bool(surface_maps),
    )

    # Persist updated scaled metadata so repeated /calibrate-scale calls compound accurately
    _save_scene_metadata(scene, meta_path)
    _export_room_glb(scene, artifacts_dir / "room.glb", measurements)
    _export_room_ply(cloud, artifacts_dir / "room.ply")
    _export_room_usdz(scene, artifacts_dir / "room.usdz")
    _export_floorplan_svg(scene, measurements, artifacts_dir / "floorplan.svg")
    (artifacts_dir / "measurements.json").write_text(json.dumps(measurements, indent=2), encoding="utf-8")


def _read_ply_rescale(path: Path, ratio_xz: float, *, ratio_y: float | None = None) -> FusedPointCloud:
    raw = path.read_bytes()
    marker = b"end_header\n"
    idx = raw.find(marker)
    if idx < 0:
        return FusedPointCloud(
            np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
        )
    hdr = raw[:idx].decode("ascii", errors="ignore")
    n = 0
    for line in hdr.splitlines():
        if line.startswith("element vertex "):
            n = int(line.split()[-1])
            break
    if n <= 0:
        return FusedPointCloud(
            np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
        )
    dtype = np.dtype(
        [
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ]
    )
    arr = np.frombuffer(raw, dtype=dtype, count=n, offset=idx + len(marker)).copy()
    rxz = float(ratio_xz)
    ry = float(ratio_y) if ratio_y is not None else rxz
    pts = np.column_stack([arr["x"] * rxz, arr["y"] * ry, arr["z"] * rxz]).astype(np.float32)
    nrms = np.column_stack([arr["nx"], arr["ny"], arr["nz"]]).astype(np.float32)
    if abs(rxz - ry) > 1e-4:
        # Inverse-transpose scaling for normals under anisotropic XZ/Y rescale
        nrms[:, 0] /= max(rxz, 1e-4)
        nrms[:, 1] /= max(ry, 1e-4)
        nrms[:, 2] /= max(rxz, 1e-4)
        nlen = np.maximum(np.linalg.norm(nrms, axis=1, keepdims=True), 1e-6)
        nrms /= nlen
    cols = np.column_stack([arr["red"], arr["green"], arr["blue"]]).astype(np.uint8)
    return FusedPointCloud(points=pts, normals=nrms, colors=cols)
