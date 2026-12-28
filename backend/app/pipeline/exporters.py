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


def _png_bytes(arr_rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr_rgb.astype(np.uint8)).save(buf, format="PNG", compress_level=1)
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return outward-facing (positions, normals, uvs, indices) for an axis-aligned box."""
    cx, cy, cz = center
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    faces = [
        # (4 corners CCW looking from outside, outward normal)
        ([(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)], (0.0, 0.0, 1.0)),
        ([(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)], (0.0, 0.0, -1.0)),
        ([(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)], (1.0, 0.0, 0.0)),
        ([(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)], (-1.0, 0.0, 0.0)),
        ([(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)], (0.0, 1.0, 0.0)),
        ([(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)], (0.0, -1.0, 0.0)),
    ]
    pos, nrm, uvs, idxs = [], [], [], []
    base = 0
    for corners, norm in faces:
        for (x, y, z), (u, v) in zip(corners, [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)]):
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


def _make_oriented_box_geometry(
    center: tuple[float, float, float],
    tangent: tuple[float, float, float],
    inward_normal: tuple[float, float, float],
    size_tny: tuple[float, float, float],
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
    local_pos, local_nrm, uvs, idxs = _make_box_geometry((0.0, 0.0, 0.0), (ht * 2.0, hy * 2.0, hn * 2.0))
    # Map local (x, y, z) -> (t_vec, y_vec, n_vec)
    basis = np.stack([t_vec, y_vec, n_vec], axis=1)  # 3x3
    world_pos = local_pos @ basis.T + np.array([cx, cy, cz], dtype=np.float32)
    world_nrm = local_nrm @ basis.T
    return world_pos.astype(np.float32), world_nrm.astype(np.float32), uvs, idxs


def _synthesize_procedural_pbr_maps(
    kind: str,
    color_rgb: tuple[int, int, int],
    roughness: float,
    metallic: float,
    size: int = 128,
) -> PBRMaterialMaps:
    """Generate compact tileable procedural PBR maps (baseColor, normal, metallicRoughness, occlusion)."""
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    base_col = np.array(color_rgb, dtype=np.float32)

    if kind == "sky_daylight":
        # Luminous sunlit sky gradient: warm horizon at bottom (v=1) to crisp daylight blue at top (v=0)
        sky_top = np.array([154.0, 206.0, 246.0], dtype=np.float32)
        sky_mid = np.array([210.0, 234.0, 250.0], dtype=np.float32)
        sky_bot = np.array([248.0, 244.0, 232.0], dtype=np.float32)
        t_top = np.clip(v / 0.55, 0.0, 1.0)[..., None]
        t_bot = np.clip((v - 0.55) / 0.45, 0.0, 1.0)[..., None]
        grad = np.where(v[..., None] < 0.55, sky_top * (1.0 - t_top) + sky_mid * t_top, sky_mid * (1.0 - t_bot) + sky_bot * t_bot)
        # Soft high-altitude cloud wisps
        wisp = 0.5 + 0.5 * np.sin(u * 2.0 * math.pi * 2.0 + np.sin(v * 2.0 * math.pi * 1.5)) * np.cos(v * 2.0 * math.pi * 2.0)
        grad = np.clip(grad + (wisp[..., None] - 0.5) * 14.0, 0, 255).astype(np.uint8)
        nrm = np.full((size, size, 3), [128, 128, 255], dtype=np.uint8)
        mr = np.full((size, size, 3), [255, 220, 0], dtype=np.uint8)
        ao = np.full((size, size, 3), 255, dtype=np.uint8)
        return PBRMaterialMaps(f"proc_{kind}", grad, nrm, mr, ao)

    if kind == "fabric":
        # Woven linen crosshatch warp/weft pattern
        warp = np.sin(u * 2.0 * math.pi * 28.0) * 0.5 + 0.5
        weft = np.sin(v * 2.0 * math.pi * 28.0) * 0.5 + 0.5
        weave = 0.55 * warp + 0.45 * weft
        slub = 0.5 + 0.5 * np.sin((u * 7.0 + v * 3.0) * 2.0 * math.pi)
        h_field = 0.70 * weave + 0.30 * slub
        shade = 0.90 + 0.18 * (h_field - 0.5)
        albedo = np.clip(base_col[None, None, :] * shade[..., None], 16, 248).astype(np.uint8)
        n_strength = 2.4
        r_var = 0.06
    elif kind == "wood":
        # Warm oak/walnut longitudinal grain fibers + subtle cathedral rings
        ring_arg = u * 2.0 * math.pi * 9.0 + 0.65 * np.sin(v * 2.0 * math.pi * 2.0 + u * 4.0)
        grain = 0.5 + 0.5 * np.sin(ring_arg)
        fine = 0.5 + 0.5 * np.sin(u * 2.0 * math.pi * 34.0 + v * 2.0)
        h_field = 0.68 * grain + 0.32 * fine
        shade = 0.86 + 0.24 * (h_field - 0.5)
        albedo = np.clip(base_col[None, None, :] * shade[..., None], 14, 248).astype(np.uint8)
        n_strength = 1.9
        r_var = 0.09
    elif kind == "marble":
        # Veined Carrara marble with diagonal organic grey veining
        turb = 0.45 * np.sin((u * 3.0 + v * 2.0) * 2.0 * math.pi) + 0.25 * np.sin((u * 7.0 - v * 5.0) * 2.0 * math.pi)
        vein = np.abs(np.sin((u * 2.0 + v * 1.5 + turb * 0.35) * math.pi))
        vein_dark = np.power(1.0 - vein, 5.0)
        h_field = 1.0 - 0.35 * vein_dark
        vein_col = np.array([158.0, 162.0, 168.0], dtype=np.float32)
        albedo = np.clip(
            base_col[None, None, :] * (1.0 - 0.42 * vein_dark[..., None]) + vein_col[None, None, :] * (0.42 * vein_dark[..., None]),
            20,
            252,
        ).astype(np.uint8)
        n_strength = 0.8
        r_var = 0.05
    elif kind == "metal":
        # Brushed brass / stainless steel horizontal micro-streaks
        streak = 0.5 + 0.5 * np.sin(v * 2.0 * math.pi * 42.0 + 0.3 * np.sin(u * 2.0 * math.pi * 3.0))
        h_field = streak
        shade = 0.93 + 0.14 * (h_field - 0.5)
        albedo = np.clip(base_col[None, None, :] * shade[..., None], 24, 250).astype(np.uint8)
        n_strength = 1.1
        r_var = 0.06
    else:
        # Satin architectural lacquer with ultra-fine micro-stipple
        stipple = 0.5 + 0.5 * np.sin(u * 2.0 * math.pi * 16.0) * np.cos(v * 2.0 * math.pi * 16.0)
        h_field = stipple
        shade = 0.97 + 0.06 * (h_field - 0.5)
        albedo = np.clip(base_col[None, None, :] * shade[..., None], 18, 250).astype(np.uint8)
        n_strength = 0.55
        r_var = 0.03

    # Synthesize tangent-space normal from procedural height field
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

    r_map = np.clip(roughness + r_var * (0.5 - h_field), 0.10, 0.96)
    mr = np.zeros((size, size, 3), dtype=np.uint8)
    mr[..., 0] = 255
    mr[..., 1] = np.clip(r_map * 255.0, 0, 255).astype(np.uint8)
    mr[..., 2] = int(np.clip(metallic * 255.0, 0, 245))

    ao_val = np.clip((0.92 + 0.08 * h_field) * 255.0, 180, 255).astype(np.uint8)
    ao = np.repeat(ao_val[..., None], 3, axis=-1)
    return PBRMaterialMaps(f"proc_{kind}", albedo, nrm, mr, ao)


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
        raw = _png_bytes(rgb_u8)
        bv_idx = self._add_buffer_view(raw)
        img_idx = len(self._images)
        self._images.append({"bufferView": bv_idx, "mimeType": "image/png"})
        tex_idx = len(self._textures)
        self._textures.append({"sampler": sampler, "source": img_idx})
        return tex_idx

    def add_pbr_material(
        self,
        pbr: PBRMaterialMaps,
        double_sided: bool = False,
        sampler: int = 0,
        emissive_factor: tuple[float, float, float] | None = None,
    ) -> int:
        base_tex = self.add_png_texture(pbr.base_color, sampler=sampler)
        norm_tex = self.add_png_texture(pbr.normal_map, sampler=sampler)
        mr_tex = self.add_png_texture(pbr.metallic_roughness, sampler=sampler)
        occ_tex = self.add_png_texture(pbr.occlusion, sampler=sampler)
        mat: dict[str, Any] = {
            "name": f"mat_{pbr.name}",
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

    def add_procedural_pbr_material(
        self,
        name: str,
        kind: str,
        color_rgb: tuple[int, int, int],
        roughness: float = 0.60,
        metallic: float = 0.04,
        double_sided: bool = False,
        emissive_factor: tuple[float, float, float] | None = None,
    ) -> int:
        # Quantize cache key slightly so matching furniture parts share one embedded texture set
        q_col = (int(color_rgb[0] // 4) * 4, int(color_rgb[1] // 4) * 4, int(color_rgb[2] // 4) * 4)
        key = (kind, q_col, int(round(roughness * 20)), int(round(metallic * 20)))
        if emissive_factor is None and key in self._proc_mat_cache:
            return self._proc_mat_cache[key]
        pbr = _synthesize_procedural_pbr_maps(kind, color_rgb, roughness, metallic, size=128)
        pbr.name = name
        idx = self.add_pbr_material(pbr, double_sided=double_sided, sampler=1, emissive_factor=emissive_factor)
        if emissive_factor is None:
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
        builder.add_pbr_material(scene.surface_maps["floor"], double_sided=False)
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
        builder.add_pbr_material(scene.surface_maps["ceiling"], double_sided=False)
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
            builder.add_pbr_material(scene.surface_maps[wall.wall_id], double_sided=False)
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
    trim_mat = builder.add_procedural_pbr_material("trim_baseboard", "lacquer", (238, 236, 230), roughness=0.40, metallic=0.02)
    cap_mat = builder.add_procedural_pbr_material("wall_top_cap", "lacquer", (222, 218, 210), roughness=0.58, metallic=0.02)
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
            b_pos, b_nrm, b_uv, b_idx = _make_oriented_box_geometry(bc, wall.tangent, wall.inward_normal, (seg_len, base_h, base_d))
            bb_prims.append((b_pos, b_nrm, b_uv, b_idx, trim_mat))
            vert_total += len(b_pos)
            tri_total += len(b_idx) // 3

        if bb_prims:
            children.append(
                builder.add_multipart_mesh_node(
                    f"trim_baseboard_{wall.index}",
                    bb_prims,
                    extras={"entity_type": "trim"},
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
            cap_c, wall.tangent, wall.inward_normal, (wall.length_m + cap_thick, cap_h, cap_thick)
        )
        children.append(
            builder.add_mesh_node(
                f"trim_wall_cap_{wall.index}",
                c_pos_b,
                c_nrm_b,
                c_uv_b,
                c_idx_b,
                cap_mat,
                extras={"entity_type": "trim"},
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
        double_sided=True,
    )
    sky_mat = builder.add_procedural_pbr_material(
        "window_sky_daylight",
        "sky_daylight",
        (210, 234, 250),
        roughness=0.90,
        metallic=0.0,
        double_sided=True,
        emissive_factor=(0.55, 0.62, 0.68),
    )
    casing_mat = builder.add_procedural_pbr_material("opening_casing", "lacquer", (242, 240, 235), roughness=0.36, metallic=0.02)
    mullion_mat = builder.add_procedural_pbr_material("window_mullion", "lacquer", (236, 234, 230), roughness=0.34, metallic=0.04)
    door_wood_mat = builder.add_procedural_pbr_material("door_walnut", "wood", (116, 80, 54), roughness=0.40, metallic=0.04)
    door_panel_mat = builder.add_procedural_pbr_material("door_walnut_panel", "wood", (96, 65, 43), roughness=0.44, metallic=0.04)
    handle_brass_mat = builder.add_procedural_pbr_material("door_handle_brass", "metal", (204, 174, 102), roughness=0.22, metallic=0.88)

    for op in scene.openings:
        tx, _, tz = op.tangent
        nx, _, nz = op.inward_normal
        cx, cy, cz = op.center_xyz
        hw = op.width_m * 0.5
        hh = op.height_m * 0.5

        if op.opening_type == "window":
            w_prims = []
            # Bright daylight exterior sky backing plane recessed slightly inside casing
            sky_push = 0.005
            sp0 = np.array([cx - tx * (hw - 0.02) + nx * sky_push, cy - (hh - 0.02), cz - tz * (hw - 0.02) + nz * sky_push], dtype=np.float32)
            sp1 = np.array([cx + tx * (hw - 0.02) + nx * sky_push, cy - (hh - 0.02), cz + tz * (hw - 0.02) + nz * sky_push], dtype=np.float32)
            sp2 = np.array([cx + tx * (hw - 0.02) + nx * sky_push, cy + (hh - 0.02), cz + tz * (hw - 0.02) + nz * sky_push], dtype=np.float32)
            sp3 = np.array([cx - tx * (hw - 0.02) + nx * sky_push, cy + (hh - 0.02), cz - tz * (hw - 0.02) + nz * sky_push], dtype=np.float32)
            s_pos = np.stack([sp0, sp1, sp2, sp3], axis=0)
            s_nrm = np.tile(np.asarray(op.inward_normal, dtype=np.float32)[None, :], (4, 1))
            s_uv = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
            tri_n = np.cross(sp1 - sp0, sp2 - sp0)
            s_idx = np.array([0, 1, 2, 0, 2, 3] if float(np.dot(tri_n, op.inward_normal)) >= 0.0 else [0, 2, 1, 0, 3, 2], dtype=np.uint32)
            w_prims.append((s_pos, s_nrm, s_uv, s_idx, sky_mat))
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
                # Protruding 3D window sill
                ((cx + nx * 0.036, cy - hh - 0.015, cz + nz * 0.036), (op.width_m + 0.09, 0.032, 0.072), casing_mat),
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
                fp, fn, fu, fi = _make_oriented_box_geometry(fc, op.tangent, op.inward_normal, fsz)
                w_prims.append((fp, fn, fu, fi, fmat))
                vert_total += len(fp)
                tri_total += len(fi) // 3

            # Translucent reflective glazing plane in front of sky backdrop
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
                dp, dn, du, di = _make_oriented_box_geometry(dc, op.tangent, op.inward_normal, dsz)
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

    # 6. Multi-part Semantic Furniture Meshes with Procedural PBR Material Maps
    for furn in scene.furniture:
        fcx, fcy, fcz = furn.center_xyz
        prims = []
        if furn.parts:
            for pi, part in enumerate(furn.parts):
                ox, oy, oz = part.offset_xyz
                p_pos, p_nrm, p_uv, p_idx = _make_box_geometry((fcx + ox, fcy + oy, fcz + oz), part.size_xyz)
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
            p_pos, p_nrm, p_uv, p_idx = _make_box_geometry(furn.center_xyz, furn.dimensions_xyz)
            mat_i = builder.add_procedural_pbr_material(
                furn.object_id, "wood", furn.dominant_color_rgb, roughness=0.52, metallic=0.04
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
                color3f inputs:diffuseColor = ({rgb[0]:.3f}, {rgb[1]:.3f}, {rgb[2]:.3f})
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

    # Furniture boxes
    for furn in scene.furniture:
        p_pos, _, p_uv, p_idx = _make_box_geometry(furn.center_xyz, furn.dimensions_xyz)
        r, g, b = furn.dominant_color_rgb
        fmat = add_color_mat(furn.object_id, (r / 255.0, g / 255.0, b / 255.0))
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
) -> None:
    """Rescale room.ply + textures-backed RoomScene shell and re-export all 5 artifacts cleanly."""
    from app.pipeline.plane_extraction import build_walls_from_polygon
    from app.pipeline.types import FurnitureGeometry, FurniturePartMesh, LightPortal, OpeningGeometry, PBRMaterialMaps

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

    # Read & rescale PLY point cloud
    ply_path = artifacts_dir / "room.ply"
    cloud = _read_ply_rescale(ply_path, ratio) if ply_path.is_file() else FusedPointCloud(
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
    r = float(ratio)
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
                    offset_xyz=(float(off[0]) * r, float(off[1]) * r, float(off[2]) * r),
                    size_xyz=(max(float(sz[0]) * r, 0.01), max(float(sz[1]) * r, 0.01), max(float(sz[2]) * r, 0.01)),
                    color_rgb=(int(col[0]), int(col[1]), int(col[2])),
                    roughness=float(p.get("roughness", 0.72)),
                    metallic=float(p.get("metallic", 0.04)),
                    material_kind=str(p.get("material_kind", "generic")),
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


def _read_ply_rescale(path: Path, ratio: float) -> FusedPointCloud:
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
    pts = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32) * float(ratio)
    nrms = np.column_stack([arr["nx"], arr["ny"], arr["nz"]]).astype(np.float32)
    cols = np.column_stack([arr["red"], arr["green"], arr["blue"]]).astype(np.uint8)
    return FusedPointCloud(points=pts, normals=nrms, colors=cols)
