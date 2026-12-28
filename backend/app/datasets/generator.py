"""Physically-based vectorized multi-view synthetic benchmark dataset generator.

Generates 12 perspective 640x480 RGB JPEG frames, exact metric 16-bit PNG depth maps
(depth_scale_m_per_unit = 0.001), 8-bit confidence PNGs, manifest.json (validated
against contracts/capture_bundle.schema.json), and ground_truth.json for all four
locked rooms: modern_living_room, l_shaped_kitchen, master_bedroom, and
corner_sunlit_studio.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from app.config import COORDINATE_SYSTEM, DATASETS_DIR, SCHEMA_VERSION
from app.datasets.specs import ALL_ROOM_SPECS, RoomSpec
from app.schemas import validate_capture_bundle

DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480
DEFAULT_FX = 460.0
DEFAULT_FY = 460.0
DEPTH_SCALE_M_PER_UNIT = 0.001


def look_at_c2w(
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    up: tuple[float, float, float] = (0.0, 1.0, 0.0),
) -> np.ndarray:
    """Build 4x4 camera-to-world transform (OpenGL: +X right, +Y up, -Z forward)."""
    eye_v = np.asarray(eye, dtype=np.float64)
    tgt_v = np.asarray(target, dtype=np.float64)
    up_v = np.asarray(up, dtype=np.float64)

    forward = tgt_v - eye_v
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up_v)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)

    # Camera -Z is forward, so camera +Z is -forward
    mat = np.eye(4, dtype=np.float64)
    mat[0:3, 0] = right
    mat[0:3, 1] = true_up
    mat[0:3, 2] = -forward
    mat[0:3, 3] = eye_v
    return mat


def _hash2(ix: np.ndarray, iz: np.ndarray) -> np.ndarray:
    """Fast deterministic pseudo-random hash in [0, 1)."""
    n = np.sin(ix * 127.1 + iz * 311.7) * 43758.5453123
    return n - np.floor(n)


def _smooth_noise(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    ix = np.floor(x)
    iy = np.floor(y)
    fx = x - ix
    fy = y - iy
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    a = _hash2(ix, iy)
    b = _hash2(ix + 1.0, iy)
    c = _hash2(ix, iy + 1.0)
    d = _hash2(ix + 1.0, iy + 1.0)
    return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy


def _fbm(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    v = 0.55 * _smooth_noise(x, y)
    v += 0.30 * _smooth_noise(x * 2.13 + 7.1, y * 2.07 + 3.4)
    v += 0.15 * _smooth_noise(x * 4.31 + 1.9, y * 4.19 + 8.2)
    return v


def _shade_material(
    mat: str,
    u: np.ndarray,
    v: np.ndarray,
    wx: np.ndarray,
    wy: np.ndarray,
    wz: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Return (RGB float32 in [0,1], roughness scalar) for a material key."""
    n = u.shape[0]
    rgb = np.empty((n, 3), dtype=np.float32)

    if mat == "oak_parquet":
        plank_w = 0.18
        plank_l = 1.05
        row = np.floor(wx / plank_w)
        stagger = np.mod(row * 0.37, 1.0) * plank_l
        col = np.floor((wz + stagger) / plank_l)
        local_u = np.mod(wx, plank_w) / plank_w
        local_v = np.mod(wz + stagger, plank_l) / plank_l
        seed = _hash2(row, col)
        grain = 0.5 + 0.5 * np.sin((local_u * 26.0 + _fbm(wx * 2.8, wz * 0.7) * 5.2) * math.pi)
        fine = _smooth_noise(wx * 24.0, wz * 6.0)
        tone = 0.80 + 0.24 * seed + 0.10 * (grain - 0.5) + 0.06 * (fine - 0.5)
        seam = ((local_u < 0.032) | (local_u > 0.968) | (local_v < 0.010) | (local_v > 0.990)).astype(np.float32)
        tone *= 1.0 - 0.42 * seam
        rgb[:, 0] = np.clip(0.69 * tone, 0.0, 1.0)
        rgb[:, 1] = np.clip(0.51 * tone, 0.0, 1.0)
        rgb[:, 2] = np.clip(0.32 * tone, 0.0, 1.0)
        return rgb, 0.42

    if mat == "walnut_plank":
        plank_w = 0.16
        plank_l = 1.15
        row = np.floor(wz / plank_w)
        stagger = np.mod(row * 0.43, 1.0) * plank_l
        col = np.floor((wx + stagger) / plank_l)
        local_u = np.mod(wz, plank_w) / plank_w
        local_v = np.mod(wx + stagger, plank_l) / plank_l
        seed = _hash2(row, col)
        grain = 0.5 + 0.5 * np.sin((local_u * 28.0 + _fbm(wx * 0.9, wz * 3.1) * 4.8) * math.pi)
        tone = 0.78 + 0.26 * seed + 0.12 * (grain - 0.5)
        seam = ((local_u < 0.032) | (local_u > 0.968) | (local_v < 0.009) | (local_v > 0.991)).astype(np.float32)
        tone *= 1.0 - 0.45 * seam
        rgb[:, 0] = np.clip(0.42 * tone, 0.0, 1.0)
        rgb[:, 1] = np.clip(0.28 * tone, 0.0, 1.0)
        rgb[:, 2] = np.clip(0.18 * tone, 0.0, 1.0)
        return rgb, 0.38

    if mat == "honey_walnut_plank":
        plank_w = 0.17
        plank_l = 1.10
        row = np.floor(wx / plank_w)
        stagger = np.mod(row * 0.41, 1.0) * plank_l
        col = np.floor((wz + stagger) / plank_l)
        local_u = np.mod(wx, plank_w) / plank_w
        local_v = np.mod(wz + stagger, plank_l) / plank_l
        seed = _hash2(row, col)
        grain = 0.5 + 0.5 * np.sin((local_u * 24.0 + _fbm(wx * 2.5, wz * 0.8) * 4.6) * math.pi)
        fine = _smooth_noise(wx * 22.0, wz * 5.5)
        tone = 0.82 + 0.22 * seed + 0.10 * (grain - 0.5) + 0.05 * (fine - 0.5)
        seam = ((local_u < 0.030) | (local_u > 0.970) | (local_v < 0.009) | (local_v > 0.991)).astype(np.float32)
        tone *= 1.0 - 0.40 * seam
        rgb[:, 0] = np.clip(0.58 * tone, 0.0, 1.0)
        rgb[:, 1] = np.clip(0.40 * tone, 0.0, 1.0)
        rgb[:, 2] = np.clip(0.24 * tone, 0.0, 1.0)
        return rgb, 0.40

    if mat == "travertine_tile":
        tile = 0.60
        tx = np.floor(wx / tile)
        tz = np.floor(wz / tile)
        lu = np.mod(wx, tile) / tile
        lv = np.mod(wz, tile) / tile
        seed = _hash2(tx, tz)
        vein = _fbm(wx * 3.8 + seed * 3.0, wz * 2.4)
        grout = ((lu < 0.018) | (lu > 0.982) | (lv < 0.018) | (lv > 0.982)).astype(np.float32)
        base = 0.86 + 0.11 * (seed - 0.5) + 0.09 * (vein - 0.5)
        r = 0.83 * base
        g = 0.79 * base
        b = 0.72 * base
        rgb[:, 0] = np.clip(r * (1.0 - grout) + 0.46 * grout, 0.0, 1.0)
        rgb[:, 1] = np.clip(g * (1.0 - grout) + 0.44 * grout, 0.0, 1.0)
        rgb[:, 2] = np.clip(b * (1.0 - grout) + 0.40 * grout, 0.0, 1.0)
        return rgb, 0.35

    if mat == "carrara_marble":
        noise = _fbm(wx * 3.4 + wy * 2.1, wz * 3.4 + wy * 1.5)
        vein = np.power(np.abs(np.sin((wx * 3.2 + wz * 2.6 + noise * 4.5))), 0.35)
        vein2 = np.power(np.abs(np.sin((wx * 6.5 - wz * 4.2 + noise * 6.0))), 0.25)
        factor = 0.68 + 0.22 * vein + 0.10 * vein2
        rgb[:, 0] = np.clip(0.95 * factor, 0.0, 1.0)
        rgb[:, 1] = np.clip(0.95 * factor, 0.0, 1.0)
        rgb[:, 2] = np.clip(0.97 * factor, 0.0, 1.0)
        return rgb, 0.20

    if mat == "subway_tile":
        tw, th = 0.24, 0.10
        row = np.floor(wy / th)
        stagger = np.mod(row, 2.0) * 0.5 * tw
        lu = np.mod((wx + wz) + stagger, tw) / tw
        lv = np.mod(wy, th) / th
        grout = ((lu < 0.035) | (lu > 0.965) | (lv < 0.065) | (lv > 0.935)).astype(np.float32)
        gloss = 0.93 + 0.05 * _hash2(row, np.floor(((wx + wz) + stagger) / tw))
        rgb[:, 0] = np.clip(gloss * (1.0 - grout) + 0.58 * grout, 0.0, 1.0)
        rgb[:, 1] = np.clip((gloss + 0.01) * (1.0 - grout) + 0.59 * grout, 0.0, 1.0)
        rgb[:, 2] = np.clip((gloss + 0.02) * (1.0 - grout) + 0.60 * grout, 0.0, 1.0)
        return rgb, 0.24

    if mat in ("warm_plaster", "offwhite_plaster", "greige_plaster"):
        stipple = (_fbm(u * 4.5, v * 4.5) - 0.5) * 0.065
        micro = (_smooth_noise(u * 18.0, v * 18.0) - 0.5) * 0.028
        delta = stipple + micro
        if mat == "warm_plaster":
            base = (0.87, 0.84, 0.79)
        elif mat == "offwhite_plaster":
            base = (0.90, 0.90, 0.87)
        else:
            base = (0.81, 0.79, 0.75)
        rgb[:, 0] = np.clip(base[0] + delta, 0.0, 1.0)
        rgb[:, 1] = np.clip(base[1] + delta, 0.0, 1.0)
        rgb[:, 2] = np.clip(base[2] + delta, 0.0, 1.0)
        return rgb, 0.86

    if mat == "matte_ceiling":
        tex = (_smooth_noise(wx * 5.0, wz * 5.0) - 0.5) * 0.025
        # Subtle grid of warm recessed LED downlights
        dx = np.abs(np.mod(wx + 0.9, 1.8) - 0.9)
        dz = np.abs(np.mod(wz + 0.9, 1.8) - 0.9)
        dist2 = dx * dx + dz * dz
        in_lamp = (dist2 < 0.008).astype(np.float32)
        halo = np.exp(-dist2 / 0.14).astype(np.float32) * 0.10
        rgb[:, 0] = np.clip(0.92 + tex + halo + in_lamp * 0.25, 0.0, 1.0)
        rgb[:, 1] = np.clip(0.91 + tex + halo * 0.92 + in_lamp * 0.22, 0.0, 1.0)
        rgb[:, 2] = np.clip(0.89 + tex + halo * 0.75 + in_lamp * 0.14, 0.0, 1.0)
        return rgb, 0.90

    if mat == "woven_rug_cream":
        weave = 0.04 * np.sin((wx * 95.0) * math.pi) * np.sin((wz * 95.0) * math.pi)
        stripe = 0.045 * np.cos(wx * 9.0) + 0.025 * np.cos(wz * 12.0)
        border = ((np.abs(u - 0.5) > 0.43) | (np.abs(v - 0.5) > 0.43)).astype(np.float32)
        tone = 0.87 + weave + stripe - 0.10 * border
        rgb[:, 0] = np.clip(0.91 * tone, 0.0, 1.0)
        rgb[:, 1] = np.clip(0.88 * tone, 0.0, 1.0)
        rgb[:, 2] = np.clip(0.81 * tone, 0.0, 1.0)
        return rgb, 0.95

    if mat in ("woven_linen", "woven_linen_dark", "cushion_cream", "accent_terracotta", "accent_sage", "linen_duvet"):
        weave = 0.024 * (np.sin((wx + wz) * 62.0) * np.cos(wy * 62.0))
        soft = (_fbm(wx * 4.2 + wz * 3.2, wy * 5.0) - 0.5) * 0.065
        palette = {
            "woven_linen": (0.76, 0.73, 0.68),
            "woven_linen_dark": (0.49, 0.47, 0.44),
            "cushion_cream": (0.91, 0.88, 0.82),
            "accent_terracotta": (0.72, 0.37, 0.25),
            "accent_sage": (0.45, 0.55, 0.47),
            "linen_duvet": (0.87, 0.85, 0.81),
        }[mat]
        rgb[:, 0] = np.clip(palette[0] + weave + soft, 0.0, 1.0)
        rgb[:, 1] = np.clip(palette[1] + weave + soft, 0.0, 1.0)
        rgb[:, 2] = np.clip(palette[2] + weave + soft, 0.0, 1.0)
        return rgb, 0.92

    if mat in ("oak_solid", "walnut_dark"):
        grain = 0.08 * np.sin((wx * 18.0 + wz * 18.0 + _fbm(wx * 3.0, wy * 5.0 + wz * 3.0) * 4.2) * math.pi)
        base = (0.64, 0.47, 0.29) if mat == "oak_solid" else (0.29, 0.20, 0.14)
        rgb[:, 0] = np.clip(base[0] + grain * base[0], 0.0, 1.0)
        rgb[:, 1] = np.clip(base[1] + grain * base[1], 0.0, 1.0)
        rgb[:, 2] = np.clip(base[2] + grain * base[2], 0.0, 1.0)
        return rgb, 0.45

    if mat in ("cabinet_sage", "cabinet_charcoal", "warm_lacquer"):
        panel = (_smooth_noise(wx * 8.0 + wz * 8.0, wy * 8.0) - 0.5) * 0.03
        # Shaker seam lines every 0.52m
        mod_h = np.mod(wx + wz, 0.52) / 0.52
        seam = ((mod_h < 0.025) | (mod_h > 0.975)).astype(np.float32) * 0.16
        base = {
            "cabinet_sage": (0.43, 0.51, 0.46),
            "cabinet_charcoal": (0.21, 0.23, 0.25),
            "warm_lacquer": (0.86, 0.83, 0.78),
        }[mat]
        rgb[:, 0] = np.clip((base[0] + panel) * (1.0 - seam), 0.0, 1.0)
        rgb[:, 1] = np.clip((base[1] + panel) * (1.0 - seam), 0.0, 1.0)
        rgb[:, 2] = np.clip((base[2] + panel) * (1.0 - seam), 0.0, 1.0)
        return rgb, 0.48

    if mat == "brushed_steel":
        streak = 0.04 * np.sin(wx * 220.0 + wz * 220.0) + 0.06 * np.cos(wy * 3.5)
        val = np.clip(0.73 + streak, 0.0, 1.0)
        rgb[:, 0] = val * 0.96
        rgb[:, 1] = val * 0.98
        rgb[:, 2] = np.clip(val * 1.02, 0.0, 1.0)
        return rgb, 0.26

    if mat == "brass":
        streak = 0.06 * np.sin(wy * 80.0 + wx * 40.0)
        rgb[:, 0] = np.clip(0.79 + streak, 0.0, 1.0)
        rgb[:, 1] = np.clip(0.64 + streak * 0.8, 0.0, 1.0)
        rgb[:, 2] = np.clip(0.32 + streak * 0.4, 0.0, 1.0)
        return rgb, 0.24

    if mat == "screen_dark":
        refl = 0.05 * np.exp(-np.square((wx + wz) * 0.9 - wy * 0.4))
        rgb[:, 0] = np.clip(0.05 + refl * 0.7, 0.0, 1.0)
        rgb[:, 1] = np.clip(0.06 + refl * 0.9, 0.0, 1.0)
        rgb[:, 2] = np.clip(0.08 + refl * 1.3, 0.0, 1.0)
        return rgb, 0.12

    if mat == "lamp_shade":
        glow = 0.94 + 0.06 * np.cos((wy - 0.72) * 8.0)
        rgb[:, 0] = np.clip(1.0 * glow, 0.0, 1.0)
        rgb[:, 1] = np.clip(0.89 * glow, 0.0, 1.0)
        rgb[:, 2] = np.clip(0.71 * glow, 0.0, 1.0)
        return rgb, 0.85

    rgb[:, :] = 0.75
    return rgb, 0.75


def _shade_window_sky(u_loc: np.ndarray, v_loc: np.ndarray, style: str) -> np.ndarray:
    """Render bright daylight exterior sky/foliage gradient with crisp window mullions."""
    n = u_loc.shape[0]
    rgb = np.empty((n, 3), dtype=np.float32)

    # Sky gradient (v_loc=0 bottom, v_loc=1 top)
    t = np.clip(v_loc, 0.0, 1.0)
    sky_r = 0.84 * (1.0 - t) + 0.34 * t
    sky_g = 0.91 * (1.0 - t) + 0.60 * t
    sky_b = 0.97 * (1.0 - t) + 0.92 * t

    # Soft cloud wisps
    cloud = np.clip(_fbm(u_loc * 5.0 + 1.2, v_loc * 3.0 + 0.4) - 0.50, 0.0, 0.4) * 1.4
    sky_r = np.clip(sky_r + cloud * 0.35, 0.0, 1.0)
    sky_g = np.clip(sky_g + cloud * 0.33, 0.0, 1.0)
    sky_b = np.clip(sky_b + cloud * 0.28, 0.0, 1.0)

    # Subtle garden / horizon silhouette at lower 24%
    horizon_h = 0.22 + 0.07 * np.sin(u_loc * 11.0 + 0.7) + 0.04 * np.cos(u_loc * 23.0)
    if style == "balcony_glass":
        horizon_h += 0.08
    foliage = v_loc < horizon_h
    if np.any(foliage):
        leaf = 0.75 + 0.35 * _smooth_noise(u_loc[foliage] * 26.0, v_loc[foliage] * 18.0)
        sky_r[foliage] = np.clip(0.32 * leaf, 0.0, 1.0)
        sky_g[foliage] = np.clip(0.49 * leaf, 0.0, 1.0)
        sky_b[foliage] = np.clip(0.31 * leaf, 0.0, 1.0)

    # White architectural frame & mullions
    frame = (
        (u_loc < 0.045) | (u_loc > 0.955) | (v_loc < 0.055) | (v_loc > 0.945)
        | (np.abs(u_loc - 0.5) < 0.022)
        | (np.abs(v_loc - 0.52) < 0.022)
    )
    if style == "balcony_glass":
        frame |= (np.abs(u_loc - 0.5) < 0.032) | (np.abs(v_loc - 0.14) < 0.020)

    rgb[:, 0] = np.where(frame, 0.93, sky_r)
    rgb[:, 1] = np.where(frame, 0.92, sky_g)
    rgb[:, 2] = np.where(frame, 0.90, sky_b)
    return rgb


def _shade_door(u_loc: np.ndarray, v_loc: np.ndarray) -> np.ndarray:
    """Render walnut paneled wood entry door with white casing and brass lever."""
    n = u_loc.shape[0]
    rgb = np.empty((n, 3), dtype=np.float32)

    casing = (u_loc < 0.065) | (u_loc > 0.935) | (v_loc > 0.955)
    # Recessed door panels
    in_x = ((u_loc > 0.16) & (u_loc < 0.44)) | ((u_loc > 0.56) & (u_loc < 0.84))
    in_y = ((v_loc > 0.10) & (v_loc < 0.44)) | ((v_loc > 0.52) & (v_loc < 0.88))
    panel_border = (
        (np.abs(u_loc - 0.16) < 0.022) | (np.abs(u_loc - 0.44) < 0.022)
        | (np.abs(u_loc - 0.56) < 0.022) | (np.abs(u_loc - 0.84) < 0.022)
    ) & in_y
    panel_h = (
        (np.abs(v_loc - 0.10) < 0.015) | (np.abs(v_loc - 0.44) < 0.015)
        | (np.abs(v_loc - 0.52) < 0.015) | (np.abs(v_loc - 0.88) < 0.015)
    ) & in_x
    recess = (in_x & in_y).astype(np.float32) * 0.10
    bevel = (panel_border | panel_h).astype(np.float32) * 0.25

    grain = 0.07 * np.sin((u_loc * 34.0 + _fbm(u_loc * 6.0, v_loc * 3.0) * 3.8) * math.pi)
    wood_r = np.clip(0.46 + grain - recess - bevel, 0.0, 1.0)
    wood_g = np.clip(0.31 + grain * 0.75 - recess - bevel, 0.0, 1.0)
    wood_b = np.clip(0.20 + grain * 0.55 - recess - bevel, 0.0, 1.0)

    handle = (u_loc > 0.78) & (u_loc < 0.90) & (v_loc > 0.44) & (v_loc < 0.48)

    rgb[:, 0] = np.where(casing, 0.93, np.where(handle, 0.82, wood_r))
    rgb[:, 1] = np.where(casing, 0.92, np.where(handle, 0.67, wood_g))
    rgb[:, 2] = np.where(casing, 0.89, np.where(handle, 0.34, wood_b))
    return rgb


def _shade_wall_art(u_loc: np.ndarray, v_loc: np.ndarray, palette: str) -> np.ndarray:
    """Render framed artwork with wooden frame, cream mat, and geometric painting."""
    n = u_loc.shape[0]
    rgb = np.empty((n, 3), dtype=np.float32)

    frame = (u_loc < 0.045) | (u_loc > 0.955) | (v_loc < 0.055) | (v_loc > 0.945)
    mat = (u_loc < 0.11) | (u_loc > 0.89) | (v_loc < 0.13) | (v_loc > 0.87)

    if palette == "abstract_warm":
        r = np.full(n, 0.91, dtype=np.float32)
        g = np.full(n, 0.85, dtype=np.float32)
        b = np.full(n, 0.76, dtype=np.float32)
        sun = ((u_loc - 0.38) ** 2 + (v_loc - 0.60) ** 2) < 0.055
        arch = (np.abs(u_loc - 0.62) < 0.18) & (v_loc < 0.58)
        r = np.where(sun, 0.76, r)
        g = np.where(sun, 0.39, g)
        b = np.where(sun, 0.24, b)
        r = np.where(arch, 0.28, r)
        g = np.where(arch, 0.37, g)
        b = np.where(arch, 0.33, b)
    elif palette == "landscape_cool":
        r = 0.82 - 0.25 * v_loc
        g = 0.87 - 0.18 * v_loc
        b = 0.92 - 0.08 * v_loc
        ridge1 = v_loc < (0.44 + 0.12 * np.sin(u_loc * 5.2 + 0.3))
        ridge2 = v_loc < (0.28 + 0.07 * np.cos(u_loc * 7.8))
        r = np.where(ridge1, 0.38, r)
        g = np.where(ridge1, 0.49, g)
        b = np.where(ridge1, 0.56, b)
        r = np.where(ridge2, 0.22, r)
        g = np.where(ridge2, 0.31, g)
        b = np.where(ridge2, 0.36, b)
    elif palette == "botanical_sage":
        r = np.full(n, 0.92, dtype=np.float32)
        g = np.full(n, 0.91, dtype=np.float32)
        b = np.full(n, 0.87, dtype=np.float32)
        stem = (np.abs(u_loc - (0.50 + 0.04 * np.sin(v_loc * 4.5))) < 0.012) & (v_loc > 0.16) & (v_loc < 0.80)
        leaf_1 = (((u_loc - 0.39) * 1.4) ** 2 + ((v_loc - 0.42) * 0.9) ** 2) < 0.022
        leaf_2 = (((u_loc - 0.61) * 1.4) ** 2 + ((v_loc - 0.56) * 0.9) ** 2) < 0.020
        leaf_3 = (((u_loc - 0.43) * 1.5) ** 2 + ((v_loc - 0.68) * 1.0) ** 2) < 0.016
        leaves = leaf_1 | leaf_2 | leaf_3
        r = np.where(leaves, 0.38, np.where(stem, 0.27, r))
        g = np.where(leaves, 0.50, np.where(stem, 0.36, g))
        b = np.where(leaves, 0.40, np.where(stem, 0.28, b))
    else:
        r = np.full(n, 0.89, dtype=np.float32)
        g = np.full(n, 0.86, dtype=np.float32)
        b = np.full(n, 0.79, dtype=np.float32)
        band = (np.abs(u_loc - 0.50) < 0.22) & (np.abs(v_loc - 0.46) < 0.26)
        dot = ((u_loc - 0.50) ** 2 + (v_loc - 0.56) ** 2) < 0.025
        r = np.where(band, 0.74, r)
        g = np.where(band, 0.56, g)
        b = np.where(band, 0.27, b)
        r = np.where(dot, 0.19, r)
        g = np.where(dot, 0.21, g)
        b = np.where(dot, 0.23, b)

    # Cream mat and dark walnut frame
    rgb[:, 0] = np.where(frame, 0.25, np.where(mat, 0.94, r))
    rgb[:, 1] = np.where(frame, 0.18, np.where(mat, 0.92, g))
    rgb[:, 2] = np.where(frame, 0.13, np.where(mat, 0.88, b))
    return rgb


def _build_pixel_rays(width: int, height: int, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Return H*W x 3 unnormalized camera-space ray directions (with z = -1.0)."""
    us = np.arange(width, dtype=np.float32) + 0.5
    vs = np.arange(height, dtype=np.float32) + 0.5
    uu, vv = np.meshgrid(us, vs)
    dx = (uu - cx) / fx
    dy = -(vv - cy) / fy
    dz = -np.ones_like(dx)
    return np.stack([dx, dy, dz], axis=-1).reshape(-1, 3)


def _point_in_poly_xz(px: np.ndarray, pz: np.ndarray, poly: tuple[tuple[float, float], ...]) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon check in XZ plane."""
    inside = np.zeros(px.shape, dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, z1 = poly[i]
        x2, z2 = poly[(i + 1) % n]
        cond = (z1 > pz) != (z2 > pz)
        # Avoid divide by zero cleanly
        denom = (z2 - z1) if abs(z2 - z1) > 1e-12 else 1e-12
        x_int = x1 + (pz - z1) * (x2 - x1) / denom
        inside ^= cond & (px < x_int)
    return inside


def render_frame(
    spec: RoomSpec,
    c2w: np.ndarray,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fx: float = DEFAULT_FX,
    fy: float = DEFAULT_FY,
    cx: float | None = None,
    cy: float | None = None,
    rng: np.random.Generator | None = None,
    rays_cam: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render (rgb_uint8, depth_uint16_mm, confidence_uint8) for one camera pose."""
    if cx is None:
        cx = width * 0.5
    if cy is None:
        cy = height * 0.5
    if rays_cam is None:
        rays_cam = _build_pixel_rays(width, height, fx, fy, cx, cy)

    rot = c2w[0:3, 0:3].astype(np.float32)
    origin = c2w[0:3, 3].astype(np.float32)

    # Note: rays_cam has z_cam = -1.0, so t directly equals optical-axis Z-depth!
    d_world = rays_cam @ rot.T
    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
    dx = d_world[:, 0]
    dy = d_world[:, 1]
    dz = d_world[:, 2]

    n_rays = dx.shape[0]
    t_best = np.full(n_rays, 1e6, dtype=np.float32)
    hit_nx = np.zeros(n_rays, dtype=np.float32)
    hit_ny = np.ones(n_rays, dtype=np.float32)
    hit_nz = np.zeros(n_rays, dtype=np.float32)
    hit_kind = np.zeros(n_rays, dtype=np.int32)  # 0=floor,1=ceil,2=wall,3=box
    hit_idx = np.zeros(n_rays, dtype=np.int32)
    hit_u = np.zeros(n_rays, dtype=np.float32)
    hit_v = np.zeros(n_rays, dtype=np.float32)

    poly = spec.floor_polygon_xz
    ceil_h = float(spec.ceiling_height_m)
    eps = 1e-6

    # 1. Floor (Y = 0.0, normal +Y)
    valid_f = dy < -eps
    tf = np.where(valid_f, -oy / np.where(valid_f, dy, -1.0), 1e6)
    mask_f = valid_f & (tf > 0.05) & (tf < t_best)
    if np.any(mask_f):
        fx_hit = ox + tf[mask_f] * dx[mask_f]
        fz_hit = oz + tf[mask_f] * dz[mask_f]
        inside = _point_in_poly_xz(fx_hit, fz_hit, poly)
        upd = np.zeros(n_rays, dtype=bool)
        upd[mask_f] = inside
        t_best[upd] = tf[upd]
        hit_nx[upd] = 0.0
        hit_ny[upd] = 1.0
        hit_nz[upd] = 0.0
        hit_kind[upd] = 0

    # 2. Ceiling (Y = ceil_h, normal -Y)
    valid_c = dy > eps
    tc = np.where(valid_c, (ceil_h - oy) / np.where(valid_c, dy, 1.0), 1e6)
    mask_c = valid_c & (tc > 0.05) & (tc < t_best)
    if np.any(mask_c):
        cx_hit = ox + tc[mask_c] * dx[mask_c]
        cz_hit = oz + tc[mask_c] * dz[mask_c]
        inside = _point_in_poly_xz(cx_hit, cz_hit, poly)
        upd = np.zeros(n_rays, dtype=bool)
        upd[mask_c] = inside
        t_best[upd] = tc[upd]
        hit_nx[upd] = 0.0
        hit_ny[upd] = -1.0
        hit_nz[upd] = 0.0
        hit_kind[upd] = 1

    # 3. Vertical Walls
    n_walls = len(poly)
    wall_meta: list[tuple[tuple[float, float], tuple[float, float], float, float, float, float, float]] = []
    for wi in range(n_walls):
        x1, z1 = poly[wi]
        x2, z2 = poly[(wi + 1) % n_walls]
        ex = x2 - x1
        ez = z2 - z1
        wlen = math.hypot(ex, ez)
        tx, tz = ex / wlen, ez / wlen
        # Inward normal (-dz, 0, dx)
        nx, nz = -tz, tx
        wall_meta.append(((x1, z1), (x2, z2), wlen, tx, tz, nx, nz))

        # Backface cull: ray must oppose inward normal
        denom = dx * nx + dz * nz
        valid_w = denom < -eps
        dist_plane = (x1 - ox) * nx + (z1 - oz) * nz
        tw = np.where(valid_w, dist_plane / np.where(valid_w, denom, -1.0), 1e6)
        cand = valid_w & (tw > 0.05) & (tw < t_best)
        if not np.any(cand):
            continue
        hx = ox + tw[cand] * dx[cand]
        hy = oy + tw[cand] * dy[cand]
        hz = oz + tw[cand] * dz[cand]
        s = (hx - x1) * tx + (hz - z1) * tz
        ok = (s >= -0.002) & (s <= wlen + 0.002) & (hy >= -0.002) & (hy <= ceil_h + 0.002)
        if not np.any(ok):
            continue
        upd_idx = np.flatnonzero(cand)[ok]
        t_best[upd_idx] = tw[upd_idx]
        hit_nx[upd_idx] = nx
        hit_ny[upd_idx] = 0.0
        hit_nz[upd_idx] = nz
        hit_kind[upd_idx] = 2
        hit_idx[upd_idx] = wi
        hit_u[upd_idx] = s[ok]
        hit_v[upd_idx] = hy[ok]

    # 4. Furniture axis-aligned box parts
    boxes: list[tuple[np.ndarray, np.ndarray, str]] = []
    for furn in spec.furniture:
        cx_f, cy_f, cz_f = furn.center_xyz
        for part in furn.parts:
            px, py, pz = part.offset_xyz
            sx, sy, sz = part.size_xyz
            bmin = np.array([cx_f + px - sx * 0.5, cy_f + py - sy * 0.5, cz_f + pz - sz * 0.5], dtype=np.float32)
            bmax = np.array([cx_f + px + sx * 0.5, cy_f + py + sy * 0.5, cz_f + pz + sz * 0.5], dtype=np.float32)
            boxes.append((bmin, bmax, part.material))

    inv_dx = 1.0 / np.where(np.abs(dx) > eps, dx, np.sign(dx + eps) * eps)
    inv_dy = 1.0 / np.where(np.abs(dy) > eps, dy, np.sign(dy + eps) * eps)
    inv_dz = 1.0 / np.where(np.abs(dz) > eps, dz, np.sign(dz + eps) * eps)

    for bi, (bmin, bmax, _) in enumerate(boxes):
        tx1 = (bmin[0] - ox) * inv_dx
        tx2 = (bmax[0] - ox) * inv_dx
        tmin_x = np.minimum(tx1, tx2)
        tmax_x = np.maximum(tx1, tx2)

        ty1 = (bmin[1] - oy) * inv_dy
        ty2 = (bmax[1] - oy) * inv_dy
        tmin_y = np.minimum(ty1, ty2)
        tmax_y = np.maximum(ty1, ty2)

        tz1 = (bmin[2] - oz) * inv_dz
        tz2 = (bmax[2] - oz) * inv_dz
        tmin_z = np.minimum(tz1, tz2)
        tmax_z = np.maximum(tz1, tz2)

        t_enter = np.maximum(np.maximum(tmin_x, tmin_y), tmin_z)
        t_exit = np.minimum(np.minimum(tmax_x, tmax_y), tmax_z)
        cand = (t_exit >= t_enter) & (t_enter > 0.05) & (t_enter < t_best)
        if not np.any(cand):
            continue
        idx = np.flatnonzero(cand)
        te = t_enter[idx]
        t_best[idx] = te
        hit_kind[idx] = 3
        hit_idx[idx] = bi

        # Determine hit axis normal
        ex_m = np.abs(te - tmin_x[idx]) < 1e-4
        ey_m = (~ex_m) & (np.abs(te - tmin_y[idx]) < 1e-4)
        ez_m = (~ex_m) & (~ey_m)
        nx_b = np.where(ex_m, -np.sign(dx[idx]), 0.0).astype(np.float32)
        ny_b = np.where(ey_m, -np.sign(dy[idx]), 0.0).astype(np.float32)
        nz_b = np.where(ez_m, -np.sign(dz[idx]), 0.0).astype(np.float32)
        hit_nx[idx] = nx_b
        hit_ny[idx] = ny_b
        hit_nz[idx] = nz_b

    # World hit positions
    hit_x = ox + t_best * dx
    hit_y = oy + t_best * dy
    hit_z = oz + t_best * dz

    # Shade albedo & emissive flag
    albedo = np.full((n_rays, 3), 0.85, dtype=np.float32)
    emissive = np.zeros(n_rays, dtype=np.float32)
    roughness = np.full(n_rays, 0.80, dtype=np.float32)

    # Floor shading (+ optional area rug)
    m_floor = hit_kind == 0
    if np.any(m_floor):
        fi = np.flatnonzero(m_floor)
        c_floor, r_f = _shade_material(
            spec.floor_material, hit_x[fi], hit_z[fi], hit_x[fi], hit_y[fi], hit_z[fi]
        )
        albedo[fi] = c_floor
        roughness[fi] = r_f
        for rug in spec.rugs:
            rx, rz = rug.center_xz
            sx, sz = rug.size_xz
            ru = (hit_x[fi] - (rx - sx * 0.5)) / sx
            rv = (hit_z[fi] - (rz - sz * 0.5)) / sz
            on_rug = (ru >= 0.0) & (ru <= 1.0) & (rv >= 0.0) & (rv <= 1.0)
            if np.any(on_rug):
                ri = fi[on_rug]
                c_rug, r_rug = _shade_material(
                    rug.material, ru[on_rug], rv[on_rug], hit_x[ri], hit_y[ri], hit_z[ri]
                )
                albedo[ri] = c_rug
                roughness[ri] = r_rug

    # Ceiling shading
    m_ceil = hit_kind == 1
    if np.any(m_ceil):
        ci = np.flatnonzero(m_ceil)
        c_ceil, r_c = _shade_material(
            spec.ceiling_material, hit_x[ci], hit_z[ci], hit_x[ci], hit_y[ci], hit_z[ci]
        )
        albedo[ci] = c_ceil
        roughness[ci] = r_c

    # Wall shading (+ baseboards, crown molding, openings, framed art)
    trim_rgb = np.array(spec.trim_color_rgb, dtype=np.float32)
    m_wall = hit_kind == 2
    if np.any(m_wall):
        wi_all = np.flatnonzero(m_wall)
        c_w, r_w = _shade_material(
            spec.wall_material, hit_u[wi_all], hit_v[wi_all], hit_x[wi_all], hit_y[wi_all], hit_z[wi_all]
        )
        albedo[wi_all] = c_w
        roughness[wi_all] = r_w

        # Baseboard & crown molding
        baseboard = (hit_v[wi_all] < 0.12) | (hit_v[wi_all] > ceil_h - 0.10)
        if np.any(baseboard):
            bi_idx = wi_all[baseboard]
            albedo[bi_idx] = trim_rgb
            roughness[bi_idx] = 0.42

        # Openings (windows & doors)
        for op in spec.openings:
            om = (hit_idx[wi_all] == op.wall_index)
            if not np.any(om):
                continue
            cand_i = wi_all[om]
            u_loc = (hit_u[cand_i] - op.offset_along_wall_m) / op.width_m
            v_loc = (hit_v[cand_i] - op.sill_height_m) / op.height_m
            in_op = (u_loc >= 0.0) & (u_loc <= 1.0) & (v_loc >= 0.0) & (v_loc <= 1.0)
            if not np.any(in_op):
                continue
            oi = cand_i[in_op]
            if op.opening_type == "window":
                albedo[oi] = _shade_window_sky(u_loc[in_op], v_loc[in_op], op.style)
                emissive[oi] = 0.72
                roughness[oi] = 0.10
            else:
                albedo[oi] = _shade_door(u_loc[in_op], v_loc[in_op])
                roughness[oi] = 0.44

        # Framed gallery wall art
        for art in spec.wall_art:
            am = hit_idx[wi_all] == art.wall_index
            if not np.any(am):
                continue
            cand_i = wi_all[am]
            u0 = art.offset_along_wall_m - art.width_m * 0.5
            v0 = art.center_y_m - art.height_m * 0.5
            u_loc = (hit_u[cand_i] - u0) / art.width_m
            v_loc = (hit_v[cand_i] - v0) / art.height_m
            in_art = (u_loc >= 0.0) & (u_loc <= 1.0) & (v_loc >= 0.0) & (v_loc <= 1.0)
            if np.any(in_art):
                ai = cand_i[in_art]
                albedo[ai] = _shade_wall_art(u_loc[in_art], v_loc[in_art], art.palette)
                roughness[ai] = 0.65

    # Furniture box shading
    for bi, (_, _, mat_key) in enumerate(boxes):
        bm = (hit_kind == 3) & (hit_idx == bi)
        if not np.any(bm):
            continue
        idx_b = np.flatnonzero(bm)
        c_b, r_b = _shade_material(
            mat_key, hit_x[idx_b], hit_z[idx_b], hit_x[idx_b], hit_y[idx_b], hit_z[idx_b]
        )
        albedo[idx_b] = c_b
        roughness[idx_b] = r_b
        if mat_key == "lamp_shade":
            emissive[idx_b] = 0.85

    # Physically-inspired multi-light interior shading
    # Daylight portal light(s) from detected window(s)
    win_ops = [op for op in spec.openings if op.opening_type == "window"]
    if len(win_ops) > 1:
        key_term = np.zeros(n_rays, dtype=np.float32)
        spec_term = np.zeros(n_rays, dtype=np.float32)
        per_w = 0.84 / float(len(win_ops))
        vx = ox - hit_x
        vy = oy - hit_y
        vz = oz - hit_z
        vlen = np.maximum(np.sqrt(vx * vx + vy * vy + vz * vz), 1e-4)
        shininess = np.clip((1.0 - roughness) * 28.0 + 4.0, 4.0, 32.0)
        for wop in win_ops:
            (x1, z1), _, _, tx, tz, nx, nz = wall_meta[wop.wall_index]
            mid_u = wop.offset_along_wall_m + wop.width_m * 0.5
            mid_v = wop.sill_height_m + wop.height_m * 0.5
            lx = x1 + tx * mid_u + nx * 0.25
            ly = mid_v
            lz = z1 + tz * mid_u + nz * 0.25
            vlx = lx - hit_x
            vly = ly - hit_y
            vlz = lz - hit_z
            ldist2 = np.maximum(vlx * vlx + vly * vly + vlz * vlz, 0.35)
            ldist = np.sqrt(ldist2)
            vlx /= ldist
            vly /= ldist
            vlz /= ldist
            ndotl_k = np.maximum(hit_nx * vlx + hit_ny * vly + hit_nz * vlz, 0.0)
            atten_k = 1.0 / (1.0 + 0.065 * ldist2)
            key_term += ndotl_k * atten_k * per_w
            hx_v = vx / vlen + vlx
            hy_v = vy / vlen + vly
            hz_v = vz / vlen + vlz
            hlen = np.maximum(np.sqrt(hx_v * hx_v + hy_v * hy_v + hz_v * hz_v), 1e-4)
            ndoth = np.maximum((hit_nx * hx_v + hit_ny * hy_v + hit_nz * hz_v) / hlen, 0.0)
            spec_term += np.power(ndoth, shininess) * (1.0 - roughness) * (0.18 / len(win_ops)) * atten_k
        fx_l, fy_l, fz_l = 0.0, ceil_h - 0.22, 0.0
        vfx = fx_l - hit_x
        vfy = fy_l - hit_y
        vfz = fz_l - hit_z
        fdist2 = np.maximum(vfx * vfx + vfy * vfy + vfz * vfz, 0.40)
        fdist = np.sqrt(fdist2)
        ndotl_fill = np.maximum((hit_nx * vfx + hit_ny * vfy + hit_nz * vfz) / fdist, 0.0)
        fill_term = ndotl_fill * (1.0 / (1.0 + 0.08 * fdist2)) * 0.46
    else:
        if win_ops:
            wop = win_ops[0]
            (x1, z1), _, _, tx, tz, nx, nz = wall_meta[wop.wall_index]
            mid_u = wop.offset_along_wall_m + wop.width_m * 0.5
            mid_v = wop.sill_height_m + wop.height_m * 0.5
            lx = x1 + tx * mid_u + nx * 0.25
            ly = mid_v
            lz = z1 + tz * mid_u + nz * 0.25
        else:
            lx, ly, lz = 0.0, ceil_h - 0.35, 0.0

        # Key light (window daylight, cool-neutral 5400K)
        vlx = lx - hit_x
        vly = ly - hit_y
        vlz = lz - hit_z
        ldist2 = np.maximum(vlx * vlx + vly * vly + vlz * vlz, 0.35)
        ldist = np.sqrt(ldist2)
        vlx /= ldist
        vly /= ldist
        vlz /= ldist
        ndotl_key = np.maximum(hit_nx * vlx + hit_ny * vly + hit_nz * vlz, 0.0)
        atten_key = 1.0 / (1.0 + 0.065 * ldist2)
        key_term = ndotl_key * atten_key * 0.72

        # Warm overhead center fill light (3400K)
        fx_l, fy_l, fz_l = 0.0, ceil_h - 0.22, 0.0
        vfx = fx_l - hit_x
        vfy = fy_l - hit_y
        vfz = fz_l - hit_z
        fdist2 = np.maximum(vfx * vfx + vfy * vfy + vfz * vfz, 0.40)
        fdist = np.sqrt(fdist2)
        ndotl_fill = np.maximum((hit_nx * vfx + hit_ny * vfy + hit_nz * vfz) / fdist, 0.0)
        fill_term = ndotl_fill * (1.0 / (1.0 + 0.08 * fdist2)) * 0.46

        # Soft specular sheen from key light
        vx = ox - hit_x
        vy = oy - hit_y
        vz = oz - hit_z
        vlen = np.maximum(np.sqrt(vx * vx + vy * vy + vz * vz), 1e-4)
        hx_v = vx / vlen + vlx
        hy_v = vy / vlen + vly
        hz_v = vz / vlen + vlz
        hlen = np.maximum(np.sqrt(hx_v * hx_v + hy_v * hy_v + hz_v * hz_v), 1e-4)
        ndoth = np.maximum((hit_nx * hx_v + hit_ny * hy_v + hit_nz * hz_v) / hlen, 0.0)
        shininess = np.clip((1.0 - roughness) * 28.0 + 4.0, 4.0, 32.0)
        spec_term = np.power(ndoth, shininess) * (1.0 - roughness) * 0.22 * atten_key

    # Hemisphere ambient bounce (warm floor bounce, cool ceiling bounce)
    hemi = 0.5 + 0.5 * hit_ny
    amb_r = 0.46 * (1.0 - hemi) + 0.52 * hemi
    amb_g = 0.44 * (1.0 - hemi) + 0.51 * hemi
    amb_b = 0.41 * (1.0 - hemi) + 0.53 * hemi

    # Analytical edge/corner/floor-contact ambient occlusion
    min_wall_dist = np.full(n_rays, 10.0, dtype=np.float32)
    for (x1, z1), _, _, _, _, nx, nz in wall_meta:
        d_w = np.abs((hit_x - x1) * nx + (hit_z - z1) * nz)
        min_wall_dist = np.minimum(min_wall_dist, d_w)
    ao_floor = np.where(hit_kind == 0, 0.72 + 0.28 * np.clip(min_wall_dist / 0.55, 0.0, 1.0), 1.0)
    ao_ceil = np.where(hit_kind == 1, 0.80 + 0.20 * np.clip(min_wall_dist / 0.50, 0.0, 1.0), 1.0)
    ao_wall_v = np.where(
        hit_kind == 2,
        (0.80 + 0.20 * np.clip(hit_y / 0.40, 0.0, 1.0))
        * (0.84 + 0.16 * np.clip((ceil_h - hit_y) / 0.35, 0.0, 1.0)),
        1.0,
    )
    ao = np.clip(ao_floor * ao_ceil * ao_wall_v, 0.58, 1.0)

    # Soft contact shadow under furniture on floor
    m_f_idx = np.flatnonzero(hit_kind == 0)
    if m_f_idx.size > 0:
        fxp = hit_x[m_f_idx]
        fzp = hit_z[m_f_idx]
        shadow = np.ones(m_f_idx.size, dtype=np.float32)
        for furn in spec.furniture:
            fcx, _, fcz = furn.center_xyz
            fsx, _, fsz = furn.dimensions_xyz
            dx_s = np.maximum(np.abs(fxp - fcx) - fsx * 0.5, 0.0)
            dz_s = np.maximum(np.abs(fzp - fcz) - fsz * 0.5, 0.0)
            d_s = np.sqrt(dx_s * dx_s + dz_s * dz_s)
            shadow *= 0.62 + 0.38 * np.clip(d_s / 0.32, 0.0, 1.0)
        ao[m_f_idx] *= shadow

    # Combine lighting (preserve emissive windows/lamps brightly)
    irr_r = (amb_r + key_term * 0.96 + fill_term * 1.04) * ao
    irr_g = (amb_g + key_term * 0.98 + fill_term * 0.98) * ao
    irr_b = (amb_b + key_term * 1.05 + fill_term * 0.88) * ao

    shaded_r = albedo[:, 0] * (irr_r * (1.0 - emissive) + 1.08 * emissive) + spec_term
    shaded_g = albedo[:, 1] * (irr_g * (1.0 - emissive) + 1.06 * emissive) + spec_term
    shaded_b = albedo[:, 2] * (irr_b * (1.0 - emissive) + 1.04 * emissive) + spec_term

    # Soft filmic tone curve (Reinhard-inspired gentle roll-off)
    rgb_lin = np.stack([shaded_r, shaded_g, shaded_b], axis=-1)
    rgb_lin = np.clip(rgb_lin, 0.0, 4.0)
    rgb_out = rgb_lin / (1.0 + 0.16 * rgb_lin)
    rgb_out = np.clip(rgb_out, 0.0, 1.0)
    rgb_uint8 = (rgb_out * 255.0 + 0.5).astype(np.uint8).reshape(height, width, 3)

    # Realistic metric Z-depth (optical axis meters) with minor sensor noise
    depth_m = np.clip(t_best, 0.0, 12.0).astype(np.float32)
    if rng is not None:
        noise = rng.normal(0.0, 0.0022, size=depth_m.shape).astype(np.float32) * depth_m
        depth_m = np.clip(depth_m + noise, 0.15, 12.0)
    depth_m = np.where(t_best > 1e4, 0.0, depth_m)
    depth_u16 = np.clip(np.rint(depth_m / DEPTH_SCALE_M_PER_UNIT), 0, 65535).astype(np.uint16).reshape(height, width)

    # Realistic confidence map based on incidence angle and surface roughness
    cos_inc = np.abs(hit_nx * (dx / vlen) + hit_ny * (dy / vlen) + hit_nz * (dz / vlen))
    conf_f = 185.0 + 70.0 * np.clip(cos_inc, 0.0, 1.0) - 35.0 * (1.0 - roughness)
    conf_u8 = np.where(t_best > 1e4, 0, np.clip(conf_f, 90, 255)).astype(np.uint8).reshape(height, width)

    return rgb_uint8, depth_u16, conf_u8


def _compute_blur_score(rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def build_ground_truth_dict(spec: RoomSpec) -> dict[str, Any]:
    """Serialize exact ground truth metrics for evaluation and /api/datasets."""
    poly = spec.floor_polygon_xz
    xs = [p[0] for p in poly]
    zs = [p[1] for p in poly]
    width_x = round(max(xs) - min(xs), 4)
    depth_z = round(max(zs) - min(zs), 4)

    walls = []
    for i in range(len(poly)):
        x1, z1 = poly[i]
        x2, z2 = poly[(i + 1) % len(poly)]
        wlen = round(math.hypot(x2 - x1, z2 - z1), 4)
        walls.append(
            {
                "wall_id": f"wall_{i}",
                "label": spec.wall_labels[i],
                "start_xz": [x1, z1],
                "end_xz": [x2, z2],
                "length_m": wlen,
                "height_m": spec.ceiling_height_m,
                "area_m2": round(wlen * spec.ceiling_height_m, 4),
            }
        )

    return {
        "dataset_id": spec.dataset_id,
        "name": spec.name,
        "description": spec.description,
        "layout_type": spec.layout_type,
        "frame_count": len(spec.camera_positions),
        "floor_polygon_xz": [[x, z] for x, z in poly],
        "floor_area_m2": spec.floor_area_m2,
        "perimeter_m": spec.perimeter_m,
        "ceiling_height_m": spec.ceiling_height_m,
        "volume_m3": spec.volume_m3,
        "wall_count": len(poly),
        "opening_count": len(spec.openings),
        "furniture_count": len(spec.furniture),
        "bounding_box_m": {
            "width_x": width_x,
            "height_y": spec.ceiling_height_m,
            "depth_z": depth_z,
        },
        "walls": walls,
        "openings": [
            {
                "opening_id": op.opening_id,
                "opening_type": op.opening_type,
                "wall_id": f"wall_{op.wall_index}",
                "offset_along_wall_m": op.offset_along_wall_m,
                "width_m": op.width_m,
                "height_m": op.height_m,
                "sill_height_m": op.sill_height_m,
            }
            for op in spec.openings
        ],
        "furniture": [
            {
                "object_id": f.object_id,
                "label": f.label,
                "category": f.category,
                "center_xyz": list(f.center_xyz),
                "dimensions_xyz": list(f.dimensions_xyz),
                "yaw_rad": f.yaw_rad,
            }
            for f in spec.furniture
        ],
    }


def generate_dataset(
    dataset_id: str,
    output_root: Path | None = None,
    force: bool = False,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> Path:
    """Generate a complete synthetic room dataset on disk deterministically."""
    if dataset_id not in ALL_ROOM_SPECS:
        raise ValueError(f"Unknown dataset_id: {dataset_id!r}")
    spec = ALL_ROOM_SPECS[dataset_id]
    root = (output_root or DATASETS_DIR) / dataset_id
    manifest_path = root / "manifest.json"
    gt_path = root / "ground_truth.json"

    if not force and manifest_path.is_file() and gt_path.is_file():
        expected_first = root / "frame_000.jpg"
        expected_depth = root / "frame_000_depth.png"
        if expected_first.is_file() and expected_depth.is_file():
            try:
                existing_gt = json.loads(gt_path.read_text(encoding="utf-8"))
                if existing_gt == build_ground_truth_dict(spec):
                    return root
            except Exception:
                pass

    root.mkdir(parents=True, exist_ok=True)
    seed = sum(ord(ch) * (i + 1) for i, ch in enumerate(dataset_id)) + 2026
    rng = np.random.default_rng(seed)
    cx = width * 0.5
    cy = height * 0.5
    fx = DEFAULT_FX * (width / DEFAULT_WIDTH)
    fy = DEFAULT_FY * (height / DEFAULT_HEIGHT)
    rays_cam = _build_pixel_rays(width, height, fx, fy, cx, cy)

    frames_manifest: list[dict[str, Any]] = []
    base_ts = 1766881800000
    for idx, (eye, target) in enumerate(spec.camera_positions):
        c2w = look_at_c2w(eye, target)
        rgb, depth_u16, conf_u8 = render_frame(
            spec,
            c2w,
            width=width,
            height=height,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            rng=rng,
            rays_cam=rays_cam,
        )
        frame_id = f"frame_{idx:03d}"
        rgb_name = f"{frame_id}.jpg"
        depth_name = f"{frame_id}_depth.png"
        conf_name = f"{frame_id}_conf.png"

        Image.fromarray(rgb).save(root / rgb_name, format="JPEG", quality=92, optimize=False)
        Image.fromarray(depth_u16).save(root / depth_name, format="PNG")
        Image.fromarray(conf_u8).save(root / conf_name, format="PNG")

        frames_manifest.append(
            {
                "frame_id": frame_id,
                "rgb_filename": rgb_name,
                "depth_filename": depth_name,
                "confidence_filename": conf_name,
                "depth_scale_m_per_unit": DEPTH_SCALE_M_PER_UNIT,
                "timestamp_ms": base_ts + idx * 900,
                "intrinsics": {
                    "width": width,
                    "height": height,
                    "fx": round(fx, 3),
                    "fy": round(fy, 3),
                    "cx": round(cx, 3),
                    "cy": round(cy, 3),
                },
                "pose_c2w_4x4": [round(float(v), 7) for v in c2w.reshape(-1)],
                "tracking_state": "normal",
                "blur_score": round(_compute_blur_score(rgb), 2),
            }
        )

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "session_name": spec.name,
        "sensor_mode": "lidar_rgbd",
        "coordinate_system": COORDINATE_SYSTEM,
        "captured_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device_info": {
            "platform": "synthetic",
            "device_model": "RoomTwin-PBR-Raycaster-v1",
            "os_version": "1.0.0",
            "has_lidar": True,
            "has_depth_api": True,
        },
        "frames": frames_manifest,
    }
    validate_capture_bundle(manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    gt_dict = build_ground_truth_dict(spec)
    gt_path.write_text(json.dumps(gt_dict, indent=2), encoding="utf-8")
    return root


def ensure_all_datasets(output_root: Path | None = None, force: bool = False) -> dict[str, Path]:
    """Ensure all four locked synthetic benchmark datasets exist on disk."""
    paths: dict[str, Path] = {}
    for dataset_id in ALL_ROOM_SPECS:
        paths[dataset_id] = generate_dataset(dataset_id, output_root=output_root, force=force)
    return paths


if __name__ == "__main__":
    result = ensure_all_datasets(force=True)
    for ds_id, path in result.items():
        print(f"Generated {ds_id} -> {path}")
