"""Branch A: Metric LiDAR / ARCore RGB-D depth fusion into dense colored point clouds."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from scipy.spatial import cKDTree

from app.pipeline.types import CameraIntrinsics, FusedPointCloud, LoadedFrame

MIN_DEPTH_M = 0.15
MAX_DEPTH_M = 8.0
DEFAULT_CONF_THRESHOLD = 110
DEFAULT_VOXEL_SIZE_M = 0.03


def decode_depth_png(depth_path: Path, depth_scale_m_per_unit: float = 0.001) -> np.ndarray:
    """Decode a 16-bit lossless PNG depth map into float32 meters."""
    raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Failed to read depth map: {depth_path}")
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    depth_m = raw.astype(np.float32) * float(depth_scale_m_per_unit)
    depth_m = np.where(np.isfinite(depth_m), depth_m, 0.0)
    return depth_m


def decode_confidence_png(conf_path: Path | None, target_shape: tuple[int, int]) -> np.ndarray | None:
    """Decode an 8-bit grayscale confidence map resized to target (H, W) if needed."""
    if conf_path is None or not conf_path.is_file():
        return None
    raw = cv2.imread(str(conf_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    if raw.shape != target_shape:
        raw = cv2.resize(raw, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
    return raw.astype(np.uint8)


def filter_depth_edge_preserving(
    depth_m: np.ndarray,
    confidence: np.ndarray | None = None,
    min_depth_m: float = MIN_DEPTH_M,
    max_depth_m: float = MAX_DEPTH_M,
    conf_threshold: int = DEFAULT_CONF_THRESHOLD,
) -> np.ndarray:
    """Filter invalid/low-confidence depth and apply normalized bilateral smoothing."""
    valid = (depth_m >= min_depth_m) & (depth_m <= max_depth_m) & np.isfinite(depth_m)
    if confidence is not None and confidence.shape == depth_m.shape:
        valid &= confidence >= conf_threshold

    clean = np.where(valid, depth_m, 0.0).astype(np.float32)
    if not np.any(valid):
        return clean

    # Use bilateral filter only on valid depth without zero-bleeding across silhouettes
    valid_f = valid.astype(np.float32)
    bilat_d = cv2.bilateralFilter(clean, d=5, sigmaColor=0.06, sigmaSpace=3.0)
    bilat_w = cv2.bilateralFilter(valid_f, d=5, sigmaColor=0.5, sigmaSpace=3.0)
    # Keep filtered depth where local support is strong and edge jump is small
    smoothed = np.where(bilat_w > 0.5, bilat_d / np.maximum(bilat_w, 1e-4), clean)
    jump = np.abs(smoothed - clean)
    out = np.where(valid & (jump < 0.05), smoothed, clean)
    return out.astype(np.float32)


def unproject_frame(
    depth_m: np.ndarray,
    rgb: np.ndarray,
    intrinsics: CameraIntrinsics,
    pose_c2w: np.ndarray,
    stride: int = 2,
    min_depth_m: float = MIN_DEPTH_M,
    max_depth_m: float = MAX_DEPTH_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unproject one RGB-D frame into right-handed Y-up world coordinates + normals.

    Follows OpenGL / ARKit / ARCore camera convention: +X right, +Y up, -Z forward.
    """
    h, w = depth_m.shape
    if rgb.shape[:2] != (h, w):
        depth_rs = cv2.resize(depth_m, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        depth_m = depth_rs
        h, w = depth_m.shape

    d_sub = depth_m[::stride, ::stride]
    rgb_sub = rgb[::stride, ::stride]
    hs, ws = d_sub.shape

    us = (np.arange(ws, dtype=np.float32) * stride + 0.5)
    vs = (np.arange(hs, dtype=np.float32) * stride + 0.5)
    uu, vv = np.meshgrid(us, vs)

    fx = float(intrinsics.fx)
    fy = float(intrinsics.fy)
    cx = float(intrinsics.cx)
    cy = float(intrinsics.cy)

    x_cam = (uu - cx) * d_sub / fx
    y_cam = -(vv - cy) * d_sub / fy
    z_cam = -d_sub
    pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)  # (hs, ws, 3)

    # Estimate camera-space normals from finite differences
    dx_pts = np.zeros_like(pts_cam)
    dy_pts = np.zeros_like(pts_cam)
    dx_pts[:, 1:-1, :] = pts_cam[:, 2:, :] - pts_cam[:, :-2, :]
    dy_pts[1:-1, :, :] = pts_cam[2:, :, :] - pts_cam[:-2, :, :]
    # Cross (down x right) points toward camera (+Z_cam)
    normals_cam = np.cross(dy_pts, dx_pts)
    n_len = np.linalg.norm(normals_cam, axis=-1, keepdims=True)
    valid_n = n_len[..., 0] > 1e-6

    # Check depth continuity to suppress silhouette edge normals
    dz_x = np.abs(dx_pts[..., 2])
    dz_y = np.abs(dy_pts[..., 2])
    smooth_n = (dz_x < 0.18 * d_sub) & (dz_y < 0.18 * d_sub)

    valid = (d_sub >= min_depth_m) & (d_sub <= max_depth_m) & np.isfinite(d_sub) & valid_n & smooth_n
    if not np.any(valid):
        empty_f = np.zeros((0, 3), dtype=np.float32)
        return empty_f, empty_f, np.zeros((0, 3), dtype=np.uint8)

    normals_cam = normals_cam / np.maximum(n_len, 1e-6)
    # Orient normal toward camera origin (0,0,0) in camera space
    dot_cam = np.sum(normals_cam * (-pts_cam), axis=-1, keepdims=True)
    normals_cam = np.where(dot_cam < 0.0, -normals_cam, normals_cam)

    rot = pose_c2w[0:3, 0:3].astype(np.float32)
    trans = pose_c2w[0:3, 3].astype(np.float32)

    pts_w = pts_cam[valid] @ rot.T + trans
    norms_w = normals_cam[valid] @ rot.T
    norms_w /= np.maximum(np.linalg.norm(norms_w, axis=1, keepdims=True), 1e-6)
    colors = rgb_sub[valid].astype(np.uint8)
    return pts_w.astype(np.float32), norms_w.astype(np.float32), colors


def voxel_fuse_point_cloud(
    points: np.ndarray,
    normals: np.ndarray,
    colors: np.ndarray,
    voxel_size_m: float = DEFAULT_VOXEL_SIZE_M,
) -> FusedPointCloud:
    """Fuse multi-view points into a uniform metric voxel grid with color & normal averaging."""
    if points.shape[0] == 0:
        empty_f = np.zeros((0, 3), dtype=np.float32)
        return FusedPointCloud(empty_f, empty_f, np.zeros((0, 3), dtype=np.uint8))

    finite = np.all(np.isfinite(points), axis=1) & np.all(np.isfinite(normals), axis=1)
    points = points[finite]
    normals = normals[finite]
    colors = colors[finite]

    if points.shape[0] == 0:
        empty_f = np.zeros((0, 3), dtype=np.float32)
        return FusedPointCloud(empty_f, empty_f, np.zeros((0, 3), dtype=np.uint8))

    coords = np.floor(points / float(voxel_size_m)).astype(np.int64)
    # Shift to non-negative coordinates and pack into single 64-bit integer hash
    mins = coords.min(axis=0)
    shifted = coords - mins
    dims = shifted.max(axis=0) + 1
    stride_y = int(dims[2])
    stride_x = int(dims[1]) * stride_y
    keys = shifted[:, 0] * stride_x + shifted[:, 1] * stride_y + shifted[:, 2]

    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    n_vox = counts.shape[0]
    inv_counts = 1.0 / counts.astype(np.float64)

    fused_pts = np.empty((n_vox, 3), dtype=np.float32)
    fused_nrm = np.empty((n_vox, 3), dtype=np.float32)
    fused_col = np.empty((n_vox, 3), dtype=np.uint8)
    col_f = colors.astype(np.float64)

    for axis in range(3):
        fused_pts[:, axis] = (np.bincount(inverse, weights=points[:, axis], minlength=n_vox) * inv_counts).astype(
            np.float32
        )
        fused_nrm[:, axis] = (np.bincount(inverse, weights=normals[:, axis], minlength=n_vox) * inv_counts).astype(
            np.float32
        )
        c_mean = np.bincount(inverse, weights=col_f[:, axis], minlength=n_vox) * inv_counts
        fused_col[:, axis] = np.clip(np.rint(c_mean), 0, 255).astype(np.uint8)

    nrm_len = np.linalg.norm(fused_nrm, axis=1, keepdims=True)
    keep = nrm_len[:, 0] > 1e-4
    fused_pts = fused_pts[keep]
    fused_nrm = fused_nrm[keep] / np.maximum(nrm_len[keep], 1e-6)
    fused_col = fused_col[keep]
    return FusedPointCloud(points=fused_pts, normals=fused_nrm, colors=fused_col)


def remove_statistical_outliers(
    cloud: FusedPointCloud,
    nb_neighbors: int = 12,
    std_ratio: float = 2.6,
) -> FusedPointCloud:
    """Reject isolated floating noise points using k-NN distance statistics."""
    n = cloud.points.shape[0]
    if n <= nb_neighbors + 1:
        return cloud

    # Subsample query if cloud is huge to keep latency crisp
    tree = cKDTree(cloud.points)
    dists, _ = tree.query(cloud.points, k=nb_neighbors + 1, workers=-1)
    mean_d = dists[:, 1:].mean(axis=1)
    med = float(np.median(mean_d))
    mad = float(np.median(np.abs(mean_d - med))) * 1.4826
    std = float(np.std(mean_d))
    spread = max(mad, std * 0.5, 1e-3)
    threshold = max(med + std_ratio * spread, 0.075)
    keep = mean_d <= threshold
    if np.count_nonzero(keep) < max(200, int(0.4 * n)):
        return cloud
    return FusedPointCloud(
        points=cloud.points[keep],
        normals=cloud.normals[keep],
        colors=cloud.colors[keep],
    )


def fuse_rgbd_frames(
    frames: Sequence[LoadedFrame],
    voxel_size_m: float = DEFAULT_VOXEL_SIZE_M,
    pixel_stride: int = 2,
    conf_threshold: int = DEFAULT_CONF_THRESHOLD,
) -> FusedPointCloud:
    """Run full RGB-D fusion pipeline over loaded frames with metric depth & poses."""
    pts_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []
    col_list: list[np.ndarray] = []

    for frame in frames:
        if frame.depth_m is None:
            continue
        clean_depth = filter_depth_edge_preserving(
            frame.depth_m,
            confidence=frame.confidence,
            conf_threshold=conf_threshold,
        )
        frame.depth_m = clean_depth
        pts, nrm, col = unproject_frame(
            clean_depth,
            frame.rgb,
            frame.intrinsics,
            frame.pose_c2w,
            stride=pixel_stride,
        )
        if pts.shape[0] > 0:
            pts_list.append(pts)
            nrm_list.append(nrm)
            col_list.append(col)

    if not pts_list:
        raise ValueError("No valid metric depth points could be unprojected from input frames.")

    all_pts = np.concatenate(pts_list, axis=0)
    all_nrm = np.concatenate(nrm_list, axis=0)
    all_col = np.concatenate(col_list, axis=0)

    fused = voxel_fuse_point_cloud(all_pts, all_nrm, all_col, voxel_size_m=voxel_size_m)
    cleaned = remove_statistical_outliers(fused, nb_neighbors=12, std_ratio=2.8)
    return cleaned
