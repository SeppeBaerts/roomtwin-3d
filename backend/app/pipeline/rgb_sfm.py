"""Branch B: Multi-view RGB-only SfM, pose recovery, stereo densification, and scale calibration.

Ignores any depth maps or ground-truth poses completely. Estimates camera intrinsics from
EXIF metadata (or standard wide-angle smartphone prior), extracts SIFT (ORB fallback)
features, matches pairs with Lowe's ratio test (0.75), recovers relative poses with
cv2.findEssentialMat RANSAC + cv2.recoverPose, triangulates 3D landmarks, aligns global
frame-to-world poses, densifies per-frame depth maps, and calibrates metric scale.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import ExifTags, Image
from scipy.spatial import cKDTree

from app.pipeline.lidar_fusion import voxel_fuse_point_cloud, remove_statistical_outliers
from app.pipeline.types import CameraIntrinsics, FusedPointCloud, LoadedFrame

# OpenGL (+X right, +Y up, -Z forward) <-> OpenCV (+X right, +Y down, +Z forward)
_CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)
_DEFAULT_CEILING_PRIOR_M = 2.70


def estimate_intrinsics_from_exif(image_path: Path | None, width: int, height: int) -> CameraIntrinsics:
    """Estimate pinhole intrinsics from EXIF focal length or smartphone sensor prior."""
    fx: float | None = None
    if image_path is not None and image_path.is_file():
        try:
            with Image.open(image_path) as img:
                exif = img.getexif()
                if exif:
                    tags = {ExifTags.TAGS.get(k, str(k)): v for k, v in exif.items()}
                    f35 = tags.get("FocalLengthIn35mmFilm")
                    if f35 and float(f35) > 5.0:
                        fx = float(f35) / 36.0 * float(max(width, height))
                    else:
                        fl = tags.get("FocalLength")
                        if fl is not None:
                            fl_val = float(fl)
                            # Typical phone sensor width ~5.6-7.6mm; keep bounded sane FOV
                            if 2.0 <= fl_val <= 12.0:
                                fx = fl_val / 6.17 * float(max(width, height))
        except Exception:
            fx = None

    if fx is None or not math.isfinite(fx) or fx < 0.35 * max(width, height) or fx > 2.2 * max(width, height):
        if height > width:
            # Portrait smartphone wide-angle prior (~68 deg diagonal FOV equivalent)
            fx = 0.85 * math.hypot(float(width), float(height)) * 0.65
        else:
            # Standard indoor wide-angle prior (~69 deg horizontal FOV)
            fx = 0.72 * float(max(width, height))

    return CameraIntrinsics(
        width=width,
        height=height,
        fx=float(fx),
        fy=float(fx),
        cx=float(width) * 0.5,
        cy=float(height) * 0.5,
    )


def _preprocess_gray_for_features(gray: np.ndarray) -> np.ndarray:
    """Apply gentle CLAHE contrast normalization on dimly-lit frames before keypoint extraction."""
    if float(np.mean(gray)) < 95.0:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)
    return gray


def _extract_features(
    gray: np.ndarray,
    use_sift: bool = True,
    max_features: int = 1800,
) -> tuple[list[cv2.KeyPoint], np.ndarray | None, str]:
    gray_in = _preprocess_gray_for_features(gray)
    if use_sift and hasattr(cv2, "SIFT_create"):
        det = cv2.SIFT_create(nfeatures=max_features)
        kps, desc = det.detectAndCompute(gray_in, None)
        if desc is not None and len(kps) >= 30:
            return list(kps), desc, "sift"
    orb = cv2.ORB_create(nfeatures=max_features)
    kps, desc = orb.detectAndCompute(gray_in, None)
    return list(kps), desc, "orb"


def _match_descriptors(
    desc_a: np.ndarray | None,
    desc_b: np.ndarray | None,
    method: str,
    ratio: float = 0.75,
) -> list[cv2.DMatch]:
    if desc_a is None or desc_b is None or len(desc_a) < 8 or len(desc_b) < 8:
        return []
    norm = cv2.NORM_L2 if method == "sift" else cv2.NORM_HAMMING
    matcher = cv2.BFMatcher(norm)
    raw = matcher.knnMatch(desc_a, desc_b, k=2)
    good: list[cv2.DMatch] = []
    for pair in raw:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio * n.distance:
                good.append(m)
    return good


def _intrinsics_matrix(intr: CameraIntrinsics) -> np.ndarray:
    return np.array(
        [[intr.fx, 0.0, intr.cx], [0.0, intr.fy, intr.cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _triangulate_inliers(
    k1: np.ndarray,
    k2: np.ndarray,
    pts1: np.ndarray,
    pts2: np.ndarray,
    pose1_cv_w2c: np.ndarray,
    pose2_cv_w2c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate 3D world points (OpenCV world convention) and filter by cheirality & reproj error."""
    p1 = k1 @ pose1_cv_w2c[0:3, :]
    p2 = k2 @ pose2_cv_w2c[0:3, :]
    pts_4d = cv2.triangulatePoints(p1, p2, pts1.T, pts2.T)
    w = pts_4d[3, :]
    valid_w = np.abs(w) > 1e-6
    pts_3d = np.zeros((pts1.shape[0], 3), dtype=np.float64)
    pts_3d[valid_w] = (pts_4d[0:3, valid_w] / w[valid_w]).T

    # Cheirality & reprojection error checks in both views
    c1 = (pose1_cv_w2c[0:3, 0:3] @ pts_3d.T + pose1_cv_w2c[0:3, 3:4]).T
    c2 = (pose2_cv_w2c[0:3, 0:3] @ pts_3d.T + pose2_cv_w2c[0:3, 3:4]).T
    ok = valid_w & (c1[:, 2] > 0.1) & (c2[:, 2] > 0.1) & (c1[:, 2] < 25.0) & (c2[:, 2] < 25.0)

    if np.any(ok):
        proj1 = (k1 @ c1[ok].T).T
        uv1 = proj1[:, 0:2] / proj1[:, 2:3]
        err1 = np.linalg.norm(uv1 - pts1[ok], axis=1)

        proj2 = (k2 @ c2[ok].T).T
        uv2 = proj2[:, 0:2] / proj2[:, 2:3]
        err2 = np.linalg.norm(uv2 - pts2[ok], axis=1)

        good_err = (err1 < 3.5) & (err2 < 3.5)
        ok_idx = np.flatnonzero(ok)
        keep_mask = np.zeros(pts1.shape[0], dtype=bool)
        keep_mask[ok_idx[good_err]] = True
        return pts_3d[keep_mask], keep_mask

    return np.zeros((0, 3), dtype=np.float64), np.zeros(pts1.shape[0], dtype=bool)


def _fallback_ring_pose(idx: int, total: int, radius: float = 1.65, height: float = 1.45) -> np.ndarray:
    """Inward-facing ring camera pose fallback for severely textureless uploads."""
    angle = 2.0 * math.pi * float(idx) / float(max(total, 1))
    eye = np.array([math.sin(angle) * radius, height, -math.cos(angle) * radius], dtype=np.float64)
    target = np.array([0.0, 1.15, 0.0], dtype=np.float64)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    c2w = np.eye(4, dtype=np.float64)
    c2w[0:3, 0] = right
    c2w[0:3, 1] = up
    c2w[0:3, 2] = -fwd
    c2w[0:3, 3] = eye
    return c2w


def _estimate_relative_pose(
    kps_a: list[cv2.KeyPoint],
    kps_b: list[cv2.KeyPoint],
    matches: list[cv2.DMatch],
    k_a: np.ndarray,
    k_b: np.ndarray,
    *,
    allow_fallback: bool = False,
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Recover relative (R, t) mapping camera A -> camera B in OpenCV coords with optional fallback."""
    min_needed = 12 if allow_fallback else 16
    if len(matches) < min_needed:
        return False, np.eye(3), np.zeros((3, 1)), np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0, dtype=bool)

    pts_a = np.float64([kps_a[m.queryIdx].pt for m in matches])
    pts_b = np.float64([kps_b[m.trainIdx].pt for m in matches])
    same_k = bool(np.allclose(k_a, k_b))

    if not same_k:
        norm_a = np.column_stack([(pts_a[:, 0] - k_a[0, 2]) / k_a[0, 0], (pts_a[:, 1] - k_a[1, 2]) / k_a[1, 1]])
        norm_b = np.column_stack([(pts_b[:, 0] - k_b[0, 2]) / k_b[0, 0], (pts_b[:, 1] - k_b[1, 2]) / k_b[1, 1]])
    else:
        norm_a = pts_a
        norm_b = pts_b

    passes = ((1.5, 0.999, 12), (2.8, 0.995, 9)) if allow_fallback else ((1.5, 0.999, 12),)
    for thresh_px, prob, min_inliers in passes:
        if same_k:
            e_mat, mask = cv2.findEssentialMat(
                pts_a,
                pts_b,
                cameraMatrix=k_a,
                method=cv2.RANSAC,
                prob=prob,
                threshold=thresh_px,
            )
            if e_mat is None or mask is None or e_mat.shape != (3, 3):
                continue
            inliers_cnt, r_mat, t_vec, mask_pose = cv2.recoverPose(e_mat, pts_a, pts_b, k_a, mask=mask)
        else:
            e_mat, mask = cv2.findEssentialMat(
                norm_a,
                norm_b,
                focal=1.0,
                pp=(0.0, 0.0),
                method=cv2.RANSAC,
                prob=prob,
                threshold=thresh_px / max(k_a[0, 0], 100.0),
            )
            if e_mat is None or mask is None or e_mat.shape != (3, 3):
                continue
            inliers_cnt, r_mat, t_vec, mask_pose = cv2.recoverPose(
                e_mat, norm_a, norm_b, focal=1.0, pp=(0.0, 0.0), mask=mask
            )

        if inliers_cnt >= min_inliers and np.all(np.isfinite(r_mat)) and np.all(np.isfinite(t_vec)):
            keep = mask_pose.ravel() > 0
            if int(np.count_nonzero(keep)) >= min_inliers:
                return True, r_mat.astype(np.float64), t_vec.astype(np.float64), pts_a[keep], pts_b[keep], keep

    # Homography decomposition fallback ONLY when explicitly enabled (portrait / sparse captures)
    if allow_fallback and same_k and len(matches) >= 12:
        h_mat, h_mask = cv2.findHomography(pts_a, pts_b, cv2.RANSAC, 3.0)
        if h_mat is not None and h_mask is not None and int(np.count_nonzero(h_mask)) >= 10:
            try:
                num_sol, rs, ts, _ = cv2.decomposeHomographyMat(h_mat, k_a)
            except cv2.error:
                num_sol, rs, ts = 0, [], []
            h_keep = h_mask.ravel() > 0
            pa_h = pts_a[h_keep]
            pb_h = pts_b[h_keep]
            p_i = np.eye(4, dtype=np.float64)
            best_cnt = 0
            best_rt: tuple[np.ndarray, np.ndarray] | None = None
            for si in range(num_sol):
                r_c = rs[si]
                t_c = ts[si]
                if not np.all(np.isfinite(r_c)) or not np.all(np.isfinite(t_c)):
                    continue
                t_norm = float(np.linalg.norm(t_c))
                if t_norm < 1e-6:
                    continue
                t_unit = t_c / t_norm
                p_j = np.eye(4, dtype=np.float64)
                p_j[0:3, 0:3] = r_c
                p_j[0:3, 3] = t_unit.ravel()
                _, tri_mask = _triangulate_inliers(k_a, k_b, pa_h, pb_h, p_i, p_j)
                cnt = int(np.count_nonzero(tri_mask))
                if cnt > best_cnt:
                    best_cnt = cnt
                    best_rt = (r_c, t_unit)
            if best_rt is not None and best_cnt >= 8:
                return (
                    True,
                    best_rt[0].astype(np.float64),
                    best_rt[1].astype(np.float64),
                    pa_h,
                    pb_h,
                    h_keep,
                )

    return False, np.eye(3), np.zeros((3, 1)), np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0, dtype=bool)


def _densify_frame_depth_from_sparse(
    rgb: np.ndarray,
    uv: np.ndarray,
    depths: np.ndarray,
    min_depth: float = 0.25,
    max_depth: float = 8.0,
) -> np.ndarray:
    """Propagate sparse triangulated feature depths to a dense edge-aware depth map."""
    h, w = rgb.shape[:2]
    if uv.shape[0] < 6:
        # Uniform smooth depth prior weighted by vertical gradient (floor/ceiling/wall)
        ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        base = 2.6 - 0.55 * np.clip(ys, 0.0, 1.0)
        return np.broadcast_to(base, (h, w)).copy()

    # Work at quarter resolution for fast smooth interpolation, then upsample edge-aware
    sw, sh = max(32, w // 4), max(24, h // 4)
    sx, sy = sw / float(w), sh / float(h)
    pts = np.column_stack([uv[:, 0] * sx, uv[:, 1] * sy]).astype(np.float32)
    vals = np.clip(depths.astype(np.float32), min_depth, max_depth)

    gx, gy = np.meshgrid(np.arange(sw, dtype=np.float32), np.arange(sh, dtype=np.float32))
    grid_pts = np.column_stack([gx.ravel(), gy.ravel()])

    tree = cKDTree(pts)
    k = min(6, pts.shape[0])
    dists, idxs = tree.query(grid_pts, k=k)
    if k == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]
    weights = 1.0 / np.maximum(dists * dists + 1.5, 1e-3)
    num = np.sum(weights * vals[idxs], axis=1)
    den = np.sum(weights, axis=1)
    dense_small = (num / np.maximum(den, 1e-6)).reshape(sh, sw).astype(np.float32)

    dense_small = cv2.bilateralFilter(dense_small, d=5, sigmaColor=0.45, sigmaSpace=4.0)
    dense = cv2.resize(dense_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(dense, min_depth, max_depth).astype(np.float32)


def _align_world_up_and_center(
    poses_gl_c2w: list[np.ndarray],
    points_gl: np.ndarray,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Rotate reconstructed frame cluster so average camera up vector aligns with +Y."""
    ups = np.stack([p[0:3, 1] for p in poses_gl_c2w], axis=0)
    avg_up = ups.mean(axis=0)
    up_norm = np.linalg.norm(avg_up)
    if up_norm < 1e-6:
        rot_align = np.eye(3, dtype=np.float64)
    else:
        avg_up /= up_norm
        target = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = np.cross(avg_up, target)
        sin_a = float(np.linalg.norm(axis))
        cos_a = float(np.dot(avg_up, target))
        if sin_a < 1e-6:
            rot_align = np.eye(3, dtype=np.float64) if cos_a > 0 else np.diag([1.0, -1.0, -1.0])
        else:
            axis /= sin_a
            kmat = np.array(
                [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
                dtype=np.float64,
            )
            rot_align = np.eye(3) + sin_a * kmat + (1.0 - cos_a) * (kmat @ kmat)

    aligned_poses: list[np.ndarray] = []
    for p in poses_gl_c2w:
        np_p = np.eye(4, dtype=np.float64)
        np_p[0:3, 0:3] = rot_align @ p[0:3, 0:3]
        np_p[0:3, 3] = rot_align @ p[0:3, 3]
        aligned_poses.append(np_p)

    aligned_pts = (points_gl @ rot_align.T) if points_gl.shape[0] > 0 else points_gl
    return aligned_poses, aligned_pts


def reconstruct_rgb_only(
    frames: Sequence[LoadedFrame],
    scale_reference_m: float | None = None,
    stats: dict[str, Any] | None = None,
) -> tuple[FusedPointCloud, bool, float, list[str]]:
    """Run Branch B RGB-only SfM + dense stereo approximation + scale calibration.

    Returns: (point_cloud, scale_calibrated, scale_factor, warnings).
    """
    warnings: list[str] = []
    n = len(frames)
    if n < 3:
        raise ValueError("RGB-only reconstruction requires at least 3 images.")

    # Ensure intrinsics estimated purely from image size/EXIF (ignore any supplied poses/depth)
    features: list[tuple[list[cv2.KeyPoint], np.ndarray | None, str]] = []
    k_mats: list[np.ndarray] = []
    for f in frames:
        f.depth_m = None
        f.confidence = None
        h, w = f.rgb.shape[:2]
        if f.intrinsics is None or f.intrinsics.fx <= 0:
            path = Path(f.rgb_path) if f.rgb_path else None
            f.intrinsics = estimate_intrinsics_from_exif(path, w, h)
        gray = cv2.cvtColor(f.rgb, cv2.COLOR_RGB2GRAY)
        features.append(_extract_features(gray, use_sift=True))
        k_mats.append(_intrinsics_matrix(f.intrinsics))

    method = features[0][2]
    is_portrait = any(f.rgb.shape[0] > f.rgb.shape[1] for f in frames)
    # Pairwise matching: full graph for portrait/compact captures, sequential ring otherwise
    pair_matches: dict[tuple[int, int], list[cv2.DMatch]] = {}
    used_relaxed_ratio = False
    for i in range(n):
        if is_portrait and n <= 10:
            candidates = range(i + 1, n)
        else:
            cand_set = set()
            for step in (1, 2, 3):
                cand_set.add((i + step) % n)
            candidates = sorted(cand_set)
        for j in candidates:
            if j <= i or (i, j) in pair_matches:
                continue
            if features[i][2] != features[j][2]:
                continue
            matches = _match_descriptors(features[i][1], features[j][1], features[i][2], ratio=0.75)
            if is_portrait and len(matches) < 18:
                relaxed = _match_descriptors(features[i][1], features[j][1], features[i][2], ratio=0.80)
                if len(relaxed) > len(matches):
                    matches = relaxed
                    used_relaxed_ratio = True
            min_match = 12 if is_portrait else 14
            if len(matches) >= min_match:
                pair_matches[(i, j)] = matches

    def _register_pose_graph(
        matches_map: dict[tuple[int, int], list[cv2.DMatch]],
    ) -> tuple[
        dict[int, np.ndarray],
        list[np.ndarray],
        list[np.ndarray],
        dict[int, list[np.ndarray]],
        dict[int, list[np.ndarray]],
        dict[tuple[int, int], np.ndarray],
        int,
    ]:
        # Choose best seed pair with strong inlier count & parallax
        best_pair: tuple[int, int] | None = None
        best_score = 0
        best_pose_res = None
        for (i, j), matches in sorted(matches_map.items(), key=lambda kv: len(kv[1]), reverse=True)[:12]:
            ok, r_mat, t_vec, pts_a, pts_b, keep = _estimate_relative_pose(
                features[i][0], features[j][0], matches, k_mats[i], k_mats[j], allow_fallback=is_portrait
            )
            if not ok:
                continue
            score = int(np.count_nonzero(keep))
            if score > best_score:
                best_score = score
                best_pair = (i, j)
                best_pose_res = (r_mat, t_vec, pts_a, pts_b, keep, matches)

        p_w2c: dict[int, np.ndarray] = {}
        pts_cv_list: list[np.ndarray] = []
        col_list: list[np.ndarray] = []
        pf_uv: dict[int, list[np.ndarray]] = {i: [] for i in range(n)}
        pf_d: dict[int, list[np.ndarray]] = {i: [] for i in range(n)}
        lm_map: dict[tuple[int, int], np.ndarray] = {}
        recovered = 0

        if best_pair is not None and best_pose_res is not None:
            seed_i, seed_j = best_pair
            r_ij, t_ij, pts_a, pts_b, keep_mask, matches = best_pose_res
            p_i = np.eye(4, dtype=np.float64)
            p_j = np.eye(4, dtype=np.float64)
            p_j[0:3, 0:3] = r_ij
            p_j[0:3, 3] = t_ij.ravel()
            p_w2c[seed_i] = p_i
            p_w2c[seed_j] = p_j
            recovered = 2

            pts3d, tri_mask = _triangulate_inliers(k_mats[seed_i], k_mats[seed_j], pts_a, pts_b, p_i, p_j)
            kept_matches = [m for m, k in zip(matches, keep_mask) if k]
            valid_matches = [m for m, ok in zip(kept_matches, tri_mask) if ok]
            for pt3, m in zip(pts3d, valid_matches):
                lm_map[(seed_i, m.queryIdx)] = pt3
                lm_map[(seed_j, m.trainIdx)] = pt3
            if pts3d.shape[0] > 0:
                pts_cv_list.append(pts3d)
                uv_a = pts_a[tri_mask]
                cols = _sample_rgb_at_uv(frames[seed_i].rgb, uv_a)
                col_list.append(cols)
                pf_uv[seed_i].append(uv_a)
                pf_d[seed_i].append(pts3d[:, 2])
                c_j = (p_j[0:3, 0:3] @ pts3d.T + p_j[0:3, 3:4]).T
                pf_uv[seed_j].append(pts_b[tri_mask])
                pf_d[seed_j].append(c_j[:, 2])

            # Incremental PnP / Essential-matrix registration for remaining frames
            for _ in range(n):
                added = False
                for idx in range(n):
                    if idx in p_w2c:
                        continue
                    # First try PnP against already-triangulated 3D landmarks
                    obj_pts = []
                    img_pts = []
                    for prev in list(p_w2c.keys()):
                        key = (min(prev, idx), max(prev, idx))
                        ms = matches_map.get(key)
                        if not ms:
                            continue
                        for m in ms:
                            p_kp = m.queryIdx if prev < idx else m.trainIdx
                            c_kp = m.trainIdx if prev < idx else m.queryIdx
                            pt3 = lm_map.get((prev, p_kp))
                            if pt3 is not None:
                                obj_pts.append(pt3)
                                img_pts.append(features[idx][0][c_kp].pt)
                    if len(obj_pts) >= 12:
                        obj_arr = np.asarray(obj_pts, dtype=np.float64)
                        img_arr = np.asarray(img_pts, dtype=np.float64)
                        ok_pnp, rvec, tvec, inl = cv2.solvePnPRansac(
                            obj_arr,
                            img_arr,
                            k_mats[idx],
                            None,
                            reprojectionError=4.0,
                            confidence=0.99,
                            iterationsCount=120,
                        )
                        if ok_pnp and inl is not None and len(inl) >= 8:
                            rmat, _ = cv2.Rodrigues(rvec)
                            p_cur = np.eye(4, dtype=np.float64)
                            p_cur[0:3, 0:3] = rmat
                            p_cur[0:3, 3] = tvec.ravel()
                            p_w2c[idx] = p_cur
                            recovered += 1
                            added = True
                            _triangulate_with_neighbors(
                                idx,
                                p_w2c,
                                matches_map,
                                features,
                                k_mats,
                                frames,
                                lm_map,
                                pts_cv_list,
                                col_list,
                                pf_uv,
                                pf_d,
                            )
                            continue

                    # Else try Essential Matrix pose chaining (with homography fallback on portrait frames)
                    min_chain_matches = 12 if is_portrait else 16
                    nb_candidates: list[tuple[int, list[cv2.DMatch]]] = []
                    for prev in list(p_w2c.keys()):
                        key = (min(prev, idx), max(prev, idx))
                        ms = matches_map.get(key)
                        if ms and len(ms) >= min_chain_matches:
                            nb_candidates.append((prev, ms))
                    nb_candidates.sort(key=lambda item: len(item[1]), reverse=True)
                    for best_nb, best_ms in nb_candidates if is_portrait else nb_candidates[:1]:
                        if best_nb < idx:
                            ok_e, r_rel, t_rel, pa, pb, km = _estimate_relative_pose(
                                features[best_nb][0],
                                features[idx][0],
                                best_ms,
                                k_mats[best_nb],
                                k_mats[idx],
                                allow_fallback=is_portrait,
                            )
                        else:
                            ok_e, r_inv, t_inv, pb, pa, km = _estimate_relative_pose(
                                features[idx][0],
                                features[best_nb][0],
                                best_ms,
                                k_mats[idx],
                                k_mats[best_nb],
                                allow_fallback=is_portrait,
                            )
                            r_rel = r_inv.T
                            t_rel = -r_rel @ t_inv
                        if ok_e:
                            p_rel = np.eye(4, dtype=np.float64)
                            p_rel[0:3, 0:3] = r_rel
                            p_rel[0:3, 3] = t_rel.ravel()
                            p_w2c[idx] = p_rel @ p_w2c[best_nb]
                            recovered += 1
                            added = True
                            _triangulate_with_neighbors(
                                idx,
                                p_w2c,
                                matches_map,
                                features,
                                k_mats,
                                frames,
                                lm_map,
                                pts_cv_list,
                                col_list,
                                pf_uv,
                                pf_d,
                            )
                            break
                if not added:
                    break

        return p_w2c, pts_cv_list, col_list, pf_uv, pf_d, lm_map, recovered

    (
        poses_cv_w2c,
        all_pts_cv,
        all_col,
        per_frame_uv,
        per_frame_d,
        kp_to_3d,
        sfm_recovered_count,
    ) = _register_pose_graph(pair_matches)

    used_all_pairs_fallback = False
    already_all_pairs = is_portrait and n <= 10
    if sfm_recovered_count < 0.5 * n and n <= 16 and not already_all_pairs:
        used_all_pairs_fallback = True
        min_match = 12 if is_portrait else 14
        added_pairs = 0
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) in pair_matches:
                    continue
                if features[i][2] != features[j][2]:
                    continue
                matches = _match_descriptors(features[i][1], features[j][1], features[i][2], ratio=0.75)
                if len(matches) >= min_match:
                    pair_matches[(i, j)] = matches
                    added_pairs += 1
        if added_pairs > 0:
            cand_res = _register_pose_graph(pair_matches)
            old_pts_total = sum(arr.shape[0] for arr in all_pts_cv)
            new_pts_total = sum(arr.shape[0] for arr in cand_res[1])
            if cand_res[6] > sfm_recovered_count or (
                cand_res[6] == sfm_recovered_count and new_pts_total > old_pts_total
            ):
                (
                    poses_cv_w2c,
                    all_pts_cv,
                    all_col,
                    per_frame_uv,
                    per_frame_d,
                    kp_to_3d,
                    sfm_recovered_count,
                ) = cand_res

    if stats is not None:
        stats["registered_frames"] = int(sfm_recovered_count)
        stats["total_frames"] = int(n)
        stats["used_relaxed_ratio"] = bool(used_relaxed_ratio)
        stats["used_all_pairs_fallback"] = bool(used_all_pairs_fallback)

    ratio_note = "0.75/0.80 fallback" if used_relaxed_ratio else "0.75"
    fallback_note = ", all-pairs fallback" if used_all_pairs_fallback else ""
    if sfm_recovered_count < n:
        warnings.append(
            f"RGB SfM ({method.upper()}) registered {sfm_recovered_count}/{n} frames via feature matching "
            f"(Lowe ratio {ratio_note}{fallback_note}); remaining views initialized along smooth camera ring."
        )
    else:
        warnings.append(
            f"RGB-only SfM ({method.upper()}) recovered all {n}/{n} camera poses using Lowe ratio {ratio_note}{fallback_note} + Essential/Homography RANSAC."
        )

    # Convert registered OpenCV poses -> OpenGL camera-to-world poses
    poses_gl_c2w: list[np.ndarray] = []
    for i in range(n):
        if i in poses_cv_w2c:
            c2w_cv = np.linalg.inv(poses_cv_w2c[i])
            c2w_gl = _CV_TO_GL @ c2w_cv @ _CV_TO_GL
            poses_gl_c2w.append(c2w_gl)
        else:
            poses_gl_c2w.append(_fallback_ring_pose(i, n))

    # Gather sparse triangulated 3D cloud (OpenGL world coords)
    if all_pts_cv:
        pts_cv = np.concatenate(all_pts_cv, axis=0)
        cols_sparse = np.concatenate(all_col, axis=0)
        # Convert OpenCV world to OpenGL world: negate Y and Z
        pts_gl = pts_cv.copy()
        pts_gl[:, 1] *= -1.0
        pts_gl[:, 2] *= -1.0
        # Robust per-axis MAD + radial percentile outlier rejection
        med = np.median(pts_gl, axis=0)
        mad = np.median(np.abs(pts_gl - med), axis=0)
        sigma = np.maximum(mad * 1.4826, 0.15)
        keep_mad = np.all(np.abs(pts_gl - med) <= 3.2 * sigma[None, :], axis=1)
        dists = np.linalg.norm(pts_gl - med, axis=1)
        p90 = float(np.percentile(dists, 90)) if dists.size > 0 else 2.5
        keep_d = keep_mad & (dists <= max(p90 * 1.35, 1.8))
        if np.count_nonzero(keep_d) >= 24:
            pts_gl = pts_gl[keep_d]
            cols_sparse = cols_sparse[keep_d]
    else:
        pts_gl = np.zeros((0, 3), dtype=np.float64)
        cols_sparse = np.zeros((0, 3), dtype=np.uint8)

    poses_gl_c2w, pts_gl = _align_world_up_and_center(poses_gl_c2w, pts_gl)

    # Compute initial metric scale factor from robust [5%, 95%] vertical & horizontal extents
    scale_calibrated = False
    target_height = float(scale_reference_m) if scale_reference_m is not None else _DEFAULT_CEILING_PRIOR_M
    if scale_reference_m is not None:
        scale_calibrated = True
    else:
        warnings.append(
            "RGB-only mode uses an uncalibrated 2.70 m architectural ceiling prior; "
            "run /calibrate-scale with a known wall or span to lock exact metric scale."
        )

    if pts_gl.shape[0] >= 40:
        y_lo = float(np.percentile(pts_gl[:, 1], 5))
        y_hi = float(np.percentile(pts_gl[:, 1], 95))
        x_lo, x_hi = float(np.percentile(pts_gl[:, 0], 5)), float(np.percentile(pts_gl[:, 0], 95))
        z_lo, z_hi = float(np.percentile(pts_gl[:, 2], 5)), float(np.percentile(pts_gl[:, 2], 95))
        span_y = max(y_hi - y_lo, 0.25)
        span_xz_max = max(x_hi - x_lo, z_hi - z_lo, 0.40)

        # Sparse indoor features typically occupy ~76% of floor-to-ceiling height (blank ceilings/corners).
        # Also guard against flat vertical spreads by clamping horizontal-to-vertical aspect ratio.
        est_room_h = max(span_y / 0.76, span_xz_max / 2.15)
        if est_room_h < 0.35:
            scale_factor = 1.0
        else:
            scale_factor = float(np.clip(target_height / est_room_h, 0.12, 8.0))

        pts_gl = pts_gl * scale_factor
        y_shift = float(np.percentile(pts_gl[:, 1], 4)) - 0.12
        pts_gl[:, 1] -= y_shift
        for p in poses_gl_c2w:
            p[0:3, 3] *= scale_factor
            p[1, 3] -= y_shift

        # Keep estimated camera centers within plausible room interior bounds (never above ceiling)
        px0, px1 = float(np.percentile(pts_gl[:, 0], 8)), float(np.percentile(pts_gl[:, 0], 92))
        pz0, pz1 = float(np.percentile(pts_gl[:, 2], 8)), float(np.percentile(pts_gl[:, 2], 92))
        for p in poses_gl_c2w:
            p[0, 3] = float(np.clip(p[0, 3], px0, px1))
            p[1, 3] = float(np.clip(p[1, 3], 0.90, max(1.15, target_height - 0.45)))
            p[2, 3] = float(np.clip(p[2, 3], pz0, pz1))
    else:
        scale_factor = 1.0
        warnings.append("Limited sparse triangulation overlap; using architectural depth prior to densify views.")

    # Compute sensible per-frame max depth bound from scaled sparse cloud
    if pts_gl.shape[0] >= 40:
        sp_xz = max(
            float(np.percentile(pts_gl[:, 0], 95) - np.percentile(pts_gl[:, 0], 5)),
            float(np.percentile(pts_gl[:, 2], 95) - np.percentile(pts_gl[:, 2], 5)),
        )
        max_dense_depth = float(np.clip(sp_xz * 1.10, 3.2, 5.4))
    else:
        max_dense_depth = 4.2

    # Assign estimated poses & generate dense per-frame depth maps from sparse landmarks
    dense_pts: list[np.ndarray] = []
    dense_nrm: list[np.ndarray] = []
    dense_col: list[np.ndarray] = []
    for i, f in enumerate(frames):
        f.pose_c2w = poses_gl_c2w[i]
        uv_list = per_frame_uv[i]
        d_list = per_frame_d[i]
        if uv_list:
            uv_arr = np.concatenate(uv_list, axis=0)
            d_arr = np.concatenate(d_list, axis=0) * scale_factor
            # Filter outlier sparse depths for this frame via MAD
            if d_arr.size >= 8:
                d_med = float(np.median(d_arr))
                d_mad = max(float(np.median(np.abs(d_arr - d_med))) * 1.4826, 0.35)
                ok_d = (d_arr >= 0.35) & (d_arr <= min(max_dense_depth, d_med + 2.8 * d_mad))
                if np.count_nonzero(ok_d) >= 6:
                    uv_arr = uv_arr[ok_d]
                    d_arr = d_arr[ok_d]
        else:
            uv_arr = np.zeros((0, 2), dtype=np.float64)
            d_arr = np.zeros(0, dtype=np.float64)

        dense_d = _densify_frame_depth_from_sparse(
            f.rgb, uv_arr, d_arr, min_depth=0.35, max_depth=max_dense_depth
        )
        f.depth_m = dense_d
        f.confidence = np.full(dense_d.shape, 165 if uv_arr.shape[0] >= 12 else 120, dtype=np.uint8)

        # Backproject subsampled dense cloud for downstream plane extraction
        stride = 6
        h, w = dense_d.shape
        ds = dense_d[::stride, ::stride]
        cs = f.rgb[::stride, ::stride]
        hs, ws = ds.shape
        us = np.arange(ws, dtype=np.float32) * stride + 0.5
        vs = np.arange(hs, dtype=np.float32) * stride + 0.5
        uu, vv = np.meshgrid(us, vs)
        xc = (uu - f.intrinsics.cx) * ds / f.intrinsics.fx
        yc = -(vv - f.intrinsics.cy) * ds / f.intrinsics.fy
        zc = -ds
        pcam = np.stack([xc, yc, zc], axis=-1).reshape(-1, 3)
        rot = f.pose_c2w[0:3, 0:3].astype(np.float32)
        trn = f.pose_c2w[0:3, 3].astype(np.float32)
        pw = pcam @ rot.T + trn
        # Rough view-facing normals pointing toward camera center
        nw = trn[None, :] - pw
        nw /= np.maximum(np.linalg.norm(nw, axis=1, keepdims=True), 1e-6)
        dense_pts.append(pw.astype(np.float32))
        dense_nrm.append(nw.astype(np.float32))
        dense_col.append(cs.reshape(-1, 3).astype(np.uint8))

    # Merge sparse SfM points (higher weight/accuracy) + densified stereo points
    if pts_gl.shape[0] > 0:
        nrm_sp = np.zeros_like(pts_gl, dtype=np.float32)
        nrm_sp[:, 1] = 1.0
        dense_pts.append(pts_gl.astype(np.float32))
        dense_nrm.append(nrm_sp)
        dense_col.append(cols_sparse.astype(np.uint8))

    all_p = np.concatenate(dense_pts, axis=0)
    all_n = np.concatenate(dense_nrm, axis=0)
    all_c = np.concatenate(dense_col, axis=0)
    fused = voxel_fuse_point_cloud(all_p, all_n, all_c, voxel_size_m=0.05)
    cleaned = remove_statistical_outliers(fused, nb_neighbors=10, std_ratio=2.4)

    # Uniform post-densification scale refinement so vertical height and horizontal proportions stay accurate
    if cleaned.points.shape[0] >= 80:
        cp = cleaned.points.astype(np.float64)
        y05, y95 = float(np.percentile(cp[:, 1], 4)), float(np.percentile(cp[:, 1], 96))
        x05, x95 = float(np.percentile(cp[:, 0], 4)), float(np.percentile(cp[:, 0], 96))
        z05, z95 = float(np.percentile(cp[:, 2], 4)), float(np.percentile(cp[:, 2], 96))
        ey = max(y95 - y05, 0.5)
        exz = max(x95 - x05, z95 - z05, 0.8)
        # Keep uniform isotropic scaling anchored to vertical height while preventing >2.25x pancake inflation
        eff_y = max(ey, exz / 2.15)
        corr = float(np.clip(target_height / eff_y, 0.35, 2.2))
        if abs(corr - 1.0) > 0.04:
            cp = cp * corr
            y_floor_shift = float(np.percentile(cp[:, 1], 3))
            cp[:, 1] -= y_floor_shift
            cleaned.points = cp.astype(np.float32)
            for f in frames:
                f.pose_c2w[0:3, 3] = f.pose_c2w[0:3, 3] * corr
                f.pose_c2w[1, 3] -= y_floor_shift
                if f.depth_m is not None:
                    f.depth_m = (f.depth_m * corr).astype(np.float32)
            scale_factor *= corr

        # Guard against collapsed portrait RGB-only footprints where span_y / span_xz is unrealistically tall
        cp = cleaned.points.astype(np.float64)
        span_y_f = max(float(np.percentile(cp[:, 1], 96) - np.percentile(cp[:, 1], 4)), 0.5)
        span_x_f = max(float(np.percentile(cp[:, 0], 96) - np.percentile(cp[:, 0], 4)), 0.4)
        span_z_f = max(float(np.percentile(cp[:, 2], 96) - np.percentile(cp[:, 2], 4)), 0.4)
        span_xz_max_f = max(span_x_f, span_z_f)
        if span_y_f / span_xz_max_f > 0.92:
            # Uniformly expand XZ so the room maintains sane indoor proportions (target height/max_span <= 0.78)
            xz_boost = float(np.clip((span_y_f / 0.78) / span_xz_max_f, 1.0, 2.4))
            cx_m = float(np.median(cp[:, 0]))
            cz_m = float(np.median(cp[:, 2]))
            cp[:, 0] = (cp[:, 0] - cx_m) * xz_boost + cx_m
            cp[:, 2] = (cp[:, 2] - cz_m) * xz_boost + cz_m
            cleaned.points = cp.astype(np.float32)
            for f in frames:
                f.pose_c2w[0, 3] = (f.pose_c2w[0, 3] - cx_m) * xz_boost + cx_m
                f.pose_c2w[2, 3] = (f.pose_c2w[2, 3] - cz_m) * xz_boost + cz_m
            warnings.append(
                f"Clamped narrow RGB-only horizontal aspect ratio (span_y/span_xz={span_y_f / span_xz_max_f:.2f}) "
                f"with {xz_boost:.2f}x XZ expansion to prevent footprint collapse."
            )

    return cleaned, scale_calibrated, round(float(scale_factor), 5), warnings


def _sample_rgb_at_uv(rgb: np.ndarray, uv: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    xs = np.clip(np.rint(uv[:, 0]).astype(np.int32), 0, w - 1)
    ys = np.clip(np.rint(uv[:, 1]).astype(np.int32), 0, h - 1)
    return rgb[ys, xs].astype(np.uint8)


def _triangulate_with_neighbors(
    idx: int,
    poses_cv_w2c: dict[int, np.ndarray],
    pair_matches: dict[tuple[int, int], list[cv2.DMatch]],
    features: list[tuple[list[cv2.KeyPoint], np.ndarray | None, str]],
    k_mats: list[np.ndarray],
    frames: Sequence[LoadedFrame],
    kp_to_3d: dict[tuple[int, int], np.ndarray],
    all_pts_cv: list[np.ndarray],
    all_col: list[np.ndarray],
    per_frame_uv: dict[int, list[np.ndarray]],
    per_frame_d: dict[int, list[np.ndarray]],
) -> None:
    p_cur = poses_cv_w2c[idx]
    for prev in list(poses_cv_w2c.keys()):
        if prev == idx:
            continue
        key = (min(prev, idx), max(prev, idx))
        ms = pair_matches.get(key)
        if not ms or len(ms) < 12:
            continue
        if prev < idx:
            pts1 = np.float64([features[prev][0][m.queryIdx].pt for m in ms])
            pts2 = np.float64([features[idx][0][m.trainIdx].pt for m in ms])
            p1, p2 = poses_cv_w2c[prev], p_cur
            k1, k2 = k_mats[prev], k_mats[idx]
        else:
            pts1 = np.float64([features[idx][0][m.queryIdx].pt for m in ms])
            pts2 = np.float64([features[prev][0][m.trainIdx].pt for m in ms])
            p1, p2 = p_cur, poses_cv_w2c[prev]
            k1, k2 = k_mats[idx], k_mats[prev]

        pts3d, mask = _triangulate_inliers(k1, k2, pts1, pts2, p1, p2)
        if pts3d.shape[0] == 0:
            continue
        valid_ms = [m for m, ok in zip(ms, mask) if ok]
        for pt3, m in zip(pts3d, valid_ms):
            if prev < idx:
                kp_to_3d.setdefault((prev, m.queryIdx), pt3)
                kp_to_3d.setdefault((idx, m.trainIdx), pt3)
            else:
                kp_to_3d.setdefault((idx, m.queryIdx), pt3)
                kp_to_3d.setdefault((prev, m.trainIdx), pt3)
        all_pts_cv.append(pts3d)
        f_ref = frames[prev] if prev < idx else frames[idx]
        uv_ref = pts1[mask]
        all_col.append(_sample_rgb_at_uv(f_ref.rgb, uv_ref))
        c_cur = (p_cur[0:3, 0:3] @ pts3d.T + p_cur[0:3, 3:4]).T
        uv_cur = pts2[mask] if prev < idx else pts1[mask]
        per_frame_uv[idx].append(uv_cur)
        per_frame_d[idx].append(c_cur[:, 2])
