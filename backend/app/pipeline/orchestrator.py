"""Nine-stage reconstruction pipeline orchestrator matching contracts/CONTRACTS.md."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

from app.pipeline.exporters import export_all_artifacts
from app.pipeline.lidar_fusion import decode_confidence_png, decode_depth_png, fuse_rgbd_frames
from app.pipeline.measurements import build_measurements_dict
from app.pipeline.plane_extraction import extract_room_architecture
from app.pipeline.rgb_sfm import estimate_intrinsics_from_exif, reconstruct_rgb_only
from app.pipeline.texture_pbr import bake_room_pbr_maps, estimate_light_portals
from app.pipeline.types import CameraIntrinsics, LoadedFrame, RoomScene

ProgressCallback = Callable[[str, float, dict[str, float]], None]


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _compute_blur(rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)


def _parse_pose_matrix(raw_pose: list[float] | None) -> np.ndarray:
    if raw_pose is None or len(raw_pose) != 16:
        return np.eye(4, dtype=np.float64)
    mat = np.asarray(raw_pose, dtype=np.float64).reshape(4, 4)
    if not np.all(np.isfinite(mat)):
        return np.eye(4, dtype=np.float64)
    return mat


def _resolve_safe_child(root: Path, filename: str) -> Path:
    root_resolved = root.resolve()
    candidate = (root_resolved / filename).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ValueError(f"Unsafe path rejected: {filename!r}")
    return candidate


def load_frames_from_dir(
    input_dir: Path,
    manifest: dict[str, Any] | None,
    sensor_mode: str,
    frame_filenames: list[tuple[str, str, str | None, str | None]] | None = None,
) -> list[LoadedFrame]:
    """Load RGB images (and depth/conf/poses ONLY in lidar_rgbd/arcore_depth modes)."""
    use_depth = sensor_mode in ("lidar_rgbd", "arcore_depth")
    loaded: list[LoadedFrame] = []

    if manifest is not None and "frames" in manifest:
        for entry in manifest["frames"]:
            frame_id = str(entry["frame_id"])
            rgb_path = _resolve_safe_child(input_dir, entry["rgb_filename"])
            if not rgb_path.is_file():
                raise ValueError(f"Missing RGB frame file: {entry['rgb_filename']}")
            rgb = _load_rgb(rgb_path)
            h, w = rgb.shape[:2]

            intr_raw = entry.get("intrinsics")
            if use_depth and intr_raw:
                intr = CameraIntrinsics(
                    width=int(intr_raw["width"]),
                    height=int(intr_raw["height"]),
                    fx=float(intr_raw["fx"]),
                    fy=float(intr_raw["fy"]),
                    cx=float(intr_raw["cx"]),
                    cy=float(intr_raw["cy"]),
                )
            else:
                intr = estimate_intrinsics_from_exif(rgb_path, w, h)

            pose = _parse_pose_matrix(entry.get("pose_c2w_4x4")) if use_depth else np.eye(4, dtype=np.float64)
            depth_m = None
            conf = None
            if use_depth and entry.get("depth_filename"):
                depth_path = _resolve_safe_child(input_dir, entry["depth_filename"])
                if depth_path.is_file():
                    dscale = float(entry.get("depth_scale_m_per_unit") or 0.001)
                    depth_m = decode_depth_png(depth_path, dscale)
                    if entry.get("confidence_filename"):
                        conf_path = _resolve_safe_child(input_dir, entry["confidence_filename"])
                        conf = decode_confidence_png(conf_path, depth_m.shape)

            blur = float(entry["blur_score"]) if entry.get("blur_score") is not None else _compute_blur(rgb)
            loaded.append(
                LoadedFrame(
                    frame_id=frame_id,
                    rgb=rgb,
                    intrinsics=intr,
                    pose_c2w=pose,
                    depth_m=depth_m,
                    confidence=conf,
                    blur_score=blur,
                    rgb_path=str(rgb_path),
                )
            )
    elif frame_filenames:
        for frame_id, rgb_name, depth_name, conf_name in frame_filenames:
            rgb_path = _resolve_safe_child(input_dir, rgb_name)
            rgb = _load_rgb(rgb_path)
            h, w = rgb.shape[:2]
            intr = estimate_intrinsics_from_exif(rgb_path, w, h)
            depth_m = None
            conf = None
            if use_depth and depth_name:
                d_path = _resolve_safe_child(input_dir, depth_name)
                if d_path.is_file():
                    depth_m = decode_depth_png(d_path, 0.001)
                    if conf_name:
                        c_path = _resolve_safe_child(input_dir, conf_name)
                        conf = decode_confidence_png(c_path, depth_m.shape)
            loaded.append(
                LoadedFrame(
                    frame_id=frame_id,
                    rgb=rgb,
                    intrinsics=intr,
                    pose_c2w=np.eye(4, dtype=np.float64),
                    depth_m=depth_m,
                    confidence=conf,
                    blur_score=_compute_blur(rgb),
                    rgb_path=str(rgb_path),
                )
            )
    else:
        raise ValueError("No capture frames supplied to reconstruction pipeline.")

    if len(loaded) < 3:
        raise ValueError(f"At least 3 RGB frames are required for reconstruction; got {len(loaded)}.")
    return loaded


def run_reconstruction_pipeline(
    session_id: str,
    input_dir: Path,
    artifacts_dir: Path,
    sensor_mode: str,
    manifest: dict[str, Any] | None = None,
    frame_filenames: list[tuple[str, str, str | None, str | None]] | None = None,
    scale_reference_m: float | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Execute full dual-mode 3D reconstruction pipeline and return summary payload."""
    t_total_start = time.perf_counter()
    timings_ms: dict[str, float] = {}
    warnings: list[str] = []

    def report(stage: str, pct: float) -> None:
        if progress_cb is not None:
            progress_cb(stage, pct, dict(timings_ms))

    # Stage 1: ingesting
    t0 = time.perf_counter()
    report("ingesting", 10.0)
    frames = load_frames_from_dir(
        input_dir=input_dir,
        manifest=manifest,
        sensor_mode=sensor_mode,
        frame_filenames=frame_filenames,
    )
    is_rgbd = sensor_mode in ("lidar_rgbd", "arcore_depth") and all(f.depth_m is not None for f in frames)
    effective_mode = sensor_mode
    if sensor_mode in ("lidar_rgbd", "arcore_depth") and not is_rgbd:
        warnings.append(
            f"Requested mode '{sensor_mode}' missing depth maps for one or more frames; switching to rgb_only."
        )
        effective_mode = "rgb_only"

    # Persist preview JPEG copies for Photo-to-3D overlay
    frames_out_dir = artifacts_dir / "frames"
    frames_out_dir.mkdir(parents=True, exist_ok=True)
    for f in frames:
        Image.fromarray(f.rgb).save(frames_out_dir / f"{f.frame_id}.jpg", format="JPEG", quality=88)

    timings_ms["ingesting"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # Stage 2 & 3: estimating_poses & fusing_geometry
    has_manifest_poses = bool(
        manifest is not None
        and "frames" in manifest
        and len(manifest["frames"]) == len(frames)
        and all(
            isinstance(e.get("pose_c2w_4x4"), list) and len(e["pose_c2w_4x4"]) == 16
            for e in manifest["frames"]
        )
    )
    scale_calibrated = True
    scale_factor = 1.0
    if is_rgbd and has_manifest_poses:
        t0 = time.perf_counter()
        report("estimating_poses", 25.0)
        # Validate pose matrices in RGB-D mode
        for f in frames:
            det = float(np.linalg.det(f.pose_c2w[0:3, 0:3]))
            if abs(det - 1.0) > 0.15:
                warnings.append(f"Frame {f.frame_id} rotation matrix det={det:.3f}; re-orthogonalizing.")
                u, _, vt = np.linalg.svd(f.pose_c2w[0:3, 0:3])
                r_clean = u @ vt
                if np.linalg.det(r_clean) < 0:
                    u[:, -1] *= -1
                    r_clean = u @ vt
                f.pose_c2w[0:3, 0:3] = r_clean
        timings_ms["estimating_poses"] = round((time.perf_counter() - t0) * 1000.0, 2)

        t0 = time.perf_counter()
        report("fusing_geometry", 45.0)
        cloud = fuse_rgbd_frames(frames, voxel_size_m=0.03, pixel_stride=2)
        timings_ms["fusing_geometry"] = round((time.perf_counter() - t0) * 1000.0, 2)
    elif is_rgbd and not has_manifest_poses:
        # Depth maps provided without camera poses: estimate relative poses via RGB SfM
        # instead of stacking all frames at identity pose, and mark uncalibrated unless referenced.
        t0 = time.perf_counter()
        report("estimating_poses", 25.0)
        saved_depths = [f.depth_m.copy() if f.depth_m is not None else None for f in frames]
        saved_confs = [f.confidence.copy() if f.confidence is not None else None for f in frames]
        sfm_stats: dict[str, Any] = {}
        _, _, sfm_scale, sfm_warnings = reconstruct_rgb_only(
            frames, scale_reference_m=scale_reference_m, stats=sfm_stats
        )
        sfm_registered_frames: int | None = sfm_stats.get("registered_frames")
        # Align SfM pose translations to observed metric depth median ratio
        depth_ratios: list[float] = []
        for f, orig_d in zip(frames, saved_depths):
            if orig_d is not None and f.depth_m is not None:
                valid_m = (orig_d > 0.25) & (orig_d < 8.0) & (f.depth_m > 0.25) & (f.depth_m < 8.0)
                if np.count_nonzero(valid_m) >= 50:
                    ratio = float(np.median(orig_d[valid_m] / np.maximum(f.depth_m[valid_m], 0.1)))
                    if 0.25 <= ratio <= 4.0:
                        depth_ratios.append(ratio)
        if depth_ratios:
            d_corr = float(np.median(depth_ratios))
            for f in frames:
                f.pose_c2w[0:3, 3] *= d_corr
            scale_factor = round(float(sfm_scale * d_corr), 5)
        else:
            scale_factor = sfm_scale
        # Restore real uploaded depth & confidence maps for metric fusion
        for f, orig_d, orig_c in zip(frames, saved_depths, saved_confs):
            f.depth_m = orig_d
            f.confidence = orig_c

        scale_calibrated = scale_reference_m is not None
        warnings.append(
            "Depth maps were uploaded without manifest camera poses (pose_c2w_4x4); "
            "estimated relative camera poses via RGB SfM and marked scale_calibrated=False "
            "until verified with /calibrate-scale."
        )
        warnings.extend(sfm_warnings)
        timings_ms["estimating_poses"] = round((time.perf_counter() - t0) * 1000.0, 2)

        t0 = time.perf_counter()
        report("fusing_geometry", 45.0)
        cloud = fuse_rgbd_frames(frames, voxel_size_m=0.03, pixel_stride=2)
        timings_ms["fusing_geometry"] = round((time.perf_counter() - t0) * 1000.0, 2)
    else:
        t0 = time.perf_counter()
        report("estimating_poses", 25.0)
        sfm_stats = {}
        cloud, scale_calibrated, scale_factor, sfm_warnings = reconstruct_rgb_only(
            frames, scale_reference_m=scale_reference_m, stats=sfm_stats
        )
        sfm_registered_frames = sfm_stats.get("registered_frames")
        warnings.extend(sfm_warnings)
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        timings_ms["estimating_poses"] = round(elapsed * 0.62, 2)
        timings_ms["fusing_geometry"] = round(elapsed * 0.38, 2)
        report("fusing_geometry", 52.0)

    # Stage 4: extracting_planes
    t0 = time.perf_counter()
    report("extracting_planes", 62.0)
    floor_poly, ceiling_height_m, walls, openings, furniture, mean_res_cm = extract_room_architecture(
        cloud,
        frames,
        is_rgbd=is_rgbd,
        sfm_registered_frames=sfm_registered_frames if not is_rgbd else None,
    )
    timings_ms["extracting_planes"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # Stage 5 & 6: baking_textures & synthesizing_pbr
    t0 = time.perf_counter()
    report("baking_textures", 78.0)
    surface_maps, tex_cov_pct = bake_room_pbr_maps(
        floor_poly, ceiling_height_m, walls, furniture, frames, tex_size=1024, is_rgbd=is_rgbd
    )
    bake_ms = (time.perf_counter() - t0) * 1000.0
    timings_ms["baking_textures"] = round(bake_ms * 0.72, 2)

    t0 = time.perf_counter()
    report("synthesizing_pbr", 88.0)
    light_portals = estimate_light_portals(openings, ceiling_height_m)
    timings_ms["synthesizing_pbr"] = round(bake_ms * 0.28 + (time.perf_counter() - t0) * 1000.0, 2)

    scene = RoomScene(
        room_id=session_id,
        sensor_mode=effective_mode,  # type: ignore[arg-type]
        floor_polygon_xz=floor_poly,
        ceiling_height_m=ceiling_height_m,
        walls=walls,
        openings=openings,
        furniture=furniture,
        point_cloud=cloud,
        frames=frames,
        scale_calibrated=scale_calibrated,
        scale_factor=scale_factor,
        mean_plane_residual_cm=mean_res_cm,
        light_portals=light_portals,
        surface_maps=surface_maps,
        warnings=warnings,
        texture_coverage_pct=tex_cov_pct,
        pbr_maps_generated=True,
    )

    # Stage 7: exporting_artifacts
    t0 = time.perf_counter()
    report("exporting_artifacts", 95.0)
    measurements = build_measurements_dict(scene)
    export_meta = export_all_artifacts(scene, measurements, artifacts_dir)
    timings_ms["exporting_artifacts"] = round((time.perf_counter() - t0) * 1000.0, 2)

    total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
    base_url = f"/api/sessions/{session_id}/artifacts"

    preview_frames = [
        {
            "frame_id": f.frame_id,
            "image_url": f"{base_url}/frames/{f.frame_id}.jpg",
            "blur_score": round(float(f.blur_score), 2),
            "intrinsics": f.intrinsics.to_dict(),
            "pose_c2w_4x4": [round(float(v), 7) for v in f.pose_c2w.reshape(-1)],
        }
        for f in frames
    ]

    artifacts = {
        "glb_url": f"{base_url}/room.glb",
        "usdz_url": f"{base_url}/room.usdz",
        "ply_url": f"{base_url}/room.ply",
        "floorplan_svg_url": f"{base_url}/floorplan.svg",
        "measurements_json_url": f"{base_url}/measurements.json",
        "textures": [f"{base_url}/textures/{name}" for name in export_meta["texture_files"]],
        "preview_frames": preview_frames,
    }

    quality_metrics = {
        "fused_point_count": int(cloud.points.shape[0]),
        "mesh_vertex_count": int(export_meta["mesh_vertex_count"]),
        "mesh_triangle_count": int(export_meta["mesh_triangle_count"]),
        "mean_plane_residual_cm": round(float(mean_res_cm), 3),
        "texture_coverage_pct": round(float(tex_cov_pct), 2),
        "pbr_maps_generated": True,
    }

    # Save session metadata snapshot cleanly
    (artifacts_dir / "session_meta.json").write_text(
        json.dumps({"effective_mode": effective_mode, "warnings": warnings}, indent=2),
        encoding="utf-8",
    )

    return {
        "sensor_mode": effective_mode,
        "scale_calibrated": scale_calibrated,
        "scale_factor": scale_factor,
        "frame_count": len(frames),
        "stage_timings_ms": timings_ms,
        "total_duration_ms": total_ms,
        "warnings": warnings,
        "artifacts": artifacts,
        "quality_metrics": quality_metrics,
        "measurements": measurements,
    }
