"""Tests for Branch B RGB-only SIFT/ORB SfM pipeline (ignoring depth maps & ground truth poses)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from app.pipeline.orchestrator import run_reconstruction_pipeline
from app.schemas import validate_measurements


def test_rgb_only_on_benchmark_dataset_ignores_depth(datasets_root: Path, tmp_path: Path) -> None:
    ds_dir = datasets_root / "modern_living_room"
    raw_manifest = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
    # Strip depth, confidence, intrinsics, and poses completely
    rgb_manifest = {
        **raw_manifest,
        "sensor_mode": "rgb_only",
        "frames": [
            {
                "frame_id": f["frame_id"],
                "rgb_filename": f["rgb_filename"],
                "depth_filename": None,
                "confidence_filename": None,
                "depth_scale_m_per_unit": None,
                "intrinsics": None,
                "pose_c2w_4x4": None,
            }
            for f in raw_manifest["frames"]
        ],
    }

    art_dir = tmp_path / "rgb_living"
    res = run_reconstruction_pipeline(
        session_id="ses_rgb_living",
        input_dir=ds_dir,
        artifacts_dir=art_dir,
        sensor_mode="rgb_only",
        manifest=rgb_manifest,
    )
    m = res["measurements"]
    validate_measurements(m)
    assert res["sensor_mode"] == "rgb_only"
    assert res["scale_calibrated"] is False
    assert m["accuracy_estimate"]["confidence_level"] == "uncalibrated"
    assert res["quality_metrics"]["fused_point_count"] > 100
    assert res["quality_metrics"]["pbr_maps_generated"] is True
    assert res["quality_metrics"]["texture_coverage_pct"] >= 55.0, (
        f"Expected rgb_only texture coverage >= 55%, got {res['quality_metrics']['texture_coverage_pct']}%"
    )
    gt = json.loads((ds_dir / "ground_truth.json").read_text(encoding="utf-8"))
    area_err_pct = abs(m["summary"]["floor_area_m2"] - gt["floor_area_m2"]) / gt["floor_area_m2"] * 100.0
    assert area_err_pct <= 35.0, (
        f"Expected rgb_only area error <= 35%, got {area_err_pct:.1f}% "
        f"(est={m['summary']['floor_area_m2']}, gt={gt['floor_area_m2']})"
    )
    # Zero blank/flat walls (every wall basecolor PNG must have non-trivial Shannon entropy)
    wall_tex_paths = sorted((art_dir / "textures").glob("wall_*_basecolor.png"))
    assert len(wall_tex_paths) == m["summary"]["wall_count"]
    for wp in wall_tex_paths:
        arr = np.asarray(Image.open(wp).convert("L"), dtype=np.uint8)
        hist = np.bincount(arr.ravel(), minlength=256).astype(np.float64)
        p = hist[hist > 0] / hist.sum()
        ent = float(-(p * np.log2(p)).sum())
        assert ent >= 2.0, f"Blank/flat wall texture detected in {wp.name}: entropy={ent:.2f}"
    assert (art_dir / "room.glb").is_file()
    assert (art_dir / "room.ply").is_file()
    assert (art_dir / "room.usdz").is_file()
    assert (art_dir / "floorplan.svg").is_file()
    assert len(res["artifacts"]["preview_frames"]) == 12


def test_rgb_only_with_scale_reference_and_custom_photos(tmp_path: Path) -> None:
    # Synthesize 4 distinct textured JPEG photos without any manifest/depth
    in_dir = tmp_path / "custom_photos"
    in_dir.mkdir()
    rng = np.random.default_rng(7)
    tuples = []
    for i in range(4):
        base = np.zeros((240, 320, 3), dtype=np.uint8)
        base[:, :] = [210 - i * 8, 198 - i * 5, 180]
        # Draw textured architectural pattern so SIFT/ORB finds corners
        for r in range(20, 220, 28):
            for c in range(20 + i * 6, 300, 36):
                color = rng.integers(30, 220, size=3, dtype=np.uint8)
                base[r : r + 14, c : c + 18] = color
        name = f"photo_{i:02d}.jpg"
        Image.fromarray(base).save(in_dir / name, format="JPEG", quality=92)
        tuples.append((f"photo_{i:02d}", name, None, None))

    art_dir = tmp_path / "custom_out"
    res = run_reconstruction_pipeline(
        session_id="ses_custom_rgb",
        input_dir=in_dir,
        artifacts_dir=art_dir,
        sensor_mode="rgb_only",
        manifest=None,
        frame_filenames=tuples,
        scale_reference_m=2.75,
    )
    validate_measurements(res["measurements"])
    assert res["scale_calibrated"] is True
    assert res["measurements"]["accuracy_estimate"]["confidence_level"] == "medium"
    assert res["quality_metrics"]["mesh_triangle_count"] >= 8
