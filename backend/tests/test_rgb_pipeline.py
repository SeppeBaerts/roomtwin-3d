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


def test_portrait_480x640_rgb_only_and_aspect_safe_calibrate_scale(datasets_root: Path, tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from app.main import create_app
    from app.pipeline.measurements import compute_calibration_axis_ratios, rescale_measurements_dict
    from app.pipeline.rgb_sfm import estimate_intrinsics_from_exif

    # 1. Portrait intrinsics prior uses diagonal-based wide-angle FOV (not narrow 55 deg HFOV)
    intr_p = estimate_intrinsics_from_exif(None, 480, 640)
    assert intr_p.width == 480 and intr_p.height == 640
    assert abs(intr_p.fx - (0.85 * (480**2 + 640**2) ** 0.5 * 0.65)) < 1e-2

    # 2. Build 6 portrait 480x640 RGB-only frames cropped from modern_living_room and run reconstruction
    ds_dir = datasets_root / "modern_living_room"
    in_dir = tmp_path / "portrait_frames"
    in_dir.mkdir()
    tuples = []
    for i in range(6):
        src = Image.open(ds_dir / f"frame_{i:03d}.jpg").convert("RGB")
        sw, sh = src.size
        # Center-crop to 3:4 portrait aspect then resize to exact 480x640
        crop_w = int(round(sh * 0.75))
        left = max(0, (sw - crop_w) // 2)
        portrait = src.crop((left, 0, left + crop_w, sh)).resize((480, 640), Image.Resampling.LANCZOS)
        fname = f"portrait_{i:02d}.jpg"
        portrait.save(in_dir / fname, format="JPEG", quality=92)
        tuples.append((f"portrait_{i:02d}", fname, None, None))

    art_dir = tmp_path / "portrait_out"
    res = run_reconstruction_pipeline(
        session_id="ses_portrait_rgb",
        input_dir=in_dir,
        artifacts_dir=art_dir,
        sensor_mode="rgb_only",
        manifest=None,
        frame_filenames=tuples,
    )
    m = res["measurements"]
    validate_measurements(m)
    assert res["sensor_mode"] == "rgb_only"
    assert res["scale_calibrated"] is False
    # Aspect clamp prevents collapsed 1.8x2.5m footprints
    bbox = m["summary"]["bounding_box_m"]
    assert max(bbox["width_x"], bbox["depth_z"]) >= 2.8, f"Portrait room collapsed: {bbox}"

    # 3. Aspect-safe /calibrate-scale keeps ceiling height inside [2.15, 3.85] m on extreme rgb_only scale ratios
    extreme_m = json.loads(json.dumps(m))
    extreme_m["walls"][0]["length_m"] = 1.80
    r_xz, r_y, note = compute_calibration_axis_ratios(extreme_m, 3.0, is_horizontal_span=True)
    assert abs(r_xz - 3.0) < 1e-6
    assert note is not None and "Aspect-safe" in note
    scaled = rescale_measurements_dict(extreme_m, 3.0, is_horizontal_span=True)
    validate_measurements(scaled)
    assert 2.15 <= scaled["summary"]["ceiling_height_m"] <= 3.85
    assert 2.40 <= scaled["summary"]["ceiling_height_m"] <= 3.40
    # Confirm exact horizontal wall scaling on wall_0
    orig_w0 = m["walls"][0]["length_m"]
    scaled_w0 = scaled["walls"][0]["length_m"]
    assert abs(scaled_w0 - orig_w0 * 3.0) < 0.02

    # Uniform scaling preserved when ceiling height stays inside [2.15, 3.85] m
    r_xz_u, r_y_u, note_u = compute_calibration_axis_ratios(m, 1.05, is_horizontal_span=True)
    assert r_xz_u == r_y_u == 1.05
    assert note_u is None

    # 4. End-to-end API /calibrate-scale appends warning note when clamping Y
    app = create_app(sessions_root=tmp_path / "ses_cal", datasets_root=datasets_root, auto_generate_datasets=False)
    with TestClient(app) as client:
        files = [("frames", (fname, (in_dir / fname).read_bytes(), "image/jpeg")) for _, fname, _, _ in tuples]
        r_post = client.post("/api/sessions", files=files, data={"sensor_mode": "rgb_only"})
        assert r_post.status_code == 202
        sid = r_post.json()["session_id"]
        import time
        deadline = time.monotonic() + 30.0
        done = {}
        while time.monotonic() < deadline:
            done = client.get(f"/api/sessions/{sid}").json()
            if done["status"] in ("completed", "failed"):
                break
            time.sleep(0.15)
        assert done["status"] == "completed"
        w0_len = done["measurements"]["walls"][0]["length_m"]
        r_cal = client.post(
            f"/api/sessions/{sid}/calibrate-scale",
            json={"wall_id": "wall_0", "known_distance_m": round(w0_len * 3.0, 2)},
        )
        assert r_cal.status_code == 200
        cal = r_cal.json()
        assert 2.40 <= cal["measurements"]["summary"]["ceiling_height_m"] <= 3.40
        assert any("aspect-safe" in w.lower() for w in cal["warnings"])


def test_low_light_clahe_and_floor_glare_trimmed_inpainting() -> None:
    from app.pipeline.rgb_sfm import _preprocess_gray_for_features
    from app.pipeline.texture_pbr import _inpaint_holes

    # 1. Dim frame (mean < 95) gets gentle CLAHE contrast boost; bright frame is untouched
    rng = np.random.default_rng(19)
    dim_gray = np.clip(rng.normal(62.0, 9.0, (120, 160)), 25, 110).astype(np.uint8)
    dim_out = _preprocess_gray_for_features(dim_gray)
    assert float(dim_out.std()) > float(dim_gray.std()) * 1.25

    bright_gray = np.clip(rng.normal(145.0, 18.0, (120, 160)), 90, 220).astype(np.uint8)
    bright_out = _preprocess_gray_for_features(bright_gray)
    assert np.array_equal(bright_out, bright_gray)

    # 2. Large unobserved rgb_only floor hole bordering bright glare fills with warm interior median, not near-white
    h, w = 256, 256
    rgb = np.full((h, w, 3), [132, 112, 92], dtype=np.uint8)
    valid = np.zeros((h, w), dtype=bool)
    # Observed interior warm wood floor (top 35%)
    valid[:90, :] = True
    # Bright window/wall glare strip right along the hole boundary (top 15% brightest pixels)
    rgb[76:90, :] = [245, 244, 240]
    filled = _inpaint_holes(rgb, valid, fallback_color=(168, 134, 96), is_floor=True, is_rgbd=False)
    hole_patch = filled[120:, :]
    hole_lum = 0.299 * hole_patch[..., 0] + 0.587 * hole_patch[..., 1] + 0.114 * hole_patch[..., 2]
    assert float(np.median(hole_lum)) < 165.0, f"Floor hole washed out near-white: {np.median(hole_lum):.1f}"
    assert float((hole_lum > 220.0).mean()) == 0.0
    assert float(hole_patch.std()) > 1.5, "Large filled floor region should have subtle organic variation"


def test_rgbd_white_rug_preserves_bright_ring_median() -> None:
    from app.pipeline.texture_pbr import _inpaint_holes

    # Brown oak wood floor with a bright cream/white living room rug (lum ~ 232)
    # and an occluded coffee-table hole entirely inside the white rug
    h, w = 256, 256
    rgb = np.full((h, w, 3), [132, 102, 74], dtype=np.uint8)
    valid = np.ones((h, w), dtype=bool)
    rgb[56:200, 56:200] = [234, 232, 228]  # white woven rug (~232 lum)
    # Occluded footprint under coffee table inside the rug
    valid[104:152, 104:152] = False
    rgb[104:152, 104:152] = [0, 0, 0]

    filled_rgbd = _inpaint_holes(rgb, valid, fallback_color=(168, 134, 96), is_floor=True, is_rgbd=True)
    rug_hole = filled_rgbd[110:146, 110:146]
    rug_hole_lum = 0.299 * rug_hole[..., 0] + 0.587 * rug_hole[..., 1] + 0.114 * rug_hole[..., 2]
    assert float(np.median(rug_hole_lum)) > 220.0, (
        f"White rug hole in LiDAR RGB-D mode was stamped with dark oak tone: lum={np.median(rug_hole_lum):.1f}"
    )

    # Confirm rgb_only still clamps bright holes > 220 back toward the global floor tone
    filled_rgb = _inpaint_holes(rgb, valid, fallback_color=(168, 134, 96), is_floor=True, is_rgbd=False)
    rgb_hole = filled_rgb[110:146, 110:146]
    rgb_hole_lum = 0.299 * rgb_hole[..., 0] + 0.587 * rgb_hole[..., 1] + 0.114 * rgb_hole[..., 2]
    assert float(np.median(rgb_hole_lum)) < 160.0, (
        f"rgb_only glare clamp failed on bright >220 hole: lum={np.median(rgb_hole_lum):.1f}"
    )
