"""End-to-end LiDAR RGB-D reconstruction accuracy tests across all three benchmark rooms."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.schemas import validate_measurements


def test_lidar_accuracy_all_three_rooms(
    datasets_root: Path,
    lidar_runs: dict[str, tuple[dict[str, Any], Path]],
) -> None:
    for ds_id, (res, art_dir) in lidar_runs.items():
        gt = json.loads((datasets_root / ds_id / "ground_truth.json").read_text(encoding="utf-8"))
        m = res["measurements"]
        validate_measurements(m)

        # Also validate serialized measurements.json on disk
        disk_m = json.loads((art_dir / "measurements.json").read_text(encoding="utf-8"))
        validate_measurements(disk_m)

        summary = m["summary"]
        assert m["scale_calibrated"] is True
        assert m["accuracy_estimate"]["mode"] == "lidar_rgbd"
        assert m["accuracy_estimate"]["confidence_level"] == "high"

        # Ceiling height error <= 2 cm
        ceil_err_cm = abs(summary["ceiling_height_m"] - gt["ceiling_height_m"]) * 100.0
        assert ceil_err_cm <= 2.0, f"{ds_id} ceiling err {ceil_err_cm:.2f} cm > 2.0 cm"

        # Floor area error <= 2.5%
        area_err_pct = abs(summary["floor_area_m2"] - gt["floor_area_m2"]) / gt["floor_area_m2"] * 100.0
        assert area_err_pct <= 2.5, (
            f"{ds_id} area err {area_err_pct:.2f}% (got {summary['floor_area_m2']}, gt {gt['floor_area_m2']})"
        )

        # Wall count must match ground truth (4 for rect, 6 for L-shaped kitchen!)
        assert summary["wall_count"] == gt["wall_count"], (
            f"{ds_id} wall_count {summary['wall_count']} != gt {gt['wall_count']}"
        )

        # Wall length MAE <= 3 cm (compare sorted wall lengths for rotation invariance)
        rec_lens = sorted(w["length_m"] for w in m["walls"])
        gt_lens = sorted(w["length_m"] for w in gt["walls"])
        wall_mae_cm = sum(abs(a - b) for a, b in zip(rec_lens, gt_lens)) / len(gt_lens) * 100.0
        assert wall_mae_cm <= 3.0, f"{ds_id} wall MAE {wall_mae_cm:.2f} cm > 3.0 cm ({rec_lens} vs {gt_lens})"

        # Floor strictly at Y = 0.0 and XZ centered on (0, 0)
        bbox = summary["bounding_box_m"]
        assert abs(bbox["min_xyz"][1]) < 1e-4
        assert abs(bbox["min_xyz"][0] + bbox["max_xyz"][0]) < 0.05
        assert abs(bbox["min_xyz"][2] + bbox["max_xyz"][2]) < 0.05

        # Quality metrics & real furniture detection
        qm = res["quality_metrics"]
        assert qm["fused_point_count"] > 5000
        assert qm["texture_coverage_pct"] >= 60.0
        assert qm["pbr_maps_generated"] is True
        assert len(m["furniture"]) == gt["furniture_count"], (
            f"{ds_id} expected {gt['furniture_count']} furniture items, got {len(m['furniture'])}: "
            f"{[f['label'] for f in m['furniture']]}"
        )
        assert len(m["light_portals"]) >= 1

        # Exact opening wall placement & type verification (Loop 1 regression)
        expected_openings = {
            "modern_living_room": {("window", "wall_2"), ("door", "wall_0")},
            "l_shaped_kitchen": {("window", "wall_2"), ("door", "wall_4")},
            "master_bedroom": {("window", "wall_2"), ("door", "wall_0")},
        }
        got_openings = {(op["opening_type"], op["wall_id"]) for op in m["openings"]}
        assert got_openings == expected_openings[ds_id], (
            f"{ds_id} openings mismatch: got {got_openings}, expected {expected_openings[ds_id]}"
        )
        if ds_id == "l_shaped_kitchen":
            assert any(f["label"] == "Dining Table" for f in m["furniture"]), (
                f"Expected Dining Table in kitchen, got {[f['label'] for f in m['furniture']]}"
            )
        if ds_id == "master_bedroom":
            labels = {f["label"] for f in m["furniture"]}
            assert "Bed" in labels and "Wardrobe" in labels, (
                f"Expected Bed and Wardrobe in master_bedroom, got {labels}"
            )


def test_bogus_furniture_oversized_and_sliver_rejection() -> None:
    import numpy as np

    from app.pipeline.plane_extraction import _detect_furniture_clusters, build_walls_from_polygon
    from app.pipeline.types import FusedPointCloud

    rng = np.random.default_rng(123)
    poly = [(-2.5, -2.0), (2.5, -2.0), (2.5, 2.0), (-2.5, 2.0)]  # 20 m2 room
    ceil_h = 2.70
    walls = build_walls_from_polygon(poly, ceil_h)

    # 1. Oversized bogus blob (3.2 x 3.2 m = 10.24 m2 > 42% of 20 m2) must be rejected in BOTH modes
    big_pts = np.column_stack([
        rng.uniform(-1.6, 1.6, size=1800),
        rng.uniform(0.2, 2.4, size=1800),
        rng.uniform(-1.6, 1.6, size=1800),
    ]).astype(np.float32)
    big_cloud = FusedPointCloud(
        points=big_pts,
        normals=np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (big_pts.shape[0], 1)),
        colors=np.full((big_pts.shape[0], 3), 180, dtype=np.uint8),
    )
    assert _detect_furniture_clusters(big_cloud, poly, walls, ceil_h, is_rgbd=False) == []
    assert _detect_furniture_clusters(big_cloud, poly, walls, ceil_h, is_rgbd=True) == []

    # 2. Narrow/tall wall-hugging noisy LiDAR corner sliver (0.37 x 2.47 x 0.40 m near east wall) must be rejected
    sliver_pts = np.column_stack([
        rng.uniform(2.05, 2.42, size=500),
        rng.uniform(0.10, 2.57, size=500),
        rng.uniform(-0.20, 0.20, size=500),
    ]).astype(np.float32)
    sliver_cloud = FusedPointCloud(
        points=sliver_pts,
        normals=np.tile(np.array([[-1.0, 0.0, 0.0]], dtype=np.float32), (sliver_pts.shape[0], 1)),
        colors=np.full((sliver_pts.shape[0], 3), 160, dtype=np.uint8),
    )
    assert _detect_furniture_clusters(sliver_cloud, poly, walls, ceil_h, is_rgbd=True) == []

