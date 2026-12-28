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

        # Exact opening wall placement & type verification (Loop 1 & Loop 6 regression)
        expected_openings = {
            "modern_living_room": {("window", "wall_2"), ("door", "wall_0")},
            "l_shaped_kitchen": {("window", "wall_2"), ("door", "wall_4")},
            "master_bedroom": {("window", "wall_2"), ("door", "wall_0")},
            "corner_sunlit_studio": {("window", "wall_1"), ("window", "wall_2"), ("door", "wall_0")},
        }
        got_openings = {(op["opening_type"], op["wall_id"]) for op in m["openings"]}
        assert got_openings == expected_openings[ds_id], (
            f"{ds_id} openings mismatch: got {got_openings}, expected {expected_openings[ds_id]}"
        )
        if ds_id == "corner_sunlit_studio":
            assert wall_mae_cm < 0.5, f"corner_sunlit_studio wall MAE {wall_mae_cm:.3f} cm >= 0.5 cm"
            assert len(m["light_portals"]) == 2, (
                f"Expected 2 light portals for corner_sunlit_studio, got {len(m['light_portals'])}"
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

    # 3. Exact tilted-sunroom corner sliver [0.369, 2.469, 0.463] with 3.0 m ceiling must also be rejected
    sun_sliver_pts = np.column_stack([
        rng.uniform(2.13, 2.499, size=600),
        rng.uniform(0.08, 2.549, size=600),
        rng.uniform(-0.34, 0.123, size=600),
    ]).astype(np.float32)
    sun_sliver_cloud = FusedPointCloud(
        points=sun_sliver_pts,
        normals=np.tile(np.array([[-1.0, 0.0, 0.0]], dtype=np.float32), (sun_sliver_pts.shape[0], 1)),
        colors=np.full((sun_sliver_pts.shape[0], 3), 170, dtype=np.uint8),
    )
    assert _detect_furniture_clusters(sun_sliver_cloud, poly, walls, 3.0, is_rgbd=True) == []

    # 4. Real Tall Appliance / Fridge (0.75 x 1.85 x 0.70 m) must NOT be rejected
    fridge_pts = np.column_stack([
        rng.uniform(-0.35, 0.40, size=900),
        rng.uniform(0.08, 1.93, size=900),
        rng.uniform(-1.85, -1.15, size=900),
    ]).astype(np.float32)
    fridge_cloud = FusedPointCloud(
        points=fridge_pts,
        normals=np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (fridge_pts.shape[0], 1)),
        colors=np.full((fridge_pts.shape[0], 3), 150, dtype=np.uint8),
    )
    assert len(_detect_furniture_clusters(fridge_cloud, poly, walls, ceil_h, is_rgbd=True)) == 1

    # 5. rgb_only gate requires BOTH pose_ratio >= 0.85 AND mean_plane_residual_cm < 1.2
    assert (
        _detect_furniture_clusters(
            fridge_cloud, poly, walls, ceil_h, is_rgbd=False, sfm_registered_frames=6, total_frames=12
        )
        == []
    )
    assert (
        _detect_furniture_clusters(
            fridge_cloud,
            poly,
            walls,
            ceil_h,
            is_rgbd=False,
            sfm_registered_frames=10,
            total_frames=12,
            mean_plane_residual_cm=0.5,
        )
        == []
    )
    assert (
        _detect_furniture_clusters(
            fridge_cloud,
            poly,
            walls,
            ceil_h,
            is_rgbd=False,
            sfm_registered_frames=11,
            total_frames=12,
            mean_plane_residual_cm=1.5,
        )
        == []
    )


def test_dim_hallway_opening_detection_and_table_vs_sofa() -> None:
    import numpy as np

    from app.pipeline.plane_extraction import (
        _classify_furniture,
        _detect_openings_on_walls,
        build_walls_from_polygon,
    )
    from app.pipeline.types import CameraIntrinsics, LoadedFrame

    # 1. Under-table void ratio separates Dining Table from Sofa cleanly
    assert _classify_furniture((1.85, 0.76, 0.92), 0.8, 0.0, low_ratio=0.08, top_ratio=0.88)[0] == "dining_table"
    assert _classify_furniture((1.85, 0.82, 0.90), 0.8, 0.0, low_ratio=0.12)[0] == "dining_table"
    assert _classify_furniture((1.85, 0.84, 0.88), 0.5, 0.0, low_ratio=0.42, top_ratio=0.25)[0] == "sofa"
    assert _classify_furniture((2.43, 0.84, 0.98), 0.2, 0.0, low_ratio=0.259, top_ratio=0.289)[0] == "sofa"
    assert _classify_furniture((1.72, 0.78, 0.88), 0.4, 0.0, low_ratio=0.38, top_ratio=0.22)[0] == "sofa"

    # 2. Exposure-adaptive opening detection finds window & door in a dim hallway (avg RGB ~65/255)
    poly = [(-3.2, -1.15), (3.2, -1.15), (3.2, 1.15), (-3.2, 1.15)]
    walls = build_walls_from_polygon(poly, 2.30)
    # Build two dim camera views facing north wall (z=-1.15) with dim cool window and south wall (z=+1.15) with dim warm door
    w_img, h_img = 320, 240
    fx = fy = 220.0
    intr = CameraIntrinsics(width=w_img, height=h_img, fx=fx, fy=fy, cx=w_img * 0.5, cy=h_img * 0.5)

    def _make_pose(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
        e = np.asarray(eye, dtype=np.float64)
        t = np.asarray(target, dtype=np.float64)
        fwd = t - e
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        c2w = np.eye(4, dtype=np.float64)
        c2w[0:3, 0] = right
        c2w[0:3, 1] = up
        c2w[0:3, 2] = -fwd
        c2w[0:3, 3] = e
        return c2w

    # Wall 0 (z=-1.15): dim plaster [68, 63, 56] with dim cool-daylight window [74, 88, 108]
    img_win = np.full((h_img, w_img, 3), [68, 63, 56], dtype=np.uint8)
    img_win[38:142, 95:225] = [74, 88, 108]
    # Wall 2 (z=+1.15): dim plaster [68, 63, 56] with dim warm-wood door [44, 30, 21] reaching floor
    img_door = np.full((h_img, w_img, 3), [68, 63, 56], dtype=np.uint8)
    img_door[35:238, 122:198] = [44, 30, 21]

    frames = [
        LoadedFrame("f_win", img_win, intr, _make_pose((0.0, 1.15, 0.95), (0.0, 1.15, -1.15))),
        LoadedFrame("f_door", img_door, intr, _make_pose((0.0, 1.15, -0.95), (0.0, 1.15, 1.15))),
    ]
    ops = _detect_openings_on_walls(walls, frames, ceiling_height_m=2.30, is_rgbd=True)
    op_types = {op.opening_type for op in ops}
    assert len(ops) >= 1, f"Expected >= 1 opening in dim hallway, got {ops}"
    assert op_types == {"window", "door"}, f"Expected both dim window and dim door, got {op_types}"

    # 3. Warm tungsten-tinted dim hallway (0.52 / 0.47 / 0.40 relative channel tint, avg RGB ~65)
    # Gray-world balance restores cool daylight sky contrast and keeps warm wood door detected
    tint = np.array([0.52, 0.47, 0.40], dtype=np.float32) / 0.47
    wall_base = np.array([68.0, 66.0, 64.0], dtype=np.float32)
    win_base = np.array([82.0, 92.0, 104.0], dtype=np.float32)
    door_base = np.array([46.0, 32.0, 22.0], dtype=np.float32)
    img_win_warm = np.full((h_img, w_img, 3), np.clip(wall_base * tint, 0, 255).astype(np.uint8), dtype=np.uint8)
    img_win_warm[38:142, 95:225] = np.clip(win_base * tint, 0, 255).astype(np.uint8)
    img_door_warm = np.full((h_img, w_img, 3), np.clip(wall_base * tint, 0, 255).astype(np.uint8), dtype=np.uint8)
    img_door_warm[35:238, 122:198] = np.clip(door_base * tint, 0, 255).astype(np.uint8)

    warm_frames = [
        LoadedFrame("fw_win", img_win_warm, intr, _make_pose((0.0, 1.15, 0.95), (0.0, 1.15, -1.15))),
        LoadedFrame("fw_door", img_door_warm, intr, _make_pose((0.0, 1.15, -0.95), (0.0, 1.15, 1.15))),
    ]
    warm_ops = _detect_openings_on_walls(walls, warm_frames, ceiling_height_m=2.30, is_rgbd=True)
    warm_types = {op.opening_type for op in warm_ops}
    assert warm_types == {"window", "door"}, f"Warm dim hallway missed opening(s): got {warm_types}"


def test_multi_window_corner_suite_and_light_portals() -> None:
    import numpy as np

    from app.pipeline.plane_extraction import _detect_openings_on_walls, build_walls_from_polygon
    from app.pipeline.texture_pbr import estimate_light_portals
    from app.pipeline.types import CameraIntrinsics, LoadedFrame

    # 5.50 x 4.10 x 2.90 m sunlit corner suite:
    # - wall_0 (z = -2.05): entry door + framed blue artwork (must NOT be detected as window)
    # - wall_1 (x = +2.75): wide daylight window #1 with dark shadowed windowsill
    # - wall_2 (z = +2.05): wide daylight window #2 with dark shadowed windowsill (Dataset G regression)
    poly = [(-2.75, -2.05), (2.75, -2.05), (2.75, 2.05), (-2.75, 2.05)]
    ceil_h = 2.90
    walls = build_walls_from_polygon(poly, ceil_h)
    w_img, h_img = 360, 270
    fx = fy = 220.0
    intr = CameraIntrinsics(width=w_img, height=h_img, fx=fx, fy=fy, cx=w_img * 0.5, cy=h_img * 0.5)

    def _make_pose(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
        e = np.asarray(eye, dtype=np.float64)
        t = np.asarray(target, dtype=np.float64)
        fwd = t - e
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        c2w = np.eye(4, dtype=np.float64)
        c2w[0:3, 0] = right
        c2w[0:3, 1] = up
        c2w[0:3, 2] = -fwd
        c2w[0:3, 3] = e
        return c2w

    # Wall 0: bright plaster, dark walnut door on left, framed blue artwork on right (all 4 sides dark)
    img_w0 = np.full((h_img, w_img, 3), [210, 206, 198], dtype=np.uint8)
    img_w0[76:265, 65:132] = [110, 74, 46]  # wood door reaching floor
    img_w0[82:150, 210:290] = [56, 44, 34]  # dark walnut frame
    img_w0[90:142, 218:282] = [132, 162, 196]  # cool blue sky painting inside frame

    # Wall 1: warm interior plaster + wide daylight window with single dark shadowed windowsill underneath
    img_w1 = np.full((h_img, w_img, 3), [178, 174, 166], dtype=np.uint8)
    img_w1[68:178, 92:268] = [142, 174, 214]  # cool daylight sky
    img_w1[178:192, 90:270] = [94, 92, 88]  # single dark shadowed sill

    # Wall 2: bright sunlit cool-bounced plaster (med_lum slightly above blue sky luminance,
    # matching Dataset G) + wider adjacent daylight window with single dark shadowed windowsill
    img_w2 = np.full((h_img, w_img, 3), [177, 185, 196], dtype=np.uint8)
    img_w2[68:178, 72:288] = [146, 178, 203]  # cool daylight sky (mean_lum ~171.5 < med_lum+5)
    img_w2[178:194, 70:290] = [94, 92, 88]  # single dark shadowed sill

    frames = [
        LoadedFrame("f_w0", img_w0, intr, _make_pose((0.0, 1.45, 0.85), (0.0, 1.45, -2.05))),
        LoadedFrame("f_w1", img_w1, intr, _make_pose((-0.25, 1.45, 0.0), (2.75, 1.45, 0.0))),
        LoadedFrame("f_w2", img_w2, intr, _make_pose((0.0, 1.45, -0.85), (0.0, 1.45, 2.05))),
    ]

    ops = _detect_openings_on_walls(walls, frames, ceiling_height_m=ceil_h, is_rgbd=True)
    portals = estimate_light_portals(ops, ceil_h)
    windows = [op for op in ops if op.opening_type == "window"]
    doors = [op for op in ops if op.opening_type == "door"]

    assert len(windows) == 2, f"Expected both adjacent windows, got {[(w.wall_id, w.width_m) for w in windows]}"
    assert {w.wall_id for w in windows} == {"wall_1", "wall_2"}, (
        f"Expected windows on wall_1 and wall_2 (and NOT framed art on wall_0), got {[w.wall_id for w in windows]}"
    )
    assert len(doors) == 1 and doors[0].wall_id == "wall_0", (
        f"Expected 1 door on wall_0, got {[(d.wall_id, d.width_m) for d in doors]}"
    )
    assert len(portals) >= 2, f"Expected >= 2 matching light portals, got {len(portals)}"
