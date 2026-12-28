"""Tests for physically-based multi-view benchmark dataset generator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from app.config import LOCKED_DATASET_IDS
from app.schemas import validate_capture_bundle


def test_all_three_datasets_exist_and_conform_to_schema(datasets_root: Path) -> None:
    for ds_id in LOCKED_DATASET_IDS:
        ds_dir = datasets_root / ds_id
        assert ds_dir.is_dir(), f"Missing dataset dir: {ds_dir}"
        manifest_path = ds_dir / "manifest.json"
        gt_path = ds_dir / "ground_truth.json"
        assert manifest_path.is_file()
        assert gt_path.is_file()

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        validate_capture_bundle(manifest)
        assert manifest["sensor_mode"] == "lidar_rgbd"
        assert manifest["coordinate_system"] == "right_handed_y_up_meters"
        assert len(manifest["frames"]) == 12

        for frame in manifest["frames"]:
            rgb_path = ds_dir / frame["rgb_filename"]
            depth_path = ds_dir / frame["depth_filename"]
            conf_path = ds_dir / frame["confidence_filename"]
            assert rgb_path.is_file()
            assert depth_path.is_file()
            assert conf_path.is_file()

            with Image.open(rgb_path) as im_rgb:
                assert im_rgb.size == (640, 480)
                arr_rgb = np.asarray(im_rgb)
                assert arr_rgb.std() > 18.0, f"RGB image too flat for {ds_id}/{frame['frame_id']}"

            with Image.open(depth_path) as im_d:
                assert im_d.size == (640, 480)
                arr_d = np.asarray(im_d, dtype=np.uint16)
                depth_m = arr_d.astype(np.float32) * frame["depth_scale_m_per_unit"]
                valid = depth_m[(depth_m >= 0.2) & (depth_m <= 8.5)]
                assert valid.size > 0.90 * depth_m.size
                assert 1.0 <= float(np.median(valid)) <= 5.5

            with Image.open(conf_path) as im_c:
                assert im_c.size == (640, 480)
                arr_c = np.asarray(im_c, dtype=np.uint8)
                assert float(np.mean(arr_c)) > 170.0


def test_ground_truth_matches_locked_contract_tables(datasets_root: Path) -> None:
    expected = {
        "modern_living_room": (22.68, 19.20, 2.80, 4, 2, 4, "rectangular"),
        "l_shaped_kitchen": (21.80, 20.40, 2.70, 6, 2, 4, "l_shaped"),
        "master_bedroom": (18.72, 17.40, 2.65, 4, 2, 4, "rectangular"),
        "corner_sunlit_studio": (22.55, 19.20, 2.90, 4, 3, 4, "rectangular"),
    }
    for ds_id, (area, perim, height, walls, openings, furn, layout) in expected.items():
        gt = json.loads((datasets_root / ds_id / "ground_truth.json").read_text(encoding="utf-8"))
        assert gt["layout_type"] == layout
        assert abs(gt["floor_area_m2"] - area) < 1e-3
        assert abs(gt["perimeter_m"] - perim) < 1e-3
        assert abs(gt["ceiling_height_m"] - height) < 1e-3
        assert gt["wall_count"] == walls
        assert gt["opening_count"] == openings
        assert gt["furniture_count"] == furn
