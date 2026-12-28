"""Shared pytest fixtures generating benchmark datasets once per session."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.datasets.generator import ensure_all_datasets
from app.pipeline.orchestrator import run_reconstruction_pipeline


@pytest.fixture(scope="session")
def datasets_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = Path(__file__).resolve().parent.parent / "datasets"
    ensure_all_datasets(output_root=root, force=False)
    return root


@pytest.fixture(scope="session")
def lidar_runs(datasets_root: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[dict[str, Any], Path]]:
    """Run real LiDAR RGB-D reconstruction once per room and share outputs across tests."""
    out_base = tmp_path_factory.mktemp("lidar_runs")
    results: dict[str, tuple[dict[str, Any], Path]] = {}
    for ds_id in ("modern_living_room", "l_shaped_kitchen", "master_bedroom", "corner_sunlit_studio"):
        ds_dir = datasets_root / ds_id
        manifest = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
        art_dir = out_base / ds_id / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        res = run_reconstruction_pipeline(
            session_id=f"ses_test_{ds_id}",
            input_dir=ds_dir,
            artifacts_dir=art_dir,
            sensor_mode="lidar_rgbd",
            manifest=manifest,
        )
        results[ds_id] = (res, art_dir)
    return results
