"""Pydantic API models and JSON Schema Draft 2020-12 validators."""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from jsonschema import Draft202012Validator, FormatChecker
from pydantic import BaseModel, ConfigDict, Field, field_validator
from referencing import Registry, Resource

from app.config import CONTRACTS_DIR

SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{3,64}$")
FRAME_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

SensorMode = Literal["lidar_rgbd", "arcore_depth", "rgb_only"]
SessionStatus = Literal["queued", "processing", "completed", "failed"]
PipelineStage = Literal[
    "queued",
    "ingesting",
    "estimating_poses",
    "fusing_geometry",
    "extracting_planes",
    "baking_textures",
    "synthesizing_pbr",
    "exporting_artifacts",
    "completed",
    "failed",
]


def assert_finite_list(values: list[float], name: str = "vector") -> list[float]:
    """Ensure every number in a list is finite (not NaN or Inf)."""
    for v in values:
        if not math.isfinite(v):
            raise ValueError(f"{name} contains non-finite value: {v!r}")
    return values


class FromDatasetRequest(BaseModel):
    """Request body for POST /api/sessions/from-dataset/{dataset_id}."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["lidar_rgbd", "rgb_only"] = "lidar_rgbd"
    scale_reference_m: float | None = Field(default=None, ge=0.1, le=50.0)
    name: str | None = Field(default=None, min_length=1, max_length=120)

    @field_validator("scale_reference_m")
    @classmethod
    def _finite_scale(cls, v: float | None) -> float | None:
        if v is not None and not math.isfinite(v):
            raise ValueError("scale_reference_m must be finite")
        return v


class MeasureRequest(BaseModel):
    """Request body for POST /api/sessions/{session_id}/measure."""

    model_config = ConfigDict(extra="forbid")

    point_a: list[float] = Field(min_length=3, max_length=3)
    point_b: list[float] = Field(min_length=3, max_length=3)
    snap_to_corners: bool = True
    snap_radius_m: float = Field(default=0.12, ge=0.0, le=1.0)
    label: str = Field(default="Measurement", min_length=1, max_length=120)
    persist: bool = True

    @field_validator("point_a", "point_b")
    @classmethod
    def _finite_pts(cls, v: list[float]) -> list[float]:
        return assert_finite_list(v, "point")

    @field_validator("snap_radius_m")
    @classmethod
    def _finite_radius(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("snap_radius_m must be finite")
        return v


class CalibrateScaleRequest(BaseModel):
    """Request body for POST /api/sessions/{session_id}/calibrate-scale."""

    model_config = ConfigDict(extra="forbid")

    point_a: list[float] | None = Field(default=None, min_length=3, max_length=3)
    point_b: list[float] | None = Field(default=None, min_length=3, max_length=3)
    wall_id: str | None = Field(default=None, pattern=r"^wall_[0-9]+$")
    known_distance_m: float = Field(ge=0.10, le=50.0)

    @field_validator("known_distance_m")
    @classmethod
    def _finite_dist(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("known_distance_m must be finite")
        return v

    @field_validator("point_a", "point_b")
    @classmethod
    def _finite_opt_pts(cls, v: list[float] | None) -> list[float] | None:
        if v is not None:
            return assert_finite_list(v, "point")
        return v


@lru_cache(maxsize=1)
def _load_validators() -> dict[str, Draft202012Validator]:
    schema_names = (
        "capture_bundle.schema.json",
        "measurements.schema.json",
        "reconstruction_result.schema.json",
    )
    schemas: dict[str, dict[str, Any]] = {}
    resources: list[tuple[str, Resource[Any]]] = []
    for name in schema_names:
        path: Path = CONTRACTS_DIR / name
        data = json.loads(path.read_text(encoding="utf-8"))
        schemas[name] = data
        resources.append((data["$id"], Resource.from_contents(data)))
    registry = Registry().with_resources(resources)
    checker = FormatChecker()
    return {
        name: Draft202012Validator(data, registry=registry, format_checker=checker)
        for name, data in schemas.items()
    }


def validate_capture_bundle(payload: dict[str, Any]) -> None:
    """Validate manifest.json against contracts/capture_bundle.schema.json."""
    _load_validators()["capture_bundle.schema.json"].validate(payload)


def validate_measurements(payload: dict[str, Any]) -> None:
    """Validate measurements.json against contracts/measurements.schema.json."""
    _load_validators()["measurements.schema.json"].validate(payload)


def validate_reconstruction_result(payload: dict[str, Any]) -> None:
    """Validate a ReconstructionResult payload against contracts/reconstruction_result.schema.json."""
    _load_validators()["reconstruction_result.schema.json"].validate(payload)
