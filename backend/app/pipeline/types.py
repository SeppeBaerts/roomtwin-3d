"""Shared internal dataclasses for the RoomTwin 3D reconstruction pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np


@dataclass
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": int(self.width),
            "height": int(self.height),
            "fx": round(float(self.fx), 4),
            "fy": round(float(self.fy), 4),
            "cx": round(float(self.cx), 4),
            "cy": round(float(self.cy), 4),
        }


@dataclass
class LoadedFrame:
    frame_id: str
    rgb: np.ndarray  # HxWx3 uint8 RGB
    intrinsics: CameraIntrinsics
    pose_c2w: np.ndarray  # 4x4 float64 right-handed Y-up camera-to-world
    depth_m: np.ndarray | None = None  # HxW float32 optical-axis depth in meters
    confidence: np.ndarray | None = None  # HxW uint8 [0..255]
    blur_score: float = 0.0
    rgb_path: str | None = None


@dataclass
class FusedPointCloud:
    points: np.ndarray  # Nx3 float32
    normals: np.ndarray  # Nx3 float32
    colors: np.ndarray  # Nx3 uint8 RGB


@dataclass
class WallGeometry:
    wall_id: str
    index: int
    label: str
    start_xz: tuple[float, float]
    end_xz: tuple[float, float]
    length_m: float
    height_m: float
    area_m2: float
    inward_normal: tuple[float, float, float]
    tangent: tuple[float, float, float]
    surface_material: str = "plaster"


@dataclass
class OpeningGeometry:
    opening_id: str
    opening_type: Literal["window", "door"]
    wall_id: str
    wall_index: int
    offset_along_wall_m: float
    width_m: float
    height_m: float
    sill_height_m: float
    center_xyz: tuple[float, float, float]
    inward_normal: tuple[float, float, float]
    tangent: tuple[float, float, float]
    style: str = "standard"


@dataclass
class FurniturePartMesh:
    """Box sub-part in furniture local coordinates (centered on furniture center_xyz)."""

    offset_xyz: tuple[float, float, float]
    size_xyz: tuple[float, float, float]
    color_rgb: tuple[int, int, int]
    roughness: float = 0.72
    metallic: float = 0.04
    material_kind: str = "generic"
    shape: str = "box"


@dataclass
class FurnitureGeometry:
    object_id: str
    label: str
    category: str
    center_xyz: tuple[float, float, float]
    dimensions_xyz: tuple[float, float, float]
    yaw_rad: float
    confidence: float
    dominant_color_rgb: tuple[int, int, int] = (145, 138, 128)
    parts: list[FurniturePartMesh] = field(default_factory=list)


@dataclass
class LightPortal:
    portal_id: str
    position_xyz: tuple[float, float, float]
    inward_normal: tuple[float, float, float]
    width_m: float
    height_m: float
    intensity: float
    color_kelvin: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "portal_id": self.portal_id,
            "position_xyz": [round(float(x), 4) for x in self.position_xyz],
            "inward_normal": [round(float(x), 4) for x in self.inward_normal],
            "width_m": round(float(self.width_m), 4),
            "height_m": round(float(self.height_m), 4),
            "intensity": round(float(self.intensity), 3),
            "color_kelvin": round(float(self.color_kelvin), 1),
        }


@dataclass
class PBRMaterialMaps:
    name: str
    base_color: np.ndarray  # HxWx3 uint8 sRGB
    normal_map: np.ndarray  # HxWx3 uint8 tangent-space linear
    metallic_roughness: np.ndarray  # HxWx3 uint8 (R=unused/AO, G=roughness, B=metallic)
    occlusion: np.ndarray  # HxWx3 uint8 (R=G=B=AO)
    coverage_pct: float = 0.0


@dataclass
class RoomScene:
    room_id: str
    sensor_mode: Literal["lidar_rgbd", "arcore_depth", "rgb_only"]
    floor_polygon_xz: list[tuple[float, float]]
    ceiling_height_m: float
    walls: list[WallGeometry]
    openings: list[OpeningGeometry]
    furniture: list[FurnitureGeometry]
    point_cloud: FusedPointCloud
    frames: list[LoadedFrame]
    scale_calibrated: bool
    scale_factor: float = 1.0
    mean_plane_residual_cm: float = 0.8
    light_portals: list[LightPortal] = field(default_factory=list)
    surface_maps: dict[str, PBRMaterialMaps] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    texture_coverage_pct: float = 0.0
    pbr_maps_generated: bool = False
