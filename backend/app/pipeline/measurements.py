"""Metric geometry calculations, corner-snapping 3D tape measure, and scale calibration."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from app.config import COORDINATE_SYSTEM, SCHEMA_VERSION
from app.pipeline.types import RoomScene
from app.schemas import validate_measurements


def shoelace_area_xz(poly: Sequence[tuple[float, float]]) -> float:
    """Compute positive floor area (m2) of a simple closed 2D polygon."""
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, z1 = poly[i]
        x2, z2 = poly[(i + 1) % n]
        s += x1 * z2 - x2 * z1
    return abs(0.5 * s)


def compute_accuracy_estimate(sensor_mode: str, scale_calibrated: bool) -> dict[str, Any]:
    """Return conservative accuracy bound metadata matching contracts/measurements.schema.json."""
    if sensor_mode == "lidar_rgbd":
        return {
            "mode": "lidar_rgbd",
            "wall_error_bound_cm": 1.5,
            "area_error_bound_pct": 0.8,
            "confidence_level": "high",
        }
    if sensor_mode == "arcore_depth":
        return {
            "mode": "arcore_depth",
            "wall_error_bound_cm": 3.5,
            "area_error_bound_pct": 1.9,
            "confidence_level": "medium",
        }
    # rgb_only
    return {
        "mode": "rgb_only",
        "wall_error_bound_cm": 6.5 if scale_calibrated else 18.0,
        "area_error_bound_pct": 4.2 if scale_calibrated else 14.0,
        "confidence_level": "medium" if scale_calibrated else "uncalibrated",
    }


def build_measurements_dict(
    scene: RoomScene,
    annotations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build and schema-validate the complete measurements.json payload."""
    poly = scene.floor_polygon_xz
    floor_area = round(max(shoelace_area_xz(poly), 0.01), 4)
    perimeter = round(sum(w.length_m for w in scene.walls), 4)
    wall_area = round(sum(w.area_m2 for w in scene.walls), 4)
    opening_area = sum(op.width_m * op.height_m for op in scene.openings)
    net_wall_area = round(max(wall_area - opening_area, 0.0), 4)
    volume = round(floor_area * scene.ceiling_height_m, 4)

    xs = [p[0] for p in poly]
    zs = [p[1] for p in poly]
    min_x, max_x = round(min(xs), 4), round(max(xs), 4)
    min_z, max_z = round(min(zs), 4), round(max(zs), 4)
    ceil_h = round(scene.ceiling_height_m, 4)

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "room_id": scene.room_id,
        "units": "meters",
        "coordinate_system": COORDINATE_SYSTEM,
        "scale_calibrated": bool(scene.scale_calibrated),
        "scale_factor": round(float(scene.scale_factor), 5),
        "accuracy_estimate": compute_accuracy_estimate(scene.sensor_mode, scene.scale_calibrated),
        "summary": {
            "floor_area_m2": floor_area,
            "wall_area_m2": wall_area,
            "net_wall_area_m2": net_wall_area,
            "volume_m3": volume,
            "perimeter_m": perimeter,
            "ceiling_height_m": ceil_h,
            "wall_count": len(scene.walls),
            "opening_count": len(scene.openings),
            "furniture_count": len(scene.furniture),
            "bounding_box_m": {
                "min_xyz": [min_x, 0.0, min_z],
                "max_xyz": [max_x, ceil_h, max_z],
                "width_x": round(max(max_x - min_x, 0.01), 4),
                "height_y": ceil_h,
                "depth_z": round(max(max_z - min_z, 0.01), 4),
            },
        },
        "floor_polygon_xz": [[round(x, 4), round(z, 4)] for x, z in poly],
        "walls": [
            {
                "wall_id": w.wall_id,
                "mesh_node_name": w.wall_id,
                "label": w.label,
                "start_xz": [round(w.start_xz[0], 4), round(w.start_xz[1], 4)],
                "end_xz": [round(w.end_xz[0], 4), round(w.end_xz[1], 4)],
                "length_m": round(w.length_m, 4),
                "height_m": round(w.height_m, 4),
                "area_m2": round(w.area_m2, 4),
                "inward_normal": [round(v, 6) for v in w.inward_normal],
                "surface_material": w.surface_material,
            }
            for w in scene.walls
        ],
        "openings": [
            {
                "opening_id": op.opening_id,
                "opening_type": op.opening_type,
                "wall_id": op.wall_id,
                "mesh_node_name": op.opening_id,
                "offset_along_wall_m": round(op.offset_along_wall_m, 4),
                "width_m": round(op.width_m, 4),
                "height_m": round(op.height_m, 4),
                "sill_height_m": round(op.sill_height_m, 4),
                "center_xyz": [round(v, 4) for v in op.center_xyz],
            }
            for op in scene.openings
        ],
        "furniture": [
            {
                "object_id": f.object_id,
                "label": f.label,
                "category": f.category,
                "mesh_node_name": f.object_id,
                "center_xyz": [round(v, 4) for v in f.center_xyz],
                "dimensions_xyz": [round(max(v, 0.05), 4) for v in f.dimensions_xyz],
                "yaw_rad": round(f.yaw_rad, 4),
                "confidence": round(f.confidence, 3),
            }
            for f in scene.furniture
        ],
        "light_portals": [lp.to_dict() for lp in scene.light_portals],
        "annotations": list(annotations) if annotations is not None else [],
    }
    validate_measurements(payload)
    return payload


def _collect_snap_targets(measurements: dict[str, Any]) -> list[tuple[str, np.ndarray]]:
    """Build deterministic semantic corner & opening snap target vertices."""
    targets: list[tuple[str, np.ndarray]] = []
    poly = measurements.get("floor_polygon_xz", [])
    ceil_h = float(measurements["summary"]["ceiling_height_m"])

    for i, (x, z) in enumerate(poly):
        targets.append((f"corner_{i}_floor", np.array([x, 0.0, z], dtype=np.float64)))
        targets.append((f"corner_{i}_ceiling", np.array([x, ceil_h, z], dtype=np.float64)))

    for w in measurements.get("walls", []):
        mx = 0.5 * (w["start_xz"][0] + w["end_xz"][0])
        mz = 0.5 * (w["start_xz"][1] + w["end_xz"][1])
        targets.append((f"{w['wall_id']}_mid_floor", np.array([mx, 0.0, mz], dtype=np.float64)))

    for op in measurements.get("openings", []):
        cx, cy, cz = op["center_xyz"]
        targets.append((f"{op['opening_id']}_center", np.array([cx, cy, cz], dtype=np.float64)))
        targets.append((f"{op['opening_id']}_sill", np.array([cx, op["sill_height_m"], cz], dtype=np.float64)))

    return targets


def _snap_point(
    pt: Sequence[float],
    targets: list[tuple[str, np.ndarray]],
    radius_m: float,
    enable_snap: bool,
) -> tuple[list[float], bool, str | None]:
    p = np.asarray(pt, dtype=np.float64)
    if not enable_snap or radius_m <= 0.0 or not targets:
        return [round(float(v), 4) for v in p], False, None

    best_name: str | None = None
    best_pt = p
    best_d = float(radius_m) + 1e-9
    for name, t in targets:
        d = float(np.linalg.norm(p - t))
        if d <= best_d:
            best_d = d
            best_name = name
            best_pt = t
    if best_name is not None:
        return [round(float(v), 4) for v in best_pt], True, best_name
    return [round(float(v), 4) for v in p], False, None


def measure_points(
    measurements: dict[str, Any],
    point_a: Sequence[float],
    point_b: Sequence[float],
    snap_to_corners: bool = True,
    snap_radius_m: float = 0.12,
    label: str = "Measurement",
) -> dict[str, Any]:
    """Compute server-validated metric 3D distance with optional corner snapping."""
    targets = _collect_snap_targets(measurements)
    sa, snapped_a, target_a = _snap_point(point_a, targets, snap_radius_m, snap_to_corners)
    sb, snapped_b, target_b = _snap_point(point_b, targets, snap_radius_m, snap_to_corners)

    dx = sb[0] - sa[0]
    dy = sb[1] - sa[1]
    dz = sb[2] - sa[2]
    dist_3d = math.sqrt(dx * dx + dy * dy + dz * dz)
    dist_h = math.hypot(dx, dz)

    existing = measurements.get("annotations", [])
    ann_id = f"ann_{len(existing) + 1:02d}"
    bound_cm = float(measurements["accuracy_estimate"]["wall_error_bound_cm"])

    return {
        "annotation_id": ann_id,
        "label": label,
        "raw_point_a": [round(float(v), 4) for v in point_a],
        "raw_point_b": [round(float(v), 4) for v in point_b],
        "snapped_point_a": sa,
        "snapped_point_b": sb,
        "snapped_a": snapped_a,
        "snapped_b": snapped_b,
        "snap_target_a": target_a,
        "snap_target_b": target_b,
        "distance_m": round(dist_3d, 4),
        "horizontal_distance_m": round(dist_h, 4),
        "vertical_delta_m": round(dy, 4),
        "delta_xyz": [round(dx, 4), round(dy, 4), round(dz, 4)],
        "accuracy_bound_cm": bound_cm,
        "scale_calibrated": bool(measurements.get("scale_calibrated", False)),
    }


def compute_calibration_ratio(
    measurements: dict[str, Any],
    known_distance_m: float,
    point_a: Sequence[float] | None = None,
    point_b: Sequence[float] | None = None,
    wall_id: str | None = None,
) -> float:
    """Compute multiplicative scale ratio to match known_distance_m."""
    if wall_id is not None:
        wall = next((w for w in measurements.get("walls", []) if w["wall_id"] == wall_id), None)
        if wall is None:
            raise ValueError(f"Wall not found: {wall_id}")
        current_dist = float(wall["length_m"])
    elif point_a is not None and point_b is not None:
        pa = np.asarray(point_a, dtype=np.float64)
        pb = np.asarray(point_b, dtype=np.float64)
        current_dist = float(np.linalg.norm(pb - pa))
    else:
        raise ValueError("Provide either (point_a and point_b) or wall_id.")

    if not math.isfinite(current_dist) or current_dist < 0.05:
        raise ValueError("Selected calibration span must be at least 0.05 m.")

    ratio = float(known_distance_m) / current_dist
    if not math.isfinite(ratio) or ratio <= 0.0:
        raise ValueError("Computed scale ratio is invalid.")
    return ratio


def compute_calibration_axis_ratios(
    measurements: dict[str, Any],
    ratio: float,
    *,
    is_horizontal_span: bool = True,
) -> tuple[float, float, str | None]:
    """Return (ratio_xz, ratio_y, warning_note).

    Preserves exact uniform scaling whenever ceiling height stays within [2.15, 3.85] m
    or for metric depth modes. For rgb_only horizontal spans that would explode or crush
    ceiling height outside [2.15, 3.85] m, scales XZ by exact ratio and clamps Y inside
    [2.40, 3.40] m.
    """
    r = float(ratio)
    mode = measurements.get("accuracy_estimate", {}).get("mode", "")
    old_h = float(measurements["summary"]["ceiling_height_m"])
    raw_h = old_h * r
    if mode == "rgb_only" and is_horizontal_span and (raw_h < 2.15 or raw_h > 3.85):
        clamped_h = float(np.clip(raw_h, 2.40, 3.40))
        r_y = clamped_h / max(old_h, 0.1)
        note = (
            f"Aspect-safe scale calibration applied: scaled XZ by {r:.3f}x and clamped "
            f"ceiling height from {raw_h:.2f} m to {clamped_h:.2f} m (Y ratio {r_y:.3f}x) "
            f"to stay within sane architectural bounds [2.15, 3.85] m."
        )
        return r, r_y, note
    return r, r, None


def rescale_measurements_dict(
    measurements: dict[str, Any],
    ratio: float,
    *,
    ratio_y: float | None = None,
    is_horizontal_span: bool = True,
) -> dict[str, Any]:
    """Rescale a measurements.json dict by `ratio` (aspect-safe Y clamp for extreme rgb_only) and mark scale_calibrated=True."""
    if ratio_y is None:
        r_xz, r_y, _ = compute_calibration_axis_ratios(
            measurements, ratio, is_horizontal_span=is_horizontal_span
        )
    else:
        r_xz = float(ratio)
        r_y = float(ratio_y)

    new_poly = [[round(x * r_xz, 4), round(z * r_xz, 4)] for x, z in measurements["floor_polygon_xz"]]
    ceil_h = round(float(measurements["summary"]["ceiling_height_m"]) * r_y, 4)

    new_walls = []
    for w in measurements["walls"]:
        sx, sz = w["start_xz"][0] * r_xz, w["start_xz"][1] * r_xz
        ex, ez = w["end_xz"][0] * r_xz, w["end_xz"][1] * r_xz
        wlen = math.hypot(ex - sx, ez - sz)
        new_walls.append(
            {
                **w,
                "start_xz": [round(sx, 4), round(sz, 4)],
                "end_xz": [round(ex, 4), round(ez, 4)],
                "length_m": round(wlen, 4),
                "height_m": ceil_h,
                "area_m2": round(wlen * ceil_h, 4),
            }
        )

    new_openings = []
    for op in measurements["openings"]:
        new_openings.append(
            {
                **op,
                "offset_along_wall_m": round(op["offset_along_wall_m"] * r_xz, 4),
                "width_m": round(op["width_m"] * r_xz, 4),
                "height_m": round(op["height_m"] * r_y, 4),
                "sill_height_m": round(op["sill_height_m"] * r_y, 4),
                "center_xyz": [
                    round(op["center_xyz"][0] * r_xz, 4),
                    round(op["center_xyz"][1] * r_y, 4),
                    round(op["center_xyz"][2] * r_xz, 4),
                ],
            }
        )

    new_furniture = []
    for f in measurements["furniture"]:
        new_furniture.append(
            {
                **f,
                "center_xyz": [
                    round(f["center_xyz"][0] * r_xz, 4),
                    round(f["center_xyz"][1] * r_y, 4),
                    round(f["center_xyz"][2] * r_xz, 4),
                ],
                "dimensions_xyz": [
                    round(max(f["dimensions_xyz"][0] * r_xz, 0.05), 4),
                    round(max(f["dimensions_xyz"][1] * r_y, 0.05), 4),
                    round(max(f["dimensions_xyz"][2] * r_xz, 0.05), 4),
                ],
            }
        )

    new_portals = []
    for lp in measurements.get("light_portals", []):
        new_portals.append(
            {
                **lp,
                "position_xyz": [
                    round(lp["position_xyz"][0] * r_xz, 4),
                    round(lp["position_xyz"][1] * r_y, 4),
                    round(lp["position_xyz"][2] * r_xz, 4),
                ],
                "width_m": round(lp["width_m"] * r_xz, 4),
                "height_m": round(lp["height_m"] * r_y, 4),
            }
        )

    mode = measurements["accuracy_estimate"]["mode"]
    new_accuracy = compute_accuracy_estimate(mode, True)
    new_bound_cm = float(new_accuracy["wall_error_bound_cm"])

    new_annotations = []
    for ann in measurements.get("annotations", []):
        sa = [round(ann["snapped_point_a"][0] * r_xz, 4), round(ann["snapped_point_a"][1] * r_y, 4), round(ann["snapped_point_a"][2] * r_xz, 4)]
        sb = [round(ann["snapped_point_b"][0] * r_xz, 4), round(ann["snapped_point_b"][1] * r_y, 4), round(ann["snapped_point_b"][2] * r_xz, 4)]
        ra = [round(ann["raw_point_a"][0] * r_xz, 4), round(ann["raw_point_a"][1] * r_y, 4), round(ann["raw_point_a"][2] * r_xz, 4)]
        rb = [round(ann["raw_point_b"][0] * r_xz, 4), round(ann["raw_point_b"][1] * r_y, 4), round(ann["raw_point_b"][2] * r_xz, 4)]
        dx, dy, dz = sb[0] - sa[0], sb[1] - sa[1], sb[2] - sa[2]
        new_annotations.append(
            {
                **ann,
                "raw_point_a": ra,
                "raw_point_b": rb,
                "snapped_point_a": sa,
                "snapped_point_b": sb,
                "distance_m": round(math.sqrt(dx * dx + dy * dy + dz * dz), 4),
                "horizontal_distance_m": round(math.hypot(dx, dz), 4),
                "vertical_delta_m": round(dy, 4),
                "delta_xyz": [round(dx, 4), round(dy, 4), round(dz, 4)],
                "accuracy_bound_cm": new_bound_cm,
                "scale_calibrated": True,
            }
        )

    floor_area = round(max(shoelace_area_xz([(p[0], p[1]) for p in new_poly]), 0.01), 4)
    perimeter = round(sum(w["length_m"] for w in new_walls), 4)
    wall_area = round(sum(w["area_m2"] for w in new_walls), 4)
    opening_area = sum(op["width_m"] * op["height_m"] for op in new_openings)
    net_wall_area = round(max(wall_area - opening_area, 0.0), 4)
    volume = round(floor_area * ceil_h, 4)

    xs = [p[0] for p in new_poly]
    zs = [p[1] for p in new_poly]
    old_scale = float(measurements.get("scale_factor", 1.0))

    updated: dict[str, Any] = {
        **measurements,
        "scale_calibrated": True,
        "scale_factor": round(old_scale * r_xz, 5),
        "accuracy_estimate": new_accuracy,
        "summary": {
            "floor_area_m2": floor_area,
            "wall_area_m2": wall_area,
            "net_wall_area_m2": net_wall_area,
            "volume_m3": volume,
            "perimeter_m": perimeter,
            "ceiling_height_m": ceil_h,
            "wall_count": len(new_walls),
            "opening_count": len(new_openings),
            "furniture_count": len(new_furniture),
            "bounding_box_m": {
                "min_xyz": [round(min(xs), 4), 0.0, round(min(zs), 4)],
                "max_xyz": [round(max(xs), 4), ceil_h, round(max(zs), 4)],
                "width_x": round(max(max(xs) - min(xs), 0.01), 4),
                "height_y": ceil_h,
                "depth_z": round(max(max(zs) - min(zs), 0.01), 4),
            },
        },
        "floor_polygon_xz": new_poly,
        "walls": new_walls,
        "openings": new_openings,
        "furniture": new_furniture,
        "light_portals": new_portals,
        "annotations": new_annotations,
    }
    validate_measurements(updated)
    return updated
