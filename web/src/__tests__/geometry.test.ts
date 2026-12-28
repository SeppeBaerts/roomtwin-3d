import { describe, expect, it } from 'vitest';
import type { RoomMeasurements, Vec2 } from '../types/contracts';
import {
  clampPointInsidePolygonXZ,
  clampProjectedLabel,
  computeHeroFpvViewpoints,
  computeLocalMeasurement,
  computeMatchedVerticalFovDeg,
  computePolygonCentroidXZ,
  computeVerticalFovDeg,
  distanceToFurnitureFootprintXZ,
  extractSnapCandidates,
  isPointInPolygonXZ,
  kelvinToHexColor,
  parsePoseC2W,
  polygonBoundsXZ,
} from '../utils/geometry';

const RECT_ROOM: Vec2[] = [
  [-2.7, -2.1],
  [2.7, -2.1],
  [2.7, 2.1],
  [-2.7, 2.1],
];

// L-shaped kitchen matching CONTRACTS.md (5.60 x 4.60 with 2.20 x 1.80 cutout)
const L_SHAPED_ROOM: Vec2[] = [
  [-2.8, -2.3],
  [2.8, -2.3],
  [2.8, 0.5],
  [0.6, 0.5],
  [0.6, 2.3],
  [-2.8, 2.3],
];

function makeSampleMeasurements(): RoomMeasurements {
  return {
    schema_version: '1.0.0',
    room_id: 'modern_living_room',
    units: 'meters',
    coordinate_system: 'right_handed_y_up_meters',
    scale_calibrated: true,
    scale_factor: 1.0,
    accuracy_estimate: {
      mode: 'lidar_rgbd',
      wall_error_bound_cm: 1.5,
      area_error_bound_pct: 0.8,
      confidence_level: 'high',
    },
    summary: {
      floor_area_m2: 22.68,
      wall_area_m2: 53.76,
      net_wall_area_m2: 49.0,
      volume_m3: 63.5,
      perimeter_m: 19.2,
      ceiling_height_m: 2.8,
      wall_count: 4,
      opening_count: 1,
      furniture_count: 1,
      bounding_box_m: {
        min_xyz: [-2.7, 0, -2.1],
        max_xyz: [2.7, 2.8, 2.1],
        width_x: 5.4,
        height_y: 2.8,
        depth_z: 4.2,
      },
    },
    floor_polygon_xz: RECT_ROOM,
    walls: [
      {
        wall_id: 'wall_0',
        mesh_node_name: 'wall_0',
        start_xz: [-2.7, -2.1],
        end_xz: [2.7, -2.1],
        length_m: 5.4,
        height_m: 2.8,
        area_m2: 15.12,
        inward_normal: [0, 0, 1],
      },
      {
        wall_id: 'wall_1',
        mesh_node_name: 'wall_1',
        start_xz: [2.7, -2.1],
        end_xz: [2.7, 2.1],
        length_m: 4.2,
        height_m: 2.8,
        area_m2: 11.76,
        inward_normal: [-1, 0, 0],
      },
      {
        wall_id: 'wall_2',
        mesh_node_name: 'wall_2',
        start_xz: [2.7, 2.1],
        end_xz: [-2.7, 2.1],
        length_m: 5.4,
        height_m: 2.8,
        area_m2: 15.12,
        inward_normal: [0, 0, -1],
      },
      {
        wall_id: 'wall_3',
        mesh_node_name: 'wall_3',
        start_xz: [-2.7, 2.1],
        end_xz: [-2.7, -2.1],
        length_m: 4.2,
        height_m: 2.8,
        area_m2: 11.76,
        inward_normal: [1, 0, 0],
      },
    ],
    openings: [
      {
        opening_id: 'window_0',
        opening_type: 'window',
        wall_id: 'wall_2',
        mesh_node_name: 'window_0',
        offset_along_wall_m: 1.5,
        width_m: 2.4,
        height_m: 1.4,
        sill_height_m: 0.9,
        center_xyz: [0, 1.6, 2.1],
      },
    ],
    furniture: [
      {
        object_id: 'furniture_sofa_0',
        label: 'Sectional Sofa',
        category: 'seating',
        mesh_node_name: 'furniture_sofa_0',
        center_xyz: [0, 0.42, 0.5],
        dimensions_xyz: [2.4, 0.84, 0.95],
        yaw_rad: 0,
        confidence: 0.94,
      },
    ],
    annotations: [],
  };
}

describe('3D geometry and camera math utilities', () => {
  it('computes vertical FOV accurately from pinhole intrinsics and aspect-cover matching', () => {
    // fy = 240, height = 480 => 2 * atan(1) = 90 deg
    expect(computeVerticalFovDeg(240, 480)).toBeCloseTo(90, 3);
    // Typical 640x480 webcam fy = 525 => ~49.13 deg
    expect(computeVerticalFovDeg(525, 480)).toBeCloseTo(49.13, 1);
    // Fallback for invalid values
    expect(computeVerticalFovDeg(0, 480)).toBe(55);
    // 4:3 photo displayed in 16:9 viewport with object-fit: cover narrows effective VFOV
    const intr = { width: 640, height: 480, fx: 525, fy: 525 };
    expect(computeMatchedVerticalFovDeg(intr, 4 / 3)).toBeCloseTo(49.13, 1);
    expect(computeMatchedVerticalFovDeg(intr, 16 / 9)).toBeLessThan(49.13);
    expect(computeMatchedVerticalFovDeg(intr, 1.0)).toBeCloseTo(49.13, 1);
  });

  it('parses row-major 4x4 camera-to-world matrix accurately', () => {
    // 90 deg yaw around +Y: camera looks along -X (world), positioned at (1.5, 1.6, 2.0)
    const poseRowMajor = [
      0, 0, 1, 1.5,
      0, 1, 0, 1.6,
      -1, 0, 0, 2.0,
      0, 0, 0, 1,
    ];
    const parsed = parsePoseC2W(poseRowMajor, 2.0);
    expect(parsed.position.x).toBeCloseTo(1.5, 4);
    expect(parsed.position.y).toBeCloseTo(1.6, 4);
    expect(parsed.position.z).toBeCloseTo(2.0, 4);
    expect(parsed.forward.x).toBeCloseTo(-1, 4);
    expect(parsed.forward.z).toBeCloseTo(0, 4);
    expect(parsed.lookTarget.x).toBeCloseTo(-0.5, 4);
  });

  it('handles point-in-polygon and collision clamping on rectangular and L-shaped rooms', () => {
    expect(isPointInPolygonXZ(0, 0, RECT_ROOM)).toBe(true);
    expect(isPointInPolygonXZ(3.5, 0, RECT_ROOM)).toBe(false);

    // Cutout corner of L-shaped kitchen MUST be outside
    expect(isPointInPolygonXZ(1.8, 1.6, L_SHAPED_ROOM)).toBe(false);
    expect(isPointInPolygonXZ(-1.0, 1.6, L_SHAPED_ROOM)).toBe(true);
    expect(isPointInPolygonXZ(1.8, -1.0, L_SHAPED_ROOM)).toBe(true);

    // Clamping outside point brings it cleanly inside polygon
    const clampedRect = clampPointInsidePolygonXZ(4.0, 0.0, RECT_ROOM, 0.3);
    expect(isPointInPolygonXZ(clampedRect[0], clampedRect[1], RECT_ROOM)).toBe(true);
    expect(clampedRect[0]).toBeLessThanOrEqual(2.41);

    const clampedL = clampPointInsidePolygonXZ(1.9, 1.8, L_SHAPED_ROOM, 0.25);
    expect(isPointInPolygonXZ(clampedL[0], clampedL[1], L_SHAPED_ROOM)).toBe(true);

    const centroid = computePolygonCentroidXZ(RECT_ROOM);
    expect(centroid[0]).toBeCloseTo(0, 4);
    expect(centroid[1]).toBeCloseTo(0, 4);

    const bounds = polygonBoundsXZ(L_SHAPED_ROOM);
    expect(bounds.width).toBeCloseTo(5.6, 3);
    expect(bounds.depth).toBeCloseTo(4.6, 3);
  });

  it('extracts snap candidates and computes snapped local 3D laser measurements', () => {
    const m = makeSampleMeasurements();
    const candidates = extractSnapCandidates(m);
    expect(candidates.some((c) => c.id === 'corner_0_floor')).toBe(true);
    expect(candidates.some((c) => c.id === 'window_0_bl')).toBe(true);
    expect(candidates.some((c) => c.id === 'furniture_sofa_0_top_0')).toBe(true);

    const ann = computeLocalMeasurement(
      [-2.66, 0.02, -2.08],
      [2.65, 0.01, -2.05],
      candidates,
      true,
      0.16,
      true,
      1.5,
      'North Wall Span',
    );
    expect(ann.snapped_a).toBe(true);
    expect(ann.snapped_b).toBe(true);
    expect(ann.snap_target_a).toBe('corner_0_floor');
    expect(ann.snap_target_b).toBe('corner_1_floor');
    expect(ann.distance_m).toBeCloseTo(5.4, 3);
    expect(ann.vertical_delta_m).toBeCloseTo(0, 3);
  });

  it('rotates furniture snap corners with right-handed Y-up R_y(+yaw)', () => {
    const m = makeSampleMeasurements();
    // Place furniture at origin with width_x=2.0 (hx=1.0), depth_z=0.5 (hz=0.25), yaw=+pi/2.
    // Under right-handed +Y up: (+x, +z) -> (+z, -x), so top_0=(-hx,-hz)=(-1,-0.25) -> (-0.25, 1.0).
    m.furniture = [
      {
        object_id: 'furniture_table_0',
        label: 'Rotated Table',
        category: 'table',
        mesh_node_name: 'furniture_table_0',
        center_xyz: [0, 0.4, 0],
        dimensions_xyz: [2.0, 0.8, 0.5],
        yaw_rad: Math.PI / 2,
        confidence: 0.95,
      },
    ];
    const candidates = extractSnapCandidates(m);
    const top0 = candidates.find((c) => c.id === 'furniture_table_0_top_0');
    const top1 = candidates.find((c) => c.id === 'furniture_table_0_top_1');
    expect(top0).toBeDefined();
    expect(top1).toBeDefined();
    // top_0: lx=-1, lz=-0.25 => rx = -0.25, rz = +1.0
    expect(top0!.point[0]).toBeCloseTo(-0.25, 4);
    expect(top0!.point[1]).toBeCloseTo(0.8, 4);
    expect(top0!.point[2]).toBeCloseTo(1.0, 4);
    // top_1: lx=+1, lz=-0.25 => rx = -0.25, rz = -1.0
    expect(top1!.point[0]).toBeCloseTo(-0.25, 4);
    expect(top1!.point[2]).toBeCloseTo(-1.0, 4);
  });

  it('converts color temperatures into realistic warm-to-cool RGB hex values', () => {
    const warm2700 = kelvinToHexColor(2700);
    const cool6500 = kelvinToHexColor(6500);
    const warmR = (warm2700 >> 16) & 255;
    const warmB = warm2700 & 255;
    const coolB = cool6500 & 255;
    expect(warmR).toBe(255);
    expect(warmB).toBeLessThan(coolB);
  });

  it('selects obstacle-aware hero FPV corner viewpoints clear of furniture and walls', () => {
    const m = makeSampleMeasurements();
    // Add a tall refrigerator/cabinet blocking one corner
    m.furniture.push({
      object_id: 'furniture_fridge_0',
      label: 'Tall Fridge',
      category: 'appliance',
      mesh_node_name: 'furniture_fridge_0',
      center_xyz: [-1.8, 1.0, 1.3],
      dimensions_xyz: [0.9, 2.0, 0.85],
      yaw_rad: 0,
      confidence: 0.95,
    });

    const viewpoints = computeHeroFpvViewpoints(m, 1.58);
    expect(viewpoints.length).toBeGreaterThanOrEqual(2);

    const hero = viewpoints[0];
    expect(hero.position[1]).toBeCloseTo(1.58, 3);
    expect(isPointInPolygonXZ(hero.position[0], hero.position[2], m.floor_polygon_xz)).toBe(true);

    // Every selected viewpoint must stay >= 0.55 m clear of every furniture footprint
    for (const vp of viewpoints) {
      for (const item of m.furniture) {
        const clearance = distanceToFurnitureFootprintXZ(vp.position[0], vp.position[2], item);
        expect(clearance).toBeGreaterThanOrEqual(0.55 - 1e-6);
      }
    }
  });

  it('clamps projected labels strictly inside viewport edge padding', () => {
    const leftEdge = clampProjectedLabel(-15, 200, 360, 520, 36, 24);
    expect(leftEdge.x).toBeGreaterThanOrEqual(20);
    expect(leftEdge.x).toBeLessThanOrEqual(340);

    const rightEdge = clampProjectedLabel(390, 540, 360, 520, 36, 24);
    expect(rightEdge.x).toBeLessThanOrEqual(340);
    expect(rightEdge.y).toBeLessThanOrEqual(500);

    const topEdge = clampProjectedLabel(180, -8, 360, 520, 36, 24);
    expect(topEdge.y).toBeGreaterThanOrEqual(20);
  });
});
