import { describe, expect, it } from 'vitest';
import type { RoomMeasurements, Vec2 } from '../types/contracts';
import {
  clampArchitecturalFov,
  clampPointInsidePolygonXZ,
  clampProjectedLabel,
  computeCapturePhases,
  computeContainedVerticalFovDeg,
  computeFloorplanLabelLayout,
  computeFocusCameraPosition,
  computeHeroFpvViewpoints,
  computeLocalMeasurement,
  computeMatchedVerticalFovDeg,
  computeNearestClearance,
  computePolygonCentroidXZ,
  computeSnapshotFilename,
  computeVerticalFovDeg,
  distanceToFurnitureFootprintXZ,
  extractSnapCandidates,
  extractWallIdFromAttachment,
  formatMeasureTargetBadge,
  getDefaultPhotoFitMode,
  getFloorplanFurnitureLabel,
  getFloorplanVerticalWallOffsetM,
  getInteriorLampMoodPreset,
  getWindowSkyPreset,
  isCeilingCutawayFixture,
  isPointInPolygonXZ,
  isWallCutawayFacing,
  kelvinToHexColor,
  parsePoseC2W,
  polygonBoundsXZ,
  segmentIntersectsAABB,
  shouldShowFloatingWallLabels,
  shouldShowFloorplanLabel,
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

  it('returns mood-reactive window sky presets with balanced non-blown-out exposure', () => {
    const daylight = getWindowSkyPreset('daylight');
    expect(daylight.emissiveIntensity).toBeLessThanOrEqual(0.45);
    expect(daylight).toMatchObject({ emissiveHex: 0x9ac8f0, emissiveIntensity: 0.38 });
    expect(getWindowSkyPreset('golden_hour')).toMatchObject({ emissiveHex: 0xffb26b, emissiveIntensity: 0.65 });
    expect(getWindowSkyPreset('evening_warm')).toMatchObject({ emissiveHex: 0x1e2c48, emissiveIntensity: 0.28 });
    expect(getWindowSkyPreset('studio_neutral')).toMatchObject({ emissiveHex: 0xdbe2ea, emissiveIntensity: 0.35 });
  });

  it('detects front-facing dollhouse cutaway walls via dot(inward_normal, cam_to_wall) > 0', () => {
    const northWall = { start_xz: [-2.7, -2.1] as Vec2, end_xz: [2.7, -2.1] as Vec2, inward_normal: [0, 0, 1] as [number, number, number] };
    const southWall = { start_xz: [2.7, 2.1] as Vec2, end_xz: [-2.7, 2.1] as Vec2, inward_normal: [0, 0, -1] as [number, number, number] };
    const camPos: [number, number, number] = [4.5, 5.2, 5.0];
    expect(isWallCutawayFacing(southWall, camPos)).toBe(true);
    expect(isWallCutawayFacing(northWall, camPos)).toBe(false);
  });

  it('picks an unoccluded camera position around furniture avoiding blocking consoles', () => {
    const m = makeSampleMeasurements();
    // Place sofa near north wall and tall media console blocking directly toward south
    m.furniture = [
      {
        object_id: 'furniture_sofa_0',
        label: 'Sofa',
        category: 'seating',
        mesh_node_name: 'furniture_sofa_0',
        center_xyz: [0, 0.42, -1.2],
        dimensions_xyz: [2.2, 0.84, 0.95],
        yaw_rad: 0,
        confidence: 0.95,
      },
      {
        object_id: 'furniture_console_0',
        label: 'Media Console',
        category: 'storage',
        mesh_node_name: 'furniture_console_0',
        center_xyz: [0, 0.95, 0.9],
        dimensions_xyz: [2.0, 1.9, 0.5],
        yaw_rad: 0,
        confidence: 0.92,
      },
    ];
    const sofaBox = {
      minX: -1.1,
      minY: 0,
      minZ: -1.675,
      maxX: 1.1,
      maxY: 0.84,
      maxZ: -0.725,
    };
    const consoleBox = {
      minX: -1.0,
      minY: 0,
      minZ: 0.65,
      maxX: 1.0,
      maxY: 1.9,
      maxZ: 1.15,
    };
    // Verify slab segment intersection helper catches blocked straight-line sightline
    expect(segmentIntersectsAABB([0, 1.5, 2.5], [0, 0.42, -1.2], consoleBox, 0.08)).toBe(true);
    expect(segmentIntersectsAABB([2.5, 1.65, -0.5], [0, 0.42, -1.2], consoleBox, 0.08)).toBe(false);

    const res = computeFocusCameraPosition(sofaBox, 'furniture_sofa_0', m);
    expect(res.occluded).toBe(false);
    expect(res.camPos[1]).toBeGreaterThanOrEqual(1.65);
    expect(segmentIntersectsAABB(res.camPos, res.lookTarget, consoleBox, 0.08)).toBe(false);
  });

  it('computes nearest meaningful furniture clearance skipping flush backing wall', () => {
    const m = makeSampleMeasurements();
    const sofa = {
      object_id: 'furniture_sofa_0',
      label: 'Sofa',
      category: 'seating',
      mesh_node_name: 'furniture_sofa_0',
      center_xyz: [0, 0.42, -1.62] as [number, number, number],
      dimensions_xyz: [2.2, 0.84, 0.96] as [number, number, number], // back touches z = -2.10 (0.00 m to North Wall)
      yaw_rad: 0,
      confidence: 0.95,
    };
    const coffeeTable = {
      object_id: 'furniture_coffee_0',
      label: 'Coffee Table',
      category: 'table',
      mesh_node_name: 'furniture_coffee_0',
      center_xyz: [0, 0.22, -0.36] as [number, number, number], // z spans -0.56..-0.16 => 0.58 m gap from sofa front (-1.14)
      dimensions_xyz: [1.2, 0.44, 0.4] as [number, number, number],
      yaw_rad: 0,
      confidence: 0.94,
    };
    m.furniture = [sofa, coffeeTable];

    const clearance = computeNearestClearance(sofa, m);
    expect(clearance).not.toBeNull();
    expect(clearance!.targetLabel).toBe('Coffee Table');
    expect(clearance!.targetKind).toBe('furniture');
    expect(clearance!.distanceM).toBeCloseTo(0.58, 2);
  });

  it('keeps L-shaped island kitchen walkthrough spawn >= 0.95m clear of the central island', () => {
    const m = makeSampleMeasurements();
    m.floor_polygon_xz = L_SHAPED_ROOM;
    m.furniture = [
      {
        object_id: 'furniture_island_0',
        label: 'Kitchen Island',
        category: 'island',
        mesh_node_name: 'furniture_island_0',
        center_xyz: [-0.8, 0.45, -0.6],
        dimensions_xyz: [1.8, 0.9, 0.9],
        yaw_rad: 0,
        confidence: 0.96,
      },
      {
        object_id: 'furniture_cabinets_0',
        label: 'Base Cabinets',
        category: 'storage',
        mesh_node_name: 'furniture_cabinets_0',
        center_xyz: [1.4, 0.45, -1.9],
        dimensions_xyz: [2.4, 0.9, 0.6],
        yaw_rad: 0,
        confidence: 0.95,
      },
    ];
    const viewpoints = computeHeroFpvViewpoints(m, 1.58);
    expect(viewpoints.length).toBeGreaterThanOrEqual(1);
    const islandDist = distanceToFurnitureFootprintXZ(
      viewpoints[0].position[0],
      viewpoints[0].position[2],
      m.furniture[0],
    );
    expect(islandDist).toBeGreaterThanOrEqual(1.25 - 1e-6);
  });

  it('matches horizontal FOV in contain (Fit) mode for portrait phones and hides narrow floorplan labels', () => {
    const intr = { width: 640, height: 480, fx: 525, fy: 525 };
    // Portrait phone (0.75 aspect) showing 4:3 photo in contain (Fit) mode expands VFOV to preserve HFOV
    expect(computeContainedVerticalFovDeg(intr, 0.75)).toBeGreaterThan(49.13);
    // Landscape viewport preserves VFOV
    expect(computeContainedVerticalFovDeg(intr, 16 / 9)).toBeCloseTo(49.13, 1);

    // Narrow storage box (<42px on screen) hides label to avoid "stora." truncation
    expect(shouldShowFloorplanLabel(0.55, 0.45, 50, 42, 18)).toBe(false);
    expect(shouldShowFloorplanLabel(2.2, 0.95, 50, 42, 18)).toBe(true);
  });

  it('defaults Photo Match to Fit (contain) on portrait or narrow phone viewports and Fill (cover) on desktop', () => {
    expect(getDefaultPhotoFitMode(390, 844)).toBe('contain');
    expect(getDefaultPhotoFitMode(600, 420)).toBe('contain');
    expect(getDefaultPhotoFitMode(1440, 900)).toBe('cover');
    expect(getDefaultPhotoFitMode(960, 640)).toBe('cover');
  });

  it('maps friendly short furniture labels for 2D floorplan boxes and adds +6px vertical wall offset', () => {
    expect(getFloorplanFurnitureLabel({ label: 'Sectional Sofa', category: 'seating' })).toBe('Sofa');
    expect(getFloorplanFurnitureLabel({ label: 'Accent Armchair', category: 'seating' })).toBe('Chair');
    expect(getFloorplanFurnitureLabel({ label: 'Oak Coffee Table', category: 'table' })).toBe('Table');
    expect(getFloorplanFurnitureLabel({ label: 'Media Console', category: 'storage' })).toBe('Console');
    expect(getFloorplanFurnitureLabel({ label: 'Kitchen Island', category: 'island' })).toBe('Island');
    expect(getFloorplanFurnitureLabel({ label: 'King Bed', category: 'bed' })).toBe('Bed');
    expect(getFloorplanFurnitureLabel({ label: 'Walnut Wardrobe', category: 'storage' })).toBe('Wardrobe');
    expect(getFloorplanFurnitureLabel({ category: 'storage' })).toBe('Console');

    // +6px at 60 px/m adds exactly +0.10m outward margin
    expect(getFloorplanVerticalWallOffsetM(60, 0.64, 6)).toBeCloseTo(0.74, 4);
    expect(getFloorplanVerticalWallOffsetM(0, 0.64, 6)).toBeGreaterThan(0.64);
  });

  it('computes 4-phase guided capture progress across Corners, Walls, Openings, and Floor', () => {
    const p0 = computeCapturePhases(0);
    expect(p0.map((p) => p.label)).toEqual(['Corners', 'Walls', 'Openings', 'Floor']);
    expect(p0.map((p) => p.complete)).toEqual([false, false, false, false]);
    expect(p0.map((p) => p.active)).toEqual([true, false, false, false]);

    const p3 = computeCapturePhases(3);
    expect(p3.map((p) => p.complete)).toEqual([true, false, false, false]);
    expect(p3.map((p) => p.active)).toEqual([false, true, false, false]);

    const p6 = computeCapturePhases(6);
    expect(p6.map((p) => p.complete)).toEqual([true, true, false, false]);
    expect(p6.map((p) => p.active)).toEqual([false, false, true, false]);

    const p9 = computeCapturePhases(9);
    expect(p9.map((p) => p.complete)).toEqual([true, true, true, false]);
    expect(p9.map((p) => p.active)).toEqual([false, false, false, true]);

    const p12 = computeCapturePhases(12);
    expect(p12.map((p) => p.complete)).toEqual([true, true, true, true]);
    expect(p12.every((p) => !p.active)).toBe(true);
  });

  it('auto-hides floating wall labels in Walkthrough (fpv), Photo, and Topdown while keeping them in Dollhouse', () => {
    expect(shouldShowFloatingWallLabels('fpv', true, false)).toBe(false);
    expect(shouldShowFloatingWallLabels('photo', true, false)).toBe(false);
    expect(shouldShowFloatingWallLabels('topdown', true, false)).toBe(false);
    expect(shouldShowFloatingWallLabels('dollhouse', true, false)).toBe(true);
    expect(shouldShowFloatingWallLabels('dollhouse', false, false)).toBe(false);
    expect(shouldShowFloatingWallLabels('dollhouse', true, true)).toBe(false);
  });

  it('rotates labels -90 deg for tall narrow floorplan furniture boxes (such as Media Console)', () => {
    // 0.42m x 1.60m at 50 px/m = 21px x 80px (height > width * 1.35, w >= 14, h >= 34)
    const consoleLayout = computeFloorplanLabelLayout(0.42, 1.6, 'Console', 50);
    expect(consoleLayout.show).toBe(true);
    expect(consoleLayout.rotated).toBe(true);
    expect(consoleLayout.fontSize).toBeGreaterThanOrEqual(0.068);

    // Wide sofa stays horizontal
    const sofaLayout = computeFloorplanLabelLayout(2.4, 0.95, 'Sofa', 50);
    expect(sofaLayout.show).toBe(true);
    expect(sofaLayout.rotated).toBe(false);

    // Tiny sliver (<14px wide) stays hidden
    const tinyLayout = computeFloorplanLabelLayout(0.2, 0.9, 'Console', 50);
    expect(tinyLayout.show).toBe(false);
  });

  it('returns mood-reactive interior_lamp_bulb intensities and warm point light params', () => {
    const evening = getInteriorLampMoodPreset('evening_warm');
    expect(evening.emissiveIntensity).toBeCloseTo(1.8, 2);
    expect(evening.pointLightColorHex).toBe(0xffcf96);
    expect(evening.pointLightDistance).toBeCloseTo(4.5, 2);
    expect(evening.pointLightDecay).toBe(2);
    expect(evening.pointLightIntensity).toBeGreaterThan(0);

    const golden = getInteriorLampMoodPreset('golden_hour');
    expect(golden.emissiveIntensity).toBeCloseTo(0.7, 2);
    expect(golden.pointLightIntensity).toBeGreaterThan(0);
    expect(golden.pointLightIntensity).toBeLessThan(evening.pointLightIntensity);

    const daylight = getInteriorLampMoodPreset('daylight');
    expect(daylight.emissiveIntensity).toBeCloseTo(0.15, 2);
    expect(daylight.pointLightIntensity).toBe(0);
  });

  it('classifies trim_curtain_* wall ownership and fixture_pendant_* vs fixture_lamp_* cutaway cleanly', () => {
    const openingMap = new Map<string, string>([['window_0', 'wall_2']]);
    expect(extractWallIdFromAttachment('trim_curtain_wall_2_0', undefined, openingMap)).toBe('wall_2');
    expect(extractWallIdFromAttachment('trim_curtain_1_1', undefined, openingMap)).toBe('wall_1');
    expect(extractWallIdFromAttachment('trim_curtain_custom', 'wall_3', openingMap)).toBe('wall_3');
    expect(extractWallIdFromAttachment('trim_curtain_custom', 0, openingMap)).toBe('wall_0');
    expect(extractWallIdFromAttachment('trim_wall_cap_2', undefined, openingMap)).toBe('wall_2');
    expect(extractWallIdFromAttachment('trim_baseboard_1', undefined, openingMap)).toBe('wall_1');
    expect(extractWallIdFromAttachment('window_0', undefined, openingMap)).toBe('wall_2');
    expect(extractWallIdFromAttachment('furniture_sofa_0', undefined, openingMap)).toBeNull();

    expect(isCeilingCutawayFixture('ceiling')).toBe(true);
    expect(isCeilingCutawayFixture('ceiling_main')).toBe(true);
    expect(isCeilingCutawayFixture('fixture_pendant_0')).toBe(true);
    expect(isCeilingCutawayFixture('fixture_lamp_0')).toBe(false);
    expect(isCeilingCutawayFixture('fixture_lamp_floor')).toBe(false);
    expect(isCeilingCutawayFixture('wall_0')).toBe(false);
  });

  it('formats Measure Mode Precision Target Loupe badges, snapshot filenames, and FOV bounds', () => {
    const candidates = [
      { id: 'corner_0_floor', point: [0, 0, 0] as [number, number, number], kind: 'corner' as const },
      { id: 'wall_0_mid_floor', point: [1, 0, 0] as [number, number, number], kind: 'midpoint' as const },
      { id: 'furniture_sofa_0_top_0', point: [2, 0.8, 0] as [number, number, number], kind: 'furniture' as const },
    ];
    expect(formatMeasureTargetBadge(true, 'corner_0_floor', candidates)).toBe('Wall Corner');
    expect(formatMeasureTargetBadge(true, 'wall_0_mid_floor', candidates)).toBe('Floor Edge');
    expect(formatMeasureTargetBadge(true, 'furniture_sofa_0_top_0', candidates)).toBe('Furniture Corner');
    expect(formatMeasureTargetBadge(false, 'corner_0_floor', candidates)).toBe('Surface');
    expect(formatMeasureTargetBadge(true, null, candidates)).toBe('Surface');

    expect(computeSnapshotFilename('Corner Sunlit Studio (LiDAR)', 'fpv')).toBe(
      'roomtwin-corner-sunlit-studio-lidar-fpv.png',
    );
    expect(computeSnapshotFilename('', 'dollhouse')).toBe('roomtwin-room-dollhouse.png');

    expect(clampArchitecturalFov(40)).toBe(52);
    expect(clampArchitecturalFov(60)).toBe(60);
    expect(clampArchitecturalFov(90)).toBe(74);
  });
});
