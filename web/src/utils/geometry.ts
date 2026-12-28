import * as THREE from 'three';
import type {
  MeasurementAnnotation,
  RoomMeasurements,
  Vec2,
  Vec3,
} from '../types/contracts';

export interface SnapCandidate {
  id: string;
  point: Vec3;
  kind: 'corner' | 'opening' | 'furniture' | 'midpoint';
}

export interface ParsedCameraPose {
  matrix: THREE.Matrix4;
  position: THREE.Vector3;
  quaternion: THREE.Quaternion;
  forward: THREE.Vector3;
  up: THREE.Vector3;
  lookTarget: THREE.Vector3;
}

/**
 * Computes Three.js vertical FOV in degrees from pinhole vertical focal length (fy)
 * and sensor/image height in pixels.
 */
export function computeVerticalFovDeg(fy: number, height: number): number {
  if (!Number.isFinite(fy) || !Number.isFinite(height) || fy <= 0 || height <= 0) {
    return 55;
  }
  const rad = 2 * Math.atan(height / (2 * fy));
  const deg = (rad * 180) / Math.PI;
  return Math.min(120, Math.max(15, deg));
}

/**
 * Matches Three.js vertical FOV to an overlaid photograph rendered with `object-fit: cover`
 * inside a viewport of arbitrary aspect ratio (`viewportWidth / viewportHeight`).
 */
export function computeMatchedVerticalFovDeg(
  intrinsics: { width: number; height: number; fx: number; fy: number },
  viewportAspect: number,
): number {
  const { width, height, fx, fy } = intrinsics;
  if (
    !Number.isFinite(width) ||
    !Number.isFinite(height) ||
    !Number.isFinite(fx) ||
    !Number.isFinite(fy) ||
    !Number.isFinite(viewportAspect) ||
    width <= 0 ||
    height <= 0 ||
    fx <= 0 ||
    fy <= 0 ||
    viewportAspect <= 0
  ) {
    return computeVerticalFovDeg(fy, height);
  }
  const photoAspect = width / height;
  if (viewportAspect > photoAspect) {
    // Viewport is wider than photo: cover preserves horizontal FOV and crops top/bottom.
    const halfTanH = width / (2 * fx);
    const halfTanV = halfTanH / viewportAspect;
    const deg = (2 * Math.atan(halfTanV) * 180) / Math.PI;
    return Math.min(120, Math.max(15, deg));
  }
  return computeVerticalFovDeg(fy, height);
}

/**
 * Parses a row-major 16-element camera-to-world matrix (T_world_cam) in right-handed
 * Y-up meters (+X right, +Y up, -Z forward) into Three.js camera transform components.
 */
export function parsePoseC2W(pose16: readonly number[], targetDist = 2.0): ParsedCameraPose {
  if (pose16.length !== 16 || pose16.some((v) => !Number.isFinite(v))) {
    const identity = new THREE.Matrix4();
    return {
      matrix: identity,
      position: new THREE.Vector3(0, 1.65, 0),
      quaternion: new THREE.Quaternion(),
      forward: new THREE.Vector3(0, 0, -1),
      up: new THREE.Vector3(0, 1, 0),
      lookTarget: new THREE.Vector3(0, 1.65, -targetDist),
    };
  }

  // THREE.Matrix4.set accepts arguments in row-major order and stores column-major internally.
  const matrix = new THREE.Matrix4().set(
    pose16[0], pose16[1], pose16[2], pose16[3],
    pose16[4], pose16[5], pose16[6], pose16[7],
    pose16[8], pose16[9], pose16[10], pose16[11],
    pose16[12], pose16[13], pose16[14], pose16[15],
  );

  const position = new THREE.Vector3();
  const quaternion = new THREE.Quaternion();
  const scale = new THREE.Vector3();
  matrix.decompose(position, quaternion, scale);

  // Guard against degenerate scale or non-orthonormal drift
  const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(quaternion).normalize();
  const up = new THREE.Vector3(0, 1, 0).applyQuaternion(quaternion).normalize();
  const lookTarget = position.clone().addScaledVector(forward, targetDist);

  return { matrix, position, quaternion, forward, up, lookTarget };
}

/**
 * Ray-casting point-in-polygon test in the XZ floor plane. Works for both convex
 * rectangular and non-convex (e.g. L-shaped) footprints.
 */
export function isPointInPolygonXZ(x: number, z: number, polygon: readonly Vec2[]): boolean {
  if (polygon.length < 3) return true;
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const xi = polygon[i][0];
    const zi = polygon[i][1];
    const xj = polygon[j][0];
    const zj = polygon[j][1];

    const intersects =
      zi > z !== zj > z && x < ((xj - xi) * (z - zi)) / (zj - zi + 1e-12) + xi;
    if (intersects) inside = !inside;
  }
  return inside;
}

export function nearestPointOnSegmentXZ(
  px: number,
  pz: number,
  a: Vec2,
  b: Vec2,
): { point: Vec2; distSq: number } {
  const vx = b[0] - a[0];
  const vz = b[1] - a[1];
  const lenSq = vx * vx + vz * vz;
  if (lenSq < 1e-10) {
    const dx = px - a[0];
    const dz = pz - a[1];
    return { point: [a[0], a[1]], distSq: dx * dx + dz * dz };
  }
  const t = Math.max(0, Math.min(1, ((px - a[0]) * vx + (pz - a[1]) * vz) / lenSq));
  const nx = a[0] + t * vx;
  const nz = a[1] + t * vz;
  const dx = px - nx;
  const dz = pz - nz;
  return { point: [nx, nz], distSq: dx * dx + dz * dz };
}

export function computePolygonCentroidXZ(polygon: readonly Vec2[]): Vec2 {
  if (polygon.length === 0) return [0, 0];
  let signedArea = 0;
  let cx = 0;
  let cz = 0;
  for (let i = 0; i < polygon.length; i++) {
    const [x0, z0] = polygon[i];
    const [x1, z1] = polygon[(i + 1) % polygon.length];
    const cross = x0 * z1 - x1 * z0;
    signedArea += cross;
    cx += (x0 + x1) * cross;
    cz += (z0 + z1) * cross;
  }
  if (Math.abs(signedArea) < 1e-6) {
    const sum = polygon.reduce<Vec2>((acc, p) => [acc[0] + p[0], acc[1] + p[1]], [0, 0]);
    return [sum[0] / polygon.length, sum[1] / polygon.length];
  }
  signedArea *= 0.5;
  return [cx / (6 * signedArea), cz / (6 * signedArea)];
}

/**
 * Signed distance to polygon boundary (positive when inside, negative when outside).
 */
function distanceToPolygonEdges(x: number, z: number, polygon: readonly Vec2[]): {
  dist: number;
  nearest: Vec2;
} {
  let bestDistSq = Infinity;
  let nearest: Vec2 = [x, z];
  for (let i = 0; i < polygon.length; i++) {
    const a = polygon[i];
    const b = polygon[(i + 1) % polygon.length];
    const res = nearestPointOnSegmentXZ(x, z, a, b);
    if (res.distSq < bestDistSq) {
      bestDistSq = res.distSq;
      nearest = res.point;
    }
  }
  return { dist: Math.sqrt(bestDistSq), nearest };
}

/**
 * Finds an interior-safe point inside a (potentially non-convex) room polygon,
 * keeping at least `marginM` away from every wall segment.
 */
export function clampPointInsidePolygonXZ(
  x: number,
  z: number,
  polygon: readonly Vec2[],
  marginM = 0.28,
): Vec2 {
  if (polygon.length < 3) return [x, z];
  if (!Number.isFinite(x) || !Number.isFinite(z)) {
    return computePolygonCentroidXZ(polygon);
  }

  const inside = isPointInPolygonXZ(x, z, polygon);
  const edge = distanceToPolygonEdges(x, z, polygon);

  if (inside && edge.dist >= marginM) {
    return [x, z];
  }

  // Pull away from the nearest wall edge along inward normal or toward centroid
  const nx = edge.nearest[0];
  const nz = edge.nearest[1];
  const dx = x - nx;
  const dz = z - nz;
  const len = Math.hypot(dx, dz);

  if (inside && len > 1e-5) {
    const pushedX = nx + (dx / len) * marginM;
    const pushedZ = nz + (dz / len) * marginM;
    if (isPointInPolygonXZ(pushedX, pushedZ, polygon)) {
      return [pushedX, pushedZ];
    }
  }

  if (!inside && len > 1e-5) {
    // Flip direction inward past the edge
    const pushedX = nx - (dx / len) * marginM;
    const pushedZ = nz - (dz / len) * marginM;
    if (isPointInPolygonXZ(pushedX, pushedZ, polygon)) {
      return [pushedX, pushedZ];
    }
  }

  // Binary search along segment from edge point or queried point toward room centroid
  const centroid = computePolygonCentroidXZ(polygon);
  let safeAnchor: Vec2 = centroid;
  if (!isPointInPolygonXZ(safeAnchor[0], safeAnchor[1], polygon)) {
    // For extreme concave rooms where centroid might fall outside, pick midpoint of longest diagonal
    safeAnchor = findInteriorSeedXZ(polygon);
  }

  const toAnchorX = safeAnchor[0] - nx;
  const toAnchorZ = safeAnchor[1] - nz;
  const toAnchorLen = Math.hypot(toAnchorX, toAnchorZ);
  if (toAnchorLen > 1e-5) {
    const candidateX = nx + (toAnchorX / toAnchorLen) * Math.min(marginM, toAnchorLen * 0.5);
    const candidateZ = nz + (toAnchorZ / toAnchorLen) * Math.min(marginM, toAnchorLen * 0.5);
    if (isPointInPolygonXZ(candidateX, candidateZ, polygon)) {
      return [candidateX, candidateZ];
    }
  }

  return safeAnchor;
}

export function findInteriorSeedXZ(polygon: readonly Vec2[]): Vec2 {
  const centroid = computePolygonCentroidXZ(polygon);
  if (isPointInPolygonXZ(centroid[0], centroid[1], polygon)) {
    return centroid;
  }
  let minX = Infinity;
  let maxX = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;
  for (const [px, pz] of polygon) {
    if (px < minX) minX = px;
    if (px > maxX) maxX = px;
    if (pz < minZ) minZ = pz;
    if (pz > maxZ) maxZ = pz;
  }
  let bestPoint: Vec2 = polygon[0] ?? [0, 0];
  let bestDist = -1;
  const steps = 10;
  for (let ix = 1; ix < steps; ix++) {
    for (let iz = 1; iz < steps; iz++) {
      const px = minX + ((maxX - minX) * ix) / steps;
      const pz = minZ + ((maxZ - minZ) * iz) / steps;
      if (isPointInPolygonXZ(px, pz, polygon)) {
        const edge = distanceToPolygonEdges(px, pz, polygon);
        if (edge.dist > bestDist) {
          bestDist = edge.dist;
          bestPoint = [px, pz];
        }
      }
    }
  }
  return bestPoint;
}

export function extractSnapCandidates(measurements: RoomMeasurements | null): SnapCandidate[] {
  if (!measurements) return [];
  const candidates: SnapCandidate[] = [];
  const h = measurements.summary.ceiling_height_m;

  measurements.floor_polygon_xz.forEach(([x, z], idx) => {
    candidates.push({ id: `corner_${idx}_floor`, point: [x, 0, z], kind: 'corner' });
    candidates.push({ id: `corner_${idx}_ceil`, point: [x, h, z], kind: 'corner' });
  });

  measurements.walls.forEach((wall) => {
    const mx = (wall.start_xz[0] + wall.end_xz[0]) * 0.5;
    const mz = (wall.start_xz[1] + wall.end_xz[1]) * 0.5;
    candidates.push({ id: `${wall.wall_id}_mid_floor`, point: [mx, 0, mz], kind: 'midpoint' });
  });

  measurements.openings.forEach((op) => {
    const wall = measurements.walls.find((w) => w.wall_id === op.wall_id);
    if (!wall) return;
    const dx = wall.end_xz[0] - wall.start_xz[0];
    const dz = wall.end_xz[1] - wall.start_xz[1];
    const len = Math.hypot(dx, dz) || 1;
    const ux = dx / len;
    const uz = dz / len;
    const halfW = op.width_m * 0.5;
    const yBottom = op.sill_height_m;
    const yTop = op.sill_height_m + op.height_m;
    const cx = op.center_xyz[0];
    const cz = op.center_xyz[2];
    candidates.push({
      id: `${op.opening_id}_bl`,
      point: [cx - ux * halfW, yBottom, cz - uz * halfW],
      kind: 'opening',
    });
    candidates.push({
      id: `${op.opening_id}_br`,
      point: [cx + ux * halfW, yBottom, cz + uz * halfW],
      kind: 'opening',
    });
    candidates.push({
      id: `${op.opening_id}_tl`,
      point: [cx - ux * halfW, yTop, cz - uz * halfW],
      kind: 'opening',
    });
    candidates.push({
      id: `${op.opening_id}_tr`,
      point: [cx + ux * halfW, yTop, cz + uz * halfW],
      kind: 'opening',
    });
  });

  measurements.furniture.forEach((item) => {
    const [cx, cy, cz] = item.center_xyz;
    const [wx, wy, wz] = item.dimensions_xyz;
    const cos = Math.cos(item.yaw_rad);
    const sin = Math.sin(item.yaw_rad);
    const hx = wx * 0.5;
    const hz = wz * 0.5;
    const topY = cy + wy * 0.5;
    const corners: Vec2[] = [
      [-hx, -hz],
      [hx, -hz],
      [hx, hz],
      [-hx, hz],
    ];
    corners.forEach(([lx, lz], i) => {
      const rx = cx + lx * cos + lz * sin;
      const rz = cz - lx * sin + lz * cos;
      candidates.push({
        id: `${item.object_id}_top_${i}`,
        point: [rx, topY, rz],
        kind: 'furniture',
      });
    });
  });

  return candidates;
}

export function snapPointToCandidates(
  point: Vec3,
  candidates: readonly SnapCandidate[],
  snapRadiusM = 0.16,
): { snappedPoint: Vec3; snapped: boolean; targetId: string | null } {
  let bestDistSq = snapRadiusM * snapRadiusM;
  let bestCandidate: SnapCandidate | null = null;

  for (const c of candidates) {
    const dx = point[0] - c.point[0];
    const dy = point[1] - c.point[1];
    const dz = point[2] - c.point[2];
    const dSq = dx * dx + dy * dy + dz * dz;
    if (dSq <= bestDistSq) {
      bestDistSq = dSq;
      bestCandidate = c;
    }
  }

  if (bestCandidate) {
    return {
      snappedPoint: [...bestCandidate.point] as Vec3,
      snapped: true,
      targetId: bestCandidate.id,
    };
  }

  return {
    snappedPoint: [...point] as Vec3,
    snapped: false,
    targetId: null,
  };
}

export function computeLocalMeasurement(
  rawA: Vec3,
  rawB: Vec3,
  candidates: readonly SnapCandidate[],
  snapEnabled: boolean,
  snapRadiusM: number,
  scaleCalibrated: boolean,
  accuracyBoundCm: number,
  label: string,
  annotationId = `local_${Date.now()}`,
): MeasurementAnnotation {
  const snapA = snapEnabled
    ? snapPointToCandidates(rawA, candidates, snapRadiusM)
    : { snappedPoint: [...rawA] as Vec3, snapped: false, targetId: null };
  const snapB = snapEnabled
    ? snapPointToCandidates(rawB, candidates, snapRadiusM)
    : { snappedPoint: [...rawB] as Vec3, snapped: false, targetId: null };

  const dx = snapB.snappedPoint[0] - snapA.snappedPoint[0];
  const dy = snapB.snappedPoint[1] - snapA.snappedPoint[1];
  const dz = snapB.snappedPoint[2] - snapA.snappedPoint[2];
  const distanceM = Math.hypot(dx, dy, dz);
  const horizontalM = Math.hypot(dx, dz);

  return {
    annotation_id: annotationId,
    label,
    raw_point_a: [...rawA] as Vec3,
    raw_point_b: [...rawB] as Vec3,
    snapped_point_a: snapA.snappedPoint,
    snapped_point_b: snapB.snappedPoint,
    snapped_a: snapA.snapped,
    snapped_b: snapB.snapped,
    snap_target_a: snapA.targetId,
    snap_target_b: snapB.targetId,
    distance_m: Number(distanceM.toFixed(4)),
    horizontal_distance_m: Number(horizontalM.toFixed(4)),
    vertical_delta_m: Number(dy.toFixed(4)),
    delta_xyz: [Number(dx.toFixed(4)), Number(dy.toFixed(4)), Number(dz.toFixed(4))],
    accuracy_bound_cm: accuracyBoundCm,
    scale_calibrated: scaleCalibrated,
  };
}

/**
 * Converts a correlated color temperature in Kelvin (1800K..12000K) to a hex color integer
 * using Tanner Helland's Planckian locus approximation.
 */
export function kelvinToHexColor(kelvin: number): number {
  const clamped = Math.min(12000, Math.max(1800, kelvin)) / 100;
  let r: number;
  let g: number;
  let b: number;

  if (clamped <= 66) {
    r = 255;
    g = 99.4708025861 * Math.log(clamped) - 161.1195681661;
    b = clamped <= 19 ? 0 : 138.5177312231 * Math.log(clamped - 10) - 305.0447927307;
  } else {
    r = 329.698727446 * Math.pow(clamped - 60, -0.1332047592);
    g = 288.1221695283 * Math.pow(clamped - 60, -0.0755148492);
    b = 255;
  }

  const ri = Math.max(0, Math.min(255, Math.round(r)));
  const gi = Math.max(0, Math.min(255, Math.round(g)));
  const bi = Math.max(0, Math.min(255, Math.round(b)));
  return (ri << 16) | (gi << 8) | bi;
}

export function polygonBoundsXZ(polygon: readonly Vec2[]): {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
  width: number;
  depth: number;
  centerX: number;
  centerZ: number;
} {
  if (polygon.length === 0) {
    return {
      minX: -2.5,
      maxX: 2.5,
      minZ: -2.5,
      maxZ: 2.5,
      width: 5,
      depth: 5,
      centerX: 0,
      centerZ: 0,
    };
  }
  let minX = Infinity;
  let maxX = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;
  for (const [x, z] of polygon) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }
  return {
    minX,
    maxX,
    minZ,
    maxZ,
    width: Math.max(0.5, maxX - minX),
    depth: Math.max(0.5, maxZ - minZ),
    centerX: (minX + maxX) * 0.5,
    centerZ: (minZ + maxZ) * 0.5,
  };
}
