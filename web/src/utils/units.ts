import type { PipelineStage, SensorMode, UnitSystem, Vec3 } from '../types/contracts';

const METERS_TO_FEET = 3.280839895013123;
const SQM_TO_SQFT = 10.763910416709722;
const CUM_TO_CUFT = 35.31466672148859;
const CM_TO_IN = 0.39370078740157477;

export function formatLength(meters: number, unit: UnitSystem, decimals = 2): string {
  if (!Number.isFinite(meters)) {
    return unit === 'metric' ? '-- m' : '-- ft';
  }
  const abs = Math.abs(meters);
  const sign = meters < 0 ? '-' : '';
  if (unit === 'metric') {
    return `${sign}${abs.toFixed(decimals)} m`;
  }
  const totalInches = abs * 39.37007874015748;
  let feet = Math.floor(totalInches / 12);
  let inches = totalInches - feet * 12;
  if (inches >= 11.95) {
    feet += 1;
    inches = 0;
  }
  return `${sign}${feet} ft ${inches.toFixed(1)} in`;
}

export function formatLengthValue(meters: number, unit: UnitSystem): number {
  if (!Number.isFinite(meters)) return 0;
  return unit === 'metric' ? meters : meters * METERS_TO_FEET;
}

export function parseDistanceInputToMeters(rawValue: string, unit: UnitSystem): number | null {
  const trimmed = rawValue.trim();
  if (!trimmed) return null;
  const parsed = Number(trimmed);
  if (!Number.isFinite(parsed) || parsed <= 0) return null;
  return unit === 'metric' ? parsed : parsed / METERS_TO_FEET;
}

export function formatArea(squareMeters: number, unit: UnitSystem): string {
  if (!Number.isFinite(squareMeters)) {
    return unit === 'metric' ? '-- m\u00b2' : '-- ft\u00b2';
  }
  if (unit === 'metric') {
    return `${squareMeters.toFixed(2)} m\u00b2`;
  }
  return `${(squareMeters * SQM_TO_SQFT).toFixed(1)} ft\u00b2`;
}

export function formatVolume(cubicMeters: number, unit: UnitSystem): string {
  if (!Number.isFinite(cubicMeters)) {
    return unit === 'metric' ? '-- m\u00b3' : '-- ft\u00b3';
  }
  if (unit === 'metric') {
    return `${cubicMeters.toFixed(2)} m\u00b3`;
  }
  const cuft = cubicMeters * CUM_TO_CUFT;
  return `${Math.round(cuft).toLocaleString('en-US')} ft\u00b3`;
}

export function formatUncertainty(cm: number, unit: UnitSystem): string {
  if (!Number.isFinite(cm)) {
    return unit === 'metric' ? '+/- -- cm' : '+/- -- in';
  }
  if (unit === 'metric') {
    return `+/- ${cm.toFixed(1)} cm`;
  }
  return `+/- ${(cm * CM_TO_IN).toFixed(2)} in`;
}

export function formatDelta(delta: Vec3, unit: UnitSystem): string {
  return `dx ${formatLength(delta[0], unit)} / dy ${formatLength(delta[1], unit)} / dz ${formatLength(delta[2], unit)}`;
}

export function formatDurationMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || !Number.isFinite(ms)) return '--';
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}

export function formatSensorMode(mode: SensorMode): string {
  switch (mode) {
    case 'lidar_rgbd':
      return 'LiDAR RGB-D';
    case 'arcore_depth':
      return 'ARCore Depth';
    case 'rgb_only':
      return 'RGB Photogrammetry';
  }
}

export const PIPELINE_STAGES_ORDER: PipelineStage[] = [
  'ingesting',
  'estimating_poses',
  'fusing_geometry',
  'extracting_planes',
  'baking_textures',
  'synthesizing_pbr',
  'exporting_artifacts',
];

export function formatStageLabel(stage: PipelineStage): string {
  switch (stage) {
    case 'queued':
      return 'Queued';
    case 'ingesting':
      return 'Ingesting Frames';
    case 'estimating_poses':
      return 'Estimating Poses';
    case 'fusing_geometry':
      return 'Fusing Geometry';
    case 'extracting_planes':
      return 'Extracting Planes';
    case 'baking_textures':
      return 'Baking Textures';
    case 'synthesizing_pbr':
      return 'Synthesizing PBR';
    case 'exporting_artifacts':
      return 'Exporting Artifacts';
    case 'completed':
      return 'Completed';
    case 'failed':
      return 'Failed';
  }
}

export function formatEntityDisplayName(nodeName: string, fallback?: string): string {
  if (fallback && fallback.trim()) return fallback;
  return nodeName
    .split('_')
    .map((part) => (part.length > 0 ? part[0].toUpperCase() + part.slice(1) : part))
    .join(' ');
}

/**
 * Strips redundant trailing numeric wall index suffixes (e.g. "North Wall 0" -> "North Wall")
 * while keeping non-cardinal identifiers readable (e.g. "wall_0" -> "Wall 1").
 */
export function formatWallDisplayName(label: string | undefined, wallId: string): string {
  const cleanedLabel = label?.trim();
  if (cleanedLabel) {
    const stripped = cleanedLabel.replace(/\s+\d+$/, '').trim();
    if (stripped.length > 0 && /^(north|south|east|west|front|back|left|right|inner|outer|alcove)\b/i.test(stripped)) {
      return stripped;
    }
    if (/wall$/i.test(stripped) && stripped.length > 4) {
      return stripped;
    }
    return cleanedLabel;
  }
  const match = wallId.match(/^wall_(\d+)$/i);
  if (match) {
    return `Wall ${Number(match[1]) + 1}`;
  }
  return formatEntityDisplayName(wallId);
}

