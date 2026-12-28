import { describe, expect, it } from 'vitest';
import type { RoomMeasurements } from '../types/contracts';
import { buildSpecSheetHtml } from '../utils/specSheet';
import {
  formatArea,
  formatDelta,
  formatDurationMs,
  formatLength,
  formatLengthValue,
  formatSensorMode,
  formatStageLabel,
  formatUncertainty,
  formatVolume,
  formatWallDisplayName,
  parseDistanceInputToMeters,
} from '../utils/units';

describe('unit formatting utilities', () => {
  it('formats metric and imperial lengths accurately', () => {
    expect(formatLength(5.4, 'metric')).toBe('5.40 m');
    expect(formatLength(0, 'metric')).toBe('0.00 m');
    expect(formatLength(-1.25, 'metric')).toBe('-1.25 m');
    expect(formatLength(Number.NaN, 'metric')).toBe('-- m');

    expect(formatLength(1.0, 'imperial')).toBe('3 ft 3.4 in');
    expect(formatLength(3.048, 'imperial')).toBe('10 ft 0.0 in');
    expect(formatLength(Number.POSITIVE_INFINITY, 'imperial')).toBe('-- ft');
  });

  it('rounds 11.98 in cleanly up to next whole foot', () => {
    // 11.98 in = 0.304292 m
    expect(formatLength(0.3043, 'imperial')).toBe('1 ft 0.0 in');
  });

  it('formats area, volume, delta, and uncertainty bounds', () => {
    expect(formatArea(22.68, 'metric')).toBe('22.68 m\u00b2');
    expect(formatArea(22.68, 'imperial')).toBe('244.1 ft\u00b2');
    expect(formatArea(Number.NaN, 'metric')).toBe('-- m\u00b2');
    expect(formatArea(Number.NaN, 'imperial')).toBe('-- ft\u00b2');

    expect(formatVolume(63.5, 'metric')).toBe('63.50 m\u00b3');
    expect(formatVolume(63.5, 'imperial')).toBe('2,242 ft\u00b3');
    expect(formatVolume(Number.NaN, 'metric')).toBe('-- m\u00b3');
    expect(formatVolume(Number.NaN, 'imperial')).toBe('-- ft\u00b3');

    expect(formatUncertainty(1.5, 'metric')).toBe('+/- 1.5 cm');
    expect(formatUncertainty(2.54, 'imperial')).toBe('+/- 1.00 in');

    expect(formatDelta([5.4, 0, -0.2], 'metric')).toBe('dx 5.40 m / dy 0.00 m / dz -0.20 m');
  });

  it('parses user distance input into meters', () => {
    expect(parseDistanceInputToMeters('5.40', 'metric')).toBeCloseTo(5.4, 4);
    expect(parseDistanceInputToMeters('10', 'imperial')).toBeCloseTo(3.048, 3);
    expect(parseDistanceInputToMeters('', 'metric')).toBeNull();
    expect(parseDistanceInputToMeters('-2', 'metric')).toBeNull();
    expect(parseDistanceInputToMeters('abc', 'imperial')).toBeNull();
    expect(formatLengthValue(2, 'imperial')).toBeCloseTo(6.56168, 4);
  });

  it('formats durations, sensor modes, and pipeline stages', () => {
    expect(formatDurationMs(180)).toBe('180 ms');
    expect(formatDurationMs(2840)).toBe('2.84 s');
    expect(formatDurationMs(null)).toBe('--');
    expect(formatSensorMode('lidar_rgbd')).toBe('LiDAR RGB-D');
    expect(formatSensorMode('arcore_depth')).toBe('ARCore Depth');
    expect(formatSensorMode('rgb_only')).toBe('RGB Photogrammetry');
    expect(formatStageLabel('synthesizing_pbr')).toBe('Synthesizing PBR');
  });

  it('strips redundant trailing numeric suffixes from wall labels', () => {
    expect(formatWallDisplayName('North Wall 0', 'wall_0')).toBe('North Wall');
    expect(formatWallDisplayName('South Wall 2', 'wall_2')).toBe('South Wall');
    expect(formatWallDisplayName('East Wall', 'wall_1')).toBe('East Wall');
    expect(formatWallDisplayName(undefined, 'wall_3')).toBe('Wall 4');
  });

  it('builds an escaped HTML architectural spec sheet report', () => {
    const sample: RoomMeasurements = {
      schema_version: '1.0.0',
      room_id: 'modern_living_room',
      units: 'meters',
      coordinate_system: 'right_handed_y_up_meters',
      scale_calibrated: true,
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
        wall_count: 1,
        opening_count: 0,
        furniture_count: 1,
        bounding_box_m: {
          min_xyz: [-2.7, 0, -2.1],
          max_xyz: [2.7, 2.8, 2.1],
          width_x: 5.4,
          height_y: 2.8,
          depth_z: 4.2,
        },
      },
      floor_polygon_xz: [[-2.7, -2.1], [2.7, -2.1], [2.7, 2.1], [-2.7, 2.1]],
      walls: [
        {
          wall_id: 'wall_0',
          mesh_node_name: 'wall_0',
          label: 'North Wall 0',
          start_xz: [-2.7, -2.1],
          end_xz: [2.7, -2.1],
          length_m: 5.4,
          height_m: 2.8,
          area_m2: 15.12,
          inward_normal: [0, 0, 1],
        },
      ],
      openings: [],
      furniture: [
        {
          object_id: 'sofa_0',
          label: 'Sofa <script>',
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
    const html = buildSpecSheetHtml({
      title: 'Modern Living Room',
      measurements: sample,
      unitSystem: 'metric',
      generatedAtIso: '2026-12-28T02:00:00Z',
    });
    expect(html).toContain('Modern Living Room');
    expect(html).toContain('22.68 m');
    expect(html).toContain('North Wall');
    expect(html).not.toContain('North Wall 0');
    expect(html).toContain('Sofa &lt;script&gt;');
    expect(html).not.toContain('<script>');
  });
});
