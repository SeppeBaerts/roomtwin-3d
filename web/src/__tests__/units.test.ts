import { describe, expect, it } from 'vitest';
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
});
