import { describe, expect, it } from 'vitest';
import { generateQrCode } from '../utils/qrCode';

function hasFinderPatternAt(modules: boolean[][], row: number, col: number): boolean {
  for (let r = 0; r < 7; r++) {
    for (let c = 0; c < 7; c++) {
      const outer = r === 0 || r === 6 || c === 0 || c === 6;
      const inner = r >= 2 && r <= 4 && c >= 2 && c <= 4;
      const expected = outer || inner;
      if (modules[row + r][col + c] !== expected) return false;
    }
  }
  return true;
}

describe('pure TypeScript deterministic QR code generator', () => {
  it('generates deterministic matrices with valid finder patterns, timing patterns, and SVG path', () => {
    const url = 'https://roomtwin.example/studio?session=ses_living_01';
    const first = generateQrCode(url);
    const second = generateQrCode(url);

    expect(first.version).toBe(second.version);
    expect(first.size).toBe(17 + first.version * 4);
    expect(first.pathD).toBe(second.pathD);
    expect(first.pathD.startsWith('M')).toBe(true);
    expect(first.pathD.endsWith('z')).toBe(true);

    // Three 7x7 finder patterns
    expect(hasFinderPatternAt(first.modules, 0, 0)).toBe(true);
    expect(hasFinderPatternAt(first.modules, 0, first.size - 7)).toBe(true);
    expect(hasFinderPatternAt(first.modules, first.size - 7, 0)).toBe(true);

    // Timing patterns alternating along row 6 and column 6
    for (let i = 8; i < first.size - 8; i++) {
      expect(first.modules[6][i]).toBe(i % 2 === 0);
      expect(first.modules[i][6]).toBe(i % 2 === 0);
    }

    // Standard dark module
    expect(first.modules[first.size - 8][8]).toBe(true);
  });

  it('scales QR version smoothly for longer room URLs and distinguishes distinct inputs', () => {
    const shortQr = generateQrCode('https://a.co/1');
    const longQr = generateQrCode(
      'https://roomtwin-studio.example.com/rooms/modern_living_room?session=ses_1234567890_abcdef&view=ar&units=metric&rev=4',
    );
    expect(shortQr.version).toBe(1);
    expect(longQr.version).toBeGreaterThan(shortQr.version);
    expect(longQr.size).toBe(17 + longQr.version * 4);
    expect(longQr.pathD).not.toBe(shortQr.pathD);
  });
});
