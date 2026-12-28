/**
 * Pure TypeScript deterministic QR Code generator (ISO/IEC 18004, Byte mode, EC Level L).
 * Zero external dependencies and zero network calls.
 * Supports payloads up to 271 UTF-8 bytes (Versions 1 through 10).
 */

export interface QrMatrix {
  version: number;
  size: number;
  modules: boolean[][];
  pathD: string;
}

interface VersionSpec {
  version: number;
  totalCodewords: number;
  ecCodewordsPerBlock: number;
  group1Blocks: number;
  group1DataCodewords: number;
  group2Blocks: number;
  group2DataCodewords: number;
  alignmentCenters: number[];
}

// EC Level L capacity table for Versions 1..10 (ISO/IEC 18004 Table 9)
const VERSION_SPECS: VersionSpec[] = [
  { version: 1, totalCodewords: 26, ecCodewordsPerBlock: 7, group1Blocks: 1, group1DataCodewords: 19, group2Blocks: 0, group2DataCodewords: 0, alignmentCenters: [] },
  { version: 2, totalCodewords: 44, ecCodewordsPerBlock: 10, group1Blocks: 1, group1DataCodewords: 34, group2Blocks: 0, group2DataCodewords: 0, alignmentCenters: [6, 18] },
  { version: 3, totalCodewords: 70, ecCodewordsPerBlock: 15, group1Blocks: 1, group1DataCodewords: 55, group2Blocks: 0, group2DataCodewords: 0, alignmentCenters: [6, 22] },
  { version: 4, totalCodewords: 100, ecCodewordsPerBlock: 20, group1Blocks: 1, group1DataCodewords: 80, group2Blocks: 0, group2DataCodewords: 0, alignmentCenters: [6, 26] },
  { version: 5, totalCodewords: 134, ecCodewordsPerBlock: 26, group1Blocks: 1, group1DataCodewords: 108, group2Blocks: 0, group2DataCodewords: 0, alignmentCenters: [6, 30] },
  { version: 6, totalCodewords: 172, ecCodewordsPerBlock: 18, group1Blocks: 2, group1DataCodewords: 68, group2Blocks: 0, group2DataCodewords: 0, alignmentCenters: [6, 34] },
  { version: 7, totalCodewords: 196, ecCodewordsPerBlock: 20, group1Blocks: 2, group1DataCodewords: 78, group2Blocks: 0, group2DataCodewords: 0, alignmentCenters: [6, 22, 38] },
  { version: 8, totalCodewords: 242, ecCodewordsPerBlock: 24, group1Blocks: 2, group1DataCodewords: 97, group2Blocks: 0, group2DataCodewords: 0, alignmentCenters: [6, 24, 42] },
  { version: 9, totalCodewords: 292, ecCodewordsPerBlock: 30, group1Blocks: 2, group1DataCodewords: 116, group2Blocks: 0, group2DataCodewords: 0, alignmentCenters: [6, 26, 46] },
  { version: 10, totalCodewords: 346, ecCodewordsPerBlock: 18, group1Blocks: 2, group1DataCodewords: 68, group2Blocks: 2, group2DataCodewords: 69, alignmentCenters: [6, 28, 50] },
];

// Precomputed GF(256) log/exp tables with primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11d)
const GF_EXP = new Uint8Array(512);
const GF_LOG = new Uint8Array(256);
(() => {
  let x = 1;
  for (let i = 0; i < 255; i++) {
    GF_EXP[i] = x;
    GF_LOG[x] = i;
    x <<= 1;
    if (x & 0x100) x ^= 0x11d;
  }
  for (let i = 255; i < 512; i++) {
    GF_EXP[i] = GF_EXP[i - 255];
  }
})();

function gfMul(a: number, b: number): number {
  if (a === 0 || b === 0) return 0;
  return GF_EXP[GF_LOG[a] + GF_LOG[b]];
}

function rsGeneratorPoly(degree: number): Uint8Array {
  let poly = new Uint8Array([1]);
  for (let i = 0; i < degree; i++) {
    const next = new Uint8Array(poly.length + 1);
    const root = GF_EXP[i];
    for (let j = 0; j < poly.length; j++) {
      next[j] ^= poly[j];
      next[j + 1] ^= gfMul(poly[j], root);
    }
    poly = next;
  }
  return poly;
}

function rsComputeEc(data: Uint8Array, ecLen: number): Uint8Array {
  const gen = rsGeneratorPoly(ecLen);
  const rem = new Uint8Array(data.length + ecLen);
  rem.set(data, 0);
  for (let i = 0; i < data.length; i++) {
    const coef = rem[i];
    if (coef !== 0) {
      for (let j = 0; j < gen.length; j++) {
        rem[i + j] ^= gfMul(gen[j], coef);
      }
    }
  }
  return rem.slice(data.length);
}

function utf8Bytes(text: string): Uint8Array {
  if (typeof TextEncoder !== 'undefined') {
    return new TextEncoder().encode(text);
  }
  const out: number[] = [];
  for (let i = 0; i < text.length; i++) {
    let code = text.charCodeAt(i);
    if (code < 0x80) {
      out.push(code);
    } else if (code < 0x800) {
      out.push(0xc0 | (code >> 6), 0x80 | (code & 0x3f));
    } else {
      out.push(0xe0 | (code >> 12), 0x80 | ((code >> 6) & 0x3f), 0x80 | (code & 0x3f));
    }
  }
  return new Uint8Array(out);
}

function pickVersionSpec(byteLength: number): VersionSpec {
  for (const spec of VERSION_SPECS) {
    const countBits = spec.version <= 9 ? 8 : 16;
    const dataCodewords =
      spec.group1Blocks * spec.group1DataCodewords +
      spec.group2Blocks * spec.group2DataCodewords;
    const usableBytes = Math.floor((dataCodewords * 8 - 4 - countBits) / 8);
    if (byteLength <= usableBytes) {
      return spec;
    }
  }
  // Truncation safeguard handled by caller; fall back to largest supported version
  return VERSION_SPECS[VERSION_SPECS.length - 1];
}

function encodeDataCodewords(bytes: Uint8Array, spec: VersionSpec): Uint8Array {
  const totalData =
    spec.group1Blocks * spec.group1DataCodewords +
    spec.group2Blocks * spec.group2DataCodewords;
  const countBits = spec.version <= 9 ? 8 : 16;
  const maxBytes = Math.floor((totalData * 8 - 4 - countBits) / 8);
  const payload = bytes.length > maxBytes ? bytes.slice(0, maxBytes) : bytes;

  const bits: number[] = [];
  const pushBits = (value: number, len: number) => {
    for (let i = len - 1; i >= 0; i--) {
      bits.push((value >>> i) & 1);
    }
  };

  // Byte mode indicator (0100) + character count + payload bytes
  pushBits(0b0100, 4);
  pushBits(payload.length, countBits);
  for (let i = 0; i < payload.length; i++) {
    pushBits(payload[i], 8);
  }

  // Terminator (up to 4 zero bits)
  const maxBits = totalData * 8;
  const termLen = Math.min(4, maxBits - bits.length);
  for (let i = 0; i < termLen; i++) bits.push(0);

  // Byte align
  while (bits.length % 8 !== 0) bits.push(0);

  // Pad codewords (0xEC, 0x11 alternating)
  const codewords = new Uint8Array(totalData);
  let idx = 0;
  for (let i = 0; i < bits.length; i += 8) {
    let b = 0;
    for (let j = 0; j < 8; j++) {
      b = (b << 1) | bits[i + j];
    }
    codewords[idx++] = b;
  }
  let padToggle = 0;
  while (idx < totalData) {
    codewords[idx++] = padToggle === 0 ? 0xec : 0x11;
    padToggle ^= 1;
  }

  return codewords;
}

function buildFinalCodewords(data: Uint8Array, spec: VersionSpec): Uint8Array {
  const dataBlocks: Uint8Array[] = [];
  const ecBlocks: Uint8Array[] = [];
  let offset = 0;

  for (let i = 0; i < spec.group1Blocks; i++) {
    const block = data.slice(offset, offset + spec.group1DataCodewords);
    offset += spec.group1DataCodewords;
    dataBlocks.push(block);
    ecBlocks.push(rsComputeEc(block, spec.ecCodewordsPerBlock));
  }
  for (let i = 0; i < spec.group2Blocks; i++) {
    const block = data.slice(offset, offset + spec.group2DataCodewords);
    offset += spec.group2DataCodewords;
    dataBlocks.push(block);
    ecBlocks.push(rsComputeEc(block, spec.ecCodewordsPerBlock));
  }

  const out: number[] = [];
  const maxDataLen = Math.max(spec.group1DataCodewords, spec.group2DataCodewords);
  for (let i = 0; i < maxDataLen; i++) {
    for (const block of dataBlocks) {
      if (i < block.length) out.push(block[i]);
    }
  }
  for (let i = 0; i < spec.ecCodewordsPerBlock; i++) {
    for (const ec of ecBlocks) {
      if (i < ec.length) out.push(ec[i]);
    }
  }
  return new Uint8Array(out);
}

function placeFinder(modules: boolean[][], reserved: boolean[][], row: number, col: number): void {
  const size = modules.length;
  for (let r = -1; r <= 7; r++) {
    for (let c = -1; c <= 7; c++) {
      const rr = row + r;
      const cc = col + c;
      if (rr < 0 || rr >= size || cc < 0 || cc >= size) continue;
      reserved[rr][cc] = true;
      const isSeparator = r === -1 || r === 7 || c === -1 || c === 7;
      if (isSeparator) {
        modules[rr][cc] = false;
      } else {
        const outer = r === 0 || r === 6 || c === 0 || c === 6;
        const inner = r >= 2 && r <= 4 && c >= 2 && c <= 4;
        modules[rr][cc] = outer || inner;
      }
    }
  }
}

function placeAlignment(modules: boolean[][], reserved: boolean[][], cr: number, cc: number): void {
  for (let r = -2; r <= 2; r++) {
    for (let c = -2; c <= 2; c++) {
      const rr = cr + r;
      const cc2 = cc + c;
      if (reserved[rr][cc2]) return;
    }
  }
  for (let r = -2; r <= 2; r++) {
    for (let c = -2; c <= 2; c++) {
      const rr = cr + r;
      const cc2 = cc + c;
      reserved[rr][cc2] = true;
      const dist = Math.max(Math.abs(r), Math.abs(c));
      modules[rr][cc2] = dist === 0 || dist === 2;
    }
  }
}

function computeBch(value: number, poly: number, dataBits: number, totalBits: number): number {
  const shift = totalBits - dataBits;
  let rem = value << shift;
  for (let i = totalBits - 1; i >= shift; i--) {
    if ((rem >>> i) & 1) {
      rem ^= poly << (i - shift);
    }
  }
  return (value << shift) | rem;
}

function computeFormatBits(maskId: number): number {
  // EC Level L indicator = 01
  const data = (0b01 << 3) | (maskId & 0b111);
  return computeBch(data, 0b10100110111, 5, 15) ^ 0b101010000010010;
}

function computeVersionBits(version: number): number {
  return computeBch(version, 0b1111100100101, 6, 18);
}

function applyFormatAndVersion(
  modules: boolean[][],
  version: number,
  maskId: number,
): void {
  const size = modules.length;
  const format = computeFormatBits(maskId);

  for (let i = 0; i < 15; i++) {
    const bit = ((format >>> i) & 1) === 1;
    // Vertical copy (top-left, bottom-left)
    if (i < 6) modules[i][8] = bit;
    else if (i < 8) modules[i + 1][8] = bit;
    else modules[size - 15 + i][8] = bit;

    // Horizontal copy (top-right, top-left)
    if (i < 8) modules[8][size - i - 1] = bit;
    else if (i < 9) modules[8][15 - i] = bit;
    else modules[8][15 - i - 1] = bit;
  }

  // Dark module
  modules[size - 8][8] = true;

  if (version >= 7) {
    const vBits = computeVersionBits(version);
    for (let i = 0; i < 18; i++) {
      const bit = ((vBits >>> i) & 1) === 1;
      const r = Math.floor(i / 3);
      const c = size - 11 + (i % 3);
      modules[r][c] = bit;
      modules[c][r] = bit;
    }
  }
}

function maskBit(maskId: number, r: number, c: number): boolean {
  switch (maskId) {
    case 0: return (r + c) % 2 === 0;
    case 1: return r % 2 === 0;
    case 2: return c % 3 === 0;
    case 3: return (r + c) % 3 === 0;
    case 4: return (Math.floor(r / 2) + Math.floor(c / 3)) % 2 === 0;
    case 5: return ((r * c) % 2) + ((r * c) % 3) === 0;
    case 6: return (((r * c) % 2) + ((r * c) % 3)) % 2 === 0;
    case 7:
    default:
      return (((r + c) % 2) + ((r * c) % 3)) % 2 === 0;
  }
}

function penaltyScore(modules: boolean[][]): number {
  const n = modules.length;
  let score = 0;

  // Rule 1: runs of 5+ same-color modules in rows & cols
  for (let r = 0; r < n; r++) {
    let run = 1;
    for (let c = 1; c < n; c++) {
      if (modules[r][c] === modules[r][c - 1]) {
        run++;
      } else {
        if (run >= 5) score += 3 + (run - 5);
        run = 1;
      }
    }
    if (run >= 5) score += 3 + (run - 5);
  }
  for (let c = 0; c < n; c++) {
    let run = 1;
    for (let r = 1; r < n; r++) {
      if (modules[r][c] === modules[r - 1][c]) {
        run++;
      } else {
        if (run >= 5) score += 3 + (run - 5);
        run = 1;
      }
    }
    if (run >= 5) score += 3 + (run - 5);
  }

  // Rule 2: 2x2 blocks of same color
  for (let r = 0; r < n - 1; r++) {
    for (let c = 0; c < n - 1; c++) {
      const v = modules[r][c];
      if (v === modules[r][c + 1] && v === modules[r + 1][c] && v === modules[r + 1][c + 1]) {
        score += 3;
      }
    }
  }

  // Rule 4: dark module balance
  let dark = 0;
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      if (modules[r][c]) dark++;
    }
  }
  const pct = (dark * 100) / (n * n);
  score += Math.floor(Math.abs(pct - 50) / 5) * 10;

  return score;
}

function buildSvgPath(modules: boolean[][]): string {
  const n = modules.length;
  const parts: string[] = [];
  for (let r = 0; r < n; r++) {
    let c = 0;
    while (c < n) {
      if (!modules[r][c]) {
        c++;
        continue;
      }
      const start = c;
      while (c < n && modules[r][c]) c++;
      const runLen = c - start;
      parts.push(`M${start},${r}h${runLen}v1h-${runLen}z`);
    }
  }
  return parts.join('');
}

/**
 * Encodes an arbitrary text/URL string into a deterministic QR code matrix and SVG path.
 */
export function generateQrCode(text: string): QrMatrix {
  const safeText = text || 'https://roomtwin.local/';
  const bytes = utf8Bytes(safeText);
  const spec = pickVersionSpec(bytes.length);
  const size = 17 + spec.version * 4;

  const dataCw = encodeDataCodewords(bytes, spec);
  const finalCw = buildFinalCodewords(dataCw, spec);

  const baseModules: boolean[][] = Array.from({ length: size }, () => Array(size).fill(false));
  const reserved: boolean[][] = Array.from({ length: size }, () => Array(size).fill(false));

  // Finder patterns & separators
  placeFinder(baseModules, reserved, 0, 0);
  placeFinder(baseModules, reserved, 0, size - 7);
  placeFinder(baseModules, reserved, size - 7, 0);

  // Alignment patterns
  const centers = spec.alignmentCenters;
  for (const cr of centers) {
    for (const cc of centers) {
      placeAlignment(baseModules, reserved, cr, cc);
    }
  }

  // Timing patterns
  for (let i = 8; i < size - 8; i++) {
    const bit = i % 2 === 0;
    if (!reserved[6][i]) {
      baseModules[6][i] = bit;
      reserved[6][i] = true;
    }
    if (!reserved[i][6]) {
      baseModules[i][6] = bit;
      reserved[i][6] = true;
    }
  }

  // Reserve format info + dark module
  for (let i = 0; i < 9; i++) {
    reserved[8][i] = true;
    reserved[i][8] = true;
  }
  for (let i = 0; i < 8; i++) {
    reserved[8][size - 1 - i] = true;
    reserved[size - 1 - i][8] = true;
  }
  baseModules[size - 8][8] = true;
  reserved[size - 8][8] = true;

  // Reserve version info for V7+
  if (spec.version >= 7) {
    for (let i = 0; i < 6; i++) {
      for (let j = 0; j < 3; j++) {
        reserved[i][size - 11 + j] = true;
        reserved[size - 11 + j][i] = true;
      }
    }
  }

  // Zig-zag data placement
  const dataBits: boolean[] = [];
  for (let i = 0; i < finalCw.length; i++) {
    for (let b = 7; b >= 0; b--) {
      dataBits.push(((finalCw[i] >>> b) & 1) === 1);
    }
  }

  let bitIdx = 0;
  let upward = true;
  for (let col = size - 1; col > 0; col -= 2) {
    if (col === 6) col -= 1;
    for (let step = 0; step < size; step++) {
      const r = upward ? size - 1 - step : step;
      for (let offset = 0; offset < 2; offset++) {
        const c = col - offset;
        if (!reserved[r][c]) {
          baseModules[r][c] = bitIdx < dataBits.length ? dataBits[bitIdx] : false;
          bitIdx++;
        }
      }
    }
    upward = !upward;
  }

  // Evaluate all 8 standard masks and pick the lowest penalty deterministically
  let bestModules = baseModules;
  let bestMask = 0;
  let bestScore = Infinity;

  for (let maskId = 0; maskId < 8; maskId++) {
    const candidate = baseModules.map((row, r) =>
      row.map((val, c) => (reserved[r][c] ? val : maskBit(maskId, r, c) ? !val : val)),
    );
    applyFormatAndVersion(candidate, spec.version, maskId);
    const sc = penaltyScore(candidate);
    if (sc < bestScore) {
      bestScore = sc;
      bestMask = maskId;
      bestModules = candidate;
    }
  }

  // Ensure exact mask metadata is applied
  void bestMask;
  return {
    version: spec.version,
    size,
    modules: bestModules,
    pathD: buildSvgPath(bestModules),
  };
}
