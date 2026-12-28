import type { QualityMetrics, RoomMeasurements, UnitSystem } from '../types/contracts';
import {
  formatArea,
  formatDelta,
  formatEntityDisplayName,
  formatLength,
  formatUncertainty,
  formatVolume,
  formatWallDisplayName,
} from './units';

function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export interface SpecSheetOptions {
  title: string;
  measurements: RoomMeasurements;
  unitSystem: UnitSystem;
  qualityMetrics?: QualityMetrics | null;
  generatedAtIso?: string;
}

/**
 * Generates a self-contained, print-ready HTML architectural specification sheet
 * with zero external dependencies and zero emojis.
 */
export function buildSpecSheetHtml({
  title,
  measurements,
  unitSystem,
  qualityMetrics,
  generatedAtIso = new Date().toISOString(),
}: SpecSheetOptions): string {
  const { summary, accuracy_estimate: accuracy } = measurements;
  const dateLabel = generatedAtIso.slice(0, 10);
  const scaleStatus =
    measurements.scale_calibrated === false ? 'Approximate (Uncalibrated)' : 'Metric Calibrated';

  const wallRows = measurements.walls
    .map(
      (wall) => `
      <tr>
        <td>${escapeHtml(formatWallDisplayName(wall.label, wall.wall_id))}</td>
        <td class="num">${escapeHtml(formatLength(wall.length_m, unitSystem))}</td>
        <td class="num">${escapeHtml(formatLength(wall.height_m, unitSystem))}</td>
        <td class="num">${escapeHtml(formatArea(wall.area_m2, unitSystem))}</td>
      </tr>`,
    )
    .join('');

  const openingRows =
    measurements.openings.length > 0
      ? measurements.openings
          .map(
            (op) => `
      <tr>
        <td>${escapeHtml(formatEntityDisplayName(op.opening_id))}</td>
        <td>${escapeHtml(op.opening_type.toUpperCase())}</td>
        <td class="num">${escapeHtml(formatLength(op.width_m, unitSystem))} x ${escapeHtml(formatLength(op.height_m, unitSystem))}</td>
        <td class="num">${escapeHtml(formatLength(op.sill_height_m, unitSystem))}</td>
      </tr>`,
          )
          .join('')
      : '<tr><td colspan="4" class="muted">No openings recorded.</td></tr>';

  const furnitureRows =
    measurements.furniture.length > 0
      ? measurements.furniture
          .map(
            (item) => `
      <tr>
        <td>${escapeHtml(item.label)}</td>
        <td>${escapeHtml(item.category)}</td>
        <td class="num">${escapeHtml(formatLength(item.dimensions_xyz[0], unitSystem))} x ${escapeHtml(formatLength(item.dimensions_xyz[2], unitSystem))} x ${escapeHtml(formatLength(item.dimensions_xyz[1], unitSystem))}</td>
        <td class="num">${Math.round(item.confidence * 100)}%</td>
      </tr>`,
          )
          .join('')
      : '<tr><td colspan="4" class="muted">No furniture elements recorded.</td></tr>';

  const annotationRows =
    measurements.annotations.length > 0
      ? measurements.annotations
          .map(
            (ann) => `
      <tr>
        <td>${escapeHtml(ann.label)}</td>
        <td class="num">${escapeHtml(formatLength(ann.distance_m, unitSystem))}</td>
        <td class="num">${escapeHtml(formatDelta(ann.delta_xyz, unitSystem))}</td>
        <td class="num">${escapeHtml(formatUncertainty(ann.accuracy_bound_cm, unitSystem))}</td>
      </tr>`,
          )
          .join('')
      : '';

  const annotationsSection = annotationRows
    ? `
    <section>
      <h2>Laser Tape Measurements (${measurements.annotations.length})</h2>
      <table>
        <thead>
          <tr><th>Span</th><th class="num">Distance</th><th class="num">Deltas</th><th class="num">Tolerance</th></tr>
        </thead>
        <tbody>${annotationRows}</tbody>
      </table>
    </section>`
    : '';

  const qualitySection = qualityMetrics
    ? `
    <section>
      <h2>Reconstruction Quality</h2>
      <div class="meta-grid">
        <div><span class="label">Fused Points</span><strong>${(qualityMetrics.fused_point_count ?? 0).toLocaleString('en-US')}</strong></div>
        <div><span class="label">Mesh Triangles</span><strong>${(qualityMetrics.mesh_triangle_count ?? 0).toLocaleString('en-US')}</strong></div>
        <div><span class="label">Plane Residual</span><strong>${qualityMetrics.mean_plane_residual_cm !== undefined ? `${qualityMetrics.mean_plane_residual_cm.toFixed(2)} cm` : '--'}</strong></div>
        <div><span class="label">Texture Coverage</span><strong>${qualityMetrics.texture_coverage_pct !== undefined ? `${qualityMetrics.texture_coverage_pct.toFixed(1)}%` : '--'}</strong></div>
      </div>
    </section>`
    : '';

  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>${escapeHtml(title)} - RoomTwin 3D Spec Sheet</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #faf9f6; color: #1c1b19; margin: 0; padding: 32px 20px; line-height: 1.45; }
    .sheet { max-width: 820px; margin: 0 auto; background: #ffffff; border: 1px solid #e5e2dc; border-radius: 16px; padding: 32px; }
    header { display: flex; justify-content: space-between; align-items: flex-start; border-bottom: 1px solid #e5e2dc; padding-bottom: 16px; margin-bottom: 24px; gap: 16px; flex-wrap: wrap; }
    h1 { margin: 0 0 4px; font-size: 24px; letter-spacing: -0.02em; }
    .sub { margin: 0; color: #6e6a63; font-size: 13px; }
    .badge { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; padding: 5px 10px; border-radius: 999px; background: #efece6; color: #1c1b19; }
    h2 { font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; color: #6e6a63; margin: 24px 0 10px; }
    .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(135px, 1fr)); gap: 12px; margin-bottom: 8px; }
    .kpi { background: #faf9f6; border: 1px solid #e5e2dc; border-radius: 12px; padding: 12px; }
    .kpi .label, .meta-grid .label { display: block; font-size: 11px; color: #6e6a63; margin-bottom: 2px; }
    .kpi strong { font-family: ui-monospace, SFMono-Regular, monospace; font-size: 18px; }
    .meta-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; background: #faf9f6; border: 1px solid #e5e2dc; border-radius: 12px; padding: 12px; }
    .meta-grid strong { font-family: ui-monospace, SFMono-Regular, monospace; font-size: 13px; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th { text-align: left; font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: #6e6a63; padding: 8px 6px; border-bottom: 1px solid #d4cfc6; }
    td { padding: 8px 6px; border-bottom: 1px solid #e5e2dc; }
    .num { text-align: right; font-family: ui-monospace, SFMono-Regular, monospace; font-variant-numeric: tabular-nums; }
    .muted { color: #78736b; }
    footer { margin-top: 28px; padding-top: 14px; border-top: 1px solid #e5e2dc; font-size: 11px; color: #78736b; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }
    @media print { body { background: #ffffff; padding: 0; } .sheet { border: 0; border-radius: 0; padding: 16px; } }
  </style>
</head>
<body>
  <article class="sheet">
    <header>
      <div>
        <h1>${escapeHtml(title)}</h1>
        <p class="sub">Architectural Room Specification &middot; Units: ${unitSystem === 'metric' ? 'Metric (m)' : 'Imperial (ft)'} &middot; ${escapeHtml(dateLabel)}</p>
      </div>
      <span class="badge">${escapeHtml(scaleStatus)}</span>
    </header>

    <section aria-label="Room Summary">
      <div class="kpi-grid">
        <div class="kpi"><span class="label">Floor Area</span><strong>${escapeHtml(formatArea(summary.floor_area_m2, unitSystem))}</strong></div>
        <div class="kpi"><span class="label">Ceiling Height</span><strong>${escapeHtml(formatLength(summary.ceiling_height_m, unitSystem))}</strong></div>
        <div class="kpi"><span class="label">Volume</span><strong>${escapeHtml(formatVolume(summary.volume_m3, unitSystem))}</strong></div>
        <div class="kpi"><span class="label">Perimeter</span><strong>${escapeHtml(formatLength(summary.perimeter_m, unitSystem))}</strong></div>
        <div class="kpi"><span class="label">Net Wall Area</span><strong>${escapeHtml(formatArea(summary.net_wall_area_m2, unitSystem))}</strong></div>
        <div class="kpi"><span class="label">Accuracy</span><strong>${escapeHtml(formatUncertainty(accuracy.wall_error_bound_cm, unitSystem))}</strong></div>
      </div>
    </section>

    <section>
      <h2>Walls (${measurements.walls.length})</h2>
      <table>
        <thead>
          <tr><th>Wall</th><th class="num">Length</th><th class="num">Height</th><th class="num">Area</th></tr>
        </thead>
        <tbody>${wallRows}</tbody>
      </table>
    </section>

    <section>
      <h2>Openings (${measurements.openings.length})</h2>
      <table>
        <thead>
          <tr><th>Element</th><th>Type</th><th class="num">W x H</th><th class="num">Sill</th></tr>
        </thead>
        <tbody>${openingRows}</tbody>
      </table>
    </section>

    <section>
      <h2>Furniture (${measurements.furniture.length})</h2>
      <table>
        <thead>
          <tr><th>Item</th><th>Category</th><th class="num">W x D x H</th><th class="num">Conf</th></tr>
        </thead>
        <tbody>${furnitureRows}</tbody>
      </table>
    </section>

    ${annotationsSection}
    ${qualitySection}

    <footer>
      <span>Generated by RoomTwin 3D Studio</span>
      <span>Room ID: ${escapeHtml(measurements.room_id)}</span>
    </footer>
  </article>
</body>
</html>
`;
}

export function downloadSpecSheet(options: SpecSheetOptions): void {
  const html = buildSpecSheetHtml(options);
  const blob = new Blob([html], { type: 'text/html;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const slug = options.title
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '') || 'roomtwin-room';
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = `${slug}-spec-sheet.html`;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
