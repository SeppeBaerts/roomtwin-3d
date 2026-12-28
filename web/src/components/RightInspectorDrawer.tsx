import { useState } from 'react';
import type {
  LightingAtmosphere,
  MeasurementAnnotation,
  QualityMetrics,
  RenderMode,
  RoomMeasurements,
  UnitSystem,
} from '../types/contracts';
import {
  formatArea,
  formatDelta,
  formatEntityDisplayName,
  formatLength,
  formatUncertainty,
  formatVolume,
} from '../utils/units';
import { CloseIcon, TrashIcon } from './Icons';

interface RightInspectorDrawerProps {
  open: boolean;
  onClose: () => void;
  measurements: RoomMeasurements | null;
  qualityMetrics: QualityMetrics | null | undefined;
  unitSystem: UnitSystem;
  selectedEntity: string | null;
  onSelectEntity: (nodeName: string) => void;
  renderMode: RenderMode;
  onRenderModeChange: (mode: RenderMode) => void;
  lighting: LightingAtmosphere;
  onLightingChange: (preset: LightingAtmosphere) => void;
  exposure: number;
  onExposureChange: (exposure: number) => void;
  ceilingCutaway: boolean;
  onCeilingCutawayChange: (enabled: boolean) => void;
  showWallLabels: boolean;
  onShowWallLabelsChange: (show: boolean) => void;
  measureActive: boolean;
  onToggleMeasure: () => void;
  snapToCorners: boolean;
  onSnapToCornersChange: (enabled: boolean) => void;
  hasPendingPoint: boolean;
  onCancelPending: () => void;
  annotations: MeasurementAnnotation[];
  onDeleteAnnotation: (id: string) => void;
  onClearAnnotations: () => void;
  onOpenScaleCalibration: () => void;
}

const RENDER_MODES: Array<{ id: RenderMode; label: string }> = [
  { id: 'pbr', label: 'PBR' },
  { id: 'pointcloud', label: 'Point Cloud' },
  { id: 'depth', label: 'Depth' },
  { id: 'clay', label: 'Clay' },
  { id: 'wireframe', label: 'Wireframe' },
];

const LIGHTING_PRESETS: Array<{ id: LightingAtmosphere; label: string; meta: string }> = [
  { id: 'daylight', label: 'Daylight', meta: '5600K' },
  { id: 'golden_hour', label: 'Golden Hour', meta: '3400K' },
  { id: 'evening_warm', label: 'Evening', meta: '2700K' },
  { id: 'studio_neutral', label: 'Studio', meta: '5000K' },
];

export function RightInspectorDrawer({
  open,
  onClose,
  measurements,
  qualityMetrics,
  unitSystem,
  selectedEntity,
  onSelectEntity,
  renderMode,
  onRenderModeChange,
  lighting,
  onLightingChange,
  exposure,
  onExposureChange,
  ceilingCutaway,
  onCeilingCutawayChange,
  showWallLabels,
  onShowWallLabelsChange,
  measureActive,
  onToggleMeasure,
  snapToCorners,
  onSnapToCornersChange,
  hasPendingPoint,
  onCancelPending,
  annotations,
  onDeleteAnnotation,
  onClearAnnotations,
  onOpenScaleCalibration,
}: RightInspectorDrawerProps) {
  const [tab, setTab] = useState<'geometry' | 'measure' | 'visuals'>('geometry');

  if (!open) return null;

  const summary = measurements?.summary ?? null;
  const accuracy = measurements?.accuracy_estimate ?? null;

  return (
    <aside className="studio-drawer studio-drawer-right" aria-label="Measurements and inspector">
      <div className="drawer-header">
        <span className="drawer-title">Inspector</span>
        <button
          type="button"
          className="icon-btn icon-btn-sm"
          onClick={onClose}
          aria-label="Close inspector drawer"
        >
          <CloseIcon width={14} height={14} />
        </button>
      </div>

      {summary && accuracy ? (
        <section className="panel-section metrics-grid-section" aria-label="Room metrics summary">
          <div className="metrics-grid">
            <div className="metric-cell">
              <span className="metric-label">Floor Area</span>
              <span className="metric-value">{formatArea(summary.floor_area_m2, unitSystem)}</span>
            </div>
            <div className="metric-cell">
              <span className="metric-label">Ceiling Height</span>
              <span className="metric-value">
                {formatLength(summary.ceiling_height_m, unitSystem)}
              </span>
            </div>
            <div className="metric-cell">
              <span className="metric-label">Volume</span>
              <span className="metric-value">{formatVolume(summary.volume_m3, unitSystem)}</span>
            </div>
            <div className="metric-cell">
              <span className="metric-label">Perimeter</span>
              <span className="metric-value">{formatLength(summary.perimeter_m, unitSystem)}</span>
            </div>
            <div className="metric-cell">
              <span className="metric-label">Walls</span>
              <span className="metric-value">{summary.wall_count}</span>
            </div>
            <div className="metric-cell">
              <span className="metric-label">Accuracy Bound</span>
              <span
                className={`metric-value ${
                  accuracy.confidence_level === 'uncalibrated' ? 'is-amber' : ''
                }`}
              >
                {formatUncertainty(accuracy.wall_error_bound_cm, unitSystem)}
              </span>
            </div>
          </div>
        </section>
      ) : (
        <section className="panel-section metrics-grid-section">
          <p className="muted-copy">Reconstruct or select a room to inspect metric geometry.</p>
        </section>
      )}

      <div className="drawer-tabs" role="tablist" aria-label="Inspector sections">
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'geometry'}
          className={`drawer-tab ${tab === 'geometry' ? 'is-active' : ''}`}
          onClick={() => setTab('geometry')}
        >
          Structure
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'measure'}
          className={`drawer-tab ${tab === 'measure' ? 'is-active' : ''}`}
          onClick={() => setTab('measure')}
        >
          Measure ({annotations.length})
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'visuals'}
          className={`drawer-tab ${tab === 'visuals' ? 'is-active' : ''}`}
          onClick={() => setTab('visuals')}
        >
          Lighting
        </button>
      </div>

      <div className="drawer-scroll">
        {tab === 'geometry' ? (
          measurements ? (
            <>
              <section className="panel-section" aria-label="Walls table">
                <div className="section-row-between">
                  <span className="section-label">Walls ({measurements.walls.length})</span>
                  <span className="mono-muted">
                    Net {formatArea(measurements.summary.net_wall_area_m2, unitSystem)}
                  </span>
                </div>
                <table className="inspector-table">
                  <thead>
                    <tr>
                      <th>ID</th>
                      <th className="num">Length</th>
                      <th className="num">Area</th>
                    </tr>
                  </thead>
                  <tbody>
                    {measurements.walls.map((wall) => (
                      <tr
                        key={wall.wall_id}
                        tabIndex={0}
                        className={selectedEntity === wall.mesh_node_name ? 'is-selected' : ''}
                        onClick={() => onSelectEntity(wall.mesh_node_name)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' || e.key === ' ') {
                            e.preventDefault();
                            onSelectEntity(wall.mesh_node_name);
                          }
                        }}
                      >
                        <td title={wall.label ?? wall.wall_id}>
                          {wall.label ?? formatEntityDisplayName(wall.wall_id)}
                        </td>
                        <td className="num">{formatLength(wall.length_m, unitSystem)}</td>
                        <td className="num">{formatArea(wall.area_m2, unitSystem)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </section>

              <section className="panel-section" aria-label="Openings table">
                <span className="section-label">Openings ({measurements.openings.length})</span>
                {measurements.openings.length === 0 ? (
                  <p className="muted-copy">No openings detected.</p>
                ) : (
                  <table className="inspector-table">
                    <thead>
                      <tr>
                        <th>Element</th>
                        <th className="num">W x H</th>
                        <th className="num">Sill</th>
                      </tr>
                    </thead>
                    <tbody>
                      {measurements.openings.map((op) => (
                        <tr
                          key={op.opening_id}
                          tabIndex={0}
                          className={selectedEntity === op.mesh_node_name ? 'is-selected' : ''}
                          onClick={() => onSelectEntity(op.mesh_node_name)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' || e.key === ' ') {
                              e.preventDefault();
                              onSelectEntity(op.mesh_node_name);
                            }
                          }}
                        >
                          <td>{formatEntityDisplayName(op.opening_id)}</td>
                          <td className="num">
                            {formatLength(op.width_m, unitSystem, 2)} x{' '}
                            {formatLength(op.height_m, unitSystem, 2)}
                          </td>
                          <td className="num">{formatLength(op.sill_height_m, unitSystem, 2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </section>

              <section className="panel-section" aria-label="Furniture table">
                <span className="section-label">Furniture ({measurements.furniture.length})</span>
                {measurements.furniture.length === 0 ? (
                  <p className="muted-copy">No furniture clusters detected.</p>
                ) : (
                  <table className="inspector-table">
                    <thead>
                      <tr>
                        <th>Item</th>
                        <th className="num">W x D</th>
                        <th className="num">Conf</th>
                      </tr>
                    </thead>
                    <tbody>
                      {measurements.furniture.map((item) => (
                        <tr
                          key={item.object_id}
                          tabIndex={0}
                          className={selectedEntity === item.mesh_node_name ? 'is-selected' : ''}
                          onClick={() => onSelectEntity(item.mesh_node_name)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' || e.key === ' ') {
                              e.preventDefault();
                              onSelectEntity(item.mesh_node_name);
                            }
                          }}
                        >
                          <td title={item.label}>{item.label}</td>
                          <td className="num">
                            {formatLength(item.dimensions_xyz[0], unitSystem, 2)} x{' '}
                            {formatLength(item.dimensions_xyz[2], unitSystem, 2)}
                          </td>
                          <td className="num">{Math.round(item.confidence * 100)}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </section>
            </>
          ) : (
            <section className="panel-section">
              <p className="muted-copy">No structural elements loaded yet.</p>
            </section>
          )
        ) : null}

        {tab === 'measure' ? (
          <section className="panel-section" aria-label="Laser tape measure">
            <div className="action-row">
              <button
                type="button"
                className={`${measureActive ? 'btn-primary' : 'btn-secondary'} full-width`}
                disabled={!measurements}
                onClick={onToggleMeasure}
                aria-pressed={measureActive}
              >
                {measureActive ? 'Laser Measure Active' : 'Start Laser Measure'}
              </button>
              {hasPendingPoint ? (
                <button type="button" className="btn-secondary btn-sm" onClick={onCancelPending}>
                  Cancel
                </button>
              ) : null}
            </div>

            <label className="toggle-row">
              <span>Snap to corners and openings</span>
              <input
                type="checkbox"
                checked={snapToCorners}
                onChange={(e) => onSnapToCornersChange(e.target.checked)}
              />
            </label>

            {measureActive ? (
              <p className="hint-copy">
                {hasPendingPoint
                  ? 'Click Point B in the 3D scene to finalize measurement. Press Esc to cancel.'
                  : 'Hover surfaces to preview magnetic snap reticle, then click Point A.'}
              </p>
            ) : null}

            <button
              type="button"
              className="btn-secondary btn-sm full-width"
              disabled={!measurements}
              onClick={onOpenScaleCalibration}
            >
              Calibrate Scale
            </button>

            <div className="section-row-between divider-top">
              <span className="section-label">Measurements ({annotations.length})</span>
              {annotations.length > 0 ? (
                <button type="button" className="text-btn" onClick={onClearAnnotations}>
                  Clear All
                </button>
              ) : null}
            </div>

            {annotations.length === 0 ? (
              <p className="muted-copy">No placed laser measurements yet.</p>
            ) : (
              <div className="annotation-list">
                {annotations.map((ann) => (
                  <div key={ann.annotation_id} className="annotation-row">
                    <div className="section-row-between">
                      <span className="annotation-label" title={ann.label}>
                        {ann.label}
                      </span>
                      <button
                        type="button"
                        className="icon-btn icon-btn-sm"
                        aria-label={`Delete measurement ${ann.label}`}
                        onClick={() => onDeleteAnnotation(ann.annotation_id)}
                      >
                        <TrashIcon width={13} height={13} />
                      </button>
                    </div>
                    <div className="section-row-between">
                      <span className="mono-amber">{formatLength(ann.distance_m, unitSystem)}</span>
                      <span className="mono-muted">
                        {formatUncertainty(ann.accuracy_bound_cm, unitSystem)}
                      </span>
                    </div>
                    <div className="mono-muted annotation-delta">
                      {formatDelta(ann.delta_xyz, unitSystem)}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>
        ) : null}

        {tab === 'visuals' ? (
          <>
            <section className="panel-section" aria-label="Render mode">
              <span className="section-label">Render Mode</span>
              <div className="pill-grid">
                {RENDER_MODES.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    aria-pressed={renderMode === m.id}
                    className={`pill-btn ${renderMode === m.id ? 'is-active' : ''}`}
                    onClick={() => onRenderModeChange(m.id)}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
            </section>

            <section className="panel-section" aria-label="Lighting atmosphere">
              <span className="section-label">Lighting Atmosphere</span>
              <div className="atmosphere-grid">
                {LIGHTING_PRESETS.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    aria-pressed={lighting === p.id}
                    className={`atmosphere-btn ${lighting === p.id ? 'is-active' : ''}`}
                    onClick={() => onLightingChange(p.id)}
                  >
                    <span>{p.label}</span>
                    <span className="mono-muted">{p.meta}</span>
                  </button>
                ))}
              </div>

              <label className="slider-row">
                <div className="section-row-between">
                  <span>Exposure</span>
                  <span className="mono-value">{exposure.toFixed(2)} EV</span>
                </div>
                <input
                  type="range"
                  min={0.6}
                  max={1.8}
                  step={0.02}
                  value={exposure}
                  onChange={(e) => onExposureChange(Number(e.target.value))}
                />
              </label>

              <label className="toggle-row">
                <span>Dollhouse ceiling cutaway</span>
                <input
                  type="checkbox"
                  checked={ceilingCutaway}
                  onChange={(e) => onCeilingCutawayChange(e.target.checked)}
                />
              </label>

              <label className="toggle-row">
                <span>Auto wall length labels</span>
                <input
                  type="checkbox"
                  checked={showWallLabels}
                  onChange={(e) => onShowWallLabelsChange(e.target.checked)}
                />
              </label>
            </section>

            {qualityMetrics ? (
              <section className="panel-section" aria-label="Geometry quality metrics">
                <span className="section-label">Reconstruction Quality</span>
                <div className="kv-list">
                  <div className="kv-row">
                    <span>Fused Points</span>
                    <span className="mono-value">
                      {(qualityMetrics.fused_point_count ?? 0).toLocaleString('en-US')}
                    </span>
                  </div>
                  <div className="kv-row">
                    <span>Mesh Vertices</span>
                    <span className="mono-value">
                      {(qualityMetrics.mesh_vertex_count ?? 0).toLocaleString('en-US')}
                    </span>
                  </div>
                  <div className="kv-row">
                    <span>Triangles</span>
                    <span className="mono-value">
                      {(qualityMetrics.mesh_triangle_count ?? 0).toLocaleString('en-US')}
                    </span>
                  </div>
                  <div className="kv-row">
                    <span>Plane Residual</span>
                    <span className="mono-value">
                      {qualityMetrics.mean_plane_residual_cm !== undefined
                        ? `${qualityMetrics.mean_plane_residual_cm.toFixed(2)} cm`
                        : '--'}
                    </span>
                  </div>
                  <div className="kv-row">
                    <span>Texture Coverage</span>
                    <span className="mono-value">
                      {qualityMetrics.texture_coverage_pct !== undefined
                        ? `${qualityMetrics.texture_coverage_pct.toFixed(1)}%`
                        : '--'}
                    </span>
                  </div>
                  <div className="kv-row">
                    <span>PBR Maps</span>
                    <span className="mono-value">
                      {qualityMetrics.pbr_maps_generated ? 'Synthesized' : 'Standard'}
                    </span>
                  </div>
                </div>
              </section>
            ) : null}
          </>
        ) : null}
      </div>
    </aside>
  );
}
