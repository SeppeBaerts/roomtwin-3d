import type { CSSProperties } from 'react';
import { useState } from 'react';
import { resolveArtifactUrl } from '../api/client';
import type {
  CameraMode,
  LightingAtmosphere,
  MeasurementAnnotation,
  QualityMetrics,
  ReconstructionArtifacts,
  RenderMode,
  RoomMeasurements,
  UnitSystem,
} from '../types/contracts';
import { downloadSpecSheet } from '../utils/specSheet';
import {
  formatArea,
  formatDelta,
  formatEntityDisplayName,
  formatLength,
  formatUncertainty,
  formatVolume,
  formatWallDisplayName,
} from '../utils/units';
import { ArHandoffDialog } from './ArHandoffDialog';
import { CloseIcon, TrashIcon } from './Icons';

interface RightInspectorDrawerProps {
  open: boolean;
  onClose: () => void;
  cameraMode?: CameraMode;
  measurements: RoomMeasurements | null;
  artifacts: ReconstructionArtifacts | null | undefined;
  revision?: number | null;
  sessionId?: string | null;
  sessionTitle?: string;
  qualityMetrics: QualityMetrics | null | undefined;
  unitSystem: UnitSystem;
  onUnitSystemChange: (unit: UnitSystem) => void;
  selectedEntity: string | null;
  onSelectEntity: (nodeName: string) => void;
  renderMode: RenderMode;
  onRenderModeChange: (mode: RenderMode) => void;
  lighting: LightingAtmosphere;
  onLightingChange: (preset: LightingAtmosphere) => void;
  exposure: number;
  onExposureChange: (exposure: number) => void;
  fovDeg?: number;
  onFovDegChange?: (fovDeg: number) => void;
  gyroSupported?: boolean;
  gyroEnabled?: boolean;
  gyroNotice?: string | null;
  onToggleGyro?: () => void;
  onSaveSnapshot?: () => void;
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

const LIGHTING_PRESETS: Array<{ id: LightingAtmosphere; label: string }> = [
  { id: 'daylight', label: 'Daylight' },
  { id: 'golden_hour', label: 'Golden Hour' },
  { id: 'evening_warm', label: 'Evening' },
  { id: 'studio_neutral', label: 'Studio' },
];

function buildAndroidSceneViewerUrl(glbUrl: string, title: string): string {
  const origin = typeof window !== 'undefined' ? window.location.origin : 'https://roomtwin.local';
  const absolute = /^https?:\/\//i.test(glbUrl) ? glbUrl : `${origin}${glbUrl.startsWith('/') ? '' : '/'}${glbUrl}`;
  const encodedFile = encodeURIComponent(absolute);
  const encodedTitle = encodeURIComponent(title || 'RoomTwin 3D');
  return `https://arvr.google.com/scene-viewer/1.0?file=${encodedFile}&mode=ar_preferred&title=${encodedTitle}`;
}

function detectPreferredArPlatform(): 'ios' | 'android' | 'desktop' {
  if (typeof navigator === 'undefined') return 'desktop';
  const ua = navigator.userAgent || '';
  if (/Android/i.test(ua)) return 'android';
  if (/iPhone|iPad|iPod/i.test(ua)) return 'ios';
  return 'desktop';
}

export function RightInspectorDrawer({
  open,
  onClose,
  cameraMode = 'dollhouse',
  measurements,
  artifacts,
  revision,
  sessionId,
  sessionTitle,
  qualityMetrics,
  unitSystem,
  onUnitSystemChange,
  selectedEntity,
  onSelectEntity,
  renderMode,
  onRenderModeChange,
  lighting,
  onLightingChange,
  exposure,
  onExposureChange,
  fovDeg = 60,
  onFovDegChange,
  gyroSupported = false,
  gyroEnabled = false,
  gyroNotice = null,
  onToggleGyro,
  onSaveSnapshot,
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
  const [arDialogOpen, setArDialogOpen] = useState(false);

  if (!open) return null;

  const summary = measurements?.summary ?? null;
  const accuracy = measurements?.accuracy_estimate ?? null;

  const usdzHref = artifacts?.usdz_url ? resolveArtifactUrl(artifacts.usdz_url, revision) : null;
  const glbHref = artifacts?.glb_url ? resolveArtifactUrl(artifacts.glb_url, revision) : null;
  const sceneViewerHref = glbHref
    ? buildAndroidSceneViewerUrl(glbHref, sessionTitle ?? 'RoomTwin 3D')
    : null;
  const arPlatform = detectPreferredArPlatform();
  const roomUrl = (() => {
    if (typeof window === 'undefined') return 'https://roomtwin.local/';
    try {
      const url = new URL(window.location.href);
      if (sessionId) url.searchParams.set('session', sessionId);
      return url.toString();
    } catch {
      return window.location.href;
    }
  })();

  return (
    <aside className="studio-drawer studio-drawer-right" aria-label="Room metrics and lighting">
      <div className="drawer-header">
        <span className="drawer-title">Room Metrics</span>
        <button
          type="button"
          className="icon-btn icon-btn-sm"
          onClick={onClose}
          aria-label="Close metrics drawer"
        >
          <CloseIcon width={14} height={14} />
        </button>
      </div>

      {summary && accuracy ? (
        <section className="panel-section calm-metrics-section" aria-label="Room metrics summary">
          <div className="mobile-only-block">
            <div className="section-row-between">
              <span className="section-label">Units</span>
              <div className="calm-pill-group" role="group" aria-label="Mobile measurement units">
                <button
                  type="button"
                  aria-pressed={unitSystem === 'metric'}
                  className={`calm-pill-btn calm-pill-sm mobile-unit-btn ${unitSystem === 'metric' ? 'is-active' : ''}`}
                  onClick={() => onUnitSystemChange('metric')}
                >
                  Metric m
                </button>
                <button
                  type="button"
                  aria-pressed={unitSystem === 'imperial'}
                  className={`calm-pill-btn calm-pill-sm mobile-unit-btn ${unitSystem === 'imperial' ? 'is-active' : ''}`}
                  onClick={() => onUnitSystemChange('imperial')}
                >
                  Imperial ft
                </button>
              </div>
            </div>
          </div>

          <div className="calm-metrics-grid-3">
            <div className="calm-metric-cell">
              <span className="metric-label">Floor Area</span>
              <span className="metric-hero-sm">{formatArea(summary.floor_area_m2, unitSystem)}</span>
            </div>
            <div className="calm-metric-cell">
              <span className="metric-label">Ceiling</span>
              <span className="metric-hero-sm">{formatLength(summary.ceiling_height_m, unitSystem)}</span>
            </div>
            <div className="calm-metric-cell">
              <span className="metric-label">Volume</span>
              <span className="metric-hero-sm">{formatVolume(summary.volume_m3, unitSystem)}</span>
            </div>
          </div>

          <div className="calm-metric-subgrid">
            <div>
              <span className="metric-label">Perimeter</span>
              <span className="mono-value">{formatLength(summary.perimeter_m, unitSystem)}</span>
            </div>
            <div>
              <span className="metric-label">Accuracy</span>
              <span className={`mono-value ${accuracy.confidence_level === 'uncalibrated' ? 'is-accent' : ''}`}>
                {formatUncertainty(accuracy.wall_error_bound_cm, unitSystem)}
              </span>
            </div>
          </div>

          {usdzHref || sceneViewerHref ? (
            <>
              <div className="ar-links-stack desktop-only-block">
                <button
                  type="button"
                  className="btn-primary btn-sm full-width"
                  onClick={() => setArDialogOpen(true)}
                >
                  Send to Phone AR
                </button>
              </div>

              <div className="ar-links-stack mobile-only-block">
                {arPlatform === 'android' && sceneViewerHref ? (
                  <>
                    <a
                      href={sceneViewerHref}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="btn-primary btn-sm ar-link-btn full-width"
                    >
                      View in AR (Android)
                    </a>
                    {usdzHref ? (
                      <a rel="ar" href={usdzHref} className="ar-secondary-text-link">
                        View in AR (iOS)
                      </a>
                    ) : null}
                  </>
                ) : (
                  <>
                    {usdzHref ? (
                      <a rel="ar" href={usdzHref} className="btn-primary btn-sm ar-link-btn full-width">
                        View in AR (iOS)
                      </a>
                    ) : null}
                    {sceneViewerHref ? (
                      <a
                        href={sceneViewerHref}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="ar-secondary-text-link"
                      >
                        View in AR (Android)
                      </a>
                    ) : null}
                  </>
                )}
              </div>
            </>
          ) : null}

          {measurements ? (
            <div className="metrics-export-actions">
              <button
                type="button"
                className="btn-secondary btn-sm full-width spec-sheet-btn"
                onClick={() =>
                  downloadSpecSheet({
                    title: sessionTitle ?? measurements.room_id,
                    measurements,
                    unitSystem,
                    qualityMetrics,
                  })
                }
              >
                Download Spec Sheet
              </button>
              {onSaveSnapshot ? (
                <button
                  type="button"
                  className="btn-secondary btn-sm full-width spec-sheet-btn"
                  onClick={onSaveSnapshot}
                >
                  Save Photo
                </button>
              ) : null}
            </div>
          ) : null}
        </section>
      ) : (
        <section className="panel-section">
          <p className="muted-copy">Select a room to inspect exact metric geometry.</p>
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
                        <td title={formatWallDisplayName(wall.label, wall.wall_id)}>
                          {formatWallDisplayName(wall.label, wall.wall_id)}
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
                  : 'Hover surfaces to preview corner snap reticle, then click Point A.'}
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
                      <span className="mono-accent">{formatLength(ann.distance_m, unitSystem)}</span>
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
                    className={`pill-btn ${lighting === p.id ? 'is-active' : ''}`}
                    onClick={() => onLightingChange(p.id)}
                  >
                    {p.label}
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
                  className="studio-range"
                  min={0.6}
                  max={1.8}
                  step={0.02}
                  value={exposure}
                  aria-valuetext={`${exposure.toFixed(2)} EV`}
                  style={
                    {
                      '--attr-min': 0.6,
                      '--attr-max': 1.8,
                      '--control-value': exposure,
                    } as CSSProperties
                  }
                  onChange={(e) => onExposureChange(Number(e.target.value))}
                />
              </label>

              {onFovDegChange ? (
                <label className="slider-row">
                  <div className="section-row-between">
                    <span>Lens FOV</span>
                    <span className="mono-value">{Math.round(fovDeg)}°</span>
                  </div>
                  <input
                    type="range"
                    className="studio-range"
                    aria-label="Lens FOV"
                    min={52}
                    max={74}
                    step={1}
                    value={Math.round(fovDeg)}
                    aria-valuetext={`${Math.round(fovDeg)} degrees`}
                    style={
                      {
                        '--attr-min': 52,
                        '--attr-max': 74,
                        '--control-value': Math.round(fovDeg),
                      } as CSSProperties
                    }
                    onChange={(e) => onFovDegChange(Number(e.target.value))}
                  />
                </label>
              ) : null}

              {cameraMode === 'fpv' && onToggleGyro ? (
                <div className="gyro-control-block">
                  <div className="toggle-row">
                    <span>Magic-window look</span>
                    <button
                      type="button"
                      className={`calm-pill-btn calm-pill-sm gyro-inline-pill ${gyroEnabled ? 'is-active' : ''}`}
                      aria-pressed={gyroEnabled}
                      onClick={onToggleGyro}
                    >
                      {gyroEnabled ? 'Gyro On' : 'Gyro'}
                    </button>
                  </div>
                  {gyroNotice ? (
                    <p className="gyro-notice" role="status" aria-live="polite">
                      {gyroNotice}
                    </p>
                  ) : !gyroSupported ? (
                    <p className="gyro-notice">
                      Motion sensor unavailable on this device. Drag to look around.
                    </p>
                  ) : null}
                </div>
              ) : null}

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

      <ArHandoffDialog
        open={arDialogOpen}
        onClose={() => setArDialogOpen(false)}
        roomTitle={sessionTitle ?? measurements?.room_id ?? 'RoomTwin 3D'}
        roomUrl={roomUrl}
        usdzHref={usdzHref}
        glbHref={glbHref}
        sceneViewerHref={sceneViewerHref}
      />
    </aside>
  );
}
