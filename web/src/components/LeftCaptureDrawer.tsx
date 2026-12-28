import { useRef, useState, type DragEvent } from 'react';
import { resolveApiUrl } from '../api/client';
import type {
  DatasetId,
  DatasetInfo,
  ReconstructionResult,
  SensorMode,
  SessionSummaryItem,
  UnitSystem,
} from '../types/contracts';
import {
  PIPELINE_STAGES_ORDER,
  formatArea,
  formatDurationMs,
  formatLength,
  formatSensorMode,
  formatStageLabel,
} from '../utils/units';
import { CloseIcon, UploadIcon } from './Icons';

interface LeftCaptureDrawerProps {
  open: boolean;
  onClose: () => void;
  datasets: DatasetInfo[];
  datasetsLoading: boolean;
  datasetsError: string | null;
  onRetryDatasets: () => void;
  sessions: SessionSummaryItem[];
  activeSession: ReconstructionResult | null;
  reconstructing: boolean;
  unitSystem: UnitSystem;
  onRunDataset: (datasetId: DatasetId, mode: 'lidar_rgbd' | 'rgb_only') => void;
  onRunUpload: (payload: {
    frames: File[];
    depthMaps: File[];
    manifest?: File;
    name: string;
    sensorMode: SensorMode;
    scaleReferenceM: number | null;
  }) => void;
  onSelectSession: (sessionId: string) => void;
  onOpenScaleCalibration: () => void;
}

export function LeftCaptureDrawer({
  open,
  onClose,
  datasets,
  datasetsLoading,
  datasetsError,
  onRetryDatasets,
  sessions,
  activeSession,
  reconstructing,
  unitSystem,
  onRunDataset,
  onRunUpload,
  onSelectSession,
  onOpenScaleCalibration,
}: LeftCaptureDrawerProps) {
  const [drawerTab, setDrawerTab] = useState<'datasets' | 'upload' | 'sessions'>('datasets');
  const [datasetMode, setDatasetMode] = useState<'lidar_rgbd' | 'rgb_only'>('lidar_rgbd');

  const [uploadFrames, setUploadFrames] = useState<File[]>([]);
  const [uploadDepths, setUploadDepths] = useState<File[]>([]);
  const [uploadManifest, setUploadManifest] = useState<File | undefined>(undefined);
  const [uploadName, setUploadName] = useState('');
  const [uploadSensorMode, setUploadSensorMode] = useState<SensorMode>('rgb_only');
  const [scaleRefInput, setScaleRefInput] = useState('');
  const [dragActive, setDragActive] = useState(false);
  const [uploadValidationError, setUploadValidationError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const cameraInputRef = useRef<HTMLInputElement>(null);
  const depthInputRef = useRef<HTMLInputElement>(null);
  const manifestInputRef = useRef<HTMLInputElement>(null);

  if (!open) return null;

  const handleIncomingFiles = (files: FileList | File[]) => {
    const arr = Array.from(files);
    const images: File[] = [];
    const depths: File[] = [];
    let manifest: File | undefined;

    for (const file of arr) {
      const lower = file.name.toLowerCase();
      if (lower.endsWith('.json')) {
        manifest = file;
      } else if (lower.includes('depth') && lower.endsWith('.png')) {
        depths.push(file);
      } else if (
        file.type.startsWith('image/') ||
        lower.endsWith('.jpg') ||
        lower.endsWith('.jpeg') ||
        lower.endsWith('.png') ||
        lower.endsWith('.webp') ||
        lower.endsWith('.heic')
      ) {
        images.push(file);
      }
    }

    if (images.length > 0) {
      setUploadFrames((prev) => [...prev, ...images].slice(0, 60));
      setUploadValidationError(null);
    }
    if (depths.length > 0) {
      setUploadDepths((prev) => [...prev, ...depths].slice(0, 60));
      setUploadSensorMode('lidar_rgbd');
    }
    if (manifest) {
      setUploadManifest(manifest);
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    if (e.dataTransfer.files?.length) {
      handleIncomingFiles(e.dataTransfer.files);
    }
  };

  const handleUploadSubmit = () => {
    if (uploadFrames.length < 3) {
      setUploadValidationError('Select at least 3 room photos to run reconstruction.');
      return;
    }
    if (uploadFrames.length > 60) {
      setUploadValidationError('Maximum 60 RGB frames per capture session.');
      return;
    }
    let scaleRef: number | null = null;
    if (scaleRefInput.trim()) {
      const parsed = Number(scaleRefInput);
      if (!Number.isFinite(parsed) || parsed < 0.1 || parsed > 50) {
        setUploadValidationError('Scale reference must be between 0.10 and 50.0 meters.');
        return;
      }
      scaleRef = parsed;
    }
    setUploadValidationError(null);
    onRunUpload({
      frames: uploadFrames,
      depthMaps: uploadDepths,
      manifest: uploadManifest,
      name: uploadName.trim() || `Custom Capture (${uploadFrames.length} frames)`,
      sensorMode: uploadSensorMode,
      scaleReferenceM: scaleRef,
    });
  };

  const currentStageIndex = activeSession
    ? PIPELINE_STAGES_ORDER.indexOf(activeSession.current_stage)
    : -1;

  return (
    <aside className="studio-drawer studio-drawer-left" aria-label="Spaces and capture">
      <div className="drawer-header">
        <span className="drawer-title">Spaces and Capture</span>
        <button
          type="button"
          className="icon-btn icon-btn-sm"
          onClick={onClose}
          aria-label="Close spaces drawer"
        >
          <CloseIcon width={14} height={14} />
        </button>
      </div>

      <div className="drawer-tabs" role="tablist" aria-label="Capture sources">
        <button
          type="button"
          role="tab"
          aria-selected={drawerTab === 'datasets'}
          className={`drawer-tab ${drawerTab === 'datasets' ? 'is-active' : ''}`}
          onClick={() => setDrawerTab('datasets')}
        >
          Spaces
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={drawerTab === 'upload'}
          className={`drawer-tab ${drawerTab === 'upload' ? 'is-active' : ''}`}
          onClick={() => setDrawerTab('upload')}
        >
          Upload
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={drawerTab === 'sessions'}
          className={`drawer-tab ${drawerTab === 'sessions' ? 'is-active' : ''}`}
          onClick={() => setDrawerTab('sessions')}
        >
          History ({sessions.length})
        </button>
      </div>

      <div className="drawer-scroll">
        {activeSession ? (
          <section className="panel-section" aria-label="Pipeline telemetry">
            <div className="section-row-between">
              <span className="section-label">Reconstruction</span>
              <span
                className={`status-text ${
                  activeSession.status === 'failed'
                    ? 'is-error'
                    : activeSession.status === 'processing' || activeSession.status === 'queued'
                      ? 'is-accent'
                      : 'is-muted'
                }`}
              >
                {formatStageLabel(activeSession.current_stage)}
              </span>
            </div>

            <div className="progress-row">
              <progress
                className="studio-progress"
                aria-label="Reconstruction progress"
                value={activeSession.progress_pct}
                max={100}
              />
              <span className="mono-value">{Math.round(activeSession.progress_pct)}%</span>
            </div>

            <div className="telemetry-stages">
              {PIPELINE_STAGES_ORDER.map((stage, idx) => {
                const timing = activeSession.stage_timings_ms[stage];
                const isDone =
                  activeSession.status === 'completed' ||
                  (currentStageIndex > idx && currentStageIndex !== -1) ||
                  timing !== undefined;
                const isCurrent =
                  activeSession.status !== 'completed' &&
                  activeSession.current_stage === stage;
                return (
                  <div
                    key={stage}
                    className={`stage-row ${isCurrent ? 'is-current' : isDone ? 'is-done' : ''}`}
                  >
                    <span className="stage-dot" aria-hidden="true" />
                    <span className="stage-name">{formatStageLabel(stage)}</span>
                    <span className="mono-muted">{formatDurationMs(timing)}</span>
                  </div>
                );
              })}
            </div>

            {activeSession.total_duration_ms ? (
              <div className="telemetry-footer">
                <span className="muted-label">Total runtime</span>
                <span className="mono-value">{formatDurationMs(activeSession.total_duration_ms)}</span>
              </div>
            ) : null}

            {activeSession.warnings.length > 0 ? (
              <div className="inline-warning-list">
                {activeSession.warnings.map((warn, i) => (
                  <p key={i} className="inline-warning">
                    {warn}
                  </p>
                ))}
              </div>
            ) : null}

            {activeSession.status === 'completed' && !activeSession.scale_calibrated ? (
              <div className="calibration-callout">
                <p>Scale is uncalibrated from RGB-only estimation.</p>
                <button
                  type="button"
                  className="btn-secondary btn-sm"
                  onClick={onOpenScaleCalibration}
                >
                  Calibrate Scale
                </button>
              </div>
            ) : null}
          </section>
        ) : null}

        {drawerTab === 'datasets' ? (
          <section className="panel-section" aria-label="Benchmark rooms">
            <div className="calm-pill-group full-width" role="group" aria-label="Reconstruction mode">
              <button
                type="button"
                className={`calm-pill-btn calm-pill-sm ${datasetMode === 'lidar_rgbd' ? 'is-active' : ''}`}
                aria-pressed={datasetMode === 'lidar_rgbd'}
                onClick={() => setDatasetMode('lidar_rgbd')}
              >
                LiDAR RGB-D
              </button>
              <button
                type="button"
                className={`calm-pill-btn calm-pill-sm ${datasetMode === 'rgb_only' ? 'is-active' : ''}`}
                aria-pressed={datasetMode === 'rgb_only'}
                onClick={() => setDatasetMode('rgb_only')}
              >
                Photo Only
              </button>
            </div>

            {datasetsLoading ? (
              <div className="skeleton-stack" aria-busy="true" aria-label="Loading benchmark rooms">
                <div className="calm-skeleton-card" />
                <div className="calm-skeleton-card" />
              </div>
            ) : datasetsError ? (
              <div className="inline-error" role="alert">
                <p>{datasetsError}</p>
                <button type="button" className="btn-secondary btn-sm" onClick={onRetryDatasets}>
                  Retry
                </button>
              </div>
            ) : datasets.length === 0 ? (
              <div className="empty-state-block">
                <p>No benchmark datasets reported by backend.</p>
                <button type="button" className="btn-secondary btn-sm" onClick={onRetryDatasets}>
                  Refresh
                </button>
              </div>
            ) : (
              <div className="dataset-list">
                {datasets.map((ds) => {
                  const isActive =
                    activeSession?.dataset_id === ds.dataset_id &&
                    activeSession.sensor_mode === datasetMode;
                  return (
                    <article
                      key={ds.dataset_id}
                      className={`dataset-card ${isActive ? 'is-active' : ''}`}
                    >
                      <div className="dataset-card-top">
                        <img
                          src={resolveApiUrl(ds.thumbnail_url)}
                          alt={ds.name}
                          className="dataset-thumb"
                          loading="lazy"
                        />
                        <div className="dataset-body">
                          <h3 className="dataset-name">{ds.name}</h3>
                          <p className="dataset-metrics mono-muted">
                            {formatArea(ds.ground_truth.floor_area_m2, unitSystem)} | H{' '}
                            {formatLength(ds.ground_truth.ceiling_height_m, unitSystem)}
                          </p>
                        </div>
                      </div>
                      <button
                        type="button"
                        className="btn-primary btn-sm full-width"
                        disabled={reconstructing}
                        onClick={() => onRunDataset(ds.dataset_id, datasetMode)}
                      >
                        {reconstructing && activeSession?.dataset_id === ds.dataset_id
                          ? 'Reconstructing...'
                          : 'Reconstruct Room'}
                      </button>
                    </article>
                  );
                })}
              </div>
            )}

            {sessions.some((s) => s.status === 'completed') ? (
              <div className="recent-reconstructions-section" aria-label="Recent reconstructions">
                <div className="section-row-between divider-top">
                  <span className="section-label">Recent Reconstructions</span>
                  <button
                    type="button"
                    className="text-btn"
                    onClick={() => setDrawerTab('sessions')}
                  >
                    All ({sessions.length})
                  </button>
                </div>
                <div className="session-history-list">
                  {sessions
                    .filter((item) => item.status === 'completed')
                    .slice(0, 4)
                    .map((item) => (
                      <button
                        key={item.session_id}
                        type="button"
                        className={`history-row ${
                          activeSession?.session_id === item.session_id ? 'is-active' : ''
                        }`}
                        onClick={() => onSelectSession(item.session_id)}
                      >
                        <div className="section-row-between">
                          <span className="history-name" title={item.name}>
                            {item.name}
                          </span>
                          <span className="mono-muted">
                            {activeSession?.session_id === item.session_id ? 'Active' : 'Open'}
                          </span>
                        </div>
                        <span className="mono-muted history-meta">
                          {formatSensorMode(item.sensor_mode)}
                        </span>
                      </button>
                    ))}
                </div>
              </div>
            ) : null}
          </section>
        ) : null}

        {drawerTab === 'upload' ? (
          <section className="panel-section" aria-label="Custom upload studio">
            <div
              className={`calm-dropzone calm-dropzone-compact ${dragActive ? 'is-drag-active' : ''}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={handleDrop}
            >
              <div className="dropzone-icon-wrap" aria-hidden="true">
                <UploadIcon width={20} height={20} />
              </div>
              <p className="calm-dropzone-title">Drop 3 to 60 room photos</p>
              <p className="calm-dropzone-sub">Optional depth PNGs and manifest.json</p>
              <div className="calm-dropzone-actions">
                <button
                  type="button"
                  className="btn-secondary btn-sm"
                  onClick={() => fileInputRef.current?.click()}
                >
                  Browse Files
                </button>
                <button
                  type="button"
                  className="btn-secondary btn-sm"
                  onClick={() => cameraInputRef.current?.click()}
                >
                  Capture
                </button>
              </div>
              <div className="calm-dropzone-extras">
                <button
                  type="button"
                  className="text-btn"
                  onClick={() => depthInputRef.current?.click()}
                >
                  Depth Maps
                </button>
                <span className="dot-sep" aria-hidden="true">|</span>
                <button
                  type="button"
                  className="text-btn"
                  onClick={() => manifestInputRef.current?.click()}
                >
                  Manifest
                </button>
              </div>
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                multiple
                hidden
                onChange={(e) => {
                  if (e.target.files) handleIncomingFiles(e.target.files);
                }}
              />
              <input
                ref={cameraInputRef}
                type="file"
                accept="image/*"
                multiple
                capture="environment"
                hidden
                onChange={(e) => {
                  if (e.target.files) handleIncomingFiles(e.target.files);
                }}
              />
              <input
                ref={depthInputRef}
                type="file"
                accept="image/png"
                multiple
                hidden
                onChange={(e) => {
                  if (e.target.files) {
                    setUploadDepths(Array.from(e.target.files).slice(0, 60));
                    setUploadSensorMode('lidar_rgbd');
                  }
                }}
              />
              <input
                ref={manifestInputRef}
                type="file"
                accept="application/json,.json"
                hidden
                onChange={(e) => {
                  if (e.target.files?.[0]) setUploadManifest(e.target.files[0]);
                }}
              />
            </div>

            <div className="upload-counts mono-muted">
              <span>Photos: {uploadFrames.length}</span>
              <span>Depth: {uploadDepths.length}</span>
              <span>Manifest: {uploadManifest ? uploadManifest.name : 'None'}</span>
            </div>

            <label className="field-label">
              <span>Session Name</span>
              <input
                type="text"
                className="studio-input"
                placeholder="Living Room Scan"
                value={uploadName}
                maxLength={120}
                onChange={(e) => setUploadName(e.target.value)}
              />
            </label>

            <div className="field-grid-2">
              <label className="field-label">
                <span>Sensor Mode</span>
                <select
                  className="studio-select"
                  value={uploadSensorMode}
                  onChange={(e) => setUploadSensorMode(e.target.value as SensorMode)}
                >
                  <option value="rgb_only">Photo Only</option>
                  <option value="lidar_rgbd">LiDAR RGB-D</option>
                  <option value="arcore_depth">ARCore Depth</option>
                </select>
              </label>
              <label className="field-label">
                <span>Known Scale (m)</span>
                <input
                  type="number"
                  step="0.01"
                  min="0.1"
                  max="50"
                  className="studio-input mono-value"
                  placeholder="Optional"
                  value={scaleRefInput}
                  onChange={(e) => setScaleRefInput(e.target.value)}
                />
              </label>
            </div>

            {uploadValidationError ? (
              <p className="inline-error-text" role="alert">
                {uploadValidationError}
              </p>
            ) : null}

            <div className="action-row">
              <button
                type="button"
                className="btn-primary full-width"
                disabled={reconstructing}
                onClick={handleUploadSubmit}
              >
                {reconstructing ? 'Reconstructing...' : 'Reconstruct 3D Room'}
              </button>
              {uploadFrames.length > 0 || uploadDepths.length > 0 || uploadManifest ? (
                <button
                  type="button"
                  className="btn-secondary btn-sm"
                  onClick={() => {
                    setUploadFrames([]);
                    setUploadDepths([]);
                    setUploadManifest(undefined);
                    setUploadValidationError(null);
                  }}
                >
                  Clear
                </button>
              ) : null}
            </div>
          </section>
        ) : null}

        {drawerTab === 'sessions' ? (
          <section className="panel-section" aria-label="Recent sessions">
            {sessions.length === 0 ? (
              <div className="empty-state-block">
                <p>No reconstruction sessions yet.</p>
                <button
                  type="button"
                  className="btn-secondary btn-sm"
                  onClick={() => setDrawerTab('datasets')}
                >
                  Browse Spaces
                </button>
              </div>
            ) : (
              <div className="session-history-list">
                {sessions.map((item) => (
                  <button
                    key={item.session_id}
                    type="button"
                    className={`history-row ${
                      activeSession?.session_id === item.session_id ? 'is-active' : ''
                    }`}
                    onClick={() => onSelectSession(item.session_id)}
                  >
                    <div className="section-row-between">
                      <span className="history-name" title={item.name}>
                        {item.name}
                      </span>
                      <span className="mono-muted">{Math.round(item.progress_pct)}%</span>
                    </div>
                    <div className="section-row-between mono-muted">
                      <span>{formatSensorMode(item.sensor_mode)}</span>
                      <span>{item.status}</span>
                    </div>
                  </button>
                ))}
              </div>
            )}
          </section>
        ) : null}
      </div>
    </aside>
  );
}
