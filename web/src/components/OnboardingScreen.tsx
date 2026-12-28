import { useRef, useState, type DragEvent } from 'react';
import { resolveApiUrl } from '../api/client';
import type {
  DatasetId,
  DatasetInfo,
  SensorMode,
  UnitSystem,
} from '../types/contracts';
import { computeCapturePhases } from '../utils/geometry';
import { formatArea } from '../utils/units';
import { UploadIcon } from './Icons';

interface OnboardingScreenProps {
  datasets: DatasetInfo[];
  datasetsLoading: boolean;
  datasetsError: string | null;
  onRetryDatasets: () => void;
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
}

export function OnboardingScreen({
  datasets,
  datasetsLoading,
  datasetsError,
  onRetryDatasets,
  reconstructing,
  unitSystem,
  onRunDataset,
  onRunUpload,
}: OnboardingScreenProps) {
  const [captureMode, setCaptureMode] = useState<'lidar_rgbd' | 'rgb_only'>('lidar_rgbd');
  const [selectedDatasetId, setSelectedDatasetId] = useState<DatasetId | null>(null);

  const [uploadFrames, setUploadFrames] = useState<File[]>([]);
  const [uploadDepths, setUploadDepths] = useState<File[]>([]);
  const [uploadManifest, setUploadManifest] = useState<File | undefined>(undefined);
  const [uploadName, setUploadName] = useState('');
  const [scaleRefInput, setScaleRefInput] = useState('');
  const [dragActive, setDragActive] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const cameraInputRef = useRef<HTMLInputElement>(null);
  const depthInputRef = useRef<HTMLInputElement>(null);
  const manifestInputRef = useRef<HTMLInputElement>(null);

  const effectiveDatasetId: DatasetId | null =
    selectedDatasetId ?? datasets[0]?.dataset_id ?? null;

  const hasCustomUpload = uploadFrames.length > 0;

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
      setValidationError(null);
    }
    if (depths.length > 0) {
      setUploadDepths((prev) => [...prev, ...depths].slice(0, 60));
      setCaptureMode('lidar_rgbd');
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

  const handlePrimaryGenerate = () => {
    if (hasCustomUpload) {
      if (uploadFrames.length < 3) {
        setValidationError('Add at least 3 room photos (minimum 3, maximum 60) to reconstruct.');
        return;
      }
      let scaleRef: number | null = null;
      if (scaleRefInput.trim()) {
        const parsed = Number(scaleRefInput);
        if (!Number.isFinite(parsed) || parsed < 0.1 || parsed > 50) {
          setValidationError('Known scale reference must be between 0.10 and 50.0 meters.');
          return;
        }
        scaleRef = parsed;
      }
      setValidationError(null);
      onRunUpload({
        frames: uploadFrames,
        depthMaps: uploadDepths,
        manifest: uploadManifest,
        name: uploadName.trim() || `Room Capture (${uploadFrames.length} photos)`,
        sensorMode: uploadDepths.length > 0 ? captureMode : 'rgb_only',
        scaleReferenceM: scaleRef,
      });
      return;
    }

    if (!effectiveDatasetId) {
      setValidationError('Select a benchmark room or upload 3 to 60 room photos.');
      return;
    }
    setValidationError(null);
    onRunDataset(effectiveDatasetId, captureMode);
  };

  return (
    <main className="onboarding-shell" aria-label="Capture and upload onboarding">
      <div className="onboarding-grid">
        <section className="onboarding-col" aria-labelledby="onboarding-upload-title">
          <p className="onboarding-kicker">Step 01 - Capture and Upload</p>
          <h1 id="onboarding-upload-title" className="onboarding-heading">
            Upload your room capture
          </h1>
          <p className="onboarding-subtitle">
            Upload 3 to 60 photos or LiDAR depth bundles to generate your photorealistic 3D digital
            twin.
          </p>

          <div
            className="calm-pill-group capture-mode-toggle"
            role="group"
            aria-label="Capture sensor mode"
          >
            <button
              type="button"
              className={`calm-pill-btn mode-toggle-btn ${captureMode === 'lidar_rgbd' ? 'is-active' : ''}`}
              aria-pressed={captureMode === 'lidar_rgbd'}
              onClick={() => setCaptureMode('lidar_rgbd')}
            >
              LiDAR RGB-D
            </button>
            <button
              type="button"
              className={`calm-pill-btn mode-toggle-btn ${captureMode === 'rgb_only' ? 'is-active' : ''}`}
              aria-pressed={captureMode === 'rgb_only'}
              onClick={() => setCaptureMode('rgb_only')}
            >
              Photo Only
            </button>
          </div>

          <div
            className={`calm-dropzone ${dragActive ? 'is-drag-active' : ''}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={handleDrop}
          >
            <div className="dropzone-icon-wrap" aria-hidden="true">
              <UploadIcon width={26} height={26} />
            </div>
            <p className="calm-dropzone-title">Drag and drop room photos or LiDAR bundle here</p>
            <p className="calm-dropzone-sub">
              Supports JPEG, PNG, WebP, and 16-bit depth PNG maps (3 to 60 items)
            </p>
            <div className="calm-dropzone-actions">
              <button
                type="button"
                className="btn-primary"
                onClick={() => cameraInputRef.current?.click()}
              >
                Take Room Photos
              </button>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => fileInputRef.current?.click()}
              >
                Upload Photos or LiDAR Bundle
              </button>
            </div>
            <div className="capture-guide-stack" role="status" aria-live="polite">
              <div className="capture-progress-pill">
                <span className="capture-progress-text mono-value">
                  {uploadFrames.length} / 12 recommended shots
                </span>
                <span className="capture-progress-track" aria-hidden="true">
                  <span
                    className="capture-progress-fill"
                    style={{ width: `${Math.min(100, Math.round((uploadFrames.length / 12) * 100))}%` }}
                  />
                </span>
              </div>
              <ol className="capture-phase-strip" aria-label="Recommended capture phases">
                {computeCapturePhases(uploadFrames.length).map((phase) => (
                  <li
                    key={phase.id}
                    className={`capture-phase-pill ${phase.complete ? 'is-complete' : phase.active ? 'is-active' : ''}`}
                    aria-current={phase.active ? 'step' : undefined}
                  >
                    {phase.label}
                  </li>
                ))}
              </ol>
            </div>
            <div className="calm-dropzone-extras">
              <button
                type="button"
                className="text-btn dropzone-extra-btn"
                onClick={() => depthInputRef.current?.click()}
              >
                Add Depth Maps
              </button>
              <span className="dot-sep" aria-hidden="true">|</span>
              <button
                type="button"
                className="text-btn dropzone-extra-btn"
                onClick={() => manifestInputRef.current?.click()}
              >
                Attach manifest.json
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
              data-testid="mobile-camera-input"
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
                  setCaptureMode('lidar_rgbd');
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

          {hasCustomUpload || uploadDepths.length > 0 || uploadManifest ? (
            <div className="onboarding-upload-meta">
              <div className="section-row-between">
                <span className="mono-muted">
                  {uploadFrames.length} photos | {uploadDepths.length} depth maps |{' '}
                  {uploadManifest ? uploadManifest.name : 'No manifest'}
                </span>
                <button
                  type="button"
                  className="text-btn"
                  onClick={() => {
                    setUploadFrames([]);
                    setUploadDepths([]);
                    setUploadManifest(undefined);
                    setValidationError(null);
                  }}
                >
                  Clear
                </button>
              </div>
              <div className="field-grid-2">
                <label className="field-label">
                  <span>Room Name</span>
                  <input
                    type="text"
                    className="studio-input"
                    placeholder="Living Room Scan"
                    value={uploadName}
                    onChange={(e) => setUploadName(e.target.value)}
                  />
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
            </div>
          ) : null}

          <p className="onboarding-footnote">
            Recommended: Capture overlapping shots moving clockwise around the room. Minimum 3
            photos, maximum 60.
          </p>
        </section>

        <section className="onboarding-col" aria-labelledby="onboarding-spaces-title">
          <p className="onboarding-kicker">Room Previews</p>
          <h2 id="onboarding-spaces-title" className="onboarding-heading">
            Captured spaces
          </h2>
          <p className="onboarding-subtitle">
            Select a captured benchmark room sequence or use your uploaded photos to start 3D
            reconstruction.
          </p>

          {datasetsLoading ? (
            <div className="skeleton-stack" aria-busy="true" aria-label="Loading benchmark rooms">
              <div className="calm-skeleton-card" />
              <div className="calm-skeleton-card" />
              <div className="calm-skeleton-card" />
            </div>
          ) : datasetsError ? (
            <div className="calm-error-card" role="alert">
              <p>{datasetsError}</p>
              <button type="button" className="btn-secondary" onClick={onRetryDatasets}>
                Retry
              </button>
            </div>
          ) : datasets.length === 0 ? (
            <div className="calm-empty-card">
              <p>No benchmark room datasets are currently available.</p>
              <button type="button" className="btn-secondary" onClick={onRetryDatasets}>
                Refresh
              </button>
            </div>
          ) : (
            <div className="space-preview-list" role="listbox" aria-label="Benchmark rooms">
              {datasets.map((ds) => {
                const selected = !hasCustomUpload && effectiveDatasetId === ds.dataset_id;
                return (
                  <button
                    key={ds.dataset_id}
                    type="button"
                    role="option"
                    aria-selected={selected}
                    className={`space-preview-card ${selected ? 'is-selected' : ''}`}
                    onClick={() => {
                      setSelectedDatasetId(ds.dataset_id);
                      if (hasCustomUpload) {
                        setUploadFrames([]);
                      }
                    }}
                  >
                    <img
                      src={resolveApiUrl(ds.thumbnail_url)}
                      alt={ds.name}
                      className="space-preview-thumb"
                    />
                    <div className="space-preview-info">
                      <div className="section-row-between">
                        <span className="space-preview-name room-preview-title">{ds.name}</span>
                        <span className="metric-sand-badge mono-value">
                          {formatArea(ds.ground_truth.floor_area_m2, unitSystem)}
                        </span>
                      </div>
                      <span className="space-preview-sub">
                        {ds.frame_count} photos |{' '}
                        {captureMode === 'lidar_rgbd' ? 'LiDAR depth scan' : 'Photos only'}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}

          {validationError ? (
            <p className="inline-error-text" role="alert">
              {validationError}
            </p>
          ) : null}

          <button
            type="button"
            className="btn-primary btn-lg full-width"
            disabled={reconstructing || (!hasCustomUpload && !effectiveDatasetId)}
            onClick={handlePrimaryGenerate}
          >
            {reconstructing ? 'Reconstructing Room...' : 'Reconstruct 3D Room'}
          </button>
        </section>
      </div>
    </main>
  );
}
