import { useEffect, useRef, useState } from 'react';
import { resolveArtifactUrl } from '../api/client';
import type {
  CameraMode,
  ReconstructionResult,
  UnitSystem,
} from '../types/contracts';
import { formatSensorMode } from '../utils/units';
import { BrandMarkIcon, DownloadIcon, PanelLeftIcon, PanelRightIcon } from './Icons';

interface TopStudioBarProps {
  session: ReconstructionResult | null;
  cameraMode: CameraMode;
  onCameraModeChange: (mode: CameraMode) => void;
  unitSystem: UnitSystem;
  onUnitSystemChange: (unit: UnitSystem) => void;
  leftOpen: boolean;
  onToggleLeft: () => void;
  rightOpen: boolean;
  onToggleRight: () => void;
  hasPhotoFrames: boolean;
}

const CAMERA_MODES: Array<{ id: CameraMode; label: string }> = [
  { id: 'fpv', label: 'Walkthrough' },
  { id: 'dollhouse', label: 'Dollhouse' },
  { id: 'topdown', label: 'Floorplan' },
  { id: 'photo', label: 'Photo Match' },
];

export function TopStudioBar({
  session,
  cameraMode,
  onCameraModeChange,
  unitSystem,
  onUnitSystemChange,
  leftOpen,
  onToggleLeft,
  rightOpen,
  onToggleRight,
  hasPhotoFrames,
}: TopStudioBarProps) {
  const [exportOpen, setExportOpen] = useState(false);
  const exportRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!exportOpen) return;
    const handleOutside = (e: MouseEvent) => {
      if (exportRef.current && !exportRef.current.contains(e.target as Node)) {
        setExportOpen(false);
      }
    };
    const handleEsc = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setExportOpen(false);
    };
    document.addEventListener('mousedown', handleOutside);
    document.addEventListener('keydown', handleEsc);
    return () => {
      document.removeEventListener('mousedown', handleOutside);
      document.removeEventListener('keydown', handleEsc);
    };
  }, [exportOpen]);

  const artifacts = session?.status === 'completed' ? session.artifacts : null;

  return (
    <header className="studio-topbar">
      <div className="topbar-left">
        <button
          type="button"
          className={`icon-btn ${leftOpen ? 'is-active' : ''}`}
          onClick={onToggleLeft}
          aria-label="Toggle capture drawer"
          aria-pressed={leftOpen}
          title="Toggle capture drawer"
        >
          <PanelLeftIcon />
        </button>

        <div className="brand-block">
          <BrandMarkIcon width={18} height={18} />
          <span className="brand-name">RoomTwin 3D</span>
        </div>

        <span className="topbar-divider" aria-hidden="true" />

        <div className="session-identity">
          <span className="session-title" title={session?.name ?? 'No room loaded'}>
            {session?.name ?? 'Studio Ready'}
          </span>
          {session ? (
            <span
              className={`sensor-tag ${
                session.sensor_mode === 'rgb_only' && !session.scale_calibrated
                  ? 'is-warning'
                  : ''
              }`}
            >
              {formatSensorMode(session.sensor_mode)}
            </span>
          ) : null}
        </div>
      </div>

      <nav className="topbar-center" aria-label="Camera modes">
        <div className="segmented-control" role="tablist" aria-label="Camera view mode">
          {CAMERA_MODES.map((mode) => {
            const disabled = mode.id === 'photo' && !hasPhotoFrames;
            const active = cameraMode === mode.id;
            return (
              <button
                key={mode.id}
                type="button"
                role="tab"
                aria-selected={active}
                disabled={disabled}
                className={`segmented-btn ${active ? 'is-active' : ''}`}
                onClick={() => onCameraModeChange(mode.id)}
                title={
                  disabled
                    ? 'Load a reconstructed room with camera frames to use Photo Match'
                    : mode.label
                }
              >
                {mode.label}
              </button>
            );
          })}
        </div>
      </nav>

      <div className="topbar-right">
        <div className="segmented-control unit-toggle" role="group" aria-label="Measurement units">
          <button
            type="button"
            aria-pressed={unitSystem === 'metric'}
            className={`segmented-btn ${unitSystem === 'metric' ? 'is-active' : ''}`}
            onClick={() => onUnitSystemChange('metric')}
          >
            Metric m
          </button>
          <button
            type="button"
            aria-pressed={unitSystem === 'imperial'}
            className={`segmented-btn ${unitSystem === 'imperial' ? 'is-active' : ''}`}
            onClick={() => onUnitSystemChange('imperial')}
          >
            Imperial ft
          </button>
        </div>

        <div className="export-wrapper" ref={exportRef}>
          <button
            type="button"
            className="btn-secondary btn-sm"
            disabled={!artifacts}
            aria-expanded={exportOpen}
            aria-haspopup="menu"
            onClick={() => setExportOpen((prev) => !prev)}
          >
            Export
          </button>
          {exportOpen && artifacts ? (
            <div className="export-menu" role="menu" aria-label="Export artifacts">
              <a
                role="menuitem"
                href={resolveArtifactUrl(artifacts.glb_url, session?.revision)}
                download="room.glb"
                onClick={() => setExportOpen(false)}
              >
                <span>Textured PBR Scene</span>
                <span className="mono-muted">.glb</span>
              </a>
              <a
                role="menuitem"
                href={resolveArtifactUrl(artifacts.usdz_url, session?.revision)}
                download="room.usdz"
                onClick={() => setExportOpen(false)}
              >
                <span>Apple AR Quick Look</span>
                <span className="mono-muted">.usdz</span>
              </a>
              <a
                role="menuitem"
                href={resolveArtifactUrl(artifacts.ply_url, session?.revision)}
                download="room.ply"
                onClick={() => setExportOpen(false)}
              >
                <span>Dense Point Cloud</span>
                <span className="mono-muted">.ply</span>
              </a>
              <a
                role="menuitem"
                href={resolveArtifactUrl(artifacts.floorplan_svg_url, session?.revision)}
                download="floorplan.svg"
                onClick={() => setExportOpen(false)}
              >
                <span>Metric Blueprint</span>
                <span className="mono-muted">.svg</span>
              </a>
              <a
                role="menuitem"
                href={resolveArtifactUrl(artifacts.measurements_json_url, session?.revision)}
                download="measurements.json"
                onClick={() => setExportOpen(false)}
              >
                <span>Measurements Data</span>
                <span className="mono-muted">.json</span>
              </a>
            </div>
          ) : null}
        </div>

        <a
          href={artifacts ? resolveArtifactUrl(artifacts.glb_url, session?.revision) : '#'}
          download="room.glb"
          className={`icon-btn ${!artifacts ? 'is-disabled' : ''}`}
          aria-label="Download GLB model"
          aria-disabled={!artifacts}
          onClick={(e) => {
            if (!artifacts) e.preventDefault();
          }}
          title="Download room.glb"
        >
          <DownloadIcon />
        </a>

        <button
          type="button"
          className={`icon-btn ${rightOpen ? 'is-active' : ''}`}
          onClick={onToggleRight}
          aria-label="Toggle inspector drawer"
          aria-pressed={rightOpen}
          title="Toggle inspector drawer"
        >
          <PanelRightIcon />
        </button>
      </div>
    </header>
  );
}
