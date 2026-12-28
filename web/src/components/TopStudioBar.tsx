import { useEffect, useRef, useState } from 'react';
import { resolveArtifactUrl } from '../api/client';
import type {
  CameraMode,
  ReconstructionResult,
  UnitSystem,
} from '../types/contracts';
import { PanelLeftIcon, PanelRightIcon } from './Icons';

interface TopStudioBarProps {
  mode: 'onboarding' | 'studio';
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
  measureActive: boolean;
  onToggleMeasure: () => void;
  onNewCapture: () => void;
  onSaveSnapshot?: () => void;
}

const CAMERA_MODES: Array<{ id: CameraMode; label: string }> = [
  { id: 'fpv', label: 'Walkthrough' },
  { id: 'dollhouse', label: 'Dollhouse' },
  { id: 'topdown', label: 'Floorplan' },
  { id: 'photo', label: 'Photo Match' },
];

export function TopStudioBar({
  mode,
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
  measureActive,
  onToggleMeasure,
  onNewCapture,
  onSaveSnapshot,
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
  const usdzHref = artifacts?.usdz_url
    ? resolveArtifactUrl(artifacts.usdz_url, session?.revision)
    : null;

  return (
    <header className="studio-topbar">
      <div className="topbar-left">
        {mode === 'studio' ? (
          <button
            type="button"
            className={`icon-btn desktop-only-control ${leftOpen ? 'is-active' : ''}`}
            onClick={onToggleLeft}
            aria-label="Toggle spaces drawer"
            aria-pressed={leftOpen}
            title="Toggle spaces drawer"
          >
            <PanelLeftIcon />
          </button>
        ) : null}

        <div className="brand-block">
          <span className="brand-name">RoomTwin 3D</span>
          {mode === 'onboarding' ? (
            <span className="brand-sub desktop-only-control">3D Room Studio</span>
          ) : null}
        </div>

        {mode === 'studio' ? (
          <button
            type="button"
            className="btn-ghost btn-sm desktop-only-control"
            onClick={onNewCapture}
          >
            New Capture
          </button>
        ) : null}
      </div>

      <nav
        className="topbar-center desktop-only-control"
        aria-label={mode === 'studio' ? 'Camera modes' : 'Workflow steps'}
      >
        {mode === 'studio' ? (
          <div className="floating-pill-nav" role="tablist" aria-label="Camera view mode">
            {CAMERA_MODES.map((item) => {
              const disabled = item.id === 'photo' && !hasPhotoFrames;
              const active = cameraMode === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  disabled={disabled}
                  className={`nav-pill-btn ${active ? 'is-active' : ''}`}
                  onClick={() => onCameraModeChange(item.id)}
                  title={
                    disabled
                      ? 'Load a reconstructed room with camera frames to use Photo Match'
                      : item.label
                  }
                >
                  {item.label}
                </button>
              );
            })}
          </div>
        ) : (
          <div className="onboarding-stepper">
            <span className="step-item is-current">Step 01: Capture</span>
            <span className="step-sep" aria-hidden="true">/</span>
            <span className="step-item">Step 02: Reconstruct</span>
            <span className="step-sep" aria-hidden="true">/</span>
            <span className="step-item">Step 03: Walkthrough</span>
          </div>
        )}
      </nav>

      <div className="topbar-right">
        {/* Phone-first calm text-only header pills */}
        {mode === 'studio' ? (
          <div className="mobile-header-pills" aria-label="Quick mobile controls">
            <button
              type="button"
              className={`mobile-top-pill ${leftOpen ? 'is-active' : ''}`}
              aria-pressed={leftOpen}
              onClick={onToggleLeft}
            >
              Spaces
            </button>
            <button
              type="button"
              className={`mobile-top-pill ${measureActive ? 'is-active' : ''}`}
              aria-pressed={measureActive}
              disabled={!session?.measurements}
              onClick={onToggleMeasure}
            >
              Measure
            </button>
            {usdzHref ? (
              <a rel="ar" href={usdzHref} className="mobile-top-pill">
                AR
              </a>
            ) : (
              <button
                type="button"
                className={`mobile-top-pill ${rightOpen ? 'is-active' : ''}`}
                aria-pressed={rightOpen}
                onClick={onToggleRight}
              >
                AR
              </button>
            )}
          </div>
        ) : null}

        <div
          className="calm-pill-group unit-toggle desktop-only-control"
          role="group"
          aria-label="Measurement units"
        >
          <button
            type="button"
            aria-pressed={unitSystem === 'metric'}
            className={`calm-pill-btn calm-pill-sm ${unitSystem === 'metric' ? 'is-active' : ''}`}
            onClick={() => onUnitSystemChange('metric')}
          >
            Metric m
          </button>
          <button
            type="button"
            aria-pressed={unitSystem === 'imperial'}
            className={`calm-pill-btn calm-pill-sm ${unitSystem === 'imperial' ? 'is-active' : ''}`}
            onClick={() => onUnitSystemChange('imperial')}
          >
            Imperial ft
          </button>
        </div>

        {mode === 'studio' ? (
          <>
            <div className="export-wrapper desktop-only-control" ref={exportRef}>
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
                  {onSaveSnapshot ? (
                    <button
                      type="button"
                      role="menuitem"
                      className="export-menu-btn"
                      onClick={() => {
                        setExportOpen(false);
                        onSaveSnapshot();
                      }}
                    >
                      <span>Save Photo</span>
                      <span className="mono-muted">.png</span>
                    </button>
                  ) : null}
                </div>
              ) : null}
            </div>

            <button
              type="button"
              className={`icon-btn desktop-only-control ${rightOpen ? 'is-active' : ''}`}
              onClick={onToggleRight}
              aria-label="Toggle metrics drawer"
              aria-pressed={rightOpen}
              title="Toggle metrics drawer"
            >
              <PanelRightIcon />
            </button>
          </>
        ) : null}
      </div>
    </header>
  );
}
