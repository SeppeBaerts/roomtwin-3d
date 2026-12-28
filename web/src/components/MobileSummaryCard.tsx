import type { CameraMode, RoomMeasurements, UnitSystem } from '../types/contracts';
import { formatArea, formatLength } from '../utils/units';

interface MobileSummaryCardProps {
  measurements: RoomMeasurements | null;
  cameraMode: CameraMode;
  onCameraModeChange: (mode: CameraMode) => void;
  unitSystem: UnitSystem;
  hasPhotoFrames: boolean;
  onOpenDetails: () => void;
  onOpenScaleCalibration?: () => void;
}

const MOBILE_MODES: Array<{ id: CameraMode; label: string }> = [
  { id: 'fpv', label: 'Walkthrough' },
  { id: 'dollhouse', label: 'Dollhouse' },
  { id: 'topdown', label: 'Floorplan' },
  { id: 'photo', label: 'Photo' },
];

export function MobileSummaryCard({
  measurements,
  cameraMode,
  onCameraModeChange,
  unitSystem,
  hasPhotoFrames,
  onOpenDetails,
  onOpenScaleCalibration,
}: MobileSummaryCardProps) {
  const areaText = measurements
    ? formatArea(measurements.summary.floor_area_m2, unitSystem)
    : '--';
  const heightText = measurements
    ? formatLength(measurements.summary.ceiling_height_m, unitSystem)
    : '--';
  const isUncalibrated = Boolean(measurements && measurements.scale_calibrated === false);

  return (
    <section className="mobile-summary-card" aria-label="Room summary and view modes">
      {isUncalibrated ? (
        <button
          type="button"
          className="mobile-uncalibrated-pill"
          onClick={onOpenScaleCalibration ?? onOpenDetails}
        >
          Approx. scale {'\u00b7'} Calibrate
        </button>
      ) : null}

      <div className="mobile-summary-metrics">
        <button
          type="button"
          className="mobile-metric-tap"
          onClick={onOpenDetails}
          aria-label="Open room details and measurements"
        >
          <span className="mobile-metric-value mono-value">{areaText}</span>
          <span className="mobile-metric-label">Floor Area</span>
        </button>

        <span className="mobile-metric-divider" aria-hidden="true" />

        <button
          type="button"
          className="mobile-metric-tap"
          onClick={onOpenDetails}
          aria-label="Open ceiling height and room details"
        >
          <span className="mobile-metric-value mono-value">{heightText}</span>
          <span className="mobile-metric-label">Ceiling Height</span>
        </button>
      </div>

      <div className="mobile-mode-bar" role="tablist" aria-label="Mobile camera view mode">
        {MOBILE_MODES.map((item) => {
          const disabled = item.id === 'photo' && !hasPhotoFrames;
          const active = cameraMode === item.id;
          return (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={active}
              disabled={disabled}
              className={`mobile-mode-btn ${active ? 'is-active' : ''}`}
              onClick={() => onCameraModeChange(item.id)}
            >
              {item.label}
            </button>
          );
        })}
      </div>
    </section>
  );
}
