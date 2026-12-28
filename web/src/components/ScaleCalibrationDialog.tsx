import { useEffect, useRef, useState, type FormEvent } from 'react';
import type {
  CalibrateScaleRequest,
  MeasurementAnnotation,
  RoomMeasurements,
  UnitSystem,
} from '../types/contracts';
import {
  formatLength,
  formatLengthValue,
  parseDistanceInputToMeters,
} from '../utils/units';
import { CloseIcon } from './Icons';

interface ScaleCalibrationDialogProps {
  open: boolean;
  onClose: () => void;
  measurements: RoomMeasurements | null;
  annotations: MeasurementAnnotation[];
  unitSystem: UnitSystem;
  submitting: boolean;
  error: string | null;
  onSubmit: (req: CalibrateScaleRequest) => void;
}

export function ScaleCalibrationDialog({
  open,
  onClose,
  measurements,
  annotations,
  unitSystem,
  submitting,
  error,
  onSubmit,
}: ScaleCalibrationDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [sourceKind, setSourceKind] = useState<'wall' | 'annotation'>('wall');
  const [selectedWallId, setSelectedWallId] = useState<string>('');
  const [selectedAnnId, setSelectedAnnId] = useState<string>('');
  const [distanceInput, setDistanceInput] = useState<string>('');
  const [localError, setLocalError] = useState<string | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open) {
      const walls = measurements?.walls ?? [];
      setSelectedWallId((prev) =>
        walls.some((w) => w.wall_id === prev) ? prev : (walls[0]?.wall_id ?? ''),
      );
      if (annotations.length > 0 && !annotations.some((a) => a.annotation_id === selectedAnnId)) {
        setSelectedAnnId(annotations[0].annotation_id);
      }
      setLocalError(null);
      if (typeof dialog.showModal === 'function') {
        if (!dialog.open) dialog.showModal();
      } else {
        dialog.setAttribute('open', '');
      }
    } else {
      if (typeof dialog.close === 'function' && dialog.open) {
        dialog.close();
      } else {
        dialog.removeAttribute('open');
      }
    }
  }, [open, measurements, annotations, selectedAnnId]);

  const handleNativeClose = () => {
    if (dialogRef.current) {
      dialogRef.current.returnValue = '';
    }
    if (open) onClose();
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    const meters = parseDistanceInputToMeters(distanceInput, unitSystem);
    if (meters === null || meters < 0.1 || meters > 50.0) {
      setLocalError(
        unitSystem === 'metric'
          ? 'Enter a real-world distance between 0.10 m and 50.00 m.'
          : 'Enter a real-world distance between 0.33 ft and 164.0 ft.',
      );
      return;
    }

    if (sourceKind === 'annotation' && annotations.length > 0) {
      const ann = annotations.find((a) => a.annotation_id === selectedAnnId) ?? annotations[0];
      setLocalError(null);
      onSubmit({
        point_a: ann.snapped_point_a,
        point_b: ann.snapped_point_b,
        known_distance_m: Number(meters.toFixed(4)),
      });
      return;
    }

    const wallId = selectedWallId || measurements?.walls[0]?.wall_id;
    if (!wallId) {
      setLocalError('Select a wall or laser measurement segment to calibrate.');
      return;
    }
    setLocalError(null);
    onSubmit({
      wall_id: wallId,
      known_distance_m: Number(meters.toFixed(4)),
    });
  };

  const selectedWall = measurements?.walls.find((w) => w.wall_id === selectedWallId);
  const selectedAnn = annotations.find((a) => a.annotation_id === selectedAnnId);

  return (
    <dialog
      ref={dialogRef}
      className="studio-dialog"
      aria-labelledby="calibrate-dialog-title"
      onClose={handleNativeClose}
    >
      <div className="dialog-header">
        <h2 id="calibrate-dialog-title" className="dialog-title">
          Calibrate Metric Scale
        </h2>
        <button
          type="button"
          className="icon-btn icon-btn-sm"
          onClick={onClose}
          aria-label="Close scale calibration dialog"
        >
          <CloseIcon width={14} height={14} />
        </button>
      </div>

      <form className="dialog-body" onSubmit={handleSubmit}>
        <p className="muted-copy">
          Match one reconstructed wall or measured laser span to its true physical length to rescale
          all artifacts and dimensions.
        </p>

        <div className="segmented-control full-width" role="group" aria-label="Reference segment source">
          <button
            type="button"
            className={`segmented-btn ${sourceKind === 'wall' ? 'is-active' : ''}`}
            aria-pressed={sourceKind === 'wall'}
            onClick={() => setSourceKind('wall')}
          >
            Wall Span
          </button>
          <button
            type="button"
            className={`segmented-btn ${sourceKind === 'annotation' ? 'is-active' : ''}`}
            aria-pressed={sourceKind === 'annotation'}
            disabled={annotations.length === 0}
            onClick={() => setSourceKind('annotation')}
          >
            Measured Segment
          </button>
        </div>

        {sourceKind === 'wall' ? (
          <label className="field-label">
            <span>Reference Wall</span>
            <select
              className="studio-select"
              value={selectedWallId}
              onChange={(e) => setSelectedWallId(e.target.value)}
            >
              {(measurements?.walls ?? []).map((wall) => (
                <option key={wall.wall_id} value={wall.wall_id}>
                  {wall.label ?? wall.wall_id} (current {formatLength(wall.length_m, unitSystem)})
                </option>
              ))}
            </select>
          </label>
        ) : (
          <label className="field-label">
            <span>Reference Measurement</span>
            <select
              className="studio-select"
              value={selectedAnnId}
              onChange={(e) => setSelectedAnnId(e.target.value)}
            >
              {annotations.map((ann) => (
                <option key={ann.annotation_id} value={ann.annotation_id}>
                  {ann.label} (current {formatLength(ann.distance_m, unitSystem)})
                </option>
              ))}
            </select>
          </label>
        )}

        <label className="field-label">
          <span>True Distance ({unitSystem === 'metric' ? 'meters' : 'feet'})</span>
          <input
            type="number"
            step="0.01"
            min={unitSystem === 'metric' ? '0.1' : '0.33'}
            max={unitSystem === 'metric' ? '50' : '164'}
            className="studio-input mono-value"
            placeholder={formatLengthValue(
              sourceKind === 'wall' && selectedWall
                ? selectedWall.length_m
                : selectedAnn
                  ? selectedAnn.distance_m
                  : 5.4,
              unitSystem,
            ).toFixed(2)}
            value={distanceInput}
            onChange={(e) => setDistanceInput(e.target.value)}
            autoFocus
            required
          />
        </label>

        {localError || error ? (
          <p className="inline-error-text" role="alert">
            {localError ?? error}
          </p>
        ) : null}

        <div className="dialog-actions">
          <button type="button" className="btn-secondary" onClick={onClose}>
            Cancel
          </button>
          <button type="submit" className="btn-primary" disabled={submitting}>
            {submitting ? 'Rescaling...' : 'Apply Calibration'}
          </button>
        </div>
      </form>
    </dialog>
  );
}
