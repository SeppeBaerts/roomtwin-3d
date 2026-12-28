import { resolveApiUrl } from '../api/client';
import type { CameraViewFrame, PhotoOverlayStyle } from '../types/contracts';
import { computeVerticalFovDeg } from '../utils/geometry';

export type PhotoFitMode = 'cover' | 'contain';

interface PhotoOverlayBarProps {
  frames: CameraViewFrame[];
  activeFrameId: string | null;
  onSelectFrame: (frameId: string) => void;
  overlayStyle: PhotoOverlayStyle;
  onOverlayStyleChange: (style: PhotoOverlayStyle) => void;
  opacity: number;
  onOpacityChange: (opacity: number) => void;
  fitMode: PhotoFitMode;
  onFitModeChange: (mode: PhotoFitMode) => void;
}

export function PhotoOverlayBar({
  frames,
  activeFrameId,
  onSelectFrame,
  overlayStyle,
  onOverlayStyleChange,
  opacity,
  onOpacityChange,
  fitMode,
  onFitModeChange,
}: PhotoOverlayBarProps) {
  if (frames.length === 0) return null;

  const activeFrame = frames.find((f) => f.frame_id === activeFrameId) ?? frames[0];
  const vfov = computeVerticalFovDeg(activeFrame.intrinsics.fy, activeFrame.intrinsics.height);

  return (
    <div className="photo-overlay-bar" role="region" aria-label="Photo to 3D alignment controls">
      <div className="photo-controls-row">
        <div className="segmented-control" role="group" aria-label="Overlay mode">
          <button
            type="button"
            className={`segmented-btn ${overlayStyle === 'crossfade' ? 'is-active' : ''}`}
            aria-pressed={overlayStyle === 'crossfade'}
            onClick={() => onOverlayStyleChange('crossfade')}
          >
            Crossfade
          </button>
          <button
            type="button"
            className={`segmented-btn ${overlayStyle === 'split' ? 'is-active' : ''}`}
            aria-pressed={overlayStyle === 'split'}
            onClick={() => onOverlayStyleChange('split')}
          >
            Split Wipe
          </button>
        </div>

        <div className="segmented-control" role="group" aria-label="Photo framing">
          <button
            type="button"
            className={`segmented-btn photo-fit-btn ${fitMode === 'contain' ? 'is-active' : ''}`}
            aria-pressed={fitMode === 'contain'}
            onClick={() => onFitModeChange('contain')}
          >
            Fit
          </button>
          <button
            type="button"
            className={`segmented-btn photo-fit-btn ${fitMode === 'cover' ? 'is-active' : ''}`}
            aria-pressed={fitMode === 'cover'}
            onClick={() => onFitModeChange('cover')}
          >
            Fill
          </button>
        </div>

        {overlayStyle === 'crossfade' ? (
          <label className="photo-slider-label">
            <span>Opacity</span>
            <input
              type="range"
              min={0}
              max={100}
              step={1}
              value={Math.round(opacity * 100)}
              onChange={(e) => onOpacityChange(Number(e.target.value) / 100)}
            />
            <span className="mono-value">{Math.round(opacity * 100)}%</span>
          </label>
        ) : null}

        <span className="photo-fov-readout desktop-only-inline mono-muted">
          VFOV {vfov.toFixed(1)} deg | {activeFrame.intrinsics.width}x{activeFrame.intrinsics.height}
        </span>
      </div>

      <div className="photo-frame-strip" role="listbox" aria-label="Captured camera frames">
        {frames.map((frame, idx) => {
          const selected = frame.frame_id === activeFrame.frame_id;
          const shotLabel = `Shot ${idx + 1}`;
          return (
            <button
              key={frame.frame_id}
              type="button"
              role="option"
              aria-selected={selected}
              className={`photo-thumb-btn ${selected ? 'is-active' : ''}`}
              onClick={() => onSelectFrame(frame.frame_id)}
              title={`${shotLabel} (${frame.frame_id})`}
            >
              <img src={resolveApiUrl(frame.image_url)} alt="" loading="lazy" />
              <span className="photo-thumb-label mono-muted">{shotLabel}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
