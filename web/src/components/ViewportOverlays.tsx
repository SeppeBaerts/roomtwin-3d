import type { ProjectedLabel } from '../types/contracts';

export interface TouchReticleState {
  x: number;
  y: number;
  snapped: boolean;
  targetLabel: string;
  distanceText?: string | null;
}

interface ViewportOverlaysProps {
  labels: ProjectedLabel[];
  touchReticle?: TouchReticleState | null;
}

export function ViewportOverlays({ labels, touchReticle }: ViewportOverlaysProps) {
  if (labels.length === 0 && !touchReticle) return null;

  const loupeY = touchReticle ? Math.max(44, Math.round(touchReticle.y) - 34) : 0;

  return (
    <div className="viewport-labels-layer" aria-hidden="true">
      {labels.map((label) => (
        <div
          key={label.id}
          className={`viewport-pill kind-${label.kind} ${label.snapped ? 'is-snapped' : ''}`}
          style={{
            transform: `translate(${Math.round(label.x)}px, ${Math.round(label.y)}px) translate(-50%, -50%)`,
          }}
        >
          <span className="pill-main mono-value">{label.text}</span>
          {label.subtext ? <span className="pill-sub mono-muted">{label.subtext}</span> : null}
        </div>
      ))}

      {touchReticle ? (
        <>
          <div
            className={`measure-loupe-badge ${touchReticle.snapped ? 'is-snapped' : ''}`}
            data-testid="measure-precision-loupe"
            style={{
              transform: `translate(${Math.round(touchReticle.x)}px, ${loupeY}px) translate(-50%, -100%)`,
            }}
          >
            <span className="loupe-target">{touchReticle.targetLabel}</span>
            {touchReticle.distanceText ? (
              <span className="loupe-distance mono-value">{touchReticle.distanceText}</span>
            ) : null}
          </div>

          <div
            className={`touch-measure-reticle ${touchReticle.snapped ? 'is-snapped' : ''}`}
            style={{
              transform: `translate(${Math.round(touchReticle.x)}px, ${Math.round(touchReticle.y)}px) translate(-50%, -50%)`,
            }}
          >
            <svg
              width="36"
              height="36"
              viewBox="0 0 36 36"
              fill="none"
              aria-hidden="true"
            >
              <circle
                cx="18"
                cy="18"
                r="11"
                stroke="currentColor"
                strokeWidth="1.6"
              />
              <line x1="18" y1="2" x2="18" y2="10" stroke="currentColor" strokeWidth="1.6" />
              <line x1="18" y1="26" x2="18" y2="34" stroke="currentColor" strokeWidth="1.6" />
              <line x1="2" y1="18" x2="10" y2="18" stroke="currentColor" strokeWidth="1.6" />
              <line x1="26" y1="18" x2="34" y2="18" stroke="currentColor" strokeWidth="1.6" />
              <circle cx="18" cy="18" r="2.2" fill="currentColor" />
            </svg>
          </div>
        </>
      ) : null}
    </div>
  );
}
