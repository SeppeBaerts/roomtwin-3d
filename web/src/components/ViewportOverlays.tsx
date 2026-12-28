import type { ProjectedLabel } from '../types/contracts';

interface ViewportOverlaysProps {
  labels: ProjectedLabel[];
}

export function ViewportOverlays({ labels }: ViewportOverlaysProps) {
  if (labels.length === 0) return null;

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
    </div>
  );
}
