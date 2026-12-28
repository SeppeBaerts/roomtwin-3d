import { ChevronDownIcon, ChevronLeftIcon, ChevronRightIcon, ChevronUpIcon } from './Icons';

interface FpvTouchControlsProps {
  onStep: (forward: number, right: number) => void;
}

export function FpvTouchControls({ onStep }: FpvTouchControlsProps) {
  return (
    <div className="fpv-controls-bar" role="region" aria-label="Walkthrough navigation controls">
      <div className="fpv-dpad">
        <button
          type="button"
          className="icon-btn fpv-btn-up"
          aria-label="Move forward"
          onClick={() => onStep(0.65, 0)}
        >
          <ChevronUpIcon width={15} height={15} />
        </button>
        <button
          type="button"
          className="icon-btn fpv-btn-left"
          aria-label="Strafe left"
          onClick={() => onStep(0, -0.65)}
        >
          <ChevronLeftIcon width={15} height={15} />
        </button>
        <button
          type="button"
          className="icon-btn fpv-btn-down"
          aria-label="Move backward"
          onClick={() => onStep(-0.65, 0)}
        >
          <ChevronDownIcon width={15} height={15} />
        </button>
        <button
          type="button"
          className="icon-btn fpv-btn-right"
          aria-label="Strafe right"
          onClick={() => onStep(0, 0.65)}
        >
          <ChevronRightIcon width={15} height={15} />
        </button>
      </div>
      <span className="fpv-hint mono-muted">WASD / Drag to look / Click floor to teleport</span>
    </div>
  );
}
