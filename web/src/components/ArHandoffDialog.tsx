import { useEffect, useMemo, useRef } from 'react';
import { generateQrCode } from '../utils/qrCode';
import { CloseIcon } from './Icons';

interface ArHandoffDialogProps {
  open: boolean;
  onClose: () => void;
  roomTitle: string;
  roomUrl: string;
  usdzHref: string | null;
  glbHref: string | null;
  sceneViewerHref: string | null;
}

export function isLoopbackUrl(rawUrl: string): boolean {
  try {
    const parsed = new URL(rawUrl);
    const host = parsed.hostname.toLowerCase();
    return host === 'localhost' || host === '127.0.0.1' || host === '[::1]' || host === '::1';
  } catch {
    return false;
  }
}

export function ArHandoffDialog({
  open,
  onClose,
  roomTitle,
  roomUrl,
  usdzHref,
  glbHref,
  sceneViewerHref,
}: ArHandoffDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);

  const qr = useMemo(() => generateQrCode(roomUrl), [roomUrl]);
  const loopback = useMemo(() => isLoopbackUrl(roomUrl), [roomUrl]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open) {
      if (typeof dialog.showModal === 'function') {
        if (!dialog.open) dialog.showModal();
      } else {
        dialog.setAttribute('open', '');
      }
    } else if (typeof dialog.close === 'function' && dialog.open) {
      dialog.close();
    } else {
      dialog.removeAttribute('open');
    }
  }, [open]);

  // Progressive fallback for browsers lacking native closedby="any" light-dismiss (e.g., Safari)
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (typeof HTMLDialogElement !== 'undefined' && 'closedBy' in HTMLDialogElement.prototype) {
      return;
    }

    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    const onPointerDown = (e: PointerEvent) => {
      pressedOutside = isOutside(e);
    };
    const onPointerUp = (e: PointerEvent) => {
      if (pressedOutside && isOutside(e) && dialog.open) {
        dialog.close();
      }
      pressedOutside = false;
    };
    dialog.addEventListener('pointerdown', onPointerDown);
    dialog.addEventListener('pointerup', onPointerUp);
    return () => {
      dialog.removeEventListener('pointerdown', onPointerDown);
      dialog.removeEventListener('pointerup', onPointerUp);
    };
  }, []);

  const handleNativeClose = () => {
    if (dialogRef.current) {
      dialogRef.current.returnValue = '';
    }
    if (open) onClose();
  };

  const quietZone = 4;
  const viewSize = qr.size + quietZone * 2;

  return (
    <dialog
      ref={dialogRef}
      className="studio-dialog ar-handoff-dialog"
      aria-labelledby="ar-handoff-title"
      onClose={handleNativeClose}
      {...({ closedby: 'any' } as Record<string, string>)}
    >
      <div className="dialog-header">
        <h2 id="ar-handoff-title" className="dialog-title">
          Send to Phone AR
        </h2>
        <button
          type="button"
          className="icon-btn icon-btn-sm"
          onClick={onClose}
          aria-label="Close Send to Phone AR dialog"
          autoFocus
        >
          <CloseIcon width={14} height={14} />
        </button>
      </div>

      <div className="dialog-body ar-handoff-body">
        <p className="muted-copy ar-handoff-copy">
          Scan with your iPhone or Android camera to open {roomTitle} at true 1:1 scale in your
          space.
        </p>

        <div className="ar-qr-frame">
          <svg
            className="ar-qr-svg"
            viewBox={`0 0 ${viewSize} ${viewSize}`}
            role="img"
            aria-label={`QR code linking to ${roomTitle}`}
            shapeRendering="crispEdges"
          >
            <rect width={viewSize} height={viewSize} fill="#ffffff" />
            <g transform={`translate(${quietZone} ${quietZone})`}>
              <path d={qr.pathD} fill="#1c1b19" />
            </g>
          </svg>
        </div>

        <p className="ar-qr-url mono-muted" title={roomUrl}>
          {roomUrl}
        </p>

        {loopback ? (
          <p className="ar-qr-loopback-note">
            Localhost URL detected -- open via your LAN IP or deployed URL to scan from a phone.
          </p>
        ) : null}

        <div className="ar-handoff-actions">
          {usdzHref ? (
            <a
              rel="ar"
              href={usdzHref}
              className="btn-primary btn-sm ar-link-btn full-width"
            >
              View in AR (iOS)
            </a>
          ) : null}
          {sceneViewerHref ? (
            <a
              href={sceneViewerHref}
              target="_blank"
              rel="noopener noreferrer"
              className="btn-secondary btn-sm ar-link-btn full-width"
            >
              View in AR (Android)
            </a>
          ) : null}
          <div className="ar-download-row">
            {usdzHref ? (
              <a href={usdzHref} download className="ar-download-link">
                Download .usdz
              </a>
            ) : null}
            {glbHref ? (
              <a href={glbHref} download className="ar-download-link">
                Download .glb
              </a>
            ) : null}
          </div>
        </div>
      </div>
    </dialog>
  );
}
