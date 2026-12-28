import type {
  ApiErrorEnvelope,
  CalibrateScaleRequest,
  DatasetId,
  DatasetsResponse,
  HealthResponse,
  MeasureRequest,
  MeasurementAnnotation,
  ReconstructionResult,
  SensorMode,
  SessionsListResponse,
} from '../types/contracts';

const DEFAULT_BASE_URL = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? '';

export class ApiError extends Error {
  public readonly status: number;
  public readonly code: string;
  public readonly details?: Record<string, unknown> | null;

  constructor(
    status: number,
    code: string,
    message: string,
    details?: Record<string, unknown> | null,
  ) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

export function resolveApiUrl(path: string, baseUrl = DEFAULT_BASE_URL): string {
  if (/^https?:\/\//i.test(path)) return path;
  const cleanBase = baseUrl.replace(/\/+$/, '');
  const cleanPath = path.startsWith('/') ? path : `/${path}`;
  return `${cleanBase}${cleanPath}`;
}

export function resolveArtifactUrl(
  path: string,
  revision?: number | null,
  baseUrl = DEFAULT_BASE_URL,
): string {
  const resolved = resolveApiUrl(path, baseUrl);
  if (revision === undefined || revision === null || !Number.isFinite(revision)) {
    return resolved;
  }
  const sep = resolved.includes('?') ? '&' : '?';
  return `${resolved}${sep}rev=${encodeURIComponent(String(revision))}`;
}

async function parseErrorResponse(res: Response): Promise<ApiError> {
  let code = `HTTP_${res.status}`;
  let message = res.statusText || `Request failed with status ${res.status}`;
  let details: Record<string, unknown> | null | undefined;
  try {
    const body = (await res.json()) as Partial<ApiErrorEnvelope> & { detail?: string };
    if (body?.error?.code) code = body.error.code;
    if (body?.error?.message) message = body.error.message;
    else if (typeof body?.detail === 'string') message = body.detail;
    details = body?.error?.details ?? null;
  } catch {
    // Response body is not JSON; keep HTTP status text
  }
  return new ApiError(res.status, code, message, details);
}

async function requestJson<T>(
  path: string,
  init?: RequestInit,
  baseUrl = DEFAULT_BASE_URL,
): Promise<T> {
  const res = await fetch(resolveApiUrl(path, baseUrl), init);
  if (!res.ok) {
    throw await parseErrorResponse(res);
  }
  return (await res.json()) as T;
}

export interface UploadSessionPayload {
  frames: File[];
  depthMaps?: File[];
  manifest?: File | string;
  name?: string;
  sensorMode?: SensorMode;
  scaleReferenceM?: number | null;
}

export const apiClient = {
  getHealth(baseUrl = DEFAULT_BASE_URL): Promise<HealthResponse> {
    return requestJson<HealthResponse>('/api/health', undefined, baseUrl);
  },

  getDatasets(baseUrl = DEFAULT_BASE_URL): Promise<DatasetsResponse> {
    return requestJson<DatasetsResponse>('/api/datasets', undefined, baseUrl);
  },

  getDatasetFrameUrl(datasetId: DatasetId, frameId: string, baseUrl = DEFAULT_BASE_URL): string {
    return resolveApiUrl(
      `/api/datasets/${encodeURIComponent(datasetId)}/frames/${encodeURIComponent(frameId)}`,
      baseUrl,
    );
  },

  listSessions(limit = 50, baseUrl = DEFAULT_BASE_URL): Promise<SessionsListResponse> {
    const clamped = Math.max(1, Math.min(200, Math.round(limit)));
    return requestJson<SessionsListResponse>(`/api/sessions?limit=${clamped}`, undefined, baseUrl);
  },

  getSession(sessionId: string, baseUrl = DEFAULT_BASE_URL): Promise<ReconstructionResult> {
    return requestJson<ReconstructionResult>(
      `/api/sessions/${encodeURIComponent(sessionId)}`,
      undefined,
      baseUrl,
    );
  },

  createSessionFromDataset(
    datasetId: DatasetId,
    options: {
      mode: 'lidar_rgbd' | 'rgb_only';
      scale_reference_m?: number | null;
      name?: string;
    },
    baseUrl = DEFAULT_BASE_URL,
  ): Promise<ReconstructionResult> {
    return requestJson<ReconstructionResult>(
      `/api/sessions/from-dataset/${encodeURIComponent(datasetId)}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          mode: options.mode,
          scale_reference_m: options.scale_reference_m ?? null,
          name: options.name ?? undefined,
        }),
      },
      baseUrl,
    );
  },

  createSessionFromUpload(
    payload: UploadSessionPayload,
    baseUrl = DEFAULT_BASE_URL,
  ): Promise<ReconstructionResult> {
    const form = new FormData();
    payload.frames.forEach((file) => form.append('frames', file));
    payload.depthMaps?.forEach((file) => form.append('depth_maps', file));
    if (payload.manifest !== undefined) {
      form.append('manifest', payload.manifest);
    }
    if (payload.name && payload.name.trim()) {
      form.append('name', payload.name.trim());
    }
    if (payload.sensorMode) {
      form.append('sensor_mode', payload.sensorMode);
    }
    if (
      payload.scaleReferenceM !== null &&
      payload.scaleReferenceM !== undefined &&
      Number.isFinite(payload.scaleReferenceM) &&
      payload.scaleReferenceM > 0
    ) {
      form.append('scale_reference_m', String(payload.scaleReferenceM));
    }
    return requestJson<ReconstructionResult>(
      '/api/sessions',
      {
        method: 'POST',
        body: form,
      },
      baseUrl,
    );
  },

  measurePoints(
    sessionId: string,
    body: MeasureRequest,
    baseUrl = DEFAULT_BASE_URL,
  ): Promise<MeasurementAnnotation> {
    return requestJson<MeasurementAnnotation>(
      `/api/sessions/${encodeURIComponent(sessionId)}/measure`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      },
      baseUrl,
    );
  },

  calibrateScale(
    sessionId: string,
    body: CalibrateScaleRequest,
    baseUrl = DEFAULT_BASE_URL,
  ): Promise<ReconstructionResult> {
    return requestJson<ReconstructionResult>(
      `/api/sessions/${encodeURIComponent(sessionId)}/calibrate-scale`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      },
      baseUrl,
    );
  },
};

export interface SessionSubscriptionCallbacks {
  onUpdate: (result: ReconstructionResult) => void;
  onComplete: (result: ReconstructionResult) => void;
  onError: (err: Error) => void;
}

export interface SessionSubscriptionOptions {
  baseUrl?: string;
  pollIntervalMs?: number;
  disableSse?: boolean;
}

/**
 * Subscribes to live reconstruction progress via SSE (`/api/sessions/{id}/events`)
 * and gracefully falls back to polling `GET /api/sessions/{id}` if SSE is unavailable
 * or disconnects prematurely.
 */
export function subscribeToSession(
  sessionId: string,
  callbacks: SessionSubscriptionCallbacks,
  options: SessionSubscriptionOptions = {},
): () => void {
  const baseUrl = options.baseUrl ?? DEFAULT_BASE_URL;
  const pollIntervalMs = options.pollIntervalMs ?? 600;
  let closed = false;
  let eventSource: EventSource | null = null;
  let pollTimer: ReturnType<typeof setTimeout> | null = null;
  let pollingActive = false;

  const cleanup = () => {
    closed = true;
    if (eventSource) {
      eventSource.close();
      eventSource = null;
    }
    if (pollTimer) {
      clearTimeout(pollTimer);
      pollTimer = null;
    }
  };

  const handlePayload = (result: ReconstructionResult) => {
    if (closed) return;
    callbacks.onUpdate(result);
    if (result.status === 'completed') {
      cleanup();
      callbacks.onComplete(result);
    } else if (result.status === 'failed') {
      cleanup();
      callbacks.onError(
        new ApiError(
          500,
          result.error?.code ?? 'RECONSTRUCTION_FAILED',
          result.error?.message ?? 'Reconstruction pipeline failed.',
          result.error?.details ?? null,
        ),
      );
    }
  };

  const schedulePoll = () => {
    if (closed) return;
    pollTimer = setTimeout(async () => {
      if (closed) return;
      try {
        const result = await apiClient.getSession(sessionId, baseUrl);
        handlePayload(result);
        if (!closed) {
          schedulePoll();
        }
      } catch (err) {
        if (!closed) {
          cleanup();
          callbacks.onError(err instanceof Error ? err : new Error(String(err)));
        }
      }
    }, pollIntervalMs);
  };

  const startPollingFallback = () => {
    if (closed || pollingActive) return;
    pollingActive = true;
    if (eventSource) {
      eventSource.close();
      eventSource = null;
    }
    schedulePoll();
  };

  const hasEventSource = typeof EventSource !== 'undefined' && !options.disableSse;
  if (hasEventSource) {
    try {
      const sseUrl = resolveApiUrl(
        `/api/sessions/${encodeURIComponent(sessionId)}/events`,
        baseUrl,
      );
      eventSource = new EventSource(sseUrl);
      const onProgress = (evt: Event) => {
        if (closed) return;
        const messageEvent = evt as MessageEvent<string>;
        try {
          const parsed = JSON.parse(messageEvent.data) as ReconstructionResult;
          handlePayload(parsed);
        } catch {
          // Malformed event frame; switch to polling for canonical JSON
          startPollingFallback();
        }
      };
      eventSource.addEventListener('progress', onProgress);
      eventSource.onmessage = onProgress;
      eventSource.onerror = () => {
        if (!closed) {
          startPollingFallback();
        }
      };
    } catch {
      startPollingFallback();
    }
  } else {
    startPollingFallback();
  }

  return cleanup;
}
