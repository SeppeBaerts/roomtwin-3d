import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  ApiError,
  apiClient,
  resolveApiUrl,
  resolveArtifactUrl,
  subscribeToSession,
} from '../api/client';
import type { ReconstructionResult } from '../types/contracts';

function makeResult(overrides: Partial<ReconstructionResult> = {}): ReconstructionResult {
  return {
    schema_version: '1.0.0',
    session_id: 'ses_test_01',
    name: 'Test Room',
    dataset_id: 'modern_living_room',
    sensor_mode: 'lidar_rgbd',
    status: 'processing',
    current_stage: 'fusing_geometry',
    progress_pct: 48,
    scale_calibrated: true,
    scale_factor: 1.0,
    frame_count: 12,
    stage_timings_ms: { ingesting: 120 },
    warnings: [],
    created_at: '2026-12-28T00:00:00Z',
    updated_at: '2026-12-28T00:00:01Z',
    ...overrides,
  };
}

describe('apiClient and SSE/polling subscription', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('resolves relative, absolute, and revisioned artifact URLs safely', () => {
    expect(resolveApiUrl('/api/datasets', '')).toBe('/api/datasets');
    expect(resolveApiUrl('api/health', 'http://127.0.0.1:8000/')).toBe(
      'http://127.0.0.1:8000/api/health',
    );
    expect(resolveApiUrl('https://cdn.example.com/a.glb', 'http://127.0.0.1:8000')).toBe(
      'https://cdn.example.com/a.glb',
    );
    expect(resolveArtifactUrl('/api/sessions/ses_1/artifacts/room.glb', 2, 'http://127.0.0.1:8000')).toBe(
      'http://127.0.0.1:8000/api/sessions/ses_1/artifacts/room.glb?rev=2',
    );
    expect(resolveArtifactUrl('/api/sessions/ses_1/artifacts/room.glb?dl=1', 3, '')).toBe(
      '/api/sessions/ses_1/artifacts/room.glb?dl=1&rev=3',
    );
    expect(resolveArtifactUrl('/api/sessions/ses_1/artifacts/room.glb', undefined, '')).toBe(
      '/api/sessions/ses_1/artifacts/room.glb',
    );
  });

  it('parses standard backend error envelopes into ApiError', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            error: {
              code: 'INVALID_CAPTURE_BUNDLE',
              message: 'At least 3 RGB frames are required.',
              details: { received_frames: 1 },
            },
          }),
          { status: 400, headers: { 'Content-Type': 'application/json' } },
        ),
      ),
    );

    await expect(apiClient.getDatasets()).rejects.toMatchObject({
      name: 'ApiError',
      status: 400,
      code: 'INVALID_CAPTURE_BUNDLE',
      message: 'At least 3 RGB frames are required.',
    });
    expect(new ApiError(404, 'NOT_FOUND', 'missing').status).toBe(404);
  });

  it('sends multipart upload FormData with frames, depth maps, manifest, and scale reference', async () => {
    const fetchSpy = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(makeResult({ status: 'queued', current_stage: 'queued', progress_pct: 0 })), {
        status: 202,
      }),
    );
    vi.stubGlobal('fetch', fetchSpy);

    const frames = [0, 1, 2].map(
      (i) => new File(['img'], `frame_${i}.jpg`, { type: 'image/jpeg' }),
    );
    const depthMaps = [new File(['dep'], 'frame_0_depth.png', { type: 'image/png' })];
    const manifest = new File(['{}'], 'manifest.json', { type: 'application/json' });

    const res = await apiClient.createSessionFromUpload({
      frames,
      depthMaps,
      manifest,
      name: 'Kitchen Scan',
      sensorMode: 'lidar_rgbd',
      scaleReferenceM: 2.7,
    });

    expect(res.status).toBe('queued');
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    const [url, init] = fetchSpy.mock.calls[0] as [string, RequestInit];
    expect(url).toBe('/api/sessions');
    expect(init.method).toBe('POST');
    const body = init.body as FormData;
    expect(body.getAll('frames')).toHaveLength(3);
    expect(body.getAll('depth_maps')).toHaveLength(1);
    expect(body.get('manifest')).toBeTruthy();
    expect(body.get('name')).toBe('Kitchen Scan');
    expect(body.get('sensor_mode')).toBe('lidar_rgbd');
    expect(body.get('scale_reference_m')).toBe('2.7');
  });

  it('streams SSE progress events and completes cleanly', async () => {
    class MockEventSource {
      static latest: MockEventSource | null = null;
      private listeners = new Map<string, Array<(e: Event) => void>>();
      public onmessage: ((e: MessageEvent) => void) | null = null;
      public onerror: (() => void) | null = null;
      public closed = false;
      constructor(public url: string) {
        MockEventSource.latest = this;
      }
      addEventListener(type: string, cb: (e: Event) => void) {
        const list = this.listeners.get(type) ?? [];
        list.push(cb);
        this.listeners.set(type, list);
      }
      emit(type: string, data: unknown) {
        const evt = { data: JSON.stringify(data) } as MessageEvent<string>;
        for (const cb of this.listeners.get(type) ?? []) cb(evt);
      }
      close() {
        this.closed = true;
      }
    }

    vi.stubGlobal('EventSource', MockEventSource);
    const onUpdate = vi.fn();
    const onComplete = vi.fn();
    const onError = vi.fn();

    subscribeToSession('ses_test_01', { onUpdate, onComplete, onError });
    expect(MockEventSource.latest?.url).toBe('/api/sessions/ses_test_01/events');

    MockEventSource.latest?.emit('progress', makeResult({ progress_pct: 62 }));
    MockEventSource.latest?.emit(
      'progress',
      makeResult({ status: 'completed', current_stage: 'completed', progress_pct: 100 }),
    );

    expect(onUpdate).toHaveBeenCalledTimes(2);
    expect(onComplete).toHaveBeenCalledTimes(1);
    expect(onError).not.toHaveBeenCalled();
    expect(MockEventSource.latest?.closed).toBe(true);
  });

  it('falls back to polling when EventSource emits an error', async () => {
    vi.useFakeTimers();
    class FailingEventSource {
      public onerror: (() => void) | null = null;
      public onmessage: ((e: MessageEvent) => void) | null = null;
      constructor(public url: string) {
        setTimeout(() => this.onerror?.(), 10);
      }
      addEventListener() {}
      close() {}
    }

    vi.stubGlobal('EventSource', FailingEventSource);
    const fetchSpy = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify(makeResult({ progress_pct: 80 })), { status: 200 }),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify(
            makeResult({ status: 'completed', current_stage: 'completed', progress_pct: 100 }),
          ),
          { status: 200 },
        ),
      );
    vi.stubGlobal('fetch', fetchSpy);

    const onUpdate = vi.fn();
    const onComplete = vi.fn();
    const onError = vi.fn();

    const unsubscribe = subscribeToSession(
      'ses_test_01',
      { onUpdate, onComplete, onError },
      { pollIntervalMs: 50 },
    );

    await vi.advanceTimersByTimeAsync(200);
    unsubscribe();

    expect(fetchSpy).toHaveBeenCalledTimes(2);
    expect(onComplete).toHaveBeenCalledTimes(1);
    expect(onError).not.toHaveBeenCalled();
    vi.useRealTimers();
  });
});
