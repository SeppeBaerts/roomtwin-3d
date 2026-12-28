import { afterEach, describe, expect, it, vi } from 'vitest';
import type { CameraViewFrame } from '../types/contracts';
import { computeContainedVerticalFovDeg, computeMatchedVerticalFovDeg } from '../utils/geometry';
import { RoomSceneManager } from '../viewer/RoomSceneManager';

const FRAMES: CameraViewFrame[] = [
  {
    frame_id: 'frame_000',
    image_url: '/frames/0.jpg',
    intrinsics: { width: 640, height: 480, fx: 525, fy: 525, cx: 320, cy: 240 },
    pose_c2w_4x4: [1, 0, 0, -1.2, 0, 1, 0, 1.55, 0, 0, 1, 1.8, 0, 0, 0, 1],
  },
  {
    frame_id: 'frame_001',
    image_url: '/frames/1.jpg',
    intrinsics: { width: 640, height: 480, fx: 525, fy: 525, cx: 320, cy: 240 },
    pose_c2w_4x4: [0, 0, 1, 1.6, 0, 1, 0, 1.48, -1, 0, 0, 0.9, 0, 0, 0, 1],
  },
];

describe('RoomSceneManager instant Photo Match snap', () => {
  let manager: RoomSceneManager | null = null;

  afterEach(() => {
    manager?.dispose();
    manager = null;
    vi.restoreAllMocks();
  });

  it('snaps immediately to exact pose_c2w and vfov when entering Photo Match, and animates only when switching shots inside Photo Match', () => {
    // Silence missing WebGL warning in jsdom
    vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    if (typeof globalThis.ResizeObserver === 'undefined') {
      globalThis.ResizeObserver = class {
        observe() {}
        unobserve() {}
        disconnect() {}
      } as unknown as typeof ResizeObserver;
    }

    const host = document.createElement('div');
    Object.defineProperty(host, 'clientWidth', { value: 390, configurable: true });
    Object.defineProperty(host, 'clientHeight', { value: 600, configurable: true });
    Object.defineProperty(window, 'innerWidth', { value: 390, writable: true, configurable: true });
    Object.defineProperty(window, 'innerHeight', { value: 844, writable: true, configurable: true });

    manager = new RoomSceneManager(host, {});
    manager.setPhotoFrames(FRAMES);

    // Trigger an unrelated camera transition first to ensure entering photo mode cancels any pending cameraAnim
    manager.setCameraMode('fpv');
    manager.setPhotoFrame('frame_001');

    const stateAfterEntry = window.__ROOMTWIN_VIEWER__!.getState();
    const expectedFov = computeContainedVerticalFovDeg(FRAMES[1].intrinsics, 390 / 600);
    expect(stateAfterEntry.cameraMode).toBe('photo');
    expect(stateAfterEntry.cameraPosition[0]).toBeCloseTo(1.6, 3);
    expect(stateAfterEntry.cameraPosition[1]).toBeCloseTo(1.48, 3);
    expect(stateAfterEntry.cameraPosition[2]).toBeCloseTo(0.9, 3);
    expect(stateAfterEntry.cameraFovDeg).toBeCloseTo(expectedFov, 1);

    // Switching shots while ALREADY in Photo Match starts a smooth slerp (camera stays near frame_001 immediately after call)
    manager.setPhotoFrame('frame_000');
    const stateMidSwitch = window.__ROOMTWIN_VIEWER__!.getState();
    expect(stateMidSwitch.cameraPosition[0]).toBeCloseTo(1.6, 2);

    // Toggling to Fill ('cover') snaps immediately to matched cover FOV
    manager.setPhotoFitMode('cover');
    const stateAfterFill = window.__ROOMTWIN_VIEWER__!.getState();
    const expectedCoverFov = computeMatchedVerticalFovDeg(FRAMES[0].intrinsics, 390 / 600);
    expect(stateAfterFill.cameraPosition[0]).toBeCloseTo(-1.2, 3);
    expect(stateAfterFill.cameraFovDeg).toBeCloseTo(expectedCoverFov, 1);
  });
});
