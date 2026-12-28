import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { DatasetInfo, ReconstructionResult } from '../types/contracts';

const mockCaptureSnapshotDataUrl = vi.fn(() => 'data:image/png;base64,iVBORw0KGgo=');
const mockSetFovDeg = vi.fn();
const mockSetGyroEnabled = vi.fn();

// Mock RoomSceneManager cleanly so jsdom tests run without a GPU/WebGL2 context
vi.mock('../viewer/RoomSceneManager', () => ({
  RoomSceneManager: class MockRoomSceneManager {
    loadSession = vi.fn().mockResolvedValue(undefined);
    clearSession = vi.fn();
    setCameraMode = vi.fn();
    setRenderMode = vi.fn();
    setLighting = vi.fn();
    setExposure = vi.fn();
    setFovDeg = mockSetFovDeg;
    setGyroEnabled = mockSetGyroEnabled;
    captureSnapshotDataUrl = mockCaptureSnapshotDataUrl;
    setCeilingCutaway = vi.fn();
    setShowWallLabels = vi.fn();
    setUnitSystem = vi.fn();
    setMeasureActive = vi.fn();
    setSnapToCorners = vi.fn();
    setAnnotations = vi.fn();
    cancelPendingMeasurement = vi.fn();
    selectEntity = vi.fn();
    setPhotoFrame = vi.fn();
    setPhotoFitMode = vi.fn();
    teleportTo = vi.fn();
    stepMove = vi.fn();
    startGuidedTour = vi.fn().mockReturnValue(true);
    stopGuidedTour = vi.fn();
    isTourActive = vi.fn().mockReturnValue(false);
    dispose = vi.fn();
  },
}));

import { App } from '../App';
import { ArHandoffDialog, isLoopbackUrl } from '../components/ArHandoffDialog';
import { ViewportOverlays } from '../components/ViewportOverlays';

const MOCK_DATASETS: DatasetInfo[] = [
  {
    dataset_id: 'modern_living_room',
    name: 'Modern Living Room',
    description: 'Rectangular living room with south daylight window.',
    layout_type: 'rectangular',
    frame_count: 12,
    supported_modes: ['lidar_rgbd', 'rgb_only'],
    thumbnail_url: '/api/datasets/modern_living_room/frames/frame_000',
    preview_frames: [{ frame_id: 'frame_000', url: '/api/datasets/modern_living_room/frames/frame_000' }],
    ground_truth: {
      floor_area_m2: 22.68,
      perimeter_m: 19.2,
      ceiling_height_m: 2.8,
      volume_m3: 63.5,
      wall_count: 4,
      opening_count: 2,
      furniture_count: 4,
      bounding_box_m: { width_x: 5.4, height_y: 2.8, depth_z: 4.2 },
    },
  },
  {
    dataset_id: 'l_shaped_kitchen',
    name: 'L-Shaped Kitchen',
    description: 'Six-wall L-shaped kitchen with marble island.',
    layout_type: 'l_shaped',
    frame_count: 12,
    supported_modes: ['lidar_rgbd', 'rgb_only'],
    thumbnail_url: '/api/datasets/l_shaped_kitchen/frames/frame_000',
    preview_frames: [{ frame_id: 'frame_000', url: '/api/datasets/l_shaped_kitchen/frames/frame_000' }],
    ground_truth: {
      floor_area_m2: 21.8,
      perimeter_m: 20.4,
      ceiling_height_m: 2.7,
      volume_m3: 58.86,
      wall_count: 6,
      opening_count: 2,
      furniture_count: 4,
      bounding_box_m: { width_x: 5.6, height_y: 2.7, depth_z: 4.6 },
    },
  },
  {
    dataset_id: 'master_bedroom',
    name: 'Master Bedroom',
    description: 'Warm walnut master bedroom with balcony door.',
    layout_type: 'rectangular',
    frame_count: 12,
    supported_modes: ['lidar_rgbd', 'rgb_only'],
    thumbnail_url: '/api/datasets/master_bedroom/frames/frame_000',
    preview_frames: [{ frame_id: 'frame_000', url: '/api/datasets/master_bedroom/frames/frame_000' }],
    ground_truth: {
      floor_area_m2: 18.72,
      perimeter_m: 17.4,
      ceiling_height_m: 2.65,
      volume_m3: 49.61,
      wall_count: 4,
      opening_count: 2,
      furniture_count: 4,
      bounding_box_m: { width_x: 4.8, height_y: 2.65, depth_z: 3.9 },
    },
  },
  {
    dataset_id: 'corner_sunlit_studio',
    name: 'Corner Sunlit Studio',
    description: 'Sunlit corner studio with two adjacent windows and oak desk.',
    layout_type: 'rectangular',
    frame_count: 12,
    supported_modes: ['lidar_rgbd', 'rgb_only'],
    thumbnail_url: '/api/datasets/corner_sunlit_studio/frames/frame_000',
    preview_frames: [{ frame_id: 'frame_000', url: '/api/datasets/corner_sunlit_studio/frames/frame_000' }],
    ground_truth: {
      floor_area_m2: 22.55,
      perimeter_m: 19.2,
      ceiling_height_m: 2.9,
      volume_m3: 65.4,
      wall_count: 4,
      opening_count: 3,
      furniture_count: 4,
      bounding_box_m: { width_x: 5.5, height_y: 2.9, depth_z: 4.1 },
    },
  },
];

const COMPLETED_SESSION: ReconstructionResult = {
  schema_version: '1.0.0',
  session_id: 'ses_living_01',
  name: 'Modern Living Room (LiDAR)',
  dataset_id: 'modern_living_room',
  sensor_mode: 'rgb_only',
  status: 'completed',
  current_stage: 'completed',
  progress_pct: 100,
  scale_calibrated: false,
  scale_factor: 1.0,
  frame_count: 12,
  stage_timings_ms: {
    ingesting: 140,
    estimating_poses: 820,
    fusing_geometry: 510,
    extracting_planes: 360,
    baking_textures: 690,
    synthesizing_pbr: 320,
    exporting_artifacts: 210,
  },
  total_duration_ms: 3050,
  warnings: ['Scale estimated from prior; calibrate against a known wall.'],
  artifacts: {
    glb_url: '/api/sessions/ses_living_01/artifacts/room.glb',
    usdz_url: '/api/sessions/ses_living_01/artifacts/room.usdz',
    ply_url: '/api/sessions/ses_living_01/artifacts/room.ply',
    floorplan_svg_url: '/api/sessions/ses_living_01/artifacts/floorplan.svg',
    measurements_json_url: '/api/sessions/ses_living_01/artifacts/measurements.json',
    preview_frames: [
      {
        frame_id: 'frame_000',
        image_url: '/api/sessions/ses_living_01/artifacts/frames/frame_000.jpg',
        intrinsics: { width: 640, height: 480, fx: 525, fy: 525, cx: 320, cy: 240 },
        pose_c2w_4x4: [1, 0, 0, 0, 0, 1, 0, 1.5, 0, 0, 1, 1.4, 0, 0, 0, 1],
      },
      {
        frame_id: 'frame_001',
        image_url: '/api/sessions/ses_living_01/artifacts/frames/frame_001.jpg',
        intrinsics: { width: 640, height: 480, fx: 525, fy: 525, cx: 320, cy: 240 },
        pose_c2w_4x4: [1, 0, 0, 0.5, 0, 1, 0, 1.5, 0, 0, 1, 1.2, 0, 0, 0, 1],
      },
    ],
  },
  quality_metrics: {
    fused_point_count: 42800,
    mesh_vertex_count: 6420,
    mesh_triangle_count: 11800,
    mean_plane_residual_cm: 1.1,
    texture_coverage_pct: 96.4,
    pbr_maps_generated: true,
  },
  measurements: {
    schema_version: '1.0.0',
    room_id: 'modern_living_room',
    units: 'meters',
    coordinate_system: 'right_handed_y_up_meters',
    scale_calibrated: false,
    scale_factor: 1.0,
    accuracy_estimate: {
      mode: 'rgb_only',
      wall_error_bound_cm: 8.5,
      area_error_bound_pct: 6.2,
      confidence_level: 'uncalibrated',
    },
    summary: {
      floor_area_m2: 22.68,
      wall_area_m2: 53.76,
      net_wall_area_m2: 49.0,
      volume_m3: 63.5,
      perimeter_m: 19.2,
      ceiling_height_m: 2.8,
      wall_count: 4,
      opening_count: 1,
      furniture_count: 1,
      bounding_box_m: {
        min_xyz: [-2.7, 0, -2.1],
        max_xyz: [2.7, 2.8, 2.1],
        width_x: 5.4,
        height_y: 2.8,
        depth_z: 4.2,
      },
    },
    floor_polygon_xz: [
      [-2.7, -2.1],
      [2.7, -2.1],
      [2.7, 2.1],
      [-2.7, 2.1],
    ],
    walls: [
      {
        wall_id: 'wall_0',
        mesh_node_name: 'wall_0',
        label: 'North Wall',
        start_xz: [-2.7, -2.1],
        end_xz: [2.7, -2.1],
        length_m: 5.4,
        height_m: 2.8,
        area_m2: 15.12,
        inward_normal: [0, 0, 1],
      },
      {
        wall_id: 'wall_1',
        mesh_node_name: 'wall_1',
        label: 'East Wall',
        start_xz: [2.7, -2.1],
        end_xz: [2.7, 2.1],
        length_m: 4.2,
        height_m: 2.8,
        area_m2: 11.76,
        inward_normal: [-1, 0, 0],
      },
      {
        wall_id: 'wall_2',
        mesh_node_name: 'wall_2',
        label: 'South Wall',
        start_xz: [2.7, 2.1],
        end_xz: [-2.7, 2.1],
        length_m: 5.4,
        height_m: 2.8,
        area_m2: 15.12,
        inward_normal: [0, 0, -1],
      },
      {
        wall_id: 'wall_3',
        mesh_node_name: 'wall_3',
        label: 'West Wall',
        start_xz: [-2.7, 2.1],
        end_xz: [-2.7, -2.1],
        length_m: 4.2,
        height_m: 2.8,
        area_m2: 11.76,
        inward_normal: [1, 0, 0],
      },
    ],
    openings: [
      {
        opening_id: 'window_0',
        opening_type: 'window',
        wall_id: 'wall_2',
        mesh_node_name: 'window_0',
        offset_along_wall_m: 1.5,
        width_m: 2.4,
        height_m: 1.4,
        sill_height_m: 0.9,
        center_xyz: [0, 1.6, 2.1],
      },
    ],
    furniture: [
      {
        object_id: 'furniture_sofa_0',
        label: 'Sectional Sofa',
        category: 'seating',
        mesh_node_name: 'furniture_sofa_0',
        center_xyz: [0, 0.42, 0.5],
        dimensions_xyz: [2.4, 0.84, 0.95],
        yaw_rad: 0,
        confidence: 0.94,
      },
    ],
    annotations: [],
  },
  created_at: '2026-12-28T00:00:00Z',
  updated_at: '2026-12-28T00:00:03Z',
};

describe('RoomTwin 3D Studio App', () => {
  beforeEach(() => {
    Object.defineProperty(window, 'innerWidth', { writable: true, configurable: true, value: 1440 });
    vi.stubGlobal(
      'fetch',
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes('/api/datasets')) {
          return Promise.resolve(
            new Response(JSON.stringify({ datasets: MOCK_DATASETS }), { status: 200 }),
          );
        }
        if (url.includes('/api/sessions/from-dataset/')) {
          return Promise.resolve(new Response(JSON.stringify(COMPLETED_SESSION), { status: 202 }));
        }
        if (url.includes('/calibrate-scale')) {
          return Promise.resolve(
            new Response(
              JSON.stringify({
                ...COMPLETED_SESSION,
                scale_calibrated: true,
                warnings: [],
                measurements: {
                  ...COMPLETED_SESSION.measurements!,
                  scale_calibrated: true,
                  accuracy_estimate: {
                    mode: 'rgb_only',
                    wall_error_bound_cm: 2.8,
                    area_error_bound_pct: 1.9,
                    confidence_level: 'medium',
                  },
                },
              }),
              { status: 200 },
            ),
          );
        }
        if (url.includes('/api/sessions')) {
          return Promise.resolve(new Response(JSON.stringify({ sessions: [] }), { status: 200 }));
        }
        return Promise.resolve(new Response('{}', { status: 404 }));
      }),
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('renders onboarding screen with mobile camera capture and 3 benchmark rooms, then enters studio view', async () => {
    const user = userEvent.setup();
    render(<App />);

    await waitFor(() => {
      expect(screen.getByText('Upload your room capture')).toBeInTheDocument();
      expect(screen.getByText('Modern Living Room')).toBeInTheDocument();
      expect(screen.getByText('L-Shaped Kitchen')).toBeInTheDocument();
      expect(screen.getByText('Master Bedroom')).toBeInTheDocument();
    });

    // Mobile camera input supports rear environment camera capture and shows 4-phase guided capture strip
    const camInput = screen.getByTestId('mobile-camera-input');
    expect(camInput).toHaveAttribute('capture', 'environment');
    expect(screen.getByText('0 / 12 recommended shots')).toBeInTheDocument();
    const phaseList = screen.getByRole('list', { name: 'Recommended capture phases' });
    expect(phaseList).toHaveTextContent('Corners');
    expect(phaseList).toHaveTextContent('Walls');
    expect(phaseList).toHaveTextContent('Openings');
    expect(phaseList).toHaveTextContent('Floor');

    // Launch reconstruction from onboarding CTA
    await user.click(screen.getByRole('button', { name: 'Reconstruct 3D Room' }));

    await waitFor(() => {
      expect(screen.getAllByText('22.68 m\u00b2').length).toBeGreaterThanOrEqual(1);
      expect(screen.getByText('North Wall')).toBeInTheDocument();
      expect(screen.getByText('Sectional Sofa')).toBeInTheDocument();
    });

    // Verify phone topbar desktop-only controls carry desktop-only-control class
    const topbar = document.querySelector('.studio-topbar');
    expect(topbar).not.toBeNull();
    expect(topbar?.querySelector('.unit-toggle')).toHaveClass('desktop-only-control');
    expect(topbar?.querySelector('.mobile-header-pills')).not.toBeNull();

    // Verify uncalibrated scale warning pill renders in MobileSummaryCard
    const uncalPill = screen.getByRole('button', { name: /Approx\. scale/i });
    expect(uncalPill).toBeInTheDocument();

    // Verify Guided Room Tour toggles Play Tour <-> Stop Tour
    const tourBtn = screen.getByRole('button', { name: 'Play Tour' });
    await user.click(tourBtn);
    expect(screen.getByRole('button', { name: 'Stop Tour' })).toHaveAttribute('aria-pressed', 'true');
    await user.click(screen.getByRole('button', { name: 'Stop Tour' }));
    expect(screen.getByRole('button', { name: 'Play Tour' })).toHaveAttribute('aria-pressed', 'false');

    // Verify Quick Render switcher switches to Point Cloud and mobile pill shows discoverable View: Cloud wording
    const quickPcBtn = screen.getByRole('button', { name: 'Point Cloud' });
    await user.click(quickPcBtn);
    expect(quickPcBtn).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByRole('button', { name: /View: Cloud/i })).toHaveTextContent('View: Cloud');

    // Verify Tap-to-Inspect Furniture Mini-Card shows nearest clearance and dismisses cleanly
    await user.click(screen.getByText('Sectional Sofa'));
    const furnCard = screen.getByRole('region', { name: 'Selected furniture details' });
    expect(furnCard).toHaveTextContent('Sectional Sofa');
    expect(furnCard).toHaveTextContent('2.40 m x 0.95 m x 0.84 m');
    expect(furnCard).toHaveTextContent('clearance to');
    await user.click(screen.getByRole('button', { name: 'Dismiss furniture details' }));
    expect(screen.queryByRole('region', { name: 'Selected furniture details' })).not.toBeInTheDocument();

    // Verify Download Spec Sheet button and Desktop Send to Phone AR QR modal
    expect(screen.getByRole('button', { name: 'Download Spec Sheet' })).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Send to Phone AR' }));
    const arDialog = screen.getByRole('dialog', { name: 'Send to Phone AR' });
    expect(within(arDialog).getByRole('img', { name: /QR code linking to/i })).toBeInTheDocument();
    const iosArLink = within(arDialog).getByRole('link', { name: 'View in AR (iOS)' });
    expect(iosArLink).toHaveAttribute('rel', 'ar');
    expect(within(arDialog).getByRole('link', { name: 'Download .usdz' })).toBeInTheDocument();
    expect(within(arDialog).getByRole('link', { name: 'Download .glb' })).toBeInTheDocument();
    await user.click(within(arDialog).getByRole('button', { name: 'Close Send to Phone AR dialog' }));

    // Verify Measure status chip renders bottom-center Pick Point A + Calibrate shortcut when uncalibrated
    const measureHeaderBtn = screen.getByRole('button', { name: 'Measure' });
    await user.click(measureHeaderBtn);
    expect(screen.getByText('Pick Point A')).toBeInTheDocument();
    await user.click(measureHeaderBtn);

    // Toggle unit system from Metric m to Imperial ft
    await user.click(screen.getAllByRole('button', { name: 'Imperial ft' })[0]);
    expect(screen.getAllByText('244.1 ft\u00b2').length).toBeGreaterThanOrEqual(1);

    // Switch to Floorplan view and verify interactive SVG blueprint renders with touch-friendly copy
    await user.click(screen.getAllByRole('tab', { name: 'Floorplan' })[0]);
    expect(screen.getByRole('region', { name: '2D Metric Floorplan' })).toBeInTheDocument();
    expect(screen.getByText(/Tap room to move/)).toBeInTheDocument();
    expect(screen.getByRole('img', { name: 'Interactive metric room floorplan' })).toBeInTheDocument();

    // Switch to Photo Match view, verify Shot 2 (frame_001) default, Fit/Fill toggle, and Split Wipe without redundant slider
    await user.click(screen.getByRole('tab', { name: 'Photo Match' }));
    expect(screen.getByRole('region', { name: 'Photo to 3D alignment controls' })).toBeInTheDocument();
    expect(screen.getByText(/VFOV 49.1 deg/)).toBeInTheDocument();
    expect(screen.getByRole('option', { name: 'Shot 2' })).toHaveAttribute('aria-selected', 'true');
    const fitBtn = screen.getByRole('button', { name: 'Fit' });
    const fillBtn = screen.getByRole('button', { name: 'Fill' });
    expect(fillBtn).toHaveAttribute('aria-pressed', 'true');
    await user.click(fitBtn);
    expect(fitBtn).toHaveAttribute('aria-pressed', 'true');

    await user.click(screen.getByRole('button', { name: 'Split Wipe' }));
    expect(screen.queryByText('Wipe')).not.toBeInTheDocument();
    const wipeHandle = screen.getByRole('slider', { name: 'Drag to adjust photo split wipe' });
    expect(wipeHandle).toHaveTextContent('Photo');
    expect(wipeHandle).toHaveTextContent('3D Twin');
    expect(wipeHandle).toHaveAttribute('aria-valuenow', '50');
    wipeHandle.focus();
    await user.keyboard('{ArrowRight}');
    expect(wipeHandle).toHaveAttribute('aria-valuenow', '55');

    // Open Scale Calibration modal via uncalibrated mobile pill and apply known wall distance
    await user.click(uncalPill);
    const distInput = screen.getByLabelText(/True Distance/i);
    await user.type(distInput, '17.7');
    await user.click(screen.getByRole('button', { name: 'Apply Calibration' }));

    await waitFor(() => {
      expect(screen.getByText(/\+\/- 1\.10 in/)).toBeInTheDocument();
      expect(screen.queryByRole('button', { name: /Approx\. scale/i })).not.toBeInTheDocument();
    });
  });

  it('displays an accessible error banner with retry when backend fails', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            error: { code: 'BACKEND_OFFLINE', message: 'Reconstruction service unavailable.' },
          }),
          { status: 503 },
        ),
      ),
    );

    render(<App />);
    await waitFor(() => {
      const alert = screen.getByRole('alert');
      expect(alert).toHaveTextContent('Reconstruction service unavailable.');
      expect(screen.getByRole('button', { name: 'Retry' })).toBeInTheDocument();
    });
  });

  it('defaults Photo Match to Fit on portrait phones and renders Clear next to Undo in Measure mode', async () => {
    Object.defineProperty(window, 'innerWidth', { writable: true, configurable: true, value: 390 });
    Object.defineProperty(window, 'innerHeight', { writable: true, configurable: true, value: 844 });
    vi.stubGlobal(
      'fetch',
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes('/api/datasets')) {
          return Promise.resolve(
            new Response(JSON.stringify({ datasets: MOCK_DATASETS }), { status: 200 }),
          );
        }
        if (url.includes('/api/sessions/from-dataset/')) {
          return Promise.resolve(
            new Response(
              JSON.stringify({
                ...COMPLETED_SESSION,
                measurements: {
                  ...COMPLETED_SESSION.measurements!,
                  annotations: [
                    {
                      annotation_id: 'ann_1',
                      label: 'Span 1',
                      raw_point_a: [0, 0, 0],
                      raw_point_b: [1, 0, 0],
                      snapped_point_a: [0, 0, 0],
                      snapped_point_b: [1, 0, 0],
                      snapped_a: true,
                      snapped_b: true,
                      distance_m: 1.0,
                      horizontal_distance_m: 1.0,
                      vertical_delta_m: 0,
                      delta_xyz: [1, 0, 0],
                      accuracy_bound_cm: 1.5,
                      scale_calibrated: true,
                    },
                  ],
                },
              }),
              { status: 202 },
            ),
          );
        }
        return Promise.resolve(new Response(JSON.stringify({ sessions: [] }), { status: 200 }));
      }),
    );

    const user = userEvent.setup();
    render(<App />);

    await waitFor(() => {
      expect(screen.getByText('Modern Living Room')).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: 'Reconstruct 3D Room' }));
    await waitFor(() => {
      expect(screen.getByRole('button', { name: /View: PBR/i })).toBeInTheDocument();
    });

    // Open mobile details sheet to toggle Measure mode and verify Undo + Clear appear together
    await user.click(screen.getByRole('button', { name: 'Open room details and measurements' }));
    await user.click(screen.getByRole('tab', { name: /Measure \(1\)/i }));
    await user.click(screen.getByRole('button', { name: 'Start Laser Measure' }));
    await user.click(screen.getByRole('button', { name: 'Close metrics drawer' }));

    expect(screen.getByRole('button', { name: 'Undo' })).toBeInTheDocument();
    const clearBtn = screen.getByRole('button', { name: 'Clear' });
    expect(clearBtn).toBeInTheDocument();
    await user.click(clearBtn);
    expect(screen.queryByRole('button', { name: 'Undo' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Clear' })).not.toBeInTheDocument();

    // Switch to Floorplan and verify short friendly furniture label 'Sofa' renders
    await user.click(screen.getAllByRole('tab', { name: 'Floorplan' })[0]);
    const svg = screen.getByRole('img', { name: 'Interactive metric room floorplan' });
    expect(svg).toHaveTextContent('Sofa');

    // Switch to Photo Match on portrait 390x844 and verify Fit is pressed by default
    await user.click(screen.getByRole('tab', { name: 'Photo' }));
    expect(screen.getByRole('button', { name: 'Fit' })).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByRole('button', { name: 'Fill' })).toHaveAttribute('aria-pressed', 'false');

    // Crossfade stays transparent (no is-fit-split class)
    expect(document.querySelector('.photo-comparison-layer')).not.toHaveClass('is-fit-split');
    // Fit + Split Wipe adds calm matte letterbox backing
    await user.click(screen.getByRole('button', { name: 'Split Wipe' }));
    expect(document.querySelector('.photo-comparison-layer')).toHaveClass('is-fit-split');
    // Fill + Split Wipe removes matte letterbox backing
    await user.click(screen.getByRole('button', { name: 'Fill' }));
    expect(document.querySelector('.photo-comparison-layer')).not.toHaveClass('is-fit-split');
  });

  it('renders rotated Console micro-label for tall narrow floorplan boxes', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes('/api/datasets')) {
          return Promise.resolve(
            new Response(JSON.stringify({ datasets: MOCK_DATASETS }), { status: 200 }),
          );
        }
        if (url.includes('/api/sessions/from-dataset/')) {
          return Promise.resolve(
            new Response(
              JSON.stringify({
                ...COMPLETED_SESSION,
                measurements: {
                  ...COMPLETED_SESSION.measurements!,
                  furniture: [
                    ...COMPLETED_SESSION.measurements!.furniture,
                    {
                      object_id: 'furniture_console_0',
                      label: 'Media Console',
                      category: 'storage',
                      mesh_node_name: 'furniture_console_0',
                      center_xyz: [-2.2, 0.35, 0],
                      dimensions_xyz: [0.42, 0.65, 1.6],
                      yaw_rad: 0,
                      confidence: 0.93,
                    },
                  ],
                },
              }),
              { status: 202 },
            ),
          );
        }
        return Promise.resolve(new Response(JSON.stringify({ sessions: [] }), { status: 200 }));
      }),
    );

    const user = userEvent.setup();
    render(<App />);
    await waitFor(() => {
      expect(screen.getByText('Modern Living Room')).toBeInTheDocument();
    });
    await user.click(screen.getByRole('button', { name: 'Reconstruct 3D Room' }));
    await waitFor(() => {
      expect(screen.getAllByRole('tab', { name: 'Floorplan' })[0]).toBeInTheDocument();
    });
    await user.click(screen.getAllByRole('tab', { name: 'Floorplan' })[0]);
    const svg = screen.getByRole('img', { name: 'Interactive metric room floorplan' });
    const consoleText = within(svg).getByText('Console');
    expect(consoleText).toHaveAttribute('transform', 'rotate(-90)');
  });

  it('detects loopback hostnames and renders calm muted phone-scan hint in ArHandoffDialog', () => {
    expect(isLoopbackUrl('http://localhost:8000/?session=1')).toBe(true);
    expect(isLoopbackUrl('http://127.0.0.1:8000/?session=1')).toBe(true);
    expect(isLoopbackUrl('http://[::1]:8000/?session=1')).toBe(true);
    expect(isLoopbackUrl('https://roomtwin.example.com/?session=1')).toBe(false);
    expect(isLoopbackUrl('not-a-url')).toBe(false);

    const { rerender } = render(
      <ArHandoffDialog
        open={true}
        onClose={vi.fn()}
        roomTitle="Living Room"
        roomUrl="http://127.0.0.1:8000/?session=demo"
        usdzHref="/models/room.usdz"
        glbHref="/models/room.glb"
        sceneViewerHref={null}
      />,
    );
    expect(
      screen.getByText(
        'Localhost URL detected. Open via your LAN IP or deployed URL to scan from a phone.',
      ),
    ).toBeInTheDocument();

    rerender(
      <ArHandoffDialog
        open={true}
        onClose={vi.fn()}
        roomTitle="Living Room"
        roomUrl="https://roomtwin.example.com/?session=demo"
        usdzHref="/models/room.usdz"
        glbHref="/models/room.glb"
        sceneViewerHref={null}
      />,
    );
    expect(screen.queryByText(/Localhost URL detected/i)).not.toBeInTheDocument();
  });

  it('renders all 4 datasets including Corner Sunlit Studio and shows Recent Reconstructions switcher', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes('/api/datasets')) {
          return Promise.resolve(
            new Response(JSON.stringify({ datasets: MOCK_DATASETS }), { status: 200 }),
          );
        }
        if (url.includes('/api/sessions/from-dataset/')) {
          return Promise.resolve(
            new Response(JSON.stringify(COMPLETED_SESSION), { status: 202 }),
          );
        }
        if (url.includes('/api/sessions?')) {
          return Promise.resolve(
            new Response(
              JSON.stringify({
                sessions: [
                  {
                    session_id: 'ses_living_01',
                    name: 'Modern Living Room (LiDAR)',
                    dataset_id: 'modern_living_room',
                    sensor_mode: 'lidar_rgbd',
                    status: 'completed',
                    current_stage: 'completed',
                    progress_pct: 100,
                    scale_calibrated: true,
                    frame_count: 12,
                    created_at: '2026-12-28T00:00:00Z',
                    updated_at: '2026-12-28T00:00:00Z',
                  },
                ],
              }),
              { status: 200 },
            ),
          );
        }
        return Promise.resolve(new Response(JSON.stringify(COMPLETED_SESSION), { status: 200 }));
      }),
    );

    const user = userEvent.setup();
    render(<App />);
    await waitFor(() => {
      expect(screen.getByText('Corner Sunlit Studio')).toBeInTheDocument();
    });
    expect(screen.getByText('22.55 m²')).toBeInTheDocument();
    expect(screen.getAllByRole('option')).toHaveLength(4);

    await user.click(screen.getByRole('button', { name: 'Reconstruct 3D Room' }));
    await waitFor(() => {
      expect(screen.getByText('Recent Reconstructions')).toBeInTheDocument();
    });
    expect(screen.getByRole('heading', { name: 'Corner Sunlit Studio' })).toBeInTheDocument();
  });

  it('wires Save Photo snapshot capture, Lens FOV slider, and Walkthrough Gyro calm notice', async () => {
    mockCaptureSnapshotDataUrl.mockClear();
    mockSetFovDeg.mockClear();

    const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    const user = userEvent.setup();
    render(<App />);
    await waitFor(() => {
      expect(screen.getByText('Modern Living Room')).toBeInTheDocument();
    });
    await user.click(screen.getByRole('button', { name: 'Reconstruct 3D Room' }));
    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Save Photo' })).toBeInTheDocument();
    });

    await user.click(screen.getByRole('button', { name: 'Save Photo' }));
    expect(mockCaptureSnapshotDataUrl).toHaveBeenCalledTimes(1);
    expect(clickSpy).toHaveBeenCalled();

    await user.click(screen.getAllByRole('tab', { name: 'Walkthrough' })[0]);
    await user.click(screen.getByRole('tab', { name: 'Lighting' }));

    const fovSlider = screen.getByRole('slider', { name: 'Lens FOV' });
    fireEvent.change(fovSlider, { target: { value: '72' } });
    expect(mockSetFovDeg).toHaveBeenLastCalledWith(72);

    expect(screen.getByRole('button', { name: 'Gyro' })).toBeInTheDocument();
    expect(
      screen.getByText('Motion sensor unavailable on this device. Drag to look around.'),
    ).toBeInTheDocument();

    clickSpy.mockRestore();
  });

  it('renders Precision Target Loupe badge with snapped target and live preview distance', () => {
    render(
      <ViewportOverlays
        labels={[]}
        touchReticle={{
          x: 195,
          y: 340,
          snapped: true,
          targetLabel: 'Wall Corner',
          distanceText: '2.45 m',
        }}
      />,
    );
    const loupe = screen.getByTestId('measure-precision-loupe');
    expect(loupe).toHaveClass('is-snapped');
    expect(within(loupe).getByText('Wall Corner')).toBeInTheDocument();
    expect(within(loupe).getByText('2.45 m')).toBeInTheDocument();
  });
});
