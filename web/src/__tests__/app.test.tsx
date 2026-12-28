import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { DatasetInfo, ReconstructionResult } from '../types/contracts';

// Mock RoomSceneManager cleanly so jsdom tests run without a GPU/WebGL2 context
vi.mock('../viewer/RoomSceneManager', () => ({
  RoomSceneManager: class MockRoomSceneManager {
    loadSession = vi.fn().mockResolvedValue(undefined);
    clearSession = vi.fn();
    setCameraMode = vi.fn();
    setRenderMode = vi.fn();
    setLighting = vi.fn();
    setExposure = vi.fn();
    setCeilingCutaway = vi.fn();
    setShowWallLabels = vi.fn();
    setUnitSystem = vi.fn();
    setMeasureActive = vi.fn();
    setSnapToCorners = vi.fn();
    setAnnotations = vi.fn();
    cancelPendingMeasurement = vi.fn();
    selectEntity = vi.fn();
    setPhotoFrame = vi.fn();
    teleportTo = vi.fn();
    stepMove = vi.fn();
    dispose = vi.fn();
  },
}));

import { App } from '../App';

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

    // Mobile camera input supports rear environment camera capture
    const camInput = screen.getByTestId('mobile-camera-input');
    expect(camInput).toHaveAttribute('capture', 'environment');

    // Launch reconstruction from onboarding CTA
    await user.click(screen.getByRole('button', { name: 'Reconstruct 3D Room' }));

    await waitFor(() => {
      expect(screen.getAllByText('22.68 m2').length).toBeGreaterThanOrEqual(1);
      expect(screen.getByText('North Wall')).toBeInTheDocument();
      expect(screen.getByText('Sectional Sofa')).toBeInTheDocument();
    });

    // Verify iOS Quick Look AR link uses rel="ar"
    const iosArLink = screen.getByRole('link', { name: 'View in AR (iOS)' });
    expect(iosArLink).toHaveAttribute('rel', 'ar');

    // Toggle unit system from Metric m to Imperial ft
    await user.click(screen.getByRole('button', { name: 'Imperial ft' }));
    expect(screen.getAllByText('244.1 ft2').length).toBeGreaterThanOrEqual(1);

    // Switch to Floorplan view and verify interactive SVG blueprint renders
    await user.click(screen.getAllByRole('tab', { name: 'Floorplan' })[0]);
    expect(screen.getByRole('region', { name: '2D Metric Floorplan' })).toBeInTheDocument();
    expect(screen.getByRole('img', { name: 'Interactive metric room floorplan' })).toBeInTheDocument();

    // Switch to Photo Match view and verify opacity slider appears
    await user.click(screen.getByRole('tab', { name: 'Photo Match' }));
    expect(screen.getByRole('region', { name: 'Photo to 3D alignment controls' })).toBeInTheDocument();
    expect(screen.getByText(/VFOV 49.1 deg/)).toBeInTheDocument();

    // Open Scale Calibration modal and apply known wall distance
    await user.click(screen.getByRole('button', { name: 'Calibrate Scale' }));
    const distInput = screen.getByLabelText(/True Distance/i);
    await user.type(distInput, '17.7');
    await user.click(screen.getByRole('button', { name: 'Apply Calibration' }));

    await waitFor(() => {
      expect(screen.getByText(/\+\/- 1\.10 in/)).toBeInTheDocument();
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
});
