export type SensorMode = 'lidar_rgbd' | 'arcore_depth' | 'rgb_only';

export type SessionStatus = 'queued' | 'processing' | 'completed' | 'failed';

export type PipelineStage =
  | 'queued'
  | 'ingesting'
  | 'estimating_poses'
  | 'fusing_geometry'
  | 'extracting_planes'
  | 'baking_textures'
  | 'synthesizing_pbr'
  | 'exporting_artifacts'
  | 'completed'
  | 'failed';

export type DatasetId =
  | 'modern_living_room'
  | 'l_shaped_kitchen'
  | 'master_bedroom'
  | 'corner_sunlit_studio'
  | (string & {});

export type Vec2 = [number, number];
export type Vec3 = [number, number, number];

export interface ApiErrorDetail {
  code: string;
  message: string;
  details?: Record<string, unknown> | null;
}

export interface ApiErrorEnvelope {
  error: ApiErrorDetail;
}

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  supported_modes: SensorMode[];
  datasets_available: number;
  timestamp: string;
}

export interface DatasetPreviewFrame {
  frame_id: string;
  url: string;
}

export interface DatasetGroundTruth {
  floor_area_m2: number;
  perimeter_m: number;
  ceiling_height_m: number;
  volume_m3: number;
  wall_count: number;
  opening_count: number;
  furniture_count: number;
  bounding_box_m: {
    width_x: number;
    height_y: number;
    depth_z: number;
  };
}

export interface DatasetInfo {
  dataset_id: DatasetId;
  name: string;
  description: string;
  layout_type: string;
  frame_count: number;
  supported_modes: Array<'lidar_rgbd' | 'rgb_only'>;
  thumbnail_url: string;
  preview_frames: DatasetPreviewFrame[];
  ground_truth: DatasetGroundTruth;
}

export interface DatasetsResponse {
  datasets: DatasetInfo[];
}

export interface CameraIntrinsics {
  width: number;
  height: number;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  distortion_coeffs?: number[];
}

export interface CameraViewFrame {
  frame_id: string;
  image_url: string;
  blur_score?: number | null;
  intrinsics: CameraIntrinsics;
  pose_c2w_4x4: number[];
}

export interface AccuracyEstimate {
  mode: SensorMode;
  wall_error_bound_cm: number;
  area_error_bound_pct: number;
  confidence_level: 'high' | 'medium' | 'uncalibrated';
}

export interface RoomSummary {
  floor_area_m2: number;
  wall_area_m2: number;
  net_wall_area_m2: number;
  volume_m3: number;
  perimeter_m: number;
  ceiling_height_m: number;
  wall_count: number;
  opening_count: number;
  furniture_count: number;
  bounding_box_m: {
    min_xyz: Vec3;
    max_xyz: Vec3;
    width_x: number;
    height_y: number;
    depth_z: number;
  };
}

export interface WallSegment {
  wall_id: string;
  mesh_node_name: string;
  label?: string;
  start_xz: Vec2;
  end_xz: Vec2;
  length_m: number;
  height_m: number;
  area_m2: number;
  inward_normal: Vec3;
  surface_material?: string;
}

export interface RoomOpening {
  opening_id: string;
  opening_type: 'window' | 'door';
  wall_id: string;
  mesh_node_name: string;
  offset_along_wall_m: number;
  width_m: number;
  height_m: number;
  sill_height_m: number;
  center_xyz: Vec3;
}

export interface FurnitureObject {
  object_id: string;
  label: string;
  category: string;
  mesh_node_name: string;
  center_xyz: Vec3;
  dimensions_xyz: Vec3;
  yaw_rad: number;
  confidence: number;
}

export interface LightPortal {
  portal_id: string;
  position_xyz: Vec3;
  inward_normal: Vec3;
  width_m: number;
  height_m: number;
  intensity: number;
  color_kelvin: number;
}

export interface MeasurementAnnotation {
  annotation_id: string;
  label: string;
  raw_point_a: Vec3;
  raw_point_b: Vec3;
  snapped_point_a: Vec3;
  snapped_point_b: Vec3;
  snapped_a: boolean;
  snapped_b: boolean;
  snap_target_a?: string | null;
  snap_target_b?: string | null;
  distance_m: number;
  horizontal_distance_m: number;
  vertical_delta_m: number;
  delta_xyz: Vec3;
  accuracy_bound_cm: number;
  scale_calibrated: boolean;
}

export interface RoomMeasurements {
  schema_version: '1.0.0';
  room_id: string;
  units: 'meters';
  coordinate_system: 'right_handed_y_up_meters';
  scale_calibrated: boolean;
  scale_factor?: number;
  accuracy_estimate: AccuracyEstimate;
  summary: RoomSummary;
  floor_polygon_xz: Vec2[];
  walls: WallSegment[];
  openings: RoomOpening[];
  furniture: FurnitureObject[];
  light_portals?: LightPortal[];
  annotations: MeasurementAnnotation[];
}

export interface ReconstructionArtifacts {
  glb_url: string;
  usdz_url: string;
  ply_url: string;
  floorplan_svg_url: string;
  measurements_json_url: string;
  textures?: string[];
  preview_frames?: CameraViewFrame[];
}

export interface QualityMetrics {
  fused_point_count?: number;
  mesh_vertex_count?: number;
  mesh_triangle_count?: number;
  mean_plane_residual_cm?: number;
  texture_coverage_pct?: number;
  pbr_maps_generated?: boolean;
}

export interface ReconstructionResult {
  schema_version: '1.0.0';
  session_id: string;
  name: string;
  dataset_id?: DatasetId | null;
  sensor_mode: SensorMode;
  status: SessionStatus;
  current_stage: PipelineStage;
  progress_pct: number;
  revision?: number;
  scale_calibrated: boolean;
  scale_factor: number;
  frame_count: number;
  stage_timings_ms: Record<string, number>;
  total_duration_ms?: number | null;
  warnings: string[];
  error?: ApiErrorDetail | null;
  artifacts?: ReconstructionArtifacts | null;
  quality_metrics?: QualityMetrics | null;
  measurements?: RoomMeasurements | null;
  created_at: string;
  updated_at: string;
}

export interface SessionSummaryItem {
  session_id: string;
  name: string;
  dataset_id?: DatasetId | null;
  sensor_mode: SensorMode;
  status: SessionStatus;
  current_stage: PipelineStage;
  progress_pct: number;
  scale_calibrated: boolean;
  frame_count: number;
  created_at: string;
  updated_at: string;
}

export interface SessionsListResponse {
  sessions: SessionSummaryItem[];
}

export interface MeasureRequest {
  point_a: Vec3;
  point_b: Vec3;
  snap_to_corners?: boolean;
  snap_radius_m?: number;
  label?: string;
  persist?: boolean;
}

export interface CalibrateScaleRequest {
  known_distance_m: number;
  wall_id?: string;
  point_a?: Vec3;
  point_b?: Vec3;
}

export type CameraMode = 'fpv' | 'dollhouse' | 'topdown' | 'photo';

export type RenderMode = 'pbr' | 'pointcloud' | 'depth' | 'clay' | 'wireframe';

export type LightingAtmosphere = 'daylight' | 'golden_hour' | 'evening_warm' | 'studio_neutral';

export type UnitSystem = 'metric' | 'imperial';

export type PhotoOverlayStyle = 'crossfade' | 'split';

export interface ProjectedLabel {
  id: string;
  text: string;
  subtext?: string;
  x: number;
  y: number;
  visible: boolean;
  kind: 'wall' | 'measurement' | 'pending' | 'snap';
  snapped?: boolean;
}

export interface ViewerDebugState {
  cameraMode: CameraMode;
  renderMode: RenderMode;
  lighting: LightingAtmosphere;
  exposure: number;
  ceilingCutaway: boolean;
  ceilingHidden: boolean;
  showWallLabels: boolean;
  measureActive: boolean;
  snapToCorners: boolean;
  sessionId: string | null;
  cameraPosition: Vec3;
  cameraTarget: Vec3;
  cameraFovDeg: number;
  loadedNodes: string[];
  meshCount: number;
  vertexCount: number;
  triangleCount: number;
  measurementCount: number;
  selectedEntity: string | null;
  activePhotoFrameId: string | null;
  glbLoaded: boolean;
  plyLoaded: boolean;
  webglError: string | null;
  tourActive?: boolean;
  gyroActive?: boolean;
  lampBulbIntensity?: number;
  lampPointLightCount?: number;
}

export interface RoomTwinViewerHandle {
  getState: () => ViewerDebugState;
  setCamera: (position: Vec3, target: Vec3, fovDeg?: number) => void;
  setCameraMode: (mode: CameraMode) => void;
  setRenderMode: (mode: RenderMode) => void;
  setLighting: (preset: LightingAtmosphere) => void;
  setExposure: (exposure: number) => void;
  setCeilingCutaway: (enabled: boolean) => void;
  setFovDeg?: (fovDeg: number) => void;
  captureSnapshotDataUrl?: () => string | null;
  teleportTo: (x: number, z: number) => void;
  focusEntity: (nodeName: string) => void;
  setPhotoFrame: (frameId: string | null) => void;
  projectPoint: (point: Vec3) => { x: number; y: number; visible: boolean };
  startGuidedTour?: () => boolean;
  stopGuidedTour?: () => void;
}

declare global {
  interface Window {
    __ROOMTWIN_VIEWER__?: RoomTwinViewerHandle;
  }
}
