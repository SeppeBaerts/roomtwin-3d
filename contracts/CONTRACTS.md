# RoomTwin 3D Locked Cross-Component Contracts

This document defines the locked interfaces shared across `backend/`, `web/`, and `mobile/`. All parallel teams MUST implement against these exact endpoint paths, field names, coordinate conventions, GLB scene hierarchy rules, and native channel signatures.

Machine-readable JSON Schemas accompanying this specification:
- [capture_bundle.schema.json](./capture_bundle.schema.json)
- [reconstruction_result.schema.json](./reconstruction_result.schema.json)
- [measurements.schema.json](./measurements.schema.json)

---

## 1. Global API Conventions

- **Default Backend Base URL**: `http://127.0.0.1:8000`
- **CORS**: Backend MUST allow `GET, POST, OPTIONS` from `http://localhost:5173`, `http://127.0.0.1:5173`, `http://localhost:3000`, `http://127.0.0.1:3000`, and configurable `ROOMTWIN_CORS_ORIGINS`.
- **Timestamps**: RFC 3339 / ISO-8601 UTC strings (e.g., `"2026-12-28T00:30:00Z"`).
- **Units**: All linear measurements in meters (`m`), areas in square meters (`m2`), volumes in cubic meters (`m3`), uncertainty bounds in centimeters (`cm`), angles in radians (`rad`) unless explicitly suffixed `_deg`.
- **Standard Error Envelope**: All `4xx` and `5xx` JSON responses MUST conform to:

```json
{
  "error": {
    "code": "INVALID_CAPTURE_BUNDLE",
    "message": "At least 3 RGB frames are required for reconstruction.",
    "details": {
      "received_frames": 1
    }
  }
}
```

### Pipeline Status and Stage Enums

- `status`: `"queued" | "processing" | "completed" | "failed"`
- `sensor_mode`: `"lidar_rgbd" | "arcore_depth" | "rgb_only"`
- `current_stage`:
  1. `"queued"` (`0%`)
  2. `"ingesting"` (`5% - 15%`)
  3. `"estimating_poses"` (`15% - 35%`)
  4. `"fusing_geometry"` (`35% - 55%`)
  5. `"extracting_planes"` (`55% - 70%`)
  6. `"baking_textures"` (`70% - 85%`)
  7. `"synthesizing_pbr"` (`85% - 92%`)
  8. `"exporting_artifacts"` (`92% - 99%`)
  9. `"completed"` (`100%`)
  10. `"failed"` (terminal error state)

---

## 2. REST and Streaming Endpoints

### 2.1 `GET /api/health`

Health check and backend capability report.

**Response `200 OK`**:
```json
{
  "status": "ok",
  "service": "roomtwin-3d-backend",
  "version": "1.0.0",
  "supported_modes": ["lidar_rgbd", "arcore_depth", "rgb_only"],
  "datasets_available": 3,
  "timestamp": "2026-12-28T00:30:00Z"
}
```

---

### 2.2 `GET /api/datasets`

Lists the three built-in synthetic benchmark room datasets with preview URLs and ground-truth metric metadata.

**Locked Dataset IDs and Ground-Truth Dimensions**:

| `dataset_id` | Layout | Footprint (`width_x x depth_z`) | `ceiling_height_m` | `floor_area_m2` | `perimeter_m` | `wall_count` | `opening_count` | `furniture_count` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `modern_living_room` | `rectangular` | `5.40 m x 4.20 m` | `2.80` | `22.68` | `19.20` | `4` | `2` | `4` |
| `l_shaped_kitchen` | `l_shaped` | `5.60 m x 4.60 m` (cutout `2.20 m x 1.80 m`) | `2.70` | `21.80` | `20.40` | `6` | `2` | `4` |
| `master_bedroom` | `rectangular` | `4.80 m x 3.90 m` | `2.65` | `18.72` | `17.40` | `4` | `2` | `4` |

**Response `200 OK`**:
```json
{
  "datasets": [
    {
      "dataset_id": "modern_living_room",
      "name": "Modern Living Room",
      "description": "Rectangular living room with south daylight window, oak parquet floor, sectional sofa, coffee table, and media console.",
      "layout_type": "rectangular",
      "frame_count": 12,
      "supported_modes": ["lidar_rgbd", "rgb_only"],
      "thumbnail_url": "/api/datasets/modern_living_room/frames/frame_000",
      "preview_frames": [
        {
          "frame_id": "frame_000",
          "url": "/api/datasets/modern_living_room/frames/frame_000"
        }
      ],
      "ground_truth": {
        "floor_area_m2": 22.68,
        "perimeter_m": 19.20,
        "ceiling_height_m": 2.80,
        "volume_m3": 63.50,
        "wall_count": 4,
        "opening_count": 2,
        "furniture_count": 4,
        "bounding_box_m": {
          "width_x": 5.40,
          "height_y": 2.80,
          "depth_z": 4.20
        }
      }
    }
  ]
}
```

---

### 2.3 `GET /api/datasets/{dataset_id}/frames/{frame_id}`

Serves an original capture JPEG image from a built-in dataset (used for thumbnails and Photo-to-3D overlay previews).

- `frame_id` accepts either `"frame_000"` or `"frame_000.jpg"` (normalized safely against path traversal).
- **Response `200 OK`**: `Content-Type: image/jpeg`
- **Response `404 Not Found`**: Standard error envelope when dataset or frame does not exist.

---

### 2.4 `POST /api/sessions`

Creates a new reconstruction session from uploaded multi-view images and optional depth maps / manifest.

**Request (`multipart/form-data`)**:
- `frames` (required, repeatable file field): 3 to 60 RGB images (`image/jpeg`, `image/png`, `image/webp`).
- `depth_maps` (optional, repeatable file field): 16-bit PNG depth maps matching filenames in `manifest.json` (or matching frame stems `frame_000_depth.png`).
- `manifest` (optional, JSON string form field or uploaded `manifest.json` file): Must conform to `contracts/capture_bundle.schema.json`.
- `name` (optional, string): Display title for the session.
- `sensor_mode` (optional, string): `"lidar_rgbd" | "arcore_depth" | "rgb_only"`. Defaults to `"lidar_rgbd"` if depth maps + poses are provided, otherwise `"rgb_only"`.
- `scale_reference_m` (optional, float > 0): Known reference dimension (e.g., room ceiling height or longest wall length in meters) used to lock scale in `rgb_only` mode.

**Response `202 Accepted`** (or `201 Created` if executed synchronously in tests):
Returns the `ReconstructionResult` status payload conforming to `contracts/reconstruction_result.schema.json`.

---

### 2.5 `POST /api/sessions/from-dataset/{dataset_id}`

Triggers the REAL reconstruction pipeline on one of the built-in benchmark datasets (`modern_living_room`, `l_shaped_kitchen`, `master_bedroom`), reading its raw RGB frames and (when `mode == "lidar_rgbd"`) depth maps and poses from disk.

**Request (`application/json`, body optional)**:
```json
{
  "mode": "lidar_rgbd",
  "scale_reference_m": null,
  "name": "Living Room LiDAR Run"
}
```

- `mode`: `"lidar_rgbd"` (default) or `"rgb_only"`.
  - When `"rgb_only"`, the backend MUST ignore the dataset's depth maps and ground-truth poses and run Branch B (feature matching + pose estimation + dense stereo + scale calibration) on the raw RGB frames.
- `scale_reference_m`: Optional known dimension in meters (used in `"rgb_only"` mode).

**Response `202 Accepted`**:
Returns the initial `ReconstructionResult` payload with `session_id`, `status`, `current_stage`, and `progress_pct`.

---

### 2.6 `GET /api/sessions`

Lists all sessions sorted newest-first.

**Query Parameters**:
- `limit` (optional, integer, default `50`, max `200`)

**Response `200 OK`**:
```json
{
  "sessions": [
    {
      "session_id": "ses_9f2a4c1b",
      "name": "Living Room LiDAR Run",
      "dataset_id": "modern_living_room",
      "sensor_mode": "lidar_rgbd",
      "status": "completed",
      "current_stage": "completed",
      "progress_pct": 100.0,
      "scale_calibrated": true,
      "frame_count": 12,
      "created_at": "2026-12-28T00:30:00Z",
      "updated_at": "2026-12-28T00:30:04Z"
    }
  ]
}
```

---

### 2.7 `GET /api/sessions/{session_id}`

Returns full session status, stage progress (`0-100`), stage timings (`stage_timings_ms`), warnings, artifact URLs, camera poses for Photo-to-3D overlay, and embedded `measurements` once `status == "completed"`. Conforms strictly to `contracts/reconstruction_result.schema.json`.

**Response `200 OK`**: `ReconstructionResult` JSON object.

---

### 2.8 `GET /api/sessions/{session_id}/events` (Optional SSE Stream)

Server-Sent Events (`text/event-stream`) emitting `event: progress` frames with the same JSON schema as `GET /api/sessions/{session_id}` whenever stage or progress changes, terminating on `completed` or `failed`. Clients MUST support polling `GET /api/sessions/{session_id}` as the universal fallback.

---

### 2.9 `GET /api/sessions/{session_id}/artifacts/{filename:path}`

Serves generated artifacts and session assets inside the session's artifact directory.

**Supported Artifact Paths**:
- `room.glb` (`model/gltf-binary`)
- `room.usdz` (`model/vnd.usdz+zip`)
- `room.ply` (`application/octet-stream`)
- `floorplan.svg` (`image/svg+xml`)
- `measurements.json` (`application/json`)
- `textures/<name>.png` (`image/png`)
- `frames/<frame_id>.jpg` (`image/jpeg`)

**Security Contract**:
- MUST validate `session_id` against `^[a-zA-Z0-9_-]{3,64}$`.
- MUST resolve the requested path and enforce `resolved.is_relative_to(session_artifacts_root)`. Reject traversal (`..`), absolute paths, or non-regular files with HTTP `400` or `404`.

---

### 2.10 `POST /api/sessions/{session_id}/measure`

Computes a server-validated 3D metric distance between two points picked in the reconstructed room, with optional automatic snapping to wall corners, floor/ceiling vertices, and opening edges.

**Request (`application/json`)**:
```json
{
  "point_a": [-2.68, 0.02, -2.08],
  "point_b": [2.71, 0.01, -2.09],
  "snap_to_corners": true,
  "snap_radius_m": 0.12,
  "label": "North Wall Span",
  "persist": true
}
```

**Response `200 OK`**:
```json
{
  "annotation_id": "ann_01",
  "label": "North Wall Span",
  "raw_point_a": [-2.68, 0.02, -2.08],
  "raw_point_b": [2.71, 0.01, -2.09],
  "snapped_point_a": [-2.70, 0.0, -2.10],
  "snapped_point_b": [2.70, 0.0, -2.10],
  "snapped_a": true,
  "snapped_b": true,
  "snap_target_a": "corner_0_floor",
  "snap_target_b": "corner_1_floor",
  "distance_m": 5.40,
  "horizontal_distance_m": 5.40,
  "vertical_delta_m": 0.0,
  "delta_xyz": [5.40, 0.0, 0.0],
  "accuracy_bound_cm": 1.5,
  "scale_calibrated": true
}
```

- When `persist: true`, the backend appends the annotation to the session's `measurements.json` and returns it in subsequent `GET /api/sessions/{session_id}` calls.

---

### 2.11 `POST /api/sessions/{session_id}/calibrate-scale`

Re-scales an existing reconstruction (primarily `rgb_only` sessions) using a user-supplied known real-world dimension. Rewrites `room.glb`, `room.usdz`, `room.ply`, `floorplan.svg`, and `measurements.json` consistently with the new metric scale.

**Request (`application/json`)**:
```json
{
  "point_a": [-2.50, 0.0, -1.95],
  "point_b": [2.50, 0.0, -1.95],
  "known_distance_m": 5.40
}
```

Alternative form using an explicit wall or pre-measured distance:
```json
{
  "wall_id": "wall_0",
  "known_distance_m": 5.40
}
```

**Validation Rules**:
- `known_distance_m` MUST be finite and in `[0.10, 50.0]`.
- Either (`point_a` and `point_b` with non-zero separation `>= 0.05 m`) OR `wall_id` MUST be supplied.

**Response `200 OK`**:
Returns the updated `ReconstructionResult` payload (`scale_calibrated: true`, updated `scale_factor`, recomputed `measurements`, and incremented `revision` / updated artifact timestamps).

---

## 3. GLB and 3D Coordinate System Convention

All 3D exports (`room.glb`, `room.usdz`, `room.ply`), camera poses, and 3D measurement coordinates follow this locked spatial standard:

### 3.1 Coordinate Frame
- **Handedness**: Right-handed Cartesian coordinate system.
- **Up Axis**: `+Y` is vertical up (anti-gravity).
- **Units**: `1.0` world unit = `1.0 meter`.
- **Vertical Datum**: Floor plane lies strictly at `Y = 0.0`. Ceiling plane lies at `Y = ceiling_height_m`.
- **Horizontal Centering**: Room bounding-box center on X and Z lies at `(X = 0.0, Z = 0.0)`.
- **Camera Pose Matrix (`pose_c2w_4x4`)**: Row-major 16-element float array representing camera-to-world transform `T_world_cam`. Camera local axes follow OpenGL / Three.js / ARKit / ARCore convention (`+X` right, `+Y` up, `-Z` forward viewing direction).

### 3.2 Semantic glTF 2.0 Scene Hierarchy and Mesh Naming

The Web Studio relies on deterministic glTF node names for Dollhouse ceiling cutaway, click-to-inspect walls/openings/furniture, and wireframe/overlay toggles. Every exported `room.glb` MUST organize its scene nodes under a root node `room_root` with the following exact naming prefixes:

| Semantic Category | Required Node Name / Prefix | Example | Required `node.extras` Fields |
| :--- | :--- | :--- | :--- |
| Root Group | `room_root` | `room_root` | `room_id`, `units: "meters"`, `ceiling_height_m` |
| Floor | `floor` (exact or `floor_*`) | `floor` | `entity_type: "floor"`, `area_m2` |
| Ceiling | `ceiling` (exact or `ceiling_*`) | `ceiling` | `entity_type: "ceiling"`, `area_m2`, `height_m` |
| Structural Walls | `wall_<index>` | `wall_0`, `wall_1` | `entity_type: "wall"`, `entity_id`, `length_m`, `height_m`, `area_m2`, `inward_normal` |
| Windows | `window_<index>` | `window_0` | `entity_type: "window"`, `entity_id`, `wall_id`, `width_m`, `height_m`, `sill_height_m` |
| Doors | `door_<index>` | `door_0` | `entity_type: "door"`, `entity_id`, `wall_id`, `width_m`, `height_m` |
| Furniture | `furniture_<slug>_<index>` | `furniture_sofa_0` | `entity_type: "furniture"`, `entity_id`, `label`, `dimensions_xyz` |
| Architectural Trim | `trim_<type>_<index>` | `trim_baseboard_0` | `entity_type: "trim"` |

**Dollhouse Cutaway Rule**:
- When the Web Studio switches to **Dollhouse** mode, it hides every node whose name equals `ceiling` or starts with `ceiling_`.
- Wall meshes MUST use outward/inward consistent winding (front-facing toward the room interior, `doubleSided: false` on opaque structural wall shells when exterior faces are separated or cleanly back-face culled) so orbiting in Dollhouse mode lets users look directly into the room without front walls occluding the interior.

### 3.3 PBR Material Requirements
- Standard glTF 2.0 `pbrMetallicRoughness` materials embedded cleanly inside the binary GLB buffer (no broken external texture paths).
- Textures encoded as PNG or JPEG inside GLB `bufferViews`:
  - `baseColorTexture` (projectively baked from capture views, sRGB).
  - `normalTexture` (tangent-space normal map, linear).
  - `metallicRoughnessTexture` (linear, green channel = roughness, blue channel = metallic).
  - `occlusionTexture` (linear, red channel = ambient occlusion).
- Window glazing uses `alphaMode: "BLEND"`, `baseColorFactor: [0.82, 0.91, 0.96, 0.28]`, `roughnessFactor: 0.08`, `metallicFactor: 0.1`.

---

## 4. Mobile Native Platform Channel Contract

The Flutter application (`mobile/`) communicates with native iOS Swift (`ARKit` + LiDAR) and Android Kotlin (`ARCore` + Depth API) implementations through two locked platform channels.

### 4.1 MethodChannel: `com.roomtwin.app/depth_scanner`

#### `getCapabilities`
- **Arguments**: `null`
- **Returns (`Map<String, dynamic>`)**:
```json
{
  "platform": "ios",
  "deviceModel": "iPhone16,2",
  "supportsLidar": true,
  "supportsDepthApi": true,
  "supportsSceneMesh": true,
  "maxDepthRangeM": 5.0,
  "recommendedMode": "lidar_rgbd"
}
```
- On Android ARCore devices with Depth API support: `platform: "android"`, `supportsLidar: false`, `supportsDepthApi: true`, `recommendedMode: "arcore_depth"`.
- On devices without depth hardware: `supportsLidar: false`, `supportsDepthApi: false`, `recommendedMode: "rgb_only"`.

#### `startSession`
- **Arguments (`Map<String, dynamic>`)**:
```json
{
  "mode": "lidar_rgbd",
  "targetFps": 30,
  "captureDepth": true,
  "captureConfidence": true,
  "minTranslationM": 0.25,
  "minRotationDeg": 15.0,
  "outputDirectory": "/tmp/roomtwin/session_local_01"
}
```
- **Returns**:
```json
{
  "started": true,
  "activeMode": "lidar_rgbd",
  "sessionStartIso": "2026-12-28T00:30:00Z"
}
```

#### `captureKeyframe`
- **Arguments (`Map<String, dynamic>`, optional)**:
```json
{
  "frameId": "frame_000"
}
```
- **Returns (`Map<String, dynamic>`)**:
```json
{
  "frameId": "frame_000",
  "rgbPath": "/tmp/roomtwin/session_local_01/frame_000.jpg",
  "depthPath": "/tmp/roomtwin/session_local_01/frame_000_depth.png",
  "confidencePath": "/tmp/roomtwin/session_local_01/frame_000_conf.png",
  "depthScaleMPerUnit": 0.001,
  "timestampMs": 1766881800123,
  "trackingState": "normal",
  "blurScore": 182.4,
  "intrinsics": {
    "width": 640,
    "height": 480,
    "fx": 525.0,
    "fy": 525.0,
    "cx": 320.0,
    "cy": 240.0
  },
  "poseC2w4x4": [
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 1.45,
    0.0, 0.0, 1.0, 1.80,
    0.0, 0.0, 0.0, 1.0
  ]
}
```

#### `stopSession`
- **Arguments**: `null`
- **Returns**:
```json
{
  "stopped": true,
  "capturedFrameCount": 12
}
```

#### `disposeSession`
- **Arguments**: `null`
- **Returns**:
```json
{
  "disposed": true
}
```

### 4.2 EventChannel: `com.roomtwin.app/depth_stream`

Emits telemetry maps at `10-15 Hz` while a capture session is active:

```json
{
  "type": "pose_update",
  "timestampMs": 1766881800500,
  "trackingState": "normal",
  "poseC2w4x4": [
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 1.45,
    0.0, 0.0, 1.0, 1.80,
    0.0, 0.0, 0.0, 1.0
  ],
  "estimatedFloorY": 0.0,
  "nearestSurfaceDistanceM": 2.15,
  "coverageRatio": 0.42,
  "blurScore": 195.2,
  "shouldCaptureKeyframe": true,
  "guidanceMessage": "Slowly pan right along the next wall corner."
}
```

Supported `type` values:
- `"pose_update"`
- `"keyframe_captured"`
- `"coverage_update"`
- `"tracking_warning"`
- `"session_error"`

### 4.3 Native Depth Encoding and Pose Serialization Rules
- **iOS ARKit (`Swift`)**:
  - `ARFrame.sceneDepth` (preferring `smoothedSceneDepth` when available) provides `CVPixelBuffer` in float32 meters (`kCVPixelFormatType_DepthFloat32`). Convert to 16-bit unsigned integer millimeters (`uint16(clamp(meters * 1000.0, 0, 65535))`) and write as lossless 16-bit grayscale PNG with `depthScaleMPerUnit: 0.001`.
  - `ARCamera.transform` (`simd_float4x4`) is column-major right-handed Y-up meters; transpose to row-major 16-float list for `poseC2w4x4`.
- **Android ARCore (`Kotlin`)**:
  - `Frame.acquireDepthImage16Bits()` (or `Frame.acquireRawDepthImage16Bits()` when raw depth is enabled) yields `ImageFormat.DEPTH16` where all 16 bits encode unsigned little-endian millimeters (`0..65535` mm, with `0` denoting unknown depth and no embedded confidence bits). Write the 16-bit unsigned millimeters directly as a lossless 16-bit grayscale PNG with `depthScaleMPerUnit: 0.001`.
  - When confidence maps are requested, read per-pixel confidence (`0..255`, `ImageFormat.Y8`) from `Frame.acquireRawDepthConfidenceImage()` and write it as an 8-bit grayscale PNG (`confidencePath`).
  - `Camera.displayOrientedPose.toMatrix(floatArray, 0)` yields a column-major 4x4 float array in right-handed Y-up meters; transpose to row-major 16-float list for `poseC2w4x4`.
