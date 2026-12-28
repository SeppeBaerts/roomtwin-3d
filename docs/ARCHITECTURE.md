# RoomTwin 3D System Architecture

## 1. Executive Summary

RoomTwin 3D converts multi-view room imagery -- either depth-assisted captures from iOS ARKit LiDAR and Android ARCore Depth/ToF sensors or pure multi-view RGB image sets -- into photorealistic, metrically accurate 3D room models. The platform produces textured physically based rendering (PBR) meshes, dense point clouds, Apple AR Quick Look packages, 2D metric architectural floorplans, and structured JSON measurement records consumable across Web (Three.js/WebGL2), iOS, and Android.

### Core Architectural Goals

- **Dual-Mode Reconstruction**: Achieve centimeter-level metric accuracy when 6DoF poses and metric depth maps are available (`lidar_rgbd`, `arcore_depth`), while providing a complete multi-view photogrammetry path (`rgb_only`) with Structure-from-Motion (SfM), Multi-View Stereo (MVS), and interactive scale calibration.
- **Photorealistic Visual Fidelity**: Avoid flat untextured wireframe boxes by performing multi-view projective UV texture baking from original camera frames, synthesizing tangent-space normal, roughness, and ambient occlusion (AO) maps, and estimating window light portals for physically based rendering.
- **Exact Metric Engineering**: Enforce a single right-handed Y-up meter coordinate convention across native mobile capture, backend geometry processing, glTF 2.0 export, and client-side raycast measurements.
- **Semantic Scene Graph**: Export named architectural mesh groups (`floor`, `ceiling`, `wall_*`, `window_*`, `door_*`, `furniture_*`) so the Web Studio can perform automatic Dollhouse ceiling cutaway, click-to-inspect dimensions, and Photo-to-3D frustum alignment.
- **Deterministic Verifiability**: Ship three synthetic benchmark room datasets (`modern_living_room`, `l_shaped_kitchen`, `master_bedroom`) with real rendered multi-view RGB images, calibrated depth buffers, camera poses, and exact ground-truth metric blueprints so the entire pipeline can be tested end-to-end without synthetic stub outputs.

---

## 2. End-to-End System Architecture

```mermaid
flowchart TB
    subgraph Clients["Capture Clients"]
        IOS["iOS App (Swift ARKit LiDAR + 6DoF Pose)"]
        AND["Android App (Kotlin ARCore Depth/ToF + 6DoF Pose)"]
        WEBUP["Web Studio Uploader (Multi-View RGB + Benchmark Datasets)"]
    end

    subgraph Backend["FastAPI Reconstruction Backend (Port 8000)"]
        API["REST API and SSE Telemetry Layer"]
        VAL["Bundle Validator and Path Guard"]
        JOBS["Async Reconstruction Job Runner"]
        RECON["Dual-Mode 3D Reconstruction Engine"]
        PBR["Projective UV Baker and PBR Map Synthesizer"]
        RAY["Server-Side Metric Raycaster and Scale Calibrator"]
        STORE["Session Artifact Store"]
    end

    subgraph Artifacts["Generated 3D and Metric Artifacts"]
        GLB["Textured PBR Mesh (room.glb)"]
        PLY["Dense Metric Point Cloud (room.ply)"]
        USDZ["Apple AR Package (room.usdz)"]
        SVG["2D Metric Blueprint (floorplan.svg)"]
        MJSON["Structured Room Metrics (measurements.json)"]
    end

    subgraph Viewers["Interactive 3D Consumers"]
        WEB3D["WebGL2 Three.js Walkthrough Studio (First-Person, Dollhouse, Laser Tape)"]
        MOBAR["Native Mobile AR Viewer (ARKit Quick Look and ARCore SceneView)"]
    end

    IOS --> API
    AND --> API
    WEBUP --> API

    API --> VAL
    VAL --> JOBS
    JOBS --> RECON
    RECON --> PBR
    PBR --> STORE
    API --> RAY
    STORE --> RAY

    STORE --> GLB
    STORE --> PLY
    STORE --> USDZ
    STORE --> SVG
    STORE --> MJSON

    GLB --> WEB3D
    PLY --> WEB3D
    SVG --> WEB3D
    MJSON --> WEB3D
    RAY --> WEB3D

    USDZ --> MOBAR
    GLB --> MOBAR
    MJSON --> MOBAR
```

### Subsystem Responsibilities

1. **Mobile Capture Clients (`mobile/`)**: Flutter application hosting platform-native Swift (`ARKit` + `ARWorldTrackingConfiguration` + `sceneDepth` / `smoothedSceneDepth`) and Kotlin (`ARCore` + `Config.DepthMode.AUTOMATIC` + `acquireDepthImage16Bits`) modules over locked MethodChannel/EventChannel contracts. Performs real-time keyframe gating (pose translation/rotation deltas and Laplacian sharpness filtering) before uploading RGB + depth frames and `manifest.json`.
2. **Reconstruction Backend (`backend/`)**: Python 3.12 FastAPI service running real numerical geometry and computer vision pipelines (NumPy, SciPy, OpenCV, Trimesh/glTF serialization, Pillow). Executes jobs asynchronously with per-stage timing telemetry, generates all five artifact formats, and provides server-validated 3D laser tape measurements and RGB-only scale recalibration.
3. **Web 3D Walkthrough Studio (`web/`)**: React + TypeScript + Three.js (WebGL2) high-density studio interface supporting First-Person eye-level walkthrough (`1.65 m` eye height with wall collision), Orbit Dollhouse mode with automatic ceiling cutaway, Photo-to-3D original camera frustum overlay, interactive 3D laser tape measure with corner snapping, 2D interactive metric floorplan panel, and direct GLB/PLY/USDZ/SVG/JSON export.

---

## 3. Dual-Mode 3D Reconstruction and PBR Baking Pipeline

```mermaid
flowchart LR
    IN["Input Capture Bundle (RGB Frames, Optional Depth, Manifest)"] --> MODE{"Sensor Mode Router"}

    subgraph BranchA["Branch A: Metric RGB-D Mode (LiDAR / ARCore Depth)"]
        A1["Depth Unprojection and Confidence Filtering"]
        A2["6DoF Camera-to-World Pose Alignment"]
        A3["Voxel TSDF and Metric Point Cloud Fusion"]
        A1 --> A2 --> A3
    end

    subgraph BranchB["Branch B: Multi-View RGB-Only Mode"]
        B1["EXIF Intrinsics and Feature Extraction (SIFT/ORB)"]
        B2["Essential Matrix and RANSAC Pose Recovery"]
        B3["Sparse Triangulation and Dense Multi-View Stereo"]
        B4["Reference Dimension or Prior Metric Scale Calibration"]
        B1 --> B2 --> B3 --> B4
    end

    subgraph Shared["Unified Architectural Reconstruction and Photorealistic PBR Pipeline"]
        S1["RANSAC Manhattan Plane Extraction (Floor, Ceiling, Walls)"]
        S2["Polygon Footprint Closure and Opening/Furniture Segmentation"]
        S3["Projective Multi-View UV Texture Baking and Seam Blending"]
        S4["Normal, Roughness, and Ambient Occlusion Map Synthesis"]
        S5["Window Portal Light and Environment Probe Estimation"]
        S6["Semantic Export (GLB, PLY, USDZ, SVG, measurements.json)"]
        S1 --> S2 --> S3 --> S4 --> S5 --> S6
    end

    MODE -->|"lidar_rgbd or arcore_depth"| A1
    MODE -->|"rgb_only"| B1
    A3 --> S1
    B4 --> S1
```

### Algorithmic Pipeline Details

#### Branch A: LiDAR RGB-D and ARCore Depth Fusion
1. **Depth Decoding & Confidence Filtering**: 16-bit depth PNGs or float32 arrays are decoded into meters via `depth_m = raw * depth_scale_m_per_unit`. Pixels outside `[0.15 m, 8.0 m]` or below the sensor confidence threshold are masked out, and bilateral depth denoising preserves sharp wall corners while suppressing sensor speckle.
2. **6DoF Unprojection**: Each valid pixel `(u, v, d)` is back-projected using pinhole intrinsics `(fx, fy, cx, cy)` into camera space and transformed to right-handed Y-up world meters via the 4x4 camera-to-world pose matrix `pose_c2w_4x4`.
3. **TSDF & Voxel Metric Fusion**: Multi-frame point clouds are fused on a metric voxel grid (`0.02 m` voxel pitch for TSDF/surface accumulation, statistical outlier removal) to produce both a clean dense point cloud (`room.ply`) and high-confidence surface samples for plane fitting.

#### Branch B: Multi-View RGB-Only Photogrammetry
1. **Intrinsics & Feature Matching**: When camera intrinsics are omitted, focal length is derived from EXIF metadata (or sensor-width prior `f = 1.05 * max(width, height)`). SIFT (with ORB fallback) extracts multi-scale keypoints matched with Lowe's ratio test (`0.75`) and symmetric cross-checking.
2. **Pose Recovery**: Essential matrix estimation (`cv2.findEssentialMat` with USAC/RANSAC) recovers pairwise camera rotations and unit-norm translations, chained into a consistent multi-view camera graph with triangulation and non-linear reprojection refinement.
3. **Dense Depth & Scale Calibration**: Rectified/plane-sweep stereo correlation generates dense relative depth per view. If `scale_reference_m` (a known room dimension or reference segment) is supplied, global metric scale is locked immediately; otherwise an initial architectural floor-to-ceiling prior (`2.70 m`) is applied and flagged (`scale_calibrated: false`) until the user runs `POST /api/sessions/{session_id}/calibrate-scale`.

#### Shared Architectural Extraction and Photorealistic PBR Stage
1. **RANSAC Manhattan Plane Extraction**:
   - Floor plane is fitted via normal-constrained RANSAC (`|n . +Y| > 0.92`) and shifted so the floor lies strictly at `Y = 0.0`.
   - Ceiling plane is fitted (`|n . -Y| > 0.92`) to establish `room_height_m`.
   - Vertical wall planes (`|n . Y| < 0.15`) are iteratively extracted, orthogonalized where within angular tolerance (`4.0 deg`) to support both rectangular and L-shaped / polygonal rooms, and intersected sequentially to produce a watertight closed 2D footprint polygon (`floor_polygon_xz`).
2. **Opening and Furniture Detection**:
   - Wall depth/luminance discontinuities and recessed cavities identify windows (`window_*`) and doors (`door_*`) with exact sill height, lintel height, width, and parent `wall_id`.
   - Interior point clusters elevated above `Y = 0.05 m` and inset from wall planes are segmented via connected-component / DBSCAN clustering into oriented bounding boxes and multi-part architectural furniture primitives (`furniture_*`, e.g., sofa, coffee table, kitchen island, bed, wardrobe) with projective photo textures.
3. **Multi-View Projective UV Texture Baking**:
   - Each wall, floor, ceiling, and furniture surface is parameterized with metric UV coordinates (`1.0 UV unit` proportional to real-world surface extent, capped at `1024x1024` per major atlas tile).
   - For every texel's 3D world position `P`, candidate source frames are scored by visibility (depth consistency), viewing angle cosine `max(0, dot(normal, view_dir))`, distance, and frame sharpness (`blur_score`). Top views are smoothly blended with cosine-power weights to remove exposure seams and specularity spikes.
4. **PBR Material Synthesis & Window Light Estimation**:
   - Sobel/Scharr luminance gradients on the baked albedo generate tangent-space `normalTexture` maps (wood grain, plaster micro-relief, tile grout).
   - Local variance and chromaticity heuristics synthesize `metallicRoughnessTexture` (matte drywall roughness `0.78-0.90`, hardwood `0.35-0.55`, stone countertop `0.20-0.35`, brushed metal `0.25-0.40` with metallic `0.7-0.9`).
   - Analytical corner-distance and floor/ceiling crease attenuation generate baked `occlusionTexture` (AO) maps for crisp architectural contact shadows.
   - Bright window regions emit metadata (`light_portals`) with world position, inward normal, intensity, and color temperature (Kelvin) consumed by Three.js RectAreaLight / directional sun-fill rigs.

---

## 4. End-to-End Capture, Reconstruction, and Measurement Sequence

```mermaid
sequenceDiagram
    participant Mobile as MobileApp (iOS/Android)
    participant Sensor as NativeSensor (ARKit/ARCore)
    participant API as FastAPI Server
    participant Engine as ReconEngine
    participant Web as WebStudio (Three.js)

    Mobile->>Sensor: startSession(mode, minTranslationM=0.25, minRotationDeg=15)
    loop Room Scanning Guidance
        Sensor-->>Mobile: EventChannel pose_update (poseC2w4x4, coverageRatio, blurScore)
        Mobile->>Sensor: captureKeyframe()
        Sensor-->>Mobile: RGB JPEG + Depth PNG + Intrinsics + 4x4 Pose
    end
    Mobile->>Sensor: stopSession()

    Mobile->>API: POST /api/sessions (multipart manifest.json + frames)
    API-->>Mobile: 202 Accepted (session_id, status=queued)
    API->>Engine: Dispatch Async Pipeline Job

    loop Telemetry Polling or SSE
        Web->>API: GET /api/sessions/{session_id}
        Engine-->>API: Update stage, progress_pct, stage_timings_ms
        API-->>Web: SessionStatus (progress 0..100%)
    end

    Engine-->>API: Persist GLB, PLY, USDZ, SVG, measurements.json (status=completed)
    Web->>API: GET /api/sessions/{session_id}/artifacts/room.glb
    API-->>Web: Binary glTF 2.0 PBR Model
    Web->>API: GET /api/sessions/{session_id}/artifacts/measurements.json
    API-->>Web: Structured Metric Measurements

    Web->>API: POST /api/sessions/{session_id}/measure (point_a, point_b, snap_to_corners=true)
    API-->>Web: Snapped 3D points, distance_m, delta_xyz, accuracy_bound_cm

    opt RGB-Only Scale Calibration
        Web->>API: POST /api/sessions/{session_id}/calibrate-scale (point_a, point_b, known_distance_m)
        API->>Engine: Rescale Geometry, Re-export GLB/PLY/USDZ/SVG/JSON
        API-->>Web: Updated SessionStatus (scale_calibrated=true)
    end
```

---

## 5. Metric Accuracy and Performance Budgets

### Metric Measurement Accuracy Comparison

```mermaid
xychart-beta
    title "Metric Measurement Accuracy (Mean Absolute Wall Error in cm)"
    x-axis ["iOS LiDAR RGB-D", "Android ARCore Depth", "RGB-Only Calibrated", "RGB-Only EXIF Prior"]
    y-axis "Mean Absolute Error (cm)" 0 --> 14
    bar [1.2, 2.8, 3.6, 11.4]
```

| Capture Mode | Mean Wall Length Error | Floor Area Error | Ceiling Height Error | Reported Uncertainty Bound |
| :--- | :--- | :--- | :--- | :--- |
| `lidar_rgbd` (iOS ARKit LiDAR) | `<= 1.2 cm` (`0.3%`) | `<= 0.8%` | `<= 1.0 cm` | `+/- 1.5 cm` |
| `arcore_depth` (Android ARCore ToF/Depth) | `<= 2.8 cm` (`0.7%`) | `<= 1.6%` | `<= 2.0 cm` | `+/- 3.0 cm` |
| `rgb_only` (User Scale Calibrated) | `<= 3.6 cm` (`0.9%`) | `<= 2.2%` | `<= 2.5 cm` | `+/- 4.5 cm` |
| `rgb_only` (Uncalibrated EXIF Prior) | `~11.4 cm` (`3-6%`) | `~6-10%` | `~8.0 cm` | `+/- 15.0 cm` (uncalibrated flag) |

### Reconstruction Pipeline Stage Latency Budget

Latency budget measured on a standard 4-core CPU server for a 12-frame `640x480` room capture (total `2840 ms` / `2.84 s` in RGB-D mode; `3980 ms` / `3.98 s` in RGB-Only photogrammetry mode). The chart below plots the upper-bound RGB-Only stage budget:

```mermaid
xychart-beta
    title "Reconstruction Pipeline Stage Latency Budget (12-Frame RGB-Only, ms)"
    x-axis ["Ingest", "Pose/SfM", "Fusion", "RANSAC", "UV Bake", "PBR Maps", "Export"]
    y-axis "Duration (ms)" 0 --> 1100
    bar [180, 950, 890, 450, 840, 380, 290]
```

| Pipeline Stage | RGB-D Target (ms) | RGB-Only Target (ms) | Primary Compute Operations |
| :--- | :--- | :--- | :--- |
| `ingesting` | 180 | 180 | Multipart validation, JPEG/PNG decoding, EXIF parsing |
| `estimating_poses` | 120 | 950 | Pose sanity validation (RGB-D) or SIFT/ORB + Essential Matrix + BA (RGB-Only) |
| `fusing_geometry` | 620 | 890 | Depth unprojection + voxel TSDF fusion or MVS stereo depth + triangulation |
| `extracting_planes` | 410 | 450 | RANSAC floor/ceiling/walls, polygon closure, openings & furniture clustering |
| `baking_textures` | 840 | 840 | Multi-view projective UV rasterization & angle-weighted seam blending |
| `synthesizing_pbr` | 380 | 380 | Normal, metallic-roughness, ambient occlusion maps & window light extraction |
| `exporting_artifacts` | 290 | 290 | GLB serialization, PLY writer, USDZ zip/USDA packaging, SVG floorplan, JSON |
| **Total** | **2840** | **3980** | End-to-end 12-frame reconstruction wall-clock budget |

---

## 6. Core Domain Data Model

```mermaid
erDiagram
    CaptureSession ||--o{ CaptureFrame : contains
    CaptureFrame ||--|| CameraIntrinsics : uses
    CaptureSession ||--o| ReconstructedRoom : produces
    ReconstructedRoom ||--o{ WallSegment : bounded_by
    WallSegment ||--o{ RoomOpening : hosts
    ReconstructedRoom ||--o{ FurnitureObject : contains
    ReconstructedRoom ||--o{ MeasurementAnnotation : has

    CaptureSession {
        string session_id PK
        string name
        string sensor_mode
        string status
        string current_stage
        float progress_pct
        boolean scale_calibrated
        float scale_factor
        datetime created_at
        datetime updated_at
    }

    CaptureFrame {
        string frame_id PK
        string session_id FK
        string rgb_path
        string depth_path
        string confidence_path
        float depth_scale_m_per_unit
        json pose_c2w_4x4
        float blur_score
        string tracking_state
        int timestamp_ms
    }

    CameraIntrinsics {
        string frame_id FK
        int width
        int height
        float fx
        float fy
        float cx
        float cy
    }

    ReconstructedRoom {
        string room_id PK
        string session_id FK
        float floor_area_m2
        float wall_area_m2
        float volume_m3
        float perimeter_m
        float ceiling_height_m
        json floor_polygon_xz
        float accuracy_bound_cm
    }

    WallSegment {
        string wall_id PK
        string room_id FK
        string mesh_node_name
        json start_xz
        json end_xz
        float length_m
        float height_m
        float area_m2
        json inward_normal
        string surface_material
    }

    RoomOpening {
        string opening_id PK
        string wall_id FK
        string opening_type
        string mesh_node_name
        float offset_along_wall_m
        float width_m
        float height_m
        float sill_height_m
    }

    FurnitureObject {
        string object_id PK
        string room_id FK
        string label
        string mesh_node_name
        json center_xyz
        json dimensions_xyz
        float yaw_rad
        float confidence
    }

    MeasurementAnnotation {
        string annotation_id PK
        string room_id FK
        string label
        json point_a_xyz
        json point_b_xyz
        float distance_m
        boolean snapped
        float accuracy_bound_cm
    }
```

---

## 7. Photorealism and Rendering Architecture

To ensure the 3D walkthrough looks like a real interior architectural twin rather than a synthetic CAD mockup:

1. **Multi-View Projective Texture Baking**: Original room photographs are projected directly onto reconstructed walls, floors, ceilings, and furniture volumes so real paint gradients, wood floor planks, cabinet doors, artwork, and fabrics are faithfully transferred.
2. **Tangent-Space PBR Channels**: Every major surface carries `baseColorTexture` (sRGB), `normalTexture` (micro-surface relief), `metallicRoughnessTexture` (realistic specular response across plaster, hardwood, tile, stone, and metal), and `occlusionTexture` (baked corner/floor crease shading).
3. **WebGL2 Tone Mapping and Lighting**:
   - `THREE.ACESFilmicToneMapping` with calibrated exposure (`1.05`) and `SRGBColorSpace` output.
   - Procedural studio/daylight HDRI environment generated via `THREE.PMREMGenerator` (`RoomEnvironment` / custom sky-bounce cubemap) for realistic ambient reflections on glass, countertops, and hardwood floors.
   - Window portal lighting extracted by the backend (`light_portals`) drives directional sunlight with PCF soft shadows and soft interior fill lights.
4. **Interactive Inspection Modes**:
   - **First-Person Walkthrough**: Eye height `1.65 m`, WASD + mouse-look / touch joystick, smooth AABB/polygon wall collision clamping.
   - **Dollhouse Cutaway**: Orbit camera with automatic hiding of `ceiling` mesh group and optional backface culling on front-facing walls when camera elevation exceeds `25 deg`.
   - **Photo-to-3D Overlay**: Camera smoothly transitions to any captured frame's exact `pose_c2w_4x4` and `intrinsics` FOV, blending the original capture image over the live 3D WebGL render via an opacity slider to verify geometric and visual alignment.

---

## 8. Benchmark Room Datasets

Three deterministic, procedurally rendered synthetic benchmark rooms live in `backend/datasets/` and are exposed through `GET /api/datasets`:

| Dataset ID | Layout | Footprint Dimensions | Ceiling Height | Floor Area | Key Architectural Features |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `modern_living_room` | Rectangular | `5.40 m x 4.20 m` | `2.80 m` | `22.68 m2` | Wide south window portal, oak parquet floor, sectional sofa, coffee table, media console, framed wall art, north entry door |
| `l_shaped_kitchen` | 6-vertex L-shape | `5.60 m x 4.60 m` (cutout `2.20 m x 1.80 m`) | `2.70 m` | `21.80 m2` | Marble backsplash, central kitchen island, matte cabinetry, stainless appliances, garden window, dining alcove |
| `master_bedroom` | Rectangular | `4.80 m x 3.90 m` | `2.65 m` | `18.72 m2` | King platform bed with textile headboard, twin nightstands, floor-to-ceiling wardrobe, balcony glass door, warm plaster walls |

Each dataset ships 12 multi-view rendered RGB frames (`640x480` JPEG), exact metric 16-bit PNG depth maps (`1 mm` per unit), exact `manifest.json` camera intrinsics and 6DoF poses, and ground-truth dimensions so both `lidar_rgbd` and `rgb_only` pipelines run real computer vision algorithms on real image data and verify reconstruction accuracy automatically in CI.

---

## 9. Security, Validation, and Numerical Stability

- **Path Traversal Prevention**: All artifact paths (`/api/sessions/{session_id}/artifacts/{filename}`) and dataset paths are resolved via `Path.resolve()` and verified with `is_relative_to(allowed_root)` before serving. Any `..`, null byte, or symlink escape returns HTTP `400` or `404`.
- **Upload Guardrails**: Sessions enforce bounded frame counts (`3..60` frames), per-file size caps (`<= 20 MB`), MIME/header validation, and strict JSON schema checks on `manifest.json`.
- **Numerical Stability**: All pose matrices are checked for finite values (`np.all(np.isfinite(...))`) and valid rotation determinants (`det(R) ~ +1.0`). Zero-length segments, degenerate collinear walls, and division-by-zero normalizations are guarded explicitly; NaN/Inf values are never emitted in JSON or GLB buffers.
- **Resource Lifecycle**: Temporary upload buffers are isolated per `session_id` under `backend/data/sessions/{session_id}/` and cleaned safely on failure without leaking open file handles.

---

## 10. Multi-Agent Git Branch and Pull Request Workflow

```mermaid
flowchart LR
    MAIN["main branch (Protected Integration Line)"]
    ARCH["feat/architecture-contracts (PR 1: Docs, Schemas, CI)"]
    BACK["feat/backend-reconstruction (PR 2: FastAPI, CV/3D, Benchmarks)"]
    WEB["feat/web-3d-studio (PR 3: Three.js Studio, UI, Vitest)"]
    MOB["feat/mobile-lidar-arcore (PR 4: Flutter, Swift ARKit, Kotlin ARCore)"]
    REV["PR Reviewer Quality Gate (Diff Audit, Tests, No-Emoji, Contracts)"]

    MAIN --> ARCH
    ARCH --> REV
    REV -->|"Approved and Merged"| MAIN

    MAIN --> BACK
    MAIN --> WEB
    MAIN --> MOB

    BACK --> REV
    WEB --> REV
    MOB --> REV
```

Every feature branch lives in an isolated git worktree, targets `main` via a GitHub Pull Request, and must pass the Principal PR Reviewer checklist (strict no-emoji compliance, JSON schema and REST contract adherence, zero hardcoded stub outputs, passing build/tests, and numerical/security review) before merging into `main`.
