# RoomTwin 3D

Photorealistic 3D room reconstruction and metric measurement platform spanning iOS (ARKit LiDAR), Android (ARCore Depth/ToF), and Web (Three.js/WebGL2 walkthrough studio).

RoomTwin 3D transforms multi-view room captures -- either metric RGB-D scans with 6DoF poses or pure multi-view RGB image sets -- into textured PBR 3D models (`room.glb`), Apple AR Quick Look packages (`room.usdz`), dense metric point clouds (`room.ply`), 2D architectural SVG blueprints (`floorplan.svg`), and structured metric data (`measurements.json`).

---

## Core Capabilities

- **Dual-Mode 3D Reconstruction**:
  - **RGB-D Metric Mode (`lidar_rgbd` / `arcore_depth`)**: Depth unprojection, 6DoF camera-to-world alignment, voxel/TSDF metric point fusion, and RANSAC Manhattan plane extraction achieving `<= 1.2 cm` mean wall error on LiDAR captures.
  - **Multi-View RGB-Only Mode (`rgb_only`)**: EXIF focal-length parsing, SIFT/ORB feature matching, Essential Matrix RANSAC pose recovery, dense multi-view stereo depth estimation, and interactive reference scale calibration.
- **Photorealistic PBR Baking**: Multi-view projective UV texture baking with cosine-weighted seam blending, tangent-space normal map synthesis, material-aware metallic-roughness maps, corner ambient occlusion, and window light portal estimation.
- **Interactive Web 3D Walkthrough Studio**:
  - First-Person eye-level navigation (`1.65 m` eye height with wall collision clamping).
  - Orbit Dollhouse mode with automatic `ceiling` mesh cutaway.
  - Photo-to-3D camera frustum overlay blending original capture frames over the live WebGL2 render.
  - Server-validated 3D laser tape measure with corner snapping and metric uncertainty bounds.
  - Synchronized 2D interactive SVG floorplan and one-click GLB/PLY/USDZ/SVG/JSON export.
- **Native Mobile Capture**: Flutter cross-platform scanner backed by native Swift ARKit LiDAR (`sceneDepth` / `smoothedSceneDepth`) and native Kotlin ARCore Depth (`acquireDepthImage16Bits` full 16-bit millimeter depth and `acquireRawDepthConfidenceImage` 8-bit confidence maps).
- **Synthetic Benchmark Rooms**: Three deterministic multi-view benchmark datasets (`modern_living_room`, `l_shaped_kitchen`, `master_bedroom`) with real rendered RGB frames, depth buffers, poses, and exact ground-truth metric blueprints.

---

## Architecture and Locked Contracts

- **System Architecture, Diagrams, and Performance Budgets**: [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)
- **Locked REST API, GLB Scene Graph, and Mobile Channel Contracts**: [contracts/CONTRACTS.md](./contracts/CONTRACTS.md)
- **Machine-Readable JSON Schemas**:
  - [contracts/capture_bundle.schema.json](./contracts/capture_bundle.schema.json)
  - [contracts/reconstruction_result.schema.json](./contracts/reconstruction_result.schema.json)
  - [contracts/measurements.schema.json](./contracts/measurements.schema.json)

---

## Repository Structure

```text
roomtwin-3d/
|-- docs/
|   \-- ARCHITECTURE.md              # End-to-end architecture, Mermaid diagrams, accuracy & latency charts
|-- contracts/
|   |-- CONTRACTS.md                 # Locked REST, GLB coordinate, and Mobile MethodChannel contracts
|   |-- capture_bundle.schema.json
|   |-- reconstruction_result.schema.json
|   \-- measurements.schema.json
|-- backend/                         # Python 3.12 FastAPI dual-mode CV/3D reconstruction engine
|-- web/                             # React + TypeScript + Three.js (WebGL2) walkthrough studio
|-- mobile/                          # Flutter app + iOS Swift ARKit LiDAR + Android Kotlin ARCore Depth
\-- .github/workflows/ci.yml         # Automated schema, no-emoji, backend, web, and mobile CI checks
```

---

## Development Setup

### 1. Backend Reconstruction Engine (`backend/`)

Requirements: Python 3.12+.

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Start the FastAPI reconstruction server on http://127.0.0.1:8000
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# Run backend unit, geometry accuracy, and API integration tests
pytest -v
```

### 2. Web 3D Walkthrough Studio (`web/`)

Requirements: Node.js 22+.

```bash
cd web
npm install

# Start local Vite dev server (proxies /api to http://127.0.0.1:8000)
npm run dev

# Typecheck, production build, and unit tests
npm run typecheck
npm run build
npm test
```

### 3. Mobile Capture App (`mobile/`)

Requirements: Flutter 3.24+ (Xcode 16+ for iOS ARKit LiDAR device builds, Android SDK 34+ for ARCore Depth builds).

```bash
cd mobile
flutter pub get

# Static analysis and Dart unit/widget tests
flutter analyze
flutter test

# Build / run on physical LiDAR iOS or ARCore Android device
flutter run
```

---

## Built-in Benchmark Datasets

Start the backend and trigger a real end-to-end reconstruction against any benchmark room:

```bash
# List available benchmark rooms and ground-truth dimensions
curl -s http://127.0.0.1:8000/api/datasets | jq

# Run real LiDAR RGB-D reconstruction on Modern Living Room
curl -s -X POST http://127.0.0.1:8000/api/sessions/from-dataset/modern_living_room \
  -H "Content-Type: application/json" \
  -d '{"mode": "lidar_rgbd"}' | jq

# Run real Multi-View RGB-Only photogrammetry with scale reference
curl -s -X POST http://127.0.0.1:8000/api/sessions/from-dataset/l_shaped_kitchen \
  -H "Content-Type: application/json" \
  -d '{"mode": "rgb_only", "scale_reference_m": 2.70}' | jq
```

---

## Quality Gates and CI

Every Pull Request targeting `main` is validated by `.github/workflows/ci.yml`:
1. **Contracts and Hygiene**: Validates all JSON schemas in `contracts/` and enforces the strict no-emoji / no-dingbat policy across code and documentation.
2. **Backend**: Executes the full `pytest` suite covering RGB-D fusion, RGB-only SfM, PBR texture baking, GLB/PLY/USDZ/SVG export, and metric accuracy bounds.
3. **Web**: Executes TypeScript checking, Vite production bundle verification, and Vitest tests.
4. **Mobile**: Executes `flutter analyze` and `flutter test` across capture controllers, platform channel serializers, and upload pipelines.
