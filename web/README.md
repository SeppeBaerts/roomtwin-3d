# RoomTwin 3D Web Walkthrough Studio

Interactive dark architectural 3D studio built with React 18, TypeScript, Vite 6, and Three.js (WebGL2). Conforms directly to [contracts/CONTRACTS.md](../contracts/CONTRACTS.md).

## Key Capabilities

- **Photorealistic WebGL2 Renderer**: `ACESFilmicToneMapping`, sRGB output, `PCFSoftShadowMap` shadows, `PMREMGenerator` + `RoomEnvironment` IBL reflections, and anisotropic texture filtering preserving PBR `map`, `normalMap`, `roughnessMap`, `metalnessMap`, and `aoMap`.
- **Dynamic Window Portal Lighting**: Consumes `measurements.light_portals` (or window openings fallback) across 4 lighting atmospheres (`Daylight`, `Golden Hour`, `Evening`, `Studio`) plus a live exposure slider (`0.6` to `1.8 EV`).
- **Navigation Modes**: First-Person Walkthrough (`1.65 m` eye height, WASD/Arrows, drag look, floor-click teleport, non-convex room polygon collision clamping, on-screen D-pad), Dollhouse Orbit with automatic smart ceiling cutaway, Top-Down Metric Floorplan Blueprint (`OrthographicCamera` + interactive click-to-teleport SVG), and Photo Match overlay (`pose_c2w_4x4` + intrinsics vertical FOV with opacity crossfade and split wipe).
- **Render Modes**: `PBR`, `Point Cloud` (`room.ply` via `PLYLoader` with mesh-sampled fallback), `Depth` (Turbo colormap shader), `Clay` (warm matte plaster), and `Wireframe`.
- **Laser Tape Measure & Scale Calibration**: Snaps magnetically to wall corners, openings, and furniture vertices; calls `POST /api/sessions/{id}/measure` with local 3D vector fallback; supports live rescaling via `POST /api/sessions/{id}/calibrate-scale`.
- **Dual-Source Capture Studio**: One-click reconstruction for all 3 benchmark rooms (`modern_living_room`, `l_shaped_kitchen`, `master_bedroom`) in `lidar_rgbd` or `rgb_only` mode, drag-and-drop multi-view upload (3 to 60 images + optional 16-bit depth maps and `manifest.json`), and live SSE progress telemetry with polling fallback.

## Commands

```bash
cd web
npm install
npm run dev        # Starts Vite on http://127.0.0.1:5173 (proxies /api to :8000)
npm run typecheck  # Strict tsc --noEmit
npm test           # Vitest + React Testing Library suite
npm run build      # Production build to web/dist
```

## Programmatic Debug Hook

When mounted in a browser, the studio exposes `window.__ROOMTWIN_VIEWER__` with read-only state inspection (`getState()`), camera helpers (`setCamera`, `setCameraMode`, `teleportTo`, `focusEntity`, `setPhotoFrame`), render/lighting switchers (`setRenderMode`, `setLighting`, `setExposure`, `setCeilingCutaway`), and world-to-screen projection (`projectPoint`).
