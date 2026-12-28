"""Production FastAPI server for RoomTwin 3D implementing contracts/CONTRACTS.md."""

from __future__ import annotations

import asyncio
import json
import mimetypes
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from jsonschema import ValidationError

from app.config import (
    ALLOWED_IMAGE_CONTENT_TYPES,
    DATASETS_DIR,
    LOCKED_DATASET_IDS,
    MAX_FRAMES,
    MAX_UPLOAD_BYTES_PER_FILE,
    MIN_FRAMES,
    SERVICE_NAME,
    SERVICE_VERSION,
    STATIC_DIR_ENV,
    SUPPORTED_MODES,
    ensure_directories,
    get_cors_origins,
)
from app.datasets.generator import ensure_all_datasets
from app.datasets.specs import ALL_ROOM_SPECS
from app.pipeline.exporters import rebuild_artifacts_from_scaled_measurements
from app.pipeline.measurements import compute_calibration_ratio, measure_points, rescale_measurements_dict
from app.pipeline.orchestrator import run_reconstruction_pipeline
from app.schemas import (
    CalibrateScaleRequest,
    FRAME_ID_RE,
    FromDatasetRequest,
    MeasureRequest,
    SESSION_ID_RE,
    validate_capture_bundle,
    validate_measurements,
)
from app.storage import SessionStore, utc_now_iso

mimetypes.add_type("model/gltf-binary", ".glb")
mimetypes.add_type("model/vnd.usdz+zip", ".usdz")
mimetypes.add_type("image/svg+xml", ".svg")

_SAFE_UPLOAD_EXT_RE = re.compile(r"^\.(jpg|jpeg|png|webp)$", re.IGNORECASE)
_ARTIFACT_MIME_TYPES: dict[str, str] = {
    ".glb": "model/gltf-binary",
    ".usdz": "model/vnd.usdz+zip",
    ".ply": "application/octet-stream",
    ".svg": "image/svg+xml",
    ".json": "application/json",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


def _error_response(status_code: int, code: str, message: str, details: dict[str, Any] | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "details": details or {}}},
    )


class AppError(Exception):
    def __init__(self, status_code: int, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details or {}


def create_app(
    *,
    sessions_root: Path | None = None,
    datasets_root: Path | None = None,
    auto_generate_datasets: bool = True,
) -> FastAPI:
    ds_root = (datasets_root or DATASETS_DIR).resolve()
    store = SessionStore(root=sessions_root)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        ensure_directories()
        if auto_generate_datasets:
            ensure_all_datasets(output_root=ds_root)
        yield

    app = FastAPI(title="RoomTwin 3D Reconstruction API", version=SERVICE_VERSION, lifespan=lifespan)
    app.state.store = store
    app.state.datasets_root = ds_root

    app.add_middleware(
        CORSMiddleware,
        allow_origins=get_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.exception_handler(AppError)
    async def _handle_app_error(_req: Request, exc: AppError) -> JSONResponse:
        return _error_response(exc.status_code, exc.code, exc.message, exc.details)

    @app.exception_handler(HTTPException)
    async def _handle_http_exc(_req: Request, exc: HTTPException) -> JSONResponse:
        code = "NOT_FOUND" if exc.status_code == 404 else "BAD_REQUEST" if exc.status_code == 400 else "HTTP_ERROR"
        return _error_response(exc.status_code, code, str(exc.detail))

    def _launch_pipeline_job(
        session_id: str,
        input_dir: Path,
        sensor_mode: str,
        manifest: dict[str, Any] | None = None,
        frame_filenames: list[tuple[str, str, str | None, str | None]] | None = None,
        scale_reference_m: float | None = None,
    ) -> None:
        def _worker() -> None:
            artifacts_dir = store.artifacts_dir(session_id)
            try:
                store.update(session_id, status="processing", current_stage="ingesting", progress_pct=5.0)

                def _cb(stage: str, pct: float, timings: dict[str, float]) -> None:
                    store.update(
                        session_id,
                        status="processing",
                        current_stage=stage,
                        progress_pct=round(float(pct), 2),
                        stage_timings_ms=timings,
                    )

                result = run_reconstruction_pipeline(
                    session_id=session_id,
                    input_dir=input_dir,
                    artifacts_dir=artifacts_dir,
                    sensor_mode=sensor_mode,
                    manifest=manifest,
                    frame_filenames=frame_filenames,
                    scale_reference_m=scale_reference_m,
                    progress_cb=_cb,
                )
                store.update(
                    session_id,
                    status="completed",
                    current_stage="completed",
                    progress_pct=100.0,
                    **result,
                )
            except Exception as exc:
                store.update(
                    session_id,
                    status="failed",
                    current_stage="failed",
                    progress_pct=0.0,
                    error={"code": "RECONSTRUCTION_FAILED", "message": str(exc), "details": None},
                )

        t = threading.Thread(target=_worker, name=f"roomtwin-{session_id}", daemon=True)
        t.start()

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        available = sum(1 for ds_id in LOCKED_DATASET_IDS if (ds_root / ds_id / "manifest.json").is_file())
        return {
            "status": "ok",
            "service": SERVICE_NAME,
            "version": SERVICE_VERSION,
            "supported_modes": list(SUPPORTED_MODES),
            "datasets_available": available,
            "timestamp": utc_now_iso(),
        }

    @app.get("/api/datasets")
    async def list_datasets() -> dict[str, Any]:
        ensure_all_datasets(output_root=ds_root)
        datasets: list[dict[str, Any]] = []
        for ds_id in LOCKED_DATASET_IDS:
            gt_path = ds_root / ds_id / "ground_truth.json"
            manifest_path = ds_root / ds_id / "manifest.json"
            if not gt_path.is_file() or not manifest_path.is_file():
                continue
            gt = json.loads(gt_path.read_text(encoding="utf-8"))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            preview_frames = [
                {
                    "frame_id": f["frame_id"],
                    "url": f"/api/datasets/{ds_id}/frames/{f['frame_id']}",
                }
                for f in manifest.get("frames", [])
            ]
            datasets.append(
                {
                    "dataset_id": ds_id,
                    "name": gt["name"],
                    "description": gt["description"],
                    "layout_type": gt["layout_type"],
                    "frame_count": gt["frame_count"],
                    "supported_modes": ["lidar_rgbd", "rgb_only"],
                    "thumbnail_url": f"/api/datasets/{ds_id}/frames/frame_000",
                    "preview_frames": preview_frames,
                    "ground_truth": {
                        "floor_area_m2": gt["floor_area_m2"],
                        "perimeter_m": gt["perimeter_m"],
                        "ceiling_height_m": gt["ceiling_height_m"],
                        "volume_m3": gt["volume_m3"],
                        "wall_count": gt["wall_count"],
                        "opening_count": gt["opening_count"],
                        "furniture_count": gt["furniture_count"],
                        "bounding_box_m": gt["bounding_box_m"],
                    },
                }
            )
        return {"datasets": datasets}

    @app.get("/api/datasets/{dataset_id}/frames/{frame_id}")
    async def get_dataset_frame(dataset_id: str, frame_id: str) -> FileResponse:
        if dataset_id not in ALL_ROOM_SPECS:
            raise AppError(404, "DATASET_NOT_FOUND", f"Dataset '{dataset_id}' does not exist.")
        stem = frame_id[:-4] if frame_id.lower().endswith(".jpg") else frame_id
        if not FRAME_ID_RE.match(stem):
            raise AppError(400, "INVALID_FRAME_ID", f"Invalid frame identifier: {frame_id!r}")
        ds_dir = (ds_root / dataset_id).resolve()
        target = (ds_dir / f"{stem}.jpg").resolve()
        if not target.is_relative_to(ds_dir) or not target.is_file():
            raise AppError(404, "FRAME_NOT_FOUND", f"Frame '{frame_id}' not found in dataset '{dataset_id}'.")
        return FileResponse(path=target, media_type="image/jpeg")

    @app.post("/api/sessions", status_code=202)
    async def create_session(
        frames: list[UploadFile] = File(...),
        depth_maps: list[UploadFile] = File(default=[]),
        manifest: str | None = Form(default=None),
        name: str | None = Form(default=None),
        sensor_mode: str | None = Form(default=None),
        scale_reference_m: float | None = Form(default=None),
    ) -> dict[str, Any]:
        if len(frames) < MIN_FRAMES or len(frames) > MAX_FRAMES:
            raise AppError(
                400,
                "INVALID_CAPTURE_BUNDLE",
                f"Between {MIN_FRAMES} and {MAX_FRAMES} RGB frames are required for reconstruction.",
                {"received_frames": len(frames)},
            )
        if scale_reference_m is not None and (scale_reference_m < 0.1 or scale_reference_m > 50.0):
            raise AppError(400, "INVALID_SCALE_REFERENCE", "scale_reference_m must be within [0.1, 50.0].")

        parsed_manifest: dict[str, Any] | None = None
        if manifest:
            try:
                parsed_manifest = json.loads(manifest)
                validate_capture_bundle(parsed_manifest)
            except (json.JSONDecodeError, ValidationError) as exc:
                raise AppError(400, "INVALID_MANIFEST", f"Invalid capture bundle manifest: {exc}") from exc

        # Choose mode
        if sensor_mode is not None:
            if sensor_mode not in SUPPORTED_MODES:
                raise AppError(400, "INVALID_SENSOR_MODE", f"Unsupported sensor_mode: {sensor_mode!r}")
            eff_mode = sensor_mode
        elif parsed_manifest is not None:
            eff_mode = parsed_manifest["sensor_mode"]
        elif depth_maps:
            eff_mode = "lidar_rgbd"
        else:
            eff_mode = "rgb_only"

        display_name = (name or (parsed_manifest or {}).get("session_name") or "Uploaded Room Capture").strip()[:120]
        rec = store.create(
            name=display_name or "Uploaded Room Capture",
            sensor_mode=eff_mode,
            frame_count=len(frames),
            dataset_id=None,
            scale_calibrated=(eff_mode != "rgb_only" or scale_reference_m is not None),
        )
        sid = rec["session_id"]
        in_dir = store.input_dir(sid)

        # Save uploaded RGB frames safely with strict size & extension validation
        saved_rgb_names: dict[str, str] = {}
        frame_tuples: list[tuple[str, str, str | None, str | None]] = []
        for idx, up in enumerate(frames):
            orig_name = Path(up.filename or f"frame_{idx:03d}.jpg").name
            ext = Path(orig_name).suffix.lower()
            if not _SAFE_UPLOAD_EXT_RE.match(ext):
                if up.content_type and up.content_type.lower() in ALLOWED_IMAGE_CONTENT_TYPES:
                    ext = ".png" if "png" in up.content_type else ".webp" if "webp" in up.content_type else ".jpg"
                else:
                    raise AppError(400, "INVALID_IMAGE_TYPE", f"Unsupported image file: {orig_name!r}")

            data = await up.read(MAX_UPLOAD_BYTES_PER_FILE + 1)
            if len(data) > MAX_UPLOAD_BYTES_PER_FILE:
                raise AppError(413, "FILE_TOO_LARGE", f"Frame '{orig_name}' exceeds 20 MB limit.")
            if len(data) < 32:
                raise AppError(400, "EMPTY_UPLOAD", f"Frame '{orig_name}' is empty or invalid.")

            # Preserve safe basename when manifest references it
            safe_stem = re.sub(r"[^a-zA-Z0-9_-]", "_", Path(orig_name).stem)[:64] or f"frame_{idx:03d}"
            target_name = orig_name if (parsed_manifest and re.match(r"^(?!.*\.\.)[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$", orig_name)) else f"{safe_stem}{ext}"
            target_path = (in_dir / target_name).resolve()
            if not target_path.is_relative_to(in_dir.resolve()):
                raise AppError(400, "INVALID_FILENAME", f"Rejected unsafe filename: {orig_name!r}")
            target_path.write_bytes(data)
            saved_rgb_names[target_name] = safe_stem
            frame_tuples.append((safe_stem, target_name, None, None))

        # Save optional depth maps
        saved_depths: dict[str, str] = {}
        for idx, dup in enumerate(depth_maps):
            orig_d = Path(dup.filename or f"frame_{idx:03d}_depth.png").name
            data = await dup.read(MAX_UPLOAD_BYTES_PER_FILE + 1)
            if len(data) > MAX_UPLOAD_BYTES_PER_FILE:
                raise AppError(413, "FILE_TOO_LARGE", f"Depth map '{orig_d}' exceeds 20 MB limit.")
            if not re.match(r"^(?!.*\.\.)[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$", orig_d):
                orig_d = f"frame_{idx:03d}_depth.png"
            d_path = (in_dir / orig_d).resolve()
            if not d_path.is_relative_to(in_dir.resolve()):
                raise AppError(400, "INVALID_FILENAME", f"Rejected unsafe depth filename: {orig_d!r}")
            d_path.write_bytes(data)
            saved_depths[orig_d] = orig_d

        # Match depths by stem when no manifest supplied
        if not parsed_manifest and saved_depths:
            updated_tuples = []
            for fid, rname, _, _ in frame_tuples:
                matched_d = saved_depths.get(f"{fid}_depth.png")
                updated_tuples.append((fid, rname, matched_d, None))
            frame_tuples = updated_tuples

        _launch_pipeline_job(
            session_id=sid,
            input_dir=in_dir,
            sensor_mode=eff_mode,
            manifest=parsed_manifest,
            frame_filenames=None if parsed_manifest else frame_tuples,
            scale_reference_m=scale_reference_m,
        )
        return rec

    @app.post("/api/sessions/from-dataset/{dataset_id}", status_code=202)
    async def create_session_from_dataset(
        dataset_id: str,
        body: FromDatasetRequest | None = None,
    ) -> dict[str, Any]:
        if dataset_id not in ALL_ROOM_SPECS:
            raise AppError(404, "DATASET_NOT_FOUND", f"Dataset '{dataset_id}' does not exist.")
        req = body or FromDatasetRequest()
        ensure_all_datasets(output_root=ds_root)

        ds_dir = (ds_root / dataset_id).resolve()
        manifest_path = ds_dir / "manifest.json"
        if not manifest_path.is_file():
            raise AppError(500, "DATASET_UNAVAILABLE", f"Dataset '{dataset_id}' manifest missing.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        spec = ALL_ROOM_SPECS[dataset_id]
        mode_tag = "LiDAR Run" if req.mode == "lidar_rgbd" else "RGB-Only Run"
        session_name = req.name or f"{spec.name} ({mode_tag})"
        rec = store.create(
            name=session_name,
            sensor_mode=req.mode,
            frame_count=len(manifest["frames"]),
            dataset_id=dataset_id,
            scale_calibrated=(req.mode == "lidar_rgbd" or req.scale_reference_m is not None),
        )
        sid = rec["session_id"]

        # When mode == "rgb_only", pass manifest with depth/pose fields stripped so pipeline NEVER reads them
        effective_manifest = manifest
        if req.mode == "rgb_only":
            effective_manifest = {
                **manifest,
                "sensor_mode": "rgb_only",
                "frames": [
                    {
                        "frame_id": f["frame_id"],
                        "rgb_filename": f["rgb_filename"],
                        "depth_filename": None,
                        "confidence_filename": None,
                        "depth_scale_m_per_unit": None,
                        "intrinsics": None,
                        "pose_c2w_4x4": None,
                        "blur_score": f.get("blur_score"),
                    }
                    for f in manifest["frames"]
                ],
            }

        _launch_pipeline_job(
            session_id=sid,
            input_dir=ds_dir,
            sensor_mode=req.mode,
            manifest=effective_manifest,
            scale_reference_m=req.scale_reference_m,
        )
        return rec

    @app.get("/api/sessions")
    async def list_sessions(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
        return {"sessions": store.list_sessions(limit=limit)}

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str) -> dict[str, Any]:
        if not SESSION_ID_RE.match(session_id):
            raise AppError(400, "INVALID_SESSION_ID", f"Invalid session_id: {session_id!r}")
        rec = store.get(session_id)
        if rec is None:
            raise AppError(404, "SESSION_NOT_FOUND", f"Session '{session_id}' not found.")
        return rec

    @app.get("/api/sessions/{session_id}/events")
    async def stream_session_events(session_id: str) -> StreamingResponse:
        if not SESSION_ID_RE.match(session_id):
            raise AppError(400, "INVALID_SESSION_ID", f"Invalid session_id: {session_id!r}")
        initial = store.get(session_id)
        if initial is None:
            raise AppError(404, "SESSION_NOT_FOUND", f"Session '{session_id}' not found.")

        async def _event_gen() -> AsyncIterator[str]:
            loop = asyncio.get_running_loop()
            queue = store.subscribe(session_id, loop)
            try:
                cur = store.get(session_id) or initial
                yield f"event: progress\ndata: {json.dumps(cur)}\n\n"
                if cur["status"] in ("completed", "failed"):
                    return
                while True:
                    try:
                        payload = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except asyncio.TimeoutError:
                        latest = store.get(session_id)
                        if latest is None:
                            return
                        yield f"event: progress\ndata: {json.dumps(latest)}\n\n"
                        if latest["status"] in ("completed", "failed"):
                            return
                        continue
                    yield f"event: progress\ndata: {json.dumps(payload)}\n\n"
                    if payload["status"] in ("completed", "failed"):
                        return
            finally:
                store.unsubscribe(session_id, queue)

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/sessions/{session_id}/artifacts/{filename:path}")
    async def get_artifact(session_id: str, filename: str) -> FileResponse:
        if not SESSION_ID_RE.match(session_id):
            raise AppError(400, "INVALID_SESSION_ID", f"Invalid session_id: {session_id!r}")
        if not filename or filename.startswith("/") or "\\" in filename or ".." in filename.split("/"):
            raise AppError(400, "INVALID_ARTIFACT_PATH", f"Rejected unsafe artifact path: {filename!r}")
        if store.get(session_id) is None:
            raise AppError(404, "SESSION_NOT_FOUND", f"Session '{session_id}' not found.")

        art_root = store.artifacts_dir(session_id).resolve()
        candidate = (art_root / filename).resolve()
        if not candidate.is_relative_to(art_root):
            raise AppError(400, "PATH_TRAVERSAL_REJECTED", "Artifact path escapes session directory.")
        if not candidate.is_file():
            raise AppError(404, "ARTIFACT_NOT_FOUND", f"Artifact '{filename}' not found.")

        media_type = _ARTIFACT_MIME_TYPES.get(candidate.suffix.lower()) or mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
        return FileResponse(path=candidate, media_type=media_type)

    @app.post("/api/sessions/{session_id}/measure")
    async def measure_session(session_id: str, body: MeasureRequest) -> dict[str, Any]:
        if not SESSION_ID_RE.match(session_id):
            raise AppError(400, "INVALID_SESSION_ID", f"Invalid session_id: {session_id!r}")
        rec = store.get(session_id)
        if rec is None:
            raise AppError(404, "SESSION_NOT_FOUND", f"Session '{session_id}' not found.")
        if rec["status"] != "completed" or rec.get("measurements") is None:
            raise AppError(409, "SESSION_NOT_READY", "Measurements are only available after reconstruction completes.")

        measurements = rec["measurements"]
        annotation = measure_points(
            measurements,
            point_a=body.point_a,
            point_b=body.point_b,
            snap_to_corners=body.snap_to_corners,
            snap_radius_m=body.snap_radius_m,
            label=body.label,
        )

        if body.persist:
            updated_m = json.loads(json.dumps(measurements))
            updated_m["annotations"].append(annotation)
            validate_measurements(updated_m)
            art_dir = store.artifacts_dir(session_id)
            (art_dir / "measurements.json").write_text(json.dumps(updated_m, indent=2), encoding="utf-8")
            store.update(session_id, measurements=updated_m)

        return annotation

    @app.post("/api/sessions/{session_id}/calibrate-scale")
    async def calibrate_scale(session_id: str, body: CalibrateScaleRequest) -> dict[str, Any]:
        if not SESSION_ID_RE.match(session_id):
            raise AppError(400, "INVALID_SESSION_ID", f"Invalid session_id: {session_id!r}")
        rec = store.get(session_id)
        if rec is None:
            raise AppError(404, "SESSION_NOT_FOUND", f"Session '{session_id}' not found.")
        if rec["status"] != "completed" or rec.get("measurements") is None:
            raise AppError(409, "SESSION_NOT_READY", "Scale calibration requires a completed session.")

        try:
            ratio = compute_calibration_ratio(
                rec["measurements"],
                known_distance_m=body.known_distance_m,
                point_a=body.point_a,
                point_b=body.point_b,
                wall_id=body.wall_id,
            )
        except ValueError as exc:
            raise AppError(400, "INVALID_CALIBRATION", str(exc)) from exc

        updated_m = rescale_measurements_dict(rec["measurements"], ratio)
        art_dir = store.artifacts_dir(session_id)
        rebuild_artifacts_from_scaled_measurements(art_dir, updated_m, ratio)

        # Rescale preview camera positions consistently
        artifacts = rec.get("artifacts")
        if artifacts and "preview_frames" in artifacts:
            new_pfs = []
            for pf in artifacts["preview_frames"]:
                pose = list(pf["pose_c2w_4x4"])
                pose[3] = round(pose[3] * ratio, 7)
                pose[7] = round(pose[7] * ratio, 7)
                pose[11] = round(pose[11] * ratio, 7)
                new_pfs.append({**pf, "pose_c2w_4x4": pose})
            artifacts = {**artifacts, "preview_frames": new_pfs}

        new_rev = int(rec.get("revision", 1)) + 1
        updated_rec = store.update(
            session_id,
            revision=new_rev,
            scale_calibrated=True,
            scale_factor=updated_m["scale_factor"],
            measurements=updated_m,
            artifacts=artifacts,
        )
        return updated_rec

    # Optionally serve built web SPA when ROOMTWIN_STATIC_DIR points to a valid directory
    if STATIC_DIR_ENV:
        static_path = Path(STATIC_DIR_ENV).resolve()
        if static_path.is_dir():
            app.mount("/", StaticFiles(directory=str(static_path), html=True), name="static")

    return app


app = create_app()
