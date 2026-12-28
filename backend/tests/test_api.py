"""FastAPI contract tests covering REST endpoints, SSE, measure snapping, calibrate-scale, and security."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app
from app.schemas import validate_measurements, validate_reconstruction_result


def _wait_for_session(client: TestClient, session_id: str, timeout_s: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        r = client.get(f"/api/sessions/{session_id}")
        assert r.status_code == 200
        data = r.json()
        validate_reconstruction_result(data)
        if data["status"] in ("completed", "failed"):
            return data
        time.sleep(0.15)
    raise AssertionError(f"Timed out waiting for session {session_id}")


def test_health_and_datasets_endpoints(datasets_root: Path, tmp_path: Path) -> None:
    app = create_app(sessions_root=tmp_path / "sessions", datasets_root=datasets_root, auto_generate_datasets=True)
    with TestClient(app) as client:
        rh = client.get("/api/health")
        assert rh.status_code == 200
        h = rh.json()
        assert h["status"] == "ok"
        assert h["datasets_available"] == 4
        assert set(h["supported_modes"]) == {"lidar_rgbd", "arcore_depth", "rgb_only"}

        rd = client.get("/api/datasets")
        assert rd.status_code == 200
        ds_list = rd.json()["datasets"]
        assert len(ds_list) == 4
        ids = {d["dataset_id"] for d in ds_list}
        assert ids == {"modern_living_room", "l_shaped_kitchen", "master_bedroom", "corner_sunlit_studio"}

        # Frame serving accepts both stem and .jpg
        rf1 = client.get("/api/datasets/modern_living_room/frames/frame_000")
        assert rf1.status_code == 200
        assert rf1.headers["content-type"] == "image/jpeg"
        rf2 = client.get("/api/datasets/modern_living_room/frames/frame_000.jpg")
        assert rf2.status_code == 200
        assert len(rf1.content) == len(rf2.content)

        # Reject path traversal and missing dataset
        bad_ds = client.get("/api/datasets/unknown_room/frames/frame_000")
        assert bad_ds.status_code == 404
        assert "error" in bad_ds.json()
        bad_frame = client.get("/api/datasets/modern_living_room/frames/..%2Fmanifest.json")
        assert bad_frame.status_code in (400, 404)


def test_from_dataset_artifacts_measure_and_calibrate_scale(datasets_root: Path, tmp_path: Path) -> None:
    app = create_app(sessions_root=tmp_path / "sessions", datasets_root=datasets_root, auto_generate_datasets=False)
    with TestClient(app) as client:
        resp = client.post(
            "/api/sessions/from-dataset/modern_living_room",
            json={"mode": "lidar_rgbd", "name": "API Living Room Test"},
        )
        assert resp.status_code == 202
        init = resp.json()
        validate_reconstruction_result(init)
        sid = init["session_id"]

        done = _wait_for_session(client, sid)
        assert done["status"] == "completed", f"Session failed: {done.get('error')}"
        assert done["progress_pct"] == 100.0
        assert done["dataset_id"] == "modern_living_room"

        # List sessions
        ls_resp = client.get("/api/sessions")
        assert ls_resp.status_code == 200
        assert any(s["session_id"] == sid for s in ls_resp.json()["sessions"])

        # Artifacts serving
        for key, expected_mime in [
            ("glb_url", "model/gltf-binary"),
            ("usdz_url", "model/vnd.usdz+zip"),
            ("ply_url", "application/octet-stream"),
            ("floorplan_svg_url", "image/svg+xml"),
            ("measurements_json_url", "application/json"),
        ]:
            ar = client.get(done["artifacts"][key])
            assert ar.status_code == 200
            assert expected_mime in ar.headers["content-type"]
            assert len(ar.content) > 100

        # Path traversal rejection on artifacts
        for bad_path in ("../session.json", "..%2Fsession.json", "textures/../../session.json"):
            tr = client.get(f"/api/sessions/{sid}/artifacts/{bad_path}")
            assert tr.status_code in (400, 404)

        # SSE events stream terminates cleanly on completed session
        with client.stream("GET", f"/api/sessions/{sid}/events") as sse:
            assert sse.status_code == 200
            body = "".join(sse.iter_text())
            assert "event: progress" in body
            assert '"completed"' in body

        # /measure with magnetic corner snapping
        w0 = done["measurements"]["walls"][0]
        p_a = [w0["start_xz"][0] + 0.04, 0.03, w0["start_xz"][1] + 0.03]
        p_b = [w0["end_xz"][0] - 0.04, 0.02, w0["end_xz"][1] - 0.03]
        mr = client.post(
            f"/api/sessions/{sid}/measure",
            json={
                "point_a": p_a,
                "point_b": p_b,
                "snap_to_corners": True,
                "snap_radius_m": 0.12,
                "label": "Snapped Wall Span",
                "persist": True,
            },
        )
        assert mr.status_code == 200
        ann = mr.json()
        assert ann["snapped_a"] is True
        assert ann["snapped_b"] is True
        assert abs(ann["distance_m"] - w0["length_m"]) < 0.02

        # Persisted annotation returned on subsequent GET
        after = client.get(f"/api/sessions/{sid}").json()
        assert len(after["measurements"]["annotations"]) == 1
        validate_measurements(after["measurements"])

        # /calibrate-scale rescales geometry & increments revision
        target_len = 6.00
        cr = client.post(
            f"/api/sessions/{sid}/calibrate-scale",
            json={"wall_id": "wall_0", "known_distance_m": target_len},
        )
        assert cr.status_code == 200
        cal = cr.json()
        validate_reconstruction_result(cal)
        assert cal["revision"] == 2
        assert cal["scale_calibrated"] is True
        assert abs(cal["measurements"]["walls"][0]["length_m"] - target_len) < 0.01

        # Reject invalid calibration inputs
        bad_cal = client.post(f"/api/sessions/{sid}/calibrate-scale", json={"known_distance_m": 5.0})
        assert bad_cal.status_code == 400


def test_upload_validation_and_multipart_session(datasets_root: Path, tmp_path: Path) -> None:
    app = create_app(sessions_root=tmp_path / "sessions", datasets_root=datasets_root, auto_generate_datasets=False)
    ds_dir = datasets_root / "master_bedroom"
    with TestClient(app) as client:
        # Reject fewer than 3 frames with standard error envelope
        f0 = (ds_dir / "frame_000.jpg").read_bytes()
        r_bad = client.post("/api/sessions", files=[("frames", ("frame_000.jpg", f0, "image/jpeg"))])
        assert r_bad.status_code == 400
        assert r_bad.json()["error"]["code"] == "INVALID_CAPTURE_BUNDLE"

        # Accept 4 valid RGB frames
        files = [
            ("frames", (f"frame_{i:03d}.jpg", (ds_dir / f"frame_{i:03d}.jpg").read_bytes(), "image/jpeg"))
            for i in range(4)
        ]
        r_ok = client.post("/api/sessions", files=files, data={"name": "Bedroom Upload", "sensor_mode": "rgb_only"})
        assert r_ok.status_code == 202
        sid = r_ok.json()["session_id"]
        done = _wait_for_session(client, sid)
        assert done["status"] == "completed", f"Upload session failed: {done.get('error')}"
        assert done["sensor_mode"] == "rgb_only"
        assert done["scale_calibrated"] is False


def test_review_fixes_manifest_file_errors_cleanup_and_rescale(datasets_root: Path, tmp_path: Path) -> None:
    import struct
    from app.pipeline.measurements import compute_accuracy_estimate

    sessions_root = tmp_path / "sessions_rev"
    app = create_app(sessions_root=sessions_root, datasets_root=datasets_root, auto_generate_datasets=False)
    ds_dir = datasets_root / "modern_living_room"
    with TestClient(app) as client:
        # 1. RequestValidationError returns locked standard error envelope
        bad_q = client.get("/api/sessions?limit=999")
        assert bad_q.status_code == 422
        body_q = bad_q.json()
        assert "error" in body_q and set(body_q["error"].keys()) == {"code", "message", "details"}
        assert body_q["error"]["code"] == "VALIDATION_ERROR"

        # 2. Null byte rejection on frame & artifact routes returns 400
        assert client.get("/api/datasets/modern_living_room/frames/frame_000%00.jpg").status_code == 400
        assert client.get("/api/sessions/ses_valid01/artifacts/room.glb%00").status_code == 400

        # 3. Failed upload leaves ZERO zombie sessions in store or on disk
        f0 = (ds_dir / "frame_000.jpg").read_bytes()
        r_fail = client.post(
            "/api/sessions",
            files=[
                ("frames", ("frame_000.jpg", f0, "image/jpeg")),
                ("frames", ("frame_001.jpg", f0, "image/jpeg")),
                ("frames", ("frame_002.exe", b"x" * 64, "application/octet-stream")),
            ],
        )
        assert r_fail.status_code == 400
        assert client.get("/api/sessions").json()["sessions"] == []
        assert list(sessions_root.iterdir()) == []

        # 4. NaN / Inf scale_reference_m rejected cleanly
        r_nan = client.post(
            "/api/sessions",
            files=[("frames", (f"f{i}.jpg", f0, "image/jpeg")) for i in range(3)],
            data={"scale_reference_m": "nan"},
        )
        assert r_nan.status_code == 400
        assert r_nan.json()["error"]["code"] == "INVALID_SCALE_REFERENCE"

        # 5. Uploaded manifest.json AS FILE PART + scale_reference.known_distance_m fallback
        raw_manifest = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
        manifest_file_payload = {
            "schema_version": "1.0.0",
            "session_name": "Manifest File Upload",
            "sensor_mode": "rgb_only",
            "scale_reference": {"reference_type": "ceiling_height", "known_distance_m": 2.80},
            "frames": [
                {"frame_id": f["frame_id"], "rgb_filename": f["rgb_filename"]}
                for f in raw_manifest["frames"][:4]
            ],
        }
        upload_files = [
            ("manifest", ("manifest.json", json.dumps(manifest_file_payload).encode("utf-8"), "application/json"))
        ] + [
            ("frames", (f["rgb_filename"], (ds_dir / f["rgb_filename"]).read_bytes(), "image/jpeg"))
            for f in raw_manifest["frames"][:4]
        ]
        r_mf = client.post("/api/sessions", files=upload_files)
        assert r_mf.status_code == 202
        sid_mf = r_mf.json()["session_id"]
        done_mf = _wait_for_session(client, sid_mf)
        assert done_mf["status"] == "completed", f"Manifest file session failed: {done_mf.get('error')}"
        assert done_mf["scale_calibrated"] is True

        # 6. Colliding filenames (iOS Safari image.jpg x 4) deduplicated cleanly
        dup_files = [
            ("frames", ("image.jpg", (ds_dir / f"frame_{i:03d}.jpg").read_bytes(), "image/jpeg"))
            for i in range(4)
        ]
        r_dup = client.post("/api/sessions", files=dup_files, data={"sensor_mode": "rgb_only"})
        assert r_dup.status_code == 202
        done_dup = _wait_for_session(client, r_dup.json()["session_id"])
        assert done_dup["status"] == "completed"
        pf_ids = [pf["frame_id"] for pf in done_dup["artifacts"]["preview_frames"]]
        assert len(set(pf_ids)) == 4

        # 7. /calibrate-scale preserves multi-part furniture meshes & updates annotation accuracy_bound_cm
        r_lidar = client.post("/api/sessions/from-dataset/modern_living_room", json={"mode": "lidar_rgbd"})
        done_l = _wait_for_session(client, r_lidar.json()["session_id"])
        sid_l = done_l["session_id"]
        # Read initial sofa/furniture primitive counts from GLB
        def _glb_furn_prims(glb_bytes: bytes) -> dict[str, int]:
            j_len, _ = struct.unpack_from("<II", glb_bytes, 12)
            gltf = json.loads(glb_bytes[20 : 20 + j_len].decode("utf-8"))
            meshes = gltf["meshes"]
            return {
                n["name"]: len(meshes[n["mesh"]]["primitives"])
                for n in gltf["nodes"]
                if n["name"].startswith("furniture_") and "mesh" in n
            }

        before_prims = _glb_furn_prims(client.get(done_l["artifacts"]["glb_url"]).content)
        assert any(cnt > 1 for cnt in before_prims.values()), f"Expected multi-part furniture: {before_prims}"

        # Add a measurement annotation and verify /calibrate-scale preserves multi-part furniture
        m_resp = client.post(
            f"/api/sessions/{sid_l}/measure",
            json={"point_a": [-2.7, 0.0, -2.1], "point_b": [2.7, 0.0, -2.1], "persist": True},
        )
        assert m_resp.status_code == 200
        cal = client.post(f"/api/sessions/{sid_l}/calibrate-scale", json={"wall_id": "wall_0", "known_distance_m": 6.0})
        assert cal.status_code == 200
        cal_data = cal.json()
        expected_bound = compute_accuracy_estimate("lidar_rgbd", True)["wall_error_bound_cm"]
        assert cal_data["measurements"]["annotations"][0]["accuracy_bound_cm"] == expected_bound
        after_prims = _glb_furn_prims(client.get(cal_data["artifacts"]["glb_url"]).content)
        assert after_prims == before_prims

        # Verify rgb_only uncalibrated (18.0 cm) -> calibrated (6.5 cm) annotation bound update
        r_rgb = client.post("/api/sessions/from-dataset/modern_living_room", json={"mode": "rgb_only"})
        done_rgb = _wait_for_session(client, r_rgb.json()["session_id"])
        sid_rgb = done_rgb["session_id"]
        m_rgb = client.post(
            f"/api/sessions/{sid_rgb}/measure",
            json={"point_a": [-1.0, 0.0, 0.0], "point_b": [1.0, 0.0, 0.0], "persist": True},
        )
        assert m_rgb.status_code == 200
        assert m_rgb.json()["accuracy_bound_cm"] == 18.0
        cal_rgb = client.post(f"/api/sessions/{sid_rgb}/calibrate-scale", json={"wall_id": "wall_0", "known_distance_m": 5.4})
        assert cal_rgb.status_code == 200
        assert cal_rgb.json()["measurements"]["annotations"][0]["accuracy_bound_cm"] == 6.5


def test_loop1_api_hardening_nan_corrupt_404_and_unposed_depth(
    datasets_root: Path,
    tmp_path: Path,
) -> None:
    app = create_app(
        sessions_root=tmp_path / "sessions_hardening",
        datasets_root=datasets_root,
        auto_generate_datasets=False,
    )
    with TestClient(app) as client:
        # 1. Starlette 404 (encoded path traversal / unknown route) returns locked error envelope
        r_404 = client.get("/api/datasets/modern_living_room/frames/..%2Fmanifest")
        assert r_404.status_code in (400, 404)
        body_404 = r_404.json()
        assert "error" in body_404
        assert body_404["error"]["code"] in ("NOT_FOUND", "INVALID_FRAME_ID", "FRAME_NOT_FOUND")

        r_unknown = client.get("/api/nonexistent-endpoint-xyz")
        assert r_unknown.status_code == 404
        assert r_unknown.json()["error"]["code"] == "NOT_FOUND"

        # 2. Corrupt image uploads return HTTP 400 and leave ZERO zombie sessions
        before_count = len(client.get("/api/sessions").json()["sessions"])
        corrupt_files = [
            ("frames", ("bad_0.jpg", b"\x01\x02\x03" * 20, "image/jpeg")),
            ("frames", ("bad_1.jpg", b"not-a-real-jpeg-image-payload-bytes!", "image/jpeg")),
            ("frames", ("bad_2.jpg", b"corrupt-bytes-0123456789abcdefghijk", "image/jpeg")),
        ]
        r_corrupt = client.post("/api/sessions", files=corrupt_files)
        assert r_corrupt.status_code == 400
        assert r_corrupt.json()["error"]["code"] == "INVALID_IMAGE"
        after_count = len(client.get("/api/sessions").json()["sessions"])
        assert after_count == before_count, "Corrupt upload must not create zombie sessions"

        # 3. Non-finite JSON (NaN, Infinity, -Infinity) on /measure and /calibrate-scale returns 422, never 500
        r_ds = client.post("/api/sessions/from-dataset/modern_living_room", json={"mode": "lidar_rgbd"})
        assert r_ds.status_code == 202
        done = _wait_for_session(client, r_ds.json()["session_id"])
        sid = done["session_id"]

        for raw_payload in (
            '{"point_a": [NaN, 0, 0], "point_b": [1, 0, 0]}',
            '{"point_a": [Infinity, 0, 0], "point_b": [1, 0, 0]}',
            '{"point_a": [0, -Infinity, 0], "point_b": [1, 0, 0]}',
        ):
            r_nan_m = client.post(
                f"/api/sessions/{sid}/measure",
                content=raw_payload,
                headers={"Content-Type": "application/json"},
            )
            assert r_nan_m.status_code == 422, f"Expected 422 for {raw_payload}, got {r_nan_m.status_code}: {r_nan_m.text}"
            assert r_nan_m.json()["error"]["code"] == "VALIDATION_ERROR"

        for raw_payload in (
            '{"wall_id": "wall_0", "known_distance_m": NaN}',
            '{"wall_id": "wall_0", "known_distance_m": Infinity}',
        ):
            r_nan_c = client.post(
                f"/api/sessions/{sid}/calibrate-scale",
                content=raw_payload,
                headers={"Content-Type": "application/json"},
            )
            assert r_nan_c.status_code == 422, f"Expected 422 for {raw_payload}, got {r_nan_c.status_code}: {r_nan_c.text}"
            assert r_nan_c.json()["error"]["code"] == "VALIDATION_ERROR"

        # 4. Unposed depth upload (RGB + depth PNGs without manifest) emits warning & sets scale_calibrated=False
        ds_dir = datasets_root / "modern_living_room"
        unposed_files = []
        for idx in range(3):
            unposed_files.append(
                ("frames", (f"frame_{idx:03d}.jpg", (ds_dir / f"frame_{idx:03d}.jpg").read_bytes(), "image/jpeg"))
            )
            unposed_files.append(
                ("depth_maps", (f"frame_{idx:03d}_depth.png", (ds_dir / f"frame_{idx:03d}_depth.png").read_bytes(), "image/png"))
            )
        r_unp = client.post("/api/sessions", files=unposed_files)
        assert r_unp.status_code == 202
        done_unp = _wait_for_session(client, r_unp.json()["session_id"])
        assert done_unp["status"] == "completed"
        assert done_unp["scale_calibrated"] is False
        assert any("pose" in w.lower() for w in done_unp.get("warnings", [])), (
            f"Expected explicit unposed-depth warning, got {done_unp.get('warnings')}"
        )


