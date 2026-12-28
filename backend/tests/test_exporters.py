"""Artifact exporter verification tests: GLB binary, PBR maps, PLY, 64-byte USDZ, zero-emoji SVG."""

from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image


def _parse_glb(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    assert magic == 0x46546C67, "Invalid glTF magic"
    assert version == 2, f"Expected glTF version 2, got {version}"
    assert total_len == len(raw)

    j_len, j_type = struct.unpack_from("<II", raw, 12)
    assert j_type == 0x4E4F534A
    gltf_json = json.loads(raw[20 : 20 + j_len].decode("utf-8"))

    b_off = 20 + j_len
    b_len, b_type = struct.unpack_from("<II", raw, b_off)
    assert b_type == 0x004E4942
    bin_chunk = raw[b_off + 8 : b_off + 8 + b_len]
    return gltf_json, bin_chunk


def _is_forbidden_codepoint(cp: int) -> bool:
    return (
        0x1F000 <= cp <= 0x1FAFF
        or 0x2600 <= cp <= 0x27BF
        or 0x2300 <= cp <= 0x23FF
        or 0x2B00 <= cp <= 0x2BFF
        or 0xFE00 <= cp <= 0xFE0F
        or cp in (0x200D, 0x20E3)
    )


def test_glb_structure_nodes_pbr_and_no_nans(lidar_runs: dict[str, tuple[dict[str, Any], Path]]) -> None:
    for ds_id, (res, art_dir) in lidar_runs.items():
        glb_path = art_dir / "room.glb"
        gltf, bin_chunk = _parse_glb(glb_path)

        node_names = {n["name"] for n in gltf["nodes"]}
        assert "room_root" in node_names
        assert "floor" in node_names
        assert "ceiling" in node_names
        wall_count = res["measurements"]["summary"]["wall_count"]
        for wi in range(wall_count):
            assert f"wall_{wi}" in node_names
        assert any(name.startswith("furniture_") for name in node_names)

        # Verify wall/floor/ceiling materials have doubleSided == False and embedded PBR textures
        mat_by_name = {m["name"]: m for m in gltf["materials"]}
        for surf in ["floor", "ceiling"] + [f"wall_{wi}" for wi in range(wall_count)]:
            mat = mat_by_name[f"mat_{surf}"]
            assert mat["doubleSided"] is False
            assert "baseColorTexture" in mat["pbrMetallicRoughness"]
            assert "metallicRoughnessTexture" in mat["pbrMetallicRoughness"]
            assert "normalTexture" in mat
            assert "occlusionTexture" in mat

        # Verify embedded PNGs have genuine pixel variance (not flat colors!)
        floor_base_tex = mat_by_name["mat_floor"]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        src_img_idx = gltf["textures"][floor_base_tex]["source"]
        bv = gltf["bufferViews"][gltf["images"][src_img_idx]["bufferView"]]
        png_bytes = bin_chunk[bv["byteOffset"] : bv["byteOffset"] + bv["byteLength"]]
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"

        disk_floor = np.asarray(Image.open(art_dir / "textures" / "floor_basecolor.png"))
        assert disk_floor.shape == (1024, 1024, 3), f"{ds_id} expected 1024x1024 floor texture, got {disk_floor.shape}"
        assert disk_floor.std() > 8.0, f"{ds_id} floor texture appears flat"
        disk_norm = np.asarray(Image.open(art_dir / "textures" / "floor_normal.png"))
        assert disk_norm.shape == disk_floor.shape
        assert disk_norm[:, :, 2].mean() > 180.0

        # Verify 3D dollhouse wall top-caps, multi-part 3D openings, and textured PBR furniture
        for wi in range(wall_count):
            assert f"trim_wall_cap_{wi}" in node_names, f"{ds_id} missing 3D wall top-cap trim_wall_cap_{wi}"
        node_by_name = {n["name"]: n for n in gltf["nodes"]}
        for op in res["measurements"]["openings"]:
            op_node = node_by_name[op["opening_id"]]
            op_prims = gltf["meshes"][op_node["mesh"]]["primitives"]
            assert len(op_prims) >= 5, f"{ds_id} {op['opening_id']} should be a 3D multi-part assembly, got {len(op_prims)} prims"
        for furn in res["measurements"]["furniture"]:
            f_node = node_by_name[furn["object_id"]]
            f_prims = gltf["meshes"][f_node["mesh"]]["primitives"]
            assert len(f_prims) >= 2, f"{ds_id} {furn['object_id']} should be multi-part furniture"
            mat0 = gltf["materials"][f_prims[0]["material"]]
            assert "baseColorTexture" in mat0["pbrMetallicRoughness"], f"{ds_id} {furn['object_id']} missing procedural PBR texture"
            assert "normalTexture" in mat0, f"{ds_id} {furn['object_id']} missing procedural normal map"

        # Verify trimesh loads cleanly with finite vertices
        loaded = trimesh.load(glb_path, force="scene")
        assert isinstance(loaded, trimesh.Scene)
        assert len(loaded.geometry) >= wall_count + 2
        for geom_name, geom in loaded.geometry.items():
            assert np.all(np.isfinite(geom.vertices)), f"Non-finite vertex in {geom_name}"


def test_ply_usdz_alignment_and_zero_emoji_svg(lidar_runs: dict[str, tuple[dict[str, Any], Path]]) -> None:
    for ds_id, (_, art_dir) in lidar_runs.items():
        # 1. Valid PLY header & non-empty payload
        ply_raw = (art_dir / "room.ply").read_bytes()
        assert ply_raw.startswith(b"ply\n")
        assert b"property uchar red" in ply_raw
        assert b"end_header\n" in ply_raw
        assert len(ply_raw) > 50_000

        # 2. Valid uncompressed 64-byte aligned USDZ archive
        usdz_path = art_dir / "room.usdz"
        raw = usdz_path.read_bytes()
        with zipfile.ZipFile(usdz_path, "r") as zf:
            infos = zf.infolist()
            assert len(infos) >= 2
            assert infos[0].filename == "room.usda"
            for info in infos:
                assert info.compress_type == zipfile.ZIP_STORED, f"{ds_id} USDZ entry compressed: {info.filename}"
                # Compute exact local data offset and verify 64-byte alignment
                off = info.header_offset
                fname_len, extra_len = struct.unpack_from("<HH", raw, off + 26)
                data_offset = off + 30 + fname_len + extra_len
                assert data_offset % 64 == 0, f"{ds_id} USDZ entry {info.filename} offset {data_offset} not 64B aligned"
            usda_text = zf.read("room.usda").decode("utf-8")
            assert "#usda 1.0" in usda_text
            assert "UsdPreviewSurface" in usda_text
            assert 'def Mesh "floor"' in usda_text
            for op in lidar_runs[ds_id][0]["measurements"]["openings"]:
                assert f'def Mesh "{op["opening_id"]}"' in usda_text, f"{ds_id} USDZ missing opening {op['opening_id']}"

        # 3. Valid SVG floorplan with zero emojis
        svg_text = (art_dir / "floorplan.svg").read_text(encoding="utf-8")
        assert "<svg" in svg_text and "</svg>" in svg_text
        assert " m" in svg_text
        for ch in svg_text:
            assert not _is_forbidden_codepoint(ord(ch)), f"Forbidden codepoint U+{ord(ch):04X} in {ds_id} SVG"


def test_zero_emojis_across_entire_backend() -> None:
    backend_root = Path(__file__).resolve().parent.parent
    skip = {".pytest_cache", "__pycache__", "datasets", "data"}
    text_exts = {".py", ".toml", ".txt", ".json", ".svg", ".md"}
    violations = []
    for p in backend_root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in text_exts:
            continue
        if any(part in skip for part in p.parts):
            continue
        text = p.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for ch in line:
                if _is_forbidden_codepoint(ord(ch)):
                    violations.append(f"{p}:{lineno}: U+{ord(ch):04X}")
                    break
    assert not violations, f"No-emoji violations found: {violations}"
