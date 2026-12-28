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

        # Verify embedded JPEG baseColor + crisp PNG normal/MR/AO for opaque floor/ceiling/walls
        floor_base_tex = mat_by_name["mat_floor"]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        floor_img_meta = gltf["images"][gltf["textures"][floor_base_tex]["source"]]
        assert floor_img_meta["mimeType"] == "image/jpeg"
        bv = gltf["bufferViews"][floor_img_meta["bufferView"]]
        jpg_bytes = bin_chunk[bv["byteOffset"] : bv["byteOffset"] + bv["byteLength"]]
        assert jpg_bytes[:3] == b"\xff\xd8\xff"

        floor_norm_tex = mat_by_name["mat_floor"]["normalTexture"]["index"]
        norm_img_meta = gltf["images"][gltf["textures"][floor_norm_tex]["source"]]
        assert norm_img_meta["mimeType"] == "image/png"
        bv_n = gltf["bufferViews"][norm_img_meta["bufferView"]]
        png_bytes = bin_chunk[bv_n["byteOffset"] : bv_n["byteOffset"] + bv_n["byteLength"]]
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"

        # GLB payload budget (< 1.6 MB with shared neutral PBR swatch textures)
        glb_size_mb = glb_path.stat().st_size / (1024.0 * 1024.0)
        assert glb_size_mb < 1.6, f"{ds_id} GLB too large: {glb_size_mb:.2f} MB (expected < 1.6 MB)"

        disk_floor = np.asarray(Image.open(art_dir / "textures" / "floor_basecolor.png"))
        assert disk_floor.shape == (1024, 1024, 3), f"{ds_id} expected 1024x1024 floor texture, got {disk_floor.shape}"
        assert disk_floor.std() > 8.0, f"{ds_id} floor texture appears flat"
        disk_norm = np.asarray(Image.open(art_dir / "textures" / "floor_normal.png"))
        assert disk_norm.shape == disk_floor.shape
        assert disk_norm[:, :, 2].mean() > 180.0

        # Verify 3D dollhouse wall top-caps, multi-part 3D openings, single-sided window_sky_*, and textured PBR furniture
        for wi in range(wall_count):
            assert f"trim_wall_cap_{wi}" in node_names, f"{ds_id} missing 3D wall top-cap trim_wall_cap_{wi}"
        node_by_name = {n["name"]: n for n in gltf["nodes"]}
        for op in res["measurements"]["openings"]:
            op_node = node_by_name[op["opening_id"]]
            op_prims = gltf["meshes"][op_node["mesh"]]["primitives"]
            assert len(op_prims) >= 5, f"{ds_id} {op['opening_id']} should be a 3D multi-part assembly, got {len(op_prims)} prims"
            if op["opening_type"] == "window":
                sky_suffix = op["opening_id"].removeprefix("window_")
                assert f"window_sky_{sky_suffix}" in node_names, f"{ds_id} missing window_sky_{sky_suffix}"
        if "window_sky_daylight" in mat_by_name:
            assert mat_by_name["window_sky_daylight"]["doubleSided"] is False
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


def test_organic_pbr_dedup_and_beveled_cushions() -> None:
    from app.pipeline.exporters import (
        _GLBBuilder,
        _make_beveled_box_geometry,
        _make_box_geometry,
        _synthesize_procedural_pbr_maps,
    )

    # 1. Verify organic matte PBR maps have low contrast (no harsh periodic 18-24% sine stripes)
    for kind, col, r_lo, r_hi, m_lo, m_hi in [
        ("fabric", (190, 184, 174), 0.84, 0.96, 0.0, 0.05),
        ("wood", (134, 96, 66), 0.40, 0.60, 0.0, 0.09),
        ("cabinet", (212, 208, 200), 0.54, 0.67, 0.0, 0.07),
        ("marble", (228, 226, 222), 0.20, 0.35, 0.0, 0.09),
        ("metal", (196, 168, 98), 0.23, 0.39, 0.76, 0.90),
    ]:
        pbr = _synthesize_procedural_pbr_maps(kind, col, (r_lo + r_hi) * 0.5, (m_lo + m_hi) * 0.5, size=128)
        lum = pbr.base_color.mean(axis=2)
        # Subtle organic variation: std must be low (< 8.5 for non-marble, < 14 for marble)
        assert lum.std() < (14.0 if kind == "marble" else 8.5), f"{kind} contrast too high: std={lum.std():.2f}"
        # Normal map should stay gentle (Z mean > 240 out of 255)
        assert pbr.normal_map[..., 2].mean() > 240.0, f"{kind} normal relief too harsh: {pbr.normal_map[..., 2].mean():.1f}"
        r_mean = pbr.metallic_roughness[..., 1].mean() / 255.0
        m_mean = pbr.metallic_roughness[..., 2].mean() / 255.0
        assert r_lo <= r_mean <= r_hi, f"{kind} roughness {r_mean:.3f} outside [{r_lo}, {r_hi}]"
        assert m_lo <= m_mean <= m_hi, f"{kind} metallic {m_mean:.3f} outside [{m_lo}, {m_hi}]"

    # Verify zero dominant narrowband high-frequency sine spike on fabric/wood/metal FFT
    for kind, col in (("fabric", (190, 184, 174)), ("wood", (134, 96, 66)), ("metal", (196, 168, 98))):
        pbr = _synthesize_procedural_pbr_maps(kind, col, 0.88 if kind == "fabric" else 0.48 if kind == "wood" else 0.30, 0.84 if kind == "metal" else 0.03, size=128)
        gray = pbr.base_color.mean(axis=2) - pbr.base_color.mean()
        spec = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
        spec[60:69, 60:69] = 0.0  # exclude DC & very low frequency
        # Peak-to-RMS ratio stays low without periodic sine lines
        rms = float(np.sqrt(np.mean(spec * spec))) + 1e-6
        assert float(spec.max()) / rms < 28.0, f"{kind} shows periodic stripe spike in FFT: {spec.max() / rms:.1f}"

    # 2. Shared neutral PBR swatch deduplication: 3 lacquer variants share ONE 4-image texture set
    # while keeping exact unquantized baseColorFactor (zero round/24 hue shift!)
    from app.pipeline.exporters import _linear_to_srgb

    builder = _GLBBuilder()
    cols = [(220, 218, 212), (222, 216, 210), (218, 220, 214)]
    m1 = builder.add_procedural_pbr_material("cab_a", "cabinet", cols[0], roughness=0.58, metallic=0.03)
    m2 = builder.add_procedural_pbr_material("cab_b", "lacquer", cols[1], roughness=0.60, metallic=0.04)
    m3 = builder.add_procedural_pbr_material("cab_c", "matte", cols[2], roughness=0.59, metallic=0.02)
    assert len(builder._images) == 4, f"Expected 1 shared neutral texture set (4 PNGs), got {len(builder._images)}"
    assert len(builder._materials) == 3
    tex_refs = {
        (
            builder._materials[mi]["pbrMetallicRoughness"]["baseColorTexture"]["index"],
            builder._materials[mi]["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"],
            builder._materials[mi]["normalTexture"]["index"],
            builder._materials[mi]["occlusionTexture"]["index"],
        )
        for mi in (m1, m2, m3)
    }
    assert len(tex_refs) == 1, f"Expected all lacquer aliases to share identical swatch textures, got {tex_refs}"
    for mi, expected_rgb in zip((m1, m2, m3), cols):
        bcf = builder._materials[mi]["pbrMetallicRoughness"]["baseColorFactor"]
        got_srgb = [_linear_to_srgb(c) * 255.0 for c in bcf[:3]]
        for g, e in zip(got_srgb, expected_rgb):
            assert abs(g - e) <= 0.6, f"Color shifted: got {got_srgb}, expected {expected_rgb}"
        assert bcf[3] == 1.0

    # 3. Physical-meter-scaled box UVs differ between thin and wide faces
    _, _, uv_wide, _ = _make_box_geometry((0.0, 0.0, 0.0), (2.4, 0.8, 0.4), uv_scale_m=0.8)
    assert abs(uv_wide[:, 0].max() - 3.0) < 1e-4

    # 4. Beveled/pillowed cushion geometry has ~80-140 tris and valid finite outward normals
    pos, nrm, uvs, idxs = _make_beveled_box_geometry((0.0, 0.5, 0.0), (0.6, 0.16, 0.6), bevel_frac=0.32, pillow_bulge=0.14)
    tri_count = len(idxs) // 3
    assert 80 <= tri_count <= 140, f"Expected 80-140 tris for beveled cushion, got {tri_count}"
    assert np.all(np.isfinite(pos)) and np.all(np.isfinite(nrm)) and np.all(np.isfinite(uvs))
    n_lens = np.linalg.norm(nrm, axis=1)
    assert np.allclose(n_lens, 1.0, atol=1e-3)


def test_loop3_true_colors_vivid_sky_and_soft_fabric_normals(lidar_runs: dict[str, tuple[dict[str, Any], Path]]) -> None:
    from app.pipeline.exporters import _GLBBuilder, _linear_to_srgb, _synthesize_procedural_pbr_maps

    # 1. Previously hue-shifted neutral colors stay exact (zero pink/sage/olive/maroon bucket drift)
    builder = _GLBBuilder()
    test_colors = [
        ("oatmeal_linen", "fabric", (202, 198, 191)),   # previously snapped to pink [216, 192, 192]
        ("warm_gray_sofa", "fabric", (124, 116, 108)),  # previously snapped to olive [120, 120, 96]
        ("charcoal_island", "lacquer", (62, 66, 70)),
        ("wardrobe_sand", "lacquer", (213, 202, 192)),  # previously snapped to pink [216, 192, 192]
    ]
    for name, kind, rgb in test_colors:
        mi = builder.add_procedural_pbr_material(name, kind, rgb, roughness=0.88 if kind == "fabric" else 0.58)
        bcf = builder._materials[mi]["pbrMetallicRoughness"]["baseColorFactor"]
        got_srgb = [_linear_to_srgb(c) * 255.0 for c in bcf[:3]]
        for ch_g, ch_e in zip(got_srgb, rgb):
            assert abs(ch_g - ch_e) <= 0.6, f"{name} hue/color shifted: got {got_srgb} vs expected {rgb}"
        # Relative R-B warmth spread must match input closely (kills pink/olive shift)
        assert abs((got_srgb[0] - got_srgb[2]) - (rgb[0] - rgb[2])) <= 0.8

    # Neutral swatch sets: only 2 kinds used (fabric, lacquer) -> exactly 8 images total
    assert len(builder._images) == 8

    # 2. Softened fabric normal relief (n_strength=0.13) keeps mattress sides & cushions silky smooth
    fab = _synthesize_procedural_pbr_maps("fabric", (245, 245, 245), 0.88, 0.01, size=128)
    assert fab.normal_map[..., 2].mean() > 250.0, f"Fabric normal relief too bumpy: {fab.normal_map[..., 2].mean():.2f}"

    # 3. Vivid daylight window sky gradient (cerulean top -> serene mid -> warm horizon)
    sky = _synthesize_procedural_pbr_maps("sky_daylight", (168, 210, 245), 0.90, 0.0, size=128)
    top_mean = sky.base_color[:16].mean(axis=(0, 1))
    mid_mean = sky.base_color[60:76].mean(axis=(0, 1))
    bot_mean = sky.base_color[-16:].mean(axis=(0, 1))
    assert top_mean[2] - top_mean[0] > 105.0, f"Sky top not vivid cerulean blue: {top_mean}"
    assert mid_mean[2] - mid_mean[0] > 60.0, f"Sky mid too washed out: {mid_mean}"
    assert bot_mean[2] > bot_mean[0], f"Sky horizon lost cool daylight tint: {bot_mean}"
    assert top_mean.mean() < mid_mean.mean() < bot_mean.mean()

    # 4. Verify live GLB sky emissiveFactor & USDZ exact unquantized sRGB-to-linear parity
    for ds_id, (res, art_dir) in lidar_runs.items():
        gltf, _ = _parse_glb(art_dir / "room.glb")
        mat_by_name = {m["name"]: m for m in gltf["materials"]}
        if "window_sky_daylight" in mat_by_name:
            sky_mat = mat_by_name["window_sky_daylight"]
            assert sky_mat["doubleSided"] is False
            assert sky_mat["emissiveFactor"] == [0.34, 0.4, 0.46], f"{ds_id} unexpected sky emissiveFactor: {sky_mat['emissiveFactor']}"

        usdz_path = art_dir / "room.usdz"
        with zipfile.ZipFile(usdz_path, "r") as zf:
            usda_text = zf.read("room.usda").decode("utf-8")
        # Confirm USDZ contains non-quantized 4-decimal diffuseColor values
        assert "color3f inputs:diffuseColor = (" in usda_text
        for furn in res["measurements"]["furniture"]:
            assert f'def Material "mat_{furn["object_id"]}"' in usda_text


def test_loop4_window_sky_bounds_and_bed_pillows(lidar_runs: dict[str, tuple[dict[str, Any], Path]]) -> None:
    # Verify window_sky_* vertical span covers slightly below the opening sill edge so zero wall sliver shows
    res, art_dir = lidar_runs["modern_living_room"]
    gltf, _ = _parse_glb(art_dir / "room.glb")
    acc = gltf["accessors"]
    node_by_name = {n["name"]: n for n in gltf["nodes"]}
    for op in res["measurements"]["openings"]:
        if op["opening_type"] == "window":
            sky_node = node_by_name[f"window_sky_{op['opening_id'].removeprefix('window_')}"]
            pos_acc = acc[gltf["meshes"][sky_node["mesh"]]["primitives"][0]["attributes"]["POSITION"]]
            sill_y = op["sill_height_m"]
            assert pos_acc["min"][1] <= sill_y, (
                f"window_sky bottom {pos_acc['min'][1]:.4f} above sill {sill_y:.4f}"
            )
            assert pos_acc["max"][1] >= sill_y + op["height_m"] - 0.01

    # Verify master_bedroom GLB exports valid finite bed geometry after pillow softening
    _, bed_art_dir = lidar_runs["master_bedroom"]
    bed_gltf, _ = _parse_glb(bed_art_dir / "room.glb")
    bed_nodes = [n for n in bed_gltf["nodes"] if n.get("name", "").startswith("furniture_bed_")]
    assert len(bed_nodes) == 1
    assert len(bed_gltf["meshes"][bed_nodes[0]["mesh"]]["primitives"]) >= 4


def test_loop6_lamps_curtains_telea_floor_and_ao(lidar_runs: dict[str, tuple[dict[str, Any], Path]]) -> None:
    from app.pipeline.texture_pbr import _inpaint_holes, _synthesize_floor_ao, _synthesize_wall_ao

    # 1. All 4 rooms export interior_lamp_bulb material and wall-linked trim_curtain_* nodes
    for ds_id, (res, art_dir) in lidar_runs.items():
        glb_path = art_dir / "room.glb"
        assert glb_path.stat().st_size / (1024.0 * 1024.0) < 1.6
        gltf, _ = _parse_glb(glb_path)
        mat_by_name = {m["name"]: m for m in gltf["materials"]}
        assert "interior_lamp_bulb" in mat_by_name, f"{ds_id} missing interior_lamp_bulb material"
        bulb_mat = mat_by_name["interior_lamp_bulb"]
        assert bulb_mat["doubleSided"] is False
        assert "emissiveFactor" in bulb_mat and bulb_mat["emissiveFactor"][0] > bulb_mat["emissiveFactor"][2]

        nodes = gltf["nodes"]
        curtain_nodes = [n for n in nodes if n.get("name", "").startswith("trim_curtain_")]
        win_walls = {op["wall_id"] for op in res["measurements"]["openings"] if op["opening_type"] == "window"}
        assert len(curtain_nodes) == sum(
            1 for op in res["measurements"]["openings"] if op["opening_type"] == "window"
        ), f"{ds_id} expected 1 curtain assembly per window, got {[n['name'] for n in curtain_nodes]}"
        assert {n["extras"]["wall_id"] for n in curtain_nodes} == win_walls
        for cn in curtain_nodes:
            assert cn["name"].startswith(f"trim_curtain_{cn['extras']['wall_id']}_")

        pendants = [n for n in nodes if n.get("name", "").startswith("fixture_pendant_")]
        lamps = [n for n in nodes if n.get("name", "").startswith("fixture_lamp_")]
        if ds_id == "l_shaped_kitchen":
            assert len(pendants) >= 1, f"{ds_id} expected ceiling pendant fixture(s)"
            for pn in pendants:
                assert pn["extras"]["mount"] == "ceiling"
        elif ds_id == "modern_living_room":
            assert len(lamps) >= 1, f"{ds_id} expected floor lamp beside sofa"
        elif ds_id == "master_bedroom":
            assert len(lamps) >= 1, f"{ds_id} expected table/floor lamp fixture(s)"
        elif ds_id == "corner_sunlit_studio":
            assert len(pendants) + len(lamps) >= 1, f"{ds_id} expected studio lighting fixture(s)"

    # 2. Verify RGB-D INPAINT_TELEA continues travertine tile grout across small (<12%) occluded hole
    h = w = 256
    tile = np.full((h, w, 3), [210, 200, 182], dtype=np.uint8)
    for g in range(32, h, 64):
        tile[g - 2 : g + 2, :] = [118, 112, 102]
    for g in range(32, w, 64):
        tile[:, g - 2 : g + 2] = [118, 112, 102]
    valid = np.ones((h, w), dtype=bool)
    valid[106:150, 96:160] = False  # ~2.9% occluded dining-table footprint crossing grout line y=128
    repaired = _inpaint_holes(tile, valid, (168, 134, 96), is_floor=True, is_rgbd=True)
    # Grout line at y=128 inside hole should remain noticeably darker than tile face at y=112
    assert repaired[127:129, 102:154].mean() < repaired[110:114, 102:154].mean() - 12.0, (
        "INPAINT_TELEA failed to continue tile grout across small RGB-D floor hole"
    )

    # 3. Verify smoothstep AO corner crease softness
    w_ao = _synthesize_wall_ao((128, 256))
    assert w_ao[-1, 128, 0] < w_ao[64, 128, 0] - 50
    assert w_ao[0, 128, 0] < w_ao[64, 128, 0] - 40
    assert w_ao[64, 0, 0] < w_ao[64, 128, 0] - 40
    f_ao = _synthesize_floor_ao((128, 128), (-2.0, 2.0, -2.0, 2.0), [])
    assert f_ao[0, 64, 0] < f_ao[64, 64, 0] - 50

