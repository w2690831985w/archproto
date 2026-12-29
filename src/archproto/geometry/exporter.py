from __future__ import annotations

import io
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import numpy as np
import trimesh
from PIL import Image

from archproto.assets.materials import MaterialLibrary, recompute_world_box_uv


def _material_dedup_key(mat: Any) -> tuple:
    if mat is None:
        return ("none",)
    tex = getattr(mat, "baseColorTexture", None)
    if tex is not None:
        return ("tex", id(tex), id(getattr(mat, "normalTexture", None)), id(getattr(mat, "metallicRoughnessTexture", None)))
    bcf = getattr(mat, "baseColorFactor", None)
    rgba = tuple(np.round(np.asarray(bcf, dtype=float)[:4], 2).tolist()) if bcf is not None else (0.8, 0.8, 0.8, 1.0)
    met = round(float(getattr(mat, "metallicFactor", 0.0) or 0.0), 2)
    rou = round(float(getattr(mat, "roughnessFactor", 0.6) or 0.6), 2)
    return ("solid", rgba, met, rou)


def _to_lite_material(mat: Any, lite_cache: Dict[int, Any]) -> Any:
    if mat is None:
        return None
    alpha_mode = getattr(mat, "alphaMode", None)
    if alpha_mode == "BLEND":
        # Preserve glass transparency in Lite GLB instead of flattening RGBA to opaque JPEG
        return mat
    tex = getattr(mat, "baseColorTexture", None)
    if tex is None:
        return mat
    ckey = id(tex)
    if ckey in lite_cache:
        return lite_cache[ckey]
    sm_im = tex.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    sm_im.save(buf, format="JPEG", quality=72, optimize=True)
    buf.seek(0)
    jpg_im = Image.open(buf)
    jpg_im.load()
    jpg_im.format = "JPEG"
    lite_mat = trimesh.visual.material.PBRMaterial(
        baseColorFactor=[1.0, 1.0, 1.0, 1.0],
        baseColorTexture=jpg_im,
        metallicFactor=0.12,
        roughnessFactor=0.72,
    )
    lite_cache[ckey] = lite_mat
    return lite_mat


def _weld_vertices_uv(
    verts: np.ndarray, faces: np.ndarray, uvs: np.ndarray, pos_scale: float = 1000.0, uv_scale: float = 500.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按 (量化XYZ, 量化UV) 精确焊接重复顶点，保留硬边 UV 接缝并削减 33%~45% 顶点 Buffer。"""
    if len(verts) == 0:
        return verts, faces, uvs
    key_mat = np.empty((len(verts), 5), dtype=np.int32)
    key_mat[:, :3] = np.round(verts * pos_scale).astype(np.int32)
    key_mat[:, 3:] = np.round(uvs * uv_scale).astype(np.int32)
    _, uniq_idx, inv_idx = np.unique(key_mat, axis=0, return_index=True, return_inverse=True)
    new_verts = verts[uniq_idx]
    new_uvs = uvs[uniq_idx]
    new_faces = inv_idx[faces].astype(np.int64)
    return new_verts, new_faces, new_uvs


def batch_scene_by_material(
    scene: trimesh.Scene,
    lite_mode: bool = False,
    min_part_span: float = 0.65,
    lite_cache: Dict[int, Any] | None = None,
) -> Tuple[trimesh.Scene, Dict[str, int]]:
    buckets: Dict[tuple, Dict[str, Any]] = {}
    raw_nodes, kept_nodes, total_tris = 0, 0, 0
    lcache = lite_cache if lite_cache is not None else {}

    for node_name in scene.graph.nodes_geometry:
        raw_nodes += 1
        M, geom_name = scene.graph[node_name]
        geom = scene.geometry.get(geom_name)
        if geom is None or len(geom.vertices) == 0 or len(geom.faces) == 0:
            continue

        v = np.asarray(geom.vertices, dtype=np.float32)
        R = M[:3, :3].astype(np.float32)
        t = M[:3, 3].astype(np.float32)
        vw = v @ R.T + t

        if lite_mode:
            span = float(np.max(vw.max(axis=0) - vw.min(axis=0)))
            if span < min_part_span:
                continue

        kept_nodes += 1
        f = np.asarray(geom.faces, dtype=np.int64)
        if float(np.linalg.det(R)) < 0.0:
            f = f[:, ::-1]

        mat = getattr(geom.visual, "material", None)
        uv = getattr(geom.visual, "uv", None)
        if uv is None or len(uv) != len(v):
            uv = np.zeros((len(v), 2), dtype=np.float32)
        else:
            uv = np.asarray(uv, dtype=np.float32)

        mkey = _material_dedup_key(mat)
        if mkey not in buckets:
            buckets[mkey] = {"mat": mat, "verts": [], "faces": [], "uvs": [], "v_offset": 0}
        bk = buckets[mkey]
        bk["verts"].append(vw)
        bk["faces"].append(f + bk["v_offset"])
        bk["uvs"].append(uv)
        bk["v_offset"] += len(vw)
        total_tris += len(f)

    out_scene = trimesh.Scene()
    for idx, bk in enumerate(buckets.values()):
        verts_all = np.vstack(bk["verts"])
        faces_all = np.vstack(bk["faces"])
        uvs_all = np.vstack(bk["uvs"])
        verts_all, faces_all, uvs_all = _weld_vertices_uv(
            verts_all, faces_all, uvs_all,
            pos_scale=200.0 if lite_mode else 1000.0,
            uv_scale=200.0 if lite_mode else 500.0,
        )
        mat_use = _to_lite_material(bk["mat"], lcache) if lite_mode else bk["mat"]
        mesh = trimesh.Trimesh(vertices=verts_all, faces=faces_all, process=False)
        if mat_use is not None:
            mesh.visual = trimesh.visual.TextureVisuals(uv=uvs_all, material=mat_use)
        gname = f"batch_m{idx:02d}"
        out_scene.add_geometry(mesh, geom_name=gname, node_name=gname)

    out_scene.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2.0, [1, 0, 0]))
    return out_scene, {"raw_nodes": raw_nodes, "kept_nodes": kept_nodes, "meshes": len(out_scene.geometry), "tris": total_tris}


def _try_gltfpack_compress(glb_path: Path) -> bool:
    """若系统 PATH 存在 meshoptimizer/gltfpack，自动对 Lite GLB 执行极限网格量化与压缩。"""
    exe = shutil.which("gltfpack")
    if not exe:
        return False
    tmp_out = glb_path.with_suffix(".packed.glb")
    try:
        res = subprocess.run([exe, "-i", str(glb_path), "-o", str(tmp_out), "-cc"], capture_output=True, timeout=60)
        if res.returncode == 0 and tmp_out.exists() and tmp_out.stat().st_size > 0:
            tmp_out.replace(glb_path)
            return True
    except Exception:
        pass
    if tmp_out.exists():
        tmp_out.unlink(missing_ok=True)
    return False


def export_tile_dual_lod(
    scene: trimesh.Scene,
    out_hq_path: Path | str,
    out_lite_path: Path | str,
    local_bounds_xy: Sequence[float],
    mat_lib: MaterialLibrary,
    add_ground: bool = True,
    use_gltfpack: bool = True,
) -> Tuple[float, float, Dict[str, int], Dict[str, int]]:
    hq_p, lite_p = Path(out_hq_path), Path(out_lite_path)
    hq_p.parent.mkdir(parents=True, exist_ok=True)
    lite_p.parent.mkdir(parents=True, exist_ok=True)

    if add_ground and len(scene.geometry) > 0:
        x0, y0, x1, y1 = local_bounds_xy
        pad = 8.0
        span_x, span_y = max(12.0, (x1 - x0) + pad * 2.0), max(12.0, (y1 - y0) + pad * 2.0)
        mid_x, mid_y = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        ground = trimesh.creation.box(extents=[span_x, span_y, 0.36])
        ground.apply_translation([mid_x, mid_y, -0.18])
        ground_mat, ground_uv, _ = mat_lib.resolve_pbr_material("mat_plaza_paver", size=512, seed=999)
        g_uv = recompute_world_box_uv(ground, 1.0, 1.0, 1.0, uv_scale=ground_uv)
        ground.visual = trimesh.visual.TextureVisuals(uv=g_uv, material=ground_mat)
        scene.add_geometry(ground, geom_name="tile_ground", node_name="tile_ground")

    hq_scene, hq_info = batch_scene_by_material(scene, lite_mode=False)
    hq_scene.export(hq_p)
    hq_kb = round(os.path.getsize(hq_p) / 1024.0, 1)
    del hq_scene

    lite_scene, lite_info = batch_scene_by_material(scene, lite_mode=True, min_part_span=0.65)
    lite_scene.export(lite_p)
    del lite_scene
    if use_gltfpack:
        _try_gltfpack_compress(lite_p)
    lite_kb = round(os.path.getsize(lite_p) / 1024.0, 1)

    return hq_kb, lite_kb, hq_info, lite_info