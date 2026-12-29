from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient


class SafeArchModuleSDK:
    """受控 3D 建筑构件 SDK（自带盒子 UV 映射与右手系法线保证）。"""

    VALID_TAGS = ("primary", "accent", "glass", "door", "metal_dark")

    def __init__(self) -> None:
        self.parts: Dict[str, trimesh.Trimesh] = {}
        self._counters = {k: 0 for k in self.VALID_TAGS}

    def _box_uv(self, mesh: trimesh.Trimesh, uv_scale: float = 2.0) -> np.ndarray:
        mesh.unmerge_vertices()
        verts, fn = mesh.vertices, mesh.face_normals
        uvs = np.zeros((len(verts), 2), dtype=np.float32)
        for f_idx, face in enumerate(mesh.faces):
            n = np.abs(fn[f_idx])
            v = verts[face]
            if n[0] >= n[1] and n[0] >= n[2]:
                uvs[face, 0], uvs[face, 1] = v[:, 1] / uv_scale, v[:, 2] / uv_scale
            elif n[1] >= n[0] and n[1] >= n[2]:
                uvs[face, 0], uvs[face, 1] = v[:, 0] / uv_scale, v[:, 2] / uv_scale
            else:
                uvs[face, 0], uvs[face, 1] = v[:, 0] / uv_scale, v[:, 1] / uv_scale
        return uvs

    def _register(self, part_type: str, mesh: trimesh.Trimesh) -> None:
        uvs = self._box_uv(mesh)
        defaults = {
            "primary": ([0.80, 0.78, 0.74, 1.0], 0.0, 0.80),
            "accent": ([0.26, 0.28, 0.32, 1.0], 0.5, 0.35),
            "glass": ([0.30, 0.50, 0.65, 1.0], 0.1, 0.08),
            "door": ([0.38, 0.23, 0.13, 1.0], 0.05, 0.52),
            "metal_dark": ([0.16, 0.17, 0.19, 1.0], 0.65, 0.32),
        }
        rgba, met, rough = defaults[part_type]
        mat = trimesh.visual.material.PBRMaterial(
            baseColorFactor=rgba, metallicFactor=met, roughnessFactor=rough
        )
        mesh.visual = trimesh.visual.TextureVisuals(uv=uvs, material=mat)
        self._counters[part_type] += 1
        name = part_type if self._counters[part_type] == 1 else f"{part_type}{self._counters[part_type]}"
        self.parts[name] = mesh

    def _apply_rot_trans(
        self,
        mesh: trimesh.Trimesh,
        center_xyz: Sequence[float],
        rot_deg_xyz: Sequence[float],
    ) -> None:
        rx, ry, rz = [math.radians(float(a)) for a in rot_deg_xyz]
        if abs(rx) > 1e-5:
            mesh.apply_transform(trimesh.transformations.rotation_matrix(rx, [1, 0, 0]))
        if abs(ry) > 1e-5:
            mesh.apply_transform(trimesh.transformations.rotation_matrix(ry, [0, 1, 0]))
        if abs(rz) > 1e-5:
            mesh.apply_transform(trimesh.transformations.rotation_matrix(rz, [0, 0, 1]))
        mesh.apply_translation([float(c) for c in center_xyz])

    def add_box(
        self,
        part_type: str,
        size_xyz: Sequence[float],
        center_xyz: Sequence[float],
        rot_deg_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        m = trimesh.creation.box(extents=[float(v) for v in size_xyz])
        self._apply_rot_trans(m, center_xyz, rot_deg_xyz)
        self._register(part_type, m)

    def add_profile_yz(
        self,
        part_type: str,
        points_yz: Sequence[Tuple[float, float]],
        width_x: float,
        center_x: float = 0.0,
    ) -> None:
        poly = orient(Polygon([(float(p[0]), float(p[1])) for p in points_yz]), 1.0)
        m = trimesh.creation.extrude_polygon(poly, height=float(width_x))
        m.apply_translation([0.0, 0.0, -float(width_x) / 2.0])
        M = np.array(
            [[0, 0, 1, float(center_x)], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
            dtype=float,
        )
        m.apply_transform(M)
        self._register(part_type, m)

    def to_scene(self) -> trimesh.Scene:
        sc = trimesh.Scene()
        for k, g in self.parts.items():
            sc.add_geometry(g, geom_name=k, node_name=k)
        return sc


def render_two_view_preview(sdk: SafeArchModuleSDK, out_png_path: Path | str, title: str = "") -> Path:
    """纯 CPU 渲染新构件正视图 + 等轴测图预览。"""
    out_p = Path(out_png_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(8, 4), dpi=110)
    cmap = {
        "primary": (0.82, 0.78, 0.72, 0.96),
        "accent": (0.28, 0.30, 0.36, 0.98),
        "glass": (0.35, 0.62, 0.80, 0.72),
        "door": (0.42, 0.25, 0.14, 0.98),
        "metal_dark": (0.16, 0.17, 0.20, 0.98),
    }
    all_v = np.vstack([m.vertices for m in sdk.parts.values()])
    bmin, bmax = all_v.min(axis=0), all_v.max(axis=0)
    span = max(float(np.max(bmax - bmin)), 1.0) * 0.58
    mid = (bmin + bmax) * 0.5
    for sp, elev, azim, sub in [(121, 6, -90, "Front View (-Y Outward)"), (122, 22, -52, "3/4 Isometric View")]:
        ax = fig.add_subplot(sp, projection="3d")
        for pname, mesh in sdk.parts.items():
            tag = (
                "glass"
                if pname.startswith("glass")
                else (
                    "door"
                    if pname.startswith("door")
                    else (
                        "metal_dark"
                        if pname.startswith("metal_dark")
                        else ("accent" if pname.startswith("accent") else "primary")
                    )
                )
            )
            ax.add_collection3d(
                Poly3DCollection(
                    mesh.vertices[mesh.faces],
                    facecolors=cmap[tag],
                    edgecolors=(0.15, 0.15, 0.15, 0.25),
                    linewidths=0.35,
                )
            )
        ax.set_xlim(mid[0] - span, mid[0] + span)
        ax.set_ylim(mid[1] - span, mid[1] + span)
        ax.set_zlim(mid[2] - span, mid[2] + span)
        ax.set_box_aspect([1, 1, 1])
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(sub, fontsize=9)
    fig.suptitle(title, fontsize=10)
    plt.tight_layout()
    plt.savefig(out_p)
    plt.close(fig)
    return out_p