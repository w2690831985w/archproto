from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh
from PIL import Image


def hex_to_rgb01(hex_str: str) -> np.ndarray:
    s = str(hex_str).lstrip("#")
    return np.array([int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def darken_hex(hex_str: str, factor: float = 0.80) -> str:
    rgb = np.clip(hex_to_rgb01(hex_str) * factor, 0.05, 0.96)
    return "#{:02X}{:02X}{:02X}".format(int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255))


def quantize_hex_8step(hex_str: Optional[str]) -> Optional[str]:
    if not hex_str:
        return hex_str
    s = str(hex_str).lstrip("#")
    if len(s) != 6:
        return hex_str
    rgb = [int(s[i : i + 2], 16) for i in (0, 2, 4)]
    q = [min(255, int(round(c / 8.0) * 8)) for c in rgb]
    return "#{:02X}{:02X}{:02X}".format(q[0], q[1], q[2])


def _qbin(val: Optional[float], step: float = 0.05) -> Optional[float]:
    if val is None:
        return None
    return round(round(float(val) / step) * step, 3)


def recompute_world_box_uv(
    mesh: trimesh.Trimesh, sx: float, sy: float, sz: float, uv_scale: float = 2.0
) -> np.ndarray:
    mesh.unmerge_vertices()
    vs = mesh.vertices * np.array([sx, sy, sz], dtype=np.float64)
    tris = vs[mesh.faces]
    fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    an = np.abs(fn)
    uvs = np.zeros((len(vs), 2), dtype=np.float32)
    x_dom = (an[:, 0] >= an[:, 1]) & (an[:, 0] >= an[:, 2])
    y_dom = (~x_dom) & (an[:, 1] >= an[:, 2])
    z_dom = (~x_dom) & (~y_dom)
    for mask, (c0, c1) in [(x_dom, (1, 2)), (y_dom, (0, 2)), (z_dom, (0, 1))]:
        if np.any(mask):
            f_idx = mesh.faces[mask]
            uvs[f_idx, 0] = vs[f_idx, c0] / uv_scale
            uvs[f_idx, 1] = vs[f_idx, c1] / uv_scale
    return uvs


def _tileable_noise(rng: np.random.Generator, freq: int, size: int) -> np.ndarray:
    freq = max(2, int(freq))
    n = rng.normal(0, 1, (freq, freq)).astype(np.float32)
    img = Image.fromarray(((n - n.min()) / (np.ptp(n) + 1e-6) * 255).astype(np.uint8))
    big = Image.fromarray(np.tile(np.array(img), (3, 3))).resize((size * 3, size * 3), Image.Resampling.BICUBIC)
    return np.array(big, dtype=np.float32)[size : size * 2, size : size * 2] / 255.0


def _height_to_normal_rgb(height: np.ndarray, strength: float = 4.2) -> np.ndarray:
    gx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * strength
    gy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * strength
    gz = np.ones_like(height)
    nl = np.sqrt(gx * gx + gy * gy + gz * gz) + 1e-6
    return np.stack(
        [(-gx / nl * 0.5 + 0.5) * 255, (-gy / nl * 0.5 + 0.5) * 255, (gz / nl * 0.5 + 0.5) * 255],
        axis=-1,
    ).astype(np.uint8)


def _find_pbr_map(folder: Path | str, keywords: Tuple[str, ...]) -> Optional[Path]:
    p = Path(folder)
    if not p.is_dir():
        return None
    exts = (".png", ".jpg", ".jpeg", ".webp")
    for fname in sorted(os.listdir(p)):
        low = fname.lower()
        if low.endswith(exts) and any(k in low for k in keywords):
            return p / fname
    return None


def load_disk_pbr_pack(
    folder: Path | str,
    tint_hex: str = "#FFFFFF",
    tint_strength: float = 0.35,
    roughness_offset: float = 0.0,
    metallic_override: Optional[float] = None,
    size: int = 512,
) -> Optional[Tuple[Image.Image, Image.Image, Image.Image]]:
    alb_path = _find_pbr_map(folder, ("albedo", "basecolor", "base_color", "diff", "diffuse", "color", "col"))
    if not alb_path:
        return None
    alb = np.asarray(Image.open(alb_path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    ts = max(0.0, min(1.0, float(tint_strength)))
    if ts > 1e-3 and tint_hex:
        t_rgb = hex_to_rgb01(tint_hex)[None, None, :]
        mean_luma = max(0.15, float(np.mean(alb)))
        tinted = np.clip((alb / mean_luma) * t_rgb * min(1.0, mean_luma * 1.15), 0.03, 0.98)
        alb = np.clip(alb * (1.0 - ts) + tinted * ts, 0.03, 0.98)

    arm_path = _find_pbr_map(folder, ("arm", "orm", "metallicroughness", "mr"))
    rough_path = _find_pbr_map(folder, ("rough", "rgh"))
    metal_path = _find_pbr_map(folder, ("metal", "met"))
    ao_path = _find_pbr_map(folder, ("ao", "occlusion"))
    norm_path = _find_pbr_map(folder, ("nor_gl", "normal_gl", "normal", "nrm", "nor"))

    if arm_path:
        arm = np.asarray(Image.open(arm_path).convert("RGB").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        ao_ch, r_ch, m_ch = arm[..., 0], arm[..., 1], arm[..., 2]
    else:
        ao_ch = np.asarray(Image.open(ao_path).convert("L").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0 if ao_path else np.ones((size, size), dtype=np.float32)
        r_ch = np.asarray(Image.open(rough_path).convert("L").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0 if rough_path else np.full((size, size), 0.72, dtype=np.float32)
        m_ch = np.asarray(Image.open(metal_path).convert("L").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0 if metal_path else np.zeros((size, size), dtype=np.float32)

    r_ch = np.clip(r_ch + float(roughness_offset), 0.06, 0.98)
    if metallic_override is not None:
        m_ch = np.clip(np.maximum(m_ch, float(metallic_override)), 0.0, 0.90)

    mr_rgb = np.stack([(ao_ch * 255).astype(np.uint8), (r_ch * 255).astype(np.uint8), (m_ch * 255).astype(np.uint8)], axis=-1)
    if norm_path:
        norm_im = Image.open(norm_path).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    else:
        luma = 0.299 * alb[..., 0] + 0.587 * alb[..., 1] + 0.114 * alb[..., 2]
        norm_im = Image.fromarray(_height_to_normal_rgb(luma, strength=3.0))
    return Image.fromarray((alb * 255).astype(np.uint8)), Image.fromarray(mr_rgb), norm_im


def gen_procedural_pbr_v2(
    pattern: str,
    base_hex: str,
    sec_hex: str = "#888888",
    pattern_scale: float = 1.0,
    mottle_strength: float = 0.22,
    weathering_strength: float = 0.25,
    metallic: float = 0.10,
    roughness_base: float = 0.70,
    size: int = 512,
    seed: int = 42,
    cap_metal: bool = True,
) -> Tuple[Image.Image, Image.Image, Image.Image]:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / size
    c1, c2 = hex_to_rgb01(base_hex), hex_to_rgb01(sec_hex)

    mottle = 0.50 * _tileable_noise(rng, 4, size) + 0.30 * _tileable_noise(rng, 12, size) + 0.20 * _tileable_noise(rng, 32, size)
    fine = _tileable_noise(rng, 64, size)
    streak_x = _tileable_noise(rng, 24, size)[0:1, :]
    streak_y = 0.65 * _tileable_noise(rng, 4, size) + 0.35 * (1.0 - y)
    weather_mask = np.clip((streak_x * streak_y - 0.32) * 2.2 * float(weathering_strength), 0.0, 0.50)

    s = max(0.4, min(3.0, float(pattern_scale)))
    seam = np.zeros((size, size), dtype=np.float32)
    var = np.zeros((size, size), dtype=np.float32)
    norm_str = 4.2

    if pattern == "brick":
        rows, cols = max(4, int(round(12 * s))), max(2, int(round(6 * s)))
        ry, row_idx = (y * rows) % 1.0, np.floor(y * rows)
        rx = (x * cols + 0.5 * (row_idx % 2)) % 1.0
        seam = ((ry < 0.10) | (rx < 0.05)).astype(np.float32)
        hv = np.sin(row_idx * 12.98 + np.floor(x * cols + 0.5 * (row_idx % 2)) * 78.23) * 43758.54
        var = (hv - np.floor(hv)) * 0.20 - 0.10
        height = (1 - seam) * (0.72 + 0.20 * mottle + 0.08 * fine) + seam * 0.10
    elif pattern in ("stone_blocks", "granite_base"):
        rows = max(2, int(round((4 if pattern == "granite_base" else 5) * s)))
        cols = max(2, int(round((2 if pattern == "granite_base" else 3) * s)))
        ry, row_idx = (y * rows) % 1.0, np.floor(y * rows)
        rx = (x * cols + 0.5 * (row_idx % 2)) % 1.0
        seam = ((ry < 0.038) | (rx < 0.025)).astype(np.float32)
        hv = np.sin(row_idx * 19.1 + np.floor(x * cols + 0.5 * (row_idx % 2)) * 41.7) * 12345.6
        var = (hv - np.floor(hv)) * 0.14 - 0.07 + (fine - 0.5) * (0.16 if pattern == "granite_base" else 0.06)
        height = (1 - seam) * (0.78 + 0.14 * mottle + 0.08 * fine) + seam * 0.18
    elif pattern == "ribbed_concrete":
        ribs = 0.5 + 0.5 * np.cos(x * 2 * np.pi * max(6, int(round(16 * s))))
        seam = ((y * max(2, int(round(2 * s))) % 1.0) < 0.022).astype(np.float32)
        var = (ribs - 0.5) * 0.15
        height = 0.45 * ribs + 0.25 * mottle + 0.10 * fine - 0.30 * seam
        norm_str = 5.5
    elif pattern == "metal_panel":
        rows, cols = max(2, int(round(4 * s))), max(2, int(round(4 * s)))
        seam = (((y * rows % 1.0) < 0.022) | ((x * cols % 1.0) < 0.022)).astype(np.float32)
        panel_h = np.sin(np.floor(y * rows) * 17.3 + np.floor(x * cols) * 31.7) * 9876.5
        var = ((panel_h - np.floor(panel_h)) - 0.5) * 0.06
        height = 0.72 - 0.48 * seam + 0.10 * mottle + 0.04 * fine
    elif pattern == "terracotta_panel":
        rows, cols = max(6, int(round(10 * s))), max(2, int(round(3 * s)))
        ry, rx = (y * rows) % 1.0, (x * cols) % 1.0
        seam = ((ry < 0.09) | (rx < 0.025)).astype(np.float32)
        var = (np.sin(np.floor(y * rows) * 9.3 + np.floor(x * cols) * 21.1) * 4321.1 % 1.0 - 0.5) * 0.14
        height = (1 - seam) * (0.76 + 0.15 * mottle + 0.09 * fine) + seam * 0.15
    elif pattern == "roof_terracotta":
        cols, rows = max(6, int(round(10 * s))), max(4, int(round(6 * s)))
        wave = np.abs(np.sin(x * np.pi * cols)) ** 0.75
        ry = (y * rows) % 1.0
        seam = (ry < 0.08).astype(np.float32)
        var = (wave - 0.5) * 0.16 + ((np.sin(np.floor(y * rows) * 11.3 + np.floor(x * cols) * 29.7) * 3141.5) % 1.0 - 0.5) * 0.10
        height = 0.55 * wave * (1 - 0.35 * ry) + 0.18 * mottle - 0.25 * seam
        norm_str = 6.5
    elif pattern == "roof_slate":
        rows, cols = max(6, int(round(10 * s))), max(4, int(round(6 * s)))
        ry, row_idx = (y * rows) % 1.0, np.floor(y * rows)
        rx = (x * cols + 0.5 * (row_idx % 2)) % 1.0
        seam = ((ry < 0.08) | (rx < 0.03)).astype(np.float32)
        hv = np.sin(row_idx * 15.7 + np.floor(x * cols + 0.5 * (row_idx % 2)) * 63.1) * 23456.7
        var = (hv - np.floor(hv)) * 0.16 - 0.08 - 0.08 * ry
        height = (1 - seam) * (0.75 - 0.25 * ry + 0.15 * fine) + seam * 0.15
        norm_str = 5.2
    elif pattern == "roof_metal_seam":
        cols = max(4, int(round(6 * s)))
        rx = (x * cols) % 1.0
        rib = ((rx < 0.07) | (rx > 0.93)).astype(np.float32)
        seam = rib * 0.5
        var = (rib - 0.1) * 0.10
        height = 0.35 + 0.55 * rib + 0.08 * mottle
        norm_str = 6.0
    elif pattern == "metal_brushed":
        brushed = _tileable_noise(rng, 48, size)
        brushed = 0.65 * np.roll(brushed, 2, axis=1) + 0.35 * brushed
        brushed = 0.5 * brushed + 0.5 * np.mean(brushed, axis=1, keepdims=True)
        var = (brushed - 0.5) * 0.12
        height = 0.50 + 0.30 * brushed + 0.10 * fine
        norm_str = 2.2
    elif pattern == "wood_deck":
        planks = max(6, int(round(10 * s)))
        ry, p_idx = (y * planks) % 1.0, np.floor(y * planks)
        rx = (x * 2.0 + 0.37 * (p_idx % 3)) % 1.0
        seam = ((ry < 0.055) | (rx < 0.015)).astype(np.float32)
        grain = 0.5 + 0.5 * np.sin((y * planks * 7.0 + mottle * 6.0 + p_idx * 1.7) * np.pi)
        hv = (np.sin(p_idx * 37.2) * 43758.5) % 1.0
        var = (grain - 0.5) * 0.16 + (hv - 0.5) * 0.14
        height = (1 - seam) * (0.72 + 0.18 * grain + 0.08 * fine) + seam * 0.10
    elif pattern == "door_panel":
        # Architectural vertical wood-grain door with recessed upper/lower panels
        grain = 0.5 + 0.5 * np.sin((x * 38.0 + mottle * 3.8 + fine * 0.9) * np.pi)
        plank_seam = ((x * 8.0 % 1.0) < 0.025).astype(np.float32)
        in_x = (x > 0.14) & (x < 0.86)
        in_top = in_x & (y > 0.12) & (y < 0.52)
        in_bot = in_x & (y > 0.62) & (y < 0.88)
        panel_recess = (in_top | in_bot).astype(np.float32)
        bevel_x = ((np.abs(x - 0.14) < 0.025) | (np.abs(x - 0.86) < 0.025)) & ((y > 0.12) & (y < 0.52) | (y > 0.62) & (y < 0.88))
        bevel_y = ((np.abs(y - 0.12) < 0.022) | (np.abs(y - 0.52) < 0.022) | (np.abs(y - 0.62) < 0.022) | (np.abs(y - 0.88) < 0.022)) & in_x
        seam = np.clip((bevel_x | bevel_y).astype(np.float32) * 0.85 + plank_seam * 0.25, 0.0, 1.0)
        var = (grain - 0.5) * 0.18 + (mottle - 0.5) * 0.08
        height = 0.78 - 0.28 * panel_recess - 0.22 * seam + 0.10 * grain + 0.05 * fine
        norm_str = 4.6
    elif pattern == "plaza_paver":
        rows, cols = max(4, int(round(6 * s))), max(4, int(round(6 * s)))
        ry, row_idx = (y * rows) % 1.0, np.floor(y * rows)
        rx = (x * cols + 0.5 * (row_idx % 2)) % 1.0
        seam = ((ry < 0.04) | (rx < 0.04)).astype(np.float32)
        hv = (np.sin(row_idx * 17.1 + np.floor(x * cols + 0.5 * (row_idx % 2)) * 53.3) * 19191.1) % 1.0
        var = (hv - 0.5) * 0.14 + (fine - 0.5) * 0.08
        height = (1 - seam) * (0.76 + 0.16 * mottle + 0.08 * fine) + seam * 0.12
    else:
        rows, cols = max(2, int(round(2 * s))), max(2, int(round(2 * s)))
        seam = (((y * rows % 1.0) < 0.018) | ((x * cols % 1.0) < 0.018)).astype(np.float32)
        var = (fine - 0.5) * 0.08
        height = 0.55 + 0.32 * mottle + 0.10 * fine - 0.25 * seam

    mottle_mask = np.clip((mottle - 0.5) * 2.0 * float(mottle_strength), -0.42, 0.42)
    mix_t = np.clip(seam * 0.82 + np.maximum(0.0, mottle_mask) * 0.50 + weather_mask * 0.45, 0.0, 1.0)[..., None]
    ao_factor = (1.0 - seam * 0.22 - weather_mask * 0.28)[..., None]
    rgb = np.clip((c1[None, None, :] * (1 - mix_t) + c2[None, None, :] * mix_t) * (1.0 + var[..., None] - mottle_mask[..., None] * 0.30) * ao_factor, 0.04, 0.98)

    rough = np.clip(float(roughness_base) + (mottle - 0.5) * (0.22 + 0.45 * float(mottle_strength)) + seam * 0.18 + weather_mask * 0.15, 0.08, 0.98)
    eff_metal = min(0.32, float(metallic)) if cap_metal else min(0.88, float(metallic))
    metal = np.full_like(rough, eff_metal) * (1.0 - seam * 0.75) * (1.0 - weather_mask * 0.5)

    ao_u8 = np.clip((1.0 - seam * 0.35 - weather_mask * 0.20) * 255, 80, 255).astype(np.uint8)
    mr_rgb = np.stack([ao_u8, (rough * 255).astype(np.uint8), (metal * 255).astype(np.uint8)], axis=-1)
    norm_rgb = _height_to_normal_rgb(height, strength=norm_str)
    return Image.fromarray((rgb * 255).astype(np.uint8)), Image.fromarray(mr_rgb), Image.fromarray(norm_rgb)


def gen_glass_interior_pbr(glass_style: str, tint_hex: str, size: int = 256, seed: int = 42) -> Tuple[Image.Image, Image.Image]:
    rng = np.random.default_rng(seed)
    y, _ = np.mgrid[0:size, 0:size].astype(np.float32) / size
    tint = hex_to_rgb01(tint_hex)
    cloud_soft = (0.70 * _tileable_noise(rng, 2, size) + 0.30 * _tileable_noise(rng, 4, size) - 0.5) * 2.0
    v_grad = 0.5 * (1.0 - np.cos(y * 2.0 * np.pi))

    if glass_style == "warm_curtain":
        base = tint[None, None, :] * (0.94 + 0.05 * cloud_soft[..., None] - 0.04 * v_grad[..., None])
        warm_hint = np.array([0.04, 0.03, 0.01], dtype=np.float32) * (0.5 + 0.5 * cloud_soft[..., None])
        rgb = np.clip(base + warm_hint, 0.08, 0.94)
        rough = np.clip(0.07 + 0.02 * cloud_soft, 0.05, 0.11)
        met = np.full((size, size), 0.18, dtype=np.float32)
    elif glass_style == "tinted_mirror":
        rgb = np.clip(tint[None, None, :] * (0.92 + 0.07 * cloud_soft[..., None] + 0.05 * v_grad[..., None]), 0.08, 0.94)
        rough = np.clip(0.04 + 0.015 * cloud_soft, 0.03, 0.07)
        met = np.full((size, size), 0.36, dtype=np.float32)
    elif glass_style == "office_blinds":
        soft_band = 0.025 * np.sin(y * 6.0 * np.pi)
        rgb = np.clip(tint[None, None, :] * (0.95 + 0.05 * cloud_soft[..., None] + soft_band[..., None]), 0.08, 0.94)
        rough = np.clip(0.06 + 0.015 * cloud_soft, 0.04, 0.09)
        met = np.full((size, size), 0.24, dtype=np.float32)
    else:
        rgb = np.clip(tint[None, None, :] * (0.96 + 0.04 * cloud_soft[..., None]), 0.08, 0.95)
        rough = np.full((size, size), 0.05, dtype=np.float32)
        met = np.full((size, size), 0.20, dtype=np.float32)

    mr = np.stack([np.full((size, size), 255, dtype=np.uint8), (rough * 255).astype(np.uint8), (met * 255).astype(np.uint8)], axis=-1)
    return Image.fromarray((rgb * 255).astype(np.uint8)), Image.fromarray(mr)


class MaterialLibrary:
    """无全局可变状态的 B+A 双引擎材质池（内置 8-step 量化全局纹理去重）。"""

    def __init__(self, materials_dir: Path, dedup_textures: bool = True) -> None:
        self.materials_dir = Path(materials_dir)
        self.materials_dir.mkdir(parents=True, exist_ok=True)
        self.dedup_textures = dedup_textures
        self.catalog: List[Dict[str, Any]] = []
        self.catalog_map: Dict[str, Dict[str, Any]] = {}
        self._pbr_cache: Dict[tuple, Tuple[trimesh.visual.material.PBRMaterial, float, str]] = {}
        self._glass_cache: Dict[tuple, Tuple[Image.Image, Image.Image]] = {}
        self.stats = {"pbr_calls": 0, "pbr_hits": 0, "glass_calls": 0, "glass_hits": 0}

    def init_library(self) -> None:
        base_mats = [
            {"id": "mat_brick_red", "role": "wall", "proc_pattern": "brick", "uv_scale": 2.2, "def_hex": "#C87256", "def_sec": "#9E5A44", "def_rough": 0.78, "def_met": 0.04, "style": ["historic", "brick", "residential"], "notes": "温暖红砖砌体"},
            {"id": "mat_stone_limestone", "role": "wall", "proc_pattern": "stone_blocks", "uv_scale": 2.6, "def_hex": "#DFD5C3", "def_sec": "#BEB29C", "def_rough": 0.74, "def_met": 0.05, "style": ["classic", "cultural", "villa"], "notes": "暖米色砂岩/洞石"},
            {"id": "mat_granite_base", "role": "wall", "proc_pattern": "granite_base", "uv_scale": 2.4, "def_hex": "#8A8E94", "def_sec": "#64686E", "def_rough": 0.62, "def_met": 0.08, "style": ["podium", "office", "classic"], "notes": "花岗岩裙房基座"},
            {"id": "mat_concrete_smooth", "role": "wall", "proc_pattern": "concrete", "uv_scale": 3.0, "def_hex": "#E2DFD8", "def_sec": "#C4C0B8", "def_rough": 0.76, "def_met": 0.04, "style": ["modern", "neo_chinese", "minimal"], "notes": "清水混凝土/真石漆"},
            {"id": "mat_concrete_ribbed", "role": "wall", "proc_pattern": "ribbed_concrete", "uv_scale": 2.4, "def_hex": "#CDD3DA", "def_sec": "#AAB2BC", "def_rough": 0.68, "def_met": 0.12, "style": ["industrial", "modern", "tech"], "notes": "竖向肌理混凝土"},
            {"id": "mat_metal_panel", "role": "wall", "proc_pattern": "metal_panel", "uv_scale": 2.8, "def_hex": "#DCE2E8", "def_sec": "#B8C2CC", "def_rough": 0.38, "def_met": 0.30, "style": ["modern", "office", "cbd", "cyber"], "notes": "幕墙铝板/钛锌板"},
            {"id": "mat_terracotta_panel", "role": "wall", "proc_pattern": "terracotta_panel", "uv_scale": 2.4, "def_hex": "#C98562", "def_sec": "#9C6144", "def_rough": 0.70, "def_met": 0.05, "style": ["cultural", "neo_chinese", "modern"], "notes": "暖陶土横条挂板"},
            {"id": "mat_metal_brushed", "role": "accent", "proc_pattern": "metal_brushed", "uv_scale": 2.0, "def_hex": "#454E58", "def_sec": "#2E353D", "def_rough": 0.34, "def_met": 0.52, "style": ["modern", "office", "industrial"], "notes": "拉丝金属框/线条"},
            {"id": "mat_stone_trim", "role": "accent", "proc_pattern": "stone_blocks", "uv_scale": 2.0, "def_hex": "#DDD4C4", "def_sec": "#BFB4A2", "def_rough": 0.72, "def_met": 0.04, "style": ["historic", "classic", "villa"], "notes": "浅色石材线脚"},
            {"id": "mat_wood_timber", "role": "accent", "proc_pattern": "wood_deck", "uv_scale": 2.0, "def_hex": "#8A5438", "def_sec": "#5E3622", "def_rough": 0.66, "def_met": 0.02, "style": ["neo_chinese", "villa", "garden"], "notes": "柚木/防腐木构"},
            {"id": "mat_door_wood", "role": "aux", "proc_pattern": "door_panel", "uv_scale": 1.15, "def_hex": "#6E4126", "def_sec": "#472714", "def_rough": 0.48, "def_met": 0.06, "style": ["classic", "brick", "residential", "neo_chinese"], "notes": "实木嵌板大门"},
            {"id": "mat_door_metal", "role": "aux", "proc_pattern": "metal_brushed", "uv_scale": 1.6, "def_hex": "#2E353E", "def_sec": "#1E232A", "def_rough": 0.34, "def_met": 0.60, "style": ["modern", "office", "industrial"], "notes": "深青铜/钢制门扇"},
            {"id": "mat_roof_terracotta", "role": "roof", "proc_pattern": "roof_terracotta", "uv_scale": 2.2, "def_hex": "#9A4A36", "def_sec": "#6E3022", "def_rough": 0.68, "def_met": 0.06, "style": ["european", "villa", "brick"], "notes": "波浪红陶筒瓦"},
            {"id": "mat_roof_slate", "role": "roof", "proc_pattern": "roof_slate", "uv_scale": 2.2, "def_hex": "#4A5460", "def_sec": "#313842", "def_rough": 0.64, "def_met": 0.08, "style": ["neo_chinese", "classic", "cold"], "notes": "交错青黛瓦/石板瓦"},
            {"id": "mat_roof_metal_seam", "role": "roof", "proc_pattern": "roof_metal_seam", "uv_scale": 2.4, "def_hex": "#5C6670", "def_sec": "#3D454E", "def_rough": 0.38, "def_met": 0.42, "style": ["modern", "industrial", "villa"], "notes": "直立锁边金属坡顶"},
            {"id": "mat_wood_deck", "role": "aux", "proc_pattern": "wood_deck", "uv_scale": 2.2, "def_hex": "#9E7048", "def_sec": "#6E4A2C", "def_rough": 0.72, "def_met": 0.02, "style": ["terrace", "pergola"], "notes": "户外防腐木甲板"},
            {"id": "mat_plaza_paver", "role": "aux", "proc_pattern": "plaza_paver", "uv_scale": 4.0, "def_hex": "#565A60", "def_sec": "#3C3F44", "def_rough": 0.86, "def_met": 0.04, "style": ["ground", "plaza"], "notes": "广场花岗岩铺装"},
        ]

        known_ids = {m["id"] for m in base_mats}
        for sub in sorted(os.listdir(self.materials_dir)):
            sub_dir = self.materials_dir / sub
            if sub not in known_ids and _find_pbr_map(sub_dir, ("albedo", "basecolor", "diff", "color")):
                role = "roof" if "roof" in sub.lower() else ("accent" if "metal" in sub.lower() or "trim" in sub.lower() else "wall")
                base_mats.append({
                    "id": sub, "role": role, "proc_pattern": "stone_blocks", "uv_scale": 2.4,
                    "def_hex": "#DCD6CC", "def_sec": "#B4AEA4", "def_rough": 0.70, "def_met": 0.08,
                    "style": ["custom", "pbr_disk"], "notes": f"[磁盘PBR:{sub}]",
                })

        for m in base_mats:
            mdir = self.materials_dir / m["id"]
            mdir.mkdir(parents=True, exist_ok=True)
            has_disk = _find_pbr_map(mdir, ("albedo", "basecolor", "base_color", "diff", "diffuse", "color", "col")) is not None
            m["disk_dir"] = str(mdir)
            m["source"] = "pbr_disk" if has_disk else "procedural_512"

        self.catalog = base_mats
        self.catalog_map = {m["id"]: m for m in self.catalog}
        (self.materials_dir / "material_catalog.json").write_text(
            json.dumps(self.catalog, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def resolve_pbr_material(
        self,
        mat_id: str,
        base_hex: Optional[str] = None,
        sec_hex: Optional[str] = None,
        pattern_scale: float = 1.0,
        mottle: float = 0.22,
        weathering: float = 0.25,
        metallic: Optional[float] = None,
        roughness: Optional[float] = None,
        tint_strength: float = 0.38,
        size: int = 512,
        seed: int = 42,
        cap_metal: bool = True,
    ) -> Tuple[trimesh.visual.material.PBRMaterial, float, str]:
        self.stats["pbr_calls"] += 1
        entry = self.catalog_map.get(mat_id) or {
            "id": "mat_concrete_smooth", "proc_pattern": "concrete", "uv_scale": 2.4,
            "def_hex": "#DCD8D0", "def_sec": "#B8B4AC", "def_rough": 0.76, "def_met": 0.05,
            "disk_dir": "", "source": "procedural_512",
        }
        b_hex = base_hex or entry["def_hex"]
        s_hex = sec_hex or darken_hex(b_hex, 0.80)
        eff_r = float(entry["def_rough"] if roughness is None else roughness)
        eff_m = float(entry["def_met"] if metallic is None else metallic)

        if self.dedup_textures:
            b_hex = quantize_hex_8step(b_hex) or b_hex
            s_hex = quantize_hex_8step(s_hex) or s_hex
            pattern_scale = _qbin(pattern_scale, 0.25) or 1.0
            mottle = _qbin(mottle, 0.05) or 0.20
            weathering = _qbin(weathering, 0.05) or 0.25
            eff_m = _qbin(eff_m, 0.05) or 0.0
            eff_r = _qbin(eff_r, 0.05) or 0.70
            tint_strength = _qbin(tint_strength, 0.10) or 0.40
            seed = 0

        ckey = (entry["id"], b_hex, s_hex, round(pattern_scale, 2), round(mottle, 2), round(weathering, 2), round(eff_m, 2), round(eff_r, 2), round(tint_strength, 2), size, seed % 17)
        if ckey in self._pbr_cache:
            self.stats["pbr_hits"] += 1
            return self._pbr_cache[ckey]

        pack = None
        if entry.get("source") == "pbr_disk":
            pack = load_disk_pbr_pack(
                entry["disk_dir"], tint_hex=b_hex, tint_strength=tint_strength,
                roughness_offset=(eff_r - entry["def_rough"]) * 0.5,
                metallic_override=eff_m if eff_m > 0.20 else None, size=size,
            )
        if pack is None:
            pack = gen_procedural_pbr_v2(
                entry["proc_pattern"], b_hex, s_hex, pattern_scale=pattern_scale,
                mottle_strength=mottle, weathering_strength=weathering,
                metallic=eff_m, roughness_base=eff_r, size=size, seed=seed, cap_metal=cap_metal,
            )

        alb_img, mr_img, norm_img = pack
        mat = trimesh.visual.material.PBRMaterial(
            baseColorFactor=[1.0, 1.0, 1.0, 1.0], baseColorTexture=alb_img,
            metallicRoughnessTexture=mr_img, normalTexture=norm_img,
            metallicFactor=1.0, roughnessFactor=1.0,
        )
        uv_scale = float(entry.get("uv_scale", 2.2)) / max(0.5, min(2.0, float(pattern_scale)))
        self._pbr_cache[ckey] = (mat, uv_scale, entry.get("source", "procedural_512"))
        return self._pbr_cache[ckey]

    def resolve_glass_pbr(self, glass_style: str, tint_hex: str, size: int = 256, seed: int = 42) -> Tuple[Image.Image, Image.Image]:
        self.stats["glass_calls"] += 1
        if self.dedup_textures:
            qhex = quantize_hex_8step(tint_hex) or tint_hex
            gkey = (glass_style, qhex, size)
            if gkey in self._glass_cache:
                self.stats["glass_hits"] += 1
                return self._glass_cache[gkey]
            out = gen_glass_interior_pbr(glass_style, qhex, size=size, seed=0)
            self._glass_cache[gkey] = out
            return out
        return gen_glass_interior_pbr(glass_style, tint_hex, size=size, seed=seed)

    def auto_wall_mat_id(self, mspec: Any) -> str:
        mid = getattr(mspec, "wall_mat_id", "auto")
        if mid and mid != "auto" and mid in self.catalog_map:
            return mid
        return {
            "brick": "mat_brick_red", "stone_blocks": "mat_stone_limestone",
            "ribbed_concrete": "mat_concrete_ribbed", "metal_panel": "mat_metal_panel",
            "concrete": "mat_concrete_smooth",
        }.get(mspec.wall_pattern, "mat_concrete_smooth")

    def auto_roof_mat_id(self, roof_mat_id: str, roof_hex: str) -> str:
        if roof_mat_id and roof_mat_id != "auto" and roof_mat_id in self.catalog_map:
            return roof_mat_id
        rgb = hex_to_rgb01(roof_hex)
        return "mat_roof_terracotta" if rgb[0] > rgb[2] + 0.14 else "mat_roof_slate"

    def build_building_mat_bundle(self, grammar: Any, seed: int = 42, glass_alpha: float = 1.0) -> Dict[str, Any]:
        mspec = grammar.material_spec
        btype = getattr(grammar, "building_type", "public")
        w_id = self.auto_wall_mat_id(mspec)
        weath = float(getattr(mspec, "weathering_strength", 0.25))
        tstr = float(getattr(mspec, "tint_strength", 0.38))

        main_mat, main_uv, main_src = self.resolve_pbr_material(
            w_id, base_hex=mspec.base_color_hex, sec_hex=mspec.secondary_color_hex,
            pattern_scale=mspec.pattern_scale, mottle=mspec.mottle_strength,
            weathering=weath, metallic=mspec.metallic, roughness=mspec.roughness_base,
            tint_strength=tstr, size=512, seed=seed, cap_metal=True,
        )

        p_id = getattr(mspec, "podium_mat_id", "auto")
        p_hex = getattr(mspec, "podium_color_hex", "")
        if p_id == "auto":
            if btype == "public" and w_id == "mat_metal_panel" and len(grammar.tiers) >= 2:
                p_id = "mat_granite_base"
                p_hex = p_hex or darken_hex(mspec.base_color_hex, 0.72)
            else:
                p_id = w_id
        if p_id == w_id and not p_hex:
            podium_mat, podium_uv = main_mat, main_uv
        else:
            p_use_hex = p_hex or darken_hex(mspec.base_color_hex, 0.82)
            podium_mat, podium_uv, _ = self.resolve_pbr_material(
                p_id, base_hex=p_use_hex, sec_hex=darken_hex(p_use_hex, 0.78),
                pattern_scale=mspec.pattern_scale, mottle=min(0.45, mspec.mottle_strength + 0.05),
                weathering=min(0.60, weath + 0.08), metallic=min(0.15, mspec.metallic),
                roughness=max(0.55, mspec.roughness_base), tint_strength=tstr, size=512, seed=seed + 3, cap_metal=True,
            )

        a_id = getattr(mspec, "accent_mat_id", "auto")
        if a_id == "auto" or a_id not in self.catalog_map:
            a_id = "mat_stone_trim" if w_id in ("mat_brick_red", "mat_stone_limestone") else "mat_metal_brushed"
        accent_mat, accent_uv, _ = self.resolve_pbr_material(
            a_id, base_hex=mspec.accent_color_hex, sec_hex=darken_hex(mspec.accent_color_hex, 0.78),
            pattern_scale=1.0, mottle=0.14, weathering=weath * 0.5,
            metallic=min(0.55, mspec.metallic + 0.18), roughness=max(0.28, mspec.roughness_base - 0.15),
            tint_strength=0.45, size=256, seed=seed + 7, cap_metal=False,
        )

        g_style = getattr(mspec, "glass_style", "office_blinds")
        if btype == "residential" and g_style == "office_blinds":
            g_style = "warm_curtain"
        g_alb, g_mr = self.resolve_glass_pbr(g_style, mspec.glass_tint_hex, size=256, seed=seed + 11)
        ga = max(0.05, min(1.0, float(glass_alpha)))
        if ga < 0.99:
            g_alb_rgba = g_alb.convert("RGBA")
            alpha_arr = np.full((g_alb_rgba.height, g_alb_rgba.width), int(round(ga * 255)), dtype=np.uint8)
            g_alb_rgba.putalpha(Image.fromarray(alpha_arr))
            glass_mat = trimesh.visual.material.PBRMaterial(
                baseColorFactor=[1.0, 1.0, 1.0, ga], baseColorTexture=g_alb_rgba,
                metallicRoughnessTexture=g_mr, metallicFactor=1.0, roughnessFactor=1.0,
                alphaMode="BLEND", doubleSided=True,
            )
        else:
            glass_mat = trimesh.visual.material.PBRMaterial(
                baseColorFactor=[1.0, 1.0, 1.0, 1.0], baseColorTexture=g_alb,
                metallicRoughnessTexture=g_mr, metallicFactor=1.0, roughnessFactor=1.0,
            )

        conc_mat, conc_uv, _ = self.resolve_pbr_material("mat_concrete_smooth", base_hex="#CBC8C2", sec_hex="#A8A49E", mottle=0.22, weathering=0.22, roughness=0.82, metallic=0.02, size=256, seed=101)
        steel_mat, steel_uv, _ = self.resolve_pbr_material("mat_metal_brushed", base_hex="#8E949C", sec_hex="#686E76", mottle=0.12, weathering=0.10, roughness=0.38, metallic=0.50, size=256, seed=102, cap_metal=False)
        dark_mat, dark_uv, _ = self.resolve_pbr_material("mat_metal_brushed", base_hex="#3A3E46", sec_hex="#262A30", mottle=0.10, weathering=0.10, roughness=0.36, metallic=0.48, size=256, seed=103, cap_metal=False)
        wood_mat, wood_uv, _ = self.resolve_pbr_material("mat_wood_deck", base_hex="#9E7048", sec_hex="#6A4628", mottle=0.20, weathering=0.16, roughness=0.72, metallic=0.02, size=256, seed=104)
        use_wood_door = w_id in ("mat_brick_red", "mat_stone_limestone", "mat_terracotta_panel") or btype == "residential"
        if use_wood_door:
            door_mat, door_uv, _ = self.resolve_pbr_material(
                "mat_door_wood", base_hex="#6E4126", sec_hex="#472714",
                mottle=0.16, weathering=0.12, roughness=0.46, metallic=0.06,
                size=512, seed=seed + 19, cap_metal=False,
            )
        else:
            door_mat, door_uv, _ = self.resolve_pbr_material(
                "mat_door_metal", base_hex="#2F3640", sec_hex="#1E232A",
                mottle=0.10, weathering=0.08, roughness=0.34, metallic=0.58,
                size=256, seed=seed + 19, cap_metal=False,
            )

        return {
            "wall": (main_mat, main_uv), "podium": (podium_mat, podium_uv),
            "accent": (accent_mat, accent_uv), "glass": (glass_mat, 3.2),
            "concrete": (conc_mat, conc_uv), "steel": (steel_mat, steel_uv),
            "metal_dark": (dark_mat, dark_uv), "wood": (wood_mat, wood_uv),
            "door": (door_mat, door_uv),
            "meta": {"wall_mat_id": w_id, "podium_mat_id": p_id, "accent_mat_id": a_id, "glass_style": g_style, "door_mat_id": "mat_door_wood" if use_wood_door else "mat_door_metal", "source": main_src},
        }

    @staticmethod
    def match_semantic_material(rgba: Any, mat_bundle: Optional[Dict[str, Any]]) -> Tuple[Any, float]:
        if isinstance(rgba, trimesh.visual.material.Material):
            return rgba, 2.2
        if not mat_bundle or rgba is None:
            return None, 2.0
        rgb = np.array(rgba[:3], dtype=np.float32)
        if np.linalg.norm(rgb - np.array([0.80, 0.79, 0.76])) < 0.10:
            return mat_bundle["concrete"]
        if np.linalg.norm(rgb - np.array([0.56, 0.59, 0.63])) < 0.12:
            return mat_bundle["steel"]
        if np.linalg.norm(rgb - np.array([0.22, 0.24, 0.28])) < 0.08:
            return mat_bundle["metal_dark"]
        if np.linalg.norm(rgb - np.array([0.60, 0.42, 0.25])) < 0.10:
            return mat_bundle["wood"]
        return None, 2.0