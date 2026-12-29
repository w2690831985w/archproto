from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Tuple

import numpy as np
import trimesh
from pydantic import BaseModel, Field, field_validator
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from archproto.assets.sdk import SafeArchModuleSDK, render_two_view_preview


class ParametricModuleRecipe(BaseModel):
    """Level-3 5 大高精度参数化母版工坊配方。"""

    module_id: str = Field(description="小写英文下划线ID")
    template: Literal[
        "gothic_pointed_arch",
        "cyber_x_exoskeleton",
        "chinese_lattice_bay",
        "louvered_sunshade_bay",
        "chinese_upturned_eave",
    ]
    width: float = Field(ge=1.2, le=4.0)
    height: float = Field(ge=0.7, le=4.8)
    feature_intensity: float = Field(ge=0.3, le=1.5)
    overhang_depth: float = Field(ge=0.25, le=1.4)
    sub_divisions: int = Field(ge=2, le=6)
    style_tags: List[str] = Field(min_length=1, max_length=4)

    @field_validator("module_id", mode="before")
    @classmethod
    def c_id(cls, v: Any) -> str:
        return re.sub(r"[^a-z0-9_]", "_", str(v).lower().strip())[:36]

    @field_validator("width", mode="before")
    @classmethod
    def c_w(cls, v: Any) -> float:
        return max(1.2, min(4.0, float(v)))

    @field_validator("height", mode="before")
    @classmethod
    def c_h(cls, v: Any) -> float:
        return max(0.7, min(4.8, float(v)))

    @field_validator("feature_intensity", mode="before")
    @classmethod
    def c_fi(cls, v: Any) -> float:
        return max(0.3, min(1.5, float(v)))

    @field_validator("overhang_depth", mode="before")
    @classmethod
    def c_od(cls, v: Any) -> float:
        return max(0.25, min(1.4, float(v)))

    @field_validator("sub_divisions", mode="before")
    @classmethod
    def c_sd(cls, v: Any) -> int:
        return int(max(2, min(6, float(v))))


class AssetLibrary:
    """无全局可变状态的 3D 建筑构件资产库（支持 25 基础构件 + Level-3 动态扩库）。"""

    def __init__(self, assets_dir: Path, staging_dir: Path) -> None:
        self.assets_dir = Path(assets_dir)
        self.staging_dir = Path(staging_dir)
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.catalog_path = self.assets_dir / "catalog.json"
        self.catalog: List[Dict[str, Any]] = []
        self.catalog_map: Dict[str, Dict[str, Any]] = {}

    def _save_sdk_mod(self, name: str, fn: Callable[[SafeArchModuleSDK], None], force: bool = False) -> None:
        out_p = self.assets_dir / f"{name}.glb"
        if out_p.exists() and not force:
            return
        sdk = SafeArchModuleSDK()
        fn(sdk)
        sdk.to_scene().export(out_p)

    def init_or_sync(self, force_rebuild: bool = False) -> None:
        existing: List[Dict[str, Any]] = []
        if self.catalog_path.exists() and not force_rebuild:
            existing = json.loads(self.catalog_path.read_text(encoding="utf-8"))

        # 1-11: 开间构件
        def _b_glass_wide(s: SafeArchModuleSDK) -> None:
            w, h = 3.2, 3.8
            s.add_box("primary", [w, 0.34, 0.62], [0, 0.02, 0.31])
            s.add_box("accent", [0.14, 0.42, h], [-w / 2 + 0.07, -0.06, h / 2])
            s.add_box("accent", [0.14, 0.42, h], [w / 2 - 0.07, -0.06, h / 2])
            s.add_box("accent", [w - 0.28, 0.18, 0.08], [0, -0.04, 1.9])
            s.add_box("glass", [w - 0.28, 0.06, h - 0.62], [0, 0.12, 0.62 + (h - 0.62) / 2])

        def _b_pano(s: SafeArchModuleSDK) -> None:
            w, h = 3.8, 3.6
            s.add_box("primary", [w, 0.34, 0.58], [0, 0.02, 0.29])
            s.add_box("primary", [w, 0.34, 0.36], [0, 0.02, h - 0.18])
            s.add_box("accent", [0.16, 0.44, h], [-w / 2 + 0.08, -0.06, h / 2])
            s.add_box("accent", [0.16, 0.44, h], [w / 2 - 0.08, -0.06, h / 2])
            s.add_box("accent", [w - 0.32, 0.36, 0.10], [0, -0.08, 0.58])
            s.add_box("glass", [w - 0.32, 0.06, h - 0.94], [0, 0.12, 0.58 + (h - 0.94) / 2])

        def _b_sunshade_pub(s: SafeArchModuleSDK) -> None:
            w, h = 3.2, 3.8
            s.add_box("primary", [w, 0.34, 0.92], [0, 0.02, 0.46])
            s.add_box("primary", [w, 0.34, 0.34], [0, 0.02, h - 0.17])
            s.add_box("accent", [0.16, 0.44, h], [-w / 2 + 0.08, -0.06, h / 2])
            s.add_box("accent", [0.16, 0.44, h], [w / 2 - 0.08, -0.06, h / 2])
            s.add_box("glass", [w - 0.32, 0.06, h - 1.26], [0, 0.12, 0.92 + (h - 1.26) / 2])
            s.add_box("accent", [w - 0.20, 0.52, 0.08], [0, -0.26, h - 0.28], rot_deg_xyz=(12, 0, 0))
            s.add_box("accent", [w - 0.20, 0.42, 0.06], [0, -0.22, h - 0.68], rot_deg_xyz=(15, 0, 0))

        def _b_brick_wide(s: SafeArchModuleSDK) -> None:
            w, h = 3.2, 3.3
            s.add_box("primary", [w, 0.36, 0.80], [0, 0, 0.40])
            s.add_box("primary", [w, 0.36, 0.50], [0, 0, h - 0.25])
            s.add_box("primary", [0.42, 0.36, h - 1.30], [-w / 2 + 0.21, 0, 0.80 + (h - 1.30) / 2])
            s.add_box("primary", [0.42, 0.36, h - 1.30], [w / 2 - 0.21, 0, 0.80 + (h - 1.30) / 2])
            s.add_box("accent", [w - 0.64, 0.50, 0.14], [0, -0.10, 0.79])
            s.add_box("accent", [w - 0.60, 0.48, 0.16], [0, -0.08, h - 0.48])
            s.add_box("accent", [w - 0.84, 0.14, 0.08], [0, 0.06, 0.80 + (h - 1.30) * 0.68])
            s.add_box("glass", [w - 0.84, 0.06, h - 1.30], [0, 0.12, 0.80 + (h - 1.30) / 2])

        def _b_balc(s: SafeArchModuleSDK, guard_h: float) -> None:
            w, h = 3.4, 3.2
            slab_t = 0.22
            deck_d = 0.96
            y_front = -0.90
            y_wall = -0.08
            side_len = abs(y_front - y_wall)
            y_side_mid = 0.5 * (y_front + y_wall)
            curb_h = 0.08
            rail_t = 0.06
            gl_h = max(0.65, guard_h - curb_h - rail_t * 0.5)
            gl_z = slab_t + curb_h + gl_h * 0.5
            rail_z = slab_t + guard_h - rail_t * 0.5

            # Back wall framing + recessed sliding balcony door glass with center mullion
            s.add_box("primary", [0.36, 0.32, h], [-w / 2 + 0.18, 0.08, h / 2])
            s.add_box("primary", [0.36, 0.32, h], [w / 2 - 0.18, 0.08, h / 2])
            s.add_box("primary", [w, 0.32, 0.42], [0, 0.08, h - 0.21])
            s.add_box("glass", [w - 0.72, 0.06, h - 0.42], [0, 0.12, (h - 0.42) / 2])
            s.add_box("metal_dark", [0.08, 0.10, h - 0.42], [0, 0.10, (h - 0.42) / 2])
            s.add_box("metal_dark", [w - 0.72, 0.10, 0.08], [0, 0.10, h - 0.46])
            s.add_box("metal_dark", [w - 0.72, 0.12, 0.06], [0, 0.10, slab_t + 0.03])

            # Cantilevered balcony floor slab (one per floor, never a full-height side wall)
            s.add_box("accent", [w, deck_d, slab_t], [0, -0.46, slab_t * 0.5])

            # Front curb, glass guardrail, and top handrail
            s.add_box("accent", [w, 0.08, curb_h], [0, y_front, slab_t + curb_h * 0.5])
            s.add_box("glass", [w - 0.14, 0.05, gl_h], [0, y_front, gl_z])
            s.add_box("accent", [w, 0.08, rail_t], [0, y_front, rail_z])

            # Symmetric left & right enclosed side guardrails (capped cleanly back to wall)
            for sgn in (-1.0, 1.0):
                sx = sgn * (w * 0.5 - 0.04)
                s.add_box("accent", [0.08, side_len, curb_h], [sx, y_side_mid, slab_t + curb_h * 0.5])
                s.add_box("glass", [0.05, side_len - 0.06, gl_h], [sx, y_side_mid, gl_z])
                s.add_box("accent", [0.08, side_len + 0.04, rail_t], [sx, y_side_mid, rail_z])
                # Corner front post and rear wall-return post
                s.add_box("metal_dark", [0.07, 0.07, guard_h], [sx, y_front, slab_t + guard_h * 0.5])
                s.add_box("metal_dark", [0.07, 0.07, guard_h], [sx, y_wall, slab_t + guard_h * 0.5])

        def _b_side_wide(s: SafeArchModuleSDK) -> None:
            w, h = 3.2, 3.6
            s.add_box("primary", [w, 0.36, 0.72], [0, 0, 0.36])
            s.add_box("primary", [w, 0.36, 0.52], [0, 0, h - 0.26])
            s.add_box("primary", [0.72, 0.36, h - 1.24], [-w / 2 + 0.36, 0, 0.72 + (h - 1.24) / 2])
            s.add_box("primary", [0.72, 0.36, h - 1.24], [w / 2 - 0.36, 0, 0.72 + (h - 1.24) / 2])
            s.add_box("accent", [0.14, 0.52, h], [-w / 2 + 0.12, -0.10, h / 2])
            s.add_box("accent", [0.14, 0.52, h], [w / 2 - 0.12, -0.10, h / 2])
            s.add_box("glass", [w - 1.44, 0.06, h - 1.24], [0, 0.14, 0.72 + (h - 1.24) / 2])

        def _b_res_std(s: SafeArchModuleSDK) -> None:
            w, h = 3.2, 3.2
            sill_h, head_h, win_w = 0.92, 0.52, 1.80
            win_h, pier_w = h - sill_h - head_h, (w - 1.80) * 0.5
            s.add_box("primary", [w, 0.36, sill_h], [0, 0, sill_h / 2])
            s.add_box("primary", [w, 0.36, head_h], [0, 0, h - head_h / 2])
            s.add_box("primary", [pier_w, 0.36, win_h], [-w / 2 + pier_w / 2, 0, sill_h + win_h / 2])
            s.add_box("primary", [pier_w, 0.36, win_h], [w / 2 - pier_w / 2, 0, sill_h + win_h / 2])
            s.add_box("accent", [win_w + 0.24, 0.48, 0.12], [0, -0.08, sill_h - 0.02])
            s.add_box("accent", [win_w + 0.24, 0.46, 0.14], [0, -0.07, h - head_h + 0.04])
            s.add_box("accent", [0.07, 0.12, win_h], [0, 0.08, sill_h + win_h / 2])
            s.add_box("glass", [win_w, 0.06, win_h], [0, 0.12, sill_h + win_h / 2])

        def _b_narrow(s: SafeArchModuleSDK) -> None:
            w, h = 3.0, 3.6
            s.add_box("primary", [w, 0.36, 0.78], [0, 0, 0.39])
            s.add_box("primary", [w, 0.36, 0.54], [0, 0, h - 0.27])
            s.add_box("primary", [1.05, 0.36, h - 1.32], [-w / 2 + 0.525, 0, 0.78 + (h - 1.32) / 2])
            s.add_box("primary", [1.05, 0.36, h - 1.32], [w / 2 - 0.525, 0, 0.78 + (h - 1.32) / 2])
            s.add_box("accent", [0.14, 0.52, h], [-w / 2 + 0.35, -0.08, h / 2])
            s.add_box("accent", [0.14, 0.52, h], [w / 2 - 0.35, -0.08, h / 2])
            s.add_box("accent", [0.98, 0.46, 0.12], [0, -0.08, 0.77])
            s.add_box("glass", [0.90, 0.06, h - 1.32], [0, 0.14, 0.78 + (h - 1.32) / 2])

        def _b_north_compact(s: SafeArchModuleSDK) -> None:
            w, h = 3.0, 3.2
            sill_h, head_h, win_w = 0.95, 0.65, 1.32
            win_h, pier_w = h - sill_h - head_h, (w - 1.32) * 0.5
            s.add_box("primary", [w, 0.38, sill_h], [0, 0, sill_h / 2])
            s.add_box("primary", [w, 0.38, head_h], [0, 0, h - head_h / 2])
            s.add_box("primary", [pier_w, 0.38, win_h], [-w / 2 + pier_w / 2, 0, sill_h + win_h / 2])
            s.add_box("primary", [pier_w, 0.38, win_h], [w / 2 - pier_w / 2, 0, sill_h + win_h / 2])
            s.add_box("accent", [win_w + 0.20, 0.48, 0.12], [0, -0.08, sill_h - 0.02])
            s.add_box("accent", [win_w + 0.20, 0.46, 0.12], [0, -0.07, h - head_h + 0.04])
            s.add_box("glass", [win_w, 0.06, win_h], [0, 0.14, sill_h + win_h / 2])

        def _b_refuge_louver(s: SafeArchModuleSDK) -> None:
            w, h = 3.2, 4.2
            s.add_box("primary", [w, 0.36, 1.15], [0, 0.02, 0.575])
            s.add_box("primary", [w, 0.36, 0.45], [0, 0.02, h - 0.225])
            s.add_box("accent", [0.36, 0.56, h], [-w / 2 + 0.18, -0.08, h / 2])
            s.add_box("accent", [0.36, 0.56, h], [w / 2 - 0.18, -0.08, h / 2])
            s.add_box("accent", [w - 0.72, 0.10, h - 1.60], [0, 0.22, 1.15 + (h - 1.60) / 2])
            for i in range(9):
                bz = 1.32 + (h - 1.92) * (i / 8.0)
                s.add_box("accent", [w - 0.72, 0.34, 0.06], [0, -0.04, bz], rot_deg_xyz=(28, 0, 0))

        # 12-25: 门/底层/线条/屋顶边
        def _d_grand(s: SafeArchModuleSDK) -> None:
            w, h = 4.5, 5.0
            open_w = w - 1.0
            transom_z = 2.72
            # Outer jambs & overhanging canopy with dark fascia
            s.add_box("accent", [0.50, 0.65, h], [-w / 2 + 0.25, -0.10, h / 2])
            s.add_box("accent", [0.50, 0.65, h], [w / 2 - 0.25, -0.10, h / 2])
            s.add_box("accent", [w + 0.6, 2.20, 0.28], [0, -1.05, h - 0.65])
            s.add_box("metal_dark", [w + 0.64, 2.24, 0.08], [0, -1.05, h - 0.80])
            # Perimeter dark door frame & transom bar
            s.add_box("metal_dark", [0.12, 0.22, h - 0.80], [-open_w / 2 + 0.06, 0.04, (h - 0.80) / 2])
            s.add_box("metal_dark", [0.12, 0.22, h - 0.80], [open_w / 2 - 0.06, 0.04, (h - 0.80) / 2])
            s.add_box("metal_dark", [open_w, 0.24, 0.14], [0, 0.04, transom_z])
            # Lower glazed double lobby doors + side lights
            leaf_w = 1.02
            for sgn in (-1.0, 1.0):
                lx = sgn * (leaf_w * 0.5 + 0.025)
                # Outer stile, center stile, top rail, bottom kickplate
                s.add_box("door", [0.11, 0.10, transom_z - 0.08], [lx + sgn * (leaf_w * 0.5 - 0.055), 0.04, (transom_z - 0.08) * 0.5])
                s.add_box("door", [0.10, 0.10, transom_z - 0.08], [lx - sgn * (leaf_w * 0.5 - 0.05), 0.04, (transom_z - 0.08) * 0.5])
                s.add_box("door", [leaf_w, 0.10, 0.12], [lx, 0.04, transom_z - 0.14])
                s.add_box("metal_dark", [leaf_w, 0.12, 0.30], [lx, 0.03, 0.15])
                # Vertical pull handle & horizontal push bar
                hx = sgn * 0.14
                s.add_box("metal_dark", [0.045, 0.06, 0.62], [hx, -0.05, 1.18])
                s.add_box("metal_dark", [leaf_w - 0.22, 0.04, 0.045], [lx, -0.03, 1.00])
            # Full opening glass behind door stiles/rails + upper transom window
            s.add_box("glass", [open_w - 0.16, 0.06, h - 0.85], [0, 0.09, (h - 0.85) / 2])
            s.add_box("metal_dark", [0.08, 0.12, h - 0.80 - transom_z], [-0.95, 0.06, transom_z + (h - 0.80 - transom_z) * 0.5])
            s.add_box("metal_dark", [0.08, 0.12, h - 0.80 - transom_z], [0.95, 0.06, transom_z + (h - 0.80 - transom_z) * 0.5])

        def _d_arch(s: SafeArchModuleSDK) -> None:
            w, h = 3.8, 4.4
            open_w = w - 1.30
            leaf_h = 2.75
            leaf_gap = 0.04
            leaf_w = (open_w - 0.18 - leaf_gap) * 0.5
            # Classic masonry/brick surround pilasters & projecting lintel cornice
            s.add_box("primary", [0.65, 0.62, h], [-w / 2 + 0.325, -0.12, h / 2])
            s.add_box("primary", [0.65, 0.62, h], [w / 2 - 0.325, -0.12, h / 2])
            s.add_box("primary", [w + 0.4, 1.30, 0.42], [0, -0.58, h - 0.28])
            s.add_box("accent", [0.76, 0.72, 0.22], [-w / 2 + 0.325, -0.15, 0.11])
            s.add_box("accent", [0.76, 0.72, 0.22], [w / 2 - 0.325, -0.15, 0.11])
            s.add_box("accent", [w + 0.52, 1.40, 0.12], [0, -0.62, h - 0.52])
            # Dark recessed door frame & transom bar
            s.add_box("metal_dark", [0.09, 0.24, h - 0.55], [-open_w / 2 + 0.045, 0.03, (h - 0.55) / 2])
            s.add_box("metal_dark", [0.09, 0.24, h - 0.55], [open_w / 2 - 0.045, 0.03, (h - 0.55) / 2])
            s.add_box("metal_dark", [open_w, 0.26, 0.12], [0, 0.03, leaf_h + 0.04])
            # True double-leaf wooden panel door with stiles, kickplate & handles
            for sgn in (-1.0, 1.0):
                lx = sgn * (leaf_gap * 0.5 + leaf_w * 0.5)
                s.add_box("door", [leaf_w, 0.10, leaf_h], [lx, 0.06, leaf_h * 0.5])
                # Raised vertical frame strips (stiles) & horizontal mid-rail
                s.add_box("metal_dark", [0.06, 0.13, leaf_h], [lx - sgn * (leaf_w * 0.5 - 0.03), 0.04, leaf_h * 0.5])
                s.add_box("metal_dark", [leaf_w, 0.13, 0.26], [lx, 0.04, 0.13])
                # Subtle small glass vision window near upper half of each leaf
                s.add_box("glass", [leaf_w * 0.56, 0.04, 0.72], [lx, 0.00, 1.92])
                # Vertical door handle
                hx = sgn * (leaf_gap * 0.5 + 0.12)
                s.add_box("metal_dark", [0.045, 0.07, 0.42], [hx, -0.02, 1.08])
            # Upper glazed transom window with center mullion
            tr_h = max(0.70, (h - 0.55) - (leaf_h + 0.10))
            tr_z = leaf_h + 0.10 + tr_h * 0.5
            s.add_box("glass", [open_w - 0.18, 0.06, tr_h], [0, 0.09, tr_z])
            s.add_box("metal_dark", [0.07, 0.12, tr_h], [0, 0.06, tr_z])
            s.add_box("metal_dark", [0.07, 0.12, tr_h], [-open_w * 0.24, 0.06, tr_z])
            s.add_box("metal_dark", [0.07, 0.12, tr_h], [open_w * 0.24, 0.06, tr_z])

        def _d_terr(s: SafeArchModuleSDK) -> None:
            w, h = 3.2, 3.4
            open_w = w - 0.70
            open_h = h - 0.45
            s.add_box("primary", [0.35, 0.36, h], [-w / 2 + 0.175, 0, h / 2])
            s.add_box("primary", [0.35, 0.36, h], [w / 2 - 0.175, 0, h / 2])
            s.add_box("primary", [w, 0.65, 0.45], [0, -0.15, h - 0.225])
            s.add_box("metal_dark", [0.08, 0.16, open_h], [-open_w / 2 + 0.04, 0.05, open_h / 2])
            s.add_box("metal_dark", [0.08, 0.16, open_h], [open_w / 2 - 0.04, 0.05, open_h / 2])
            s.add_box("metal_dark", [open_w, 0.16, 0.08], [0, 0.05, open_h - 0.04])
            s.add_box("metal_dark", [open_w, 0.18, 0.06], [0, 0.05, 0.03])
            s.add_box("metal_dark", [0.09, 0.16, open_h], [0, 0.05, open_h / 2])
            s.add_box("metal_dark", [0.04, 0.06, 0.36], [-0.12, -0.02, 1.05])
            s.add_box("metal_dark", [0.04, 0.06, 0.36], [0.12, -0.02, 1.05])
            s.add_box("glass", [open_w - 0.12, 0.06, open_h - 0.10], [0, 0.10, open_h / 2])

        def _g_lob(s: SafeArchModuleSDK) -> None:
            w, h = 3.0, 4.8
            s.add_box("accent", [0.34, 0.48, h], [-w / 2 + 0.17, -0.06, h / 2])
            s.add_box("accent", [0.34, 0.48, h], [w / 2 - 0.17, -0.06, h / 2])
            s.add_box("primary", [w, 0.60, 0.50], [0, -0.12, h - 0.25])
            s.add_box("glass", [w - 0.68, 0.06, h - 0.5], [0, 0.12, (h - 0.5) / 2])

        def _g_shop(s: SafeArchModuleSDK) -> None:
            w, h = 2.8, 4.2
            s.add_box("primary", [0.44, 0.42, h], [-w / 2 + 0.22, 0, h / 2])
            s.add_box("primary", [0.44, 0.42, h], [w / 2 - 0.22, 0, h / 2])
            s.add_box("accent", [w, 0.90, 0.32], [0, -0.38, h - 0.72])
            s.add_box("glass", [w - 0.88, 0.06, h - 0.8], [0, 0.10, (h - 0.8) / 2])

        def _p_col(s: SafeArchModuleSDK) -> None:
            s.add_box("primary", [0.46, 0.52, 1.0], [0, -0.18, 0.5])
            s.add_box("accent", [0.58, 0.62, 0.12], [0, -0.22, 0.06])
            s.add_box("accent", [0.58, 0.62, 0.14], [0, -0.22, 0.93])

        def _b_corn(s: SafeArchModuleSDK) -> None:
            s.add_box("primary", [1.0, 0.82, 0.36], [0, -0.28, 0.0])
            s.add_box("accent", [1.0, 0.60, 0.18], [0, -0.18, -0.24])

        def _r_mod(s: SafeArchModuleSDK) -> None:
            s.add_box("accent", [1.0, 0.42, 1.14], [0, -0.04, 0.57])
            s.add_box("accent", [1.0, 0.48, 0.06], [0, -0.04, 1.17])

        def _r_clas(s: SafeArchModuleSDK) -> None:
            s.add_box("primary", [1.0, 0.78, 0.35], [0, -0.22, 0.175])
            s.add_box("primary", [1.0, 0.40, 0.72], [0, -0.04, 0.35 + 0.36])
            s.add_box("accent", [1.0, 0.48, 0.08], [0, -0.04, 1.11])

        builders: Dict[str, Callable[[SafeArchModuleSDK], None]] = {
            "bay_modern_glass_01": _b_glass_wide,
            "bay_panoramic_wide_01": _b_pano,
            "bay_sunshade_public_01": _b_sunshade_pub,
            "bay_brick_classic_01": _b_brick_wide,
            "bay_minimal_balcony_01": lambda s: _b_balc(s, 1.08),
            "bay_minimal_balcony_high_01": lambda s: _b_balc(s, 1.15),
            "bay_ribbed_side_wall_01": _b_side_wide,
            "bay_residential_std_01": _b_res_std,
            "bay_narrow_ribbed_01": _b_narrow,
            "bay_north_compact_01": _b_north_compact,
            "bay_refuge_louver_01": _b_refuge_louver,
            "door_grand_canopy_01": _d_grand,
            "door_classic_arch_01": _d_arch,
            "door_terrace_sliding_01": _d_terr,
            "ground_lobby_glass_01": _g_lob,
            "ground_brick_shop_01": _g_shop,
            "pilaster_metal_fin_01": lambda s: s.add_box("accent", [0.18, 0.65, 1.0], [0, -0.25, 0.5]),
            "pilaster_stone_column_01": _p_col,
            "belt_ledge_modern_01": lambda s: s.add_box("accent", [1.0, 0.75, 0.26], [0, -0.26, 0.0]),
            "belt_cornice_classic_01": _b_corn,
            "corner_metal_dark_01": lambda s: s.add_box("accent", [0.54, 0.54, 1.0], [0, 0, 0.5]),
            "corner_stone_classic_01": lambda s: s.add_box("primary", [0.58, 0.58, 1.0], [0, 0, 0.5]),
            "wall_filler_solid_01": lambda s: s.add_box("primary", [1.0, 0.36, 1.0], [0, 0, 0.5]),
            "roof_parapet_modern_01": _r_mod,
            "roof_cornice_classic_01": _r_clas,
        }
        for name, fn in builders.items():
            self._save_sdk_mod(name, fn, force=force_rebuild)

        base_entries = [
            {"id": "bay_modern_glass_01", "role": "middle_bay", "width": 3.2, "height": 3.8, "window_ratio": 0.78, "sill_height": 0.62, "style": ["modern", "office", "tech"], "notes": "现代宽幅玻璃幕墙开间"},
            {"id": "bay_panoramic_wide_01", "role": "middle_bay", "width": 3.8, "height": 3.6, "window_ratio": 0.80, "sill_height": 0.58, "style": ["modern", "office", "commercial"], "notes": "超宽横向全景大窗开间"},
            {"id": "bay_sunshade_public_01", "role": "middle_bay", "width": 3.2, "height": 3.8, "window_ratio": 0.65, "sill_height": 0.92, "has_sunshade": True, "style": ["modern", "office", "public"], "notes": "公建合规外遮阳幕墙"},
            {"id": "bay_brick_classic_01", "role": "middle_bay", "width": 3.2, "height": 3.3, "window_ratio": 0.60, "sill_height": 0.80, "style": ["historic", "brick", "cultural"], "notes": "历史砖石宽阔大窗开间"},
            {"id": "bay_minimal_balcony_01", "role": "middle_bay", "width": 3.4, "height": 3.2, "window_ratio": 0.66, "sill_height": 0.22, "is_balcony": True, "guardrail_height": 1.08, "style": ["residential", "minimalist"], "notes": "住宅外挑阳台(<24m)"},
            {"id": "bay_minimal_balcony_high_01", "role": "middle_bay", "width": 3.4, "height": 3.2, "window_ratio": 0.66, "sill_height": 0.22, "is_balcony": True, "guardrail_height": 1.15, "style": ["residential", "highrise"], "notes": "高层住宅外挑阳台(>=24m)"},
            {"id": "bay_ribbed_side_wall_01", "role": "middle_bay", "width": 3.2, "height": 3.6, "window_ratio": 0.50, "sill_height": 0.72, "style": ["modern", "industrial", "side"], "notes": "带竖向遮阳棱均衡宽窗"},
            {"id": "bay_residential_std_01", "role": "middle_bay", "width": 3.2, "height": 3.2, "window_ratio": 0.38, "sill_height": 0.92, "style": ["residential", "classic", "modern"], "notes": "居住建筑节能标准窗"},
            {"id": "bay_narrow_ribbed_01", "role": "middle_bay", "width": 3.0, "height": 3.6, "window_ratio": 0.28, "sill_height": 0.78, "style": ["modern", "residential", "industrial", "accent"], "notes": "竖向棱条实墙+窄窗"},
            {"id": "bay_north_compact_01", "role": "middle_bay", "width": 3.0, "height": 3.2, "window_ratio": 0.22, "sill_height": 0.95, "style": ["residential", "cold", "north"], "notes": "严寒/寒冷北向保温小窗"},
            {"id": "bay_refuge_louver_01", "role": "refuge_bay", "width": 3.2, "height": 4.2, "window_ratio": 0.00, "sill_height": 1.15, "style": ["superhighrise", "refuge"], "notes": "超高层避难层通风百叶"},
            {"id": "door_grand_canopy_01", "role": "entrance", "width": 4.5, "height": 5.0, "style": ["modern", "office", "commercial"], "notes": "现代挑空大门+2.2m雨棚"},
            {"id": "door_classic_arch_01", "role": "entrance", "width": 3.8, "height": 4.4, "style": ["historic", "brick", "classic"], "notes": "复古石材门套大门"},
            {"id": "door_terrace_sliding_01", "role": "terrace_bay", "width": 3.2, "height": 3.4, "window_ratio": 0.72, "sill_height": 0.0, "style": ["universal", "terrace"], "notes": "楼上退台露台全景推拉门"},
            {"id": "ground_lobby_glass_01", "role": "ground_bay", "width": 3.0, "height": 4.8, "window_ratio": 0.78, "sill_height": 0.0, "style": ["modern", "office", "commercial"], "notes": "现代高挑空玻璃底层"},
            {"id": "ground_brick_shop_01", "role": "ground_bay", "width": 2.8, "height": 4.2, "window_ratio": 0.68, "sill_height": 0.0, "style": ["historic", "brick", "retail"], "notes": "复古红砖底商橱窗"},
            {"id": "pilaster_metal_fin_01", "role": "pilaster", "width": 0.18, "height": 1.0, "style": ["modern", "office", "tech"], "notes": "外凸金属竖向遮阳棱"},
            {"id": "pilaster_stone_column_01", "role": "pilaster", "width": 0.46, "height": 1.0, "style": ["historic", "classic", "brick"], "notes": "古典石材外凸壁柱"},
            {"id": "belt_ledge_modern_01", "role": "belt_course", "width": 1.0, "height": 0.26, "style": ["modern", "office", "minimalist"], "notes": "现代金属水平腰线"},
            {"id": "belt_cornice_classic_01", "role": "belt_course", "width": 1.0, "height": 0.36, "style": ["historic", "classic", "brick"], "notes": "古典石材双层挑檐腰线"},
            {"id": "corner_metal_dark_01", "role": "corner", "width": 0.54, "height": 1.0, "style": ["modern", "office"], "notes": "深色金属转角柱"},
            {"id": "corner_stone_classic_01", "role": "corner", "width": 0.58, "height": 1.0, "style": ["historic", "brick", "residential"], "notes": "古典石材转角柱"},
            {"id": "wall_filler_solid_01", "role": "filler", "width": 1.0, "height": 1.0, "window_ratio": 0.0, "sill_height": 1.0, "style": ["universal"], "notes": "实墙填充/2m防火实体墙"},
            {"id": "roof_parapet_modern_01", "role": "roof_edge", "width": 1.0, "height": 1.20, "style": ["modern", "office"], "notes": "现代平屋顶女儿墙(>=1.10m)"},
            {"id": "roof_cornice_classic_01", "role": "roof_edge", "width": 1.0, "height": 1.15, "style": ["historic", "classic"], "notes": "古典挑檐+石材女儿墙(>=1.10m)"},
        ]
        base_ids = {e["id"] for e in base_entries}
        custom_kept = [
            c for c in existing if c["id"] not in base_ids and (self.assets_dir / f"{c['id']}.glb").exists()
        ]
        for c in custom_kept:
            if c.get("role") in ("middle_bay", "ground_bay", "terrace_bay"):
                c.setdefault("window_ratio", 0.55)
                c.setdefault("sill_height", 0.65)

        self.catalog = base_entries + custom_kept
        self.catalog_map = {item["id"]: item for item in self.catalog}
        self.catalog_path.write_text(json.dumps(self.catalog, ensure_ascii=False, indent=2), encoding="utf-8")

    def build_parametric_module(self, spec: ParametricModuleRecipe) -> Tuple[SafeArchModuleSDK, Path]:
        sdk = SafeArchModuleSDK()
        W, H, k, depth, sub = spec.width, spec.height, spec.feature_intensity, spec.overhang_depth, spec.sub_divisions
        win_ratio, sill_h, has_sunshade = 0.0, 0.90, False

        if spec.template == "gothic_pointed_arch":
            hw, sill_z, spring_z = W * 0.34, H * 0.18, H * 0.56
            apex_z = min(H - 0.22, spring_z + (H * 0.34) * min(1.15, k))
            left = [(-hw * math.cos(t * math.pi / 2) ** 1.18, spring_z + (apex_z - spring_z) * math.sin(t * math.pi / 2) ** 0.82) for t in np.linspace(0, 1, 7)]
            arch_pts = [(-hw, sill_z)] + left + [(-x, z) for x, z in reversed(left[:-1])] + [(hw, sill_z)]
            wall_poly = Polygon([(-W / 2, 0), (W / 2, 0), (W / 2, H), (-W / 2, H)]).difference(Polygon(arch_pts))
            wall_m = trimesh.creation.extrude_polygon(orient(wall_poly, 1.0), height=0.40)
            wall_m.apply_translation([0, 0, -0.20])
            wall_m.apply_transform(np.array([[1, 0, 0, 0], [0, 0, -1, 0.0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float))
            sdk._register("primary", wall_m)
            sdk.add_box("glass", [hw * 2.08, 0.06, apex_z - sill_z + 0.1], [0, 0.12, (sill_z + apex_z) * 0.5])
            for i in range(1, sub):
                mx = -hw + (2 * hw) * (i / sub)
                sdk.add_box("accent", [0.08, 0.16, spring_z - sill_z + 0.35], [mx, 0.04, sill_z + (spring_z - sill_z + 0.35) * 0.5])
            sdk.add_box("accent", [0.22, 0.52, H], [-W / 2 + 0.11, -0.06, H / 2])
            sdk.add_box("accent", [0.22, 0.52, H], [W / 2 - 0.11, -0.06, H / 2])
            sdk.add_box("accent", [hw * 2.3, 0.54, 0.16], [0, -0.10, sill_z - 0.04])
            role, sill_h = "middle_bay", round(sill_z, 2)
            win_ratio = round(min(0.75, Polygon(arch_pts).area / max(W * H, 1e-3)), 2)

        elif spec.template == "cyber_x_exoskeleton":
            sdk.add_box("primary", [W, 0.28, 0.45], [0, 0.06, 0.225])
            sdk.add_box("primary", [W, 0.28, 0.35], [0, 0.06, H - 0.175])
            sdk.add_box("glass", [W - 0.16, 0.06, H - 0.80], [0, 0.14, 0.45 + (H - 0.80) / 2])
            diag_len = math.hypot(W - 0.25, H - 0.25)
            ang = math.degrees(math.atan2(W - 0.25, H - 0.25))
            thick, beam_d = 0.16 * k, min(0.55, depth)
            sdk.add_box("accent", [thick, beam_d, diag_len], [0, -beam_d * 0.35, H / 2], rot_deg_xyz=(0, ang, 0))
            sdk.add_box("accent", [thick, beam_d, diag_len], [0, -beam_d * 0.35, H / 2], rot_deg_xyz=(0, -ang, 0))
            sdk.add_box("accent", [thick * 2.2, beam_d + 0.08, thick * 2.2], [0, -beam_d * 0.38, H / 2])
            sdk.add_box("accent", [0.14, beam_d * 0.8, H], [-W / 2 + 0.07, -beam_d * 0.25, H / 2])
            sdk.add_box("accent", [0.14, beam_d * 0.8, H], [W / 2 - 0.07, -beam_d * 0.25, H / 2])
            role, sill_h = "middle_bay", 0.45
            win_ratio = round(min(0.78, ((W - 0.16) * (H - 0.80)) / max(W * H, 1e-3) * 0.88), 2)

        elif spec.template == "chinese_lattice_bay":
            sdk.add_box("primary", [W, 0.34, H * 0.30], [0, 0.02, H * 0.15])
            sdk.add_box("primary", [W, 0.34, H * 0.14], [0, 0.02, H * 0.93])
            sdk.add_box("accent", [0.24, 0.44, H], [-W / 2 + 0.12, -0.04, H / 2])
            sdk.add_box("accent", [0.24, 0.44, H], [W / 2 - 0.12, -0.04, H / 2])
            win_h, win_z0 = H * 0.56, H * 0.30
            sdk.add_box("glass", [W - 0.48, 0.06, win_h], [0, 0.10, win_z0 + win_h / 2])
            for i in range(1, sub):
                gx = -(W - 0.48) / 2 + (W - 0.48) * (i / sub)
                sdk.add_box("accent", [0.07, 0.16, win_h], [gx, 0.02, win_z0 + win_h / 2])
            sdk.add_box("accent", [W - 0.48, 0.16, 0.08], [0, 0.02, win_z0 + win_h * 0.35])
            sdk.add_box("accent", [W - 0.48, 0.16, 0.08], [0, 0.02, win_z0 + win_h * 0.72])
            sdk.add_box("accent", [W, min(0.75, depth), 0.14], [0, -min(0.75, depth) * 0.4, H * 0.86], rot_deg_xyz=(12, 0, 0))
            role, sill_h, has_sunshade = "middle_bay", round(win_z0, 2), True
            win_ratio = round(min(0.65, ((W - 0.48) * win_h) / max(W * H, 1e-3)), 2)

        elif spec.template == "louvered_sunshade_bay":
            sdk.add_box("primary", [W, 0.30, 0.55], [0, 0.04, 0.275])
            sdk.add_box("glass", [W - 0.24, 0.06, H - 0.55], [0, 0.12, 0.55 + (H - 0.55) / 2])
            sdk.add_box("accent", [0.14, 0.48, H], [-W / 2 + 0.07, -0.08, H / 2])
            sdk.add_box("accent", [0.14, 0.48, H], [W / 2 - 0.07, -0.08, H / 2])
            n_blades = sub + 2
            for i in range(n_blades):
                bz = 0.75 + (H - 1.0) * (i / max(1, n_blades - 1))
                sdk.add_box("accent", [W - 0.26, min(0.45, depth), 0.06], [0, -0.18, bz], rot_deg_xyz=(25 * k, 0, 0))
            role, sill_h, has_sunshade = "middle_bay", 0.55, True
            win_ratio = round(min(0.74, ((W - 0.24) * (H - 0.55)) / max(W * H, 1e-3)), 2)

        else:  # chinese_upturned_eave
            ov = max(0.85, min(1.4, depth))
            ys, t = np.linspace(0.18, -ov, 8), np.linspace(0, 1, 8)
            zs_top = H * (1 - t) ** 1.55 + (H * 0.55 * k) * (t ** 2.3) + 0.10 * (1 - t) * t
            poly_yz = [(float(y), float(z)) for y, z in zip(ys, zs_top)] + [
                (float(y), float(z)) for y, z in zip(reversed(ys), reversed(zs_top - 0.14))
            ]
            sdk.add_profile_yz("primary", poly_yz, W, center_x=0.0)
            sdk.add_box("accent", [W, 0.34, H * 0.36], [0, 0.0, H * 0.18])
            for i in range(sub):
                bx = -W / 2 + W * ((i + 0.5) / sub)
                sdk.add_box("accent", [0.14, ov * 0.72, 0.16], [bx, -ov * 0.32, H * 0.24])
                sdk.add_box("primary", [0.06, ov * 0.95, 0.08], [bx, -ov * 0.42, H * 0.48], rot_deg_xyz=(-12, 0, 0))
            role, sill_h = "roof_edge", 1.10

        sdk.to_scene().export(self.assets_dir / f"{spec.module_id}.glb")
        preview_png = render_two_view_preview(
            sdk, self.staging_dir / f"{spec.module_id}.png", title=f"{spec.module_id} [{spec.template}]"
        )
        entry = {
            "id": spec.module_id, "role": role, "width": round(W, 2), "height": round(H, 2),
            "window_ratio": win_ratio, "sill_height": sill_h, "has_sunshade": has_sunshade,
            "style": spec.style_tags, "notes": f"[参数化母版:{spec.template}]",
        }
        self.catalog = [c for c in self.catalog if c["id"] != spec.module_id] + [entry]
        self.catalog_map[spec.module_id] = entry
        self.catalog_path.write_text(json.dumps(self.catalog, ensure_ascii=False, indent=2), encoding="utf-8")
        return sdk, preview_png

    def get_glb_path(self, module_id: str) -> Path:
        return self.assets_dir / f"{module_id}.glb"

    def by_role(self, role: str) -> Tuple[str, ...]:
        return tuple(c["id"] for c in self.catalog if c["role"] == role)

    def bay_ids(self) -> Tuple[str, ...]:
        return tuple(c["id"] for c in self.catalog if c["role"] in ("middle_bay", "ground_bay", "terrace_bay"))