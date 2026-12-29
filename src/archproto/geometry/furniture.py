from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Sequence

import numpy as np
import trimesh


def choose_room_type(building_type: str, room_idx: int, side_name: str, total_rooms: int) -> str:
    """Assign a realistic room type matching the building's typology using floor-wide index."""
    bt = str(building_type or "public").lower()
    if bt == "residential":
        seq = ["living", "bedroom", "bathroom", "bedroom"]
        return seq[room_idx % len(seq)]
    if bt == "industrial":
        return "bathroom" if (total_rooms >= 2 and room_idx == total_rooms - 1) else "studio"
    # Public / office / cultural: work studios + restrooms (1 bathroom per floor if >= 3 rooms)
    if total_rooms >= 3 and room_idx == total_rooms - 1:
        return "bathroom"
    return "studio"


def make_furniture_materials() -> Dict[str, trimesh.visual.material.PBRMaterial]:
    return {
        "wood": trimesh.visual.material.PBRMaterial(
            baseColorFactor=[0.66, 0.48, 0.30, 1.0], metallicFactor=0.0, roughnessFactor=0.68
        ),
        "wood_dark": trimesh.visual.material.PBRMaterial(
            baseColorFactor=[0.36, 0.25, 0.16, 1.0], metallicFactor=0.0, roughnessFactor=0.62
        ),
        "fabric": trimesh.visual.material.PBRMaterial(
            baseColorFactor=[0.74, 0.78, 0.80, 1.0], metallicFactor=0.0, roughnessFactor=0.92
        ),
        "bed_sheet": trimesh.visual.material.PBRMaterial(
            baseColorFactor=[0.94, 0.92, 0.88, 1.0], metallicFactor=0.0, roughnessFactor=0.90
        ),
        "pillow": trimesh.visual.material.PBRMaterial(
            baseColorFactor=[0.86, 0.88, 0.92, 1.0], metallicFactor=0.0, roughnessFactor=0.90
        ),
        "ceramic": trimesh.visual.material.PBRMaterial(
            baseColorFactor=[0.95, 0.96, 0.97, 1.0], metallicFactor=0.05, roughnessFactor=0.18
        ),
        "metal": trimesh.visual.material.PBRMaterial(
            baseColorFactor=[0.28, 0.30, 0.34, 1.0], metallicFactor=0.65, roughnessFactor=0.35
        ),
        "ac_body": trimesh.visual.material.PBRMaterial(
            baseColorFactor=[0.96, 0.96, 0.98, 1.0], metallicFactor=0.08, roughnessFactor=0.25
        ),
        "ac_vent": trimesh.visual.material.PBRMaterial(
            baseColorFactor=[0.22, 0.24, 0.28, 1.0], metallicFactor=0.35, roughnessFactor=0.45
        ),
        "mirror": trimesh.visual.material.PBRMaterial(
            baseColorFactor=[0.78, 0.86, 0.92, 1.0], metallicFactor=0.85, roughnessFactor=0.08
        ),
    }


def _place_wall_ac(
    add_box: Callable,
    u_wall: float,
    v_mid: float,
    z_wall0: float,
    wall_h: float,
    facing_sign: float,
    origin: np.ndarray,
    yaw: float,
    mats: Dict[str, Any],
) -> None:
    """Place a wall-mounted split air conditioner unit (空调) high on a side partition wall."""
    ac_z = min(wall_h - 0.32, max(1.95, wall_h - 0.48))
    ac_d = 0.24
    ac_w = 0.92
    ac_h = 0.30
    u_c = u_wall + facing_sign * (ac_d * 0.5 + 0.08)
    add_box([ac_d, ac_w, ac_h], [u_c, v_mid, ac_z], origin, yaw, z_wall0, mats["ac_body"], tag="int_furn_ac")
    # Dark outlet louver strip
    add_box([0.04, ac_w - 0.10, 0.06], [u_c + facing_sign * (ac_d * 0.5), v_mid, ac_z - 0.09], origin, yaw, z_wall0, mats["ac_vent"], tag="int_furn_ac")


def populate_room_furniture(
    room_type: str,
    ru0: float,
    ru1: float,
    sv0: float,
    sv1: float,
    v_corr_wall: float,
    z_wall0: float,
    wall_h: float,
    origin: np.ndarray,
    yaw: float,
    add_box: Callable,
    mats: Dict[str, Any],
) -> Dict[str, int]:
    """Place clean, non-blocking furniture for one room (leaving entry doorway clear)."""
    counts = {"furniture_items": 0, "ac_units": 0}
    rw = ru1 - ru0
    rd = sv1 - sv0
    if rw < 1.5 or rd < 1.4:
        return counts

    u_mid = 0.5 * (ru0 + ru1)
    # Determine which V side is the BACK wall (opposite the corridor door wall)
    back_is_high_v = abs(sv1 - v_corr_wall) > abs(sv0 - v_corr_wall)
    v_back = sv1 - 0.18 if back_is_high_v else sv0 + 0.18
    in_v = -1.0 if back_is_high_v else 1.0  # vector pointing from back wall toward corridor

    # Always keep AC on side wall for living / bedroom / studio (NOT bathroom)
    if room_type in ("living", "bedroom", "studio"):
        ac_v = v_back + in_v * min(rd * 0.55, 1.35)
        _place_wall_ac(add_box, ru0, ac_v, z_wall0, wall_h, facing_sign=1.0, origin=origin, yaw=yaw, mats=mats)
        counts["ac_units"] += 1
        counts["furniture_items"] += 1

    if room_type == "living":
        # Sofa against back wall + coffee table + TV console along side wall
        sofa_w = min(2.2, max(1.4, rw - 0.9))
        sofa_d = 0.82
        vs = v_back + in_v * (sofa_d * 0.5)
        # Base seat + backrest + armrests
        add_box([sofa_w, sofa_d, 0.42], [u_mid, vs, 0.21], origin, yaw, z_wall0, mats["fabric"], tag="int_furn_living")
        add_box([sofa_w, 0.18, 0.42], [u_mid, v_back + in_v * 0.09, 0.62], origin, yaw, z_wall0, mats["fabric"], tag="int_furn_living")
        for sgn in (-1.0, 1.0):
            add_box([0.16, sofa_d, 0.58], [u_mid + sgn * (sofa_w * 0.5 - 0.08), vs, 0.29], origin, yaw, z_wall0, mats["fabric"], tag="int_furn_living")
        # Coffee table in front of sofa (only if room depth allows keeping doorway clear)
        if rd >= 2.8:
            tv = vs + in_v * 0.92
            add_box([min(1.15, sofa_w * 0.60), 0.60, 0.40], [u_mid, tv, 0.20], origin, yaw, z_wall0, mats["wood"], tag="int_furn_living")
            counts["furniture_items"] += 1
        # For deep living rooms (rd >= 4.2m), add dining table + 2 chairs so space isn't empty
        if rd >= 4.2 and rw >= 2.6:
            v_din = v_back + in_v * (rd * 0.68)
            add_box([1.25, 0.78, 0.06], [u_mid, v_din, 0.74], origin, yaw, z_wall0, mats["wood"], tag="int_furn_living")
            add_box([0.10, 0.10, 0.72], [u_mid - 0.50, v_din, 0.36], origin, yaw, z_wall0, mats["wood_dark"], tag="int_furn_living")
            add_box([0.10, 0.10, 0.72], [u_mid + 0.50, v_din, 0.36], origin, yaw, z_wall0, mats["wood_dark"], tag="int_furn_living")
            for sgn in (-1.0, 1.0):
                add_box([0.42, 0.42, 0.45], [u_mid + sgn * 0.80, v_din, 0.225], origin, yaw, z_wall0, mats["fabric"], tag="int_furn_living")
            counts["furniture_items"] += 3
        # Side TV console on right partition wall (+U)
        add_box([0.36, min(1.4, rd * 0.42), 0.46], [ru1 - 0.28, v_back + in_v * (rd * 0.45), 0.23], origin, yaw, z_wall0, mats["wood_dark"], tag="int_furn_living")
        counts["furniture_items"] += 2

    elif room_type == "bedroom":
        # Bed (frame + mattress + 2 pillows) + nightstand + wardrobe
        bed_w = min(1.75, max(1.15, rw - 1.1))
        bed_l = min(2.05, max(1.55, rd - 1.0))
        ub = ru0 + 0.30 + bed_w * 0.5
        vb = v_back + in_v * (bed_l * 0.5)
        add_box([bed_w, bed_l, 0.28], [ub, vb, 0.14], origin, yaw, z_wall0, mats["wood"], tag="int_furn_bedroom")
        add_box([bed_w - 0.08, bed_l - 0.08, 0.22], [ub, vb, 0.39], origin, yaw, z_wall0, mats["bed_sheet"], tag="int_furn_bedroom")
        # Headboard
        add_box([bed_w, 0.10, 0.92], [ub, v_back + in_v * 0.05, 0.46], origin, yaw, z_wall0, mats["wood_dark"], tag="int_furn_bedroom")
        # Pillows
        pw = (bed_w - 0.28) * 0.5
        pv = v_back + in_v * 0.32
        for sgn in (-1.0, 1.0):
            add_box([pw, 0.38, 0.12], [ub + sgn * (pw * 0.5 + 0.06), pv, 0.56], origin, yaw, z_wall0, mats["pillow"], tag="int_furn_bedroom")
        # Nightstand beside bed
        if ru1 - (ub + bed_w * 0.5) >= 0.55:
            add_box([0.46, 0.42, 0.48], [ub + bed_w * 0.5 + 0.30, v_back + in_v * 0.25, 0.24], origin, yaw, z_wall0, mats["wood"], tag="int_furn_bedroom")
            counts["furniture_items"] += 1
        # Wardrobe along right wall if wide enough
        if rw >= 2.8 and rd >= 2.4:
            ww, wd, wh = 0.56, min(1.55, rd * 0.45), min(2.10, wall_h - 0.35)
            add_box([ww, wd, wh], [ru1 - ww * 0.5 - 0.10, v_back + in_v * (rd * 0.45), wh * 0.5], origin, yaw, z_wall0, mats["wood_dark"], tag="int_furn_bedroom")
            counts["furniture_items"] += 1
        counts["furniture_items"] += 1

    elif room_type == "studio":
        # Work desk(s) + chair(s) + bookshelf/cabinet — multi-row when deep so big offices feel used!
        n_rows = 2 if rd >= 4.4 else 1
        desk_w = min(1.85, max(1.10, rw - 0.9))
        desk_d = 0.72
        for ri in range(n_rows):
            vd = v_back + in_v * (desk_d * 0.5 + 0.14 + ri * 1.85)
            if abs(vd - v_corr_wall) < 0.75:
                continue
            add_box([desk_w, desk_d, 0.06], [u_mid, vd, 0.74], origin, yaw, z_wall0, mats["wood"], tag="int_furn_studio")
            for sgn in (-1.0, 1.0):
                add_box([0.08, desk_d - 0.08, 0.72], [u_mid + sgn * (desk_w * 0.5 - 0.08), vd, 0.36], origin, yaw, z_wall0, mats["metal"], tag="int_furn_studio")
            vc = vd + in_v * 0.52
            add_box([0.48, 0.48, 0.06], [u_mid, vc, 0.45], origin, yaw, z_wall0, mats["metal"], tag="int_furn_studio")
            add_box([0.08, 0.08, 0.44], [u_mid, vc, 0.22], origin, yaw, z_wall0, mats["metal"], tag="int_furn_studio")
            add_box([0.46, 0.07, 0.44], [u_mid, vc + in_v * 0.22, 0.68], origin, yaw, z_wall0, mats["metal"], tag="int_furn_studio")
            counts["furniture_items"] += 2
        # Bookshelf / cabinet on right wall
        if rw >= 2.4:
            bw, bd, bh = 0.38, min(1.65, rd * 0.45), min(1.90, wall_h - 0.40)
            add_box([bw, bd, bh], [ru1 - bw * 0.5 - 0.10, v_back + in_v * (rd * 0.38), bh * 0.5], origin, yaw, z_wall0, mats["wood_dark"], tag="int_furn_studio")
            counts["furniture_items"] += 1

    elif room_type == "bathroom":
        # Toilet + vanity sink with mirror + low shower curb (NO AC in bathroom!)
        # Toilet against back wall, left side
        ut = ru0 + 0.52
        add_box([0.42, 0.22, 0.76], [ut, v_back + in_v * 0.14, 0.38], origin, yaw, z_wall0, mats["ceramic"], tag="int_furn_bath")
        add_box([0.40, 0.48, 0.40], [ut, v_back + in_v * 0.46, 0.20], origin, yaw, z_wall0, mats["ceramic"], tag="int_furn_bath")
        # Vanity sink + countertop + wall mirror on right side
        if rw >= 2.0:
            uv = ru1 - 0.60
            add_box([0.82, 0.48, 0.78], [uv, v_back + in_v * 0.26, 0.39], origin, yaw, z_wall0, mats["wood_dark"], tag="int_furn_bath")
            add_box([0.52, 0.34, 0.08], [uv, v_back + in_v * 0.26, 0.81], origin, yaw, z_wall0, mats["ceramic"], tag="int_furn_bath")
            add_box([0.72, 0.04, 0.76], [uv, v_back + in_v * 0.04, 1.38], origin, yaw, z_wall0, mats["mirror"], tag="int_furn_bath")
            counts["furniture_items"] += 1
        counts["furniture_items"] += 1

    return counts
