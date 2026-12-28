from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from archproto.config import ArchProtoConfig, detect_vram_profile
from archproto.district import ArchDistrictPipeline, generate_demo_district
from archproto.llm import OpenAICompatBackend


def _cmd_doctor(args: argparse.Namespace) -> int:
    cfg = ArchProtoConfig(llm_base_url=args.llm_url, vram_tier=args.vram_tier)
    hw = detect_vram_profile(args.vram_tier)
    backend = OpenAICompatBackend(base_url=cfg.llm_base_url, model=cfg.resolve_model_name())
    llm_ok = backend.is_available()
    gltfpack_ok = shutil.which("gltfpack") is not None

    print("=== ArchProto V6 Environment Doctor ===")
    print(f"  OS / GPU          : {hw.os_name} | {hw.gpu_name} ({hw.vram_gb} GB -> tier={hw.tier})")
    print(f"  Recommended Model : {hw.recommended_model} (fallback: {hw.fallback_model})")
    print(f"  Recommended Engine: {hw.recommended_backend} | concurrency={hw.max_concurrency}, ctx={hw.context_length}")
    print(f"  LLM Endpoint      : {cfg.llm_base_url} -> {'ONLINE' if llm_ok else 'OFFLINE (will fallback to HeuristicBackend)'}")
    print(f"  gltfpack (Lite++) : {'FOUND' if gltfpack_ok else 'NOT FOUND (optional, install meshoptimizer for extra 70% Lite compression)'}")
    return 0


def _cmd_init_demo(args: argparse.Namespace) -> int:
    info = generate_demo_district(Path(args.out), scale=args.scale)
    print(f"✅ Demo district generated ({info['building_count']} buildings):")
    print(f"   • district.yaml : {info['district_yaml']}")
    print(f"   • buildings.gpkg: {info['buildings_gpkg']}")
    print(f"   • style_zones   : {info['zones_shp']}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    pipe = ArchDistrictPipeline(ArchProtoConfig())
    _, cases, buckets, meta = pipe.stage0_parse_and_bucket(args.yaml_path)
    print(f"✅ Valid district script: {meta['project']}")
    print(f"   • Buildings: {len(cases)} | Prototype buckets: {len(buckets)} | CRS: {meta['working_crs']} | Origin: {meta['origin_offset_xy']}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = ArchProtoConfig(
        llm_base_url=args.llm_url,
        llm_model=args.model,
        vram_tier=args.vram_tier,
    )
    pipe = ArchDistrictPipeline(cfg)
    pipe.run(
        yaml_path=args.yaml_path,
        llm_mode=args.mode,
        use_cache=not args.no_cache,
        force_replan=args.force_replan,
        split_strategy_override=args.split,
        workers=args.workers,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    # Ensure UTF-8 output on Windows consoles using legacy code pages (e.g. cp1252)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(prog="archproto", description="ArchProto V6 District 3D Architecture Generator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect GPU/VRAM tier, LLM endpoint and optional tools")
    p_doc.add_argument("--llm-url", default="http://127.0.0.1:11434/v1")
    p_doc.add_argument("--vram-tier", choices=["cpu", "16g", "24g", "48g"], default=None)
    p_doc.set_defaults(func=_cmd_doctor)

    p_demo = sub.add_parser("init-demo", help="Generate a 60/120-building multi-zone test district")
    p_demo.add_argument("--out", default="./examples/riverside_demo")
    p_demo.add_argument("--scale", type=int, default=1, help="1=60 buildings, 2=120 buildings")
    p_demo.set_defaults(func=_cmd_init_demo)

    p_val = sub.add_parser("validate", help="Validate district.yaml and GIS inputs without 3D generation")
    p_val.add_argument("yaml_path")
    p_val.set_defaults(func=_cmd_validate)

    p_run = sub.add_parser("run", help="Run full district generation pipeline")
    p_run.add_argument("yaml_path")
    p_run.add_argument("--mode", choices=["auto", "force_llm", "cpu_only"], default="auto")
    p_run.add_argument("--split", choices=["by_grid", "by_zone", "by_count"], default=None)
    p_run.add_argument("--workers", type=int, default=None, help="CPU worker processes for parallel tile assembly")
    p_run.add_argument("--llm-url", default="http://127.0.0.1:11434/v1")
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--vram-tier", choices=["cpu", "16g", "24g", "48g"], default=None)
    p_run.add_argument("--no-cache", action="store_true")
    p_run.add_argument("--force-replan", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    ns = parser.parse_args(argv)
    return int(ns.func(ns))


if __name__ == "__main__":
    sys.exit(main())