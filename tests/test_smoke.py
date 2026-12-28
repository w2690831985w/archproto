from pathlib import Path

from archproto.config import ArchProtoConfig, detect_vram_profile
from archproto.district import ArchDistrictPipeline, generate_demo_district


def test_hardware_probe():
    hw = detect_vram_profile("16g")
    assert hw.tier == "16g"
    assert hw.disable_thinking is True


def test_demo_generation_and_stage0_bucketing(tmp_path: Path):
    info = generate_demo_district(tmp_path / "demo", scale=1)
    cfg = ArchProtoConfig(work_dir=tmp_path / "work")
    pipe = ArchDistrictPipeline(cfg)
    _, cases, buckets, meta = pipe.stage0_parse_and_bucket(info["district_yaml"])
    assert len(cases) == 60
    assert len(buckets) <= 12
    assert meta["working_crs"] == "EPSG:32650"