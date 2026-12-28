"""ArchProto V6: District-scale procedural 3D architecture generation engine."""

__version__ = "0.6.0"

from archproto.config import ArchProtoConfig, HardwareProfile, detect_vram_profile

__all__ = ["__version__", "ArchProtoConfig", "HardwareProfile", "detect_vram_profile"]