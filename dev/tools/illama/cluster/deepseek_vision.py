"""Compatibility facade over unified illama_vision (ds41 path)."""
from illama_vision import (
    _mtmd_lifecycle as _lifecycle,
    close_resident,
    ds_config as config,
    ds_ensure_resident as ensure_resident,
    ds_mapping as mapping,
    ds_prepare as prepare,
    ds_resident_ready as resident_ready,
    expand,
    image_bytes,
    sources,
)
