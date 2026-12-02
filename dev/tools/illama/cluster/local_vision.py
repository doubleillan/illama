"""Compatibility facade over unified illama_vision (mtmd/native/distributed)."""
from illama_vision import (
    _distributed_rows,
    _mtmd_lifecycle as _lifecycle,
    _server_app,
    close_resident,
    configuration,
    configured,
    ensure_for_server,
    forward,
    prepare,
    raw_mapping,
    resident_ready,
    restore_wire_images,
    row_configuration,
    trace_server,
    worker_command,
    worker_encode,
)
