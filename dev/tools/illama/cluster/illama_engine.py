"""Unified illama engine specification, classification, and metadata helpers.

Centralizes capabilities and parameter constraints across internal execution paths
(ds41, native, llama) so callers use one contract instead of 3-way ad-hoc branching.
"""
from dataclasses import dataclass
from pathlib import Path
import engines
import llama_stages


@dataclass(frozen=True)
class EngineSpec:
    kind: str
    kv_types: tuple
    kv_v: bool
    dspark: bool
    draft_max: int
    context_bounds: tuple
    context_step: int
    batch_bounds: tuple
    threads_bounds: tuple
    default_mmproj_device: str
    supports_rank: bool
    supports_distributed_rank: bool
    controls: dict


_SPECS = {
    'moe': EngineSpec(
        kind='moe',
        kv_types=('fp16', 'int8', 'q4_0'),
        kv_v=False,
        dspark=True,
        draft_max=5,
        context_bounds=(1024, 1048576),
        context_step=256,
        batch_bounds=(1, 512),
        threads_bounds=(1, 1024),
        default_mmproj_device='cuda',
        supports_rank=True,
        supports_distributed_rank=True,
        controls=dict(
            context=True, kv_cache=True, kv_cache_v=False, draft=True,
            draft_max=True, batch=True, ubatch=True, batch_auto=True, prefill_async=True, prefill_mode=True, threads=True, ram_margin=True,
        ),
    ),
    'native': EngineSpec(
        kind='native',
        kv_types=('fp16', 'int8', 'q4_0', 'k8v4'),
        kv_v=False,
        dspark=False,
        draft_max=16,
        context_bounds=(512, 1048576),
        context_step=1,
        batch_bounds=(1, 4096),
        threads_bounds=(1, 256),
        default_mmproj_device='cpu',
        supports_rank=True,
        supports_distributed_rank=False,
        controls=dict(
            context=True, kv_cache=True, kv_cache_v=False, draft=False,
            draft_max=True, batch=True, ubatch=True, batch_auto=True, prefill_async=True, prefill_mode=True, threads=True, ram_margin=False,
        ),
    ),
    'llama': EngineSpec(
        kind='llama',
        kv_types=tuple(engines.KV_TYPES),
        kv_v=True,
        dspark=False,
        draft_max=16,
        context_bounds=(512, 1048576),
        context_step=1,
        batch_bounds=(1, 4096),
        threads_bounds=(1, 256),
        default_mmproj_device='cuda',
        supports_rank=True,
        supports_distributed_rank=True,
        controls=dict(
            context=True, kv_cache=True, kv_cache_v=True, draft=True,
            draft_max=True, batch=True, ubatch=True, batch_auto=True, prefill_async=True, prefill_mode=True, threads=True, ram_margin=True,
        ),
    ),
}


def classify(model_id=None, entry=None, ds_model_id=None):
    """Classify any registered model or preset into its unified illama engine kind."""
    if model_id is not None and ds_model_id is not None and model_id == ds_model_id:
        return 'moe'
    if isinstance(entry, dict):
        if entry.get('engine') == 'moe':
            return 'moe'
        if entry.get('native_config'):
            return 'native'
    return 'llama'


def is_ds41(model_id=None, entry=None, ds_model_id=None):
    return classify(model_id, entry, ds_model_id) == 'moe'


def spec(kind):
    return _SPECS.get(kind, _SPECS['llama'])


def settings_controls(kind):
    return dict(spec(kind).controls)


def detect_engram_layers(paths, kind):
    """Inspect GGUF headers only to find Engram or PLE layer indices."""
    seen = set()
    for raw in paths:
        if not raw:
            continue
        p = Path(raw)
        key = str(p).casefold()
        if key in seen or not p.is_file() or p.suffix.lower() != '.gguf':
            continue
        seen.add(key)
        try:
            if kind == 'moe':
                meta = llama_stages.gguf_meta(p, {'deepseek41.engram.layer_ids', 'engram.layer_ids'}, read_arrays=True)
                vals = meta.get('deepseek41.engram.layer_ids') or meta.get('engram.layer_ids')
            else:
                arch = llama_stages.gguf_meta(p, {'general.architecture'}).get('general.architecture')
                keys = {'engram.layer_ids'} | ({f'{arch}.ple.layers'} if arch else set())
                meta = llama_stages.gguf_meta(p, keys, read_arrays=True)
                vals = (meta.get(f'{arch}.ple.layers') if arch else None) or meta.get('engram.layer_ids')
            if isinstance(vals, list) and vals:
                return sorted({int(x) for x in vals})
        except Exception:
            continue
    return []
