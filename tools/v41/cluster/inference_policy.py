"""Bounded resource planning for the common illama backend, independent of model family."""
import math


def kernel_environment(options, environment):
    result = dict(environment)
    value = '1' if options.get('specialized-kernels', False) is True else '0'
    for name in ('ILLAMA_NVFP4_FUSION', 'ILLAMA_OUTPUT_HEAD', 'ILLAMA_GDN_RECORD'):
        result.setdefault(name, value)
    return result


def _number(value, fallback):
    return float(value) if type(value) in (int, float) and math.isfinite(value) and value >= 0 else fallback


def plan(options, memory):
    enabled = options.get('performance', False) is True
    requested = int(options.get('batch', 512))
    ram_margin = _number(options.get('ram-margin-gib'), 2.0)
    vram_margin = _number(options.get('vram-margin-gib'), 1.0)
    # The current backend selects device 0. Do not plan against another GPU's free memory.
    gpu = next(iter(memory.get('gpus') or []), {})
    free = _number(gpu.get('vram_free'), 0.0)
    available = max(0.0, free - vram_margin)
    batch = requested
    if options.get('batch-auto', True):
        ceiling = 512 if available >= 8 else 256 if available >= 4 else 128 if available >= 2 else 64
        if enabled and available < 1: ceiling = 32
        batch = min(requested, ceiling)
    if enabled and options.get('context'):
        batch = min(batch, int(options['context']))
    # Reserve explicit workspace headroom in addition to the operator's margin.
    # This is planning headroom, not a claim to have measured every model's workspace.
    workspace_mib = int(min(1024, max(0, available * 1024 / 8))) if enabled else 0
    ram_free = _number(memory.get('ram_free'), 0.0)
    host_available_mib = max(0, int((ram_free - ram_margin) * 1024))
    host_cache_mib = min(1024, host_available_mib // 8) if enabled else None
    # Avoid introducing graph/tuning measurements during an already busy workload.
    # The opt-in tuner can still be explicitly enabled by the operator's environment.
    tune = enabled and _number(gpu.get('load_pct'), 100.0) < 20
    return {'enabled': enabled, 'batch': max(1, batch), 'workspace_mib': workspace_mib,
            'fit_target_mib': int(math.ceil(vram_margin * 1024)) + workspace_mib,
            'host_cache_mib': host_cache_mib, 'ram_margin_gib': ram_margin,
            'gpu_sampling': enabled, 'mmq_tune': tune,
            'tuning_deferred_busy_gpu': enabled and not tune}


def command_options(policy, has_draft=False):
    if not policy['enabled']:
        return []
    args = ['--backend-sampling', '--cache-prompt', '--cache-ram', str(policy['host_cache_mib'])]
    args += ['--cache-idle-slots' if policy['host_cache_mib'] else '--no-cache-idle-slots']
    # Complete-state checkpoints include recurrent/SWA state via the existing state API.
    # Limit retained checkpoints rather than accumulating one for every prefill chunk.
    args += ['--ctx-checkpoints', '2' if policy['host_cache_mib'] >= 256 else '0', '--checkpoint-min-step', '1024']
    if has_draft:
        args += ['--spec-draft-backend-sampling']
    return args
