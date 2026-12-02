"""Bounded resource planning for the common illama backend, independent of model family."""
import math


def kernel_environment(options, environment):
    result = dict(environment)
    value = '1' if options.get('specialized-kernels', False) is True else '0'
    for name in ('ILLAMA_NVFP4_FUSION', 'ILLAMA_OUTPUT_HEAD', 'ILLAMA_GDN_RECORD'):
        result.setdefault(name, value)
    if 'cache-storage' in options:
        result['ILLAMA_PROMPT_CACHE_STORAGE'] = options['cache-storage']
    return result


def _number(value, fallback):
    return float(value) if type(value) in (int, float) and math.isfinite(value) and value >= 0 else fallback


def plan(options, memory):
    enabled = options.get('performance', False) is True
    requested = int(options.get('batch', 512))
    # Fixed reserves are switched per model.  VRAM: off by default (--fit already counts graph/mmproj buffers);
    # a value saved before the switch existed stays unused until the switch is turned on.  RAM: on by default (2 GiB),
    # it bounds the host prompt cache.
    ram_margin = _number(options.get('ram-margin-gib'), 2.0) if options.get('ram-margin', True) is not False else 0.0
    vram_margin = _number(options.get('vram-margin-gib'), 1.0) if options.get('vram-margin') is True else 0.0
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
    workspace_mib = 0
    ram_free = _number(memory.get('ram_free'), 0.0)
    host_available_mib = max(0, int((ram_free - ram_margin) * 1024))
    cache_storage = options.get('cache-storage', 'ram')
    cache_explicit = 'cache-storage' in options
    host_cache_mib = min(1024, host_available_mib // 8) if enabled or cache_explicit else None
    cache_budget_mib = host_cache_mib
    device_cache_mib = 0
    if cache_storage == 'vram' and cache_budget_mib is not None:
        # GPU snapshots also need host staging; reserve their VRAM before model fitting.
        device_cache_mib = min(cache_budget_mib, int(available * 1024) // 8)
        cache_budget_mib = device_cache_mib
    # Avoid introducing graph/tuning measurements during an already busy workload.
    # The opt-in tuner can still be explicitly enabled by the operator's environment.
    tune = enabled and _number(gpu.get('load_pct'), 100.0) < 20
    return {'enabled': enabled, 'batch': max(1, batch), 'workspace_mib': workspace_mib,
            'fit_target_mib': int(vram_margin * 1024) + device_cache_mib, 'vram_margin_gib': vram_margin,
            'host_cache_mib': host_cache_mib, 'ram_margin_gib': ram_margin,
            'device_cache_mib': device_cache_mib,
            'cache_storage': cache_storage, 'cache_explicit': cache_explicit, 'cache_budget_mib': cache_budget_mib,
            'gpu_sampling': enabled, 'mmq_tune': tune,
            'tuning_deferred_busy_gpu': enabled and not tune}


def command_options(policy, has_draft=False):
    if not policy['enabled'] and not policy.get('cache_explicit'):
        return []
    budget = policy.get('cache_budget_mib', policy['host_cache_mib'])
    args = ['--cache-prompt', '--cache-ram', str(budget)]
    if policy['enabled']: args.insert(0, '--backend-sampling')
    args += ['--cache-idle-slots' if budget else '--no-cache-idle-slots']
    # Complete-state checkpoints include recurrent/SWA state via the existing state API.
    # Limit retained checkpoints rather than accumulating one for every prefill chunk.
    args += ['--ctx-checkpoints', '2' if budget >= 256 else '0', '--checkpoint-min-step', '1024']
    if has_draft and policy['enabled']:
        args += ['--spec-draft-backend-sampling']
    return args
