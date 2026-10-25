"""Token usage without prompt contents, and read-only cached hardware status."""
import copy
from datetime import datetime, timezone
import math
import threading
import time


def token_count(value):
    return value if type(value) is int and value >= 0 else None


def nonnegative_number(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def sanitize_generation_metrics(value):
    if not isinstance(value, dict):
        return None
    return {"prefill_seconds": nonnegative_number(value.get("prefill_seconds")),
            "prefill_tps": nonnegative_number(value.get("prefill_tps")),
            "load_seconds": nonnegative_number(value.get("load_seconds")),
            "generation_tps": nonnegative_number(value.get("generation_tps")),
            "scope": "continuation" if value.get("scope") == "continuation" else "response"}


def generation_metrics(result):
    """Engine timings only: loading/queue/network time is not prefill or decode.  Model loading is reported apart."""
    prompt_ns = nonnegative_number(result.get("prompt_eval_duration"))
    decode_ns = nonnegative_number(result.get("eval_duration"))
    load_ns = nonnegative_number(result.get("load_duration"))
    count = token_count(result.get("eval_count"))
    tps = count * 1_000_000_000 / decode_ns if count is not None and decode_ns is not None and decode_ns > 0 else nonnegative_number(result.get("eval_tokens_per_second"))
    # the engine's own prefill rate counts only the tokens it computed (not ones reused from its cache)
    prompt_count = token_count(result.get("prompt_eval_count"))
    prefill_tps = nonnegative_number(result.get("prompt_eval_tokens_per_second"))
    if prefill_tps is None and prompt_count is not None and prompt_ns:
        prefill_tps = prompt_count * 1_000_000_000 / prompt_ns
    return sanitize_generation_metrics({
        "prefill_seconds": prompt_ns / 1_000_000_000 if prompt_ns is not None else None,
        "prefill_tps": prefill_tps,
        "load_seconds": load_ns / 1_000_000_000 if load_ns is not None else None,
        "generation_tps": tps})


def estimate_tokens(value):
    """Conservative mixed Korean/ASCII token estimate shared by chat and rooms.

    Not a model-specific tokenizer: about 1.33 tokens per Korean syllable and
    0.67 per ASCII character, which stays above common BPE tokenizers.
    """
    return (len(value.encode("utf-8")) + len(value) + 2) // 3


def openai_metrics(result):
    """Preserve engine-reported usage/cache counts for both Strata transports."""
    usage, timings = result.get('usage') or {}, result.get('timings') or {}
    metrics = {}
    for source, target in (('prompt_tokens', 'prompt_eval_count'), ('completion_tokens', 'eval_count')):
        value = token_count(usage.get(source))
        if value is not None:
            metrics[target] = value
    cached = token_count((usage.get('prompt_tokens_details') or {}).get('cached_tokens'))
    if cached is None:
        cached = token_count(timings.get('cache_n'))
    if cached is not None:
        metrics['prompt_eval_cached_count'] = cached
    for source, target in (('prompt_ms', 'prompt_eval_duration'), ('predicted_ms', 'eval_duration')):
        value = timings.get(source)
        if nonnegative_number(value) is not None:
            metrics[target] = int(value * 1_000_000)
    for source, target in (('predicted_per_second', 'eval_tokens_per_second'), ('prompt_per_second', 'prompt_eval_tokens_per_second')):
        rate = nonnegative_number(timings.get(source))
        if rate is not None:
            metrics[target] = rate
    # illama: the wait for the model to load before this request (0 when it was already loaded)
    ready = nonnegative_number(((result.get('x_illama') or {}).get('measurement') or {}).get('ready_wait_ms'))
    if ready is not None:
        metrics['load_duration'] = int(ready * 1_000_000)
    return metrics


def record_call(usage, stage, payload, result):
    usage['calls'] = usage.get('calls', 0) + 1
    usage.setdefault('measured_calls', 0)
    usage.setdefault('peak', None)
    module = usage.setdefault('stages', {}).setdefault(stage, {'calls': 0, 'measured_calls': 0, 'peak_tokens': None})
    module['calls'] += 1
    result = result if isinstance(result, dict) else {}
    incoming, outgoing = token_count(result.get('prompt_eval_count')), token_count(result.get('eval_count'))
    cached = token_count(result.get('prompt_eval_cached_count'))
    if cached is not None:
        for record in (usage, module):
            record['cache_measured_calls'] = record.get('cache_measured_calls', 0) + 1
            record['cached_input_tokens'] = record.get('cached_input_tokens', 0) + cached
    if incoming is None or outgoing is None:
        return
    total = incoming + outgoing
    usage['measured_calls'] += 1
    module['measured_calls'] += 1
    module['peak_tokens'] = max(module['peak_tokens'] or 0, total)
    usage['max_input_tokens'] = max(usage.get('max_input_tokens', 0), incoming)
    usage['max_output_tokens'] = max(usage.get('max_output_tokens', 0), outgoing)
    if usage['peak'] is None or total > usage['peak']['total_tokens']:
        usage['peak'] = {'stage': stage, 'model': payload.get('model', ''), 'input_tokens': incoming,
                         'output_tokens': outgoing, 'total_tokens': total,
                         'configured_ctx': token_count(payload.get('options', {}).get('num_ctx'))}


class RuntimeMonitor:
    def __init__(self, provider, gpu_reader, ttl=5):
        self.provider, self.gpu_reader, self.ttl = provider, gpu_reader, ttl
        self.lock = threading.Lock()
        self.cached = None
        self.checked = 0

    def snapshot(self):
        with self.lock:
            if self.cached is not None and time.monotonic() - self.checked < self.ttl:
                return copy.deepcopy(self.cached)
            data = {'checked_at': datetime.now(timezone.utc).isoformat(), 'gpus': [], 'models': [],
                    'gpu_available': False, 'model_server_available': False, 'ollama_available': False}
            try:
                data['gpus'] = self.gpu_reader()
                data['gpu_available'] = bool(data['gpus'])
                if not data['gpus']:
                    data['gpu_error'] = '조회 가능한 NVIDIA GPU가 없습니다.'
            except Exception:
                data['gpu_error'] = 'GPU 정보를 조회할 수 없습니다. NVIDIA 드라이버와 nvidia-smi 지원이 필요합니다.'
            try:
                result = self.provider('/api/ps', timeout=3)
                data['models'] = [{key: model.get(key) for key in ('name', 'model', 'backend', 'context_length', 'size', 'size_vram', 'expires_at')}
                                  for model in result.get('models', []) if isinstance(model, dict)]
                data['model_server_available'] = True
                data['backends'] = result.get('backends', {})
                data['ollama_available'] = data['backends'].get('ollama', {}).get('available', not data['backends'])
            except Exception:
                data['model_server_error'] = 'Strata·Ollama의 로드된 모델 정보를 조회할 수 없습니다.'
            self.cached, self.checked = data, time.monotonic()
            return copy.deepcopy(data)
