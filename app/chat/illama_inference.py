"""llm.py-only model residency integration. Never stop an illama HTTP server."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import urllib.request

from api_providers import ProviderManager, is_api_model
from inference_nodes import InferenceNodes, request_json
from local_inference import LocalInference, LocalInferenceError, LocalStore
from runtime_metrics import openai_metrics
from thinking_controls import ThinkingRegistry, controls

MODEL_ID = 'deepseek-v4.1-flash-1017-xq-v3'
ROUTE = 'illama/' + MODEL_ID
LEGACY_ROUTE = 'api/illama-local/' + MODEL_ID
BASE = 'http://127.0.0.1:19443'
# The app bridge's own launcher ("illama 실행.cmd" [2]): reuses a running manager, starts only what is missing,
# and never stops anything.
BRIDGE_LAUNCHER = Path(__file__).resolve().parents[2] / 'start_illama.py'
BRIDGE_PYTHON = Path(__import__('sys').executable)
_bridge_lock = threading.Lock()


def ensure_bridge():
    """Start the illama app bridge (19443) when DeepSeek is requested and the bridge is down."""
    with _bridge_lock:
        try:
            request_json(BASE, '/health', timeout=3)
            return
        except Exception:
            pass
        if not BRIDGE_LAUNCHER.is_file() or not BRIDGE_PYTHON.is_file():
            raise LocalInferenceError(f'illama 앱 연결 도구를 찾을 수 없습니다: {BRIDGE_LAUNCHER}')
        try:
            run = subprocess.run([str(BRIDGE_PYTHON), '-B', str(BRIDGE_LAUNCHER)], cwd=BRIDGE_LAUNCHER.parent,
                                 capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=180,
                                 creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        except subprocess.TimeoutExpired:
            raise LocalInferenceError('illama 앱 연결을 켜는 시간이 초과되었습니다.') from None
        if run.returncode:
            detail = (run.stderr.strip().splitlines() or run.stdout.strip().splitlines() or ['알 수 없는 오류'])[-1]
            raise LocalInferenceError('illama 앱 연결을 켜지 못했습니다: ' + detail)


class LocalProviderManager(ProviderManager):
    def _read(self):
        # Keep the saved legacy record for rollback, but remove this local
        # engine from llm.py's API connection/model lists. Other apps retain
        # their independent ProviderManager and settings.
        return [row for row in super()._read() if not (
            row.get('id') == 'illama-local' and row.get('baseUrl', '').rstrip('/') in (
                BASE, BASE + '/v1', 'http://localhost:19443', 'http://localhost:19443/v1'))]


@contextmanager
def reservation(nodes, node='local'):
    while True:
        with nodes._locks_guard:
            job = nodes._selections.get(node)
        if job and not job['done'].is_set() and not job['done'].wait(1100):
            raise LocalInferenceError('모델 전환 대기 시간이 초과되었습니다.')
        with nodes.node_lock(node):
            if nodes.selection_status(node).get('operation'):
                continue
            yield
            return


class IllamaRuntime:
    def __init__(self):
        self.operation = None
        self.error = ''
        self.lock = threading.Lock()

    def status(self):
        result = {'managed': True, 'configured': True, 'base_url': BASE,
                  'actions': ['load', 'unload'], 'operation': self.operation, 'error': self.error,
                  'model': MODEL_ID, 'profiles': [{'id': 'deepseek', 'model': MODEL_ID, 'route_model': ROUTE}]}
        try:
            health = request_json(BASE, '/health', timeout=3)
            if health.get('service') != 'illama' or health.get('model') != MODEL_ID:
                raise ValueError('19443 포트가 예상한 illama 중계가 아닙니다.')
            controls = health.get('model_controls', [])
            if not all(action in controls for action in ('load', 'unload')):
                raise ValueError('illama 중계의 모델 제어 업데이트를 적용해야 합니다.')
            result.update(online=True, loaded=health.get('loaded') is True, phase=health.get('phase'))
        except Exception as exc:
            # Keep ordinary local models usable while the bridge is off. If
            # its manager still reports resident weights, refuse to guess.
            try:
                manager = request_json('http://127.0.0.1:19440', '/api/state', timeout=3)
                active = any(manager[role]['phase'] != 'idle' for role in ('front', 'back'))
            except Exception:
                active = False
            result.update(online=None if active else False, loaded=active, error=str(exc))
        return result

    def request(self, action, selection=''):
        if action not in ('load', 'unload'):
            raise ValueError('llm.py에서는 illama 모델 로드·언로드만 지원합니다. 서버 종료는 허용하지 않습니다.')
        with self.lock:
            if self.operation:
                raise ValueError('DeepSeek 모델 작업이 진행 중입니다.')
            self.operation, self.error = action, ''
            threading.Thread(target=self.perform, args=(action,), daemon=True).start()
        return {'accepted': True, 'operation': action}

    def perform(self, action):
        try:
            if action == 'load': ensure_bridge()
            result = request_json(BASE, '/v1/illama/' + action,
                                  payload={'model': MODEL_ID}, timeout=3600)
            if (result.get('service') != 'illama' or result.get('model') != MODEL_ID
                    or result.get('loaded') is not (action == 'load')):
                raise ValueError('DeepSeek 모델 상태 변경 결과를 확인하지 못했습니다.')
        except Exception as exc:
            self.error = str(exc)
        finally:
            self.operation = None


class IllamaNodes(InferenceNodes):
    def resolve_model(self, node_id, model):
        return ROUTE if model == LEGACY_ROUTE else super().resolve_model(node_id, model)

    def is_illama(self, model):
        return model in (ROUTE, LEGACY_ROUTE)

    def select_model(self, node_id, model, options=None):
        if self.is_illama(model) and node_id != 'local':
            raise self.Error('DeepSeek 실행 제어는 이 PC에서만 지원합니다.')
        return super().select_model(node_id, self.resolve_model(node_id, model), options)

    def wait_illama(self, action=None, progress=None):
        deadline = time.monotonic() + 3600
        if action:
            self.illama_runtime.request(action)
        while True:
            state = self.illama_runtime.status()
            self.report(progress, 'unloading' if action == 'unload' else 'loading',
                        engine='illama', runtime_model=MODEL_ID)
            if not state['operation']:
                if state.get('online') is not True or state.get('error'):
                    raise self.Error(state.get('error') or 'illama 모델 상태를 확인할 수 없습니다.')
                return state
            if time.monotonic() >= deadline:
                raise self.Error('DeepSeek 모델 작업 시간이 초과되었습니다.')
            time.sleep(.2)

    def _preflight_local(self, model):
        # Validate the destination before freeing DeepSeek's costly residency.
        if model.startswith(('illama/', 'llama/')):
            engine, expected = model.split('/', 1)
            runtime = self.runtime if engine == 'illama' else self.llama_runtime
            state = runtime.status()
            profiles = [p for p in state.get('profiles', []) if p.get('model') == expected]
            if not profiles:
                raise self.Error('설치된 로컬 모델을 선택하십시오.')
            runtime.prepare(next((p for p in profiles if p['id'] == state.get('profile')), profiles[0])['id'])
        else:
            deadline = time.monotonic() + 1100
            state = self.wait_runtime('local', 'ollama', deadline)
            if state.get('online') is False:
                state = self.change_runtime('local', 'ollama', 'start', '', deadline)
            if self.ollama_name(model) not in {self.ollama_name(m) for m in state.get('models', [])}:
                raise self.Error('설치된 Ollama 모델을 선택하십시오.')
            self.ollama_runtime.validate_load(self.ollama_name(model))

    def _ensure_model(self, node_id, model, progress=None, options=None):
        if node_id != 'local':
            return super()._ensure_model(node_id, model, progress, options)
        if self.is_illama(model):
            if not self.illama_runtime.operation:
                self.illama_runtime.error = ''
                try: ensure_bridge()
                except LocalInferenceError as exc: raise self.Error(str(exc))
            current = self.wait_illama(progress=progress)
            deadline = time.monotonic() + 1100
            # All other native local models follow the existing unload actions.
            for engine in ('illama', 'ollama', 'llama'):
                state = self.wait_runtime('local', engine, deadline, progress)
                targets = state.get('loaded_models', []) if engine == 'ollama' else [''] if state.get('loaded') else []
                for target in targets:
                    after = self.change_runtime('local', engine, 'unload', target, deadline, progress)
                    still_loaded = target in after.get('loaded_models', []) if engine == 'ollama' else after.get('loaded')
                    if still_loaded:
                        raise self.Error('기존 로컬 모델 언로드를 확인하지 못했습니다.')
            if current.get('loaded'):
                return {'reused': True}
            state = self.wait_illama('load', progress)
            if not state.get('loaded'):
                raise self.Error('DeepSeek 모델 로드를 확인하지 못했습니다.')
            return {'reused': False}
        if not is_api_model(model):
            current = self.illama_runtime.status()
            if current.get('online') is None:
                # A closed bridge means there is no verified control path; do
                # not guess that its separately managed weights are absent.
                raise self.Error(current.get('error') or 'DeepSeek 모델 상태를 확인하십시오.')
            if current.get('operation') or current.get('loaded'):
                self._preflight_local(model)
                current = self.wait_illama('unload', progress)
                if current.get('loaded'):
                    raise self.Error('DeepSeek 언로드를 확인하지 못해 다음 모델을 로드하지 않았습니다.')
        return super()._ensure_model(node_id, model, progress, options)

    def call(self, node_id, payload, timeout=180, progress=None):
        payload = {**payload, 'model': self.resolve_model(node_id, payload.get('model'))}
        if not self.is_illama(payload.get('model')):
            return super().call(node_id, payload, timeout, progress)
        if node_id != 'local':
            raise self.Error('DeepSeek 실행 제어는 이 PC에서만 지원합니다.')
        with reservation(self):
            prepared = self.ensure_model(node_id, payload['model'], progress, payload.get('options'))
            self.report(progress, 'inferencing', model_reused=prepared['reused'])
            return self.provider('/api/chat', payload=payload, timeout=timeout)

    def runtime_busy(self):
        return bool(self.illama_runtime.operation) or super().runtime_busy()

    def _control(self, node_id, engine, action='status', selection='', options=None):
        if engine != 'illama':
            return super()._control(node_id, engine, action, selection, options)
        if node_id != 'local' or action not in ('status', 'load', 'unload'):
            raise self.Error('illama는 이 PC에서 모델 로드·언로드만 허용합니다. 서버 종료는 지원하지 않습니다.')
        if action == 'status': return self.illama_runtime.status()
        if self.runtime_busy():
            raise self.Error('진행 중인 모델 작업이 끝난 뒤 다시 시도하십시오.', 409)
        if action == 'load': return self.select_model(node_id, ROUTE)
        return self.illama_runtime.request(action)


class IllamaLocalInference(LocalInference):
    def __init__(self, data_dir, provider, illama_url, ollama_url):
        super().__init__(data_dir, provider, illama_url, ollama_url)
        original = self.nodes
        self.illama = IllamaRuntime()
        self.provider = IllamaTransport(self.provider, self.illama)
        self.nodes = IllamaNodes(LocalStore(), self.provider, LocalInferenceError)
        for name in ('runtime', 'ollama_runtime', 'llama_runtime'):
            setattr(self.nodes, name, getattr(original, name))
        self.nodes.illama_runtime = self.illama

    def stream(self, payload, fallback, timeout=600, progress=None):
        payload = {**payload, 'model': self.nodes.resolve_model('local', payload.get('model'))}
        if not self.nodes.is_illama(payload.get('model')):
            yield from super().stream(payload, fallback, timeout, progress)
            return
        with reservation(self.nodes):
            with self._active_guard: self.active += 1
            try:
                prepared = self.nodes.ensure_model('local', payload['model'], progress, payload.get('options'))
                self.nodes.report(progress, 'inferencing', model_reused=prepared['reused'])
                yield from self.provider.stream(payload, timeout)
            finally:
                with self._active_guard: self.active -= 1

    def dispatch(self, method, path, data=None):
        if path.startswith('/api/inference-nodes/local/illama'):
            parts = path.strip('/').split('/')
            if method == 'GET' and len(parts) == 4:
                return self.nodes.control('local', 'illama')
            if method == 'POST' and len(parts) == 5:
                return self.nodes.control('local', 'illama', parts[4])
            raise LocalInferenceError('지원하지 않는 DeepSeek 모델 제어 요청입니다.', 404)
        return super().dispatch(method, path, data)


class IllamaThinkingRegistry(ThinkingRegistry):
    def _discover(self, model):
        if model in (ROUTE, LEGACY_ROUTE):
            from model_reasoning import MOE_EFFORT_RANGE
            return controls([False, True, 'low', 'high', 'max'], default=False,
                            source='illama-tokenizer', numeric_range=MOE_EFFORT_RANGE)
        return super()._discover(model)


class IllamaTransport:
    def __init__(self, fallback, runtime):
        self.fallback, self.runtime = fallback, runtime

    @staticmethod
    def wire(payload, stream=False):
        options = payload.get('options') or {}
        limit = options.get('num_predict', 4096)
        if type(limit) is not int or limit <= 0: limit = 4096
        messages = payload.get('messages') or []
        if any(m.get('images') for m in messages):
            raise ValueError('이 DeepSeek 엔진은 텍스트 입력만 지원합니다.')
        think = payload.get('think')
        thinking = think not in (None, False, 'none', 'off')
        result = {'model': MODEL_ID, 'messages': messages, 'max_tokens': limit,
                  'stream': stream, 'enable_thinking': thinking}
        if type(think) is int or think in ('low', 'high', 'max'):
            result['reasoning_effort'] = think
        fmt = payload.get('format')
        if isinstance(fmt, dict):
            result['response_format'] = {'type': 'json_schema', 'json_schema': {'schema': fmt}}
        elif fmt == 'json': result['response_format'] = {'type': 'json_object'}
        if stream: result['stream_options'] = {'include_usage': True}
        return result

    def __call__(self, path, payload=None, timeout=600):
        if path in ('/api/tags', '/api/ps') and payload is None:
            try: result = self.fallback(path, timeout=timeout)
            except (OSError, ValueError, RuntimeError): result = {'models': []}
            models = [m for m in result.get('models', []) if m.get('name') != LEGACY_ROUTE]
            if path == '/api/tags' or self.runtime.status().get('loaded'):
                models.append({'name': ROUTE, 'model': ROUTE, 'backend': 'illama'})
            return {**result, 'models': models}
        if path == '/api/chat' and payload and payload.get('model') == ROUTE:
            result = request_json(BASE, '/v1/chat/completions', payload=self.wire(payload), timeout=timeout)
            message = result['choices'][0]['message']
            return {'model': ROUTE, 'backend': 'illama', 'done': True,
                    'message': {'role': 'assistant', 'content': message.get('content') or '',
                                'thinking': message.get('reasoning_content') or ''}, **openai_metrics(result)}
        return self.fallback(path, payload=payload, timeout=timeout)

    def stream(self, payload, timeout):
        request = urllib.request.Request(BASE + '/v1/chat/completions',
            data=json.dumps(self.wire(payload, True), ensure_ascii=False).encode(),
            headers={'Content-Type': 'application/json'})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        metrics, finished, done, pending = {}, False, False, []
        def events(response):
            for raw in response:
                line = raw.decode('utf-8').rstrip('\r\n')
                if not line:
                    if pending:
                        yield '\n'.join(pending)
                        pending.clear()
                elif line.startswith('data:'):
                    pending.append(line[5:].lstrip(' '))
        with opener.open(request, timeout=timeout) as response:
            for data in events(response):
                if data == '[DONE]':
                    done = True
                    break
                event = json.loads(data)
                if 'error' in event:
                    raise ValueError((event['error'] or {}).get('message', 'illama 생성 오류'))
                update = openai_metrics(event)
                if update:
                    metrics.update(update)
                    yield {'model': ROUTE, 'backend': 'illama', 'done': False, 'message': {}, **metrics}
                for choice in event.get('choices', []):
                    delta = choice.get('delta') or {}
                    if delta.get('content') or delta.get('reasoning_content'):
                        yield {'model': ROUTE, 'backend': 'illama', 'done': False,
                               'message': {'role': 'assistant', 'content': delta.get('content') or '',
                                           'thinking': delta.get('reasoning_content') or ''}}
                    if choice.get('finish_reason') is not None: finished = True
            if not done or not finished:
                raise ValueError('DeepSeek 응답이 완료되기 전에 연결이 종료되었습니다.')
        yield {'model': ROUTE, 'backend': 'illama', 'done': True,
               'message': {'role': 'assistant', 'content': ''}, **metrics}
