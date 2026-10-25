"""Loopback OpenAI chat API for applications, served by the PC manager itself (127.0.0.1:19440/v1, and :19443 for
applications configured for the former separate bridge).  From illama-app-bridge/openai_api.py and ds_tokenizer.py,
calling the Controller in-process instead of over HTTP.

Requests carry complete histories and reset the native conversation.  No prefix is saved implicitly.  The engine uses
greedy decoding; JSON is prompted and validated, not constrained by a token grammar.
"""
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import queue
import re
import threading
import time
import urllib.error
import uuid

MODEL_ID = 'deepseek-v4.1-flash-1017-xq-v3'
API_PATHS = ('/health', '/v1/models', '/v1/chat/completions', '/v1/illama/load', '/v1/illama/unload')
TOOLS = Path(__file__).resolve().parents[2]   # tools/ : strata_tokenizer.py, v41/dsv41_encoding.py


class ApiError(ValueError):
    def __init__(self, message, status=400, code='invalid_request'):
        super().__init__(message)
        self.status, self.code = status, code


# ---------------------------------------------------------------- tokenizer

def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


class DeepSeekTokenizer:
    """illama's own DeepSeek V4.1 encoder and BPE tokenizer (no transformers/PyTorch)."""
    def __init__(self, folder):
        folder = Path(folder)
        receipt = folder.parent / 'support-files.json'
        if receipt.is_file():   # the downloaded support files' checksums, when the receipt is there
            wanted = {Path(row['path']).name: row['sha256'] for row in json.loads(receipt.read_text(encoding='utf-8-sig'))['files']}
            for name in ('vocab.json', 'merges.txt', 'token_type.json'):
                if hashlib.sha256((folder / name).read_bytes()).hexdigest() != wanted.get(name):
                    raise ValueError('DeepSeek tokenizer support checksum mismatch: ' + name)
        st = _module('illama_strata_tokenizer', TOOLS / 'strata_tokenizer.py')
        self.encoder = _module('illama_dsv41_encoding', TOOLS / 'v41/dsv41_encoding.py')
        vocab = json.loads((folder / 'vocab.json').read_text(encoding='utf-8'))
        tokens = [None] * len(vocab)
        for token, index in vocab.items(): tokens[index] = token
        merges = (folder / 'merges.txt').read_text(encoding='utf-8').splitlines()
        types = json.loads((folder / 'token_type.json').read_text(encoding='utf-8'))
        self.tok = st.Tokenizer(tokens, merges, types, pre='joyai-llm')
        self.special = {i: text.encode('utf-8') for text, i in self.tok.special_tokens.items()}
        self.bos_token = self.encoder.bos_token
        self.eos_token_id = self.tok.ids[self.encoder.eos_token]
        self.thinking_start_id = self.tok.ids.get(self.encoder.thinking_start_token)
        self.thinking_end_id = self.tok.ids.get(self.encoder.thinking_end_token)

    def encode(self, text, add_special_tokens=True, **_):
        return self.tok.encode(text, parse_special=True)   # the official encoder already supplies BOS

    def decode(self, ids, skip_special_tokens=False, **_):
        pieces = []
        for ident in ids:
            if ident in self.special:
                if not skip_special_tokens: pieces.append(self.special[ident])
            else: pieces.append(self.tok.token_bytes(ident))
        return b''.join(pieces).decode('utf-8', errors='replace')

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True,
                            return_dict=False, enable_thinking=False, **options):
        value = self.encoder.encode_messages(copy.deepcopy(messages), thinking_mode='thinking' if enable_thinking else 'chat',
                                             reasoning_effort=options.get('reasoning_effort'))
        if not add_generation_prompt:
            for suffix in (self.encoder.ASSISTANT_SP_TOKEN + self.encoder.thinking_start_token,
                           self.encoder.ASSISTANT_SP_TOKEN + self.encoder.thinking_end_token):
                if value.endswith(suffix): value = value[:-len(suffix)]; break
        result = self.encode(value) if tokenize else value
        return {'input_ids': result} if return_dict else result


def load_tokenizer(folder):
    folder = Path(folder)
    template = folder / 'chat_template.jinja'
    if (folder / 'token_type.json').is_file() and template.is_file() and 'DeepSeek-V4.1' in template.read_text(encoding='utf-8'):
        return DeepSeekTokenizer(folder)
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)


# ---------------------------------------------------------------- request checks

def engine_timings(durations, prompt_tokens, completion_tokens):
    """Native command wall times, including both stages and their communication (the average rate)."""
    result = {'prompt_n': prompt_tokens, 'predicted_n': completion_tokens}
    for phase, prefix, count in (('prompt', 'prompt', prompt_tokens), ('generate', 'predicted', completion_tokens)):
        ms = durations.get(phase)
        if type(ms) in (int, float) and math.isfinite(ms) and ms >= 0:
            result[prefix + '_ms'] = ms
            if ms > 0:
                result[prefix + '_per_second'] = count * 1000 / ms
    return result


def messages_for_template(value):
    if not isinstance(value, list) or not value or len(value) > 10000:
        raise ApiError('messages must be a nonempty list of at most 10000 turns.')
    result = []
    for message in value:
        if not isinstance(message, dict) or message.get('role') not in ('system', 'developer', 'user', 'assistant'):
            raise ApiError('Only system, developer, user and assistant text messages are supported.')
        if message.get('tool_calls') or message.get('function_call'):
            raise ApiError('Tool calls are not supported by this engine.')
        content = message.get('content')
        if isinstance(content, list):
            if any(not isinstance(p, dict) or p.get('type') != 'text' or not isinstance(p.get('text'), str) for p in content):
                raise ApiError('This DeepSeek endpoint accepts text only.')
            content = ''.join(p['text'] for p in content)
        if not isinstance(content, str):
            raise ApiError('Message content must be text.')
        role = 'system' if message['role'] == 'developer' else message['role']
        if role == 'system' and result and result[-1]['role'] == 'system':
            result[-1]['content'] += '\n\n' + content
        else:
            result.append({'role': role, 'content': content})
    if not any(m['role'] == 'user' for m in result):
        raise ApiError('At least one user message is required.')
    return result


def _validators():
    try:
        from jsonschema import validators
    except ImportError:
        raise ApiError('JSON schema responses need the jsonschema package in the manager\'s Python environment.', 501, 'unsupported') from None
    return validators


def prepare(body, model):
    if not isinstance(body, dict) or body.get('model') != model:
        raise ApiError('Select the model reported by /v1/models.', 404, 'model_not_found')
    if body.get('n', 1) != 1 or body.get('tools') or body.get('functions'):
        raise ApiError('Only one completion without tools is supported.')
    limit = body.get('max_completion_tokens', body.get('max_tokens', 4096))
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1048576:
        raise ApiError('max_tokens must be between 1 and 1048576.')
    if not isinstance(body.get('stream', False), bool):
        raise ApiError('stream must be a boolean.')
    messages = messages_for_template(body.get('messages'))
    fmt = body.get('response_format') or {'type': 'text'}
    if not isinstance(fmt, dict) or fmt.get('type') not in ('text', 'json_object', 'json_schema'):
        raise ApiError('Unsupported response_format.')
    schema = None
    if fmt['type'] == 'json_schema':
        schema = (fmt.get('json_schema') or {}).get('schema')
        if not isinstance(schema, dict):
            raise ApiError('json_schema.schema must be an object.')
        def local_refs(value):   # never resolve a caller-supplied schema URL over the network
            if isinstance(value, dict):
                if '$ref' in value and not str(value['$ref']).startswith('#'):
                    raise ApiError('Only local JSON schema references are supported.')
                for v in value.values(): local_refs(v)
            elif isinstance(value, list):
                for v in value: local_refs(v)
        local_refs(schema)
        _validators().validator_for(schema).check_schema(schema)
    if fmt['type'] != 'text':
        instruction = 'Return only valid JSON. Do not include Markdown fences or commentary.'
        if schema is not None:
            instruction += '\nMatch this JSON schema: ' + json.dumps(schema, ensure_ascii=False)
        messages = messages_for_template([{'role': 'system', 'content': instruction}] + messages)
    stop = body.get('stop') or []
    if isinstance(stop, str): stop = [stop]
    if not isinstance(stop, list) or len(stop) > 4 or any(not isinstance(s, str) or not s for s in stop):
        raise ApiError('stop must contain up to four nonempty strings.')
    thinking = body.get('enable_thinking', False)
    if isinstance(body.get('thinking'), dict): thinking = body['thinking'].get('type') == 'enabled'
    if not isinstance(thinking, bool): raise ApiError('enable_thinking must be a boolean.')
    effort = body.get('reasoning_effort')
    if effort is not None:
        if effort in ('none', 'off'):
            thinking, effort = False, None
        elif effort in ('low', 'medium', 'high', 'xhigh', 'max'):
            thinking = True
            effort = {'low': 'low', 'medium': 'high', 'high': 'high', 'xhigh': 'max', 'max': 'max'}[effort]
        elif type(effort) is int and 1 <= effort <= 100:
            thinking = True
        else:
            raise ApiError('Unsupported reasoning_effort.')
    options = {'thinking': thinking, 'enable_thinking': thinking}
    if effort is not None:
        options['reasoning_effort'] = effort
    command = {'action': 'generate', 'mode': 'new', 'messages': messages,
               'max_tokens': limit, 'template_options': options}
    return command, fmt, schema, stop


# ---------------------------------------------------------------- the adapter

def native_connection_lost(exc):
    # Match the final native error, not an older transport message in a log tail.
    lines = str(exc).strip().splitlines()
    last = lines[-1] if lines else ''
    return bool(re.search(r"cluster: (?:send|receive|connect peer) \(socket (?:10050|10051|10052|10053|10054|10060|10061|10064|10065|32|104|110|111|113)\)", last)
                or last.endswith('peer disconnected; conversation must restart'))


class ChatAdapter:
    def __init__(self, controller, model=MODEL_ID):
        self.app, self.model = controller, model
        self.lock = threading.Lock()

    def info(self):
        state = self.app.status()
        cfg = self.app.saved['profiles']['front']
        phase = state['front']['phase']
        return {'service': 'illama', 'model': self.model, 'phase': phase, 'loaded': phase in ('ready', 'busy'),
                'max_context': cfg['capacity'], 'context': cfg['context'],
                'sampling': 'greedy', 'json_mode': 'prompt-and-validate', 'prefix_save': 'explicit-only',
                'timing_schema': 'illama.timings.v1', 'model_controls': ['load', 'unload']}

    def manage_model(self, action):
        # Generation owns this lock through loading and completion: never interrupt another app's request.
        if not self.lock.acquire(blocking=False):
            raise ApiError('DeepSeek is loading or generating. Retry after it finishes.', 409, 'engine_busy')
        try:
            if self.app.status()['front']['phase'] == 'busy':
                raise ApiError('DeepSeek is generating in the PC manager.', 409, 'engine_busy')
            if action == 'load': self.ensure_ready()
            elif action == 'unload': self.unload()
            else: raise ApiError('Only model load/unload is supported.')
            return self.info()
        finally:
            self.lock.release()

    def node_for_api(self):
        """The PC of the last session, else a registered one."""
        nodes = self.app.public_nodes()
        last = self.app.last_node_id
        chosen = (next((n for n in nodes if n['id'] == last), None)
                  or next((n for n in nodes if (n.get('status') or {}).get('online')), None)
                  or (nodes[0] if nodes else None))
        if chosen is None:
            raise ApiError('illama PC 관리자(PC 연결 탭)에서 함께 실행할 PC를 먼저 등록하십시오.', 503, 'engine_not_ready')
        return chosen['id']

    def ensure_ready(self):
        if (local := getattr(self.app, 'llama', None)): local.stop()   # a single-PC model gives the GPU back
        if self.app.status()['front']['phase'] in ('idle', 'failed'):
            try: self.app.start_front(self.node_for_api(), 'front')
            except Exception as exc:
                if isinstance(exc, ApiError): raise
                raise ApiError(str(exc), 503, 'engine_not_ready') from None
        deadline = time.monotonic() + 3600
        while True:
            state = self.app.status()['front']
            if state['phase'] == 'ready': return
            if state['phase'] not in ('preparing', 'loading', 'listening'):
                raise ApiError(state.get('error') or 'The engine is busy or stopped.', 503, 'engine_not_ready')
            if time.monotonic() > deadline:
                raise ApiError('Engine loading timed out.', 504, 'engine_timeout')
            time.sleep(.2)


    def unload(self):
        # Session stop releases the local and remote engine processes; the manager, worker and API stay up.
        previous = self.app.status()['front']
        peer = previous.get('node_id') if previous.get('phase') != 'idle' else None
        peer_role = 'front_runtime' if previous.get('role') == 'back' else 'runtime'
        result = self.app.stop_front()
        if result.get('warning'):
            raise ApiError(result['warning'], 502, 'remote_unload_unconfirmed')
        deadline = time.monotonic() + 60
        while True:
            state = self.app.status()
            if all(state[role]['phase'] == 'idle' for role in ('front', 'back')):
                if not peer: return
                remote = self.app.probe(peer)
                if not remote.get('online'):
                    raise ApiError('Remote model unload could not be verified.', 502, 'remote_unload_unconfirmed')
                if (remote.get(peer_role) or {}).get('phase') == 'idle': return
            if time.monotonic() >= deadline:
                raise ApiError('Model unload has not finished. Check the PC manager.', 504, 'unload_timeout')
            time.sleep(.2)

    def command(self, body, emit):
        cfg = self.app.saved['profiles']['front']
        tokenizer = self.app.front_tokenizer()
        options = body.get('template_options') or {}
        tokens = tokenizer.apply_chat_template(body['messages'], tokenize=True, add_generation_prompt=True, **options)
        if hasattr(tokens, 'keys') and 'input_ids' in tokens:
            tokens = tokens['input_ids']
        limit = self.app.status()['front'].get('context', cfg['context'])
        if len(tokens) + body['max_tokens'] > limit:
            raise ApiError('Prompt and requested output exceed the current context limit.')
        emit({'event': 'usage', 'prompt_tokens': len(tokens)})
        wire = {'action': 'generate', 'tokens': tokens, 'max_tokens': body['max_tokens']}
        completed = 0
        def event(e):   # this request runs two native commands in order: label their done events
            nonlocal completed
            if e.get('event') == 'done':
                completed += 1
                if completed > 2: raise ApiError('Unexpected native command completion.', 502, 'engine_protocol_error')
                e = dict(e, command='prompt' if completed == 1 else 'generate')
            if e.get('event') == 'token' and e.get('id') == getattr(tokenizer, 'eos_token_id', None):
                e = dict(e, eos=True)
            emit(e)
        try: self.app.command(wire, event)
        except ApiError: raise
        except Exception as exc: raise ApiError(str(exc), getattr(exc, 'status', 502), 'engine_error') from None
        if completed != 2:
            raise ApiError('Incomplete native command response.', 502, 'engine_protocol_error')

    def run(self, command, fmt, schema, stops, emit, cancelled=None):
        started = time.perf_counter()
        if not self.lock.acquire(timeout=600):
            raise ApiError('Another application is still using DeepSeek.', 429, 'engine_busy')
        try:
            acquired = time.perf_counter()
            if cancelled is not None and cancelled.is_set(): raise BrokenPipeError('API client disconnected')
            self.ensure_ready()
            if cancelled is not None and cancelled.is_set(): raise BrokenPipeError('API client disconnected')
            ready = time.perf_counter()
            tokenizer = self.app.front_tokenizer()
            think_start_id = getattr(tokenizer, 'thinking_start_id', None)
            think_end_id = getattr(tokenizer, 'thinking_end_id', None)
            in_thinking = bool((command.get('template_options') or {}).get('enable_thinking')) and think_end_id is not None
            durations, first_output, rates = {}, None, {}
            speculation = {'rounds':0, 'proposed':0, 'accepted':0, 'kept':0, 'ms':0.0, 'proposed_histogram':{}, 'accepted_histogram':{}}
            prefill = {}
            reasoning_ids, content_ids = [], []
            reasoning_text, reasoning_raw = '', ''
            text, raw, prompt_tokens, completion_tokens, cached_tokens = '', '', 0, 0, 0
            stopped = False
            hold = max((len(s) - 1 for s in stops), default=0)
            def publish_reasoning(current):
                nonlocal reasoning_text, first_output
                if not current.startswith(reasoning_text):
                    raise ApiError('Tokenizer output was not append-only.', 502, 'decode_error')
                delta, reasoning_text = current[len(reasoning_text):], current
                if delta:
                    if first_output is None: first_output = time.perf_counter()
                    emit('reasoning_content', delta)
            def publish(current, final=False):
                nonlocal text, stopped, first_output
                indexes = [current.find(s) for s in stops if s in current]
                if indexes:
                    current = current[:min(indexes)]; stopped = True
                elif not final and hold:
                    current = current[:max(0, len(current) - hold)]
                if not current.startswith(text):
                    raise ApiError('Tokenizer output was not append-only.', 502, 'decode_error')
                delta, text = current[len(text):], current
                if delta:
                    if first_output is None: first_output = time.perf_counter()
                    emit('content', delta)
            def event(e):
                nonlocal raw, reasoning_raw, prompt_tokens, completion_tokens, cached_tokens, stopped, in_thinking
                if cancelled is not None and cancelled.is_set(): raise BrokenPipeError('API client disconnected')
                if e.get('event') == 'speculation':
                    speculation['rounds'] += 1
                    speculation['method'] = e.get('method')
                    for field in ('proposed','accepted','kept','ms'): speculation[field] += e.get(field,0)
                    for field in ('proposed','accepted'):
                        histogram=speculation[field+'_histogram'];key=str(e.get(field,0));histogram[key]=histogram.get(key,0)+1
                if e.get('event') == 'done':
                    for field in ('prefill_batch','batch_auto','batch_memory_cap','draft_max'):
                        if field in e: prefill[field]=e[field]
                if e.get('event') == 'done' and e.get('command') in ('prompt', 'generate'):
                    durations[e['command']] = e.get('ms')
                    if e.get('timing'): rates[e['timing']['phase']] = e['timing']
                if e.get('event') == 'usage': prompt_tokens = e['prompt_tokens']
                if e.get('event') == 'cache': cached_tokens = e['cached_tokens']   # still in the KV from the last request
                if e.get('event') != 'token': return
                completion_tokens += 1
                if e.get('eos'):
                    if not stopped:
                        if in_thinking: publish_reasoning(reasoning_raw)
                        else: publish(raw, final=True)
                    stopped = True
                    return
                tid = e.get('id')
                if tid is not None and think_start_id is not None and tid == think_start_id and not reasoning_ids and not content_ids:
                    in_thinking = True
                    return
                if in_thinking:
                    if tid == think_end_id:
                        publish_reasoning(reasoning_raw)
                        in_thinking = False
                        return
                    if tid is not None:
                        reasoning_ids.append(tid)
                        reasoning_raw = tokenizer.decode(reasoning_ids, skip_special_tokens=True).rstrip('\ufffd')
                        if not stopped: publish_reasoning(reasoning_raw)
                    return
                if tid is not None:
                    content_ids.append(tid)
                    raw = tokenizer.decode(content_ids, skip_special_tokens=True).rstrip('\ufffd')
                else:
                    raw = e.get('text', raw)
                if not stopped: publish(raw)
            recovery_count, recovery_ms = None, None  # Native transport recovery totals are not measured here.
            self.command(command, event)
            if not stopped:
                if in_thinking: publish_reasoning(reasoning_raw)
                else: publish(raw, final=True)
            if fmt['type'] != 'text':
                try:
                    value = json.loads(text)
                    if fmt['type'] == 'json_object' and not isinstance(value, dict): raise ValueError('Expected object')
                    if schema is not None:
                        _validators().validator_for(schema)(schema).validate(value)
                except ApiError: raise
                except Exception as exc:
                    raise ApiError('Model output failed JSON validation. The engine uses prompt-based JSON, not a token grammar.', 502, 'invalid_model_json') from exc
            usage = {'prompt_tokens': prompt_tokens, 'completion_tokens': completion_tokens,
                     'total_tokens': prompt_tokens + completion_tokens,
                     'prompt_tokens_details': {'cached_tokens': cached_tokens}}
            timings = engine_timings(durations, prompt_tokens - cached_tokens, completion_tokens)
            timings['cache_n'] = cached_tokens
            measurement = {
                'schema': 'illama.timings.v1', 'engine_source': 'native_command_steady_clock',
                'engine_scope': 'both_stages_including_inter_pc_communication',
                'token_count_scope': 'native_generated_tokens_including_eos_and_stop_filtered_tokens',
                'queue_ms': (acquired - started) * 1000,
                'ready_wait_ms': (ready - acquired) * 1000,
                'request_ms': (time.perf_counter() - started) * 1000,
                'first_output_ms': None if first_output is None else (first_output - started) * 1000,
                'engine_timings_complete': all(k in timings for k in ('prompt_ms', 'predicted_ms')),
                'network_recoveries': recovery_count, 'network_recovery_ms': recovery_ms,
                'spec_rounds': speculation['rounds'], 'draft_proposed': speculation['proposed'], 'draft_accepted': speculation['accepted'],
                'speculation': dict(speculation, acceptance_rate=(speculation['accepted']/speculation['proposed'] if speculation['proposed'] else None), source='native_verified_rounds'),
                'prefill': prefill,
                'per_pc': rates,   # each PC's own compute rate (the manager's 'timing'); apps use the average
            }
            return text, reasoning_text, usage, 'stop' if stopped or completion_tokens < command['max_tokens'] else 'length', timings, measurement
        finally:
            self.lock.release()


# ---------------------------------------------------------------- HTTP (called by pc_connect's handler)

def check_loopback(handler):
    hosts = {f'127.0.0.1:{handler.server.server_port}', f'localhost:{handler.server.server_port}'}
    if handler.client_address[0] != '127.0.0.1' or handler.headers.get('Host') not in hosts or 'Origin' in handler.headers:
        raise ApiError('Only direct loopback server requests are allowed.', 403, 'forbidden')


def reply(handler, status, value):
    raw = json.dumps(value, ensure_ascii=False).encode()
    handler.send_response(status); handler.send_header('Content-Type', 'application/json; charset=utf-8')
    handler.send_header('Content-Length', str(len(raw))); handler.send_header('Cache-Control', 'no-store')
    handler.end_headers(); handler.wfile.write(raw)


def failure(handler, exc):
    reply(handler, getattr(exc, 'status', 400), {'error': {'message': str(exc), 'type': 'illama_error', 'code': getattr(exc, 'code', 'invalid_request')}})


def handle_get(adapter, handler):
    try:
        check_loopback(handler)
        info = adapter.info()
        if handler.path == '/health': return reply(handler, 200, info)
        if handler.path != '/v1/models': raise ApiError('Not found', 404)
        data = [{'id': adapter.model, 'object': 'model', 'owned_by': 'illama',
            'context_length': info['max_context'], 'status': {'value': 'loaded' if info['loaded'] else 'unloaded'},
            'x_illama': {'engine': 'ds41', 'placement': 'two-pc'},
            'capabilities': {'streaming': True, 'sampling': 'greedy', 'json': 'prompt-and-validate', 'vision': False, 'tools': False}}]
        data += local_models(adapter)
        reply(handler, 200, {'object': 'list', 'data': data})
    except Exception as exc: failure(handler, exc)


def handle_post(adapter, handler):
    model, streaming = adapter.model, False
    try:
        check_loopback(handler)
        controls = {'/v1/illama/load': 'load', '/v1/illama/unload': 'unload'}
        if handler.path not in controls and handler.path != '/v1/chat/completions': raise ApiError('Not found', 404)
        size = int(handler.headers.get('Content-Length', '0'))
        if handler.headers.get('Transfer-Encoding') or not 0 < size <= 16 * 1024 * 1024: raise ApiError('Invalid request size.', 413)
        if handler.headers.get_content_type() != 'application/json': raise ApiError('JSON body required.', 415)
        body = json.loads(handler.rfile.read(size))
        if isinstance(body, dict) and body.get('model') != model and getattr(adapter.app, 'catalog', None):
            return local_post(adapter, handler, body, controls.get(handler.path))
        if handler.path in controls:
            if not isinstance(body, dict) or set(body) != {'model'} or body['model'] != model:
                raise ApiError('Select the model reported by /v1/models.')
            return reply(handler, 200, adapter.manage_model(controls[handler.path]))
        command, fmt, schema, stops = prepare(body, model)
        identity, created = 'chatcmpl-' + uuid.uuid4().hex, int(time.time())
        meta = {'sampling': 'greedy', 'json_mode': 'prompt-and-validate', 'automatic_prefix_save': False}
        if not body.get('stream'):
            text, reasoning, usage, finish, timings, measurement = adapter.run(command, fmt, schema, stops, lambda *_: None)
            msg = {'role': 'assistant', 'content': text}
            if reasoning:
                msg['reasoning_content'] = reasoning
            return reply(handler, 200, {'id': identity, 'object': 'chat.completion', 'created': created, 'model': model,
                'choices': [{'index': 0, 'message': msg, 'finish_reason': finish}],
                'usage': usage, 'timings': timings, 'x_illama': meta | {'measurement': measurement}})
        events, disconnected = queue.Queue(maxsize=64), threading.Event()
        def put(value):
            while not disconnected.is_set():
                try: events.put(value, timeout=.2); return
                except queue.Full: pass
            raise BrokenPipeError('API client disconnected')
        def work():
            try: put(('done', adapter.run(command, fmt, schema, stops, lambda field, delta: put(('delta', (field, delta))), cancelled=disconnected)))
            except Exception as exc:
                if not disconnected.is_set(): put(('error', exc))
        thread = threading.Thread(target=work, daemon=True)
        handler.send_response(200); handler.send_header('Content-Type', 'text/event-stream; charset=utf-8')
        handler.send_header('Cache-Control', 'no-store'); handler.send_header('Connection', 'close'); handler.end_headers()
        streaming = True; handler.close_connection = True
        def sse(value):
            handler.wfile.write(('data: ' + (value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)) + '\n\n').encode()); handler.wfile.flush()
        def chunk(delta, finish=None, **extra):
            return {'id': identity, 'object': 'chat.completion.chunk', 'created': created, 'model': model,
                    'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}], **extra}
        sse(chunk({'role': 'assistant'}, x_illama=meta)); thread.start()
        try:
            while True:
                try: kind, value = events.get(timeout=5)
                except queue.Empty:
                    handler.wfile.write(b': keep-alive\n\n'); handler.wfile.flush(); continue
                if kind == 'delta':
                    field, delta = value
                    sse(chunk({field: delta}))
                elif kind == 'done':
                    _, _, usage, finish, timings, measurement = value
                    final_meta = meta | {'measurement': measurement}
                    sse(chunk({}, finish, timings=timings, x_illama=final_meta))
                    if (body.get('stream_options') or {}).get('include_usage'):
                        sse({'id': identity, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [],
                             'usage': usage, 'timings': timings, 'x_illama': final_meta})
                    sse('[DONE]'); break
                else:
                    sse({'error': {'message': str(value), 'type': 'illama_error', 'code': getattr(value, 'code', 'engine_error')}}); sse('[DONE]'); break
        finally: disconnected.set()
    except (BrokenPipeError, ConnectionResetError): pass
    except Exception as exc:
        if not streaming: failure(handler, exc)


# ---------------------------------------------------------------- single-PC models (engines.LlamaBackend)

def local_models(adapter):
    app = adapter.app
    if not getattr(app, 'catalog', None): return []
    loaded = app.llama.status()['model']
    return [{'id': m['id'], 'object': 'model', 'owned_by': 'illama', 'context_length': m['context_length'],
             'status': {'value': 'loaded' if m['id'] == loaded else 'unloaded'},
             'x_illama': {'engine': 'illama', 'arch': m['arch'], 'name': m['name'], 'size': m['size'],
                          'placement': m['placement'], 'source': m['source']},
             'capabilities': {'streaming': True, 'vision': bool(m['projector']), 'tools': True}}
            for m in sorted(app.catalog.refresh().values(), key=lambda m: m['id'])]


def local_post(adapter, handler, body, control):
    """Load / unload / chat for a model served by the single-PC llama.cpp backend.  Shares the DeepSeek adapter's
    lock: one model computes at a time on this GPU."""
    app, started, streaming = adapter.app, time.perf_counter(), False
    try:
        entry = app.catalog.get(body.get('model'))
        if entry is None: raise ApiError('Select a model reported by /v1/models.', 404, 'model_not_found')
        if not adapter.lock.acquire(timeout=600): raise ApiError('Another application is still using the GPU.', 429, 'engine_busy')
        try:
            acquired = time.perf_counter()
            if control == 'unload':
                if app.llama.status()['model'] == entry['id']: app.llama.stop()
                return reply(handler, 200, {'model': entry['id'], 'loaded': False})
            try: load_s = app.llama.ensure(entry)
            except RuntimeError as exc: raise ApiError(str(exc), 503, 'engine_not_ready') from None
            if control == 'load': return reply(handler, 200, {'model': entry['id'], 'loaded': True})
            ready = time.perf_counter()
            measurement = {'schema': 'illama.timings.v1', 'engine_source': 'illama', 'engine': 'illama',
                           'queue_ms': (acquired - started) * 1000, 'ready_wait_ms': (ready - acquired) * 1000,
                           'load_ms': load_s * 1000}
            forward = dict(body, model=entry['id'])
            try: upstream = app.llama.request('/v1/chat/completions', forward)
            except urllib.error.HTTPError as exc:
                return reply(handler, exc.code, json.loads(exc.read() or b'{}') or {'error': {'message': 'backend error'}})
            with upstream:
                if not body.get('stream'):
                    value = json.loads(upstream.read())
                    value['model'] = entry['id']
                    value['x_illama'] = {'measurement': measurement | (value.get('x_illama') or {}).get('measurement', {}) | {'request_ms': (time.perf_counter() - started) * 1000}}
                    return reply(handler, 200, value)
                handler.send_response(200); handler.send_header('Content-Type', 'text/event-stream; charset=utf-8')
                handler.send_header('Cache-Control', 'no-store'); handler.send_header('Connection', 'close'); handler.end_headers()
                streaming = True; handler.close_connection = True
                for raw in upstream:   # SSE lines; the chunk carrying timings also gets the measurement
                    line = raw.decode('utf-8', 'replace').rstrip('\r\n')
                    if line.startswith('data: {'):
                        value = json.loads(line[6:])
                        value['model'] = entry['id']
                        if value.get('timings') or value.get('usage'):
                            value['x_illama'] = {'measurement': measurement | (value.get('x_illama') or {}).get('measurement', {}) | {'request_ms': (time.perf_counter() - started) * 1000}}
                        line = 'data: ' + json.dumps(value, ensure_ascii=False)
                    handler.wfile.write((line + '\n').encode()); handler.wfile.flush()
        finally:
            adapter.lock.release()
    except Exception as exc:
        if not streaming: failure(handler, exc)
