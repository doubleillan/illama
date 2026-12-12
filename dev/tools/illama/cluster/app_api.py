"""Loopback OpenAI chat API for applications, served by the PC manager itself (127.0.0.1:19440/v1, and :19443 for
applications configured for the former separate bridge).  From illama-app-bridge/openai_api.py and ds_tokenizer.py,
calling the Controller in-process instead of over HTTP.

Requests carry complete histories. Named RAM snapshots are opt-in through illama_ram_cache; other requests keep the existing conversation behavior.  The engine uses
greedy decoding; JSON is prompted and validated, not constrained by a token grammar.
"""
import copy
import hashlib
import importlib.util
import model_reasoning
import reasoning_cache
import json
import logging
import math
from pathlib import Path
import queue
import re
import threading
import time
import urllib.error
import uuid

from deepseek_tools import ToolProtocolError, ToolOutput, request_tools, history_call, inject_tools
from incremental_decode import TokenDecoder

MODEL_ID = 'deepseek-v4.1-flash-1017-xq-v3'
PROMPT_JSON_MODEL = 'qwen3.8-flash-next-iq3_s'
API_PATHS = ('/health', '/v1/models', '/v1/chat/completions', '/v1/illama/load', '/v1/illama/unload', '/v1/illama/prepare-image', '/v1/illama/cache', '/v1/illama/count_tokens', '/v1/illama/live-control')
TOOLS = Path(__file__).resolve().parents[2]   # tools/ : illama_tokenizer.py, v41/dsv41_encoding.py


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
        st = _module('illama_illama_tokenizer', TOOLS / 'illama_tokenizer.py')
        self.encoder = _module('illama_dsv41_encoding', TOOLS / 'illama/dsv41_encoding.py')
        if folder.is_file():
            # Header only: BPE vocabulary/merges/types/pre and special IDs are
            # carried by both complete GGUFs and compact DeepSeek layer files.
            self.tok = st.Tokenizer.from_gguf(_tokenizer_gguf(folder))
        else:
            receipt = folder.parent / 'support-files.json'
            if receipt.is_file():
                wanted = {Path(row['path']).name: row['sha256'] for row in json.loads(receipt.read_text(encoding='utf-8-sig'))['files']}
                for name in ('vocab.json', 'merges.txt', 'token_type.json'):
                    if hashlib.sha256((folder / name).read_bytes()).hexdigest() != wanted.get(name):
                        raise ValueError('DeepSeek tokenizer support checksum mismatch: ' + name)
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

    def token_bytes(self, ident):
        return self.special[ident] if ident in self.special else self.tok.token_bytes(ident)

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
                                             reasoning_effort=options.get('reasoning_effort'), drop_thinking=options.get('drop_thinking', True))
        if not add_generation_prompt:
            for suffix in (self.encoder.ASSISTANT_SP_TOKEN + self.encoder.thinking_start_token,
                           self.encoder.ASSISTANT_SP_TOKEN + self.encoder.thinking_end_token):
                if value.endswith(suffix): value = value[:-len(suffix)]; break
        result = self.encode(value) if tokenize else value
        return {'input_ids': result} if return_dict else result


def _tokenizer_gguf(source):
    """A local execution reference uses its first original GGUF's metadata."""
    source = Path(source)
    with source.open('rb') as stream:
        marker = stream.read(22)
        if marker[:4] == b'GGUF': return source
        if marker != b'ILLAMA_MODEL_PARTS_V1\n':
            raise ValueError('DeepSeek tokenizer source is not a GGUF or model reference: ' + str(source))
        first = stream.readline(32769)
    if not first or len(first) > 32768:
        raise ValueError('DeepSeek model reference has no bounded first GGUF path')
    original = Path(first.decode('utf-8').strip())
    if not original.is_absolute(): original = source.parent / original
    return original


def load_tokenizer(folder):
    folder = Path(folder)
    if folder.is_file(): return DeepSeekTokenizer(folder)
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


IMAGE_UNSUPPORTED = '현재 DeepSeek 실행 경로는 이미지를 지원하지 않습니다. 이미지를 제거하거나 이미지 지원 모델을 선택하십시오.'


def messages_for_template(value):
    if not isinstance(value, list) or not value or len(value) > 10000:
        raise ApiError('messages must be a nonempty list of at most 10000 turns.')
    result, pending = [], set()
    for message in value:
        if not isinstance(message, dict) or message.get('role') not in ('system', 'developer', 'user', 'assistant', 'tool'):
            raise ApiError('Unsupported message role.')
        role = 'system' if message['role'] == 'developer' else message['role']
        content = message.get('content')
        calls = message.get('tool_calls') or []
        if isinstance(content, list):
            if any(not isinstance(p,dict) or p.get('type') not in ('text','image_url','input_image','image') or p.get('type')=='text' and not isinstance(p.get('text'),str) for p in content):
                raise ApiError('Invalid message content block.')
            if any(p['type']!='text' for p in content):
                if role!='user':raise ApiError('이미지는 사용자 메시지에 첨부하십시오.')
                from model_frontend import _image_source
                # The official encoder inserts placeholders; literal tokens in user text remain forbidden.
                content=[{'type':'text','text':p['text']} if p['type']=='text' else
                         {'type':'image_url','image_url':{'url':_image_source(p)}} for p in content]
            else:content=''.join(p['text'] for p in content)
        if content is None and role == 'assistant' and calls:
            content = ''
        if not isinstance(content, str) and not (role=='user' and isinstance(content,list)):
            raise ApiError('Message content must be text (assistant tool-call content may be null).')
        if message.get('function_call'):
            raise ApiError('Use tool_calls instead of legacy function_call.')
        row = {'role': role, 'content': content}
        if role == 'tool':
            ident = message.get('tool_call_id')
            if not isinstance(ident, str) or ident not in pending:
                raise ApiError('Tool result must match a pending assistant tool_call_id.')
            pending.remove(ident)
            row['tool_call_id'] = ident
        else:
            if pending:
                raise ApiError('Every assistant tool call needs a tool result before the next message.')
            if calls:
                if role != 'assistant' or not isinstance(calls, list) or len(calls) > 256:
                    raise ApiError('tool_calls must be an assistant function-call array.')
                try: row['tool_calls'] = [history_call(c) for c in calls]
                except ToolProtocolError as exc: raise ApiError(str(exc)) from exc
                for call in row['tool_calls']:
                    if call['id'] in pending: raise ApiError('Duplicate assistant tool_call id.')
                    pending.add(call['id'])
            if role == 'assistant' and message.get('reasoning_content') is not None:
                if not isinstance(message['reasoning_content'], str): raise ApiError('reasoning_content must be text.')
                row['reasoning_content'] = message['reasoning_content']
        if role == 'system' and result and result[-1]['role'] == 'system':
            result[-1]['content'] += '\n\n' + content
        else:
            result.append(row)
    if pending: raise ApiError('Missing tool results for assistant tool calls.')
    if not any(m['role'] == 'user' for m in result):
        raise ApiError('At least one user message is required.')
    return result


def _validators():
    try:
        from jsonschema import validators
    except ImportError:
        raise ApiError('JSON schema responses need the jsonschema package in the manager\'s Python environment.', 501, 'unsupported') from None
    return validators


def response_schema(fmt):
    if not isinstance(fmt, dict) or fmt.get('type') not in ('text', 'json_object', 'json_schema'):
        raise ApiError('Unsupported response_format.')
    schema = None
    if fmt['type'] == 'json_schema':
        spec = fmt.get('json_schema')
        schema = spec.get('schema') if isinstance(spec, dict) else None
        if not isinstance(schema, dict):
            raise ApiError('json_schema.schema must be an object.')
        def local_refs(value):   # never resolve a caller-supplied schema URL over the network
            if isinstance(value, dict):
                if any(k in value and not str(value[k]).startswith('#') for k in ('$ref', '$dynamicRef', '$recursiveRef')):
                    raise ApiError('Only local JSON schema references are supported.')
                for v in value.values(): local_refs(v)
            elif isinstance(value, list):
                for v in value: local_refs(v)
        local_refs(schema)
        _validators().validator_for(schema).check_schema(schema)
    return schema


def json_instruction(fmt):
    if fmt['type'] == 'json_object':
        return 'Return only one valid JSON object. Do not include Markdown fences or commentary.'
    return ('Return only valid JSON. Do not include Markdown fences or commentary.\nMatch this JSON schema: '
            + json.dumps(fmt['json_schema']['schema'], ensure_ascii=False))


def validate_json_output(text, fmt, schema, *, allow_fence=False, finish=None):
    # Only remove a single complete Markdown wrapper. Never guess missing JSON,
    # extract a convenient object from commentary, or relax schema validation.
    if allow_fence:
        lines = text.strip().splitlines()
        if len(lines) >= 3 and lines[0].strip().lower() in ('```', '```json') and lines[-1].strip() == '```':
            text = '\n'.join(lines[1:-1]).strip()
    def reject_constant(value):
        raise ValueError('Invalid JSON constant')
    reason = ''
    try:
        value = json.loads(text, parse_constant=reject_constant)
        if fmt['type'] == 'json_object' and not isinstance(value, dict):
            reason = 'expected a JSON object'
            raise ValueError(reason)
        if schema is not None:
            _validators().validator_for(schema)(schema).validate(value)
    except ApiError: raise
    except Exception as exc:
        # Do not include model text, values, or user-provided property names.
        if isinstance(exc, json.JSONDecodeError):
            reason = f'JSON syntax error at line {exc.lineno}, column {exc.colno}'
        elif hasattr(exc, 'validator'):
            reason = 'JSON Schema constraint failed: ' + str(exc.validator)
        elif not reason:
            reason = 'invalid JSON value or schema validation failure'
        if finish in ('length', 'stop', 'tool_calls'):
            reason += '; finish_reason=' + finish
        if finish == 'length':
            reason += '; output token limit reached, increase the output budget'
        raise ApiError('Model output failed JSON validation (' + reason + '). The engine uses prompt-based JSON, not a token grammar.', 502, 'invalid_model_json') from exc
    return text


def prepare(body, model):
    if not isinstance(body, dict) or body.get('model') != model:
        raise ApiError('Select the model reported by /v1/models.', 404, 'model_not_found')
    if type(body.get('n', 1)) is not int or body.get('n', 1) != 1:
        raise ApiError('Only one completion (n=1) is supported.')
    if body.get('functions'):
        raise ApiError('Use tools instead of legacy functions.')
    try: tools, tool_choice = request_tools(body)
    except ToolProtocolError as exc: raise ApiError(str(exc)) from exc
    limit = body.get('max_completion_tokens', body.get('max_tokens', 4096))
    if isinstance(limit, bool) or not isinstance(limit, int) or not (limit == -1 or 1 <= limit <= 1048576):
        raise ApiError('max_tokens must be between 1 and 1048576.')
    if not isinstance(body.get('stream', False), bool):
        raise ApiError('stream must be a boolean.')
    messages = messages_for_template(body.get('messages'))
    fmt = body.get('response_format') or {'type': 'text'}
    schema = response_schema(fmt)
    if fmt['type'] != 'text':
        messages = messages_for_template([{'role': 'system', 'content': json_instruction(fmt)}] + messages)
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
        elif type(effort) is int and model_reasoning.MOE_EFFORT_RANGE['min'] <= effort <= model_reasoning.MOE_EFFORT_RANGE['max']:
            thinking = True
        else:
            raise ApiError('Unsupported reasoning_effort.')
    options = {'thinking': thinking, 'enable_thinking': thinking}
    template = body.get('chat_template_kwargs') or {}
    if not isinstance(template, dict): raise ApiError('chat_template_kwargs must be an object.')
    if 'drop_thinking' in template:
        if type(template['drop_thinking']) is not bool: raise ApiError('drop_thinking must be a boolean.')
        options['drop_thinking'] = template['drop_thinking']
    if effort is not None:
        options['reasoning_effort'] = effort
    if tools:
        messages = inject_tools(messages, tools, tool_choice, body.get('parallel_tool_calls', True))
    import illama_vision
    image_sources=illama_vision.sources(body.get('messages',[]))
    command = {'action': 'generate', 'mode': 'new', '_image_sources':image_sources, 'messages': messages,
               'max_tokens': limit, 'template_options': options}
    if body.get('illama_capture_reasoning') is True:
        command['_capture_reasoning'] = True
        if body.get('illama_live_id'):
            command.update(illama_live_id=body['illama_live_id'], illama_tps_limit=body.get('illama_tps_limit',0))
        if 'illama_reasoning_slot' in body:
            slot = body['illama_reasoning_slot']
            if not isinstance(slot, str) or not reasoning_cache.SLOT.fullmatch(slot):
                raise ApiError('Invalid reasoning cache slot.')
            command['_reasoning_slot'] = slot
    if 'illama_continue_reasoning' in body:
        resume = body['illama_continue_reasoning']
        last = messages[-1]
        if not isinstance(resume, dict) or last['role'] != 'assistant' or last['content'].strip() or not last.get('reasoning_content'):
            raise ApiError('Reasoning continuation requires an unfinished final assistant message.')
        command['_resume_reasoning'] = resume
    if tools:
        command['tools'] = tools
        command['tool_choice'] = tool_choice
        command['parallel_tool_calls'] = body.get('parallel_tool_calls', True)
    return command, fmt, schema, stop


def deepseek_input(tokenizer, command):
    """Return the original generation prompt, its assistant prefix and the initial channel."""
    options = command.get('template_options') or {}
    messages = command['messages']
    thinking = bool(options.get('enable_thinking'))
    resume = command.get('_resume_reasoning')
    if resume:
        prompt, generated = resume.get('prompt'), resume.get('generated')
        if (type(resume.get('thinking')) is not bool or not isinstance(prompt, list) or not prompt
                or not isinstance(generated, list) or len(prompt) + len(generated) > 1048576):
            raise ApiError('Invalid reasoning checkpoint.')
        vocab_size = len(tokenizer.tok.tokens)
        for part in (prompt, generated):
            if any(type(t) is not int or not 0 <= t < vocab_size for t in part):
                raise ApiError('Reasoning checkpoint contains an invalid token.')
        return prompt, generated, resume['thinking']
    generated = []
    if resume is not None:
        # Older or interrupted chats only have text. Encode it literally inside the still-open turn.
        thought = messages[-1]['reasoning_content']
        generated = tokenizer.tok.encode(thought, parse_special=False, plain=[(0, len(thought))])
        messages = messages[:-1]
        thinking = True
        options = dict(options, enable_thinking=True, thinking=True)
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, **options)
    if hasattr(prompt, 'keys') and 'input_ids' in prompt:
        prompt = prompt['input_ids']
    return prompt, generated, thinking


# ---------------------------------------------------------------- the adapter

def native_connection_lost(exc):
    # Match the final native error, not an older transport message in a log tail.
    lines = str(exc).strip().splitlines()
    last = lines[-1] if lines else ''
    return bool(re.search(r"cluster: (?:send|receive|connect peer) \(socket (?:10050|10051|10052|10053|10054|10060|10061|10064|10065|32|104|110|111|113)\)", last)
                or last.endswith('peer disconnected; conversation must restart'))


class _AdapterRWLock:
    """Exclusive writer lock by default, plus keyed shared slots for concurrent llama.cpp inference."""
    def __init__(self):
        self._cond = threading.Condition(threading.Lock())
        self._exclusive = False
        self._waiting_exclusive = 0
        self._shared = 0
        self._shared_key = None

    def acquire(self, blocking=True, timeout=-1):
        with self._cond:
            if not blocking:
                if self._exclusive or self._shared > 0:
                    return False
                self._exclusive = True
                return True
            deadline = None if timeout is None or timeout < 0 else time.monotonic() + timeout
            self._waiting_exclusive += 1
            try:
                while self._exclusive or self._shared > 0:
                    if deadline is not None:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            return False
                        self._cond.wait(rem)
                    else:
                        self._cond.wait()
                self._exclusive = True
                return True
            finally:
                self._waiting_exclusive -= 1

    def release(self):
        with self._cond:
            if not self._exclusive:
                raise RuntimeError('release unlocked exclusive lock')
            self._exclusive = False
            self._cond.notify_all()

    def acquire_shared(self, blocking=True, timeout=-1, max_shared=1, key=None):
        limit = max(1, int(max_shared or 1))
        with self._cond:
            def _can_enter():
                if self._exclusive or self._waiting_exclusive > 0:
                    return False
                if self._shared == 0:
                    return True
                return self._shared < limit and (key is None or self._shared_key is None or self._shared_key == key)
            if not blocking:
                if not _can_enter():
                    return False
                self._shared += 1
                if self._shared == 1:
                    self._shared_key = key
                return True
            deadline = None if timeout is None or timeout < 0 else time.monotonic() + timeout
            while not _can_enter():
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        return False
                    self._cond.wait(rem)
                else:
                    self._cond.wait()
            self._shared += 1
            if self._shared == 1:
                self._shared_key = key
            return True

    def release_shared(self):
        with self._cond:
            if self._shared <= 0:
                raise RuntimeError('release unlocked shared lock')
            self._shared -= 1
            if self._shared == 0:
                self._shared_key = None
            self._cond.notify_all()


class ChatAdapter:
    def __init__(self, controller, model=MODEL_ID):
        self.app, self.model = controller, model
        self.lock = _AdapterRWLock()
        self.loaded_signature = None

    def info(self):
        state = self.app.status()
        cfg = self.app.saved['profiles']['front']
        phase = state['front']['phase']
        return {'service': 'illama', 'model': self.model, 'phase': phase, 'loaded': phase in ('ready', 'busy'),
                'max_context': cfg['capacity'], 'context': cfg['context'],
                'sampling': 'greedy', 'json_mode': 'prompt-and-validate', 'prefix_save': 'explicit-only',
                'timing_schema': 'illama.timings.v1', 'model_controls': ['load', 'unload']}

    def manage_model(self, action, layout=None):
        """layout: a DeepSeek layer layout (a chimera preset of DeepSeek files); None: the two-PC run"""
        # Generation owns this lock through loading and completion: never interrupt another app's request.
        if not self.lock.acquire(blocking=False):
            raise ApiError('DeepSeek is loading or generating. Retry after it finishes.', 409, 'engine_busy')
        try:
            if self.app.status()['front']['phase'] == 'busy':
                raise ApiError('DeepSeek is generating in the PC manager.', 409, 'engine_busy')
            if action == 'load': self.ensure_ready(layout)
            elif action == 'unload':
                if (getattr(self.app, 'layout_session', lambda: None)() or None) == layout: self.unload()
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

    def load_signature(self, layout=None):
        saved=self.app.saved
        return json.dumps({'profiles':saved['profiles'],
            'settings':self.app.local_model_settings(layout or MODEL_ID),
            'vision_mode':bool(getattr(self.app,'_vision_mode',False)),
            'request_context':getattr(self.app,'_api_context_override',None),
            'layout':saved.get('chimera_presets',{}).get(layout) or saved.get('layer_layouts',{}).get(layout)},
            sort_keys=True, default=str)

    def ensure_ready(self, layout=None, context=None):
        previous=getattr(self.app,"_api_context_override",None)
        self.app._api_context_override=context
        try:
            signature=self.load_signature(layout)
            # Validate selected modules before releasing the current GPU session.
            if hasattr(self.app, 'run_profile'):
                self.app.run_profile('front',self.app.local_model_settings(layout or MODEL_ID))
            if (local := getattr(self.app, 'llama', None)): local.stop()   # a single-PC model gives the GPU back
            running = getattr(self.app, 'layout_session', lambda: None)()
            if self.app.status()['front']['phase'] not in ('idle', 'failed') and (running != layout or self.loaded_signature != signature):
                self.unload()   # another DeepSeek layout (or the two-PC run) holds the engine: this one replaces it
            if self.app.status()['front']['phase']=='failed':self.unload()
            import illama_vision
            if self.app.status()['front']['phase'] not in ('idle','failed') and not illama_vision.ds_resident_ready(self,layout):self.unload()
            illama_vision.ds_ensure_resident(self,layout)
            if self.app.status()['front']['phase'] in ('idle', 'failed'):
                try: self.app.start_layout(layout) if layout else self.app.start_front(self.node_for_api(), 'front')
                except Exception as exc:
                    illama_vision.close_resident()
                    if isinstance(exc, ApiError): raise
                    raise ApiError(str(exc), 503, 'engine_not_ready') from None
            deadline = time.monotonic() + 3600
            while True:
                state = self.app.status()['front']
                if state['phase'] == 'ready':
                    self.loaded_signature = signature
                    return
                if state['phase'] not in ('preparing', 'loading', 'listening'):
                    illama_vision.close_resident()
                    raise ApiError(state.get('error') or 'The engine is busy or stopped.', 503, 'engine_not_ready')
                if time.monotonic() > deadline:
                    illama_vision.close_resident()
                    raise ApiError('Engine loading timed out.', 504, 'engine_timeout')
                time.sleep(.2)
        finally:
            self.app._api_context_override=previous

    def unload(self):
        # Session stop releases the local and remote engine processes; the manager, worker and API stay up.
        import illama_vision
        illama_vision.close_all_resident()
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
        prompt, generated, thinking = deepseek_input(tokenizer, body)
        if body.get('_capture_reasoning'):
            body['_checkpoint_prompt'] = prompt
        if '_resume_reasoning' in body:
            emit({'event': 'reasoning_prefix', 'tokens': generated, 'thinking': thinking})
        import illama_vision
        artifacts=body.get('_vision_artifacts',())
        tokens,positions=illama_vision.expand(prompt,artifacts)
        if generated:
            tokens = tokens + generated
        limit = self.app.status()['front'].get('context', cfg['context'])
        if body['max_tokens']==-1:body['max_tokens']=max(1,limit-len(tokens)-1)
        if len(tokens) + body['max_tokens'] > limit:
            if '_resume_reasoning' in body:
                raise ApiError(f"출력 컨텍스트 {body['max_tokens']:,}토큰을 사용하려면 이전 문맥 {len(tokens):,}토큰을 포함해 "
                               f"총 {len(tokens) + body['max_tokens']:,}토큰이 필요합니다. 현재 실행 한도는 {limit:,}토큰입니다.")
            raise ApiError('Prompt and requested output exceed the current context limit.')
        emit({'event': 'usage', 'prompt_tokens': len(tokens)})
        wire = {'action': 'generate', 'tokens': tokens, 'max_tokens': body['max_tokens']}
        if body.get('illama_live_id'):
            wire.update(illama_live_id=body['illama_live_id'],illama_tps_limit=body.get('illama_tps_limit',0),stop_thinking=body.get('_stop_thinking', thinking))
        if generated:
            wire['reasoning_replay_from'] = len(tokens) - len(generated)
        if body.get('_reasoning_slot'):
            wire['reasoning_slot'] = body['_reasoning_slot']
            wire['stop_thinking'] = body.get('_stop_thinking', thinking)
            wire['reasoning_kv'] = (body.get('_resume_reasoning') or {}).get('kv')
        if body.get('_stop_sequences'):
            # Carry the policy to the PC that owns generation, including relayed sessions.
            wire.update(stop=body['_stop_sequences'], stop_thinking=body.get('_stop_thinking', thinking),
                        stop_keep_special=bool(body.get('tools')))
        if body.get('_ram_cache'):
            wire['_ram_cache']=body['_ram_cache']
            prefix=tokenizer.apply_chat_template(body['messages'][:-1],tokenize=True,add_generation_prompt=False,**body['template_options'])
            if hasattr(prefix,'keys') and 'input_ids' in prefix:prefix=prefix['input_ids']
            stable=0
            for before,after in zip(prefix,tokens):
                if before!=after:break
                stable+=1
            wire['_ram_prefix_tokens']=min(stable,len(tokens)-1)
        completed = 0
        def event(e):   # this request runs two native commands in order: label their done events
            nonlocal completed
            if e.get('event') == 'reasoning_cache':
                body.setdefault('_disk_cache', {})[e['action']] = {k: v for k, v in e.items() if k not in ('event', 'action')}
                return
            if e.get('event') == 'done':
                completed += 1
                if completed > 2: raise ApiError('Unexpected native command completion.', 502, 'engine_protocol_error')
                e = dict(e, command='prompt' if completed == 1 else 'generate')
            if e.get('event') == 'token' and e.get('id') == getattr(tokenizer, 'eos_token_id', None):
                e = dict(e, eos=True)
            emit(e)
        try:
            with illama_vision.ds_mapping(artifacts,positions) as mapped:
                if mapped:wire.update(image_mapping=mapped,image_key=body.get('_vision_key'))
                self.app.command(wire, event)
                if wire.get('_ram_receipt'):body['_ram_receipt']=wire['_ram_receipt']
        except ApiError: raise
        except Exception as exc: raise ApiError(str(exc), getattr(exc, 'status', 502), 'engine_error') from None
        if completed != 2:
            raise ApiError('Incomplete native command response.', 502, 'engine_protocol_error')

    def run(self, command, fmt, schema, stops, emit, cancelled=None, layout=None):
        started = time.perf_counter()
        if not self.lock.acquire(timeout=600):
            raise ApiError('Another application is still using DeepSeek.', 429, 'engine_busy')
        try:
            acquired = time.perf_counter()
            if cancelled is not None and cancelled.is_set(): raise BrokenPipeError('API client disconnected')
            import illama_vision
            key,artifacts=illama_vision.ds_prepare(self,command,layout,lambda phase,data=None:self.app.vision_trace(phase,data))
            command['_vision_key']=key;command['_vision_artifacts']=artifacts
            self.ensure_ready(layout,context=command.get('_engine_context'))
            if cancelled is not None and cancelled.is_set(): raise BrokenPipeError('API client disconnected')
            ready = time.perf_counter()
            tokenizer = self.app.front_tokenizer()
            think_start_id = getattr(tokenizer, 'thinking_start_id', None)
            think_end_id = getattr(tokenizer, 'thinking_end_id', None)
            in_thinking = bool((command.get('template_options') or {}).get('enable_thinking')) and think_end_id is not None
            initial_thinking = in_thinking
            recorded = [] if command.get('_capture_reasoning') else None
            durations, first_output, rates = {}, None, {}
            speculation = {'rounds':0, 'proposed':0, 'accepted':0, 'kept':0, 'ms':0.0, 'proposed_histogram':{}, 'accepted_histogram':{}, 'by_method':{}}
            prefill = {}
            reasoning_decoder = TokenDecoder(tokenizer, skip_special_tokens=True)
            content_decoder = TokenDecoder(tokenizer, skip_special_tokens=not bool(command.get('tools')))
            reasoning_seen, content_seen = False, False
            injected_tokens = 0
            reasoning_text, reasoning_raw = '', ''
            text, raw, prompt_tokens, completion_tokens, cached_tokens = '', '', 0, 0, 0
            stopped = False
            tool_output = ToolOutput(tokenizer.encoder, command['tools'], command['tool_choice'], command['parallel_tool_calls']) if command.get('tools') else None
            tool_raw = ''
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
                nonlocal text, stopped, first_output, tool_raw, recorded
                indexes = [current.find(s) for s in stops if s in current]
                if indexes:
                    current = current[:min(indexes)]; stopped = True
                elif not final and hold:
                    current = current[:max(0, len(current) - hold)]
                if tool_output is not None:
                    tool_raw = current
                    try: current = tool_output.visible(current, final=final)
                    except ToolProtocolError as exc: raise ApiError(str(exc), 502, 'invalid_tool_call') from exc
                if not current.startswith(text):
                    raise ApiError('Tokenizer output was not append-only.', 502, 'decode_error')
                delta, text = current[len(text):], current
                if delta:
                    if recorded is not None and delta.strip():
                        recorded = None
                    if first_output is None: first_output = time.perf_counter()
                    emit('content', delta)
            def feed_token(tid, fallback=None, prior=False):
                nonlocal in_thinking, reasoning_seen, content_seen, reasoning_raw, raw
                if tid is not None and tid == think_start_id and not reasoning_seen and not content_seen:
                    in_thinking = True
                elif in_thinking:
                    if tid == think_end_id:
                        if not prior: publish_reasoning(reasoning_raw)
                        in_thinking = False
                    elif tid is not None:
                        reasoning_seen = True
                        delta = reasoning_decoder.feed(tid)
                        if not prior:
                            reasoning_raw += delta
                            if not stopped: publish_reasoning(reasoning_raw)
                elif tid is not None:
                    content_seen = True
                    delta = content_decoder.feed(tid)
                    if not prior:
                        raw += delta
                        if not stopped: publish(raw)
                elif fallback is not None and not prior:
                    raw = fallback
                    if not stopped: publish(raw)

            def event(e):
                nonlocal prompt_tokens, completion_tokens, cached_tokens, stopped, in_thinking, initial_thinking
                if cancelled is not None and cancelled.is_set(): raise BrokenPipeError('API client disconnected')
                if e.get('event') == 'reasoning_prefix':
                    in_thinking = initial_thinking = e['thinking']
                    for tid in e['tokens']:
                        feed_token(tid, prior=True)
                    command['_stop_thinking'] = in_thinking
                    if recorded is not None:
                        recorded.extend(e['tokens'])
                    return
                if e.get('event') == 'speculation':
                    speculation['rounds'] += 1
                    method=e.get('method')
                    previous=speculation.get('method')
                    speculation['method']=method if previous in (None,method) else 'mixed'
                    arm=speculation['by_method'].setdefault(method,{'rounds':0,'proposed':0,'accepted':0,'ms':0.0})
                    arm['rounds']+=1
                    for field in ('proposed','accepted','ms'):arm[field]+=e.get(field,0)
                    for field in ('proposed','accepted','kept','ms'): speculation[field] += e.get(field,0)
                    for field in ('proposed','accepted'):
                        histogram=speculation[field+'_histogram'];key=str(e.get(field,0));histogram[key]=histogram.get(key,0)+1
                if e.get('event') == 'done':
                    for field in ('prefill_batch','batch_auto','batch_memory_cap','draft_max'):
                        if field in e: prefill[field]=e[field]
                if e.get('event') in ('done','progress') and e.get('command') in ('prompt','append','generate'):
                    phase='prompt' if e['command']=='append' else e['command']
                    durations[phase] = e.get('ms')
                    if e.get('timing'): rates[e['timing']['phase']] = e['timing']
                    processed=e.get('processed_tokens',max(0,prompt_tokens-cached_tokens)) if phase=='prompt' else max(0,prompt_tokens-cached_tokens)
                    live=engine_timings(durations,processed,completion_tokens)
                    live['cache_n']=cached_tokens
                    payload_metrics={'timings':live,'x_illama':{'measurement':{
                        'schema':'illama.timings.v1','engine_source':'native_command_steady_clock',
                        'partial':True,'per_pc':dict(rates)}}}
                    if phase=='prompt' and e.get('event')=='progress':
                        total_tok = e.get('total_tokens') or prompt_tokens or (processed + cached_tokens)
                        payload_metrics['prompt_progress'] = {
                            'total': total_tok, 'cache': cached_tokens,
                            'processed': min(total_tok, cached_tokens + processed) if total_tok else (cached_tokens + processed),
                            'time_ms': durations.get('prompt') or 0.0,
                        }
                    emit('_metrics', payload_metrics)
                if e.get('event') == 'usage': prompt_tokens = e['prompt_tokens']
                if e.get('event') == 'cache': cached_tokens = e['cached_tokens']   # still in the KV from the last request
                if e.get('event') == 'forced_thought':
                    emit('_metrics', {'x_illama':{'forced_thought':{k:e[k] for k in ('id','text','done')}}})
                if e.get('event') != 'token': return
                nonlocal injected_tokens
                if e.get('injected'): injected_tokens += 1
                else: completion_tokens += 1
                if e.get('eos'):
                    if not stopped:
                        if in_thinking: publish_reasoning(reasoning_raw)
                        else: publish(raw, final=True)
                    # For a natural end inside reasoning, resume on the answer side.
                    # Replaying greedy generation immediately before EOS would select EOS again.
                    if recorded is not None and in_thinking and think_end_id is not None:
                        recorded.append(think_end_id)
                    stopped = True
                    return
                tid = e.get('id')
                if recorded is not None and tid is not None:
                    recorded.append(tid)
                if not e.get('forced'): feed_token(tid, e.get('text'))
            recovery_count, recovery_ms = None, None  # Native transport recovery totals are not measured here.
            command['_stop_sequences'] = stops
            self.command(command, event)
            if not stopped:
                if in_thinking: publish_reasoning(reasoning_raw)
                else: publish(raw, final=True)
            finish_reason = 'stop' if stopped or completion_tokens < command['max_tokens'] else 'length'
            if recorded is not None and reasoning_seen and not text.strip() and '_checkpoint_prompt' in command:
                command['_reasoning_checkpoint'] = {'prompt': command['_checkpoint_prompt'], 'generated': recorded,
                                                    'thinking': initial_thinking}
                saved = (command.get('_disk_cache') or {}).get('save') or {}
                if saved.get('name') and finish_reason == 'length':
                    command['_reasoning_checkpoint']['kv'] = saved['name']
            calls = []
            if tool_output is not None:
                try: final_text, calls = tool_output.finish(tool_raw, finish_reason)
                except ToolProtocolError as exc: raise ApiError(str(exc), 502, 'invalid_tool_call') from exc
                if final_text != text:
                    if not final_text.startswith(text): raise ApiError('Tool response content was not append-only.', 502, 'decode_error')
                    emit('content', final_text[len(text):])
                    text = final_text
                if calls:
                    for call in calls: call['id'] = 'call_' + uuid.uuid4().hex
                    command['_tool_calls'] = calls
                    emit('tool_calls', [dict(index=i, **call) for i, call in enumerate(calls)])
                    finish_reason = 'tool_calls'
            if fmt['type'] != 'text' and not calls:
                validate_json_output(text, fmt, schema)
            usage = {'prompt_tokens': prompt_tokens, 'completion_tokens': completion_tokens,
                     'total_tokens': prompt_tokens + completion_tokens + injected_tokens,
                     **({'injected_tokens':injected_tokens} if injected_tokens else {}),
                     'prompt_tokens_details': {'cached_tokens': cached_tokens}}
            receipt=command.get('_ram_receipt') or {}
            if receipt.get('prefix_prefill_ms') is not None and durations.get('prompt') is not None:
                durations['prompt']+=receipt['prefix_prefill_ms']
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
            if command.get('_disk_cache'):
                measurement['reasoning_cache'] = command['_disk_cache']
            return text, reasoning_text, usage, finish_reason, timings, measurement
        finally:
            command.pop('_vision_artifacts',None)
            command.pop('_stop_sequences',None)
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


def native_model_label(adapter):
    """Keep the historical routing ID; display the managed model folder name."""
    import engines
    import standalone_layout as layout
    path = adapter.app.saved.get('profiles', {}).get('front', {}).get('model', '')
    return engines.model_folder(layout.asset(path)) if path else None


def handle_get(adapter, handler):
    try:
        check_loopback(handler)
        info = adapter.info()
        if handler.path == '/health': return reply(handler, 200, info)
        if handler.path == '/v1/illama/vision-cache':
            import illama_vision
            return reply(handler, 200, illama_vision.cache_status())
        if handler.path != '/v1/models': raise ApiError('Not found', 404)
        data = [{'id': adapter.model, 'object': 'model', 'owned_by': 'illama',
            'context_length': info['max_context'], 'status': {'value': 'loaded' if info['loaded'] else 'unloaded'},
            'reasoning_effort':model_reasoning.capabilities({'engine':'moe'}),
            'x_illama': {'engine': 'moe', 'placement': 'two-pc', 'name': native_model_label(adapter) or adapter.model},
            'capabilities': {'streaming': True, 'sampling': 'greedy', 'json': 'prompt-and-validate', 'vision': ds_vision_configured(adapter.app,MODEL_ID), 'vision_supported':ds_vision_configured(adapter.app,MODEL_ID), 'vision_sequential':True, 'tools': True}}]
        data += local_models(adapter)
        reply(handler, 200, {'object': 'list', 'data': data})
    except Exception as exc: failure(handler, exc)


def _parallel_slots_for(app, entry):
    if not isinstance(entry, dict) or entry.get('engine', 'llama') != 'llama' or entry.get('native_config') or entry.get('recipe_rows') or entry.get('recipe_base'):
        return 1
    try:
        saved = int((app.local_model_settings(entry['id']) or {}).get('parallel-slots') or 0)
        if saved > 1:
            return max(1, min(8, saved))
        if app.llama.status().get('model') == entry['id']:
            return max(1, min(8, int(getattr(app.llama, 'loaded_parallel_slots', 1) or 1)))
        return 1
    except (TypeError, ValueError):
        return 1


def count_input_tokens(adapter,body):
    """Tokenize the generation input; never load weights, prefill, generate or touch KV slots."""
    if not isinstance(body,dict) or not isinstance(body.get('model'),str):raise ApiError('A model and messages are required.')
    app=adapter.app;model=body['model'];entry=app.catalog.get(model) if getattr(app,'catalog',None) else None
    use_shared=bool(entry and entry.get('engine','llama')=='llama' and not entry.get('native_config') and model!=adapter.model)
    if use_shared:
        if not adapter.lock.acquire_shared(blocking=False,max_shared=64,key=model):raise ApiError('Inference is in progress.',409,'engine_busy')
    else:
        if not adapter.lock.acquire(blocking=False):raise ApiError('Inference is in progress.',409,'engine_busy')
    try:
        # Multimodal expansion requires a separate encoder; do not run one as a side effect of counting.
        import illama_vision
        if illama_vision.sources(body.get('messages',[])):
            raise ApiError('Image token counting is not supported.',501,'token_count_unsupported')
        reserve=0
        if model==adapter.model or (entry and entry.get('engine')=='moe'):
            front=app.status()['front']
            layout=None if model==adapter.model else model
            if getattr(app,'layout_session',lambda:None)()!=layout or front.get('phase')!='ready' or not adapter.loaded_signature:
                raise ApiError('Selected model is not ready.',409,'token_count_model_changed')
            command,_,_,_=prepare(body,model)
            prompt,generated,_=deepseek_input(app.front_tokenizer(),command)
            size=len(prompt)+len(generated);limit=front.get('context',app.saved['profiles']['front']['context']);source='moe'
        else:
            backend=app.llama
            if entry is None:raise ApiError('Select a model reported by /v1/models.',404,'model_not_found')
            if backend.status().get('model')!=model:raise ApiError('Selected model is not loaded.',409,'token_count_model_changed')
            native=getattr(backend,'native',None)
            if native is not None:
                size=native.count_tokens(body);limit=native.capacity;reserve=8;source='native'
            else:
                # These flags match tokenize_input_prompts(..., true, true, ...) in generation.
                with backend.request('/apply-template',body) as response:rendered=json.load(response)['prompt']
                with backend.request('/tokenize',{'content':rendered,'add_special':True,'parse_special':True}) as response:tokens=json.load(response)['tokens']
                if not isinstance(tokens,list):raise ApiError('Invalid tokenizer response.',502,'token_count_invalid_response')
                size=len(tokens);limit=backend.loaded_context;source='llama.cpp'
        return {'object':'illama.input_tokens','model':model,'input_tokens':size,'method':'tokenizer',
                'includes_template':True,'context_reserve_tokens':reserve,'context_limit_tokens':limit,'tokenizer_source':source}
    finally:
        if use_shared:adapter.lock.release_shared()
        else:adapter.lock.release()


def live_control(adapter, body):
    import live_input
    if not isinstance(body, dict) or not isinstance(body.get('model'), str):
        raise ApiError('A model and live control are required.')
    app = adapter.app
    model, job, action = (body.get(k) for k in ('model', 'job', 'action'))
    entry = app.catalog.get(model) if getattr(app, 'catalog', None) else None
    if model != adapter.model and entry is None:
        raise ApiError('Unknown local model.', 404, 'model_not_found')
    deepseek = model == adapter.model or bool(entry and entry.get('engine') == 'moe' and entry.get('recipe_base'))
    try:
        if action == 'pause':
            if type(body.get('paused')) is not bool:
                raise ValueError('paused must be boolean')
            live_input.submit(app, deepseek, job, None, paused=body['paused'])
        elif action == 'rate':
            live_input.submit(app, deepseek, job, None, limit=live_input.rate(body.get('limit')))
        elif action in ('input', 'force'):
            wire = body.get('text')
            live_input.validate(job, wire)
            force_id = body.get('force_id') if action == 'force' else None
            if action == 'force' and not live_input.key(force_id):
                raise ValueError('Invalid forced thought ID.')
            live_input.submit(app, deepseek, job, wire, force_id)
        else:
            raise ValueError('Unknown live control.')
    except (ValueError, OSError, RuntimeError) as error:
        raise ApiError(str(error), 409, 'live_control_rejected') from None
    return {'ok': True, 'action': action}


def handle_post(adapter, handler):
    model, streaming = adapter.model, False
    try:
        check_loopback(handler)
        controls = {'/v1/illama/load': 'load', '/v1/illama/unload': 'unload', '/v1/illama/prepare-image':'prepare-image'}
        if handler.path not in controls and handler.path not in ('/v1/chat/completions','/v1/illama/cache','/v1/illama/count_tokens','/v1/illama/preencode-images','/v1/illama/live-control'): raise ApiError('Not found', 404)
        size = int(handler.headers.get('Content-Length', '0'))
        max_body = 512 * 1024 * 1024 if handler.path == '/v1/illama/preencode-images' else (256 * 1024 * 1024 if handler.path == '/v1/chat/completions' else 16 * 1024 * 1024)
        if handler.headers.get('Transfer-Encoding') or not 0 < size <= max_body: raise ApiError('Invalid request size.', 413)
        if handler.headers.get_content_type() != 'application/json': raise ApiError('JSON body required.', 415)
        body = json.loads(handler.rfile.read(size))
        if isinstance(body, dict) and isinstance(body.get('model'), str):
            body['model'] = resolve_model_id(adapter.app, body['model'])
        if handler.path=='/v1/illama/count_tokens':return reply(handler,200,count_input_tokens(adapter,body))
        if handler.path=='/v1/illama/live-control':return reply(handler,200,live_control(adapter,body))
        if handler.path=='/v1/illama/cache':
            import ram_cache
            if not isinstance(body,dict):raise ApiError('A cache object is required.')
            if not adapter.lock.acquire(blocking=False):raise ApiError('Inference is in progress.',409,'engine_busy')
            try:
                caches=ram_cache.store(adapter);backend=adapter.app.llama;caches.synchronize(backend)
                if body.get('action') in ('placements','move'):
                    requested=body.get('model')
                    if not isinstance(requested,str) or backend.status().get('model')!=requested:
                        raise ApiError('선택한 모델이 적재되어 있지 않습니다. 저장본 목록을 다시 조회하십시오.',409,'cache_model_changed')
                    change=None
                    if body['action']=='move':
                        change=body.get('cache')
                        if not isinstance(change,dict) or set(change)!={'id','kind','storage'} or not isinstance(change['id'],str) or not ram_cache.KEY.fullmatch(change['id']) or change['kind'] not in ('prompt','named') or change['storage'] not in ('ram','vram'):
                            raise ApiError('올바른 저장본과 RAM/VRAM 위치를 선택하십시오.')
                        if body.get('session')!=caches.session:raise ApiError('저장본 세션이 바뀌었습니다. 목록을 다시 조회하십시오.',409,'cache_session_changed')
                    entries=caches.placements(backend,change)
                    return reply(handler,200,{'model':requested,'session':caches.session,'entries':entries})
                keys=body.get('drop_ids',[])
                if not isinstance(keys,list) or len(keys)>256 or any(not isinstance(k,str) or not ram_cache.KEY.fullmatch(k) for k in keys):raise ApiError('Invalid cache IDs.')
                caches.drop(backend,keys);caches.refresh(backend)
                import deepseek_ram
                ds_entries=deepseek_ram.status(adapter.app,keys)
                return reply(handler,200,{'session':caches.session,'entries':list(caches.entries.values())+ds_entries})
            finally:adapter.lock.release()
        if handler.path=='/v1/illama/preencode-images':
            if not isinstance(body,dict) or not isinstance(body.get('model'),str):
                raise ApiError('A JSON object with model and images (or messages) is required.')
            import illama_vision
            req_model = body['model']
            entry = adapter.app.catalog.get(req_model) if getattr(adapter.app, 'catalog', None) else None
            layout_id = req_model if (entry and entry.get('engine') == 'moe' and entry.get('recipe_base')) else None
            raw_images = body.get('images')
            if raw_images is None and isinstance(body.get('messages'), list):
                raw_images = illama_vision.sources(body['messages'])
            if raw_images is None:
                raw_images = []
            if not isinstance(raw_images, list):
                raise ApiError('images must be a list of base64 data URIs.')
            if not adapter.lock.acquire(timeout=600):
                raise ApiError('Another application is still using the GPU.', 429, 'engine_busy')
            try:
                res = illama_vision.preencode(
                    adapter, req_model, entry, raw_images,
                    layout_id=layout_id,
                    load_model=bool(body.get('load_model', False)),
                    clear=bool(body.get('clear', False)),
                )
                return reply(handler, 200, res)
            except ValueError as exc:
                raise ApiError(str(exc), 400, 'image_preencode_error') from None
            finally:
                adapter.lock.release()
        if handler.path=='/v1/illama/prepare-image':
            if not isinstance(body,dict) or set(body)!={'model'}: raise ApiError('A model-only object is required.')
            entry = adapter.app.catalog.get(body.get('model')) if getattr(adapter.app, 'catalog', None) else None
            if body['model'] == model or (entry and entry.get('engine') == 'moe'):
                import illama_vision
                if not illama_vision.ds_config(adapter.app.local_model_settings(body['model'])):raise ApiError('DeepSeek 비전 모듈을 선택하십시오.',400,'image_not_configured')
                return reply(handler,200,{'model':body['model'],'ready':True,'loaded':False,'sequential':True,'capabilities':{'vision':True}})
            return local_post(adapter,handler,body,'prepare-image')
        layout = None
        if isinstance(body, dict) and body.get('model') != model and getattr(adapter.app, 'catalog', None):
            entry = adapter.app.catalog.get(body.get('model'))
            if not (entry and entry.get('engine') == 'moe' and entry.get('recipe_base')):
                return local_post(adapter, handler, body, controls.get(handler.path))
            layout = model = entry['id']   # a layer layout of DeepSeek files: DeepSeek's engine, this name
        if handler.path in controls:
            if not isinstance(body, dict) or not {'model'} <= set(body) <= {'model', 'context'} or body['model'] != model:
                raise ApiError('Select the model reported by /v1/models.')
            return reply(handler, 200, adapter.manage_model(controls[handler.path], layout))
        command, fmt, schema, stops = prepare(body, model)
        if 'context' in body:
            context=body['context']
            if type(context) is not int or not 256<=context<=1048576:raise ApiError('context must be 256 to 1048576.')
            command['_engine_context']=context
        if 'illama_ram_cache' in body:
            import ram_cache
            command['_ram_cache']=ram_cache.specification(body['illama_ram_cache'])
        identity, created = 'chatcmpl-' + uuid.uuid4().hex, int(time.time())
        meta = {'sampling': 'greedy', 'json_mode': 'prompt-and-validate', 'automatic_prefix_save': bool(command.get('_reasoning_slot'))}
        if not body.get('stream'):
            text, reasoning, usage, finish, timings, measurement = adapter.run(command, fmt, schema, stops, lambda *_: None, layout=layout)
            msg = {'role': 'assistant', 'content': text or (None if command.get('_tool_calls') else '')}
            if command.get('_tool_calls'): msg['tool_calls'] = command['_tool_calls']
            if reasoning:
                msg['reasoning_content'] = reasoning
            return reply(handler, 200, {'id': identity, 'object': 'chat.completion', 'created': created, 'model': model,
                'choices': [{'index': 0, 'message': msg, 'finish_reason': finish}],
                'usage': usage, 'timings': timings, 'x_illama': meta | {'measurement': measurement} | ({'ram_cache':command['_ram_receipt']} if command.get('_ram_receipt') else {})
                | ({'reasoning_checkpoint': command['_reasoning_checkpoint']} if '_reasoning_checkpoint' in command else {})})
        events, disconnected = queue.Queue(maxsize=64), threading.Event()
        def put(value):
            while not disconnected.is_set():
                try: events.put(value, timeout=.2); return
                except queue.Full: pass
            raise BrokenPipeError('API client disconnected')
        def work():
            try: put(('done', adapter.run(command, fmt, schema, stops, lambda field, delta: put(('delta', (field, delta))), cancelled=disconnected, layout=layout)))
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
                    sse(chunk({}, **delta) if field=='_metrics' else chunk({field: delta}))
                elif kind == 'done':
                    _, _, usage, finish, timings, measurement = value
                    final_meta = meta | {'measurement': measurement} | ({'ram_cache':command['_ram_receipt']} if command.get('_ram_receipt') else {})
                    checkpoint = {'reasoning_checkpoint': command['_reasoning_checkpoint']} if '_reasoning_checkpoint' in command else {}
                    sse(chunk({}, finish, timings=timings, x_illama=final_meta | checkpoint))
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

def ds_vision_configured(app,model):
    import illama_vision
    try:return bool(illama_vision.ds_config(app.local_model_settings(model)))
    except (ValueError,OSError,KeyError):return False

def local_model_vision_state(app, model, loaded):
    if model.get('engine')=='moe':return {'configured':ds_vision_configured(app,model['id']),'ready':ds_vision_configured(app,model['id'])}

    import illama_vision
    supported=illama_vision.configured(app,model)
    return {'configured':supported,'ready':supported}


def local_model_vision(app, model, loaded):
    # Image support is advertised only after the selected encoder is actually loaded.
    return local_model_vision_state(app,model,loaded)['ready']


def _chimera_public_ids(catalog_models):
    """Map unique Chimera preset IDs to their user-configured names when unambiguous."""
    non_chimera_ids = {m['id'] for m in catalog_models.values() if m.get('source') != 'chimera'}
    name_counts = {}
    for m in catalog_models.values():
        if m.get('source') == 'chimera':
            label = str(m.get('name') or '').strip()
            if label:
                name_counts[label] = name_counts.get(label, 0) + 1
    mapping = {}
    for m in catalog_models.values():
        if m.get('source') == 'chimera':
            label = str(m.get('name') or '').strip()
            if label and name_counts.get(label) == 1 and label not in non_chimera_ids and label != MODEL_ID:
                mapping[m['id']] = label
    return mapping


def resolve_model_id(app, model_id):
    """Resolve either an internal model/preset ID or a Chimera preset's configured name to its canonical catalog ID."""
    if not isinstance(model_id, str) or not model_id or not getattr(app, 'catalog', None):
        return model_id
    if model_id == MODEL_ID or app.catalog.get(model_id) is not None:
        return model_id
    wanted = model_id.strip()
    catalog_models = app.catalog.refresh()
    matches = [m['id'] for m in catalog_models.values() if m.get('source') == 'chimera' and str(m.get('name') or '').strip() == wanted]
    if len(matches) == 1:
        return matches[0]
    return model_id


def local_models(adapter):
    app = adapter.app
    if not getattr(app, 'catalog', None): return []
    loaded = app.llama.status()['model']
    layout = getattr(app, 'layout_session', lambda: None)()
    catalog_models = app.catalog.refresh()
    chimera_ids = _chimera_public_ids(catalog_models)
    return [{'id': chimera_ids.get(m['id'], m['id']), 'object': 'model', 'owned_by': 'illama', 'context_length': m['context_length'],
             'status': {'value': 'loaded' if m['id'] in (loaded, layout) else 'unloaded'},
             'reasoning_effort':model_reasoning.capabilities(m),
             'x_illama': {'engine': 'illama', 'arch': m['arch'], 'name': m['name'], 'size': m['size'],
                          'placement': m['placement'], 'source': m['source'], 'parallel_slots': _parallel_slots_for(app, m),
                          **({'preset_id': m['id']} if m['id'] in chimera_ids else {})},
             'capabilities': {'streaming': True, 'vision': local_model_vision(app, m, loaded), 'vision_sequential':True, 'tools': True,
                              **({'json':'prompt-and-validate'} if m.get('native_config') and m['id'] == PROMPT_JSON_MODEL else {})}}
            for m in sorted(catalog_models.values(), key=lambda m: m['id']) if m.get('engine', 'llama') == 'llama' or m.get('recipe_base')]


def validate_image_configuration(app, entry):
    import model_modules
    if entry.get('recipe_rows') and entry.get('engine','llama')=='llama':
        import illama_vision
        if not illama_vision.configured(app,entry):raise ApiError('첫 실행 구간에서 mmproj를 선택하십시오.',400,'image_not_configured')
        return
    if entry.get('engine','llama')!='llama' or entry.get('recipe_base'):
        raise ApiError('This engine does not support image preparation.',400,'image_not_supported')
    if entry.get('native_config'):
        if not local_model_vision_state(app,entry,None)['configured']:
            raise ApiError('Select a valid mmproj and encoder before sending an image.',400,'image_not_configured')
    else:
        effective=model_modules.apply(app.catalog,entry,app.local_model_settings(entry['id']))
        if not effective.get('projector') or not Path(effective['projector']).is_file():
            raise ApiError('Select a valid mmproj before sending an image.',400,'image_not_configured')


def loaded_image_ready(app,entry):
    if app.llama.status().get('model')!=entry['id']: return False
    if entry.get('native_config'):return local_model_vision_state(app,entry,entry['id'])['ready']
    # Ask the running engine, not the configured file name.
    port=getattr(app.llama,'port',None)
    if not port:return False
    try:
        with urllib.request.urlopen('http://127.0.0.1:'+str(port)+'/props',timeout=10) as response:
            props=json.load(response)
        return (props.get('modalities') or {}).get('vision') is True
    except (OSError,ValueError,urllib.error.URLError):return False


def local_post(adapter, handler, body, control):
    """Load / unload / chat for a model served by the single-PC llama.cpp backend.  Shares the DeepSeek adapter's
    lock: one model computes at a time on this GPU."""
    app, started, streaming = adapter.app, time.perf_counter(), False
    try:
        entry = app.catalog.get(body.get('model'))
        if entry is None: raise ApiError('Select a model reported by /v1/models.', 404, 'model_not_found')
        if control is None and entry.get('native_config'):
            from native_backend import validate_response_format
            validate_response_format(body, entry['id'])
        import illama_vision
        req_slots = body.get('parallel_slots')
        if req_slots is not None:
            if type(req_slots) is not int or not 1 <= req_slots <= 8:
                raise ApiError('parallel_slots must be an integer from 1 to 8.')
        if req_slots is not None:
            parallel_slots = 1 if (entry.get('native_config') or entry.get('recipe_rows') or entry.get('recipe_base')) else int(req_slots)
        else:
            parallel_slots = _parallel_slots_for(app, entry)
        has_images = bool(illama_vision.sources(body.get('messages', []))) if control is None else False
        use_shared = (control is None and parallel_slots > 1 and 'illama_ram_cache' not in body and not has_images)
        context = body.get('context')
        if context is not None and not (type(context) is int and 256 <= context <= 1048576):
            raise ApiError('context must be an integer from 256 to 1048576.')
        load_s = 0.0
        if use_shared:
            if not app.llama.matches(entry, context=context, parallel_slots=req_slots):
                if not adapter.lock.acquire(timeout=600): raise ApiError('Another application is still using the GPU.', 429, 'engine_busy')
                try:
                    app.llama.chat_context = context
                    app.llama.chat_parallel_slots = req_slots
                    try: load_s = app.llama.ensure(entry, context=context)
                    except RuntimeError as exc: raise ApiError(str(exc), 503, 'engine_not_ready') from None
                finally:
                    adapter.lock.release()
            if not adapter.lock.acquire_shared(timeout=600, max_shared=parallel_slots, key=entry['id']):
                raise ApiError('Another application is still using the GPU.', 429, 'engine_busy')
            if not app.llama.matches(entry, context=context, parallel_slots=req_slots):
                adapter.lock.release_shared()
                use_shared = False
                if not adapter.lock.acquire(timeout=600): raise ApiError('Another application is still using the GPU.', 429, 'engine_busy')
        else:
            if not adapter.lock.acquire(timeout=600): raise ApiError('Another application is still using the GPU.', 429, 'engine_busy')
        try:
            acquired = time.perf_counter()
            if control == 'unload':
                state = app.llama.status()
                if state['model'] == entry['id'] or (state['model'] is None and state.get('cleanup_pending')):
                    warning = app.llama.stop()
                    if warning:
                        raise ApiError(warning, 503, 'cleanup_pending')
                return reply(handler, 200, {'model': entry['id'], 'loaded': False})
            if control=='prepare-image':
                if not illama_vision.configured(app,entry):raise ApiError('호환 비전 모듈을 선택하십시오.',400,'image_not_configured')
                return reply(handler,200,{'model':entry['id'],'loaded':False,'ready':True,'sequential':True,'capabilities':{'vision':True}})
            if not use_shared:
                # No override means this model's saved setting, never a prior caller's context.
                app.llama.chat_context=context
                app.llama.chat_parallel_slots = req_slots
                artifacts=illama_vision.prepare(adapter,entry,body) if control is None else ()
                try: load_s = app.llama.ensure(entry, context=context)
                except RuntimeError as exc: raise ApiError(str(exc), 503, 'engine_not_ready') from None
                if control == 'load': return reply(handler, 200, {'model': entry['id'], 'loaded': True, 'load_s': load_s, 'parallel_slots': getattr(app.llama, 'loaded_parallel_slots', 1)})
            else:
                artifacts = ()
            ready = time.perf_counter()
            measurement = {'schema': 'illama.timings.v1', 'engine_source': 'illama', 'engine': 'illama',
                           'queue_ms': (acquired - started) * 1000, 'ready_wait_ms': (ready - acquired) * 1000,
                           'load_ms': load_s * 1000}
            forward = dict(body, model=entry['id'])
            if body.get('stream'):forward.update(timings_per_token=True,return_progress=True)
            import ram_cache
            cache_spec=None;cache_receipt=None
            clear_managed_live_slot = False
            if 'illama_ram_cache' in forward:
                cache_spec=ram_cache.specification(forward.pop('illama_ram_cache'))
                saved=app.local_model_settings(entry['id'])
                cache_floor=int(float(saved.get('ram-margin-gib',2))*1024**3) if saved.get('ram-margin',True) else 0
                caches=ram_cache.store(adapter)
                cache_receipt=caches.begin(app.llama,cache_spec,cache_floor)
                managed_cache = ram_cache.character_owned(cache_spec)
                forward.update(id_slot=0, cache_prompt=True, illama_managed_prompt_cache=managed_cache)
                # The separate Raon runtime predates per-request archive control.
                # Clear its live slot after the named snapshot is finalized.
                clear_managed_live_slot = managed_cache and entry.get('arch') == 'raon1nano'
            from contextlib import ExitStack
            image_context=ExitStack()
            forward=image_context.enter_context(illama_vision.forward(forward,artifacts,bool(entry.get('native_config')),remote=app.llama.remote_head is not None))
            prefix_prepared=None;prefix_failed=False
            if cache_spec:
                try:prefix_prepared=caches.prepare_prefix(app.llama,forward,cache_spec,cache_receipt,cache_floor)
                except Exception as error:
                    cache_receipt.update(state='error',reason=str(error)[:250]);prefix_failed=True
            continuation = None
            if body.get('illama_capture_reasoning') is True and getattr(app.llama, 'native', None) is None:
                continuation = reasoning_cache.LlamaContinuation(app.llama, forward, entry)
            # Normalize conflicting enable_thinking / reasoning_effort before llama.cpp Jinja rendering.
            ctk = dict(forward.get('chat_template_kwargs') or {}) if isinstance(forward.get('chat_template_kwargs'), dict) else {}
            eff = forward.get('reasoning_effort') or ctk.get('reasoning_effort')
            if eff in ('none', 'off') or forward.get('enable_thinking') is False or ctk.get('enable_thinking') is False:
                forward['enable_thinking'] = False
                forward['thinking'] = {'type': 'disabled'}
                forward.pop('reasoning_effort', None)
                ctk['enable_thinking'] = False
                ctk.pop('reasoning_effort', None)
                forward['chat_template_kwargs'] = ctk
            elif eff is not None and forward.get('enable_thinking') is True:
                ctk['enable_thinking'] = True
                ctk['reasoning_effort'] = eff
                forward['chat_template_kwargs'] = ctk
            app.llama.busy = True
            try: upstream = app.llama.request('/v1/chat/completions', forward)
            except urllib.error.HTTPError as exc:
                raw_err = exc.read() or b'{}'
                try: err_body = json.loads(raw_err)
                except ValueError: err_body = {'error': {'message': raw_err.decode('utf-8', 'replace') or 'backend error'}}
                return reply(handler, exc.code, err_body or {'error': {'message': 'backend error'}})
            with upstream:
                if not body.get('stream'):
                    value = json.loads(upstream.read())
                    if continuation: continuation.observe(value)
                    if value.get('error'):
                        app.llama.invalidate(value['error'])
                        return reply(handler,502,value)
                    value['model'] = entry['id']
                    extra=dict(value.get('x_illama') or {})
                    if cache_spec:
                        if prefix_prepared is not None:caches.prefix_usage(value,cache_receipt)
                        extra['ram_cache']=cache_receipt if prefix_prepared is not None or prefix_failed else caches.finish(app.llama,cache_spec,cache_receipt,cache_floor)
                    extra['measurement']=measurement | extra.get('measurement',{}) | {'request_ms':(time.perf_counter()-started)*1000}
                    value['x_illama']=extra
                    return reply(handler, 200, value)
                handler.send_response(200); handler.send_header('Content-Type', 'text/event-stream; charset=utf-8')
                handler.send_header('Cache-Control', 'no-store'); handler.send_header('Connection', 'close'); handler.end_headers()
                streaming = True; handler.close_connection = True
                pending_event = []
                for raw in upstream:   # SSE lines; the chunk carrying timings also gets the measurement
                    line = raw.decode('utf-8', 'replace').rstrip('\r\n')
                    if not line:
                        if pending_event:
                            handler.wfile.write(('\n'.join(pending_event) + '\n\n').encode()); handler.wfile.flush()
                            pending_event.clear()
                        continue
                    if line.startswith('data: {'):
                        value = json.loads(line[6:])
                        if continuation: continuation.observe(value)
                        if value.get('error') and not (entry.get('native_config') and isinstance(value['error'], dict)
                                                       and value['error'].get('code') == 'invalid_model_json'):
                            app.llama.invalidate(value['error'])
                        value['model'] = entry['id']
                        progress=value.get('prompt_progress') or {}
                        if isinstance(progress.get('processed'),(int,float)) and isinstance(progress.get('time_ms'),(int,float)) and progress['time_ms']>0:
                            fresh=max(0,progress['processed']-(progress.get('cache') or 0))
                            if fresh>0:
                                value['timings']=(value.get('timings') or {}) | {'prompt_n':fresh,'prompt_ms':progress['time_ms'],'prompt_per_second':fresh*1000/progress['time_ms']}

                        if value.get('timings') or value.get('usage'):
                            extra=dict(value.get('x_illama') or {})
                            if cache_spec and prefix_prepared is not None:caches.prefix_usage(value,cache_receipt)
                            terminal=bool(value.get('usage')) or any(c.get('finish_reason') is not None for c in value.get('choices',[]))
                            if terminal and cache_spec and prefix_prepared is None and not prefix_failed and cache_receipt['state']!='retained':
                                cache_receipt=caches.finish(app.llama,cache_spec,cache_receipt,cache_floor)
                            if cache_spec:extra['ram_cache']=cache_receipt
                            extra['measurement']=measurement | extra.get('measurement',{}) | {'request_ms':(time.perf_counter()-started)*1000}
                            value['x_illama']=extra
                        line = 'data: ' + json.dumps(value, ensure_ascii=False)
                    pending_event.append(line)
                if pending_event:
                    handler.wfile.write(('\n'.join(pending_event) + '\n\n').encode()); handler.wfile.flush()
        finally:
            app.llama.busy = False
            try:
                if locals().get('clear_managed_live_slot'):
                    try:
                        with app.llama.request('/slots/0?action=erase', {}, timeout=10) as response:
                            response.read()
                    except (OSError, RuntimeError, ValueError) as error:
                        logging.warning('Could not clear Raon managed cache live slot: %s', error)
                if 'image_context' in locals():image_context.close()
            finally:
                if use_shared: adapter.lock.release_shared()
                else: adapter.lock.release()
    except Exception as exc:
        if not streaming: failure(handler, exc)
