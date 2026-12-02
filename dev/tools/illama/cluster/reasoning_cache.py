"""Per-chat continuation state for local, native and distributed inference."""
from array import array
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import uuid
from urllib.error import HTTPError


SLOT = re.compile(r'[0-9a-f]{24}')
NAME = re.compile(r'irc1_([0-9a-f]{24})_[0-9a-f]{32}_[0-9a-f]{12}')
STAGE_FILE = re.compile(r'(' + NAME.pattern + r')\.([0-9]+-[0-9]+-[01]-[a-f0-9]{16})\.llp(\.partial)?')
FILE = re.compile(r'(' + NAME.pattern + r')\.(solo|front|back|native|llama|stage [0-9]+-[0-9]+)\.dsp(\.partial)?')


def native_directory(folder):
    # MSVC's file streams also create a stage suffix and a temporary file under this directory.
    if os.name != 'nt':
        return folder
    absolute = os.path.abspath(folder)
    if len(absolute) + 110 < 260 or absolute.startswith('\\\\?\\'):
        return folder
    if absolute.startswith('\\\\'):
        return '\\\\?\\UNC\\' + absolute[2:]
    return '\\\\?\\' + absolute


def prefix(slot, tokens, image_key):
    ids = array('I', tokens)
    if sys.byteorder != 'little':
        ids.byteswap()
    digest = hashlib.sha256(json.dumps(image_key, ensure_ascii=True).encode('ascii') + b'\0')
    digest.update(ids)
    return f'irc1_{slot}_{digest.hexdigest()[:32]}_'


def new_name(slot, tokens, image_key):
    return prefix(slot, tokens, image_key) + uuid.uuid4().hex[:12]


def matches(name, slot, tokens, image_key):
    return (isinstance(name, str) and NAME.fullmatch(name) is not None
            and name.startswith(prefix(slot, tokens, image_key)))


def tidy(folder):
    """Keep the latest two states per chat/stage so a failed replacement leaves a usable predecessor."""
    groups = {}
    now = time.time()
    try:
        paths = list(Path(folder).glob('irc1_*'))
    except OSError:
        return
    for path in paths:
        entry = FILE.fullmatch(path.name) or STAGE_FILE.fullmatch(path.name)
        if not entry:
            continue
        try:
            if path.is_symlink() or not path.is_file():
                continue
            modified = path.stat().st_mtime_ns
            if entry[4]:
                if now - modified / 1e9 > 86400:
                    path.unlink(missing_ok=True)
                continue
            groups.setdefault((entry[2], entry[3]), []).append((modified, path))
        except OSError:
            continue
    for files in groups.values():
        for _, path in sorted(files, reverse=True)[2:]:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass  # another process may still be reading this generation



class LlamaContinuation:
    def __init__(self, backend, body, model):
        self.backend = backend
        self.slot = body.get('illama_reasoning_slot')
        if not isinstance(self.slot, str) or not SLOT.fullmatch(self.slot):
            self.slot = None
        self.folder = backend.data / 'prefixes'
        self.identity = [model['id'], getattr(backend, 'loaded_signature', None)]
        path = Path(model.get('path') or '')
        if path.is_file():
            stat = path.stat()
            self.identity.extend([stat.st_size, stat.st_mtime_ns])
        self.base_thought = ''
        process = getattr(backend, 'proc', None)
        cached = getattr(backend, '_reasoning_protocol', None)
        if not cached or cached[0] is not process:
            control = getattr(backend, 'cache_control', backend.request)
            try:
                with control('/props', None, timeout=10) as props:
                    metadata = json.load(props)
                    exact = metadata.get('illama_reasoning_continuation') == 1
                    backend._generation_controls = metadata.get('illama_generation_controls', [])
            except NotImplementedError:
                backend._generation_controls = []
                exact = False
            except HTTPError as exc:
                if exc.code not in (404, 405):
                    raise
                backend._generation_controls = []
                exact = False
            backend._reasoning_protocol = (process, exact)
        if body.get('illama_tps_limit') and 'set_tps' not in getattr(backend, '_generation_controls', ()):
            raise ValueError('TPS 제한을 지원하는 추론 엔진 업데이트가 필요합니다.')
        self.legacy = not backend._reasoning_protocol[1]
        self.model_key = hashlib.sha256(json.dumps([self.identity[0], *self.identity[2:]]).encode()).hexdigest()
        self.reasoning, self.content, self.finished = [], False, None
        self.saved = False
        self.prior_text = ''
        resume = body.get('illama_continue_reasoning')
        if resume is not None:
            rows = body.get('messages', [])
            if not isinstance(resume, dict) or not rows or rows[-1].get('role') != 'assistant' or not rows[-1].get('reasoning_content'):
                raise ValueError('Reasoning continuation requires a final unfinished assistant message.')
            self.prior_text = rows[-1]['reasoning_content']
            exact = resume.get('engine') == 'llama' and resume.get('model_key') == self.model_key and not self.legacy
            if exact:
                self.base_thought = resume.get('base_thought', '')
                if self.base_thought:
                    body['messages'] = [*rows[:-1], dict(rows[-1], reasoning_content=self.base_thought)]
                else:
                    body['messages'] = rows[:-1]
                    body.pop('continue_final_message', None)
                    body.pop('add_generation_prompt', None)
            else:
                self.base_thought = self.prior_text
                body['illama_continue_reasoning'] = {}
                body.update(continue_final_message='reasoning_content', add_generation_prompt=False)
            ref = resume.get('kv')
            tokens = self.tokens(resume) if exact else []
            if self.slot and matches(ref, self.slot, tokens, self.identity + [self.prior_text]):
                if getattr(backend, '_reasoning_live', None) != (process, ref):
                    self.action('restore', ref)
        body.update(id_slot=0, cache_prompt=True)
        backend._reasoning_live = None

    @staticmethod
    def tokens(cp):
        result = []
        for key in ('prompt', 'generated'):
            values = cp.get(key)
            if not isinstance(values, list) or len(values) > 1048576 or any(type(t) is not int or not 0 <= t < 2**31 for t in values):
                raise ValueError('Invalid reasoning checkpoint tokens.')
            result.extend(values)
        return result

    def action(self, action, name):
        import logging
        try:
            with self.backend.request('/slots/0?action=' + action, {'storage':'disk', 'filename':name + '.llama.dsp'}, timeout=600) as response:
                result = json.load(response)
            return result.get('n_saved' if action == 'save' else 'n_restored', 0) > 0
        except (OSError, RuntimeError, ValueError, NotImplementedError) as exc:
            logging.info('Reasoning slot %s unavailable: %s', action, exc)
            return False

    def observe(self, response):
        for choice in response.get('choices', []):
            message = choice.get('delta') or choice.get('message') or {}
            if self.base_thought and 'message' in choice and (message.get('reasoning_content') or '').startswith(self.base_thought):
                message['reasoning_content'] = message['reasoning_content'][len(self.base_thought):]
            if message.get('reasoning_content'):
                self.reasoning.append(message['reasoning_content'])
            self.content |= bool((message.get('content') or '').strip() or message.get('tool_calls'))
            self.finished = choice.get('finish_reason') or self.finished
        extra = response.get('x_illama') or {}
        if extra.get('forced_thought'): self.reasoning.append(extra['forced_thought']['text'])
        cp = extra.get('reasoning_checkpoint')
        if self.saved or not self.finished or self.content or not (self.reasoning or self.prior_text): return
        if cp is None:
            if not self.legacy: return
            cp = {'engine':'llama-template'}
        self.saved = True
        cp['model_key'] = self.model_key
        if self.base_thought:
            cp['base_thought'] = self.base_thought
        if self.slot and self.finished == 'length':
            tokens = self.tokens(cp) if cp['engine'] == 'llama' else []
            name = new_name(self.slot, tokens, self.identity + [self.prior_text + ''.join(self.reasoning)])
            if self.action('save', name):
                cp['kv'] = name
                self.backend._reasoning_live = (getattr(self.backend, 'proc', None), name)
                tidy(self.folder)
        response.setdefault('x_illama', {})['reasoning_checkpoint'] = cp
