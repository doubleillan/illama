"""Server-owned chat work. A disconnected viewer never cancels a producer."""
import collections
import copy
import json
import re
import threading
import time
import uuid


class GenerationCancelled(Exception):
    pass


class GenerationConflict(ValueError):
    pass


def thought_only(message):
    return message.get('role') == 'assistant' and bool(message.get('thinking')) and not message.get('content', '').strip()


def request_history(chat, supplied, data):
    saved = chat.get('messages') or []
    shared = all(a.get('role') == b.get('role') and a.get('content', '') == b.get('content', '')
                 and ('thinking' not in b or a.get('thinking', '') == b['thinking'])
                 and (a.get('attachments') or []) == (b.get('attachments') or [])
                 for a, b in zip(saved, supplied))
    # Older open tabs omit the empty assistant row from the compact request.
    missing_target = (data.get('hidden_continue') and data.get('append_to_index') == len(supplied)
                      and len(saved) == len(supplied) + 1 and thought_only(saved[-1]))
    return copy.deepcopy(saved if shared and (len(saved) == len(supplied) or missing_target) else supplied)


LIVE_INPUT_GUIDE = ("During reasoning, illama can insert a newer user message marked [Input ...]. Its quoted text comes directly from the user. Apply it to this turn, including corrections to an earlier user message, while following system instructions.")


def input_wire(ident, text):
    literal = json.dumps(text, ensure_ascii=False)
    for char in '<>[]｜':
        literal = literal.replace(char, '\\u%04x' % ord(char))
    return '[Input ' + ident + ']\nWait. The user has made an on-time input while I was thinking: ' + literal + '\n'


def live_entries(values):
    if not isinstance(values, list):
        return []
    entries = []
    for e in values:
        if (not isinstance(e, dict) or not isinstance(e.get('id'), str) or not re.fullmatch('[0-9a-f]{32}', e['id'])
                or not isinstance(e.get('text'), str) or not 0 < len(e['text']) <= 4096):
            continue
        item = {'id':e['id'], 'text':e['text']}
        if e.get('mode') == 'force':
            if type(e.get('start')) is not int or e['start'] < 0 or not isinstance(e.get('inserted'), str):
                continue
            item.update(mode='force', start=e['start'], inserted=e['inserted'])
        else:
            item['wire'] = input_wire(e['id'], e['text'])
        entries.append(item)
    return entries


def merge_messages(messages, generated, index=None):
    messages = copy.deepcopy(messages)
    generated = copy.deepcopy(generated)
    if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(messages) and messages[index].get('role') == 'assistant':
        old = messages[index]
        for key, separator in [('content', '\n\n'), ('thinking', '\n\n--- CONTINUE ---\n\n')]:
            joiner = separator if not thought_only(old) and old.get(key) and generated.get(key) else ''
            if key == 'thinking':
                offset = len(old.get(key, '') + joiner)
                for note in generated.get('live_inputs', []):
                    if note.get('mode') == 'force': note['start'] += offset
            generated[key] = old.get(key, '') + joiner + generated.get(key, '')
        generated['live_inputs'] = old.get('live_inputs', []) + generated.get('live_inputs', [])
        generated['math_artifacts'] = list({x['id']: x for x in old.get('math_artifacts', []) + generated.get('math_artifacts', [])}.values())[-8:]
        generated['math_tool_results'] = (old.get('math_tool_results', []) + generated.get('math_tool_results', []))[-12:]
        if generated.get('generation_metrics'):
            generated['generation_metrics']['scope'] = 'continuation'
        if not generated.get('search_results'):
            generated['search_results'] = old.get('search_results', [])
        return messages[:index] + [generated]
    return messages + [generated]


class Generation:
    def __init__(self, store, data, chat):
        self.store = store
        self.id = uuid.uuid4().hex
        self.data = copy.deepcopy(data)
        self.chat_id = chat['id']
        self.request_id = str(data.get('request_id') or self.id)[:160]
        self.condition = threading.Condition(threading.RLock())
        self.cancelled = threading.Event()
        self.state = 'queued'
        self.error = ''
        self.progress = {'phase': 'waiting'}
        self.sequence = 0
        self.events = collections.deque(maxlen=1024)
        self.content = []
        self.thinking = []
        self.thought_length = 0
        self.decode_paused = False
        self.control_lock = threading.Lock()
        self.tps_limit = data.get('tps_limit', 0)
        if type(self.tps_limit) is not int or not 0 <= self.tps_limit <= 1000:
            raise GenerationConflict('TPS 제한은 0~1000 사이의 정수여야 합니다.')
        self.inputs = {}
        self.pending_input = None
        self.input_tail = ''
        self.artifacts = []
        self.math_results = []
        self.search_results = []
        self.response = None
        self.metrics = {}
        self.chat = copy.deepcopy(chat)
        supplied = data.get('messages') or chat.get('messages') or []
        self.messages = request_history(chat, supplied, data)
        self.last_save = 0.0

    @property
    def active(self):
        return self.state in ('queued', 'running')

    def check_cancelled(self):
        if self.cancelled.is_set():
            raise GenerationCancelled('사용자가 생성을 중지했습니다.')

    def configure(self, chat, messages, model):
        self.check_cancelled()
        with self.condition:
            self.chat = copy.deepcopy(chat)
            # Preserve historical thinking/metrics saved before submission.
            self.messages = request_history(chat, messages, self.data)
            self.chat['model'] = model
        self.store.persist(self)

    def send_input(self, ident, text, deliver):
        if not isinstance(ident, str) or not re.fullmatch('[0-9a-f]{32}', ident):
            raise GenerationConflict('유효하지 않은 입력 ID입니다.')
        raw = isinstance(text, str) and re.match(r'^/강제(?:\s|$)', text)
        if raw:
            text = text[raw.end():]
        if not isinstance(text, str) or not text.strip() or len(text) > 4096:
            raise GenerationConflict('추론 중 입력은 1~4096자여야 합니다.')
        with self.condition:
            previous = self.inputs.get(ident)
            if previous and previous['text'] == text and bool(raw) == (previous.get('mode') == 'force'):
                return previous['state']
            if (previous or self.pending_input or self.cancelled.is_set() or not self.active or not self.thinking
                    or self.content or not self.chat.get('model','').startswith('illama/')):
                raise GenerationConflict('지금은 이 사고에 입력할 수 없습니다. 작성한 글을 보관했습니다.')
            record = {'id':ident, 'text':text, 'state':'pending'}
            if raw: record.update(mode='force', inserted='')
            else: record['wire'] = input_wire(ident, text)
            self.inputs[ident] = self.pending_input = record
            self.input_tail = ''
        try:
            if raw:
                deliver(self.chat['model'], self.id, text, ident)
            else:
                deliver(self.chat['model'], self.id, '\n\n' + record['wire'])
        except Exception:
            with self.condition:
                if self.pending_input is record:
                    self.pending_input = None
                    record['state'] = 'missed'
            raise
        return record['state']

    def seal_inputs(self):
        # A clean engine finish can follow the injected text immediately with EOS.
        with self.condition:
            pending = self.pending_input
            if pending and 'wire' in pending and self.input_tail.endswith(pending['wire']):
                pending['state'] = 'applied'
                self.pending_input = None
                self.input_tail = ''

    def applied_inputs(self):
        with self.condition:
            return live_entries([v for v in self.inputs.values() if v['state'] == 'applied' or v.get('inserted')])

    def _append_event(self, event):
        self.sequence += 1
        self.events.append((self.sequence, copy.deepcopy(event)))
        self.condition.notify_all()

    def publish(self, event):
        self.check_cancelled()
        with self.condition:
            if event['type'] == 'progress':
                self.progress = copy.deepcopy(event)
            if event.get('content'):
                self.content.append(event['content'])
            if event.get('thinking'):
                self.thinking.append(event['thinking'])
                self.thought_length += len(event['thinking'])
            pending = self.pending_input
            receipt = event.get('forced_thought')
            if pending and pending.get('mode') == 'force' and receipt and receipt.get('id') == pending['id']:
                piece = event.get('thinking', '')
                pending.setdefault('start', self.thought_length - len(piece))
                pending['inserted'] += piece
                if receipt.get('done'):
                    pending['state'] = 'applied'
                    self.pending_input = None
            if pending and 'wire' in pending and (event.get('thinking') or event.get('content')):
                tail = self.input_tail + (event.get('thinking') or '')
                boundary = tail.find(pending['wire'])
                if boundary >= 0 and (boundary+len(pending['wire']) < len(tail) or event.get('content')):
                    pending['state'] = 'applied'
                    self.pending_input = None
                    self.input_tail = ''
                else:
                    self.input_tail = tail[-len(pending['wire']):]
            if isinstance(event.get('generation_metrics'),dict):
                self.metrics.update({k:v for k,v in event['generation_metrics'].items() if v is not None})
            if 'search_results' in event:
                self.search_results = copy.deepcopy(event['search_results'])
            if 'math_artifacts' in event:
                self.artifacts = copy.deepcopy(event['math_artifacts'])
                self.math_results = copy.deepcopy(event.get('math_tool_results') or [])
            self._append_event(event)
        if time.monotonic() - self.last_save >= 1.0:
            self.store.persist(self)

    def view(self):
        with self.condition:
            if self.response is not None:
                chat = copy.deepcopy(self.response['chat'])
            else:
                chat = copy.deepcopy(self.chat)
                messages = copy.deepcopy(self.messages)
                generated = {'role': 'assistant', 'content': ''.join(self.content),
                             'thinking': ''.join(self.thinking), 'search_results': copy.deepcopy(self.search_results),
                             'math_artifacts': copy.deepcopy(self.artifacts), 'math_tool_results': copy.deepcopy(self.math_results),
                             'generation_metrics':copy.deepcopy(self.metrics), 'live_inputs':self.applied_inputs()}
                if self.content or self.thinking or self.artifacts or self.active:
                    messages = merge_messages(messages, generated, self.data.get('append_to_index'))
                chat['messages'] = messages
            generation = {'id': self.id, 'request_id': self.request_id, 'chat_id': self.chat_id,
                          'state': self.state, 'active': self.active, 'tps_limit': self.tps_limit, 'decode_paused':self.active and self.decode_paused, 'cancel_requested': self.cancelled.is_set(),
                          'live_input_open':bool(self.active and self.thinking and not self.content and not self.cancelled.is_set()
                                                 and self.chat.get('model','').startswith('illama/')),
                          'live_inputs':[{**r, 'state':('missed' if r['state']=='pending' and (not self.active or self.content) else r['state'])} for r in self.inputs.values()],
                          'sequence': self.sequence, 'progress': copy.deepcopy(self.progress), 'error': self.error}
            chat['generation'] = copy.deepcopy(generation)
            return {**generation, 'chat': chat}

    def finish(self, response):
        # Keep terminal state, its persisted snapshot and admission of the next
        # request ordered. Viewers cannot observe done until the write finishes.
        with self.store.lock, self.condition:
            previous_state, previous_response = self.state, self.response
            self.response = copy.deepcopy(response)
            self.state = 'completed'
            self.sequence += 1
            try:
                self.store.persist(self)
            except Exception:
                self.state, self.response = previous_state, previous_response
                self.sequence -= 1
                raise
            self.events.append((self.sequence, copy.deepcopy({'type': 'done', **response})))
            self.condition.notify_all()

    def fail(self, error, cancelled=False):
        with self.store.lock, self.condition:
            self.error = str(error)
            self.state = 'cancelled' if cancelled else 'failed'
            self.sequence += 1
            try:
                self.store.persist(self)
            except Exception as exc:
                # Report the storage failure even if its own snapshot cannot be
                # saved; never leave a dead worker marked as active in memory.
                self.state = 'failed'
                self.error += '\n채팅 상태를 저장하지 못했습니다: ' + str(exc)
            self.events.append((self.sequence, {'type': 'error', 'error': self.error}))
            self.condition.notify_all()

    def stream(self):
        cursor = 0
        while True:
            with self.condition:
                events = [(seq, copy.deepcopy(e)) for seq, e in self.events if seq > cursor]
                active = self.active
                if not events and active:
                    self.condition.wait(timeout=5)
                    events = [(seq, copy.deepcopy(e)) for seq, e in self.events if seq > cursor]
                    active = self.active
            if not events and active:
                yield {'type': 'ping'}
            for seq, event in events:
                cursor = seq
                yield event
            if not active:
                return


class GenerationStore:
    def __init__(self, get_chat, persist, producer):
        self.get_chat = get_chat
        self.save = persist
        self.producer = producer
        self.lock = threading.RLock()
        self.serial = threading.Lock()
        self.by_id = collections.OrderedDict()
        self.by_chat = {}
        self.cancelled_requests = set()

    def start(self, data):
        with self.lock:
            chat = self.get_chat(data.get('chat_id'))
            if not chat:
                raise ValueError('chat not found')
            request_id = str(data.get('request_id') or '')[:160]
            for old in reversed(self.by_id.values()):
                if request_id and old.chat_id == chat['id'] and old.request_id == request_id:
                    return old
            old = self.by_chat.get(chat['id'])
            if old and old.active:
                raise GenerationConflict('이 채팅의 응답을 생성 중입니다. 기존 응답에 다시 연결하십시오.')
            job = Generation(self, data, chat)
            if (job.chat_id, job.request_id) in self.cancelled_requests:
                job.cancelled.set()
            self.by_id[job.id] = job
            self.by_chat[job.chat_id] = job
            try:
                self.persist(job)
            except Exception:
                self.by_id.pop(job.id, None)
                if old is None:
                    self.by_chat.pop(job.chat_id, None)
                else:
                    self.by_chat[job.chat_id] = old
                raise
            for key in list(self.by_id):
                if len(self.by_id) <= 32:
                    break
                old = self.by_id[key]
                if not old.active:
                    del self.by_id[key]
                    if self.by_chat.get(old.chat_id) is old:
                        del self.by_chat[old.chat_id]
        threading.Thread(target=self._run, args=(job,), daemon=True, name='chat-generation-' + job.id[:8]).start()
        return job

    def _run(self, job):
        acquired = False
        try:
            while not acquired:
                job.check_cancelled()
                acquired = self.serial.acquire(timeout=.2)
            job.check_cancelled()
            with job.condition:
                job.state = 'running'
            job.publish({'type': 'progress', 'phase': 'preparing'})
            response = self.producer(job.data, job)
            job.check_cancelled()
            job.finish(response)
        except GenerationCancelled as exc:
            job.fail(exc, cancelled=True)
        except Exception as exc:
            job.fail(exc)
        finally:
            if acquired:
                self.serial.release()

    def persist(self, job):
        with self.lock:
            # A delayed progress/final snapshot from an older request must never
            # overwrite the current request's messages or generation identity.
            if self.by_chat.get(job.chat_id) is not job:
                return
            snapshot = job.view()
            self.save(snapshot, job.data)
            job.last_save = time.monotonic()

    def current(self, chat_id):
        with self.lock:
            return self.by_chat.get(chat_id)

    def counts(self):
        with self.lock:
            return dict(collections.Counter(j.state for j in self.by_id.values()))

    def cancel(self, chat_id, generation_id='', request_id=''):
        with self.lock:
            job = self.by_id.get(generation_id)
            if not job and request_id:
                job = next((j for j in self.by_id.values() if j.chat_id == chat_id and j.request_id == request_id), None)
            if not job and request_id:
                self.cancelled_requests.add((chat_id, str(request_id)[:160]))
                return None
            if not job or job.chat_id != chat_id:
                raise ValueError('generation not found')
            if job.active:
                job.cancelled.set()
            return job
