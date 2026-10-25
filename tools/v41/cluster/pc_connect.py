"""illama PC registry, loopback control UI, and authenticated stage worker.

No remote shell, model downloads, firewall changes, or automatic prefix saves.
Only child engines created by this controller can be stopped through it.
"""
import argparse
from collections import deque
import copy
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import math
import os
from pathlib import Path
import queue
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit
import uuid
import webbrowser

# The native model path needs jinja2 and regex (bundled for a Python that lacks them; an installed copy wins) and
# tools/gguf_reader.py (model_tokenizer imports it by name). Appended, so nothing here shadows an installed module.
for _extra in (Path(__file__).resolve().parents[3] / 'third_party' / 'python', Path(__file__).resolve().parents[2]):
    if _extra.is_dir() and str(_extra) not in sys.path: sys.path.append(str(_extra))

from run_cluster import model_id
import app_api
import engines
import standalone_layout as layout

VERSION = 1
SHARED = ('split', 'capacity', 'context', 'batch', 'span', 'enc-skip', 'speculation')
NUMBERS = {
    'split': (1, 1024), 'capacity': (1024, 1048576), 'context': (1, 1048576),
    'batch': (1, 512), 'span': (1, 512), 'threads': (1, 1024), 'device': (0, 32),
    'timeout': (1, 3600), 'draft-max': (1, 5), 'draft-noise-id': (0, 2147483647),
    'engram-cache-mib': (0, 2147483647),
}
# Memory budgets are the operator's; the engine checks them against the RAM / VRAM it measures.
FLOATS = {'arena-gib': (0, 1e6), 'ram-margin-gib': (0, 1e6), 'slots-gib': (-1, 1e6), 'vram-margin-gib': (0, 1e6),
          'draft-confidence': (0, 1)}
ABOVE_ZERO = ('vram-margin-gib', 'ram-margin-gib')
ENUMS = {'speculation': ('off', 'lookup', 'dspark'), 'engram-cache': ('legacy', 'adaptive'),
         'engram-io': ('pread', 'ring')}
PATHS = ('engine', 'model', 'tokenizer', 'ranked', 'prefix-dir', 'draft-sidecar')
BOOLS = ('batch-auto', 'enc-skip', 'async-copy', 'cpu', 'vram-dynamic', 'ram-dynamic', 'vram-phase')
# Per-PC memory placement a central PC may read and change on a registered worker (never paths or shared values).
TUNABLE = ('arena-gib', 'ram-margin-gib', 'ram-dynamic', 'slots-gib', 'vram-margin-gib', 'vram-dynamic', 'vram-phase', 'engram-cache-mib', 'threads')
TUNABLE_DEFAULTS = {'vram-dynamic': True, 'vram-phase': True, 'ram-dynamic': True, 'ram-margin-gib': 2}
ACTIVE = ('preparing', 'loading', 'listening', 'ready', 'busy', 'stopping')


class Problem(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with tmp.open('x', encoding='utf-8') as f:
            os.chmod(tmp, 0o600)
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def ipv4(value, bind=False):
    try:
        address = ipaddress.IPv4Address(value)
    except (ValueError, TypeError):
        raise Problem('LAN 또는 Tailscale IPv4 주소를 입력하십시오.') from None
    if address.is_multicast or str(address) == '255.255.255.255' or (address.is_unspecified and not bind):
        raise Problem('실제 PC의 IPv4 주소를 입력하십시오.')
    return str(address)


def number(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise Problem(f'정수 범위는 {low}~{high}입니다.')
    return value


def endpoint(value):
    if not isinstance(value, str) or len(value) > 250:
        raise Problem('작업기 주소가 올바르지 않습니다.')
    try:
        u = urlsplit(value)
        if u.scheme not in ('http', 'https') or u.username or u.password or u.query or u.fragment or u.path.strip('/'):
            raise ValueError()
        host = ipv4(u.hostname)
        port = u.port or (443 if u.scheme == 'https' else 80)
        return f'{u.scheme}://{host}:{port}'
    except ValueError:
        raise Problem('작업기 주소는 http(s)://IPv4:포트 형식이어야 합니다.') from None


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise Problem('작업기 리다이렉트는 허용하지 않습니다.', 502)


def worker_request(node, route, payload):
    req = urllib.request.Request(node['url'] + '/worker/' + route,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={'Content-Type': 'application/json'} | ({'Authorization': 'Bearer ' + node['key']} if node['key'] else {}))
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect()), req


def http_problem(exc):
    messages = {401: '연결 키가 다릅니다. 작업기에서 연결 정보를 다시 복사하십시오.',
                403: '작업기의 허용 중앙 IP를 확인하십시오.',
                409: '작업기가 다른 세션을 사용 중이거나 설정이 다릅니다.'}
    return Problem(messages.get(exc.code, f'작업기 HTTP {exc.code}'), 502)


def remote(node, route, payload=None, timeout=6, detail=False):
    """detail: report the worker's own message for a refused (400/409) request."""
    opener, req = worker_request(node, route, payload)
    try:
        with opener.open(req, timeout=timeout) as response:
            raw = response.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                raise Problem('작업기 응답이 너무 큽니다.', 502)
            result = json.loads(raw)
        if not isinstance(result, dict) or result.get('service') != 'illama-worker' or result.get('protocol') != VERSION:
            raise Problem('illama 작업기 또는 연결 프로토콜이 일치하지 않습니다.', 502)
        return result
    except urllib.error.HTTPError as exc:
        if detail and exc.code in (400, 409):
            try: raise Problem(node['name'] + ': ' + str(json.loads(exc.read(64 * 1024))['error']), exc.code) from None
            except (OSError, ValueError, KeyError, TypeError): pass
        if exc.code == 404 and route == 'tune':
            raise Problem(node['name'] + ': 상대 PC의 연결 관리자가 메모리 배치 원격 설정을 지원하지 않습니다. 코드를 업데이트하십시오.', 502) from None
        if exc.code == 404 and route.startswith('profile'):
            raise Problem(node['name'] + ': 상대 PC의 연결 관리자가 PC별 모델 프로필을 지원하지 않습니다. 코드를 업데이트하십시오.', 502) from None
        raise http_problem(exc) from None
    except (OSError, ValueError) as exc:
        problem = Problem('작업기에 연결하지 못했습니다. 주소·포트·작업기 실행·방화벽을 확인하십시오.', 502)
        problem.transient = isinstance(exc, OSError)  # malformed JSON/protocol/auth are not transient outages
        raise problem from exc


def watch_remote(node, cancel, grace, warning, alive=lambda: True):
    """A brief control-HTTP outage must not tear down a healthy native TCP stage.
    Retry reads only; never replay a start/stop/command through this helper.
    """
    deadline = None
    while not cancel.is_set():
        if not alive(): raise Problem('로컬 엔진이 종료되었습니다.', 502)
        try:
            status = remote(node, 'status')
            warning('')
            return status
        except Problem as exc:
            if not getattr(exc, 'transient', False): raise
            now = time.monotonic()
            if deadline is None: deadline = now + grace
            # Keep the live native session until an explicit stop, even across a long outage.
            warning('상대 PC 상태 조회가 지연되어 연결 복구를 기다리고 있습니다.')
            cancel.wait(2.0)
    return None


def remote_stream(node, route, payload, timeout, emit):
    """Relay a remote front command. Problem.kept means the worker refused it before sending."""
    opener, req = worker_request(node, route, payload)
    try:
        with opener.open(req, timeout=timeout) as response:
            if response.headers.get_content_type() != 'application/x-ndjson':
                raise Problem('illama 작업기 또는 연결 프로토콜이 일치하지 않습니다.', 502)
            while line := response.readline(16 * 1024 * 1024 + 1):
                if len(line) > 16 * 1024 * 1024: raise Problem('작업기 응답이 너무 큽니다.', 502)
                if not line.strip(): continue
                event = json.loads(line)
                if not isinstance(event, dict): raise ValueError('event')
                if event.get('event') == 'error': raise Problem(str(event.get('error') or '상대 PC의 앞쪽 실행이 실패했습니다.'), 502)
                if event.get('event') == 'complete': return
                emit(event)
        problem = Problem('출력 연결이 완료 전에 종료되었습니다. 모델은 유지됩니다. 실행 상태를 확인하십시오.', 502)
        problem.kept = True
        raise problem
    except urllib.error.HTTPError as exc:
        problem = http_problem(exc)
        if exc.code in (400, 409):
            try: problem = Problem(str(json.loads(exc.read(64 * 1024))['error']), exc.code)
            except (OSError, ValueError, KeyError, TypeError): pass
        problem.kept = True
        raise problem from None
    except (OSError, ValueError) as exc:
        problem = Problem('출력 연결이 끊겼습니다. 모델은 유지됩니다. 연결 복구 후 실행 상태를 확인하십시오.', 502)
        problem.kept = True
        raise problem from exc


def remote_control(node, action):
    """Only lifecycle commands; source-IP/key authentication matches the worker."""
    if action not in ('status', 'start', 'stop'): raise Problem('지원하지 않는 원격 제어입니다.')
    opener, original = worker_request(node, 'status', None)
    route = '/control/status' if action == 'status' else '/control/worker/' + action
    req = urllib.request.Request(node['url'] + route, data=None if action == 'status' else b'{}',
                                 headers=dict(original.header_items()))
    try:
        with opener.open(req, timeout=6) as response:
            raw = response.read(65537)
            if len(raw) > 65536: raise ValueError('response size')
            result = json.loads(raw)
        if not isinstance(result, dict) or result.get('service') != 'illama-control' or result.get('protocol') != VERSION:
            raise Problem('상대 PC의 원격 대기 기능을 업데이트하십시오.', 502)
        return result
    except urllib.error.HTTPError as exc:
        if exc.code == 404: raise Problem('상대 PC에서 원격 대기 설정을 한 번 완료하십시오.', 502) from None
        if exc.code == 409: raise Problem('상대 PC가 모델을 사용 중입니다. 실행을 종료한 뒤 작업기를 끄십시오.', 409) from None
        raise http_problem(exc) from None
    except (OSError, ValueError) as exc:
        raise Problem('상대 PC의 원격 대기가 응답하지 않습니다. 최초 설정·로그인·방화벽을 확인하십시오.', 502) from exc


def ensure_remote_worker(node):
    try: return remote(node, 'status')
    except Problem as original:
        try: control = remote_control(node, 'status')
        except Problem: raise original
        if not control['worker_online']: remote_control(node, 'start')
        return remote(node, 'status')


def per_second(tokens, ms):
    return round(tokens * 1000 / ms, 2) if tokens and type(ms) in (int, float) and ms > 0 else None


class CommandTiming:
    """Prefill/decode rates of one manager command.  The average ('tps') is tokens over the native command's wall
    time - both PCs and their communication, the rate apps see.  Each PC's own rate is tokens over that stage's
    compute time: the front reports it in its done event (stage_ms), the back as a cumulative counter."""
    def __init__(self, phases, position, front_name, back_name, back_stage):
        self.phases, self.position, self.names, self.back_stage = list(phases), position, (front_name, back_name), back_stage
        self.back_before, self.results = self.read_back(), {}

    def read_back(self):
        try: value = self.back_stage()
        except Problem: return None
        return value if isinstance(value, dict) and type(value.get('ms')) in (int, float) else None

    def done(self, e):
        phase, reset = self.phases.pop(0) if self.phases else (None, False)
        start = 0 if reset else self.position
        self.position = e.get('position', self.position)
        after = self.read_back()
        back_ms = after['ms'] - self.back_before['ms'] if after and self.back_before else None
        self.back_before = after
        tokens = max(0, self.position - start)
        if not phase or not tokens: return None
        front_ms = e.get('stage_ms') if type(e.get('stage_ms')) in (int, float) else None
        result = {'phase': phase, 'tokens': tokens, 'ms': e.get('ms'), 'tps': per_second(tokens, e.get('ms')),
                  'pcs': [{'name': self.names[0], 'role': 'front', 'ms': front_ms, 'tps': per_second(tokens, front_ms)},
                          {'name': self.names[1], 'role': 'back', 'ms': back_ms, 'tps': per_second(tokens, back_ms)}]}
        self.results[phase] = result
        return result


def command_phases(lines):
    return [('prefill', line.startswith('prompt ')) if line.startswith(('prompt ', 'append ')) else
            ('decode', False) if line.startswith('generate ') else (None, False) for line in lines]


def validate_profile(cfg):
    if not isinstance(cfg, dict):
        raise Problem('실행 설정은 JSON 객체여야 합니다.')
    required = set(SHARED) | {'engine', 'model', 'timeout', 'threads'}
    if required - cfg.keys():
        raise Problem('빠진 실행 설정: ' + ', '.join(sorted(required - cfg.keys())))
    allowed = set(PATHS + BOOLS + ('engram', 'role', 'peer', 'bind', 'port')) | NUMBERS.keys() | FLOATS.keys() | ENUMS.keys()
    if set(cfg) - allowed:
        raise Problem('지원하지 않는 실행 설정: ' + ', '.join(sorted(set(cfg) - allowed)))
    for key, bounds in NUMBERS.items():
        if key in cfg:
            number(cfg[key], *bounds)
    for key, bounds in FLOATS.items():
        if key in cfg and (type(cfg[key]) not in (int, float) or not math.isfinite(cfg[key]) or not bounds[0] <= cfg[key] <= bounds[1]):
            raise Problem(f'{key} 범위: {bounds}')
        if key in ABOVE_ZERO and key in cfg and cfg[key] <= 0:
            raise Problem(f'{key} 값은 0보다 커야 합니다.')
    for key, choices in ENUMS.items():
        if key in cfg and cfg[key] not in choices:
            raise Problem(f'{key}: {", ".join(choices)}')
    for key in BOOLS:
        if key in cfg and type(cfg[key]) is not bool:
            raise Problem(key + ' 값은 true 또는 false여야 합니다.')
    for key in PATHS:
        if key in cfg and (not isinstance(cfg[key], str) or '\0' in cfg[key] or len(cfg[key]) > 4096):
            raise Problem(key + ' 경로가 올바르지 않습니다.')
    if not isinstance(cfg.get('engram', []), list) or any(not isinstance(p, str) or '\0' in p for p in cfg.get('engram', [])):
        raise Problem('Engram 경로는 문자열 목록이어야 합니다.')
    if cfg['capacity'] % 256 or cfg['context'] > cfg['capacity'] or cfg['span'] > cfg['batch']:
        raise Problem('할당 용량은 256의 배수, 문맥은 할당 이하, span은 batch 이하여야 합니다.')
    if cfg.get('speculation', 'off') != 'off' and cfg.get('draft-max', 5) >= cfg['batch']:
        raise Problem('추측 토큰 수는 batch보다 작아야 합니다.')
    return copy.deepcopy(cfg)


def shared(cfg):
    return {k: cfg[k] for k in SHARED}


_memory_cache = [0.0, None]


def host_memory():
    """RAM and NVIDIA GPU memory (GiB), temperature, power and load, cached for 2 s; fields the host cannot report are left out."""
    if _memory_cache[1] is not None and time.monotonic() - _memory_cache[0] < 2: return _memory_cache[1]
    gib, result = 1073741824, {}
    try:
        if os.name == 'nt':
            import ctypes
            class Status(ctypes.Structure):
                _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in
                            ('total', 'avail', 'page_total', 'page_avail', 'virt_total', 'virt_avail', 'ext')]
            s = Status(); s.length = ctypes.sizeof(Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
                result['ram_total'], result['ram_free'] = round(s.total / gib, 1), round(s.avail / gib, 1)
        else:
            info = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines() if ':' in line)
            result['ram_total'] = round(int(info['MemTotal'].split()[0]) / 1048576, 1)
            result['ram_free'] = round(int(info['MemAvailable'].split()[0]) / 1048576, 1)
    except (OSError, KeyError, ValueError, AttributeError): pass
    try:
        fields = ('name', 'memory.total', 'memory.used', 'memory.free', 'temperature.gpu', 'power.draw', 'power.limit', 'utilization.gpu')
        out = subprocess.run(['nvidia-smi', '--query-gpu=' + ','.join(fields), '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=3, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).stdout
        def num(v):  # "[N/A]" or "[Not Supported]" -> None
            try: return float(v)
            except ValueError: return None
        result['gpus'] = []
        for line in out.splitlines():
            v = [x.strip() for x in line.split(',')]
            if len(v) != len(fields): continue
            total, used, free, temp, power, limit, load = map(num, v[1:])
            gib_of = lambda mib: None if mib is None else round(mib / 1024, 1)
            result['gpus'].append({'name': v[0], 'vram_total': gib_of(total), 'vram_used': gib_of(used),
                                   'vram_free': gib_of(free), 'temp_c': temp, 'power_w': power, 'power_limit_w': limit, 'load_pct': load})
    except (OSError, ValueError, subprocess.SubprocessError): pass
    _memory_cache[:] = [time.monotonic(), result]
    return result


class Native:
    def __init__(self, cfg, digest, key, role, host, port, data):
        args = [cfg['engine'], '--model', cfg['model'], '--model-id', digest, '--role', role,
                '--peer' if role == 'front' else '--bind', host, '--port', str(port)]
        for k in list(NUMBERS) + list(FLOATS) + list(ENUMS):
            if k in cfg:
                args += ['--' + k, str(cfg[k])]
        for k in ('ranked', 'prefix-dir', 'draft-sidecar'):
            if cfg.get(k):
                args += ['--' + k, cfg[k]]
        for directory in cfg.get('engram', []):
            args += ['--engram', directory]
        if 'batch-auto' in cfg: args += ['--batch-auto', 'on' if cfg['batch-auto'] else 'off']
        if cfg.get('async-copy'): args += ['--async-copy']
        if cfg.get('cpu'): args += ['--cpu']
        if not cfg.get('enc-skip', True): args += ['--no-enc-skip']
        args += ['--vram-dynamic', 'on' if cfg.get('vram-dynamic', True) else 'off',
                 '--ram-dynamic', 'on' if cfg.get('ram-dynamic', True) else 'off',
                 '--vram-phase', 'on' if cfg.get('vram-phase', True) else 'off']
        self.events = queue.Queue()
        self.listening = threading.Event()
        self.errors = deque(maxlen=40)
        self.guard = threading.Lock()
        self.limit, self.capacity, self.position = cfg['context'], cfg['capacity'], 0
        self.history = []   # the tokens in the engine's KV after the last completed request (prompt + generated)
        log = data / ('native-' + role + '.log')
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding='utf-8', errors='replace', bufsize=1,
            env=dict(layout.engine_env(), DS41_CLUSTER_KEY=key, ILLAMA_PROFILE_FLAG=str((data/'profile-bottlenecks.flag').resolve())), creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        def stderr():
            with log.open('w', encoding='utf-8') as f:
                for line in self.proc.stderr:
                    if line.startswith('{"event":"bottleneck"'):
                        try:
                            record=json.loads(line);record.update(recorded_at=time.time(),pid=self.proc.pid)
                            target=data/('bottleneck-'+role+'.jsonl')
                            if target.exists() and target.stat().st_size>=8*1024*1024:
                                oldest=target.with_suffix('.jsonl.2')
                                if oldest.exists():oldest.unlink()
                                older=target.with_suffix('.jsonl.1')
                                if older.exists():older.replace(oldest)
                                target.replace(older)
                            with target.open('a',encoding='utf-8') as detail:detail.write(json.dumps(record)+'\n')
                        except (ValueError,OSError) as exc:self.errors.append('Bottleneck log failed: '+str(exc))
                        continue
                    self.errors.append(line.rstrip())
                    f.write(line); f.flush()
                    if 'cluster: listening on ' in line: self.listening.set()
                    if 'cluster: reconnecting; session preserved' in line: self.events.put({'event': 'network', 'state': 'reconnecting'})
        self.stage = {'ms': 0.0, 'tokens': 0}   # the back stage's cumulative compute (engine 'stage' lines)
        def stdout():
            metrics=data/('native-metrics-'+role+'.jsonl')
            for line in self.proc.stdout:
                if line.startswith('{'):
                    try: event = json.loads(line)
                    except ValueError: self.errors.append('Invalid engine JSON'); continue
                    if event.get('event') in ('done','speculation'):
                        try:
                            with metrics.open('a',encoding='utf-8') as record:
                                record.write(json.dumps(dict(event, recorded_at=time.time(), pid=self.proc.pid, role=role, model_id=digest, cpu=cfg.get('cpu',False), threads=cfg['threads'], span=cfg['span'], batch_ceiling=cfg['batch'], speculation=cfg.get('speculation','off'))) + '\n')
                        except OSError as exc: self.errors.append('Metrics log write failed: '+str(exc))
                    if event.get('event') == 'stage': self.stage = {'ms': event.get('ms'), 'tokens': event.get('tokens')}
                    else: self.events.put(event)
            self.events.put(None)
        self.readers = [threading.Thread(target=stderr, daemon=True), threading.Thread(target=stdout, daemon=True)]
        for t in self.readers: t.start()

    def error(self):
        return '\n'.join(self.errors)[-4000:] or '엔진이 종료되었습니다. 모델과 실행 설정을 확인하십시오.'

    def event(self, timeout):
        while True:
            try: event = self.events.get(timeout=timeout)
            except queue.Empty: raise Problem('엔진 응답 시간이 초과되었습니다.', 504) from None
            if event is None: raise Problem(self.error(), 502)
            if event.get('event') != 'network': break
        for field in ('position', 'context', 'capacity'):
            if field in event: setattr(self, 'limit' if field == 'context' else field, event[field])
        return event

    def command(self, line, timeout, emit=lambda _: None):
        if self.proc.poll() is not None: raise Problem(self.error(), 502)
        self.proc.stdin.write(line + '\n'); self.proc.stdin.flush()
        while True:
            event = self.event(timeout + 10)
            emit(event)
            if event['event'] == 'error':
                raise Problem(str(event.get('error') or 'Engine command rejected.'), 400 if event.get('recoverable') else 502)
            if event['event'] == 'done': return event

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try: self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired: self.proc.kill(); self.proc.wait(timeout=5)
        for t in self.readers: t.join(timeout=2)
        for pipe in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            try: pipe.close()
            except OSError: pass


class Controller:
    def __init__(self, data, profiles):
        self.data = Path(data).resolve()
        self.data.mkdir(parents=True, exist_ok=True)
        # One process owns each registry, including both its front and back stages.
        self.lockfile = (self.data / '.lock').open('a+b')
        try:
            if os.name == 'nt':
                import msvcrt
                self.lockfile.seek(0); self.lockfile.write(b'0'); self.lockfile.flush(); self.lockfile.seek(0)
                msvcrt.locking(self.lockfile.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.lockfile.close()
            raise Problem('이 데이터 폴더를 사용하는 PC 연결 관리자가 이미 실행 중입니다.') from None
        self.guard = threading.RLock()
        self.csrf = secrets.token_urlsafe(32)
        self.worker_server = None
        self.control_server = None
        self.control_error = ''
        self.front = self.back = None
        self.front_job = self.back_job = None
        self.front_cancel = threading.Event(); self.back_cancel = threading.Event()
        self.front_state = {'phase': 'idle', 'error': ''}
        self.back_state = {'phase': 'idle', 'error': ''}
        self.node_status = {}
        self.tokenizer = None
        self.session = None
        self.last_back_session = ''
        self.last_node_id = None             # the PC the application API starts a session with
        self.api = app_api.ChatAdapter(self)  # /v1 on this manager's loopback ports
        # the other local models (Qwen, Gemma, Muse, Raon, ...) on this PC through `illama serve`
        self.catalog = engines.Catalog(layout.model_folders(),
                                       cache=self.data / 'model-headers.json')
        self.llama = engines.LlamaBackend(self.data, release=self.release_for_local,
                                          settings=lambda model_id: self.local_model_settings(model_id))
        self.file = self.data / 'connections.json'
        if self.file.exists():
            self.saved = json.loads(self.file.read_text(encoding='utf-8'))
        else:
            presets = {}
            for role, name in [('front', '5090-front.json'), ('back', '5070ti-back.json')]:
                path = Path(profiles).resolve() / name
                cfg = json.loads(path.read_text(encoding='utf-8'))
                for k in PATHS:
                    if cfg.get(k) and not Path(cfg[k]).is_absolute(): cfg[k] = str((path.parent / cfg[k]).resolve())
                cfg['engram'] = [str((path.parent / p).resolve()) for p in cfg.get('engram', [])]
                cfg['prefix-dir'] = str(self.data / 'prefixes')
                presets[role] = cfg
            self.saved = {'id': uuid.uuid4().hex, 'name': socket.gethostname(), 'nodes': [], 'profiles': presets,
                          'worker': {'bind': '0.0.0.0', 'allow': '', 'advertise': '', 'port': 19442, 'engine_port': 19441,
                                     'key': secrets.token_urlsafe(40)}}
            self.persist()

        self.saved['profiles'] = {role: layout.stage_profile(cfg) for role, cfg in self.saved['profiles'].items()}

    def diagnostics(self, body=None):
        if body is not None:
            if set(body)!={'enabled'} or type(body.get('enabled')) is not bool:
                raise Problem('enabled는 true 또는 false여야 합니다.',400)
            flag=self.data/'profile-bottlenecks.flag'
            if body['enabled']:flag.touch()
            else:flag.unlink(missing_ok=True)
        return {'enabled':(self.data/'profile-bottlenecks.flag').exists(),
                'scope':'this-pc','applies_live':True,'poll_seconds':1,
                'directory':str(self.data),'files':['bottleneck-front.jsonl','bottleneck-back.jsonl'],
                'rotation_mib':8,'backups':2}

    def local_model_settings(self, model_id):
        return {'performance':self.saved.get('inference_optimizations',False),
                'specialized-kernels':False,
                **self.saved.get('local_models',{}).get(model_id,{})}

    def persist(self):
        atomic_json(self.file, self.saved)

    def active(self):
        return self.front_state['phase'] in ACTIVE or self.back_state['phase'] in ACTIVE

    def public_nodes(self):
        return [{k: n[k] for k in ('id', 'name', 'url')} | {'status': self.node_status.get(n['id'])} for n in self.saved['nodes']]

    def status(self):
        from pc_start import autostart_installed
        with self.guard:
            for role in ('front', 'back'):
                proc, state = getattr(self, role), getattr(self, role + '_state')
                if proc and proc.proc.poll() is not None and state['phase'] in ACTIVE and state['phase'] != 'stopping':
                    state.update(phase='failed', error=proc.error())
            return {'name': self.saved['name'], 'id': self.saved['id'], 'csrf': self.csrf,
                    'nodes': self.public_nodes(), 'profiles': copy.deepcopy(self.saved['profiles']),
                    'diagnostics': self.diagnostics(),
                    'worker': {k: v for k, v in self.saved['worker'].items() if k != 'key'} | {'online': self.worker_server is not None},
                    'remote_control': {'online': self.control_server is not None,
                        'enabled': self.saved.get('remote_control', False), 'error': self.control_error,
                        'autostart': autostart_installed()},
                    'app_bridge': {'tokenizer': 'dsv41', 'engine_files_modified': False},
                    'front': dict(self.front_state) | ({'position': self.front.position, 'context': self.front.limit} if self.front else {}),
                    'back': dict(self.back_state)}

    def worker_status(self):
        state = self.status()
        cfg, front = self.saved['profiles']['back'], self.saved['profiles']['front']
        return {'service': 'illama-worker', 'protocol': VERSION, 'id': self.saved['id'], 'name': self.saved['name'],
                'engine_family': 'deepseek41', 'shared': shared(cfg), 'model': Path(cfg['model']).name,
                'missing': self.missing(cfg), 'engine_port': self.saved['worker']['engine_port'],
                'runtime': state['back'],
                'back_stage': self.back.stage if self.back else None,   # per-PC rates on the central PC
                # Lets a central PC keep its back layers and have this PC host the front stage.
                'front': {'shared': shared(front), 'model': Path(front['model']).name, 'missing': self.missing(front)},
                'front_runtime': {k: state['front'][k] for k in ('phase', 'error', 'session', 'position', 'context') if k in state['front']},
                'tuning': self.tuning(), 'memory': host_memory()}

    def tuning(self):
        return {role: {k: cfg.get(k, TUNABLE_DEFAULTS.get(k)) for k in TUNABLE} for role, cfg in self.saved['profiles'].items()}

    def tune(self, body):
        """Change only the memory placement values; refused while an engine of this PC runs."""
        values = body.get('profiles')
        if not isinstance(values, dict) or not values or set(values) - {'front', 'back'}: raise Problem('앞쪽·뒤쪽 메모리 배치 값이 필요합니다.')
        with self.guard:
            if self.active(): raise Problem('이 PC의 실행을 종료한 뒤 메모리 배치를 변경하십시오.', 409)
            profiles = copy.deepcopy(self.saved['profiles'])
            for role, v in values.items():
                if not isinstance(v, dict) or set(v) - set(TUNABLE): raise Problem('변경할 수 있는 값: ' + ', '.join(TUNABLE))
                profiles[role].update(v)
                profiles[role] = validate_profile(profiles[role])
            self.saved['profiles'] = profiles; self.persist()
        return self.tuning()

    # ---- model profiles by PC: which DeepSeek part each file holds is read from the file (no role to choose)
    PROFILE_SHARED = ('split', 'capacity', 'context', 'batch', 'batch-auto', 'draft-max')
    PROFILE_DEFAULTS = {'batch-auto': False, 'draft-max': 5}   # what the engine uses when a profile does not set them

    def model_profile(self):
        """This PC's model profile: its DeepSeek files (part detected from each file), the values both PCs share, and
        the other local models with this PC's settings for them."""
        with self.guard:
            profiles = copy.deepcopy(self.saved['profiles'])
            local = copy.deepcopy(self.saved.get('local_models', {}))
        files, seen = [], set()
        for role in ('front', 'back'):
            cfg = profiles[role]
            if not cfg.get('model') or cfg['model'] in seen: continue
            seen.add(cfg['model'])
            part, layers = engines.deepseek_part(cfg['model']) if Path(cfg['model']).is_file() else (None, None)
            files.append({'model': cfg['model'], 'tokenizer': cfg.get('tokenizer', ''), 'engram': cfg.get('engram', []),
                          'part': part or role, 'layers': layers, 'exists': Path(cfg['model']).is_file(),
                          'missing': self.missing(cfg)})
        models = [{k: m[k] for k in ('id', 'arch', 'name', 'size', 'context_length', 'placement', 'source', 'path')} |
                  {'vision': bool(m['projector']), 'draft': bool(m.get('draft_path') or m.get('native_config')), 'native': bool(m.get('native_config')), 'settings': self.local_model_settings(m['id']) | {'kv-cache':engines.model_kv(m,local.get(m['id'],{}))}}
                  for m in sorted(self.catalog.refresh().values(), key=lambda m: m['id'])]
        return {'service': 'illama-worker', 'protocol': VERSION, 'name': self.saved['name'],
                'deepseek': {'files': files, 'shared': {k: profiles['front'].get(k, self.PROFILE_DEFAULTS.get(k)) for k in self.PROFILE_SHARED}},
                'models': models, 'active': self.active(), 'memory': host_memory()}

    def save_model_profile(self, body):
        """DeepSeek files (each assigned to the part it holds), shared values (both parts), other models' settings."""
        if not isinstance(body, dict): raise Problem('모델 프로필이 필요합니다.')
        with self.guard:
            if self.active() or self.llama.status()['model']: raise Problem('모델을 언로드한 뒤 모델 프로필을 바꾸십시오.', 409)
            profiles = copy.deepcopy(self.saved['profiles'])
            if 'deepseek' in body:
                ds = body['deepseek']
                if not isinstance(ds, dict): raise Problem('DeepSeek 설정이 올바르지 않습니다.')
                if 'files' in ds:
                    if not isinstance(ds['files'], list) or len(ds['files']) > 2: raise Problem('DeepSeek 파일은 두 개까지입니다.')
                    assigned = {}
                    for f in ds['files']:
                        model = f.get('model') if isinstance(f, dict) else None
                        if not isinstance(model, str) or not model.strip(): continue
                        model = model.strip()
                        if not Path(model).is_absolute() or not Path(model).is_file(): raise Problem('모델 파일이 이 PC에 없습니다: ' + model)
                        part, _ = engines.deepseek_part(model)
                        if not part: raise Problem('DeepSeek V4.1 GGUF가 아닙니다: ' + model)
                        engram = f.get('engram', [])
                        if not isinstance(engram, list) or not all(isinstance(x, str) for x in engram): raise Problem('Engram 폴더 목록이 올바르지 않습니다.')
                        values = {'model': model, 'tokenizer': str(f.get('tokenizer') or '').strip(), 'engram': [x.strip() for x in engram if x.strip()]}
                        for role in (('front', 'back') if part == 'full' else (part,)):
                            if role in assigned: raise Problem(('앞쪽' if role == 'front' else '뒤쪽') + ' 부분 파일이 두 개입니다.')
                            assigned[role] = values
                    for role in ('front', 'back'):
                        profiles[role].update(assigned.get(role, {'model': '', 'tokenizer': '', 'engram': []}))
                shared = ds.get('shared', {})
                if not isinstance(shared, dict) or set(shared) - set(self.PROFILE_SHARED): raise Problem('공통 값: ' + ', '.join(self.PROFILE_SHARED))
                for role in ('front', 'back'): profiles[role].update(shared)
                profiles = {role: validate_profile(cfg) for role, cfg in profiles.items()}
            local = copy.deepcopy(self.saved.get('local_models', {}))
            models = body.get('models') or {}
            if not isinstance(models, dict): raise Problem('모델 설정이 올바르지 않습니다.')
            for model_id, v in models.items():
                allowed={'context','batch','batch-auto','draft-max','threads','vram-margin-gib','kv-cache','performance','specialized-kernels'}
                if not isinstance(model_id,str) or model_id not in self.catalog.refresh() or not isinstance(v,dict) or set(v)-allowed:
                    raise Problem('지원하는 모델 실행 설정을 입력하십시오.')
                entry=self.catalog.get(model_id);checked={}
                for k,value in v.items():
                    if k=='context' and value in (None,'',0):continue
                    if k=='kv-cache':
                        supported=('fp16','int8','q4_0','k8v4') if entry.get('native_config') else ('fp16','int8','q4_0')
                        if not isinstance(value,str) or value not in supported:raise Problem('지원하지 않는 KV 캐시 형식입니다.')
                        checked[k]=value;continue
                    if k in ('batch-auto','performance','specialized-kernels'):
                        if type(value) is not bool:raise Problem('자동 배치는 켜기·끄기 값이어야 합니다.')
                        checked[k]=value;continue
                    bounds={'context':(512,1048576),'batch':(1,4096),'draft-max':(1,16),'threads':(1,256),'vram-margin-gib':(.1,256)}
                    if k=='draft-max' and not(entry.get('draft_path') or entry.get('native_config')):raise Problem('이 모델에는 추측 모델이 없습니다.')
                    if k=='vram-margin-gib':
                        if type(value) not in (int,float) or not .1<=value<=256:raise Problem('VRAM 여유 범위는 0.1~256 GiB입니다.')
                        if entry.get('native_config'):raise Problem('이 네이티브 경로는 VRAM 여유 직접 지정을 지원하지 않습니다.')
                    else:value=number(value,*bounds[k])
                    if k!='vram-margin-gib' and (type(value) is bool or int(value)!=value):raise Problem('정수를 입력하십시오.')
                    checked[k]=value if k=='vram-margin-gib' else int(value)
                local[model_id]=checked
            if 'name' in body:
                name = body['name']
                if not isinstance(name, str) or not name.strip() or len(name) > 100: raise Problem('이 PC 이름을 입력하십시오.')
                self.saved['name'] = name.strip()
            self.saved['profiles'], self.saved['local_models'] = profiles, local
            self.persist()
        return self.model_profile()

    def layer_layout(self, body, save=False):
        """A model's placement plan. No allocation, process start or engine changes here."""
        model=body.get('model')
        if model=='__deepseek__':model=app_api.MODEL_ID
        if model==app_api.MODEL_ID:
            layers=40
        else:
            entry=self.catalog.get(model) if isinstance(model,str) else None
            if entry is None:raise Problem('등록된 모델을 선택하십시오.')
            head=self.catalog.header(Path(entry['path']))
            layers=head.get('layers') if head else None
        if type(layers) is not int or layers<1:raise Problem('모델의 레이어 수를 확인할 수 없습니다.')
        with self.guard:
            pcs=[{'id':'local','name':self.saved['name']+' (이 PC)'}]+[
                {'id':n['id'],'name':n['name']} for n in self.saved['nodes']]
            if save:
                rows=body.get('rows')
                if not isinstance(rows,list) or not 1<=len(rows)<=256:raise Problem('레이어 배치를 1~256개 입력하십시오.')
                checked=[];known={p['id'] for p in pcs}
                for r in rows:
                    if not isinstance(r,dict) or set(r)!={'pc','start','end','memory','gpu'}:raise Problem('레이어 배치 형식이 올바르지 않습니다.')
                    if not isinstance(r['pc'],str) or r['pc'] not in known:raise Problem('등록된 PC를 선택하십시오.')
                    lo=number(r['start'],0,layers-1);hi=number(r['end'],1,layers)
                    if hi<=lo:raise Problem('끝 레이어는 시작 레이어보다 뒤여야 합니다.')
                    if r['memory'] not in ('ram','gpu'):raise Problem('RAM 또는 GPU를 선택하십시오.')
                    gpu=number(r['gpu'],0,31) if r['memory']=='gpu' else None
                    checked.append({'pc':r['pc'],'start':lo,'end':hi,'memory':r['memory'],'gpu':gpu})
                checked.sort(key=lambda r:r['start'])
                position=0
                for r in checked:
                    if r['start']!=position:raise Problem('레이어가 겹치거나 빠져 있습니다. 0부터 마지막 레이어까지 한 번씩 배치하십시오.')
                    position=r['end']
                if position!=layers:raise Problem('마지막 레이어까지 배치하십시오.')
                self.saved.setdefault('layer_layouts',{})[model]=checked;self.persist()
            rows=copy.deepcopy(self.saved.get('layer_layouts',{}).get(model))
            saved=rows is not None
            if rows is None:rows=[{'pc':'local','start':0,'end':layers,'memory':'gpu','gpu':0}]
            count=len({r['pc'] for r in rows})
            return {'model':model,'layers':layers,'pcs':pcs,'rows':rows,'saved':saved,
                    'pc_count':count,'configuration':'single-pc' if count==1 else 'multi-pc','applied_to_engine':False}

    def profile_info(self, node_id):
        """The model profile of this PC ('' id) or of a registered worker."""
        if not node_id: return self.model_profile()
        with self.guard: node = self.node(node_id)
        return remote(node, 'profile', {}, timeout=30) | {'name': node['name']}

    def profile_target(self, body):
        node_id = body.get('id') or ''
        values = {k: body[k] for k in ('deepseek', 'models', 'name') if k in body}
        if not node_id: return self.save_model_profile(values)
        values.pop('name', None)   # a PC's name is set on that PC
        with self.guard: node = self.node(node_id)
        return remote(node, 'profile/save', values, timeout=30, detail=True) | {'name': node['name']}

    def tuning_info(self, node_id):
        """Memory placement of this PC ('' id) or of a registered worker, with its RAM/VRAM."""
        if not node_id: return {'name': self.saved['name'], 'tuning': self.tuning(), 'memory': host_memory()}
        with self.guard: node = self.node(node_id)
        result = remote(node, 'status')
        if 'tuning' not in result: raise Problem(node['name'] + ': 상대 PC의 연결 관리자가 메모리 배치 원격 설정을 지원하지 않습니다. 코드를 업데이트하십시오.', 502)
        return {'name': node['name'], 'tuning': result['tuning'], 'memory': result.get('memory', {})}

    def monitor(self):
        """This PC and every registered worker: RAM/GPU readings, fetched in parallel with a short timeout."""
        with self.guard: nodes = copy.deepcopy(self.saved['nodes'])
        rows = [None] * len(nodes)
        def fetch(i, node):
            try:
                r = remote(node, 'status', timeout=3)
                rows[i] = {'id': node['id'], 'name': node['name'], 'online': True, 'memory': r['memory']} if 'memory' in r else \
                          {'id': node['id'], 'name': node['name'], 'online': True, 'error': '상대 PC의 연결 관리자가 상태 표시를 지원하지 않습니다. 코드를 업데이트하십시오.'}
            except Problem as exc:
                rows[i] = {'id': node['id'], 'name': node['name'], 'online': False, 'error': str(exc)}
        threads = [threading.Thread(target=fetch, args=(i, n), daemon=True) for i, n in enumerate(nodes)]
        for t in threads: t.start()
        for t in threads: t.join(5)
        rows = [r or {'id': n['id'], 'name': n['name'], 'online': False, 'error': '응답 시간 초과'} for r, n in zip(rows, nodes)]
        return {'pcs': [{'id': '', 'name': self.saved['name'], 'online': True, 'memory': host_memory()}] + rows}

    def tune_target(self, body):
        node_id = body.get('id') or ''
        if not node_id:
            self.tune(body); return self.tuning_info('')
        with self.guard: node = self.node(node_id)
        result = remote(node, 'tune', {'profiles': body.get('profiles')}, timeout=15, detail=True)
        return {'name': node['name'], 'tuning': result['tuning'], 'memory': result.get('memory', {})}

    @staticmethod
    def missing(cfg):
        missing = [k for k in ('engine', 'model') if not cfg.get(k) or not Path(cfg[k]).is_file()]
        for path in cfg.get('engram', []):
            if not Path(path).is_dir(): missing.append('engram: ' + path)
        if cfg.get('draft-sidecar') and not Path(cfg['draft-sidecar']).is_file(): missing.append('draft-sidecar')
        return missing

    def node(self, node_id):
        for node in self.saved['nodes']:
            if node['id'] == node_id: return copy.deepcopy(node)
        raise Problem('등록된 PC를 찾을 수 없습니다.', 404)

    def save_node(self, body):
        with self.guard:
            node_id = body.get('id') or uuid.uuid4().hex
            if not re.fullmatch(r'[A-Za-z0-9_-]{1,60}', node_id): raise Problem('올바르지 않은 PC ID입니다.')
            old = next((n for n in self.saved['nodes'] if n['id'] == node_id), None)
            if self.session and self.session['node']['id'] == node_id: raise Problem('실행을 종료한 뒤 연결 정보를 수정하십시오.', 409)
            name = body.get('name', '')
            if not isinstance(name, str) or not name.strip() or len(name) > 100: raise Problem('PC 이름을 입력하십시오.')
            key = body.get('key') or (old['key'] if old else '')
            # An empty key registers a keyless worker, which checks only the allowed central IP.
            if not isinstance(key, str) or not re.fullmatch(r'([A-Za-z0-9_-]{32,256})?', key): raise Problem('작업기의 연결 정보를 복사하여 등록하십시오.')
            node = {'id': node_id, 'name': name.strip(), 'url': endpoint(body.get('url')), 'key': key}
            self.saved['nodes'] = [node if n['id'] == node_id else n for n in self.saved['nodes']]
            if not old: self.saved['nodes'].append(node)
            self.node_status.pop(node_id, None); self.persist()
            return {'id': node_id}

    def delete_node(self, node_id):
        with self.guard:
            self.node(node_id)
            if self.session and self.session['node']['id'] == node_id: raise Problem('실행 중인 PC는 먼저 실행을 종료하십시오.', 409)
            self.saved['nodes'] = [n for n in self.saved['nodes'] if n['id'] != node_id]
            self.node_status.pop(node_id, None); self.persist()
        return {'deleted': True}

    def probe(self, node_id):
        with self.guard: node = self.node(node_id)
        start = time.monotonic()
        try:
            result = remote(node, 'status')
            if result['id'] == self.saved['id']: raise Problem('자기 자신의 작업기입니다. 다른 PC를 선택하십시오.')
            result = {'online': True, 'latency_ms': round((time.monotonic() - start) * 1000),
                      'checked_at': time.time(), **result}
        except Problem as exc:
            result = {'online': False, 'error': str(exc), 'checked_at': time.time()}
            try:
                control = remote_control(node, 'status')
                result.update(control_online=True, error='원격 대기 중 · 작업기 꺼짐. 원격 작업기 켜기를 누르십시오.')
                if control['worker_online']: result['error'] = str(exc)
            except Problem: pass
        with self.guard: self.node_status[node_id] = result
        return result

    def inference_settings(self, body):
        values=body.get('profiles')
        allowed={'batch','batch-auto','draft-max'}
        if not isinstance(values,dict) or not values or set(values)-{'front','back'}: raise Problem('앞쪽·뒤쪽 실행 설정이 필요합니다.')
        with self.guard:
            if self.active(): raise Problem('모델을 언로드한 뒤 배치·추측 설정을 바꾸십시오.',409)
            profiles=copy.deepcopy(self.saved['profiles'])
            for role,changes in values.items():
                if not isinstance(changes,dict) or set(changes)-allowed: raise Problem('배치 크기·자동 배치·추측 상한만 변경할 수 있습니다.')
                profiles[role].update(changes);profiles[role]=validate_profile(profiles[role])
            self.saved['profiles']=profiles;self.persist()
            return {'profiles':copy.deepcopy(profiles)}

    def configure(self, body):
        with self.guard:
            if self.control_server: raise Problem('원격 대기를 해제한 뒤 이 PC 설정을 변경하십시오.', 409)
            if self.active() or self.worker_server: raise Problem('실행과 작업기를 종료한 뒤 이 PC 설정을 변경하십시오.', 409)
            name = body.get('name')
            if not isinstance(name, str) or not name.strip() or len(name) > 100: raise Problem('이 PC 이름을 입력하십시오.')
            profiles = body.get('profiles', {})
            if set(profiles) != {'front', 'back'}: raise Problem('앞쪽·뒤쪽 실행 설정이 모두 필요합니다.')
            profiles = {k: validate_profile(v) for k, v in profiles.items()}
            for cfg in profiles.values():
                for k in PATHS:
                    if cfg.get(k) and not Path(cfg[k]).is_absolute(): cfg[k] = str((self.data / cfg[k]).resolve())
                cfg['engram'] = [str((self.data / p).resolve()) for p in cfg.get('engram', [])]
            w = body.get('worker', {})
            w = {'bind': ipv4(w.get('bind'), True), 'allow': ipv4(w['allow']) if w.get('allow') else '',
                 'advertise': ipv4(w['advertise']) if w.get('advertise') else '',
                 'port': number(w.get('port'), 1024, 65535), 'engine_port': number(w.get('engine_port'), 1024, 65535),
                 'keyless': w.get('keyless') is True, 'key': self.saved['worker']['key']}
            if w['port'] == w['engine_port']: raise Problem('관리 포트와 연산 포트는 달라야 합니다.')
            self.saved.update(name=name.strip(), profiles=profiles, worker=w); self.persist()
        return {'saved': True}

    def start_worker(self):
        with self.guard:
            if self.worker_server: return {'started': True}
            w = self.saved['worker']
            if not w['allow'] or not w['advertise']: raise Problem('허용 중앙 IP와 이 PC의 접속 IP를 입력하십시오.')
            if self.control_server:
                self.worker_server = self.control_server
            else:
                self.worker_server = make_server(self, w['bind'], w['port'], worker=True)
                threading.Thread(target=self.worker_server.serve_forever, daemon=True).start()
        return {'started': True}

    def control_status(self):
        with self.guard:
            return {'service': 'illama-control', 'protocol': VERSION, 'name': self.saved['name'],
                    'id': self.saved['id'], 'worker_online': self.worker_server is not None, 'active': self.active()}

    def start_control(self):
        with self.guard:
            w = self.saved['worker']
            if not w['allow'] or not w['advertise']: raise Problem('허용 중앙 IP와 이 PC의 접속 IP를 먼저 저장하십시오.')
            if not self.control_server:
                if self.worker_server:
                    self.control_server = self.worker_server
                else:
                    self.control_server = make_server(self, w['advertise'], w['port'], worker=True)
                    threading.Thread(target=self.control_server.serve_forever, daemon=True).start()
            self.saved['remote_control'] = True
            self.control_error = ''
            self.persist()
        return self.control_status()

    def stop_control(self, persist=True):
        with self.guard:
            server, self.control_server = self.control_server, None
            if persist:
                self.saved['remote_control'] = False
                self.persist()
            keep = server is self.worker_server
        if server and not keep:
            server.shutdown(); server.server_close()
        return {'stopped': True}

    def remote_worker(self, node_id, action):
        with self.guard: node = self.node(node_id)
        result = remote_control(node, action)
        self.probe(node_id)
        return result

    def remote_stop_worker(self):
        with self.guard:
            if self.active(): raise Problem('모델을 사용 중입니다. 실행을 종료한 뒤 작업기를 끄십시오.', 409)
            return self.stop_worker()

    def pairing(self):
        with self.guard:
            if not self.worker_server: raise Problem('작업기를 먼저 시작하십시오.')
            w = self.saved['worker']
            return {'name': self.saved['name'], 'url': f"http://{w['advertise']}:{w['port']}", 'key': '' if w.get('keyless') else w['key']}

    def stop_worker(self):
        with self.guard: own_back = bool(self.session and self.session['role'] == 'back')
        if not own_back: self.stop_back()  # a back stage this PC drives belongs to its own session
        if self.front_state.get('remote'): self.stop_front()
        with self.guard: server, self.worker_server = self.worker_server, None
        if server and server is not self.control_server: server.shutdown(); server.server_close()
        return {'stopped': True}

    def digest(self, cfg):
        missing = self.missing(cfg)
        if missing: raise Problem('이 PC에서 설정할 경로: ' + ', '.join(missing))
        if re.search(r'-\d{5}-of-\d{5}\.gguf$', cfg['model']):
            raise Problem('현재 분산 엔진은 단일 파일 GGUF가 필요합니다.')
        model = Path(cfg['model'])
        cache = hashlib.sha256(str(model.resolve()).encode()).hexdigest()[:24]
        return model_id(model, self.data / 'hashes' / (cache + '.json'))

    def start_back(self, body):
        with self.guard:
            state = self.back_state
            if state['phase'] in ACTIVE or self.front_state['phase'] in ACTIVE or (self.back_job and self.back_job.is_alive()):
                if body.get('session') == state.get('session'): return self.worker_status()
                raise Problem('이 PC에서 다른 실행이 진행 중입니다.', 409)
            for k in ('session', 'key', 'model_id'):
                if not isinstance(body.get(k), str) or not re.fullmatch(r'[A-Za-z0-9_-]{32,128}', body[k]): raise Problem('잘못된 세션 정보입니다.')
            cfg = copy.deepcopy(self.saved['profiles']['back'])
            if body.get('shared') != shared(cfg): raise Problem('두 PC의 분할·문맥·배치·추측 설정이 다릅니다.', 409)
            self.back_cancel = threading.Event()
            cancel = self.back_cancel
            self.back_state = {'phase': 'preparing', 'error': '', 'session': body['session']}
            def work():
                try:
                    digest = self.digest(cfg)
                    if digest != body['model_id']: raise Problem('두 PC의 모델 SHA-256이 다릅니다.')
                    with self.guard:
                        if cancel.is_set(): return
                        self.back_state.update(phase='loading')
                        if self.back: self.back.close()
                        w = self.saved['worker']
                        self.back = Native(cfg, digest, body['key'], 'back', w['bind'], w['engine_port'], self.data)
                        proc = self.back
                    deadline = time.monotonic() + cfg['timeout']
                    while not cancel.wait(.1):
                        if proc.proc.poll() is not None: raise Problem(proc.error())
                        if proc.listening.is_set():
                            with self.guard:
                                if not cancel.is_set(): self.back_state.update(phase='listening')
                            return
                        if time.monotonic() > deadline: raise Problem('뒤쪽 엔진 시작 시간이 초과되었습니다.')
                except Exception as exc:
                    with self.guard:
                        if not cancel.is_set():
                            self.back_state.update(phase='failed', error=str(exc))
                            if self.back: self.back.close()
                finally:
                    with self.guard:
                        if cancel.is_set() and cancel is self.back_cancel:
                            self.back_state = {'phase': 'idle', 'error': ''}
            self.back_job = threading.Thread(target=work, daemon=True); self.back_job.start()
            return self.worker_status()

    def stop_back(self, session=None):
        with self.guard:
            if session is not None and session != self.back_state.get('session'):
                if self.back_state['phase'] in ('idle', 'stopping') and session == self.last_back_session:
                    return self.worker_status()
                raise Problem('다른 세션은 종료할 수 없습니다.', 409)
            self.last_back_session = self.back_state.get('session', self.last_back_session)
            self.back_cancel.set()
            if self.back: self.back.close(); self.back = None
            pending = self.back_job and self.back_job.is_alive()
            self.back_state = {'phase': 'stopping' if pending else 'idle', 'error': ''}
        if pending and self.back_job is not threading.current_thread(): self.back_job.join(.3)
        return self.worker_status()

    def front_tokenizer(self):
        """The front profile's tokenizer: illama's DeepSeek V4.1 encoder for that model, else transformers."""
        folder = self.saved['profiles']['front'].get('tokenizer')
        if not folder or not Path(folder).is_dir(): raise Problem('앞쪽 실행 설정에 로컬 tokenizer 폴더를 지정하십시오.')
        if self.tokenizer is None: self.tokenizer = app_api.load_tokenizer(folder)
        return self.tokenizer

    def start_front(self, node_id, role='front'):
        """role is this PC's stage; the selected PC runs the other one."""
        if role not in ('front', 'back'): raise Problem('이 PC의 역할은 앞쪽 또는 뒤쪽이어야 합니다.')
        with self.guard:
            failed = self.session and self.front_state['phase'] == 'failed'
        if failed: self.stop_front()   # a failed run is over: clean it up (local and remote) instead of refusing
        with self.guard:
            if self.active() or (self.front_job and self.front_job.is_alive()): raise Problem('이미 실행 또는 준비 중입니다.', 409)
            if self.session: raise Problem('이전 실행을 종료한 뒤 다시 시작하십시오.', 409)
            node = self.node(node_id)
            self.front_cancel = threading.Event(); cancel = self.front_cancel
            self.front_state = {'phase': 'preparing', 'error': '', 'node_id': node_id, 'role': role}
            session = {'id': uuid.uuid4().hex, 'node': node, 'role': role}
            self.session, self.last_node_id = session, node_id
            work = self.drive_front if role == 'front' else self.drive_back
            self.front_job = threading.Thread(target=work, args=(node, session, cancel), daemon=True); self.front_job.start()
        return {'started': True}

    def run_front(self, cfg, digest, key, host, port, cancel):
        with self.guard:
            if cancel.is_set(): return
            self.front_state.update(phase='loading')
            if self.front: self.front.close()
            self.front = Native(cfg, digest, key, 'front', host, port, self.data)
            proc = self.front
        if proc.event(cfg['timeout'])['event'] != 'ready': raise Problem('앞쪽 엔진 준비 응답이 올바르지 않습니다.')
        with self.guard:
            if cancel.is_set(): return
            self.front_state.update(phase='ready'); self.tokenizer = None
        # Native receives have a timeout, including while the user types.
        # Echo the current limit under the same command lock; this changes
        # neither token history nor prefix files and consumes no generation.
        while not cancel.wait(max(.2, cfg['timeout'] / 3)):
            with self.guard:
                if self.front is not proc: break
                if self.front_state['phase'] != 'ready' or not proc.guard.acquire(blocking=False): continue
            try: proc.command('context ' + str(proc.limit), cfg['timeout'])
            finally: proc.guard.release()

    def drive_front(self, node, session, cancel):
        cfg = copy.deepcopy(self.saved['profiles']['front'])
        attempted = False
        try:
            status = ensure_remote_worker(node)
            if status['id'] == self.saved['id']: raise Problem('다른 PC의 작업기를 선택하십시오.')
            if status['shared'] != shared(cfg): raise Problem('두 PC의 split, capacity, context, batch, span, enc-skip, speculation 설정을 맞추십시오.')
            digest = self.digest(cfg)
            if cancel.is_set(): return
            key = secrets.token_urlsafe(40)
            attempted = True
            remote(node, 'start', {'session': session['id'], 'key': key, 'model_id': digest, 'shared': shared(cfg)})
            deadline = time.monotonic() + 3600  # remote hash may read a large model once
            while not cancel.is_set():
                status = remote(node, 'status')
                runtime = status['runtime']
                if runtime.get('session') != session['id']: raise Problem('원격 세션이 변경되었습니다.')
                if runtime['phase'] == 'failed': raise Problem(runtime['error'])
                if runtime['phase'] == 'listening': break
                if time.monotonic() > deadline: raise Problem('원격 모델 준비 시간이 초과되었습니다.')
                cancel.wait(.5)
            self.run_front(cfg, digest, key, urlsplit(node['url']).hostname, status['engine_port'], cancel)
        except Exception as exc:
            with self.guard:
                if not cancel.is_set():
                    self.front_state.update(phase='failed', error=str(exc))
                    if self.front: self.front.close()
        finally:
            if attempted:
                try: remote(node, 'stop', {'session': session['id']})
                except Problem: pass
            with self.guard:
                if cancel.is_set() and cancel is self.front_cancel:
                    self.front_state = {'phase': 'idle', 'error': ''}

    def drive_back(self, node, session, cancel):
        # This PC keeps its back layers; the selected PC hosts the front stage and tokenizer,
        # and its native front connects to this PC's engine port.
        cfg = copy.deepcopy(self.saved['profiles']['back'])
        attempted = False
        try:
            status = ensure_remote_worker(node)
            if status['id'] == self.saved['id']: raise Problem('다른 PC의 작업기를 선택하십시오.')
            front = status.get('front')
            if not isinstance(front, dict): raise Problem('선택한 PC의 illama를 앞쪽 원격 실행을 지원하는 버전으로 업데이트하십시오.')
            if front['shared'] != shared(cfg): raise Problem('두 PC의 split, capacity, context, batch, span, enc-skip, speculation 설정을 맞추십시오.')
            if front['missing']: raise Problem('선택한 PC에서 설정할 앞쪽 경로: ' + ', '.join(front['missing']))
            digest = self.digest(cfg)
            key = secrets.token_urlsafe(40)
            w = self.saved['worker']
            with self.guard:
                if cancel.is_set(): return
                self.front_state.update(phase='loading')
                if self.back: self.back.close()
                self.back_state = {'phase': 'loading', 'error': '', 'session': session['id']}
                self.back = proc = Native(cfg, digest, key, 'back', w['bind'], w['engine_port'], self.data)
            deadline = time.monotonic() + cfg['timeout']
            while not proc.listening.wait(.1):
                if cancel.is_set(): return
                if proc.proc.poll() is not None: raise Problem(proc.error())
                if time.monotonic() > deadline: raise Problem('뒤쪽 엔진 시작 시간이 초과되었습니다.')
            with self.guard:
                if cancel.is_set(): return
                self.back_state.update(phase='listening')
            attempted = True
            remote(node, 'front/start', {'session': session['id'], 'key': key, 'model_id': digest,
                                         'shared': shared(cfg), 'port': w['engine_port']})
            deadline, ready = time.monotonic() + 3600, False  # remote hash may read a large model once
            def network_warning(message):
                with self.guard:
                    if self.session is session:
                        if message: self.front_state['network_warning'] = message
                        else: self.front_state.pop('network_warning', None)
            while not cancel.wait(2 if ready else .5):
                if proc.proc.poll() is not None: raise Problem(proc.error())
                status = watch_remote(node, cancel, cfg['timeout'], network_warning,
                                      lambda: proc.proc.poll() is None)
                if status is None: return
                runtime = status['front_runtime']
                if runtime.get('session') != session['id']: raise Problem('상대 PC의 앞쪽 실행이 종료되었거나 변경되었습니다.')
                if runtime['phase'] == 'failed': raise Problem(runtime['error'])
                with self.guard:
                    if cancel.is_set(): return
                    if runtime['phase'] in ('ready', 'busy'):
                        ready = True
                        if self.front_state['phase'] == 'loading': self.front_state['phase'] = 'ready'
                        self.front_state.update({k: runtime[k] for k in ('position', 'context') if k in runtime})
                if not ready and time.monotonic() > deadline: raise Problem('원격 모델 준비 시간이 초과되었습니다.')
        except Exception as exc:
            with self.guard:
                if not cancel.is_set():
                    self.front_state.update(phase='failed', error=str(exc))
                    if self.back: self.back.close(); self.back = None
                    self.back_state = {'phase': 'idle', 'error': ''}
        finally:
            if attempted:
                try: remote(node, 'front/stop', {'session': session['id']})
                except Problem: pass
            with self.guard:
                if cancel.is_set() and cancel is self.front_cancel:
                    self.front_state = {'phase': 'idle', 'error': ''}

    def host_front(self, body):
        """Worker side of drive_back: run the front stage for the allowed central PC."""
        with self.guard:
            if self.active() or self.session or (self.front_job and self.front_job.is_alive()):
                if body.get('session') and body.get('session') == self.front_state.get('session'): return self.worker_status()
                raise Problem('이 PC에서 다른 실행이 진행 중입니다.', 409)
            for k in ('session', 'key', 'model_id'):
                if not isinstance(body.get(k), str) or not re.fullmatch(r'[A-Za-z0-9_-]{32,128}', body[k]): raise Problem('잘못된 세션 정보입니다.')
            port = number(body.get('port'), 1024, 65535)
            cfg = copy.deepcopy(self.saved['profiles']['front'])
            if body.get('shared') != shared(cfg): raise Problem('두 PC의 분할·문맥·배치·추측 설정이 다릅니다.', 409)
            host = self.saved['worker']['allow']  # the back stage runs on the authorized central PC
            self.front_cancel = threading.Event(); cancel = self.front_cancel
            self.front_state = {'phase': 'preparing', 'error': '', 'session': body['session'], 'remote': True}
            def work():
                try:
                    digest = self.digest(cfg)
                    if digest != body['model_id']: raise Problem('두 PC의 모델 SHA-256이 다릅니다.')
                    self.run_front(cfg, digest, body['key'], host, port, cancel)
                except Exception as exc:
                    with self.guard:
                        if not cancel.is_set():
                            self.front_state.update(phase='failed', error=str(exc))
                            if self.front: self.front.close()
                finally:
                    with self.guard:
                        if cancel.is_set() and cancel is self.front_cancel:
                            self.front_state = {'phase': 'idle', 'error': ''}
            self.front_job = threading.Thread(target=work, daemon=True); self.front_job.start()
            return self.worker_status()

    def release_front(self, session):
        with self.guard:
            if session != self.front_state.get('session'):
                if self.front_state['phase'] in ACTIVE: raise Problem('다른 세션은 종료할 수 없습니다.', 409)
                return self.worker_status()
        self.stop_front()
        return self.worker_status()

    def remote_command(self, body, emit):
        with self.guard:
            if not self.front_state.get('remote') or body.get('session') != self.front_state.get('session'):
                raise Problem('다른 세션의 명령입니다.', 409)
        self.command({k: v for k, v in body.items() if k != 'session'}, emit, relayed=True)

    def stop_front(self, expected=None):
        with self.guard:
            if expected is not None and self.front is not expected:
                return {'stopped': True, 'warning': ''}
            self.front_cancel.set()
            if self.front: self.front.close(); self.front = None
            session, self.session = self.session, None
            if session and session['role'] == 'back':
                if self.back: self.back.close(); self.back = None
                self.back_state = {'phase': 'idle', 'error': ''}
            pending = self.front_job and self.front_job.is_alive()
            self.front_state = {'phase': 'stopping' if pending else 'idle', 'error': ''}; self.tokenizer = None
        warning = ''
        if session:
            try: remote(session['node'], 'front/stop' if session['role'] == 'back' else 'stop', {'session': session['id']})
            except Problem as exc: warning = '로컬 실행은 종료했습니다. 원격 종료는 확인되지 않았습니다: ' + str(exc)
        if pending and self.front_job is not threading.current_thread(): self.front_job.join(.3)
        return {'stopped': True, 'warning': warning}

    def relay(self, session, body, emit):
        with self.guard:
            if self.session is not session or self.front_state['phase'] != 'ready':
                raise Problem('실행 준비가 되지 않았거나 다른 요청을 처리 중입니다.', 409)
            self.front_state.update(phase='busy')
            position = self.front_state.get('position', 0)
        # the other PC builds the native commands from the same body: 'generate' is prompt/append then generate
        mode = body.get('mode', 'new')
        phases = ([('prefill', mode == 'new')] if mode != 'continue' else []) + [('decode', False)] if body.get('action') == 'generate' else []
        timing = CommandTiming(phases, position, session['node']['name'], self.saved['name'],
                               lambda: self.back.stage if self.back else None)
        def event(e):
            if e.get('event') == 'done':
                with self.guard: self.front_state.update({k: e[k] for k in ('position', 'context') if k in e})
                if t := timing.done(e): e = dict(e, timing=t)
            emit(e)
        try:
            remote_stream(session['node'], 'front/command', dict(body, session=session['id']),
                          self.saved['profiles']['back']['timeout'] + 30, event)
            if timing.results:
                with self.guard: self.front_state['timings'] = self.front_state.get('timings', {}) | timing.results
        except Problem as exc:
            if not getattr(exc, 'kept', False): self.stop_front()  # never reuse uncertain KV
            raise
        finally:
            with self.guard:
                if self.session is session and self.front_state['phase'] == 'busy': self.front_state.update(phase='ready')

    def command(self, body, emit, relayed=False):
        with self.guard:
            session = self.session
            if self.front_state.get('remote') and not relayed: raise Problem('다른 PC가 이 PC의 앞쪽 실행을 제어하고 있습니다.', 409)
        if session and session['role'] == 'back': return self.relay(session, body, emit)
        with self.guard:
            proc = self.front
            if not proc or self.front_state['phase'] != 'ready' or not proc.guard.acquire(blocking=False):
                raise Problem('실행 준비가 되지 않았거나 다른 요청을 처리 중입니다.', 409)
            self.front_state.update(phase='busy')
        sent = False
        try:
            cfg = self.saved['profiles']['front']
            if body.get('action') != 'generate':
                raise Problem('지원하지 않는 명령입니다.')
            n = number(body.get('max_tokens', 128), 1, 1048576)
            tokens = body.get('tokens')
            if not isinstance(tokens, list) or not tokens or any(type(t) is not int or t < 0 for t in tokens):
                raise Problem('유효한 입력 토큰 목록이 필요합니다.')
            if len(tokens) + n > proc.limit:
                raise Problem('입력과 출력이 현재 문맥 한도를 초과합니다.')
            # The previous request's tokens (its prompt and everything generated) are still in the KV: a request
            # that starts with exactly them computes only the new tokens.  Anything else starts over.
            kept = len(proc.history) if proc.history and len(tokens) > len(proc.history) and tokens[:len(proc.history)] == proc.history else 0
            new = tokens[kept:]
            commands = [
                ('append ' if kept else 'prompt ') + str(len(new)) + ' ' + ' '.join(map(str, new)),
                'generate ' + str(n),
            ]
            if kept: emit({'event': 'cache', 'cached_tokens': kept})
            history, proc.history = list(tokens), []   # unknown until this request completes
            node = session['node'] if session else None
            timing = CommandTiming(command_phases(commands), proc.position, self.saved['name'], node['name'] if node else '',
                                   lambda: remote(node, 'status').get('back_stage') if node else None)
            disconnected = False
            def event(e):
                nonlocal disconnected
                if e['event'] == 'token' and type(e.get('id')) is int: history.append(e['id'])
                if e['event'] == 'done' and (t := timing.done(e)): e = dict(e, timing=t)
                if not disconnected:
                    try: emit(e)
                    except (BrokenPipeError, ConnectionResetError):
                        # A cancelled consumer is not an engine failure. Drain the
                        # current native command before reusing either stage's KV.
                        disconnected = True
            try:
                sent = True
                proc.command(commands[0], cfg['timeout'], event)
                if not disconnected:
                    # Bounded commands let cancellation stop generation without
                    # terminating the native processes. Eight retains speculation
                    # (draft-max <= 5); only the current block is drained on stop.
                    total = {'ms': 0.0, 'stage_ms': 0.0}
                    last = None
                    generated = 0
                    eos = getattr(self.tokenizer, 'eos_token_id', None)
                    def decode_event(e):
                        nonlocal last
                        if e['event'] == 'done':
                            last = e
                            for key in total: total[key] += e.get(key, 0.0)
                        else: event(e)
                    while generated < n and not disconnected:
                        before = proc.position
                        proc.command('generate ' + str(min(8, n - generated)), cfg['timeout'], decode_event)
                        advanced = proc.position - before
                        if advanced <= 0: raise Problem('Generation did not advance.', 502)
                        generated += advanced
                        if history and history[-1] == eos: break
                    if last is not None: event(dict(last, **total))
                # Even a cancelled request leaves fully acknowledged native state.
                # Record all drained tokens, never just the visible partial text.
                if proc.position == len(history): proc.history = history
            finally:
                if timing.results:
                    with self.guard: self.front_state['timings'] = self.front_state.get('timings', {}) | timing.results
        except Exception:
            if sent: self.stop_front(expected=proc)  # never reuse uncertain KV/partly completed commands
            raise
        finally:
            with self.guard:
                if self.front is proc and self.front_state['phase'] == 'busy': self.front_state.update(phase='ready')
            proc.guard.release()

    def release_for_local(self):
        """Before a single-PC model loads: the DeepSeek session gives the GPU back (both PCs' engines stop)."""
        if self.front_state['phase'] not in ('idle', 'failed') or self.back_state['phase'] not in ('idle', 'failed'):
            self.api.unload()

    def close(self):
        self.llama.stop()
        self.stop_front(); self.stop_worker()
        self.stop_control(persist=False)
        self.lockfile.close()


def make_server(app, host, port, worker=False, api_only=False):
    """worker: the network worker endpoint.  Otherwise the loopback manager, which also serves the application API
    (app_api.API_PATHS: no CSRF token, but loopback Host only and no browser Origin); api_only: just that API."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_): pass  # no auth keys, prompt text or URLs in access logs

        def setup(self):
            super().setup(); self.connection.settimeout(30)

        def reply(self, code, value, kind='application/json; charset=utf-8'):
            raw = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False).encode()
            self.send_response(code); self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(raw))); self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers(); self.wfile.write(raw)

        def authorize(self):
            if worker:
                w = app.saved['worker']
                if self.client_address[0] != w['allow'] or 'Origin' in self.headers: raise Problem('허용 중앙 IP의 직접 요청만 받습니다.', 403)
                token = self.headers.get('Authorization', '')
                if not w.get('keyless') and not secrets.compare_digest(token, 'Bearer ' + w['key']): raise Problem('인증 실패', 401)
            else:
                authorities = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
                authority = self.headers.get('Host', '')
                if authority not in authorities: raise Problem('잘못된 Host', 403)
                origin = self.headers.get('Origin')
                if origin and origin != 'http://' + authority: raise Problem('다른 출처의 요청은 허용하지 않습니다.', 403)
                if self.command == 'POST' and not secrets.compare_digest(self.headers.get('X-Illama-Token', ''), app.csrf):
                    raise Problem('화면을 새로 고친 뒤 다시 시도하십시오.', 403)

        def application_api(self):
            return not worker and (api_only or self.path in app_api.API_PATHS)

        def do_GET(self):
            if self.application_api(): return app_api.handle_get(app.api, self)
            try:
                if api_only: raise Problem('Not found', 404)
                self.authorize()
                if worker:
                    if self.path == '/control/status' and app.control_server is self.server:
                        return self.reply(200, app.control_status())
                    if self.path != '/worker/status': raise Problem('Not found', 404)
                    if app.worker_server is not self.server: raise Problem('작업기가 꺼져 있습니다.', 409)
                    return self.reply(200, app.worker_status())
                if self.path == '/api/state': return self.reply(200, app.status())
                files = {'/': ('index.html', 'text/html; charset=utf-8'), '/app.js': ('app.js', 'text/javascript; charset=utf-8'), '/style.css': ('style.css', 'text/css; charset=utf-8')}
                if self.path not in files: raise Problem('Not found', 404)
                name, kind = files[self.path]
                self.reply(200, (Path(__file__).parent / 'pc_web' / name).read_bytes(), kind)
            except Problem as exc: self.reply(exc.status, {'error': str(exc)})

        def do_POST(self):
            if self.application_api(): return app_api.handle_post(app.api, self)
            streaming = False
            def stream(run):
                def emit(e):
                    nonlocal streaming
                    if not streaming:
                        self.send_response(200); self.send_header('Content-Type', 'application/x-ndjson; charset=utf-8')
                        self.send_header('Cache-Control', 'no-store'); self.send_header('Connection', 'close'); self.end_headers()
                        streaming = True
                    self.wfile.write((json.dumps(e, ensure_ascii=False) + '\n').encode()); self.wfile.flush()
                run(emit)
                emit({'event': 'complete'}); self.close_connection = True
            try:
                self.authorize()
                size = int(self.headers.get('Content-Length', '0'))
                if self.headers.get('Transfer-Encoding') or not 0 < size <= 16 * 1024 * 1024: raise Problem('요청 크기를 확인하십시오.', 413)
                if self.headers.get_content_type() != 'application/json': raise Problem('JSON 요청만 받습니다.', 415)
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict): raise Problem('JSON 객체가 필요합니다.')
                if worker:
                    if self.path.startswith('/control/'):
                        if app.control_server is not self.server: raise Problem('Not found', 404)
                        if self.path == '/control/worker/start': app.start_worker()
                        elif self.path == '/control/worker/stop': app.remote_stop_worker()
                        else: raise Problem('Not found', 404)
                        return self.reply(200, app.control_status())
                    if not self.path.startswith('/worker/'): raise Problem('Not found', 404)
                    if app.worker_server is not self.server: raise Problem('작업기가 꺼져 있습니다.', 409)
                    if self.path == '/worker/start': result = app.start_back(body)
                    elif self.path == '/worker/stop': result = app.stop_back(body.get('session', ''))
                    elif self.path == '/worker/front/start': result = app.host_front(body)
                    elif self.path == '/worker/front/stop': result = app.release_front(body.get('session', ''))
                    elif self.path == '/worker/front/command': return stream(lambda emit: app.remote_command(body, emit))
                    elif self.path == '/worker/tune': app.tune(body); result = app.worker_status()
                    elif self.path == '/worker/profile': result = app.model_profile()
                    elif self.path == '/worker/profile/save': result = app.save_model_profile(body)
                    else: raise Problem('Not found', 404)
                elif self.path == '/api/inference/save': result = app.inference_settings(body)
                elif self.path == '/api/config': result = app.configure(body)
                elif self.path == '/api/nodes/save': result = app.save_node(body)
                elif self.path == '/api/nodes/delete': result = app.delete_node(body.get('id'))
                elif self.path == '/api/nodes/check': result = app.probe(body.get('id'))
                elif self.path == '/api/nodes/worker/start': result = app.remote_worker(body.get('id'), 'start')
                elif self.path == '/api/nodes/worker/stop': result = app.remote_worker(body.get('id'), 'stop')
                elif self.path == '/api/control/enable': result = app.start_control()
                elif self.path == '/api/control/disable': result = app.stop_control()
                elif self.path == '/api/control/autostart':
                    from pc_start import install_autostart, remove_autostart
                    if type(body.get('enabled')) is not bool: raise Problem('enabled는 true 또는 false여야 합니다.')
                    if body['enabled']:
                        app.start_control()
                        install_autostart(Path(__file__).with_name('pc_start.py'))
                    else: remove_autostart()
                    result = {'saved': True}
                elif self.path == '/api/worker/start': result = app.start_worker()
                elif self.path == '/api/worker/stop': result = app.stop_worker()
                elif self.path == '/api/worker/pairing': result = app.pairing()
                elif self.path == '/api/monitor': result = app.monitor()
                elif self.path == '/api/tune/info': result = app.tuning_info(body.get('id') or '')
                elif self.path == '/api/diagnostics': result = app.diagnostics(body)
                elif self.path == '/api/layout/info': result = app.layer_layout(body)
                elif self.path == '/api/layout/save': result = app.layer_layout(body,save=True)
                elif self.path == '/api/profile/info': result = app.profile_info(body.get('id') or '')
                elif self.path == '/api/profile/save': result = app.profile_target(body)
                elif self.path == '/api/tune/save': result = app.tune_target(body)
                else: raise Problem('Not found', 404)
                self.reply(200, result)
            except (BrokenPipeError, ConnectionResetError): pass
            except Exception as exc:
                message = str(exc) if isinstance(exc, (Problem, OSError, ValueError, ImportError)) else '작업을 완료하지 못했습니다.'
                if streaming:
                    try: self.wfile.write((json.dumps({'event': 'error', 'error': message}, ensure_ascii=False) + '\n').encode()); self.wfile.flush()
                    except OSError: pass
                    self.close_connection = True
                else: self.reply(exc.status if isinstance(exc, Problem) else 400, {'error': message})
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def main():
    p = argparse.ArgumentParser(description='illama PC 연결 관리자')
    here = Path(__file__).resolve().parent
    source = (here / 'profiles').is_dir()
    p.add_argument('--profiles', type=Path, default=here / 'profiles' if source else here.parent / 'profiles')
    p.add_argument('--data-dir', type=Path, default=here.parents[2] / 'connection-data' if source else here.parent / 'connection-data')
    p.add_argument('--port', type=int, default=19440)
    p.add_argument('--api-port', type=int, default=19443, help='앱 API 호환 포트(0: 열지 않음). 19440/v1에서도 같은 API를 제공')
    p.add_argument('--no-browser', action='store_true')
    p.add_argument('--remote-control', action='store_true', help='모델을 적재하지 않고 원격 시작 요청 대기')
    args = p.parse_args()
    app = Controller(args.data_dir, args.profiles)
    try:
        if args.remote_control or app.saved.get('remote_control'):
            app.saved['remote_control'] = True
            app.persist()
            standby_stop = threading.Event()
            def maintain_control():
                while not standby_stop.wait(3):
                    if app.saved.get('remote_control') and not app.control_server:
                        try: app.start_control()
                        except (Problem, OSError) as exc: app.control_error = str(exc)
            try: app.start_control()
            except (Problem, OSError) as exc: app.control_error = str(exc)
            standby_thread = threading.Thread(target=maintain_control, daemon=True)
            standby_thread.start()
        server = make_server(app, '127.0.0.1', args.port)
        url = f'http://127.0.0.1:{server.server_port}/'
        print('illama PC 연결 관리자: ' + url, flush=True)
        print(f'앱 API: {url}v1', flush=True)
        if args.api_port:   # the address applications were configured with for the former separate bridge
            try:
                api_server = make_server(app, '127.0.0.1', args.api_port, api_only=True)
                threading.Thread(target=api_server.serve_forever, daemon=True).start()
                print(f'앱 API (호환): http://127.0.0.1:{args.api_port}/v1', flush=True)
            except OSError as exc:
                print(f'앱 API 호환 포트 {args.api_port}를 열지 못했습니다(이미 사용 중일 수 있음): {exc}', flush=True)
        if not args.no_browser: webbrowser.open(url)
        try: server.serve_forever()
        except KeyboardInterrupt: pass
        finally: server.server_close()
    finally:
        if 'standby_stop' in locals():
            standby_stop.set(); standby_thread.join(timeout=5)
        app.close()


if __name__ == '__main__':
    try: main()
    except (Problem, OSError, ValueError) as exc:
        print('illama: ' + str(exc), file=sys.stderr); sys.exit(1)
