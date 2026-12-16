"""illama PC registry, loopback control UI, and authenticated stage worker.

The chat can request a disk prefix for a response paused inside reasoning.
Only child engines created by this controller can be stopped through it.
"""
from standalone_layout import ROOT as INSTALL_ROOT
import argparse
from collections import deque
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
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
import tempfile
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit
import uuid
import webbrowser
import preset_resources
import preset_settings
import local_execution
import reasoning_cache
from incremental_decode import ContentStopDetector

# The native model path needs jinja2 and regex (bundled for a Python that lacks them; an installed copy wins) and
# tools/gguf_reader.py (model_tokenizer imports it by name). Appended, so nothing here shadows an installed module.
for _extra in (INSTALL_ROOT / 'engine/third_party' / 'python', Path(__file__).resolve().parents[2]):
    if _extra.is_dir() and str(_extra) not in sys.path: sys.path.append(str(_extra))

from run_cluster import model_id
import app_api
import model_references
import model_modules
import preset_modules
import expert_ranks
import engines
import llama_stages
import illama_engine
import illama_vision
import placement_view
import runtime_residency
import standalone_layout as layout

VERSION = 1
PC_EXEC_KEYS = ('threads', 'ram-margin-gib', 'vram-margin-gib')
MANAGER_PORTS = (19440, 19443, 19442)   # the manager's page, its app API, its worker (defaults): never a stage's
SHARED = ('split', 'capacity', 'context', 'batch', 'span', 'enc-skip', 'speculation')
NUMBERS = {
    'split': (1, 1024), 'capacity': (1024, 1048576), 'context': (1, 1048576),
    'batch': (1, 512), 'span': (1, 512), 'threads': (1, 1024), 'device': (0, 32),
    'timeout': (1, 3600), 'draft-max': (1, 5), 'draft-noise-id': (0, 2147483647),
    'engram-cache-mib': (0, 2147483647), 'draft-keep-k': (0, 4096), 'chunk-prefetch-min': (2, 512),
}
# Memory budgets are the operator's; the engine checks them against the RAM / VRAM it measures.
FLOATS = {'arena-gib': (0, 1e6), 'ram-margin-gib': (0, 1e6), 'slots-gib': (-1, 1e6), 'vram-margin-gib': (0, 1e6),
          'draft-confidence': (0, 1), 'pcie-frac': (0, 1), 'tier-batch-pcie': (0, 1), 'chunk-prefetch-gib': (.01, 1024)}
ABOVE_ZERO = ('vram-margin-gib', 'ram-margin-gib')
ENUMS = {'speculation': ('off', 'lookup', 'dspark', 'hybrid'), 'engram-cache': ('legacy', 'adaptive'),
         'engram-io': ('pread', 'ring'), 'kv-cache':('fp16','int8','q4_0'),
         'prefill-mode': ('async-chunk', 'sync-chunk', 'layer-rotate'),
         'ds41-lossless-patches':('off','on'), 'ds41-prefix-commit':('off','on'), 'chunk-prefetch':('off','on')}
PATHS = ('engine', 'model', 'tokenizer', 'ranked', 'prefix-dir', 'draft-sidecar', 'draft-count', 'draft-keep')
# stage-runner: run DeepSeek through the common stage runner (`illama stage --kind ds41`), like every other model's
# layer stages - the same commands, events and computation as --role front/back (P1); on unless set to false
BOOLS = ('batch-auto', 'prefill-async', 'enc-skip', 'async-copy', 'cpu', 'vram-dynamic', 'ram-dynamic', 'vram-phase', 'stage-runner','vision')
# Per-PC memory placement a central PC may read and change on a registered worker (never paths or shared values).
TUNABLE = ('arena-gib', 'ram-margin-gib', 'ram-dynamic', 'slots-gib', 'vram-margin-gib', 'vram-dynamic', 'vram-phase', 'engram-cache-mib', 'threads',
           'pcie-frac', 'tier-batch-pcie')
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
    problem=Problem(messages.get(exc.code, f'작업기 HTTP {exc.code}'), 502)
    problem.worker_http_status=exc.code
    return problem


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
        reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
        if isinstance(reason, TimeoutError):
            message = '작업기 응답 시간 초과'
        elif isinstance(reason, ConnectionRefusedError):
            message = '작업기에서 연결을 거부했습니다.'
        elif isinstance(exc, ValueError):
            message = '작업기 응답 형식이 올바르지 않습니다.'
        else:
            message = '작업기 연결이 끊겼습니다.'
        problem = Problem(f"{node['name']}: {message}", 502)
        problem.transient = isinstance(exc, OSError)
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
        tokens = e.get('processed_tokens', max(0, self.position - start)) if phase == 'prefill' else max(0, self.position - start)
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
    return {k: cfg[k] for k in SHARED} | ({'kv-cache':cfg['kv-cache']} if cfg.get('kv-cache','int8')!='int8' else {}) | ({'vision':True} if cfg.get('vision') else {}) | ({'prefill-mode':cfg['prefill-mode']} if cfg.get('prefill-mode') in ('sync-chunk','layer-rotate') else {}) | {k:cfg[k] for k in ('ds41-lossless-patches','ds41-prefix-commit') if k in cfg}


def speculation_of(settings):
    """a model's run settings -> the speculation: none with drafting off; lookup/DSpark adaptive selection with it on; else the copy lookup"""
    if settings.get('draft') is False: return 'off'
    return 'hybrid' if settings.get('dspark') else 'lookup'


def adopt_shared(cfg, body):
    """a worker's profile with the central PC's values for what both stages must share (the model's run settings
    live on the PC that serves it): checked as a whole profile"""
    values = body.get('shared')
    if not isinstance(values, dict) or not set(SHARED)<=set(values) or isinstance(values,dict) and bool(set(values)-set(SHARED)-{'kv-cache','vision','batch-auto','prefill-mode','prefill-async','ds41-lossless-patches','ds41-prefix-commit'}):
        raise Problem('중앙 PC의 실행 설정이 필요합니다. 두 PC를 같은 버전으로 업데이트하십시오.', 409)
    out = dict(cfg, **values)
    for key in ('ds41-lossless-patches','ds41-prefix-commit'):
        if key not in values: out.pop(key,None)
    if 'draft-max' in body: out['draft-max'] = body['draft-max']
    return validate_profile(out)


def ranked_beside(model):
    """The one expert ranking (rank-*.bin, (layer, expert) int32 pairs by routing frequency) in the model's folder, or
    None: without one the engine fills VRAM in expert-number order."""
    try: found = sorted(Path(model).parent.glob('rank-*.bin'))
    except OSError: return None
    return str(found[0]) if len(found) == 1 else None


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


def ds_options(cfg, digest, place=True):
    """the DeepSeek engine's options of a profile: everything but the model file, its role and address and the split
    (place=False: also without the device, the CPU switch and the expert ranking, which each layer row sets)"""
    args = ['--model-id', digest]
    for k in list(NUMBERS) + list(FLOATS) + list(ENUMS):
        if k in cfg and k != 'split' and (place or k != 'device'):
            args += ['--' + k, str(cfg[k])]
    for k in ('ranked', 'prefix-dir', 'draft-sidecar', 'draft-count', 'draft-keep'):
        if cfg.get(k) and (place or k != 'ranked'):
            args += ['--' + k, reasoning_cache.native_directory(cfg[k]) if k == 'prefix-dir' else cfg[k]]
    if place and not cfg.get('ranked') and not cfg.get('_rank_disabled') and (rank := ranked_beside(cfg['model'])):
        args += ['--ranked', rank]   # the expert ranking shipped next to the model fills VRAM by routing frequency
    for directory in cfg.get('engram', []) if place else []:
        args += ['--engram', directory]
    if 'batch-auto' in cfg: args += ['--batch-auto', 'on' if cfg['batch-auto'] else 'off']
    pmode = cfg.get('prefill-mode') if cfg.get('prefill-mode') in ('async-chunk', 'sync-chunk', 'layer-rotate') else ('sync-chunk' if cfg.get('prefill-async') is False else 'async-chunk')
    args += ['--prefill-mode', pmode]
    if cfg.get('vision'): args += ['--vision']
    if cfg.get('async-copy'): args += ['--async-copy']
    if place and cfg.get('cpu'): args += ['--cpu']
    if not cfg.get('enc-skip', True): args += ['--no-enc-skip']
    args += ['--vram-dynamic', 'on' if cfg.get('vram-dynamic', True) else 'off',
             '--ram-dynamic', 'on' if cfg.get('ram-dynamic', True) else 'off',
             '--vram-phase', 'on' if cfg.get('vram-phase', True) else 'off']
    return args


def ds_draft(catalog,cfg,row):
    ref=row.get('draft_model')
    if ref is None:return cfg
    if ref=='none':return dict(cfg,**{'draft-sidecar':'','speculation':'off' if cfg.get('speculation')=='off' else 'lookup'})
    if 'module' in ref:asset,_=preset_modules.resolve(catalog,ref,'mtp')
    else:
        donor=catalog.get(ref.get('model'))
        path=(donor or {}).get('draft_path') or ((donor or {}).get('path') if (donor or {}).get('mtp') else None)
        if not path:raise Problem('선택한 MTP 파일이 없습니다.')
        asset={'path':model_modules.resource_identity(path)['path']}
    return dict(cfg,**{'draft-sidecar':asset['path']})

def ds_row_options(cfg, path, row, catalog=None):
    """one DeepSeek layer row's own options: its device (or the CPU) and the expert ranking of its file"""
    cfg={**cfg,**preset_settings.checked_resource(row.get('execution_settings',{}),'moe')}
    args=[]
    if 'draft_model' in row:
        cfg=ds_draft(catalog,cfg,row)
        args+=['--speculation',cfg['speculation'],'--draft-sidecar',cfg['draft-sidecar']]
    for k,v in row.get('execution_settings',{}).items():
        if k not in preset_settings.EXPERT_POLICY_ENV or v!='auto':
            args+=['--'+k,('on' if v else 'off') if type(v) is bool else str(v)]
    if 'arena-gib' in row.get('stage_overrides',[]):args+=['--arena-per-stage']
    args += (['--device', str(row.get('gpu') or 0)] if row.get('memory', 'gpu') == 'gpu' else ['--cpu'])
    rank_cfg=expert_ranks.ds_config(dict(cfg, ranked=cfg.get('ranked') if str(Path(cfg['model']))==str(Path(path)) else None),row.get('expert_rank'),path,row.get('start'),row.get('end'))
    rank = rank_cfg.get('ranked')
    if not rank and not rank_cfg.get('_rank_disabled'): rank=ranked_beside(path)
    args += ['--ranked',rank] if rank else []
    enabled=preset_resources.expert_enabled(row,engines.gguf_header(path) or {})
    if enabled is False:args+=['--slots-gib','0','--vram-phase','off']
    for directory in preset_resources.resolve_engram(row,'moe',cfg.get('engram',[])):args+=['--engram',directory]
    return args


class Native:
    def __init__(self, cfg, digest, key, role, host, port, data, layers=None, target=None, lru_policy=None):
        """role front/back of the two-PC run; layers=(lo, hi): the first row of a layer layout instead (the command
        loop), its next stage at host:port#target (host None: the only row)"""
        self.tokenizer_source = cfg['model']  # exact model selected for this native session
        self.reasoning_prefix_dir = cfg.get('prefix-dir')
        if cfg.get('_local_rows'):
            args=[cfg['engine'],'stage','--kind','moe','--rows',cfg['_local_rows'],'--bind',cfg['_local_bind'],'--port',str(cfg['_local_port']),'--coordinator','0']+ds_options(cfg,digest,place=False)
        elif layers is not None:
            args = [cfg['engine'], 'stage', '--kind', 'moe', '--model', cfg['model'], '--layers', f'{layers[0]}:{layers[1]}'] + \
                   (['--next', f'{host}:{port}#{target}'] if host else []) + ds_options(cfg, digest)
        else:
            # Always run through the unified stage runner (`illama stage --kind ds41`).
            _, span = engines.deepseek_part(cfg['model'])
            n_layers = span[1] if span else None
            if n_layers is None:
                n_layers = llama_stages.gguf_meta(cfg['model'], {'deepseek41.num_hidden_layers'}).get('deepseek41.num_hidden_layers')
            if type(n_layers) is not int: raise Problem('DeepSeek 모델의 레이어 수를 읽을 수 없습니다.')
            split = cfg['split']
            args = [cfg['engine'], 'stage', '--kind', 'moe', '--model', cfg['model'],
                    '--layers', f'0:{split}' if role == 'front' else f'{split}:{n_layers}'] + \
                   (['--next', f'{host}:{port}'] if role == 'front' else ['--bind', host, '--port', str(port)]) + ds_options(cfg, digest)
        self.events = queue.Queue()
        self.control_events = queue.Queue()
        self.listening = threading.Event()
        self.errors = deque(maxlen=40)
        self.guard = threading.Lock()
        self.control_guard = threading.Lock()
        self.stdin_lock = threading.Lock()
        self.can_live_control = False
        self.slot_limit_guard = threading.Lock()
        self.layer_slot_limits = {}
        self.layer_slot_defaults = {}
        self.limit, self.capacity, self.position = cfg['context'], cfg['capacity'], 0
        self.history = []   # the tokens in the engine's KV after the last completed request (prompt + generated)
        log = data / ('native-' + role + '.log')
        env = dict(layout.engine_env(), ILLAMA_LOCAL_EXECUTION_LOOP='1', MOE_CLUSTER_KEY=key, ILLAMA_PROFILE_FLAG=str((data/'profile-bottlenecks.flag').resolve()))
        preset_settings.expert_policy_environment(cfg,env)
        pmode = cfg.get('prefill-mode') if cfg.get('prefill-mode') in ('async-chunk', 'sync-chunk', 'layer-rotate') else ('sync-chunk' if cfg.get('prefill-async') is False else 'async-chunk')
        prefill_async = (pmode == 'async-chunk')
        env['ILLAMA_PREFILL_MODE'] = pmode
        env['ILLAMA_CLUSTER_NO_OVERLAP'] = '0' if prefill_async else '1'
        env['ILLAMA_PREFILL_STREAM_AHEAD'] = '1' if prefill_async else '0'
        if isinstance(lru_policy, dict):
            if lru_policy.get('win') is not None: env['ILLAMA_LRU_WIN'] = str(int(lru_policy['win']))
            if lru_policy.get('min_miss') is not None: env['ILLAMA_LRU_MIN_MISS'] = str(int(lru_policy['min_miss']))
            if lru_policy.get('cpu_first') is not None: env['ILLAMA_LRU_CPU_FIRST'] = '1' if lru_policy['cpu_first'] else '0'
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding='utf-8', errors='replace', bufsize=1,
            env=env, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        layout.contain_process(self.proc)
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
                    if 'cluster: listening on ' in line or 'stage: waiting for the previous stage on ' in line: self.listening.set()
                    if 'cluster: reconnecting; session preserved' in line: self.events.put({'event': 'network', 'state': 'reconnecting'})
        self.stage = {'ms': 0.0, 'tokens': 0}   # the back stage's cumulative compute (engine 'stage' lines)
        def stdout():
            metrics=data/('native-metrics-'+role+'.jsonl')
            for line in self.proc.stdout:
                if line.startswith('{'):
                    try: event = json.loads(line)
                    except ValueError: self.errors.append('Invalid engine JSON'); continue
                    if event.get('event') in ('done','speculation','draft_choice') or event.get('command') == 'move-experts':
                        try:
                            with metrics.open('a',encoding='utf-8') as record:
                                record.write(json.dumps(dict(event, recorded_at=time.time(), pid=self.proc.pid, role=role, model_id=digest, cpu=cfg.get('cpu',False), threads=cfg['threads'], span=cfg['span'], batch_ceiling=cfg['batch'], speculation=cfg.get('speculation','off'))) + '\n')
                        except OSError as exc: self.errors.append('Metrics log write failed: '+str(exc))
                    if event.get('event') == 'stage': self.stage = {'ms': event.get('ms'), 'tokens': event.get('tokens')}
                    elif self.can_live_control and event.get('command') in ('move-experts', 'set-layer-slot-limits', 'set-lru-policy', 'set-margins'):
                        self.control_events.put(event)
                    else: self.events.put(event)
            self.events.put(None)
            self.control_events.put(None)
        self.readers = [threading.Thread(target=stderr, daemon=True), threading.Thread(target=stdout, daemon=True)]
        for t in self.readers: t.start()

    def error(self):
        return '\n'.join(self.errors)[-4000:] or '엔진이 종료되었습니다. 모델과 실행 설정을 확인하십시오.'

    def event(self, timeout):
        # Reconnection notices do not prove that computation advanced. Do not
        # let those notices extend an otherwise finite engine response wait.
        deadline = time.monotonic() + timeout
        reconnecting = False
        while True:
            remaining = deadline - time.monotonic()
            try:
                if remaining <= 0: raise queue.Empty
                event = self.events.get(timeout=remaining)
            except queue.Empty:
                message = ('분산 엔진 연결 복구 시간이 초과되었습니다. 양쪽 서버가 켜져 있어도 추론 세션이 응답하지 않을 수 있습니다.'
                           if reconnecting else '엔진 응답 시간이 초과되었습니다.')
                raise Problem(message, 504) from None
            if event is None: raise Problem(self.error(), 502)
            if event.get('event') != 'network': break
            reconnecting = True
        if event.get('event')=='ready':
            self.can_ram=event.get('ram_cache') is True
            self.can_vram=event.get('vram_cache') is True
            self.can_layer_slot_limits=event.get('layer_slot_limits') is True
            self.can_live_control=event.get('live_control') is True
        for field in ('position', 'context', 'capacity'):
            if field in event: setattr(self, 'limit' if field == 'context' else field, event[field])
        return event

    def command(self, line, timeout, emit=lambda _: None):
        if self.proc.poll() is not None: raise Problem(self.error(), 502)
        with self.stdin_lock:
            self.proc.stdin.write(line + '\n'); self.proc.stdin.flush()
        return self.command_result(timeout, emit)

    def live_control(self, line, timeout):
        """Send a live residency/margin command without waiting for an in-flight generate() to finish."""
        with self.control_guard:
            if self.proc.poll() is not None: raise Problem(self.error(), 502)
            with self.stdin_lock:
                self.proc.stdin.write(line + '\n'); self.proc.stdin.flush()
            try:
                event = self.control_events.get(timeout=timeout + 10)
            except queue.Empty:
                raise Problem('실시간 제어 응답 시간이 초과되었습니다.', 504) from None
            if event is None: raise Problem(self.error(), 502)
            if event.get('event') == 'error':
                raise Problem(str(event.get('error') or 'Engine control rejected.'), 400 if event.get('recoverable') else 502)
            return event

    def command_result(self, timeout, emit=lambda _: None):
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


@contextmanager
def _active_sampler_request(head):
    # Remote sampler streams bypass the local API's llama.busy flag.
    with head.guard:
        head.active_requests = getattr(head, 'active_requests', 0) + 1
    try:
        yield
    finally:
        with head.guard:
            head.active_requests -= 1


class Controller:
    def __init__(self, data, profiles):
        self.data = Path(data).resolve()
        self.profile_dir = Path(profiles)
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
        self.catalog.recipe_source = lambda: copy.deepcopy(getattr(self,'saved',{}).get('chimera_presets',{}))
        self.llama = engines.LlamaBackend(self.data, release=self.release_for_local,
                                          settings=lambda model_id: self.local_model_settings(model_id),
                                          chain=lambda model: self.layer_chain(model),
                                          catalog_get=lambda model_id: self.catalog.get(model_id), catalog=self.catalog)
        # the llama.cpp stages this PC runs: its own rows of a layout it serves, or a central PC's (as a worker)
        self.stages = llama_stages.Stages(self.llama.server, self.data / 'stages')
        import preset_sampler
        self.preset_head=preset_sampler.Worker(self)
        from vision_lifecycle import SequentialVision
        self.peer_vision=SequentialVision()
        self.peer_vision_session=None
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
                                     'key': '', 'keyless': True}}
            self.persist()

        self.saved['worker']['keyless'] = True
        self.saved['profiles'] = {role: layout.stage_profile(cfg) for role, cfg in self.saved['profiles'].items()}
        runtime_residency.start(self)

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
        model_id=engines.canonical_model_id(model_id)
        base_model = self.saved.get('chimera_presets', {}).get(model_id, {}).get('base_model')
        base_id = engines.canonical_model_id(base_model) if base_model is not None else None
        rows_for_settings = self.preset_setting_rows(model_id)
        pc_defaults = self.pc_exec_options()
        if len({r['pc'] for r in rows_for_settings}) > 1:
            pc_defaults.pop('threads', None)
        values={'performance':self.saved.get('inference_optimizations',False),
                'specialized-kernels':False,
                'vram-margin':False,'vram-margin-gib':1.0,'ram-margin':True,'ram-margin-gib':2.0,
                **pc_defaults,
                **{k:v for k,v in self.saved.get('local_models',{}).get(base_id,{}).items() if k not in (*model_modules.KEYS,'pc-settings','stage-settings')},
                **self.saved.get('local_models',{}).get(model_id,{})}
        recipe=self.saved.get('chimera_presets',{}).get(model_id)
        if recipe:
            for key in model_modules.KEYS:values.pop(key,None)
            rows=preset_modules.rows_with_modules(recipe['rows'],recipe.get('components'))
            first=rows[0] if rows else {}
            if first.get('projector') and first.get('pc')=='local':
                base=self.catalog.get(first.get('model') or recipe['base_model'])
                if base and base.get('engine')=='moe':
                    ref=first['projector']
                    if ref=='none':values['mmproj-module']='none'
                    else:
                        asset,_=preset_modules.resolve(self.catalog,ref,'mmproj')
                        values['mmproj-module']=asset['id']
        return preset_settings.normalize_threads(values,rows_for_settings)

    def persist(self):
        atomic_json(self.file, self.saved)

    def active(self):
        return (self.front_state['phase'] in ACTIVE or self.back_state['phase'] in ACTIVE
                or self.stages.active() or self.preset_head.alive())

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
                    'back': dict(self.back_state), 'llama': self.llama.status()}

    def runtime_residency(self, force=False):
        return runtime_residency.snapshot(self, force=force)

    def worker_status(self, detailed=False, force_residency=False):
        state = self.status()
        with self.guard:
            now = time.monotonic()
            sweep = now >= getattr(self, '_next_reasoning_sweep', 0)
            if sweep:
                self._next_reasoning_sweep = now + 60
        if sweep:
            folders = {cfg.get('prefix-dir') for cfg in self.saved['profiles'].values()}
            if hasattr(self, 'data'):
                folders.update(self.data / part / 'prefixes' for part in ('stages', 'preset-head', ''))
            for folder in folders - {None, ''}:
                reasoning_cache.tidy(folder)
        cfg, front = self.saved['profiles']['back'], self.saved['profiles']['front']
        return {'service': 'illama-worker', 'protocol': VERSION, 'id': self.saved['id'], 'name': self.saved['name'],
                'engine_family': 'deepseek41', 'shared': shared(cfg), 'model': Path(cfg['model']).name,
                'missing': self.missing(cfg), 'engine_port': self.saved['worker']['engine_port'],
                'runtime': state['back'],
                'back_stage': self.back.stage if self.back else None,   # per-PC rates on the central PC
                # Lets a central PC keep its back layers and have this PC host the front stage.
                'front': {'shared': shared(front), 'model': Path(front['model']).name, 'missing': self.missing(front)},
                'front_runtime': {k: state['front'][k] for k in ('phase', 'error', 'session', 'position', 'context') if k in state['front']},
                'tuning': self.tuning(), 'memory': host_memory(), 'residency': self.runtime_residency(force=force_residency) if detailed else None,
                'stages': self.stages.status()}   # llama.cpp layer stages run for a central PC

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
                for k, x in v.items():   # None: back to the engine's own default (the PCIe shares have no saved default)
                    if x is None: profiles[role].pop(k, None)
                    else: profiles[role][k] = x
                profiles[role] = validate_profile(profiles[role])
            self.saved['profiles'] = profiles; self.persist()
        return self.tuning()

    # ---- model catalog and execution settings by PC
    PROFILE_SHARED = ('split', 'capacity', 'context', 'batch', 'batch-auto', 'draft-max')
    PROFILE_DEFAULTS = {'batch-auto': False, 'draft-max': 5}   # what the engine uses when a profile does not set them

    def model_profile(self):
        """Models, saved presets and execution settings available on this PC."""
        with self.guard:
            local = copy.deepcopy(self.saved.get('local_models', {}))
        models = [{k: m[k] for k in ('id', 'arch', 'name', 'size', 'context_length', 'placement', 'source', 'path')} |
                  {'body_sha256': model_references.declared_digest(m['path'])} |
                  {'recipe_base': m.get('recipe_base'), 'engine': m.get('engine', 'llama'), 'file_layers': m.get('file_layers'), 'vision': bool(m['projector']), 'draft': bool(m.get('draft_path') or m.get('mtp') or m.get('native_config')), 'native': bool(m.get('native_config')), 'settings': self.local_model_settings(m['id']) | {'kv-cache':engines.model_kv(m,local.get(m['id'],{}))}}
                  for m in sorted(self.catalog.refresh().values(), key=lambda m: m['id'])]
        for model in models:
            path = Path(model['path'])
            try:
                head = self.catalog.header(path) or {}
                size = path.stat().st_size
            except (OSError, ValueError):
                head, size = {}, None
            # the repeating layers only (what a layout places, 0..layers-1); MTP (NextN) blocks go with the last row
            mtp = int(head.get('mtp') or 0)
            layers = head.get('ds_layers') if model['engine'] == 'moe' else head.get('layers')   # DeepSeek names its own count
            model.update(layers=layers - mtp if type(layers) is int else None, mtp_layers=mtp,
                         embedding_length=head.get('embedding_length'), bytes=size, structure=head.get('structure','unknown'), expert_count=head.get('expert_count'), engram_embedded=head.get('engram_embedded',False))
        return {'service': 'illama-worker', 'protocol': VERSION, 'name': self.saved['name'],
                'models': models, 'rank_root':str(expert_ranks.folder()), 'rank_modules':expert_ranks.inventory(), 'mtp_modules': preset_modules.inventory(self.catalog), 'mmproj_modules': preset_modules.inventory(self.catalog,'mmproj'), 'presets':list(copy.deepcopy(self.saved.get('chimera_presets',{})).values()), 'active': self.active() or bool(self.llama.status()['model']), 'loaded_model': self.llama.status()['model'], 'memory': host_memory(),
                'capabilities': {'attachment_direct_load':1,'expert_rank_modules':1,'character_memory_cache':2,'preset_row_modules':1,'local_execution_loop':1,'preset_resources':1,'profile_layout_transaction': True, 'target_layout': True, 'free_layer_order': True, 'chimera_presets': True, 'stage_transport_version': 2, 'model_references': 1, 'preset_settings':1, 'expert_eviction_policies':1, 'vision_embeddings':1, 'runtime_residency':1}}

    def vision_trace(self,phase,data=None):
        row={'time':time.time(),'phase':phase,**(data or {})}
        with (self.data/'vision-lifecycle.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')

    def preset_setting_rows(self, model_id):
        recipe=self.saved.get('chimera_presets',{}).get(model_id)
        if recipe: return preset_modules.rows_with_modules(recipe['rows'], recipe.get('components'))
        return copy.deepcopy(self.saved.get('layer_layouts',{}).get(model_id,[]))

    def _detect_engram_layers(self, model_id, rows, engine_kind):
        paths = []
        recipe = self.saved.get('chimera_presets', {}).get(model_id)
        if recipe:
            base = self.catalog.get(recipe.get('base_model'))
            if base and base.get('path'): paths.append(base['path'])
        entry = self.catalog.get(model_id)
        if entry and entry.get('path'): paths.append(entry['path'])
        for r in rows:
            if r.get('pc') == 'local' and r.get('model'):
                m = self.catalog.get(r['model'])
                if m and m.get('path'): paths.append(m['path'])
        if engine_kind == 'moe':
            front_model = (self.saved.get('profiles', {}).get('front') or {}).get('model')
            if front_model: paths.append(front_model)
        return illama_engine.detect_engram_layers(paths, engine_kind)

    def _distributed_engram_plan(self, model_id, rows, engine_kind, names):
        detected_layers = self._detect_engram_layers(model_id, rows, engine_kind)
        by_pc = {}
        order = []
        if detected_layers:
            for idx, r in enumerate(rows):
                hits = [L for L in detected_layers if r['start'] <= L < r['end']]
                if not hits: continue
                pc = r['pc']
                if pc not in by_pc:
                    order.append(pc)
                    by_pc[pc] = {'pc': pc, 'pc_name': names.get(pc, pc), 'layers': set(), 'row_indices': [], 'detected': True}
                by_pc[pc]['layers'].update(hits)
                by_pc[pc]['row_indices'].append(idx)
        if not order:
            existing = [i for i, r in enumerate(rows) if r.get('engram')]
            target_indices = existing if existing else ([0] if rows else [])
            for idx in target_indices:
                r = rows[idx]
                pc = r['pc']
                if pc not in by_pc:
                    order.append(pc)
                    by_pc[pc] = {'pc': pc, 'pc_name': names.get(pc, pc), 'layers': set(), 'row_indices': [], 'detected': False}
                by_pc[pc]['row_indices'].append(idx)
        plan = []
        for pc in order:
            item = by_pc[pc]
            idxs = item['row_indices']
            layers_sorted = sorted(item['layers'])
            lo = min(rows[i]['start'] for i in idxs)
            hi = max(rows[i]['end'] for i in idxs)
            plan.append({
                'pc': pc,
                'pc_name': item['pc_name'],
                'layers': layers_sorted,
                'row_indices': idxs,
                'detected': item['detected'],
                'layer_label': ('L' + ','.join(str(x) for x in layers_sorted)) if layers_sorted else f'L{lo}–{hi - 1}',
            })
        return plan

    def distributed_modules_view(self, model_id, rows, engine_kind, names, base_modules):
        is_recipe = model_id in self.saved.get('chimera_presets', {})
        mmproj_pc = rows[0]['pc']
        mtp_pc = rows[-1]['pc'] if (is_recipe or engine_kind == 'moe') else 'local'
        peer_profiles = {}
        def get_peer_profile(pc):
            if pc in peer_profiles: return peer_profiles[pc]
            try:
                peer_profiles[pc] = remote(self.node(pc), 'profile', {}, timeout=4, detail=True)
            except Exception as exc:
                peer_profiles[pc] = {'_offline': True, '_error': str(exc)}
            return peer_profiles[pc]

        def ref_to_id(ref, fallback='none'):
            if ref == 'none': return 'none'
            if isinstance(ref, dict): return ref.get('module') or ref.get('model') or fallback
            return fallback

        # mmproj: always on the first-layer PC (rows[0]['pc'])
        mmproj_offline = False
        if mmproj_pc == 'local':
            mmproj_list = list(base_modules.get('mmproj') or [])
            default_mmproj = base_modules.get('default_mmproj', 'none')
        else:
            peer = get_peer_profile(mmproj_pc)
            mmproj_offline = bool(peer.get('_offline'))
            mmproj_list = [{'id': m['id'], 'label': Path(m.get('path') or m.get('label') or m['id']).name, 'path': m.get('path', '')}
                           for m in (peer.get('mmproj_modules') or []) if isinstance(m, dict) and m.get('id')]
            default_mmproj = 'none'
        current_mmproj = ref_to_id(rows[0].get('projector'), default_mmproj)
        if current_mmproj != 'none' and not any(x['id'] == current_mmproj for x in mmproj_list):
            mmproj_list.insert(0, {'id': current_mmproj, 'label': Path(current_mmproj).name if ('/' in current_mmproj or '\\' in current_mmproj) else current_mmproj, 'path': ''})

        # mtp: always on the final/output-layer PC (rows[-1]['pc'] for presets/ds41, local for non-preset llama layouts)
        mtp_offline = False
        if mtp_pc == 'local':
            mtp_list = list(base_modules.get('mtp') or [])
            default_mtp = base_modules.get('default_mtp', 'none')
        else:
            peer = get_peer_profile(mtp_pc)
            mtp_offline = bool(peer.get('_offline'))
            mtp_list = [{'id': m['id'], 'label': Path(m.get('path') or m.get('label') or m['id']).name, 'path': m.get('path', '')}
                        for m in (peer.get('mtp_modules') or []) if isinstance(m, dict) and m.get('id')]
            last_model_id = rows[-1].get('model') or (self.saved.get('chimera_presets', {}).get(model_id) or {}).get('base_model') or model_id
            peer_model = next((m for m in (peer.get('models') or []) if m.get('id') == last_model_id), None)
            default_mtp = 'none'
            if peer_model and (peer_model.get('mtp_layers') or 0) > 0:
                default_mtp = last_model_id
                if not any(x['id'] == last_model_id for x in mtp_list):
                    mtp_list.insert(0, {'id': last_model_id, 'label': '내장 MTP', 'path': ''})
        current_mtp = ref_to_id(rows[-1].get('draft_model'), default_mtp)
        if current_mtp != 'none' and not any(x['id'] == current_mtp for x in mtp_list):
            mtp_list.insert(0, {'id': current_mtp, 'label': current_mtp, 'path': ''})

        # engram: auto-detected per PC owning Engram/PLE layers
        engram_plan = self._distributed_engram_plan(model_id, rows, engine_kind, names)
        engram_targets = []
        for target in engram_plan:
            pc = target['pc']
            offline = False
            try:
                if pc == 'local':
                    assets = self.engram_assets({'pc': 'local'}).get('assets') or []
                else:
                    assets = remote(self.node(pc), 'engram/list', {}, timeout=4, detail=True).get('assets') or []
            except Exception:
                assets = []
                offline = pc != 'local'
            options = [{'id': a['path'], 'label': a.get('name') or Path(a['path']).name, 'path': a['path'], 'kind': a.get('kind', '')}
                       for a in assets if isinstance(a, dict) and a.get('path')]
            explicit = [rows[i].get('engram') for i in target['row_indices'] if 'engram' in rows[i]]
            if explicit:
                first_paths = next((paths for paths in explicit if paths), [])
                current_eng = first_paths[0] if first_paths else 'none'
            elif engine_kind == 'moe' and pc == 'local':
                prof_eng = (self.saved.get('profiles', {}).get('front') or {}).get('engram') or []
                current_eng = prof_eng[0] if prof_eng else 'none'
            else:
                current_eng = 'none'
            if current_eng != 'none' and not any(x['id'] == current_eng for x in options):
                options.insert(0, {'id': current_eng, 'label': Path(current_eng).name or current_eng, 'path': current_eng, 'kind': ''})
            engram_targets.append({**target, 'current': current_eng, 'options': options, 'offline': offline})

        # expert_rank: per-PC rank inventory for distributed runs (ds41 and llama MoE)
        rank_targets = []
        if engine_kind in ('moe', 'llama'):
            rank_by_pc = {}
            rank_order = []
            for idx, r in enumerate(rows):
                pc = r['pc']
                if pc not in rank_by_pc:
                    rank_order.append(pc)
                    rank_by_pc[pc] = []
                rank_by_pc[pc].append(idx)
            for pc in rank_order:
                idxs = rank_by_pc[pc]
                lo = min(rows[i]['start'] for i in idxs)
                hi = max(rows[i]['end'] for i in idxs)
                offline = False
                if pc == 'local':
                    raw_ranks = expert_ranks.inventory()
                else:
                    peer = get_peer_profile(pc)
                    offline = bool(peer.get('_offline'))
                    raw_ranks = peer.get('rank_modules') or []
                options = [{'id': 'auto', 'label': '자동 / 기존 설정'}]
                for m in raw_ranks:
                    if isinstance(m, dict) and m.get('id'):
                        options.append({'id': m['id'], 'label': m.get('label') or Path(m.get('path') or m['id']).name, 'path': m.get('path', '')})
                explicit = [rows[i].get('expert_rank') for i in idxs if rows[i].get('expert_rank') not in (None, '')]
                current_rank = explicit[0] if explicit else 'auto'
                if current_rank not in ('auto', 'none') and not any(x['id'] == current_rank for x in options):
                    options.append({'id': current_rank, 'label': current_rank, 'path': ''})
                rank_targets.append({
                    'pc': pc,
                    'pc_name': names.get(pc, pc),
                    'row_indices': idxs,
                    'layer_label': f'L{lo}–{hi - 1}',
                    'current': current_rank,
                    'options': options,
                    'offline': offline,
                })

        return {
            **base_modules,
            'distributed': True,
            'mmproj': mmproj_list,
            'default_mmproj': default_mmproj,
            'current_mmproj_id': current_mmproj,
            'mmproj_target': {
                'pc': mmproj_pc,
                'pc_name': names.get(mmproj_pc, mmproj_pc),
                'layer_label': f"L{rows[0]['start']}–{rows[0]['end'] - 1}",
                'offline': mmproj_offline,
            },
            'mtp': mtp_list,
            'default_mtp': default_mtp,
            'current_mtp_id': current_mtp,
            'mtp_target': {
                'pc': mtp_pc,
                'pc_name': names.get(mtp_pc, mtp_pc),
                'layer_label': f"L{rows[-1]['start']}–{rows[-1]['end'] - 1}",
                'offline': mtp_offline,
            },
            'engram_targets': engram_targets,
            'rank_targets': rank_targets,
            'mmproj_devices': ['cpu', 'cuda'],
            'default_mmproj_device': 'cuda',
            'mmproj_load_modes': ['sequential', 'resident'],
            'default_mmproj_load_mode': 'sequential',
        }

    def apply_distributed_modules(self, model_id, dist_mods):
        if not isinstance(dist_mods, dict):
            raise Problem('분산 모듈 설정 형식이 올바르지 않습니다.')
        unknown = set(dist_mods) - {'mmproj', 'mtp', 'engram', 'rank'}
        if unknown:
            raise Problem('지원하지 않는 분산 모듈 항목입니다: ' + ', '.join(sorted(unknown)))
        rows = self.preset_setting_rows(model_id)
        if not rows:
            raise Problem('이 모델은 레이어 프리셋이 아닙니다.')
        is_recipe = model_id in self.saved.get('chimera_presets', {})
        entry = self.catalog.get(model_id) or {}
        engine_kind = 'moe' if (model_id == app_api.MODEL_ID or entry.get('engine') == 'moe') else 'llama'
        names = {'local': self.saved['name'], **{n['id']: n['name'] for n in self.saved['nodes']}}

        def pin_for_pc(pc, role, value):
            if value == 'none': return 'none'
            if not isinstance(value, str) or not value or len(value) > 512:
                raise Problem('올바른 모듈을 선택하십시오.')
            if pc == 'local':
                try:
                    return preset_modules.pin_row(self.catalog, {'module': value}, role)
                except ValueError:
                    if role == 'draft_model':
                        try:
                            return preset_modules.pin_row(self.catalog, {'model': value}, role)
                        except ValueError as exc:
                            raise Problem(str(exc)) from None
                    raise Problem('선택한 모듈을 찾을 수 없습니다: ' + value) from None
            node = self.node(pc)
            try:
                return remote(node, 'module/reference', {'role': role, 'value': {'module': value}}, timeout=60, detail=True)['reference']
            except Problem:
                if role == 'draft_model':
                    return remote(node, 'module/reference', {'role': role, 'value': {'model': value}}, timeout=60, detail=True)['reference']
                raise

        if 'mmproj' in dist_mods:
            rows[0]['projector'] = pin_for_pc(rows[0]['pc'], 'projector', dist_mods['mmproj'])

        if 'mtp' in dist_mods:
            mtp_pc = rows[-1]['pc'] if (is_recipe or engine_kind == 'moe') else 'local'
            rows[-1]['draft_model'] = pin_for_pc(mtp_pc, 'draft_model', dist_mods['mtp'])

        if 'engram' in dist_mods:
            eng_map = dist_mods['engram']
            if not isinstance(eng_map, dict):
                raise Problem('Engram 설정 형식이 올바르지 않습니다.')
            plan = {t['pc']: t for t in self._distributed_engram_plan(model_id, rows, engine_kind, names)}
            for pc, val in eng_map.items():
                if pc not in plan:
                    continue
                indices = plan[pc]['row_indices']
                # A scalar or list applies to the PC. A mapping updates only the listed
                # stage row IDs, which are the zero-based IDs in preset_settings.view().
                if isinstance(val, dict):
                    by_id = {str(idx): idx for idx in indices}
                    if val.keys() - by_id.keys():
                        raise Problem('해당 PC에 속한 Engram 구간을 선택하십시오.')
                    updates = ((by_id[row_id], paths) for row_id, paths in val.items())
                else:
                    updates = ((idx, val) for idx in indices)
                for idx, paths in updates:
                    if isinstance(paths, str):
                        paths = [] if paths in ('', 'none') else [paths]
                    try:
                        rows[idx]['engram'] = preset_resources.checked({'engram': paths})['engram']
                    except ValueError as exc:
                        raise Problem(str(exc)) from None

        if 'rank' in dist_mods:
            rank_map = dist_mods['rank']
            if not isinstance(rank_map, dict):
                raise Problem('전문가 랭크 설정 형식이 올바르지 않습니다.')
            for pc, val in rank_map.items():
                idxs = [i for i, r in enumerate(rows) if r['pc'] == pc]
                if not idxs:
                    continue
                if val in (None, '', 'auto'):
                    for idx in idxs:
                        rows[idx].pop('expert_rank', None)
                else:
                    try:
                        checked_rank = expert_ranks.checked(val)
                    except ValueError as exc:
                        raise Problem(str(exc)) from None
                    for idx in idxs:
                        rows[idx]['expert_rank'] = checked_rank

        try:
            preset_modules.check_positions(rows)
        except ValueError as exc:
            raise Problem(str(exc)) from None

        with self.guard:
            if is_recipe:
                self.saved['chimera_presets'][model_id]['rows'] = rows
                comps = self.saved['chimera_presets'][model_id].get('components')
                if isinstance(comps, dict):
                    comps.pop('projector', None)
                    comps.pop('draft_model', None)
            else:
                self.saved.setdefault('layer_layouts', {})[model_id] = rows
            self.persist()

    def check_model_settings(self, model_id, v):
        if not isinstance(v,dict):raise Problem('모델 실행 설정은 객체 형식이어야 합니다.')
        v = {k: val for k, val in v.items() if k != 'distributed_modules'}
        rows=self.preset_setting_rows(model_id)
        distributed=len({r['pc'] for r in rows})>1
        if distributed and any(k in v for k in model_modules.KEYS):
            raise Problem('분산 프리셋의 모듈 파일은 프리셋 편집에서 변경하십시오.')
        if distributed:
            try:
                preset_settings.validate(v,rows,(self.catalog.get(model_id) or {}).get('engine','llama'))
                v=preset_settings.normalize_threads(v,rows)
            except ValueError as e:raise Problem(str(e)) from e
        basic={k:v for k,v in v.items() if k not in ('pc-settings','stage-settings')}
        if any(k in v for k in ('pc-settings','stage-settings')):
            if not rows:raise Problem('이 모델은 레이어 프리셋이 아닙니다.')
            kind=(self.catalog.get(model_id) or {}).get('engine','llama')
            try:scoped=preset_settings.validate(v,rows,kind)
            except ValueError as e:raise Problem(str(e)) from e
        else:scoped={}
        return self._check_model_settings_base(model_id,basic)|scoped

    def _check_model_settings_base(self, model_id, v):
        """One model's execution settings, checked (the model profile and the chat's model settings)."""
        model_id=engines.canonical_model_id(model_id)
        def _check_component_placement(raw):
            if not isinstance(raw, dict):
                raise Problem('component-placement는 객체 형식이어야 합니다.')
            out = {}
            for ck, cv in raw.items():
                if ck in ('engram', 'draft', 'common'):
                    if cv not in ('gpu', 'ram'):
                        raise Problem(f'{ck} 배치는 gpu 또는 ram이어야 합니다.')
                    out[ck] = cv
                elif ck == 'non_expert':
                    if not isinstance(cv, dict):
                        raise Problem('non_expert 배치는 객체 형식이어야 합니다.')
                    ne_out = {}
                    for lk, lv in cv.items():
                        s_lk = str(lk)
                        if s_lk != 'all' and (not s_lk.isdigit() or not 0 <= int(s_lk) <= 4096):
                            raise Problem('non_expert 레이어 키는 all 또는 0~4096 정수여야 합니다.')
                        if lv not in ('gpu', 'ram'):
                            raise Problem('non_expert 배치는 gpu 또는 ram이어야 합니다.')
                        ne_out[s_lk] = lv
                    if ne_out:
                        out['non_expert'] = ne_out
                else:
                    raise Problem(f'지원하지 않는 component-placement 항목: {ck}')
            return out

        if model_id==app_api.MODEL_ID or (isinstance(model_id,str) and (self.catalog.get(model_id) or {}).get('engine')=='moe'):
            # DeepSeek (its two-PC run or a layout of its files): drafting, DSpark and the draft size (its engine keeps the KV in Q8_0); the other values are each PC's profile
            if not isinstance(v,dict): raise Problem('모델 실행 설정은 객체 형식이어야 합니다.')
            unknown=set(v)-{'draft','dspark','draft-max','context','batch','ubatch','batch-auto','prefill-async','prefill-mode','threads','kv-cache','moe-tier','mmproj-device','mmproj-load-mode','component-placement',*model_modules.KEYS}
            if unknown: raise Problem('DeepSeek 실행 설정에서 지원하지 않는 항목: '+', '.join(sorted(map(str,unknown))))
            checked={}
            entry=self.catalog.get(model_id) or {'path':self.saved['profiles']['front']['model'],'engine':'moe'}
            try: model_modules.validate_selection(self.catalog,entry,v)
            except ValueError as error: raise Problem(str(error)) from error
            for k,value in v.items():
                if k=='component-placement':
                    cp=_check_component_placement(value)
                    if cp: checked[k]=cp
                    continue
                if k in model_modules.KEYS: checked[k]=value;continue
                if k=='kv-cache':
                    if value not in ('fp16','int8','q4_0'):raise Problem('지원하지 않는 KV 캐시 형식입니다.')
                    checked[k]=value;continue
                if k=='moe-tier':
                    norm={'vram':'dense','tier':'moe'}.get(value,value)
                    if norm not in ('auto','moe','dense'):raise Problem('가중치 관리 방식은 auto, moe 또는 dense여야 합니다.')
                    checked[k]=norm;continue
                if k=='prefill-mode':
                    if value not in ('async-chunk','sync-chunk','layer-rotate'):raise Problem('프리필 방식은 async-chunk, sync-chunk, layer-rotate 중 하나여야 합니다.')
                    checked[k]=value;continue
                if k=='mmproj-load-mode':
                    from vision_lifecycle import load_mode
                    try:checked[k]=load_mode({k:value})
                    except ValueError as e:raise Problem(str(e)) from e
                    continue
                if k=='mmproj-device':
                    if value not in ('cpu','cuda'):raise Problem('이미지 장치는 cpu 또는 cuda여야 합니다.')
                    checked[k]=value;continue
                if k in ('draft','dspark','batch-auto','prefill-async'):
                    if type(value) is not bool:raise Problem('켜기·끄기 값이어야 합니다.')
                    checked[k]=value;continue
                bounds={'context':(1024,1048576),'batch':(1,512),'ubatch':(1,4096),'threads':(1,1024),'draft-max':NUMBERS['draft-max']}
                value=number(value,*bounds[k])
                if type(value) is bool or int(value)!=value:raise Problem('정수를 입력하십시오.')
                if k=='context' and value%256:raise Problem('DeepSeek 컨텍스트는 256의 배수여야 합니다.')
                checked[k]=int(value)
            return checked
        allowed={'context','batch','ubatch','batch-auto','prefill-async','prefill-mode','draft','draft-max','threads','parallel-slots','vram-margin','vram-margin-gib','ram-margin','ram-margin-gib',
                 'kv-cache','kv-cache-v','cache-storage','moe-tier','performance','specialized-kernels','mmproj-device','mmproj-threads','mmproj-load-mode','component-placement',*model_modules.KEYS}
        if not isinstance(model_id,str) or model_id not in self.catalog.refresh():
            raise Problem('등록되지 않은 모델입니다. 모델 목록을 새로고침하십시오: '+str(model_id))
        if not isinstance(v,dict): raise Problem('모델 실행 설정은 객체 형식이어야 합니다.')
        unknown=set(v)-allowed
        if unknown: raise Problem('지원하지 않는 모델 실행 설정 항목: '+', '.join(sorted(map(str,unknown))))
        entry=self.catalog.get(model_id);checked={}
        drafts=self.catalog.get(entry['recipe_base']) or {} if entry.get('recipe_base') else entry   # a preset drafts with its model's
        try: model_modules.validate_selection(self.catalog, entry, v)
        except ValueError as error: raise Problem(str(error)) from error
        for k,value in v.items():
            if k=='component-placement':
                cp=_check_component_placement(value)
                if cp: checked[k]=cp
                continue
            if k=='cache-storage':
                if entry.get('native_config') or self.preset_setting_rows(model_id): raise Problem('분산/네이티브 실행은 프롬프트 저장본 위치 설정을 지원하지 않습니다.')
                if value not in ('ram','vram'): raise Problem('저장본 위치는 ram 또는 vram이어야 합니다.')
                checked[k]=value;continue
            if k=='moe-tier':
                norm={'vram':'dense','tier':'moe'}.get(value,value)
                if norm not in ('auto','moe','dense'): raise Problem('가중치 관리 방식은 auto, moe 또는 dense여야 합니다.')
                checked[k]=norm;continue
            if k=='prefill-mode':
                if value not in ('async-chunk','sync-chunk','layer-rotate'): raise Problem('프리필 방식은 async-chunk, sync-chunk, layer-rotate 중 하나여야 합니다.')
                checked[k]=value;continue
            if k=='mmproj-load-mode':
                from vision_lifecycle import load_mode
                try:checked[k]=load_mode({k:value})
                except ValueError as e:raise Problem(str(e)) from e
                continue
            if k=='mmproj-threads':
                if not entry.get('native_config') or type(value) is not int or not 1 <= value <= 256: raise Problem('이전 이미지 인코딩 스레드는 네이티브에서 1~256 정수만 보존합니다.')
                checked[k]=value;continue
            if k=='mmproj-device':
                if entry.get('engine','llama')!='llama' or value not in ('cpu','cuda'): raise Problem('이미지 인코딩 장치는 cpu 또는 cuda여야 합니다.')
                checked[k]=value;continue
            if k in model_modules.KEYS:
                checked[k]=value;continue
            if k=='context' and value in (None,'',0):continue
            if k in ('kv-cache','kv-cache-v'):
                if k=='kv-cache-v' and value in (None,''):continue   # V follows K
                if entry.get('native_config'):
                    if k=='kv-cache-v':raise Problem('이 네이티브 경로는 V 형식을 따로 지정하지 않습니다.')
                    supported=('fp16','int8','q4_0','k8v4')
                else:supported=tuple(engines.KV_TYPES)
                if not isinstance(value,str) or value not in supported:raise Problem('지원하지 않는 KV 캐시 형식입니다.')
                checked[k]=value;continue
            if k in ('batch-auto','prefill-async','draft','performance','specialized-kernels','vram-margin','ram-margin'):
                if type(value) is not bool:raise Problem('켜기·끄기 값이어야 합니다.')
                if k=='draft' and entry.get('native_config'):raise Problem('이 네이티브 경로는 추측을 끌 수 없습니다.')
                if value and k in ('vram-margin','ram-margin') and entry.get('native_config'):raise Problem('이 네이티브 경로는 고정 여유를 지원하지 않습니다.')
                checked[k]=value;continue
            bounds={'context':(512,1048576),'batch':(1,4096),'ubatch':(1,4096),'draft-max':(1,16),'threads':(1,256),'parallel-slots':(1,8),'vram-margin-gib':(.1,256)}
            if k=='parallel-slots' and entry.get('native_config') and value!=1:
                raise Problem('이 네이티브 경로는 동시 추론 슬롯 변경을 지원하지 않습니다.')
            if k in ('vram-margin-gib','ram-margin-gib'):
                what='VRAM' if k=='vram-margin-gib' else 'RAM'
                if type(value) not in (int,float) or not .1<=value<=256:raise Problem(f'{what} 여유 범위는 0.1~256 GiB입니다.')
                if entry.get('native_config'):raise Problem(f'이 네이티브 경로는 {what} 여유 직접 지정을 지원하지 않습니다.')
                checked[k]=value;continue
            if k=='draft-max' and entry.get('native_config') and (type(value) not in (int,float) or value<2):
                raise Problem('네이티브 엔진의 추측 윈도는 2 이상이어야 합니다 (MTP 없음에서도 lookup 윈도 유지).')
            value=number(value,*bounds[k])
            if type(value) is bool or int(value)!=value:raise Problem('정수를 입력하십시오.')
            checked[k]=int(value)
        return checked

    def save_local_model_settings(self, model_id, values):
        """Persist execution settings; the chat schedules reload, and ensure checks the saved signature."""
        model_id=engines.canonical_model_id(model_id)
        if not isinstance(values, dict): raise Problem('모델 실행 설정이 필요합니다.')
        checked = self.check_model_settings(model_id, values)
        if 'distributed_modules' in values:
            self.apply_distributed_modules(model_id, values['distributed_modules'])
        with self.guard:
            local = copy.deepcopy(self.saved.get('local_models', {}))
            local[model_id] = checked
            self.saved['local_models'] = local; self.persist()
        return self.local_model_view(model_id)

    def local_model_view(self, model_id):
        result=self._local_model_view_base(model_id)
        rows=self.preset_setting_rows(model_id)
        cache_supported=result.get('engine_kind')=='llama' and not rows
        result['controls']['cache_storage']=cache_supported
        result['cache_storage_types']=['ram','vram'] if cache_supported else []
        if cache_supported:
            result['settings'].setdefault('cache-storage','ram')
        if rows:
            names={'local':self.saved['name'],**{n['id']:n['name'] for n in self.saved['nodes']}}
            result['preset_settings']=preset_settings.view(rows,names,result['engine_kind'])
            for pc in result['preset_settings']['pcs']:
                defaults={}
                if result['engine_kind']=='moe':
                    if pc['id']=='local':defaults=self.saved['profiles']['front']
                    else:
                        status=self.node_status.get(pc['id'],{})
                        try:
                            if not status.get('tuning'):status=remote(self.node(pc['id']),'status',timeout=2)
                        except Problem:pass
                        defaults=status.get('tuning',{}).get('back',{})
                pc['defaults']={k:v for k,v in defaults.items() if k in preset_settings.RESOURCE_BOUNDS or k in preset_settings.RESOURCE_BOOLS}
            result['preset']=True
            if result['preset_settings']['distributed']:
                result['saved']=preset_settings.normalize_threads(result['saved'],rows)
                for key in model_modules.KEYS:result['saved'].pop(key,None)
                result['modules']=self.distributed_modules_view(model_id,rows,result['engine_kind'],names,result['modules'])
        return result

    def _local_model_view_base(self, model_id):
        """What the chat's model settings show for one model: its settings and what it has."""
        model_id=engines.canonical_model_id(model_id)
        if model_id == app_api.MODEL_ID or (isinstance(model_id, str) and (self.catalog.get(model_id) or {}).get('engine') == 'moe'):
            with self.guard: own = copy.deepcopy(self.saved.get('local_models', {}).get(model_id, {}))
            front_eff = {k:v for k,v in self.saved['profiles']['front'].items() if k in ('context','batch','batch-auto','threads')}
            eff_batch = own.get('batch', front_eff.get('batch', 512))
            return {'engine_kind':'moe', 'controls':model_modules.settings_controls('moe'),
                    'model': model_id, 'saved': own, 'settings': {**front_eff, 'kv-cache':'int8', 'ubatch': eff_batch, 'prefill-async': True, 'prefill-mode': 'async-chunk', **own}, 'modules':model_modules.view(self.catalog,self.catalog.get(model_id) or {'path':self.saved['profiles']['front']['model'],'engine':'moe'}), 'native': False, 'preset': False,
                    'draft': True, 'mtp': False, 'dspark': True, 'draft_max': NUMBERS['draft-max'][1], 'kv_types': ['fp16','int8','q4_0'], 'kv_v': False,
                    'context_length': self.saved['profiles']['front'].get('capacity'), 'loaded': bool(self.session)}
        entry = self.catalog.get(model_id) if isinstance(model_id, str) else None
        if entry is None: raise Problem('등록된 모델을 선택하십시오.', 404)
        with self.guard: own = copy.deepcopy(self.saved.get('local_models', {}).get(model_id, {}))
        base = entry.get('recipe_base')
        drafts = entry if not base else (self.catalog.get(base) or {})
        eff_settings = self.local_model_settings(model_id)
        eff_batch = eff_settings.get('batch', 512)
        eff_ubatch = own.get('ubatch', 128 if base else eff_batch)
        return {'engine_kind':'native' if entry.get('native_config') else 'llama',
                'controls':model_modules.settings_controls('native' if entry.get('native_config') else 'llama'),
                'model': model_id, 'saved': own, 'settings': {'batch': eff_batch, 'ubatch': eff_ubatch, 'parallel-slots': 1, 'prefill-async': True, 'prefill-mode': 'async-chunk', **eff_settings, 'kv-cache': engines.model_kv(entry, own)},
                'native': bool(entry.get('native_config')), 'preset': bool(base),
                'effective_threads':model_modules.native_cpu_threads(layout.load_native(entry['native_config']), own) if entry.get('native_config') else own.get('threads'),
                'modules': model_modules.view(self.catalog, entry),
                # drafting: the model's MTP head or draft model where it has one, and the copy lookup for every model
                'draft': True, 'mtp': bool(drafts.get('draft_path') or drafts.get('mtp')), 'dspark': False,
                'draft_max': 16, 'kv_v': not entry.get('native_config'),
                'context_length': entry.get('context_length'),
                'kv_types': ['fp16', 'int8', 'q4_0', 'k8v4'] if entry.get('native_config') else list(engines.KV_TYPES),
                'loaded': self.llama.status()['model'] == model_id}

    def application_model_settings(self, body):
        """Shared model settings surface for integrated application clients."""
        requested = body.get('model')
        model = engines.canonical_model_id(app_api.resolve_model_id(self, requested))
        def _public(view):
            if isinstance(requested, str) and requested and requested != model and isinstance(view, dict):
                view = dict(view, model=requested, preset_id=model)
            return view
        if 'settings' not in body:
            return _public(self.local_model_view(model))
        previous = self.local_model_settings(model)
        rows_fn = getattr(self, 'preset_setting_rows', None)
        previous_rows = rows_fn(model) if callable(rows_fn) else None
        view = self.save_local_model_settings(model, body['settings'])
        try:
            entry=self.catalog.get(model)
            if entry:
                binding=model_modules.register_mmproj_selection(self.catalog,entry,self.local_model_settings(model))
                if binding:
                    view['modules']=model_modules.view(self.catalog,entry)
                    view['module_registration']={'kind':'mmproj','base':binding['base'],'file':binding['file'],'inference_verified':binding['inference_verified']}
            if model==app_api.MODEL_ID or (entry or {}).get('engine')=='moe': self.run_profile('front',self.local_model_settings(model))
            elif entry: model_modules.apply(self.catalog,entry,self.local_model_settings(model))
        except (ValueError, Problem) as error:
            view['reload_pending']=False;view['module_error']=str(error)
            return _public(view)
        current_rows = rows_fn(model) if callable(rows_fn) else None
        if not view.get('loaded') or (previous == self.local_model_settings(model) and previous_rows == current_rows):
            return _public(view)
        if body.get('defer_reload'):
            view['reload'] = False
            view['reload_pending'] = True
            return _public(view)
        if not self.api.lock.acquire(blocking=False):
            view['reload_pending'] = True
            return _public(view)
        try:
            entry = self.catalog.get(model)
            if model==app_api.MODEL_ID or (entry or {}).get('engine')=='moe':
                if self.front_state['phase']=='busy':view['reload_pending']=True
                else:
                    self.api.ensure_ready(model if (entry or {}).get('recipe_base') else None)
                    view['reload']=True
            elif entry and self.llama.status()['model'] == model:
                self.llama.chat_context=None
                self.llama.ensure(entry, force=True)
                view['reload'] = True
            else:
                view['reload_pending'] = True
            return _public(view)
        finally:
            self.api.lock.release()

    def save_model_profile(self, body):
        """Update model settings or the PC name; legacy dedicated file editing is retired."""
        if not isinstance(body, dict): raise Problem('모델 프로필이 필요합니다.')
        with self.guard:
            if self.active() or self.llama.status()['model']: raise Problem('모델을 언로드한 뒤 모델 프로필을 바꾸십시오.', 409)
            profiles = copy.deepcopy(self.saved['profiles'])
            if 'deepseek' in body:
                raise Problem('전용 모델 프로필 편집은 제거되었습니다. 프리셋을 사용하십시오.')
            local = copy.deepcopy(self.saved.get('local_models', {}))
            models = body.get('models') or {}
            if not isinstance(models, dict): raise Problem('모델 설정이 올바르지 않습니다.')
            for model_id, v in models.items():
                local[model_id]=self.check_model_settings(model_id, v)
            plan = None
            if 'layout' in body:
                layout_body = body['layout']
                if not isinstance(layout_body, dict) or layout_body.get('model') not in models:
                    raise Problem('같은 모델의 프로필과 레이어 배치를 저장하십시오.')
                plan = self.layer_layout(layout_body, save=True, validate_only=True)
            if 'name' in body:
                name = body['name']
                if not isinstance(name, str) or not name.strip() or len(name) > 100: raise Problem('이 PC 이름을 입력하십시오.')
                self.saved['name'] = name.strip()
            self.saved['profiles'], self.saved['local_models'] = profiles, local
            if plan is not None:
                if plan['model'] in self.saved.get('chimera_presets',{}):
                    self.saved['chimera_presets'][plan['model']]['rows'] = plan['rows']
                else:
                    self.saved.setdefault('layer_layouts', {})[plan['model']] = plan['rows']
                    self.saved.setdefault('layer_layout_modes', {})[plan['model']] = plan['mode']
            self.persist()
        return self.model_profile()

    def save_chimera_preset(self, body):
        """Save only a named recipe. Model weights and the base model's layout stay in place."""
        with self.guard:
            # only the recipe is written: a running model (this preset too) keeps its layout until its next load
            name=body.get('name');ident=body.get('preset_id')
            if not isinstance(name,str) or not 1<=len(name.strip())<=100:raise Problem('프리셋 이름을 1~100자로 입력하십시오.')
            name=name.strip();presets=copy.deepcopy(self.saved.get('chimera_presets',{}))
            if ident is not None and (not isinstance(ident,str) or ident not in presets):raise Problem('갱신할 프리셋이 없습니다.')
            if any(p['name'].casefold()==name.casefold() and k!=ident for k,p in presets.items()):raise Problem('같은 이름의 프리셋이 있습니다. 선택한 프리셋 갱신을 사용하십시오.')
            source=body.get('model');source=presets.get(source,{}).get('base_model',source)
            entry=self.catalog.get(source) if isinstance(source,str) else None
            if not entry:raise Problem('레이어 실행을 지원하는 기본 모델을 선택하십시오.')
            rows=body.get('rows')
            if not isinstance(rows,list):raise Problem('레이어 구성이 필요합니다.')
            if entry.get('engine')=='moe':
                # DeepSeek's own engine: rows of DeepSeek files only, the first on this PC (it runs the commands)
                for r in rows:
                    own=self.catalog.get(r.get('model') or source) if isinstance(r,dict) and r.get('pc')=='local' else None
                    if isinstance(r,dict) and r.get('pc')=='local' and (not own or own.get('engine')!='moe'):
                        raise Problem('DeepSeek 프리셋의 구간은 모두 DeepSeek 모델이어야 합니다 (다른 구조의 모델과 섞을 수 없습니다).')
                if not rows or not isinstance(rows[0],dict) or rows[0].get('pc')!='local':
                    raise Problem('DeepSeek 프리셋의 첫 구간은 이 PC여야 합니다 (명령을 처리하고 토크나이저와 API가 있는 PC).')
            rows=[dict(r,model=(r.get('model') or source)) if isinstance(r,dict) else r for r in rows]
            plan=self.layer_layout({'model':source,'mode':'free','rows':rows},save=True,validate_only=True)
            rows=preset_modules.rows_with_modules(plan['rows'],body.get('components'))
            try:
                preset_modules.check_positions(rows)
                for row in rows:
                    for role in ('draft_model','projector'):
                        if role not in row or row[role]=='none':continue
                        if row['pc']=='local':
                            row[role]=preset_modules.pin_row(self.catalog,row[role],role)
                        else:
                            node=self.node(row['pc'])
                            row[role]=remote(node,'module/reference',{'role':role,'value':row[role]},timeout=900,detail=True)['reference']
            except (ValueError,RuntimeError) as exc: raise Problem(str(exc)) from None
            ident=ident or 'chimera-'+uuid.uuid4().hex+':latest' 
            presets[ident]={'id':ident,'name':name,'base_model':source,'mode':'free','rows':rows,
                            'pc_names':{p['id']:p['name'] for p in plan['pcs']},'updated_at':time.time(),'components':{}}
            self.saved['chimera_presets']=presets;self.persist()
        return {'preset':copy.deepcopy(presets[ident]),'profile':self.model_profile()}

    def delete_chimera_preset(self, body):
        """Remove a named recipe only; the model files and other layouts stay as they are."""
        ident=body.get('preset_id')
        with self.guard:
            presets=copy.deepcopy(self.saved.get('chimera_presets',{}))
            if not isinstance(ident,str) or ident not in presets:raise Problem('삭제할 프리셋이 없습니다.',404)
            if self.llama.status()['model']==ident:raise Problem('실행 중인 프리셋입니다. 모델을 해제한 뒤 삭제하십시오.',409)
            name=presets.pop(ident)['name']
            self.saved['chimera_presets']=presets;self.persist()
        return {'deleted':ident,'name':name,'profile':self.model_profile()}

    def apply_chimera_preset(self, body):
        """The running preset loads again with its saved layout (the chat's context and the model's settings as before)."""
        ident=body.get('preset_id')
        entry=self.catalog.get(ident) if isinstance(ident,str) else None
        if entry is None or not entry.get('recipe_base'):raise Problem('적용할 프리셋이 없습니다.',404)
        if self.llama.status()['model']!=ident:raise Problem('이 프리셋은 실행 중이 아닙니다. 다음 실행부터 저장한 구성으로 실행됩니다.',409)
        if not self.api.lock.acquire(timeout=30):raise Problem('응답을 만드는 중입니다. 끝난 뒤 다시 적용하십시오.',409)
        try:
            context=self.llama.chat_context
            try:seconds=self.llama.ensure(entry,context=context,force=True)
            except RuntimeError as exc:raise Problem('새 구성으로 다시 적재하지 못했습니다: '+str(exc)[-1500:],503) from None
        finally:self.api.lock.release()
        return {'applied':ident,'load_s':seconds,'profile':self.model_profile()}

    def preset_apply_target(self, body):
        node_id=body.get('id') or ''
        if not node_id:return self.apply_chimera_preset(body)
        with self.guard:node=self.node(node_id)
        return remote(node,'presets/apply',{'preset_id':body.get('preset_id')},timeout=1900,detail=True)

    def preset_delete_target(self, body):
        node_id=body.get('id') or ''
        if not node_id:return self.delete_chimera_preset(body)
        with self.guard:node=self.node(node_id)
        return remote(node,'presets/delete',{'preset_id':body.get('preset_id')},timeout=30,detail=True)

    def rank_assets(self, body, register=False):
        pc=body.get('pc') or 'local'
        if pc!='local':
            with self.guard:node=self.node(pc)
            return remote(node,'rank/register' if register else 'rank/list',{k:v for k,v in body.items() if k!='pc'},timeout=30,detail=True)
        try:
            with self.guard:
                asset=expert_ranks.register(body) if register else None
                return {'service':'illama-worker','protocol':VERSION,'root':str(expert_ranks.folder()),'assets':expert_ranks.inventory(), 'registered':asset}
        except (OSError,ValueError) as e:raise Problem(str(e)) from None

    def engram_assets(self, body):
        pc=body.get('pc') or 'local'
        if pc!='local':
            with self.guard:node=self.node(pc)
            return remote(node,'engram/list',{'root':body.get('root')},timeout=30,detail=True)
        known=[]
        for cfg in self.saved.get('profiles',{}).values():known.extend(cfg.get('engram',[]))
        for path in (INSTALL_ROOT/'connection-data/native-profiles').glob('*.json'):
            cfg=engines.layout.load_native(path);args=cfg.get('args',[])
            if '--ple-gguf' in args:known.append(args[args.index('--ple-gguf')+1])
        default=INSTALL_ROOT/'models/attachments/engram'
        root=body.get('root') or str(default if default.is_dir() else default.parent)
        if not isinstance(root,str) or any(c in root for c in '\0\r\n'):raise Problem('Engram 보관 폴더가 올바르지 않습니다.')
        return preset_resources.list_engrams(root,known if not body.get('root') else ())

    def preset_target(self, body):
        node_id=body.get('id') or ''
        values={k:body[k] for k in ('preset_id','name','model','rows','components') if k in body}
        if not node_id:return self.save_chimera_preset(values)
        with self.guard:node=self.node(node_id)
        return remote(node,'presets/save',values,timeout=30,detail=True)

    def layer_layout(self, body, save=False, validate_only=False):
        """A model's placement plan. No allocation, process start or engine changes here."""
        model=body.get('model')
        entry=self.catalog.get(model) if isinstance(model,str) else None
        if entry is None:raise Problem('등록된 모델을 선택하십시오.')
        head=self.catalog.header(Path(entry['path']))
        layers=(head.get('ds_layers') if entry.get('engine')=='moe' else head.get('layers')) if head else None
        # the MTP (NextN) blocks after the trunk go with the last stage: they are not placed
        if type(layers) is int and head.get('mtp'):layers-=int(head['mtp'])
        if type(layers) is not int or layers<1:raise Problem('모델의 레이어 수를 확인할 수 없습니다.')
        with self.guard:
            pcs=[{'id':'local','name':self.saved['name']+' (이 PC)'}]+[
                {'id':n['id'],'name':n['name']} for n in self.saved['nodes']]
            recipe=self.saved.get('chimera_presets',{}).get(model)
            mode=body.get('mode', 'free') if save else self.saved.get('layer_layout_modes',{}).get(model,'free')
            if mode not in ('sequential','free'):raise Problem('레이어 실행 방식이 올바르지 않습니다.')
            mode='free'
            if save:
                rows=body.get('rows')
                if not isinstance(rows,list) or not 1<=len(rows)<=256:raise Problem('레이어 배치를 1~256개 입력하십시오.')
                checked=[];known={p['id'] for p in pcs}
                for r in rows:
                    if not isinstance(r,dict) or not {'pc','start','end','memory','gpu'}<=set(r)<={'pc','start','end','memory','gpu','model','structure','expert_placement','engram','expert_rank','draft_model','projector','execution_settings'}:raise Problem('레이어 배치 형식이 올바르지 않습니다.')
                    own=r.get('model') or None   # this row's own model (a catalog id on its PC): files are mixed
                    if own is not None and (not isinstance(own,str) or len(own)>300):raise Problem('구간 모델 이름이 올바르지 않습니다.')
                    if not isinstance(r['pc'],str) or r['pc'] not in known:raise Problem('등록된 PC를 선택하십시오.')
                    # a row of another model counts that model's layers: checked when it runs, not here
                    lo=number(r['start'],0,(4095 if own or mode=='free' else layers-1));hi=number(r['end'],1,(4096 if own or mode=='free' else layers))
                    if hi<=lo:raise Problem('끝 레이어는 시작 레이어보다 뒤여야 합니다.')
                    if r['memory'] not in ('ram','gpu'):raise Problem('RAM 또는 GPU를 선택하십시오.')
                    gpu=number(r['gpu'],0,31) if r['memory']=='gpu' else None
                    resources=preset_resources.checked(r)
                    checked.append(resources | {'pc':r['pc'],'start':lo,'end':hi,'memory':r['memory'],'gpu':gpu}|({'model':own} if own and own!=model else {}))
                # rows of different local models are one network split in pieces: the same layer count is required
                own_models={r.get('model') or model for r in rows if isinstance(r,dict) and r['pc']=='local'}
                if len(own_models)>1:
                    counts={}
                    for mid in own_models:
                        e=self.catalog.get(mid);h=self.catalog.header(Path(e['path'])) if e else None
                        if h and type(h.get('layers')) is int:counts[mid]=h['layers']
                    if len(set(counts.values()))>1:
                        raise Problem('구간 모델들의 레이어 수가 서로 다릅니다 (같은 모델의 조각만 섞을 수 있습니다): '+', '.join(f'{k}={v}' for k,v in counts.items()))
                if not validate_only:
                    if recipe:self.saved['chimera_presets'][model]['rows']=checked
                    else:
                        self.saved.setdefault('layer_layouts',{})[model]=checked
                        self.saved.setdefault('layer_layout_modes',{})[model]=mode
                    self.persist()
            rows=copy.deepcopy(checked if validate_only and save else preset_modules.rows_with_modules(recipe['rows'],recipe.get('components')) if recipe else self.saved.get('layer_layouts',{}).get(model))
            saved=rows is not None
            if rows is None:rows=[{'pc':'local','start':0,'end':layers,'memory':'gpu','gpu':0}]
            count=len({r['pc'] for r in rows})
            # a llama.cpp model's layout spanning PCs is what its next start runs (engines.LlamaBackend, llama_stages)
            applied=saved
            return {'model':model,'layers':layers,'pcs':pcs,'rows':rows,'saved':saved,'mode':mode,
                    'pc_count':count,'configuration':'single-pc' if count==1 else 'multi-pc','applied_to_engine':applied}

    def layer_chain(self, model):
        """The saved layout of a llama.cpp model when it spans several PCs, as stages to start (engines.LlamaBackend);
        None for one PC.  The layout is used exactly as saved."""
        with self.guard:
            recipe=self.saved.get('chimera_presets',{}).get(model['id'])
            rows = preset_modules.rows_with_modules(recipe['rows'],recipe.get('components')) if recipe else copy.deepcopy(self.saved.get('layer_layouts', {}).get(model['id']))
            free_order = bool(rows)
            nodes = {n['id']: n for n in self.saved['nodes']}
            w = dict(self.saved['worker'])
        if not rows: return None
        if recipe:
            rows=[dict(r,model=r.get('model') or recipe['base_model']) for r in rows]
        rows=self.execution_rows(rows,self.local_model_settings(model['id']),'llama')
        alone = all(r['pc'] == 'local' for r in rows)
        def address_of(pc):
            if alone: return '127.0.0.1'   # every stage on this PC: loopback
            if pc != 'local': return urlsplit(nodes[pc]['url']).hostname
            own = w.get('advertise') or w.get('bind')
            if not own or own == '0.0.0.0': raise Problem('레이어를 나눠 실행하려면 이 PC의 작업기 주소(Tailscale)를 설정하십시오.')
            return own
        def node(pc):
            if pc not in nodes: raise Problem('레이어 배치의 PC가 등록되어 있지 않습니다.')
            return nodes[pc]
        def port_of(pc):
            return w['engine_port'] if pc == 'local' else remote(node(pc), 'status', timeout=120)['engine_port']
        def reserved(pc):   # the manager's own ports there: its worker, its page and its app API (the defaults elsewhere)
            return {w['port'], *MANAGER_PORTS} if pc == 'local' else {urlsplit(node(pc)['url']).port, *MANAGER_PORTS}
        def start(pc, payload):
            ensure_remote_worker(node(pc))
            scoped=any(r.get('execution_settings') for r in payload.get('rows',[]))
            if scoped:
                peer=remote(node(pc),'profile',{},timeout=30,detail=True)
                caps=peer.get('capabilities',{})
                if caps.get('preset_settings')!=1:raise Problem('해당 PC의 프리셋 설정 지원을 업데이트하십시오: '+pc)
                if any(v!='auto' for r in payload['rows'] for k,v in r.get('execution_settings',{}).items() if k in preset_settings.EXPERT_POLICY_ENV) and caps.get('expert_eviction_policies')!=1:
                    raise Problem('해당 PC의 전문가 교체 정책 지원을 업데이트하십시오: '+pc)
            resources=any(any(k in r for k in ('structure','expert_placement','engram','expert_rank')) for r in payload.get('rows',[]))
            if resources:
                peer=remote(node(pc),'profile',{},timeout=30,detail=True)
                if peer.get('capabilities',{}).get('preset_resources')!=1:raise Problem('해당 PC의 MoE/Engram 프리셋 지원을 업데이트하십시오: '+pc)
            if payload.get('options', {}).get('performance') is True:
                peer = remote(node(pc), 'profile', {}, timeout=30, detail=True)
                if peer.get('capabilities', {}).get('stage_transport_version') != 2:
                    raise Problem('분산 전송 최적화를 사용하려면 해당 PC의 illama도 업데이트하십시오: ' + pc)
            if any(r.get('expert_rank') not in (None,'','auto') for r in payload.get('rows',[])):
                peer=remote(node(pc),'profile',{},timeout=30,detail=True)
                if peer.get('capabilities',{}).get('expert_rank_modules')!=1:raise Problem('해당 PC의 전문가 랭크 지원을 업데이트하십시오: '+pc)
            remote(node(pc), 'stage/start', payload, timeout=900, detail=True)
        def stop(pc, session):
            remote(node(pc), 'stage/stop', {'session': session}, timeout=60)
        def resolve(model_id):
            entry = self.catalog.get(model_id)
            return entry['path'] if entry else None
        def model_reference(pc, ident):
            peer = remote(node(pc), 'profile', {}, timeout=60, detail=True)
            if peer.get('capabilities', {}).get('model_references') == 1:
                return remote(node(pc), 'model/reference', {'model': ident}, timeout=900, detail=True)
            entry = next((m for m in peer.get('models', []) if m.get('id') == ident), None)
            if not entry: raise Problem(f'layer model unavailable on {pc}: {ident}')
            digest = entry.get('body_sha256') or model_references.declared_digest(entry.get('path'))
            return {'id': ident, 'body_sha256': digest, 'verified': False}
        try:
            chain = llama_stages.Chain(rows, self.stages, start, stop, address_of, port_of, resolve, free_order=free_order, reserved=reserved)
            chain.model_reference = model_reference
            chain.sampler_pc = rows[-1]['pc'] if recipe else 'local'
            if chain.sampler_pc!='local':
                chain.sampler_node=node(chain.sampler_pc)
            chain.worker_node=node
            return chain
        except llama_stages.StageError as exc: raise Problem(str(exc)) from None

    def worker_stage_start(self, body, own=False):
        # a central PC's rows of a layer layout, on this PC (it gives the GPU of its own engines back first)
        if not isinstance(body.get('session'), str) or not re.fullmatch(r'[0-9a-f]{32}', body['session']): raise Problem('잘못된 세션 정보입니다.')
        if not isinstance(body.get('key'), str) or len(body['key']) < 32: raise Problem('잘못된 세션 정보입니다.')
        if self.preset_head.alive(): raise Problem('이 작업기는 이미 프리셋 출력을 담당하고 있습니다.',409)
        if body.get('kind') == 'moe': return self.worker_ds_stages(body, own)
        entry = self.catalog.get(body.get('model')) if isinstance(body.get('model'), str) else None
        options = body.get('options') if isinstance(body.get('options'), dict) else {}
        if entry is None and options.get('mix') is True:
            requested=body.get('rows')
            if isinstance(requested,list) and requested and all(isinstance(r,dict) and isinstance(r.get('model'),str) and self.catalog.get(r['model']) for r in requested):
                entry=self.catalog.get(requested[0]['model'])
        if entry is None:raise Problem('이 PC에 기본 모델 또는 구간별 원본 모델을 등록하십시오: '+str(body.get('model')),409)
        stage_batch = int(number(options.get('ubatch') or options.get('batch') or 128, 1, 8192))
        opts = {'context': number(options.get('context', 32768), 256, 1048576), 'batch': stage_batch, 'mix': options.get('mix') is True}
        if 'prefill-async' in options and type(options['prefill-async']) is bool:
            opts['prefill-async'] = options['prefill-async']
        if options.get('prefill-mode') in ('async-chunk', 'sync-chunk', 'layer-rotate'):
            opts['prefill-mode'] = options['prefill-mode']
        if 'performance' in options:
            if type(options['performance']) is not bool: raise Problem('performance must be a boolean')
            opts['performance'] = options['performance']
        if options.get('threads'): opts['threads'] = number(options['threads'], 1, 256)
        if options.get('rollback'): opts['rollback'] = int(number(options['rollback'], 0, 64))   # the server's draft size
        for key in ('ram-margin','ram-margin-gib'):
            if key in options:opts[key]=options[key]
        if options.get('moe-tier') in ('moe', 'dense', 'auto', 'tier', 'vram'):
            opts['moe-tier'] = {'vram': 'dense', 'tier': 'moe'}.get(options['moe-tier'], options['moe-tier'])
        try:
            import ram_reserve
            ram_reserve.reserve_bytes(opts)
        except ValueError as exc:raise Problem(str(exc)) from None
        for flag in ('cache_k', 'cache_v'):
            if options.get(flag) is not None:
                if not (isinstance(options[flag], str) and re.fullmatch(r'[a-z0-9_]{2,12}', options[flag])): raise Problem('잘못된 KV 형식입니다.')
                opts[flag] = options[flag]
        with self.guard:
            if (self.front_state['phase'] in ACTIVE or self.back_state['phase'] in ACTIVE
                    or (self.stages.active() and self.stages.session != body['session'])):
                raise Problem('이 PC에서 다른 실행이 진행 중입니다.', 409)
            bind = self.saved['worker']['bind']
        if not self.api.lock.acquire(blocking=False):
            raise Problem('이 PC에서 모델을 사용 중입니다.', 409)
        try:
            self.llama.stop()
            rows = llama_stages.valid_rows(body.get('rows'))
            for r in rows:   # a row naming its own model: that model's file on this PC
                if r.get('model') not in (None, '', body['model']):
                    own = self.catalog.get(r['model'])
                    if own is None: raise Problem('이 PC에 이 구간의 모델이 등록되어 있지 않습니다: ' + r['model'], 409)
                    r['path'] = own['path']
            self.stages.start(body['session'], body['key'], entry['path'], body.get('identity'), rows, bind, opts)
        except llama_stages.StageError as exc: raise Problem(str(exc), 409) from None
        finally: self.api.lock.release()
        return self.worker_status()

    def worker_ds_stages(self, body, own):
        """DeepSeek rows: this PC's DeepSeek files (catalog ids), its own DeepSeek profile for the engine (memory budgets,
        ranking), the central PC's values for what every stage shares"""
        cfg = adopt_shared(self.pc_profile('front' if own else 'back'), body)
        identity = body.get('identity')
        if not isinstance(identity, str) or not re.fullmatch(r'[0-9a-f]{64}', identity): raise Problem('잘못된 모델 정보입니다.')
        rows = llama_stages.valid_rows(body.get('rows'))
        for r in rows:
            entry = self.catalog.get(r.get('model')) if r.get('model') else None
            if not entry or entry.get('engine') != 'moe':
                raise Problem('이 PC에 이 구간의 DeepSeek 모델이 등록되어 있지 않습니다: ' + str(r.get('model')), 409)
            if self.digest(dict(cfg, model=entry['path'])) != identity: raise Problem('이 PC의 DeepSeek 파일이 다른 모델입니다: ' + entry['id'], 409)
            r['path'] = entry['path']
            r['args'] = preset_resources.quote_args(ds_row_options(cfg, entry['path'], r, self.catalog))
        with self.guard:
            if not own and (self.front_state['phase'] in ACTIVE or self.back_state['phase'] in ACTIVE):
                raise Problem('이 PC에서 다른 실행이 진행 중입니다.', 409)
            if self.stages.active() and self.stages.session != body['session']: raise Problem('이 PC에서 다른 실행이 진행 중입니다.', 409)
            bind = self.saved['worker']['bind'] if not own or any(r['next'] and not r['next'].startswith('127.') for r in rows) else '127.0.0.1'
        if not own: self.llama.stop()
        try:
            self.stages.start(body['session'], body['key'], rows[0]['path'], identity, rows, bind,
                              {'kind': 'moe', 'exe': cfg['engine'], 'engine_args': ds_options(cfg, identity, place=False),
                               'mix': True, 'timeout': max(cfg['timeout'], 1800)}, timeout=3600)
        except llama_stages.StageError as exc: raise Problem(str(exc), 409) from None
        return self.worker_status()

    def worker_stage_stop(self, session):
        try: self.stages.stop(session)
        except llama_stages.StageError as exc: raise Problem(str(exc), 409) from None
        return self.worker_status()

    def profile_info(self, node_id):
        """The model profile of this PC ('' id) or of a registered worker."""
        if not node_id: return self.model_profile()
        with self.guard: node = self.node(node_id)
        return remote(node, 'profile', {}, timeout=30) | {'name': node['name']}

    def profile_target(self, body):
        node_id = body.get('id') or ''
        if 'deepseek' in body:raise Problem('전용 모델 프로필 편집은 제거되었습니다. 프리셋을 사용하십시오.')
        values = {k: body[k] for k in ('models', 'name', 'layout') if k in body}
        if not node_id: return self.save_model_profile(values)
        values.pop('name', None)   # a PC's name is set on that PC
        with self.guard: node = self.node(node_id)
        return remote(node, 'profile/save', values, timeout=30, detail=True) | {'name': node['name']}

    def layout_target(self, body, save=False):
        node_id = body.get('id') or ''
        values = {k: body[k] for k in ('model', 'rows', 'mode') if k in body}
        if not node_id:
            return self.layer_layout(values, save=save)
        with self.guard:
            node = self.node(node_id)
        return remote(node, 'layout/save' if save else 'layout/info', values, timeout=30, detail=True)

    def layout_models_target(self, body):
        node_id = body.get('id') or ''
        pc = body.get('pc') or 'local'
        if not isinstance(pc, str): raise Problem('등록된 PC를 선택하십시오.')
        if not node_id:
            return self.profile_info('' if pc == 'local' else pc)
        with self.guard:
            node = self.node(node_id)
        return remote(node, 'layout/models', {'pc': pc}, timeout=30, detail=True)

    def tuning_info(self, node_id):
        """Memory placement of this PC ('' id) or of a registered worker, with its RAM/VRAM."""
        if not node_id: return {'name': self.saved['name'], 'tuning': self.tuning(), 'memory': host_memory()}
        with self.guard: node = self.node(node_id)
        result = remote(node, 'status')
        if 'tuning' not in result: raise Problem(node['name'] + ': 상대 PC의 연결 관리자가 메모리 배치 원격 설정을 지원하지 않습니다. 코드를 업데이트하십시오.', 502)
        return {'name': node['name'], 'tuning': result['tuning'], 'memory': result.get('memory', {})}

    def monitor(self, force=False, placement_only=False):
        """This PC and every registered worker: RAM/GPU readings, fetched in parallel with a short timeout."""
        with self.guard:
            nodes = copy.deepcopy(self.saved['nodes'])
            if not hasattr(self,'_legacy_monitors'):self._legacy_monitors={}
            registered={n['id'] for n in nodes}
            self._legacy_monitors={k:v for k,v in self._legacy_monitors.items() if k in registered}
        rows = [None] * len(nodes)
        def fetch(i, node):
            def query(route, payload=None):
                try:
                    return remote(node, route, payload, timeout=3)
                except Problem as exc:
                    if not getattr(exc, 'transient', False):
                        raise
                    return remote(node, route, payload, timeout=1.5)
            try:
                with self.guard:legacy=self._legacy_monitors.get(node['id'])
                if legacy and legacy[0]==node.get('url') and time.monotonic()<legacy[1]:
                    r=query('status')
                else:
                    try:r = query('monitor', {'placement_only': True} if placement_only else {'force': True} if force else {})
                    except Problem as exc:
                        if getattr(exc,'worker_http_status',exc.status)!=404:raise
                        with self.guard:self._legacy_monitors[node['id']]=(node.get('url'),time.monotonic()+30)
                        r = query('status')
                    else:
                        with self.guard:self._legacy_monitors.pop(node['id'],None)
                rows[i] = {'id': node['id'], 'name': node['name'], 'online': True, 'memory': r['memory'], 'residency':r.get('residency')} if 'memory' in r else \
                          {'id': node['id'], 'name': node['name'], 'online': True, 'error': '상대 PC의 연결 관리자가 상태 표시를 지원하지 않습니다. 코드를 업데이트하십시오.'}
            except Problem as exc:
                rows[i] = {'id': node['id'], 'name': node['name'], 'online': False, 'error': str(exc)}
        if placement_only:
            runtime_residency.invalidate(self)
        threads = [threading.Thread(target=fetch, args=(i, n), daemon=True) for i, n in enumerate(nodes)]
        for t in threads: t.start()
        for t in threads: t.join(5)
        rows = [r or {'id': n['id'], 'name': n['name'], 'online': False, 'error': '응답 시간 초과'} for r, n in zip(rows, nodes)]
        return {'pcs': [{'id': '', 'name': self.saved['name'], 'online': True, 'memory': host_memory(), 'residency':self.runtime_residency(force=force)}] + rows,
                'pc_exec': self.pc_exec_settings()}

    def front_control(self, front, line, timeout):
        # Live-control-capable engines execute residency/margin commands cleanly at token boundaries
        # even while phase == 'busy' (mid-generation), without contending on front.guard!
        with self.guard:
            active_ok = (self.front is front and self.front_state['phase'] in ('ready', 'busy'))
            use_live = active_ok and getattr(front, 'can_live_control', False)
            if not use_live:
                if self.front is not front or self.front_state['phase'] != 'ready' or not front.guard.acquire(blocking=False):
                    raise Problem('실행 준비가 되지 않았거나 다른 요청을 처리 중입니다.', 409)
        if use_live:
            return front.live_control(line, timeout)
        draining = False
        try:
            return front.command(line, timeout)
        except Problem as exc:
            if exc.status == 504 and front.proc.poll() is None:
                # The request may still finish. Keep exclusive ownership of its
                # reply so a later inference cannot consume it as its own.
                threading.Thread(target=self.finish_front_control, args=(front,), daemon=True).start()
                draining = True
            elif exc.status >= 500 and front.proc.poll() is not None:
                self.stop_front(expected=front)
            raise
        except OSError:
            if front.proc.poll() is not None:
                self.stop_front(expected=front)
            raise
        finally:
            if not draining:
                front.guard.release()

    def finish_front_control(self, front):
        try:
            while front.proc.poll() is None:
                try:
                    front.command_result(10)
                    break
                except Problem as exc:
                    if exc.status != 504:
                        break
            if front.proc.poll() is not None:
                self.stop_front(expected=front)
        finally:
            try:
                runtime_residency.invalidate(self)
            finally:
                front.guard.release()

    @staticmethod
    def _validated_move(body):
        if not isinstance(body, dict):
            raise Problem('잘못된 전문가 이동 요청입니다.')
        layer = body.get('layer')
        experts = body.get('experts')
        target = str(body.get('target') or 'gpu').strip().lower()
        if type(layer) is not int or layer < 0 or layer > 4096:
            raise Problem('유효한 레이어 번호를 입력하십시오.')
        if not isinstance(experts, list) or not experts or len(experts) > 1024 or any(type(x) is not int or x < 0 or x > 100000 for x in experts):
            raise Problem('이동할 전문가 번호 목록이 올바르지 않습니다.')
        if target == 'ssd':
            target = 'file'
        if target not in ('gpu', 'ram', 'file'):
            raise Problem('이동 대상 위치는 gpu(VRAM), ram(RAM), file(SSD)만 지원합니다.')

        return {'layer': layer, 'experts': list(dict.fromkeys(experts)), 'target': target}

    def move_experts(self, body):
        pc = str(body.get('pc') or 'local').strip() or 'local'
        pid = body.get('pid')
        if pid is not None and (type(pid) is not int or pid <= 0):
            raise Problem('잘못된 엔진 PID입니다.')
        batch = 'jobs' in body
        jobs = body.get('jobs') if batch else [body]
        if not isinstance(jobs, list) or not 1 <= len(jobs) <= 512:
            raise Problem('한 번에 최대 512개 레이어를 이동할 수 있습니다.')
        jobs = [self._validated_move(job) for job in jobs]
        front = getattr(getattr(self, 'front', None), 'proc', None)
        if pc != 'local' and (front is None or front.poll() is not None):
            with self.guard:
                node = next((copy.deepcopy(n) for n in self.saved['nodes'] if n['id'] == pc), None)
            if not node:
                raise Problem('등록되지 않은 PC입니다.', 404)
            payload = {'jobs': jobs} if batch else jobs[0]
            return remote(node, 'residency/move-experts', dict(payload, pid=pid),
                          timeout=120 if batch else 40, detail=True)
        # A local stage may be controlled by a sampler on the last PC.
        llama = getattr(self, 'llama', None)
        head = getattr(llama, 'remote_head', None)
        if batch and head and (front is None or front.poll() is not None):
            try:
                return remote(head.node, 'residency/move-experts', {'jobs': jobs}, timeout=120, detail=True)
            finally:
                runtime_residency.invalidate(self)
        done = []
        try:
            for job in jobs:
                try:
                    result = self._move_expert_layer(pc, pid, **job)
                except Problem as exc:
                    if not batch:
                        raise
                    raise Problem(f"{len(done)}/{len(jobs)}개 레이어 완료. 레이어 {job['layer']}에서 중단 · {exc}", exc.status)
                if not batch:
                    return result
                done.append(job['layer'])
            return {'ok': True, 'completed': done}
        finally:
            runtime_residency.invalidate(self)

    def _move_expert_layer(self, pc, pid, layer, experts, target):
        def _relax_slot_limits(limits_map, pc_key, eff_pid):
            if not isinstance(limits_map, dict) or not eff_pid:
                return None
            key = (pc_key, eff_pid, layer)
            cur_limits = limits_map.get(key)
            if not cur_limits or all(v is None for v in cur_limits.values()):
                return None
            new_limits = dict(cur_limits)
            changed = False
            # Count current experts in target tier for this layer so we raise the cap automatically.
            cur_in_target = set()
            try:
                snap = runtime_residency.snapshot(self)
                tier_key = 'gpu_experts' if target == 'gpu' else ('ram_experts' if target == 'ram' else 'file_experts')
                for row in (snap.get('rows') or []):
                    if row.get('part') == 'experts' and row.get('layer') == layer and (row.get('pc') or 'local') == pc_key:
                        cur_in_target = set(row.get(tier_key) or ())
                        break
            except Exception:
                pass
            need_add = sum(1 for e in experts if e not in cur_in_target)
            needed = len(cur_in_target) + max(need_add, len(experts) if not cur_in_target else 0)
            if new_limits.get(target) is not None and new_limits[target] < needed:
                new_limits[target] = needed
                changed = True
            # Also lift demotion-tier cap if it could block swapping out evicted experts.
            for demote_tier in (('ram', 'file') if target == 'gpu' else (('file',) if target == 'ram' else ())):
                if new_limits.get(demote_tier) is not None:
                    new_limits[demote_tier] = None
                    changed = True
            if not changed:
                return None
            try:
                self.layer_slot_limits({'pc': pc_key, 'pid': eff_pid, 'layer': layer, 'limits': new_limits})
                return new_limits
            except Exception:
                return None

        # Path 1: Active DeepSeek cluster front coordinates both local front and remote back layers directly.
        front = getattr(self, 'front', None)
        if front is not None and getattr(front, 'proc', None) is not None and front.proc.poll() is None:
            pc_key = pc or 'local'
            eff_pid = pid if (type(pid) is int and pid > 0) else front.proc.pid
            adjusted = _relax_slot_limits(getattr(front, 'layer_slot_limits', None), pc_key, eff_pid)
            line = 'move-experts {} {} {}'.format(layer, target, ' '.join(str(x) for x in experts))
            res = self.front_control(front, line, 60)
            if isinstance(res, dict) and res.get('event') == 'error':
                raise Problem(str(res.get('error') or '전문가 이동 실패'), 400)
            # Invalidate remote peer residency cache even if UI omitted explicit pc id.
            remote_ids = set()
            if pc and pc != 'local':
                remote_ids.add(pc)
            sess = getattr(self, 'session', None) or {}
            peer_node = sess.get('node')
            if isinstance(peer_node, dict) and peer_node.get('id'):
                remote_ids.add(peer_node['id'])
            for gid in (sess.get('groups') or ()):
                if gid and gid != 'local':
                    remote_ids.add(gid)
            for rid in remote_ids:
                try:
                    with self.guard:
                        node = next((copy.deepcopy(n) for n in self.saved['nodes'] if n['id'] == rid), None)
                    if node:
                        remote(node, 'residency/invalidate', {}, timeout=5)
                except Exception:
                    pass
            out = {'ok': True, 'layer': layer, 'target': target, 'moved': experts}
            if adjusted is not None:
                out['adjusted_limits'] = adjusted
            return out
        llama_obj = getattr(self, 'llama', None)
        backends = [llama_obj, getattr(getattr(self, 'preset_head', None), 'backend', None)]
        chosen = None
        fallback = None
        for b in backends:
            proc = getattr(b, 'proc', None)
            port = getattr(b, 'port', None)
            if proc is not None and proc.poll() is None and port:
                if fallback is None:
                    fallback = b
                if pid is None or proc.pid == pid:
                    chosen = b
                    break
        if chosen is None and fallback is not None:
            stages = getattr(getattr(self, 'stages', None), 'procs', ())
            if not any(p.pid == pid and p.poll() is None for p, _ in stages):
                raise Problem('표시된 추론 엔진이 교체되었습니다. 배치를 새로 확인하십시오.', 409)
            chosen = fallback
        if chosen is None and llama_obj is not None and getattr(llama_obj, 'remote_head', None) is not None:
            rh_node = llama_obj.remote_head.node
            res = remote(rh_node, 'residency/move-experts', {'pid': None, 'layer': layer, 'experts': experts, 'target': target}, timeout=40, detail=True)
            return res
        if chosen is None:
            raise Problem('실시간 전문가 이동을 지원하는 추론 엔진이 실행 중이지 않습니다.', 409)
        adjusted = _relax_slot_limits(getattr(chosen, 'layer_slot_limits', None), pc or 'local', chosen.proc.pid)
        url = f'http://127.0.0.1:{chosen.port}/illama/experts/move'
        payload = json.dumps({'layer': layer, 'experts': experts, 'target': target}).encode('utf-8')
        req = urllib.request.Request(url, data=payload, headers={'Content-Type': 'application/json'}, method='POST')
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode('utf-8', 'replace'))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode('utf-8', 'replace')
            if exc.code == 404:
                raise Problem('실행 중인 illama.exe가 구버전이어서 실시간 전문가 이동을 지원하지 않습니다. 새 illama.exe로 재시작하십시오.', 501)
            try:
                err_obj = json.loads(raw)
                msg = err_obj.get('error', {}).get('message') if isinstance(err_obj.get('error'), dict) else err_obj.get('error')
            except Exception:
                msg = raw
            raise Problem(str(msg or f'전문가 이동 실패 (HTTP {exc.code})'), exc.code)
        except OSError as exc:
            raise Problem(f'엔진 연결 실패: {exc}', 502)
        return data

    def _read_native_activity(self, expected_pid):
        if os.name != 'nt' or not expected_pid:
            return None
        import ctypes, struct
        k32 = ctypes.windll.kernel32
        k32.OpenFileMappingW.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
        k32.OpenFileMappingW.restype = ctypes.c_void_p
        k32.MapViewOfFile.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_size_t]
        k32.MapViewOfFile.restype = ctypes.c_void_p
        k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        FILE_MAP_READ = 0x0004
        h_map = k32.OpenFileMappingW(FILE_MAP_READ | 2, 0, f'Local\\illama_activity_{expected_pid}')
        if not h_map:
            return None
        raw = None
        try:
            hdr_ptr = k32.MapViewOfFile(h_map, FILE_MAP_READ, 0, 0, 32)
            if not hdr_ptr:
                return None
            try:
                hdr = ctypes.string_at(hdr_ptr, 32)
            finally:
                k32.UnmapViewOfFile(hdr_ptr)
            if len(hdr) < 32 or hdr[:4] != b'ILAC':
                return None
            ver, pid_v, nl, nx = struct.unpack_from('<IIII', hdr, 4)
            if ver != 1 or pid_v != expected_pid or nl <= 0 or nx <= 0 or nl > 512 or nx > 16384:
                return None
            count = nl * nx
            freq_off = (32 + count + 3) & ~3
            total_bytes = freq_off + count * 4
            ptr = k32.MapViewOfFile(h_map, FILE_MAP_READ | 2, 0, 0, total_bytes)
            if not ptr:
                return None
            try:
                # Renew this PC's viewer lease only after validating the complete mapping.
                ctypes.c_uint32.from_address(ptr + 28).value = k32.GetTickCount() & 0xffffffff
                raw = ctypes.string_at(ptr, total_bytes)
            finally:
                k32.UnmapViewOfFile(ptr)
        finally:
            k32.CloseHandle(h_map)
        if not raw or len(raw) < freq_off + count * 4:
            return None
        tiers = raw[32:32 + count]
        freqs = struct.unpack_from(f'<{count}I', raw, freq_off)
        layers = []
        for l in range(nl):
            base = l * nx
            layers.append({
                'layer': l,
                'tier': list(tiers[base:base + nx]),
                'freq': list(freqs[base:base + nx]),
            })
        return {
            'ok': True,
            'live': True,
            'source': 'qwen-native',
            'pid': pid_v,
            'n_layers': nl,
            'n_experts': nx,
            'layers': layers,
            'sampled_at': time.time(),
        }

    @staticmethod
    def _merge_expert_activity(pc, samples):
        by_layer, sources = {}, []
        live = False
        def detail(item):
            # A dense layer summary can never replace per-expert counters.
            return len(item.get('tier') or ()), sum(item.get('freq') or ())

        for sample in samples:
            if not isinstance(sample, dict) or not sample.get('layers'):
                continue
            live = live or bool(sample.get('live'))
            if sample.get('source'):
                sources.append(sample['source'])
            for row in sample['layers']:
                layer = row['layer']
                previous = by_layer.get(layer)
                if previous is None or detail(row) > detail(previous):
                    by_layer[layer] = row
        layers = [by_layer[key] for key in sorted(by_layer)]
        return {'ok': True, 'live': live, 'source': '+'.join(dict.fromkeys(sources)) or 'idle', 'pc': pc,
                'n_layers': layers[-1]['layer'] + 1 if layers else 0,
                'n_experts': max((len(row.get('tier') or ()) for row in layers), default=0),
                'layers': layers, 'sampled_at': time.time()}

    @staticmethod
    def _read_stage_activity(pid, row):
        occurrence = str(row.get('id', ''))
        if os.name != 'nt' or not pid or not re.fullmatch(r'[a-zA-Z0-9._-]{1,80}', occurrence):
            return None
        import ctypes
        import struct
        k32 = ctypes.windll.kernel32
        k32.OpenFileMappingW.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
        k32.OpenFileMappingW.restype = ctypes.c_void_p
        k32.MapViewOfFile.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_size_t]
        k32.MapViewOfFile.restype = ctypes.c_void_p
        k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        read_only = 4
        mapping = k32.OpenFileMappingW(read_only | 2, 0, f'Local\\illama_stage_activity_{pid}_{occurrence}')
        if not mapping:
            return None
        try:
            view = k32.MapViewOfFile(mapping, read_only, 0, 0, 32)
            if not view:
                return None
            try:
                magic, version, writer, lo, nl, nx = struct.unpack_from('<4s5I', ctypes.string_at(view, 32))
            finally:
                k32.UnmapViewOfFile(view)
            count = nl * nx
            if (magic != b'ILAS' or version != 1 or writer != pid or
                    lo != row.get('start') or lo + nl != row.get('end') or
                    not 1 <= count <= 256 * 1024 or not 2 <= nx <= 16384):
                return None
            offset = (32 + count + 3) & ~3
            size = offset + count * 4
            view = k32.MapViewOfFile(mapping, read_only | 2, 0, 0, size)
            if not view:
                return None
            try:
                # Renew this PC's viewer lease only after validating the complete mapping.
                ctypes.c_uint32.from_address(view + 28).value = k32.GetTickCount() & 0xffffffff
                for attempt in range(3):
                    if attempt:
                        time.sleep(0.001)
                    sequence = ctypes.c_uint32.from_address(view + 24)
                    before = sequence.value
                    if before == 0 or before & 1:
                        continue
                    raw = ctypes.string_at(view, size)
                    if sequence.value == before:
                        break
                else:
                    return None
            finally:
                k32.UnmapViewOfFile(view)
        finally:
            k32.CloseHandle(mapping)
        tiers = raw[32:32 + count]
        freq = struct.unpack_from(f'<{count}I', raw, offset)
        return [{'layer': lo + i // nx, 'tier': list(tiers[i:i + nx]), 'freq': list(freq[i:i + nx])}
                for i in range(0, count, nx) if tiers[i] != 255]

    def _stage_expert_activity(self, pid, backends=()):
        stages = getattr(self, 'stages', None)
        configured = tuple(getattr(stages, 'rows', {}).values())
        processes = [(p, log, configured) for p, log in tuple(getattr(stages, 'procs', ()))]
        for backend in backends:
            proc = getattr(backend, 'proc', None)
            if proc is not None and '--stage-local-config' in (getattr(backend, 'stage_args', None) or ()):
                rows = getattr(getattr(backend, 'chain', None), 'rows', ())
                processes.append((proc, getattr(backend, 'log', None), [r for r in rows if r.get('pc') == 'local']))
        samples = []
        for process, log, configured in processes:
            if process.poll() is not None or (pid is not None and process.pid != pid):
                continue
            fast = []
            covered = set()
            for row in configured:
                activity = self._read_stage_activity(process.pid, row)
                if activity is not None:
                    fast.extend(activity)
                    covered.update(range(row['start'], row['end']))
            if fast:
                samples.append({'source': 'stage-shared-memory', 'live': True, 'layers': fast})
            if not log or (configured and all(set(range(r['start'], r['end'])) <= covered for r in configured)):
                continue
            rows = {}
            try:
                lines = llama_stages.log_tail(log, 1 << 20).splitlines()
            except OSError:
                continue
            # A single process can host several slices. Take the latest complete
            # report for each layer, rather than only the last report in the log.
            for line in reversed(lines):
                if not line.startswith('ILLAMA_PLACEMENT '):
                    continue
                snapshot = placement_view.latest(line)
                for row in (snapshot or {}).get('rows', ()):
                    if row.get('kind') != 'layers' or row.get('layer', -1) < 0 or row.get('part') not in ('experts', 'expert_cache'):
                        continue
                    layer = row['layer']
                    if layer in rows or layer in covered:
                        continue
                    freq = row.get('recent_freq') or []
                    n_experts = max(len(freq), *(max(row.get(field) or [-1])+1
                        for field in ('gpu_experts', 'ram_experts', 'file_experts')))
                    if n_experts < 2:
                        continue
                    tiers = [2] * n_experts
                    for index in row.get('ram_experts', ()):
                        tiers[index] = 1
                    for index in row.get('gpu_experts', ()):
                        tiers[index] = 0
                    rows[layer] = {'layer': layer, 'tier': tiers, 'freq': list(freq) + [0] * (n_experts - len(freq))}
            if rows:
                samples.append({'source': 'stage-telemetry', 'live': True, 'layers': list(rows.values())})
        return samples

    def expert_activity(self, body=None):
        body = body or {}
        pc = body.get('pc')
        pid = body.get('pid')
        if pid is not None and (type(pid) is not int or pid <= 0):
            pid = None
        if pc == 'all':
            with self.guard:
                nodes = [copy.deepcopy(n) for n in self.saved['nodes']]
            samples = [self.expert_activity({'pc': 'local'})]
            for node in nodes:
                try:
                    samples.append(remote(node, 'residency/expert-activity', {'pid': None}, timeout=1.2))
                except Exception:
                    pass
            return self._merge_expert_activity('all', samples)
        if pc and pc != 'local':
            with self.guard:
                node = next((copy.deepcopy(n) for n in self.saved['nodes'] if n['id'] == pc), None)
            if not node:
                return {'ok': True, 'live': False, 'source': 'offline', 'layers': [], 'sampled_at': time.time()}
            try:
                res = remote(node, 'residency/expert-activity', {'pid': pid}, timeout=1.5)
                if isinstance(res, dict):
                    res['pc'] = pc
                    res.setdefault('sampled_at', time.time())
                    return res
            except Exception:
                pass
            return {'ok': True, 'live': False, 'source': 'fallback', 'pc': pc, 'layers': [], 'sampled_at': time.time()}
        llama_obj = getattr(self, 'llama', None)
        backends = [llama_obj, getattr(getattr(self, 'preset_head', None), 'backend', None)]
        samples = self._stage_expert_activity(pid, backends)
        # 1) Check running native backend (pure-RAM named shared memory — zero disk writes).
        for b in backends:
            native = getattr(b, 'native', None)
            nproc = getattr(native, 'proc', None)
            if nproc is not None and nproc.poll() is None:
                if pid is None or nproc.pid == pid:
                    snap = self._read_native_activity(nproc.pid)
                    if snap:
                        samples.append(snap)
        # 2) Check running HTTP llama-server backend.
        chosen = None
        for b in backends:
            proc = getattr(b, 'proc', None)
            port = getattr(b, 'port', None)
            if proc is not None and proc.poll() is None and port:
                if pid is None or proc.pid == pid:
                    chosen = b
                    break
        if chosen is None:
            return self._merge_expert_activity(pc or 'local', samples)
        url = f'http://127.0.0.1:{chosen.port}/illama/experts/activity'
        req = urllib.request.Request(url, method='GET')
        try:
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                data = json.loads(resp.read().decode('utf-8', 'replace'))
            if isinstance(data, dict):
                data['pc'] = pc or 'local'
                data['pid'] = chosen.proc.pid
                data['sampled_at'] = time.time()
                if samples:
                    return self._merge_expert_activity(pc or 'local', [*samples, data])
                return data
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and not samples:
                return {'ok': True, 'live': False, 'source': 'legacy-engine', 'pc': pc or 'local', 'pid': chosen.proc.pid, 'layers': [], 'sampled_at': time.time()}
        except Exception:
            pass
        if samples:
            return self._merge_expert_activity(pc or 'local', samples)
        return {'ok': True, 'live': False, 'source': 'fallback', 'pc': pc or 'local', 'layers': [], 'sampled_at': time.time()}

    def rank_order(self, body):
        layer = body.get('layer')
        all_layers = (layer is None or layer == -1)
        if not all_layers and (type(layer) is not int or layer < 0 or layer > 4096):
            raise Problem('유효한 레이어 번호를 입력하십시오.')
        pc = body.get('pc')
        pid = body.get('pid')
        if pid is not None and (type(pid) is not int or pid <= 0):
            raise Problem('유효한 엔진 프로세스 번호가 필요합니다.')
        if pc == 'all':
            merged = {}
            sources = []
            loc = self.rank_order({'pc': 'local', 'layer': -1})
            for k, v in (loc.get('orders') or {}).items():
                merged[str(k)] = v
            if loc.get('source'):
                sources.append(loc['source'])
            with self.guard:
                nodes = [copy.deepcopy(n) for n in self.saved['nodes']]
            for node in nodes:
                try:
                    r = remote(node, 'residency/rank-order', {'layer': -1, 'pid': None}, timeout=5, detail=True)
                except Exception:
                    r = None
                if isinstance(r, dict):
                    for k, v in (r.get('orders') or {}).items():
                        if str(k) not in merged and v:
                            merged[str(k)] = v
                    if r.get('source'):
                        sources.append(r['source'])
            return {'orders': merged, 'source': ' + '.join(dict.fromkeys(sources))}
        if pc and pc != 'local':
            with self.guard:
                node = copy.deepcopy(self.node(pc))
            return remote(node, 'residency/rank-order', {'layer': -1 if all_layers else layer, 'pid': pid}, timeout=5, detail=True)

        empty = {'orders': {}, 'source': ''} if all_layers else {'order': [], 'source': ''}
        with self.guard:
            owned = [x for x in runtime_residency.descriptors(self) if x['role'] != 'vision']
            if pid is not None:
                owned = [x for x in owned if x['pid'] == pid]
            if len(owned) != 1:
                return empty
            process = owned[0]['process']
            args = process.args if isinstance(process.args, (list, tuple)) else []
            rows = runtime_residency.rows_from_file(runtime_residency.flag(args, '--rows', '--stage-local-config'))
            if all_layers:
                rank_paths = []
                for r in rows:
                    rp = r.get('rank_path')
                    if rp:
                        rank_paths.append((r['start'], r['end'], rp))
                if not rank_paths:
                    rp = runtime_residency.flag(args, '--ranked', '--expert-rank', '--expert-profile')
                    if not rp:
                        for backend in (getattr(self, 'llama', None), getattr(getattr(self, 'preset_head', None), 'backend', None)):
                            if getattr(backend, 'proc', None) is process:
                                rp = (backend.model or {}).get('expert_rank_path')
                                break
                    if rp:
                        rank_paths.append((0, 4096, rp))
                if not rank_paths:
                    return empty
                orders = {}
                sources = []
                for lo, hi, rp in rank_paths:
                    try:
                        info = expert_ranks.inspect(layout.asset(rp))
                    except (OSError, ValueError):
                        continue
                    if info.get('label'):
                        sources.append(info['label'])
                    for l_idx, e_idx in info['pairs']:
                        if lo <= l_idx < hi:
                            orders.setdefault(str(l_idx), []).append(e_idx)
                return {'orders': orders, 'source': ' + '.join(dict.fromkeys(sources))}
            row = next((r for r in rows if r['start'] <= layer < r['end']), None)
            if row is not None:
                rank_path = row.get('rank_path')
            else:
                rank_path = runtime_residency.flag(args, '--ranked', '--expert-rank', '--expert-profile')
                if not rank_path:
                    for backend in (getattr(self, 'llama', None), getattr(getattr(self, 'preset_head', None), 'backend', None)):
                        if getattr(backend, 'proc', None) is process:
                            rank_path = (backend.model or {}).get('expert_rank_path')
                            break
        if not rank_path:
            return empty
        try:
            info = expert_ranks.inspect(layout.asset(rank_path))
        except (OSError, ValueError):
            return empty
        return {'order': [e for l, e in info['pairs'] if l == layer], 'source': info['label']}

    def lru_policy(self, body):
        with self.guard:
            cur = dict(self.saved.get('lru_policy') or {'win': 4, 'min_miss': 2, 'cpu_first': True})
            cur.setdefault('cpu_first', True)
        if 'win' not in body and 'min_miss' not in body and 'cpu_first' not in body:
            return cur
        win = body.get('win', cur.get('win', 4))
        min_miss = body.get('min_miss', cur.get('min_miss', 2))
        cpu_first = bool(body.get('cpu_first', cur.get('cpu_first', True)))
        if type(win) is not int or not 1 <= win <= 4096:
            raise Problem('토큰 창(n)은 1~4096 사이 정수여야 합니다.')
        if type(min_miss) is not int or not 1 <= min_miss <= 16:
            raise Problem('Miss 횟수(m)는 1~16 사이 정수여야 합니다.')
        front = getattr(self, 'front', None)
        applied = False
        if front is not None and getattr(front, 'proc', None) is not None and front.proc.poll() is None:
            res = self.front_control(front, f'set-lru-policy {win} {min_miss} {1 if cpu_first else 0}', 15)
            if isinstance(res, dict) and res.get('event') == 'error':
                raise Problem(str(res.get('error') or '스왑 기준 적용 실패'), 400)
            applied = True
        with self.guard:
            self.saved['lru_policy'] = {'win': win, 'min_miss': min_miss, 'cpu_first': cpu_first}
            self.persist()
        return {'win': win, 'min_miss': min_miss, 'cpu_first': cpu_first, 'applied_live': applied}

    def layer_slot_limits(self, body):
        pc, pid, layer = body.get('pc') or 'local', body.get('pid'), body.get('layer')
        if not isinstance(pc, str) or type(pid) is not int or pid <= 0 or type(layer) is not int or not 0 <= layer <= 4096:
            raise Problem('유효한 PC, 엔진 및 레이어를 선택하십시오.')
        key = (pc, pid, layer)
        empty = {'gpu': None, 'ram': None, 'file': None}
        front = self.front
        available = bool(front and front.proc.poll() is None and getattr(front, 'can_layer_slot_limits', False))
        session = getattr(self, 'session', None) or {}
        peer = (session.get('node') or {}).get('id')
        front_supported = available and (front.proc.pid == pid if pc == 'local' else
                                         pc == peer or pc in session.get('groups', ()))
        # Helper to read auto-calculated default slots for this layer from residency snapshot
        def _defaults_for(cache_map):
            d = cache_map.get(key) if isinstance(cache_map, dict) else None
            if d is None:
                try:
                    snap = runtime_residency.snapshot(self)
                    for row in (snap.get('rows') or []):
                        if row.get('part') == 'experts' and row.get('layer') == layer and (row.get('pc') or 'local') == pc:
                            if row.get('pid') in (None, pid):
                                d = {
                                    'gpu': len(row.get('gpu_experts') or ()),
                                    'ram': len(row.get('ram_experts') or ()),
                                    'file': len(row.get('file_experts') or ()),
                                }
                                if isinstance(cache_map, dict):
                                    cache_map[key] = d
                                break
                except Exception:
                    d = None
            return d

        if front_supported:
            defaults = _defaults_for(getattr(front, 'layer_slot_defaults', None))
            if 'limits' not in body:
                return {'supported': True,
                        'limits': front.layer_slot_limits.get(key, empty),
                        'defaults': defaults}
            limits = body['limits']
            if not isinstance(limits, dict) or set(limits) != set(empty) or any(
                    cap is not None and (type(cap) is not int or not 0 <= cap <= 10000) for cap in limits.values()):
                raise Problem('슬롯 상한은 비워 두거나 0 이상의 정수로 입력하십시오.')
            if not front.slot_limit_guard.acquire(blocking=False):
                raise Problem('다른 슬롯 상한을 적용 중입니다.', 409)
            try:
                args = ' '.join(str(-1 if limits[tier] is None else limits[tier]) for tier in empty)
                self.front_control(front, f'set-layer-slot-limits {layer} {args}', 20)
                if limits == empty:
                    front.layer_slot_limits.pop(key, None)
                else:
                    front.layer_slot_limits[key] = limits.copy()
            finally:
                front.slot_limit_guard.release()
            runtime_residency.invalidate(self)
            if pc != 'local':
                try:
                    remote(self.node(pc), 'residency/invalidate', {}, timeout=2)
                except Problem:
                    pass
            return {'supported': True, 'limits': limits, 'defaults': defaults}

        # Path 2: Forward to remote PC worker (or remote head holding the stage chain)
        if pc != 'local':
            with self.guard:
                node = next((copy.deepcopy(n) for n in self.saved['nodes'] if n['id'] == pc), None)
            if node:
                fwd = {'pid': pid, 'layer': layer}
                if 'limits' in body:
                    fwd['limits'] = body['limits']
                try:
                    res = remote(node, 'residency/slot-limits', fwd, timeout=30)
                    if 'limits' in body:
                        runtime_residency.invalidate(self)
                    return res
                except Problem:
                    pass

        # Path 3: Local llama / preset_head HTTP backend (or its remote_head holding the stage chain)
        llama_obj = getattr(self, 'llama', None)
        if llama_obj is not None and getattr(llama_obj, 'remote_head', None) is not None and pc == 'local':
            rh_node = llama_obj.remote_head.node
            fwd = {'pid': pid, 'layer': layer}
            if 'limits' in body:
                fwd['limits'] = body['limits']
            try:
                res = remote(rh_node, 'residency/slot-limits', fwd, timeout=30)
                if 'limits' in body:
                    runtime_residency.invalidate(self)
                return res
            except Problem:
                pass

        backends = [llama_obj, getattr(getattr(self, 'preset_head', None), 'backend', None)]
        chosen = None
        for b in backends:
            proc = getattr(b, 'proc', None)
            port = getattr(b, 'port', None)
            if proc is not None and proc.poll() is None and port:
                chosen = b
                break
        if chosen is None:
            if 'limits' not in body:
                return {'supported': False, 'limits': empty, 'defaults': None}
            raise Problem('이 기능을 지원하는 illama 스테이지 엔진이 필요합니다.', 409)

        if not hasattr(chosen, 'layer_slot_limits'):
            chosen.layer_slot_limits = {}
        if not hasattr(chosen, 'layer_slot_defaults'):
            chosen.layer_slot_defaults = {}
        defaults = _defaults_for(chosen.layer_slot_defaults)
        if 'limits' not in body:
            return {'supported': True, 'limits': chosen.layer_slot_limits.get(key, empty), 'defaults': defaults}
        limits = body['limits']
        if not isinstance(limits, dict) or set(limits) != set(empty) or any(
                cap is not None and (type(cap) is not int or not 0 <= cap <= 10000) for cap in limits.values()):
            raise Problem('슬롯 상한은 비워 두거나 0 이상의 정수로 입력하십시오.')
        vals = [-1 if limits[tier] is None else int(limits[tier]) for tier in ('gpu', 'ram', 'file')]
        url = f'http://127.0.0.1:{chosen.port}/illama/experts/move'
        payload = json.dumps({'layer': layer, 'experts': vals, 'target': 'slot-limits'}).encode('utf-8')
        req = urllib.request.Request(url, data=payload, headers={'Content-Type': 'application/json'}, method='POST')
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode('utf-8', 'replace'))
        except urllib.error.HTTPError as err:
            raw = err.read().decode('utf-8', 'replace')
            try:
                msg = (json.loads(raw).get('error') or {}).get('message') or raw
            except Exception:
                msg = raw
            raise Problem(str(msg or f'HTTP {err.code}'), 400)
        except Exception as err:
            raise Problem(f'슬롯 상한 적용 실패: {err}', 502)
        if not data.get('ok'):
            raise Problem(str((data.get('error') or {}).get('message') or '슬롯 상한 적용 실패'), 400)
        if limits == empty:
            chosen.layer_slot_limits.pop(key, None)
        else:
            chosen.layer_slot_limits[key] = limits.copy()
        runtime_residency.invalidate(self)
        return {'supported': True, 'limits': limits, 'defaults': defaults}

    def move_component(self, body):
        """Manually move non-expert weights, common weights, Engram, or draft/MTP model between VRAM and RAM."""
        if not isinstance(body, dict):
            raise Problem('잘못된 요청입니다.')
        pc = body.get('pc') or ''
        if pc and pc != 'local':
            with self.guard:
                node = next((copy.deepcopy(n) for n in self.saved['nodes'] if n['id'] == pc), None)
            if not node:
                raise Problem('등록되지 않은 PC입니다.', 404)
            fwd = {k: v for k, v in body.items() if k != 'pc'}
            res = remote(node, 'residency/move-component', fwd, timeout=70, detail=True)
            runtime_residency.invalidate(self)
            return res
        sampler = getattr(getattr(self, 'preset_head', None), 'backend', None)
        sampler_model = getattr(sampler, 'model', None) or {}
        model_id = body.get('model') or sampler_model.get('id') or self._active_model_id()
        if not model_id:
            raise Problem('현재 로드된 모델이 없습니다.', 409)
        model_id = engines.canonical_model_id(model_id)
        cur = copy.deepcopy(self.local_model_settings(model_id))
        cp = copy.deepcopy(cur.get('component-placement') or {})
        if 'target' not in body:
            return {'ok': True, 'model': model_id, 'component_placement': cp}
        comp = str(body.get('component') or '').strip().lower()
        if comp not in ('non_expert', 'engram', 'draft', 'common'):
            raise Problem('이동 대상 항목은 non_expert, common, engram, draft 중 하나여야 합니다.')
        target = str(body.get('target') or '').strip().lower()
        if target in ('vram', 'cuda'):
            target = 'gpu'
        elif target in ('cpu',):
            target = 'ram'
        elif target in ('default', 'reset', 'clear', ''):
            target = 'auto'
        if target not in ('gpu', 'ram', 'auto'):
            raise Problem('대상 위치는 gpu(VRAM), ram(RAM), auto(기본값) 중 하나여야 합니다.')
        layer = body.get('layer')
        if comp == 'non_expert':
            ne = dict(cp.get('non_expert') or {})
            if layer is None or (type(layer) is int and layer < 0):
                if target == 'auto':
                    ne.clear()
                else:
                    ne = {'all': target}
            else:
                if type(layer) is not int or not 0 <= layer <= 4096:
                    raise Problem('유효한 레이어 번호를 입력하십시오.')
                if target == 'auto':
                    ne.pop(str(layer), None)
                else:
                    ne[str(layer)] = target
            if ne:
                cp['non_expert'] = ne
            else:
                cp.pop('non_expert', None)
        else:
            if target == 'auto':
                cp.pop(comp, None)
            else:
                cp[comp] = target
        if cp:
            cur['component-placement'] = cp
        else:
            cur.pop('component-placement', None)
        # Try live in-place tensor migration on the running illama server without unloading/reloading.
        live_moved = False
        moved_tensors = 0
        chosen = None
        llama_obj = getattr(self, 'llama', None)
        for b in (llama_obj, getattr(getattr(self, 'preset_head', None), 'backend', None)):
            proc = getattr(b, 'proc', None)
            port = getattr(b, 'port', None)
            if proc is not None and proc.poll() is None and port:
                if body.get('pid') is not None and proc.pid != body['pid']:
                    continue
                chosen = b
                break
        if body.get('pid') is not None and chosen is None and target != 'auto':
            raise Problem('선택한 엔진에서 실시간 가중치 이동을 지원하지 않거나 PID가 변경되었습니다.', 409)
        if chosen is not None and target in ('gpu', 'ram'):
            url = f'http://127.0.0.1:{chosen.port}/illama/tensors/move'
            payload = json.dumps({
                'component': comp,
                'layer': layer if (type(layer) is int and layer >= 0) else -1,
                'target': target,
            }).encode('utf-8')
            req = urllib.request.Request(url, data=payload, headers={'Content-Type': 'application/json'}, method='POST')
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    mv = json.loads(resp.read().decode('utf-8', 'replace'))
                    moved_tensors = int(mv.get('moved_tensors', 0))
                    live_moved = bool(mv.get('live_moved')) and moved_tensors > 0
            except urllib.error.HTTPError as exc:
                raw = exc.read().decode('utf-8', 'replace')
                if exc.code != 404:
                    try:
                        err_obj = json.loads(raw)
                        msg = err_obj.get('error', {}).get('message') if isinstance(err_obj.get('error'), dict) else err_obj.get('error')
                    except Exception:
                        msg = raw
                    raise Problem(str(msg or f'텐서 실시간 이동 실패 (HTTP {exc.code})'), exc.code)
            except OSError as exc:
                raise Problem(f'엔진 연결 실패: {exc}', 502)
        res = self.application_model_settings({'model': model_id, 'settings': cur, 'defer_reload': True})
        runtime_residency.invalidate(self)
        return {
            'ok': True,
            'model': model_id,
            'component': comp,
            'layer': layer,
            'target': target,
            'component_placement': cp,
            'live_moved': live_moved,
            'moved_tensors': moved_tensors,
            'reload': False,
            'reload_pending': not live_moved,
        }

    def _active_model_id(self):
        st = self.llama.status() if getattr(self, 'llama', None) else {}
        if st.get('model'):
            return st['model']
        api_obj = getattr(self, 'api', None)
        sel = getattr(api_obj, 'selected', None) if api_obj is not None else None
        if sel:
            return sel
        front = getattr(self, 'front', None)
        if front is not None and getattr(front, 'proc', None) is not None and front.proc.poll() is None:
            return app_api.MODEL_ID
        return None

    def pc_exec_options(self, pc='local', kind='llama'):
        values = dict(self.saved.get('pc_exec_defaults', {}).get(pc, {}))
        if kind != 'moe':
            if values.get('threads', 0) > 256:  # older profiles allowed DS41-only thread counts
                values.pop('threads')
            if 'vram-margin-gib' in values:
                values['vram-margin'] = True
        return values

    def pc_profile(self, role):
        return {**copy.deepcopy(self.saved['profiles'][role]), **self.pc_exec_options(kind='moe')}

    def execution_rows(self, rows, settings, kind):
        defaults = {}
        for pc in {row['pc'] for row in rows}:
            values = self.pc_exec_options(pc, kind)
            if kind != 'moe':
                values = {k: v for k, v in values.items() if k in ('threads', 'ram-margin-gib')}
            defaults[pc] = values
        return preset_settings.apply(rows, settings, kind, pc_defaults=defaults)

    def _separate_legacy_pc_profile(self):
        # The old PC form wrote each override into BOTH role profiles. Recover
        # shipped defaults where that exact footprint exists. Keep role-specific
        # values that differ from the old override.
        if self.saved.get('pc_exec_separate_profiles'):
            return
        old = self.saved.get('pc_exec_defaults', {}).get('local', {})
        profiles = self.saved['profiles']
        for key, value in old.items():
            if key not in PC_EXEC_KEYS or not all(profiles[r].get(key) == value for r in ('front', 'back')):
                continue
            for role, file in (('front', '5090-front.json'), ('back', '5070ti-back.json')):
                template = json.loads((self.profile_dir / file).read_text(encoding='utf-8-sig'))
                if key in template:
                    profiles[role][key] = template[key]
                elif key == 'threads':
                    continue
                else:
                    profiles[role].pop(key, None)
        self.saved['pc_exec_separate_profiles'] = True

    def pc_exec_settings(self, body=None):
        """PC-wide overrides apply on the next model load. An empty value resets to defaults."""
        if body is not None and 'pc' in body and 'values' in body:
            pc_id = str(body.get('pc') or 'local')
            raw = body.get('values')
            if not isinstance(raw, dict) or set(raw) - set(PC_EXEC_KEYS):
                raise Problem('실행 설정 형식이 올바르지 않습니다.')
            cleaned = {}
            for key, value in raw.items():
                if value is None or value == '':
                    continue
                if key == 'threads':
                    if type(value) is not int or not 1 <= value <= 256:
                        raise Problem('CPU 스레드는 1~256 사이 정수여야 합니다.')
                elif type(value) not in (int, float) or not 0.1 <= value <= 256:
                    raise Problem(f'{key} 값은 0.1~256 GiB 사이여야 합니다.')
                cleaned[key] = value

            if pc_id != 'local':
                with self.guard:
                    node = copy.deepcopy(self.node(pc_id))
                remote(node, 'pc-exec-settings', {'values': cleaned}, timeout=5, detail=True)

            with self.guard:
                if pc_id == 'local':
                    self._separate_legacy_pc_profile()
                defaults = self.saved.setdefault('pc_exec_defaults', {})
                if cleaned:
                    defaults[pc_id] = cleaned
                else:
                    defaults.pop(pc_id, None)
                self.persist()
            live_applied = False
            live_error = ''
            front = getattr(self, 'front', None)
            if (front is not None and getattr(front, 'proc', None) is not None and front.proc.poll() is None
                    and ('ram-margin-gib' in cleaned or 'vram-margin-gib' in cleaned)):
                target_layer = 0 if pc_id == 'local' else None
                try:
                    snap = runtime_residency.snapshot(self)
                    for row in (snap.get('rows') or []):
                        if row.get('part') == 'experts' and (row.get('pc') or 'local') == pc_id and row.get('layer') is not None:
                            target_layer = int(row['layer'])
                            break
                except Exception:
                    pass
                if target_layer is not None:
                    ram_mib = int(round(cleaned['ram-margin-gib'] * 1024)) if 'ram-margin-gib' in cleaned else -1
                    vram_mib = int(round(cleaned['vram-margin-gib'] * 1024)) if 'vram-margin-gib' in cleaned else -1
                    try:
                        self.front_control(front, f'set-margins {target_layer} {ram_mib} {vram_mib}', 30)
                        runtime_residency.invalidate(self)
                        live_applied = True
                    except Exception as exc:
                        live_error = str(exc)
            return {'saved': True, 'pc': pc_id, 'values': cleaned, 'remote_synced': pc_id != 'local',
                    'live_applied': live_applied, 'live_error': live_error, 'reload': False}

        with self.guard:
            pc_map = copy.deepcopy(self.saved.get('pc_exec_defaults', {}))
            active = self._active_model_id()
            presets = self.saved.get('chimera_presets', {})
            model_name = (presets.get(active) or {}).get('name') or active or ''
        return {'model': active, 'model_name': model_name, 'pc_settings': pc_map}

    def worker_save_rank(self, body):
        import base64
        filename = str(body.get('filename') or '').strip()
        pairs_b64 = str(body.get('pairs_b64') or '')
        if not filename or not re.fullmatch(r'[A-Za-z0-9._-]{1,120}\.bin', filename):
            raise Problem('랭크 파일 이름이 올바르지 않습니다.')
        try:
            raw = base64.b64decode(pairs_b64.encode('ascii'), validate=True)
        except Exception:
            raise Problem('랭크 데이터 인코딩이 올바르지 않습니다.')
        if not raw or len(raw) % 8 != 0 or len(raw) > expert_ranks.MAX_BYTES:
            raise Problem('랭크 데이터 크기가 올바르지 않습니다.')
        out_dir = expert_ranks.folder()
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / filename
        with expert_ranks.LOCK:
            with tempfile.TemporaryDirectory(prefix='.incoming-', dir=out_dir) as staging:
                candidate = Path(staging) / filename
                candidate.write_bytes(raw)
                expert_ranks.inspect(candidate, 'pairs-i32')
                candidate.replace(out_path)
            info = expert_ranks.inspect(out_path, 'pairs-i32')
        return {'id': info['id'], 'path': info['path'], 'label': info['label'], 'ranked': info['ranked']}

    def save_residency_preset(self, body):
        """Capture current live placement (including manual VRAM/RAM/SSD expert moves) as a new preset."""
        import base64, struct
        name = str(body.get('name') or '').strip()
        if not 1 <= len(name) <= 100:
            raise Problem('프리셋 이름을 1~100자로 입력하십시오.')
        active_model = self._active_model_id()
        if not active_model:
            raise Problem('현재 실행 중인 모델이 없습니다. 모델을 적재한 뒤 저장하십시오.', 409)
        with self.guard:
            presets = self.saved.get('chimera_presets', {})
            recipe = copy.deepcopy(presets.get(active_model))
            base_model = recipe['base_model'] if recipe else active_model
            if recipe:
                rows = copy.deepcopy(preset_modules.rows_with_modules(recipe['rows'], recipe.get('components')))
            else:
                saved_rows = copy.deepcopy(self.saved.get('layer_layouts', {}).get(base_model))
                if saved_rows:
                    rows = saved_rows
                else:
                    entry = self.catalog.get(base_model)
                    if not entry:
                        raise Problem('현재 실행 중인 모델의 카탈로그 정보를 찾을 수 없습니다.', 404)
                    head = self.catalog.header(Path(entry['path'])) or {}
                    n_layers = (head.get('ds_layers') if entry.get('engine') == 'moe' else head.get('layers')) or 1
                    rows = [{'pc': 'local', 'start': 0, 'end': int(n_layers), 'memory': 'gpu', 'gpu': 0}]
            nodes_by_id = {n['id']: copy.deepcopy(n) for n in self.saved['nodes']}
            prev_local_settings = copy.deepcopy(self.saved.get('local_models', {}).get(active_model, {}))

        mon = self.monitor()
        slug = re.sub(r'[^A-Za-z0-9_-]+', '-', name).strip('-')[:40] or 'preset'
        stamp = time.strftime('%Y%m%d-%H%M%S')
        rank_ids_by_pc = {}
        total_experts_captured = 0

        for pc_info in mon.get('pcs', []):
            pc_key = pc_info.get('id') or 'local'
            res = pc_info.get('residency') or {}
            # Collect per-layer (gpu_experts, ram_experts, n_expert) across processes on this PC
            layer_tiers = {}
            for proc in res.get('processes', []):
                placement = proc.get('placement')
                if isinstance(placement, dict):
                    placement = placement.get('rows')
                if not isinstance(placement, list):
                    continue
                for item in placement:
                    if not isinstance(item, dict) or item.get('kind') != 'layers':
                        continue
                    l_idx = item.get('layer')
                    if type(l_idx) is not int or l_idx < 0:
                        continue
                    v_ids = [int(x) for x in (item.get('gpu_experts') or []) if isinstance(x, int)]
                    r_ids = [int(x) for x in (item.get('ram_experts') or []) if isinstance(x, int)]
                    n_exp = int(item.get('n_expert') or 0)
                    if not v_ids and not r_ids and not n_exp:
                        continue
                    cur = layer_tiers.setdefault(l_idx, {'vram': [], 'ram': [], 'n_expert': 0})
                    for x in v_ids:
                        if x not in cur['vram']:
                            cur['vram'].append(x)
                    for x in r_ids:
                        if x not in cur['ram'] and x not in cur['vram']:
                            cur['ram'].append(x)
                    if n_exp > cur['n_expert']:
                        cur['n_expert'] = n_exp
            if not layer_tiers:
                continue
            # Build pairs ordered: VRAM first (all layers), then RAM (all layers), then SSD/file (all layers)
            vram_pairs, ram_pairs, ssd_pairs = [], [], []
            for l_idx in sorted(layer_tiers.keys()):
                info = layer_tiers[l_idx]
                v_set = set(info['vram'])
                r_set = set(info['ram']) - v_set
                n_exp = max(info['n_expert'], max(v_set | r_set, default=-1) + 1)
                for e in info['vram']:
                    vram_pairs.append((l_idx, e))
                for e in info['ram']:
                    if e not in v_set:
                        ram_pairs.append((l_idx, e))
                for e in range(n_exp):
                    if e not in v_set and e not in r_set:
                        ssd_pairs.append((l_idx, e))
            pairs = vram_pairs + ram_pairs + ssd_pairs
            if not pairs:
                continue
            total_experts_captured += len(pairs)
            raw = b''.join(struct.pack('<ii', l_idx, e_idx) for l_idx, e_idx in pairs)
            pc_tag = 'local' if pc_key == 'local' else re.sub(r'[^A-Za-z0-9_-]+', '', pc_key)[:16]
            filename = f'placement-{slug}-{pc_tag}-{stamp}.bin'
            if pc_key == 'local':
                saved_rank = self.worker_save_rank({'filename': filename, 'pairs_b64': base64.b64encode(raw).decode('ascii')})
                rank_ids_by_pc[pc_key] = saved_rank['id']
            else:
                node = nodes_by_id.get(pc_key)
                if not node:
                    raise Problem('배치를 저장할 PC가 등록되어 있지 않습니다.', 409)
                saved_rank = remote(node, 'residency/save-rank',
                                    {'filename': filename, 'pairs_b64': base64.b64encode(raw).decode('ascii')},
                                    timeout=30, detail=True)
                rank_ids_by_pc[pc_key] = saved_rank['id']

        # Attach captured rank_ids to each PC's rows in the new preset
        for r in rows:
            pc_key = r.get('pc') or 'local'
            if pc_key in rank_ids_by_pc:
                r['expert_rank'] = rank_ids_by_pc[pc_key]

        saved_res = self.save_chimera_preset({'name': name, 'model': base_model, 'rows': rows})
        new_id = saved_res['preset']['id']
        if prev_local_settings:
            with self.guard:
                self.saved.setdefault('local_models', {})[new_id] = prev_local_settings
                self.persist()
        return {'preset': saved_res['preset'], 'profile': saved_res['profile'],
                'rank_pcs': list(rank_ids_by_pc.keys()), 'experts_captured': total_experts_captured}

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
        if cfg.get('draft-keep') and not Path(cfg['draft-keep']).is_file(): missing.append('draft-keep')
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
            key = ''  # Worker connections no longer require a pairing key.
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
                 'keyless': True, 'key': self.saved['worker']['key']}
            if w['port'] == w['engine_port']: raise Problem('관리 포트와 연산 포트는 달라야 합니다.')
            self.saved.update(name=name.strip(), profiles=profiles, worker=w); self.persist()
        return {'saved': True}

    def start_worker(self):
        with self.guard:
            if self.worker_server: return {'started': True}
            self.saved['worker_autostart'] = True
            w = self.saved['worker']
            if not w['allow'] or not w['advertise']: raise Problem('허용 중앙 IP와 이 PC의 접속 IP를 입력하십시오.')
            if self.control_server:
                self.worker_server = self.control_server
            else:
                self.worker_server = make_server(self, w['bind'], w['port'], worker=True)
                threading.Thread(target=self.worker_server.serve_forever, daemon=True).start()
        self.persist()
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
            return {'name': self.saved['name'], 'url': f"http://{w['advertise']}:{w['port']}", 'key': ''}

    def stop_worker(self, persist=True):
        self.preset_head.stop()
        self.peer_vision.close()
        if self.stages.active(): raise Problem('레이어 실행을 종료한 뒤 작업기를 끄십시오.', 409)
        with self.guard: own_back = bool(self.session and self.session['role'] == 'back')
        if not own_back: self.stop_back()  # a back stage this PC drives belongs to its own session
        if self.front_state.get('remote'): self.stop_front()
        with self.guard:
            server, self.worker_server = self.worker_server, None
            if persist:
                self.saved['worker_autostart'] = False
                self.persist()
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
            if self.stages.active() or state['phase'] in ACTIVE or self.front_state['phase'] in ACTIVE or (self.back_job and self.back_job.is_alive()):
                if body.get('session') == state.get('session'): return self.worker_status()
                raise Problem('이 PC에서 다른 실행이 진행 중입니다.', 409)
            for k in ('session', 'key', 'model_id'):
                if not isinstance(body.get(k), str) or not re.fullmatch(r'[A-Za-z0-9_-]{32,128}', body[k]): raise Problem('잘못된 세션 정보입니다.')
            cfg = adopt_shared(self.pc_profile('back'), body)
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
                        self.back = Native(cfg, digest, body['key'], 'back', w['bind'], w['engine_port'], self.data, lru_policy=self.saved.get('lru_policy'))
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
        """Prefer the running model's embedded tokenizer; legacy folders remain optional."""
        if self.tokenizer is None:
            source = getattr(self.front, 'tokenizer_source', None)
            if not source:
                recipe = self.saved.get('chimera_presets', {}).get((self.session or {}).get('layout'), {})
                rows = recipe.get('rows', [])
                ident = (rows[0].get('model') or recipe.get('base_model')) if rows else None
                entry = self.catalog.get(ident) if ident else None
                source = entry.get('path') if entry else self.saved['profiles']['front'].get('model')
            if source and Path(source).is_file():
                self.tokenizer = app_api.load_tokenizer(source)
            else:
                folder = self.saved['profiles']['front'].get('tokenizer')
                if not folder or not Path(folder).is_dir():
                    raise Problem('선택한 DeepSeek GGUF의 토크나이저 정보를 읽을 수 없습니다. 실행할 모델 파일 경로를 확인하십시오.')
                self.tokenizer = app_api.load_tokenizer(folder)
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

    def run_front(self, cfg, digest, key, host, port, cancel, layers=None, target=None, prepare_peers=None):
        def launch():
            with self.guard:
                if cancel.is_set(): return None
                self.front_state.update(phase='loading')
                if self.front: self.front.close()
                self.front = Native(cfg, digest, key, 'front', host, port, self.data, layers=layers, target=target, lru_policy=self.saved.get('lru_policy'))
                return self.front

        proc = launch()
        if proc is None: return
        slow_peers = False
        if prepare_peers is not None:
            # Native loads the local weights in its own process while the workers load theirs.
            started = time.monotonic()
            prepare_peers()
            if cancel.is_set(): return
            slow_peers = time.monotonic() - started >= cfg['timeout']
        try:
            ready = proc.event(cfg['timeout'])
        except Problem as exc:
            # An unusually slow worker may have outlasted the native initial connect deadline.
            # Only retry a failed first connection, now that the listeners have acknowledged startup.
            endpoint = f'{host}:{port}' + (f'#{target}' if target is not None else '')
            if not slow_peers or f'stage: next stage {endpoint} did not answer' not in str(exc).splitlines(): raise
            proc = launch()
            if proc is None: return
            ready = proc.event(cfg['timeout'])
        if ready['event'] != 'ready': raise Problem('앞쪽 엔진 준비 응답이 올바르지 않습니다.')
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

    def run_profile(self, role, settings=None, row_draft=False):
        """this PC's DeepSeek profile with the model's run settings (the chat's model settings, as for every model):
        the speculation and its draft size, which the other PCs' stages take from here"""
        cfg = self.pc_profile(role)
        if settings is None: settings = self.saved.get('local_models', {}).get(app_api.MODEL_ID, {})
        for key in ('context','batch','batch-auto','threads','kv-cache','prefill-async','prefill-mode'):
            if key in settings:cfg[key]=settings[key]
        if 'context' in settings:cfg['capacity']=settings['context']
        if getattr(self,'_vision_mode',False):cfg['vision']=True
        cfg['span']=min(cfg['span'],cfg['batch'])
        cfg['speculation'] = speculation_of(settings)
        if 'draft-max' in settings: cfg['draft-max'] = settings['draft-max']
        cfg=model_modules.ds_profile(self.catalog,cfg,settings)
        if not row_draft and cfg['speculation'] in ('dspark','hybrid') and not cfg.get('draft-sidecar'):
            # The modules live beside this checkpoint (possibly its adjacent compact part).
            # Do not change lookup/off or guess between multiple sidecars.
            parent = Path(layout.asset(cfg['model'])).parent
            candidates = sorted({p.resolve() for folder in (parent, *[p for p in parent.parent.iterdir() if p.is_dir()])
                                 for p in folder.glob('*.gguf') if 'dspark' in p.name.casefold() and 'draft' in p.name.casefold()})
            if len(candidates) != 1: raise Problem('DSpark sidecar를 하나로 확인할 수 없습니다. 해당 모델 폴더의 sidecar 경로를 확인하십시오.')
            cfg['draft-sidecar'] = str(candidates[0])
        context=getattr(self,'_api_context_override',None)
        if context is not None:cfg.update(context=context,capacity=context)
        return validate_profile(cfg)

    def drive_front(self, node, session, cancel):
        attempted = False
        try:
            cfg = self.run_profile('front')
            status = ensure_remote_worker(node)
            if status['id'] == self.saved['id']: raise Problem('다른 PC의 작업기를 선택하십시오.')
            if cfg.get('vision'):
                peer=remote(node,'profile',{},timeout=30,detail=True)
                if peer.get('capabilities',{}).get('vision_embeddings')!=1:raise Problem('상대 PC의 이미지 입력 지원을 업데이트하십시오.')
            digest = self.digest(cfg)
            if cancel.is_set(): return
            key = secrets.token_urlsafe(40)
            attempted = True
            remote(node, 'start', {'session': session['id'], 'key': key, 'model_id': digest, 'shared': shared(cfg),
                                   'draft-max': cfg.get('draft-max', 5)})
            deadline = time.monotonic() + 3600  # remote hash may read a large model once
            def wait_for_peer(phases):
                while not cancel.is_set():
                    peer = remote(node, 'status')
                    runtime = peer['runtime']
                    if runtime.get('session') != session['id']: raise Problem('원격 세션이 변경되었습니다.')
                    if runtime['phase'] == 'failed': raise Problem(runtime['error'])
                    if runtime['phase'] in phases: return peer
                    if time.monotonic() > deadline: raise Problem('원격 모델 준비 시간이 초과되었습니다.')
                    cancel.wait(.5)
                return None

            # With the common stage runner, front retries connect_next() until the remote listener is up,
            # so launch local weight loading IMMEDIATELY in parallel with remote preparing/loading instead of waiting.
            if cfg.get('stage-runner', True):
                self.run_front(cfg, digest, key, urlsplit(node['url']).hostname, status['engine_port'], cancel,
                               prepare_peers=(lambda: wait_for_peer(('listening',))))
            else:
                peer = wait_for_peer(('listening',))
                if peer is None: return
                self.run_front(cfg, digest, key, urlsplit(node['url']).hostname, peer['engine_port'], cancel)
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

    def start_layout(self, preset_id):
        """a DeepSeek layout (a chimera preset of DeepSeek files) on its PCs"""
        with self.guard:
            failed = self.session and self.front_state['phase'] == 'failed'
        if failed: self.stop_front()
        with self.guard:
            recipe = self.saved.get('chimera_presets', {}).get(preset_id)
            if not recipe: raise Problem('실행할 프리셋이 없습니다.', 404)
            if self.active() or self.stages.active() or (self.front_job and self.front_job.is_alive()): raise Problem('이미 실행 또는 준비 중입니다.', 409)
            if self.session: raise Problem('이전 실행을 종료한 뒤 다시 시작하십시오.', 409)
            self.front_cancel = threading.Event(); cancel = self.front_cancel
            self.front_state = {'phase': 'preparing', 'error': '', 'role': 'front', 'layout': preset_id}
            session = {'id': uuid.uuid4().hex, 'node': None, 'role': 'front', 'layout': preset_id, 'groups': []}
            self.session = session
            self.front_job = threading.Thread(target=self.drive_layout, args=(copy.deepcopy(recipe), session, cancel), daemon=True)
            self.front_job.start()
        return {'started': True}

    def layout_session(self):
        """the preset the running DeepSeek session runs (None: the two-PC run)"""
        with self.guard: return (self.session or {}).get('layout')

    def stop_layout_peer(self, pc, session_id):
        try:
            if pc == 'local': self.stages.stop(session_id)
            else: remote(self.node(pc), 'stage/stop', {'session': session_id}, timeout=60)
        except Exception: pass

    def stop_groups(self, session):
        with self.guard:
            groups = session.get('groups', [])
            session['groups'] = []
        for pc in reversed(groups): self.stop_layout_peer(pc, session['id'])

    def start_layout_peers(self, peers, session, cancel):
        failed = threading.Event()

        def start(pc, node, body):
            with self.guard:
                if cancel.is_set() or failed.is_set(): return
                session['groups'].append(pc)
            try:
                remote(node, 'stage/start', body, timeout=3600, detail=True)
            finally:
                # A stop can reach the worker before an in-flight start. Reconcile with the same session ID.
                if cancel.is_set() or failed.is_set(): self.stop_layout_peer(pc, session['id'])

        if len(peers) == 1:
            # The local engine already loads in its own process.
            start(*peers[0])
            return
        with ThreadPoolExecutor(max_workers=len(peers)) as workers:
            starts = [workers.submit(start, *peer) for peer in peers]
            try:
                for future in as_completed(starts): future.result()
            except Exception:
                failed.set()
                with self.guard:
                    if cancel is self.front_cancel and self.front:
                        self.front.close()
                        self.front = None
                self.stop_groups(session)
                raise

    def drive_layout(self, recipe, session, cancel):
        try:
            rows = local_execution.coalesce([dict(r, model=r.get('model') or recipe['base_model']) for r in recipe['rows']])
            if rows[0]['pc'] != 'local':
                raise Problem('DeepSeek 레이어 배치의 첫 구간은 이 PC여야 합니다 (명령을 처리하고 토크나이저와 API가 있는 PC).')
            settings = self.local_model_settings(recipe['id']) if 'id' in recipe else {}
            rows=local_execution.coalesce(self.execution_rows([dict(r,model=r.get('model') or recipe['base_model']) for r in preset_modules.rows_with_modules(recipe['rows'],recipe.get('components'))],settings,'moe'))
            cfg = self.run_profile('front', settings, row_draft='draft_model' in rows[-1])
            if rows[-1]['pc']=='local' or rows[-1].get('draft_model')=='none':cfg=ds_draft(self.catalog,cfg,rows[-1])
            elif 'draft_model' in rows[-1]:cfg['draft-sidecar']=''
            first = self.catalog.get(rows[0]['model'])
            if not first or first.get('engine') != 'moe': raise Problem('이 PC에 첫 구간의 DeepSeek 모델이 없습니다: ' + rows[0]['model'])
            cfg['model'] = first['path']
            cfg=expert_ranks.ds_config(cfg,rows[0].get('expert_rank'),cfg['model'],rows[0]['start'],rows[0]['end'])
            cfg['engram']=preset_resources.resolve_engram(rows[0],'moe',cfg.get('engram',[]))
            if preset_resources.expert_enabled(rows[0],self.catalog.header(Path(first['path'])) or {}) is False:cfg.update({'slots-gib':0,'vram-phase':False})
            cfg = dict(cfg, device=rows[0].get('gpu') or 0) if rows[0]['memory'] == 'gpu' else dict(cfg, cpu=True)
            digest = self.digest(cfg)
            union=local_execution.bundle(rows,lambda ident:self.catalog.get(ident)['path'],self.catalog.header,self.data/'model-references')
            if union:
                cfg['ranked']=cfg.get('ranked') or (ranked_beside(cfg['model']) if not cfg.get('_rank_disabled') else None) or ''
                cfg['model']=union['path'];rows=[dict(rows[0],start=union['lo'],end=union['hi'])]
            # Encoder-only prefill currently requires a stage boundary directly
            # after the final KV source. Arbitrary legal layer cuts use the full
            # prefill instead; this is a per-run choice, not a saved-setting edit.
            if len(rows)>1 and cfg.get('enc-skip',True):
                meta=llama_stages.gguf_meta(cfg['model'],{'deepseek41.kv_source_layer_ids'},read_arrays=True)
                sources=meta.get('deepseek41.kv_source_layer_ids',[])
                if not sources or any(row['start']<max(sources)+1<row['end'] for row in rows):
                    cfg=dict(cfg,**{'enc-skip':False})
            if cancel.is_set(): return
            key = secrets.token_urlsafe(40)
            w = self.saved['worker']
            alone = all(r['pc'] == 'local' for r in rows)
            nodes = {n['id']: n for n in self.saved['nodes']}
            def address_of(pc):
                if alone: return '127.0.0.1'
                if pc != 'local': return urlsplit(nodes[pc]['url']).hostname
                own = w.get('advertise') or w.get('bind')
                if not own or own == '0.0.0.0': raise Problem('레이어를 나눠 실행하려면 이 PC의 작업기 주소(Tailscale)를 설정하십시오.')
                return own
            ports = {}
            for r in rows[1:]:
                if r['pc'] in ports: continue
                if r['pc'] == 'local': ports['local'] = w['engine_port']
                else:
                    if r['pc'] not in nodes: raise Problem('레이어 배치의 PC가 등록되어 있지 않습니다.')
                    ports[r['pc']] = ensure_remote_worker(nodes[r['pc']])['engine_port']
            later = []
            for i, r in enumerate(rows):
                if i == 0: continue
                nxt = rows[i + 1] if i + 1 < len(rows) else None
                later.append(preset_resources.checked(r) | {'id': i, 'start': r['start'], 'end': r['end'], 'memory': r['memory'], 'gpu': r.get('gpu') or 0,
                              'port': ports[r['pc']], 'model': r['model'], 'pc': r['pc'],
                              'next': f"{address_of(nxt['pc'])}:{ports[nxt['pc']]}#{i + 1}" if nxt else None})
            groups = {}
            for r in later: groups.setdefault(r['pc'], []).append(r)
            own=groups.pop('local',[])
            if own:
                cfg['_local_bind']=address_of('local');cfg['_local_port']=ports['local']
                first_row=dict(rows[0],id=0,port=ports['local'],next=f"{address_of(rows[1]['pc'])}:{ports[rows[1]['pc']]}#1")
                selected=[first_row]+own
                for row in selected:
                    entry=self.catalog.get(row['model']);row['path']=entry['path'];row['args']=preset_resources.quote_args(ds_row_options(cfg,entry['path'],row,self.catalog))
                ref=self.data/'stages'/('coordinator-'+session['id']+'.rows');ref.parent.mkdir(parents=True,exist_ok=True)
                ref.write_text(llama_stages.stage_rows(cfg['model'],selected,'moe'),encoding='utf-8');cfg['_local_rows']=str(ref)
            peers = []
            for pc, group in groups.items():
                if cancel.is_set(): return
                body = {'session': session['id'], 'key': key, 'kind': 'moe', 'identity': digest, 'shared': shared(cfg),
                        'draft-max': cfg.get('draft-max', 5), 'rows': [{k: v for k, v in r.items() if k != 'pc'} for r in group]}
                required = []
                if any(r.get('execution_settings') for r in group): required.append(('preset_settings', '프리셋 설정'))
                if cfg.get('vision'): required.append(('vision_embeddings', '이미지 입력'))
                if any(any(k in r for k in ('structure','expert_placement','engram','expert_rank')) for r in group):
                    required.append(('preset_resources', 'MoE/Engram 프리셋'))
                if any(r.get('expert_rank') not in (None,'','auto') for r in group):
                    required.append(('expert_rank_modules', '전문가 랭크'))
                if required:
                    capabilities = remote(nodes[pc], 'profile', {}, timeout=30, detail=True).get('capabilities', {})
                    for feature, name in required:
                        if capabilities.get(feature) != 1: raise Problem(f'해당 PC의 {name} 지원을 업데이트하십시오: {pc}')
                peers.append((pc, nodes[pc], body))
            target = 1 if later else None
            host = address_of(rows[1]['pc']) if later else None
            front_cfg={**cfg,**rows[0].get('execution_settings',{})}
            self.run_front(front_cfg, digest, key, host, ports.get(rows[1]['pc']) if later else None, cancel,
                           layers=(rows[0]['start'], rows[0]['end']), target=target,
                           prepare_peers=(lambda: self.start_layout_peers(peers, session, cancel)) if peers else None)
        except Exception as exc:
            with self.guard:
                if not cancel.is_set():
                    self.front_state.update(phase='failed', error=str(exc))
                    if self.front: self.front.close()
        finally:
            self.stop_groups(session)
            with self.guard:
                if cancel.is_set() and cancel is self.front_cancel:
                    self.front_state = {'phase': 'idle', 'error': ''}

    def drive_back(self, node, session, cancel):
        # This PC keeps its back layers; the selected PC hosts the front stage and tokenizer,
        # and its native front connects to this PC's engine port.
        attempted = False
        try:
            cfg = self.run_profile('back')
            status = ensure_remote_worker(node)
            if status['id'] == self.saved['id']: raise Problem('다른 PC의 작업기를 선택하십시오.')
            front = status.get('front')
            if not isinstance(front, dict): raise Problem('선택한 PC의 illama를 앞쪽 원격 실행을 지원하는 버전으로 업데이트하십시오.')
            if front['missing']: raise Problem('선택한 PC에서 설정할 앞쪽 경로: ' + ', '.join(front['missing']))
            digest = self.digest(cfg)
            key = secrets.token_urlsafe(40)
            w = self.saved['worker']
            with self.guard:
                if cancel.is_set(): return
                self.front_state.update(phase='loading')
                if self.back: self.back.close()
                self.back_state = {'phase': 'loading', 'error': '', 'session': session['id']}
                self.back = proc = Native(cfg, digest, key, 'back', w['bind'], w['engine_port'], self.data, lru_policy=self.saved.get('lru_policy'))
            if cfg.get('stage-runner', True):
                # Start remote front loading immediately in parallel with local back weight loading;
                # front's stage runner retries connect_next() until back opens its listener.
                attempted = True
                remote(node, 'front/start', {'session': session['id'], 'key': key, 'model_id': digest,
                                             'shared': shared(cfg), 'draft-max': cfg.get('draft-max', 5), 'port': w['engine_port']})
            deadline = time.monotonic() + max(cfg['timeout'], 1800)
            while not proc.listening.wait(.1):
                if cancel.is_set(): return
                if proc.proc.poll() is not None: raise Problem(proc.error())
                if time.monotonic() > deadline: raise Problem('뒤쪽 엔진 시작 시간이 초과되었습니다.')
            with self.guard:
                if cancel.is_set(): return
                self.back_state.update(phase='listening')
            if not attempted:
                attempted = True
                remote(node, 'front/start', {'session': session['id'], 'key': key, 'model_id': digest,
                                             'shared': shared(cfg), 'draft-max': cfg.get('draft-max', 5), 'port': w['engine_port']})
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
            cfg = adopt_shared(self.pc_profile('front'), body)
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
            illama_vision.close_all_resident()
            self.front_cancel.set()
            if self.front: self.front.close(); self.front = None
            session, self.session = self.session, None
            if session and session.get('layout'): threading.Thread(target=self.stop_groups, args=(session,), daemon=True).start()
            if session and session['role'] == 'back':
                if self.back: self.back.close(); self.back = None
                self.back_state = {'phase': 'idle', 'error': ''}
            pending = self.front_job and self.front_job.is_alive()
            self.front_state = {'phase': 'stopping' if pending else 'idle', 'error': ''}; self.tokenizer = None
        warning = ''
        if session and session.get('node'):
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
            stops = body.get('stop') or []
            if not isinstance(stops, list) or len(stops) > 4 or any(not isinstance(s, str) or not s for s in stops):
                raise Problem('유효한 중지 문자열 목록이 필요합니다.')
            slot = body.get('reasoning_slot')
            if slot is not None and (not isinstance(slot, str) or not reasoning_cache.SLOT.fullmatch(slot)):
                raise Problem('잘못된 사고 저장 위치입니다.')
            import live_input
            proc.decode_paused, proc.pause_changed = False, threading.Event()
            proc.decode_limit = live_input.rate(body.get('illama_tps_limit', 0))
            proc.live_job = live_input.key(body.get('illama_live_id'))
            proc.live_open, proc.live_pending = False, None
            disk = bool(slot and getattr(proc, 'reasoning_prefix_dir', None))
            stop_detector = ContentStopDetector(self.front_tokenizer(), stops,
                thinking=body.get('stop_thinking') is True, keep_special=body.get('stop_keep_special') is True) if stops or disk or proc.live_job else None
            tokens = body.get('tokens')
            if not isinstance(tokens, list) or not tokens or any(type(t) is not int or t < 0 for t in tokens):
                raise Problem('유효한 입력 토큰 목록이 필요합니다.')
            replay_from = body.get('reasoning_replay_from', len(tokens))
            if type(replay_from) is not int or not 1 <= replay_from <= len(tokens):
                raise Problem('저장된 사고의 시작 위치가 잘못되었습니다.')
            if stop_detector and replay_from < len(tokens):
                stop_detector.seen = stop_detector.saw_reasoning = True
            if len(tokens) + n > proc.limit:
                raise Problem('입력과 출력이 현재 문맥 한도를 초과합니다.')
            # The previous request's tokens (its prompt and everything generated) are still in the KV: a request
            # that starts with exactly them computes only the new tokens.  Anything else starts over.
            image_key=body.get('image_key')
            if getattr(proc,'image_key',None)!=image_key:proc.history=[]
            proc.image_key=image_key
            mapped=body.get('image_mapping')
            if mapped:
                if not isinstance(mapped,dict) or set(mapped)!={'name','bytes'} or not re.fullmatch(r'illama-vision-[a-f0-9]{32}',str(mapped.get('name'))) or type(mapped.get('bytes')) is not int or not 24<=mapped['bytes']<=256*1024*1024:raise Problem('Invalid image memory mapping.')
                proc.command('image '+mapped['name']+' '+str(mapped['bytes']),cfg['timeout'])
            elif getattr(proc,'vision_active',False):proc.command('image none',cfg['timeout'])
            proc.vision_active=bool(mapped)
            if body.get('_ram_cache'):
                import deepseek_ram
                body['_ram_receipt']=deepseek_ram.prepare(proc,cfg,body,tokens)
            kept = len(proc.history) if proc.position == len(proc.history) and tokens[:len(proc.history)] == proc.history else 0
            restore_event = None
            reference = body.get('reasoning_kv')
            if (disk and kept < len(tokens) and replay_from < len(tokens)
                    and reasoning_cache.matches(reference, slot, tokens, image_key)):
                sent = True
                original_limit = proc.limit
                started = time.monotonic()
                try:
                    proc.command('load-prefix ' + reference, cfg['timeout'])
                except Problem as exc:
                    if exc.status != 400:
                        raise
                    restore_event = {'event':'reasoning_cache', 'action':'restore', 'state':'replay', 'reason':str(exc)}
                else:
                    if proc.position == len(tokens):
                        proc.history = list(tokens)
                        kept = len(tokens)
                        restore_event = {'event':'reasoning_cache', 'action':'restore', 'state':'restored', 'tokens':kept,
                                         'ms':(time.monotonic()-started)*1000}
                    else:
                        proc.command('reset', cfg['timeout'])
                        proc.history, kept = [], 0
                    if proc.limit != original_limit:
                        proc.command('context ' + str(original_limit), cfg['timeout'])
            new = tokens[kept:]
            commands = [
                ('append ' if kept else 'prompt ') + str(len(new)) + ' ' + ' '.join(map(str, new)),
                'generate ' + str(n),
            ]
            actual_kept = kept if restore_event and restore_event['state'] == 'restored' else (body.get('_ram_receipt') or {}).get('restored_tokens',kept)
            history, proc.history = list(tokens), []   # unknown until this request completes
            node = session['node'] if session else None
            timing = CommandTiming(command_phases(commands), proc.position, self.saved['name'], node['name'] if node else '',
                                   lambda: remote(node, 'status').get('back_stage') if node else None)
            disconnected = False
            # A content stop is a normal completion: drain this block, retain its
            # acknowledged KV, and still deliver the final progress/done events.
            stop_requested = False
            def event(e):
                nonlocal disconnected, stop_requested
                if e['event'] == 'token' and type(e.get('id')) is int:
                    history.append(e['id'])
                    if not e.get('forced') and stop_detector is not None and not stop_requested and (stops or not stop_detector.has_content):
                        stop_requested = stop_detector.feed(e['id'])
                if e['event'] == 'done' and (t := timing.done(e)): e = dict(e, timing=t)
                if not disconnected:
                    try: emit(e)
                    except (BrokenPipeError, ConnectionResetError):
                        # A cancelled consumer is not an engine failure. Drain the
                        # current native command before reusing either stage's KV.
                        disconnected = True
            try:
                sent = True
                if restore_event:
                    event(restore_event)
                if actual_kept:
                    event({'event':'cache','cached_tokens':actual_kept})
                # Emit initial prefill progress and stream chunked prefill progress for large text prompts.
                total_prompt_tokens = len(tokens)
                chunk_size = 2048
                prompt_count = max(0, replay_from - kept)
                ds_settings = self.saved.get('model_settings', {}).get(app_api.MODEL_ID, {})
                pmode = ds_settings.get('prefill-mode') if ds_settings.get('prefill-mode') in ('async-chunk', 'sync-chunk', 'layer-rotate') else ('sync-chunk' if ds_settings.get('prefill-async') is False else 'async-chunk')
                prefill_async = (pmode == 'async-chunk')
                if prompt_count < len(new) or (not prefill_async and not mapped and len(new) > chunk_size):
                    prefill_ms = 0.0
                    prefill_stage_ms = 0.0
                    processed_new = 0
                    last_prefill_done = None
                    last_report = time.monotonic()
                    event({'event': 'progress', 'command': 'prompt', 'processed_tokens': 0,
                           'total_tokens': total_prompt_tokens, 'cached_tokens': actual_kept, 'ms': 0.0})
                    offset = 0
                    while offset < len(new) and not disconnected:
                        # Use the original prefill boundary. Tokens the model already generated must
                        # go through single-token decode again if their KV was lost.
                        count = min(prompt_count - offset, prompt_count if mapped else chunk_size) if offset < prompt_count else 1
                        piece = new[offset:offset + count]
                        cmd_verb = 'append ' if (kept or offset > 0) else 'prompt '
                        chunk_cmd = cmd_verb + str(len(piece)) + ' ' + ' '.join(map(str, piece))
                        is_last_chunk = (offset + len(piece) >= len(new))
                        def prefill_chunk_event(e, _piece_len=len(piece), _is_last=is_last_chunk):
                            nonlocal prefill_ms, prefill_stage_ms, processed_new, last_prefill_done, last_report
                            if e.get('event') == 'done':
                                prefill_ms += float(e.get('ms') or 0.0)
                                prefill_stage_ms += float(e.get('stage_ms') or 0.0)
                                processed_new += _piece_len
                                last_prefill_done = dict(e, ms=prefill_ms, stage_ms=prefill_stage_ms, processed_tokens=processed_new)
                                if not _is_last and (_piece_len > 1 or time.monotonic() - last_report >= .5):
                                    last_report = time.monotonic()
                                    event({'event': 'progress', 'command': 'prompt',
                                           'processed_tokens': processed_new,
                                           'total_tokens': total_prompt_tokens,
                                           'cached_tokens': actual_kept,
                                           'ms': prefill_ms, 'stage_ms': prefill_stage_ms})
                            else:
                                event(e)
                        proc.command(chunk_cmd, cfg['timeout'], prefill_chunk_event)
                        offset += count
                    if last_prefill_done is not None:
                        event(last_prefill_done)
                elif new:
                    event({'event': 'progress', 'command': 'prompt', 'processed_tokens': 0,
                           'total_tokens': total_prompt_tokens, 'cached_tokens': actual_kept, 'ms': 0.0})
                    proc.command(commands[0], cfg['timeout'], event)
                else:
                    # The last token's logits and both stages' KV are current. No empty native append.
                    event({'event': 'done', 'position': proc.position, 'processed_tokens': 0, 'ms': 0.0, 'stage_ms': 0.0})
                if mapped:
                    proc.command('release-image',cfg['timeout'])
                    proc.vision_active=False
                    self.vision_trace('prefill_embeddings_released',{'image_key':image_key})
                if not disconnected:
                    # Bounded commands let cancellation stop generation without
                    # terminating the native processes. Eight retains speculation
                    # (draft-max <= 5); only the current block is drained on stop.
                    total = {'ms': 0.0, 'stage_ms': 0.0}
                    last = None
                    generated = 0
                    # Direct/native callers may not have used the chat adapter to load a tokenizer.
                    eos = getattr(self.front_tokenizer(), 'eos_token_id', None)
                    def decode_event(e):
                        nonlocal last
                        if e['event'] == 'done':
                            last = e
                            for key in total: total[key] += e.get(key, 0.0)
                        else: event(e)
                    last_decode = time.monotonic()
                    while generated < n and not disconnected and not stop_requested:
                        if proc.decode_paused:
                            # Keep the local or relayed socket cancellable without advancing KV.
                            event({'event':'decode_paused'})
                            proc.pause_changed.wait(.5)
                            proc.pause_changed.clear()
                            last_decode = time.monotonic()
                            continue
                        if proc.live_job:
                            with self.guard:
                                proc.live_open = stop_detector.thinking
                                pending, proc.live_pending = proc.live_pending, None
                            if pending:
                                pending, force_id, wire = pending
                            if pending and proc.live_open and proc.position + len(pending) + 1 < proc.limit:
                                proc.command('append ' + str(len(pending)) + ' ' + ' '.join(map(str, pending)), cfg['timeout'])
                                for token in pending:
                                    event({'event':'token','id':token,'injected':True,'forced':bool(force_id)})
                                if force_id:
                                    event({'event':'forced_thought','id':force_id,'text':wire,'done':True})
                        before = proc.position
                        paced_at = time.monotonic() if proc.decode_limit else None
                        while proc.decode_limit:
                            left = 1 / proc.decode_limit - (time.monotonic() - last_decode)
                            if left <= 0: break
                            time.sleep(min(.01, left))
                        last_decode = time.monotonic()
                        if paced_at is not None: total['ms'] += (last_decode - paced_at) * 1000
                        block = 1 if proc.decode_limit else min(8, n - generated)
                        proc.command('generate ' + str(block), cfg['timeout'], decode_event)
                        advanced = proc.position - before
                        if advanced <= 0: raise Problem('Generation did not advance.', 502)
                        generated += advanced
                        event({'event':'progress','command':'generate','generated':generated,
                               'ms':total['ms'],'stage_ms':total['stage_ms']})
                        if history and history[-1] == eos: break
                    if last is not None: event(dict(last, **total))
                # Even a cancelled request leaves fully acknowledged native state.
                # Record all drained tokens, never just the visible partial text.
                if proc.position == len(history): proc.history = history
                if (disk and not disconnected and not stop_requested and proc.history and generated == n
                        and history[-1] != eos and stop_detector.saw_reasoning and not stop_detector.has_content):
                    name = reasoning_cache.new_name(slot, history, image_key)
                    started = time.monotonic()
                    try:
                        proc.command('save-prefix ' + name, cfg['timeout'])
                    except Problem as exc:
                        if exc.status != 400:
                            raise
                        event({'event':'reasoning_cache', 'action':'save', 'state':'unavailable', 'reason':str(exc)})
                    else:
                        event({'event':'reasoning_cache', 'action':'save', 'state':'saved', 'name':name,
                               'tokens':len(history), 'ms':(time.monotonic()-started)*1000})
                        reasoning_cache.tidy(proc.reasoning_prefix_dir)
            finally:
                if timing.results:
                    with self.guard: self.front_state['timings'] = self.front_state.get('timings', {}) | timing.results
        except Exception:
            if sent: self.stop_front(expected=proc)  # never reuse uncertain KV/partly completed commands
            raise
        finally:
            with self.guard:
                proc.live_job, proc.live_open, proc.live_pending = '', False, None
                if self.front is proc and self.front_state['phase'] == 'busy': self.front_state.update(phase='ready')
            proc.guard.release()

    def release_for_local(self):
        """Before a single-PC model loads: the DeepSeek session gives the GPU back (both PCs' engines stop)."""
        if self.preset_head.alive():raise RuntimeError('이 PC는 분산 프리셋의 출력 구간을 실행 중입니다.')
        if self.stages.active():
            raise RuntimeError('이 PC는 다른 실행의 레이어를 처리 중입니다. 해당 실행을 종료한 뒤 모델을 적재하십시오.')
        if self.front_state['phase'] not in ('idle', 'failed') or self.back_state['phase'] not in ('idle', 'failed'):
            self.api.unload()

    def close(self):
        runtime_residency.stop(self)
        self.preset_head.stop()
        self.peer_vision.close()
        self.llama.stop()
        self.stages.stop()
        self.stop_front(); self.stop_worker(persist=False)
        self.stop_control(persist=False)
        self.lockfile.close()


def make_server(app, host, port, worker=False, api_only=False):
    """worker: the network worker endpoint.  Otherwise the loopback manager, which also serves the application API
    (app_api.API_PATHS: no CSRF token, but loopback Host only and no browser Origin); api_only: just that API."""
    class Handler(BaseHTTPRequestHandler):
        disable_nagle_algorithm = True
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
                max_payload=256*1024*1024 if worker and self.path in ('/worker/preset-head/request','/worker/preset-vision/encode') else 16*1024*1024
                if self.headers.get('Transfer-Encoding') or not 0 < size <= max_payload: raise Problem('요청 크기를 확인하십시오.', 413)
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
                    if self.path == '/worker/monitor':
                        if (body or {}).get('placement_only'):
                            runtime_residency.invalidate(app)
                        result = app.worker_status(detailed=True, force_residency=bool((body or {}).get('force')))
                    elif self.path == '/worker/start': result = app.start_back(body)
                    elif self.path == '/worker/stop': result = app.stop_back(body.get('session', ''))
                    elif self.path == '/worker/front/start': result = app.host_front(body)
                    elif self.path == '/worker/front/stop': result = app.release_front(body.get('session', ''))
                    elif self.path in ('/worker/front/input','/worker/front/force','/worker/front/rate','/worker/front/pause'):
                        import live_input
                        if not app.front_state.get('remote') or body.get('session') != app.front_state.get('session'):
                            raise Problem('다른 세션입니다.',409)
                        live_input.deepseek_owner(app, body.get('job'), body.get('text'), body.get('force_id'), body.get('limit'), body.get('paused'))
                        result={'service':'illama-worker','protocol':VERSION}
                    elif self.path == '/worker/front/command': return stream(lambda emit: app.remote_command(body, emit))
                    elif self.path == '/worker/tune': app.tune(body); result = app.worker_status()
                    elif self.path == '/worker/pc-exec-settings':
                        result = {'service': 'illama-worker', 'protocol': VERSION,
                                  **app.pc_exec_settings({'pc': 'local', 'values': body.get('values')})}
                    elif self.path == '/worker/profile': result = app.model_profile()
                    elif self.path=='/worker/preset-vision/encode':
                        if not app.api.lock.acquire(blocking=False):raise Problem('작업기에서 다른 요청을 처리하고 있습니다.',409)
                        try:result={'service':'illama-worker','protocol':VERSION,'artifacts':illama_vision.worker_encode(app,body)}
                        finally:app.api.lock.release()
                    elif self.path=='/worker/preset-vision/stop':
                        import preset_sampler
                        with app.api.lock:
                            if preset_sampler.session_id(body)==app.peer_vision_session:
                                app.peer_vision.close()
                                app.peer_vision_session=None
                        result={'service':'illama-worker','protocol':VERSION}
                    elif self.path.startswith('/worker/preset-head/'):
                        import preset_sampler
                        role=self.path.rsplit('/',1)[1]
                        result={'service':'illama-worker','protocol':VERSION}
                        if role=='check':
                            entry=app.preset_head.preflight(body)
                            result['rollback']=engines.draft_max(entry,{})+1
                        elif role=='start':
                            if not app.api.lock.acquire(blocking=False):raise Problem('이 작업기에서 다른 요청을 처리하고 있습니다.',409)
                            try:result.update(app.preset_head.start(body))
                            finally:app.api.lock.release()
                        elif role=='stop':app.preset_head.stop(preset_sampler.session_id(body))
                        elif role in ('input','force','rate','pause'):
                            import live_input
                            backend,_=app.preset_head.upstream(dict(body, request={}))
                            live_input.local_backend(backend,body.get('job'),body.get('text'),body.get('force_id'),body.get('limit'),body.get('paused'))
                        elif role=='cache':
                            path=body.get('path')
                            value=preset_sampler.cache_request(path,body.get('request'))
                            if not app.api.lock.acquire(blocking=False):raise Problem('이 작업기에서 추론 중입니다.',409)
                            try:
                                backend,request=app.preset_head.upstream(dict(body,request=value))
                                with backend.cache_control(path,request) as upstream:
                                    raw=upstream.read(16*1024*1024+1)
                                    if len(raw)>16*1024*1024:raise Problem('캐시 제어 응답이 너무 큽니다.',502)
                                    self.reply(upstream.status,json.loads(raw));return
                            finally:app.api.lock.release()
                        elif role=='request':
                            backend,request=app.preset_head.upstream(body)
                            with _active_sampler_request(app.preset_head), illama_vision.restore_wire_images(request,body.get('images',[])) as forwarded:
                                with backend.request('/v1/chat/completions',forwarded) as upstream:
                                    self.send_response(upstream.status)
                                    self.send_header('Content-Type',upstream.headers.get('Content-Type','application/json'))
                                    self.send_header('Connection','close')
                                    self.end_headers()
                                    while True:
                                        chunk=upstream.read1(65536)
                                        if not chunk:break
                                        self.wfile.write(chunk);self.wfile.flush()
                                    self.close_connection=True
                            return
                        else:raise Problem('Not found',404)
                    elif self.path == '/worker/module/reference':
                        if body.get('role') not in ('draft_model','projector'):raise Problem('잘못된 모듈 종류입니다.')
                        result={'service':'illama-worker','protocol':VERSION,'reference':preset_modules.pin_row(app.catalog,body.get('value'),body['role'])}
                    elif self.path == '/worker/model/reference': result = {'service':'illama-worker','protocol':VERSION,**app.catalog.reference(body.get('model'))}
                    elif self.path == '/worker/rank/list': result = app.rank_assets(body)
                    elif self.path == '/worker/rank/register': result = app.rank_assets(body,True)
                    elif self.path == '/worker/engram/list': result = app.engram_assets(body)
                    elif self.path == '/worker/layout/models': result = app.layout_models_target({'pc':body.get('pc')})
                    elif self.path == '/worker/layout/info': result = app.layer_layout(body)
                    elif self.path == '/worker/layout/save': result = app.layer_layout(body,save=True)
                    elif self.path == '/worker/presets/save': result = app.save_chimera_preset(body)
                    elif self.path == '/worker/presets/delete': result = app.delete_chimera_preset(body)
                    elif self.path == '/worker/presets/apply': result = app.apply_chimera_preset(body)
                    elif self.path == '/worker/profile/save': result = app.save_model_profile(body)
                    elif self.path == '/worker/stage/start': result = app.worker_stage_start(body)
                    elif self.path == '/worker/stage/stop': result = app.worker_stage_stop(body.get('session'))
                    elif self.path.startswith('/worker/residency/'):
                        action = self.path.removeprefix('/worker/residency/')
                        if action == 'move-experts':
                            data = app.move_experts({**body, 'pc': 'local'})
                        elif action == 'move-component':
                            data = app.move_component({**body, 'pc': 'local'})
                        elif action == 'slot-limits':
                            data = app.layer_slot_limits({**body, 'pc': 'local'})
                        elif action == 'invalidate':
                            runtime_residency.invalidate(app)
                            data = {'ok': True}
                        elif action == 'save-rank':
                            data = app.worker_save_rank(body)
                        elif action == 'rank-order':
                            data = app.rank_order({'layer': body.get('layer'), 'pid': body.get('pid')})
                        elif action == 'expert-activity':
                            data = app.expert_activity({'pc': 'local', 'pid': body.get('pid')})
                        else:
                            raise Problem('Not found', 404)
                        result = {'service': 'illama-worker', 'protocol': VERSION, **data}
                    else: raise Problem('Not found', 404)
                elif self.path == '/api/model-settings': result = app.application_model_settings(body)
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
                elif self.path == '/api/monitor':
                    result = app.monitor(force=bool((body or {}).get('force')), placement_only=bool((body or {}).get('placement_only')))
                elif self.path == '/api/residency/move-experts': result = app.move_experts(body)
                elif self.path == '/api/residency/expert-activity': result = app.expert_activity(body)
                elif self.path == '/api/residency/move-component': result = app.move_component(body)
                elif self.path == '/api/residency/rank-order': result = app.rank_order(body)
                elif self.path == '/api/residency/lru-policy': result = app.lru_policy(body)
                elif self.path == '/api/residency/slot-limits': result = app.layer_slot_limits(body)
                elif self.path == '/api/residency/save-preset': result = app.save_residency_preset(body)
                elif self.path == '/api/pc-exec-settings': result = app.pc_exec_settings(body)
                elif self.path == '/api/tune/info': result = app.tuning_info(body.get('id') or '')
                elif self.path == '/api/diagnostics': result = app.diagnostics(body)
                elif self.path == '/api/rank/list': result = app.rank_assets(body)
                elif self.path == '/api/rank/register': result = app.rank_assets(body,True)
                elif self.path == '/api/engram/list': result = app.engram_assets(body)
                elif self.path == '/api/layout/models': result = app.layout_models_target(body)
                elif self.path == '/api/layout/info': result = app.layout_target(body)
                elif self.path == '/api/layout/save': result = app.layout_target(body,save=True)
                elif self.path == '/api/profile/info': result = app.profile_info(body.get('id') or '')
                elif self.path == '/api/presets/save': result = app.preset_target(body)
                elif self.path == '/api/presets/delete': result = app.preset_delete_target(body)
                elif self.path == '/api/presets/apply': result = app.preset_apply_target(body)
                elif self.path == '/api/profile/save': result = app.profile_target(body)
                elif self.path == '/api/tune/save': result = app.tune_target(body)
                else: raise Problem('Not found', 404)
                self.reply(200, result)
            except (BrokenPipeError, ConnectionResetError): pass
            except Exception as exc:
                message = str(exc) if isinstance(exc, (Problem, OSError, ValueError, ImportError, RuntimeError)) else '작업을 완료하지 못했습니다.'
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
    p.add_argument('--data-dir', type=Path, default=layout.ROOT / 'connection-data' if source else here.parent / 'connection-data')
    p.add_argument('--port', type=int, default=MANAGER_PORTS[0])
    p.add_argument('--api-port', type=int, default=MANAGER_PORTS[1], help='앱 API 호환 포트(0: 열지 않음). 19440/v1에서도 같은 API를 제공')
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
