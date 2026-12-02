"""Route a live user input to the PC that owns the sampling loop."""
import json
import re
import time


def key(value):
    return value if isinstance(value, str) and re.fullmatch('[0-9a-f]{32}', value) else ''


def validate(job, wire):
    if not key(job) or not isinstance(wire, str) or not 0 < len(wire.encode()) <= 32768:
        raise ValueError('추론 중 입력의 ID 또는 길이가 올바르지 않습니다.')


def rate(value):
    if type(value) is not int or not 0 <= value <= 1000:
        raise ValueError('TPS 제한은 0~1000 사이의 정수여야 합니다.')
    return value


def validate_control(job, wire, force_id, limit, paused):
    if not key(job):
        raise ValueError('유효하지 않은 생성 ID입니다.')
    if paused is not None:
        if type(paused) is not bool: raise ValueError('paused must be boolean')
    elif limit is not None:
        rate(limit)
    else:
        validate(job, wire)
        if force_id is not None and not key(force_id):
            raise ValueError('유효하지 않은 강제 사고 ID입니다.')


def deepseek_owner(app, job, wire, force_id=None, limit=None, paused=None):
    validate_control(job, wire, force_id, limit, paused)
    with app.guard:
        proc = app.front
        if not proc or getattr(proc, 'live_job', None) != job:
            raise ValueError('이 생성은 종료되었습니다.')
        if paused is not None:
            proc.decode_paused = paused
            proc.pause_changed.set()
            return
        if limit is not None:
            proc.decode_limit = limit
            return
        if not proc.live_open:
            raise ValueError('이 사고는 이미 끝났습니다.')
        if proc.live_pending:
            raise ValueError('이전 입력을 반영 중입니다.')
        ids = app.front_tokenizer().tok.encode(wire, parse_special=False, plain=[(0,len(wire))])
        if proc.position + len(ids) + 9 >= proc.limit:
            raise ValueError('입력이 남은 컨텍스트를 초과합니다.')
        proc.live_pending = (ids, force_id, wire)


def relay(node, path, session, job, wire, force_id, limit, paused):
    from pc_connect import remote
    action = 'pause' if paused is not None else 'rate' if limit is not None else 'force' if force_id else 'input'
    remote(node, path + '/' + action, {'session':session, 'job':job, 'text':wire,
           'force_id':force_id, 'limit':limit, 'paused':paused}, timeout=30, detail=True)


def local_backend(backend, job, wire, force_id=None, limit=None, paused=None):
    validate_control(job, wire, force_id, limit, paused)
    if backend.native is not None:
        if paused is not None:
            backend.native.set_paused(job, paused)
        elif limit is not None:
            backend.native.set_rate(job, limit)
        elif force_id:
            backend.native.live_input(job, wire, force_id)
        else:
            backend.native.live_input(job, wire)
        return
    head = backend.remote_head
    if head:
        relay(head.node, 'preset-head', head.session, job, wire, force_id, limit, paused)
        return
    for _ in range(16):
        with backend.request('/v1/chat/completions/control', {'id':job, 'action':'set_paused' if paused is not None else 'set_tps' if limit is not None else 'force_thought' if force_id else 'live_input',
                             'text':wire or '', 'force_id':force_id or '', 'limit':limit or 0, 'paused':paused}, timeout=20) as res:
            result = json.load(res)
        if result.get('success'):
            return
        if result.get('message') != 'busy':
            break
        time.sleep(.035)
    raise ValueError(result.get('message') or '사고에 입력을 전달하지 못했습니다.')


def submit(app, is_deepseek, job, wire, force_id=None, limit=None, paused=None):
    if not is_deepseek:
        return local_backend(app.llama, job, wire, force_id, limit, paused)
    session = app.session
    if session and session['role'] == 'back':
        relay(session['node'], 'front', session['id'], job, wire, force_id, limit, paused)
    else:
        deepseek_owner(app, job, wire, force_id, limit, paused)
