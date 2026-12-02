"""Unified illama vision lifecycle for all models (mtmd, native, distributed, and ds41).

Shared mtmd encoder lifecycle, image decoding, and shared-memory transport.
"""
from contextlib import contextmanager, ExitStack
from multiprocessing import shared_memory
from pathlib import Path
import base64
import copy
import json
import re
import struct
import sys
import uuid

import model_modules
import standalone_layout as layout
from vision_lifecycle import ImageEmbedding, SequentialVision, load_mode, run_encoder

_mtmd_lifecycle = SequentialVision()


# ---- Shared image parsing & lifecycle helpers --------------------------------

def sources(messages):
    from model_frontend import _image_source
    out = []
    for message in messages:
        if isinstance(message.get('content'), list):
            for part in message['content']:
                if part.get('type') in ('image_url', 'input_image', 'image'):
                    if message.get('role') != 'user':
                        raise ValueError('이미지는 사용자 메시지에 첨부하십시오.')
                    out.append(_image_source(part))
    return out


def image_bytes(source):
    # Match the API's uploaded-image contract. No arbitrary local-file reads or server-side URL fetches.
    if not isinstance(source, str) or not source.startswith('data:image/') or ';base64,' not in source:
        raise ValueError('이미지는 업로드한 이미지 데이터로 전달하십시오.')
    data = base64.b64decode(source.split(';base64,', 1)[1], validate=True)
    if not data or len(data) > 32 * 1024 * 1024:
        raise ValueError('이미지 크기가 올바르지 않습니다.')
    return data


def worker_command():
    import vision_lifecycle
    return [sys.executable, '-B', str(Path(vision_lifecycle.__file__).with_name('vision_worker.py'))]


def close_resident():
    _mtmd_lifecycle.close()


def close_all_resident():
    _mtmd_lifecycle.close()


def cache_status():
    return {'mtmd': _mtmd_lifecycle.cache.stats()}


def clear_cache():
    return {'mtmd': _mtmd_lifecycle.cache.clear()}


# ---- Standard mtmd / native / distributed vision path ------------------------

def _distributed_rows(app, entry):
    rows = entry.get('recipe_rows')
    if rows:
        return rows
    getter = getattr(app, 'preset_setting_rows', None)
    if callable(getter):
        found = getter(entry['id'])
        if found and (len({r['pc'] for r in found}) > 1 or found[0].get('pc') != 'local' or found[0].get('projector') is not None):
            return found
    return None


def configuration(app, entry):
    opts = app.local_model_settings(entry['id'])
    rows = _distributed_rows(app, entry)
    if rows:
        row = dict(rows[0])
        row.setdefault('model', entry.get('recipe_base') or entry['id'])
        if row.get('projector') == 'none':
            return None
        if row['pc'] != 'local':
            return {
                'remote': row['pc'], 'model': row['model'], 'projector': row.get('projector'),
                'device': opts.get('mmproj-device', 'cuda'),
                'threads': opts.get('mmproj-threads', opts.get('threads', 8)),
                'load_mode': load_mode(opts),
            }
        return row_configuration(app.catalog, row, opts)
    if entry.get('recipe_base'):
        # The final body owns the tokenizer and vision contract; mixed hidden widths are still checked by stages.
        entry = app.catalog.get(entry['recipe_base']) or entry
    if entry.get('engine') == 'moe':
        return ds_config(opts)
    effective = model_modules.apply(app.catalog, entry, opts)
    native = entry.get('native_config')
    if native:
        cfg = model_modules.native_vision(layout.load_native(native), opts, app.catalog)
        if not cfg:
            return None
        encoder, weights, model = str(layout.ROOT / 'bin/illama.exe'), cfg['mmproj'], cfg['model']
        device = 'cuda' if cfg.get('gpu') else 'cpu'
        threads = cfg.get('threads', 8)
    else:
        weights = effective.get('projector')
        if not weights:
            return None
        encoder = str(layout.ROOT / 'bin/illama.exe')
        model = effective['path']
        device = opts.get('mmproj-device', 'cuda')
        threads = opts.get('threads', 8)
    files = {str(p): {'size': Path(p).stat().st_size, 'mtime_ns': Path(p).stat().st_mtime_ns} for p in (encoder, weights, model)}
    return {
        'kind': 'mtmd', 'encoder': encoder, 'weights': weights, 'model': model,
        'device': device, 'threads': threads, 'sve': bool(native), 'files': files,
        'max_tokens': 1024, 'load_mode': load_mode(opts),
    }


def row_configuration(catalog, row, opts):
    import preset_modules
    entry = catalog.get(row['model'])
    if not entry:
        raise ValueError('입력 구간의 모델이 없습니다: ' + row['model'])
    selected = row.get('projector')
    if selected == 'none':
        return None
    if entry.get('engine') == 'moe':
        weights = preset_modules.resolve(catalog, selected, 'mmproj')[0]['path'] if selected else None
        return ds_config(opts, weights=weights)
    weights = preset_modules.resolve(catalog, selected, 'mmproj')[0]['path'] if selected else entry.get('projector')
    if not weights:
        return None
    encoder = str(layout.ROOT / 'bin/illama.exe')
    files = {str(p): {'size': Path(p).stat().st_size, 'mtime_ns': Path(p).stat().st_mtime_ns} for p in (encoder, weights, entry['path'])}
    return {
        'kind': 'mtmd', 'encoder': encoder, 'weights': weights, 'model': entry['path'],
        'device': opts.get('mmproj-device', 'cuda'),
        'threads': opts.get('mmproj-threads', opts.get('threads', 8)),
        'sve': False, 'files': files, 'max_tokens': 1024, 'load_mode': load_mode(opts),
    }


def _server_app(server, entry):
    from types import SimpleNamespace

    def rows_of(_):
        if entry.get('recipe_rows'):
            return entry['recipe_rows']
        chain = server.chain_of(entry) if not entry.get('native_config') and getattr(server, 'chain_of', None) else None
        return chain.rows if chain is not None else None

    return SimpleNamespace(catalog=server.catalog, local_model_settings=server.settings, preset_setting_rows=rows_of)


def ensure_for_server(server, entry):
    if load_mode(server.settings(entry['id'])) != 'resident':
        _mtmd_lifecycle.close()
        return
    cfg = configuration(_server_app(server, entry), entry)
    if cfg and cfg.get('remote'):
        return
    if cfg and cfg['load_mode'] == 'resident':
        _mtmd_lifecycle.ensure_resident(worker_command(), cfg, lambda phase, data=None: trace_server(server, phase, data))
    else:
        _mtmd_lifecycle.close()


def resident_ready(server, entry):
    if load_mode(server.settings(entry['id'])) != 'resident':
        return True
    cfg = configuration(_server_app(server, entry), entry)
    return not cfg or cfg.get('remote') or _mtmd_lifecycle.matches(worker_command(), cfg)


def trace_server(server, phase, data):
    import time
    server.data.mkdir(parents=True, exist_ok=True)
    with (server.data / 'vision-resident.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps({'time': time.time(), 'phase': phase, **(data or {})}) + '\n')


def configured(app, entry):
    try:
        cfg = configuration(app, entry)
        return bool(cfg and (not cfg.get('remote') or cfg.get('projector')))
    except (ValueError, OSError, KeyError):
        return False


def remote_vision_session(backend, peer, node, resident):
    if not resident:
        return uuid.uuid4().hex
    from pc_connect import remote

    if backend.vision_session and backend.vision_peer == peer:
        return backend.vision_session
    if backend.release_vision:
        backend.release_vision()
    session = uuid.uuid4().hex
    backend.vision_session = session
    backend.vision_peer = peer
    backend.release_vision = lambda: remote(
        node, 'preset-vision/stop', {'session': session}, timeout=30, detail=True,
    )
    return session


def prepare(adapter, entry, body):
    import model_frontend as frontend
    messages, _, _ = frontend.openai_to_messages(body)
    src = frontend.images_of(messages)
    if not src:
        return ()
    cfg = configuration(adapter.app, entry)
    if not cfg:
        raise ValueError('호환 비전 모듈을 선택하십시오.')
    images = [image_bytes(x) for x in src]

    def unload():
        adapter.unload()
        adapter.app.llama.stop()

    if cfg.get('remote'):
        from pc_connect import worker_request
        resident = cfg['load_mode'] == 'resident'
        resolved, missing_images, missing_slots = _mtmd_lifecycle._lookup_and_dedup(images, cfg)
        if not missing_images:
            adapter.app.vision_trace('ram_cache_hit', {'remote': cfg['remote'], 'images': len(images)})
            adapter.app.llama.ensure(entry)
            return tuple(resolved)
        if resident:
            adapter.app.llama.ensure(entry)
        else:
            unload()
        node = adapter.app.node(cfg['remote'])
        session = remote_vision_session(adapter.app.llama, cfg['remote'], node, resident)
        request = {
            'model': cfg['model'], 'projector': cfg.get('projector'), 'mode': cfg['load_mode'],
            'device': cfg['device'], 'threads': cfg['threads'], 'session': session,
            'images': [base64.b64encode(b).decode('ascii') for b in missing_images],
        }
        opener, req = worker_request(node, 'preset-vision/encode', request)
        with opener.open(req, timeout=1800) as result:
            packed = json.load(result)['artifacts']
        if len(packed) != len(missing_images):
            raise ValueError('작업기 이미지 수가 일치하지 않습니다.')
        encoded = tuple(ImageEmbedding.parse(base64.b64decode(x, validate=True), im) for x, im in zip(packed, missing_images))
        _mtmd_lifecycle._validate_and_store(cfg, missing_images, encoded)
        for idx, m_idx in missing_slots:
            resolved[idx] = encoded[m_idx]
        if not resident:
            adapter.app.llama.ensure(entry)
        return tuple(resolved)

    _, artifacts = _mtmd_lifecycle.prepare(
        images, cfg, lambda items: encode_local(cfg, items), unload,
        lambda: adapter.app.llama.ensure(entry),
        lambda phase, data=None: adapter.app.vision_trace(phase, data),
    )
    return artifacts


def preencode(adapter, model_id, entry, image_sources, layout_id=None, load_model=False, clear=False):
    if clear:
        cleared = clear_cache()
        if not image_sources:
            return {'model': model_id, 'cleared': cleared, **cache_status()}
    if not image_sources:
        raise ValueError('사전 인코딩할 이미지를 하나 이상 전달하십시오.')
    images = [image_bytes(x) for x in image_sources]

    def unload():
        adapter.unload()
        adapter.app.llama.stop()

    is_ds = (model_id == adapter.model) or bool(entry and entry.get('engine') == 'moe')
    if is_ds:
        options = adapter.app.local_model_settings(layout_id or model_id)
        cfg = ds_config(options)
        if not cfg:
            raise ValueError('DeepSeek 비전 모듈이 연결되지 않았습니다.')
        load_fn = (lambda: adapter.ensure_ready(layout_id)) if load_model else None
        out = _mtmd_lifecycle.preencode(
            images, cfg, lambda items: encode_local(cfg, items), unload, load_body=load_fn,
            resident_runner=(worker_command(), cfg),
            trace=adapter.app.vision_trace,
        )
        return {'model': model_id, 'engine': 'moe', **out}

    if entry is None:
        raise ValueError('등록된 모델을 선택하십시오.')
    cfg = configuration(adapter.app, entry)
    if not cfg:
        raise ValueError('호환 비전 모듈을 선택하십시오.')
    load_fn = (lambda: adapter.app.llama.ensure(entry)) if load_model else None
    if cfg.get('remote'):
        from pc_connect import worker_request
        resolved, missing_images, missing_slots = _mtmd_lifecycle._lookup_and_dedup(images, cfg)
        cached_count = len(images) - len(missing_slots)
        encoded_bytes = 0
        resident = cfg['load_mode'] == 'resident'
        if resident and load_fn is not None:
            load_fn()
        if missing_images:
            if not resident:
                unload()
            node = adapter.app.node(cfg['remote'])
            session = remote_vision_session(adapter.app.llama, cfg['remote'], node, resident)
            batch = 16
            encoded = []
            for off in range(0, len(missing_images), batch):
                chunk = missing_images[off:off + batch]
                request = {
                    'model': cfg['model'], 'projector': cfg.get('projector'), 'mode': cfg['load_mode'],
                    'device': cfg['device'], 'threads': cfg['threads'], 'session': session,
                    'images': [base64.b64encode(b).decode('ascii') for b in chunk],
                }
                opener, req = worker_request(node, 'preset-vision/encode', request)
                with opener.open(req, timeout=1800) as result:
                    packed = json.load(result)['artifacts']
                if len(packed) != len(chunk):
                    raise ValueError('작업기 이미지 수가 일치하지 않습니다.')
                part = tuple(ImageEmbedding.parse(base64.b64decode(x, validate=True), im) for x, im in zip(packed, chunk))
                _mtmd_lifecycle._validate_and_store(cfg, chunk, part)
                encoded.extend(part)
            encoded_bytes = sum(len(x.data) for x in encoded)
            for idx, m_idx in missing_slots:
                resolved[idx] = encoded[m_idx]
        if not resident and load_fn is not None:
            load_fn()
        stats = _mtmd_lifecycle.cache.stats()
        return {
            'model': model_id, 'engine': 'mtmd-remote',
            'total': len(images), 'unique_encoded': len(missing_images), 'cached': cached_count,
            'ram_bytes': sum(len(x.data) for x in resolved if x is not None), 'encoded_bytes': encoded_bytes,
            'cache_entries': stats['entries'], 'cache_used_bytes': stats['used_bytes'], 'cache_limit_bytes': stats['limit_bytes'],
            'model_loaded': load_fn is not None,
        }

    out = _mtmd_lifecycle.preencode(
        images, cfg, lambda items: encode_local(cfg, items), unload, load_body=load_fn,
        resident_runner=(worker_command(), cfg),
        trace=lambda phase, data=None: adapter.app.vision_trace(phase, data),
    )
    return {'model': model_id, 'engine': 'mtmd', **out}


@contextmanager
def raw_mapping(data):
    shm = shared_memory.SharedMemory(name='illama-vision-' + uuid.uuid4().hex, create=True, size=len(data))
    try:
        shm.buf[:] = data
        yield {'name': shm.name, 'bytes': len(data)}
    finally:
        shm.close()
        shm.unlink()


@contextmanager
def forward(body, artifacts, native=False, remote=False):
    if not artifacts:
        yield body
        return
    if native:
        yield dict(body, _vision_artifacts=artifacts)
        return

    class VisionBody(dict):
        pass

    value = VisionBody(copy.deepcopy(body))
    index = 0
    media = []
    value.packed_images = []
    with ExitStack() as stack:
        for message in value['messages']:
            if not isinstance(message.get('content'), list):
                continue
            for i, part in enumerate(message['content']):
                if part.get('type') not in ('image_url', 'input_image', 'image'):
                    continue
                a = artifacts[index]
                index += 1
                if a.data[:4] != b'MVE1':
                    raise ValueError('비전 입력 형식이 다릅니다.')
                marker = 'illama-image-' + uuid.uuid4().hex
                if remote:
                    value.packed_images.append({'marker': marker, 'data': base64.b64encode(a.data).decode('ascii')})
                else:
                    media.append(dict(stack.enter_context(raw_mapping(a.data)), marker=marker))
                message['content'][i] = {'type': 'text', 'text': marker}
        if index != len(artifacts):
            raise ValueError('이미지 개수가 일치하지 않습니다.')
        value['illama_vision'] = media
        value['cache_prompt'] = False
        yield value


@contextmanager
def restore_wire_images(body, images):
    if not isinstance(images, list):
        raise ValueError('이미지 목록이 잘못되었습니다.')
    with ExitStack() as stack:
        media = []
        for item in images:
            if not re.fullmatch(r'illama-image-[a-f0-9]{32}', item['marker']):
                raise ValueError('이미지 ID가 잘못되었습니다.')
            data = base64.b64decode(item['data'], validate=True)
            if not data.startswith(b'MVE1'):
                raise ValueError('지원하지 않는 이미지 임베딩입니다.')
            ImageEmbedding.parse(data, b'')
            media.append(dict(stack.enter_context(raw_mapping(data)), marker=item['marker']))
        if media:
            body = dict(body, illama_vision=media, cache_prompt=False)
        yield body


def worker_encode(app, body):
    import preset_modules
    from preset_sampler import session_id
    sid = session_id(body)
    if app.peer_vision_session not in (None, sid):
        raise RuntimeError('이미지 인코더를 다른 세션이 사용 중입니다.')
    selected = body.get('projector')
    if selected is not None:
        selected = preset_modules.checked_reference(selected, 'projector')
    if body.get('device') not in ('cpu', 'cuda') or type(body.get('threads')) is not int or not 1 <= body['threads'] <= 1024:
        raise ValueError('이미지 실행 설정이 올바르지 않습니다.')
    if body.get('mode') not in ('resident', 'sequential'):
        raise ValueError('이미지 적재 방식이 잘못되었습니다.')
    cfg = row_configuration(
        app.catalog,
        {'model': body.get('model'), 'projector': selected},
        {'mmproj-device': body['device'], 'mmproj-threads': body['threads'], 'mmproj-load-mode': body['mode']},
    )
    if not cfg:
        raise ValueError('입력 구간에 호환되는 이미지 모듈이 없습니다.')
    if not isinstance(body.get('images'), list) or not body['images']:
        raise ValueError('이미지 개수가 잘못되었습니다.')
    images = [base64.b64decode(x, validate=True) for x in body['images']]
    if body['mode'] == 'resident':
        app.peer_vision.ensure_resident(worker_command(), cfg)
        app.peer_vision_session = sid
        artifacts = app.peer_vision.resident.encode(images)
    else:
        app.peer_vision.close()
        artifacts = run_encoder(worker_command(), dict(cfg, images=body['images']), images)
    return [base64.b64encode(a.data).decode('ascii') for a in artifacts]


# ---- DeepSeek V4.1 vision path -----------------------------------------------

def ds_config(options=None, weights=None):
    options = options or {}
    selected = options.get('mmproj-module')
    if selected == 'none' and weights is None:
        return None
    root = layout.ROOT / 'models/attachments/mmproj/deepseek-v4.1-flash-1017'
    file = root / 'vision.json'
    settings = json.loads(file.read_text(encoding='utf-8-sig')) if file.is_file() else {}
    if weights is None and selected:
        weights = model_modules.selected_asset(None, 'mmproj', selected)['path']
    if weights is None:
        if not settings.get('weights'):
            return None
        weights = root / settings['weights']
    path = Path(weights).resolve()
    if not path.is_file():
        raise ValueError('선택한 비전 모듈 파일이 없습니다: ' + str(path))
    encoder = layout.ROOT / 'bin/illama.exe'
    files = {str(p): {'size': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns} for p in (encoder, path)}
    return {
        'kind': 'mtmd', 'encoder': str(encoder), 'weights': str(path), 'sve': True, 'files': files,
        'max_tokens': settings.get('max_tokens', 1024),
        'device': options.get('mmproj-device', 'cuda'),
        'threads': options.get('mmproj-threads', options.get('threads', 8)), 'load_mode': load_mode(options),
    }


def encode_local(cfg, images):
    request = {**cfg, 'images': [base64.b64encode(image).decode('ascii') for image in images]}
    return run_encoder(worker_command(), request, images)


def ds_ensure_resident(adapter, layout_id):
    opts = adapter.app.local_model_settings(layout_id or adapter.model)
    cfg = ds_config(opts) if load_mode(opts) == 'resident' else None
    if cfg:
        _mtmd_lifecycle.ensure_resident(worker_command(), cfg, adapter.app.vision_trace)
    else:
        close_resident()


def ds_resident_ready(adapter, layout_id):
    opts = adapter.app.local_model_settings(layout_id or adapter.model)
    if load_mode(opts) != 'resident':
        return True
    cfg = ds_config(opts)
    return not cfg or _mtmd_lifecycle.matches(worker_command(), cfg)


def ds_prepare(adapter, command, layout_id, trace):
    src = command.get('_image_sources', [])
    adapter.app._vision_mode = bool(src)
    if not src:
        return None, ()
    options = adapter.app.local_model_settings(layout_id or adapter.model)
    cfg = ds_config(options)
    if not cfg:
        raise ValueError('DeepSeek 비전 모듈이 연결되지 않았습니다.')
    images = [image_bytes(x) for x in src]

    def unload():
        adapter.unload()
        adapter.app.llama.stop()

    return _mtmd_lifecycle.prepare(images, cfg, lambda items: encode_local(cfg, items),
                                   unload, lambda: adapter.ensure_ready(layout_id), trace)


def expand(tokens, artifacts, image_id=129264):
    out = []
    positions = []
    index = 0
    for token in tokens:
        if token == image_id:
            if index >= len(artifacts):
                raise ValueError('이미지 토큰과 첨부 수가 일치하지 않습니다.')
            a = artifacts[index]
            positions.extend(range(len(out), len(out) + a.rows))
            out.extend([image_id] * a.rows)
            index += 1
        else:
            out.append(token)
    if index != len(artifacts):
        raise ValueError('이미지 자리표시자 수가 첨부 수와 다릅니다.')
    return out, positions


@contextmanager
def ds_mapping(artifacts, positions):
    if not artifacts:
        yield None
        return
    dim = artifacts[0].width
    if any(a.width != dim for a in artifacts) or sum(a.rows for a in artifacts) != len(positions):
        raise ValueError('이미지 임베딩 차원이 다릅니다.')
    data = struct.pack('<3Q', 0x314d4953, dim, len(positions)) + struct.pack('<' + 'q' * len(positions), *positions) + b''.join(a.data[20:] for a in artifacts)
    shm = shared_memory.SharedMemory(name='illama-vision-' + uuid.uuid4().hex, create=True, size=len(data))
    try:
        shm.buf[:] = data
        yield {'name': shm.name, 'bytes': len(data)}
    finally:
        shm.close()
        shm.unlink()
