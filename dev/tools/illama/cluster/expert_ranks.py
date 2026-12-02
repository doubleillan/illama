"""PC-local MoE placement ranks. A selection is a path identity, not a weight digest."""
from pathlib import Path
from functools import lru_cache
import hashlib
import json
import os
import struct
import threading

import standalone_layout as layout

MAX_BYTES = 32 * 1024 * 1024
LOCK = threading.RLock()


def folder():
    return layout.ROOT / 'models/attachments/rank'


def _path(value):
    if not isinstance(value, str) or not value or len(value) > 4096 or any(c in value for c in '\0\r\n\t'):
        raise ValueError('랭크 파일 경로가 올바르지 않습니다.')
    return Path(layout.asset(value, layout.ROOT)).expanduser().resolve()


def _dimensions(nl, ne):
    if type(nl) is not int or type(ne) is not int or not 1 <= nl <= 4096 or not 1 <= ne <= 65536 or nl * ne > 2_000_000:
        raise ValueError('랭크의 레이어·전문가 수가 올바르지 않습니다.')


@lru_cache(maxsize=64)
def _read(path, size, mtime, fmt, nl, ne):
    if not 8 <= size <= MAX_BYTES:
        raise ValueError('랭크 파일 크기는 8바이트~32MiB여야 합니다.')
    with open(path, 'rb') as f:
        raw = f.read(MAX_BYTES + 1)
    if len(raw) != size:
        raise ValueError('랭크 파일이 읽는 중 변경되었습니다.')
    if raw[:4] == b'STRP':
        if fmt not in ('auto', 'strp') or len(raw) < 24:
            raise ValueError('랭크 파일 형식이 다릅니다.')
        version, nl, ne, slots, n = struct.unpack_from('<5I', raw, 4)
        _dimensions(nl, ne)
        if version != 1 or not 0 < n <= nl * ne or slots < n or len(raw) != 24 + n * 4 + nl * ne * 4:
            raise ValueError('STRP 랭크 헤더 또는 파일 길이가 잘못되었습니다.')
        pairs = tuple(struct.iter_unpack('<HH', raw[24:24 + n * 4]))
        table = struct.unpack_from('<' + 'i' * (nl * ne), raw, 24 + n * 4)
        if any(l >= nl or e >= ne for l, e in pairs):
            raise ValueError('STRP 전문가 번호가 범위를 벗어났습니다.')
        inverse = [-1] * (nl * ne)
        for i, (l, e) in enumerate(pairs): inverse[l * ne + e] = i
        if tuple(inverse) != table:
            raise ValueError('STRP 역순위 표가 일치하지 않습니다.')
        fmt = 'strp'
    elif fmt == 'counts-u32':
        _dimensions(nl, ne)
        if len(raw) != nl * ne * 4:
            raise ValueError('선택 횟수 파일 길이와 지정한 행·전문가 수가 다릅니다.')
        counts = struct.unpack('<' + 'I' * (nl * ne), raw)
        pairs = tuple((i // ne, i % ne) for i in sorted(range(len(counts)), key=lambda i: (-counts[i], i)))
    else:
        if fmt not in ('auto', 'pairs-i32') or len(raw) % 8:
            raise ValueError('지원하는 랭크는 STRP, int32 쌍, uint32 선택 횟수입니다.')
        pairs = tuple(struct.iter_unpack('<ii', raw))
        if any(l < 0 or e < 0 for l, e in pairs):
            raise ValueError('랭크에 음수 레이어·전문가 번호가 있습니다.')
        nl = nl or max(l for l, _ in pairs) + 1
        ne = ne or max(e for _, e in pairs) + 1
        _dimensions(nl, ne)
        fmt = 'pairs-i32'
    if len(set(pairs)) != len(pairs) or any(l >= nl or e >= ne for l, e in pairs):
        raise ValueError('랭크에 중복 또는 범위 밖 전문가가 있습니다.')
    totals = [0] * nl
    for l, e in pairs: totals[l] += 1
    return {'format': fmt, 'layers': nl, 'experts': ne, 'ranked': len(pairs),
            'covered_layers': [l for l, n in enumerate(totals) if n == ne],
            'sha256': hashlib.sha256(raw).hexdigest(), 'pairs': pairs}


def inspect(path, fmt='auto', layers=None, experts=None):
    p = _path(str(path) if isinstance(path, Path) else path)
    st = p.stat()
    value = _read(str(p), st.st_size, st.st_mtime_ns, fmt, layers, experts)
    key = os.path.normcase(str(p))
    return dict(value, id='rank:' + hashlib.sha256(key.encode()).hexdigest()[:24],
                path=str(p), label=p.name, bytes=st.st_size, mtime_ns=st.st_mtime_ns)


def _registered():
    try:
        value = json.loads((layout.ROOT / 'connection-data/expert-ranks.json').read_text(encoding='utf-8-sig'))
    except FileNotFoundError:
        return []
    if not isinstance(value, dict) or not isinstance(value.get('files'), list):
        raise ValueError('랭크 등록 목록이 올바르지 않습니다.')
    return value['files']


def public(value):
    return {k: v for k, v in value.items() if k != 'pairs'}


def inventory(root=None):
    rows = {r['path']: r for r in _registered()}
    p = _path(root) if root else folder()
    if root and not p.is_dir(): raise ValueError('랭크 보관 폴더가 없습니다: ' + str(p))
    if p.is_dir():
        for i, f in enumerate(p.iterdir()):
            if i >= 4096: raise ValueError('랭크 폴더 항목이 너무 많습니다.')
            if f.is_file() and f.suffix.lower() in ('.bin', '.prof'):
                rows.setdefault(str(f.resolve()), {'path': str(f.resolve()), 'format': 'auto'})
    result = []
    for r in rows.values():
        try:
            value = inspect(r['path'], r.get('format', 'auto'), r.get('layers'), r.get('experts'))
            value['label'] = r.get('label') or value['label']
            result.append(public(value))
        except (OSError, ValueError, struct.error):
            # Invalid files never appear as executable choices. Explicit registration returns the error.
            continue
    return sorted(result, key=lambda r: (r['label'].casefold(), r['path']))


def register(body):
    value = inspect(body.get('path'), body.get('format', 'auto'), body.get('layers'), body.get('experts'))
    label = body.get('label') or value['label']
    if not isinstance(label, str) or not label.strip() or len(label) > 200: raise ValueError('랭크 이름이 올바르지 않습니다.')
    value['label'] = label.strip()
    row = {k: value[k] for k in ('id', 'path', 'label', 'format', 'layers', 'experts')}
    with LOCK:
        rows = [r for r in _registered() if r.get('id') != value['id'] and r['path'] != value['path']]
        rows.append(row)
        p = layout.ROOT / 'connection-data/expert-ranks.json'
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix('.json.tmp')
        tmp.write_text(json.dumps({'version': 1, 'files': rows}, ensure_ascii=False, indent=2), encoding='utf-8')
        tmp.replace(p)
    return public(value)


def checked(value):
    if not isinstance(value, str) or not value or len(value) > 128 or any(c in value for c in '\0\r\n\t'):
        raise ValueError('전문가 랭크 선택이 올바르지 않습니다.')
    return value


def resolve(selection):
    checked(selection)
    row = next((r for r in inventory() if r['id'] == selection), None)
    if row is None: raise ValueError('선택한 전문가 랭크 파일이 없거나 손상되었습니다: ' + selection)
    value = inspect(row['path'], row['format'], row['layers'], row['experts'])
    return dict(value, label=row['label'])


def geometry(path):
    import engines
    h = engines.gguf_header(path) or {}
    nl = h.get('ds_layers') or ((h.get('layers') or 0) - (h.get('mtp') or 0))
    ne = h.get('expert_count')
    _dimensions(nl, ne)
    return nl, ne


def validate_target(selection, path, lo=None, hi=None):
    value = resolve(selection)
    nl, ne = geometry(path)
    lo, hi = (0 if lo is None else lo), (nl if hi is None else hi)
    if not 0 <= lo < hi <= nl or ne != value['experts'] or any(l not in value['covered_layers'] for l in range(lo, hi)):
        raise ValueError('선택한 랭크의 전문가 수 또는 담당 레이어 범위가 본체와 다릅니다.')
    return value, nl, ne


def materialize(selection, backend, path, lo=None, hi=None):
    """Validate geometry and complete coverage before creating the engine's small rank representation."""
    if selection in (None, '', 'auto'): return None
    if selection == 'none': return ''
    value, nl, ne = validate_target(selection, path, lo, hi)
    if backend not in ('moe', 'native', 'llama'):
        raise ValueError('지원하지 않는 전문가 랭크 백엔드입니다: ' + str(backend))
    pairs = [p for p in value['pairs'] if p[0] < nl]
    if backend == 'moe' and value['format'] == 'pairs-i32': return value['path']
    if backend == 'llama' and value['format'] in ('pairs-i32', 'strp'): return value['path']
    if backend == 'native' and value['format'] == 'strp' and value['layers'] == nl: return value['path']
    if backend in ('moe', 'llama'):
        raw = b''.join(struct.pack('<ii', *p) for p in pairs)
        suffix = '.pairs.bin'
    else:
        ranks = [-1] * (nl * ne)
        for i, (l, e) in enumerate(pairs): ranks[l * ne + e] = i
        raw = b'STRP' + struct.pack('<5I', 1, nl, ne, len(pairs), len(pairs))
        raw += b''.join(struct.pack('<HH', *p) for p in pairs)
        raw += struct.pack('<' + 'i' * len(ranks), *ranks)
        suffix = '.strp.bin'
    cache = layout.ROOT / 'connection-data/cache/expert-ranks'
    cache.mkdir(parents=True, exist_ok=True)
    p = cache / (hashlib.sha256(raw).hexdigest() + suffix)
    with LOCK:
        if not p.exists():
            tmp = p.with_suffix(p.suffix + '.tmp'); tmp.write_bytes(raw); tmp.replace(p)
    return str(p)


def ds_config(cfg, selection=None, path=None, lo=None, hi=None):
    out = dict(cfg)
    if selection in (None,'','auto'):return out
    path = path or cfg['model']
    rank = materialize(selection, 'moe', path, lo, hi)
    if rank: out['ranked'] = rank
    else: out.pop('ranked', None)
    if selection == 'none': out['_rank_disabled'] = True
    return out


def native_config(cfg, selection):
    if selection in (None, '', 'auto'):
        args=list(cfg.get('args',[]))
        if '--expert-profile' not in args:return cfg
        i=args.index('--expert-profile')+1
        old=Path(args[i]);new=folder()/old.name
        if old.is_file() or not new.is_file():return cfg
        if '--native' not in args:return cfg
        value=inspect(new)
        return native_config(cfg,value['id'])
    args = list(cfg.get('args', []))
    if '--native' not in args: raise ValueError('네이티브 본체 경로가 없습니다.')
    value = materialize(selection, 'native', args[args.index('--native') + 1])
    if '--expert-profile' in args:
        i = args.index('--expert-profile'); del args[i:i + 2]
    if value: args += ['--expert-profile', value]
    return dict(cfg, args=args)
