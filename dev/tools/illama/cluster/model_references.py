"""Resolve preset components by content, independently of per-PC catalog names."""
import hashlib
import re
import threading
from pathlib import Path

_cache = {}
_lock = threading.Lock()
INKLING_ARCHS = frozenset({'inkling2', 'inkling2_loop'})


def draft_type_for(target_arch, header, fallback=None):
    if target_arch in INKLING_ARCHS and header.get('draft_variant') == 'draft-dspark':
        return 'draft-dspark'
    if header.get('arch') == 'dflash':
        return 'draft-dflash'
    if fallback and fallback != 'draft-dspark':
        return fallback
    return 'draft-mtp'

def digest(path):
    path = Path(path).resolve()
    before = path.stat()
    stamp = (before.st_size, before.st_mtime_ns, before.st_ctime_ns, before.st_ino)
    with _lock:
        if _cache.get(str(path), (None,))[0] == stamp:
            return _cache[str(path)][1]
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    after = path.stat()
    if stamp != (after.st_size, after.st_mtime_ns, after.st_ctime_ns, after.st_ino):
        raise RuntimeError(f'model changed while hashing: {path.name}')
    value = h.hexdigest()
    with _lock:
        _cache[str(path)] = (stamp, value)
    return value

def declared_digest(path):
    # Legacy worker profiles expose the content-addressed blob path. This is a
    # declared identifier, not proof that the remote bytes were freshly hashed.
    m = re.fullmatch(r'sha256[-:]([a-fA-F0-9]{64})', Path(path or '').name)
    return m.group(1).lower() if m else None

def reference(model):
    return {'id': model['id'], 'body_sha256': digest(model['path']),
            'draft_sha256': digest(model['draft_path']) if model.get('draft_path') else None,
            'projector_sha256': digest(model['projector']) if model.get('projector') else None,
            'embedded_mtp': bool(model.get('mtp')), 'verified': True}

def select(catalog, ref, role='output model'):
    """Exact name is only a hint when a content identifier has been pinned."""
    if isinstance(ref, str):
        ref = {'model': ref}
    expected = ref.get('body_sha256')
    exact = catalog.get(ref.get('model') or ref.get('id'))
    if exact and (not expected or digest(exact['path']) == expected):
        return dict(exact)
    if expected:
        # Check content-addressed candidates first; raw GGUFs are hashed only
        # when needed. Multiple aliases of identical bytes are equivalent here;
        # attachments are resolved separately, never inherited accidentally.
        models = [m for m in catalog.refresh().values() if not m.get('recipe_base')]
        models.sort(key=lambda m: (declared_digest(m['path']) != expected, m['id']))
        for m in models:
            hint = declared_digest(m['path'])
            if hint and hint != expected:
                continue
            if digest(m['path']) == expected:
                return dict(m)
    raise RuntimeError(f'{role} unavailable on API PC: {ref.get("model") or ref.get("id") or expected}; select a local output model or register the same body file')

def row_output(catalog, entry, ref):
    """The final row owns the target, tokenizer and any optional draft module."""
    import preset_modules
    head = dict(entry)
    head.pop('native_config', None)
    head['projector'] = None
    donor = entry
    if ref == 'none':
        donor = {}
    elif ref:
        ref = preset_modules.checked_reference(ref, 'draft_model')
        if 'module' in ref:
            module, _ = preset_modules.resolve(catalog, ref)
            donor = {'draft_path': module['path'], 'draft_type': 'draft-dflash' if module['method'] in ('dflash','draft-dflash') else 'draft-mtp'}
        else:
            donor = catalog.get(ref['model'])
            if not donor or not (donor.get('draft_path') or donor.get('mtp')):
                raise ValueError('선택한 원본 모델에 MTP가 없습니다.')
    for k in ('draft_path','draft_type','draft_arch','qfn_mtp_module'):
        head.pop(k, None)
    head['mtp'] = False
    donor_path=donor.get('draft_path')
    if not donor_path and donor.get('mtp') and donor.get('path')!=entry.get('path'):donor_path=donor.get('path')
    if donor_path:
        path = Path(donor_path)
        if not path.is_file(): raise ValueError(f'MTP 파일이 없습니다: {path.name}')
        header = catalog.header(path) or {}
        arch = header.get('arch')
        family = preset_modules.module_family(arch)
        if family == 'qwen4exp':
            if arch == 'qwen4exp-mtp':
                import qfn_mtp
                head['qfn_mtp_module'] = qfn_mtp.prepare(path)
            else:
                head['qfn_mtp_module'] = str(path)
            head['mtp'] = True
        else:
            head.update(draft_path=str(path), draft_arch=arch,
                        draft_type=draft_type_for(head.get('arch'), header, donor.get('draft_type')))
    elif donor.get('mtp'):
        head['mtp'] = True
    return head


def resolve(catalog, chain, model):
    """Preflight all row/component references without unloading any runtime."""
    base = model.get('recipe_base') or model['id']
    if model.get('recipe_rows'):
        last = chain.rows[-1]
        entry = catalog.get(last.get('model') or base)
        if not entry:raise ValueError('출력 구간 PC에 해당 모델이 없습니다.')
        return dict(row_output(catalog,entry,last.get('draft_model')),id=model['id'],name=model.get('name'))
    recipe = dict(model.get('recipe_components') or {})
    if chain.rows and 'draft_model' in chain.rows[-1]:
        recipe['draft_model'] = chain.rows[-1]['draft_model']
    if chain.rows and 'projector' in chain.rows[0]:
        recipe['projector'] = chain.rows[0]['projector']
    references = {}
    for r in chain.rows:
        key = (r['pc'], r.get('model') or base)
        if key not in references:
            if r['pc'] == 'local':
                entry = catalog.get(key[1])
                if not entry:
                    raise RuntimeError(f'layer model unavailable on local PC: {key[1]}')
                references[key] = reference(entry)
            else:
                references[key] = chain.model_reference(*key)
        if r.get('body_sha256') and references[key]['body_sha256'] != r['body_sha256']:
            raise RuntimeError(f'layer model content changed on {key[0]}: {key[1]}')
    last = chain.rows[-1]
    final_ref = references[(last['pc'], last.get('model') or base)]
    if not recipe.get('output_model') and not final_ref.get('body_sha256'):
        raise RuntimeError('worker does not provide body identity; update that worker or select an explicit output model')
    head = select(catalog, recipe.get('output_model') or {'model': final_ref['id'], 'body_sha256': final_ref['body_sha256']})
    # The selected GGUF supplies both final norm/output and tokenizer/template.
    # Current native server cannot load a tokenizer from another GGUF.
    draft = recipe.get('draft_model')
    head.pop('draft_path', None); head.pop('draft_arch', None); head.pop('draft_type', None)
    if draft == 'none':
        head['mtp'] = False
    elif draft:
        head=row_output(catalog,head,draft)
    else:
        # Preserve the last row's attachment identity when resolving a renamed
        # body. A shared MTP may be obtained through any local donor model.
        wanted = final_ref.get('draft_sha256')
        if wanted:
            for m in sorted(catalog.refresh().values(), key=lambda m: m['id']):
                if m.get('draft_path') and digest(m['draft_path']) == wanted:
                    head.update({k: m[k] for k in ('draft_path','draft_arch','draft_type') if k in m})
                    head['mtp'] = False
                    break
            else:
                raise RuntimeError(f'MTP file unavailable on API PC: {wanted}')
        elif not final_ref.get('verified', True):
            # Old profiles omit draft identity. Prefer the preset base's explicit
            # companion, rather than guessing from a same-body alias.
            donor = catalog.get(base)
            if donor and donor.get('draft_path'):
                head.update({k: donor[k] for k in ('draft_path','draft_arch','draft_type') if k in donor})
                head['mtp'] = False
            elif any(m.get('draft_path') for m in catalog.refresh().values() if m.get('path') == head['path']):
                raise RuntimeError('legacy worker omits MTP identity; select an explicit MTP source')
        else:
            head['mtp'] = bool(final_ref.get('embedded_mtp')) and digest(head['path']) == final_ref['body_sha256']
    if not recipe.get('output_model') and final_ref.get('verified'):
        wanted = final_ref.get('projector_sha256')
        head['projector'] = None
        if wanted:
            for m in catalog.refresh().values():
                if m.get('projector') and digest(m['projector']) == wanted:
                    head['projector'] = m['projector']; break
            else: raise RuntimeError(f'projector file unavailable on API PC: {wanted}')
    projector=recipe.get('projector')
    if projector=='none':head['projector']=None
    elif projector:
        import preset_modules
        asset,_=preset_modules.resolve(catalog,projector,'mmproj')
        head['projector']=asset['path']
    if head.get('projector') and not Path(head['projector']).is_file():
        raise RuntimeError('output model projector file is missing')
    # A layer preset uses the generic stage graph even if its local weight
    # donor also has an independent native single-PC profile.
    head.pop('native_config',None)
    return dict(head, id=model['id'], name=model.get('name'))
