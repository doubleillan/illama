"""Layer/component placement reported by owned engines; no model or tensor reads."""
from collections import defaultdict
from functools import lru_cache
import json
import re
import struct
from pathlib import Path

KINDS = {'layers', 'mtp', 'kv', 'mmproj', 'engram', 'state', 'common', 'overhead'}
BYTES = ('gpu_bytes', 'ram_allocated_bytes', 'file_bytes')


@lru_cache(maxsize=48)
def _storage_layout(path, size, mtime):
    """Read GGUF descriptors only; do not map or read any tensor payload."""
    rows=[]
    with open(path,'rb') as f:
        def integer(fmt):
            return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
        def string():
            n=integer('Q')
            if n>32<<20:raise ValueError('GGUF string exceeds bound')
            return f.read(n).decode('utf-8')
        def value(kind,keep=False):
            if kind==8:
                if keep:return string()
                f.seek(integer('Q'),1);return
            if kind==9:
                subtype,count=integer('I'),integer('Q')
                if count>1000000:raise ValueError('GGUF array exceeds bound')
                if subtype==8:
                    for _ in range(count):f.seek(integer('Q'),1)
                else:f.seek(count*struct.calcsize('<'+scalars[subtype]),1)
                return
            fmt=scalars[kind]
            if keep:return integer(fmt)
            f.seek(struct.calcsize('<'+fmt),1)
        scalars={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
        if f.read(4)!=b'GGUF' or integer('I')!=3:raise ValueError('Expected GGUF v3')
        count,nkv=integer('Q'),integer('Q');metadata={}
        if count>100000 or nkv>20000:raise ValueError('GGUF counts exceed bounds')
        for _ in range(nkv):
            key=string();kind=integer('I')
            keep=key in ('general.architecture','general.alignment') or key.endswith(('.block_count','.nextn_predict_layers'))
            got=value(kind,keep)
            if keep:metadata[key]=got
        for _ in range(count):
            name=string();dims=integer('I')
            if not 1<=dims<=4:raise ValueError('Invalid tensor rank')
            shape=tuple(integer('Q') for _ in range(dims));kind=integer('I');offset=integer('Q')
            rows.append([name,shape,kind,offset])
        align=metadata.get('general.alignment',32)
        if not isinstance(align,int) or align<=0 or align>4096:raise ValueError('Invalid alignment')
        start=(f.tell()+align-1)//align*align
    # The project's bounded reader owns the byte geometry, including illama's FP8/NVFP4 types.
    from gguf_reader import BLOCK_GEOMETRY,GGML_TYPES
    out=[];arch=metadata.get('general.architecture');trunk=metadata.get(str(arch)+'.block_count',0)-metadata.get(str(arch)+'.nextn_predict_layers',0)
    for name,shape,kind,offset in rows:
        geometry=BLOCK_GEOMETRY.get(GGML_TYPES.get(kind))
        if geometry is None:continue
        elements=1
        for dim in shape:elements*=dim
        block,nbytes=geometry
        if elements%block:continue
        length=elements//block*nbytes
        if offset<0 or start+offset+length>size:raise ValueError('Tensor outside source file')
        match=re.match(r'blk\.(\d+)\.',name);layer=int(match[1]) if match else -1
        kind='engram' if 'per_layer_token_embd' in name or 'engram' in name.lower() else 'mtp' if layer>=0 and trunk>0 and layer>=trunk else 'layers' if layer>=0 else 'common'
        out.append(dict(name=name,layer=layer,kind=kind,bytes=length,offset=start+offset))
    return out


def backing_rows(components):
    """Persistent source files are shown separately, never counted as offload."""
    out=[];seen=set()
    for component in components:
        path=component.get('path')
        if not path:continue
        p=Path(path)
        try:
            candidates=[p] if p.is_file() else list(p.glob('*.bin'))+list(p.glob('*.safetensors'))+list(p.glob('*.gguf')) if p.is_dir() else []
            for f in candidates:
                st=f.stat();identity=(st.st_dev,st.st_ino)
                if identity in seen:continue
                seen.add(identity)
                if f.suffix.lower()=='.gguf':
                    tensors=_storage_layout(str(f),st.st_size,st.st_mtime_ns)
                    grouped=defaultdict(int)
                    for tensor in tensors:
                        kind=component['kind'] if component['kind'] in ('mtp','mmproj','engram') and not component.get('shared_body') else tensor['kind']
                        grouped[kind,tensor['layer']]+=tensor['bytes']
                    for (kind,layer),size in grouped.items():
                        out.append(dict(kind=kind,layer=layer,part='stored_original',path=str(f),file_bytes=size,
                            gpu_bytes=None,ram_allocated_bytes=None,source='source-file-descriptors',measurement='stored-original'))
                else:
                    out.append(dict(kind=component['kind'],layer=-1,part='stored_original',path=str(f),file_bytes=st.st_size,
                        gpu_bytes=None,ram_allocated_bytes=None,source='source-file-size',measurement='stored-original'))
        except (OSError,ValueError,KeyError,struct.error):continue
    return out


def latest(text):
    result = None
    for line in text.splitlines():
        if not line.startswith('ILLAMA_PLACEMENT '):
            continue
        try:
            value = json.loads(line[len('ILLAMA_PLACEMENT '):])
            if value.get('schema') != 'illama.placement.v1' or value.get('boundary') != 'quiescent':
                continue
            rows = value['rows']
            if not isinstance(rows, list) or len(rows) > 10000:
                continue
            for row in rows:
                if row.get('kind') not in KINDS or type(row.get('layer')) is not int or not -1 <= row['layer'] <= 4096:
                    raise ValueError('Invalid placement row')
                for field in BYTES:
                    n = row.get(field)
                    if n is not None and (type(n) is not int or not 0 <= n < 2**60):
                        raise ValueError('Invalid placement size')
                for field in ('gpu_experts', 'ram_experts', 'file_experts'):
                    ids = row.get(field, [])
                    if not isinstance(ids, list) or len(ids) > 10000 or any(type(x) is not int or not 0 <= x < 100000 for x in ids) or len(ids) != len(set(ids)):
                        raise ValueError('Invalid expert identities')
            if type(value.get('sampled_ms')) not in (float, int):
                continue
            lw_counts = defaultdict(int)
            for row in rows:
                if row.get('kind') == 'layers' and row.get('layer', -1) >= 0 and row.get('part') in ('non_expert', 'weights'):
                    if not any(k in row for k in ('gpu_weights', 'ram_weights', 'file_weights')):
                        l_idx = row['layer']
                        wid = lw_counts[l_idx]
                        lw_counts[l_idx] += 1
                        row['gpu_weights'] = [wid] if (row.get('gpu_bytes') or 0) > 0 else []
                        row['ram_weights'] = [wid] if not row['gpu_weights'] and (row.get('ram_allocated_bytes') or 0) > 0 else []
                        row['file_weights'] = [wid] if not row['gpu_weights'] and not row['ram_weights'] else []
            for row in rows:
                if row.get('kind') == 'layers' and row.get('layer', -1) >= 0 and row.get('part') in ('non_expert', 'weights'):
                    if lw_counts.get(row['layer']):
                        row.setdefault('n_weight', lw_counts[row['layer']])
            result = value
        except (ValueError, TypeError, KeyError):
            continue
    return result


def tensor_rows(reports,resident=None):
    """An exact per-layer payload split from the generic ggml buffer report."""
    groups = {}
    seen = set()
    n_expert_by_path = {}
    layer_weight_index = {}
    for report in reports:
        n_exp = report.get('n_expert')
        if isinstance(n_exp, int) and 0 < n_exp <= 10000 and report.get('path'):
            n_expert_by_path[report['path']] = n_exp
        for tensor in report.get('tensors', []):
            if 'name' not in tensor:
                continue
            key = (tensor.get('buffer_id'), tensor.get('data_id'), tensor['bytes'])
            if key in seen:
                continue
            seen.add(key)
            kind = tensor['kind']
            layer = tensor.get('layer', -1)
            part = 'experts' if tensor.get('expert') else 'weights'
            if kind == 'layers' and layer < 0:
                kind = 'common'
            group = (kind, layer, part, report.get('path'), tensor['device'])
            row = groups.setdefault(group, dict(kind=kind, layer=layer, part=part, path=report.get('path'),
                device=tensor['device'], gpu_bytes=0, ram_allocated_bytes=0, file_bytes=None,
                source='engine-live-tensors', measurement='tensor-payload'))
            row['ram_allocated_bytes' if tensor['host'] else 'gpu_bytes'] += tensor['bytes']
            if kind == 'layers' and layer >= 0 and part == 'weights':
                lw_key = (report.get('path'), layer)
                lw = layer_weight_index.setdefault(lw_key, [])
                tname = str(tensor.get('name') or '')
                prefix = f'blk.{layer}.'
                short = tname[len(prefix):] if tname.startswith(prefix) else tname
                if short.endswith('.weight'):
                    short = short[:-7]
                wid = len(lw)
                lw.append(short)
                row.setdefault('gpu_weights', [])
                row.setdefault('ram_weights', [])
                row.setdefault('file_weights', [])
                if tensor['host']:
                    row['ram_weights'].append(wid)
                else:
                    row['gpu_weights'].append(wid)
            if tensor['host']:
                physical=(resident or {}).get(key)
                row.setdefault('_host_count',0);row['_host_count']+=1
                if physical is not None:
                    row.setdefault('_measured_count',0);row['_measured_count']+=1
                    row['ram_bytes']=row.get('ram_bytes',0)+physical['resident_bytes']
                    if physical['file_backed']:
                        row['file_bytes']=(row['file_bytes'] or 0)+tensor['bytes']-physical['resident_bytes']
                        row['file_scope']='mapped-pages-not-resident-in-this-process'
    for row in groups.values():
        if row.get('kind') == 'layers' and row.get('layer', -1) >= 0 and row.get('part') == 'weights':
            names = layer_weight_index.get((row.get('path'), row.get('layer')))
            if names:
                row['n_weight'] = len(names)
                row['weight_names'] = names
        if row.get('_host_count',0)!=row.get('_measured_count',0):
            row.pop('ram_bytes',None);row['file_bytes']=None
        row.pop('_host_count',None);row.pop('_measured_count',None)
    cached=[]
    cached_layers=set()
    seen_contexts=set()
    for report in reports:
        if report.get('context_id') in seen_contexts:continue
        seen_contexts.add(report.get('context_id'))
        for row in report.get('cache_placement',[]):
            ids=row.get('experts',[])
            if type(row.get('layer')) is not int or type(row.get('bytes_each')) is not int:continue
            if row['bytes_each']<0 or not isinstance(ids,list) or len(ids)>10000:continue
            n_exp=row.get('n_expert')
            cached_layers.add(row['layer'])
            entry=dict(kind='layers',layer=row['layer'],part='expert_cache',device=row.get('device'),
                gpu_bytes=row['bytes_each']*len(ids),ram_allocated_bytes=0,file_bytes=0,
                gpu_experts=ids,movable=True,source='engine-cache-slot-map',measurement='runtime-payload')
            if type(n_exp) is int and 0<n_exp<=10000:
                entry['n_expert']=n_exp
                not_gpu = set(range(n_exp)) - set(ids)
                ram_ids = row.get('ram_experts')
                if isinstance(ram_ids, list):
                    ram = {e for e in ram_ids if type(e) is int} & not_gpu
                    entry['ram_experts'] = sorted(ram)
                    entry['file_experts'] = sorted(not_gpu - ram)
                else:
                    # Older engine reports only distinguished GPU from RAM.
                    entry['ram_experts'] = sorted(not_gpu)
                recent = row.get('recent_freq')
                if isinstance(recent, list) and len(recent) == n_exp and all(type(x) is int and x >= 0 for x in recent):
                    entry['recent_freq'] = recent
            cached.append(entry)
    for row in groups.values():
        if row.get('part') != 'experts' or row.get('layer', -1) < 0 or row['layer'] in cached_layers:
            continue
        n_exp = n_expert_by_path.get(row.get('path'))
        if not n_exp:
            continue
        row['n_expert'] = n_exp
        row['movable'] = False
        if row.get('gpu_bytes', 0) > 0 and row.get('ram_allocated_bytes', 0) == 0:
            row['gpu_experts'] = list(range(n_exp))
            row['ram_experts'] = []
            row['file_experts'] = []
        elif row.get('ram_allocated_bytes', 0) > 0 and row.get('gpu_bytes', 0) == 0:
            row['gpu_experts'] = []
            row['ram_experts'] = list(range(n_exp))
            row['file_experts'] = []
    allocations=[];seen_allocations=set()
    for report in reports:
        identity=report.get('context_id')
        if identity in seen_allocations:continue
        seen_allocations.add(identity)
        for item in report.get('allocations',[]):
            # Weights are described above. Expert capacity is not populated
            # cache payload; neither is counted again as a live weight row.
            if item.get('kind') not in ('kv','compute'):continue
            size=item.get('bytes')
            if type(size) is not int or size<=0:continue
            allocations.append(dict(kind='kv' if item['kind']=='kv' else 'state',layer=-1,
                part=('draft ' if report.get('role')=='draft' else '')+('K/V·순환 상태 버퍼' if item['kind']=='kv' else '작업 공간'),
                device=item.get('device'),gpu_bytes=0 if item['host'] else size,
                ram_allocated_bytes=size if item['host'] else 0,file_bytes=0,
                source='engine-allocator',measurement='allocated-buffer'))
    return list(groups.values())+cached+allocations


def component_rows(process,rows):
    """Keep measured modules visible when a backend lacks per-layer telemetry."""
    out=[];seen={r['kind'] for r in rows}
    for item in process.get('components',[]):
        kind=item['kind']
        if kind in seen or item.get('shared_mapping') or item.get('subtype')=='expert_cache':continue
        gpu=item.get('gpu_tensor_bytes',item.get('gpu_bytes'))
        ram=item.get('host_tensor_bytes',item.get('ram_allocated_bytes'))
        physical=item.get('ram_bytes')
        row=dict(kind=kind,layer=-1,part='가중치' if kind!='kv' else 'K/V·순환 상태 버퍼',
            path=item.get('path'),gpu_bytes=gpu,ram_allocated_bytes=ram,file_bytes=None,
            source=item.get('allocation_source') or item.get('tensor_source') or 'component-report',
            measurement='component-bytes')
        if physical is not None:row['ram_bytes']=physical
        if kind=='mmproj' and process.get('role')=='vision':
            row.update(part='인코더 프로세스 전체',gpu_bytes=process.get('gpu_bytes'),
                ram_bytes=process.get('ram_bytes'),measurement='process-total',source='os-process-memory')
        out.append(row)
    return out


def host_ranges(reports):
    seen=set();out=[]
    for report in reports:
        for tensor in report.get('tensors',[]):
            if not tensor['host']:continue
            key=(tensor.get('buffer_id'),tensor.get('data_id'),tensor['bytes'])
            if key in seen:continue
            seen.add(key)
            try:address=int(tensor.get('data_id',''))
            except (ValueError,TypeError):continue
            out.append((key,address,tensor['bytes']))
    return out


def ranges(values):
    values = sorted(set(values))
    result = []
    for value in values:
        if result and value == result[-1][1] + 1:
            result[-1][1] = value
        else:
            result.append([value, value])
    return result


def _merge_snapshot_reports(rows, snapshot, reports, resident):
    """Fill snapshot blind spots (draft context, head tensors, OS-resident mmap pages)."""
    if not reports:
        return
    if snapshot.get('engine') == 'llama-stage':
        have_kinds = {(r.get('kind'), r.get('device')) for r in rows}
        for extra in tensor_rows(reports, resident):
            if extra.get('kind') in ('common', 'mtp') and (extra.get('kind'), extra.get('device')) not in have_kinds:
                rows.append(extra)
    # Include draft context KV/compute (and standalone draft weights) missing from stage/serve snapshots.
    draft_reports = [r for r in reports if r.get('role') == 'draft']
    if draft_reports and not any(str(r.get('part') or '').startswith('draft ') for r in rows):
        target_models = {r.get('model_id') for r in reports if r.get('role') != 'draft' and r.get('model_id')}
        standalone_draft = [r for r in draft_reports if r.get('model_id') not in target_models]
        if standalone_draft:
            for extra in tensor_rows(standalone_draft, resident):
                if extra.get('kind') in ('layers', 'common', 'mtp', 'kv', 'state'):
                    rows.append(extra)
        shared_draft = [r for r in draft_reports if r.get('model_id') in target_models]
        for extra in tensor_rows(shared_draft, resident):
            if extra.get('kind') in ('kv', 'state'):
                rows.append(extra)
    if not resident:
        return
    # Attribute QueryWorkingSetEx resident bytes from CPU_Mapped tensors to matching snapshot file rows
    # so OS-cached mmap payloads (e.g. Engram, token_embd) are not dumped into engine overhead RAM.
    seen = set()
    by_group = {}
    for report in reports:
        for tensor in report.get('tensors', []):
            if not tensor.get('host') or 'name' not in tensor:
                continue
            key = (tensor.get('buffer_id'), tensor.get('data_id'), tensor['bytes'])
            if key in seen:
                continue
            seen.add(key)
            kind = tensor.get('kind')
            layer = tensor.get('layer', -1)
            if kind == 'layers' and layer < 0:
                kind = 'common'
            gkey = (kind, layer, tensor.get('device'))
            acc = by_group.setdefault(gkey, [0, True])
            phys = resident.get(key)
            if phys is None:
                acc[1] = False
            else:
                acc[0] += phys['resident_bytes']
    for row in rows:
        if (row.get('file_bytes') or 0) <= 0 or (row.get('ram_allocated_bytes') or 0) > 0:
            continue
        if row.get('ram_bytes') is not None:
            continue
        info = by_group.get((row.get('kind'), row.get('layer', -1), row.get('device')))
        if info and info[1]:
            res_b = min(row['file_bytes'], info[0])
            row['ram_bytes'] = res_b
            row['file_bytes'] = max(0, row['file_bytes'] - res_b)
            row['file_scope'] = 'mapped-pages-not-resident-in-this-process'


def attach(process, text, reports,resident=None):
    snapshot = latest(text)
    rows = snapshot['rows'] if snapshot else tensor_rows(reports,resident)
    rows = [dict(row) for row in rows]
    # Merge non-overlapping reports (draft KV/compute, head weights, and OS-resident mmap bytes)
    # into ILLAMA_PLACEMENT snapshots so they are not misclassified as engine overhead.
    if snapshot and reports:
        _merge_snapshot_reports(rows, snapshot, reports, resident)
    rows.extend(component_rows(process,rows))
    # Account for reserved expert GPU cache pool capacity that is not yet filled.
    cache_pool_gpu = 0
    cache_device = None
    seen_ctx = set()
    for rep in reports or ():
        cid = rep.get('context_id')
        if cid in seen_ctx:continue
        seen_ctx.add(cid)
        for a in rep.get('allocations', ()):
            if a.get('kind') == 'expert_cache' and not a.get('host') and isinstance(a.get('bytes'), int) and a['bytes'] > 0:
                cache_pool_gpu += a['bytes']
                if not cache_device:cache_device = a.get('device')
    if cache_pool_gpu <= 0:
        for c in process.get('components', ()):
            if c.get('subtype') == 'expert_cache' and isinstance(c.get('gpu_bytes'), int) and c['gpu_bytes'] > 0:
                cache_pool_gpu += c['gpu_bytes']
    filled_cache_gpu = sum(r['gpu_bytes'] for r in rows if r.get('part') == 'expert_cache' and isinstance(r.get('gpu_bytes'), int))
    if cache_pool_gpu > filled_cache_gpu and not any(r.get('part') == 'expert_cache_free' for r in rows):
        rows.append(dict(kind='layers', layer=-1, part='expert_cache_free', device=cache_device,
            gpu_bytes=cache_pool_gpu - filled_cache_gpu, ram_allocated_bytes=0, file_bytes=0,
            source='engine-allocator', measurement='allocated-buffer'))
    for row in rows:
        row.setdefault('source', 'engine-placement-map')
        row.setdefault('measurement', 'runtime-payload')
    # Reconcile reported rows against OS-measured process VRAM & physical RAM so 100% of illama's footprint is shown.
    os_gpu = process.get('gpu_bytes') if isinstance(process.get('gpu_bytes'), int) else None
    os_gpu_shared = process.get('gpu_shared_bytes') if isinstance(process.get('gpu_shared_bytes'), int) else None
    os_ram = process.get('ram_bytes') if isinstance(process.get('ram_bytes'), int) else None
    os_commit = process.get('private_commit_bytes') if isinstance(process.get('private_commit_bytes'), int) else None
    reported_gpu = sum(r['gpu_bytes'] for r in rows if isinstance(r.get('gpu_bytes'), int))
    reported_ram_phys = 0
    reported_ram_any = 0
    all_ram_phys = True
    for r in rows:
        if isinstance(r.get('ram_bytes'), int):
            reported_ram_phys += r['ram_bytes']
            reported_ram_any += r['ram_bytes']
        elif r.get('kind') in ('kv', 'state') and isinstance(r.get('ram_allocated_bytes'), int):
            reported_ram_phys += r['ram_allocated_bytes']
            reported_ram_any += r['ram_allocated_bytes']
        elif isinstance(r.get('ram_allocated_bytes'), int) and r['ram_allocated_bytes'] > 0:
            reported_ram_any += r['ram_allocated_bytes']
            all_ram_phys = False
    overhead_gpu = max(0, os_gpu - reported_gpu) if os_gpu is not None else None
    overhead_ram = max(0, os_ram - reported_ram_any) if os_ram is not None else None
    pinned_host = sum(
        a.get('bytes', 0) for r in reports for a in r.get('allocations', [])
        if a.get('host') and 'host' in str(a.get('device', '')).lower()
    ) + sum(
        (r.get('ram_allocated_bytes') or 0) for r in rows
        if r.get('part') in ('experts', 'MoE staging/workspace')
    )
    wddm_spill = max(0, os_gpu_shared - pinned_host) if os_gpu_shared is not None else 0
    if wddm_spill >= 64 * 1024**2:
        rows.append(dict(kind='overhead', layer=-1, part='gpu_shared_spill',
            gpu_bytes=0,
            ram_bytes=wddm_spill,
            ram_allocated_bytes=wddm_spill,
            file_bytes=0, source='windows-pdh-shared', measurement='wddm-shared-spill'))
    if (overhead_gpu or 0) > 0 or (overhead_ram or 0) > 0:
        rows.append(dict(kind='overhead', layer=-1, part='engine_overhead',
            gpu_bytes=overhead_gpu if overhead_gpu is not None else 0,
            ram_bytes=overhead_ram if overhead_ram is not None else 0,
            ram_allocated_bytes=overhead_ram if overhead_ram is not None else 0,
            file_bytes=0, source='os-reconciled', measurement='os-minus-reported'))
    def amount(row,field):
        if field=='ram_allocated_bytes' and row.get('ram_bytes') is not None:return row['ram_bytes']
        return row.get(field)
    tier_layers = {field: ranges(r['layer'] for r in rows if r['kind']=='layers' and r['layer'] >= 0 and (amount(r,field) or 0) > 0) for field in BYTES}
    process['placement'] = {'schema': 'illama.placement.v1', 'state': 'ready',
        'source': 'engine-placement-map' if snapshot else 'engine-live-tensors',
        'sampled_at': snapshot['sampled_ms']/1000 if snapshot else max((r.get('sampled_ms',0) for r in reports),default=0)/1000 or None,
        'boundary': snapshot.get('boundary') if snapshot else 'model-load',
        'rows': rows, 'tier_layers': tier_layers,
        'has_layer_detail':any(r['kind']=='layers' and r['layer']>=0 for r in rows),
        'backing_files':backing_rows(process['components']),
        'reconciliation': {
            'os_gpu_bytes': os_gpu, 'os_gpu_shared_bytes': os_gpu_shared,
            'os_ram_bytes': os_ram, 'os_private_commit_bytes': os_commit,
            'reported_gpu_bytes': reported_gpu, 'reported_ram_bytes': reported_ram_phys,
            'overhead_gpu_bytes': overhead_gpu, 'overhead_ram_bytes': overhead_ram,
            'cache_pool_gpu_bytes': cache_pool_gpu, 'cache_used_gpu_bytes': filled_cache_gpu,
            'all_ram_physical': all_ram_phys,
        },
        'file_tier_semantics': 'engine-file-fallback; OS file cache is separate; backing originals are not offload bytes'}
    if not rows:process['placement']['state']='unavailable'
