"""Optional attachment overrides. Never infer compatibility from a filename."""
from pathlib import Path
import standalone_layout as layout
import json
import sys
import threading
import time
import uuid
from functools import lru_cache

_IMAGE_TOKENS=('<|vision_start|>','<|vision_end|>','<|image_pad|>')
_binding_lock=threading.RLock()


def mmproj_bindings():
    file=layout.ROOT/'connection-data/mmproj-bindings.json'
    try:
        rows=json.loads(file.read_text(encoding='utf-8-sig'))['bindings']
        if not isinstance(rows,list):raise ValueError('bindings must be a list')
        return rows
    except FileNotFoundError:return []
    except (ValueError,KeyError,TypeError) as error:raise ValueError('비전 모듈 연결 등록 파일을 읽지 못했습니다.') from error


def register_mmproj_selection(catalog,model,options):
    """An explicit GGUF projector choice registers the exact body/file pair, not inferred compatibility."""
    value=options.get('mmproj-module')
    if not value or value=='none' or model.get('native_config') or model.get('recipe_base') or model.get('recipe_rows') or model.get('engine','llama')!='llama':return None
    row=next((r for r in library(catalog)['mmproj'] if r['id']==value or value in r['_donors']),None)
    if row is None:raise ValueError('선택한 비전 모듈 파일을 찾을 수 없습니다.')
    base=Path(model['path']).resolve();module=Path(row['path']).resolve()
    if not base.is_file() or not module.is_file():raise ValueError('본체 또는 비전 모듈 파일이 없습니다.')
    with _binding_lock:
        rows=mmproj_bindings()
        found=next((r for r in rows if _path_key(r['base'])==_path_key(base) and _path_key(r['file'])==_path_key(module)),None)
        if found:return found
        record={'base':str(base),'file':str(module),'model_id':model['id'],'module_id':row['id'],
                'source':'user_selection','created_at':time.time(),'inference_verified':False}
        rows.append(record);file=layout.ROOT/'connection-data/mmproj-bindings.json';file.parent.mkdir(parents=True,exist_ok=True)
        temp=file.with_name(file.name+'.'+uuid.uuid4().hex+'.tmp')
        try:
            temp.write_text(json.dumps({'version':1,'bindings':rows},ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(file)
        finally:
            if temp.exists():temp.unlink()
        return record

def _stamp(path):
    st=Path(path).stat()
    return (st.st_size,st.st_mtime_ns)

@lru_cache(maxsize=16)
def _vision_header(path,stamp):
    folder=str(layout.ROOT/'dev/tools')
    if folder not in sys.path:sys.path.insert(0,folder)
    from gguf_reader import GGUFFile
    m=GGUFFile(path).metadata;arch=m.get('general.architecture');tokens=m.get('tokenizer.ggml.tokens',[])
    return {'arch':arch,'projector_type':m.get('clip.projector_type'),
            'width':m.get(str(arch)+'.embedding_length'),'projection_dim':m.get('clip.vision.projection_dim'),
            'image_ids':{token:tokens.index(token) for token in _IMAGE_TOKENS if token in tokens}}

@lru_cache(maxsize=16)
def _vision_vocab(path,stamp):
    value=json.loads(Path(path).read_text(encoding='utf-8'))
    return {token:value.get(token) for token in _IMAGE_TOKENS}

def _mtp_api():
    folder = str(layout.ROOT / 'dev/tools')
    if folder not in sys.path: sys.path.insert(0, folder)
    import mtp_module
    return mtp_module

def native_gguf_modules(cfg):
    """Explicit local registrations bind a module to an exact native base path."""
    args = cfg.get("args", [])
    if "--native" not in args: return {}
    base = Path(args[args.index("--native") + 1]).resolve()
    registry = layout.ROOT / "connection-data/mtp-modules.json"
    try: rows = json.loads(registry.read_text(encoding="utf-8-sig"))["modules"]
    except FileNotFoundError: return {}
    except (ValueError, KeyError, TypeError) as e: raise ValueError("MTP 모듈 등록 파일이 잘못되었습니다.") from e
    result = {}
    for row in rows:
        if Path(layout.asset(row["base"])).resolve() != base: continue
        path = Path(layout.asset(row["file"])).resolve()
        if not path.is_file(): continue
        ident = "gguf:" + row["id"]
        result[ident] = {"path": path, "label": row.get("label", path.name)}
    return result

def resource_identity(path):
    p=Path(path).resolve()
    if not p.exists():raise ValueError('선택한 attachment가 없습니다: '+str(p))
    if p.is_file():
        with p.open('rb') as stream:stream.read(0)
    elif not p.is_dir():raise ValueError('읽을 수 없는 attachment 경로입니다: '+str(p))
    st=p.stat()
    return {'path':str(p),'size':st.st_size,'mtime_ns':st.st_mtime_ns}


def selected_asset(catalog,kind,value):
    row=next((r for r in library(catalog)[kind] if r['id']==value or value in r.get('_donors',[])),None)
    if row is None:raise ValueError('선택한 attachment 파일을 찾을 수 없습니다: '+str(value))
    resource_identity(row['path'])
    return row


def native_module_identity(cfg, options, catalog=None):
    selected=options.get('mtp-module')
    if selected in (None,'none','profile'):return None
    return resource_identity(selected_asset(catalog,'mtp',selected)['path'])


@lru_cache(maxsize=16)
def _ple_header(path, stamp):
    folder = str(layout.ROOT / 'dev/tools')
    if folder not in sys.path: sys.path.insert(0, folder)
    from gguf_reader import GGUFFile
    g = GGUFFile(path)
    t = next((t for t in g.tensors if t.name == 'per_layer_token_embd.weight'), None)
    return g.metadata, t, g.data_start


def native_ple_check(cfg, path):
    """Match the engine's PLE contract using headers, without reading table payloads."""
    args = cfg.get('args', [])
    if '--native' not in args: raise ValueError('네이티브 본체 경로가 없습니다.')
    base = Path(args[args.index('--native') + 1]).resolve()
    path = Path(path).resolve()
    if not path.is_file(): raise ValueError('선택한 PLE 파일이 없습니다: ' + str(path))
    bm, _, _ = _ple_header(str(base), _stamp(base))
    pm, tensor, offset = _ple_header(str(path), _stamp(path))
    arch = bm.get('general.architecture')
    if arch != 'qwen4exp' or not bm.get(arch + '.ple.layers'):
        raise ValueError('이 본체는 Qwen Flash Next PLE 구조가 아닙니다.')
    sizes = bm.get(arch + '.ple.head_vocab_sizes', [])
    offsets = bm.get(arch + '.ple.head_offsets', [])
    width = bm.get(arch + '.embedding_length_per_layer_input')
    required = max((offset + size for offset, size in zip(offsets, sizes)), default=0)
    # GGUF tables may pad the final head to 256 rows (the shipped IQ3_S table does).
    rows_ok = tensor is not None and len(tensor.shape) == 2 and required <= tensor.shape[1] <= ((required + 255) // 256) * 256
    if not sizes or len(sizes) != len(offsets) or width != 160 or not rows_ok or tensor.shape[0] != width:
        raise ValueError('PLE 테이블 크기와 본체의 PLE 메타데이터가 다릅니다.')
    if tensor.type_name not in ('IQ4_NL', 'Q5_0', 'Q5_1', 'Q8_0', 'Q4_0', 'BF16', 'I8'):
        raise ValueError('현재 엔진이 지원하지 않는 PLE 양자화입니다: ' + tensor.type_name)
    if tensor.type_name == 'I8':
        import math
        scale = pm.get('illama.ple.scale', 0)
        if pm.get('illama.ple.format') != 'f8_e4m3' or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
            raise ValueError('FP8 PLE 형식 또는 스케일이 올바르지 않습니다.')
    for key, value in bm.items():
        if (key.startswith(arch + '.ple.') or key == arch + '.embedding_length_per_layer_input') and key in pm and pm[key] != value:
            raise ValueError('PLE 메타데이터가 본체와 다릅니다: ' + key)
    size = tensor.expected_bytes()
    if size is None or tensor.offset < 0 or offset + tensor.offset + size > path.stat().st_size:
        raise ValueError('PLE 테이블 데이터가 불완전합니다.')
    return {'path': str(path), 'size': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns}


def native_ple_identity(cfg, options, catalog=None):
    selected=options.get('engram-module')
    if selected=='none':return None
    if selected:return resource_identity(selected_asset(catalog,'engram',selected)['path'])
    args=cfg.get('args',[])
    if '--ple-gguf' not in args:return None
    default=Path(args[args.index('--ple-gguf')+1])
    if default.exists():return resource_identity(default)
    return resource_identity(layout.ROOT/'models/attachments/engram'/default.name)


def settings_controls(kind):
    """Editable controls; delegated to the unified illama_engine registry."""
    import illama_engine
    return illama_engine.settings_controls(kind)


def native_cpu_threads(cfg, options):
    value=options.get('threads',options.get('mmproj-threads'))
    if value is None:
        args=cfg.get('args',[])
        value=int(args[args.index('--pool-workers')+1]) if '--pool-workers' in args else 2
    if type(value) is not int or not 1 <= value <= 256:
        raise ValueError('CPU 스레드는 1~256 정수여야 합니다.')
    return value


def native_vision(cfg, options, catalog=None):
    """Resolve native vision encoder config without materializing MTP caches."""
    selected = options.get("mmproj-module")
    vision_overrides = bool(cfg.get("vision")) and any(k in options for k in ("mmproj-device", "threads", "mmproj-threads"))
    if selected == "none": return None
    if selected or vision_overrides:
        if selected:
            row = next((r for r in library(catalog)["mmproj"] if r["id"] == selected or selected in r["_donors"]), None)
            if row is None: raise ValueError("선택한 mmproj 파일을 찾을 수 없습니다.")
            projector = row["path"]
        else:
            projector = cfg["vision"]["mmproj"]
        default_device = "cuda" if cfg.get("vision", {}).get("gpu") else "cpu"
        return native_vision_config(cfg, projector, options.get("mmproj-device", default_device), native_cpu_threads(cfg, options))
    return cfg.get("vision")


def prepare_native(cfg, options, catalog=None):
    """Materialize before unloading the currently running model; never edit the profile."""
    identity = native_module_identity(cfg, options, catalog)
    import expert_ranks
    cfg = expert_ranks.native_config(cfg, options.get('rank-module'))
    ple = native_ple_identity(cfg, options, catalog)
    selected = options.get("mmproj-module")
    vision_overrides = bool(cfg.get("vision")) and any(k in options for k in ("mmproj-device", "threads", "mmproj-threads"))
    if identity is None and not selected and not vision_overrides and ple is None and 'engram-module' not in options: return cfg
    result = dict(cfg, args=list(cfg["args"]))
    if options.get('engram-module')=='none':
        args=result['args']
        if '--ple-gguf' in args:
            i=args.index('--ple-gguf');del args[i:i+2]
        if '--no-ple' not in args:args.append('--no-ple')
    if ple:
        args = result['args']
        if '--no-ple' in args: args.remove('--no-ple')
        if '--ple-gguf' in args: args[args.index('--ple-gguf') + 1] = ple['path']
        else: args.extend(['--ple-gguf', ple['path']])
    if selected == "none": result.pop("vision", None)
    elif selected or vision_overrides:
        result["vision"] = native_vision(cfg, options, catalog)
    if identity is None: return result
    selected_mtp = options.get('mtp-module')
    mtp_row = selected_asset(catalog, 'mtp', selected_mtp) if selected_mtp not in (None, 'none', 'profile') else None
    args = result["args"]
    if mtp_row and mtp_row.get('method') in ('dflash', 'draft-dflash'):
        if '--native' in args:
            base = Path(args[args.index('--native') + 1]).resolve()
            bm, _, _ = _ple_header(str(base), _stamp(base))
            dm, _, _ = _ple_header(str(identity["path"]), _stamp(Path(identity["path"])))
            b_arch = bm.get('general.architecture', '')
            b_embd = bm.get(b_arch + '.embedding_length')
            d_embd = dm.get('dflash.embedding_length')
            if b_embd and d_embd and b_embd != d_embd:
                raise ValueError(f'선택한 DFlash 모듈(embd={d_embd})이 본체 모델(embd={b_embd})과 호환되지 않습니다.')
        while "--mtp" in args:
            i = args.index("--mtp"); del args[i:i+2]
        if "--dflash" in args: args[args.index("--dflash") + 1] = str(identity["path"])
        else: args.extend(["--dflash", str(identity["path"])])
        return result
    while "--dflash" in args:
        i = args.index("--dflash"); del args[i:i+2]
    folder = _mtp_api().ensure_cache(Path(identity["path"]), layout.ROOT / "connection-data/cache/mtp")
    if "--mtp" in args: args[args.index("--mtp") + 1] = str(folder)
    else: args.extend(["--mtp", str(folder)])
    return result


def native_vision_config(cfg, projector, device="cpu", threads=2):
    """Build the selected encoder command; module/body compatibility belongs to the engine."""
    if type(threads) is not int or not 1<=threads<=256:raise ValueError('이미지 인코딩 스레드는 1~256 정수여야 합니다.')
    if device not in ('cpu','cuda'):raise ValueError('이미지 인코딩 장치는 cpu 또는 cuda여야 합니다.')
    args=cfg.get('args',[])
    if '--native' not in args:raise ValueError('네이티브 본체 경로가 없습니다.')
    base=Path(args[args.index('--native')+1]).resolve()
    projector=resource_identity(projector)['path']
    exe=layout.ROOT/'bin/illama.exe'
    resource_identity(exe)
    return {'exe':str(exe),'mmproj':projector,'model':str(base),'gpu':device=='cuda','threads':threads}


KEYS = ('mtp-module', 'mmproj-module', 'engram-module', 'rank-module')

def compatible(base, donor):
    # Kept for old callers; an explicitly selected donor is no longer matched to its body.
    return bool(donor)


def donor_model(catalog, ident):
    return getattr(catalog,'attachment_models',{}).get(ident) or catalog.get(ident)


def _legacy_apply(catalog, model, options):
    return apply(catalog, model, options)


# One shared library; the selected model affects badges, never which assets are visible.
def _path_key(value):
    return str(Path(value).resolve()).casefold()


def library(catalog):
    import hashlib
    import preset_resources
    groups = {kind: {} for kind in ('mtp', 'mmproj', 'engram')}
    def add(kind, path, ident=None, label=None, donor=None, base=None, native=False, method=None):
        path = Path(layout.asset(str(path), layout.ROOT)).resolve()
        if not path.exists(): return
        key = _path_key(path)
        row = groups[kind].setdefault(key, {'id':ident or 'asset:' + hashlib.sha256(key.encode()).hexdigest()[:24],
            'label':label or path.name, 'path':str(path), 'method':method or kind, '_donors':[], '_bases':[], '_native':native})
        if ident and ident.startswith('gguf:'): row.update(id=ident, _native=True)
        if method and (donor or base): row['method']=method
        if donor and donor not in row['_donors']: row['_donors'].append(donor)
        if base and _path_key(base) not in row['_bases']: row['_bases'].append(_path_key(base))
        return row
    models = catalog.refresh() if catalog is not None else {}
    donors=getattr(catalog,'attachment_models',models) if catalog is not None else models
    for donor in donors.values():
        if donor.get('recipe_base'): continue
        if donor.get('draft_path'): add('mtp', donor['draft_path'], ident=donor['id'], donor=donor['id'], base=donor['path'], method=donor.get('draft_type','draft'))
        if donor.get('projector'): add('mmproj', donor['projector'], ident=donor['id'], donor=donor['id'], base=donor['path'])
    registry = layout.ROOT/'connection-data/mtp-modules.json'
    try: registrations = json.loads(registry.read_text(encoding='utf-8-sig')).get('modules',[])
    except FileNotFoundError: registrations=[]
    for row in registrations:
        add('mtp', row['file'], ident='gguf:'+row['id'], label=row.get('label'), base=layout.asset(row['base'],layout.ROOT), native=True, method='native-mtp')
    # Keep legacy directories discoverable during migration. No filename-based compatibility claims.
    for kind, folders in {'mtp':('mtp','dflash','dspark'), 'mmproj':('mmproj',), 'engram':('engram',)}.items():
        for folder in folders:
            root=layout.ROOT/'models/attachments'/folder
            if kind=='engram':
                if root.is_dir():
                    for candidate in [root,*sorted(root.rglob('*'))]:
                        if preset_resources.engram_kind(candidate): add(kind,candidate)
            elif root.is_dir():
                for path in sorted(root.rglob('*.gguf')):
                    add(kind,path,method=folder if folder in ('dflash','dspark') else kind)
    # Profiles contain checkpoint-bound DSpark and Engram resources, not additional chat models.
    try: profiles=json.loads((layout.ROOT/'connection-data/connections.json').read_text(encoding='utf-8-sig')).get('profiles',{}).values()
    except (FileNotFoundError,ValueError): profiles=[]
    for cfg in profiles:
        base=layout.asset(cfg.get('model',''),layout.ROOT)
        for path in cfg.get('engram',[]): add('engram',path,base=base,method='ds41-engram')
        if cfg.get('draft-sidecar'): add('mtp',cfg['draft-sidecar'],base=base,method='dspark')
        if base:
            parent=Path(base).parent
            if parent.is_dir():
                folders=[parent]+[p for p in parent.parent.iterdir() if p.is_dir()]
                for folder in folders:
                    for path in folder.glob('*dspark*draft*.gguf'): add('mtp',path,base=base,method='dspark')
    import expert_ranks
    for row in mmproj_bindings():
        add('mmproj',layout.asset(row['file'],layout.ROOT),base=layout.asset(row['base'],layout.ROOT))
    return {**{kind:list(rows.values()) for kind,rows in groups.items()}, 'rank':expert_ranks.inventory()}


def _status(model, kind, row):
    if kind=='rank':
        try:
            import expert_ranks
            expert_ranks.validate_target(row['id'],model['path'])
            return 'compatible',''
        except (ValueError,OSError) as e:return 'incompatible',str(e)
    try:resource_identity(row['path'])
    except (ValueError,OSError) as e:return 'missing',str(e)
    return 'unchecked',''


def view(catalog, model):
    result={'supported':True,'mtp_supported':True,'mmproj_supported':True,'engram_supported':True,
        'note':'', 'default_rank':'auto', 'current_rank':'자동', 'default_mtp':'none','default_mmproj':'none','default_engram':'none',
        'current_mtp':Path(model['draft_path']).name if model.get('draft_path') else '내장 MTP' if model.get('mtp') else '없음',
        'current_mmproj':Path(model['projector']).name if model.get('projector') else '없음','current_engram':'없음'}
    result['mmproj_registration_supported']=not model.get('native_config') and not model.get('recipe_base') and not model.get('recipe_rows') and model.get('engine','llama')=='llama'
    vision_base = (catalog.get(model['recipe_base']) or model) if model.get('recipe_base') and catalog else model
    result['mmproj_devices']=['cpu','cuda'] if vision_base.get('engine','llama') in ('llama','moe') else []
    result['default_mmproj_device']='cpu' if vision_base.get('native_config') else 'cuda'
    result['mmproj_threads_shared']=bool(result['mmproj_devices'])
    result['mmproj_load_modes']=['sequential','resident'] if result['mmproj_devices'] else []
    result['default_mmproj_load_mode']='sequential'
    for kind, rows in library(catalog).items():
        result[kind]=[]
        if kind=='rank':result[kind].append({'id':'auto','label':'자동 / 기존 설정','compatibility':'compatible','reason':''})
        for row in rows:
            # mmproj/Engram pickers are exactly their managed folder inventory.
            # Keep legacy profile resources in the internal resolver, not the menu.
            if kind in ('mmproj','engram'):
                folder=(layout.ROOT/'models/attachments'/kind).resolve()
                # A managed directory junction (DeepSeek's large Engram store)
                # belongs in the picker although its canonical target is elsewhere.
                aliases = {str(p.resolve()).casefold(): p.name for p in folder.iterdir()} if kind == 'engram' and folder.is_dir() else {}
                resolved = Path(row['path']).resolve()
                linked = any(resolved.is_relative_to(Path(path)) for path in aliases if Path(path).is_dir())
                if not resolved.is_relative_to(folder) and _path_key(row['path']) not in aliases and not linked: continue
            state,reason=_status(model,kind,row)
            label=aliases.get(_path_key(row['path']),Path(row['path']).name) if kind=='engram' else Path(row['path']).name
            result[kind].append({k:v for k,v in row.items() if not k.startswith('_')} | {'label':label,'compatibility':state,'reason':reason})
            default_path=model.get('draft_path') if kind=='mtp' else model.get('projector') if kind=='mmproj' else None
            if default_path and _path_key(default_path)==_path_key(row['path']): result['default_'+kind]=row['id']
            if kind=='engram' and model.get('engine')=='moe' and _path_key(model.get('path','')) in row['_bases']:
                result['default_engram']=row['id'];result['current_engram']=Path(row['path']).name
    if model.get('engine')=='moe':
        import illama_vision
        cfg=illama_vision.ds_config()
        if cfg:
            selected=next((x for x in result['mmproj'] if _path_key(x['path'])==_path_key(cfg['weights'])),None)
            if selected:result.update(default_mmproj=selected['id'],current_mmproj=Path(cfg['weights']).name)
        drafts=[x for x in result['mtp'] if x.get('method')=='dspark' and x.get('compatibility')=='compatible']
        if len(drafts)==1:result.update(default_mtp=drafts[0]['id'],current_mtp=drafts[0]['label'])
    if model.get('native_config'):
        native_cfg=layout.load_native(model['native_config']);args=native_cfg['args']
        try: ple = native_ple_identity(native_cfg, {})
        except (ValueError, OSError, KeyError): ple = None
        if ple:
            selected_ple = next((x for x in result['engram'] if Path(x['path']).samefile(ple['path'])), None)
            if selected_ple: result.update(default_engram=selected_ple['id'],current_engram=selected_ple['label'])
        projector=native_cfg.get('vision',{}).get('mmproj')
        selected=next((x for x in result['mmproj'] if projector and _path_key(x['path'])==_path_key(projector)),None)
        if selected:result.update(default_mmproj=selected['id'],current_mmproj=selected['label'])
        if '--mtp' in args:
            result['default_mtp']='profile'
            rt=Path(args[args.index('--mtp')+1])
            result['mtp'].insert(0,{'id':'profile','label':rt.parent.name+'/'+rt.name,'compatibility':'compatible','reason':'기존 프로필의 MTP 실행 경로'})
    elif model.get('mtp'):
        result['default_mtp']=model['id']
        result['mtp'].insert(0,{'id':model['id'],'label':'내장 MTP','compatibility':'compatible','reason':'본체에 포함된 MTP'})
    return result


def validate_selection(catalog, model, options):
    # Saving a choice is deliberately distinct from claiming it can be executed.
    rows=view(catalog,model)
    for key in KEYS:
        if key not in options: continue
        value=options[key]; kind=key.removesuffix('-module')
        if not isinstance(value,str) or not value or len(value)>512: raise ValueError('올바른 모듈을 선택하십시오.')
        if kind=='rank' and value in ('auto','none'):continue
        if value=='none': continue
        if not any(row['id']==value for row in rows[kind]):
            if any(row['id']==value for row in library(catalog)[kind]): continue  # preserve existing registered overrides outside the picker
            # Older saved donor IDs remain aliases after physical-file deduplication.
            donor=donor_model(catalog,value) if catalog else None
            if not donor or not (kind=='mtp' and (donor.get('draft_path') or donor.get('mtp')) or kind=='mmproj' and donor.get('projector')):
                raise ValueError('선택한 모듈을 찾을 수 없습니다. 목록을 새로고침하십시오: '+value)
    return True


def apply(catalog, model, options):
    if model.get('recipe_rows'):options={k:v for k,v in options.items() if k not in KEYS}
    result=dict(model)
    projector=(model.get('recipe_components') or {}).get('projector')
    if projector:
        if projector=='none':result['projector']=None
        else:
            import preset_modules
            result['projector']=preset_modules.resolve(catalog,projector,'mmproj')[0]['path']
    rank=options.get('rank-module')
    if rank not in (None,'','auto','none'):
        import expert_ranks
        rank_path = expert_ranks.materialize(rank,'native' if model.get('native_config') else 'moe' if model.get('engine')=='moe' else 'llama',model['path'])
        if rank_path:
            result['expert_rank_path'] = rank_path
    for kind in ('mtp','mmproj','engram'):
        key=kind+'-module'
        if key not in options:continue
        value=options[key]
        if value=='none':
            if kind=='mtp':
                for k in ('draft_path','draft_type','draft_arch','qfn_mtp_module'):result.pop(k,None)
                result['mtp']=False
            elif kind=='mmproj':result['projector']=None
            else:result['engram_path']=None
            continue
        if kind=='mtp' and value=='profile' and model.get('native_config'):continue
        if kind=='mtp' and value==model.get('id') and model.get('mtp'):continue
        row=selected_asset(catalog,kind,value)
        if kind=='mmproj':result['projector']=row['path'];continue
        if kind=='engram':
            if not model.get('native_config') and model.get('engine')!='moe':result['engram_path']=row['path']
            continue
        if model.get('native_config') or model.get('engine')=='moe':continue
        if hasattr(catalog,'header'):
            import model_references
            projector=result.get('projector')
            result=model_references.row_output(catalog,result,{'module':row['id']})
            result['projector']=projector
        else:
            for k in ('draft_path','draft_type','draft_arch','qfn_mtp_module'):result.pop(k,None)
            result.update(draft_path=row['path'],draft_type='draft-dflash' if row.get('method') in ('dflash','draft-dflash') else 'draft-mtp',mtp=False)
    return result


def ds_profile(catalog, cfg, options):
    result=dict(cfg)
    model={'path':cfg.get('model',''),'engine':'moe'}
    entries=library(catalog)
    for key in KEYS:
        if key=='rank-module':continue
        if key not in options:continue
        value=options[key];kind=key.removesuffix('-module')
        if value=='none':
            if kind=='mtp': result.update(speculation='off' if cfg.get('speculation')=='off' else 'lookup', **{'draft-sidecar':''})
            if kind=='engram': result['engram']=[]
            continue
        row=next((r for r in entries[kind] if r['id']==value or value in r['_donors']),None)
        if row is None: raise ValueError('선택한 모듈이 없습니다: '+str(value))
        resource_identity(row['path'])
        if kind=='mmproj':continue  # deepseek_vision.config consumes the same selected ID
        if kind=='engram': result['engram']=[row['path']]
        else: result.update(speculation='off' if cfg.get('speculation')=='off' else 'hybrid', **{'draft-sidecar':row['path']})
    import expert_ranks
    return expert_ranks.ds_config(result, options.get('rank-module'))
