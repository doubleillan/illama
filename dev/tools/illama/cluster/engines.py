"""Single-PC models behind the manager's application API (19440/v1): every local GGUF whose architecture is not the
native two-PC DeepSeek path (qwen35, qwen4exp, gemma4, muse-glimmer, raon1, ...) runs in the same illama engine binary
through its llama.cpp model code (`illama serve`, the llama.cpp server), started on loopback for the selected model.

One backend model is loaded at a time, and the DeepSeek session is unloaded first (they share the GPU).  The server
listens on 127.0.0.1 only; requests and the streamed answer pass through unchanged apart from the model id, and the
final chunk gains the same x_illama.measurement (queue / load wait) the native engine reports.
"""
from standalone_layout import ROOT as INSTALL_ROOT
import json
import sys
import copy
import re
import os
from pathlib import Path
import socket
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.request
import standalone_layout as layout
import inference_policy
import preset_modules
import model_references
import model_modules
import preset_resources

# architectures that are not chat models on their own (vision projectors, draft heads)
NOT_CHAT = {'clip', 'dflash', 'mtp', 'qwen4exp-mtp', 'deepseek41-dflash-draft', 'gemma4-assistant'}
# architectures with an engine of their own (not `illama serve`): their files are models of the catalog (layer layouts
# place them like any other) that this backend does not serve
OWN_ENGINE = {'deepseek41': 'moe'}
# Inkling runs on the single-PC server. The layer-stage runner lacks its recurrent graph.
SOLO_ONLY = model_references.INKLING_ARCHS
DEFAULT_SERVER = INSTALL_ROOT / 'bin' / 'illama.exe'   # `illama serve ...`
RAON_NANO_SERVER = INSTALL_ROOT / 'runtime/raon-nano' / 'llama-server.exe'


def server_command(model, default_server):
    # Raon nano has a distinct upstream architecture absent from the common engine.
    # Keep every existing architecture on its original binary and subcommand.
    return [str(RAON_NANO_SERVER)] if model.get('arch') == 'raon1nano' else [str(default_server), 'serve']


OLLAMA = Path(os.environ.get('OLLAMA_MODELS') or Path.home() / '.ollama' / 'models')
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
SPLIT = re.compile(r'-(\d{5})-of-\d{5}$')   # llama.cpp's split GGUF names: <model>-00001-of-00002.gguf


def gguf_header(path):
    """general.architecture, general.name, <arch>.context_length / block_count and an illama stage file's layer range
    (illama.stage.lo/hi) - header only (no tensor data is read)."""
    with open(path, 'rb') as f:
        if f.read(4) != b'GGUF': return None
        r = lambda fmt: struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]
        s = lambda: f.read(r('Q')).decode('utf-8', 'replace')
        sizes = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
        def skip_or_read(t):
            if t == 8: return s()
            if t == 9:
                et, n = r('I'), r('Q')
                if et == 8:
                    for _ in range(n): f.seek(r('Q'), 1)
                elif n:
                    f.seek(n * struct.calcsize('<' + sizes[et]), 1)
                return None
            return struct.unpack('<' + sizes[t], f.read(struct.calcsize('<' + sizes[t])))[0]
        r('I'); n_tensors=r('Q'); meta = {}
        for _ in range(r('Q')):
            key = s(); meta[key] = skip_or_read(r('I'))
        expert_tensor=False;engram_tensor=False
        for _ in range(n_tensors):
            name=s(); dims=r('I');f.seek(8*dims+4+8,1)
            expert_tensor |= bool(re.search(r'ffn_(?:up|down|gate|gate_up)_(?:ch)?exps',name))
            engram_tensor |= 'per_layer_token_embd' in name or 'engram' in name.lower()
    arch = meta.get('general.architecture')
    experts=meta.get(f'{arch}.expert_count',meta.get('deepseek41.n_routed_experts'))
    structure='moe' if expert_tensor or isinstance(experts,int) and experts>0 else 'dense' if n_tensors or experts==0 else 'unknown'
    return {'structure':structure,'expert_count':experts,'engram_embedded':engram_tensor,'header_schema':3,'arch': arch, 'name': meta.get('general.name'), 'size': meta.get('general.size_label'),
            'draft_variant': 'draft-dspark' if arch == 'dflash' and meta.get('dflash.dspark.markov_rank') else None,
            'draft_target_width': meta.get('gemma4-assistant.embedding_length_out') if arch=='gemma4-assistant' else None,
            'context': meta.get(f'{arch}.context_length'), 'layers': meta.get(f'{arch}.block_count'),
            'embedding_length': meta.get(f'{arch}.embedding_length'),
            'mtp': meta.get(f'{arch}.nextn_predict_layers') or 0,   # MTP (NextN) layers carried in the model file
            'ds_layers': meta.get('deepseek41.num_hidden_layers'),   # DeepSeek V4.1 names its layer count so
            'stage': (meta['illama.stage.lo'], meta['illama.stage.hi']) if 'illama.stage.lo' in meta else None}


def deepseek_part(path):
    """Which part of DeepSeek V4.1 a GGUF holds: 'front' (layers 0..split), 'back' (split..end), 'full', or None (not
    a DeepSeek V4.1 file / unreadable), with the layer range."""
    try: head = gguf_header(path)
    except (OSError, struct.error): return None, None
    if not head or head['arch'] != 'deepseek41': return None, None
    if not head['stage']: return 'full', (0, head['layers'])
    lo, hi = head['stage']
    return ('front' if lo == 0 else 'back'), (lo, hi)


def ollama_models(store=None):
    """name:tag -> (model blob, projector blob or None) from Ollama's manifests."""
    found = {}
    store = Path(store) if store is not None else OLLAMA
    root = store / 'manifests'
    if not root.is_dir(): return found
    for manifest in root.rglob('*'):
        if not manifest.is_file(): continue
        try: layers = json.loads(manifest.read_text(encoding='utf-8')).get('layers', [])
        except (OSError, ValueError): continue
        blob = lambda kind: next((Path(layout.asset(str(store / 'blobs' / l['digest'].replace(':', '-')))) for l in layers
                                  if l.get('mediaType') == 'application/vnd.ollama.image.' + kind), None)
        model = blob('model')
        if not model or not model.is_file(): continue
        parts = manifest.relative_to(root).parts   # registry / namespace / name / tag
        name = parts[-2] if parts[-3] == 'library' else parts[-3] + '/' + parts[-2]
        params={}
        try:
            if (p:=blob('params')):params=json.loads(p.read_text(encoding='utf-8'))
        except (OSError,ValueError):pass
        found[f'{name}:{parts[-1]}'] = (model, blob('projector'), blob('draft'),params)
    return found


def canonical_model_id(model_id):
    # Compatibility for saved chats and layer references, never additional catalog rows.
    try:
        aliases = json.loads((layout.ROOT/'connection-data/model-aliases.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return model_id
    return aliases.get(model_id, model_id) if isinstance(aliases, dict) else model_id


def recipe_models(models, presets, internal=None):
    """Named execution recipes reference existing models, never new weight files."""
    result = dict(models)
    for ident, recipe in presets.items():
        base = (internal or {}).get(recipe.get('base_model')) or models.get(canonical_model_id(recipe.get('base_model')))
        if not base or base.get('recipe_base'): continue
        result[ident] = dict({k:v for k,v in base.items() if k!='native_config'}, id=ident, name=recipe['name'], source='chimera', size='프리셋', recipe_base=recipe['base_model'],
                             projector=None, draft_path=None, mtp=False, recipe_components={},
                             recipe_rows=preset_modules.rows_with_modules([dict(r,model=r.get('model') or recipe['base_model']) for r in recipe.get('rows',[])],recipe.get('components')))
    return result


def model_folder(path):
    """The visible immediate models/ child defines identity; existing junctions count.

    Do not resolve the junction to an unrelated external spelling. Registry aliases
    must first pass through layout.asset, which restores their managed models/ path.
    """
    p = Path(os.path.abspath(str(path)))
    root = Path(os.path.abspath(str(layout.ROOT / 'models')))
    try: parts = p.relative_to(root).parts
    except ValueError: return None
    if len(parts) < 2 or parts[0].casefold() in {'.registry', 'attachments'}: return None
    if p.suffix.lower() != '.gguf' or not (root / parts[0]).is_dir(): return None
    split = SPLIT.search(p.stem)
    if split and split.group(1) != '00001': return None
    return parts[0]


def folder_catalog(models):
    """One folder = one visible model. Never guess among independent body files."""
    groups = {}
    for ident, model in models.items():
        folder = model_folder(model['path'])
        if folder: groups.setdefault(folder, []).append((ident, model))
    result, aliases, warnings = {}, {}, []
    for folder, rows in groups.items():
        native = [row for row in rows if row[1].get('native_config')]
        registered = [row for row in rows if row[1].get('source') == 'ollama']
        choices = native or registered or rows
        paths = {os.path.normcase(os.path.abspath(row[1]['path'])) for row in choices}
        stages = sorted(choices, key=lambda row:(row[1].get('file_layers') or [999999])[0])
        segmented = (len(paths)>1 and all(row[1].get('engine')=='moe' and row[1].get('file_layers') for row in stages)
                     and stages[0][1]['file_layers'][0]==0
                     and all(a[1]['file_layers'][1]==b[1]['file_layers'][0] for a,b in zip(stages,stages[1:])))
        if segmented:
            stage_members=[{'id':ident,'path':m['path'],'layers':m['file_layers']} for ident,m in stages]
            choices=[stages[0]]
        if len(paths) != 1 and not segmented:
            warnings.append({'folder': folder, 'reason': '독립 GGUF 본체가 여러 개입니다. 실행할 본체를 명시 등록해야 합니다.',
                             'files': sorted(paths)})
            continue
        # Same body aliases may add different attachments. Preserve registered defaults.
        ident, chosen = sorted(choices, key=lambda row: (-bool(row[1].get('projector'))-bool(row[1].get('draft_path')), row[0]))[0]
        chosen = dict(chosen, id=folder, name=folder, metadata_name=chosen.get('name'))
        for _, donor in choices:
            if not chosen.get('projector') and donor.get('projector'): chosen['projector']=donor['projector']
            if not chosen.get('draft_path') and donor.get('draft_path'):
                chosen.update({k:donor[k] for k in ('draft_path','draft_arch','draft_type') if k in donor})
        if segmented: chosen['stage_members']=stage_members
        result[folder]=chosen
        for old, row in rows:
            if segmented: continue  # retain exact stage IDs internally, never alias back to front
            if os.path.normcase(os.path.abspath(row['path'])) in paths: aliases[old]=folder
    return result, aliases, warnings


class Catalog:
    """The local models the backend can serve, keyed by an API model id."""
    def __init__(self, extra=(), cache=None):
        # extra: folders (or files) scanned besides Ollama's store, as (path, source) or a plain path ('file')
        # cache: a JSON file keeping each GGUF header by (size, mtime), so a new process does not read them all again
        self.extra = [e if isinstance(e, tuple) else (e, 'file') for e in extra]
        self.models, self.checked = {}, 0
        self.recipe_source = lambda: {}
        self.lock = threading.Lock()
        self.cache = Path(cache) if cache else None
        try: self.heads = json.loads(self.cache.read_text(encoding='utf-8')) if self.cache and self.cache.is_file() else {}
        except (OSError, ValueError): self.heads = {}

    def header(self, path):
        """The file's header, read again only when its size or modification time changed."""
        st = path.stat()
        stamp = [st.st_size, st.st_mtime_ns]
        kept = self.heads.get(str(path))
        if kept and kept[0] == stamp:
            head = kept[1]
            if head is None or (head.get('header_schema') == 3 and (head.get('arch') != 'dflash' or 'draft_variant' in head)):
                return head
        head = gguf_header(path)
        self.heads[str(path)] = [stamp, head]
        return head

    def refresh(self, force=False):
        with self.lock:
            if not force and time.monotonic() - self.checked < 30: return recipe_models(self.models, self.recipe_source(),getattr(self,'internal_stage_models',{}))
            records, before = [], json.dumps(self.heads, sort_keys=True)
            manifests={}
            for store in layout.ollama_stores(): manifests.update(ollama_models(store))
            manifests = {k:v for k,v in manifests.items() if model_folder(v[0])}
            entries = [(k, m, p, 'ollama') for k, (m, p, draft, params) in manifests.items()]
            registered_paths = {os.path.normcase(str(v[0])) for v in manifests.values()}
            root = layout.ROOT / 'models'
            folders = sorted(p for p in root.iterdir() if p.is_dir() and p.name.casefold() not in {'.registry','attachments'}) if root.is_dir() else []
            for path in folders:
                source = 'file'
                files = sorted(path.rglob('*.gguf')) if path.is_dir() else [path]
                for f in files:
                    # Attachments, retained original conversions and registry records are not chat entries.
                    if any(part in {'.registry', 'attachments', 'archive', 'source', 'original'} for part in f.parts): continue
                    if os.path.normcase(str(f)) in registered_paths: continue
                    split = SPLIT.search(f.stem)
                    if not f.is_file() or not model_folder(f): continue   # a split model: its first file
                    entries.append((f.stem[:split.start()] if split else f.stem, f, None, source))
            for key, path, projector, source in entries:
                try:
                    head = self.header(path)
                except (OSError, struct.error): continue
                if not head or not head['arch'] or head['arch'] in NOT_CHAT: continue
                model = {'id': key, 'path': str(path), 'projector': str(projector) if projector else None,
                               'arch': head['arch'], 'name': head['name'], 'size': head['size'], 'source': source,
                               'context_length': head['context'], 'mtp': bool(head.get('mtp')),
                               'placement': 'solo-only' if head['arch'] in SOLO_ONLY else 'solo'}
                if head.get('stage'):
                    model['file_layers']=list(head['stage'])
                if head['arch'] in OWN_ENGINE:   # its own engine; a stage file holds only its own layers
                    model.update(engine=OWN_ENGINE[head['arch']], file_layers=list(head['stage']) if head.get('stage') else None)
                if source == 'ollama':
                    _, _, draft, params = manifests[key]
                    model['parameters']=params
                    if draft and draft.is_file():
                        header=self.header(draft) or {}
                        model.update(draft_path=str(draft), draft_arch=header.get('arch'),
                                     draft_type=model_references.draft_type_for(head['arch'], header))
                records.append(model)
            # Import native expert/PLE profiles as models of this engine, not another server.
            native = layout.ROOT / 'connection-data/native-profiles'
            for p in sorted(native.glob('*.json')):
                cfg=layout.load_native(p);args=cfg.get('args',[])
                if '--native' not in args:continue
                path=Path(args[args.index('--native')+1])
                if not path.is_file() or not model_folder(path):continue
                head=self.header(path)
                if not head or not head.get('arch') or head['arch'] in NOT_CHAT: continue
                records = [m for m in records if m['path'] != str(path)]
                key=cfg['model_name']
                records.append({'id':key,'path':str(path),'projector':None,'arch':head['arch'],'name':head['name'],
                    'size':head['size'],'source':'native','context_length':head['context'],'placement':'solo',
                    'native_config':str(p)})
            # Preserve the old lookup for duplicate stems (the last file in scan
            # order), while retaining every body for grouping by its own folder.
            folder_names = {folder.name for folder in folders}
            last_by_id = {m['id']: m for m in records}
            models = {}
            for model in records:
                key = model['id']
                if (model is not last_by_id[key] or
                        (key in folder_names and key != model_folder(model['path']))):
                    key = '@file/' + Path(model['path']).relative_to(root).as_posix()
                    model = dict(model, id=key)
                models[key] = model
            # A draft is a companion to its target model, never a chat model by itself.
            for key,m in list(models.items()):
                if Path(m['path']).name=='raon-1-mini-preview-Q4_K_M.gguf':
                    draft=Path(layout.asset(str(Path(m['path']).with_name('dflash-raon-1-mini-preview-Q8_0.gguf'))))
                    if draft.is_file():models[key+'-dflash']={**m,'id':key+'-dflash','draft_path':str(draft)}
            # Local display labels do not rewrite content-addressed GGUF metadata.
            try:
                labels = json.loads((INSTALL_ROOT / 'connection-data/model-display-names.json').read_text(encoding='utf-8-sig'))
            except (OSError, ValueError):
                labels = {}
            if isinstance(labels, dict):
                for key, label in labels.items():
                    if key in models and isinstance(label, str) and label.strip():
                        models[key]['name'] = label.strip()
            self.attachment_models = models
            models, self.folder_aliases, self.discovery_warnings = folder_catalog(models)
            self.internal_stage_models = {ident:m for ident,m in self.attachment_models.items() if m.get('engine')=='moe' and m.get('file_layers') and model_folder(m['path']) in models}
            self.models, self.checked = models, time.monotonic()
            if self.cache and json.dumps(self.heads, sort_keys=True) != before:
                try:
                    self.cache.parent.mkdir(parents=True, exist_ok=True)
                    self.cache.write_text(json.dumps(self.heads), encoding='utf-8')
                except OSError: pass   # only a speed-up
            return recipe_models(models, self.recipe_source(),self.internal_stage_models)

    def reference(self, model_id):
        model = self.get(model_id)
        if not model or model.get('recipe_base'): raise RuntimeError('model reference unavailable: ' + str(model_id))
        return model_references.reference(model)

    def get(self, model_id):
        self.refresh()
        if model_id in getattr(self,'internal_stage_models',{}): return self.internal_stage_models[model_id]
        model_id = canonical_model_id(model_id)
        models=self.refresh()
        found=models.get(model_id) or models.get(getattr(self,'folder_aliases',{}).get(model_id))
        if found: return found
        models=self.refresh(force=True)
        return models.get(model_id) or models.get(getattr(self,'folder_aliases',{}).get(model_id))


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0)); return s.getsockname()[1]


# Drafts --fit cannot measure (they need the target context to exist), so it fits the target as if they took no
# memory.  Measured on an RTX 5090 (KV q8_0, one slot), draft VRAM over the target alone:
#   gemma4-assistant: 12B +578/+866 MiB, 26B +634/+1114 MiB at 32K/128K, 31B +1142/+1718 MiB at 64K/128K
#     -> file size + ~100 MiB + up to 9 KiB per context token (the 31B rate, used for all of them)
#   dflash (Muse 30B): +2378 MiB at both 32K and 128K -> file size + ~830 MiB
UNMEASURED_DRAFT = {'gemma4-assistant': (100, 9 / 1024), 'dflash': (160, 0)}   # arch: (MiB, MiB per token)


def draft_reserve_mib(model, context):
    """VRAM to keep free for the model's draft on top of --fit's own target (0 when --fit measures the draft)."""
    draft = model.get('draft_path')
    if not draft: return 0
    try:
        arch = model.get('draft_arch') or (gguf_header(draft) or {}).get('arch')
        size = Path(draft).stat().st_size / 2**20
    except (OSError, struct.error): return 0
    if arch not in UNMEASURED_DRAFT: return 0
    base, per_token = UNMEASURED_DRAFT[arch]
    return int(size + base + per_token * (context or model.get('context_length') or 0))


# KV cache types for `illama serve` (setting value -> llama.cpp name).  Types other than f16/q8_0/q4_0, and K/V
# pairs of different types, need the engine built with GGML_CUDA_FA_ALL_QUANTS=ON to run flash attention on the GPU.
KV_TYPES = {'bf16': 'bf16', 'fp16': 'f16', 'int8': 'q8_0', 'q5_1': 'q5_1', 'q5_0': 'q5_0', 'q4_1': 'q4_1',
            'iq4_nl': 'iq4_nl', 'q4_0': 'q4_0'}

MOE_TIER_ALIASES = {'vram': 'dense', 'tier': 'moe'}


def normalize_moe_tier(value):
    if value is None or value == '':
        return 'auto'
    v = MOE_TIER_ALIASES.get(str(value).strip().lower(), str(value).strip().lower())
    return v if v in ('auto', 'moe', 'dense') else 'auto'


def resolve_moe_tier(model, options, memory=None):
    """Resolve moe-tier ('dense', 'moe', 'auto'). 'auto' decides strictly by VRAM capacity."""
    mode = normalize_moe_tier((options or {}).get('moe-tier'))
    if mode in ('dense', 'moe'):
        return mode
    raw_bytes = model.get('bytes')
    model_bytes = int(raw_bytes) if isinstance(raw_bytes, (int, float)) and raw_bytes > 0 else 0
    if model_bytes <= 0 and model.get('path'):
        try:
            model_bytes = Path(model['path']).stat().st_size
        except OSError:
            model_bytes = 0
    if memory is None:
        try:
            from pc_connect import host_memory
            memory = host_memory()
        except Exception:
            memory = None
    free_vram = 0
    if isinstance(memory, dict):
        gpus = memory.get('gpus') or []
        if gpus:
            g0 = gpus[0]
            if isinstance(g0.get('free'), (int, float)) and g0['free'] > 0:
                free_vram = int(g0['free'])
            elif isinstance(g0.get('free_bytes'), (int, float)) and g0['free_bytes'] > 0:
                free_vram = int(g0['free_bytes'])
            elif isinstance(g0.get('vram_free'), (int, float)):
                free_vram = int(g0['vram_free'] * (1024 ** 3))
            elif isinstance(g0.get('vram_total'), (int, float)) and isinstance(g0.get('vram_used'), (int, float)):
                free_vram = max(0, int((g0['vram_total'] - g0['vram_used']) * (1024 ** 3)))
    headroom = 3 * (1024 ** 3)
    if free_vram > headroom and model_bytes > 0 and model_bytes + headroom <= free_vram:
        return 'dense'
    return 'moe'


def direct_native_config(model):
    """Return explicit native profile config if present; all GGUF models otherwise route via `illama serve` + ILLAMA_MOE_TIER."""
    if model.get('native_config'):
        return layout.load_native(model['native_config'])
    return None


def draft_max(model, options):
    """The most tokens a draft proposes at once (--spec-draft-n-max): the draft model's or MTP head's default, the
    copy lookup's for a model with neither; 0 with drafting turned off in the chat's model settings."""
    if options.get('draft') is False: return 0
    if model.get('draft_path'): return int(options.get('draft-max', model.get('parameters', {}).get('draft_num_predict', 7)))
    if model.get('mtp'): return int(options.get('draft-max', model.get('parameters', {}).get('draft_num_predict', 2 if model.get('arch') == 'raon1nano' else 3)))
    return int(options.get('draft-max', 5))


def spec_types(model, options):
    """llama.cpp's --spec-type for a model's run settings, the same rule as every model's: drafting on runs the
    model's MTP head or draft model (where it has one) and the copy lookup (n-grams of the text so far) - or, with
    DSpark on, no lookup; drafting off runs none"""
    if options.get('draft') is False: return []
    types = [model.get('draft_type', 'draft-dflash')] if model.get('draft_path') else ['draft-mtp'] if model.get('mtp') else []
    if not options.get('dspark'): types.append('ngram-simple')
    return types


def model_kv(entry,settings):
    return settings.get('kv-cache','int8')


class LlamaBackend:
    """One `illama serve` process for the model currently selected through the API."""
    def __init__(self, data, server=DEFAULT_SERVER, release=lambda: None, settings=lambda model_id: {}, chain=lambda model: None,
                 catalog_get=None, catalog=None):
        # settings(model_id): this PC's saved options for the model ({'context': N}: the KV size; none = fit to VRAM)
        # chain(model): a llama_stages.Chain when the model's saved layer layout spans several PCs, else None
        self.data, self.server, self.release, self.settings = Path(data), Path(server), release, settings
        self.chain_of = chain
        self.catalog = catalog
        self.catalog_get = catalog_get   # model id -> catalog entry (a layout's last row naming another model)
        self.chain, self.stage_args = None, []
        self.stage_placement = None
        self.chat_context = self.loaded_context = None   # the chat's last context; the one the running model started with
        self.chat_parallel_slots = None
        self.loaded_parallel_slots = 1
        self.proc, self.model, self.port, self.log = None, None, None, None
        self.lock = threading.RLock()
        self.native = None
        self.remote_head = None
        self.ram_guard = None
        self.vision_session = self.vision_peer = self.release_vision = None
        self.loaded_signature = None
        self.last_load_error = None
        self.pending_cleanup = []
        self.busy = False

    def status(self):
        # no lock: a load holds it for minutes, and the chat's model list (and so its chat list) would wait for it
        proc, model, port = self.proc, self.model, self.port
        alive = proc is not None and proc.poll() is None and self.loaded_signature is not None and self.chain_healthy()
        warning = self.cleanup_warning()
        return {'model': model['id'] if model and alive else None, 'port': port if alive else None,
                'cleanup_pending': bool(warning), 'cleanup_warning': warning}

    def remember_cleanup(self, *targets):
        for target in targets:
            if target is not None and target not in self.pending_cleanup:
                self.pending_cleanup.append(target)

    def cleanup_warning(self):
        pending = [target for target in tuple(self.pending_cleanup) if target.cleanup_pending()]
        if not pending: return ''
        errors = [f'{pc}: {error}' for target in pending
                  for pc, error in tuple(target.cleanup_errors.items())]
        return ('이전 분산 세션의 종료를 확인하지 못했습니다. 연결 복구 후 종료 또는 모델 시작을 다시 요청하십시오.'
                + (' ' + '; '.join(errors) if errors else ' 시작 요청의 정리를 기다리고 있습니다.'))

    def retry_cleanup(self):
        # One bounded attempt per retired session and request; never start new work
        # while an unreachable worker may still own the previous model's stages.
        for target in tuple(self.pending_cleanup):
            try:
                if hasattr(target, 'terminate'): target.terminate()
                else: target.stop()
            except Exception: pass  # the target retains its session and failure
            if not target.cleanup_pending(): self.pending_cleanup.remove(target)
        return self.cleanup_warning()

    def chain_healthy(self):
        check=getattr(self.chain,'local_healthy',None)
        return check() if check is not None else True

    def invalidate(self, reason):
        # An error response is returned once, unchanged. Recovery happens only
        # on the next user request, with no duplicate generation or retry loop.
        self.loaded_signature=None
        self.last_load_error=str(reason)[:1000]
        if self.remote_head is not None:self.remote_head.stale=True

    def stop(self):
        import ram_reserve
        ram_reserve.release(self.ram_guard)
        self.ram_guard = None
        with self.lock:
            import illama_vision
            if self.release_vision:
                cleanup=self.release_vision
                self.release_vision = self.vision_session = self.vision_peer = None
                try:cleanup()
                except (OSError,RuntimeError):pass
            illama_vision.close_resident()
            self.loaded_signature = None
            if self.remote_head is not None:
                self.remember_cleanup(self.remote_head, self.chain)
                self.remote_head,self.chain,self.proc,self.model,self.port=None,None,None,None,None
                return self.retry_cleanup()
            if self.native is not None:
                self.native.close();self.native=None
                self.proc,self.model,self.port=None,None,None
                return self.retry_cleanup()
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()
                try: self.proc.wait(timeout=20)
                except subprocess.TimeoutExpired: self.proc.kill(); self.proc.wait(timeout=10)
            if self.chain is not None:   # the earlier layers' stages on this and the other PCs
                self.remember_cleanup(self.chain); self.chain = None
            self.proc, self.model, self.port, self.stage_args = None, None, None, []
            self.stage_placement = None
            return self.retry_cleanup()

    def tail(self):
        from llama_stages import log_tail
        try: return log_tail(self.log, 3000) if self.log is not None else ''
        except (OSError, AttributeError): return ''

    def load_signature(self, model, context=None, parallel_slots=None):
        options = copy.deepcopy(self.settings(model['id']))
        requested = context or self.chat_context
        if requested and not model.get('native_config'):
            options['context'] = min(int(requested), int(model.get('context_length') or requested))
        if not model.get('native_config'):
            slot_override = parallel_slots if parallel_slots is not None else self.chat_parallel_slots
            eff_slots = max(1, min(8, int(slot_override if slot_override is not None else (options.get('parallel-slots') or 1))))
            options['parallel-slots'] = eff_slots
        chain = self.chain_of(model) if not model.get('native_config') else None
        model = model_modules.apply(self.catalog, model, options)
        assets = {k:model.get(k) for k in ('id','path','projector','engram_path','expert_rank_path','draft_path','draft_type','mtp','parameters','recipe_components')}
        native = layout.load_native(model['native_config']) if model.get('native_config') else None
        if native and model.get('projector'):
            stat = Path(model['projector']).stat()
            assets['projector_identity'] = {'size':stat.st_size, 'mtime_ns':stat.st_mtime_ns}
        return json.dumps({'options':options,'assets':assets,'native':native,
                           'native_module':model_modules.native_module_identity(native, options, self.catalog) if native else None,
                           'native_ple':model_modules.native_ple_identity(native, options, self.catalog) if native else None,
                           'expert_rank':__import__('expert_ranks').public(__import__('expert_ranks').resolve(options['rank-module'])) if options.get('rank-module') not in (None,'','auto','none') else None,
                           'rows':chain.rows if chain is not None else None}, sort_keys=True, default=str)

    def matches(self, model, context=None, parallel_slots=None):
        return bool(self.proc and self.proc.poll() is None and self.model and self.model['id']==model['id']
                    and self.chain_healthy() and self.loaded_signature is not None
                    and self.loaded_signature == self.load_signature(model, context, parallel_slots=parallel_slots))

    def ensure(self, model, timeout=1800, context=None, force=False):
        """Start the server for `model` unless it already serves it; returns the seconds spent loading.
        context: the chat's context (input + output tokens) - what the model runs with (alone or over stages); a
        different one starts it again."""
        if model.get('engine', 'llama') != 'llama':
            raise RuntimeError(f"{model['id']} runs on its own engine ({model['engine']}), not `illama serve`")
        with self.lock:
            warning = self.retry_cleanup()
            if warning: raise RuntimeError(warning)
            if context: self.chat_context = int(context)
            signature = self.load_signature(model)
            import illama_vision
            if not force and self.matches(model) and illama_vision.resident_ready(self,model): return 0.0
            runtime = Path(server_command(model, self.server)[0])
            if not runtime.is_file(): raise RuntimeError(f'illama engine not found: {runtime}')
            started = time.monotonic()
            chain = self.chain_of(model) if not model.get('native_config') else None
            if model.get('arch') == 'raon1nano' and chain is not None:
                raise ValueError('Raon nano 전용 런타임은 현재 단일 PC에서만 실행할 수 있습니다.')
            if model.get('arch') in SOLO_ONLY and chain is not None:
                raise ValueError('Inkling은 현재 단일 PC에서만 실행할 수 있습니다.')
            if chain is not None and getattr(chain,'sampler_pc','local')!='local':
                import preset_sampler
                options=self.settings(model['id'])
                ctx=int(self.chat_context or options.get('context') or 32768)
                warning=self.stop()
                if warning:raise RuntimeError(warning)
                self.release()
                illama_vision.ensure_for_server(self,model)
                head=preset_sampler.RemoteHead(chain)
                try:head.load(model,options,ctx)
                except BaseException:
                    self.remember_cleanup(head, chain)
                    illama_vision.close_resident()
                    raise
                self.remote_head,self.proc,self.model,self.chain=head,head,model,chain
                self.loaded_signature,self.loaded_context=signature,ctx
                return time.monotonic()-started
            resolved_model = model_references.resolve(self.catalog, chain, model) if chain is not None and self.catalog is not None else None
            model_modules.apply(self.catalog, resolved_model or model, self.settings(model['id']))  # validate before unloading
            native_cfg = direct_native_config(resolved_model or model)
            use_native = bool(native_cfg) and resolve_moe_tier(model, self.settings(model['id'])) == 'moe'
            prepared_native = model_modules.prepare_native(native_cfg, self.settings(model['id']), self.catalog) if use_native else None
            warning = self.stop()
            if warning: raise RuntimeError(warning)
            self.release()   # the DeepSeek session and the previous model give the GPU back first
            self.loaded_context = None
            illama_vision.ensure_for_server(self,model)
            if use_native:
                from native_backend import NativeSession
                cfg=prepared_native
                try:self.native=NativeSession(self.server,cfg,self.settings(model['id']),self.data,timeout)
                except BaseException:illama_vision.close_resident();raise
                self.proc,self.model,self.port,self.log=self.native.proc,model,None,self.native.log_path
                self.loaded_signature = signature
                return time.monotonic()-started
            self.port = free_port()
            self.data.mkdir(parents=True, exist_ok=True)
            self.log = self.data / 'illama-serve.log'
            chain_errors, chain_done, chain_job = [], None, None
            # a layout over several PCs: their stages and this server holding the last layers (or only the output head
            # when the last row is on another PC), loading together
            if chain is not None:
                import secrets, llama_stages
                options = self.settings(model['id'])
                source_model = dict(model)
                base = model.get('recipe_base') or model['id']
                mix = chain.mixed(base)
                # this server runs the last row's model (a mixed layout's or a preset's own, or the layout's): with
                # that model's draft / MTP head, projector and parameters
                own = chain.server_model(base)
                entry = resolved_model or (model if own == model['id'] and not model.get('recipe_base') else (self.catalog_get(own) if self.catalog_get else None))
                if not entry: raise RuntimeError(f'this PC has no model {own} (the last layer row)')
                model = dict(entry, id=model['id'], name=model.get('name'))
                # the chat's context (input + output), else this model's setting, else 32768; at most what the model was trained for
                context = int(self.chat_context or options.get('context') or 32768)
                if model.get('context_length'): context = min(context, int(model['context_length']))
                stage_batch = int(options.get('ubatch') or 128)
                opts = {'context': context, 'batch': stage_batch, 'threads': options.get('threads'), 'performance': options.get('performance', False) is True,
                        # recurrent states the stages keep for a rejected draft: up to the whole verified step (draft + 1)
                        'rollback': draft_max(model, options) + 1 if draft_max(model, options) else 0}
                opts.update({k:options[k] for k in ('ram-margin','ram-margin-gib','moe-tier','ubatch','prefill-async','prefill-mode') if k in options})
                kv = {'kv-cache': 'int8', **options}
                if kv.get('kv-cache'):
                    opts['cache_k'] = KV_TYPES[kv['kv-cache']]; opts['cache_v'] = KV_TYPES[kv.get('kv-cache-v') or kv['kv-cache']]
                self.chain_key = getattr(chain,"session_key",None) or secrets.token_hex(32)
                pending_prev,pending_layers=chain.endpoints()
                if pending_prev is None and pending_layers!=f"0:{llama_stages.model_facts(model['path'])['layers']}":chain.head_only=True
                embedded_config=chain.embed(source_model['path'],opts)
                # this PC's early and final rows share the sampler's engine process.
                # the stages load while this server loads (it waits for them when it first reaches them)
                prev, layers = chain.endpoints()
                identity = llama_stages.model_facts(source_model['path'])['identity']
                chain_errors, chain_done = [], threading.Event()
                def start_chain(key=self.chain_key, path=source_model['path']):
                    try: chain.start(secrets.token_hex(16), key, base, identity, path, opts)
                    except Exception as exc: chain_errors.append(exc)
                    finally: chain_done.set()
                chain_job = threading.Thread(target=start_chain, daemon=True)
                self.chain, self.stage_args = chain, ['-c', str(opts['context'])] + (['--stage-prev', prev] if prev else []) + (['--stage-mix'] if mix and prev else [])
                if prev:
                    route = chain.route_endpoint()
                    if route: self.stage_args += ['--stage-route-hub', route]
                if embedded_config:self.stage_args += ["--stage-local-config",embedded_config]
                self.stage_placement = chain.server_placement()
                if prev and (chain.head_only or not llama_stages.model_facts(model['path'])['stage']): self.stage_args += ['--layers', layers]
            from pc_connect import host_memory
            memory = host_memory()
            runtime_options = self.settings(model['id'])
            model = model_modules.apply(self.catalog, model, runtime_options)
            policy = inference_policy.plan(runtime_options, memory)
            try:args = self.command(model, self.port, memory=memory)
            except BaseException:self.stop();raise
            env = inference_policy.kernel_environment(runtime_options, layout.engine_env(performance=runtime_options.get('performance', False) is True))
            if self.stage_placement is not None:
                import llama_stages
                env = llama_stages.placement_environment(self.stage_placement, env)
            import preset_settings
            preset_settings.expert_policy_environment({**runtime_options,**(self.stage_placement or {}).get('execution_settings',{})},env)
            if policy['enabled'] and 'ILLAMA_MMQ_TUNE' not in env:
                env['ILLAMA_MMQ_TUNE'] = '1' if policy['mmq_tune'] else '0'
            (self.data/'inference-plan.json').write_text(json.dumps({'model':model['id'], **policy},indent=2),encoding='utf-8')
            env.pop('ILLAMA_QFN_MTP_MODULE',None)
            if model.get('qfn_mtp_module'):env['ILLAMA_QFN_MTP_MODULE']=model['qfn_mtp_module']
            env.pop('ILLAMA_EXPERT_RANK',None)
            if model.get('expert_rank_path'):env['ILLAMA_EXPERT_RANK']=model['expert_rank_path']
            env['ILLAMA_MOE_TIER'] = normalize_moe_tier(runtime_options.get('moe-tier'))
            fit_mib = policy.get('fit_target_mib')
            if isinstance(fit_mib, (int, float)) and fit_mib > 0:
                env['ILLAMA_VRAM_RESERVE_GIB'] = f'{float(fit_mib) / 1024.0:.3f}'
            pmode = runtime_options.get('prefill-mode') if runtime_options.get('prefill-mode') in ('async-chunk', 'sync-chunk', 'layer-rotate') else ('sync-chunk' if runtime_options.get('prefill-async') is False else 'async-chunk')
            prefill_async = (pmode == 'async-chunk')
            env['ILLAMA_PREFILL_MODE'] = pmode
            env['ILLAMA_CLUSTER_NO_OVERLAP'] = '0' if prefill_async else '1'
            env['ILLAMA_PREFILL_STREAM_AHEAD'] = '1' if prefill_async else '0'
            if 'prefill-async' in runtime_options or 'prefill-mode' in runtime_options:
                env['ILLAMA_CLUSTER_ASYNC_KV'] = '1' if prefill_async else '0'
            if self.chain is not None:
                env['MOE_CLUSTER_KEY'] = self.chain_key
                env['ILLAMA_REASONING_PREFIX_DIR'] = str(self.data / 'prefixes')
                env['ILLAMA_LOCAL_EXECUTION_LOOP']='1'
            self.loaded_context = self.chat_context
            out = self.log.open('w', encoding='utf-8')
            try:
                if chain_job is not None: chain_job.start()
                self.proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                             env=env,cwd=layout.ROOT,
                                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                layout.contain_process(self.proc)
                import ram_reserve
                own_rows = [r for r in self.chain.rows if r['pc']=='local'] if self.chain is not None else []
                self.ram_guard = ram_reserve.attach(self.proc, ram_reserve.process_options(runtime_options, own_rows), self.data)
            except BaseException:out.close();self.stop();raise
            out.close()
            self.model = model
            deadline = started + timeout
            while True:
                if self.chain is not None and chain_errors:   # a stage did not start: so does this server
                    self.stop(); raise RuntimeError('layer stages did not start: ' + str(chain_errors[0])[-1500:])
                if self.proc.poll() is not None:
                    error = self.tail(); self.proc, self.model = None, None
                    self.stop()
                    raise RuntimeError('illama serve exited while loading:\n' + error[-1500:])
                try:
                    with OPENER.open(f'http://127.0.0.1:{self.port}/health', timeout=2) as r:
                        if r.status == 200 and (self.chain is None or chain_done.is_set()) and not chain_errors:
                            self.loaded_signature = signature
                            return time.monotonic() - started
                except (urllib.error.URLError, OSError): pass
                if time.monotonic() > deadline: self.stop(); raise RuntimeError('illama serve loading timed out')
                time.sleep(.3)

    def command(self, model, port, memory=None):
        """Return a reviewable launch without allocating model memory."""
        options={'kv-cache':'int8',**self.settings(model['id'])}
        if self.stage_placement is not None:options.update(self.stage_placement.get('execution_settings',{}))
        model = model_modules.apply(self.catalog, model, options)
        if self.chat_context and not model.get('native_config'):   # the chat's input + output context, at most the trained one
            options['context']=min(self.chat_context,int(model.get('context_length') or self.chat_context))
        native_cfg = direct_native_config(model)
        if native_cfg and resolve_moe_tier(model, options, memory) == 'moe':
            from native_backend import native_command
            cfg=model_modules.prepare_native(native_cfg, options, self.catalog)
            return native_command(self.server,cfg,options)
        if memory is None:
            from pc_connect import host_memory
            memory=host_memory()
        policy=inference_policy.plan(options,memory)
        # the draft model or MTP head and the copy lookup, unless the chat's model settings turned drafting off
        types=spec_types(model,options)
        drafting=bool(model.get('draft_path') or model.get('mtp')) and bool(types)
        parallel_slots = 1 if (self.stage_args or model.get('native_config')) else max(1, min(8, int(self.chat_parallel_slots if self.chat_parallel_slots is not None else (options.get('parallel-slots') or 1))))
        self.loaded_parallel_slots = parallel_slots
        args=server_command(model, self.server)+['-m',model['path'],'--host','127.0.0.1','--port',str(port),
              '--fit','on','-fa','auto','--jinja','--no-webui','--metrics',
              '-np',str(parallel_slots),*(['-kvu'] if parallel_slots>1 else []),
              '--fit-target',str(policy['fit_target_mib']-(policy['device_cache_mib'] if self.stage_args else 0)+(draft_reserve_mib(model,options.get('context')) if drafting else 0))]
        prefix_dir = self.data / 'prefixes'
        prefix_dir.mkdir(parents=True, exist_ok=True)
        args += ['--slot-save-path', str(prefix_dir)]
        sanitized_tmpl = _sanitized_chat_template_file(model['path'], self.data)
        if sanitized_tmpl:
            args += ['--chat-template-file', str(sanitized_tmpl)]
        if False:  # Image encoding is owned by the sequential worker, never the text server.
            args+=['--mmproj',model['projector']]
            device=options.get('mmproj-device')
            if device is not None:
                if device not in ('cpu','cuda'): raise ValueError('이미지 인코딩 장치는 cpu 또는 cuda여야 합니다.')
                args+=['--no-mmproj-offload' if device=='cpu' else '--mmproj-offload']
        if options.get('context'):args+=['-c',str(options['context'])]
        if options.get('threads'):args+=['-t',str(options['threads'])]
        batch=policy['batch']
        if options.get('ubatch'):
            ubatch = min(int(options['ubatch']), batch)
        else:
            ubatch = min(batch, 128) if (self.chain is not None and getattr(self.chain, 'head_only', False)) else batch
            ctx_len = int(options.get('context') or 0)
            if ctx_len >= 262144 and ubatch > 256:
                # At 256K-512K context, QSA kq_mask/sel worst-case compute buffers scale linearly
                # with n_ctx * n_ubatch; capping default ubatch to 256 saves ~1.3 GiB VRAM at 512K
                # with zero decode impact.
                ubatch = 256
        args+=['-b',str(batch),'-ub',str(ubatch)]
        if options.get('kv-cache'):
            k=KV_TYPES[options['kv-cache']];v=KV_TYPES[options.get('kv-cache-v') or options['kv-cache']]
            args+=['--cache-type-k',k,'--cache-type-v',v]
            if drafting:
                # DFlash2 drafters lose acceptance rate when draft KV is quantized (RadixArk model card); keep f16 (~13 MiB).
                if model.get('draft_arch') == 'dflash' or 'draft-dflash' in types:
                    args+=['--cache-type-k-draft','f16','--cache-type-v-draft','f16']
                else:
                    args+=['--cache-type-k-draft',k,'--cache-type-v-draft',v]   # the draft's KV too (f16 otherwise)
        if drafting and model.get('draft_path'):args+=['--model-draft',model['draft_path']]   # (an MTP head is in the model file)
        if types:args+=['--spec-type',','.join(types),'--spec-draft-n-max',str(draft_max(model,options))]
        if model.get('arch') in model_references.INKLING_ARCHS and 'draft-dspark' in types:
            # This DSpark head has no confidence estimate.
            args += ['--spec-draft-p-min', '0']
        args+=inference_policy.command_options(policy,drafting)
        if self.stage_args:
            # the earlier layers on other PCs: one sequence in order, no position shifts.  Drafting stays (a rejected
            # draft goes back to the stages as a truncation) and so does --fit (this PC's own layers); the context is
            # the chain's.  No saved states: the server's checkpoints and its RAM prompt cache restore only its own layers.
            for flag in ('-c','--ctx-checkpoints','--checkpoint-min-step','--cache-ram'):
                while flag in args:
                    i=args.index(flag); del args[i:i+2]
            args=[a for a in args if a not in ('--cache-idle-slots','--no-cache-idle-slots')]
            args+=['--cache-ram','0']   # (llama.cpp keeps 8 GiB of them by default)
            if self.stage_placement is not None and self.stage_placement['memory']=='ram':
                args+=['-ngl','0','--no-kv-offload','--no-mmproj-offload']+(['-ngld','0'] if '--model-draft' in args else [])
            args+=self.stage_args+['--no-context-shift','--cache-reuse','0']
            if 'ngram-simple' in types:
                args+=['--spec-ngram-simple-size-m',str(draft_max(model,options))]
        if model.get('engram_path'):args+=['--engram-file',model['engram_path']]
        if self.stage_placement and self.stage_placement.get('engram'):
            args+=['--engram-file',preset_resources.resolve_engram(self.stage_placement,'llama')[0]]
        cp = options.get('component-placement')
        if isinstance(cp, dict):
            ne = cp.get('non_expert')
            if isinstance(ne, dict):
                layer_items = sorted(
                    ((int(k), v) for k, v in ne.items() if k != 'all' and str(k).isdigit() and v in ('gpu', 'ram')),
                    key=lambda kv: kv[0],
                )
                for l_idx, target in layer_items:
                    dev = 'CUDA0' if target == 'gpu' else 'CPU'
                    args += ['-ot', f'blk\\.{l_idx}\\.(?!.*_exps\\.).*={dev}']
                if ne.get('all') in ('gpu', 'ram'):
                    dev = 'CUDA0' if ne['all'] == 'gpu' else 'CPU'
                    args += ['-ot', f'blk\\.\\d+\\.(?!.*_exps\\.).*={dev}']
            if cp.get('common') in ('gpu', 'ram'):
                dev = 'CUDA0' if cp['common'] == 'gpu' else 'CPU'
                args += ['-ot', f'^(token_embd|output|output_norm)\\..*={dev}']
            if cp.get('engram') in ('gpu', 'ram'):
                dev = 'CUDA0' if cp['engram'] == 'gpu' else 'CPU'
                args += ['-ot', f'(per_layer_token_embd|token_embd_per_layer|engram).*={dev}']
            if cp.get('draft') in ('gpu', 'ram'):
                dev = 'CUDA0' if cp['draft'] == 'gpu' else 'CPU'
                if '--model-draft' in args:
                    while '-ngld' in args:
                        i = args.index('-ngld'); del args[i:i+2]
                    args += ['-ngld', '99' if cp['draft'] == 'gpu' else '0']
                if model.get('mtp'):
                    args += ['-ot', f'mtp\\..*={dev}']
                    trunk = model.get('n_layer') or 0
                    total_l = model.get('file_layers') or 0
                    if isinstance(trunk, int) and isinstance(total_l, int) and total_l > trunk > 0:
                        for l_idx in range(trunk, total_l):
                            args += ['-ot', f'blk\\.{l_idx}\\..*={dev}']
        return args

    def cache_control(self,path,body=None,timeout=120):
        if self.remote_head is not None:return self.remote_head.cache_control(path,body,timeout)
        if path=='/props':return OPENER.open(f'http://127.0.0.1:{self.port}/props',timeout=timeout)
        return self.request(path,body,timeout)

    def request(self, path, body, timeout=3600):
        if self.remote_head is not None:return self.remote_head.request(path,body,timeout)
        if self.native is not None:return self.native.response(path,body,timeout)
        req = urllib.request.Request(f'http://127.0.0.1:{self.port}{path}', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        return OPENER.open(req, timeout=timeout)


def _read_gguf_chat_template(path):
    """Read tokenizer.chat_template from a GGUF header without loading tensor data."""
    import struct
    try:
        with open(path, 'rb') as f:
            if f.read(4) != b'GGUF':
                return None
            _ver, _n_tensors, n_kv = struct.unpack('<IQQ', f.read(20))
            def read_str():
                n = struct.unpack('<Q', f.read(8))[0]
                return f.read(n).decode('utf-8', 'replace')
            def skip_val(vtype):
                if vtype in (0, 1, 7): f.seek(1, 1)
                elif vtype in (2, 3): f.seek(2, 1)
                elif vtype in (4, 5, 6): f.seek(4, 1)
                elif vtype in (10, 11, 12): f.seek(8, 1)
                elif vtype == 8:
                    n = struct.unpack('<Q', f.read(8))[0]; f.seek(n, 1)
                elif vtype == 9:
                    atype, alen = struct.unpack('<IQ', f.read(12))
                    for _ in range(alen): skip_val(atype)
                else:
                    raise ValueError(f'Unknown GGUF type {vtype}')
            for _ in range(n_kv):
                k = read_str()
                vtype = struct.unpack('<I', f.read(4))[0]
                if k == 'tokenizer.chat_template' and vtype == 8:
                    return read_str()
                skip_val(vtype)
    except Exception:
        return None
    return None


def _sanitized_chat_template_file(model_path, data_dir):
    """Strip unsupported minja tojson(sort_keys=true) args into a cached .jinja file."""
    import hashlib
    tmpl = _read_gguf_chat_template(model_path)
    if not tmpl or not re.search(r'tojson\s*\([^)]*sort_keys\s*=\s*true', tmpl, re.I):
        return None
    fixed = re.sub(r'(tojson\s*\()\s*sort_keys\s*=\s*true\s*,\s*', r'\1', tmpl, flags=re.I)
    fixed = re.sub(r'(tojson\s*\([^)]*?)\s*,\s*sort_keys\s*=\s*true\s*(\))', r'\1\2', fixed, flags=re.I)
    fixed = re.sub(r'tojson\s*\(\s*sort_keys\s*=\s*true\s*\)', 'tojson', fixed, flags=re.I)
    if fixed == tmpl:
        return None
    out_dir = Path(data_dir) / 'chat-templates'
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(fixed.encode('utf-8')).hexdigest()[:16]
    out_path = out_dir / f'{digest}.jinja'
    if not out_path.exists():
        out_path.write_text(fixed, encoding='utf-8')
    return out_path
