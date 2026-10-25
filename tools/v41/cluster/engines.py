"""Single-PC models behind the manager's application API (19440/v1): every local GGUF whose architecture is not the
native two-PC DeepSeek path (qwen35, qwen4exp, gemma4, muse-glimmer, raon1, ...) runs in the same illama engine binary
through its llama.cpp model code (`illama serve`, the llama.cpp server), started on loopback for the selected model.

One backend model is loaded at a time, and the DeepSeek session is unloaded first (they share the GPU).  The server
listens on 127.0.0.1 only; requests and the streamed answer pass through unchanged apart from the model id, and the
final chunk gains the same x_illama.measurement (queue / load wait) the native engine reports.
"""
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

# architectures that are not chat models on their own (vision projectors, draft heads)
NOT_CHAT = {'clip', 'dflash', 'mtp', 'deepseek41'}
# placement: every single-PC model runs on one PC for now; these architectures stay on one PC even once others split
SOLO_ONLY = {'gemma4'}
DEFAULT_SERVER = Path(__file__).resolve().parents[3] / 'build-illama-cuda' / 'illama.exe'   # `illama serve ...`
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
                for _ in range(n):
                    if et == 8: f.seek(r('Q'), 1)
                    else: f.seek(struct.calcsize('<' + sizes[et]), 1)
                return None
            return struct.unpack('<' + sizes[t], f.read(struct.calcsize('<' + sizes[t])))[0]
        r('I'); r('Q'); meta = {}
        for _ in range(r('Q')):
            key = s(); meta[key] = skip_or_read(r('I'))
    arch = meta.get('general.architecture')
    return {'arch': arch, 'name': meta.get('general.name'), 'size': meta.get('general.size_label'),
            'context': meta.get(f'{arch}.context_length'), 'layers': meta.get(f'{arch}.block_count'),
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


class Catalog:
    """The local models the backend can serve, keyed by an API model id."""
    def __init__(self, extra=(), cache=None):
        # extra: folders (or files) scanned besides Ollama's store, as (path, source) or a plain path ('file')
        # cache: a JSON file keeping each GGUF header by (size, mtime), so a new process does not read them all again
        self.extra = [e if isinstance(e, tuple) else (e, 'file') for e in extra]
        self.models, self.checked = {}, 0
        self.lock = threading.Lock()
        self.cache = Path(cache) if cache else None
        try: self.heads = json.loads(self.cache.read_text(encoding='utf-8')) if self.cache and self.cache.is_file() else {}
        except (OSError, ValueError): self.heads = {}

    def header(self, path):
        """The file's header, read again only when its size or modification time changed."""
        st = path.stat()
        stamp = [st.st_size, st.st_mtime_ns]
        kept = self.heads.get(str(path))
        if kept and kept[0] == stamp: return kept[1]
        head = gguf_header(path)
        self.heads[str(path)] = [stamp, head]
        return head

    def refresh(self, force=False):
        with self.lock:
            if not force and time.monotonic() - self.checked < 30: return self.models
            models, before = {}, json.dumps(self.heads, sort_keys=True)
            manifests={}
            for store in layout.ollama_stores(): manifests.update(ollama_models(store))
            entries = [(k, m, p, 'ollama') for k, (m, p, draft, params) in manifests.items()]
            for path, source in self.extra:
                path = Path(path)
                files = sorted(path.rglob('*.gguf')) if path.is_dir() else [path]
                for f in files:
                    split = SPLIT.search(f.stem)
                    if not f.is_file() or (split and split.group(1) != '00001'): continue   # a split model: its first file
                    entries.append((f.stem[:split.start()] if split else f.stem, f, None, source))
            for key, path, projector, source in entries:
                try:
                    if path.stat().st_size < 100 << 20: continue
                    head = self.header(path)
                except (OSError, struct.error): continue
                if not head or not head['arch'] or head['arch'] in NOT_CHAT: continue
                models[key] = {'id': key, 'path': str(path), 'projector': str(projector) if projector else None,
                               'arch': head['arch'], 'name': head['name'], 'size': head['size'], 'source': source,
                               'context_length': head['context'],
                               'placement': 'solo-only' if head['arch'] in SOLO_ONLY else 'solo'}
            for key,(_,_,draft,params) in manifests.items():
                if key in models:
                    models[key]['parameters']=params
                    if draft and draft.is_file():
                        header=self.header(draft) or {}
                        models[key].update(draft_path=str(draft),draft_type='draft-dflash' if header.get('arch')=='dflash' else 'draft-mtp')
            # Import native expert/PLE profiles as models of this engine, not another server.
            native = Path(__file__).resolve().parents[3] / 'connection-data/native-profiles'
            for p in sorted(native.glob('*.json')):
                cfg=layout.load_native(p);args=cfg.get('args',[])
                if '--native' not in args:continue
                path=Path(args[args.index('--native')+1])
                if not path.is_file():continue
                head=self.header(path)
                for key in [k for k,v in models.items() if v['path']==str(path)]:models.pop(key)
                key=cfg['model_name']
                models[key]={'id':key,'path':str(path),'projector':None,'arch':head['arch'],'name':head['name'],
                    'size':head['size'],'source':'native','context_length':head['context'],'placement':'solo',
                    'native_config':str(p)}
            # A draft is a companion to its target model, never a chat model by itself.
            for key,m in list(models.items()):
                if Path(m['path']).name=='raon-1-mini-preview-Q4_K_M.gguf':
                    draft=Path(layout.asset(str(Path(m['path']).with_name('dflash-raon-1-mini-preview-Q8_0.gguf'))))
                    if draft.is_file():models[key+'-dflash']={**m,'id':key+'-dflash','draft_path':str(draft)}
            self.models, self.checked = models, time.monotonic()
            if self.cache and json.dumps(self.heads, sort_keys=True) != before:
                try:
                    self.cache.parent.mkdir(parents=True, exist_ok=True)
                    self.cache.write_text(json.dumps(self.heads), encoding='utf-8')
                except OSError: pass   # only a speed-up
            return models

    def get(self, model_id):
        return self.refresh().get(model_id) or self.refresh(force=True).get(model_id)


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0)); return s.getsockname()[1]


def model_kv(entry,settings):
    return settings.get('kv-cache','int8')


class LlamaBackend:
    """One `illama serve` process for the model currently selected through the API."""
    def __init__(self, data, server=DEFAULT_SERVER, release=lambda: None, settings=lambda model_id: {}):
        # settings(model_id): this PC's saved options for the model ({'context': N}: the KV size; none = fit to VRAM)
        self.data, self.server, self.release, self.settings = Path(data), Path(server), release, settings
        self.proc, self.model, self.port, self.log = None, None, None, None
        self.lock = threading.RLock()
        self.native = None

    def status(self):
        with self.lock:
            alive = self.proc is not None and self.proc.poll() is None
            return {'model': self.model['id'] if self.model and alive else None, 'port': self.port if alive else None}

    def stop(self):
        with self.lock:
            if self.native is not None:
                self.native.close();self.native=None
                self.proc,self.model,self.port=None,None,None
                return
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()
                try: self.proc.wait(timeout=20)
                except subprocess.TimeoutExpired: self.proc.kill(); self.proc.wait(timeout=10)
            self.proc, self.model, self.port = None, None, None

    def tail(self):
        try: return self.log.read_text(encoding='utf-8', errors='replace')[-3000:]
        except (OSError, AttributeError): return ''

    def ensure(self, model, timeout=1800):
        """Start the server for `model` unless it already serves it; returns the seconds spent loading."""
        with self.lock:
            if self.model and self.model['id'] == model['id'] and self.proc and self.proc.poll() is None: return 0.0
            if not self.server.is_file(): raise RuntimeError(f'illama engine not found: {self.server}')
            started = time.monotonic()
            self.stop(); self.release()   # the DeepSeek session and the previous model give the GPU back first
            if model.get('native_config'):
                from native_backend import NativeSession
                cfg=layout.load_native(model['native_config'])
                self.native=NativeSession(self.server,cfg,self.settings(model['id']),self.data,timeout)
                self.proc,self.model,self.port,self.log=self.native.proc,model,None,self.native.log_path
                return time.monotonic()-started
            self.port = free_port()
            self.data.mkdir(parents=True, exist_ok=True)
            self.log = self.data / 'illama-serve.log'
            from pc_connect import host_memory
            memory = host_memory()
            policy = inference_policy.plan(self.settings(model['id']), memory)
            args = self.command(model, self.port, memory=memory)
            env = inference_policy.kernel_environment(self.settings(model['id']), layout.engine_env())
            if policy['enabled'] and 'ILLAMA_MMQ_TUNE' not in env:
                env['ILLAMA_MMQ_TUNE'] = '1' if policy['mmq_tune'] else '0'
            (self.data/'inference-plan.json').write_text(json.dumps({'model':model['id'], **policy},indent=2),encoding='utf-8')
            out = self.log.open('w', encoding='utf-8')
            self.proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                         env=env,cwd=layout.ROOT,
                                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            out.close()
            self.model = model
            deadline = started + timeout
            while True:
                if self.proc.poll() is not None:
                    error = self.tail(); self.proc, self.model = None, None
                    raise RuntimeError('illama serve exited while loading:\n' + error[-1500:])
                try:
                    with OPENER.open(f'http://127.0.0.1:{self.port}/health', timeout=2) as r:
                        if r.status == 200: return time.monotonic() - started
                except (urllib.error.URLError, OSError): pass
                if time.monotonic() > deadline: self.stop(); raise RuntimeError('illama serve loading timed out')
                time.sleep(.3)

    def command(self, model, port, memory=None):
        """Return a reviewable launch without allocating model memory."""
        options={'kv-cache':'int8',**self.settings(model['id'])}
        if model.get('native_config'):
            from native_backend import native_command
            cfg=layout.load_native(model['native_config'])
            return native_command(self.server,cfg,options)
        if memory is None:
            from pc_connect import host_memory
            memory=host_memory()
        policy=inference_policy.plan(options,memory)
        args=[str(self.server),'serve','-m',model['path'],'--host','127.0.0.1','--port',str(port),
              '--fit','on','-fa','auto','--jinja','--no-webui','--metrics',
              '--fit-target',str(policy['fit_target_mib'])]
        if model.get('projector'):args+=['--mmproj',model['projector']]
        if options.get('context'):args+=['-c',str(options['context'])]
        if options.get('threads'):args+=['-t',str(options['threads'])]
        batch=policy['batch']
        args+=['-b',str(batch),'-ub',str(batch)]
        if options.get('kv-cache'):
            kv={'fp16':'f16','int8':'q8_0','q4_0':'q4_0'}[options['kv-cache']]
            args+=['--cache-type-k',kv,'--cache-type-v',kv]
        if model.get('draft_path'):
            args+=['--model-draft',model['draft_path'],'--spec-type',model.get('draft_type','draft-dflash'),
                   '--spec-draft-n-max',str(options.get('draft-max',model.get('parameters',{}).get('draft_num_predict',7)))]
        args+=inference_policy.command_options(policy,bool(model.get('draft_path')))
        return args

    def request(self, path, body, timeout=3600):
        if self.native is not None:return self.native.response(path,body,timeout)
        req = urllib.request.Request(f'http://127.0.0.1:{self.port}{path}', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        return OPENER.open(req, timeout=timeout)
