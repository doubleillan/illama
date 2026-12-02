"""Owned engine residency for local/worker monitoring. Never loads or stops a model."""
import copy,json,os,re,sys,threading,time,weakref
from pathlib import Path
import residency_os
import placement_view

SCHEMA='illama.residency.v1'
_services=weakref.WeakKeyDictionary()
_services_lock=threading.Lock()
UNITS={'B':1,'KiB':1024,'MiB':1024**2,'GiB':1024**3,'KB':1000,'MB':1000**2,'GB':1000**3}

def flag(args,*names):
    for name in names:
        for i,value in enumerate(args):
            if value==name and i+1<len(args):return str(args[i+1])
            if isinstance(value,str) and value.startswith(name+'='):return value[len(name)+1:]
    return None

def row_args(text):
    # The current rows writer uses JSON-quoted argv, not Windows shell syntax.
    if text.lstrip().startswith('"'):
        out=[];decoder=json.JSONDecoder();text=text.lstrip()
        while text:
            value,end=decoder.raw_decode(text)
            if not isinstance(value,str):raise ValueError('Expected quoted stage argument')
            out.append(value);text=text[end:].lstrip()
        return out
    import shlex
    return [s[1:-1] if len(s)>1 and s[0]==s[-1]=='"' else s for s in shlex.split(text,posix=False)]

def path_flags(args,*names):
    return [str(args[i+1]) for i,x in enumerate(args[:-1]) if x in names]

def alive(process):
    try:return process is not None and type(process.pid) is int and process.poll() is None
    except (AttributeError,OSError):return False

def component(kind,name,path=None,**extra):
    return {'kind':kind,'name':name,'path':str(path) if path else None,'ram_bytes':None,'gpu_bytes':None,**extra}

def rows_from_file(path):
    rows=[]
    if not path:return rows
    try:
        text=Path(path).read_text(encoding='utf-8')
        if len(text)>256*1024:return rows
        for line in text.splitlines():
            fields=line.split('\t')
            if len(fields)!=5:continue
            lo,hi=map(int,fields[1].split(':'))
            args=row_args(fields[4])
            rows.append({'id':fields[0],'start':lo,'end':hi,'path':fields[3],
                         'engram':path_flags(args,'--engram-file','--ple-gguf','--engram'),
                         'rank_path':flag(args,'--ranked','--expert-rank','--expert-profile'),
                         'memory':'ram' if flag(args,'--gpu')=='-1' else 'gpu','gpu':flag(args,'--gpu') or '0'})
    except (OSError,ValueError):pass
    return rows

def describe_process(process,model=None,rows=(),log=None,role='model',cfg=None):
    if not alive(process):return None
    args=process.args if isinstance(process.args,(list,tuple)) else []
    cfg=cfg or {};model=model or {}
    configured=copy.deepcopy(list(rows))
    actual=rows_from_file(flag(args,'--rows','--stage-local-config'))
    rows=configured or actual
    for row in rows:
        source=next((r for r in actual if str(r.get('id'))==str(row.get('id')) or
                     (r.get('start'),r.get('end'))==(row.get('start'),row.get('end'))),None)
        if source:
            for key in ('path','engram','memory','gpu'):
                if not row.get(key):row[key]=source.get(key)
    body=model.get('path') or flag(args,'-m','--model','--native')
    if not rows:
        span=flag(args,'--layers')
        rows=[{'path':body,'model':model.get('id'),'range':span or '전체'}] if body else []
    items=[]
    for row in rows:
        span=f"{row['start']}–{row['end']-1}" if 'start' in row and 'end' in row else row.get('range','전체')
        row_path=row.get('path') or (body if not row.get('model') or row.get('model')==model.get('id') else None)
        items.append(component('layers','레이어 '+span,row_path,range=span,
                     model=row.get('model') or model.get('name') or model.get('id'),
                     requested_location=('RAM' if row.get('memory')=='ram' else 'GPU '+str(row.get('gpu') or 0)) if 'memory' in row else None))
    draft=flag(args,'--model-draft','--mtp','--draft-sidecar') or model.get('draft_path') or model.get('qfn_mtp_module') or cfg.get('draft-sidecar')
    spec=flag(args,'--spec-type') or ''
    if draft:items.append(component('mtp','MTP / draft',draft))
    elif 'mtp' in spec:
        items.append(component('mtp','MTP (본체 내장)',body,shared_body=True))
    paths=[]
    for row in rows:paths.extend(row.get('engram') or [])
    paths.extend(cfg.get('engram') or [])
    paths.extend(path_flags(args,'--ple-gguf','--engram-file','--engram'))
    for path in dict.fromkeys(str(p) for p in paths if p):items.append(component('engram','Engram / PLE',path))
    items.append(component('kv','KV cache',context=flag(args,'-c','--context','--max-context') or cfg.get('context'),
                           cache_k=flag(args,'--cache-type-k','--kv','--kv-cache'),cache_v=flag(args,'--cache-type-v','--kv','--kv-cache')))
    return {'pid':process.pid,'process':process,'name':model.get('name') or model.get('id') or role,
            'role':role,'components':items,'log':str(log) if log else None}

def descriptors(app):
    out=[]
    for backend in [getattr(app,'llama',None),getattr(getattr(app,'preset_head',None),'backend',None)]:
        if backend is None:continue
        chain=getattr(backend,'chain',None)
        rows=[r for r in getattr(chain,'rows',[]) if r.get('pc')=='local']
        native=getattr(backend,'native',None)
        item=describe_process(getattr(backend,'proc',None),getattr(backend,'model',None),rows,
                              getattr(backend,'log',None),'sampler',getattr(native,'cfg',None))
        if item:out.append(item)
    stages=getattr(app,'stages',None)
    for process,log in tuple(getattr(stages,'procs',())):
        item=describe_process(process,rows=list(getattr(stages,'rows',{}).values()),log=log,role='stages')
        if item:out.append(item)
    for role in ('front','back'):
        engine=getattr(app,role,None)
        item=describe_process(getattr(engine,'proc',None),log=Path(app.data)/('native-'+role+'.log'),role=role)
        if item:out.append(item)
    # Vision processes live outside the text engine. Both sequential and resident
    # encoders register here while actually alive, even before their first image.
    import vision_lifecycle
    for row in vision_lifecycle.runtime_encoders():
        p=row['process']
        if alive(p):out.append({'pid':p.pid,'process':p,'name':'이미지 인코더','role':'vision',
            'components':[component('mmproj','mmproj',row.get('weights'),requested_location=row.get('device'))],
            'log':None})
    return list({row['pid']:row for row in out}.values())

def read_log(path,since=None):
    if not path:return ''
    try:
        with open(path,'rb') as f:
            size=os.fstat(f.fileno()).st_size
            first=f.read(min(size,1024*1024))
            if size>1024*1024:
                f.seek(max(0,size-1024*1024));last=f.read(1024*1024)
            else:last=first
        marker=b'[illama] resident engine started:'
        if marker in last:return last.rsplit(marker,1)[-1].decode('utf8','replace')
        if marker in first and size>len(first):
            # A large telemetry record or long session log can push this process'
            # startup placement/residency report out of the last 1 MiB tail.
            # Scan both the post-marker head and the tail, keeping only reports
            # newer than this live process' creation time.
            if since is None:return ''
            cutoff=since*1000-5000
            head_after=first.rsplit(marker,1)[-1]
            fresh=[]
            for chunk in (head_after,last):
                for line in chunk.decode('utf8','replace').splitlines():
                    if not line.startswith(('ILLAMA_RESIDENCY ','ILLAMA_PLACEMENT ')):continue
                    try:
                        value=json.loads(line.split(' ',1)[1]);stamp=value.get('sampled_ms')
                        if type(stamp) in (int,float) and stamp>=cutoff:
                            fresh.append(line)
                    except (ValueError,TypeError,AttributeError):continue
            return '\n'.join(fresh)
        return (first+(b'\n' + last if size>len(first) else b'')).decode('utf8','replace')
    except OSError:return ''

def allocations(text):
    """Only explicit allocator sizes; budgets and file-size estimates are separate."""
    out=[]
    for line in text.splitlines():
        # ggml model / KV / compute buffer allocation messages.
        m=re.search(r'\b(CUDA\d*|ROCm\d*|Vulkan\d*|Metal|CPU(?:_Mapped|_Host)?|CUDA_Host)\b.*?\b(model|KV|compute)\s+buffer\s+size\s*=\s*([\d.]+)\s*(MiB|GiB)',line,re.I)
        if m:
            device,kind,value,unit=m.groups();kind={'model':'weights','kv':'kv','compute':'compute'}[kind.lower()]
            out.append({'kind':kind,'device':device,'bytes':int(float(value)*UNITS[unit]),'source':'engine-allocation-log'})
        m=re.search(r'draft layer loaded,\s*([\d.]+)\s*MiB of VRAM',line)
        if m:out.append({'kind':'mtp','device':'GPU','bytes':int(float(m[1])*1024**2),'source':'engine-allocation-log'})
        m=re.search(r'KV streaming:.*?in\s+([\d.]+)\s*GiB of pinned RAM',line)
        if m:out.append({'kind':'kv','device':'RAM','bytes':int(float(m[1])*1024**3),'source':'engine-allocation-log'})
    return out


def memory_reports(text):
    """Latest complete native allocator record per live context; not fit probes."""
    reports={}
    for line in text.splitlines():
        if not line.startswith('ILLAMA_RESIDENCY '):continue
        try:
            row=json.loads(line[len('ILLAMA_RESIDENCY '):])
            if row.get('schema')!='illama.memory.v1' or not isinstance(row.get('context_id'),str):continue
            if row.get('role') not in ('stage','target','draft'):continue
            entries=row.get('allocations',[])+row.get('tensors',[])
            if not isinstance(entries,list) or len(entries)>20000:continue
            if any(type(x.get('bytes')) is not int or not 0<=x['bytes']<2**60 or type(x.get('host')) is not bool for x in entries):continue
            reports[row['context_id']]=row
        except (ValueError,TypeError,AttributeError):continue
    return list(reports.values())


def apply_reports(process,reports):
    """Allocator bytes and tensor payload bytes stay distinct in the API/UI."""
    if not reports:return
    components=process['components']
    cache=next((c for c in components if c.get('subtype')=='expert_cache'),None)
    if cache is None and any(a['kind']=='expert_cache' and a['bytes'] for r in reports for a in r['allocations']):
        cache=component('layers','전문가 GPU 캐시',subtype='expert_cache');components.append(cache)
    seen_tensors=set();seen_models=set();all_allocations=[]
    tensors=[]
    for report in reports:
        # Shared model buffers belong to the same model once, even when several
        # contexts use them. Context/KV/compute allocations remain independent.
        model_id=report.get('model_id')
        shared_model=model_id in seen_models
        seen_models.add(model_id)
        for a in report['allocations']:
            if a['kind']=='weights' and shared_model:continue
            all_allocations.append(dict(a,context_id=report['context_id'],role=report['role'],source='engine-allocator'))
        for t in report.get('tensors',[]):
            key=(t.get('buffer_id'),t.get('data_id'),t['bytes'])
            if key in seen_tensors:continue
            seen_tensors.add(key);tensors.append(dict(t,report=report))
    process['allocations']=all_allocations
    process['allocation_source']='engine-allocator'
    for item in components:
        kind=item['kind']
        if item.get('subtype')=='expert_cache':
            known=[a for a in all_allocations if a['kind']=='expert_cache']
        elif kind=='kv':known=[a for a in all_allocations if a['kind']=='kv']
        else:known=[]
        if known:
            item['gpu_bytes']=sum(a['bytes'] for a in known if not a['host'])
            item['ram_allocated_bytes']=sum(a['bytes'] for a in known if a['host'])
            item['allocation_source']='engine-allocator'
            item['actual_locations']=sorted({'RAM' if a['host'] else a['device'].replace('CUDA','GPU ') for a in known if a['bytes']})
        matching=[]
        if kind in ('layers','mtp','engram') and item.get('subtype')!='expert_cache':
            for t in tensors:
                if t['kind']!=kind:continue
                report=t['report']
                if kind=='layers' and 'range' in item and report.get('start',-1)>=0:
                    span=f"{report['start']}–{report['end']-1}"
                    if item['range']!=span:continue
                matching.append(t)
        if matching:
            item['gpu_tensor_bytes']=sum(t['bytes'] for t in matching if not t['host'])
            item['host_tensor_bytes']=sum(t['bytes'] for t in matching if t['host'])
            item['tensor_source']='engine-live-tensors'
            item['actual_locations']=sorted({'RAM' if t['host'] else t['device'].replace('CUDA','GPU ') for t in matching if t['bytes']})
            if item.get('shared_body'):item['shared_gpu_mapping']=not item['gpu_tensor_bytes']
    process['allocation_measurement']='model-load'

def mapped_amount(files,path):
    if not path:return None
    norm=lambda p:os.path.normcase(os.path.abspath(p))
    wanted=norm(path)
    alias=residency_os.native_path(str(path));aliases={wanted}
    if alias:aliases.add(norm(alias))
    exact=[v for p,v in files.items() if any(norm(p)==a or norm(p).startswith(a+os.sep) for a in aliases)]
    return sum(exact) if exact else None

def _host_process_info(inspect,gpus,gpus_shared):
    pid=os.getpid()
    try:
        measured=inspect(pid,include_maps=False) if inspect is residency_os.process_memory else inspect(pid)
        return {'pid':pid,'name':'illama 서버 · 작업기','ram_bytes':measured.get('ram_bytes'),
                'private_commit_bytes':measured.get('private_commit_bytes'),
                'gpu_bytes':gpus.get(pid,0),'gpu_shared_bytes':gpus_shared.get(pid,0)}
    except (OSError,KeyError,ValueError):
        return None

def sample(rows,inspect=residency_os.process_memory,gpu_reader=residency_os.gpu_processes):
    gpus_shared={}
    try:
        if gpu_reader is residency_os.gpu_processes:
            gpus,gpus_shared=residency_os.gpu_process_memory()
        else:
            gpus=gpu_reader()
    except (OSError,AttributeError):gpus={}
    processes=[]
    for desc in rows:
        # Never publish a previous process' readings after that process exited.
        if not alive(desc['process']):continue
        p={k:copy.deepcopy(v) for k,v in desc.items() if k not in ('process','log')}
        p['ram_bytes']=p['gpu_bytes']=p['gpu_shared_bytes']=None
        created=None
        try:
            import psutil
            try:created=psutil.Process(p['pid']).create_time()
            except (psutil.Error,OSError):pass
        except ImportError:
            created=residency_os.process_create_time(p['pid'])
        log_text=read_log(desc.get('log'),since=created);reports=memory_reports(log_text)
        has_placement=placement_view.latest(log_text) is not None
        ranges=placement_view.host_ranges(reports);physical={}
        try:
            if inspect is residency_os.process_memory and (ranges or has_placement):
                measured=inspect(p['pid'],include_maps=False)
                if ranges:physical=residency_os.tensor_residency(p['pid'],ranges)
            else:measured=inspect(p['pid'])
            p.update({k:v for k,v in measured.items() if k!='mapped_files'})
            p['gpu_bytes']=gpus.get(p['pid']);p['gpu_shared_bytes']=gpus_shared.get(p['pid'])
            p['gpu_source']='windows-pdh' if p['gpu_bytes'] is not None else None
            mapped=measured.get('mapped_files',{})
            counted=set()
            for item in p['components']:
                if not item.get('shared_body'):
                    key=os.path.normcase(str(item.get('path') or ''))
                    if key and key in counted:
                        item['shared_mapping']=True;continue
                    item['ram_bytes']=mapped_amount(mapped,item.get('path'))
                    if item['ram_bytes'] is not None:item['ram_source']='mapped-resident-pages'
                    if key:counted.add(key)
        except (OSError,KeyError,ValueError) as exc:p['measurement_error']=str(exc)
        sizes=allocations(log_text)
        budget=re.search(r'GPU cache budget\s+([\d.]+)\s*MiB',log_text)
        if budget:p['components'].append(component('layers','전문가 GPU 캐시',subtype='expert_cache',capacity_gpu_bytes=int(float(budget[1])*1024**2)))
        # KV/draft logs can contain several contexts sharing one process. Their
        # total is displayed once as shared allocation, never copied to each row.
        p['allocations']=sizes
        for kind in ('kv','mtp'):
            group=[x for x in p['components'] if x['kind']==kind]
            known=[x for x in sizes if x['kind']==kind]
            if len(group)==1 and known:
                is_ram=lambda x:x['device'].upper().startswith(('CPU','RAM')) or x['device'].upper().endswith('_HOST')
                for target,test in [('gpu_bytes',lambda x:not is_ram(x)),('ram_allocated_bytes',is_ram)]:
                    values=[x['bytes'] for x in known if test(x)]
                    if values:group[0][target]=sum(values)
                group[0]['allocation_source']='engine-allocation-log'
        apply_reports(p,reports)
        placement_view.attach(p,log_text,reports,physical)
        if alive(desc['process']):processes.append(p)
    host_proc=_host_process_info(inspect,gpus,gpus_shared)
    return {'schema':SCHEMA,'sampled_at':time.time(),'state':'ready','processes':processes,'host_process':host_proc}

class Sampler:
    SAMPLE_SECONDS=60

    def __init__(self):
        self.lock=threading.Lock();self.busy=False;self.last=0;self.value=None;self.pids=()
        self.revision=0
        self.wake=threading.Event()
        self.closed=False

    def start(self,app):
        owner=weakref.ref(app)
        def run():
            while not self.closed:
                self.wake.clear()
                current=owner()
                if current is None:
                    break
                self.collect(current)
                del current
                self.wake.wait(1)
        threading.Thread(target=run,name='illama-residency-periodic',daemon=True).start()

    def collect(self,app):
        rows=descriptors(app);pids=tuple(x['pid'] for x in rows);now=time.monotonic()
        with self.lock:
            if self.pids!=pids:
                self.value=None
                self.pids=pids
                self.revision+=1
            if not self.busy and (self.value is None or now-self.last>=self.SAMPLE_SECONDS):
                self.busy=True
                revision=self.revision
                def collect():
                    try:value=sample(rows)
                    except Exception as exc:value={'schema':SCHEMA,'sampled_at':time.time(),'state':'error','error':str(exc),'processes':[]}
                    with self.lock:
                        if self.revision==revision:
                            self.value=value
                            self.last=time.monotonic()
                        self.busy=False
                threading.Thread(target=collect,name='illama-residency-read-only',daemon=True).start()

    def snapshot(self,app):
        self.collect(app)
        with self.lock:
            return copy.deepcopy(self.value or {'schema':SCHEMA,'state':'collecting' if self.pids else 'ready','processes':[]})

def start(app):
    with _services_lock:
        if app not in _services:
            service=_services[app]=Sampler()
            service.start(app)

def stop(app):
    with _services_lock:
        service=_services.pop(app,None)
    if service is not None:
        service.closed=True
        service.wake.set()

def invalidate(app):
    with _services_lock:
        service=_services.get(app)
    if service is not None:
        with service.lock:
            # Keep the last measurement visible while the replacement is collected.
            # A sampler that started before the move cannot publish its old results.
            service.last=float('-inf')
            service.revision+=1
        service.wake.set()

def snapshot(app):
    try:
        with _services_lock:
            if app not in _services:_services[app]=Sampler()
            service=_services[app]
        value=service.snapshot(app)
        module=sys.modules.get('local_vision')
        lifecycles=[getattr(module,'_lifecycle',None),getattr(app,'peer_vision',None)]
        seen=set();value['caches']=[]
        for lifecycle in lifecycles:
            cache=getattr(lifecycle,'cache',None)
            if cache is not None and id(cache) not in seen:
                seen.add(id(cache));size=getattr(cache,'bytes',0)
                if size:value['caches'].append({'kind':'mmproj','name':'이미지 임베딩 결과 캐시','ram_allocated_bytes':size})
        return value
    except (OSError,RuntimeError,AttributeError,ValueError) as exc:
        return {'schema':SCHEMA,'state':'error','error':str(exc),'processes':[]}
