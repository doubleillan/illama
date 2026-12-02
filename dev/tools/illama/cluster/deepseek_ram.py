"""Character-owned stable-prefix snapshots, entirely inside DeepSeek engine RAM."""
import hashlib,time,uuid
from ram_cache import specification, superseded_character_ids


def prepare(proc,cfg,body,tokens):
    spec=specification(body['_ram_cache']);entries=getattr(proc,'actor_caches',{})
    proc.actor_caches=entries
    pending_releases = getattr(proc, 'actor_cache_releases', set())
    proc.actor_cache_releases = pending_releases
    receipt={'id':spec['id'],'session':str(proc.proc.pid),'bytes':0,'state':'disabled',
             'restored_tokens':0,'drops_applied':False,'scope':'all_stages'}
    if not getattr(proc,'can_ram',False):
        receipt.update(state='unsupported',reason='DeepSeek 실행 엔진의 RAM KV 업데이트가 필요합니다.')
        return receipt
    if spec['storage']=='vram' and not getattr(proc,'can_vram',False):
        receipt.update(state='unsupported',reason='DeepSeek 실행 엔진의 VRAM KV 업데이트가 필요합니다.')
        return receipt
    floor=int(float(cfg.get('ram-margin-gib',2))*1024**3)
    timeout=cfg['timeout']
    def execute(action,name):
        metadata={}
        def event(value):
            if value.get('event')=='ram_cache':metadata.update(value)
        result=proc.command(action+' '+name,timeout,event)
        return metadata,result
    def drop(entry):
        # The >80-character RAM name is rejected before file I/O by older peers.
        name='ar_0_0_'+entry['key']
        execute('save-prefix',name)
    try:
        for name in list(pending_releases):
            try:
                execute('save-prefix', name)
            except Exception:
                continue
            pending_releases.discard(name)
        stale = superseded_character_ids(entries, spec)
        for key in dict.fromkeys([*spec['drop_ids'], *stale]):
            if key in entries:drop(entries[key]);entries.pop(key,None)
        receipt['drops_applied']=True
        if not spec['enabled']:
            if spec['id'] in entries:drop(entries[spec['id']]);entries.pop(spec['id'],None)
            return receipt
        receipt['state']='missing'
        stable=body.get('_ram_prefix_tokens',0)
        if type(stable) is not int or not 1<=stable<len(tokens):
            receipt.update(state='unsupported',reason='이 입력에는 분리 가능한 안정 접두사가 없습니다.');return receipt
        old=entries.get(spec['id'])
        reused=0
        if old and old.get('image_key')==body.get('image_key') and len(old['tokens'])<=stable and tokens[:len(old['tokens'])]==old['tokens']:
            start=time.perf_counter();execute('load-prefix',old['name']);proc.history=list(old['tokens'])
            reused=len(proc.history);receipt.update(restored_tokens=reused,restore_ms=(time.perf_counter()-start)*1000)
        else:proc.history=[]
        fresh=tokens[len(proc.history):stable]
        if fresh:
            start=time.perf_counter()
            proc.command(('append ' if proc.history else 'prompt ')+str(len(fresh))+' '+' '.join(map(str,fresh)),timeout)
            receipt['prefix_prefill_ms']=(time.perf_counter()-start)*1000
        proc.history=list(tokens[:stable])
        key=hashlib.sha256(spec['id'].encode()).hexdigest()+uuid.uuid4().hex[:16]
        name=('av_' if spec['storage']=='vram' else 'ar_')+str(spec['limit_bytes'])+'_'+str(floor)+'_'+key
        start=time.perf_counter()
        try:
            metadata,_ = execute('save-prefix', name)
            if not metadata.get('bytes') or metadata.get('complete') is False:
                raise RuntimeError('Engine did not confirm RAM snapshot bytes.')
        except Exception:
            # A remote prepare may have succeeded before a local refusal.
            cleanup = 'ar_0_0_' + key
            try:
                execute('save-prefix', cleanup)
            except Exception:
                pending_releases.add(cleanup)
            raise
        entries[spec['id']]={'owner':spec['owner'],'actor':spec['actor'],'key':key,'name':name,'tokens':list(proc.history),'bytes':metadata['bytes'],'image_key':body.get('image_key'),'storage':spec['storage'],'ram_bytes':metadata.get('ram_bytes',metadata['bytes']),'vram_bytes':metadata.get('vram_bytes',0)}
        receipt.update(state='retained',bytes=metadata['bytes'],storage=spec['storage'],ram_bytes=metadata.get('ram_bytes',metadata['bytes']),vram_bytes=metadata.get('vram_bytes',0),tokens=stable,local_bytes=metadata.get('local_bytes'),remote_bytes=metadata.get('remote_bytes'),save_ms=(time.perf_counter()-start)*1000)
        if old:
            try:drop(old)
            except Exception:
                pending_releases.add('ar_0_0_'+old['key'])
                receipt['release_pending'] = True
    except Exception as error:
        # Generation may safely start over; no half-restored state is trusted.
        proc.history=[]
        old=entries.get(spec['id'])
        receipt.update(state='refused' if old else 'error',bytes=old['bytes'] if old else 0,restored_tokens=0,reason=str(error)[:250])
    return receipt


def status(app,keys=()):
    proc=getattr(app,'front',None)
    if proc is None:return []
    if not proc.guard.acquire(blocking=False):raise RuntimeError('DeepSeek inference is in progress.')
    try:
        entries=getattr(proc,'actor_caches',{})
        timeout=app.saved['profiles']['front']['timeout']
        pending_releases = getattr(proc, 'actor_cache_releases', set())
        for name in list(pending_releases):
            try:
                proc.command('save-prefix '+name, timeout)
            except Exception:
                continue
            pending_releases.discard(name)
        for key in keys:
            entry=entries.get(key)
            if entry:
                proc.command('save-prefix ar_0_0_'+entry['key'],timeout)
                entries.pop(key,None)
        for key,value in list(entries.items()):
            measured={}
            proc.command('save-prefix at_0_0_'+value['key'],timeout,lambda event:measured.update(event) if event.get('event')=='ram_cache' else None)
            if not measured.get('bytes') or measured.get('complete') is False:
                proc.command('save-prefix ar_0_0_'+value['key'],timeout)
                entries.pop(key,None);continue
            value.update({field:measured[field] for field in ('bytes','ram_bytes','vram_bytes','local_bytes','remote_bytes') if field in measured})
        return [{'id':key,'bytes':value['bytes'],'tokens':len(value['tokens']),'storage':value.get('storage','ram'),
                 'ram_bytes':value.get('ram_bytes',value['bytes']),'vram_bytes':value.get('vram_bytes',0),
                 'scope':'all_stages','owner':value.get('owner',''),'actor':value.get('actor','')}
                for key,value in entries.items()]
    finally:proc.guard.release()
