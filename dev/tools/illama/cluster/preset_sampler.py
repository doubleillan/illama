"""Host a GGUF preset's sampler beside its last layer. The API PC owns the session."""
import copy
import ipaddress
import re
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import engines
import llama_stages
import model_references
import preset_modules
import preset_settings


def endpoint(value, with_id):
    if not isinstance(value,str): raise ValueError("레이어 연결 주소가 없습니다.")
    address, sep, index = value.partition('#')
    host,port=address.rsplit(':',1)
    ipaddress.IPv4Address(host)
    if not port.isdecimal() or not 1024<=int(port)<=65535 or bool(sep)!=with_id or (sep and not re.fullmatch(r'\d{1,3}',index)):
        raise ValueError("레이어 연결 주소가 올바르지 않습니다.")
    return value


def session_id(body):
    ident=body.get('session')
    if not isinstance(ident,str) or not re.fullmatch('[a-f0-9]{32}',ident):
        raise ValueError('잘못된 프리셋 세션입니다.')
    return ident


def safe_settings(settings):
    flags={'draft','performance','specialized-kernels','batch-auto','prefill-async','lookup','fa','ram-margin'}
    bounds={'context':(256,1048576),'threads':(1,1024),'draft-max':(1,63),'batch':(1,8192),'ubatch':(1,8192)}
    result={}
    for key,value in settings.items():
        if key in flags and type(value) is bool:result[key]=value
        elif key=='ram-margin-gib' and type(value) in (int,float):
            import ram_reserve
            ram_reserve.reserve_bytes({key:value})
            result[key]=value
        elif key in bounds and type(value) is int and bounds[key][0]<=value<=bounds[key][1]:result[key]=value
        elif key in ('kv-cache','kv-cache-v') and value in engines.KV_TYPES:result[key]=value
        elif key=='moe-tier' and value in ('moe','dense','auto','tier','vram'):
            result[key]={'vram':'dense','tier':'moe'}.get(value,value)
        elif key in preset_settings.EXPERT_POLICY_ENV:
            result[key]=preset_settings.checked_expert_policy(key,value)
    return result


class EmbeddedHead(llama_stages.Chain):
    """Only this PC's rows are embedded here. The originating controller starts the other PCs."""
    def __init__(self,app,body,model):
        allowed={'pc','model','id','port','start','end','memory','gpu','next','structure','expert_placement',
                 'engram','expert_rank','execution_settings','stage_overrides','draft_model','projector','body_sha256'}
        raw=body['rows']
        if not isinstance(raw,list) or any(not isinstance(r,dict) or set(r)-allowed for r in raw):
            raise ValueError("잘못된 구간 설정입니다.")
        self.rows=llama_stages.valid_rows(copy.deepcopy(raw))
        self.model=model
        for row in self.rows:
            entry=app.catalog.get(row.get('model'))
            if not entry or entry.get('recipe_base'):raise ValueError('작업기에 등록되지 않은 구간 모델입니다.')
            if row['port']!=app.saved['worker']['engine_port']:raise ValueError('작업기의 연산 포트와 일치하지 않습니다.')
            row['pc']='local'
        self.session_key=body.get('key')
        if not isinstance(self.session_key,str) or not re.fullmatch('[a-f0-9]{64}',self.session_key):
            raise ValueError('구간 연결 키가 올바르지 않습니다.')
        self.prev=endpoint(body['prev'],True)
        self.hub=endpoint(body['hub'],False)
        self.local=app.stages
        self.resolve=lambda mid:app.catalog.get(mid)['path']
        self.port_of=lambda pc:self.rows[-1]['port']
        self.address_of=lambda pc:app.saved['worker']['bind']
        self.free_order=True
        self.embedded=False
        self.head_only=True
        self.sampler_pc='local'

    def plan(self):return [dict(r) for r in self.rows]
    def endpoints(self):return self.prev,self.server_layers()
    def route_endpoint(self):return self.hub
    def start(self,*args):return self.endpoints()
    def stop(self):pass
    def cleanup_pending(self):return False
    def server_model(self,_):return self.model
    def server_placement(self):
        row=self.rows[-1]
        return {'memory':row['memory'],'gpu':row.get('gpu') or 0}


class Worker:
    def __init__(self,app):
        self.app=app
        self.guard=threading.RLock()
        self.session=None
        self.backend=None

    def alive(self):
        return self.backend is not None and (self.backend.proc is None or self.backend.proc.poll() is None)

    def preflight(self,body):
        row=body['last']
        entry=self.app.catalog.get(row.get('model'))
        if not entry or entry.get('recipe_base'):raise ValueError('마지막 구간의 본체가 이 작업기에 없습니다.')
        ref=preset_modules.checked_reference(row['draft_model'],'draft_model') if 'draft_model' in row else None
        if row.get('body_sha256') and model_references.digest(entry['path'])!=row['body_sha256']:
            raise ValueError('저장된 출력 구간의 본체가 변경되었습니다.')
        return model_references.row_output(self.app.catalog,entry,ref)

    def start(self,body):
        sid=session_id(body)
        with self.guard:
            if self.app.active() or self.app.llama.chain is not None:
                raise RuntimeError('이 작업기에서 다른 모델을 사용 중입니다.')
            model=self.preflight(body)
            chain=EmbeddedHead(self.app,body,model['id'])
            if chain.rows[-1]['model']!=model['id']:raise ValueError('출력 모델과 마지막 구간이 일치하지 않습니다.')
            opts=safe_settings(body['settings'])
            ctx=opts['context']
            # The worker endpoint holds the exclusive API lock. A local model
            # may still be resident after its last request, but cannot be generating.
            warning = self.app.llama.stop()
            if warning:
                raise RuntimeError(warning)
            backend=engines.LlamaBackend(self.app.data/'preset-head',server=self.app.llama.server,
                        settings=lambda _:opts,chain=lambda _:chain)
            self.backend,self.session=backend,sid
            try:backend.ensure(model,context=ctx)
            except BaseException:
                self.stop(sid)
                raise
        return {'model':model['id'],'draft':bool(model.get('mtp') or model.get('draft_path'))}

    def stop(self,sid=None):
        with self.guard:
            if sid is not None and sid!=self.session:return
            if self.backend:self.backend.stop()
            self.session,self.backend=None,None

    def upstream(self,body):
        sid=session_id(body)
        with self.guard:
            if self.session!=sid or not self.alive():raise RuntimeError('종료된 프리셋 세션입니다.')
            request=dict(body['request'],model=self.backend.model['id'])
            request.pop('illama_vision',None)
            return self.backend,request


def cache_request(path,body):
    allowed={'/props','/apply-template','/tokenize','/completion','/slots/0?action=save','/slots/0?action=restore','/slots/0?action=erase'}
    if path not in allowed:raise ValueError('지원하지 않는 캐시 제어 경로입니다.')
    if body is not None and not isinstance(body,dict):raise ValueError('캐시 제어 객체가 필요합니다.')
    value=dict(body or {})
    if path.startswith('/slots/'):
        import ram_cache
        import reasoning_cache
        key = str(value.get('filename', ''))
        disk = (path.endswith(('=save', '=restore')) and value.get('storage') == 'disk'
                and key.endswith('.llama.dsp') and reasoning_cache.NAME.fullmatch(key[:-10]))
        if not disk and (value.get('storage') != 'memory' or not ram_cache.KEY.fullmatch(key)):
            raise ValueError('Invalid remote checkpoint.')
        if disk: return {'storage':'disk','filename':key}
    if path=='/completion':
        if type(value.get('n_predict')) is not int or value['n_predict']!=0 or value.get('stream') is not False:raise ValueError('캐시 준비 요청은 출력 없이 실행해야 합니다.')
        prompt=value.get('prompt')
        if not isinstance(prompt,list) or not 1<=len(prompt)<=1048576 or any(type(t) is not int or t<0 for t in prompt):raise ValueError('캐시 준비 토큰이 올바르지 않습니다.')
    return value


class RemoteHead:
    """Process-like lifetime for the existing LlamaBackend. All requests use the paired worker endpoint."""
    def __init__(self,chain):
        self.chain=chain
        self.node=chain.sampler_node
        self.session=secrets.token_hex(16)
        self.closed=False
        self.stale=False
        self.start_attempted=False
        self.stop_confirmed=False
        self.cleanup_errors={}

    def load(self,model,opts,ctx):
        from pc_connect import remote
        from pc_connect import ensure_remote_worker
        ensure_remote_worker(self.node)
        peer=remote(self.node,'profile',{},timeout=30,detail=True)
        if any(v!='auto' for row in self.chain.rows for k,v in row.get('execution_settings',{}).items() if k in preset_settings.EXPERT_POLICY_ENV) and peer.get('capabilities',{}).get('expert_eviction_policies')!=1:
            raise RuntimeError('샘플러 PC의 전문가 교체 정책 지원을 업데이트하십시오.')
        if peer.get('capabilities',{}).get('preset_row_modules')!=1:
            raise RuntimeError(f"{self.node['name']} 작업기에 구간별 모듈 업데이트가 필요합니다.")
        chain=self.chain
        chain.head_only=True
        last=chain.rows[-1]
        info=remote(self.node,'preset-head/check',{'last':last},timeout=900,detail=True)
        settings=safe_settings(dict(opts,context=ctx))
        settings.update(last.get('execution_settings',{}))
        stage={'context':ctx,'batch':128,'threads':opts.get('threads'),'performance':opts.get('performance') is True,
               'rollback':info['rollback'] if settings.get('draft') is not False else 0}
        stage.update({k:opts[k] for k in ('ram-margin','ram-margin-gib','moe-tier') if k in opts})
        if settings.get('draft-max') and stage['rollback']:stage['rollback']=settings['draft-max']+1
        k=opts.get('kv-cache','int8')
        if k:stage.update(cache_k=engines.KV_TYPES[k],cache_v=engines.KV_TYPES[opts.get('kv-cache-v') or k])
        key=secrets.token_hex(32)
        rows=chain.plan()
        head_rows=[r for r in rows if r['pc']==chain.sampler_pc]
        # Stage file names and model IDs are interpreted only by their owning PC.
        for row in head_rows:row['gpu']=row.get('gpu') or 0
        chain.embedded=True
        try:
            base=model.get('recipe_base') or model['id']
            identity = llama_stages.model_facts(model['path'])['identity']
            request = {'session':self.session, 'key':key, 'last':last, 'rows':head_rows, 'settings':settings,
                       'prev':chain.endpoints()[0], 'hub':chain.route_endpoint()}
            # The native sampler retries its first stage connection during startup. Its own
            # weights and the other PCs' stages can load concurrently.
            with ThreadPoolExecutor(max_workers=2) as workers:
                stages = workers.submit(chain.start, self.session, key, base, identity, model['path'], stage)
                self.start_attempted = True
                head = workers.submit(remote, self.node, 'preset-head/start', request, timeout=1800, detail=True)
                for future in as_completed((stages, head)):
                    if future.exception() is not None:
                        if not stages.done():
                            chain.stop()
                        if not head.done():
                            # Reconcile a start that might still be arriving on the worker.
                            try: remote(self.node, 'preset-head/stop', {'session':self.session}, timeout=60)
                            except Exception: pass
                    future.result()
        except BaseException:
            try:self.terminate()
            except Exception:pass  # preserve the load error when its worker is unreachable
            finally:chain.stop()
            raise

    def poll(self):return 0 if self.closed or self.stale else None
    def terminate(self):
        from pc_connect import remote
        self.closed=True
        if self.cleanup_pending():
            try:remote(self.node,'preset-head/stop',{'session':self.session},timeout=60,detail=True)
            except Exception as error:
                self.cleanup_errors[self.node['name']]=str(error)
                raise
            self.stop_confirmed=True
            self.cleanup_errors.clear()
    def cleanup_pending(self):return self.start_attempted and not self.stop_confirmed
    def wait(self,timeout=None):return 0
    def cache_control(self,path,body=None,timeout=120):
        from pc_connect import worker_request
        value=cache_request(path,body)
        opener,request=worker_request(self.node,'preset-head/cache',{'session':self.session,'path':path,'request':value})
        try:return opener.open(request,timeout=timeout)
        except OSError as error:
            if getattr(error,'code',None) in (404,405):raise NotImplementedError('출력 PC의 캐릭터 RAM·VRAM 캐시 업데이트가 필요합니다.') from error
            raise

    def request(self,path,body,timeout):
        if path!='/v1/chat/completions':return self.cache_control(path,body,timeout)
        from pc_connect import worker_request
        if path!='/v1/chat/completions':raise ValueError('지원하지 않는 프리셋 경로입니다.')
        payload={'session':self.session,'request':dict(body)}
        payload['request'].pop('illama_vision',None)
        if getattr(body,'packed_images',None):payload['images']=body.packed_images
        opener,request=worker_request(self.node,'preset-head/request',payload)
        try:return opener.open(request,timeout=timeout)
        except OSError as exc:
            if getattr(exc,'code',None) in (None,404,409,502,503):self.stale=True
            raise
