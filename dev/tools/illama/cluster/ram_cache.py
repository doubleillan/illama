"""Named RAM KV transactions, called under the application's inference lock.

The engine owns all state bytes. This module owns only bounded metadata. No files
are written, and unsupported remote layouts never restore a partial checkpoint.
"""
import json,re,time,uuid,urllib.request,urllib.error

KEY=re.compile(r'[a-zA-Z0-9_-]{1,128}\Z')
MAX_BYTES=(1<<63)-1


def specification(value):
    if not isinstance(value,dict) or not KEY.fullmatch(str(value.get('id',''))):
        raise ValueError('A valid RAM cache ID is required.')
    limit=value.get('limit_bytes',0)
    if type(limit) is not int or not 0<=limit<=MAX_BYTES:
        raise ValueError('Invalid RAM cache budget.')
    drops=value.get('drop_ids',[])
    if not isinstance(drops,list) or len(drops)>256 or any(not isinstance(x,str) or not KEY.fullmatch(x) for x in drops):
        raise ValueError('Invalid RAM cache release list.')
    storage=value.get('storage','ram')
    if storage not in ('ram','vram'):raise ValueError('Cache storage must be RAM or VRAM.')
    return {'id':value['id'],'enabled':value.get('enabled',True) is True,
            'storage':storage,'stable_prefix':value.get('stable_prefix') is True,
            'limit_bytes':limit or MAX_BYTES,'owner':str(value.get('owner',''))[:160],
            'actor':str(value.get('actor',''))[:100],'drop_ids':drops}


def character_owned(spec):
    return spec['owner'].startswith('character-chat:') and bool(spec['actor'])


def superseded_character_ids(entries, spec):
    if not character_owned(spec):
        return []
    return [key for key, item in entries.items() if key != spec['id']
            and item.get('owner') == spec['owner'] and item.get('actor') == spec['actor']]


class RamCaches:
    def __init__(self):
        self.session=uuid.uuid4().hex;self.identity=None;self.entries={}

    def synchronize(self,backend):
        status=backend.status()
        identity=(getattr(getattr(backend,'proc',None),'pid',None),status.get('model'),str(getattr(backend,'native',None)),
                  str(getattr(backend,'remote_head',None)))
        if identity!=self.identity:
            self.entries.clear();self.identity=identity;self.session=uuid.uuid4().hex

    def action(self,backend,action,key,limit=0,floor=2*1024**3,storage='ram'):
        native=getattr(backend,'native',None)
        if native is not None:
            return native.cache_action(action,key,limit,floor,storage)
        # A capability handshake prevents falling back to the disk slot API.
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if hasattr(backend,'cache_control'):props=backend.cache_control('/props',None,10)
        else:props=opener.open('http://127.0.0.1:'+str(backend.port)+'/props',timeout=10)
        with props:value=json.loads(props.read())
        if value.get('illama_memory_kv') is not True:
            raise NotImplementedError('현재 실행 엔진에는 RAM KV 저장·복원 기능이 없습니다.')
        try:
            with backend.request('/slots/0?action='+('save' if action=='list' else action),{'storage':'memory','filename':key,
                    'memory_limit_bytes':limit,'memory_floor_bytes':floor,'cache_storage':storage,
                    'memory_action':'list' if action=='list' else ''},timeout=120) as response:
                result=json.loads(response.read())
        except urllib.error.HTTPError as error:
            try:
                data=json.loads(error.read())
                message=(data.get('error') or {}).get('message') if isinstance(data.get('error'),dict) else data.get('message') or data.get('error')
            except (OSError,ValueError):message=None
            if message and 'memory cache update' in message:raise NotImplementedError('상대 PC의 캐릭터 RAM·VRAM 캐시 업데이트가 필요합니다.') from error
            raise RuntimeError(message or 'RAM cache action rejected ('+str(error.code)+')') from error
        return {**{key:result[key] for key in ('storage','ram_bytes','vram_bytes','entries','scope','stages','local_ram_bytes','local_vram_bytes') if key in result},
                'tokens':result.get('n_saved',result.get('n_restored',result.get('n_tokens',0))),
                'bytes':result.get('n_written',result.get('n_read',result.get('n_bytes',0)))}

    def placements(self,backend,change=None):
        self.synchronize(backend)
        if getattr(backend,'native',None) is not None or getattr(backend,'remote_head',None) is not None or getattr(backend,'stage_placement',None):
            raise NotImplementedError('이 실행 방식은 개별 RAM/VRAM 저장본 이동을 지원하지 않습니다.')
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open('http://127.0.0.1:'+str(backend.port)+'/props',timeout=10) as response:
            if json.loads(response.read()).get('illama_cache_placements') is not True:
                raise NotImplementedError('현재 실행기는 개별 저장본 이동을 지원하지 않습니다. illama 실행기를 업데이트하십시오.')
        body={'storage':'memory','filename':change['id'] if change else 'inventory',
              'memory_action':'move' if change else 'placements'}
        if change:body.update(memory_kind=change['kind'],cache_storage=change['storage'])
        try:
            with backend.request('/slots/0?action=save',body,timeout=120) as response:
                result=json.loads(response.read())
        except urllib.error.HTTPError as error:
            try:message=json.loads(error.read()).get('error',{}).get('message')
            except (OSError,ValueError,AttributeError):message=None
            raise RuntimeError(message or '저장본 위치 API를 사용할 수 없습니다. illama 실행기를 업데이트하십시오.') from error
        if not isinstance(result.get('entries'),list):raise RuntimeError('저장본 위치 API 응답이 올바르지 않습니다.')
        return result['entries']

    def drop(self,backend,keys):
        self.synchronize(backend)
        for key in keys:
            if key not in self.entries:continue
            self.action(backend,'erase',key)
            self.entries.pop(key,None)

    def refresh(self,backend):
        self.synchronize(backend)
        if not backend.status().get('model'):return
        try:
            result=self.action(backend,'list','inventory')
            if 'entries' in result:
                self.entries={item['id']:{**self.entries.get(item['id'],{}),**item} for item in result['entries']}
        except Exception:pass  # Older/unsupported execution paths keep last confirmed metadata.

    def begin(self,backend,spec,floor):
        self.synchronize(backend)
        receipt={'id':spec['id'],'session':self.session,'state':'disabled' if not spec['enabled'] else 'missing',
                 'bytes':0,'restored_tokens':0}
        try:
            stale = superseded_character_ids(self.entries, spec)
            self.drop(backend, dict.fromkeys([*spec['drop_ids'], *stale]))
            receipt['drops_applied'] = True
            if not spec['enabled']:
                self.drop(backend,[spec['id']]);return receipt
            old=self.entries.get(spec['id'])
            if old:
                result=self.action(backend,'restore',spec['id'],spec['limit_bytes'],floor,spec['storage'])
                receipt.update(state='restored',bytes=result['bytes'],restored_tokens=result['tokens'])
        except NotImplementedError as error:receipt.update(state='unsupported',reason=str(error))
        except Exception as error:
            receipt.update(state='error',reason=str(error)[:250])
            # A failed transfer is not reusable. The engine invalidates the live prompt.
        return receipt

    def finish(self,backend,spec,receipt,floor):
        if not spec['enabled'] or receipt['state']=='unsupported':return receipt
        try:
            result=self.action(backend,'save',spec['id'],spec['limit_bytes'],floor,spec['storage'])
            self.entries[spec['id']]={**result,'owner':spec['owner'],'actor':spec['actor'],
                                      'model':backend.status().get('model'),
                                      'updated_at':time.time(),'id':spec['id']}
            receipt.update(state='retained',bytes=result['bytes'],tokens=result['tokens'],storage=result.get('storage','ram'),
                           ram_bytes=result.get('ram_bytes',result['bytes']),vram_bytes=result.get('vram_bytes',0),scope=result.get('scope','coordinator_pc'),stages=result.get('stages',[]))
        except NotImplementedError as error:receipt.update(state='unsupported',reason=str(error))
        except Exception as error:
            old=self.entries.get(spec['id']);receipt.update(state='refused' if old else 'error',reason=str(error)[:250])
            if old:receipt['bytes']=old['bytes']
        return receipt

    def prepare_prefix(self,backend,body,spec,receipt,floor):
        """Save before the changing final message, so SWA/recurrent state never rewinds too far."""
        if not spec['enabled'] or not spec['stable_prefix'] or receipt['state']=='unsupported':return None
        if getattr(backend,'native',None) is not None:return None
        messages=body.get('messages',[])
        if len(messages)<2 or any(not isinstance(m.get('content'),str) for m in messages):return None
        def request(path,value):
            with backend.request(path,value,timeout=120) as response:return json.loads(response.read())
        full=request('/apply-template',body)['prompt']
        shorter=dict(body,messages=[*messages[:-1],dict(messages[-1],content='')])
        empty=request('/apply-template',shorter)['prompt']
        tokens=request('/tokenize',{'content':full,'add_special':False,'parse_special':True})['tokens']
        other=request('/tokenize',{'content':empty,'add_special':False,'parse_special':True})['tokens']
        count=0
        for a,b in zip(tokens,other):
            if a!=b:break
            count+=1
        count=min(count,len(tokens)-1)
        if count<1:return None
        prepared=request('/completion',{'prompt':tokens[:count],'n_predict':0,'id_slot':0,'cache_prompt':True,'stream':False,
            'illama_managed_prompt_cache':character_owned(spec)})
        receipt['prefix_tokens']=count
        receipt['prefix_prefill_ms']=(prepared.get('timings') or {}).get('prompt_ms',0)
        receipt['reused_tokens']=min(int(prepared.get('tokens_cached',0)),int(receipt.get('restored_tokens',0)))
        self.finish(backend,spec,receipt,floor)
        return prepared

    @staticmethod
    def prefix_usage(value,receipt):
        usage=value.setdefault('usage',{});timing=value.setdefault('timings',{})
        cached=min(int(receipt.get('reused_tokens',0)),int(usage.get('prompt_tokens',0)))
        usage.setdefault('prompt_tokens_details',{})['cached_tokens']=cached
        timing['cache_n']=cached
        timing['prompt_ms']=float(timing.get('prompt_ms',0))+float(receipt.get('prefix_prefill_ms',0))
        timing['prompt_n']=max(0,int(usage.get('prompt_tokens',0))-cached)
        if timing['prompt_ms']>0:timing['prompt_per_second']=timing['prompt_n']*1000/timing['prompt_ms']


def store(adapter):
    if not hasattr(adapter,'ram_caches'):adapter.ram_caches=RamCaches()
    return adapter.ram_caches
