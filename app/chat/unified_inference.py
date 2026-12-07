"""All local models run through the illama controller and native executable."""
import base64,json,sys,threading,urllib.request
from contextlib import contextmanager
from api_providers import is_api_model
from inference_nodes import InferenceNodes,request_json
from local_inference import LocalInferenceError,LocalStore
from illama_inference import MODEL_ID,ROUTE,LEGACY_ROUTE,BASE,reservation,IllamaThinkingRegistry
from runtime_metrics import openai_metrics

def controller():
    app=getattr(sys.modules.get('illama_chat'),'UNIFIED_CONTROLLER',None)
    if app is None:raise LocalInferenceError('illama 통합 실행 파일로 서버를 시작하십시오.')
    return app

def deepseek(name):
    """DeepSeek's two-PC run or a layer layout of its files: DeepSeek's engine and chat format"""
    name=name.removeprefix('illama/')
    if name==MODEL_ID:return True
    try:entry=controller().catalog.get(name)
    except LocalInferenceError:return False
    return bool(entry and entry.get('engine')=='moe')

def chat_context(options):
    try: size = int((options or {}).get('num_ctx') or 0)
    except (ValueError, TypeError): return None
    return max(256, min(size, 1048576)) if size else None

class UnifiedNodes(InferenceNodes):
    def resolve_model(self,node_id,model):
        if model==LEGACY_ROUTE:return 'illama/'+MODEL_ID
        if is_api_model(model):return model
        name=str(model or '')
        for prefix in ('illama/','illama/','llama/'):
            if name.startswith(prefix):name=name[len(prefix):];break
        if name==MODEL_ID:return 'illama/'+name
        import engines
        name=engines.canonical_model_id(name)
        catalog=controller().catalog.refresh()
        aliases={'raon-1-mini-q4':'raon-1-mini-preview-Q4_K_M','raon-1-mini-q4-dflash':'raon-1-mini-preview-Q4_K_M-dflash'}
        name=aliases.get(name.removesuffix(':latest'),name)
        if name not in catalog and name+':latest' in catalog:name+=':latest'
        return 'illama/'+name

    def models(self,node_id):
        rows=self.provider('/api/tags')['models']
        return {'models':[r['name'] for r in rows],'errors':[],'illama_profiles':[],
                'llama_profiles':[],'illama_profiles':[{'name':r['name'],'display_name':r.get('display_name'),'is_preset':r.get('is_preset',False)} for r in rows if r.get('backend')=='illama']}

    def _ensure_model(self,node_id,model,progress=None,options=None):
        if is_api_model(model):return {'reused':True}
        model=self.resolve_model(node_id,model);name=model.removeprefix('illama/')
        before=self.provider.runtime.status()
        if name not in before['models']:raise self.Error('설치된 illama 모델을 선택하십시오.')
        # the chat's context (input + output): the model runs with it (alone, split or as a preset), so it goes with every load
        context=None if deepseek(name) else chat_context(options)
        entry=controller().catalog.get(name)
        if name in before['loaded_models'] and not deepseek(name) and controller().llama.matches(entry,context,parallel_slots=1):
            return {'reused':True}
        if deepseek(name) and name in before['loaded_models'] and controller().api.loaded_signature==controller().api.load_signature(None if name==MODEL_ID else name):
            return {'reused':True}
        self.report(progress,'loading',engine='illama',runtime_model=name)
        request_json(self.provider.api_base,'/v1/illama/load',payload={'model':name,'parallel_slots':1,**({'context':context} if context else {})},timeout=3600)
        return {'reused':False}

    def _control(self,node_id,engine,action='status',selection='',options=None):
        if node_id!='local' or engine!='illama':raise self.Error('로컬 모델 실행기는 illama로 통합되었습니다.',404)
        if action=='status':return self.provider.runtime.status()
        if action=='load':return self.select_model('local',selection or 'illama/'+MODEL_ID)
        if action!='unload':raise self.Error('모델 로드·언로드만 지원합니다.')
        if not self.node_lock('local').acquire(blocking=False):raise self.Error('추론이 끝난 뒤 언로드하십시오.',409)
        try:
            if self.selection_status('local').get('operation'):raise self.Error('모델 전환 중입니다.',409)
            for model in self.provider.runtime.status()['loaded_models']:
                request_json(self.provider.api_base,'/v1/illama/unload',payload={'model':model},timeout=3600)
            return {'accepted':True,'operation':None}
        finally:self.node_lock('local').release()

    def call(self,node_id,payload,timeout=600,progress=None):
        payload={**payload,'model':self.resolve_model(node_id,payload['model'])}
        with reservation(self):
            self.ensure_model(node_id,payload['model'],progress,payload.get('options'))
            return self.provider('/api/chat',payload,timeout)

class UnifiedRuntime:
    def status(self):
        app=controller();local=app.llama.status()['model'];ds=app.api.info()
        # DeepSeek's files run only as a layout's rows: the chat lists its layouts (presets), not the files
        rows=[{'id':MODEL_ID,'model':MODEL_ID,'route_model':'illama/'+MODEL_ID}]+[
            {'id':m['id'],'model':m['id'],'route_model':'illama/'+m['id'],
             'display_name':m.get('name') if m.get('recipe_base') else None,'is_preset':bool(m.get('recipe_base'))} for m in app.catalog.refresh().values()
            if m.get('engine','llama')=='llama' or m.get('recipe_base')]
        layout=getattr(app,'layout_session',lambda:None)()
        loaded=([layout or MODEL_ID] if ds.get('loaded') else [])+([local] if local else [])
        return {'managed':True,'configured':True,'online':True,'loaded':bool(loaded),'loaded_models':loaded,
                'model':loaded[0] if loaded else '', 'models':[r['model'] for r in rows],
                'profiles':rows,'actions':['load','unload'],'operation':None,'error':''}

class UnifiedTransport:
    def __init__(self,fallback,api_base=BASE):self.fallback=fallback;self.api_base=api_base;self.runtime=UnifiedRuntime()
    def wire(self,payload,stream=False):
        from inference_nodes import openai_payload
        body=openai_payload(payload);body['model']=payload['model'].removeprefix('illama/');body['stream']=stream
        for key in ('top_p','top_k','min_p','repeat_penalty','presence_penalty','frequency_penalty','stop'):
            if key in (payload.get('options') or {}):body[key]=payload['options'][key]
        for key in ('tools','tool_choice'):
            if key in payload:body[key]=payload[key]
        if deepseek(body['model']):
            from illama_inference import IllamaTransport
            wired = dict(IllamaTransport.wire(payload, stream), model=body['model'],
                         chat_template_kwargs=payload.get('chat_template_kwargs') or {})
            for key in ('illama_capture_reasoning', 'illama_continue_reasoning', 'illama_reasoning_slot', 'illama_live_id', 'illama_tps_limit'):
                if key in payload:
                    wired[key] = payload[key]
            for key in ('temperature', 'top_p', 'top_k', 'min_p', 'repeat_penalty', 'presence_penalty', 'frequency_penalty', 'seed', 'stop'):
                if key in (payload.get('options') or {}):
                    wired[key] = payload['options'][key]
            return wired
        for key in ('illama_capture_reasoning', 'illama_continue_reasoning', 'illama_reasoning_slot', 'illama_live_id', 'illama_tps_limit'):
            if key in payload:
                body[key] = payload[key]
        if 'illama_continue_reasoning' in payload:
            body.update(continue_final_message='reasoning_content', add_generation_prompt=False)
        context = chat_context(payload.get('options'))
        if context is not None: body['context'] = context
        body['parallel_slots'] = 1
        # Omitted thinking selects the template default, not an explicit off request.
        # Keep model-declared levels (including xhigh) intact on illama's own API.
        from thinking_controls import reasoning_effort
        body.pop('reasoning_effort',None)
        body.update(reasoning_effort(payload.get('think')))
        # Preserve Ollama-style inline images when using the embedded llama vision model.
        messages=[]
        for m in payload.get('messages',[]):
            row={k:v for k,v in m.items() if k!='images'}
            if m.get('images'):
                row['content']=[{'type':'text','text':m.get('content','')}]+[
                    {'type':'image_url','image_url':{'url':'data:image/png;base64,'+v}} for v in m['images']]
            messages.append(row)
        body['messages']=messages
        if 'chat_template_kwargs' in payload:body['chat_template_kwargs']=payload['chat_template_kwargs']
        if stream:body['stream_options']={'include_usage':True}
        return body
    def __call__(self,path,payload=None,timeout=600):
        if path in ('/api/tags','/api/ps'):
            state=self.runtime.status();loaded=state['loaded_models']
            rows=[{'name':'illama/'+p['model'],'model':'illama/'+p['model'],'backend':'illama',
                   'display_name':p.get('display_name'),'is_preset':p.get('is_preset',False)} for p in state['profiles']
                  if path=='/api/tags' or p['model'] in loaded]
            chat=sys.modules.get('illama_chat')
            if path=='/api/tags' and chat:rows+=chat.API_PROVIDERS.model_listing()['models']
            return {'models':rows}
        if path=='/api/chat' and payload and payload['model'].startswith('illama/'):
            result=request_json(self.api_base,'/v1/chat/completions',payload=self.wire(payload),timeout=timeout)
            m=result['choices'][0]['message']
            return {'model':payload['model'],'backend':'illama','done':True,'message':{'role':'assistant','content':m.get('content') or '',
                    'thinking':m.get('reasoning_content') or ''},**openai_metrics(result)}
        return self.fallback(path,payload=payload,timeout=timeout)
    def stream(self,payload,timeout,progress=None):
        req=urllib.request.Request(self.api_base+'/v1/chat/completions',data=json.dumps(self.wire(payload,True)).encode(),headers={'Content-Type':'application/json'})
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}));metrics={};finished=False;done=False;decode_started=False
        checkpoint = None
        with opener.open(req,timeout=timeout) as response:
            for raw in response:
                line=raw.decode().strip()
                if line.startswith(':'):
                    yield {'model':payload['model'],'backend':'illama','done':False,'message':{'content':''},'keep_alive':True}
                    continue
                if not line.startswith('data:'):continue
                data=line[5:].strip()
                if data=='[DONE]':done=True;break
                event=json.loads(data)
                if event.get('error'):
                    error = event['error']
                    raise LocalInferenceError(str(error.get('message') or error) if isinstance(error, dict) else str(error))
                if payload.get('illama_capture_reasoning') and 'reasoning_checkpoint' in (event.get('x_illama') or {}):
                    checkpoint = event['x_illama']['reasoning_checkpoint']
                forced = (event.get('x_illama') or {}).get('forced_thought')
                if forced:
                    yield {'model':payload['model'],'backend':'illama','done':False,
                           'message':{'thinking':forced['text'],'content':''},'forced_thought':forced}
                pp = event.get('prompt_progress')
                if isinstance(pp, dict) and progress is not None and not decode_started:
                    total = int(pp.get('total') or 0)
                    cached = int(pp.get('cache') or 0)
                    done_n = int(pp.get('processed') or 0)
                    if total > 0: done_n = min(total, done_n)
                    fresh = max(0, done_n - cached)
                    t_ms = float(pp.get('time_ms') or 0.0)
                    pct = int(round(100 * done_n / total)) if total > 0 else 0
                    tps = (fresh * 1000.0 / t_ms) if (fresh > 0 and t_ms > 0) else None
                    progress({'phase': 'prefill', 'engine': 'illama', 'processed': done_n, 'fresh': fresh,
                              'cached': cached, 'total': total, 'percent': min(100, max(0, pct)),
                              'tps': round(tps, 1) if tps is not None else None})
                update=openai_metrics(event)
                metrics.update(update)
                if update:
                    yield {'model':payload['model'],'backend':'illama','done':False,
                           'message':{'content':''},**metrics}
                for choice in event.get('choices',[]):
                    d=choice.get('delta') or {}
                    if d:
                        if not decode_started and (d.get('content') or d.get('reasoning_content') or d.get('reasoning')):
                            decode_started=True
                            if progress is not None: progress({'phase': 'inferencing', 'engine': 'illama'})
                        yield {'model':payload['model'],'backend':'illama','done':False,'message':{'role':'assistant',
                        'content':d.get('content') or '','thinking':d.get('reasoning_content') or d.get('reasoning') or ''}}
                    if choice.get('finish_reason') is not None:finished=True
        if not done or not finished:raise LocalInferenceError('응답 완료 전에 illama 연결이 종료되었습니다.')
        yield {'model':payload['model'],'backend':'illama','done':True,'message':{'content':''},**metrics,
               **({'reasoning_checkpoint': checkpoint} if checkpoint is not None else {})}

class UnifiedLocalInference:
    def __init__(self,data_dir,provider,*_,api_base=BASE):
        self.provider=UnifiedTransport(provider,api_base=api_base);self.nodes=UnifiedNodes(LocalStore(),self.provider,LocalInferenceError)
        self.active=0;self._active_guard=threading.Lock()
    @contextmanager
    def active_job(self):
        with self._active_guard:self.active+=1
        try:yield
        finally:
            with self._active_guard:self.active-=1
    def request(self,path,payload=None,timeout=600):
        if path=='/api/chat' and payload:
            with self.active_job():return self.nodes.call('local',payload,timeout)
        return self.provider(path,payload,timeout)
    def stream(self,payload,fallback,timeout=600,progress=None):
        payload={**payload,'model':self.nodes.resolve_model('local',payload.get('model'))}
        with self.active_job():
            if is_api_model(payload['model']):yield from fallback(payload,timeout);return
            with reservation(self.nodes):
                prepared=self.nodes.ensure_model('local',payload['model'],progress,payload.get('options'))
                self.nodes.report(progress,'inferencing',engine='illama',model_reused=prepared['reused'])
                yield from self.provider.stream(payload,timeout,progress=progress)
    def dispatch(self,method,path,data=None):
        data=data or {};parts=path.strip('/').split('/')
        if method=='GET' and parts==['api','inference-nodes']:return {'nodes':self.nodes.all()}
        if parts[:3]!=['api','inference-nodes','local']:raise LocalInferenceError('요청한 기능이 없습니다.',404)
        if len(parts)==4 and parts[3]=='models' and method=='GET':return self.nodes.models('local')
        if len(parts)==4 and parts[3]=='select':
            return self.nodes.selection_status('local') if method=='GET' else self.nodes.select_model('local',data.get('model',''),data.get('options'))
        if len(parts)==4 and parts[3]=='model-settings' and method=='POST':
            # a local model's execution settings ({model}: show, {model, settings}: save for its next load)
            name=self.nodes.resolve_model('local',data.get('model','')).removeprefix('illama/')
            try:
                app=controller()
                if 'settings' not in data: return app.local_model_view(name)
                return app.application_model_settings({'model':name,'settings':data['settings']})
            except LocalInferenceError:raise
            except Exception as exc:
                if type(exc).__name__!='Problem':raise
                raise LocalInferenceError(str(exc),getattr(exc,'status',400)) from None
        if len(parts)==4 and parts[3]=='illama' and method=='GET':return self.nodes.control('local','illama')
        if len(parts)==5 and parts[3]=='illama' and method=='POST':return self.nodes.control('local','illama',parts[4],data.get('model') or data.get('profile',''))
        raise LocalInferenceError('별도 로컬 실행기는 illama로 통합되었습니다.',404)

class UnifiedThinkingRegistry(IllamaThinkingRegistry):
    def _discover(self,model):
        from thinking_controls import from_metadata,gguf_template,tokenizer_template
        from pathlib import Path
        if not is_api_model(model) and deepseek(model):return super()._discover(ROUTE)   # DeepSeek's own controls
        if not is_api_model(model) and not deepseek(model):
            route=self.local().nodes.resolve_model('local',model)
            entry=controller().catalog.get(route.removeprefix('illama/'))
            if entry:
                if entry.get('native_config'):
                    from standalone_layout import load_native
                    cfg=load_native(entry['native_config'])
                    if cfg.get('thinking'):return from_metadata({'thinking':cfg['thinking']},'native')
                    return from_metadata({'template':tokenizer_template(Path(cfg['tokenizer']))},'native')
                return from_metadata({'template':gguf_template(entry['path'])},'illama')
        return super()._discover(model)
