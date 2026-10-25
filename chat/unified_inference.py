"""All local models run through the illama controller and native executable."""
import base64,json,sys,threading,urllib.request
from contextlib import contextmanager
from api_providers import is_api_model
from inference_nodes import InferenceNodes,request_json
from local_inference import LocalInferenceError,LocalStore
from illama_inference import MODEL_ID,LEGACY_ROUTE,BASE,reservation,IllamaThinkingRegistry
from runtime_metrics import openai_metrics

def controller():
    app=getattr(sys.modules.get('illama_chat'),'UNIFIED_CONTROLLER',None)
    if app is None:raise LocalInferenceError('illama 통합 실행 파일로 서버를 시작하십시오.')
    return app

class UnifiedNodes(InferenceNodes):
    def resolve_model(self,node_id,model):
        if model==LEGACY_ROUTE:return 'illama/'+MODEL_ID
        if is_api_model(model):return model
        name=str(model or '')
        for prefix in ('illama/','strata/','kllama/'):
            if name.startswith(prefix):name=name[len(prefix):];break
        if name==MODEL_ID:return 'illama/'+name
        catalog=controller().catalog.refresh()
        aliases={'raon-1-mini-q4':'raon-1-mini-preview-Q4_K_M','raon-1-mini-q4-dflash':'raon-1-mini-preview-Q4_K_M-dflash'}
        name=aliases.get(name.removesuffix(':latest'),name)
        if name not in catalog and name+':latest' in catalog:name+=':latest'
        return 'illama/'+name

    def models(self,node_id):
        rows=self.provider('/api/tags')['models']
        return {'models':[r['name'] for r in rows],'errors':[],'strata_profiles':[],
                'kllama_profiles':[],'illama_profiles':[{'name':r['name']} for r in rows if r.get('backend')=='illama']}

    def _ensure_model(self,node_id,model,progress=None,options=None):
        if is_api_model(model):return {'reused':True}
        model=self.resolve_model(node_id,model);name=model.removeprefix('illama/')
        before=self.provider.runtime.status()
        if name not in before['models']:raise self.Error('설치된 illama 모델을 선택하십시오.')
        if name in before['loaded_models']:return {'reused':True}
        self.report(progress,'loading',engine='illama',runtime_model=name)
        request_json(BASE,'/v1/illama/load',payload={'model':name},timeout=3600)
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
                request_json(BASE,'/v1/illama/unload',payload={'model':model},timeout=3600)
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
        rows=[{'id':MODEL_ID,'model':MODEL_ID,'route_model':'illama/'+MODEL_ID}]+[
            {'id':m['id'],'model':m['id'],'route_model':'illama/'+m['id']} for m in app.catalog.refresh().values()]
        loaded=([MODEL_ID] if ds.get('loaded') else [])+([local] if local else [])
        return {'managed':True,'configured':True,'online':True,'loaded':bool(loaded),'loaded_models':loaded,
                'model':loaded[0] if loaded else '', 'models':[r['model'] for r in rows],
                'profiles':rows,'actions':['load','unload'],'operation':None,'error':''}

class UnifiedTransport:
    def __init__(self,fallback):self.fallback=fallback;self.runtime=UnifiedRuntime()
    def wire(self,payload,stream=False):
        from inference_nodes import openai_payload
        body=openai_payload(payload);body['model']=payload['model'].removeprefix('illama/');body['stream']=stream
        for key in ('top_p','top_k','min_p','repeat_penalty','presence_penalty','frequency_penalty','stop'):
            if key in (payload.get('options') or {}):body[key]=payload['options'][key]
        for key in ('tools','tool_choice'):
            if key in payload:body[key]=payload[key]
        if body['model']==MODEL_ID:
            from illama_inference import IllamaTransport
            return IllamaTransport.wire(payload,stream)
        # Preserve Ollama-style inline images when using the embedded llama vision model.
        messages=[]
        for m in payload.get('messages',[]):
            row={k:v for k,v in m.items() if k!='images'}
            if m.get('images'):
                row['content']=[{'type':'text','text':m.get('content','')}]+[
                    {'type':'image_url','image_url':{'url':'data:image/png;base64,'+v}} for v in m['images']]
            messages.append(row)
        body['messages']=messages
        if stream:body['stream_options']={'include_usage':True}
        return body
    def __call__(self,path,payload=None,timeout=600):
        if path in ('/api/tags','/api/ps'):
            state=self.runtime.status();loaded=state['loaded_models']
            rows=[{'name':'illama/'+p['model'],'model':'illama/'+p['model'],'backend':'illama'} for p in state['profiles']
                  if path=='/api/tags' or p['model'] in loaded]
            chat=sys.modules.get('illama_chat')
            if path=='/api/tags' and chat:rows+=chat.API_PROVIDERS.model_listing()['models']
            return {'models':rows}
        if path=='/api/chat' and payload and payload['model'].startswith('illama/'):
            result=request_json(BASE,'/v1/chat/completions',payload=self.wire(payload),timeout=timeout)
            m=result['choices'][0]['message']
            return {'model':payload['model'],'backend':'illama','done':True,'message':{'role':'assistant','content':m.get('content') or '',
                    'thinking':m.get('reasoning_content') or ''},**openai_metrics(result)}
        return self.fallback(path,payload=payload,timeout=timeout)
    def stream(self,payload,timeout):
        req=urllib.request.Request(BASE+'/v1/chat/completions',data=json.dumps(self.wire(payload,True)).encode(),headers={'Content-Type':'application/json'})
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}));metrics={};finished=False;done=False
        with opener.open(req,timeout=timeout) as response:
            for raw in response:
                line=raw.decode().strip()
                if not line.startswith('data:'):continue
                data=line[5:].strip()
                if data=='[DONE]':done=True;break
                event=json.loads(data)
                if event.get('error'):raise LocalInferenceError(str(event['error']))
                metrics.update(openai_metrics(event))
                for choice in event.get('choices',[]):
                    d=choice.get('delta') or {}
                    if d:yield {'model':payload['model'],'backend':'illama','done':False,'message':{'role':'assistant',
                        'content':d.get('content') or '','thinking':d.get('reasoning_content') or d.get('reasoning') or ''}}
                    if choice.get('finish_reason') is not None:finished=True
        if not done or not finished:raise LocalInferenceError('응답 완료 전에 illama 연결이 종료되었습니다.')
        yield {'model':payload['model'],'backend':'illama','done':True,'message':{'content':''},**metrics}

class UnifiedLocalInference:
    def __init__(self,data_dir,provider,*_):
        self.provider=UnifiedTransport(provider);self.nodes=UnifiedNodes(LocalStore(),self.provider,LocalInferenceError)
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
                yield from self.provider.stream(payload,timeout)
    def dispatch(self,method,path,data=None):
        data=data or {};parts=path.strip('/').split('/')
        if method=='GET' and parts==['api','inference-nodes']:return {'nodes':self.nodes.all()}
        if parts[:3]!=['api','inference-nodes','local']:raise LocalInferenceError('요청한 기능이 없습니다.',404)
        if len(parts)==4 and parts[3]=='models' and method=='GET':return self.nodes.models('local')
        if len(parts)==4 and parts[3]=='select':
            return self.nodes.selection_status('local') if method=='GET' else self.nodes.select_model('local',data.get('model',''),data.get('options'))
        if len(parts)==4 and parts[3]=='illama' and method=='GET':return self.nodes.control('local','illama')
        if len(parts)==5 and parts[3]=='illama' and method=='POST':return self.nodes.control('local','illama',parts[4],data.get('model') or data.get('profile',''))
        raise LocalInferenceError('별도 로컬 실행기는 illama로 통합되었습니다.',404)

class UnifiedThinkingRegistry(IllamaThinkingRegistry):
    def _discover(self,model):
        from thinking_controls import from_metadata,gguf_template,tokenizer_template
        from pathlib import Path
        if not is_api_model(model) and model.removeprefix('illama/')!=MODEL_ID:
            route=self.local().nodes.resolve_model('local',model)
            entry=controller().catalog.get(route.removeprefix('illama/'))
            if entry:
                if entry.get('native_config'):
                    cfg=json.loads(Path(entry['native_config']).read_text(encoding='utf-8'))
                    if cfg.get('thinking'):return from_metadata({'thinking':cfg['thinking']})
                    return from_metadata({'template':tokenizer_template(Path(cfg['tokenizer']))})
                return from_metadata({'template':gguf_template(entry['path'])},'kllama')
        return super()._discover(model)
