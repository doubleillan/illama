"""illama-owned resident native model lifecycle and Chat Completions adapter.

No second Python server, HTTP listener, legacy server import, or subprocess shell.
The native math implementation is linked into the same illama executable.
"""
from pathlib import Path
import json,os,math,time,threading,queue,subprocess,uuid,io
import model_frontend as frontend
from model_tokenizer import Tokenizer
import standalone_layout as layout
import inference_policy


def native_arguments(cfg,options):
    options={'kv-cache':'int8',**options}
    args=list(cfg['args'])
    if args[:1] in (['strata'],['native']):args=args[1:]
    def flag(key,value):
        if key in args:args[args.index(key)+1]=str(value)
        else:args.extend([key,str(value)])
    for key,cli in [('context','--max-context'),('threads','--pool-workers'),('draft-max','--spec'),('kv-cache','--kv')]:
        if key in options and options[key] not in (None,''):flag(cli,options[key])
    if 'batch-auto' in options:flag('--prefill','auto' if options['batch-auto'] else options.get('batch',512))
    return args


def native_command(exe,cfg,options):
    return [str(exe),'native','--serve',*native_arguments(cfg,options)]


class NativeResponse:
    def __init__(self,iterator):self.iterator=iterator
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def __iter__(self):return self.iterator
    def read(self):return b''.join(self.iterator)
    def close(self):self.iterator.close()


class NativeSession:
    def __init__(self,exe,cfg,options,data,timeout=1800,tokenizer_factory=None,process_factory=None):
        cfg=layout.native_config(cfg)
        self.cfg,self.data=cfg,Path(data);self.lines=queue.Queue();self.guard=threading.Lock()
        self.write_guard=threading.Lock();self.capacity=0;self.can_stop=False;self.closed=False
        self.data.mkdir(parents=True,exist_ok=True);self.log_path=self.data/'illama-native.log'
        self.tokenizer,self.template=(tokenizer_factory or self.load_tokenizer)(cfg)
        self.log=self.log_path.open('a',encoding='utf-8');env=dict(os.environ)
        env.update({str(k):str(v) for k,v in cfg.get('env',{}).items()})
        env=inference_policy.kernel_environment(options,env)
        if cfg.get('lib_dirs'):env['PATH']=os.pathsep.join(cfg['lib_dirs'])+os.pathsep+env.get('PATH','')
        command=native_command(exe,cfg,options)
        self.log.write('[illama] resident engine started: '+subprocess.list2cmdline(command)+'\n');self.log.flush()
        try:
            self.proc=(process_factory or subprocess.Popen)(command,cwd=cfg.get('cwd'),env=env,
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,encoding='utf-8',errors='replace',
                bufsize=1,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            self.reader=threading.Thread(target=self._pump,daemon=True);self.reader.start()
            deadline=time.monotonic()+timeout
            while True:
                line=self._line(deadline)
                if line.startswith('READY '):
                    parts=line.split();self.capacity=int(parts[1]);self.can_stop='stop' in parts[2:];break
                if line.startswith('ERR'):raise RuntimeError(line)
            if self.capacity<=0 or not self.can_stop:raise RuntimeError('Native engine lacks a valid context or STOP support.')
        except BaseException:
            self.close();raise

    @staticmethod
    def load_tokenizer(cfg):
        folder=Path(cfg['tokenizer']);vocab=json.loads((folder/'vocab.json').read_text(encoding='utf-8'))
        tokens=[None]*len(vocab)
        for text,index in vocab.items():tokens[index]=text
        metadata=json.loads((folder/'tokenizer.json').read_text(encoding='utf-8')) if (folder/'tokenizer.json').is_file() else {}
        tok=Tokenizer(tokens,(folder/'merges.txt').read_text(encoding='utf-8').split('\n'),
                      json.loads((folder/'token_type.json').read_text(encoding='utf-8')),
                      pre=metadata.get('pre','qwen35'),special_ids=metadata.get('special_ids'))
        return tok,frontend.ChatTemplate(folder/'chat_template.jinja')

    def _pump(self):
        try:
            for line in self.proc.stdout:self.lines.put(line.strip())
        except (OSError,ValueError):pass
        finally:self.lines.put(None)

    def _line(self,deadline):
        try:line=self.lines.get(timeout=max(.01,deadline-time.monotonic()))
        except queue.Empty:raise RuntimeError('illama native engine timed out.') from None
        if line is None:raise RuntimeError('illama native engine exited: '+self.tail())
        return line

    def tail(self):
        try:return self.log_path.read_text(encoding='utf-8',errors='replace')[-2000:]
        except OSError:return ''

    def write(self,text):
        with self.write_guard:self.proc.stdin.write(text+'\n');self.proc.stdin.flush()

    def close(self):
        if self.closed:return
        self.closed=True;p=getattr(self,'proc',None)
        if p is not None:
            if p.poll() is None:
                try:self.write('QUIT');p.wait(timeout=10)
                except (OSError,ValueError,subprocess.TimeoutExpired):
                    p.terminate()
                    try:p.wait(timeout=10)
                    except subprocess.TimeoutExpired:p.kill();p.wait(timeout=10)
            for name in ['stdin','stdout']:
                try:getattr(p,name).close()
                except (OSError,AttributeError):pass
        log=getattr(self,'log',None)
        if log is not None:log.close()

    @staticmethod
    def sampling(body):
        keys=[]
        bounds={'temperature':(0,10),'top_p':(0,1),'min_p':(0,1),'repeat_penalty':(0,100),
                'frequency_penalty':(-100,100),'presence_penalty':(-100,100)}
        names={'repeat_penalty':'penalty_repeat','frequency_penalty':'penalty_freq','presence_penalty':'penalty_present'}
        for key,(lo,hi) in bounds.items():
            if key not in body:continue
            v=body[key]
            if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError('Invalid '+key)
            keys.append(names.get(key,key)+'='+str(float(v)))
        if any(k in body for k in names):keys.append('penalty_last_n=64')
        for key,lo,hi in [('top_k',0,64),('seed',0,2**63-1)]:
            if key not in body:continue
            value=body[key]
            if type(value) is not int or not lo<=value<=hi:raise ValueError('Invalid '+key)
            keys.append(key+'='+str(value if key!='top_k' or value else 64))
        return (' '+' '.join(keys)) if keys else ''

    def generate(self,body,timeout):
        messages,tools,kwargs=frontend.openai_to_messages(body)
        if frontend.images_of(messages):raise ValueError('This native profile has no image encoder configured.')
        literals=frontend.literal_tags(getattr(self.tokenizer,'control_tokens',()))
        marked,marked_tools,changed=frontend.mark_think_literals(messages,tools,literals)
        prompt=self.template.render(marked,tools=marked_tools,**kwargs)
        if changed:prompt,plain=frontend.unmark_think_literals(prompt,literals)
        else:plain=()
        ids=self.tokenizer.encode(prompt,parse_special=True,plain=plain)
        maximum=body.get('max_completion_tokens',body.get('max_tokens',128))
        if type(maximum) is not int or maximum<1 or len(ids)+maximum+8>self.capacity:raise ValueError('Prompt and output exceed the loaded context capacity.')
        stop=body.get('stop') or [];stop=[stop] if isinstance(stop,str) else stop
        if not isinstance(stop,list) or len(stop)>16 or any(not isinstance(x,str) or not x or len(x)>4096 for x in stop):raise ValueError('Invalid stop sequences')
        keys=self.sampling(body);parser=frontend.OutputParser(thinking=kwargs.get('enable_thinking',True),tools=tools)
        generated=[];raw='';content='';reasoning='';calls=[];done=False;stopped=False
        decoded_ids=[];terminal_seen=False
        vocabulary=getattr(self.tokenizer,'ids',{})
        stop_ids={vocabulary[name] for name in ('<|im_end|>','<|endoftext|>') if name in vocabulary}
        stop_ids.update(value for key,value in getattr(self.tokenizer,'special_ids',{}).items() if key.endswith('eos_token_id'))
        controls={vocabulary[name] for name in getattr(self.tokenizer,'control_tokens',()) if name in vocabulary}

        hold=max([len(s)-1 for s in stop],default=0);deadline=time.monotonic()+timeout
        def events(parsed,final=False):
            nonlocal content,reasoning,stopped
            for event in parsed:
                if event.kind=='tool_call':
                    call=event.call;item={'id':call.id,'type':'function','function':{'name':call.name,'arguments':json.dumps(call.arguments,ensure_ascii=False)}}
                    calls.append(item);yield {'tool_calls':[dict(item,index=len(calls)-1)]}
                elif event.kind=='reasoning':reasoning+=event.text;yield {'reasoning_content':event.text}
                elif event.kind=='content':
                    content+=event.text
                    ends=[content.find(s) for s in stop if s in content]
                    if ends:stopped=True
                    visible=content[:min(ends)] if ends else content[:max(0,len(content)-hold)] if hold and not final else content
                    previous=getattr(events,'published','')
                    if not visible.startswith(previous):raise RuntimeError('Native output was not append-only.')
                    delta=visible[len(previous):];events.published=visible
                    if delta:yield {'content':delta}
        with self.guard:
            self.write('GEN '+str(maximum)+keys+' '+','.join(map(str,ids)))
            try:
                while True:
                    try:line=self.lines.get(timeout=min(5,max(.01,deadline-time.monotonic())))
                    except queue.Empty:
                        if time.monotonic()>=deadline:raise RuntimeError('Native generation timed out.')
                        yield {};continue
                    if line is None:raise RuntimeError('Native engine exited: '+self.tail())
                    if line.startswith('ERR'):done=True;raise ValueError(line[4:])
                    if line.startswith('T '):
                        tid=int(line[2:]);generated.append(tid)
                        if tid in stop_ids:
                            if not terminal_seen:self.write('STOP')
                            terminal_seen=True;continue
                        if terminal_seen or tid in controls:continue
                        decoded_ids.append(tid);current=self.tokenizer.decode(decoded_ids).rstrip('\ufffd')
                        if not current.startswith(raw):raise RuntimeError('Native tokenizer output was not append-only.')
                        delta=current[len(raw):];raw=current
                        yield from events(parser.feed(delta))
                        if stopped:break
                    elif line.startswith('DONE '):
                        fields=line.split();done=True
                        if len(fields)<6:raise RuntimeError('Malformed native DONE event')
                        if fields[5] in ('nonfinite','error'):raise RuntimeError('Native engine reported '+fields[5])
                        finish='tool_calls' if calls else 'stop' if terminal_seen else 'length' if fields[5] in ('max','length') or len(generated)>=maximum else 'stop'
                        yield from events(parser.finish(finish),final=True)
                        # Release any stop-prefix tail held at a natural end.
                        if not stopped and content!=getattr(events,'published',''):
                            yield {'content':content[len(getattr(events,'published','')):]};events.published=content
                        usage={'prompt_tokens':int(fields[2]),'completion_tokens':int(fields[1]),'total_tokens':int(fields[2])+int(fields[1])}
                        measurement={'schema':'illama.timings.v1','engine':'illama','engine_source':'native',
                            'prefill_ms':float(fields[3]),'decode_ms':float(fields[4]),'cached_tokens':int(fields[8]) if len(fields)>8 else 0,
                            'draft_accepted':int(fields[6]) if len(fields)>6 else 0,'draft_proposed':int(fields[7]) if len(fields)>7 else 0}
                        yield {'_done':True,'finish_reason':finish,'usage':usage,'timings':{'prompt_ms':float(fields[3]),'predicted_ms':float(fields[4]),'prompt_n':int(fields[2]),'predicted_n':int(fields[1])},'x_illama':{'measurement':measurement}};return
            finally:
                if not done:
                    self.write('STOP');drain=time.monotonic()+120
                    while True:
                        line=self._line(drain)
                        if line.startswith(('DONE ','ERR')):break
            # A stop sequence ends the request, while the engine and its weights stay loaded.
            yield {'_done':True,'finish_reason':'stop','usage':{'prompt_tokens':len(ids),'completion_tokens':len(generated),'total_tokens':len(ids)+len(generated)}}

    def response(self,path,body,timeout):
        if path!='/v1/chat/completions':raise ValueError('Unsupported native request path')
        identity='chatcmpl-'+uuid.uuid4().hex;created=int(time.time());model=body['model']
        def chunks():
            source=self.generate(body,timeout)
            try:
                if body.get('stream'):
                    for item in source:
                        if not item:yield b': keep-alive\n\n';continue
                        final=item.pop('_done',False)
                        extra={k:item[k] for k in ['usage','timings','x_illama'] if k in item}
                        value={'id':identity,'object':'chat.completion.chunk','created':created,'model':model,
                               'choices':[{'index':0,'delta':{} if final else item,'finish_reason':item.get('finish_reason') if final else None}],**extra}
                        yield ('data: '+json.dumps(value,ensure_ascii=False)+'\n\n').encode('utf-8')
                    yield b'data: [DONE]\n\n'
                else:
                    message={'role':'assistant','content':'','reasoning_content':''};last={}
                    for item in source:
                        if item.get('_done'):last=item;continue
                        for key in ['content','reasoning_content']:message[key]+=item.get(key,'')
                        if item.get('tool_calls'):message.setdefault('tool_calls',[]).extend([{k:v for k,v in c.items() if k!='index'} for c in item['tool_calls']])
                    yield json.dumps({'id':identity,'object':'chat.completion','created':created,'model':model,
                        'choices':[{'index':0,'message':message,'finish_reason':last.get('finish_reason','stop')}],
                        **{k:last[k] for k in ['usage','timings','x_illama'] if k in last}},ensure_ascii=False).encode('utf-8')
            except Exception as exc:
                if not body.get('stream'):raise
                yield ('data: '+json.dumps({'error':{'message':str(exc),'type':'illama_error','code':'native_error'}},ensure_ascii=False)+'\n\n').encode('utf-8')
                yield b'data: [DONE]\n\n'
            finally:source.close()
        return NativeResponse(chunks())
