"""illama-owned resident native model lifecycle and Chat Completions adapter.

No second Python server, HTTP listener, or subprocess shell.
The optional encoder reuses the upstream Vision library without starting its server.
The native math implementation is linked into the same illama executable.
"""
from pathlib import Path
import json,os,math,time,threading,queue,subprocess,uuid,io,sys,shutil,tempfile
import reasoning_cache
from contextlib import contextmanager
import app_api
import model_frontend as frontend
from model_tokenizer import Tokenizer
import standalone_layout as layout
import inference_policy
from incremental_decode import TokenDecoder


class UnsupportedResponseFormat(ValueError):
    status = 400
    code = 'unsupported_response_format'


def validate_response_format(body, model=None, *, grammar_enabled=None):
    """Check native format support before loading weights or sending SSE headers."""
    fmt = body.get('response_format')
    if fmt is None:
        return
    if not isinstance(fmt, dict) or fmt.get('type') not in ('text', 'json_object', 'json_schema'):
        raise ValueError('response_format must specify text, json_object, or json_schema.')
    if fmt['type'] != 'text':
        if grammar_enabled is None:
            grammar_enabled = os.environ.get('ILLAMA_NATIVE_JSON_GRAMMAR', '1') != '0'
        if not grammar_enabled and model != app_api.PROMPT_JSON_MODEL:
            raise UnsupportedResponseFormat('This native backend does not support JSON or JSON Schema output constraints. Use response_format type text or a backend that supports structured output.')
        return fmt, app_api.response_schema(fmt)


def native_arguments(cfg,options):
    options={'kv-cache':'int8',**options}
    args=list(cfg['args'])
    if args[:1] in (['illama'],['native']):args=args[1:]
    def flag(key,value):
        if key in args:args[args.index(key)+1]=str(value)
        else:args.extend([key,str(value)])
    for key,cli in [('context','--max-context'),('draft-max','--spec'),('kv-cache','--kv')]:
        if key in options and options[key] not in (None,''):flag(cli,options[key])
    from model_modules import native_cpu_threads
    flag('--pool-workers',native_cpu_threads(cfg,options))
    if options.get('vram-margin') is True:
        flag('--vram-reserve-mib', round(options.get('vram-margin-gib', 1.0) * 1024))
    if options.get('mtp-module') == 'none':
        for flag_name in ('--mtp', '--dflash'):
            while flag_name in args:
                index=args.index(flag_name);del args[index:index+2]
    if 'batch-auto' in options or 'batch' in options:flag('--prefill','auto' if options.get('batch-auto') else options.get('batch',512))
    if cfg.get("vision") and "--vision" not in args:args.append("--vision")
    return args


def native_command(exe,cfg,options):
    # Opt-in candidate is native-only; never replace the shared Gemma/illama engine.
    env = cfg.get('env', {})
    if env.get('ILLAMA_NATIVE_JSON_GRAMMAR') == '1' and env.get('ILLAMA_NATIVE_GRAMMAR_EXE'):
        exe = Path(env['ILLAMA_NATIVE_GRAMMAR_EXE'])
        if not exe.is_file():
            raise FileNotFoundError(f'Native grammar engine not found: {exe}')
    return [str(exe),'native','--serve',*native_arguments(cfg,options)]


class NativeResponse:
    def __init__(self,iterator):self.iterator=iterator
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def __iter__(self):
        # Match HTTPResponse line iteration, including SSE event separators.
        for block in self.iterator:
            yield from block.splitlines(keepends=True)
    def read(self):return b''.join(self.iterator)
    def close(self):self.iterator.close()


class NativeSession:
    def __init__(self,exe,cfg,options,data,timeout=1800,tokenizer_factory=None,process_factory=None,vision_factory=None):
        cfg=layout.native_config(cfg)
        self.cfg,self.data=cfg,Path(data);self.lines=queue.Queue();self.guard=threading.Lock()
        self.write_guard=threading.Lock();self.capacity=0;self.can_stop=False;self.closed=False;self.vision=None
        self.data.mkdir(parents=True,exist_ok=True);self.log_path=self.data/'illama-native.log'
        self.tokenizer,self.template=(tokenizer_factory or self.load_tokenizer)(cfg)
        self.log=self.log_path.open('a',encoding='utf-8');env=dict(os.environ)
        env['ILLAMA_ACTIVITY_SHM']='1'
        env.update({str(k):str(v) for k,v in cfg.get('env',{}).items()})
        env=inference_policy.kernel_environment(options,env)
        import preset_settings
        preset_settings.expert_policy_environment(options,env)
        self.grammar_enabled = env.get('ILLAMA_NATIVE_JSON_GRAMMAR', '1') != '0'
        self.token_mask_version = 0
        self.grammar_vocab = None
        if cfg.get('lib_dirs'):env['PATH']=os.pathsep.join(cfg['lib_dirs'])+os.pathsep+env.get('PATH','')
        command=native_command(exe,cfg,options)
        self.log.write('[illama] resident engine started: '+subprocess.list2cmdline(command)+'\n');self.log.flush()
        try:
            self.proc=(process_factory or subprocess.Popen)(command,cwd=cfg.get('cwd'),env=env,
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,encoding='utf-8',errors='replace',
                bufsize=1,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            self.reader=threading.Thread(target=self._pump,daemon=True);self.reader.start()
            import ram_reserve
            self.ram_guard = ram_reserve.attach(self.proc, options, self.data)
            deadline=time.monotonic()+timeout
            while True:
                line=self._line(deadline)
                if line.startswith('READY '):
                    parts=line.split();self.can_live='live-input' in parts;self.can_raw='raw-input' in parts;self.can_rate='tps-limit' in parts;self.can_pause='pause-decode' in parts;self.capacity=int(parts[1]);self.can_stop='stop' in parts[2:];self.can_ram='ram-kv' in parts[2:];self.can_vram='vram-kv' in parts[2:]
                    capabilities = dict(p.split('=',1) for p in parts[2:] if '=' in p)
                    self.token_mask_version = int(capabilities.get('token_mask', '0'))
                    self.mask_rows = int(capabilities.get('mask_rows', '8'))
                    self.mask_vocab = int(capabilities.get('mask_vocab', '0'))
                    break
                if line.startswith('ERR'):raise RuntimeError(line)
            if self.capacity<=0 or not self.can_stop:raise RuntimeError('Native engine lacks a valid context or STOP support.')
        except BaseException:
            self.close();raise

    def disk_reasoning(self, action, path):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            return False
        self.write(action + ' ' + str(Path(reasoning_cache.native_directory(path.parent)) / path.name))
        deadline = time.monotonic() + 120
        while True:
            reply = self._line(deadline)
            if reply.startswith('SESSION '):
                deadline = time.monotonic() + 120
            elif reply.startswith('SWAIT '):
                deadline = time.monotonic() + max(120, int(reply.split()[-1]) + 10)
            else:
                break
        if reply.startswith('SERR '):
            return False
        if not reply.startswith(('SAVED ' if action == 'SAVE' else 'RESTORED ')):
            raise RuntimeError('Unexpected reasoning snapshot response: ' + reply)
        return True

    def cache_action(self,action,key,limit,floor,storage='ram'):
        if not getattr(self,'can_ram',False):raise NotImplementedError('현재 네이티브 엔진에 RAM KV 기능이 없습니다.')
        if storage=='vram' and not getattr(self,'can_vram',False):raise NotImplementedError('네이티브 엔진의 VRAM KV 업데이트가 필요합니다.')
        operation={'save':'SAVE','restore':'RESTORE','erase':'DROP','list':'LIST'}[action]
        with self.guard:
            self.write('RAM_'+operation+' '+key+' '+str(limit)+' '+str(floor)+' '+storage)
            line=self._line(time.monotonic()+120)
            if line.startswith('RAM_ERROR '):raise RuntimeError(line[10:])
            if line.startswith('RAM_LISTJSON '):return {'entries':json.loads(line[13:])}
            if not line.startswith('RAM_OK '):raise RuntimeError('RAM checkpoint protocol: '+line)
            fields=line.split();return {'tokens':int(fields[1]),'bytes':int(fields[2]),'ram_bytes':int(fields[3]) if len(fields)>3 else int(fields[2]),'vram_bytes':int(fields[4]) if len(fields)>4 else 0,'storage':fields[5] if len(fields)>5 else 'ram'}

    @staticmethod
    def load_tokenizer(cfg):
        tok_path = Path(cfg['tokenizer'])
        if tok_path.is_file() and tok_path.suffix.lower() == '.gguf':
            import struct
            def _read_gguf_tokenizer(path):
                sizes = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
                fmts  = {0:'<B',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',7:'<?',10:'<Q',11:'<q',12:'<d'}
                want = {'tokenizer.ggml.tokens','tokenizer.ggml.merges','tokenizer.ggml.token_type',
                        'tokenizer.ggml.pre','tokenizer.chat_template','tokenizer.ggml.eos_token_id',
                        'tokenizer.ggml.bos_token_id','tokenizer.ggml.padding_token_id'}
                out = {}
                with open(path, 'rb') as f:
                    if f.read(4) != b'GGUF': raise ValueError('Not a GGUF file: ' + str(path))
                    _ver, _nt, n_kv = struct.unpack('<IQQ', f.read(20))
                    def rstr():
                        n = struct.unpack('<Q', f.read(8))[0]
                        return f.read(n).decode('utf-8', 'replace')
                    def rval(vt, keep):
                        if vt == 8:
                            n = struct.unpack('<Q', f.read(8))[0]
                            return f.read(n).decode('utf-8', 'replace') if keep else f.seek(n, 1)
                        if vt == 9:
                            at, al = struct.unpack('<IQ', f.read(12))
                            if not keep:
                                if at == 8:
                                    for _ in range(al): f.seek(struct.unpack('<Q', f.read(8))[0], 1)
                                else:
                                    f.seek(sizes[at] * al, 1)
                                return None
                            if at == 8:
                                return [rstr() for _ in range(al)]
                            return list(struct.unpack('<' + fmts[at][1] * al, f.read(sizes[at] * al)))
                        raw = f.read(sizes[vt])
                        return struct.unpack(fmts[vt], raw)[0] if keep else None
                    for _ in range(n_kv):
                        key = rstr()
                        vt = struct.unpack('<I', f.read(4))[0]
                        keep = key in want
                        val = rval(vt, keep)
                        if keep: out[key] = val
                        if len(out) == len(want): break
                return out
            meta = _read_gguf_tokenizer(tok_path)
            tokens = meta.get('tokenizer.ggml.tokens') or []
            merges = meta.get('tokenizer.ggml.merges') or []
            ttypes = meta.get('tokenizer.ggml.token_type') or ([1] * len(tokens))
            pre = meta.get('tokenizer.ggml.pre') or 'qwen35'
            if pre not in ('qwen35', 'joyai-llm'): pre = 'qwen35'
            tok = Tokenizer(tokens, merges, ttypes, pre=pre)
            import re
            tmpl_str = re.sub(r'\{%-?\s*(?:end)?generation\s*-?%\}', '', meta.get('tokenizer.chat_template') or '')
            tmpl_cache = Path(tempfile.gettempdir()) / f'illama-tmpl-{tok_path.stem}.jinja'
            tmpl_cache.write_text(tmpl_str, encoding='utf-8')
            return tok, frontend.ChatTemplate(tmpl_cache)
        folder=tok_path;vocab=json.loads((folder/'vocab.json').read_text(encoding='utf-8'))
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

    def set_paused(self, job, paused):
        if not getattr(self, 'can_pause', False) or self.live_job != job:
            raise ValueError('현재 엔진에서 이 생성의 디코드를 일시정지할 수 없습니다.')
        self.write(f'PAUSE {job} {int(paused)}')
        now = time.monotonic()
        if paused and self.pause_start is None:
            self.pause_start = now
        elif not paused and self.pause_start is not None:
            self.pause_elapsed += now - self.pause_start
            self.pause_start = None

    def set_rate(self, job, limit):
        if not getattr(self, 'can_rate', False) or self.live_job != job:
            raise ValueError('현재 엔진에서 이 생성의 TPS를 조절할 수 없습니다.')
        self.write(f'TPS {job} {limit}')

    def live_input(self, job, wire, force_id=None):
        if force_id and not getattr(self,'can_raw',False):
            raise ValueError('강제 사고를 지원하는 엔진 업데이트가 필요합니다.')
        if not getattr(self,'can_live',False) or getattr(self,'live_job',None) != job or not self.live_open:
            raise ValueError('이 사고에서는 입력을 받을 수 없습니다.')
        ids=self.tokenizer.encode(wire,parse_special=False,plain=[(0,len(wire))])
        if len(ids)+self.live_position+2 >= self.capacity:
            raise ValueError('입력이 남은 컨텍스트를 초과합니다.')
        prefix = f'RAW {job} {force_id} ' if force_id else f'LIVE {job} '
        self.write(prefix + ','.join(map(str,ids)))

    def write(self,text):
        with self.write_guard:
            if self.proc.poll() is not None:
                self.close()
                raise RuntimeError('illama native engine exited: ' + self.tail())
            try:
                self.proc.stdin.write(text+'\n');self.proc.stdin.flush()
            except OSError as exc:
                self.close()
                raise RuntimeError(f'illama native engine pipe error ({exc}): ' + self.tail()) from exc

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
        if getattr(self, 'ram_guard', None) is not None:
            import ram_reserve
            ram_reserve.release(self.ram_guard)
            self.ram_guard = None
        vision=getattr(self,'vision',None)
        if vision is not None:vision.shutdown();self.vision=None
        log=getattr(self,'log',None)
        if log is not None:log.close()

    @contextmanager
    def image_prompt(self,ids,images,maximum,artifacts=()):
        if not images:yield ids,None;return
        if len(artifacts)!=len(images):raise ValueError('Image embeddings were not prepared before loading the model.')
        if any(a.data[:4]!=b'SVE1' for a in artifacts):raise ValueError('Native image contract differs.')
        pad=self.tokenizer.encode('<|image_pad|>',parse_special=True)[0]
        start=self.tokenizer.encode('<|vision_start|>',parse_special=True)[0]
        literal=self.tokenizer.encode('<|image_pad|>',parse_special=False)
        out=[];index=0
        for j,token in enumerate(ids):
            if token==pad and j>0 and ids[j-1]==start:
                if index>=len(artifacts):raise ValueError('Image count differs.')
                out.extend([pad]*artifacts[index].rows);index+=1
            elif token==pad:out.extend(literal)
            else:out.append(token)
        required = 1 if maximum == -1 else maximum
        if index!=len(artifacts) or len(out)+required+8>self.capacity:raise ValueError('Image prompt exceeds context or image count differs.')
        from local_vision import raw_mapping
        with raw_mapping(b''.join(a.data for a in artifacts)) as mapped:
            yield out,'ram:'+mapped['name']+':'+str(mapped['bytes'])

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

    def encode_request(self,body):
        messages,tools,kwargs=frontend.openai_to_messages(body)
        fmt = body.get('response_format')
        if fmt and fmt['type'] in ('json_object', 'json_schema'):
            instruction = app_api.json_instruction(fmt)
            if messages and messages[0]['role'] == 'system':
                messages[0] = dict(messages[0], content=instruction + '\n\n' + messages[0]['content'])
            else:
                messages.insert(0, {'role': 'system', 'content': instruction})
        images=frontend.images_of(messages)
        if images and not self.cfg.get('vision'):raise ValueError('This native profile has no image encoder configured.')
        literals=frontend.literal_tags(getattr(self.tokenizer,'control_tokens',()))
        marked,marked_tools,changed=frontend.mark_think_literals(messages,tools,literals)
        prompt=self.template.render(marked,tools=marked_tools,**kwargs)
        if changed:prompt,plain=frontend.unmark_think_literals(prompt,literals)
        else:plain=()
        ids=self.tokenizer.encode(prompt,parse_special=True,plain=plain)
        return ids,kwargs,images,tools

    def count_tokens(self,body):
        validate_response_format(body, self.cfg.get('model_name'), grammar_enabled=getattr(self, 'grammar_enabled', True))
        ids,_,images,_=self.encode_request(body)
        if images:raise ValueError('Image token counting requires encoder execution and is not supported.')
        return len(ids)

    def generate(self,body,timeout):
        output_format = validate_response_format(body, getattr(self, 'cfg', {}).get('model_name'), grammar_enabled=getattr(self, 'grammar_enabled', True))
        if output_format and getattr(self, 'grammar_enabled', False):
            from native_grammar import GrammarError, compile_schema
            if getattr(self, 'token_mask_version', 0) != 2:
                raise GrammarError('Native engine lacks token_mask=2; JSON grammar cannot fall back to prompting.')
            if body.get('tools') or body.get('tool_choice') not in (None, 'none'):
                raise GrammarError('Native token grammar does not yet support tools with response_format.')
            compile_schema(output_format[1] if output_format[1] is not None else {'type':'object'})
        return self._generate(body, timeout, output_format)

    def _generate(self,body,timeout,output_format):
        resume = body.get('illama_continue_reasoning')
        if resume is not None:
            messages = body['messages']
            if not isinstance(resume, dict) or not messages or messages[-1].get('role') != 'assistant' or not messages[-1].get('reasoning_content'):
                raise ValueError('Reasoning continuation requires an unfinished assistant message.')
            base = dict(body, messages=messages[:-1])
        else:
            base = body
        ids,kwargs,images,tools=self.encode_request(base)
        special = getattr(self.tokenizer, 'special_ids', {})
        end_id = special.get('thinking_end_id', special.get('thinking_end_token_id'))
        declared = (self.tokenizer.tokens[end_id] if type(end_id) is int and
                    0 <= end_id < len(getattr(self.tokenizer,'tokens',())) else frontend.THINK_END)
        marker = getattr(self, 'cfg', {}).get('reasoning_end_tag', declared)
        if marker is not None and (not isinstance(marker, str) or not marker or len(marker) > 256):
            raise ValueError('Invalid native profile reasoning_end_tag.')
        if marker is None: kwargs = dict(kwargs, enable_thinking=False)
        prior = []
        model_key = body.get('model')
        if resume is not None:
            if resume.get('engine') == 'native' and resume.get('model') == model_key:
                saved_ids, prior = resume.get('prompt'), resume.get('generated')
                if (not isinstance(prior, list) or not isinstance(saved_ids, list) or not saved_ids
                        or len(prior) + len(saved_ids) > self.capacity
                        or any(type(t) is not int or not 0 <= t < len(self.tokenizer.tokens) for part in (saved_ids, prior) for t in part)):
                    raise ValueError('Invalid saved reasoning tokens.')
                ids = saved_ids
                kwargs = dict(kwargs, enable_thinking=resume.get('thinking') is True)
            else:
                thought = messages[-1]['reasoning_content']
                prior = self.tokenizer.encode(thought, parse_special=False, plain=[(0, len(thought))])
        original_prompt = ids
        maximum=body.get('max_completion_tokens',body.get('max_tokens',128))
        if type(maximum) is not int or (maximum!=-1 and (maximum<1 or len(ids)+maximum+8>self.capacity)):raise ValueError('Prompt and output exceed the loaded context capacity.')
        stop=body.get('stop') or [];stop=[stop] if isinstance(stop,str) else stop
        if not isinstance(stop,list) or len(stop)>16 or any(not isinstance(x,str) or not x or len(x)>4096 for x in stop):raise ValueError('Invalid stop sequences')
        keys=self.sampling(body)
        if body.get('illama_managed_prompt_cache'):
            keys += ' managed_cache=1'
        parser=frontend.OutputParser(thinking=kwargs.get('enable_thinking',True),tools=tools,think_end=marker or frontend.THINK_END)
        generated=[];content='';reasoning='';calls=[];done=False;stopped=False
        decoder=TokenDecoder(self.tokenizer);terminal_seen=False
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
                    if delta and not output_format:yield {'content':delta}

        def checked_content(finish=None):
            if output_format:
                visible = getattr(events, 'published', '')
                if not calls: visible = app_api.validate_json_output(visible, *output_format, allow_fence=True, finish=finish)
                if visible: yield {'content': visible}
        with self.guard, self.image_prompt(ids,images,maximum,body.get('_vision_artifacts',())) as (ids,embeddings):
            ids = ids + prior if prior else ids
            # Image placeholders have now expanded to their actual token rows.
            if maximum==-1:maximum=self.capacity-len(ids)-8
            if maximum<1 or len(ids)+maximum+8>self.capacity:raise ValueError('Prompt and output exceed the loaded context capacity.')
            deadline=time.monotonic()+timeout
            constraint = None
            if output_format and getattr(self, 'grammar_enabled', False):
                from native_grammar import GrammarError, Vocabulary
                if self.grammar_vocab is None: self.grammar_vocab = Vocabulary(self.tokenizer, stop_ids, marker or frontend.THINK_END)
                if self.mask_vocab != self.grammar_vocab.size:
                    raise GrammarError('Native and grammar vocabulary sizes differ.')
                if not 1 <= self.mask_rows <= 8:
                    raise GrammarError('Native grammar window capacity is invalid.')
                constraint = self.grammar_vocab.constraint(output_format[1] if output_format[1] is not None else {'type':'object'},
                    thinking=kwargs.get('enable_thinking',True), max_rows=self.mask_rows)
                keys += ' mask=1'
            raw_positions = set((resume or {}).get('forced_positions', []))
            if any(type(i) is not int or not 0 <= i < len(prior) for i in raw_positions):
                raise ValueError('Invalid forced token position.')
            for index, tid in enumerate(prior):
                if index in raw_positions: continue
                if constraint is not None:
                    constraint.feed(tid)
                if tid not in stop_ids and (tid not in controls or tid == vocabulary.get(marker)):
                    parser.feed(decoder.feed(tid))
            slot = body.get('illama_reasoning_slot')
            if not isinstance(slot, str) or not reasoning_cache.SLOT.fullmatch(slot):
                slot = None
            folder = self.data / 'prefixes' if slot else None
            identity = [body.get('model'), bool(images), [a.image_sha256 for a in body.get('_vision_artifacts', ())]]
            reference = (resume or {}).get('kv')
            if slot and prior and reasoning_cache.matches(reference, slot, ids, identity) and getattr(self, '_reasoning_live', None) != reference:
                self.disk_reasoning('RESTORE', folder / (reference + '.native.dsp'))
            self._reasoning_live = None
            from live_input import key as live_key
            self.live_job = live_key(body.get('illama_live_id')) if getattr(self,'can_live',False) else ''
            self.live_open = False
            self.pause_start, self.pause_elapsed = None, 0.0
            self.live_position = len(ids)
            if self.live_job:
                from live_input import rate
                limit = rate(body.get('illama_tps_limit', 0))
                if limit and not getattr(self,'can_rate',False):
                    raise ValueError('TPS 제한을 지원하는 엔진 업데이트가 필요합니다.')
                keys += (' tps='+str(limit) if getattr(self,'can_rate',False) else '') + ' live='+self.live_job
                end_token = vocabulary.get(marker)
                if end_token is not None:
                    keys += ' live_end='+str(end_token)
                elif marker and getattr(self, 'can_raw', False):
                    ends = self.tokenizer.encode(marker, parse_special=True)
                    if ends: keys += ' live_ends='+','.join(map(str, ends))
            raw_decoder = None
            head=('GENI '+str(maximum)+keys+' '+str(embeddings)) if embeddings else ('GEN '+str(maximum)+keys)
            from native_output_capture import begin as begin_capture
            capture = begin_capture(self.data,body) if body.get('illama_capture_output') is not None else None
            try:
                self.write(head+' '+','.join(map(str,ids)))
                while True:
                    until = deadline + self.pause_elapsed
                    if self.pause_start is not None: until += time.monotonic() - self.pause_start
                    try:line=self.lines.get(timeout=min(1,max(.01,until-time.monotonic())))
                    except queue.Empty:
                        if self.pause_start is None and time.monotonic()>=deadline+self.pause_elapsed:raise RuntimeError('Native generation timed out.')
                        yield {};continue
                    if line is None:raise RuntimeError('Native engine exited: '+self.tail())
                    if line.startswith('ERR'):done=True;raise ValueError(line[4:])
                    if line == 'MQ' or line.startswith('MQ '):
                        if constraint is None:
                            self.write('ME unexpected_mask_request')
                            raise RuntimeError('Native engine requested a grammar mask for an unconstrained request.')
                        try:
                            drafts = [int(t) for t in line.split()[1:]]
                            self.write(constraint.reply(drafts))
                        except Exception:
                            self.write('ME grammar_mask_failed')
                            raise
                        continue
                    if line.startswith('F '):
                        _, note, token, done_flag = line.split()
                        tid = int(token)
                        raw_positions.add(len(prior) + len(generated))
                        generated.append(tid)
                        self.live_position += 1
                        if capture is not None: capture.token(tid,self.tokenizer)
                        if raw_decoder is None: raw_decoder = TokenDecoder(self.tokenizer)
                        piece = raw_decoder.feed(tid)
                        final_piece = done_flag == '1'
                        if piece or final_piece:
                            reasoning += piece
                            yield {'x_illama':{'forced_thought':{'id':note,'text':piece,'done':final_piece}}}
                        if final_piece: raw_decoder = None
                        continue
                    if line.startswith('T '):
                        tid=int(line[2:]);generated.append(tid)
                        self.live_position += 1
                        # Persist accepted engine tokens before grammar/JSON checks and transport.
                        if capture is not None: capture.token(tid,self.tokenizer)
                        grammar_content = constraint.armed if constraint is not None else None
                        if constraint is not None: constraint.feed(tid)
                        if tid in stop_ids:
                            if not terminal_seen:self.write('STOP')
                            terminal_seen=True;continue
                        if terminal_seen or (tid in controls and tid != vocabulary.get(marker)):continue
                        if constraint is not None and not grammar_content and constraint.armed:
                            decoder = TokenDecoder(self.tokenizer)
                            continue   # The special thinking boundary is not JSON or reasoning text.
                        delta=decoder.feed(tid)
                        if constraint is not None:
                            # A JSON string may contain tool/think tag text. Its bytes must not
                            # be reinterpreted as chat control syntax after grammar validation.
                            yield from events([frontend.Event('content' if grammar_content else 'reasoning', delta)])
                        else:
                            yield from events(parser.feed(delta))
                        self.live_open = parser.state == 'reasoning' and not terminal_seen
                        if stopped:break
                    elif line.startswith('PROGRESS '):
                        fields=line.split()
                        if len(fields)!=6:raise RuntimeError('Malformed native PROGRESS event')
                        timing={'predicted_n':int(fields[1]),'prompt_n':int(fields[2]),
                                'prompt_ms':float(fields[3]),'predicted_ms':float(fields[4]),'cache_n':int(fields[5])}
                        yield {'timings':timing,'x_illama':{'measurement':{'partial':True,'engine_source':'native_steady_clock'}}}
                    elif line.startswith('DONE '):
                        fields=line.split();done=True
                        if capture is not None: capture.event({'event':'engine_done','summary':line})
                        if len(fields)<6:raise RuntimeError('Malformed native DONE event')
                        if fields[5] in ('nonfinite','error'):raise RuntimeError('Native engine reported '+fields[5])
                        finish='tool_calls' if calls else 'stop' if terminal_seen else 'length' if fields[5] in ('max','length') or len(generated)>=maximum else 'stop'
                        keep_pending = body.get('illama_capture_reasoning') and finish == 'length' and parser.state == 'reasoning' and reasoning
                        if constraint is None and not keep_pending: yield from events(parser.finish(finish),final=True)
                        # Release any stop-prefix tail held at a natural end.
                        if not stopped and content!=getattr(events,'published',''):
                            delta=content[len(getattr(events,'published','')):];events.published=content
                            if not output_format: yield {'content':delta}
                        yield from checked_content(finish)
                        usage={'prompt_tokens_details':{'cached_tokens':int(fields[8]) if len(fields)>8 else 0},'prompt_tokens':int(fields[2]),'completion_tokens':int(fields[1]),'total_tokens':int(fields[2])+int(fields[1])}
                        inserted = len(generated) - int(fields[1]) if self.live_job else 0
                        if inserted > 0:
                            usage['injected_tokens'] = inserted
                            usage['total_tokens'] += inserted
                        measurement={'schema':'illama.timings.v1','engine':'illama','engine_source':'native',
                            'prefill_ms':float(fields[3]),'decode_ms':float(fields[4]),'cached_tokens':int(fields[8]) if len(fields)>8 else 0,
                            'draft_accepted':int(fields[6]) if len(fields)>6 else 0,'draft_proposed':int(fields[7]) if len(fields)>7 else 0}
                        extra = {}
                        if body.get('illama_capture_reasoning') and (reasoning or prior) and not content.strip() and not calls:
                            tail = prior + [t for t in generated if t not in stop_ids]
                            if terminal_seen and (not constraint.armed if constraint is not None else parser.state == 'reasoning'):
                                if marker: tail.extend(self.tokenizer.encode(marker, parse_special=True))
                            cp = {'engine':'native', 'model':model_key, 'thinking':kwargs.get('enable_thinking',True),
                                  'prompt':original_prompt, 'generated':tail}
                            if raw_positions: cp['forced_positions'] = sorted(raw_positions)
                            if slot and finish == 'length':
                                name = reasoning_cache.new_name(slot, ids + generated, identity)
                                if self.disk_reasoning('SAVE', folder / (name + '.native.dsp')):
                                    cp['kv'] = self._reasoning_live = name
                                    reasoning_cache.tidy(folder)
                            extra['reasoning_checkpoint'] = cp
                        if constraint is not None:
                            measurement.update(json_grammar='llguidance-1.9.1', grammar_windows=constraint.mask_windows,
                                grammar_rows=constraint.mask_rows, constrained_decoding=True)
                        yield {'_done':True,'finish_reason':finish,'usage':usage,'timings':{'prompt_ms':float(fields[3]),'predicted_ms':float(fields[4]),'prompt_n':int(fields[14]) if len(fields)>14 else max(0,int(fields[2])-(int(fields[8]) if len(fields)>8 else 0)),'predicted_n':int(fields[1]),'cache_n':int(fields[8]) if len(fields)>8 else 0},'x_illama':{'measurement':measurement, **extra}};return
            finally:
                self.live_job, self.live_open = '', False
                try:
                    if capture is not None:
                        capture.finish(done, type(sys.exc_info()[1]).__name__ if sys.exc_info()[1] is not None else None)
                finally:
                    # Capture I/O errors must not leave the native engine generating.
                    if not done:
                        self.write('STOP');drain=time.monotonic()+120
                        while True:
                            line=self._line(drain)
                            if line.startswith(('DONE ','ERR')):break
            # A stop sequence ends the request, while the engine and its weights stay loaded.
            yield from checked_content('stop')
            yield {'_done':True,'finish_reason':'stop','usage':{'prompt_tokens':len(ids),'completion_tokens':len(generated),'total_tokens':len(ids)+len(generated)}}

    def response(self,path,body,timeout):
        if path!='/v1/chat/completions':raise ValueError('Unsupported native request path')
        source=self.generate(body,timeout)
        identity='chatcmpl-'+uuid.uuid4().hex;created=int(time.time());model=body['model']
        def chunks():
            try:
                if body.get('stream'):
                    for item in source:
                        if not item:yield b': keep-alive\n\n';continue
                        final=item.pop('_done',False)
                        # The API saves RAM cache on terminal SSE. Release generation guard first.
                        if final: source.close()
                        extra={k:item[k] for k in ['usage','timings','x_illama'] if k in item}
                        value={'id':identity,'object':'chat.completion.chunk','created':created,'model':model,
                               'choices':[{'index':0,'delta':{} if final else {k:v for k,v in item.items() if k not in extra},'finish_reason':item.get('finish_reason') if final else None}],**extra}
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
                yield ('data: '+json.dumps({'error':{'message':str(exc),'type':'illama_error','code':getattr(exc,'code','native_error')}},ensure_ascii=False)+'\n\n').encode('utf-8')
                yield b'data: [DONE]\n\n'
            finally:source.close()
        return NativeResponse(chunks())
