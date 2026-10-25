'use strict';
if(location.pathname.startsWith('/manager'))document.getElementById('back-chat').hidden=false;
const $=id=>document.getElementById(id);
let state, csrf='', rendering=false, lost=false;
const labels={idle:'대기',preparing:'모델 확인 중',loading:'모델 로드 중',listening:'연결 대기 / 실행 중',ready:'실행 준비',busy:'계산 중',stopping:'종료 중',failed:'실행 실패'};
function notice(text,error=false){$('notice').hidden=!text;$('notice').textContent=text;$('notice').classList.toggle('error',error);}
async function api(path,body){const r=await fetch(path,{method:body===undefined?'GET':'POST',headers:body===undefined?{}:{'Content-Type':'application/json','X-Illama-Token':csrf},body:body===undefined?undefined:JSON.stringify(body)});const data=await r.json();if(!r.ok)throw Error(data.error||`HTTP ${r.status}`);return data;}
async function action(fn){try{await fn();await refresh();}catch(e){notice(e.message,true);}}
function el(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e;}
function button(text,fn,cls='secondary'){const b=el('button',cls,text);b.type='button';b.onclick=()=>action(fn);return b;}

// ---- tabs (the open tab is a per-viewer convenience: kept in the URL hash and, when allowed, localStorage)
const TABS=['pcs','resources','settings'];
function showTab(name){
 if(!TABS.includes(name))name='pcs';
 for(const b of document.querySelectorAll('.tabs button'))b.setAttribute('aria-selected',String(b.dataset.tab===name));
 for(const s of document.querySelectorAll('[data-panel]'))s.hidden=s.dataset.panel!==name;
 try{localStorage.setItem('illama-tab',name);}catch{}
 if(location.hash!=='#'+name)history.replaceState(null,'','#'+name);
 if(name==='resources'&&csrf){pollMonitor();if($('tune-form').hidden)loadTune();}
}
for(const b of document.querySelectorAll('.tabs button'))b.onclick=()=>showTab(b.dataset.tab);
window.addEventListener('hashchange',()=>showTab(location.hash.slice(1)));
showTab(location.hash.slice(1)||(()=>{try{return localStorage.getItem('illama-tab');}catch{return null;}})()||'pcs');

// ---- registered PCs
function renderNodes(){
 const area=$('nodes');area.replaceChildren();
 if(!state.nodes.length)area.append(el('p','empty','아직 등록한 PC가 없습니다. 상대 PC에서 작업기를 켜고 ‘연결 정보 복사’ 결과를 등록하십시오.'));
 for(const n of state.nodes){
  const s=n.status,row=el('div','node'),info=el('div','info');
  row.append(el('span','dot'+(s?(s.online?' on':' bad'):'')));
  info.append(el('strong','',n.name),el('small','',n.url),
   el('small',s?.online?'online':'',s?(s.online?`연결됨 · ${s.latency_ms}ms${s.missing?.length?' · 모델/엔진 경로 설정 필요':''} · ${new Date(s.checked_at*1000).toLocaleTimeString()}`:s.error):'연결을 아직 확인하지 않았습니다'));
  const more=el('details','more'),menu=el('div','menu');more.append(el('summary','','⋯'),menu);
  menu.append(button('원격 작업기 켜기',async()=>{await api('/api/nodes/worker/start',{id:n.id});notice(`${n.name}: 작업기를 켰습니다. 모델은 적재하지 않았습니다.`);}),
   button('원격 작업기 끄기',async()=>{await api('/api/nodes/worker/stop',{id:n.id});notice(`${n.name}: 작업기를 껐습니다. 원격 대기는 유지합니다.`);}),
   button('수정',()=>editNode(n)),
   button('삭제',async()=>{if(confirm(`${n.name}의 연결 등록을 삭제하시겠습니까?`))await api('/api/nodes/delete',{id:n.id});},'danger'));
  row.append(info,button('연결 확인',async()=>{const r=await api('/api/nodes/check',{id:n.id});notice(r.online?`${n.name}: 작업기 연결 확인. 실제 모델 실행은 별도로 확인합니다.`:r.error,!r.online);}),more);
  area.append(row);
 }
 const target=$('tune-target').value;$('tune-target').replaceChildren();
 for(const [id,name] of [['',`${state.name} (이 PC)`],...state.nodes.map(n=>[n.id,n.name])]){const o=el('option','',name);o.value=id;$('tune-target').append(o);}
 if(state.nodes.some(n=>n.id===target))$('tune-target').value=target;
}
function editNode(n={}){$('node-form').hidden=false;$('node-title').textContent=n.id?'PC 연결 수정':'새 PC 등록';$('node-id').value=n.id||'';$('node-name').value=n.name||'';$('node-url').value=n.url||'';$('node-key').value='';$('pair-code').value='';$('node-name').focus();}
function parsePair(){try{const p=JSON.parse($('pair-code').value);if(typeof p.name!=='string'||typeof p.url!=='string'||typeof p.key!=='string')throw Error();$('node-name').value=p.name;$('node-url').value=p.url;$('node-key').value=p.key;notice('연결 정보를 읽었습니다. PC 저장을 누르십시오.');}catch{notice('연결 정보 전체를 복사하여 붙여 넣으십시오.',true);}}
$('add-node').onclick=()=>editNode();$('cancel-node').onclick=()=>{$('node-form').hidden=true;};$('pair-code').addEventListener('change',parsePair);$('apply-pair').onclick=parsePair;
$('node-form').onsubmit=e=>{e.preventDefault();action(async()=>{await api('/api/nodes/save',{id:$('node-id').value,name:$('node-name').value,url:$('node-url').value,key:$('node-key').value});$('node-form').hidden=true;$('node-key').value='';$('pair-code').value='';notice('PC 연결을 저장했습니다.');});};

// ---- live status
function meter(label,value,max,text,warn){
 const row=el('div','meter'),bar=el('div','bar'),fill=el('i'),pct=value!=null&&max?Math.min(100,value/max*100):0;
 fill.style.width=pct+'%';if(warn&&pct>=warn)fill.className='hot';bar.append(fill);row.append(el('span','',label),bar,el('span','',text));return row;
}
const fmt=(x,unit,d=0)=>x==null?'-':`${x.toFixed(d)}${unit}`;
function renderMonitor(pcs){
 const area=$('monitor-pcs');area.replaceChildren();
 for(const pc of pcs){
  const box=el('div','pc');box.append(el('strong','',pc.id?pc.name:`${pc.name} (이 PC)`));
  if(pc.error){box.append(el('small','error',pc.error));area.append(box);continue;}
  const m=pc.memory||{};
  if(m.ram_total!=null){const used=m.ram_total-m.ram_free;box.append(meter('RAM',used,m.ram_total,`${used.toFixed(1)} / ${m.ram_total} GiB`,90));}
  for(const g of m.gpus||[]){
   box.append(el('small','',g.name),meter('VRAM',g.vram_used,g.vram_total,`${fmt(g.vram_used,'',1)} / ${fmt(g.vram_total,' GiB',1)}`,97),
    meter('온도',g.temp_c,100,fmt(g.temp_c,' °C'),83),meter('전력',g.power_w,g.power_limit_w,`${fmt(g.power_w,' W')} / ${fmt(g.power_limit_w,' W')}`,95),
    meter('GPU',g.load_pct,100,fmt(g.load_pct,' %')));
  }
  if(!(m.gpus||[]).length)box.append(el('small','','GPU 정보 없음 (nvidia-smi)'));
  area.append(box);
 }
 $('monitor-time').textContent=`${new Date().toLocaleTimeString()} 기준`;
}
let monitoring=false;
async function pollMonitor(){if(!csrf||monitoring||document.querySelector('[data-panel=resources]').hidden||document.hidden)return;monitoring=true;try{renderMonitor((await api('/api/monitor',{})).pcs);}catch(e){$('monitor-time').textContent=e.message;}finally{monitoring=false;}}
setInterval(pollMonitor,3000);

// ---- memory placement of this PC or a registered PC
const TUNE=[['vram-dynamic','동적 VRAM','캐시가 VRAM을 최대한 사용'],['vram-phase','프리필·디코딩 전환','디코딩 때 프롬프트 버퍼 자리까지 캐시로'],['ram-dynamic','동적 RAM','arena가 RAM을 최대한 사용'],['vram-margin-gib','VRAM 여유 (GiB)','0보다 큰 값'],['slots-gib','VRAM 전문가 캐시 (GiB)','-1 자동 · 0 사용 안 함'],
 ['arena-gib','RAM arena (GiB)','0 이상'],['ram-margin-gib','RAM 여유 (GiB)','0보다 큰 값'],['engram-cache-mib','Engram 캐시 (MiB)','0 이상'],['threads','CPU 스레드','1 이상']];
let tuneId='';
function showTune(r,id){
 tuneId=id;const m=r.memory||{},gpus=(m.gpus||[]).map(g=>`${g.name} VRAM ${g.vram_total} GiB (여유 ${g.vram_free})`);
 $('tune-memory').textContent=`${r.name} · ${m.ram_total!==undefined?`RAM ${m.ram_total} GiB (여유 ${m.ram_free})`:'RAM 정보 없음'} · ${gpus.length?gpus.join(', '):'GPU 정보 없음'}`;
 const area=$('tune-roles');area.replaceChildren();
 for(const [role,title] of [['front','앞쪽 역할일 때'],['back','뒤쪽 역할일 때']]){
  const box=el('div','role-box');box.append(el('h3','',title));const v=r.tuning[role]||{};
  for(const [k,label,hint] of TUNE){
   if(!(k in v))continue;   // a PC on an older version does not know this value: neither shown nor sent
   if(typeof v[k]==='boolean'){const l=el('label','check'),i=el('input');i.type='checkbox';i.id=`tune-${role}-${k}`;i.checked=v[k]!==false;l.append(i,document.createTextNode(`${label} · ${hint}`));box.append(l);continue;}
   const l=el('label','',label),i=el('input');i.type='number';i.step='any';i.id=`tune-${role}-${k}`;i.required=true;i.placeholder=hint;i.value=v[k]??'';l.append(i);box.append(l);
  }
  area.append(box);
 }
 const missing=TUNE.filter(([k])=>!(k in (r.tuning.front||{}))).map(([,label])=>label);
 if(missing.length)$('tune-memory').textContent+=` · ⚠ ${id?r.name+'의':'이 PC의'} 연결 관리자가 이전 버전이라 ${missing.join(', ')}을(를) 설정할 수 없습니다. 그 PC의 연결 관리자를 다시 시작하십시오.`;
 $('tune-form').hidden=false;
}
function tuneValues(){
 const values={};
 for(const role of ['front','back']){values[role]={};for(const [k,label] of TUNE){
  const i=$(`tune-${role}-${k}`);if(!i)continue;if(i.type==='checkbox'){values[role][k]=i.checked;continue;}
  const x=Number(i.value);
  if(!Number.isFinite(x)||(['vram-margin-gib','ram-margin-gib'].includes(k)&&x<=0)||(k==='slots-gib'&&x<-1)||(['arena-gib','engram-cache-mib'].includes(k)&&x<0)||(k==='threads'&&x<1))throw Error(`${role==='front'?'앞쪽':'뒤쪽'} ${label}: 값을 확인하십시오.`);
  values[role][k]=['engram-cache-mib','threads'].includes(k)?Math.round(x):x;
 }}
 return values;
}
async function loadTune(){const id=$('tune-target').value;$('tune-form').hidden=true;$('tune-memory').textContent='불러오는 중…';
 try{showTune(await api('/api/tune/info',{id}),id);}catch(e){$('tune-memory').textContent=e.message;}}
$('tune-load').onclick=loadTune;
$('tune-target').onchange=loadTune;
$('tune-form').onsubmit=e=>{e.preventDefault();action(async()=>{
 const r=await api('/api/tune/save',{id:tuneId,profiles:tuneValues()});showTune(r,tuneId);
 notice(`${r.name}의 메모리 배치를 저장했습니다. 다음 실행부터 적용됩니다.`);});};

// ---- runtime state
function renderRuntime(){
 const diag=state.diagnostics;
 const toggle=$('diagnostics-enabled');
 if(!toggle.dataset.saving)toggle.checked=!!diag?.enabled;
 toggle.disabled=!diag||!!toggle.dataset.saving;
 $('diagnostics-phase').textContent=diag?.enabled?'ON':'OFF';
 $('diagnostics-status').textContent=diag?`저장 위치: ${diag.directory} · bottleneck-front.jsonl / bottleneck-back.jsonl`:'진단 설정을 지원하는 관리자로 업데이트해야 합니다.';

 const f=state.front,w=state.worker;
 $('worker-phase').textContent=w.online?'켜짐':'꺼짐';$('worker-status').textContent=w.online?`허용 중앙 IP ${w.allow}${w.keyless?' · 키 없음':''} · 관리 ${w.port} / 연산 ${w.engine_port} · ${labels[state.back.phase]||state.back.phase}`:'작업기 시작을 누르면 다른 PC가 이 PC를 쓸 수 있습니다.';
 $('worker-error').textContent=state.back.error;$('worker-error').hidden=!state.back.error;
 $('start-worker').disabled=w.online;$('stop-worker').disabled=!w.online;$('copy-pair').disabled=!w.online;
 const c=state.remote_control||{};
 $('control-phase').textContent=c.online?'대기 중':'꺼짐';$('enable-control').disabled=!!c.online;$('disable-control').disabled=!c.online&&!c.enabled;
 $('control-autostart').checked=!!c.autostart;
 $('control-status').textContent=c.error||(c.online?'상대 PC에서 이 PC의 작업기를 켤 수 있습니다. 브라우저를 닫아도 대기합니다.':'원격 대기를 켜면 상대 PC가 이 PC의 작업기를 켤 수 있습니다.');
 $('chip-pc').textContent=state.name;
 $('chip-worker').textContent=w.online?'작업기 켜짐':'작업기 꺼짐';$('chip-worker').className='chip'+(w.online?' on':'');
 $('chip-session').textContent=f.remote?'상대 PC가 사용 중':labels[f.phase]||f.phase;$('chip-session').className='chip'+(f.phase==='failed'?' bad':f.phase!=='idle'?' on':'');
}

// ---- model profile of this PC or a registered PC (the DeepSeek part a file holds is read from the file)
let profile=null, profileId='';
const DS='__deepseek__', PART={front:'앞쪽',back:'뒤쪽',full:'전체 모델'};
function fillProfilePcs(){
 const sel=$('profile-pc'),keep=sel.value;sel.replaceChildren();
 for(const [id,name] of [['',`${state.name} (이 PC)`],...state.nodes.map(n=>[n.id,n.name])]){const o=el('option','',name);o.value=id;sel.append(o);}
 if(state.nodes.some(n=>n.id===keep))sel.value=keep;
}
function dsFile(f={}){
 const box=el('div','ds-file'),head=el('div','head');
 const part=f.part?`${PART[f.part]||f.part}${f.layers?` · 레이어 ${f.layers[0]}–${f.layers[1]}`:''}${f.exists===false?' · 파일 없음':''}`:'저장할 때 판별';
 const rm=el('button','danger','삭제');rm.type='button';rm.onclick=()=>box.remove();
 head.append(el('strong','',part),rm);
 const path=el('label','','모델 GGUF 경로'),pi=el('input');pi.className='ds-model';pi.value=f.model||'';pi.placeholder='E:\\Models\\model.gguf';path.append(pi);
 const tok=el('label','','Tokenizer 폴더'),ti=el('input');ti.className='ds-tokenizer';ti.value=f.tokenizer||'';ti.placeholder='앞쪽 부분에 필요';tok.append(ti);
 const eng=el('label','','Engram 폴더 · 한 줄에 하나'),ei=el('textarea');ei.className='ds-engram';ei.rows=2;ei.value=(f.engram||[]).join('\n');eng.append(ei);
 const grid=el('div','grid');grid.append(path,tok);
 box.append(head,grid,eng);
 if(f.missing?.length)box.append(el('p','hint','확인 필요: '+f.missing.join(', ')));
 return box;
}
function showProfileModel(){
 if(!profile)return;
 const id=$('profile-model').value,ds=id===DS,m=profile.models.find(x=>x.id===id),sh=profile.deepseek.shared||{},v=m?.settings||{};
 loadLayerLayout(id);
 $('ds-split').closest('label').hidden=true;
 // Every model uses the same file/PC/execution settings surface.
 $('ds-pane').hidden=false;$('local-pane').hidden=true;
 $('model-files-title').textContent=ds?'DeepSeek V4.1 파일':'모델 파일 · '+id;
 $('ds-files').hidden=false;$('ds-add').hidden=!ds;
 const files=$('ds-files');files.replaceChildren();
 if(ds){for(const f of profile.deepseek.files)files.append(dsFile(f));}
 else if(m){
   const box=dsFile({model:m.path,part:'레이어 배치에서 적재 위치 지정',tokenizer:'GGUF 내부 토크나이저'});
   box.querySelector('button').hidden=true;
   for(const input of box.querySelectorAll('input,textarea'))input.readOnly=true;
   box.querySelector('.ds-engram').disabled=true;
   files.append(box);
 }
 $('ds-files-hint').hidden=false;
 $('ds-files-hint').textContent=ds?'파일에 저장된 레이어 범위로 앞쪽·뒤쪽·전체 모델을 판별합니다. 앞쪽에는 Tokenizer와 Engram이 필요합니다.':'등록된 GGUF와 내부 토크나이저를 사용합니다. 이 모델에는 별도 Engram 파일을 지정하지 않습니다.';
 $('model-reload-note').textContent=ds?'두 PC의 공통 값은 같아야 합니다. 변경은 다음 모델 로드부터 적용됩니다.':'변경은 다음 모델 로드부터 적용됩니다.';
 $('model-values-title').textContent=ds?'두 PC 공통 값':'실행 설정';
 for(const k of ['split','capacity','context','batch','draft-max']){
   const input=$('ds-'+k);input.disabled=!ds&&['split','capacity'].includes(k);
   input.max=k==='batch'?(ds?'512':'4096'):k==='draft-max'?(ds?'5':'16'):input.max;
   input.value=ds?(sh[k]??''):(k==='split'?1:k==='capacity'?(m?.context_length||1048576):k==='context'?(v.context??''):k==='batch'?(v.batch??512):(v['draft-max']??(m?.native?4:7)));
   if(!ds&&k==='context')input.placeholder='비우면 자동';
   if(k==='draft-max')input.disabled=!ds&&!m?.draft;
 }
 $('ds-batch-auto').checked=ds?sh['batch-auto']===true:v['batch-auto']!==false;
 $('model-performance').checked=v.performance===true;
 $('model-performance-label').hidden=ds||!!m?.native||!Object.hasOwn(v,'performance');
 $('model-performance-note').hidden=$('model-performance-label').hidden;
 $('model-kernels').checked=v['specialized-kernels']===true;
 $('model-kernels-label').hidden=ds||!Object.hasOwn(v,'specialized-kernels');
 $('model-kernels-note').hidden=$('model-kernels-label').hidden;
 const kv=$('model-kv');kv.replaceChildren();
 for(const [value,label] of (ds?[['int8','Q8(INT8) · DeepSeek 고정']]:m?.native?[['fp16','FP16'],['int8','Q8(INT8)'],['q4_0','Q4'],['k8v4','K INT8 / V Q4']]:[['fp16','FP16'],['int8','Q8(INT8)'],['q4_0','Q4']])){
  const option=document.createElement('option');option.value=value;option.textContent=label;kv.append(option);
 }
 kv.value=ds?'int8':v['kv-cache']||'int8';kv.disabled=ds;
 $('model-kv-note').textContent=ds?'현재 DeepSeek 경로는 Q8 KV를 사용합니다.':'가중치 양자화와 별개입니다. 현재 적용할 KV 형식이며 변경은 다음 로드부터 반영됩니다.';

 $('model-common-memory').hidden=ds;
 $('model-threads').value=v.threads??12;$('model-vram-margin').value=v['vram-margin-gib']??1;
 $('model-vram-margin').disabled=!!m?.native;
 $('model-support-note').textContent=ds?'RAM·VRAM 전문가 배치는 상태 · 메모리 탭에서 설정합니다.':
  'PC 구성은 위 레이어 배치로 지정합니다. '+
  (m?.native?'네이티브 전문가·PLE 계산 및 프리필 자동 배치를 사용합니다. VRAM 여유 직접 지정은 이 경로에서 지원하지 않습니다.':
  '자동 배치는 모델 로드 시 현재 VRAM 여유로 결정합니다. VRAM 여유는 메모리 맞춤 배치에 반영됩니다.')+
  (m?.draft?'':' 추측 모델이 없어 최대 추측 토큰 수는 적용되지 않습니다.');
}

let layerLayout=null,layoutRevision=0;
function layoutValues(){
 return [...$('layout-rows').children].map(row=>({pc:row.querySelector('.layout-pc').value,
  start:Number(row.querySelector('.layout-start').value),end:Number(row.querySelector('.layout-end').value)+1,
  memory:row.querySelector('.layout-memory').value,gpu:row.querySelector('.layout-memory').value==='gpu'?Number(row.querySelector('.layout-gpu').value):null}));
}
function layoutSummary(){
 const rows=layoutValues(),pcs=new Set(rows.map(r=>r.pc));
 $('layout-summary').textContent=`설정 기준: ${pcs.size===1?'단일 PC':pcs.size+'개 PC'} 구성 · ${layerLayout.layers}개 레이어 · `+rows.map(r=>`${layerLayout.pcs.find(p=>p.id===r.pc)?.name||r.pc}: ${r.start}–${r.end-1} (${r.memory==='ram'?'RAM':'GPU '+r.gpu})`).join(' / ');
}
function renderLayerLayout(rows){
 const host=$('layout-rows');host.replaceChildren();
 for(const r of rows){
  const box=el('div','ds-file'),grid=el('div','grid');
  function field(label,input){const l=el('label','',label);l.append(input);grid.append(l);return input;}
  const pc=el('select');pc.className='layout-pc';
  for(const p of layerLayout.pcs){const op=el('option','',p.name);op.value=p.id;pc.append(op);}
  if(!layerLayout.pcs.some(p=>p.id===r.pc)){const op=el('option','','등록에서 삭제된 PC');op.value=r.pc;pc.append(op);}
  pc.value=r.pc;field('적재할 PC',pc);
  for(const [key,label,value] of [['start','시작 레이어',r.start],['end','끝 레이어 (포함)',r.end-1]]){
   const input=el('input');input.type='number';input.className='layout-'+key;input.min=0;input.max=layerLayout.layers-1;input.step=1;input.value=value;field(label,input);
  }
  const memory=el('select');memory.className='layout-memory';
  for(const [key,name] of [['gpu','GPU'],['ram','RAM']]){const op=el('option','',name);op.value=key;memory.append(op);}memory.value=r.memory;field('적재 메모리',memory);
  const gpu=el('input');gpu.type='number';gpu.className='layout-gpu';gpu.min=0;gpu.max=31;gpu.value=r.gpu??0;gpu.disabled=r.memory!=='gpu';field('GPU 번호',gpu);
  memory.onchange=()=>{gpu.disabled=memory.value!=='gpu';layoutSummary();};
  const rm=button('구간 삭제',()=>{box.remove();layoutSummary();});grid.append(rm);
  box.append(grid);host.append(box);
  for(const input of box.querySelectorAll('input,select'))input.addEventListener('input',layoutSummary);
 }
 layoutSummary();
}
async function loadLayerLayout(model){
 const ticket=++layoutRevision;layerLayout=null;$('layout-rows').replaceChildren();$('layout-summary').textContent='레이어 정보 확인 중…';
 $('layout-split').disabled=$('layout-save').disabled=true;
 try{
  const data=await api('/api/layout/info',{model});if(ticket!==layoutRevision)return;
  layerLayout=data;renderLayerLayout(data.rows);$('layout-split').disabled=$('layout-save').disabled=false;
 }catch(e){if(ticket===layoutRevision)$('layout-summary').textContent=e.message;}
}
$('layout-split').onclick=()=>{
 if(!layerLayout)return;const rows=layoutValues();
 const candidates=rows.map((r,i)=>({r,i})).filter(({r})=>r.end-r.start>1).sort((a,b)=>(b.r.end-b.r.start)-(a.r.end-a.r.start));
 if(!candidates.length){notice('더 나눌 수 있는 레이어 구간이 없습니다.',true);return;}
 const {r,i}=candidates[0],mid=Math.floor((r.start+r.end)/2);
 rows.splice(i,1,{...r,end:mid},{...r,start:mid});renderLayerLayout(rows);
};
$('layout-save').onclick=()=>action(async()=>{
 if(!layerLayout)return;const model=layerLayout.model;
 const data=await api('/api/layout/save',{model,rows:layoutValues()});
 if(layerLayout?.model===model){layerLayout=data;renderLayerLayout(data.rows);}
 notice('레이어 배치를 저장했습니다. 실행 중인 모델은 변경하지 않았습니다.');
});

function showProfile(r,id){
 profile=r;profileId=id;
 const m=r.memory||{},gpus=(m.gpus||[]).map(g=>`${g.name} VRAM ${g.vram_total} GiB`);
 $('profile-memory').textContent=`${r.name} · ${m.ram_total!==undefined?`RAM ${m.ram_total} GiB`:'RAM 정보 없음'} · ${gpus.join(', ')||'GPU 정보 없음'}${r.active?' · 모델 실행 중이라 저장할 수 없습니다':''}`;
 const sel=$('profile-model'),keep=sel.value;sel.replaceChildren();
 const o=el('option','','DeepSeek V4.1');o.value=DS;sel.append(o);
 for(const x of r.models){const op=el('option','',`${x.id} · ${x.arch}${x.size?' '+x.size:''}`);op.value=x.id;sel.append(op);}
 sel.value=[...sel.options].some(op=>op.value===keep)?keep:DS;
 const files=$('ds-files');files.replaceChildren();for(const f of r.deepseek.files)files.append(dsFile(f));
 const sh=r.deepseek.shared||{};
 for(const k of ['split','capacity','context','batch','draft-max'])$('ds-'+k).value=sh[k]??'';
 $('ds-batch-auto').checked=sh['batch-auto']===true;
 $('profile-form').hidden=false;showProfileModel();
}
async function loadProfile(){const id=$('profile-pc').value;$('profile-form').hidden=true;$('profile-memory').textContent='불러오는 중…';
 try{showProfile(await api('/api/profile/info',{id}),id);}catch(e){$('profile-memory').textContent=e.message;}}
function profileValues(){
 const id=$('profile-model').value;
 if(id!==DS){
  const m=profile.models.find(x=>x.id===id),value=$('ds-context').value.trim();
  const v={context:value===''?null:Number(value),batch:Number($('ds-batch').value),'batch-auto':$('ds-batch-auto').checked,threads:Number($('model-threads').value)};
  if(!m.native)v['vram-margin-gib']=Number($('model-vram-margin').value);
  if(m.draft)v['draft-max']=Number($('ds-draft-max').value);
  v['kv-cache']=$('model-kv').value;
  if(!m.native&&Object.hasOwn(m.settings||{},'performance'))v.performance=$('model-performance').checked;
  if(Object.hasOwn(m.settings||{},'specialized-kernels'))v['specialized-kernels']=$('model-kernels').checked;
  return {models:{[id]:v}};
 }
 const files=[...document.querySelectorAll('#ds-files .ds-file')].map(b=>({model:b.querySelector('.ds-model').value.trim(),tokenizer:b.querySelector('.ds-tokenizer').value.trim(),
  engram:b.querySelector('.ds-engram').value.split('\n').map(x=>x.trim()).filter(Boolean)})).filter(f=>f.model);
 const shared={'batch-auto':$('ds-batch-auto').checked};
 for(const k of ['split','capacity','context','batch','draft-max']){const x=Number($('ds-'+k).value);if(!Number.isInteger(x)||x<1)throw Error(`${k}: 값을 확인하십시오.`);shared[k]=x;}
 return {deepseek:{files,shared}};
}
$('profile-pc').onchange=loadProfile;$('profile-load').onclick=loadProfile;$('profile-model').onchange=showProfileModel;
$('ds-add').onclick=()=>{if($('ds-files').children.length>=2){notice('DeepSeek 파일은 앞쪽·뒤쪽 두 개까지입니다.',true);return;}$('ds-files').append(dsFile());};
$('profile-form').onsubmit=e=>{e.preventDefault();action(async()=>{const r=await api('/api/profile/save',{id:profileId,...profileValues()});showProfile(r,profileId);
 if(!profileId)$('profile-json').value=JSON.stringify((await api('/api/state')).profiles,null,2);
 notice(`${r.name}의 모델 프로필을 저장했습니다. 다음 모델 로드부터 적용됩니다.`);});};
$('save-name').onclick=()=>action(async()=>{await api('/api/profile/save',{id:'',name:$('local-name').value});notice('이 PC 이름을 저장했습니다.');});
$('apply-json').onclick=()=>action(async()=>{const p=JSON.parse($('profile-json').value);if(!p||!p.front||!p.back)throw Error('front·back 두 부분의 설정이 필요합니다.');
 await api('/api/config',{name:state.name,profiles:p,worker:state.worker});notice('JSON 설정을 적용했습니다.');if(!profileId)loadProfile();});
function fillSettings(){$('local-name').value=state.name;$('profile-json').value=JSON.stringify(state.profiles,null,2);fillProfilePcs();loadProfile();}
async function refresh(initial=false){state=await api('/api/state');csrf=state.csrf;if(initial)fillSettings();renderNodes();renderRuntime();}

// ---- worker / remote standby
$('start-worker').onclick=()=>action(async()=>{await api('/api/worker/start',{});notice('작업기를 시작했습니다. 연결 정보를 중앙 PC에 등록하십시오.');});
$('stop-worker').onclick=()=>action(async()=>{await api('/api/worker/stop',{});$('pair-output').hidden=true;$('pair-output').value='';notice('이 관리자가 시작한 작업기를 종료했습니다.');});
$('copy-pair').onclick=()=>action(async()=>{const p=await api('/api/worker/pairing',{});const text=JSON.stringify(p);$('pair-output').hidden=false;$('pair-output').value=text;try{await navigator.clipboard.writeText(text);notice('연결 정보를 복사했습니다. 중앙 PC의 PC 등록 화면에 붙여 넣으십시오.');}catch{$('pair-output').select();notice('아래 연결 정보를 복사하여 중앙 PC에 등록하십시오.');}});
$('enable-control').onclick=()=>action(async()=>{await api('/api/control/enable',{});notice('원격 시작 요청을 대기합니다. 모델은 적재하지 않았습니다.');});
$('disable-control').onclick=()=>action(async()=>{await api('/api/control/disable',{});notice('원격 시작 대기를 해제했습니다.');});
$('control-autostart').onchange=()=>action(async()=>{await api('/api/control/autostart',{enabled:$('control-autostart').checked});notice('로그인 자동 대기 설정을 저장했습니다.');});
document.addEventListener('click',e=>{for(const d of document.querySelectorAll('details.more[open]'))if(!d.contains(e.target))d.open=false;});

refresh(true).then(()=>{if(!document.querySelector('[data-panel=resources]').hidden){pollMonitor();loadTune();}}).catch(e=>notice(e.message,true));
setInterval(async()=>{if(rendering)return;rendering=true;try{const old=JSON.stringify(state?.nodes);state=await api('/api/state');csrf=state.csrf;if(JSON.stringify(state.nodes)!==old)renderNodes();renderRuntime();if(lost){lost=false;notice('');}}catch(e){lost=true;notice('관리자 연결이 끊겼습니다. 실행 창을 확인하십시오.',true);}finally{rendering=false;}},1500);

$('diagnostics-enabled').onchange=async()=>{
 const toggle=$('diagnostics-enabled'),enabled=toggle.checked;
 toggle.dataset.saving='1';toggle.disabled=true;
 try{const result=await api('/api/diagnostics',{enabled});state.diagnostics=result;notice(`이 PC 진단 로그 ${result.enabled?'ON':'OFF'} · 실행 중인 업데이트 엔진에 약 1초 내 적용됩니다.`);}
 catch(e){toggle.checked=!!state.diagnostics?.enabled;notice(e.message,true);}
 finally{delete toggle.dataset.saving;toggle.disabled=!state.diagnostics;renderRuntime();}
};
