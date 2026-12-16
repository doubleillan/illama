'use strict';
const managerBase=document.documentElement.dataset.managerBase||'';
if(managerBase!==''&&managerBase!=='/manager')throw Error('Invalid manager base path');
if(managerBase)document.getElementById('back-chat').hidden=false;
const $=id=>document.getElementById(id);
let state, csrf='', rendering=false, lost=false;
const labels={idle:'대기',preparing:'모델 확인 중',loading:'모델 로드 중',listening:'연결 대기 / 실행 중',ready:'실행 준비',busy:'계산 중',stopping:'종료 중',failed:'실행 실패'};
function notice(text,error=false){$('notice').hidden=!text;$('notice').textContent=text;$('notice').classList.toggle('error',error);}
async function api(path,body){const r=await fetch(managerBase+path,{method:body===undefined?'GET':'POST',headers:body===undefined?{}:{'Content-Type':'application/json','X-Illama-Token':csrf},body:body===undefined?undefined:JSON.stringify(body)});const data=await r.json();if(!r.ok)throw Error(data.error||`HTTP ${r.status}`);return data;}
async function action(fn){try{await fn();await refresh();}catch(e){notice(e.message,true);}}
function el(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e;}
function button(text,fn,cls='secondary'){const b=el('button',cls,text);b.type='button';b.onclick=()=>action(fn);return b;}

// ---- tabs (the open tab is a per-viewer convenience: kept in the URL hash and, when allowed, localStorage)
var expertLiveReady=false;
const TABS=['resources','settings'];
function showTab(name){
 if(!TABS.includes(name))name='resources';
 for(const b of document.querySelectorAll('.tabs button'))b.setAttribute('aria-selected',String(b.dataset.tab===name));
 for(const s of document.querySelectorAll('[data-panel]'))s.hidden=s.dataset.panel!==name;
 try{localStorage.setItem('illama-tab',name);}catch{}
 if(location.hash!=='#'+name)history.replaceState(null,'','#'+name);
 if(name==='resources'&&csrf)pollMonitor();
 if(expertLiveReady&&residencyFilter==='experts-live'){
  if(name==='resources')syncResidencyLiveTab();else stopExpertLiveLoop();
 }
}
for(const b of document.querySelectorAll('.tabs button'))b.onclick=()=>showTab(b.dataset.tab);
window.addEventListener('hashchange',()=>showTab(location.hash.slice(1)));
showTab(location.hash.slice(1)||(()=>{try{return localStorage.getItem('illama-tab');}catch{return null;}})()||'resources');

// ---- registered PCs + live status + per-PC execution settings (unified)
let lastMonitorPcs=[],lastPcExec=null;
const pcExecOpenSet=new Set();
function renderNodes(){
 if(lastMonitorPcs.length)renderMonitor(lastMonitorPcs,false,lastPcExec,true);
}
function editNode(n={}){$('node-form').hidden=false;$('node-title').textContent=n.id?'PC 연결 수정':'새 PC 등록';$('node-id').value=n.id||'';$('node-name').value=n.name||'';$('node-url').value=n.url||'';$('pair-code').value='';$('node-name').focus();}
function parsePair(){try{const p=JSON.parse($('pair-code').value);if(typeof p.name!=='string'||typeof p.url!=='string')throw Error();$('node-name').value=p.name;$('node-url').value=p.url;notice('연결 정보를 읽었습니다. PC 저장을 누르십시오.');}catch{notice('연결 정보 전체를 복사하여 붙여 넣으십시오.',true);}}
$('add-node').onclick=()=>editNode();$('cancel-node').onclick=()=>{$('node-form').hidden=true;};$('pair-code').addEventListener('change',parsePair);$('apply-pair').onclick=parsePair;
$('node-form').onsubmit=e=>{e.preventDefault();action(async()=>{await api('/api/nodes/save',{id:$('node-id').value,name:$('node-name').value,url:$('node-url').value});$('node-form').hidden=true;$('pair-code').value='';notice('PC 연결을 저장했습니다.');await pollMonitor(false);});};

// ---- live status
function meter(label,value,max,text,warn){
 const row=el('div','meter'),bar=el('div','bar'),fill=el('i'),pct=value!=null&&max?Math.min(100,value/max*100):0;
 fill.style.width=pct+'%';if(warn&&pct>=warn)fill.className='hot';bar.append(fill);row.append(el('span','',label),bar,el('span','',text));return row;
}
const fmt=(x,unit,d=0)=>x==null?'-':`${x.toFixed(d)}${unit}`;
const PC_EXEC_FIELDS=[
 ['threads','CPU 스레드',1,256,1],
 ['ram-margin-gib','남길 RAM (GiB)',0.1,256,0.5],
 ['vram-margin-gib','남길 VRAM (GiB)',0.1,256,0.1],
];
function renderMonitor(pcs,forceResidency=false,pcExec=null,fromNodes=false){
 lastMonitorPcs=pcs;
 if(pcExec!==null)lastPcExec=pcExec;
 if(activeExpertModal?.isOpen()){
  if(!fromNodes)activeExpertModal.refresh(pcs);
  return;
 }
 const area=$('monitor-pcs');
 // Never clobber while user is actively typing inside a PC's execution settings or holding a menu open.
 const activeInMonitor=area.contains(document.activeElement)&&document.activeElement?.tagName==='INPUT';
 const menuOpenInMonitor=Boolean(area.querySelector('details.more[open]'));
 if(!activeInMonitor&&(!menuOpenInMonitor||fromNodes)){
  const sx=window.scrollX,sy=window.scrollY;
  const frag=document.createDocumentFragment();
  const nodeMap=new Map((state?.nodes||[]).map(n=>[n.id,n]));
  const execInfo=lastPcExec||{};
  const pcSettingsMap=execInfo.pc_settings||{};
  for(const pc of pcs){
   const pcKey=pc.id||'local';
   const node=pc.id?nodeMap.get(pc.id):null;
   const box=el('div','pc');
   const head=el('div','pc-card-head');
   const titleWrap=el('div','pc-card-title');
   const dot=el('span','dot'+(pc.error?' bad':pc.online!==false?' on':' bad'));
   if(pc.error)dot.title=pc.error;
   titleWrap.append(dot,el('strong','',pc.id?pc.name:`${pc.name} (이 PC)`));
   head.append(titleWrap);
   if(node){
    const acts=el('div','pc-card-actions');
    const chkBtn=button('연결 확인',async()=>{const r=await api('/api/nodes/check',{id:node.id});notice(r.online?`${node.name}: 작업기 연결 확인.`:r.error,!r.online);await pollMonitor(false);},'secondary compact');
    const more=el('details','more'),menu=el('div','menu');more.append(el('summary','','⋯'),menu);
    menu.append(
     button('수정',()=>editNode(node)),
     button('삭제',async()=>{if(confirm(`${node.name}의 연결 등록을 삭제하시겠습니까?`)){await api('/api/nodes/delete',{id:node.id});await pollMonitor(false);}},'danger')
    );
    acts.append(chkBtn,more);
    head.append(acts);
   }
   box.append(head);
   const previousMemory=pc.error?residencyPcs.find(last=>last.id===pc.id)?.memory:null;
   if(pc.error&&!previousMemory){
    box.append(el('small','error',pc.error));
   }else{
    const m=pc.memory||previousMemory||{};
    if(m.ram_total!=null){const used=m.ram_total-m.ram_free;box.append(meter('RAM',used,m.ram_total,`${used.toFixed(1)} / ${m.ram_total} GiB`,90));}
    for(const g of m.gpus||[]){
     box.append(el('small','',g.name),meter('VRAM',g.vram_used,g.vram_total,`${fmt(g.vram_used,'',1)} / ${fmt(g.vram_total,' GiB',1)}`,97),
      meter('온도',g.temp_c,100,fmt(g.temp_c,' °C'),83),meter('전력',g.power_w,g.power_limit_w,`${fmt(g.power_w,' W')} / ${fmt(g.power_limit_w,' W')}`,95),
      meter('GPU',g.load_pct,100,fmt(g.load_pct,' %')));
    }
    if(!(m.gpus||[]).length)box.append(el('small','','GPU 정보 없음 (nvidia-smi)'));
   }
   // Per-PC execution settings (merged from chat UI)
   const execDet=el('details','pc-exec-details');
   execDet.open=pcExecOpenSet.has(pcKey);
   execDet.addEventListener('toggle',()=>{if(execDet.open)pcExecOpenSet.add(pcKey);else pcExecOpenSet.delete(pcKey);});
   const sum=el('summary','pc-exec-summary','PC 실행 설정');
   execDet.append(sum);
   const grid=el('div','pc-exec-grid');
   const curVals=pcSettingsMap[pcKey]||{};
   const inputs=new Map();
   for(const [k,label,min,max,step] of PC_EXEC_FIELDS){
    const lbl=el('label','pc-exec-field');
    lbl.append(el('span','',label));
    const inp=document.createElement('input');
    inp.type='number';inp.min=min;inp.max=max;inp.step=step;
    inp.placeholder='기본값';
    if(curVals[k]!=null)inp.value=String(curVals[k]);
    inputs.set(k,inp);
    lbl.append(inp);
    grid.append(lbl);
   }
   const saveBtn=el('button','compact pc-exec-btn','저장');
   saveBtn.type='button';
   saveBtn.onclick=async()=>{
    const values={};
    for(const [k,inp] of inputs.entries())if(inp.value.trim()!=='')values[k]=Number(inp.value);
    saveBtn.disabled=true;
    try{
     const r=await api('/api/pc-exec-settings',{pc:pcKey,values});
     lastPcExec=lastPcExec||{};
     lastPcExec.pc_settings=lastPcExec.pc_settings||{};
     if(r.values&&Object.keys(r.values).length)lastPcExec.pc_settings[pcKey]=r.values;
     else delete lastPcExec.pc_settings[pcKey];
     if(r.live_applied){
      const msg=values.threads!=null?`${pc.name} 여유 메모리를 실시간 반영했습니다. (CPU 스레드는 다음 적재 시 반영)`:`${pc.name} 실행 설정을 저장하고 실시간 반영했습니다.`;
      notice(msg);
      await pollMonitor(true);
     }else{
      notice(`${pc.name} 실행 설정을 저장했습니다. 다음 모델 적재부터 적용됩니다.`);
     }
    }catch(e){notice(e.message,true);}finally{saveBtn.disabled=false;}
   };
   grid.append(saveBtn);
   execDet.append(grid);
   box.append(execDet);
   frag.append(box);
  }
  area.replaceChildren(frag);
  if(window.scrollX!==sx||window.scrollY!==sy)window.scrollTo(sx,sy);
 }
 if(!residencyPaused||forceResidency)renderResidency(pcs,{force:forceResidency});
 if(residencyFilter==='experts-live')expertLiveSyncFromMonitor();
 $('monitor-time').textContent=`${new Date().toLocaleTimeString()} 기준`;
}
// Component measurements are children of each process, never added to its total.
let residencyFilter='all',residencyPcs=[],residencyPaused=false,residencyLayerQuery='',lastResidencySig='';
const residencyOpenFolds=new Set(),residencyCollapsedPcs=new Set(),residencyCollapsedGpus=new Set(),residencyScrollTops=new Map();
const residencyOpenLayers=new Set(),residencySelectedExperts=new Map(),residencySelectedTier=new Map();
function expertLabel(id){
 let n=Math.floor(id);
 if(!Number.isFinite(n)||n<0)return String(id);
 let s='';
 do{s=String.fromCharCode(97+(n%26))+s;n=Math.floor(n/26)-1;}while(n>=0);
 return s;
}
function parseExpertToken(tok){
 const s=String(tok||'').trim().toLowerCase();
 if(!s)return NaN;
 if(/^\d+$/.test(s))return Number(s);
 if(/^[a-z]+$/.test(s)){
  let n=0;
  for(const ch of s)n=n*26+(ch.charCodeAt(0)-96);
  return n-1;
 }
 return NaN;
}
function parseIdList(text){
 const out=new Set();
 for(const part of String(text||'').trim().split(/[,\s]+/)){
  if(!part)continue;
  const m=part.match(/^([a-z]+|\d+)(?:[-–~]([a-z]+|\d+))?$/i);
  if(!m)continue;
  const a=parseExpertToken(m[1]),b=m[2]!=null?parseExpertToken(m[2]):a;
  if(!Number.isFinite(a)||!Number.isFinite(b))continue;
  const lo=Math.min(a,b),hi=Math.min(Math.max(a,b),lo+1024);
  for(let i=lo;i<=hi;i++)out.add(i);
 }
 return [...out].sort((a,b)=>a-b);
}
function expertRangeLabel(values){
 const a=[...new Set(values)].sort((a,b)=>a-b),spans=[];
 for(const x of a){const last=spans.at(-1);if(last&&x===last[1]+1)last[1]=x;else spans.push([x,x]);}
 return spans.map(([lo,hi])=>lo===hi?expertLabel(lo):`${expertLabel(lo)}–${expertLabel(hi)}`).join(', ');
}
function shortGpuName(raw){
 return String(raw||'').replace(/^(?:NVIDIA\s+GeForce\s+|NVIDIA\s+|AMD\s+Radeon(?:\(TM\))?\s+|Intel\(R\)\s+Arc\(TM\)\s+|Intel\(R\)\s+)/i,'').trim();
}
function parseGpuIndex(device){
 const s=String(device||'').trim();
 if(!s)return -1;
 if(/^(?:CPU|RAM)/i.test(s)||/_HOST$/i.test(s))return -1;
 const m=s.match(/^(?:CUDA|ROCm|Vulkan|SYCL|HIP|OpenCL|GPU)\s*(\d+)$/i);
 if(m)return Number(m[1]);
 if(/^Metal$/i.test(s))return 0;
 return -1;
}
function gpuBucketLabel(idx,pc){
 if(idx<0)return 'CPU / 공통';
 const g=pc?.memory?.gpus?.[idx];
 const name=shortGpuName(g?.name);
 return name?`GPU ${idx} (${name})`:`GPU ${idx}`;
}
const memoryValue=n=>!Number.isFinite(n)?'미측정':n===0?'0 GiB':n<1024?`${n} B`:n<1048576?`${(n/1024).toFixed(1)} KiB`:n<67108864?`${(n/1048576).toFixed(2)} MiB`:`${(n/1073741824).toFixed(n>=1073741824?2:3)} GiB`;
const fileName=path=>String(path||'').split(/[\\/]/).pop();
const componentKinds={layers:'레이어',mtp:'MTP / draft',mmproj:'mmproj',engram:'Engram / PLE',kv:'KV cache'};
function residencyCell(row,text,cls){const c=el('td',cls,text);row.append(c);return c;}
const placementPart={non_expert:'비전문가 가중치',weights:'가중치',experts:'전문가',expert_cache:'전문가 GPU 캐시 (사용 중)',expert_cache_free:'전문가 GPU 캐시 (빈 슬롯 예약)',engine_overhead:'기타 엔진 점유',gpu_shared_spill:'공유 GPU 메모리 (WDDM RAM 스필)',stored_original:'보존 원본','row cache':'행 캐시'};
const placementKind={layers:'레이어',common:'입력·출력 공통',mtp:'MTP / draft',kv:'KV 캐시',state:'순환·작업 공간',mmproj:'mmproj',engram:'Engram / PLE',overhead:'기타 엔진 점유'};
function kvStorageFormat(value,side){
 const name=String(value??'').trim().toLowerCase();
 if(!name||['auto','default','none'].includes(name))return null;
 if(name==='k8v4')return side==='k'?'INT8':'Q4_0';
 return ({f16:'FP16',fp16:'FP16',bf16:'BF16',f32:'FP32',fp32:'FP32',int8:'INT8',q8:'Q8_0',q4:'Q4_0'})[name]||name.toUpperCase();
}
function kvStorageLabel(row){
 const k=kvStorageFormat(row.cache_k,'k'),v=kvStorageFormat(row.cache_v,'v');
 return k||v?`K ${k||'미보고'} / V ${v||'미보고'}`:'K·V 양자화 미보고';
}
function placementKvRows(rows,components){
 const kv=(components||[]).find(c=>c.kind==='kv')||{};
 return rows.map(row=>{
  if(row.kind!=='kv')return row;
  const draft=row.kv_role==='draft'||/^draft\b/i.test(row.part||'');
  return {...row,cache_k:row.cache_k??(draft?(kv.cache_k_draft??kv.draft_cache_k):kv.cache_k),
   cache_v:row.cache_v??(draft?(kv.cache_v_draft??kv.draft_cache_v):kv.cache_v)};
 });
}
function placementRange(values){
 const a=[...new Set(values)].sort((a,b)=>a-b),spans=[];
 for(const x of a){const last=spans.at(-1);if(last&&x===last[1]+1)last[1]=x;else spans.push([x,x]);}
 return spans.map(([a,b])=>a===b?String(a):`${a}–${b}`).join(', ');
}
function parseLayerQuery(query){
 const raw=String(query||'').trim();
 if(!raw)return null;
 const ranges=[];
 for(const part of raw.split(/[,\s]+/)){
  if(!part)continue;
  const m=part.match(/^(\d+)(?:[-–~](\d+))?$/);
  if(m){const a=Number(m[1]),b=m[2]!=null?Number(m[2]):a;ranges.push([Math.min(a,b),Math.max(a,b)]);}
 }
 if(!ranges.length)return layer=>String(layer).includes(raw);
 return layer=>ranges.some(([a,b])=>layer>=a&&layer<=b);
}
function placementSelected(row){return residencyFilter==='all'||row.kind===residencyFilter||(residencyFilter==='kv'&&row.kind==='state')||(residencyFilter==='layers'&&row.kind==='common');}
function placementTitle(rows){
 const first=rows[0],layers=placementRange(rows.filter(r=>r.layer>=0).map(r=>r.layer));
 if(first.kind==='overhead')return placementPart[first.part]||'기타 엔진 · CUDA 오버헤드';
 const base=placementKind[first.kind]||first.kind;
 return `${base}${layers?' '+layers:''}${first.part?' · '+(placementPart[first.part]||first.part):''}`;
}
function placementSum(rows,field){
 let known=0,total=0,allPhys=true;
 for(const row of rows){
  let v;
  if(field==='ram'){
   if(Number.isFinite(row.ram_bytes))v=row.ram_bytes;
   else{v=row.ram_allocated_bytes;if(Number.isFinite(v)&&v>0&&!['kv','state','overhead'].includes(row.kind))allPhys=false;}
  }else v=row[field];
  if(Number.isFinite(v)){known++;total+=v;}
 }
 return {known,total,allPhys};
}
function placementNumber(rows,field){
 const {known,total,allPhys}=placementSum(rows,field);
 if(!known)return '미보고';
 const prefix=known<rows.length?'부분 ':'';
 const suffix=field==='ram'&&total>0&&!allPhys?' (할당)':'';
 return `${prefix}${memoryValue(total)}${suffix}`;
}
function makeTierBar(gpu,ram,file,compact=false){
 const g=Math.max(0,gpu||0),r=Math.max(0,ram||0),f=Math.max(0,file||0),sum=g+r+f;
 if(!sum)return null;
 const bar=el('div',compact?'tier-bar compact':'tier-bar');
 const add=(val,cls,label)=>{if(!val)return;const seg=el('i',cls);seg.style.width=(val/sum*100).toFixed(2)+'%';seg.title=`${label}: ${memoryValue(val)} (${(val/sum*100).toFixed(1)}%)`;bar.append(seg);};
 add(g,'gpu','VRAM');add(r,'ram','RAM');add(f,'file','SSD / 파일');
 return bar;
}
function makeStackMeter(label,usedBytes,segments,capacityBytes=0){
 const wrap=el('div','stack-meter');
 const top=el('div','stack-meter-top');
 const capText=capacityBytes>0?` / ${memoryValue(capacityBytes)} (${Math.min(100,usedBytes/capacityBytes*100).toFixed(0)}%)`:'';
 top.append(el('strong','stack-meter-label',label),el('span','stack-meter-total',`${memoryValue(usedBytes)}${capText}`));
 const bar=el('div','stack-bar'),legend=el('div','stack-legend');
 const segSum=segments.reduce((a,s)=>a+Math.max(0,s.bytes||0),0);
 const denom=Math.max(capacityBytes||0,usedBytes||0,segSum,1);
 for(const s of segments){
  if(!s.bytes||s.bytes<=0)continue;
  const pct=s.bytes/denom*100;
  const seg=el('i',s.cls);seg.style.width=pct.toFixed(2)+'%';
  seg.title=`${s.label}: ${memoryValue(s.bytes)} (${(s.bytes/Math.max(usedBytes,segSum,1)*100).toFixed(1)}%)`;
  bar.append(seg);
  const item=el('span','legend-item');
  item.append(el('em','legend-dot '+s.cls),document.createTextNode(`${s.label} ${memoryValue(s.bytes)}`));
  legend.append(item);
 }
 wrap.append(top,bar,legend);
 return wrap;
}
function computePcMemoryStats(pc,procs,hostProc){
 const mem=pc.memory||{};
 const totalVramCap=(mem.gpus||[]).reduce((a,g)=>a+(Number.isFinite(g.vram_total)?g.vram_total*1073741824:0),0);
 const sysVramUsed=(mem.gpus||[]).reduce((a,g)=>a+(Number.isFinite(g.vram_used)?g.vram_used*1073741824:0),0);
 const totalRamCap=Number.isFinite(mem.ram_total)?mem.ram_total*1073741824:0;
 const sysRamUsed=Number.isFinite(mem.ram_total)&&Number.isFinite(mem.ram_free)?Math.max(0,(mem.ram_total-mem.ram_free)*1073741824):0;
 // Aggregate illama VRAM & physical RAM without double-counting
 let vWeights=0,vCacheUsed=0,vCacheFree=0,vKv=0,vOther=0,vTotalOs=0;
 let rWeights=0,rModules=0,rKv=0,rOther=0,rServer=0,rTotalOs=0;
 for(const p of procs){
  const osGpu=Number.isFinite(p.gpu_bytes)?p.gpu_bytes:0;
  const osRam=Number.isFinite(p.ram_bytes)?p.ram_bytes:0;
  vTotalOs+=osGpu;rTotalOs+=osRam;
  const rows=p.placement?.rows||[];
  if(!rows.length){vOther+=osGpu;rOther+=osRam;continue;}
  let pVAcc=0,pRAcc=0;
  for(const row of rows){
   if(row.kind==='overhead')continue;
   const g=Number.isFinite(row.gpu_bytes)?row.gpu_bytes:0;
   const rRaw=Number.isFinite(row.ram_bytes)?row.ram_bytes:(Number.isFinite(row.ram_allocated_bytes)?row.ram_allocated_bytes:0);
   const r=Math.max(0,Math.min(rRaw,Math.max(0,osRam-pRAcc)));
   pVAcc+=g;pRAcc+=r;
   if(row.part==='expert_cache'){vCacheUsed+=g;}
   else if(row.part==='expert_cache_free'){vCacheFree+=g;}
   else if(row.kind==='kv'||row.kind==='state'){vKv+=g;rKv+=r;}
   else if(['engram','mtp','mmproj'].includes(row.kind)){vWeights+=g;rModules+=r;}
   else{vWeights+=g;rWeights+=r;}
  }
  if(osGpu>pVAcc)vOther+=osGpu-pVAcc;
  if(osRam>pRAcc)rOther+=osRam-pRAcc;
 }
 if(hostProc){
  const hGpu=Number.isFinite(hostProc.gpu_bytes)?hostProc.gpu_bytes:0;
  const hRam=Number.isFinite(hostProc.ram_bytes)?hostProc.ram_bytes:0;
  vTotalOs+=hGpu;vOther+=hGpu;
  rTotalOs+=hRam;rServer+=hRam;
 }
 const vUsedNow=Math.max(sysVramUsed,vTotalOs);
 const rUsedNow=Math.max(sysRamUsed,rTotalOs);
 const vOthersSys=Math.max(0,vUsedNow-vTotalOs);
 const rOthersSys=Math.max(0,rUsedNow-rTotalOs);
 const vSegs=[
  {label:'가중치·레이어',bytes:vWeights,cls:'seg-gpu-w'},
  {label:'전문가 캐시(사용)',bytes:vCacheUsed,cls:'seg-gpu-cu'},
  {label:'전문가 캐시(여유)',bytes:vCacheFree,cls:'seg-gpu-cf'},
  {label:'KV·작업공간',bytes:vKv,cls:'seg-gpu-kv'},
  {label:'기타·CUDA 오버헤드',bytes:vOther,cls:'seg-other'},
  {label:'Others',bytes:vOthersSys,cls:'seg-sys-others'}
 ];
 const rSegs=[
  {label:'가중치·레이어',bytes:rWeights,cls:'seg-ram-w'},
  {label:'Engram·MTP·mmproj',bytes:rModules,cls:'seg-ram-mod'},
  {label:'KV·작업공간',bytes:rKv,cls:'seg-ram-kv'},
  {label:'기타 엔진 RAM',bytes:rOther,cls:'seg-other'},
  {label:'illama 서버·캐시',bytes:rServer,cls:'seg-server'},
  {label:'Others',bytes:rOthersSys,cls:'seg-sys-others'}
 ];
 return {totalVramCap,vUsedNow,vTotalOs,vSegs,totalRamCap,rUsedNow,rTotalOs,rSegs};
}
function bindFoldState(details,foldKey){
 details.dataset.foldKey=foldKey;
 if(residencyOpenFolds.has(foldKey))details.open=true;
 details.addEventListener('toggle',()=>{
  if(details.open)residencyOpenFolds.add(foldKey);else residencyOpenFolds.delete(foldKey);
  syncResidencyToggleAll();
 });
}
function syncResidencyToggleAll(){
 const btn=$('residency-toggle-all');if(!btn)return;
 const all=[...$('residency-pcs').querySelectorAll('tr.placement-group-row.expandable')];
 btn.disabled=!all.length;
 const anyOpen=all.some(tr=>tr.dataset.expanded==='true');
 btn.textContent=anyOpen?'상세 모두 접기':'상세 모두 펼치기';
 btn.classList.toggle('active',anyOpen);
}
function buildTierStrip(pcKey,rows,tierLayers,stats){
 const fileSum=placementSum(rows,'file_bytes');
 const activeTier=residencySelectedTier.get(pcKey)||'vram';
 const overview=el('div','placement-tiers');
 const vText=stats.totalVramCap>0?`${memoryValue(stats.vUsedNow)} / ${memoryValue(stats.totalVramCap)}`:memoryValue(stats.vUsedNow);
 const rText=stats.totalRamCap>0?`${memoryValue(stats.rUsedNow)} / ${memoryValue(stats.totalRamCap)}`:memoryValue(stats.rUsedNow);
 const defs=[
  ['gpu_bytes','VRAM','gpu','vram',vText],
  ['ram_allocated_bytes','RAM','ram','ram',rText],
  ['file_bytes','SSD / 파일','file',null,fileSum.known?memoryValue(fileSum.total):'—']
 ];
 for(const [field,label,css,tierId,valText]of defs){
  const fromMeta=tierLayers?.[field]||[];
  let layers=placementRange(fromMeta.flatMap(([a,b])=>Array.from({length:b-a+1},(_,i)=>a+i)));
  if(!layers){
   layers=placementRange(rows.filter(r=>r.kind==='layers'&&r.layer>=0&&((field==='ram_allocated_bytes'?(r.ram_bytes??r.ram_allocated_bytes):r[field])||0)>0).map(r=>r.layer));
  }
  const clickable=tierId!==null;
  const box=el(clickable?'button':'div','placement-tier '+css+(clickable?' selectable':'')+(tierId&&activeTier===tierId?' selected':''));
  if(clickable){
   box.type='button';
   box.setAttribute('aria-pressed',String(activeTier===tierId));
   box.onclick=()=>{
    residencySelectedTier.set(pcKey,tierId);
    renderResidency(residencyPcs,{force:true});
   };
  }
  const top=el('div','placement-tier-head');
  top.append(el('strong','',label),el('span','placement-tier-bytes',valText));
  const hasLayerInfo=rows.some(r=>r.kind==='layers'&&r.layer>=0);
  box.append(top,el('span','placement-tier-layers',layers?'레이어 '+layers:hasLayerInfo?'해당 레이어 없음':'레이어 배치 미보고'));
  box.title=clickable?`클릭하여 아래 ${label} 상세 점유 바 보기`:'SSD / 파일 배치 요약';
  overview.append(box);
 }
 return overview;
}
let activeExpertModal=null,residencyModalSort='alpha',residencyModalGroupTier=false,expertSliderBusy=0;
let residencyLruPolicy={win:4,min_miss:2,cpu_first:true};
function placementGroupKey(row){
 return `${row.kind}:${row.part}`+(row.kind==='kv'?':'+kvStorageLabel(row):'');
}
function expertLayerData(parts){
 const ids=key=>[...new Set(parts.flatMap(x=>x[key]||[]))].sort((a,b)=>a-b);
 const gpuIds=ids('gpu_experts'),ramIds=ids('ram_experts'),fileIds=ids('file_experts');
 const total=new Set([...gpuIds,...ramIds,...fileIds]).size;
 const bytes=placementSum(parts,'gpu_bytes').total+placementSum(parts,'ram').total+placementSum(parts,'file_bytes').total;
 return {gpuIds,ramIds,fileIds,perExpertBytes:total?bytes/total:0,
  recentFreq:parts.find(x=>Array.isArray(x.recent_freq))?.recent_freq||[]};
}
function expertTier(data,id){
 if(data.gpuIds.includes(id))return 'gpu';
 if(data.ramIds.includes(id))return 'ram';
 if(data.fileIds.includes(id))return 'file';
 return null;
}
function openExpertModal(ctx){
 const dlg=$('expert-move-dialog'),title=$('expert-dialog-title'),body=$('expert-dialog-body');
 if(!dlg||!body)return;
 const modal={isOpen:()=>dlg.open,refresh:refreshPlacement};
 activeExpertModal=modal;
 title.textContent=`레이어 ${ctx.layer} 전문가 · ${ctx.pcName} / ${ctx.gpuLabel}`;
 body.replaceChildren();
 const {layer,targetCtx,original,layerKey,groupKey,gIdx}=ctx;
 let {recentFreq,perExpertBytes}=ctx.data;
 let rankOrder=null,rankRequest=null;
 function loadRankOrder(){
  if(rankOrder!==null||rankRequest||!targetCtx?.pid){renderGrid();return;}
  rankRequest=api('/api/residency/rank-order',{pc:targetCtx.pc,pid:targetCtx.pid,layer}).then(res=>{
   if(activeExpertModal!==modal||!dlg.open)return;
   rankOrder=Array.isArray(res?.order)?res.order:[];
   if(!rankOrder.length&&residencyModalSort==='rank')notice('해당 엔진의 레이어 랭크를 찾지 못했습니다.',true);
   renderGrid();
  }).catch(e=>{
   if(activeExpertModal===modal&&dlg.open)notice('랭크 순서 조회 실패: '+e.message,true);
  }).finally(()=>{rankRequest=null;});
 }

 const topRow=el('div','expert-dialog-top');
 const pills=el('div','expert-dialog-pills');
 const gpuPill=el('span','expert-pill gpu'),ramPill=el('span','expert-pill ram'),filePill=el('span','expert-pill file');
 pills.append(gpuPill,ramPill,filePill);
 function syncMemoryPills(st){
  const format=(used,cap)=>cap>0?`${memoryValue(used)} / ${memoryValue(cap)}`:memoryValue(used||0);
  gpuPill.textContent=`VRAM ${format(st.vUsedNow,st.totalVramCap)}`;
  ramPill.textContent=`RAM ${format(st.rUsedNow,st.totalRamCap)}`;
  filePill.textContent=`SSD ${memoryValue(st.fileTotal||0)}`;
 }
 syncMemoryPills(ctx.pcStats||{});
 const selBytesEl=el('span','expert-sel-bytes','선택 0 GiB');
 topRow.append(pills,selBytesEl);
 body.append(topRow);
 const sampleStatus=el('p','hint');
 sampleStatus.setAttribute('role','status');
 sampleStatus.hidden=true;
 body.append(sampleStatus);
 function showSampleStatus(text){
  if(sampleStatus.textContent!==text)sampleStatus.textContent=text;
  sampleStatus.hidden=!text;
 }

 if(!original&&targetCtx){
  const limitsRow=el('div','expert-policy-row');
  limitsRow.append(el('span','hint','레이어 슬롯 상한'));
  const inputs={};
  const expertCount=new Set([...ctx.data.gpuIds,...ctx.data.ramIds,...ctx.data.fileIds]).size;
  let autoDefaults={gpu:ctx.data.gpuIds.length,ram:ctx.data.ramIds.length,file:ctx.data.fileIds.length};
  for(const [tier,label] of [['gpu','VRAM'],['ram','RAM'],['file','SSD']]){
   const field=el('label','expert-limit-field',label);
   const input=el('input','policy-num');
   input.type='number';input.min='0';input.max=String(expertCount);input.step='1';input.placeholder=String(autoDefaults[tier]);input.disabled=true;
   inputs[tier]=input;
   field.append(input);limitsRow.append(field);
  }
  const apply=el('button','secondary compact','적용');apply.type='button';apply.disabled=true;
  const resetBtn=el('button','secondary compact','기본값');resetBtn.type='button';resetBtn.disabled=true;
  const defaultHint=el('span','hint',`기본: VRAM ${autoDefaults.gpu} · RAM ${autoDefaults.ram} · SSD ${autoDefaults.file}`);
  const limitStatus=el('p','hint');
  limitStatus.setAttribute('role','status');limitStatus.hidden=true;
  const showLimitStatus=(text,error=false)=>{
   limitStatus.hidden=false;limitStatus.textContent=text;limitStatus.classList.toggle('error',error);
  };
  const request={pc:targetCtx.pc,pid:targetCtx.pid,layer};
  const syncDefaultHint=()=>{
   defaultHint.textContent=`기본: VRAM ${autoDefaults.gpu} · RAM ${autoDefaults.ram} · SSD ${autoDefaults.file}`;
   for(const [tier,input] of Object.entries(inputs))input.placeholder=String(autoDefaults[tier]);
  };
  const loadLimits=async()=>{
   try{
    const result=await api('/api/residency/slot-limits',request);
    if(result.defaults&&typeof result.defaults==='object'){
     autoDefaults={gpu:Number(result.defaults.gpu??autoDefaults.gpu),ram:Number(result.defaults.ram??autoDefaults.ram),file:Number(result.defaults.file??autoDefaults.file)};
     syncDefaultHint();
    }
    if(!result.supported){
     for(const [tier,input] of Object.entries(inputs))input.value=String(autoDefaults[tier]);
     showLimitStatus('이 엔진의 레이어 슬롯 상한은 업데이트 후 사용할 수 있습니다.');return;
    }
    for(const [tier,input] of Object.entries(inputs)){
     const v=result.limits[tier];
     input.value=v==null?String(autoDefaults[tier]):String(v);
     input.disabled=false;
    }
    apply.disabled=false;resetBtn.disabled=false;
   }catch(e){showLimitStatus('슬롯 상한 조회 실패: '+e.message,true);}
  };
  apply.onclick=async()=>{
   if(Object.values(inputs).some(input=>!input.validity.valid)){
    showLimitStatus(`슬롯 상한은 0~${expertCount} 사이의 정수로 입력하십시오.`,true);
    return;
   }
   const limits=Object.fromEntries(Object.entries(inputs).map(([tier,input])=>[tier,input.value===''?autoDefaults[tier]:Number(input.value)]));
   apply.disabled=true;resetBtn.disabled=true;
   showLimitStatus('레이어 슬롯 상한을 적용하는 중…');
   try{
    await api('/api/residency/slot-limits',{...request,limits});
    showLimitStatus('현재 레이어에 슬롯 상한을 적용했습니다.');
    await pollMonitor(true,{afterCurrent:true});
   }catch(e){showLimitStatus(e.message,true);}
   finally{apply.disabled=false;resetBtn.disabled=false;}
  };
  resetBtn.onclick=async()=>{
   apply.disabled=true;resetBtn.disabled=true;
   showLimitStatus('자동 계산 기본 슬롯으로 복원하는 중…');
   try{
    await api('/api/residency/slot-limits',{...request,limits:{gpu:null,ram:null,file:null}});
    for(const [tier,input] of Object.entries(inputs))input.value=String(autoDefaults[tier]);
    showLimitStatus(`자동 계산 기본 슬롯으로 복원했습니다. (VRAM ${autoDefaults.gpu} · RAM ${autoDefaults.ram} · SSD ${autoDefaults.file})`);
    await pollMonitor(true,{afterCurrent:true});
   }catch(e){showLimitStatus(e.message,true);}
   finally{apply.disabled=false;resetBtn.disabled=false;}
  };
  limitsRow.append(apply,resetBtn,defaultHint);body.append(limitsRow,limitStatus);
  loadLimits();
 }

 const sortBar=el('div','expert-sort-bar');
 const tierBtn=el('button','sort-btn tier-toggle'+(residencyModalGroupTier?' active':''),'티어순');
 tierBtn.type='button';
 tierBtn.setAttribute('aria-pressed',String(residencyModalGroupTier));
 tierBtn.onclick=()=>{
  residencyModalGroupTier=!residencyModalGroupTier;
  tierBtn.classList.toggle('active',residencyModalGroupTier);
  tierBtn.setAttribute('aria-pressed',String(residencyModalGroupTier));
  renderGrid();
 };
 sortBar.append(tierBtn,el('span','residency-tab-sep'));
 const sortBtns={};
 for(const [mode,lbl]of [['alpha','알파벳순'],['rank','랭크순'],['recent','최근결과순']]){
  const b=el('button','sort-btn'+(residencyModalSort===mode?' active':''),lbl);
  b.type='button';
  b.onclick=()=>{
   residencyModalSort=mode;
   for(const [k,btn]of Object.entries(sortBtns))btn.classList.toggle('active',k===mode);
   if(mode==='rank')loadRankOrder();
   else renderGrid();
  };
  sortBtns[mode]=b;
  sortBar.append(b);
 }

 const selSet=residencySelectedExperts.get(layerKey)||new Set();
 residencySelectedExperts.set(layerKey,selSet);
 const tierById=new Map();
 const gridHost=el('div');
 body.append(gridHost);

 let displayIds=[],placementSig='',measuredPlacement=ctx.data,placementSampledAt=ctx.sampledAt;
 const pendingMoves=new Map();
 let placementNeedsRender=false;
 const chipEls=new Map();
 let anchorIdx=-1,dragging=false,dragStartIdx=-1,dragAdditive=false,dragBaseSet=new Set();

 function refreshPlacement(pcs){
  if(!dlg.open||original||!targetCtx)return;
  const pc=pcs.find(pc=>(pc.id||'local')===targetCtx.pc);
  if(pc?.residency?.state!=='ready'){
   const unavailable=!pc||pc.online===false||pc.error||pc.residency?.state==='error';
   showSampleStatus(unavailable?'배치 조회 지연 · 마지막으로 받은 위치 표시':'최신 배치 확인 중…');
   return;
  }
  const procs=pc.residency.processes||[];
  const proc=procs.find(p=>p.pid===targetCtx.pid);
  const parts=(proc?.placement?.rows||[]).filter(row=>row.layer===layer&&
   parseGpuIndex(row.device)===gIdx&&placementGroupKey(row)===groupKey);
  if(!parts.some(row=>['gpu_experts','ram_experts','file_experts'].some(key=>Array.isArray(row[key])))){
   showSampleStatus('이 엔진의 레이어 배치 보고 대기 중…');
   return;
  }
  const stats=computePcMemoryStats(pc,procs,pc.residency.host_process);
  stats.fileTotal=placementSum(procs.flatMap(p=>p.placement?.rows||[]),'file_bytes').total;
  syncMemoryPills(stats);
  const sampledAt=proc.placement.sampled_at;
  if(sampledAt!=null&&placementSampledAt!=null&&sampledAt<placementSampledAt)return;
  measuredPlacement=expertLayerData(parts);
  placementSampledAt=sampledAt;
  let diverged=false;
  for(const [id,move] of pendingMoves){
   if(expertTier(measuredPlacement,id)===move.target){
    pendingMoves.delete(id);
   }else if(Date.now()-move.acceptedAt>=12000&&(sampledAt==null||move.previousSample==null||sampledAt>move.previousSample)){
    pendingMoves.delete(id);
    diverged=true;
   }
  }
  showSampleStatus(pendingMoves.size?'이동 응답의 위치 표시 중 · 엔진 배치 확인 대기':
   diverged?'이동 응답과 최근 엔진 배치가 달라 현재 엔진 배치를 표시합니다.':'');
  renderPlacementState();
 }
 function renderPlacementState(){
  if(dragging){placementNeedsRender=true;return;}
  placementNeedsRender=false;
  if(!pendingMoves.size){syncPlacement(measuredPlacement);return;}
  const tiers={
   gpu:measuredPlacement.gpuIds.filter(id=>!pendingMoves.has(id)),
   ram:measuredPlacement.ramIds.filter(id=>!pendingMoves.has(id)),
   file:measuredPlacement.fileIds.filter(id=>!pendingMoves.has(id))
  };
  for(const [id,move] of pendingMoves)tiers[move.target].push(id);
  syncPlacement({...measuredPlacement,gpuIds:tiers.gpu,ramIds:tiers.ram,fileIds:tiers.file});
 }
 function syncPlacement(data){
  const sig=JSON.stringify(data);
  if(sig===placementSig)return;
  placementSig=sig;
  tierById.clear();
  for(const [tier,ids] of [['file',data.fileIds],['ram',data.ramIds],['gpu',data.gpuIds]]){
   for(const id of ids)tierById.set(id,tier);
  }
  for(const id of selSet)if(!tierById.has(id))selSet.delete(id);
  ({recentFreq,perExpertBytes}=data);
  renderGrid();
 }
 function syncSelectionUi(){
  for(const [id,chip]of chipEls.entries())chip.classList.toggle('selected',selSet.has(id));
  const totalSelBytes=Math.round(selSet.size*perExpertBytes);
  selBytesEl.textContent=selSet.size?`선택 ${memoryValue(totalSelBytes)}`:'선택 0 GiB';
  selBytesEl.classList.toggle('has-sel',selSet.size>0);
 }
 function applyRange(a,b,additive,baseSet){
  selSet.clear();
  if(additive)for(const v of baseSet)selSet.add(v);
  const lo=Math.min(a,b),hi=Math.max(a,b);
  for(let i=lo;i<=hi;i++)selSet.add(displayIds[i]);
  syncSelectionUi();
 }
 function orderedIds(){
  const tierRank={gpu:0,ram:1,file:2};
  let rankPos=null;
  if(residencyModalSort==='rank'){
   const order=rankOrder||[];
   if(order.length){rankPos=new Map();order.forEach((id,i)=>{if(!rankPos.has(id))rankPos.set(id,i);});}
  }
  const cmpSub=(a,b)=>{
   if(residencyModalSort==='recent'){
    const fa=recentFreq[a]||0,fb=recentFreq[b]||0;
    if(fa!==fb)return fb-fa;
   }else if(rankPos){
    const pa=rankPos.has(a)?rankPos.get(a):1e9,pb=rankPos.has(b)?rankPos.get(b):1e9;
    if(pa!==pb)return pa-pb;
   }
   return a-b;
  };
  return [...tierById.keys()].sort((a,b)=>{
   if(residencyModalGroupTier){
    const dt=tierRank[tierById.get(a)]-tierRank[tierById.get(b)];
    if(dt!==0)return dt;
   }
   return cmpSub(a,b);
  });
 }
 function renderGrid(){
  const anchor=displayIds[anchorIdx],scrollTop=dlg.scrollTop,gridScroll=gridHost.firstElementChild?.scrollTop||0;
  displayIds=orderedIds();
  anchorIdx=displayIds.indexOf(anchor);
  chipEls.clear();
  const chipGrid=el('div','expert-chip-grid modal-grid');
  chipGrid.addEventListener('selectstart',e=>e.preventDefault());
  displayIds.forEach((id,idx)=>{
   const tier=tierById.get(id);
   const lbl=expertLabel(id);
   const freq=recentFreq[id]||0;
   const chip=el('button',`exp-chip ${tier}${selSet.has(id)?' selected':''}`,lbl);
   chip.type='button';
   chip.dataset.idx=String(idx);
   chip.title=`전문가 ${lbl} (#${id})${freq?` · 최근 ${freq}회 호출`:''} · 현재: ${tier==='gpu'?'VRAM':tier==='ram'?'RAM':'SSD/파일'}`;
   chip.addEventListener('mousedown',e=>{
    if(e.button!==0)return;
    e.preventDefault();
    const ctrl=e.ctrlKey||e.metaKey;
    const shift=e.shiftKey;
    if(shift&&anchorIdx>=0){
     applyRange(anchorIdx,idx,ctrl,new Set(selSet));
     return;
    }
    dragging=true;
    dragStartIdx=idx;
    dragAdditive=ctrl;
    dragBaseSet=new Set(selSet);
    if(ctrl){
     if(selSet.has(id))selSet.delete(id);else selSet.add(id);
     anchorIdx=idx;
     syncSelectionUi();
    }else{
     const onlyThis=selSet.size===1&&selSet.has(id);
     selSet.clear();
     if(!onlyThis)selSet.add(id);
     anchorIdx=idx;
     syncSelectionUi();
    }
   });
   chip.addEventListener('mouseenter',()=>{
    if(!dragging||dragStartIdx<0)return;
    applyRange(dragStartIdx,idx,dragAdditive,dragBaseSet);
   });
   chipEls.set(id,chip);
   chipGrid.append(chip);
  });
  gridHost.replaceChildren(chipGrid);
  chipGrid.scrollTop=gridScroll;
  dlg.scrollTop=scrollTop;
  syncSelectionUi();
 }
 const endDrag=()=>{
  dragging=false;dragStartIdx=-1;
  if(placementNeedsRender)renderPlacementState();
 };
 window.addEventListener('mouseup',endDrag);
 dlg.addEventListener('close',()=>{
  window.removeEventListener('mouseup',endDrag);
  if(activeExpertModal===modal)activeExpertModal=null;
 },{once:true});
 renderPlacementState();
 if(residencyModalSort==='rank')loadRankOrder();

 const footer=el('div','expert-dialog-footer');
 footer.append(sortBar);
 body.append(footer);
 if(!original&&targetCtx){
  const moveStatus=el('p','hint');
  moveStatus.setAttribute('role','status');
  moveStatus.hidden=true;
  const showMoveStatus=(text,error=false)=>{
   moveStatus.hidden=false;
   moveStatus.textContent=text;
   moveStatus.classList.toggle('error',error);
  };
  const runMove=async(target)=>{
   const combined=[...selSet].sort((a,b)=>a-b);
   if(!combined.length){showMoveStatus('이동할 전문가를 먼저 선택하십시오.',true);return;}
   btnGpu.disabled=btnRam.disabled=btnSsd.disabled=true;
   showMoveStatus(`전문가 ${combined.length}개 이동 중…`);
   try{
    const result=await api('/api/residency/move-experts',{pc:targetCtx.pc==='local'?'':targetCtx.pc,pid:targetCtx.pid,layer,experts:combined,target});
    const moved=Array.isArray(result.moved)?result.moved.filter(id=>combined.includes(id)):[];
    if(!moved.length)throw Error('이동 결과를 확인하지 못했습니다.');
    const targetName=target==='gpu'?'VRAM':target==='ram'?'RAM':'SSD';
    for(const id of moved)pendingMoves.set(id,{target,acceptedAt:Date.now(),previousSample:placementSampledAt});
    renderPlacementState();
    showSampleStatus('이동 응답의 위치 표시 중 · 엔진 배치 확인 대기');
    showMoveStatus(`전문가 ${moved.length}개 ${targetName} 이동 완료`);
   }catch(e){showMoveStatus(e.message,true);}
   finally{
    // A batch can move some experts before returning an error.
    btnGpu.disabled=btnRam.disabled=btnSsd.disabled=false;
    await pollMonitor(true,{afterCurrent:true,placementOnly:true});
   }
  };
  const btnGpu=el('button','compact move-btn move-gpu','VRAM에 적재');btnGpu.type='button';btnGpu.onclick=()=>runMove('gpu');
  const btnRam=el('button','compact move-btn move-ram','RAM에 적재');btnRam.type='button';btnRam.onclick=()=>runMove('ram');
  const btnSsd=el('button','compact move-btn move-ssd','SSD에 내리기');btnSsd.type='button';btnSsd.onclick=()=>runMove('file');
  const actions=el('div','buttons expert-dialog-actions');
  actions.append(btnGpu,btnRam,btnSsd);
  footer.append(actions);
  body.append(moveStatus);
 }
 if(!dlg.open)dlg.showModal();
}
if($('expert-dialog-close'))$('expert-dialog-close').onclick=()=>$('expert-move-dialog').close();

function componentKindForRow(row){
 if(!row)return null;
 if(row.kind==='engram')return 'engram';
 if(row.kind==='mtp')return 'draft';
 if(row.kind==='common')return 'common';
 if(row.kind==='layers'&&(row.part==='non_expert'||row.part==='weights'))return 'non_expert';
 return null;
}
function dominantTierForItems(items){
 const gpu=placementSum(items,'gpu_bytes').total||0;
 const ram=placementSum(items,'ram').total||0;
 if(gpu>0&&ram===0)return 'gpu';
 if(ram>0&&gpu===0)return 'ram';
 if(gpu>ram)return 'gpu';
 if(ram>gpu)return 'ram';
 return '';
}
function componentMoveControls(component,layer,items,targetCtx){
 const bar=el('span','comp-move-bar');
 const cur=dominantTierForItems(items);
 const status=el('span','comp-move-status');
 const btns=[];
 const run=async(target,label)=>{
  btns.forEach(b=>b.disabled=true);
  status.className='comp-move-status';
  status.textContent=`${label} 이동 중…`;
  try{
   const body={pc:targetCtx.pc==='local'?'':targetCtx.pc,pid:targetCtx.pid,component,target};
   if(layer!==null&&layer!==undefined)body.layer=layer;
   const res=await api('/api/residency/move-component',body);
   status.textContent=res.reload_pending?'저장됨 (다음 로드 시 적용)':`${label} 적용됨`;
   await pollMonitor(true,{afterCurrent:true,placementOnly:true});
  }catch(e){
   status.className='comp-move-status error';
   status.textContent=e.message||'변경 실패';
  }finally{
   btns.forEach(b=>b.disabled=false);
  }
 };
 for(const [target,label,cls]of [['gpu','VRAM','gpu'],['ram','RAM','ram'],['auto','자동','auto']]){
  const btn=el('button',`comp-move-btn ${cls}${cur===target?' active':''}`,label);
  btn.type='button';
  btn.title=target==='auto'?'수동 배치 해제를 적용하고 기본 자동 배치로 되돌립니다 (모델 재로드)':`이 항목을 ${label}에 배치하고 모델을 다시 로드합니다`;
  btn.onclick=e=>{e.stopPropagation();run(target,label);};
  btns.push(btn);
  bar.append(btn);
 }
 bar.append(status);
 return bar;
}

function pickExpertsForVramTarget(data,desiredGpu){
 const gpuIds=data.gpuIds||[],ramIds=data.ramIds||[],fileIds=data.fileIds||[],freq=data.recentFreq||[];
 const cur=gpuIds.length,total=cur+ramIds.length+fileIds.length;
 const targetCount=Math.max(0,Math.min(total,Math.round(desiredGpu)));
 if(targetCount===cur)return null;
 if(targetCount>cur){
  const delta=targetCount-cur;
  const byHot=(a,b)=>((freq[b]||0)-(freq[a]||0))||(a-b);
  const candidates=[...[...ramIds].sort(byHot),...[...fileIds].sort(byHot)];
  const experts=candidates.slice(0,delta);
  return experts.length?{target:'gpu',experts}:null;
 }
 const delta=cur-targetCount;
 const byCold=(a,b)=>((freq[a]||0)-(freq[b]||0))||(b-a);
 const experts=[...gpuIds].sort(byCold).slice(0,delta);
 return experts.length?{target:'ram',experts}:null;
}

function attachSliderDragGuard(slider){
 let holding=false;
 const endHold=()=>{if(holding){holding=false;expertSliderBusy=Math.max(0,expertSliderBusy-1);}};
 slider.addEventListener('pointerdown',e=>{e.stopPropagation();if(!holding){holding=true;expertSliderBusy++;}});
 slider.addEventListener('pointerup',endHold);
 slider.addEventListener('pointercancel',endHold);
 slider.addEventListener('blur',endHold);
 slider.addEventListener('click',e=>e.stopPropagation());
}

function expertLayerSliderControl(layer,data,targetCtx){
 const cur=(data.gpuIds||[]).length;
 const total=cur+(data.ramIds||[]).length+(data.fileIds||[]).length;
 if(total<=0||!targetCtx)return null;
 const bar=el('span','exp-slider-bar');
 bar.addEventListener('click',e=>e.stopPropagation());
 const slider=el('input','exp-slider');
 slider.type='range';slider.min='0';slider.max=String(total);slider.step='1';slider.value=String(cur);
 slider.title=`드래그하여 레이어 ${layer}의 VRAM 상주 전문가 개수 조정 (올리면 호출 빈도 높은 순으로 VRAM 적재, 내리면 낮은 순으로 RAM 이동)`;
 const val=el('span','exp-slider-val',`VRAM ${cur}/${total}`);
 const status=el('span','exp-slider-status');
 attachSliderDragGuard(slider);
 slider.addEventListener('input',()=>{
  const v=Number(slider.value);
  val.textContent=`VRAM ${v}/${total}`;
 });
 slider.addEventListener('change',async()=>{
  const desired=Number(slider.value);
  const plan=pickExpertsForVramTarget(data,desired);
  if(!plan){val.textContent=`VRAM ${cur}/${total}`;return;}
  slider.disabled=true;expertSliderBusy++;
  status.className='exp-slider-status';
  status.textContent=`${plan.experts.length}개 ${plan.target==='gpu'?'VRAM':'RAM'} 이동 중…`;
  try{
   await api('/api/residency/move-experts',{pc:targetCtx.pc==='local'?'':targetCtx.pc,pid:targetCtx.pid,layer,experts:plan.experts,target:plan.target});
   status.textContent='적용됨';
  }catch(e){
   slider.value=String(cur);val.textContent=`VRAM ${cur}/${total}`;
   status.className='exp-slider-status error';
   status.textContent=e.message||'이동 실패';
  }finally{
   slider.disabled=false;
   expertSliderBusy=Math.max(0,expertSliderBusy-1);
  }
  await pollMonitor(true,{afterCurrent:true,placementOnly:true});
 });
 bar.append(slider,val,status);
 return bar;
}

function expertGroupSliderControl(items,targetCtx){
 if(!targetCtx)return null;
 const byLayer=new Map();
 for(const row of items){
  if(row.layer<0)continue;
  if(!byLayer.has(row.layer))byLayer.set(row.layer,[]);
  byLayer.get(row.layer).push(row);
 }
 const layers=[];
 let curAll=0,totalAll=0;
 for(const [layer,parts]of [...byLayer.entries()].sort((a,b)=>a[0]-b[0])){
  const hasExp=['gpu_experts','ram_experts','file_experts'].some(k=>parts.some(x=>Array.isArray(x[k])));
  if(!hasExp)continue;
  const data=expertLayerData(parts);
  const cur=data.gpuIds.length,tot=cur+data.ramIds.length+data.fileIds.length;
  if(tot<=0)continue;
  layers.push({layer,data,cur,tot});
  curAll+=cur;totalAll+=tot;
 }
 if(!layers.length||totalAll<=0)return null;
 const fmt=(v)=>`VRAM ${v}/${totalAll} (${Math.round(v*100/totalAll)}%)`;
 const bar=el('span','exp-slider-bar group-slider');
 bar.addEventListener('click',e=>e.stopPropagation());
 const slider=el('input','exp-slider group');
 slider.type='range';slider.min='0';slider.max=String(totalAll);slider.step='1';slider.value=String(curAll);
 slider.title='드래그하여 전체 레이어의 VRAM 전문가 총개수를 일괄 조정 (비율 배분)';
 const val=el('span','exp-slider-val',fmt(curAll));
 const status=el('span','exp-slider-status');
 attachSliderDragGuard(slider);
 slider.addEventListener('input',()=>{
  val.textContent=fmt(Number(slider.value));
 });
 slider.addEventListener('change',async()=>{
  const desiredAll=Math.max(0,Math.min(totalAll,Math.round(Number(slider.value))));
  if(desiredAll===curAll){val.textContent=fmt(curAll);return;}
  const ratio=desiredAll/totalAll;
  const alloc=layers.map(l=>{
   const exact=l.tot*ratio;
   const base=Math.floor(exact);
   return {l,target:base,frac:exact-base};
  });
  let rem=desiredAll-alloc.reduce((s,a)=>s+a.target,0);
  alloc.sort((a,b)=>b.frac-a.frac);
  for(const a of alloc){if(rem<=0)break;if(a.target<a.l.tot){a.target++;rem--;}}
  alloc.sort((a,b)=>a.l.layer-b.l.layer);
  const jobs=[];
  for(const a of alloc){
   const plan=pickExpertsForVramTarget(a.l.data,a.target);
   if(plan)jobs.push({layer:a.l.layer,plan});
  }
  if(!jobs.length)return;
  slider.disabled=true;expertSliderBusy++;
  status.className='exp-slider-status';
  status.textContent=`레이어 ${jobs.length}개 이동 중…`;
  try{
   const res=await api('/api/residency/move-experts',{
    pc:targetCtx.pc==='local'?'':targetCtx.pc,pid:targetCtx.pid,
    jobs:jobs.map(({layer,plan})=>({layer,experts:plan.experts,target:plan.target}))
   });
   if(res.completed?.length!==jobs.length)throw Error('일괄 이동 응답이 불완전합니다. 양쪽 연결 관리자 버전을 확인하십시오.');
   status.textContent=`전체 적용됨 (${jobs.length}레이어)`;
  }catch(e){
   status.className='exp-slider-status error';
   status.textContent=e.message||'일괄 이동 실패';
   notice(status.textContent,true);
  }finally{
   slider.disabled=false;
   expertSliderBusy=Math.max(0,expertSliderBusy-1);
  }
  await pollMonitor(true,{afterCurrent:true,placementOnly:true});
 });
 bar.append(slider,val,status);
 return bar;
}

function placementTable(rows,original=false,procKey='',recon=null,targetCtx=null,pc=null,pcStats=null){
 const wrap=el('div','residency-scroll'),table=el('table','residency-table placement-table'),thead=el('thead'),hr=el('tr');
 wrap.dataset.scrollKey=`${procKey}:${original?'orig':'live'}:table`;
 for(const text of ['항목 / 레이어','VRAM','RAM (물리)','SSD / 파일'])hr.append(el('th','',text));thead.append(hr);table.append(thead);
 const body=el('tbody'),groups=new Map(),layerFilter=parseLayerQuery(residencyLayerQuery);
 // Prevent RAM double-counting in overhead row even against older server snapshots
 const nonOverheadRam=rows.filter(r=>r.kind!=='overhead').reduce((a,r)=>a+(Number.isFinite(r.ram_bytes)?r.ram_bytes:(Number.isFinite(r.ram_allocated_bytes)?r.ram_allocated_bytes:0)),0);
 const normRows=rows.map(r=>{
  if(r.kind!=='overhead'||r.part==='gpu_shared_spill'||!recon||!Number.isFinite(recon.os_ram_bytes))return r;
  const fixedRam=Math.max(0,recon.os_ram_bytes-nonOverheadRam);
  return {...r,ram_bytes:fixedRam,ram_allocated_bytes:fixedRam};
 }).filter(r=>r.kind!=='overhead'||(r.gpu_bytes||0)>0||(r.ram_bytes||0)>0);
 for(const row of normRows){const key=placementGroupKey(row);if(!groups.has(key))groups.set(key,[]);groups.get(key).push(row);}
 const cells=(tr,items)=>{
  const gpu=residencyCell(tr,original?'—':placementNumber(items,'gpu_bytes'),'memory-number');
  const ram=residencyCell(tr,original?'—':placementNumber(items,'ram'),'memory-number');
  const disk=residencyCell(tr,placementNumber(items,'file_bytes')+(original?' 원본':''),'memory-number');
  gpu.title='실제 가중치·캐시 텐서 또는 엔진 소유 버퍼의 바이트.';
  ram.title=items.every(r=>Number.isFinite(r.ram_bytes))?'OS에서 확인한 실제 물리 RAM 상주 바이트':'엔진이 RAM에 할당/매핑한 크기 (물리 RAM 상주와 다를 수 있음)';
  disk.title=original?'보존된 원본 파일입니다. VRAM·RAM과 중복될 수 있으며 오프로드 용량 합계에 더하지 않습니다.':'RAM에 상주하지 않는 파일 매핑 또는 직접 파일 읽기 대상입니다.';
 };
 for(const [groupKey,items]of groups.entries()){
  const isOverhead=items[0].kind==='overhead';
  // Group this item's rows by GPU index: GPU 0 (RTX 5090), GPU 1 (RX 9070 XT), or CPU / 공통 (-1)
  const gpuBuckets=new Map();
  for(const row of items){
   const gIdx=parseGpuIndex(row.device);
   if(!gpuBuckets.has(gIdx))gpuBuckets.set(gIdx,[]);
   gpuBuckets.get(gIdx).push(row);
  }
  const sortedGpuKeys=[...gpuBuckets.keys()].sort((a,b)=>(a<0?9999:a)-(b<0?9999:b));
  const totalLayers=new Set(items.filter(r=>r.layer>=0).map(r=>r.layer)).size;
  const expandable=totalLayers>1||sortedGpuKeys.length>1;
  const foldKey=`${procKey}:${original?'orig':'live'}:layers:${groupKey}`;
  const hasFilterMatch=!layerFilter||items.some(r=>r.layer>=0&&layerFilter(r.layer));
  const isOpen=expandable&&(residencyOpenFolds.has(foldKey)||(!!layerFilter&&hasFilterMatch&&totalLayers>1));

  const rowCls='placement-group-row'+(isOverhead?' overhead-row':'')+(expandable?' expandable':'')+(isOpen?' open':'');
  const tr=el('tr',rowCls),label=residencyCell(tr,'');
  if(expandable){
   tr.dataset.foldKey=foldKey;
   tr.dataset.expanded=String(isOpen);
   tr.title='클릭하여 펼치기 / 접기';
   tr.onclick=()=>{
    if(residencyOpenFolds.has(foldKey))residencyOpenFolds.delete(foldKey);
    else residencyOpenFolds.add(foldKey);
    renderResidency(residencyPcs,{force:true});
   };
  }
  const titleMain=el('div','placement-item-main');
  const titleLine=el('div','placement-item-title');
  if(expandable)titleLine.append(el('span','item-caret',isOpen?'▾':'▸'));
  titleLine.append(el('strong','',placementTitle(items)));
  if(!original&&items[0].kind==='kv'){
   const format=el('span','kv-inline-format',`(${kvStorageLabel(items[0])})`);
   format.title='엔진이 보고한 형식을 우선하며, 없으면 실제 실행 명령에서 확인한 형식을 표시합니다.';
   titleLine.append(format);
  }
  if(!original&&targetCtx){
   const comp=componentKindForRow(items[0]);
   if(comp)titleLine.append(componentMoveControls(comp,comp==='non_expert'?-1:null,items,targetCtx));
   else if(items[0].kind==='layers'&&items[0].part==='experts'){
    const grpSlider=expertGroupSliderControl(items,targetCtx);
    if(grpSlider)titleLine.append(grpSlider);
   }
  }
  titleMain.append(titleLine);
  if(items[0].part==='expert_cache_free'){
   titleMain.append(el('small','hint','엔진이 미리 확보한 전문가 GPU 캐시 풀 중 아직 비어 있는 슬롯'));
  }else if(items[0].part==='gpu_shared_spill'){
   titleMain.append(el('small','hint','전용 VRAM 상한을 넘어 Windows가 시스템 RAM(공유 GPU)으로 페이징한 용량'));
  }
  const paths=[...new Set(items.map(r=>r.path).filter(Boolean))];
  if(paths.length){const path=el('small','hint',paths.map(fileName).join(', '));path.title=paths.join('\n');titleMain.append(path);}
  label.append(titleMain);
  cells(tr,items);body.append(tr);

  if(expandable&&isOpen){
   const more=el('tr','placement-layers-row'),cell=el('td');cell.colSpan=4;
   const scroller=el('div','placement-layer-scroll');scroller.dataset.scrollKey=foldKey;
   let renderedAny=false;
   for(const gIdx of sortedGpuKeys){
    const gItems=gpuBuckets.get(gIdx);
    const grouped=new Map();
    for(const row of gItems){if(row.layer<0)continue;if(!grouped.has(row.layer))grouped.set(row.layer,[]);grouped.get(row.layer).push(row);}
    const entries=[...grouped.entries()].sort((a,b)=>a[0]-b[0]);
    const filtered=layerFilter&&entries.length?entries.filter(([layer])=>layerFilter(layer)):entries;
    if(layerFilter&&entries.length&&!filtered.length)continue;
    renderedAny=true;
    const gKey=`${procKey}:${groupKey}:gpu:${gIdx}`;
    const gNode=el('details','residency-gpu-node');
    gNode.dataset.gpuKey=gKey;
    gNode.open=!residencyCollapsedGpus.has(gKey);
    gNode.addEventListener('toggle',()=>{if(gNode.open)residencyCollapsedGpus.delete(gKey);else residencyCollapsedGpus.add(gKey);});
    const gSum=el('summary','residency-gpu-summary');
    const gLabel=gpuBucketLabel(gIdx,pc);
    gSum.append(el('span','gpu-tree-branch','└'),el('span','pc-chevron','▾'),el('strong','',gLabel));
    const gMetaBits=[];
    const gGpu=placementSum(gItems,'gpu_bytes'),gRam=placementSum(gItems,'ram'),gFile=placementSum(gItems,'file_bytes');
    if(!original&&gGpu.known&&gGpu.total>0)gMetaBits.push(`VRAM ${memoryValue(gGpu.total)}`);
    if(!original&&gRam.known&&gRam.total>0)gMetaBits.push(`RAM ${memoryValue(gRam.total)}`);
    if(gFile.known&&gFile.total>0)gMetaBits.push(`SSD ${memoryValue(gFile.total)}`);
    if(gMetaBits.length)gSum.append(el('span','gpu-node-meta',gMetaBits.join(' · ')));
    gNode.append(gSum);

    if(filtered.length){
     const gBody=el('div','residency-gpu-body');
     const sub=el('table','placement-layer-table');
     const subBody=el('tbody');
     for(const [layer,parts]of filtered){
      const experts=['gpu_experts','ram_experts','file_experts'];
      const hasExperts=experts.some(key=>parts.some(x=>Array.isArray(x[key])));
      const layerKey=`${procKey}:${groupKey}:g${gIdx}:${layer}`;
      const line=el('tr',hasExperts?'layer-row clickable':'layer-row');
      const name=residencyCell(line,'');
      const headLine=el('div','layer-row-head');
      headLine.append(el('span','layer-name',`레이어 ${layer}`));
      if(hasExperts){
       const data=expertLayerData(parts);
       const {gpuIds,ramIds,fileIds}=data;
       if(!original&&targetCtx){
        const layerSlider=expertLayerSliderControl(layer,data,targetCtx);
        if(layerSlider)headLine.append(layerSlider);
       }
       const summaryPills=el('span','layer-exp-summary');
       if(gpuIds.length)summaryPills.append(el('span','expert-pill gpu',`VRAM ${gpuIds.length}`));
       if(ramIds.length)summaryPills.append(el('span','expert-pill ram',`RAM ${ramIds.length}`));
       if(fileIds.length)summaryPills.append(el('span','expert-pill file',`파일 ${fileIds.length}`));
       headLine.append(summaryPills);
       line.title='클릭하여 이 레이어의 전문가 목록 및 저장 위치 변경 팝업 열기';
       line.onclick=()=>{
        openExpertModal({
         pcName:pc?(pc.name+(pc.id?'':' (이 PC)')):'',
         gpuLabel:gLabel,layer,targetCtx,original,layerKey,groupKey,gIdx,pcStats,data,sampledAt:targetCtx?.sampledAt
        });
       };
      }else if(!original&&targetCtx&&componentKindForRow(parts[0])==='non_expert'){
       headLine.append(componentMoveControls('non_expert',layer,parts,targetCtx));
      }
      if(!hasExperts){
       const gW=[...new Set(parts.flatMap(x=>x.gpu_weights||[]))].sort((a,b)=>a-b);
       const rW=[...new Set(parts.flatMap(x=>x.ram_weights||[]))].sort((a,b)=>a-b);
       const fW=[...new Set(parts.flatMap(x=>x.file_weights||[]))].sort((a,b)=>a-b);
       const wNames=parts.find(x=>Array.isArray(x.weight_names))?.weight_names||[];
       if(gW.length||rW.length||fW.length){
        const summaryPills=el('span','layer-exp-summary');
        const wTitle=ids=>ids.map(id=>wNames[id]?`${expertLabel(id)}: ${wNames[id]}`:expertLabel(id)).join(', ');
        if(gW.length){const p=el('span','expert-pill gpu',`VRAM ${gW.length} (${expertRangeLabel(gW)})`);p.title=wTitle(gW);summaryPills.append(p);}
        if(rW.length){const p=el('span','expert-pill ram',`RAM ${rW.length} (${expertRangeLabel(rW)})`);p.title=wTitle(rW);summaryPills.append(p);}
        if(fW.length){const p=el('span','expert-pill file',`파일 ${fW.length} (${expertRangeLabel(fW)})`);p.title=wTitle(fW);summaryPills.append(p);}
        headLine.append(summaryPills);
       }
      }
      name.append(headLine);
      cells(line,parts);
      subBody.append(line);
     }
     sub.append(subBody);gBody.append(sub);gNode.append(gBody);
    }
    scroller.append(gNode);
   }
   if(!renderedAny)cell.append(el('p','hint placement-empty-filter','필터 조건에 맞는 레이어가 없습니다.'));
   else cell.append(scroller);
   more.append(cell);body.append(more);
  }
 }
 table.append(body);
 if(!original&&recon&&residencyFilter==='all'){
  const tfoot=el('tfoot'),fr=el('tr','placement-total-row');
  const fl=residencyCell(fr,'');
  fl.append(el('strong','','프로세스 합계 (OS 실측 기준)'));
  residencyCell(fr,Number.isFinite(recon.os_gpu_bytes)?memoryValue(recon.os_gpu_bytes):placementNumber(rows,'gpu_bytes'),'memory-number');
  residencyCell(fr,Number.isFinite(recon.os_ram_bytes)?memoryValue(recon.os_ram_bytes):placementNumber(rows,'ram'),'memory-number');
  const fSum=placementSum(rows,'file_bytes');
  residencyCell(fr,fSum.known?memoryValue(fSum.total):'—','memory-number');
  tfoot.append(fr);table.append(tfoot);
 }
 wrap.append(table);return wrap;
}
function renderPlacement(group,p,procKey='',pcKey='',pc=null,pcStats=null){
 const value=p.placement;if(!value)return false;
 const allRows=placementKvRows(value.rows||[],p.components);
 const rows=allRows.filter(placementSelected),files=(value.backing_files||[]).filter(placementSelected);
 if(rows.length)group.append(placementTable(rows,false,procKey,value.reconciliation||null,{pc:pcKey,pid:p.pid,sampledAt:value.sampled_at},pc,pcStats));
 else group.append(el('p','hint','현재 엔진의 레이어별 배치 보고 대기'));
 if(files.length){const original=el('details','placement-original');bindFoldState(original,`${procKey}:original`);original.append(el('summary','',`SSD에 보존된 원본 파일 · ${files.length}개`));original.append(placementTable(files,true,procKey,null,{pc:pcKey,pid:p.pid},pc,pcStats));group.append(original);}
 return true;
}
function residencySignature(pcs){
 const norm=x=>JSON.stringify(x,(k,v)=>k==='sampled_at'?0:v);
 return norm({filter:residencyFilter,query:residencyLayerQuery,pcs:(pcs||[]).map(pc=>({id:pc.id||'',name:pc.name||'',online:pc.online,error:pc.error||'',stale:pc.residencyStale,residency:pc.residency||null}))});
}
function updateResidencyTimestamps(pcs){
 let newest=0;
 for(const pc of pcs||[]){
  if(pc.residency?.sampled_at)newest=Math.max(newest,pc.residency.sampled_at);
 }
 const base=newest?new Date(newest*1000).toLocaleTimeString()+' 측정':'';
 $('residency-time').textContent=residencyPaused?(base?`${base} · 일시정지됨`:'일시정지됨'):base;
}
function updateResidencyChildren(host, next){
 const before=[...host.childNodes],after=[...next.childNodes];
 for(let i=0;i<after.length;i++){
  const current=before[i],fresh=after[i];
  if(!current){host.append(fresh);continue;}
  if(current.nodeName!==fresh.nodeName||
   (current.nodeType===Node.ELEMENT_NODE&&['pcKey','foldKey','gpuKey','scrollKey'].some(key=>current.dataset[key]!==fresh.dataset[key]))){
   current.replaceWith(fresh);continue;
  }
  if(current.nodeType===Node.TEXT_NODE){
   if(current.data!==fresh.data)current.data=fresh.data;
   continue;
  }
  for(const name of current.getAttributeNames())if(!fresh.hasAttribute(name))current.removeAttribute(name);
  for(const [name,value] of Array.from(fresh.attributes,attr=>[attr.name,attr.value])){
   if(current.getAttribute(name)!==value)current.setAttribute(name,value);
  }
  // Layer actions must capture the latest expert IDs even when their row stays mounted.
  current.onclick=fresh.onclick;
  updateResidencyChildren(current,fresh);
 }
 for(const child of before.slice(after.length))child.remove();
}
function renderResidency(pcs,{force=false}={}){
 const previous=new Map(residencyPcs.map(pc=>[pc.id||'',pc]));
 residencyPcs=(pcs||[]).map(pc=>{
  const prior=previous.get(pc.id||'');
  if(pc.residency?.state==='ready'||prior?.residency?.state!=='ready')return pc;
  return {...pc,memory:pc.memory||prior.memory,residency:prior.residency,residencyStale:true};
 });
 const host=$('residency-pcs');
 const sig=residencySignature(residencyPcs);
 if(!force&&(expertSliderBusy>0||sig===lastResidencySig)&&host.childElementCount>0){
  updateResidencyTimestamps(residencyPcs);
  return;
 }
 const sx=window.scrollX,sy=window.scrollY;
 for(const d of host.querySelectorAll('details[data-fold-key]')){
  if(d.open)residencyOpenFolds.add(d.dataset.foldKey);else residencyOpenFolds.delete(d.dataset.foldKey);
 }
 for(const d of host.querySelectorAll('details.residency-pc[data-pc-key]')){
  if(d.open)residencyCollapsedPcs.delete(d.dataset.pcKey);else residencyCollapsedPcs.add(d.dataset.pcKey);
 }
 for(const d of host.querySelectorAll('details.residency-gpu-node[data-gpu-key]')){
  if(d.open)residencyCollapsedGpus.delete(d.dataset.gpuKey);else residencyCollapsedGpus.add(d.dataset.gpuKey);
 }
 for(const sc of host.querySelectorAll('[data-scroll-key]')){
  residencyScrollTops.set(sc.dataset.scrollKey,{top:sc.scrollTop,left:sc.scrollLeft});
 }
 const frag=document.createDocumentFragment();
 for(const pc of residencyPcs){
  const pcKey=pc.id||'local';
  const panel=el('details','residency-pc');
  panel.dataset.pcKey=pcKey;
  panel.open=!residencyCollapsedPcs.has(pcKey);
  panel.addEventListener('toggle',()=>{
   if(panel.open)residencyCollapsedPcs.delete(pcKey);else residencyCollapsedPcs.add(pcKey);
  });
  const summary=el('summary','residency-pc-summary');
  const titleWrap=el('div','residency-pc-title');
  const isBad=pc.online===false||!!pc.error||pc.residency?.state==='error';
  titleWrap.append(el('span','pc-chevron','▾'),el('span','dot'+(isBad?' bad':' on')),el('h3','',pc.name+(pc.id?'':' (이 PC)')));
  summary.append(titleWrap);
  const pcMeta=el('div','residency-pc-meta');
  summary.append(pcMeta);
  panel.append(summary);
  const bodyWrap=el('div','residency-pc-body');
  panel.append(bodyWrap);
  const r=pc.residency;
  if(pc.residencyStale)pcMeta.append(el('span','meta-pill bad','조회 지연 · 마지막 배치'));
  else if(pc.online===false||pc.error){bodyWrap.append(el('p','error',pc.error||'연결 끊김'));frag.append(panel);continue;}
  if(!r||r.schema!=='illama.residency.v1'){bodyWrap.append(el('p','hint','상세 적재 조회 업데이트 대기'));frag.append(panel);continue;}
  if(r.state==='error'){bodyWrap.append(el('p','error',r.error||'적재 현황 조회 실패'));frag.append(panel);continue;}
  if(r.state==='collecting'){bodyWrap.append(el('p','hint','적재 현황 수집 중…'));frag.append(panel);continue;}
  const procs=r.processes||[];
  const hostProc=r.host_process||null;
  const stats=computePcMemoryStats(pc,procs,hostProc);
  if(procs.length)pcMeta.append(el('span','meta-pill',`엔진 ${procs.length}개`));
  const vPill=stats.totalVramCap>0?`VRAM ${memoryValue(stats.vUsedNow)} / ${memoryValue(stats.totalVramCap)}`:`VRAM ${memoryValue(stats.vUsedNow)}`;
  const rPill=stats.totalRamCap>0?`RAM ${memoryValue(stats.rUsedNow)} / ${memoryValue(stats.totalRamCap)}`:`RAM ${memoryValue(stats.rUsedNow)}`;
  pcMeta.append(el('span','meta-pill gpu',vPill),el('span','meta-pill ram',rPill));
  const age=r.sampled_at?Date.now()/1000-r.sampled_at:Infinity;
  if(age>30)pcMeta.append(el('span','meta-pill bad','갱신 지연'));
  // 1-row VRAM / RAM / SSD selector cards + single detail bar for the active tier (VRAM or RAM)
  const allPcRows=procs.flatMap(p=>placementKvRows(p.placement?.rows||[],p.components));
  stats.fileTotal=placementSum(allPcRows,'file_bytes').total;
  const mergedTierLayers={};
  for(const f of ['gpu_bytes','ram_allocated_bytes','file_bytes']){
   mergedTierLayers[f]=procs.flatMap(p=>p.placement?.tier_layers?.[f]||[]);
  }
  bodyWrap.append(buildTierStrip(pcKey,allPcRows,mergedTierLayers,stats));
  const activeTier=residencySelectedTier.get(pcKey)||'vram';
  const barBox=el('div','pc-stack-overview');
  if(activeTier==='ram'){
   barBox.append(makeStackMeter('RAM 점유 상세 (물리)',stats.rUsedNow,stats.rSegs,stats.totalRamCap));
  }else{
   barBox.append(makeStackMeter('VRAM 점유 상세',stats.vUsedNow,stats.vSegs,stats.totalVramCap));
  }
  bodyWrap.append(barBox);
  if(!procs.length)bodyWrap.append(el('p','hint','적재된 추론 엔진 없음'));
  for(const p of procs){
   const items=(p.components||[]).filter(c=>residencyFilter==='all'||c.kind===residencyFilter);
   if(!items.length)continue;
   const procKey=`${pcKey}:${p.pid??p.name??'proc'}`;
   const group=el('div','residency-process');
   const title=el('div','residency-process-head');title.append(el('strong','',p.name||'추론 엔진'),el('span','hint',`PID ${p.pid}`));
   const totals=el('div','residency-total');totals.title='OS 실측 프로세스 전체 점유량입니다. 아래 표 합계와 일치합니다.';
   totals.append(el('span','total-chip gpu',`VRAM ${memoryValue(p.gpu_bytes)}`),el('span','total-chip ram',`RAM 상주 ${memoryValue(p.ram_bytes)}`));
   title.append(totals);
   group.append(title);
   if(p.measurement_error)group.append(el('small','error residency-proc-err',p.measurement_error));
   if(renderPlacement(group,p,procKey,pcKey,pc,stats)){bodyWrap.append(group);continue;}
   const wrap=el('div','residency-scroll'),table=el('table','residency-table'),thead=el('thead'),hr=el('tr');
   for(const text of ['항목 / 파일','실행 위치','VRAM','RAM'])hr.append(el('th','',text));
   thead.append(hr);table.append(thead);const body=el('tbody');
   for(const c of items){
    const row=el('tr');const label=residencyCell(row,'');label.append(el('strong','',c.name||componentKinds[c.kind]||c.kind));
    const file=fileName(c.path)||c.model;
    if(file){const small=el('small','',file);small.title=c.path||c.model;label.append(small);}
    if(c.context){const bits=`${c.context} tokens${c.cache_k?' · K '+c.cache_k:''}${c.cache_v?' / V '+c.cache_v:''}`;label.append(el('small','hint',bits));}
    const location=c.actual_locations?.length?c.actual_locations.join(' / '):c.requested_location?c.requested_location.toUpperCase().replace('CUDA','GPU')+' 설정':'엔진 보고 기준';
    residencyCell(row,location,'hint');
    const gpuText=Number.isFinite(c.gpu_tensor_bytes)?memoryValue(c.gpu_tensor_bytes)+' 텐서':Number.isFinite(c.gpu_bytes)?memoryValue(c.gpu_bytes)+' 할당':c.shared_body||c.shared_mapping?'본체와 공유':'미측정';
    const gpu=residencyCell(row,gpuText,'memory-number');
    if(Number.isFinite(c.capacity_gpu_bytes))gpu.append(el('small','hint','예산 '+memoryValue(c.capacity_gpu_bytes)));
    gpu.title=Number.isFinite(c.gpu_tensor_bytes)?'실제 GPU 버퍼에 연결된 고유 가중치 텐서 바이트.':c.allocation_source==='engine-allocator'?'성공한 모델 적재 직후 엔진 할당기의 실제 버퍼 크기':c.allocation_source==='engine-allocation-log'?'현재 엔진 로그의 할당량':'항목별 계측값이 없으면 미측정';
    let ram='미측정';
    if(c.shared_body||c.shared_mapping)ram='본체와 공유';
    else if(Number.isFinite(c.ram_bytes))ram=memoryValue(c.ram_bytes)+' 상주';
    else if(Number.isFinite(c.ram_allocated_bytes))ram=memoryValue(c.ram_allocated_bytes)+' 할당';
    else if(Number.isFinite(c.host_tensor_bytes))ram=memoryValue(c.host_tensor_bytes)+' 텐서';
    residencyCell(row,ram,'memory-number');body.append(row);
   }
   table.append(body);wrap.append(table);group.append(wrap);
   const extras=(p.allocations||[]).filter(x=>['weights','compute'].includes(x.kind)&&x.bytes>0);
   if(['all','layers'].includes(residencyFilter)&&extras.length){
    const details=el('details','residency-allocations');bindFoldState(details,`${procKey}:allocations`);details.append(el('summary','',`엔진 공통 버퍼 · ${extras.length}개`));
    for(const x of extras)details.append(el('div','hint',`${x.kind==='weights'?'가중치':'계산'} · ${x.device} · ${memoryValue(x.bytes)} 할당`));
    group.append(details);
   }
   bodyWrap.append(group);
  }
  if(hostProc&&(residencyFilter==='all'||residencyFilter==='mmproj')){
   const cacheSum=(r.caches||[]).reduce((a,c)=>a+(c.ram_allocated_bytes||0),0);
   const hBar=el('div','residency-host-strip');
   hBar.append(el('strong','',hostProc.name||'illama 서버 · 작업기'),el('span','hint',`PID ${hostProc.pid}`),
    el('span','host-strip-mem',`RAM 상주 ${memoryValue(hostProc.ram_bytes)}${cacheSum?` (이미지 캐시 ${memoryValue(cacheSum)} 포함)`:''}${hostProc.gpu_bytes?` · VRAM ${memoryValue(hostProc.gpu_bytes)}`:''}`));
   bodyWrap.append(hBar);
  }else if(residencyFilter==='all'||residencyFilter==='mmproj'){
   for(const cache of r.caches||[])bodyWrap.append(el('p','hint',`${cache.name} · RAM ${memoryValue(cache.ram_allocated_bytes)} 할당`));
  }
  if(procs.length&&!bodyWrap.querySelector('.residency-process'))bodyWrap.append(el('p','hint','해당 항목을 사용하는 엔진 없음'));
  frag.append(panel);
 }
 updateResidencyChildren(host,frag);
 lastResidencySig=sig;
 for(const sc of host.querySelectorAll('[data-scroll-key]')){
  const saved=residencyScrollTops.get(sc.dataset.scrollKey);
  if(saved){sc.scrollTop=saved.top;sc.scrollLeft=saved.left;}
 }
 updateResidencyTimestamps(residencyPcs);
 syncResidencyToggleAll();
 if(window.scrollX!==sx||window.scrollY!==sy)window.scrollTo(sx,sy);
}
for(const b of document.querySelectorAll('[data-residency]'))b.onclick=()=>{
 residencyFilter=b.dataset.residency;
 for(const tab of document.querySelectorAll('[data-residency]'))tab.setAttribute('aria-selected',String(tab===b));
 syncResidencyLiveTab();
 if(residencyFilter!=='experts-live')renderResidency(residencyPcs,{force:true});
};
if($('residency-pause'))$('residency-pause').onclick=()=>{
 residencyPaused=!residencyPaused;
 const btn=$('residency-pause');
 btn.setAttribute('aria-pressed',String(residencyPaused));
 btn.classList.toggle('paused',residencyPaused);
 btn.textContent=residencyPaused?'모니터링 켜기':'모니터링 끄기';
 expertLive.scopeVersion++;
 expertLive.prevFreq.clear();
 expertLive.heat.clear();
 expertLive.lastDelta.clear();
 expertLive.lastSampleMs=0;
 expertLive.lookupsPerSec=0;
 expertLive.isLive=false;
 if(residencyPaused)stopExpertLiveLoop();
 updateResidencyTimestamps(residencyPcs);
 syncResidencyLiveTab();
 if(!residencyPaused)pollMonitor(true);
};
if($('residency-refresh'))$('residency-refresh').onclick=()=>{
 if(residencyFilter==='experts-live')pollExpertActivity(true);
 pollMonitor(true);
};

// ---- Real-time MoE expert activation layer-strip heatmap
const expertLive={
 pcId:'local',
 selectedPc:null,
 distributed:null,
 scopeVersion:0,
 layerFilter:'all',
 sortMode:'freq',
 showBars:true,
 showLine:true,
 distZoomStart:0,
 distZoomEnd:1,
 distDragging:false,
 distDragX:0,
 distDragStart0:0,
 distDragEnd0:1,
 rankOrders:new Map(),
 rankSource:'',
 rankLoadedPc:null,
 rankLoading:false,
 timer:null,
 inFlight:false,
 raf:0,
 lastSampleMs:0,
 lookupsPerSec:0,
 isLive:false,
 source:'idle',
 layers:[],
 layout:null,
 prevFreq:new Map(),
 heat:new Map(),
 lastDelta:new Map(),
 hoveredCell:null,
 canvas:null,
 tooltip:null,
 distWrap:null,
 distCanvas:null,
 distMeta:null,
 distTip:null,
 distLayout:null,
 baseCanvas:null,
 baseDirty:true,
 lastAnimMs:0,
};
expertLiveReady=true;

const EXPERT_TIER_PALETTE={
 0:{low:[22,52,41],high:[143,220,182],name:'VRAM'},      // mint green (#8fdcb6)
 3:{low:[44,34,68],high:[195,166,255],name:'Peer card'}, // lavender (#c3a6ff)
 1:{low:[24,42,68],high:[134,186,244],name:'RAM'},       // sky blue (#86baf4)
 2:{low:[54,42,22],high:[242,201,125],name:'SSD'},       // amber (#f2c97d)
};
const EXPERT_TIER_SORT_ORDER={0:0,3:1,1:2,2:3};

// Activity is the expert's share of routing events in its own layer.
function expertLayerBrightness(freq,uniformFreq){
 if(!(freq>0)||!(uniformFreq>0))return 0;
 const r=freq/uniformFreq;
 if(r<=4)return 0.35*Math.sqrt(r/4);
 return Math.min(1,0.35+0.65*Math.log2(r/4)/3);
}

function isExpertLiveActive(){
 const panel=document.querySelector('[data-panel=resources]');
 return residencyFilter==='experts-live'&&panel&&!panel.hidden&&!document.hidden;
}

function syncResidencyLiveTab(){
 const isLiveTab=residencyFilter==='experts-live';
 const pcsEl=$('residency-pcs'),liveEl=$('residency-expert-live');
 const searchEl=$('residency-layer-search'),toggleEl=$('residency-toggle-all');
 if(pcsEl)pcsEl.hidden=isLiveTab;
 if(liveEl)liveEl.hidden=!isLiveTab;
 if(searchEl)searchEl.hidden=isLiveTab;
 if(toggleEl)toggleEl.hidden=isLiveTab;
 if(isLiveTab){
  renderExpertLiveShell();
  expertLiveSyncFromMonitor();
  startExpertLiveLoop();
 }else{
  stopExpertLiveLoop();
 }
}

function stopExpertLiveLoop(){
 expertLive.prevFreq.clear();
 expertLive.lastSampleMs=0;
 expertLive.heat.clear();
 expertLive.lastDelta.clear();
 if(expertLive.timer){clearInterval(expertLive.timer);expertLive.timer=null;}
 if(expertLive.raf){cancelAnimationFrame(expertLive.raf);expertLive.raf=0;}
}

function startExpertLiveLoop(){
 if(expertLive.timer){clearInterval(expertLive.timer);expertLive.timer=null;}
 if(!isExpertLiveActive()||residencyPaused)return;
 pollExpertActivity(true);
 expertLive.timer=setInterval(()=>{
  if(!isExpertLiveActive()||residencyPaused)return;
  pollExpertActivity(false);
 },100);
}

function expertLiveFallbackLayers(pcOrList){
 const list=Array.isArray(pcOrList)?pcOrList:(pcOrList?[pcOrList]:[]);
 const byLayer=new Map();
 const denseByLayer=new Map();
 for(const pc of list){
  const procs=pc?.residency?.processes||[];
  for(const p of procs){
   for(const row of (p.placement?.rows||[])){
    if(row.kind!=='layers'||row.layer<0)continue;
    if(row.part==='experts'||row.part==='expert_cache'){
     const nExp=row.n_expert||Math.max(
      ...(row.gpu_experts||[-1]),...(row.ram_experts||[-1]),...(row.file_experts||[-1])
     )+1;
     if(nExp<=0)continue;
     let cur=byLayer.get(row.layer);
     if(!cur){
      cur={layer:row.layer,tier:new Array(nExp).fill(2),freq:new Array(nExp).fill(0)};
      byLayer.set(row.layer,cur);
     }
     for(const e of (row.ram_experts||[]))if(e>=0&&e<nExp)cur.tier[e]=1;
     for(const e of (row.gpu_experts||[]))if(e>=0&&e<nExp)cur.tier[e]=0;
     if(Array.isArray(row.recent_freq)&&row.recent_freq.length===nExp){
      for(let i=0;i<nExp;i++)cur.freq[i]=Math.max(cur.freq[i],row.recent_freq[i]||0);
     }
    }else{
     let d=denseByLayer.get(row.layer);
     if(!d){d={layer:row.layer,gpu:0,ram:0,file:0,gpuW:[],ramW:[],fileW:[],nW:0,names:[]};denseByLayer.set(row.layer,d);}
     if(Number.isFinite(row.gpu_bytes)&&row.gpu_bytes>0)d.gpu+=row.gpu_bytes;
     if(Number.isFinite(row.ram_allocated_bytes)&&row.ram_allocated_bytes>0)d.ram+=row.ram_allocated_bytes;
     else if(Number.isFinite(row.ram_bytes)&&row.ram_bytes>0)d.ram+=row.ram_bytes;
     if(Number.isFinite(row.file_bytes)&&row.file_bytes>0)d.file+=row.file_bytes;
     if(Array.isArray(row.gpu_weights))d.gpuW.push(...row.gpu_weights);
     if(Array.isArray(row.ram_weights))d.ramW.push(...row.ram_weights);
     if(Array.isArray(row.file_weights))d.fileW.push(...row.file_weights);
     if(row.n_weight>d.nW)d.nW=row.n_weight;
     if(Array.isArray(row.weight_names)&&row.weight_names.length>d.names.length)d.names=row.weight_names;
    }
   }
  }
 }
 if(byLayer.size>0)return {layers:[...byLayer.values()].sort((a,b)=>a.layer-b.layer),isDense:false};
 if(denseByLayer.size>0){
  const denseLayers=[...denseByLayer.values()].sort((a,b)=>a.layer-b.layer).map(d=>{
   if(d.nW>0){
    const tier=new Array(d.nW).fill(2);
    for(const e of d.ramW)if(e>=0&&e<d.nW)tier[e]=1;
    for(const e of d.gpuW)if(e>=0&&e<d.nW)tier[e]=0;
    return {layer:d.layer,tier,freq:new Array(d.nW).fill(0),names:d.names,dense:true};
   }
   const tier=d.gpu>0?0:d.ram>0?1:2;
   return {layer:d.layer,tier:[tier],freq:[0],dense:true};
  });
  return {layers:denseLayers,isDense:true};
 }
 return {layers:[],isDense:false};
}

function expertLivePcLayout(pcs){
 const active=pcs.filter(p=>p.residency?.processes?.length);
 const withRole=role=>active.filter(p=>p.residency.processes.some(proc=>proc.role===role));
 const onDifferentPcs=(a,b)=>a.some(x=>b.some(y=>(x.id||'local')!==(y.id||'local')));
 const distributed=onDifferentPcs(withRole('sampler'),withRole('stages'))||
                   onDifferentPcs(withRole('front'),withRole('back'));
 const fallback=active.find(p=>!p.id)||active[0]||pcs[0];
 return {distributed,pc:distributed?'all':fallback?.id||'local'};
}

function setExpertLiveScope(pc){
 if(pc===expertLive.pcId)return false;
 expertLive.pcId=pc;
 expertLive.scopeVersion++;
 expertLive.prevFreq.clear();expertLive.heat.clear();expertLive.lastDelta.clear();
 expertLive.lastSampleMs=0;expertLive.lookupsPerSec=0;
 expertLive.rankOrders.clear();expertLive.rankSource='';expertLive.rankLoadedPc=null;
 expertLive.isLive=false;expertLive.source='idle';expertLive.layers=[];expertLive.baseDirty=true;
 expertLive.hoveredCell=null;
 if(expertLive.tooltip)expertLive.tooltip.hidden=true;
 return true;
}

function syncExpertLiveScope(pcs){
 const layout=expertLivePcLayout(pcs);
 if(expertLive.distributed!==null&&expertLive.distributed!==layout.distributed)expertLive.selectedPc=null;
 expertLive.distributed=layout.distributed;
 const selected=expertLive.selectedPc;
 const present=selected==='all'?pcs.length>1:pcs.some(p=>(p.id||'local')===selected);
 return setExpertLiveScope(present?selected:layout.pc);
}

function expertLiveSyncFromMonitor(){
 if(!isExpertLiveActive()||residencyPaused)return;
 const pcs=residencyPcs||[];
 const scopeChanged=syncExpertLiveScope(pcs);
 if(!expertLive.isLive){
  const target=expertLive.pcId==='all'?pcs:(pcs.find(p=>(p.id||'local')===expertLive.pcId)||pcs[0]);
  const fb=expertLiveFallbackLayers(target);
  if(fb.layers.length)ingestExpertActivity({live:false,source:fb.isDense?'dense':'snapshot',layers:fb.layers});
  else renderExpertLiveShell();
 }else{
  updateExpertLiveSelectors();
 }
 if(scopeChanged){
  if(expertLive.sortMode==='rank')ensureExpertLiveRanks(true);
  pollExpertActivity(true);
 }
}

async function pollExpertActivity(force=false){
 if(!csrf||expertLive.inFlight||!isExpertLiveActive()||(!force&&residencyPaused))return;
 const pc=expertLive.pcId,version=expertLive.scopeVersion;
 expertLive.inFlight=true;
 try{
  const res=await api('/api/residency/expert-activity',{pc});
  if(version!==expertLive.scopeVersion||!isExpertLiveActive())return;
  if(res&&res.live&&Array.isArray(res.layers)&&res.layers.length){
    if(pc==='all'||res.layers.some(l=>l.tier?.length===1)){
    const pcs=residencyPcs||[];
     const target=pc==='all'?pcs:(pcs.find(p=>(p.id||'local')===pc)||pcs[0]);
    const fb=expertLiveFallbackLayers(target);
     if(res.source==='llama-dense'&&!fb.isDense&&fb.layers.length){
      ingestExpertActivity({live:false,source:'snapshot',layers:fb.layers});
      return;
     }
    const layers=new Map(res.layers.map(l=>[l.layer,l]));
    for(const meta of fb.layers){
     const live=layers.get(meta.layer);
     if(meta.tier.length>1&&(!live||live.tier?.length===1))layers.set(meta.layer,meta);
    }
    res.layers=[...layers.values()].sort((a,b)=>a.layer-b.layer);
   }
   ingestExpertActivity(res);
  }else{
   expertLive.isLive=false;
   expertLive.source=res?.source||'fallback';
   const pcs=residencyPcs||[];
   const target=pc==='all'?pcs:(pcs.find(p=>(p.id||'local')===pc)||pcs[0]);
   const fb=expertLiveFallbackLayers(target);
   ingestExpertActivity({live:false,source:fb.isDense?'dense':expertLive.source,layers:fb.layers});
  }
 }catch(_e){
  // Keep last frame cleanly without interrupting the user.
 }finally{
  expertLive.inFlight=false;
  if(version!==expertLive.scopeVersion&&isExpertLiveActive()&&!residencyPaused)pollExpertActivity(true);
 }
}

function ingestExpertActivity(payload){
 const now=performance.now();
 const dt=expertLive.lastSampleMs>0?Math.max(0.1,(now-expertLive.lastSampleMs)/1000):0;
 expertLive.lastSampleMs=now;
 expertLive.isLive=Boolean(payload.live);
 expertLive.source=payload.source||'snapshot';
 const layers=Array.isArray(payload.layers)?payload.layers:[];
 expertLive.layers=layers;

 let deltaSum=0;
 let hasPrior=expertLive.prevFreq.size>0;
 const nextDelta=new Map();
 for(const l of layers){
  const freq=l.freq||[];
  const keyBase=l.layer*65536;
  for(let e=0;e<freq.length;e++){
   const key=keyBase+e;
   const cur=freq[e]||0;
   const prev=expertLive.prevFreq.get(key);
   if(prev!==undefined&&cur>prev){
    const d=cur-prev;
    deltaSum+=d;
    nextDelta.set(key,d);
    expertLive.heat.set(key,0.85);
   }
   expertLive.prevFreq.set(key,cur);
  }
 }
 expertLive.lastDelta=nextDelta;
 expertLive.baseDirty=true;
 if(hasPrior&&dt>0){
  const inst=deltaSum/dt;
  expertLive.lookupsPerSec=expertLive.lookupsPerSec>0?(expertLive.lookupsPerSec*0.45+inst*0.55):inst;
  if(deltaSum===0&&expertLive.lookupsPerSec<1)expertLive.lookupsPerSec=0;
 }
 renderExpertLiveShell();
 if(expertLive.heat.size>0)ensureExpertLiveAnim();
}

function orderedLayerExperts(l,modeOverride){
 const mode=modeOverride||expertLive.sortMode;
 const tier=l.tier||[],freq=l.freq||[],names=l.names||[];
 const n=Math.max(tier.length,freq.length);
 const items=new Array(n);
 const keyBase=l.layer*65536;
 for(let e=0;e<n;e++){
  items[e]={layer:l.layer,expert:e,tier:tier[e]??2,freq:freq[e]||0,name:names[e]||'',key:keyBase+e};
 }
 if(mode==='tier'){
  items.sort((a,b)=>(EXPERT_TIER_SORT_ORDER[a.tier]??9)-(EXPERT_TIER_SORT_ORDER[b.tier]??9)||a.expert-b.expert);
 }else if(mode==='freq'){
  items.sort((a,b)=>b.freq-a.freq||(EXPERT_TIER_SORT_ORDER[a.tier]??9)-(EXPERT_TIER_SORT_ORDER[b.tier]??9)||a.expert-b.expert);
 }else if(mode==='rank'){
  const posMap=expertLive.rankOrders.get(l.layer);
  if(posMap&&posMap.size){
   items.sort((a,b)=>(posMap.get(a.expert)??1e9)-(posMap.get(b.expert)??1e9)||a.expert-b.expert);
  }
 }
 return items;
}

async function ensureExpertLiveRanks(force=false){
 const pcKey=expertLive.pcId||'local',version=expertLive.scopeVersion;
 if(residencyPaused||!isExpertLiveActive()||(!force&&expertLive.rankLoadedPc===pcKey))return;
 if(expertLive.rankLoading)return;
 expertLive.rankLoading=true;
 try{
  const res=await api('/api/residency/rank-order',{pc:pcKey,layer:-1});
  if(version!==expertLive.scopeVersion)return;
  const orders=res?.orders||{};
  const next=new Map();
  for(const [k,arr] of Object.entries(orders)){
   if(!Array.isArray(arr)||!arr.length)continue;
   const m=new Map();
   arr.forEach((e,idx)=>m.set(e,idx));
   next.set(Number(k),m);
  }
  expertLive.rankOrders=next;
  expertLive.rankSource=res?.source||'';
  expertLive.rankLoadedPc=pcKey;
  if(!next.size&&expertLive.sortMode==='rank'){
   notice('현재 실행 중인 모델에 적용된 랭크 파일을 찾지 못했습니다.',true);
  }
  drawExpertLiveCanvas();
 }catch(_e){
  // Fallback for older server before restart: load current single layer if selected
  if(version===expertLive.scopeVersion&&expertLive.layerFilter!=='all'){
   try{
    const lNum=Number(expertLive.layerFilter);
    const res=await api('/api/residency/rank-order',{pc:pcKey==='all'?'local':pcKey,layer:lNum});
    if(version!==expertLive.scopeVersion)return;
    if(Array.isArray(res?.order)&&res.order.length){
     const m=new Map();res.order.forEach((e,idx)=>m.set(e,idx));
     expertLive.rankOrders.set(lNum,m);
     expertLive.rankSource=res.source||'';
     drawExpertLiveCanvas();
    }else if(expertLive.sortMode==='rank'){
     notice('현재 실행 중인 모델에 적용된 랭크 파일을 찾지 못했습니다.',true);
    }
   }catch(_e2){}
  }
 }finally{
  expertLive.rankLoading=false;
  if(version!==expertLive.scopeVersion&&expertLive.sortMode==='rank')ensureExpertLiveRanks(true);
 }
}

function updateExpertLiveSelectors(){
 const pcSel=$('expert-live-pc'),layerSel=$('expert-live-layer'),sortSel=$('expert-live-sort'),backBtn=$('expert-live-back');
 const expJson=$('expert-live-export-json'),expCsv=$('expert-live-export-csv'),expAll=$('expert-live-export-all');
 if(pcSel){
  const pcs=residencyPcs||[];
  const opts=pcs.length>1?[{id:'all',name:'전체 PC 통합'},...pcs]:(pcs.length?pcs:[{id:'local',name:'이 PC'}]);
  const sig=opts.map(p=>`${p.id||'local'}:${p.name}`).join('|');
  if(pcSel.dataset.sig!==sig){
   pcSel.dataset.sig=sig;
   pcSel.replaceChildren(...opts.map(p=>{
    const label=p.id==='all'?p.name:p.name+(p.id?'':' (이 PC)');
    const o=el('option','',label);
    o.value=p.id||'local';
    return o;
   }));
  }
  pcSel.value=opts.some(p=>(p.id||'local')===expertLive.pcId)?expertLive.pcId:opts[0].id||'local';
  pcSel.hidden=opts.length<=1;
 }
 if(layerSel){
  const ls=expertLive.layers||[];
  const sig=ls.map(l=>`${l.layer}:${l.tier?.length||0}`).join(',');
  if(layerSel.dataset.sig!==sig){
   layerSel.dataset.sig=sig;
   const opts=[el('option','','전체 레이어')];
   opts[0].value='all';
   for(const l of ls){
    const o=el('option','',`레이어 ${l.layer} (${(l.tier||[]).length}개)`);
    o.value=String(l.layer);
    opts.push(o);
   }
   layerSel.replaceChildren(...opts);
   if(expertLive.layerFilter!=='all'&&!ls.some(l=>String(l.layer)===String(expertLive.layerFilter))){
    expertLive.layerFilter='all';
   }
  }
  layerSel.value=expertLive.layerFilter;
 }
 const isSingle=expertLive.layerFilter!=='all';
 if(sortSel)sortSel.value=expertLive.sortMode;
 if(backBtn)backBtn.hidden=!isSingle;
 if(expJson)expJson.textContent=isSingle?`L${expertLive.layerFilter} JSON`:'전체 JSON';
 if(expCsv)expCsv.textContent=isSingle?`L${expertLive.layerFilter} CSV`:'전체 CSV';
 if(expAll)expAll.hidden=!isSingle;
}

function summarizeLayerStats(l){
 const tier=l.tier||[],freq=l.freq||[];
 const n=Math.max(tier.length,freq.length);
 let totalFreq=0,maxF=0,unused=0,cVram=0,cPeer=0,cRam=0,cSsd=0,fVram=0,fPeer=0,fRam=0,fSsd=0;
 const freqs=new Array(n);
 const experts=new Array(n);
 for(let e=0;e<n;e++){
  const t=tier[e]??2,f=freq[e]||0;
  freqs[e]=f;totalFreq+=f;
  if(f>maxF)maxF=f;
  if(f===0)unused++;
  if(t===0){cVram++;fVram+=f;}
  else if(t===3){cPeer++;fPeer+=f;}
  else if(t===1){cRam++;fRam+=f;}
  else{cSsd++;fSsd+=f;}
  experts[e]={id:e,label:expertLabel(e),tier:(EXPERT_TIER_PALETTE[t]||EXPERT_TIER_PALETTE[2]).name,count:f};
 }
 const sorted=[...freqs].sort((a,b)=>a-b);
 const mean=n?totalFreq/n:0;
 const median=n?(sorted[Math.floor(n/2)]||0):0;
 const p90=n?(sorted[Math.min(n-1,Math.floor(n*0.9))]||0):0;
 const vramPct=totalFreq>0?(fVram*100/totalFreq):(n?cVram*100/n:0);
 return {
  layer:l.layer,
  n_experts:n,
  stats:{
   total_activations:totalFreq,
   mean:Number(mean.toFixed(2)),
   median,p90,max:maxF,unused,
   vram_count:cVram,peer_count:cPeer,ram_count:cRam,ssd_count:cSsd,
   vram_activations:fVram,peer_activations:fPeer,ram_activations:fRam,ssd_activations:fSsd,
   vram_hit_pct:Number(vramPct.toFixed(2)),
  },
  experts,
 };
}

function downloadExpertActivity(format,scope){
 const allLayers=expertLive.layers||[];
 if(!allLayers.length){notice('저장할 전문가 활성 데이터가 없습니다.',true);return;}
 const targetLayers=scope==='all'?allLayers:allLayers.filter(l=>String(l.layer)===String(scope));
 if(!targetLayers.length){notice('선택한 레이어 데이터를 찾지 못했습니다.',true);return;}

 const now=new Date();
 const pad2=v=>String(v).padStart(2,'0');
 const stamp=`${now.getFullYear()}${pad2(now.getMonth()+1)}${pad2(now.getDate())}-${pad2(now.getHours())}${pad2(now.getMinutes())}${pad2(now.getSeconds())}`;
 const scopeTag=scope==='all'?'all':`L${scope}`;
 const summarized=targetLayers.map(summarizeLayerStats);

 let content='',mime='application/json;charset=utf-8',ext='json';
 if(format==='csv'){
  ext='csv';mime='text/csv;charset=utf-8';
  const rows=['layer,expert_id,expert_label,tier,count'];
  for(const l of summarized){
   for(const ex of l.experts)rows.push(`${l.layer},${ex.id},${ex.label},${ex.tier},${ex.count}`);
  }
  content='\uFEFF'+rows.join('\n')+'\n';
 }else{
  const tot={layers:summarized.length,experts:0,activations:0,vram_count:0,peer_count:0,ram_count:0,ssd_count:0,vram_activations:0,peer_activations:0,ram_activations:0,ssd_activations:0};
  for(const l of summarized){
   tot.experts+=l.n_experts;
   tot.activations+=l.stats.total_activations;
   tot.vram_count+=l.stats.vram_count;tot.peer_count+=l.stats.peer_count;tot.ram_count+=l.stats.ram_count;tot.ssd_count+=l.stats.ssd_count;
   tot.vram_activations+=l.stats.vram_activations;tot.peer_activations+=l.stats.peer_activations;tot.ram_activations+=l.stats.ram_activations;tot.ssd_activations+=l.stats.ssd_activations;
  }
  const pcObj=(residencyPcs||[]).find(p=>(p.id||'local')===expertLive.pcId);
  const payload={
   schema:'illama.expert_activity.v1',
   saved_at:now.toISOString(),
   pc:pcObj?.name||expertLive.pcId,
   model:lastPcExec?.model_name||null,
   scope:scope==='all'?'all':Number(scope),
   live:expertLive.isLive,
   source:expertLive.source,
   lookups_per_sec:Number((expertLive.lookupsPerSec||0).toFixed(2)),
   summary:tot,
   layers:summarized,
  };
  content=JSON.stringify(payload,null,2);
 }

 const blob=new Blob([content],{type:mime});
 const url=URL.createObjectURL(blob);
 const a=document.createElement('a');
 a.href=url;
 a.download=`illama-experts-${scopeTag}-${stamp}.${ext}`;
 document.body.appendChild(a);
 a.click();
 a.remove();
 setTimeout(()=>URL.revokeObjectURL(url),1000);
 notice(`전문가 활성 통계(${scope==='all'?'전체':`레이어 ${scope}`} · ${ext.toUpperCase()})를 저장했습니다.`);
}

function renderExpertLiveShell(){
 const host=$('residency-expert-live');
 if(!host||host.hidden)return;
 const layers=expertLive.layers||[];
 if(!layers.length){
  expertLive.canvas=null;
  expertLive.tooltip=null;
  host.replaceChildren(el('div','expert-live-empty','적재된 모델의 레이어 활성 정보가 없습니다. 모델이 적재되면 실시간 활성화 맵이 표시됩니다.'));
  return;
 }

 if(!host.querySelector('.expert-live-card')){
  const card=el('div','expert-live-card');
  const top=el('div','expert-live-top');
  const tGroup=el('div','expert-live-title-group');
  const eyebrow=el('div','expert-live-eyebrow');
  eyebrow.append(document.createTextNode('EXPERTS'),el('span','expert-live-badge','대기'));
  const ctrls=el('div','expert-live-controls');
  const backBtn=el('button','secondary expert-live-back','← 전체 레이어');
  backBtn.type='button';backBtn.id='expert-live-back';backBtn.hidden=true;
  backBtn.onclick=()=>{
   expertLive.layerFilter='all';
   expertLive.distZoomStart=0;expertLive.distZoomEnd=1;
   expertLive.hoveredCell=null;
   if(expertLive.tooltip)expertLive.tooltip.hidden=true;
   updateExpertLiveSelectors();
   updateExpertLiveStats();
   drawExpertLiveCanvas();
  };
  const pcSel=el('select');pcSel.id='expert-live-pc';pcSel.setAttribute('aria-label','PC 선택');
  pcSel.onchange=()=>{
   expertLive.selectedPc=pcSel.value;
   setExpertLiveScope(pcSel.value);
   if(expertLive.sortMode==='rank')ensureExpertLiveRanks(true);
   if(!residencyPaused)pollExpertActivity(true);
  };
  const layerSel=el('select');layerSel.id='expert-live-layer';layerSel.setAttribute('aria-label','레이어 선택');
  layerSel.onchange=()=>{
   expertLive.layerFilter=layerSel.value;
   expertLive.distZoomStart=0;expertLive.distZoomEnd=1;
   expertLive.hoveredCell=null;
   if(expertLive.tooltip)expertLive.tooltip.hidden=true;
   updateExpertLiveSelectors();
   updateExpertLiveStats();
   drawExpertLiveCanvas();
  };
  const sortSel=el('select');sortSel.id='expert-live-sort';sortSel.setAttribute('aria-label','전문가 정렬');
  const oId=el('option','','번호순 (a~)');oId.value='id';
  const oTier=el('option','','티어순 (VRAM→RAM→SSD)');oTier.value='tier';
  const oFreq=el('option','','활성빈도순 (높은 순)');oFreq.value='freq';
  const oRank=el('option','','랭크순 (랭크 파일)');oRank.value='rank';
  sortSel.append(oFreq,oId,oTier,oRank);
  sortSel.value=expertLive.sortMode;
  sortSel.onchange=()=>{
   expertLive.sortMode=sortSel.value;
   expertLive.distZoomStart=0;expertLive.distZoomEnd=1;
   if(expertLive.sortMode==='rank')ensureExpertLiveRanks(false);
   drawExpertLiveCanvas();
  };
  const expJson=el('button','secondary expert-live-export','전체 JSON');
  expJson.type='button';expJson.id='expert-live-export-json';
  expJson.title='현재 화면 범위의 상태·통계·레이어별 활성횟수를 JSON으로 저장';
  expJson.onclick=()=>downloadExpertActivity('json',expertLive.layerFilter);
  const expCsv=el('button','secondary expert-live-export','전체 CSV');
  expCsv.type='button';expCsv.id='expert-live-export-csv';
  expCsv.title='현재 화면 범위의 레이어별 전문가 활성횟수를 CSV로 저장';
  expCsv.onclick=()=>downloadExpertActivity('csv',expertLive.layerFilter);
  const expAll=el('button','secondary expert-live-export','전체 JSON');
  expAll.type='button';expAll.id='expert-live-export-all';expAll.hidden=true;
  expAll.title='전체 레이어 상태 및 통계를 JSON으로 저장';
  expAll.onclick=()=>downloadExpertActivity('json','all');
  ctrls.append(backBtn,pcSel,layerSel,sortSel,expJson,expCsv,expAll);
  tGroup.append(eyebrow,ctrls);
  const stats=el('div','expert-live-stats');stats.id='expert-live-stats';
  top.append(tGroup,stats);

  const cWrap=el('div','expert-live-canvas-wrap');
  const canvas=document.createElement('canvas');canvas.className='expert-live-canvas';
  const tip=el('div','expert-live-tooltip');tip.hidden=true;
  cWrap.append(canvas,tip);
  canvas.addEventListener('mousemove',e=>onExpertStripHover(e));
  canvas.addEventListener('click',e=>onExpertStripClick(e));
  canvas.addEventListener('mouseleave',()=>{
   expertLive.hoveredCell=null;
   if(expertLive.tooltip)expertLive.tooltip.hidden=true;
   drawExpertLiveCanvas();
  });

  const distWrap=el('div','expert-dist-wrap');distWrap.hidden=true;
  const distHead=el('div','expert-dist-head');
  const distTitleWrap=el('span','expert-dist-title-wrap');
  const distTitle=el('span','expert-dist-title','활성 빈도 분포');
  const distToggles=el('span','expert-dist-toggles');
  const barToggle=el('button','expert-dist-toggle','바');
  barToggle.type='button';barToggle.setAttribute('aria-pressed',String(expertLive.showBars));
  barToggle.onclick=()=>{
   expertLive.showBars=!expertLive.showBars;
   barToggle.setAttribute('aria-pressed',String(expertLive.showBars));
   drawExpertLiveCanvas();
  };
  const lineToggle=el('button','expert-dist-toggle','라인');
  lineToggle.type='button';lineToggle.setAttribute('aria-pressed',String(expertLive.showLine));
  lineToggle.onclick=()=>{
   expertLive.showLine=!expertLive.showLine;
   lineToggle.setAttribute('aria-pressed',String(expertLive.showLine));
   drawExpertLiveCanvas();
  };
  const zoomReset=el('button','expert-dist-toggle','100%');
  zoomReset.type='button';zoomReset.id='expert-dist-zoom-reset';zoomReset.hidden=true;
  zoomReset.title='확대/축소 초기화 (더블클릭)';
  zoomReset.onclick=()=>{
   expertLive.distZoomStart=0;expertLive.distZoomEnd=1;
   drawExpertLiveCanvas();
  };
  distToggles.append(barToggle,lineToggle,zoomReset);
  distTitleWrap.append(distTitle,distToggles);
  const distMeta=el('span','expert-dist-metrics');
  distHead.append(distTitleWrap,distMeta);
  const distCanvas=document.createElement('canvas');distCanvas.className='expert-dist-canvas';
  const distTip=el('div','expert-live-tooltip');distTip.hidden=true;
  distWrap.append(distHead,distCanvas,distTip);
  distCanvas.addEventListener('wheel',e=>onExpertDistWheel(e),{passive:false});
  distCanvas.addEventListener('mousedown',e=>onExpertDistMouseDown(e));
  window.addEventListener('mousemove',e=>onExpertDistDrag(e));
  window.addEventListener('mouseup',()=>{expertLive.distDragging=false;});
  distCanvas.addEventListener('dblclick',()=>{
   expertLive.distZoomStart=0;expertLive.distZoomEnd=1;
   drawExpertLiveCanvas();
  });
  distCanvas.addEventListener('mousemove',e=>onExpertDistHover(e));
  distCanvas.addEventListener('mouseleave',()=>{
   if(expertLive.distTip)expertLive.distTip.hidden=true;
  });

  const foot=el('div','expert-live-foot');
  const countEl=el('span');countEl.id='expert-live-count';
  const legend=el('span','expert-live-legend');
  legend.innerHTML='<span>밝기: 활성 빈도</span><span>·</span><span class="pulse-hint">흰색 테두리: 방금 활성</span><span>·</span><span>행 클릭 시 레이어 확대</span>';
  foot.append(countEl,legend);

  card.append(top,distWrap,cWrap,foot);
  host.replaceChildren(card);
  expertLive.canvas=canvas;
  expertLive.tooltip=tip;
  expertLive.distWrap=distWrap;
  expertLive.distCanvas=distCanvas;
  expertLive.distMeta=distMeta;
  expertLive.distTip=distTip;
 }

 const badge=host.querySelector('.expert-live-badge');
 if(badge){
  if(expertLive.isLive){
   badge.className='expert-live-badge is-live';
   badge.textContent=residencyPaused?'일시정지':'LIVE';
  }else{
   badge.className='expert-live-badge';
   badge.textContent=expertLive.source==='legacy-engine'?'스냅샷 (엔진 재시작 시 실시간)':'스냅샷';
  }
 }
 updateExpertLiveSelectors();
 updateExpertLiveStats();
 drawExpertLiveCanvas();
}

function updateExpertLiveStats(){
 const statsEl=$('expert-live-stats'),countEl=$('expert-live-count');
 if(!statsEl)return;
 let cVram=0,cPeer=0,cRam=0,cSsd=0,fVram=0,fPeer=0,fRam=0,fSsd=0,fTotal=0,layerCount=0;
 const filter=expertLive.layerFilter;
 for(const l of (expertLive.layers||[])){
  if(filter!=='all'&&String(l.layer)!==String(filter))continue;
  layerCount++;
  const tier=l.tier||[],freq=l.freq||[];
  for(let e=0;e<tier.length;e++){
   const t=tier[e],f=freq[e]||0;
   fTotal+=f;
   if(t===0){cVram++;fVram+=f;}
   else if(t===3){cPeer++;fPeer+=f;}
   else if(t===1){cRam++;fRam+=f;}
   else{cSsd++;fSsd+=f;}
  }
 }
 const totalAll=cVram+cPeer+cRam+cSsd;
 const useFreq=fTotal>0;
 const denom=useFreq?fTotal:Math.max(1,totalAll);
 const pct=v=>(v*100/denom).toFixed(1)+'%';
 const mkStat=(dotCls,label,val,sub)=>{
  const box=el('div','expert-live-stat');
  const lbl=el('span','expert-live-stat-label');
  if(dotCls)lbl.append(el('span','expert-live-dot '+dotCls));
  lbl.append(document.createTextNode(label));
  box.append(lbl,el('span','expert-live-stat-val',val));
  if(sub)box.append(el('span','expert-live-stat-sub',sub));
  return box;
 };
 const items=[
  mkStat('vram','VRAM',pct(useFreq?fVram:cVram),`${cVram.toLocaleString()}개`),
 ];
 if(cPeer>0)items.push(mkStat('peer','Peer',pct(useFreq?fPeer:cPeer),`${cPeer.toLocaleString()}개`));
 items.push(mkStat('ram','RAM',pct(useFreq?fRam:cRam),`${cRam.toLocaleString()}개`));
 if(cSsd>0)items.push(mkStat('ssd','SSD',pct(useFreq?fSsd:cSsd),`${cSsd.toLocaleString()}개`));
 if(expertLive.isLive){
  const rate=expertLive.lookupsPerSec>=1000?(expertLive.lookupsPerSec/1000).toFixed(1)+'k/s':Math.round(expertLive.lookupsPerSec)+'/s';
  items.push(mkStat('','조회 속도',rate,useFreq?'활성 가중 비율':'배치 비율'));
 }
 statsEl.replaceChildren(...items);
 if(countEl){
  countEl.textContent=filter==='all'
   ?`${layerCount}개 레이어 · 총 ${totalAll.toLocaleString()}개 전문가 전체 표시`
   :`레이어 ${filter} · ${totalAll.toLocaleString()}개 전문가`;
 }
}

function lerpColor(a,b,t){
 const k=Math.max(0,Math.min(1,t));
 const r=Math.round(a[0]+(b[0]-a[0])*k);
 const g=Math.round(a[1]+(b[1]-a[1])*k);
 const bl=Math.round(a[2]+(b[2]-a[2])*k);
 return `rgb(${r},${g},${bl})`;
}

function drawExpertLiveCanvas(flashOnly=false){
 const canvas=expertLive.canvas;
 if(!canvas)return;
 const wrap=canvas.parentElement;
 const width=Math.max(320,Math.floor(wrap?.clientWidth||760));
 const layers=expertLive.layers||[];
 if(!layers.length)return;

 const dpr=Math.min(window.devicePixelRatio||1,2);
 const filter=expertLive.layerFilter;
 const singleLayer=filter!=='all'?layers.find(l=>String(l.layer)===String(filter)):null;

 if(singleLayer){
  if(!flashOnly)drawExpertDistChart(singleLayer);
  drawSingleLayerGrid(canvas,width,dpr,singleLayer,flashOnly);
  return;
 }
 if(expertLive.distWrap)expertLive.distWrap.hidden=true;

 // All-layers horizontal strip matrix: cache base strips on offscreen canvas, only redraw flashes at 20fps
 const nLayers=layers.length;
 const padTop=10,padBottom=10,leftW=42,rightW=48;
 const rowH=nLayers<=24?14:nLayers<=48?11:9;
 const barH=Math.max(5,rowH-3);
 const stripX=leftW,stripW=Math.max(120,width-leftW-rightW);
 const height=Math.max(120,padTop+padBottom+nLayers*rowH);
 const cw=Math.round(width*dpr),ch=Math.round(height*dpr);

 if(canvas.width!==cw||canvas.height!==ch){
  canvas.width=cw;canvas.height=ch;canvas.style.height=height+'px';
  expertLive.baseDirty=true;
 }
 if(!expertLive.baseCanvas)expertLive.baseCanvas=document.createElement('canvas');
 const base=expertLive.baseCanvas;
 if(base.width!==cw||base.height!==ch){
  base.width=cw;base.height=ch;
  expertLive.baseDirty=true;
 }

 const needBase=!flashOnly||expertLive.baseDirty||expertLive.layout?.mode!=='strips';
 if(needBase){
  const bctx=base.getContext('2d');
  bctx.setTransform(dpr,0,0,dpr,0,0);
  bctx.clearRect(0,0,width,height);

  const rowsMeta=[];
  bctx.font='600 10px ui-monospace,Consolas,monospace';
  bctx.textBaseline='middle';

  for(let r=0;r<nLayers;r++){
   const l=layers[r];
   const y=padTop+r*rowH;
   const cy=y+barH/2;
   const items=orderedLayerExperts(l);
   const nExp=items.length||1;
   const cellW=stripW/nExp;
   const gap=cellW>=4?1:0;

   bctx.fillStyle='#8b96a6';
   bctx.textAlign='right';
   bctx.fillText(`L${l.layer}`,leftW-8,cy);

   const totFreq=items.reduce((sum,it)=>sum+it.freq,0);
   const uniformFreq=totFreq/nExp;
   let vCount=0,vFreq=0;
   for(let i=0;i<items.length;i++){
    const it=items[i];
    if(it.tier===0){vCount++;vFreq+=it.freq;}
    const pal=EXPERT_TIER_PALETTE[it.tier]||EXPERT_TIER_PALETTE[2];
    const level=expertLayerBrightness(it.freq,uniformFreq);
    const x=stripX+i*cellW;
    const w=Math.max(1,cellW-gap);
    bctx.fillStyle=lerpColor(pal.low,pal.high,level);
    bctx.fillRect(x,y,w,barH);
   }

   const pctVal=totFreq>0?(vFreq*100/totFreq):(vCount*100/nExp);
   bctx.fillStyle=pctVal>=80?'#8fdcb6':pctVal>=50?'#86baf4':'#f2c97d';
   bctx.textAlign='right';
   bctx.fillText(`${Math.round(pctVal)}%`,width-8,cy);

   rowsMeta.push({layer:l.layer,y,barH,items,cellW,totFreq});
  }
  expertLive.layout={mode:'strips',stripX,stripW,padTop,rowH,rowsMeta};
  expertLive.baseDirty=false;
 }

 // Fast composite: 1 drawImage blit + active white borders only
 const ctx=canvas.getContext('2d');
 ctx.setTransform(1,0,0,1,0,0);
 ctx.clearRect(0,0,cw,ch);
 ctx.drawImage(base,0,0);
 ctx.setTransform(dpr,0,0,dpr,0,0);

 const rowsMeta=expertLive.layout?.rowsMeta||[];
 if(expertLive.heat.size>0){
  ctx.lineWidth=1;
  for(const rm of rowsMeta){
   const gap=rm.cellW>=4?1:0;
   const w=Math.max(1,rm.cellW-gap);
   for(let i=0;i<rm.items.length;i++){
    const h=expertLive.heat.get(rm.items[i].key);
    if(h>0.04){
     ctx.strokeStyle=`rgba(255,255,255,${(Math.min(1,h)*0.78).toFixed(2)})`;
     ctx.strokeRect(stripX+i*rm.cellW+0.5,rm.y+0.5,Math.max(1,w-1),Math.max(1,rm.barH-1));
    }
   }
  }
 }

 if(expertLive.hoveredCell){
  const rm=rowsMeta.find(m=>m.layer===expertLive.hoveredCell.layer);
  if(rm){
   const idx=rm.items.findIndex(it=>it.expert===expertLive.hoveredCell.expert);
   if(idx>=0){
    const hx=stripX+idx*rm.cellW,hw=Math.max(2,rm.cellW-(rm.cellW>=4?1:0));
    ctx.strokeStyle='#ffffff';
    ctx.lineWidth=1.5;
    ctx.strokeRect(hx-0.5,rm.y-0.5,hw+1,rm.barH+1);
   }
  }
 }
}

function drawSingleLayerGrid(canvas,width,dpr,layerObj,flashOnly=false){
 const pad=12,gap=3;
 const needBase=!flashOnly||expertLive.baseDirty||expertLive.layout?.mode!=='grid'||expertLive.layout?.layer!==layerObj.layer;
 let cells=expertLive.layout?.cells||[];
 if(needBase){
  const items=orderedLayerExperts(layerObj);
  const n=items.length;
  const cols=n<=64?16:n<=256?32:Math.max(16,Math.min(64,Math.floor((width-pad*2)/14)));
  const rows=Math.ceil(n/cols);
  const cellW=(width-pad*2-gap*(cols-1))/cols;
  const cellH=Math.max(12,Math.min(24,Math.round(cellW*0.9)));
  const height=Math.max(140,pad*2+rows*cellH+(rows-1)*gap);
  const cw=Math.round(width*dpr),ch=Math.round(height*dpr);
  if(canvas.width!==cw||canvas.height!==ch){
   canvas.width=cw;canvas.height=ch;canvas.style.height=height+'px';
  }
  if(!expertLive.baseCanvas)expertLive.baseCanvas=document.createElement('canvas');
  const base=expertLive.baseCanvas;
  if(base.width!==cw||base.height!==ch){base.width=cw;base.height=ch;}
  const bctx=base.getContext('2d');
  bctx.setTransform(dpr,0,0,dpr,0,0);
  bctx.clearRect(0,0,width,height);

  const totFreq=items.reduce((sum,it)=>sum+it.freq,0);
  const uniformFreq=n>0?totFreq/n:0;

  cells=[];
  for(let i=0;i<n;i++){
   const it=items[i];
   const r=Math.floor(i/cols),c=i%cols;
   const x=pad+c*(cellW+gap),y=pad+r*(cellH+gap);
   const pal=EXPERT_TIER_PALETTE[it.tier]||EXPERT_TIER_PALETTE[2];
   const level=expertLayerBrightness(it.freq,uniformFreq);
   bctx.fillStyle=lerpColor(pal.low,pal.high,level);
   bctx.fillRect(x,y,cellW,cellH);
   cells.push({...it,level,x,y,w:cellW,h:cellH});
  }
  if(cellW>=18&&cellH>=14){
   bctx.font='600 9.5px ui-monospace,Consolas,monospace';
   bctx.textAlign='center';
   bctx.textBaseline='middle';
   for(const c of cells){
    bctx.fillStyle=c.level>0.62?'rgba(10,14,20,0.88)':'rgba(233,238,245,0.78)';
    bctx.fillText(expertLabel(c.expert),c.x+c.w/2,c.y+c.h/2+0.5);
   }
  }
  expertLive.layout={mode:'grid',layer:layerObj.layer,cells,totFreq};
  expertLive.baseDirty=false;
 }

 const ctx=canvas.getContext('2d');
 ctx.setTransform(1,0,0,1,0,0);
 ctx.clearRect(0,0,canvas.width,canvas.height);
 if(expertLive.baseCanvas)ctx.drawImage(expertLive.baseCanvas,0,0);
 ctx.setTransform(dpr,0,0,dpr,0,0);

 if(expertLive.heat.size>0){
  ctx.lineWidth=1.2;
  for(const c of cells){
   const h=expertLive.heat.get(c.key);
   if(h>0.04){
    ctx.strokeStyle=`rgba(255,255,255,${(Math.min(1,h)*0.82).toFixed(2)})`;
    ctx.strokeRect(c.x+0.5,c.y+0.5,Math.max(1,c.w-1),Math.max(1,c.h-1));
   }
  }
 }
 if(expertLive.hoveredCell){
  const hc=cells.find(c=>c.key===expertLive.hoveredCell.key);
  if(hc){
   ctx.strokeStyle='#ffffff';
   ctx.lineWidth=2;
   ctx.strokeRect(hc.x-0.5,hc.y-0.5,hc.w+1,hc.h+1);
  }
 }
}

function drawExpertDistChart(layerObj){
 const wrap=expertLive.distWrap,canvas=expertLive.distCanvas,metaEl=expertLive.distMeta;
 if(!wrap||!canvas)return;
 wrap.hidden=false;

 const graphMode=expertLive.sortMode==='freq'?'freq':expertLive.sortMode==='rank'?'rank':'id';
 const allItems=orderedLayerExperts(layerObj,graphMode);
 const totalN=allItems.length;
 if(!totalN)return;

 let z0=Math.max(0,Math.min(1,expertLive.distZoomStart));
 let z1=Math.max(z0,Math.min(1,expertLive.distZoomEnd));
 const minSpan=Math.min(1,8/totalN);
 if(z1-z0<minSpan){
  const mid=(z0+z1)/2;
  z0=Math.max(0,mid-minSpan/2);
  z1=Math.min(1,z0+minSpan);
  z0=Math.max(0,z1-minSpan);
 }
 expertLive.distZoomStart=z0;
 expertLive.distZoomEnd=z1;
 const isZoomed=z0>0.001||z1<0.999;
 const resetBtn=$('expert-dist-zoom-reset');
 if(resetBtn){
  resetBtn.hidden=!isZoomed;
  if(isZoomed)resetBtn.textContent=`${Math.round(1/(z1-z0)*100)}% ↺`;
 }

 const startIdx=Math.floor(z0*totalN);
 const endIdx=Math.min(totalN,Math.max(startIdx+1,Math.ceil(z1*totalN)));
 const items=allItems.slice(startIdx,endIdx);
 const n=items.length;

 let sum=0,allMaxF=0,zeroCount=0;
 const allFreqs=new Array(totalN);
 for(let i=0;i<totalN;i++){
  const f=allItems[i].freq;
  allFreqs[i]=f;
  sum+=f;
  if(f>allMaxF)allMaxF=f;
  if(f===0)zeroCount++;
 }
 let maxF=0;
 for(let i=0;i<n;i++)if(items[i].freq>maxF)maxF=items[i].freq;
 if(maxF<=0)maxF=allMaxF;
 const sorted=[...allFreqs].sort((a,b)=>a-b);
 const mean=sum/totalN;
 const median=sorted[Math.floor(totalN/2)]||0;
 const p90=sorted[Math.min(totalN-1,Math.floor(totalN*0.9))]||0;

 if(metaEl){
  metaEl.innerHTML=`<span>평균 <strong>${mean.toFixed(1)}회</strong></span><span>중앙값 <strong>${median.toLocaleString()}회</strong></span><span>P90 <strong>${p90.toLocaleString()}회</strong></span><span>최대 <strong>${allMaxF.toLocaleString()}회</strong></span><span>미사용 <strong>${zeroCount.toLocaleString()}</strong>개</span>`;
 }

 const width=Math.max(300,Math.floor(canvas.parentElement.clientWidth-28));
 const height=132;
 const dpr=Math.min(window.devicePixelRatio||1,2);
 if(canvas.width!==Math.round(width*dpr)||canvas.height!==Math.round(height*dpr)){
  canvas.width=Math.round(width*dpr);
  canvas.height=Math.round(height*dpr);
  canvas.style.height=height+'px';
 }
 const ctx=canvas.getContext('2d');
 ctx.setTransform(dpr,0,0,dpr,0,0);
 ctx.clearRect(0,0,width,height);

 const padL=44,padR=14,padT=14,padB=22;
 const plotW=Math.max(80,width-padL-padR);
 const plotH=Math.max(40,height-padT-padB);

 if(maxF<=0){
  ctx.strokeStyle='#222936';
  ctx.beginPath();
  ctx.moveTo(padL,padT+plotH);
  ctx.lineTo(padL+plotW,padT+plotH);
  ctx.stroke();
  ctx.fillStyle='#7e8a9a';
  ctx.font='12px system-ui,"Malgun Gothic",sans-serif';
  ctx.textAlign='center';
  ctx.textBaseline='middle';
  ctx.fillText('아직 이 레이어에서 기록된 활성 빈도가 없습니다.',padL+plotW/2,padT+plotH/2);
  expertLive.distLayout=null;
  return;
 }

 // Horizontal gridlines
 ctx.strokeStyle='rgba(255,255,255,0.05)';
 ctx.lineWidth=1;
 for(let g=0;g<=2;g++){
  const gy=padT+(plotH*g)/2;
  ctx.beginPath();ctx.moveTo(padL,gy);ctx.lineTo(padL+plotW,gy);ctx.stroke();
 }

 // Per-expert vertical bars colored by tier (X = expert, Y = activation count)
 const stepX=plotW/n;
 if(expertLive.showBars){
  const gap=stepX>=4?1:0;
  const barW=Math.max(1,stepX-gap);
  const barColor={
   0:'rgba(143,220,182,0.78)', // VRAM mint
   3:'rgba(195,166,255,0.78)', // Peer lavender
   1:'rgba(134,186,244,0.80)', // RAM blue
   2:'rgba(242,201,125,0.82)', // SSD amber
  };
  for(let i=0;i<n;i++){
   const it=items[i];
   if(it.freq<=0)continue;
   const h=(it.freq/maxF)*plotH;
   const x=padL+i*stepX;
   const y=padT+plotH-h;
   ctx.fillStyle=barColor[it.tier]||barColor[2];
   ctx.fillRect(x,y,barW,h);
  }
 }

 // Smooth trend curve overlay across experts
 if(expertLive.showLine){
  const win=Math.max(1,Math.min(7,Math.floor(n/28)));
  ctx.beginPath();
  for(let i=0;i<n;i++){
   let acc=0,cnt=0;
   for(let k=-win;k<=win;k++){
    const j=i+k;
    if(j>=0&&j<n){acc+=items[j].freq;cnt++;}
   }
   const avg=acc/cnt;
   const x=padL+(i+0.5)*stepX;
   const y=padT+plotH-(avg/maxF)*plotH;
   if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);
  }
  ctx.strokeStyle=expertLive.showBars?'rgba(233,238,245,0.65)':'#8fdcb6';
  ctx.lineWidth=expertLive.showBars?1.4:1.8;
  ctx.stroke();
 }

 // Horizontal dashed mean line (only when within visible Y range)
 if(mean<=maxF){
  const meanY=padT+plotH-(mean/maxF)*plotH;
  ctx.save();
  ctx.setLineDash([3,3]);
  ctx.strokeStyle='rgba(233,238,245,0.45)';
  ctx.lineWidth=1;
  ctx.beginPath();ctx.moveTo(padL,meanY);ctx.lineTo(padL+plotW,meanY);ctx.stroke();
  ctx.restore();
  ctx.fillStyle='rgba(233,238,245,0.78)';
  ctx.font='600 9.5px ui-monospace,Consolas,monospace';
  ctx.textAlign='right';
  ctx.textBaseline=meanY<padT+12?'top':'bottom';
  ctx.fillText(`평균 ${mean.toFixed(1)}`,padL+plotW-4,meanY+(meanY<padT+12?2:-2));
 }

 // Y-axis labels (activation count)
 ctx.fillStyle='#7e8a9a';
 ctx.font='10px ui-monospace,Consolas,monospace';
 ctx.textAlign='right';
 ctx.textBaseline='middle';
 ctx.fillText(maxF.toLocaleString(),padL-6,padT+4);
 ctx.fillText(Math.round(maxF/2).toLocaleString(),padL-6,padT+plotH/2);
 ctx.fillText('0',padL-6,padT+plotH);

 // X-axis labels (expert labels a~az, or rank in freq sort)
 ctx.textBaseline='top';
 const tickCount=Math.min(5,n);
 for(let t=0;t<tickCount;t++){
  const idx=tickCount===1?0:Math.round((t/(tickCount-1))*(n-1));
  const tx=padL+(idx+0.5)*stepX;
  ctx.textAlign=t===0?'left':t===tickCount-1?'right':'center';
  const absIdx=startIdx+idx;
  const lbl=expertLive.sortMode==='freq'
   ?`${absIdx+1}위(${expertLabel(items[idx].expert)})`
   :expertLive.sortMode==='rank'
    ?`R${absIdx+1}(${expertLabel(items[idx].expert)})`
    :expertLabel(items[idx].expert);
  ctx.fillText(lbl,tx,padT+plotH+6);
 }

 expertLive.distLayout={padL,padT,plotW,plotH,items,startIdx,totalN,stepX};
}

function onExpertDistWheel(e){
 const canvas=expertLive.distCanvas,lay=expertLive.distLayout;
 if(!canvas||!lay||lay.totalN<=8)return;
 e.preventDefault();
 const rect=canvas.getBoundingClientRect();
 const mx=e.clientX-rect.left;
 const frac=Math.max(0,Math.min(1,(mx-lay.padL)/lay.plotW));
 const z0=expertLive.distZoomStart,z1=expertLive.distZoomEnd;
 const span=z1-z0;
 const anchor=z0+frac*span;
 const factor=e.deltaY<0?0.78:1.28;
 const minSpan=Math.min(1,8/lay.totalN);
 const nextSpan=Math.max(minSpan,Math.min(1,span*factor));
 let n0=anchor-frac*nextSpan;
 let n1=n0+nextSpan;
 if(n0<0){n1-=n0;n0=0;}
 if(n1>1){n0-=(n1-1);n1=1;}
 expertLive.distZoomStart=Math.max(0,n0);
 expertLive.distZoomEnd=Math.min(1,n1);
 drawExpertLiveCanvas();
}

function onExpertDistMouseDown(e){
 const lay=expertLive.distLayout;
 if(!lay||expertLive.distZoomEnd-expertLive.distZoomStart>=0.999)return;
 expertLive.distDragging=true;
 expertLive.distDragX=e.clientX;
 expertLive.distDragStart0=expertLive.distZoomStart;
 expertLive.distDragEnd0=expertLive.distZoomEnd;
}

function onExpertDistDrag(e){
 if(!expertLive.distDragging||!expertLive.distLayout)return;
 const lay=expertLive.distLayout;
 const dx=e.clientX-expertLive.distDragX;
 const span=expertLive.distDragEnd0-expertLive.distDragStart0;
 const shift=-(dx/lay.plotW)*span;
 let n0=expertLive.distDragStart0+shift;
 let n1=expertLive.distDragEnd0+shift;
 if(n0<0){n1-=n0;n0=0;}
 if(n1>1){n0-=(n1-1);n1=1;}
 expertLive.distZoomStart=Math.max(0,n0);
 expertLive.distZoomEnd=Math.min(1,n1);
 drawExpertLiveCanvas();
}

function onExpertDistHover(e){
 const canvas=expertLive.distCanvas,tip=expertLive.distTip,lay=expertLive.distLayout;
 if(!canvas||!tip||!lay||expertLive.distDragging)return;
 const rect=canvas.getBoundingClientRect();
 const mx=e.clientX-rect.left,my=e.clientY-rect.top;
 if(mx<lay.padL||mx>lay.padL+lay.plotW||my<lay.padT||my>lay.padT+lay.plotH){
  tip.hidden=true;
  return;
 }
 const idx=Math.min(lay.items.length-1,Math.max(0,Math.floor((mx-lay.padL)/lay.stepX)));
 const it=lay.items[idx];
 const tierName=(EXPERT_TIER_PALETTE[it.tier]||EXPERT_TIER_PALETTE[2]).name;
 const delta=expertLive.lastDelta.get(it.key)||0;
 const rankPrefix=expertLive.sortMode==='freq'?`${lay.startIdx+idx+1}위 · `:expertLive.sortMode==='rank'?`랭크 ${lay.startIdx+idx+1} · `:'';
 const nameSuffix=it.name?` (${it.name})`:'';
 tip.textContent=`${rankPrefix}${expertLabel(it.expert)}${nameSuffix} · ${tierName} · ${it.freq.toLocaleString()}회${delta?` (+${delta})`:''}`;
 tip.hidden=false;
 const tx=Math.min(rect.width-tip.offsetWidth-8,Math.max(8,mx+12));
 const ty=Math.max(6,my-tip.offsetHeight-8);
 tip.style.left=tx+'px';
 tip.style.top=ty+'px';
}

function hitTestExpertCanvas(e){
 const canvas=expertLive.canvas,lay=expertLive.layout;
 if(!canvas||!lay)return null;
 const rect=canvas.getBoundingClientRect();
 const mx=e.clientX-rect.left,my=e.clientY-rect.top;
 if(lay.mode==='strips'){
  const rIdx=Math.floor((my-lay.padTop)/lay.rowH);
  const rm=lay.rowsMeta[rIdx];
  if(!rm)return null;
  if(mx<lay.stripX||mx>lay.stripX+lay.stripW)return {layerOnly:rm.layer,mx,my,rect};
  const cIdx=Math.min(rm.items.length-1,Math.max(0,Math.floor((mx-lay.stripX)/rm.cellW)));
  const item=rm.items[cIdx];
  return item?{item,mx,my,rect,totFreq:rm.totFreq}:null;
 }
 if(lay.mode==='grid'){
  for(const c of lay.cells){
   if(mx>=c.x&&mx<=c.x+c.w&&my>=c.y&&my<=c.y+c.h)return {item:c,mx,my,rect,totFreq:lay.totFreq};
  }
 }
 return null;
}

function onExpertStripHover(e){
 const tip=expertLive.tooltip;
 if(!tip)return;
 const hit=hitTestExpertCanvas(e);
 if(!hit||!hit.item){
  if(expertLive.hoveredCell){expertLive.hoveredCell=null;drawExpertLiveCanvas();}
  tip.hidden=true;
  return;
 }
 const best=hit.item;
 const changed=expertLive.hoveredCell?.key!==best.key;
 expertLive.hoveredCell=best;
 const tierName=(EXPERT_TIER_PALETTE[best.tier]||EXPERT_TIER_PALETTE[2]).name;
 const delta=expertLive.lastDelta.get(best.key)||0;
 const nameSuffix=best.name?` (${best.name})`:'';
 tip.textContent=`레이어 ${best.layer} · ${expertLabel(best.expert)}${nameSuffix} · ${tierName} · 누적 ${best.freq.toLocaleString()}회${delta?` (+${delta})`:''}`;
 tip.hidden=false;
 const share=hit.totFreq>0?((best.freq/hit.totFreq)*100).toFixed(3)+'%':'\u2014';
 tip.textContent+=' / '+hit.totFreq.toLocaleString()+'\uD68C ('+share+')';
 const tx=Math.min(hit.rect.width-tip.offsetWidth-10,Math.max(8,hit.mx+12));
 const ty=hit.my>44?hit.my-tip.offsetHeight-10:hit.my+14;
 tip.style.left=tx+'px';
 tip.style.top=ty+'px';
 if(changed)drawExpertLiveCanvas();
}

function onExpertStripClick(e){
 if(expertLive.layerFilter!=='all')return;
 const hit=hitTestExpertCanvas(e);
 const targetLayer=hit?.item?.layer??hit?.layerOnly;
 if(targetLayer===undefined||targetLayer===null)return;
 expertLive.layerFilter=String(targetLayer);
 expertLive.distZoomStart=0;expertLive.distZoomEnd=1;
 expertLive.hoveredCell=null;
 if(expertLive.tooltip)expertLive.tooltip.hidden=true;
 updateExpertLiveSelectors();
 updateExpertLiveStats();
 drawExpertLiveCanvas();
}

function ensureExpertLiveAnim(){
 if(expertLive.raf||residencyPaused||!isExpertLiveActive())return;
 expertLive.lastAnimMs=performance.now();
 const step=now=>{
  expertLive.raf=0;
  if(!isExpertLiveActive())return;
  const elapsed=now-expertLive.lastAnimMs;
  if(elapsed<30){
   expertLive.raf=requestAnimationFrame(step);
   return;
  }
  const dt=Math.min(0.15,elapsed/1000);
  expertLive.lastAnimMs=now;
  let anyHot=false;
  const decay=Math.exp(-dt*5.8);
  for(const [k,v] of expertLive.heat.entries()){
   const nv=v*decay;
   if(nv<0.04)expertLive.heat.delete(k);
   else{expertLive.heat.set(k,nv);anyHot=true;}
  }
  drawExpertLiveCanvas(true);
  if(anyHot)expertLive.raf=requestAnimationFrame(step);
 };
 expertLive.raf=requestAnimationFrame(step);
}

document.addEventListener('visibilitychange',()=>{
 if(document.hidden)stopExpertLiveLoop();
 else if(isExpertLiveActive()&&!residencyPaused)startExpertLiveLoop();
});
window.addEventListener('resize',()=>{
 if(isExpertLiveActive())drawExpertLiveCanvas();
});
function syncGlobalLruBar(){
 if($('global-lru-win'))$('global-lru-win').value=String(residencyLruPolicy.win);
 if($('global-lru-miss'))$('global-lru-miss').value=String(residencyLruPolicy.min_miss);
 if($('global-lru-order'))$('global-lru-order').value=residencyLruPolicy.cpu_first===false?'promote_first':'cpu_first';
}
if($('global-lru-apply'))$('global-lru-apply').onclick=async()=>{
 const w=Number($('global-lru-win').value),m=Number($('global-lru-miss').value),cf=$('global-lru-order').value!=='promote_first';
 if(!Number.isInteger(w)||w<1||w>4096||!Number.isInteger(m)||m<1||m>16){notice('n(1~4096), m(1~16) 정수를 입력하십시오.',true);return;}
 const btn=$('global-lru-apply');btn.disabled=true;
 try{
  const res=await api('/api/residency/lru-policy',{win:w,min_miss:m,cpu_first:cf});
  residencyLruPolicy={win:res.win,min_miss:res.min_miss,cpu_first:res.cpu_first!==false};
  syncGlobalLruBar();
  notice(`자동 가중치 스왑 기준을 "${res.win}토큰 내 ${res.min_miss}회 Miss · ${res.cpu_first!==false?'계산 후 이동':'이동 후 계산'}"로 적용했습니다.`);
 }catch(e){notice(e.message,true);}
 finally{btn.disabled=false;}
};
if($('residency-save-preset'))$('residency-save-preset').onclick=()=>{
 const dlg=$('save-placement-preset-dialog'),inp=$('save-placement-name');
 if(!dlg||!inp)return;
 const base=lastPcExec?.model_name||'현재-배치';
 inp.value=`${base} (배치 저장)`;
 dlg.showModal();
 inp.focus();inp.select();
};
if($('save-placement-cancel'))$('save-placement-cancel').onclick=()=>$('save-placement-preset-dialog')?.close();
if($('save-placement-form'))$('save-placement-form').onsubmit=async e=>{
 e.preventDefault();
 const dlg=$('save-placement-preset-dialog'),inp=$('save-placement-name'),btn=$('save-placement-submit');
 const name=inp.value.trim();if(!name)return;
 btn.disabled=true;
 try{
  const r=await api('/api/residency/save-preset',{name});
  dlg.close();
  notice(`프리셋 '${r.preset.name}'을(를) 저장했습니다. (전문가 ${r.experts_captured}개 배치 기록)`);
  await loadProfile().catch(()=>{});
 }catch(err){notice(err.message,true);}finally{btn.disabled=false;}
};
if($('residency-layer-search'))$('residency-layer-search').addEventListener('input',e=>{
 residencyLayerQuery=e.target.value;
 renderResidency(residencyPcs,{force:true});
});
if($('residency-toggle-all'))$('residency-toggle-all').onclick=()=>{
 const all=[...$('residency-pcs').querySelectorAll('tr.placement-group-row.expandable')];
 if(!all.length)return;
 const openNext=!all.some(tr=>tr.dataset.expanded==='true');
 for(const tr of all){
  if(tr.dataset.foldKey){if(openNext)residencyOpenFolds.add(tr.dataset.foldKey);else residencyOpenFolds.delete(tr.dataset.foldKey);}
 }
 renderResidency(residencyPcs,{force:true});
};

let monitorRequest=null;
async function pollMonitor(forceResidency=false,{afterCurrent=false,placementOnly=false}={}){
 if(!csrf||document.querySelector('[data-panel=resources]').hidden||document.hidden)return;
 if(residencyPaused&&!forceResidency)return;
 if(afterCurrent&&monitorRequest)await monitorRequest;
 if(monitorRequest)return;
 monitorRequest=api('/api/monitor',placementOnly?{placement_only:true}:forceResidency?{force:true}:{})
  .then(r=>{if(forceResidency||!residencyPaused)renderMonitor(r.pcs,forceResidency,r.pc_exec||null);})
  .catch(e=>{
   if(activeExpertModal?.isOpen())activeExpertModal.refresh([]);
   else $('monitor-time').textContent=e.message;
  })
  .finally(()=>{monitorRequest=null;});
 return monitorRequest;
}
setInterval(()=>pollMonitor(false),3000);

const KV_CHOICES=[['fp16','FP16'],['bf16','BF16'],['int8','Q8(INT8)'],['q5_1','Q5_1 (6비트)'],['q5_0','Q5_0 (5.5비트)'],['q4_1','Q4_1 (5비트)'],['iq4_nl','IQ4_NL (4.5비트)'],['q4_0','Q4 (4.5비트)']];
// ---- runtime state
function renderRuntime(){
 const f=state.front;
 const cleanup=$('cleanup-warning'),warning=state.llama?.cleanup_warning||'';
 if(cleanup.textContent!==warning)cleanup.textContent=warning;
 cleanup.hidden=!warning;
 if($('chip-pc'))$('chip-pc').textContent=state.name;
 if($('chip-session')){$('chip-session').textContent=f.remote?'상대 PC가 사용 중':labels[f.phase]||f.phase;$('chip-session').className='chip'+(f.phase==='failed'?' bad':f.phase!=='idle'?' on':'');}
}

// ---- presets
let profile=null,profileId='',profileRevision=0,profileDirty=false,profileSaving=false,selectedModel='',editingPreset='';
let layerLayout=null,layoutRevision=0,rowRevision=0,modelLists=new Map();
const chatModel=m=>!['clip','dflash','mtp','qwen4exp-mtp'].includes(m.arch)&&!String(m.arch).endsWith('-mtp');
const sourceModels=()=>profile?.models.filter(chatModel).filter(m=>!m.recipe_base)||[];
function modelLabel(m,models){const same=models.filter(x=>(x.name||x.id)===(m.name||m.id)).length>1;return `${same?m.id:m.name||m.id}${m.size?' · '+m.size:''}`;}
function dirty(value=true){profileDirty=value;if($('profile-dirty'))$('profile-dirty').textContent=value?'● 저장하지 않은 변경 사항 있음':'';saveDraft();}
// the preset being edited, kept in this browser: opening the tab again shows it as it was left
const DRAFT_KEY='illama-preset-draft';
let feedbackTimer;
function presetFeedback(message){
 clearTimeout(feedbackTimer);$('preset-feedback').textContent=message;
 if(message)feedbackTimer=setTimeout(()=>$('preset-feedback').textContent='',4500);
}
function upgradeRows(rows,components={}){
 const result=rows.map(r=>({...r}));
 for(const [key,i] of [['projector',0],['draft_model',result.length-1]]){
  if(result[i]&&result[i][key]===undefined&&components?.[key]!==undefined)result[i][key]=components[key];
 }
 return result;
}
function moduleValue(row,key){
 const select=row.querySelector('.layout-'+key);
 if(!select||!select.value)return {};
 if(select.value==='none')return {[key]:'none'};
 const previous=JSON.parse(select.dataset.saved||'null');
 const ident=select.value.slice(select.value.indexOf(':')+1);
 const field=select.value.startsWith('module:')?'module':'model';
 return {[key]:previous?.[field]===ident?previous:{[field]:ident}};
}
function rowModule(field,owner,kind,value,eligible,revision,modelSelect){
 if(!eligible&&value===undefined)return;
 const key=kind==='mtp'?'draft_model':'projector', select=el('select');
 select.className='layout-'+key;select.dataset.saved=JSON.stringify(value??null);
 const caption=kind==='mtp'?'MTP / draft':'mmproj (이미지 모듈)';
 const chosen=typeof value==='string'?value:value?.module?'module:'+value.module:value?.model?'model:'+value.model:'';
 const option=(id,label)=>{const o=el('option','',label);o.value=id;return o};
 let catalog=null;
 function fill(profile,modelChanged=false){
  const items=[option('','자동'),option('none','사용 안 함')];
  if(eligible){
   const target=profile?.models?.find(m=>m.id===modelSelect.value);
   for(const entry of profile?.[kind==='mtp'?'mtp_modules':'mmproj_modules']||[]){
    items.push(option('module:'+entry.id,entry.label||entry.id));
   }
   if(kind==='mtp'&&target?.mtp_layers>0)items.push(option('model:'+target.id,'현재 본체의 내장 MTP'));
  }
  let keep=select.options.length?select.value:chosen;
  if(modelChanged&&keep&&!items.some(o=>o.value===keep))keep='';
  if(keep&&!items.some(o=>o.value===keep))items.push(option(keep,keep.replace(/^(module|model):/,'')+' (저장된 선택)'));
  select.replaceChildren(...items);select.value=keep;
 }
 fill(null);field(caption,select);
 select.onchange=()=>{dirty();layoutSummary()};
 modelSelect.addEventListener('change',()=>{if(revision===rowRevision)fill(catalog,true)});
 pcModels(owner).then(data=>{if(revision===rowRevision){catalog=data;fill(data)}}).catch(()=>{});
}
function saveDraft(){if(!layerLayout||!$('layout-rows').querySelector('.layout-row'))return;try{localStorage.setItem(DRAFT_KEY,JSON.stringify({editingPreset,selectedModel,name:$('preset-name').value,rows:layoutValues(),dirty:profileDirty,list:$('preset-list').value}));}catch{}}
function readDraft(){try{return JSON.parse(localStorage.getItem(DRAFT_KEY)||'null');}catch{return null;}}
function clearDraft(){try{localStorage.removeItem(DRAFT_KEY);}catch{}}
async function restoreDraft(){
 const d=readDraft();if(!d||!Array.isArray(d.rows)||!d.rows.length||!(profile?.models||[]).some(m=>m.id===d.selectedModel))return false;
 if(d.editingPreset&&!(profile.presets||[]).some(p=>p.id===d.editingPreset))d.editingPreset='';   // deleted meanwhile: a new one
 const ticket=++layoutRevision,data=await api('/api/layout/info',{id:'',model:d.editingPreset||d.selectedModel});if(ticket!==layoutRevision)return true;
 editingPreset=d.editingPreset||'';selectedModel=d.selectedModel;layerLayout=data;$('preset-name').value=d.name||'';
 renderLayerLayout(upgradeRows(d.rows,d.components));fillPresets(d.list??editingPreset);dirty(!!d.dirty);return true;
}
function confirmDiscard(){
 if(!profileDirty)return Promise.resolve(true);
 const dialog=$('profile-discard');dialog.showModal();
 return new Promise(resolve=>{const finish=value=>{dialog.close();resolve(value);};$('discard-cancel').onclick=()=>finish(false);$('discard-continue').onclick=()=>finish(true);dialog.oncancel=e=>{e.preventDefault();finish(false);};});
}
window.addEventListener('beforeunload',e=>{if(profileDirty){e.preventDefault();e.returnValue='';}});
function layoutBaseId(){return selectedModel;}
// DeepSeek's own engine: rows of DeepSeek files only, the first on this PC (it runs the commands and the API)
const ownEngine=id=>(profile?.models||[]).find(m=>m.id===id)?.engine||'llama';
function rankValue(row){const v=row.querySelector('.layout-expert-rank')?.value;return v?{expert_rank:v}:{};}
async function rankAssets(owner){
 const data=await pcModels(owner);
 if(!Array.isArray(data?.rank_modules))throw Error('해당 PC의 랭크 목록 지원을 업데이트하십시오.');
 const assets=data.rank_modules;
 return {assets,root:data.rank_root||assets[0]?.path?.replace(/[\\/][^\\/]+$/,'')||''};
}
function rowRank(field,owner,value,revision,onUpdate){
 const select=el('select');select.className='layout-expert-rank';field('전문가 랭크',select);
 const option=(v,t)=>{const o=el('option','',t);o.value=v;return o};
 function fill(rows=[],chosen){const keep=chosen??(select.options.length?select.value:value??'');const items=[option('','자동 / 기존 설정'),option('none','랭크 사용 안 함'),...rows.map(a=>option(a.id,`${a.label} · ${a.layers}층 × ${a.experts}전문가`))];if(keep&&!items.some(o=>o.value===keep))items.push(option(keep,keep+' (파일 확인 필요)'));select.replaceChildren(...items);select.value=keep;onUpdate?.();}
 fill();select.onchange=()=>{dirty();layoutSummary();onUpdate?.();};
 rankAssets(owner).then(data=>{if(revision!==rowRevision)return;fill(data.assets);select.title='';}).catch(e=>{if(revision===rowRevision)select.title=e.message;});
}
const PRESET_EXPERT_POLICY_FIELDS=[['expert-vram-policy','preset-expert-vram-policy'],['expert-ram-policy','preset-expert-ram-policy']];
const PRESET_EXPERT_POLICY_CHOICES=[['auto','자동 (현행)'],['frequency','최근 활성 빈도 우선'],['lru','최근 사용 우선 (LRU)'],['fixed','고정 배치 (자동 교체 끔)']];
function presetExpertPolicyChoices(rows){
 return PRESET_EXPERT_POLICY_FIELDS.map(([key,id])=>{
  const values=new Set(rows.map(r=>r.execution_settings?.[key]??'auto'));
  return {id,value:values.size>1?'mixed':values.values().next().value||'auto'};
 });
}
function renderPresetExpertPolicies(rows){
 const policyBox=$('preset-expert-policy-box');
 if(policyBox)policyBox.hidden=profile?.capabilities?.expert_eviction_policies!==1;
 for(const {id,value} of presetExpertPolicyChoices(rows)){
  const select=$(id);
  if(!select)continue;
  const options=PRESET_EXPERT_POLICY_CHOICES.map(([code,label])=>{const o=el('option','',label);o.value=code;return o;});
  if(value==='mixed'||!options.some(o=>o.value===value)){
   const custom=el('option','',value==='mixed'?'구간별 설정이 다름':value+' (저장된 선택)');
   custom.value=value;
   custom.disabled=true;
   options.push(custom);
  }
  select.replaceChildren(...options);
  select.value=value;
  select.disabled=!rows.length;
 }
}
function presetExpertRowSettings(current,selected){
 const execution_settings={...(current||{})};
 for(const [key,id] of PRESET_EXPERT_POLICY_FIELDS){
  const value=selected(id);
  if(PRESET_EXPERT_POLICY_CHOICES.some(([code])=>code===value))execution_settings[key]=value;
 }
 return Object.keys(execution_settings).length?{execution_settings}:{};
}
for(const [,id] of PRESET_EXPERT_POLICY_FIELDS){
 const select=$(id);
 if(select)select.onchange=()=>{dirty();layoutSummary();};
}
function layoutValues(){return [...$('layout-rows').querySelectorAll('.layout-row')].sort((a,b)=>Number(a.dataset.index)-Number(b.dataset.index)).map(row=>({pc:row.querySelector('.layout-pc').value,model:row.querySelector('.layout-model').value,start:Number(row.querySelector('.layout-start').value),end:Number(row.querySelector('.layout-end').value)+1,memory:row.querySelector('.layout-memory').value,gpu:row.querySelector('.layout-memory').value==='gpu'?Number(row.querySelector('.layout-gpu').value):null,structure:row.querySelector('.layout-structure').value,...moduleValue(row,'draft_model'),...moduleValue(row,'projector'),...rankValue(row),...presetExpertRowSettings(row.executionSettings,id=>profile?.capabilities?.expert_eviction_policies===1?$(id)?.value:null),expert_placement:row.querySelector('.layout-experts').checked,...(row.querySelector('.layout-engram').value==='__multiple__'?{engram:JSON.parse(row.querySelector('.layout-engram').dataset.paths)}:row.querySelector('.layout-engram').value==='__none__'?{engram:[]}:row.querySelector('.layout-engram').value?{engram:[row.querySelector('.layout-engram').value]}:{})}));}
const COLORS=['#8fdcb6','#86baf4','#d6a8ed','#f2c97d','#f39e9e','#83d9e0'];
function editSequence(rows){renderLayerLayout(rows);dirty();}
function layoutSummary(){
 if(!layerLayout)return;
 const rows=layoutValues(),pcs=new Set(rows.map(r=>r.pc)),issues=[];
 if(!rows.length||rows.length>256)issues.push('실행 구간을 1~256개 입력하십시오.');
 if(rows.some(r=>!r.model||!Number.isInteger(r.start)||!Number.isInteger(r.end)||r.start<0||r.end<=r.start||r.end>4096))issues.push('각 구간의 모델과 시작·끝 레이어를 확인하십시오.');
 if(rows.some(r=>!['ram','gpu'].includes(r.memory)||(r.memory==='gpu'&&(!Number.isInteger(r.gpu)||r.gpu<0||r.gpu>31))))issues.push('적재 메모리와 GPU 번호를 확인하십시오.');
 if(rows.slice(1).some(r=>r.projector&&r.projector!=='none'))issues.push('mmproj는 첫 실행 구간에 지정하십시오.');
 if(rows.slice(0,-1).some(r=>r.draft_model&&r.draft_model!=='none'))issues.push('MTP / draft는 마지막 실행 구간에 지정하십시오.');
 const deepseek=ownEngine(rows[0]?.model||layoutBaseId())==='moe'||rows.some(r=>r.pc==='local'&&ownEngine(r.model)==='moe');
 if(deepseek&&rows[0]?.pc!=='local')issues.push('DeepSeek 배치의 첫 구간은 이 PC여야 합니다 (명령을 처리하고 API를 제공하는 PC).');
 if(deepseek&&rows.some(r=>r.pc==='local'&&ownEngine(r.model)!=='moe'))issues.push('DeepSeek 배치에는 DeepSeek 모델만 넣을 수 있습니다 (다른 구조와 섞을 수 없습니다).');
 
 $('layout-help').textContent=issues.length?issues.join(' '):'';
 $('layout-help').hidden=!issues.length;
 $('layout-help').classList.toggle('error',issues.length>0);
 const pipe=$('layout-pipeline');
 if(pipe){
  pipe.replaceChildren();
  rows.forEach((r,i)=>{
   const color=Math.max(0,layerLayout.pcs.findIndex(p=>p.id===r.pc))%COLORS.length;
   const count=Number.isInteger(r.start)&&Number.isInteger(r.end)&&r.end>r.start?r.end-r.start:1;
   const step=el('div','pipeline-step pc-band-'+color);
   step.style.flexGrow=String(Math.max(1,Math.min(count,64)));
   const top=el('div','pipeline-step-top');
   top.append(el('span','pipeline-step-idx',`#${i+1}`),el('strong','pipeline-step-pc',layerLayout.pcs.find(p=>p.id===r.pc)?.name||r.pc),el('span','pipeline-step-mem',r.memory==='gpu'?`GPU ${r.gpu??0}`:'RAM'));
   const mid=el('div','pipeline-step-range',`레이어 ${r.start}–${r.end-1} (${Math.max(0,r.end-r.start)}개)`);
   const bot=el('small','pipeline-step-model',r.model||'모델 미선택');
   step.append(top,mid,bot);
   pipe.append(step);
  });
 }
 const supported=!!profile?.capabilities?.chimera_presets&&!!profile?.capabilities?.free_layer_order;
 $('preset-save').disabled=profileSaving||issues.length>0||!supported;
 $('preset-update').disabled=$('preset-save').disabled||!editingPreset||editingPreset!==$('preset-list').value;
 saveDraft();
}
async function pcModels(pc){
 if(!modelLists.has(pc)){
  const pending=pc==='local'?Promise.resolve(profile):api('/api/layout/models',{id:profileId,pc});
  modelLists.set(pc,pending);
  pending.catch(()=>{if(modelLists.get(pc)===pending)modelLists.delete(pc)});
 }
 return modelLists.get(pc);
}
function renderLayerLayout(rows){
 // one stack of layers, top to bottom = execution order (like illama): each layer picks its PC, model and range,
 // and is dragged by its handle to another place
 const host=$('layout-rows');host.replaceChildren();const revision=++rowRevision;
 renderPresetExpertPolicies(rows);
 const stack=el('div','illama-stack');
 // the actions on the checked layers, above the stack
 const checked=()=>[...stack.querySelectorAll('.layout-check')].filter(c=>c.checked).map(c=>Number(c.dataset.index));
 const tools=el('div','illama-tools');
 const checkAllWrap=el('label','check illama-check-all');
 const checkAll=el('input');checkAll.type='checkbox';checkAll.setAttribute('aria-label','전체 구간 선택');
 checkAll.onchange=()=>{for(const c of stack.querySelectorAll('.layout-check'))c.checked=checkAll.checked;};
 checkAllWrap.append(checkAll,el('span','','전체 선택'));
 const split=button('선택 구간 반으로 나누기',()=>{const picked=checked();if(!picked.length)throw Error('나눌 층을 체크하십시오.');const all=layoutValues(),out=[];
  all.forEach((r,i)=>{if(!picked.includes(i)){out.push(r);return;}if(r.end-r.start<2)throw Error(`레이어 ${r.start} 한 개짜리 층은 더 나눌 수 없습니다.`);const mid=Math.floor((r.start+r.end)/2);const left={...r,end:mid},right={...r,start:mid};delete left.draft_model;delete right.projector;out.push(left,right);});
  if(out.length>256)throw Error('실행 구간은 최대 256개입니다.');editSequence(out);});
 const remove=button('선택 구간 삭제',()=>{const picked=checked();if(!picked.length)throw Error('삭제할 층을 체크하십시오.');const all=layoutValues().filter((_,i)=>!picked.includes(i));if(!all.length)throw Error('층이 하나는 남아야 합니다.');editSequence(all);});
 remove.classList.add('danger');
 const addLayer=()=>{const all=layoutValues();if(all.length>=256)throw Error('실행 구간은 최대 256개입니다.');const prev=all.at(-1);const start=prev&&prev.end<(layerLayout.layers||0)?prev.end:0;all.push({pc:prev?.pc||'local',model:prev?.model||layoutBaseId(),start,end:start+1,memory:prev?.memory||'gpu',gpu:prev?.gpu??0,...presetExpertRowSettings(null,id=>$(id)?.value)});editSequence(all);};
 const addTop=button('＋ 구간 추가',addLayer);
 tools.append(checkAllWrap,split,remove,addTop,el('span','hint','체크한 구간에 적용됩니다. 왼쪽 핸들(⠿)을 끌어 실행 순서를 바꿀 수 있습니다.'));host.append(tools);
 const names=el('div','stratum-line illama-columns'),namesBox=el('div','stratum'),namesHead=el('div','head'),namesGrid=el('div','grid');
 namesHead.append(el('span','stratum-handle','⠿'));for(const n of ['적재할 PC','원본 모델','시작 레이어','끝 레이어 (포함)','적재 메모리','GPU 번호'])namesGrid.append(el('span','',n));
 namesBox.append(namesHead,namesGrid);names.append(el('span','layout-check'),namesBox);host.append(names,stack);
 let dragging=null;
 const infos=[],facts=el('div','illama-facts');
 function showFacts(){const seen=new Map();for(const x of infos){if(!x||!x.info.classList.contains('model-warning'))continue;const name=x.own.selectedOptions[0]?.textContent.replace(/ · [^·]*$/,'')||x.own.value||'모델 미선택',key=name+'|'+x.info.textContent;if(!seen.has(key))seen.set(key,[name,x.info]);}
  facts.replaceChildren(...[...seen.values()].map(([name,i])=>{const p=el('p','hint model-warning');p.append(el('strong','',name+': '),i.textContent);return p;}));}
 rows.forEach((r,index)=>{
  const box=el('div','ds-file layout-row stratum'),head=el('div','head'),grid=el('div','grid'),last=index===rows.length-1;box.dataset.index=index;box.executionSettings=r.execution_settings;
  const color=Math.max(0,layerLayout.pcs.findIndex(p=>p.id===r.pc))%COLORS.length;box.classList.add('pc-band-'+color);
  const handle=el('span','stratum-handle','⠿');handle.title='끌어서 순서 바꾸기';handle.setAttribute('aria-hidden','true');
  handle.onmousedown=()=>{box.draggable=true;};box.onmouseup=()=>{box.draggable=false;};
  const stepBadge=el('span','step-badge',`#${index+1}`);
  const layerCount=el('span','layout-layer-count','레이어 수 확인 중…');
  layerCount.id=`layout-layer-count-${index}`;
  // the check box sits outside the layer, on its left
  const pick=el('input');pick.type='checkbox';pick.className='layout-check';pick.dataset.index=index;pick.setAttribute('aria-label',`${index+1}번째 층 선택`);
  const line=el('div','stratum-line');line.append(pick,box);
  head.append(handle,stepBadge,layerCount);box.append(head);
  box.ondragstart=e=>{dragging=index;box.classList.add('dragging');e.dataTransfer.effectAllowed='move';e.dataTransfer.setData('text/plain',String(index));};
  box.ondragend=()=>{box.draggable=false;box.classList.remove('dragging');for(const b of stack.querySelectorAll('.stratum'))b.classList.remove('drop-above','drop-below');dragging=null;};
  box.ondragover=e=>{if(dragging===null)return;e.preventDefault();const rect=box.getBoundingClientRect(),below=e.clientY>rect.top+rect.height/2;box.classList.toggle('drop-below',below);box.classList.toggle('drop-above',!below);};
  box.ondragleave=()=>box.classList.remove('drop-above','drop-below');
  box.ondrop=e=>{e.preventDefault();if(dragging===null)return;const below=box.classList.contains('drop-below'),from=dragging;let to=index+(below?1:0);if(from<to)to--;
   if(to!==from){const all=layoutValues(),[own]=all.splice(from,1);all.splice(to,0,own);editSequence(all);}};
  function field(label,input){input.setAttribute('aria-label',label);const wrap=el('label','stratum-field');wrap.append(el('span','field-caption',label),input);grid.append(wrap);}
  const pc=el('select');pc.className='layout-pc';for(const p of layerLayout.pcs){const o=el('option','',p.name);o.value=p.id;pc.append(o);}pc.value=r.pc;field('적재할 PC',pc);
  const own=el('select');own.className='layout-model';const def=el('option','','모델 선택');def.value='';own.append(def);if(r.model||layoutBaseId()){r={...r,model:r.model||layoutBaseId()};const o=el('option','',r.model+' (목록 확인 중)');o.value=r.model;own.append(o);own.value=r.model;}field('원본 모델',own);
  for(const [key,label,value] of [['start','시작 레이어',r.start],['end','끝 레이어 (포함)',r.end-1]]){const input=el('input');input.type='number';input.className='layout-'+key;input.min=0;input.max=4095;input.step=1;input.value=value;input.setAttribute('aria-describedby',layerCount.id);field(label,input);}
  const memory=el('select');memory.className='layout-memory';for(const [value,label] of [['gpu','GPU'],['ram','RAM']]){const o=el('option','',label);o.value=value;memory.append(o);}memory.value=r.memory;field('적재 메모리',memory);
  const gpu=el('input');gpu.type='number';gpu.className='layout-gpu';gpu.min=0;gpu.max=31;gpu.value=r.gpu??0;gpu.disabled=r.memory!=='gpu';field('GPU 번호',gpu);
  // Detailed model facts stay on hover. The card header shows the model's layer count.
  const info=el('p','hint row-model-info');infos[index]={info,own,box,model:null,describe};box.append(grid);stack.append(line);
  const resDrawer=el('div','row-resources-drawer');
  const resources=el('div','row-resources');
  resDrawer.append(resources);box.append(resDrawer);
  function resourceField(label,input,cls=''){const wrap=el('label',cls?'res-field '+cls:'res-field');wrap.append(el('span','res-field-label',label),input);resources.append(wrap);return wrap;}
  rowModule(resourceField,r.pc,'mmproj',r.projector,index===0,revision,own);
  rowModule(resourceField,r.pc,'mtp',r.draft_model,last,revision,own);
  const structure=el('select');structure.className='layout-structure';
  for(const [value,label] of [['auto','자동 판별'],['dense','Dense'],['moe','MoE']]){const o=el('option','',label);o.value=value;structure.append(o);}structure.value=r.structure||'auto';resourceField('모델 구조',structure);
  const expertsWrap=el('label','res-field res-check-field'),expertsTitle=el('span','res-field-label','전문가 티어 분산'),expertsPill=el('span','check-pill');
  const experts=el('input');experts.type='checkbox';experts.className='layout-experts';experts.checked=r.expert_placement!==false;
  expertsPill.append(experts,el('span','','전문가별 GPU·RAM·SSD 배치'));expertsWrap.append(expertsTitle,expertsPill);resources.append(expertsWrap);
  rowRank(resourceField,r.pc,r.expert_rank,revision);
  const engram=el('select');engram.className='layout-engram';engram.dataset.paths=JSON.stringify(r.engram||[]);resourceField('Engram 연결',engram);
  let engrRequired=true,engrPending=null;
  function showEngrams(assets=[]){const keep=engram.options.length?engram.value:r.engram===undefined?'':r.engram.length>1?'__multiple__':r.engram[0]||'__none__';engram.replaceChildren();
   for(const [v,t] of [['','자동 / 모델 기본값'],['__none__','외부 연결 안 함'],...assets.map(a=>[a.path,a.name+' · '+(a.kind==='gguf'?'GGUF':'폴더')])]){const o=el('option','',t);o.value=v;engram.append(o);}
   if(keep==='__multiple__'){const o=el('option','','기존 다중 경로 ('+r.engram.length+'개)');o.value=keep;engram.append(o);}if(keep&&!Array.from(engram.options).some(o=>o.value===keep)){const o=el('option','',keep+' (보관 폴더에서 미확인)');o.value=keep;engram.append(o);}engram.value=keep;}
  async function fillEngrams(){
   if(engrPending)return engrPending;
   const owner=pc.value;engram.title='목록 불러오는 중…';
   engrPending=(async()=>{try{const data=await api('/api/engram/list',{pc:owner});if(revision!==rowRevision||pc.value!==owner)return;showEngrams(data.assets);engrRequired=false;engram.title='';}catch(e){if(revision===rowRevision)engram.title=e.message;}finally{engrPending=null;}})();
   return engrPending;
  }
  engram.onfocus=()=>{if(engrRequired)fillEngrams();};
  showEngrams();if(index===0||r.engram?.length)fillEngrams();
  for(const input of [structure,experts,engram])input.addEventListener('change',()=>{describe();layoutSummary();dirty();});
  let models=null;
  function describe(){
   const m=models?.find(x=>x.id===own.value);
   infos[index].model=m;
   const base=infos.find(x=>x?.model)?.model;
   const mismatch=m&&base&&['arch','embedding_length','layers'].some(k=>m[k]!=null&&base[k]!=null&&m[k]!==base[k]);
   const count=Number.isInteger(m?.layers)&&m.layers>0?`총 ${m.layers}개 레이어 (0–${m.layers-1})`:'레이어 수 미확인';
   const fileRange=m?.file_layers?` · 이 파일의 레이어 ${m.file_layers[0]}–${m.file_layers[1]-1}`:'';
   const mtp=m?.mtp_layers>0?` · MTP ${m.mtp_layers}개 별도`:'';
   if(models)layerCount.textContent=own.value?count+fileRange+mtp:'원본 모델을 선택하면 레이어 수가 표시됩니다.';
   structure.options[0].textContent='자동 ('+(m?.structure==='moe'?'MoE':m?.structure==='dense'?'Dense':'미확인')+')';
   experts.disabled=(structure.value==='auto'?m?.structure:structure.value)==='dense';
   info.textContent=m?`${m.arch} · 구조 ${m.structure||'미확인'}${m.expert_count?' · 전문가 '+m.expert_count+'개/레이어':''} · ${count}${fileRange}${mtp} · 폭 ${m.embedding_length??'미확인'}${mismatch?' · 구조가 다른 모델입니다. 저장은 허용하며 실행 시 텐서 호환 오류가 날 수 있습니다.':''}`:'이 구간의 원본 모델을 선택하십시오. 모델이 없으면 실행 시 오류가 납니다.';
   info.classList.toggle('model-warning',!!mismatch);box.classList.toggle('stratum-warning',!!mismatch);own.title=info.textContent;showFacts();
  }
  async function fillModels(){
   const keep=own.value;
   own.disabled=true;
   try{
    const result=await pcModels(pc.value);
    if(revision!==rowRevision)return;
    models=result.models.filter(chatModel).filter(x=>!x.recipe_base);
    own.replaceChildren(def);
    for(const m of models){const o=el('option','',`${modelLabel(m,models)} · ${m.arch}`);o.value=m.id;own.append(o);}
    if(keep&&!models.some(m=>m.id===keep)){const o=el('option','',keep+' (해당 PC에서 미확인)');o.value=keep;own.append(o);}
    own.value=keep;
    for(const x of infos)x?.describe();
    layoutSummary();
   }catch(e){
    if(revision===rowRevision){
     layerCount.textContent='레이어 수를 불러오지 못했습니다.';
     info.textContent='모델 목록 확인 실패 · '+e.message;
     info.classList.add('model-warning');box.classList.add('stratum-warning');showFacts();
    }
   }finally{if(revision===rowRevision)own.disabled=false;}
  }
  pc.onchange=()=>{const all=layoutValues();delete all[index].draft_model;delete all[index].projector;delete all[index].engram;delete all[index].expert_rank;all[index].model='';editSequence(all);};own.onchange=()=>{for(const x of infos)x?.describe();layoutSummary();dirty();};memory.onchange=()=>{gpu.disabled=memory.value!=='gpu';layoutSummary();dirty();};
  for(const input of grid.querySelectorAll('input'))input.addEventListener('input',()=>{layoutSummary();dirty();});fillModels();
 });
 // a new layer goes to the bottom, starting where the last one ends
 const bottomActions=el('div','illama-bottom-actions');
 bottomActions.append(button('＋ 마지막에 실행 구간 추가',addLayer));
 host.append(facts,bottomActions);
 layoutSummary();
}

function fillPresets(preferred){
 const sel=$('preset-list'),keep=preferred===undefined?sel.value:preferred;sel.replaceChildren();const empty=el('option','','프리셋 선택');empty.value='';sel.append(empty);
 for(const p of profile?.presets||[]){const o=el('option','',p.name);o.value=p.id;sel.append(o);}if((profile?.presets||[]).some(p=>p.id===keep))sel.value=keep;
 const chosen=(profile?.presets||[]).find(p=>p.id===sel.value);$('preset-load').disabled=!chosen||profileSaving;$('preset-delete').disabled=!chosen||profileSaving;
 if(layerLayout)layoutSummary();
}
async function newPreset(){
 presetFeedback('');editingPreset='';selectedModel=sourceModels()[0]?.id||'';$('preset-name').value='';fillPresets('');
 if(!selectedModel){layerLayout={model:'',layers:0,pcs:[{id:'local',name:profile.name+' (이 PC)'},...state.nodes.map(n=>({id:n.id,name:n.name}))]};renderLayerLayout([]);$('layout-help').textContent='이 PC에 레이어 실행을 지원하는 모델을 등록하십시오.';$('layout-help').hidden=false;dirty(false);return;}
 const ticket=++layoutRevision;const data=await api('/api/layout/info',{id:'',model:selectedModel});if(ticket!==layoutRevision)return;
 layerLayout=data;renderLayerLayout([{pc:'local',model:selectedModel,start:0,end:data.layers,memory:'gpu',gpu:0}]);dirty(false);
}
async function loadPreset(){
 const ident=$('preset-list').value,p=(profile?.presets||[]).find(p=>p.id===ident);if(!p||!await confirmDiscard())return;
 const ticket=++layoutRevision,data=await api('/api/layout/info',{id:'',model:ident});if(ticket!==layoutRevision)return;
 presetFeedback('');editingPreset=ident;selectedModel=p.base_model;layerLayout=data;$('preset-name').value=p.name;renderLayerLayout(upgradeRows(data.rows,p.components).map(r=>({...r,model:r.model||p.base_model})));fillPresets(ident);dirty(false);
}
async function savePreset(update){
 if(!layerLayout||profileSaving)return;
 const rows=layoutValues(),known=new Set(sourceModels().map(m=>m.id));
 const source=[...rows].reverse().find(r=>r.pc==='local'&&known.has(r.model))?.model||rows.find(r=>known.has(r.model))?.model||selectedModel;
 if(update&&(!editingPreset||$('preset-list').value!==editingPreset))throw Error('갱신할 프리셋을 먼저 불러오십시오.');
 profileSaving=true;layoutSummary();
 try{const result=await api('/api/presets/save',{id:'',name:$('preset-name').value,model:source,rows,...(update?{preset_id:editingPreset}:{})});profile=result.profile;modelLists.clear();editingPreset=result.preset.id;selectedModel=result.preset.base_model;layerLayout.model=editingPreset;fillPresets(editingPreset);dirty(false);presetFeedback(`${result.preset.name} 프리셋을 저장했습니다.`);
  // the running model is this preset: load it again with the new layers
  if(result.profile.loaded_model===result.preset.id){presetFeedback(`${result.preset.name}: 실행 중인 모델을 새 구성으로 다시 적재하는 중…`);const applied=await api('/api/presets/apply',{id:'',preset_id:result.preset.id});profile=applied.profile;presetFeedback(`${result.preset.name}: 실행 중인 모델에 새 구성을 적용했습니다 (적재 ${applied.load_s.toFixed(1)}초).`);}}
 finally{profileSaving=false;fillPresets(editingPreset||undefined);}
}
$('preset-list').onchange=()=>fillPresets();
async function deletePreset(){
 const ident=$('preset-list').value,p=(profile?.presets||[]).find(p=>p.id===ident);if(!p)return;
 if(!confirm(`'${p.name}' 프리셋을 삭제하시겠습니까? 모델 파일은 지우지 않습니다.`))return;
 const result=await api('/api/presets/delete',{id:'',preset_id:ident});profile=result.profile;modelLists.clear();
 if(editingPreset===ident){editingPreset='';$('preset-name').value='';dirty();}
 fillPresets('');notice(`${result.name} 프리셋을 삭제했습니다.`);
}
$('preset-delete').onclick=()=>action(deletePreset);
$('preset-save').onclick=()=>action(()=>savePreset(false));$('preset-update').onclick=()=>action(()=>savePreset(true));$('preset-load').onclick=()=>action(loadPreset);
$('preset-new').onclick=()=>action(async()=>{if(await confirmDiscard())await newPreset();});
$('preset-reload').onclick=()=>action(async()=>{if(await confirmDiscard()){clearDraft();await loadProfile();}});
$('preset-name').oninput=()=>dirty();
async function loadProfile(){
 const ticket=++profileRevision;const r=await api('/api/profile/info',{id:''});if(ticket!==profileRevision)return;
 profile=r;modelLists.clear();const m=r.memory||{};$('preset-owner').textContent=`${r.name} · RAM ${m.ram_total??'미확인'} GiB${r.loaded_model?` · 실행 중: ${r.loaded_model} (실행 중인 프리셋을 갱신하면 바로 다시 적재합니다)`:''}`;if(!await restoreDraft().catch(()=>false))await newPreset();
}
function fillSettings(){loadProfile().catch(e=>notice(e.message,true));}

async function refresh(initial=false){state=await api('/api/state');csrf=state.csrf;if(initial)fillSettings();renderNodes();renderRuntime();}

// ---- peer pairing copy
if($('copy-pair'))$('copy-pair').onclick=()=>action(async()=>{const p=await api('/api/worker/pairing',{});const text=JSON.stringify(p);try{await navigator.clipboard.writeText(text);if($('pair-output'))$('pair-output').hidden=true;notice('이 PC 연결 정보를 복사했습니다. 다른 PC의 [+ PC 등록]에 붙여 넣으십시오.');}catch{if($('pair-output')){$('pair-output').hidden=false;$('pair-output').value=text;$('pair-output').select();}notice('아래 연결 정보를 복사하여 다른 PC에 등록하십시오.');}});
document.addEventListener('click',e=>{for(const d of document.querySelectorAll('details.more[open]'))if(!d.contains(e.target))d.open=false;});

refresh(true).then(()=>{if(!document.querySelector('[data-panel=resources]').hidden){pollMonitor();}api('/api/residency/lru-policy',{}).then(res=>{if(res&&Number.isInteger(res.win)&&Number.isInteger(res.min_miss)){residencyLruPolicy={win:res.win,min_miss:res.min_miss,cpu_first:res.cpu_first!==false};syncGlobalLruBar();}}).catch(()=>{});}).catch(e=>notice(e.message,true));
setInterval(async()=>{if(rendering||document.hidden||(residencyPaused&&!document.querySelector('[data-panel=resources]').hidden))return;rendering=true;try{const old=JSON.stringify(state?.nodes);state=await api('/api/state');csrf=state.csrf;if(JSON.stringify(state.nodes)!==old)renderNodes();renderRuntime();if(lost){lost=false;notice('');}}catch(e){lost=true;notice('관리자 연결이 끊겼습니다. 실행 창을 확인하십시오.',true);}finally{rendering=false;}},1500);

