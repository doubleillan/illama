'use strict';

window.showThought = function showThought(row, message) {
  let timeline = row.querySelector('.thought-timeline');
  if (!message.thinking) { timeline?.remove(); return; }
  if (!timeline) {
    timeline = document.createElement('div');
    timeline.className = 'thought-timeline';
    row.insertBefore(timeline,row.querySelector('.message-body'));
  }
  let rest = message.thinking;
  const parts = [];
  let consumed=0;
  for (const note of [...(message.live_inputs || []), ...(message.pendingInputs || [])]) {
    if (note.mode==='force') {
      if (!note.inserted || !Number.isInteger(note.start) || note.start<consumed) continue;
      const prefix=Array.from(rest).slice(0,note.start-consumed).join('');
      if (!rest.startsWith(note.inserted,prefix.length)) continue;
      parts.push(['thought',prefix],['force',note.inserted]);
      rest=rest.slice(prefix.length+note.inserted.length);
      consumed=note.start+Array.from(note.inserted).length;
      continue;
    }
    const wire = note.wire;
    if (!wire) continue;
    const pos = rest.indexOf(wire);
    if (pos >= 0) {
      if (note.state === 'pending' || note.state === 'missed') { rest = rest.slice(0,pos); break; }
      // Read the actual text in the reasoning stream, retaining the engine's quoting and escapes.
      const inserted = rest.slice(pos, pos + wire.length);
      const header = '[Input ' + note.id + ']\n';
      const sentence = inserted.startsWith(header) ? inserted.slice(header.length) : inserted;
      parts.push(['thought',rest.slice(0,pos)], ['user',note.text], ['inserted',sentence]);
      consumed+=Array.from(rest.slice(0,pos+wire.length)).length;
      rest = rest.slice(pos+wire.length);
    } else if (note.state === 'pending' || note.state === 'missed') {
      const start = rest.lastIndexOf('[Input ');
      if (start >= 0 && wire.startsWith(rest.slice(start))) rest = rest.slice(0,start);
      else for (let n=1;n<=6 && n<=rest.length;n++) {
        if (rest.endsWith('[Input '.slice(0,n))) { rest=rest.slice(0,-n); break; }
      }
    }
  }
  if (rest.trim()) parts.push(['thought',rest]);
  let index=0;
  for (const [kind,value] of parts) {
    if (kind!=='force' && !value.trim()) continue;
    let node=timeline.children[index++];
    if (node?.dataset.kind !== kind) {
      const next=document.createElement(kind==='force'||kind==='user'?'div':'details');
      next.dataset.kind=kind;
      next.className=kind==='user'?'msg user live-user-input':'thinking-box thinking-details';
      const label=document.createElement(kind==='user'?'span':'summary');
      label.textContent=kind==='user'?'USER':kind==='inserted'?'강제 입력된 사고':'THINKING';
      if (kind==='user') label.className='role';
      else next.open=true;
      if (kind==='force') {
        const start=document.createElement('div'), body=document.createElement('div'), end=document.createElement('div');
        start.textContent='<강제된 사고>'; end.textContent='<종료>'; body.style.whiteSpace='pre-wrap';
        next.append(start,body,end);
      } else next.append(label,document.createElement('div'));
      if (node) node.replaceWith(next); else timeline.append(next);
      node=next;
    }
    const body=kind==='force'?node.children[1]:node.lastElementChild;
    if (body.textContent!==value) body.textContent=value;
  }
  while (timeline.children.length>index) timeline.lastElementChild.remove();
};

// One settings surface shared by chat and the embedded/standalone escape room.
window.ModelSettings=(()=>{
  let dialog,modelOptions={},active='models',saving=false,modelDirty=false,revision=0,modelRefreshing=false,refreshTimer;
  const ready=new Set(),loading=new Map(),scroll=new Map();
  const titles={models:'모델 설정',connections:'연결 관리'};
  const esc=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  function ensure(){
    if(dialog)return;
    dialog=document.createElement('dialog');dialog.id='model-settings-dialog';dialog.setAttribute('aria-labelledby','model-settings-title');
    dialog.innerHTML=`<header class="model-settings-head"><div><h2 id="model-settings-title">모델·연결 설정</h2><p>PC 또는 API를 선택하고 사용할 모델을 지정합니다.</p></div><button type="button" class="icon-button" data-settings-close aria-label="설정 닫기">×</button></header><div class="model-settings-navigation"><button type="button" data-settings-back hidden>← 모델 설정으로</button></div><div class="model-settings-content">${Object.entries(titles).map(([key,title])=>`<section id="settings-panel-${key}" class="model-settings-panel" aria-label="${title}" hidden></section>`).join('')}</div>`;
    document.body.append(dialog);
    dialog.querySelector('[data-settings-close]').onclick=()=>close();
    dialog.querySelector('[data-settings-back]').onclick=()=>select('models');
    dialog.addEventListener('cancel',event=>{if(isBusy())event.preventDefault();});
    dialog.addEventListener('focusout',()=>refreshWhenIdle());
    dialog.addEventListener('close',()=>{
      revision++;ready.clear();loading.clear();scroll.clear();modelDirty=false;clearTimeout(refreshTimer);
      modelOptions.dispose?.();panel('models').replaceChildren();window.ApiSettings?.release();
    });
  }
  function panel(key){ensure();return dialog.querySelector('#settings-panel-'+key);}
  function isBusy(){return saving||!!window.ApiSettings?.isBusy();}
  function close(){if(isBusy())return false;dialog?.close();return true;}
  function isVisible(key){return !!dialog?.open&&active===key;}
  function refreshWhenIdle(){
    clearTimeout(refreshTimer);refreshTimer=setTimeout(()=>{
      if(!isVisible('models')||!ready.has('models')||!modelDirty||saving||modelRefreshing||document.activeElement?.tagName==='SELECT')return;
      select('models');
    },0);
  }
  async function select(key){
    if(!Object.hasOwn(titles,key))key='models';
    const body=dialog.querySelector('.model-settings-content');scroll.set(active,body.scrollTop);active=key;
    for(const name of Object.keys(titles))panel(name).hidden=name!==key;
    dialog.querySelector('[data-settings-back]').hidden=key==='models';
    body.scrollTop=scroll.get(key)||0;
    const ticket=revision,target=panel(key),refreshing=ready.has(key);
    target.querySelector('[data-settings-load-error]')?.remove();
    try{
      if(!ready.has(key)){
        if(!loading.has(key)){
          const task=(async()=>{
            if(key==='models'){
              const host=document.createElement('div');target.replaceChildren(host);
              host.innerHTML='<p class="help-text" role="status">설정을 불러오는 중…</p>';
              await modelOptions.mount?.(host);
            }else await window.InferenceNetwork.showPanel();
            if(ticket===revision){ready.add(key);if(key==='models')modelDirty=false;}
          })();
          loading.set(key,task);
        }
        await loading.get(key);if(ticket===revision)loading.delete(key);
      }else if(key==='models'&&modelDirty&&!modelRefreshing){
        modelDirty=false;modelRefreshing=true;
        try{await modelOptions.refresh?.(target);}finally{modelRefreshing=false;}
        if(modelDirty)refreshWhenIdle();
      }
    }catch(error){
      if(ticket!==revision)return;loading.delete(key);
      if(refreshing&&key==='models')modelDirty=true;
      else{ready.delete(key);if(key==='models')target.replaceChildren();}
      const failure=document.createElement('div');failure.dataset.settingsLoadError='';target.prepend(failure);
      const notice=document.createElement('p');notice.className='inline-error';notice.setAttribute('role','alert');notice.textContent=error.message;failure.append(notice);
      const retry=document.createElement('button');retry.type='button';retry.className='outline-button';retry.textContent='다시 불러오기';retry.onclick=()=>select(key);failure.append(retry);
    }
  }
  function open(key='models'){ensure();if(!dialog.open)dialog.showModal();return select(['api','pcs'].includes(key)?'connections':key);}
  function renderForm(host,title,description,body,buttons,submit,setup){
    host.innerHTML=`<form class="model-settings-form"><h3>${esc(title)}</h3>${description?`<p class="help-text settings-description">${esc(description)}</p>`:''}${body}<p class="inline-error" data-settings-error role="alert" hidden></p><div class="dialog-footer">${buttons}</div></form>`;
    for(const button of host.querySelectorAll('[data-close]'))button.onclick=()=>close();
    host.querySelector('form').onsubmit=async event=>{
      event.preventDefault();if(saving)return;const button=host.querySelector('[type="submit"]'),error=host.querySelector('[data-settings-error]');
      saving=true;button.disabled=true;error.hidden=true;
      try{await submit(event.currentTarget);saving=false;close();}
      catch(reason){error.textContent=reason.message;error.hidden=false;}
      finally{saving=false;button.disabled=false;}
    };
    setup?.(host);
  }
  return {open,close,panel,isVisible,renderForm,configure:options=>{modelOptions=options;},invalidateModels:()=>{modelDirty=true;refreshWhenIdle();},setSaving:value=>{saving=value;}};
})();
window.InferenceNetwork=(()=>{
  const $=(selector,root=document)=>root.querySelector(selector);
  const esc=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  let localEngines=['illama','ollama','llama'],modelOnlyEngines=[];
  let presetName=name=>name;
  let api,notify,onSelectModel,getLoadOptions,onChange=()=>{},nodes=[],runtimePolling=false,connectionRows=null,profiles=[],selectedConnection='local',connectionModel='',editorKey='',editorRevision=0;
  const modelCache=new Map(),runtimeCache=new Map(),selections=new Map();
  const pcDrafts=new Map();
  const configuredPresets=new Map();
  let localRuntimeChoice='',localRuntimeAction='',localRuntimeError='';
  const resolveConnection=id=>configuredPresets.get(id)||id;
  const nodeName=id=>nodes.find(n=>n.id===id)?.name||id;
  async function list(){nodes=(await api('/api/inference-nodes')).nodes;return nodes;}
  async function models(id,refresh=false){if(refresh)modelCache.delete(id);if(!modelCache.has(id))modelCache.set(id,await api(`/api/inference-nodes/${encodeURIComponent(id)}/models`));return modelCache.get(id);}
  async function connections(refresh=false){
    if(connectionRows&&!refresh)return connectionRows;
    const [pcs,result]=await Promise.all([list(),api('/api/providers')]);profiles=result.providers||[];
    const configuredTypes=new Set(profiles.map(p=>p.type));
    connectionRows=[...pcs.map(n=>({...n,kind:'pc',node_id:n.id})),...profiles.map(p=>({id:'api:'+p.id,name:'API · '+p.name+(p.enabled?'':' · 사용 안 함'),kind:'api',node_id:'local',provider_id:p.id,enabled:p.enabled})),...(result.catalog||[]).filter(p=>!configuredTypes.has(p.id)).map(p=>({id:'preset:'+p.id,name:'API · '+p.name+' · 설정 필요',kind:'api',node_id:'local',provider_type:p.id}))];
    return connectionRows;
  }
  function connectionFor(nodeId,model){return String(model||'').startsWith('api/')?'api:'+model.split('/')[1]:(nodeId||'local');}
  function routeFor(id,model){id=resolveConnection(id);return {node_id:id.startsWith('api:')||id.startsWith('preset:')?'local':id,model};}
  async function connectionModels(id,{discover=false}={}){
    id=resolveConnection(id);
    if(id.startsWith('preset:'))return {models:[],errors:['연결 설정에서 이 공급자의 API 키·주소를 저장하십시오.'],illama_profiles:[]};
    // a connection being created has no saved row to list models from yet (it used to ask the server for 'new:api' and show a 404)
    if(id.startsWith('new:'))return {models:[],errors:[],illama_profiles:[]};
    if(!id.startsWith('api:')){const data=await models(id,discover);return {...data,models:data.models.filter(name=>!name.startsWith('api/'))};}
    const providerId=id.slice(4);
    if(discover){const result=await api('/api/providers/discover','POST',{id:providerId});profiles=result.providers;connectionRows=null;modelCache.clear();}
    else if(!connectionRows)await connections();
    const p=profiles.find(row=>row.id===providerId);
    if(!p)return {models:[],errors:['연결을 찾을 수 없습니다. 연결 설정을 확인하십시오.'],illama_profiles:[]};
    return {models:[...new Set([...(p.models||[]),...(p.manualModels||[])])].sort().map(name=>`api/${p.id}/${name}`),errors:p.enabled?[]:['이 연결은 사용 안 함 상태입니다. 연결 설정에서 활성화하십시오.'],illama_profiles:[]};
  }
  function modelLabel(data,name){const preset=(data.illama_profiles||[]).find(p=>p.name===name&&p.is_preset&&p.display_name);if(preset)return preset.display_name;const p=[...(data.illama_profiles||[]),...(data.llama_profiles||[])].filter(p=>p.name===name);return name+(p?.length?(p.some(p=>p.loaded)?' · 준비됨':' · 설치됨'):'');}
  function phaseLabel(state){
    if(state?.phase==='prefill'){
      const fmt=n=>Number.isFinite(n)?new Intl.NumberFormat('ko-KR').format(Math.round(n)):'0';
      const total=Number(state.total||0),done=Number(state.processed||0),pct=Number.isFinite(state.percent)?state.percent:(total>0?Math.round(100*done/total):0);
      const tps=Number.isFinite(state.tps)&&state.tps>0?' · '+state.tps.toFixed(1)+' tok/s':'';
      const cached=Number(state.cached||0)>0?' (캐시 '+fmt(state.cached)+')':'';
      return total>0?`프리필 중 ${fmt(done)} / ${fmt(total)} (${pct}%)${cached}${tps}`:`프리필 중${tps}`;
    }
    return ({waiting:'PC 작업 대기 중',preparing:'모델 상태 확인 중',unloading:'기존 모델 언로드 중',loading:'모델 로드 중',switching:'모델 전환 중',inferencing:'추론 중',processing:'응답 반영 중',error:'모델 호출 오류'})[state?.phase]||'추론 준비 중';
  }
  function progressLabel(state){
    const changing=['unloading','loading','switching'].includes(state?.phase);
    const model=changing?(state.runtime_model||''):state?.model;
    return [phaseLabel(state),state?.node_name||state?.node_id,changing?({ollama:'Ollama',illama:'Illama',llama:'illama',illama:'illama'})[state.engine]:'',presetName(model),state?.phase==='inferencing'&&state.model_reused?'모델 재사용':''].filter(Boolean).join(' · ');
  }
  function activate(id,model,progress=()=>{},loadOptions){
    if(!model)return Promise.resolve();
    const previous=selections.get(id)||Promise.resolve();
    const task=previous.catch(()=>{}).then(async()=>{
      progress('선택한 모델 준비 중…');
      const options=loadOptions??(id==='local'&&getLoadOptions?getLoadOptions():undefined);
      const response=await api(`/api/inference-nodes/${encodeURIComponent(id)}/select`,'POST',{model,...(options!==undefined?{options}: {})});
      const selectedModel=response.model||model;
      if(!response.ready){
        const deadline=Date.now()+1100000;
        while(true){
          const state=await api(`/api/inference-nodes/${encodeURIComponent(id)}/select`);
          if(!state.operation){
            if(state.ready&&state.model===selectedModel)break;
            throw new Error(state.error||'선택한 모델을 준비하지 못했습니다. 연결된 PC에서 상태를 확인해 주세요.');
          }
          if(Date.now()>deadline)throw new Error('모델 전환 대기 시간이 초과되었습니다. 연결된 PC에서 상태를 확인해 주세요.');
          progress(state.progress?progressLabel(state.progress):'모델 전환 중… 큰 모델은 준비에 시간이 걸릴 수 있습니다.');
          await new Promise(resolve=>setTimeout(resolve,1000));
        }
      }
      modelCache.delete(id);progress('선택한 모델 준비됨');
    });
    const tracked=task.finally(()=>{if(selections.get(id)===tracked)selections.delete(id);});
    selections.set(id,tracked);return tracked;
  }
  async function waitForSelections(){await Promise.all([...selections.values()]);}
  function init(options){
    ({api,notify,onSelectModel,getLoadOptions,presetName=name=>name}=options);
    if(options.localEngines)localEngines=options.localEngines;
    modelOnlyEngines=options.modelOnlyEngines||[];
    const updated=value=>{window.ModelSettings.invalidateModels();options.onChange?.(value);};
    onChange=value=>{
      updated(value);
      const message={type:'inference-connections-changed'};
      if(window.parent!==window)window.parent.postMessage(message,location.origin);
      for(const frame of document.querySelectorAll('iframe'))frame.contentWindow?.postMessage(message,location.origin);
    };
    const refreshConnections=async(broadcast)=>{connectionRows=null;modelCache.clear();window.ModelSettings.invalidateModels();try{await list();}catch{}(broadcast?onChange:updated)(nodes);};
    window.addEventListener('api-providers-changed',async event=>{if(event.detail?.changed&&event.detail.profileId&&event.detail.action!=='delete'&&selectedConnection.startsWith('preset:'))configuredPresets.set(selectedConnection,'api:'+event.detail.profileId);await refreshConnections(true);try{if(event.detail?.changed&&event.detail.profileId){selectedConnection=event.detail.action==='delete'?'new':'api:'+event.detail.profileId;if(event.detail.action==='delete')$('#connection-kind').value='api';}await refreshConnectionPicker();if(window.ModelSettings.isVisible('connections'))await showEditor();}catch(error){notify(error.message);}});
    window.addEventListener('message',event=>{
      if(event.origin!==location.origin||event.data?.type!=='inference-connections-changed')return;
      if((window.parent!==window&&event.source===window.parent)||[...document.querySelectorAll('iframe')].some(frame=>event.source===frame.contentWindow))refreshConnections(false);
    });
    window.ModelSettings.panel('connections').innerHTML='<div class="connection-toolbar"><label class="field">연결<select id="connection-picker" aria-label="관리할 연결"></select></label><button type="button" id="connection-add" class="outline-button">＋ 연결 추가</button></div><div id="connection-kind-row" hidden><label class="field">연결 종류<select id="connection-kind"><option value="pc">원격 PC · Ollama / Illama</option><option value="api">API 제공자</option></select></label></div><p id="connection-error" class="inline-error" hidden></p><section id="nodes-dialog"><p id="access-links" class="hint" hidden></p><form id="node-form"><h3>PC 연결 정보</h3><div class="grid two"><label>PC ID<input name="id" placeholder="예: pc-2" pattern="[A-Za-z0-9_-]{1,60}" required></label><label>표시 이름<input name="name" maxlength="100" placeholder="예: 두 번째 PC" required></label></div><label>작업기 주소<input name="base_url" type="url" placeholder="http://100.x.x.x:4178" required></label><p class="hint">원격 PC의 작업기 주소를 등록하십시오. 기본 포트는 4178입니다. 작업기에서 이 중앙 PC의 IP를 허용해야 합니다.</p><p id="node-error" class="error" hidden></p><button class="primary" type="submit">연결 저장</button></form><div id="nodes-list"></div></section><div id="connection-api-editor" hidden></div>';
    bind();
  }
const enginesFor=id=>id==='local'?localEngines:['illama','ollama'];
const engineTitle=engine=>({illama:'Illama',ollama:'Ollama',llama:'illama',illama:'illama'})[engine];
function renderNodes(){
  const selected=nodes.filter(n=>n.id===selectedConnection);
  $('#nodes-list').innerHTML=selected.map(n=>`<div class="node-row"><strong>${esc(n.name)}</strong><small>${esc(n.base_url||'이 PC에 설치된 모델을 한곳에서 관리합니다.')}</small>${n.id==='local'?`<div class="illama-runtime" id="runtime-local"><div id="local-runtime-status" role="status"></div><label>실행할 모델<select id="local-runtime-model" aria-label="로컬 실행 모델"></select></label><p class="hint">모델에 맞는 실행기를 자동으로 사용합니다. 채팅에 사용할 모델은 모델 설정에서 저장하십시오.</p><div id="local-runtime-actions" class="runtime-actions"></div><div id="local-runtime-errors" role="alert"></div></div>`:`<p class="hint">사용할 모델은 모델 설정에서 지정합니다. 아래 제어는 서버를 직접 시작하거나 메모리를 비울 때 사용합니다.</p>${enginesFor(n.id).map(engine=>`<div class="illama-runtime" id="runtime-${esc(n.id)}-${engine}"></div>`).join('')}`}</div>`).join('');
  selected.forEach(n=>n.id==='local'?renderLocalRuntime():enginesFor(n.id).forEach(engine=>renderRuntime(n.id,engine)));
}
function localRuntimeState(){
  const states=enginesFor('local').map(engine=>({engine,state:runtimeCache.get(`local:${engine}`)}));
  const loaded=[],installed=new Set(),errors=[];
  for(const {engine,state:r} of states){
    if(!r)continue;
    if(r.error)errors.push(`${engineTitle(engine)}: ${r.error}`);
    if(engine==='ollama'){
      for(const model of r.models||[])installed.add(model);
      for(const model of r.loaded_models||[])loaded.push({engine,model,name:model});
    }else{
      for(const p of r.profiles||[])installed.add(p.route_model||`${engine}/${p.model}`);
      if(r.loaded&&r.model){const name=(r.profiles||[]).find(p=>p.model===r.model)?.route_model||`${engine}/${r.model}`;installed.add(name);loaded.push({engine,model:r.model,name});}
    }
  }
  // Prefer native Raon registrations over the same unusable Ollama aliases.
  for(const name of [...installed])if(name.startsWith('llama/')){
    installed.delete(name.slice(7));installed.delete(name.slice(7)+':latest');
  }
  const models=[...installed].sort(),pending=states.some(({state})=>!state);
  const operation=localRuntimeAction||states.find(({state})=>state?.operation)?.state.operation;
  return {states,loaded,models,errors,pending,operation};
}
function renderLocalRuntime(){
  const select=$('#local-runtime-model');if(!select)return;
  const r=localRuntimeState(),wanted=localRuntimeChoice||r.loaded[0]?.name||r.models[0]||'';
  // Polling must not replace a dropdown while the user is choosing a model.
  if(document.activeElement!==select){
    const choices=[...r.models];if(wanted&&!choices.includes(wanted))choices.unshift(wanted);
    const options=choices.length?choices.map(name=>`<option value="${esc(name)}">${esc(r.states.flatMap(x=>x.state?.profiles||[]).find(p=>p.route_model===name&&p.is_preset)?.display_name||name.replace(/^(illama|llama|illama)\//,''))}${r.loaded.some(m=>m.name===name)?' · 준비됨':''}</option>`).join(''):`<option value="">${r.pending?'모델 목록 확인 중…':'설치된 모델 없음'}</option>`;
    if(select.innerHTML!==options)select.innerHTML=options;
    select.value=wanted;
  }
  select.disabled=!!r.operation;
  const selected=select.value,ready=r.loaded.length===1&&r.loaded[0].name===selected;
  const protectedModel=r.states.some(({engine,state})=>modelOnlyEngines.includes(engine)&&((state?.profiles||[]).some(p=>p.route_model===selected)||state?.loaded));
  const names={start:'모델 실행 중',load:'모델 로드 중',unload:'모델 해제 중',stop:'서버 종료 중',switch:'모델 전환 중'};
  const label=r.operation?names[r.operation]||'실행 상태 변경 중':r.pending?'상태 확인 중':r.loaded.length?'모델 준비됨':r.states.some(({state})=>state?.online===null)?'일부 연결 확인 실패':'모델 미로드';
  $('#local-runtime-status').innerHTML=`<div class="runtime-heading"><strong>로컬 모델</strong><span class="badge ${r.loaded.length?'escaped':''}">${esc(label)}</span></div><p class="hint">${r.loaded.length?'현재 로드 · '+r.loaded.map(m=>esc(m.name.replace(/^(illama|llama|illama)\//,''))).join(', '):'로드된 모델이 없습니다.'}</p>`;
  const button=(action,label,disabled)=>`<button type="button" data-local-runtime="${action}" aria-label="로컬 ${label}" ${disabled?'disabled':''}>${label}</button>`;
  $('#local-runtime-actions').innerHTML=button('load','모델 실행',!!r.operation||r.pending||!r.models.includes(selected)||ready)
    +button('unload','모델 해제',!!r.operation||r.pending||!r.loaded.length)
    +(protectedModel?'':button('stop','서버 종료',!!r.operation||r.pending||!r.states.some(({state})=>state?.online&&(state.actions||[]).includes('stop'))))
    +button('status','새로고침',!!r.operation);
  const selectedEngine=r.states.find(({state})=>(state?.profiles||[]).some(p=>p.route_model===selected))?.engine||(selected.startsWith('illama/')?'illama':selected.startsWith('llama/')?'llama':'ollama');
  const errors=r.states.filter(({engine,state})=>state?.error&&(state.online===null||engine===selectedEngine)).map(({engine,state})=>`${engineTitle(engine)}: ${state.error}`);
  $('#local-runtime-errors').innerHTML=[...new Set([localRuntimeError,...errors].filter(Boolean))].map(error=>`<p class="error">${esc(error)}</p>`).join('');
}
async function waitLocalRuntime(engine){
  const deadline=Date.now()+1100000;
  while(true){
    await runtimeStatus('local',engine);
    const r=runtimeCache.get(`local:${engine}`);
    if(!r.operation){
      if(!r.managed||r.online===null||r.error)throw new Error(r.error||'로컬 실행 상태를 확인하지 못했습니다.');
      return r;
    }
    if(Date.now()>deadline)throw new Error('로컬 실행 작업 대기 시간이 초과되었습니다.');
    await new Promise(resolve=>setTimeout(resolve,500));
  }
}
async function controlLocalRuntime(action){
  if(localRuntimeAction)return;
  localRuntimeError='';
  if(action==='status'){await nodeRuntimeStatus('local');return;}
  const model=$('#local-runtime-model')?.value||'';
  localRuntimeAction=action;renderLocalRuntime();
  try{
    if(action==='load'){
      await activate('local',model);
      notify('선택한 로컬 모델이 준비되었습니다.');
    }else{
      await nodeRuntimeStatus('local');
      const r=localRuntimeState();
      if(r.states.some(({state})=>state?.operation))throw new Error('진행 중인 모델 작업이 끝난 뒤 다시 시도하십시오.');
      for(const {engine,state} of r.states){
        if(!state?.managed||state.online!==true||action==='stop'&&modelOnlyEngines.includes(engine))continue;
        const targets=action==='stop'?(state.actions||[]).includes('stop')?['']:[]
          :engine==='ollama'?(state.loaded_models||[]):state.loaded?['']:[];
        for(const target of targets){
          await api(`/api/inference-nodes/local/${engine}/${action}`,'POST',{[engine==='ollama'?'model':'profile']:target});
          const after=await waitLocalRuntime(engine);
          if(action==='stop'?after.online!==false:engine==='ollama'?(after.loaded_models||[]).includes(target):after.loaded)
            throw new Error('로컬 모델 해제 완료를 확인하지 못했습니다.');
        }
      }
      await nodeRuntimeStatus('local');
      if(localRuntimeState().states.some(({state})=>!state?.managed||state.online===null))throw new Error('확인 가능한 실행 작업은 완료했지만 일부 연결 상태를 확인하지 못했습니다.');
      notify(action==='stop'?'로컬 모델 서버를 종료했습니다.':'로컬 모델을 메모리에서 해제했습니다.');
    }
    modelCache.delete('local');onChange(nodes);
  }catch(error){localRuntimeError=error.message;notify(error.message);}
  finally{await nodeRuntimeStatus('local');localRuntimeAction='';renderLocalRuntime();}
}
function runtimeSelection(id,engine){
  const r=runtimeCache.get(`${id}:${engine}`)||{};
  if(engine!=='ollama')return (r.profiles||[]).find(p=>`${engine}/${p.model}`===connectionModel)?.id||r.profile||(r.profiles||[])[0]?.id||'';
  return connectionModel&&!connectionModel.startsWith('illama/')&&!connectionModel.startsWith('llama/')&&!connectionModel.startsWith('api/')?connectionModel:(r.loaded_models||[])[0]||(r.models||[])[0]||'';
}
function renderRuntime(id,engine){
  const target=$(`#runtime-${id}-${engine}`);if(!target)return;
  const r=runtimeCache.get(`${id}:${engine}`),title=engineTitle(engine);
  if(!r){target.innerHTML=`<strong>${title}</strong><button data-runtime="status" data-node="${esc(id)}" data-engine="${engine}">상태 확인</button>`;return;}
  const names={start:'서버 시작 중',stop:'서버 종료 중',load:'모델 로드 중',unload:'모델 해제 중',switch:'모델 전환 중'};
  const selected=runtimeSelection(id,engine),loaded=r.loaded_models||[],working=enginesFor(id).some(e=>runtimeCache.get(`${id}:${e}`)?.operation);
  const isLoaded=engine==='ollama'?loaded.includes(selected):engine==='llama'?r.loaded&&r.profile===selected:r.loaded;
  const button=(action,label,disabled)=>`<button data-runtime="${action}" data-node="${esc(id)}" data-engine="${engine}" aria-label="${esc(nodeName(id))} ${title} ${label}" ${disabled?'disabled':''}>${label}</button>`;
  const targetModel=engine!=='ollama'?(r.profiles||[]).find(p=>p.id===selected)?.model||r.model:selected;
  const canStop=(r.actions||[]).includes('stop');
  target.innerHTML=`<div class="runtime-heading"><strong>${title}</strong><span class="badge ${r.loaded?'escaped':''}">${esc(r.operation?names[r.operation]:r.online===null?'연결 확인 실패':r.online?(r.loaded?'모델 준비됨':'서버 실행 · 모델 미로드'):'서버 꺼짐')}</span></div>${targetModel?`<p class="hint">대상 모델 · ${esc(targetModel)}</p>`:''}${r.managed?`<div class="runtime-actions">${button('start','서버 실행',working||r.online!==false||!r.configured)}${canStop?button('stop','서버 종료',working||r.online!==true):''}${button('load','모델 로드',working||(engine!=='llama'&&r.online!==true)||isLoaded||!targetModel)}${button('unload','모델 해제',working||r.online!==true||!(engine==='ollama'?isLoaded:r.loaded))}${button('status','상태 확인',false)}</div>`:button('status','상태 확인',false)}${r.error?`<p class="error">${esc(r.error)}</p>`:''}`;
}
async function runtimeStatus(id,engine){try{runtimeCache.set(`${id}:${engine}`,await api(`/api/inference-nodes/${id}/${engine}`));}catch(e){runtimeCache.set(`${id}:${engine}`,{managed:false,online:null,error:e.message});}if(id==='local')renderLocalRuntime();else enginesFor(id).forEach(e=>renderRuntime(id,e));}
async function nodeRuntimeStatus(id){await Promise.allSettled(enginesFor(id).map(engine=>runtimeStatus(id,engine)));}
async function showAccessLinks(){
  // Only this PC receives the links; other devices get 403 and the line stays hidden.
  const target=$('#access-links');target.hidden=true;
  try{const data=await api('/api/access');target.textContent=data.lan&&data.urls.length?'다른 기기(휴대폰·다른 PC) 접속 주소: '+data.urls.join('  /  '):data.lan?'다른 기기 주소를 찾지 못했습니다. 이 PC의 IP 주소를 확인하십시오.':'이 앱은 이 PC 전용(--host 127.0.0.1)으로 실행 중입니다.';target.hidden=false;}catch{}
}
async function refreshConnectionPicker(){
  const rows=await connections(true),select=$('#connection-picker');if(!select)return;
  select.innerHTML=rows.map(row=>`<option value="${esc(row.id)}">${esc(row.name)}</option>`).join('')+'<option value="new">＋ 새 연결</option>';
  select.value=rows.some(row=>row.id===selectedConnection)?selectedConnection:'new';
}
async function showEditor(){
  const pcForm=$('#node-form');
  if(editorKey&&!editorKey.startsWith('api:')&&!editorKey.startsWith('preset:')&&editorKey!=='new:api')pcDrafts.set(editorKey,Object.fromEntries(new FormData(pcForm)));
  const ticket=++editorRevision,key=selectedConnection==='new'?'new:'+$('#connection-kind').value:selectedConnection,isApi=key.startsWith('api:')||key.startsWith('preset:')||key==='new:api';
  $('#connection-kind-row').hidden=selectedConnection!=='new';$('#nodes-dialog').hidden=isApi;$('#connection-api-editor').hidden=!isApi;$('#connection-error').hidden=true;
  if(isApi){
    await window.ApiSettings.mount($('#connection-api-editor'),{unified:true,profileId:key.startsWith('api:')?key.slice(4):'',newProfile:key==='new:api'||key.startsWith('preset:'),providerType:key.startsWith('preset:')?key.slice(7):''});
    if(ticket!==editorRevision)return;
    editorKey=key;
    if(onSelectModel){
      const host=$('#connection-api-editor');
      host.querySelector('[data-api-model-picker]')?.remove();
      const box=document.createElement('section');box.dataset.apiModelPicker='';
      box.innerHTML='<label>채팅에 사용할 API 모델<select id="api-chat-model" aria-label="API 모델"></select></label><div class="runtime-actions"><button type="button" data-api-model-refresh>모델 목록 새로고침</button><button type="button" data-api-model-use>이 모델 사용</button></div><p data-api-model-status role="status"></p>';
      host.prepend(box);
      const select=box.querySelector('select'),status=box.querySelector('[data-api-model-status]'),use=box.querySelector('[data-api-model-use]');
      const refresh=async(discover=false)=>{
        const data=await connectionModels(key,{discover});if(ticket!==editorRevision)return;
        const prior=select.value||connectionModel;
        select.replaceChildren(...data.models.map(name=>{const option=document.createElement('option');option.value=name;option.textContent=name.split('/').slice(2).join('/');return option;}));
        if(data.models.includes(prior))select.value=prior;
        use.disabled=!select.value||!!data.errors?.length;
        status.textContent=data.errors?.join(' / ')||(data.models.length?`${data.models.length}개 모델`:'연결을 저장하고 모델을 조회하거나 모델 ID를 추가하십시오.');
      };
      box.querySelector('[data-api-model-refresh]').onclick=()=>refresh(true).catch(error=>status.textContent=error.message);
      use.onclick=async()=>{try{await onSelectModel(select.value);connectionModel=select.value;window.ModelSettings.close();}catch(error){status.textContent=error.message;}};
      await refresh();
    }
    return;
  }
  const form=$('#node-form'),node=nodes.find(row=>row.id===key);form.hidden=key==='local';
  if(editorKey!==key){form.reset();const values=pcDrafts.get(key)||node;for(const name of ['id','name','base_url'])form.elements[name].value=values?.[name]||'';form.elements.id.readOnly=!!node;}
  editorKey=key;renderNodes();showAccessLinks();if(node)await nodeRuntimeStatus(node.id);
}
async function showPanel(){editorKey='';pcDrafts.clear();await refreshConnectionPicker();await showEditor();}
async function openConnection(id='local',model=''){
  selectedConnection=resolveConnection(id)||'new';connectionModel=model;
  if(id==='local'&&model&&(!model.startsWith('api/')||localEngines.includes('illama')&&model.startsWith('illama/')))localRuntimeChoice=model;
  if(window.ModelSettings.isVisible('connections')){await refreshConnectionPicker();return showEditor();}
  await window.ModelSettings.open('connections');
  await refreshConnectionPicker();await showEditor();
}
function open(){return openConnection('local');}

function bind(){
$('#connection-picker').onchange=()=>{if(window.ApiSettings.isBusy()){$('#connection-picker').value=selectedConnection;return;}selectedConnection=$('#connection-picker').value;connectionModel='';showEditor().catch(error=>{const p=$('#connection-error');p.textContent=error.message;p.hidden=false;});};
const editSafely=()=>showEditor().catch(error=>{const p=$('#connection-error');p.textContent=error.message;p.hidden=false;});
$('#connection-add').onclick=()=>{if(window.ApiSettings.isBusy())return;selectedConnection='new';$('#connection-picker').value='new';editSafely();};
$('#connection-kind').onchange=()=>{if(window.ApiSettings.isBusy())return;editSafely();};
$('#nodes-list').onchange=e=>{if(e.target.id==='local-runtime-model'){localRuntimeChoice=e.target.value;localRuntimeError='';renderLocalRuntime();}};
$('#nodes-list').onclick=async e=>{
  const local=e.target.closest('[data-local-runtime]');if(local){await controlLocalRuntime(local.dataset.localRuntime);return;}
  const control=e.target.closest('[data-runtime]');if(control){const id=control.dataset.node,engine=control.dataset.engine,action=control.dataset.runtime;control.disabled=true;try{if(action!=='status'){const selection=runtimeSelection(id,engine);if(action==='load'||(action==='start'&&engine==='llama')){const model=engine!=='ollama'?`${engine}/${(runtimeCache.get(`${id}:${engine}`)?.profiles||[]).find(p=>p.id===selection)?.model||runtimeCache.get(`${id}:${engine}`)?.model||''}`:selection;await activate(id,model);notify('선택한 모델이 준비되었습니다.');}else{await api(`/api/inference-nodes/${id}/${engine}/${action}`,'POST',{[engine!=='ollama'?'profile':'model']:selection});notify(`${engineTitle(engine)} ${ {start:'서버 실행',stop:'서버 종료',unload:'모델 해제'}[action]} 요청을 접수했습니다.`);}modelCache.delete(id);onChange(nodes);}await nodeRuntimeStatus(id);}catch(err){notify(err.message);control.disabled=false;}return;}
};
$('#node-form').onsubmit=async event=>{event.preventDefault();const form=event.currentTarget,button=$('[type="submit"]',form);button.disabled=true;window.ModelSettings.setSaving(true);$('#node-error').hidden=true;try{const data=Object.fromEntries(new FormData(form));await api('/api/inference-nodes','POST',data);selectedConnection=data.id;connectionRows=null;modelCache.clear();await refreshConnectionPicker();onChange(nodes);await showEditor();notify('연결을 저장했습니다. 모델 설정에서 이 PC를 선택할 수 있습니다.');}catch(error){$('#node-error').hidden=false;$('#node-error').textContent=error.message;}finally{button.disabled=false;window.ModelSettings.setSaving(false);}};
setInterval(async()=>{if(runtimePolling||!window.ModelSettings.isVisible('connections')||document.hidden)return;runtimePolling=true;try{await Promise.allSettled(nodes.filter(n=>n.id===selectedConnection).flatMap(n=>enginesFor(n.id).filter(engine=>runtimeCache.get(`${n.id}:${engine}`)?.managed).map(engine=>runtimeStatus(n.id,engine))));}finally{runtimePolling=false;}},4000);

}
return {init,open,openConnection,showPanel,list,models,connections,connectionFor,routeFor,resolveConnection,connectionModels,activate,waitForSelections,modelLabel,phaseLabel,progressLabel};
})();

// The embedded chat loads this script before opening its saved chats.
if (document.getElementById('sendStopBtn')) {
  const measured = value => Number.isFinite(value) && value >= 0;
  const counted = value => Number.isSafeInteger(value) && value >= 0;
  const numberFormat = new Intl.NumberFormat('ko-KR');
  const tokenText = value => counted(value) ? numberFormat.format(value) + '토큰' : '미측정';

  window.generationMetricsText = function generationMetricsText(message) {
    const metrics = message.generation_metrics || {};
    const state = message.generationState;
    const live = state === 'running' || state === 'queued';
    const prog = message.generationProgress;
    if (live && prog && prog.phase === 'prefill' && Number(prog.total || 0) > 0) {
      const done = Number(prog.processed || 0), total = Number(prog.total || 0);
      const pct = Number.isFinite(prog.percent) ? prog.percent : Math.round(100 * done / total);
      const parts = [];
      if (measured(metrics.load_seconds) && metrics.load_seconds >= 0.05) parts.push('모델 적재 ' + metrics.load_seconds.toFixed(1) + '초');
      let pf = `프리필 중 ${numberFormat.format(done)} / ${numberFormat.format(total)} (${pct}%)`;
      if (Number(prog.cached || 0) > 0) pf += ` · 캐시 ${numberFormat.format(prog.cached)}`;
      if (measured(prog.tps) && prog.tps > 0) pf += ` · ${prog.tps.toFixed(1)} tok/s`;
      parts.push(pf);
      return parts.join(' · ');
    }
    const prefill = measured(metrics.prefill_tps) ? metrics.prefill_tps.toFixed(1) + ' tok/s'
      : measured(metrics.prefill_seconds) ? metrics.prefill_seconds.toFixed(2) + '초' : '미측정';
    const decode = measured(metrics.generation_tps) ? metrics.generation_tps.toFixed(1) + ' tok/s' : '미측정';
    const parts = [];
    if (metrics.scope === 'continuation') parts.push('최근 이어쓰기');
    if (measured(metrics.load_seconds) && metrics.load_seconds >= 0.05) parts.push('모델 적재 ' + metrics.load_seconds.toFixed(1) + '초');
    parts.push((message.math_tool_results?.length ? '최근 호출 프리필 ' : '프리필 ') + prefill, '디코드 ' + decode);

    const output = metrics.output_tokens;
    let input = metrics.prompt_tokens;
    let total = metrics.total_tokens;
    let finished = 'total_tokens' in metrics;
    // Older servers saved the cache count only in the last completed request's runtime stats.
    const stats = message === messages.at(-1) ? currentRuntimeStats : null;
    if (!finished && stats && (state === 'completed' || ((!state || state === 'idle') && !isSending)) &&
        counted(input) && counted(output) && input === stats.prompt_tokens && output === stats.output_tokens) {
      const cached = stats.cached_input_tokens;
      // Timed illama saves from this version retained freshly processed input in each bubble.
      const timedLocal = getCurrentMeta()?.model?.startsWith('illama/') && measured(metrics.prefill_seconds);
      if (cached === 0 || (counted(cached) && timedLocal)) {
        input += cached;
        total = input + output;
        finished = true;
      }
    }
    parts.push((live ? '생성 중 ' : '생성 ') + (live && !counted(output) ? '집계 대기' : tokenText(output)));
    if (metrics.injected_tokens > 0) parts.push('추론 중 입력 ' + tokenText(metrics.injected_tokens));
    if (finished) {
      parts.push('입력 ' + tokenText(input));
      const lastCallOnly = message.math_tool_results?.length && !('total_tokens' in metrics);
      parts.push((lastCallOnly ? '최근 호출 합계 ' : '총 ') + tokenText(total));
    } else if (state === 'completed') {
      parts.push('총 미측정');
    }
    return parts.join(' · ');
  };

  window.savedDecodeLimit = () => {
    const n=Number(safeLocalStorageGet('illama-decode-limit'));
    return Number.isInteger(n)&&n>=0&&n<=1000?n:0;
  };

  const METRIC_KV_RE = /^(모델 적재|최근 호출 프리필|프리필|디코드|생성 중|생성|추론 중 입력|입력|최근 호출 합계|총)\s+(.+)$/;

  function renderMetricsSummary(summary, text) {
    if (summary.dataset.lastText === text) return;
    summary.dataset.lastText = text;
    const frag = document.createDocumentFragment();
    const parts = text.split(' · ').filter(Boolean);
    parts.forEach((part, i) => {
      if (i > 0) {
        const sep = document.createElement('span');
        sep.className = 'metrics-sep';
        sep.setAttribute('aria-hidden', 'true');
        sep.textContent = '·';
        frag.appendChild(sep);
      }
      const item = document.createElement('span');
      item.className = 'metrics-item';
      const match = METRIC_KV_RE.exec(part);
      if (match) {
        const k = document.createElement('span');
        k.className = 'metrics-k';
        k.textContent = match[1];
        const v = document.createElement('span');
        v.className = 'metrics-v' + (match[1] === '디코드' && match[2] !== '미측정' ? ' is-accent' : '');
        v.textContent = match[2];
        item.append(k, v);
      } else {
        const v = document.createElement('span');
        v.className = 'metrics-v';
        v.textContent = part;
        item.appendChild(v);
      }
      frag.appendChild(item);
    });
    summary.replaceChildren(frag);
  }

  window.renderDecodeMetrics = function(host,message,last) {
    const text=generationMetricsText(message);
    const local=(getCurrentMeta()?.model || '').startsWith('illama/');
    const m = message.generation_metrics || {};
    const hasDraft = Number.isInteger(m.draft_n) && m.draft_n > 0 && Number.isInteger(m.draft_n_accepted);
    const showCtrl = Boolean(last && local);

    if (!host.querySelector('.metrics-main-row')) {
      const mainRow=document.createElement('div'); mainRow.className='metrics-main-row';
      const summary=document.createElement('div'); summary.className='metrics-summary';
      mainRow.appendChild(summary);
      const specRow=document.createElement('div'); specRow.className='metrics-spec-row'; specRow.hidden=true;
      host.replaceChildren(specRow, mainRow);
    }

    const mainRow = host.querySelector('.metrics-main-row');
    const summary = mainRow.querySelector('.metrics-summary');
    const specRow = host.querySelector('.metrics-spec-row');
    renderMetricsSummary(summary, text);

    function getExtraSlot() {
      const msgEl = host.closest('.msg');
      const actions = msgEl?.querySelector('.msg-actions');
      if (!actions) return null;
      let extra = actions.querySelector('.msg-actions-extra');
      if (!extra) {
        extra = document.createElement('div');
        extra.className = 'msg-actions-extra';
        actions.appendChild(extra);
      }
      return extra;
    }

    function ensureMounted(node, preferFirst) {
      const extra = getExtraSlot();
      const target = extra || mainRow;
      if (node.parentElement !== target) {
        if (preferFirst && target.firstChild) target.insertBefore(node, target.firstChild);
        else target.appendChild(node);
      }
      if (!extra) {
        queueMicrotask(() => {
          const lateExtra = getExtraSlot();
          if (lateExtra && node.isConnected && node.parentElement !== lateExtra) {
            if (preferFirst && lateExtra.firstChild) lateExtra.insertBefore(node, lateExtra.firstChild);
            else lateExtra.appendChild(node);
          }
        });
      }
    }

    function cleanupExtraSlot() {
      const msgEl = host.closest('.msg');
      const extra = msgEl?.querySelector('.msg-actions-extra');
      if (extra && !extra.childElementCount) extra.remove();
    }

    let ctrl = host._tpsCtrl || null;
    if (showCtrl) {
      const currentLimit = (message.tpsLimit ?? savedDecodeLimit()) || 0;
      if (!ctrl) {
        ctrl = document.createElement('span'); ctrl.className='metrics-tps-ctrl';
        const pill = document.createElement('span'); pill.className='metrics-tps-pill';
        const label = document.createElement('span'); label.className='metrics-tps-label'; label.textContent='TPS 상한';
        const input=document.createElement('input'), button=document.createElement('button');
        input.type='number'; input.min='0'; input.max='1000'; input.step='1';
        input.placeholder='무제한';
        input.title='디코드 TPS 상한 (0 또는 빈칸은 무제한)'; input.setAttribute('aria-label',input.title);
        input.value=currentLimit || '';
        button.type='button'; button.textContent='적용'; button.title='TPS 제한 적용';
        async function apply() {
          if (button.disabled) return;
          if (!input.reportValidity()) return;
          const limit=Number(input.value) || 0, chat=currentChatId, job=currentGenerationId;
          button.disabled=true;
          try {
            if (isSending && job) {
              const res=await fetch('/chat_tps',{method:'POST',headers:{'Content-Type':'application/json'},
                body:JSON.stringify({chat_id:chat,generation_id:job,limit})});
              const data=await res.json();
              if (!res.ok) throw new Error(data.error || 'TPS 제한 적용 실패');
            }
            safeLocalStorageSet('illama-decode-limit',String(limit));
            if (chat===currentChatId) setStatus(limit?'디코드 제한 '+limit+' tok/s 적용':'디코드 제한 해제');
          } catch(e) { if (chat===currentChatId) setStatus(e.message); }
          finally { button.disabled=false; }
        }
        input.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();e.stopPropagation();void apply();}};
        button.onclick=apply;
        pill.append(label, input, button);
        const pause=document.createElement('button');
        pause.type='button'; pause.dataset.decodePause='';
        pause.onclick=async()=>{
          if (pause.disabled) return;
          const chat=currentChatId, job=currentGenerationId, paused=pause.getAttribute('aria-pressed')!=='true';
          pause.disabled=true;
          try {
            const res=await fetch('/chat_pause',{method:'POST',headers:{'Content-Type':'application/json'},
              body:JSON.stringify({chat_id:chat,generation_id:job,paused})});
            const data=await res.json();
            if (!res.ok) throw new Error(data.error || '디코드 제어 실패');
            if (job===currentGenerationId && chat===currentChatId) {
              pause.setAttribute('aria-pressed',String(data.paused));
              pause.textContent=data.paused?'재개':'일시정지';
              setStatus(data.paused?'디코드 일시정지':'디코드 재개');
            }
          } catch(e) { if(chat===currentChatId) setStatus(e.message); }
          finally { pause.disabled=false; }
        };
        ctrl.append(pill, pause);
        host._tpsCtrl = ctrl;
      }
      ensureMounted(ctrl, true);
      const pause=ctrl.querySelector('[data-decode-pause]');
      pause.hidden=message.generationState!=='running' || !(message.thinking || message.content || message.decodePaused);
      pause.textContent=message.decodePaused?'재개':'일시정지';
      pause.setAttribute('aria-pressed',String(!!message.decodePaused));
    } else if (ctrl) {
      ctrl.remove();
      host._tpsCtrl = null;
    }

    let specTrigger = host._specTrigger || null;
    if (hasDraft) {
      const pct = (m.draft_n_accepted * 100 / m.draft_n).toFixed(1);
      if (!specTrigger) {
        specTrigger = document.createElement('button');
        specTrigger.type = 'button';
        specTrigger.className = 'metrics-spec-trigger';
        host._specTrigger = specTrigger;
      }
      ensureMounted(specTrigger, false);

      const syncSpecView = () => {
        const isOpen = specRow.dataset.specOpen === 'true';
        specTrigger.setAttribute('aria-expanded', String(isOpen));
        const meanText = Number.isFinite(m.draft_mean_len) ? ` · ${m.draft_mean_len.toFixed(2)}/스텝` : '';
        specTrigger.replaceChildren();
        const tLabel = document.createElement('span');
        tLabel.className = 'metrics-spec-trigger-label';
        tLabel.textContent = '추측 수락';
        const tVal = document.createElement('span');
        tVal.className = 'metrics-spec-trigger-val';
        tVal.textContent = `${pct}%${meanText}`;
        const tCaret = document.createElement('span');
        tCaret.className = 'metrics-spec-trigger-caret';
        tCaret.setAttribute('aria-hidden', 'true');
        tCaret.textContent = isOpen ? '▴' : '▾';
        specTrigger.append(tLabel, tVal, tCaret);
        specTrigger.title = isOpen ? '추측 수락 상세 접기' : '추측 수락 상세 펼치기';

        if (!isOpen) {
          specRow.hidden = true;
          return;
        }

        const posItems = Array.isArray(m.draft_acc_per_pos)
          ? m.draft_acc_per_pos
              .map((v, idx) => Number.isFinite(v) ? { pos: idx + 1, pct: Math.max(0, Math.min(100, Math.round(v * 100))) } : null)
              .filter(Boolean)
          : [];
        let lastNonZero = -1;
        for (let i = posItems.length - 1; i >= 0; i--) {
          if (posItems[i].pct > 0) { lastNonZero = i; break; }
        }
        const trimStart = lastNonZero >= 0 ? lastNonZero + 1 : (posItems.length > 8 ? 0 : posItems.length);
        const zeroTail = posItems.slice(trimStart);
        const showZeros = specRow.dataset.showZeros === 'true';
        const visibleItems = showZeros ? posItems : posItems.slice(0, trimStart);

        specRow.hidden = false;
        const head = document.createElement('div');
        head.className = 'metrics-spec-head';

        const stats = document.createElement('div');
        stats.className = 'metrics-spec-stats';
        const specLabel = document.createElement('span');
        specLabel.className = 'metrics-k';
        specLabel.textContent = '추측 수락';
        const specPct = document.createElement('span');
        specPct.className = 'metrics-spec-pct';
        specPct.textContent = `${pct}%`;
        const specCount = document.createElement('span');
        specCount.className = 'metrics-spec-count';
        specCount.textContent = `(${numberFormat.format(m.draft_n_accepted)}/${numberFormat.format(m.draft_n)})`;
        stats.append(specLabel, specPct, specCount);

        if (Number.isFinite(m.draft_mean_len)) {
          const sep = document.createElement('span');
          sep.className = 'metrics-sep';
          sep.setAttribute('aria-hidden', 'true');
          sep.textContent = '·';
          const meanLabel = document.createElement('span');
          meanLabel.className = 'metrics-k';
          meanLabel.textContent = '평균';
          const meanVal = document.createElement('span');
          meanVal.className = 'metrics-v';
          meanVal.textContent = `${m.draft_mean_len.toFixed(2)}토큰/스텝`;
          stats.append(sep, meanLabel, meanVal);
        }
        head.appendChild(stats);

        if (zeroTail.length > 0) {
          const toggle = document.createElement('button');
          toggle.type = 'button';
          toggle.className = 'metrics-pos-toggle';
          toggle.setAttribute('aria-expanded', String(showZeros));
          const firstPos = zeroTail[0].pos;
          const lastPos = zeroTail[zeroTail.length - 1].pos;
          const rangeText = firstPos === lastPos ? `${firstPos}: 0%` : `${firstPos}~${lastPos}: 0%`;
          toggle.textContent = showZeros ? '0% 접기 ▴' : `${rangeText} ▾`;
          toggle.onclick = (e) => {
            e.stopPropagation();
            specRow.dataset.showZeros = showZeros ? 'false' : 'true';
            syncSpecView();
          };
          head.appendChild(toggle);
        }

        const children = [head];
        if (visibleItems.length > 0) {
          const list = document.createElement('div');
          list.className = 'metrics-pos-list';
          visibleItems.forEach((item) => {
            const chip = document.createElement('span');
            chip.className = 'metrics-pos-chip' + (item.pct === 0 ? ' is-zero' : '');
            chip.style.setProperty('--acc', `${item.pct}%`);
            chip.title = `위치 ${item.pos}: 수락률 ${item.pct}%`;
            const idxEl = document.createElement('span');
            idxEl.className = 'metrics-pos-idx';
            idxEl.textContent = `#${item.pos}`;
            const pctEl = document.createElement('span');
            pctEl.className = 'metrics-pos-pct';
            pctEl.textContent = `${item.pct}%`;
            chip.append(idxEl, pctEl);
            list.appendChild(chip);
          });
          children.push(list);
        }
        specRow.replaceChildren(...children);
      };
      specTrigger.onclick = (e) => {
        e.stopPropagation();
        specRow.dataset.specOpen = specRow.dataset.specOpen === 'true' ? 'false' : 'true';
        syncSpecView();
      };
      syncSpecView();
    } else {
      if (specTrigger) {
        specTrigger.remove();
        host._specTrigger = null;
      }
      specRow.hidden = true;
      specRow.replaceChildren();
    }
    cleanupExtraSlot();
  };

  window.applyGenerationView = function applyGenerationView(generation) {
    const chat = generation.chat;
    if (!chat || chat.id !== currentChatId) return;
    const previous = messages;
    messages = (chat.messages || []).map(normalizeMessage);
    const last = messages.length - 1;
    if (messages[last]?.role === 'assistant') {
      messages[last].pendingInputs = (generation.live_inputs || []).filter(note=>note.state !== 'applied' && note.mode !== 'force');
      messages[last].decodePaused = generation.decode_paused;
      messages[last].tpsLimit = generation.tps_limit;
      messages[last].generationState = generation.state;
      messages[last].generationProgress = generation.progress || null;
    }
    currentRuntimeStats = chat.runtime_stats || null;
    if (generation.active && previous.length === messages.length && messages[last]?.role === 'assistant' &&
        previous.slice(0,last).every((m,i) => m.role === messages[i]?.role && m.content === messages[i]?.content)) {
      updateStreamingMessage(last);
    } else render(false);
    updateHeader(chat);
    renderGpuStatus();
  };

  // The chat button and desktop Enter key use the same submission path.
  let preparingRevision = null;

  window.sendMessage = async function sendMessage() {
    const revision = chatOpenRevision;
    if (isSending || preparingRevision === revision) return;
    const text = inputEl.value.trim();
    if (/^\/강제(?:\s|$)/.test(inputEl.value)) {
      setStatus('/강제는 사고 중에 사용할 수 있습니다.'); return;
    }
    const files = pendingAttachments.slice();
    if (!text && !files.length) {
      if (currentChatId && messages.at(-1)?.role === 'user') {
        return generateAssistantFromCurrentHistory();
      }
      setStatus('보낼 메시지를 입력하십시오.');
      inputEl.focus();
      return;
    }
    if (!validateThinkingInput()) return;

    preparingRevision = revision;
    try {
      setStatus('메시지 전송 준비 중…');
      if (!currentChatId) {
        const chat = await createChatOnServer();
        if (chatOpenRevision !== revision) return;
        currentChatId = chat.id;
        safeLocalStorageSet(LAST_CHAT_KEY, currentChatId);
      }

      const uploaded = [];
      if (files.length) {
        const upload = new AbortController();
        currentController = upload;
        setSending(true);
        setStatus('파일 첨부 중…');
        try {
          for (const file of files) uploaded.push(await uploadAttachment(file, upload.signal));
          if (upload.signal.aborted || chatOpenRevision !== revision) return;
        } finally {
          if (currentController === upload) {
            currentController = null;
            setSending(false);
          }
        }
      }

      inputEl.value = '';
      pendingAttachments = [];
      renderPendingAttachments();
      autoGrowTextarea();
      messages.push({role:'user', content:text, thinking:'', search_results:[], attachments:uploaded});
      render();
      await saveCurrentChat();
    } catch (error) {
      if (error.name !== 'AbortError' && chatOpenRevision === revision) {
        setStatus('메시지 전송 오류');
        addError(String(error));
      }
      return;
    } finally {
      if (preparingRevision === revision) preparingRevision = null;
    }
    if (chatOpenRevision === revision) return generateAssistantFromCurrentHistory();
  };
}
