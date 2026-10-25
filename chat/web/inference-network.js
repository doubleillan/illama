'use strict';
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
  let localEngines=['strata','ollama','kllama'],modelOnlyEngines=[];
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
    if(id.startsWith('preset:'))return {models:[],errors:['연결 설정에서 이 공급자의 API 키·주소를 저장하십시오.'],strata_profiles:[]};
    // a connection being created has no saved row to list models from yet (it used to ask the server for 'new:api' and show a 404)
    if(id.startsWith('new:'))return {models:[],errors:[],strata_profiles:[]};
    if(!id.startsWith('api:')){const data=await models(id,discover);return {...data,models:data.models.filter(name=>!name.startsWith('api/'))};}
    const providerId=id.slice(4);
    if(discover){const result=await api('/api/providers/discover','POST',{id:providerId});profiles=result.providers;connectionRows=null;modelCache.clear();}
    else if(!connectionRows)await connections();
    const p=profiles.find(row=>row.id===providerId);
    if(!p)return {models:[],errors:['연결을 찾을 수 없습니다. 연결 설정을 확인하십시오.'],strata_profiles:[]};
    return {models:[...new Set([...(p.models||[]),...(p.manualModels||[])])].sort().map(name=>`api/${p.id}/${name}`),errors:p.enabled?[]:['이 연결은 사용 안 함 상태입니다. 연결 설정에서 활성화하십시오.'],strata_profiles:[]};
  }
  function modelLabel(data,name){const p=[...(data.strata_profiles||[]),...(data.kllama_profiles||[])].filter(p=>p.name===name);return name+(p?.length?(p.some(p=>p.loaded)?' · 준비됨':' · 설치됨'):'');}
  function phaseLabel(state){return ({waiting:'PC 작업 대기 중',preparing:'모델 상태 확인 중',unloading:'기존 모델 언로드 중',loading:'모델 로드 중',switching:'모델 전환 중',inferencing:'추론 중',processing:'응답 반영 중',error:'모델 호출 오류'})[state?.phase]||'추론 준비 중';}
  function progressLabel(state){
    const changing=['unloading','loading','switching'].includes(state?.phase);
    const model=changing?(state.runtime_model||''):state?.model;
    return [phaseLabel(state),state?.node_name||state?.node_id,changing?({ollama:'Ollama',strata:'Strata',kllama:'kllama.cpp',illama:'illama'})[state.engine]:'',model,state?.phase==='inferencing'&&state.model_reused?'모델 재사용':''].filter(Boolean).join(' · ');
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
    ({api,notify,onSelectModel,getLoadOptions}=options);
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
    window.ModelSettings.panel('connections').innerHTML='<div class="connection-toolbar"><label class="field">연결<select id="connection-picker" aria-label="관리할 연결"></select></label><button type="button" id="connection-add" class="outline-button">＋ 연결 추가</button></div><div id="connection-kind-row" hidden><label class="field">연결 종류<select id="connection-kind"><option value="pc">원격 PC · Ollama / Strata</option><option value="api">API 제공자</option></select></label></div><p id="connection-error" class="inline-error" hidden></p><section id="nodes-dialog"><p id="access-links" class="hint" hidden></p><form id="node-form"><h3>PC 연결 정보</h3><div class="grid two"><label>PC ID<input name="id" placeholder="예: pc-2" pattern="[A-Za-z0-9_-]{1,60}" required></label><label>표시 이름<input name="name" maxlength="100" placeholder="예: 두 번째 PC" required></label></div><label>작업기 주소<input name="base_url" type="url" placeholder="http://100.x.x.x:4178" required></label><p class="hint">원격 PC의 작업기 주소를 등록하십시오. 기본 포트는 4178입니다. 작업기에서 이 중앙 PC의 IP를 허용해야 합니다.</p><p id="node-error" class="error" hidden></p><button class="primary" type="submit">연결 저장</button></form><div id="nodes-list"></div></section><div id="connection-api-editor" hidden></div>';
    bind();
  }
const enginesFor=id=>id==='local'?localEngines:['strata','ollama'];
const engineTitle=engine=>({strata:'Strata',ollama:'Ollama',kllama:'kllama.cpp',illama:'illama'})[engine];
function renderNodes(){
  const selected=nodes.filter(n=>n.id===selectedConnection);
  $('#nodes-list').innerHTML=selected.map(n=>`<div class="node-row"><strong>${esc(n.name)}</strong><small>${esc(n.base_url||'이 PC에 설치된 모델을 한곳에서 관리합니다.')}</small>${n.id==='local'?`<div class="strata-runtime" id="runtime-local"><div id="local-runtime-status" role="status"></div><label>실행할 모델<select id="local-runtime-model" aria-label="로컬 실행 모델"></select></label><p class="hint">모델에 맞는 실행기를 자동으로 사용합니다. 채팅에 사용할 모델은 모델 설정에서 저장하십시오.</p><div id="local-runtime-actions" class="runtime-actions"></div><div id="local-runtime-errors" role="alert"></div></div>`:`<p class="hint">사용할 모델은 모델 설정에서 지정합니다. 아래 제어는 서버를 직접 시작하거나 메모리를 비울 때 사용합니다.</p>${enginesFor(n.id).map(engine=>`<div class="strata-runtime" id="runtime-${esc(n.id)}-${engine}"></div>`).join('')}`}</div>`).join('');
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
  for(const name of [...installed])if(name.startsWith('kllama/')){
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
    const options=choices.length?choices.map(name=>`<option value="${esc(name)}">${esc(name.replace(/^(strata|kllama|illama)\//,''))}${r.loaded.some(m=>m.name===name)?' · 준비됨':''}</option>`).join(''):`<option value="">${r.pending?'모델 목록 확인 중…':'설치된 모델 없음'}</option>`;
    if(select.innerHTML!==options)select.innerHTML=options;
    select.value=wanted;
  }
  select.disabled=!!r.operation;
  const selected=select.value,ready=r.loaded.length===1&&r.loaded[0].name===selected;
  const protectedModel=r.states.some(({engine,state})=>modelOnlyEngines.includes(engine)&&((state?.profiles||[]).some(p=>p.route_model===selected)||state?.loaded));
  const names={start:'모델 실행 중',load:'모델 로드 중',unload:'모델 해제 중',stop:'서버 종료 중',switch:'모델 전환 중'};
  const label=r.operation?names[r.operation]||'실행 상태 변경 중':r.pending?'상태 확인 중':r.loaded.length?'모델 준비됨':r.states.some(({state})=>state?.online===null)?'일부 연결 확인 실패':'모델 미로드';
  $('#local-runtime-status').innerHTML=`<div class="runtime-heading"><strong>로컬 모델</strong><span class="badge ${r.loaded.length?'escaped':''}">${esc(label)}</span></div><p class="hint">${r.loaded.length?'현재 로드 · '+r.loaded.map(m=>esc(m.name.replace(/^(strata|kllama|illama)\//,''))).join(', '):'로드된 모델이 없습니다.'}</p>`;
  const button=(action,label,disabled)=>`<button type="button" data-local-runtime="${action}" aria-label="로컬 ${label}" ${disabled?'disabled':''}>${label}</button>`;
  $('#local-runtime-actions').innerHTML=button('load','모델 실행',!!r.operation||r.pending||!r.models.includes(selected)||ready)
    +button('unload','모델 해제',!!r.operation||r.pending||!r.loaded.length)
    +(protectedModel?'':button('stop','서버 종료',!!r.operation||r.pending||!r.states.some(({state})=>state?.online&&(state.actions||[]).includes('stop'))))
    +button('status','새로고침',!!r.operation);
  const selectedEngine=r.states.find(({state})=>(state?.profiles||[]).some(p=>p.route_model===selected))?.engine||(selected.startsWith('strata/')?'strata':selected.startsWith('kllama/')?'kllama':'ollama');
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
  return connectionModel&&!connectionModel.startsWith('strata/')&&!connectionModel.startsWith('kllama/')&&!connectionModel.startsWith('api/')?connectionModel:(r.loaded_models||[])[0]||(r.models||[])[0]||'';
}
function renderRuntime(id,engine){
  const target=$(`#runtime-${id}-${engine}`);if(!target)return;
  const r=runtimeCache.get(`${id}:${engine}`),title=engineTitle(engine);
  if(!r){target.innerHTML=`<strong>${title}</strong><button data-runtime="status" data-node="${esc(id)}" data-engine="${engine}">상태 확인</button>`;return;}
  const names={start:'서버 시작 중',stop:'서버 종료 중',load:'모델 로드 중',unload:'모델 해제 중',switch:'모델 전환 중'};
  const selected=runtimeSelection(id,engine),loaded=r.loaded_models||[],working=enginesFor(id).some(e=>runtimeCache.get(`${id}:${e}`)?.operation);
  const isLoaded=engine==='ollama'?loaded.includes(selected):engine==='kllama'?r.loaded&&r.profile===selected:r.loaded;
  const button=(action,label,disabled)=>`<button data-runtime="${action}" data-node="${esc(id)}" data-engine="${engine}" aria-label="${esc(nodeName(id))} ${title} ${label}" ${disabled?'disabled':''}>${label}</button>`;
  const targetModel=engine!=='ollama'?(r.profiles||[]).find(p=>p.id===selected)?.model||r.model:selected;
  const canStop=(r.actions||[]).includes('stop');
  target.innerHTML=`<div class="runtime-heading"><strong>${title}</strong><span class="badge ${r.loaded?'escaped':''}">${esc(r.operation?names[r.operation]:r.online===null?'연결 확인 실패':r.online?(r.loaded?'모델 준비됨':'서버 실행 · 모델 미로드'):'서버 꺼짐')}</span></div>${targetModel?`<p class="hint">대상 모델 · ${esc(targetModel)}</p>`:''}${r.managed?`<div class="runtime-actions">${button('start','서버 실행',working||r.online!==false||!r.configured)}${canStop?button('stop','서버 종료',working||r.online!==true):''}${button('load','모델 로드',working||(engine!=='kllama'&&r.online!==true)||isLoaded||!targetModel)}${button('unload','모델 해제',working||r.online!==true||!(engine==='ollama'?isLoaded:r.loaded))}${button('status','상태 확인',false)}</div>`:button('status','상태 확인',false)}${r.error?`<p class="error">${esc(r.error)}</p>`:''}`;
}
async function runtimeStatus(id,engine){try{runtimeCache.set(`${id}:${engine}`,await api(`/api/inference-nodes/${id}/${engine}`));}catch(e){runtimeCache.set(`${id}:${engine}`,{managed:false,online:null,error:e.message});}if(id==='local')renderLocalRuntime();else enginesFor(id).forEach(e=>renderRuntime(id,e));}
async function nodeRuntimeStatus(id){await Promise.allSettled(enginesFor(id).map(engine=>runtimeStatus(id,engine)));}
async function showAccessLinks(){
  // Only this PC receives the links; other devices get 403 and the line stays hidden.
  const target=$('#access-links');target.hidden=true;
  try{const data=await api('/api/access');target.textContent=data.lan&&data.urls.length?'다른 기기(휴대폰·다른 PC)에서 처음 열 주소 · 접속 키 포함: '+data.urls.join('  /  '):data.lan?'다른 기기 주소를 찾지 못했습니다. 접속 키 파일: '+data.file:'이 앱은 이 PC 전용(--host 127.0.0.1)으로 실행 중입니다.';target.hidden=false;}catch{}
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
  const control=e.target.closest('[data-runtime]');if(control){const id=control.dataset.node,engine=control.dataset.engine,action=control.dataset.runtime;control.disabled=true;try{if(action!=='status'){const selection=runtimeSelection(id,engine);if(action==='load'||(action==='start'&&engine==='kllama')){const model=engine!=='ollama'?`${engine}/${(runtimeCache.get(`${id}:${engine}`)?.profiles||[]).find(p=>p.id===selection)?.model||runtimeCache.get(`${id}:${engine}`)?.model||''}`:selection;await activate(id,model);notify('선택한 모델이 준비되었습니다.');}else{await api(`/api/inference-nodes/${id}/${engine}/${action}`,'POST',{[engine!=='ollama'?'profile':'model']:selection});notify(`${engineTitle(engine)} ${ {start:'서버 실행',stop:'서버 종료',unload:'모델 해제'}[action]} 요청을 접수했습니다.`);}modelCache.delete(id);onChange(nodes);}await nodeRuntimeStatus(id);}catch(err){notify(err.message);control.disabled=false;}return;}
};
$('#node-form').onsubmit=async event=>{event.preventDefault();const form=event.currentTarget,button=$('[type="submit"]',form);button.disabled=true;window.ModelSettings.setSaving(true);$('#node-error').hidden=true;try{const data=Object.fromEntries(new FormData(form));await api('/api/inference-nodes','POST',data);selectedConnection=data.id;connectionRows=null;modelCache.clear();await refreshConnectionPicker();onChange(nodes);await showEditor();notify('연결을 저장했습니다. 모델 설정에서 이 PC를 선택할 수 있습니다.');}catch(error){$('#node-error').hidden=false;$('#node-error').textContent=error.message;}finally{button.disabled=false;window.ModelSettings.setSaving(false);}};
setInterval(async()=>{if(runtimePolling||!window.ModelSettings.isVisible('connections')||document.hidden)return;runtimePolling=true;try{await Promise.allSettled(nodes.filter(n=>n.id===selectedConnection).flatMap(n=>enginesFor(n.id).filter(engine=>runtimeCache.get(`${n.id}:${engine}`)?.managed).map(engine=>runtimeStatus(n.id,engine))));}finally{runtimePolling=false;}},4000);

}
return {init,open,openConnection,showPanel,list,models,connections,connectionFor,routeFor,resolveConnection,connectionModels,activate,waitForSelections,modelLabel,phaseLabel,progressLabel};
})();
