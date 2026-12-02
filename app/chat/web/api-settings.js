'use strict';
// Shared by the character app and the standalone mobile UI. Keys never enter localStorage.
window.ApiSettings=(()=>{
  let defaults={},catalog=[];
  const specFor=type=>catalog.find(p=>p.id===type)||catalog.find(p=>p.id==='openai-compatible');
  const protocolLabels={chat:'Chat Completions',responses:'Responses API',perplexity:'Perplexity Agent API',gemini:'Gemini API',anthropic:'Anthropic Messages'};
  const esc=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  let dialog,profiles=[],selected='',busy=false,embedded=false,editorOptions={},editorKey='';
  const drafts=new Map();
  const blankProfile=()=>{
    const type=defaults[editorOptions.providerType]?editorOptions.providerType:'openai-compatible',preset=defaults[type];
    let id=type,n=2;while(profiles.some(p=>p.id===id))id=type+'-'+n++;
    return {type,id:undefined,name:preset[0],baseUrl:preset[1],apiKey:preset[2]?'${ENV:'+preset[2]+'}':'',enabled:true,draftId:id};
  };
  const keyFor=options=>options.unified?(options.newProfile?'new:'+(options.providerType||'openai-compatible'):'profile:'+options.profileId):'default';
  function retainDraft(){if(embedded&&editorOptions.unified&&dialog?.querySelector('form'))drafts.set(editorKey,{dialog,selected});}
  async function request(path,body){
    const response=await fetch(path,{method:body?'POST':'GET',headers:body?{'Content-Type':'application/json','X-Character-Chat':'1','X-API-Settings':'1'}:{},body:body?JSON.stringify(body):undefined,cache:'no-store'});
    const result=await response.json();if(!response.ok||result.error)throw new Error(result.error||'API 설정 요청 실패');return result;
  }
  const field=name=>dialog.querySelector(`[name="${name}"]`);
  function status(message,error=false){const p=dialog.querySelector('.api-status');p.textContent=message;p.dataset.error=String(error);}
  function extendedFields(row){
    const spec=specFor(row.type);
    const select=(name,label,items,value)=>`<label>${label}<select name="${name}">${items.map(([k,v])=>`<option value="${esc(k)}" ${k===value?'selected':''}>${esc(v)}</option>`).join('')}</select></label>`;
    return `<p class="api-help">${esc(spec.note)} ${spec.docs?`<a href="${esc(spec.docs)}" target="_blank" rel="noopener noreferrer">공식 연결 문서</a>`:''}</p>
      ${select('protocol','요청 형식',spec.protocols.map(p=>[p,protocolLabels[p]]),row.protocol||spec.protocol)}
      <div ${row.type==='vertex'?'':'hidden'}>${select('authMode','인증 방식',[['api-key','API 키 / OAuth 액세스 토큰'],['google-adc','Google Application Default Credentials']],row.authMode||'api-key')}</div>
      <details><summary>추가 호환성·모델별 설정</summary>
      ${select('thinking','생각 모드',[['default','공급자 기본값'],['enabled','켜기'],['disabled','끄기']],row.thinking||'default')}
      ${select('streamUsage','스트리밍 사용량',[['default','업체 기본 설정'],['on','사용량 요청'],['off','사용량 요청 생략']],row.streamUsage||'default')}
      ${select('temperatureMode','Temperature 전달',[['default','업체 기본 설정'],['omit','temperature 보내지 않기']],row.temperatureMode||'default')}
      <div ${row.type==='openrouter'?'':'hidden'}><label>OpenRouter 실행 제공업체 고정<input name="providerOrder" value="${esc((row.providerOrder||[]).join(', '))}" placeholder="제공업체 slug, 쉼표로 구분"></label><p class="api-help">지정한 제공업체 순서로 요청하며 다른 제공업체로 자동 전환하지 않습니다. 비워두면 기본 라우팅을 사용합니다.</p></div>
      <div ${row.type==='perplexity'?'':'hidden'}><label><input name="webSearch" type="checkbox" ${row.webSearch?'checked':''}> Perplexity 웹 검색 도구 사용</label><p class="api-help">일반 답변에는 API가 반환한 출처를 함께 저장합니다. JSON 응답에는 출처 문단을 덧붙이지 않습니다.</p></div>
      <label>모델별 설정 · 정확한 모델 ID를 키로 하는 JSON<textarea class="api-model-options" name="modelOptions" spellcheck="false">${esc(JSON.stringify(row.modelOptions||{},null,2))}</textarea></label>
      <p class="api-help">예: {"모델-ID":{"jsonMode":"prompt","reasoningEffort":"high","temperatureMode":"omit","maxOutputTokens":8192}}<br>지원 항목: jsonMode, reasoningEffort, thinking, streamUsage, temperatureMode, maxOutputTokens. 모델별 설정이 공통값보다 우선합니다. 지원하지 않는 생각 옵션은 공급자 기본값으로 두십시오.</p></details>`;
  }
  function updateExtended(row){
    const container=dialog.querySelector('.api-extended');container.innerHTML=extendedFields(row);
    const spec=specFor(row.type);
    dialog.querySelector('[data-api-discover]').textContent=spec.discovery==='manual'?'직접 입력한 모델 저장':'저장 후 모델 목록 조회';
    dialog.querySelector('.api-discovery-note').textContent=editorOptions.unified?'저장한 뒤 모델 선택 화면의 새로고침으로 이 연결의 모델 목록을 확인할 수 있습니다. 모델 ID를 직접 입력할 수도 있습니다.':spec.discovery==='manual'?'이 업체는 모델 ID 직접 입력 방식입니다. 저장 버튼은 외부 API를 호출하지 않습니다.':'목록에 없는 모델은 직접 추가할 수 있습니다. 목록 조회는 실제 대화 성공을 보장하지 않습니다.';
  }
  function render(row){
    selected=row.id||'';
    dialog.innerHTML=`<div class="api-head"><h2>API 연결 설정</h2><button type="button" data-api-close aria-label="API 설정 닫기">닫기</button></div><label>저장된 연결<select name="profile">${profiles.map(p=>`<option value="${esc(p.id)}" ${p.id===selected?'selected':''}>${esc(p.name)}${p.enabled?' · 사용 중':''}</option>`).join('')}<option value="" ${!selected?'selected':''}>＋ 새 연결</option></select></label><form id="api-provider-form"><div class="api-row"><label>연결 ID<input name="id" value="${esc(row.id)}" pattern="[A-Za-z0-9_-]{1,60}" maxlength="60" ${selected?'readonly':''} required></label><label>표시 이름<input name="name" value="${esc(row.name)}" maxlength="100" required></label></div><label>공급자 종류<select name="type">${Object.entries(defaults).map(([k,v])=>`<option value="${k}" ${row.type===k?'selected':''}>${v[0]}</option>`).join('')}</select></label><label>API 기본 주소<input name="baseUrl" type="url" value="${esc(row.baseUrl)}" required></label><label>API 키<input name="apiKey" type="password" autocomplete="new-password" spellcheck="false" value="${esc(row.apiKey?.startsWith('${ENV:')?row.apiKey:'')}" placeholder="${row.apiKey==='********'?'저장됨 · 비워두면 기존 키 유지':'키 · 공식 주소에서는 ${ENV:업체 환경변수}도 가능'}"></label><div class="api-row"><label><input name="enabled" type="checkbox" ${row.enabled?'checked':''}> 이 연결 사용</label><label><input name="clearApiKey" type="checkbox"> 저장된 키 삭제</label></div><p class="api-help">키는 이 앱의 서버 설정 파일에 저장되며 화면에는 가려서 반환됩니다. 두 앱의 설정은 별도입니다. API 주소·종류를 바꿀 때는 키를 다시 입력하십시오.</p><label>모델 ID 직접 추가 · 한 줄에 하나<textarea name="manualModels" spellcheck="false" placeholder="모델 목록을 제공하지 않는 API도 직접 입력해 사용할 수 있습니다.">${esc((row.manualModels||[]).join('\n'))}</textarea></label><details><summary>호환성 설정</summary><label>JSON 응답 방식<select name="jsonMode"><option value="schema" ${row.jsonMode!=='prompt'?'selected':''}>구조화 출력 사용</option><option value="prompt" ${row.jsonMode==='prompt'?'selected':''}>프롬프트로 요청</option></select></label><label>생각 강도 · OpenAI / 호환 API<select name="reasoningEffort">${[['default','공급자 기본값'],['none','없음'],['low','낮음'],['medium','중간'],['high','높음']].map(([k,v])=>`<option value="${k}" ${k===(row.reasoningEffort||'default')?'selected':''}>${v}</option>`).join('')}</select></label><p class="api-help">생각 강도는 지원 모델에만 지정하십시오. API 모델에는 로컬 모델의 생각 모드 스위치를 보내지 않습니다. Anthropic은 JSON을 프롬프트로 요청합니다. 최대 출력 -1은 API에서 4,096토큰으로 적용되며 양수로 직접 지정할 수 있습니다.</p></details><div class="api-actions"><button type="submit">연결 저장</button><button type="button" data-api-discover>저장 후 모델 목록 조회</button><button type="button" data-api-delete ${selected?'':'disabled'}>연결 삭제</button></div><p class="api-status" role="status" aria-live="polite"></p><p class="api-help">목록 조회는 텍스트를 생성하지 않습니다. 조회된 ${(row.models||[]).length}개와 직접 추가한 모델을 모델 선택 화면에서 사용할 수 있습니다.</p></form>`;
    const extended=document.createElement('div');extended.className='api-extended';field('baseUrl').closest('label').after(extended);
    const discoveryNote=document.createElement('p');discoveryNote.className='api-help api-discovery-note';field('manualModels').closest('label').after(discoveryNote);
    field('jsonMode').innerHTML=[['schema','JSON Schema'],['object','JSON 객체'],['prompt','프롬프트로 요청']].map(([k,v])=>`<option value="${k}" ${k===(row.jsonMode||specFor(row.type).jsonMode)?'selected':''}>${v}</option>`).join('');
    field('reasoningEffort').innerHTML=[['default','공급자 기본값'],['none','없음'],['minimal','최소'],['low','낮음'],['medium','중간'],['high','높음'],['xhigh','매우 높음'],['max','최대']].map(([k,v])=>`<option value="${k}" ${k===(row.reasoningEffort||'default')?'selected':''}>${v}</option>`).join('');
    updateExtended(row);
    if(!selected&&row.draftId)field('id').value=row.draftId;
    const close=dialog.querySelector('[data-api-close]');
    if(embedded)close.closest('.api-head').remove();
    else close.onclick=()=>{if(!busy)dialog.close();};
    if(editorOptions.unified){
      field('profile').closest('label').hidden=true;
      dialog.querySelector('[data-api-discover]').hidden=true;
      dialog.querySelector('#api-provider-form > .api-help:last-child').textContent=`이 연결에 저장된 모델 ${(row.models||[]).length}개와 직접 추가한 모델을 선택할 수 있습니다.`;
    }
    field('profile').onchange=()=>render(profiles.find(p=>p.id===field('profile').value)||{type:'openai-compatible',baseUrl:defaults['openai-compatible'][1],enabled:true});
    field('type').onchange=()=>{const type=field('type').value;field('baseUrl').value=defaults[type][1];field('apiKey').value=defaults[type][2]?'${ENV:'+defaults[type][2]+'}':'';field('jsonMode').value=specFor(type).jsonMode;field('reasoningEffort').value='default';updateExtended({type});if(!selected){field('name').value=defaults[type][0];let id=type,n=2;while(profiles.some(p=>p.id===id))id=type+'-'+n++;field('id').value=id;}};
    dialog.querySelector('form').onsubmit=event=>{event.preventDefault();perform('save');};
    dialog.querySelector('[data-api-discover]').onclick=()=>{if(dialog.querySelector('form').reportValidity())perform('discover');};
    dialog.querySelector('[data-api-delete]').onclick=()=>perform('delete');
    retainDraft();
  }
  async function perform(action){
    if(busy)return;
    if(action==='delete'&&!window.confirm(`API 연결 '${profiles.find(p=>p.id===selected)?.name||selected}'을(를) 삭제할까요? 저장된 키와 모델 목록도 함께 삭제됩니다.`))return;
    const values=Object.fromEntries(new FormData(dialog.querySelector('form')));values.enabled=field('enabled').checked;values.clearApiKey=field('clearApiKey').checked;
    values.webSearch=field('webSearch').checked;
    try{values.modelOptions=JSON.parse(values.modelOptions||'{}');}catch{status('모델별 설정의 JSON 문법을 확인하십시오.',true);return;}
    const affectedId=action==='delete'?selected:String(values.id||'');let changed=false;
    busy=true;dialog.querySelectorAll('button,input,select,textarea').forEach(el=>el.disabled=true);
    status(action==='discover'?'설정 저장 후 모델 목록을 조회하고 있습니다…':'저장 중…');
    try{
      let result;
      if(action==='delete'){result=await request('/api/providers/delete',{id:selected});changed=true;}
      else{result=await request('/api/providers',values);changed=true;profiles=result.providers;selected=values.id;if(action==='discover')result=await request('/api/providers/discover',{id:selected});}
      profiles=result.providers;
      if(editorOptions.unified){drafts.delete(editorKey);editorOptions={unified:true,profileId:action==='delete'?'':selected,newProfile:action==='delete'};editorKey=keyFor(editorOptions);}
      const row=profiles.find(p=>p.id===selected)||(!editorOptions.unified&&profiles[0])||blankProfile();render(row);
      status(action==='discover'?(result.message||`${result.models.length}개 모델을 확인했습니다. 모델 설정에서 선택하십시오.`):action==='delete'?'연결을 삭제했습니다.':'연결을 저장했습니다. 모델 설정에서 선택하십시오.');
    }catch(error){
      // Refresh masked state after a successful save followed by a failed discovery.
      const row=profiles.find(p=>p.id===selected);if(row)render(row);
      status(error.message,true);
    }finally{busy=false;dialog.querySelectorAll('button,input,select,textarea').forEach(el=>el.disabled=false);if(!selected)dialog.querySelector('[data-api-delete]').disabled=true;retainDraft();window.dispatchEvent(new CustomEvent('api-providers-changed',{detail:{profileId:affectedId,action,changed}}));}
  }
  async function load(){
    const result=await request('/api/providers');profiles=result.providers;catalog=result.catalog||[];
    if(!catalog.length)throw new Error('업체 목록을 불러오지 못했습니다. 앱 서버를 재시작하십시오.');
    defaults=Object.fromEntries(catalog.map(p=>[p.id,[p.name,p.baseUrl,p.env]]));
    const row=editorOptions.newProfile?blankProfile():editorOptions.profileId?profiles.find(p=>p.id===editorOptions.profileId):profiles[0]||blankProfile();
    if(!row)throw new Error('선택한 API 연결을 찾을 수 없습니다. 연결 목록을 다시 확인하십시오.');
    render(row);
  }
  function release(){
    if(busy)return false;
    if(dialog)dialog.innerHTML='';
    for(const draft of drafts.values())draft.dialog.innerHTML='';
    drafts.clear();profiles=[];selected='';defaults={};catalog=[];editorOptions={};editorKey='';
    return true;
  }
  async function mount(host,options={}){
    if(busy)return;
    const next={unified:options.unified===true,profileId:String(options.profileId||''),newProfile:options.newProfile===true,providerType:String(options.providerType||'')};
    if(next.unified&&!next.profileId)next.newProfile=true;
    const nextKey=keyFor(next);
    if(embedded&&dialog?.parentElement===host&&editorKey===nextKey&&dialog.querySelector('form'))return;
    retainDraft();if(dialog)dialog.remove();
    embedded=true;editorOptions=next;editorKey=nextKey;
    const draft=drafts.get(nextKey);
    if(next.unified&&draft){dialog=draft.dialog;selected=draft.selected;host.appendChild(dialog);return;}
    dialog=document.createElement('div');dialog.id='api-settings-dialog';dialog.className='api-settings-embedded';host.appendChild(dialog);
    dialog.innerHTML='<p class="api-status" role="status" aria-live="polite">API 연결 설정을 불러오는 중…</p>';
    busy=true;
    try{await load();}
    catch(error){dialog.textContent=error.message;throw error;}
    finally{busy=false;}
  }
  async function open(){
    if(window.ModelSettings?.open)return window.ModelSettings.open('api');
    if(busy||dialog?.open)return;
    if(!dialog||embedded){
      if(dialog){release();dialog.remove();}
      embedded=false;editorOptions={};editorKey='';dialog=document.createElement('dialog');dialog.id='api-settings-dialog';document.body.appendChild(dialog);
      dialog.addEventListener('cancel',event=>{if(busy)event.preventDefault();});dialog.addEventListener('close',release);
    }
    busy=true;
    try{await load();dialog.showModal();}
    finally{busy=false;}
  }
  document.addEventListener('click',event=>{if(event.target.closest('[data-api-settings]'))open().catch(error=>window.alert(error.message));});
  return {open,mount,release,isBusy:()=>busy};
})();
