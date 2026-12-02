'use strict';
// A native select remains the value/event source; its popup is sized to the viewport.
window.BoundedSelect=(()=>{
  let serial=0;
  const mounted=new WeakMap();
  function geometry(rect,viewport){
    const {width,height,left=0,top=0}=viewport,margin=Math.min(24,height*.06,width*.06),gap=6;
    const above=Math.max(0,rect.top-top-margin-gap),below=Math.max(0,top+height-margin-rect.bottom-gap);
    const down=below>=above,room=down?below:above;
    const h=Math.max(0,Math.min(360,height*.46,room)),w=Math.max(0,Math.min(Math.max(rect.width,280),width-margin*2));
    return {width:w,height:h,left:Math.max(left+margin,Math.min(rect.left,left+width-margin-w)),top:down?rect.bottom+gap:rect.top-gap-h};
  }
  function attach(select){
    const existing=mounted.get(select);
    if(existing){
      if((!existing.button.isConnected||!existing.popup.isConnected)&&select.isConnected){
        select.after(existing.button,existing.popup);
        existing.sync();
      }
      return existing;
    }
    const button=document.createElement('button');button.type='button';button.className='bounded-select-trigger';
    const label=select.getAttribute('aria-label')||select.closest('label')?.childNodes[0]?.textContent.trim()||'모델 선택';
    button.setAttribute('aria-label',label);button.setAttribute('aria-haspopup','listbox');button.setAttribute('aria-expanded','false');
    const popup=document.createElement('div');popup.className='bounded-select-popup';popup.setAttribute('popover','auto');
    popup.id='bounded-select-'+(++serial);button.setAttribute('aria-controls',popup.id);
    // Native invoker association prevents light-dismiss from closing before the same click reopens.
    button.popoverTargetElement=popup;button.popoverTargetAction='toggle';
    const search=document.createElement('input');search.type='search';search.placeholder='목록 검색';search.setAttribute('aria-label',label+' 검색');
    const list=document.createElement('div');list.className='bounded-select-options';list.setAttribute('role','listbox');list.setAttribute('aria-label',label);
    popup.append(search,list);select.after(button,popup);select.style.display='none';select.tabIndex=-1;select.setAttribute('aria-hidden','true');
    const isOpen=()=>popup.matches(':popover-open');
    const sync=()=>{button.textContent=select.selectedOptions[0]?.textContent||'모델 선택';button.disabled=select.disabled;};
    function layout(){
      if(!select.isConnected||!button.getClientRects().length){popup.hidePopover();return;}
      const vv=window.visualViewport;
      const g=geometry(button.getBoundingClientRect(),{width:vv?.width||innerWidth,height:vv?.height||innerHeight,left:vv?.offsetLeft||0,top:vv?.offsetTop||0});
      Object.assign(popup.style,{width:g.width+'px',height:g.height+'px',left:g.left+'px',top:g.top+'px'});
    }
    function render(){
      const q=search.value.toLocaleLowerCase();list.replaceChildren();
      for(const option of select.options){
        if(option.hidden||!option.value||!option.textContent.toLocaleLowerCase().includes(q))continue;
        const item=document.createElement('button');item.type='button';item.setAttribute('role','option');item.textContent=option.textContent;
        item.setAttribute('aria-selected',String(option.selected));item.disabled=option.disabled;
        item.onclick=()=>{select.value=option.value;sync();popup.hidePopover();button.focus();select.dispatchEvent(new Event('change',{bubbles:true}));};list.append(item);
      }
      if(!list.children.length){const empty=document.createElement('p');empty.textContent='표시할 항목이 없습니다.';list.append(empty);}
    }
    const resize=()=>{if(isOpen())layout();};
    popup.addEventListener('toggle',()=>{
      const open=isOpen();button.setAttribute('aria-expanded',String(open));
      if(open){layout();search.focus({preventScroll:true});}
      for(const target of [window,window.visualViewport].filter(Boolean))for(const event of ['resize','scroll'])target[open?'addEventListener':'removeEventListener'](event,resize,true);
    });
    popup.addEventListener('beforetoggle',event=>{if(event.newState==='open'){search.value='';render();}});
    search.oninput=render;
    popup.onkeydown=event=>{
      const items=[...list.querySelectorAll('button:not(:disabled)')],index=items.indexOf(document.activeElement);
      if(event.key==='ArrowDown'||event.key==='ArrowUp'){event.preventDefault();items[(index+(event.key==='ArrowDown'?1:-1)+items.length)%items.length]?.focus();}
      if(event.key==='Escape'){event.preventDefault();popup.hidePopover();button.focus();}
      if(event.key==='Enter'&&document.activeElement===search){event.preventDefault();items[0]?.click();}
    };
    select.addEventListener('change',sync);
    new MutationObserver(()=>{sync();if(isOpen()){render();layout();}}).observe(select,{childList:true,subtree:true,attributes:true,attributeFilter:['disabled','selected','hidden']});
    const control={sync,button,popup};mounted.set(select,control);sync();return control;
  }
  function watch(selector){
    const scan=()=>document.querySelectorAll(selector).forEach(attach);scan();
    new MutationObserver(records=>{if(records.some(r=>[...r.addedNodes].some(n=>n.nodeType===1&&(n.matches?.(selector)||n.querySelector?.(selector)))))scan();}).observe(document.body,{childList:true,subtree:true});
  }
  return {attach,watch,geometry,sync:select=>mounted.get(select)?.sync()};
})();

document.addEventListener('DOMContentLoaded',()=>{
  const details=document.getElementById('settingsDetails');
  if(!details||document.getElementById('summaryModelChip'))return;
  const summary=details.querySelector(':scope > summary'),grid=details.querySelector('.settings-grid');
  const modelSelect=document.getElementById('modelSelect'),themeSelect=document.getElementById('themeSelect');
  const systemPromptInput=document.getElementById('systemPromptInput'),inputCtxInput=document.getElementById('inputCtxInput'),numPredictInput=document.getElementById('numPredictInput');
  const modelRunSettings=document.getElementById('modelRunSettings'),thinkingNote=document.getElementById('thinkingNote'),thinkingSelect=document.getElementById('thinkingSelect');
  const keepScrollToggle=document.getElementById('keepScrollToggle'),webSearchToggle=document.getElementById('webSearchToggle');
  if(!summary||!grid||!modelSelect||!themeSelect||!systemPromptInput||!inputCtxInput||!numPredictInput||!modelRunSettings||!thinkingNote||!thinkingSelect||!keepScrollToggle||!webSearchToggle)return;
  summary.innerHTML='<span class="summary-left"><span class="summary-title">모델 / 설정</span><span id="summaryModelChip" class="summary-chip">모델 확인 중</span><span id="summaryThinkChip" class="summary-chip">사고: 기본값</span><span id="summaryCtxChip" class="summary-chip">CTX 256K</span></span>';
  const topRow=grid.querySelector('.settings-row');
  if(topRow&&!topRow.querySelector('.preset-Variables-btn')){
    const presetBtn=document.createElement('button');presetBtn.type='button';presetBtn.className='preset-Variables-btn';presetBtn.textContent='프리셋 편집';presetBtn.onclick=()=>{location.href='/manager/#settings';};
    topRow.append(presetBtn);
  }
  const coreGrid=document.createElement('div');coreGrid.className='settings-core-grid';
  const card1=document.createElement('div');card1.className='setting-card';
  const head1=document.createElement('div');head1.className='setting-card-head';
  const title1=document.createElement('span');title1.className='setting-card-title';title1.textContent='사고 강도';
  thinkingNote.removeAttribute('style');thinkingNote.className='setting-note';
  const selectWithUi=el=>{
    const out=[el],next=el.nextElementSibling;
    if(next?.classList?.contains('bounded-select-trigger')){
      out.push(next);
      if(next.nextElementSibling?.classList?.contains('bounded-select-popup'))out.push(next.nextElementSibling);
    }
    return out;
  };
  head1.append(title1,thinkingNote);card1.append(head1,...selectWithUi(thinkingSelect));

  const card2=document.createElement('div');card2.className='setting-card';
  card2.innerHTML='<div class="setting-card-head"><span class="setting-card-title">대화 기능 · 테마</span><span class="setting-note">수학·그래프 도구 자동 호출</span></div><div class="quick-toggles-row"></div>';
  const togglesRow=card2.querySelector('.quick-toggles-row');
  const pill1=document.createElement('label');pill1.className='option-pill';const s1=document.createElement('span');s1.textContent='자동 스크롤';pill1.append(keepScrollToggle,s1);
  const pill2=document.createElement('label');pill2.className='option-pill';const s2=document.createElement('span');s2.textContent='인터넷 검색';pill2.append(webSearchToggle,s2);
  const pill3=document.createElement('label');pill3.className='theme-pill';const s3=document.createElement('span');s3.textContent='테마';pill3.append(s3,themeSelect);
  togglesRow.append(pill1,pill2,pill3);

  const makeCtxCard=(titleText,targetId,inputEl,presets)=>{
    const card=document.createElement('div');card.className='setting-card';
    const head=document.createElement('div');head.className='setting-card-head';
    const title=document.createElement('span');title.className='setting-card-title';title.textContent=titleText;
    const pbox=document.createElement('div');pbox.className='ctx-presets';pbox.dataset.ctxTarget=targetId;
    for(const [val,label] of presets){const b=document.createElement('button');b.type='button';b.className='ctx-preset-btn';b.dataset.val=String(val);b.textContent=label;pbox.append(b);}
    pbox.addEventListener('click',e=>{const btn=e.target.closest('.ctx-preset-btn');if(!btn)return;inputEl.value=btn.dataset.val;inputEl.dispatchEvent(new Event('change',{bubbles:true}));});
    head.append(title,pbox);card.append(head,inputEl);return card;
  };
  const card3=makeCtxCard('입력 컨텍스트 (총 한도)','inputCtxInput',inputCtxInput,[[32768,'32K'],[65536,'64K'],[131072,'128K'],[262144,'256K'],[524288,'512K'],[1048576,'1M']]);
  const card4=makeCtxCard('출력 컨텍스트 (최대 생성)','numPredictInput',numPredictInput,[[2048,'2K'],[4096,'4K'],[8192,'8K'],[16384,'16K'],[32768,'32K']]);
  coreGrid.append(card1,card2,card3,card4);

  const sysDrawer=document.createElement('details');sysDrawer.className='system-prompt-drawer';
  sysDrawer.innerHTML='<summary><span class="system-drawer-title">시스템 프롬프트 (System)</span><span id="systemPromptPreview" class="system-drawer-preview"></span></summary><label class="system-row"></label>';
  sysDrawer.querySelector('.system-row').append(systemPromptInput);

  grid.replaceChildren(topRow,coreGrid,sysDrawer,modelRunSettings);

  const fmtShort=n=>!Number.isFinite(n)||n<=0?'':n>=1048576&&n%1048576===0?(n/1048576)+'M':n>=1024?Math.round(n/1024)+'K':String(n);
  window.updateSettingsSummary=()=>{
    const m=modelSelect.value||'';
    const mc=document.getElementById('summaryModelChip');if(mc)mc.textContent=m?(typeof presetName==='function'?presetName(m):m):'모델 미선택';
    const tc=document.getElementById('summaryThinkChip');if(tc)tc.textContent='사고: '+(thinkingSelect.selectedOptions[0]?.textContent||'기본값');
    const cc=document.getElementById('summaryCtxChip');if(cc&&typeof getMaxCtx==='function'&&typeof getOutputCtx==='function')cc.textContent=`CTX ${fmtShort(getMaxCtx())} · 출력 ${fmtShort(getOutputCtx())}`;
    const sp=document.getElementById('systemPromptPreview');if(sp)sp.textContent=(systemPromptInput.value||'').trim().replace(/\s+/g,' ')||'비어 있음';
    for(const g of document.querySelectorAll('.ctx-presets')){const t=document.getElementById(g.dataset.ctxTarget);if(!t)continue;const cur=Number(t.value);for(const b of g.querySelectorAll('.ctx-preset-btn'))b.classList.toggle('active',Number(b.dataset.val)===cur);}
  };
  for(const el of [modelSelect,thinkingSelect,inputCtxInput,numPredictInput,webSearchToggle,systemPromptInput]){
    el.addEventListener('change',window.updateSettingsSummary);
    el.addEventListener('input',window.updateSettingsSummary);
  }
  new MutationObserver(()=>window.updateSettingsSummary()).observe(thinkingSelect,{childList:true});
  new MutationObserver(()=>window.updateSettingsSummary()).observe(modelSelect,{childList:true});
  let grouping=false;
  new MutationObserver(()=>{
    if(grouping||modelRunSettings.querySelector('.run-section'))return;
    const rows=[...modelRunSettings.querySelectorAll(':scope > label.number-row')];
    if(!rows.length)return;
    grouping=true;
    try{
      const head=modelRunSettings.querySelector(':scope > .run-head');
      const status=head?.querySelector('[role=status]');if(status)status.classList.add('run-status-badge');
      const sec=(title,wide=false)=>{const s=document.createElement('div');s.className='run-section';const h=document.createElement('div');h.className='run-section-title';h.textContent=title;const g=document.createElement('div');g.className=wide?'run-fields-grid wide-fields':'run-fields-grid';s.append(h,g);return {s,g};};
      const core=sec('엔진 메모리 · 컨텍스트 · 배치'),spec=sec('추측 디코딩 (Speculative 가속)'),mod=sec('보조 모듈 · 비전 · 전문가 랭크',true);
      for(const r of rows){
        const k=r.querySelector('[data-k]')?.dataset.k||'';
        if(['draft','dspark','draft-max'].includes(k))spec.g.append(r);
        else if(k.endsWith('-module')||k.startsWith('mmproj-'))mod.g.append(r);
        else core.g.append(r);
      }
      const stages=[],pcCards=[],hiddenStages=document.createElement('div');hiddenStages.hidden=true;
      let inStageGroup=false;
      for(const el of [...modelRunSettings.children]){
        if(el.tagName==='H4'){
          const label=el.textContent.trim();
          inStageGroup=label==='구간별 실행 설정';
          if(inStageGroup){el.remove();continue;}
          const h=document.createElement('div');h.className='run-section-title';h.textContent=label==='PC별 실행 설정'?'PC · 구간별 실행 설정':label;el.replaceWith(h);stages.push(h);
        }else if(el.tagName==='DETAILS'){
          if(!inStageGroup){
            el.removeAttribute('style');el.className='run-stage-details';el.open=true;
            const sum=el.querySelector(':scope > summary'),pcName=(sum?.textContent||'').trim();
            const g=document.createElement('div');g.className='run-fields-grid';
            for(const r of [...el.querySelectorAll(':scope > label.number-row')])g.append(r);
            el.append(g);stages.push(el);
            pcCards.push({pcName,summary:sum,detail:el,stageLabels:[]});
          }else{
            const sumText=(el.querySelector(':scope > summary')?.textContent||'').trim();
            const sep=sumText.indexOf(' · ');
            if(sep>0){
              const idx=sumText.slice(0,sep),after=sumText.slice(sep+3);
              const card=pcCards.find(c=>after.startsWith(c.pcName+' · ')||after===c.pcName);
              if(card){
                const desc=after.slice(card.pcName.length+3);
                card.stageLabels.push(desc?`${idx} ${desc}`:idx);
                if(card.summary)card.summary.textContent=`${card.pcName} · ${card.stageLabels.join(' / ')}`;
                for(const stInp of el.querySelectorAll('[data-k]')){
                  const pcInp=card.detail.querySelector(`[data-k="${CSS.escape(stInp.dataset.k)}"]`);
                  if(pcInp&&pcInp.value===''&&stInp.value!=='')pcInp.value=stInp.value;
                  stInp.value='';
                }
              }
            }
            hiddenStages.append(el);
          }
        }
      }
      const next=[head,core.s];
      if(spec.g.children.length)next.push(spec.s);
      if(mod.g.children.length)next.push(mod.s);
      next.push(...stages);
      if(hiddenStages.children.length)next.push(hiddenStages);
      modelRunSettings.replaceChildren(...next.filter(Boolean));
    }finally{grouping=false;}
  }).observe(modelRunSettings,{childList:true});
  window.updateSettingsSummary();
});
