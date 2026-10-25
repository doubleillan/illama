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
    if(mounted.has(select))return mounted.get(select);
    const button=document.createElement('button');button.type='button';button.className='bounded-select-trigger';
    const label=select.getAttribute('aria-label')||select.closest('label')?.childNodes[0]?.textContent.trim()||'모델 선택';
    button.setAttribute('aria-label',label);button.setAttribute('aria-haspopup','listbox');button.setAttribute('aria-expanded','false');
    const popup=document.createElement('div');popup.className='bounded-select-popup';popup.setAttribute('popover','auto');
    popup.id='bounded-select-'+(++serial);button.setAttribute('aria-controls',popup.id);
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
      for(const target of [window,window.visualViewport].filter(Boolean))for(const event of ['resize','scroll'])target[open?'addEventListener':'removeEventListener'](event,resize,true);
    });
    button.onclick=()=>{if(isOpen()){popup.hidePopover();return;}search.value='';render();popup.showPopover();layout();search.focus({preventScroll:true});};
    search.oninput=render;
    popup.onkeydown=event=>{
      const items=[...list.querySelectorAll('button:not(:disabled)')],index=items.indexOf(document.activeElement);
      if(event.key==='ArrowDown'||event.key==='ArrowUp'){event.preventDefault();items[(index+(event.key==='ArrowDown'?1:-1)+items.length)%items.length]?.focus();}
      if(event.key==='Escape'){event.preventDefault();popup.hidePopover();button.focus();}
      if(event.key==='Enter'&&document.activeElement===search){event.preventDefault();items[0]?.click();}
    };
    select.addEventListener('change',sync);
    new MutationObserver(()=>{sync();if(isOpen()){render();layout();}}).observe(select,{childList:true,subtree:true,attributes:true,attributeFilter:['disabled','selected','hidden']});
    const control={sync,button};mounted.set(select,control);sync();return control;
  }
  function watch(selector){
    const scan=()=>document.querySelectorAll(selector).forEach(attach);scan();
    new MutationObserver(records=>{if(records.some(r=>[...r.addedNodes].some(n=>n.nodeType===1&&(n.matches?.(selector)||n.querySelector?.(selector)))))scan();}).observe(document.body,{childList:true,subtree:true});
  }
  return {attach,watch,geometry,sync:select=>mounted.get(select)?.sync()};
})();
