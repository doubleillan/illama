(() => {
'use strict';
const states=new WeakMap();
const mathOptions={trust:false,maxExpand:500,maxSize:20};
function math(node){
 if(!window.renderMathInElement)return;
 window.renderMathInElement(node,{...mathOptions,delimiters:[{left:'$$',right:'$$',display:true},{left:'\\[',right:'\\]',display:true},{left:'\\(',right:'\\)',display:false},{left:'$',right:'$',display:false}],throwOnError:false,strict:'ignore',macros:{}});
}
function bareFormula(line){
 const formula=line.trim();
 const simple=formula.replace(/\\[a-zA-Z]+/g,'');
 if(!/[=^<>]|\\(?:[dt]?frac|sqrt|sum|prod|int|lim|cdot|times|pm|le|ge|neq)\b/.test(formula))return null;
 if(!/^[\da-zA-Z\s.,+*/^_=()\[\]{}<>|!-]+$/.test(simple)||/(?:==|=>|!=|\|\|)/.test(simple))return null;
 if(/[a-zA-Z]{3,}/.test(simple.replace(/\b(?:sin|cos|tan|log|ln|exp|min|max|lim)\b/g,'')))return null;
 const span=document.createElement('span');
 try{window.katex.render(formula,span,{...mathOptions,displayMode:true,strict:'ignore'});}
 catch{return null;}
 return span;
}
function mathOnOwnLines(target){
 if(!window.katex)return;
 for(const node of [...target.childNodes]){
  if(node.nodeType!==Node.TEXT_NODE)continue;
  const lines=node.textContent.split('\n');
  const result=document.createDocumentFragment();
  let rendered=false;
  lines.forEach((line,index)=>{
   // A text node next to inline math or code can contain just part of a line.
   const wholeLine=(index>0||!node.previousSibling)&&(index<lines.length-1||!node.nextSibling);
   const formula=wholeLine?bareFormula(line):null;
   if(index>0)result.append('\n');
   result.append(formula||line);
   rendered ||= Boolean(formula);
  });
  if(rendered)node.replaceWith(result);
 }
}
function plain(target,text){
 const pieces=text.split(/(`[^`\n]+`)/g);
 for(const [index,part] of pieces.entries()){
  if(!part)continue;
  if(index%2===0){target.append(part);continue;}
  const code=document.createElement('code');code.textContent=part.slice(1,-1);target.append(code);
 }
 math(target);
 mathOnOwnLines(target);
}
function paint(target,text,artifacts,chatId,trace){
 target.replaceChildren();const re=/```([^\n`]*)\n([\s\S]*?)```/g;let p=0,match;
 while((match=re.exec(text))){
  if(match.index>p){const span=document.createElement('span');plain(span,text.slice(p,match.index));target.append(span);}
  const pre=document.createElement('pre');const code=document.createElement('code');code.textContent=match[2];pre.append(code);
  if(['math','latex','tex'].includes(match[1].trim())&&window.katex){try{window.katex.render(match[2],pre,{...mathOptions,displayMode:true,throwOnError:false});}catch{}}
  target.append(pre);p=re.lastIndex;
 }
 if(p<text.length){const span=document.createElement('span');plain(span,text.slice(p));target.append(span);}
 for(const item of (artifacts||[]).slice(0,8)){
  if(!/^[0-9a-f]{64}$/.test(item.id||'')||!chatId)continue;
  const figure=document.createElement('figure');figure.className='math-artifact';const url='/math/artifact?chat_id='+encodeURIComponent(chatId)+'&id='+item.id;
  const image=document.createElement('img');image.src=url;image.alt=item.title||'수학 도구 결과';image.loading='lazy';
  const caption=document.createElement('figcaption');caption.textContent=item.title||'수학 도구 결과';
  const download=document.createElement('a');download.href=url;download.download=(item.title||'drawing')+'.svg';download.textContent='SVG 저장';figure.append(image,caption,download);target.append(figure);
 }
 if(trace?.length){const details=document.createElement('details');details.className='math-tool-trace';const title=document.createElement('summary');title.textContent='수학 도구 실행 내역 · '+trace.length+'회';details.append(title);
  for(const result of trace){const pre=document.createElement('pre');pre.textContent=JSON.stringify(result,null,2);details.append(pre);}target.append(details);}
}
window.LLMMath={render(target,text,artifacts=[],chatId='',trace=[],streaming=false){
 let state=states.get(target);if(!state){state={timer:null,args:null};states.set(target,state);}state.args=[target,text,artifacts,chatId,trace];
 if(streaming){if(!state.timer)state.timer=setTimeout(()=>{state.timer=null;paint(...state.args);},100);if(!target.textContent)target.textContent=text;}
 else{if(state.timer)clearTimeout(state.timer);state.timer=null;paint(...state.args);}
}};
})();
