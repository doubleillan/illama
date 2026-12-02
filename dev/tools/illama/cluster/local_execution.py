"""Plan local execution independently of saved preset row boundaries."""
from pathlib import Path
import hashlib,json,copy

def coalesce(rows):
    out=[]
    for raw in rows:
        row=copy.deepcopy(raw)
        if out and out[-1]['end']==row['start'] and all(out[-1].get(k)==row.get(k) for k in ('pc','model','memory','gpu','structure','expert_placement','engram','expert_rank','execution_settings','stage_overrides')):
            out[-1]['end']=row['end']
            if 'draft_model' in row:out[-1]['draft_model']=row['draft_model']
        else:out.append(row)
    return out

def bundle(rows,resolve,header,directory):
    """Only a complete ordered same-model union. Mixed/repeated/reversed rows retain their execution order."""
    if not rows or any(r['pc']!='local' for r in rows):return None
    first=rows[0]
    if any(any(r.get(k)!=first.get(k) for k in ('memory','gpu','structure','expert_placement','engram','expert_rank','execution_settings','stage_overrides')) for r in rows):return None
    paths=[];next_layer=0;source=None;total=None
    for r in rows:
        if r['start']!=next_layer:return None
        path=resolve(r['model']);h=header(Path(path)) or {}
        # Compact stage metadata is read without payload scans.
        from llama_stages import gguf_meta
        m=gguf_meta(path,{'illama.stage.source_sha256','illama.stage.lo','illama.stage.hi','deepseek41.num_hidden_layers'})
        if not m.get('illama.stage.source_sha256') or [r['start'],r['end']]!=[m.get('illama.stage.lo'),m.get('illama.stage.hi')]:return None
        if source is None:source=m['illama.stage.source_sha256'];total=m.get('deepseek41.num_hidden_layers')
        if source!=m['illama.stage.source_sha256'] or total!=m.get('deepseek41.num_hidden_layers'):return None
        paths.append(str(Path(path).resolve()));next_layer=r['end']
    if next_layer!=total or len(paths)<2:return None
    text='ILLAMA_MODEL_PARTS_V1\n'+'\n'.join(paths)+'\n'
    root=Path(directory);root.mkdir(parents=True,exist_ok=True);p=root/(hashlib.sha256(text.encode()).hexdigest()[:24]+'.illama-ref')
    if not p.exists() or p.read_text(encoding='utf-8')!=text:p.write_text(text,encoding='utf-8')
    return {'path':str(p),'lo':0,'hi':total,'source':source,'files':paths}
