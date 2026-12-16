"""Preset-scoped resource settings. Shared model geometry never belongs to a PC row."""
import copy,math

RESOURCE_BOUNDS={'threads':(1,1024),'arena-gib':(0,1e6),'ram-margin-gib':(.1,256),
 'slots-gib':(-1,1e6),'vram-margin-gib':(.1,256),'engram-cache-mib':(0,2147483647),
 'pcie-frac':(0,1),'tier-batch-pcie':(0,1)}
RESOURCE_BOOLS=('ram-dynamic','vram-dynamic','vram-phase')
EXPERT_POLICIES=('auto','frequency','lru','fixed')
EXPERT_POLICY_ENV={'expert-vram-policy':'ILLAMA_EXPERT_VRAM_POLICY',
                   'expert-ram-policy':'ILLAMA_EXPERT_RAM_POLICY'}

def checked_expert_policy(key,value):
    if value not in EXPERT_POLICIES:raise ValueError(key+' must be auto, frequency, lru or fixed')
    return value

def expert_policy_environment(settings,env):
    for key,name in EXPERT_POLICY_ENV.items():
        if key in settings:env[name]=checked_expert_policy(key,settings[key])
    return env

def checked_resource(values,kind):
    if not isinstance(values,dict):raise ValueError('구간 설정은 객체여야 합니다.')
    allowed=(set(RESOURCE_BOUNDS)|set(RESOURCE_BOOLS) if kind=='moe' else {'threads','ram-margin-gib','ram-margin'}) | set(EXPERT_POLICY_ENV)
    if 'ram-margin' in values:
        if type(values['ram-margin']) is not bool:raise ValueError('ram-margin는 켜기/끄기여야 합니다.')
    if set(values)-allowed:raise ValueError('이 엔진의 PC 설정에서 지원하지 않는 항목: '+', '.join(sorted(set(values)-allowed)))
    out={}
    for key,v in values.items():
        if key in EXPERT_POLICY_ENV:
            v=checked_expert_policy(key,v)
        elif key in RESOURCE_BOOLS or key=='ram-margin':
            if type(v) is not bool:raise ValueError(key+'는 켜기/끄기여야 합니다.')
        else:
            lo,hi=RESOURCE_BOUNDS[key]
            if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError(key+' 범위가 올바르지 않습니다.')
            if key in ('threads','engram-cache-mib'):
                if int(v)!=v:raise ValueError(key+'는 정수여야 합니다.')
                v=int(v)
        out[key]=v
    return out

def normalize_threads(values, rows):
    """Distributed CPU pools belong to PCs, never individual stage rows.

    An explicit PC value wins. For old settings, migrate the earliest stage's
    value for that PC, then the former shared value. Other resource overrides
    retain their existing per-stage precedence. Never mutate the saved input.
    """
    out=copy.deepcopy(values)
    if len({r['pc'] for r in rows})<2:return out
    for field in ('pc-settings','stage-settings'):
        group=out.get(field,{})
        if not isinstance(group,dict) or any(not isinstance(v,dict) for v in group.values()):
            raise ValueError('프리셋 설정 목록이 올바르지 않습니다.')
    pcs=out.setdefault('pc-settings',{})
    stages=out.get('stage-settings',{})
    for i,row in enumerate(rows):
        pc=pcs.setdefault(row['pc'],{})
        stage=stages.get(str(i),{})
        if 'threads' not in pc and 'threads' in stage:pc['threads']=stage['threads']
    shared=out.pop('threads',None)
    for pc in pcs.values():
        if 'threads' not in pc and shared is not None:pc['threads']=shared
    for stage in stages.values():stage.pop('threads',None)
    for field in ('pc-settings','stage-settings'):
        cleaned={key:value for key,value in out.get(field,{}).items() if value}
        if cleaned:out[field]=cleaned
        else:out.pop(field,None)
    return out

def validate(values,rows,kind):
    pcs={r['pc'] for r in rows};out={}
    for field in ('pc-settings','stage-settings'):
        group=values.get(field,{})
        if not isinstance(group,dict) or len(group)>256:raise ValueError('프리셋 설정 목록이 올바르지 않습니다.')
        cleaned={}
        for key,v in group.items():
            if not isinstance(key,str) or (field=='pc-settings' and key not in pcs) or (field=='stage-settings' and key not in {str(i) for i in range(len(rows))}):
                raise ValueError('현재 프리셋에 없는 PC 또는 구간입니다: '+str(key))
            checked=checked_resource(v,kind)
            if checked:cleaned[key]=checked
        if cleaned:out[field]=cleaned
    normalized=normalize_threads(out | ({'threads': values['threads']} if 'threads' in values else {}), rows)
    return {key:normalized[key] for key in ('pc-settings','stage-settings') if key in normalized}

def apply(rows,settings,kind,pc_defaults=None):
    scoped=validate(settings,rows,kind);out=copy.deepcopy(rows)
    for i,row in enumerate(out):
        value={**(pc_defaults or {}).get(row['pc'],{}),
               **scoped.get('pc-settings',{}).get(row['pc'],{}),
               **{k:settings[k] for k in EXPERT_POLICY_ENV if k in settings},
               **checked_resource(row.get('execution_settings',{}),kind),
               **scoped.get('stage-settings',{}).get(str(i),{})}
        if value:row['execution_settings']=value
        if scoped.get('stage-settings',{}).get(str(i)):row['stage_overrides']=sorted(scoped['stage-settings'][str(i)])
    return out

def view(rows,names,kind):
    return {'distributed':len({r['pc'] for r in rows})>1,'kind':kind,
      'pcs':[{'id':pc,'name':names.get(pc,pc)} for pc in dict.fromkeys(r['pc'] for r in rows)],
      'rows':[{'id':str(i),'pc':r['pc'],'model':r.get('model',''),'start':r['start'],'end':r['end']} for i,r in enumerate(rows)],
      'resource_keys':list(RESOURCE_BOUNDS)+list(RESOURCE_BOOLS) if kind=='moe' else ['threads']}
