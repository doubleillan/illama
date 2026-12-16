"""Preset resource choices. Paths always belong to the PC executing the row."""
import json
from pathlib import Path

STRUCTURES = ('auto', 'dense', 'moe')

def checked(row):
    result = {}
    for role in ('draft_model','projector'):
        if role in row:
            import preset_modules
            result[role] = preset_modules.checked_reference(row[role],role)
    if 'expert_rank' in row:
        import expert_ranks
        result['expert_rank'] = expert_ranks.checked(row['expert_rank'])
    if 'structure' in row:
        if row['structure'] not in STRUCTURES: raise ValueError('모델 구조는 자동, Dense, MoE 중 하나여야 합니다.')
        result['structure'] = row['structure']
    if 'expert_placement' in row:
        if type(row['expert_placement']) is not bool: raise ValueError('전문가 배치 선택이 올바르지 않습니다.')
        result['expert_placement'] = row['expert_placement']
    if 'engram' in row:
        paths = row['engram']
        if not isinstance(paths, list) or len(paths)>16 or any(not isinstance(p,str) or not p.strip() or len(p)>4096 or any(c in p for c in '\0\t\r\n') for p in paths):
            raise ValueError('Engram 경로 목록이 올바르지 않습니다.')
        result['engram'] = list(dict.fromkeys(paths))
    if 'execution_settings' in row:
        import preset_settings
        # The worker validates its backend-specific subset before constructing argv.
        result['execution_settings']=preset_settings.checked_resource(row['execution_settings'],'moe')
    if 'stage_overrides' in row:
        if not isinstance(row['stage_overrides'],list) or any(k not in row.get('execution_settings',{}) for k in row['stage_overrides']):raise ValueError('구간 설정의 상속 정보가 잘못되었습니다.')
        result['stage_overrides']=list(row['stage_overrides'])
    return result

def expert_enabled(row, head):
    # Old saved layouts keep their execution path until edited with the new controls.
    if 'structure' not in row and 'expert_placement' not in row: return None
    structure = row.get('structure','auto')
    if structure=='auto': structure=head.get('structure','unknown')
    if structure=='unknown' and row.get('expert_placement',True):
        raise ValueError('모델 구조를 자동 판별하지 못했습니다. 이 구간의 Dense/MoE를 직접 선택하십시오.')
    return structure=='moe' and row.get('expert_placement',True)

def quote_args(args):
    # std::quoted on the stage's rows reader, not a shell command.
    return ' '.join(json.dumps(str(a),ensure_ascii=False) for a in args)

def engram_kind(path):
    p=Path(path)
    if p.is_file() and p.suffix.lower()=='.gguf': return 'gguf'
    if p.is_dir() and (any(p.glob('*.safetensors')) or any(p.glob('*.engram')) or (p/'config.json').is_file()): return 'directory'
    return None

def list_engrams(root, known=()):
    """Bounded one-level listing, reads names/stat only, never multi-GB payloads."""
    p=Path(root).expanduser()
    if not p.is_dir(): raise ValueError('Engram 보관 폴더가 없습니다: '+str(p))
    candidates=[p]
    for i,child in enumerate(p.iterdir()):
        if i>=4096: raise ValueError('폴더 항목이 너무 많습니다. 더 작은 Engram 보관 폴더를 선택하십시오.')
        if child.is_dir():
            if engram_kind(child)=='directory':
                candidates.append(child)
            else:
                for j, asset in enumerate(child.iterdir()):
                    if j >= 4096: raise ValueError('Engram 하위 폴더 항목이 너무 많습니다.')
                    if asset.is_file() and asset.suffix.lower()=='.gguf': candidates.append(asset)
        elif child.suffix.lower()=='.gguf': candidates.append(child)
    candidates.extend(Path(x) for x in known)
    assets=[];seen=set()
    for item in candidates:
        try:
            kind=engram_kind(item)
            if not kind:continue
            path=str(item.resolve());key=path.casefold()
            if key in seen:continue
            seen.add(key)
            assets.append({'path':path,'name':item.name,'kind':kind})
        except OSError:continue
    return {'root':str(p.resolve()),'assets':sorted(assets,key=lambda x:x['name'].casefold())}

def resolve_engram(row, backend, fallback=()):
    paths=row.get('engram',list(fallback))
    for value in paths:
        p=Path(value)
        if not p.exists():raise ValueError('Engram 파일 또는 폴더가 없습니다: '+value)
    if backend!='moe' and len(paths)>1: raise ValueError('이 실행 경로는 Engram GGUF 한 개를 선택하십시오.')
    return list(paths)

def llama_row_args(row, head, path=None, moe_tier=None):
    args=['--gpu-layers','99','--gpu',str(row.get('gpu',0))] if row['memory']=='gpu' else ['--gpu','-1']
    if moe_tier in ('dense', 'vram'):
        enabled = False
        args += ['--expert-placement', 'off']
    elif moe_tier in ('moe', 'tier'):
        enabled = True
        args += ['--expert-placement', 'on']
    else:
        enabled=expert_enabled(row,head)
        if enabled: args+=['--expert-placement','on']
    if enabled is not False and row.get('expert_rank') not in (None, '', 'auto', 'none'):
        import expert_ranks
        rank_target = path or row.get('path')
        rank_path = expert_ranks.materialize(row['expert_rank'], 'llama', rank_target, row.get('start'), row.get('end')) if rank_target else expert_ranks.resolve(row['expert_rank'])['path']
        if rank_path:
            if '--expert-placement' not in args and row['memory'] == 'gpu':
                args += ['--expert-placement', 'on']
            args += ['--expert-rank', rank_path]
    if row.get('engram'):
        args+=['--engram-file',resolve_engram(row,'llama')[0]]
    import ram_reserve
    if any(key in row.get('execution_settings',{}) for key in ('ram-margin','ram-margin-gib')):
        args+=['--cache-ram-floor-bytes',str(ram_reserve.reserve_bytes(row['execution_settings']))]
    if row.get('execution_settings'):
        import preset_settings
        values=preset_settings.checked_resource(row['execution_settings'],'llama')
        if 'threads' in values:args+=['--threads',str(values['threads'])]
        for key in preset_settings.EXPERT_POLICY_ENV:
            if key in values and values[key]!='auto':args+=['--'+key,values[key]]
    return args
