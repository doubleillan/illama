"""Preset module references use the shared attachment inventory."""
from pathlib import Path
import model_modules
import copy


def rows_with_modules(rows, legacy=None):
    rows = copy.deepcopy(rows)
    if rows and legacy:
        for key, row in [('projector',rows[0]),('draft_model',rows[-1])]:
            if key in legacy: row.setdefault(key, copy.deepcopy(legacy[key]))
    return rows


def checked_reference(value, role):
    if value == 'none': return value
    if not isinstance(value,dict): raise ValueError('모듈 참조가 올바르지 않습니다.')
    field = 'module' if 'module' in value else 'model'
    if field == 'model' and role == 'projector': raise ValueError('mmproj 파일을 선택하십시오.')
    digest_keys = {'sha256'} if field == 'module' else {'body_sha256','draft_sha256','projector_sha256'}
    if set(value)-{field}-digest_keys or not isinstance(value.get(field),str) or not 0<len(value[field])<=512:
        raise ValueError('모듈 참조가 올바르지 않습니다.')
    # Historical records included content digests. A row selects an inventory
    # entry on its owning PC, including after an in-place module replacement.
    return {field:value[field]}


def pin_row(catalog, value, role):
    value = checked_reference(value,role)
    if value=='none': return value
    if 'module' in value: return pin(catalog,value,'mtp' if role=='draft_model' else 'mmproj')
    donor=catalog.get(value['model'])
    if not donor or not (donor.get('draft_path') or donor.get('mtp')):raise ValueError('선택한 모델에 MTP가 없습니다.')
    return {'model':donor['id']}


def check_positions(rows):
    for i,row in enumerate(rows):
        if i and row.get('projector') not in (None,'none'):
            raise ValueError('mmproj는 입력을 받는 첫 실행 구간에 지정하십시오.')
        if i!=len(rows)-1 and row.get('draft_model') not in (None,'none'):
            raise ValueError('MTP / draft는 마지막 실행 구간에 지정하십시오.')


def module_family(arch):
    if arch in ('qwen4exp','qwen4exp-mtp','qwen4exp-mtp-overlay'):return 'qwen4exp'
    if arch=='gemma4-assistant':return 'gemma4'
    return None


def inventory(catalog, kind="mtp"):
    result=[]
    for row in model_modules.library(catalog)[kind]:
        asset={key:value for key,value in row.items() if not key.startswith('_')}
        result.append(asset)
    return result


def resolve(catalog, reference, kind="mtp"):
    ident = reference.get('module')
    if not isinstance(ident, str):
        raise ValueError(kind.upper()+' 모듈을 선택하십시오.')
    assets=inventory(catalog,kind)
    row = next((row for row in assets if row['id'] == ident), None)
    if row is None or not Path(row['path']).is_file():
        raise ValueError('선택한 '+kind.upper()+' 모듈 파일이 없습니다: ' + ident)
    return row, None


def pin(catalog, reference, kind="mtp"):
    row, _ = resolve(catalog, reference, kind)
    return {'module': row['id']}
