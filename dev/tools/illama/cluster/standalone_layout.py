"""illama-owned runtime and model paths, with read-only compatibility during model moves."""
from pathlib import Path
import copy
import json
import os
import sys
from functools import lru_cache

source_root = Path(__file__).resolve().parents[3]
if source_root.name in ('dev', '개발'):
    source_root = source_root.parent
ROOT = Path(os.environ.get('ILLAMA_TEST_INSTALL_ROOT') or source_root)


@lru_cache(maxsize=8)
def _rules_snapshot(root, stamp):
    try:
        rows = json.loads((root / 'connection-data/model-locations.json').read_text(encoding='utf-8-sig'))['locations']
        return [(Path(row['old']), root / row['new']) for row in rows]
    except FileNotFoundError:
        ai = root.parent
        return [(ai/'Illama/model-data', root/'models/illama'),
                (ai/'llama.cpp/models', root/'models/llama'),
                (Path(os.environ.get('OLLAMA_MODELS') or Path.home()/'.ollama/models'), root/'models/ollama')]


def _rules_stamp(root):
    try:
        st=(root/'connection-data/model-locations.json').stat()
        return (st.st_size,st.st_mtime_ns)
    except FileNotFoundError:
        return (None,os.environ.get('OLLAMA_MODELS'))


def rules(root=ROOT):
    root=Path(root)
    return list(_rules_snapshot(root,_rules_stamp(root)))


@lru_cache(maxsize=8)
def _rule_prefixes(root, stamp):
    pairs=sorted(_rules_snapshot(root,stamp),key=lambda pair:len(str(pair[0])),reverse=True)
    return tuple((old,new,os.path.normcase(os.path.normpath(str(old))),
                  os.path.normcase(os.path.normpath(str(new)))) for old,new in pairs)


def asset(value, root=ROOT):
    """Prefer the moved asset, retain the original only while that asset has not been moved."""
    if not value:
        return value
    path = Path(str(value).replace('${ILLAMA_ROOT}', str(root)))
    root=Path(root)
    text=os.path.normpath(str(path));key=os.path.normcase(text)
    for old,new,old_key,new_key in _rule_prefixes(root,_rules_stamp(root)):
        if key==old_key or key.startswith(old_key+os.sep):prefix=old_key
        elif key==new_key or key.startswith(new_key+os.sep):prefix=new_key
        else:continue
        relative=Path(text[len(prefix):].lstrip(os.sep))
        moved, original = new / relative, old / relative
        return str(moved if moved.exists() or not original.exists() else original)
    return str(path)


def native_config(cfg, root=ROOT):
    result = copy.deepcopy(cfg)
    result['exe'] = str(root/'bin/illama.exe')
    result['cwd'] = str(root)
    result['lib_dirs'] = [str(root/'runtime/cuda'), str(root/'bin')]
    result['args'] = [asset(v, root) if isinstance(v, str) and (Path(v).is_absolute() or '${ILLAMA_ROOT}' in v) else v
                      for v in result.get('args', [])]
    if result.get('tokenizer'):
        result['tokenizer'] = asset(result['tokenizer'], root)
    result['env'] = {k: asset(v, root) if isinstance(v, str) and (Path(v).is_absolute() or '${ILLAMA_ROOT}' in v) else v
                     for k, v in result.get('env', {}).items()}
    return result


def load_native(path, root=ROOT):
    return native_config(json.loads(Path(path).read_text(encoding='utf-8-sig')), root)


def model_folders(root=ROOT):
    return [(root/'models', 'file')]


def ollama_stores(root=ROOT):
    # Manifest registrations stay stable while weights live in named model folders.
    return [root/'models/.registry/ollama-legacy', root/'models/.registry/ollama']


def engine_env(root=ROOT, performance=None):
    env = dict(os.environ)
    if performance is None:
        try:
            performance = json.loads((root/'connection-data/connections.json').read_text(encoding='utf-8-sig')).get('inference_optimizations') is True
        except (OSError, ValueError):
            performance = False
    value = '1' if performance is True else '0'
    for name in ('ILLAMA_CLUSTER_LOCAL_SHM', 'ILLAMA_CLUSTER_RETAINED_KV', 'ILLAMA_CLUSTER_ASYNC_KV', 'ILLAMA_CLUSTER_FUSED_CONTROL'):
        env.setdefault(name, value)
    env['PATH'] = os.pathsep.join([str(root/'runtime/cuda'), str(root/'bin'), env.get('PATH', '')])
    return env


def stage_profile(cfg, root=ROOT):
    result = copy.deepcopy(cfg)
    result['engine'] = str(root/'bin/illama.exe')
    for key in ('model', 'tokenizer', 'ranked', 'draft-sidecar'):
        if result.get(key): result[key] = asset(result[key], root)
    result['engram'] = [asset(value, root) for value in result.get('engram', [])]
    return result


def contain_process(proc):
    """Tie a child process (and its descendants) to this host's lifetime on Windows via KILL_ON_JOB_CLOSE."""
    if os.name != 'nt' or proc is None:
        return False
    try:
        app_dir = str(ROOT / 'app')
        if app_dir not in sys.path:
            sys.path.append(app_dir)
        from serve.winjob import contain
        return contain(proc)
    except Exception:
        return False
