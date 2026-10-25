"""illama-owned runtime and model paths, with read-only compatibility during model moves."""
from pathlib import Path
import copy
import json
import os

ROOT = Path(__file__).resolve().parents[3]


def rules(root=ROOT):
    try:
        rows = json.loads((root / 'connection-data/model-locations.json').read_text(encoding='utf-8-sig'))['locations']
        return [(Path(row['old']), root / row['new']) for row in rows]
    except FileNotFoundError:
        ai = root.parent
        return [(ai/'Strata/model-data', root/'models/strata'),
                (ai/'kllama.cpp/models', root/'models/kllama'),
                (ai/'llama.cpp/models', root/'models/llama'),
                (Path(os.environ.get('OLLAMA_MODELS') or Path.home()/'.ollama/models'), root/'models/ollama')]


def asset(value, root=ROOT):
    """Prefer the moved asset, retain the original only while that asset has not been moved."""
    if not value:
        return value
    path = Path(str(value).replace('${ILLAMA_ROOT}', str(root)))
    for old, new in sorted(rules(root), key=lambda pair: len(str(pair[0])), reverse=True):
        try:
            relative = path.relative_to(old)
        except ValueError:
            try:
                relative = path.relative_to(new)
            except ValueError:
                continue
        moved, original = new / relative, old / relative
        return str(moved if moved.exists() or not original.exists() else original)
    return str(path)


def native_config(cfg, root=ROOT):
    result = copy.deepcopy(cfg)
    result['exe'] = str(root/'build-illama-cuda/illama.exe')
    result['cwd'] = str(root)
    result['lib_dirs'] = [str(root/'runtime/cuda'), str(root/'build-illama-cuda')]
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
    # New files override legacy files with the same model id. Ignore Ollama blobs here;
    # they are discovered with their manifest names and companion metadata separately.
    legacy = [(old, 'strata' if new.name == 'strata' else 'file')
              for old, new in rules(root) if new.name != 'ollama' and root/'models' in new.parents]
    return legacy + [(root/'models', 'file')]


def ollama_stores(root=ROOT):
    moved = root/'models/ollama'
    legacy = next((old for old, new in rules(root) if new == moved), Path.home()/'.ollama/models')
    return list(dict.fromkeys([legacy, moved]))


def engine_env(root=ROOT):
    env = dict(os.environ)
    env['PATH'] = os.pathsep.join([str(root/'runtime/cuda'), str(root/'build-illama-cuda'), env.get('PATH', '')])
    return env


def stage_profile(cfg, root=ROOT):
    result = copy.deepcopy(cfg)
    result['engine'] = str(root/'build-illama-cuda/illama.exe')
    for key in ('model', 'tokenizer', 'ranked', 'draft-sidecar'):
        if result.get(key): result[key] = asset(result[key], root)
    result['engram'] = [asset(value, root) for value in result.get('engram', [])]
    return result
