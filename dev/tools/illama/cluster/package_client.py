"""Build a clean, relocatable Windows client without models or user state."""
from pathlib import Path
import argparse
from contextlib import contextmanager
import datetime
import json
import os
import shutil
import subprocess
import tempfile
from standalone_layout import ROOT as INSTALL_ROOT

EXCLUDED_MODULES = {'package_client.py', 'package_release.py', 'package_support.py'}
RESOURCE_SUFFIXES = {'.html', '.js', '.css', '.woff', '.woff2', '.ttf', '.svg', '.png', '.ico'}
PROFILE_FIELDS = {'role', 'model', 'tokenizer', 'engram', 'peer', 'bind', 'port', 'split', 'capacity', 'context',
                  'batch', 'span', 'threads', 'device', 'arena-gib', 'slots-gib', 'vram-margin-gib', 'timeout',
                  'enc-skip', 'async-copy', 'engram-cache', 'engram-cache-mib', 'engram-io', 'speculation',
                  'draft-max', 'draft-confidence', 'draft-sidecar', 'ranked'}


def copy_file(src, dst):
    src, dst = Path(src), Path(dst)
    if not src.is_file(): raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def empty_output(repo, out):
    repo, out = Path(repo).resolve(), Path(out).resolve()
    if out == repo or out in repo.parents:
        raise ValueError('Output must be a new package directory, not the installation or its parent')
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('Output must be empty; existing packages and user files are never overwritten: ' + str(out))
    out.mkdir(parents=True, exist_ok=True)
    return out


@contextmanager
def package_output(repo, output):
    """Publish a complete sibling staging directory; failed attempts are retryable."""
    repo, final = Path(repo).resolve(), Path(output).resolve()
    def validate():
        if final == repo or final in repo.parents:
            raise ValueError('Output must not replace the installation or its parent')
        if final.exists() and (not final.is_dir() or any(final.iterdir())):
            raise ValueError('Output must be empty; existing files are never overwritten: ' + str(final))
    validate()
    final.parent.mkdir(parents=True, exist_ok=True)
    lock = final.with_name('.'+final.name+'.packaging.lock')
    # Exclusive creation also protects two calls using the same default timestamp.
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    staging = None
    try:
        validate()
        staging = Path(tempfile.mkdtemp(prefix='.'+final.name+'.building-', dir=final.parent)).resolve()
        yield staging
        validate()
        if final.exists(): final.rmdir()  # Only an empty directory; never recursively remove the destination.
        staging.rename(final)  # Windows refuses an existing target: no overwrite if another writer raced us.
        staging = None
    finally:
        try:
            if staging is not None:
                resolved = staging.resolve()
                if resolved.parent != final.parent or not resolved.name.startswith('.'+final.name+'.building-'):
                    raise RuntimeError('Refusing to remove an unexpected staging path')
                shutil.rmtree(resolved)
        finally:
            os.close(fd)
            lock.unlink()


def default_output(repo, kind):
    return Path(repo) / 'dist' / ('illama-' + kind + '-' + datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))


def runtime_modules(src):
    # Includes lazy imports without maintaining a second, stale list of modules.
    return sorted(p for p in Path(src).glob('*.py')
                  if not p.name.startswith(('test_', 'make_')) and p.name not in EXCLUDED_MODULES)


def copy_resources(src, dst):
    for path in Path(src).rglob('*'):
        if path.is_file() and (path.suffix.lower() in RESOURCE_SUFFIXES or path.name.upper().startswith(('LICENSE', 'NOTICE'))):
            copy_file(path, Path(dst) / path.relative_to(src))


def profile_template(source):
    # Allowlist fields instead of guessing every possible name for a credential.
    cfg = {key: value for key, value in source.items() if key in PROFILE_FIELDS}
    for key in ('model', 'tokenizer', 'ranked', 'draft-sidecar'):
        if key in cfg: cfg[key] = ''
    cfg['engram'] = []
    cfg['engine'] = '../../../../../bin/illama.exe'
    if 'peer' in cfg: cfg['peer'] = 'SET_WORKER_IP'
    if 'bind' in cfg: cfg['bind'] = '127.0.0.1'
    cfg['prefix-dir'] = '../prefixes'
    return cfg


def write_launchers(out):
    prefix = ('@echo off\nsetlocal\nchcp 65001 >nul\ncd /d "%~dp0"\n'
              'set "ILLAMA_PY=%~dp0runtime\\python\\python.exe"\n'
              'if not exist "%ILLAMA_PY%" set "ILLAMA_PY=python"\n'
              'set "PATH=%~dp0runtime\\cuda;%PATH%"\n'
              'if not defined ILLAMA_CHAT_DATA set "ILLAMA_CHAT_DATA=%~dp0connection-data\\chat"\n')
    scripts = {
        'Start-PC-Connect.cmd': prefix + '"%ILLAMA_PY%" -E -s -B "%~dp0dev\\tools\\illama\\cluster\\pc_start.py" %*\nexit /b %ERRORLEVEL%\n',
        'illama 실행.cmd': prefix + 'if /i "%~1"=="--check" ("%ILLAMA_PY%" -E -s -B "%~dp0illama.py" --check & exit /b)\n'
            '"%ILLAMA_PY%" -E -s -B "%~dp0start_illama.py" %*\nexit /b %ERRORLEVEL%\n',
        'illama 서버.cmd': prefix + 'title illama 서버\n"%ILLAMA_PY%" -E -s -B "%~dp0illama.py" --no-browser --console %*\n'
            'set "ILLAMA_SERVER_RESULT=%ERRORLEVEL%"\n'
            'if defined ILLAMA_SERVER_EXIT_FILE >"%ILLAMA_SERVER_EXIT_FILE%" echo %ILLAMA_SERVER_RESULT%\n'
            'exit /b %ILLAMA_SERVER_RESULT%\n',
    }
    for name, text in scripts.items():
        (out / name).write_bytes(text.replace('\n', '\r\n').encode('utf-8'))
    target = out / 'scripts/Start-PC-Connect.cmd'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b'@echo off\r\nsetlocal\r\ncall "%~dp0..\\Start-PC-Connect.cmd" %*\r\nexit /b %ERRORLEVEL%\r\n')


def assemble_client(repo, out):
    """Copy code/assets only. The caller validates an empty destination first."""
    repo, out = Path(repo), Path(out)
    src, target = repo / 'dev/tools/illama/cluster', out / 'dev/tools/illama/cluster'
    for path in runtime_modules(src): copy_file(path, target / path.name)
    copy_file(src / 'requirements-client.txt', target / 'requirements-client.txt')
    copy_resources(src / 'pc_web', target / 'pc_web')
    (target / 'profiles').mkdir(parents=True, exist_ok=True)
    for name in ('5090-front.json', '5070ti-back.json'):
        cfg = profile_template(json.loads((src / 'profiles' / name).read_text(encoding='utf-8-sig')))
        (target / 'profiles' / name).write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for rel in ('dev/tools/gguf_reader.py', 'dev/tools/illama_tokenizer.py', 'dev/tools/illama/dsv41_encoding.py',
                'illama.py', 'start_illama.py'):
        copy_file(repo / rel, out / rel)
    for folder in ('app', 'app/chat'):
        for path in runtime_modules(repo / folder): copy_file(path, out / folder / path.name)
    for folder in ('app/chat/web', 'app/chat/math_web'):
        copy_resources(repo / folder, out / folder)
    # CPython 3.11 compatibility when the portable interpreter is explicitly omitted.
    shutil.copytree(repo / 'engine/third_party/python', out / 'engine/third_party/python',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    copy_file(repo / 'LICENSE', out / 'licenses/illama-LICENSE')
    write_launchers(out)


def bundle_python(python, out):
    """Copy a Windows interpreter and the tokenizer dependency closure, never its venv."""
    probe = r'''
import importlib.metadata as m, json, pathlib, sys
from packaging.requirements import Requirement
from packaging.markers import default_environment
pending = ['transformers', 'tokenizers', 'jinja2', 'regex', 'numpy']
seen = {}; env = default_environment(); env['extra'] = ''
while pending:
    name = pending.pop(); d = m.distribution(name); key = d.metadata['Name'].lower().replace('_', '-')
    if key in seen: continue
    files = []; root = pathlib.Path(d.locate_file('')).resolve()
    for item in d.files or ():
        rel = pathlib.Path(item)
        if rel.is_absolute() or '..' in rel.parts or '__pycache__' in rel.parts or rel.suffix in ('.pyc', '.pth') or rel.name == 'direct_url.json': continue
        source = pathlib.Path(d.locate_file(item)).resolve()
        if not source.is_relative_to(root): raise RuntimeError('package file outside site-packages')
        if source.is_file(): files.append([str(source), rel.as_posix()])
    seen[key] = dict(name=d.metadata['Name'], version=d.version, files=files)
    for text in d.requires or ():
        req=Requirement(text)
        if not req.marker or req.marker.evaluate(env):
            installed=m.version(req.name)
            if req.specifier and installed not in req.specifier: raise RuntimeError(f'{req}: installed {installed}')
            pending.append(req.name)
print(json.dumps(dict(base=sys.base_prefix, version=sys.version.split()[0], packages=list(seen.values()))))
'''
    result = subprocess.run([str(python), '-E', '-s', '-B', '-c', probe], check=True, capture_output=True, text=True, encoding='utf-8')
    spec = json.loads(result.stdout)
    base, target = Path(spec['base']), Path(out) / 'runtime/python'
    if not (base / 'python.exe').is_file() or not (base / 'Lib/os.py').is_file():
        raise ValueError('A complete Windows CPython installation is required: ' + str(base))
    for name in ('python.exe', 'pythonw.exe', 'python3.dll', 'LICENSE.txt'):
        copy_file(base / name, target / name)
    for path in sorted(base.glob('python3*.dll')) + sorted(base.glob('vcruntime*.dll')):
        copy_file(path, target / path.name)
    for name in ('DLLs', 'Lib', 'tcl'):
        if (base / name).is_dir():
            shutil.copytree(base / name, target / name,
                ignore=shutil.ignore_patterns('site-packages', '__pycache__', '*.pyc', 'test', 'tests', 'idle_test'))
    for package in spec['packages']:
        for source, relative in package.pop('files'):
            copy_file(source, target / 'Lib/site-packages' / relative)
    copy_file(base / 'LICENSE.txt', Path(out) / 'licenses/Python-LICENSE.txt')
    info = {'version': spec['version'], 'packages': sorted(spec['packages'], key=lambda p: p['name'].lower())}
    (target / 'packages.json').write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')
    return info


def main():
    from package_support import write_manifest
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--repo', type=Path, default=INSTALL_ROOT)
    parser.add_argument('--python', type=Path, help='Windows Python with the tokenizer dependencies installed')
    parser.add_argument('--without-python', action='store_true', help='Use an externally installed compatible Python')
    args = parser.parse_args()
    final = (args.output or default_output(args.repo, 'client-windows')).resolve()
    with package_output(args.repo, final) as out:
        assemble_client(args.repo, out)
        info = None if args.without_python else bundle_python(args.python or args.repo / '.venv-client/Scripts/python.exe', out)
        (out / 'README.md').write_text('# illama client\n\nRun `illama 실행.cmd` for chat or `Start-PC-Connect.cmd` for the PC manager.\n'
            'This client package has no inference binaries or model weights. Use the full Windows release for local inference.\n'
            'User configuration and chats are created in `connection-data` on first use.\n', encoding='utf-8')
        result = write_manifest(out, {'kind': 'windows-client', 'python': info,
            'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})
    print(json.dumps(dict(result, output=str(final)), ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
