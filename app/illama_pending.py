"""Apply one hash-verified, queued engine update at a normal app startup."""
from pathlib import Path
import datetime,hashlib,json,os,shutil


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def apply(root):
    root=Path(root).resolve()
    for update in ('pending-memory-measurement-20261110', 'qfn-nvfp4-prefill-20261118'):
        apply_manifest(root, root/'dev/updates'/update/'manifest.json')


def apply_manifest(root, manifest):
    if not manifest.is_file():return
    record=json.loads(manifest.read_text('utf8'))
    if record.get('state')=='applied':return
    source=manifest.parent/'illama.exe';target=root/'bin/illama.exe'
    if source.resolve().parent!=manifest.parent.resolve() or not target.resolve().is_relative_to(root):
        raise RuntimeError('Pending engine path is redirected.')
    try:
        import psutil
    except ImportError:
        psutil=None
    if psutil is not None:
        for p in psutil.process_iter(['pid','name','exe']):
            try:
                if (p.info['name'] or '').lower()=='illama.exe' and p.info['exe'] and Path(p.info['exe']).resolve().is_relative_to(root):
                    raise RuntimeError('Another illama engine is still running. Close the previous app normally first.')
            except psutil.NoSuchProcess:pass
    installed=digest(target)
    if installed==record['after']:
        record['state']='applied'
    else:
        if installed!=record['before'] or digest(source)!=record['after']:
            raise RuntimeError('Pending engine hash differs; existing engine preserved.')
        backup=manifest.parent/'before-illama.exe'
        if not backup.exists():shutil.copy2(target,backup)
        if digest(backup)!=record['before']:raise RuntimeError('Pending engine backup failed verification.')
        os.replace(source,target)
        if digest(target)!=record['after']:
            shutil.copy2(backup,target)
            raise RuntimeError('Queued engine verification failed; previous engine restored.')
        record['state']='applied'
    record['applied_at']=datetime.datetime.now().astimezone().isoformat()
    temporary=manifest.with_suffix('.tmp');temporary.write_text(json.dumps(record,indent=2),encoding='utf8');os.replace(temporary,manifest)
    print('illama: queued engine applied and verified ('+manifest.parent.name+').',flush=True)
