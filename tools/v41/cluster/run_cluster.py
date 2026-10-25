"""Start the native stage from a local profile, or send a text prompt to the front.

No downloads, model conversion, service termination or firewall changes.
Model SHA-256 is computed once and reused only when file identity/size/mtime agree.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys

def file_digest(path, receipt):
    st=path.stat()
    identity=dict(path=str(path.resolve()),size=st.st_size,mtime_ns=st.st_mtime_ns,
                  device=st.st_dev,inode=st.st_ino)
    try:
        saved=json.loads(receipt.read_text(encoding='utf-8'))
        if saved.get('file')==identity and len(saved.get('sha256',''))==64:
            return saved['sha256']
    except (OSError,ValueError): pass
    print('Verifying model SHA-256 (first run or changed file)...',file=sys.stderr)
    h=hashlib.sha256()
    with path.open('rb') as f:
        while chunk:=f.read(8<<20): h.update(chunk)
    after=path.stat()
    if (after.st_size,after.st_mtime_ns,after.st_ino)!=(st.st_size,st.st_mtime_ns,st.st_ino):
        raise RuntimeError('model changed while hashing')
    receipt.parent.mkdir(parents=True,exist_ok=True)
    tmp=receipt.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(file=identity,sha256=h.hexdigest()),indent=2),encoding='utf-8')
    os.replace(tmp,receipt)
    return h.hexdigest()

def model_id(path, receipt):
    from stage_weights import inspect_stage
    digest = file_digest(path, receipt)
    meta = inspect_stage(path)
    if meta is None: return digest
    manifest_path = path.with_suffix(path.suffix + '.stage.json')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('complete') is not True or manifest.get('version') != 1:
        raise ValueError('compact stage download is not complete')
    if manifest.get('file_sha256') != digest or manifest.get('file_bytes') != path.stat().st_size:
        raise ValueError('compact stage file checksum/size mismatch')
    for key, field in [('source_sha256','source_sha256'), ('lo','lo'), ('hi','hi')]:
        if manifest.get(key) != meta.get('illama.stage.' + field):
            raise ValueError('compact stage manifest differs from GGUF metadata')
    return manifest['source_sha256']


def main():
    p=argparse.ArgumentParser()
    p.add_argument('profile',type=Path)
    p.add_argument('--prompt'); p.add_argument('--prompt-file',type=Path)
    p.add_argument('--max-new-tokens',type=int,default=256)
    p.add_argument('--raw',action='store_true',help='raw completion without chat template')
    p.add_argument('--cpu',action='store_true')
    p.add_argument('--save-prefix',metavar='NAME',help='explicitly save the prepared prompt on both nodes')
    p.add_argument('--load-prefix',metavar='NAME',help='explicitly restore a selected prefix before an optional prompt append')
    a=p.parse_args()
    if a.max_new_tokens<1: raise ValueError('max-new-tokens must be positive')
    if a.prompt is not None and a.prompt_file is not None: raise ValueError('choose prompt or prompt-file')
    cfg=json.loads(a.profile.read_text(encoding='utf-8'))
    base=a.profile.resolve().parent
    def path(name):
        value=cfg.get(name)
        if not value: raise ValueError(f'set {name} in {a.profile}')
        q=Path(value); return q if q.is_absolute() else base/q
    model=path('model'); binary=path('engine')
    if not model.is_file() or not binary.is_file(): raise ValueError('engine/model path does not exist')
    if cfg['role']!='solo' and not 32<=len(os.environ.get('DS41_CLUSTER_KEY',''))<=256:
        raise ValueError('set DS41_CLUSTER_KEY (same secret on both PCs, 32..256 characters)')
    shard=re.search(r'-\d{5}-of-(\d{5})\.gguf$',model.name)
    if shard and int(shard.group(1))>1: raise ValueError('this engine requires a single-file GGUF; sharded models are not supported')
    digest=model_id(model,base/'state'/'model-sha256.json')
    cmd=[str(binary),'--model',str(model),'--model-id',digest,'--role',cfg['role']]
    for key in ['peer','bind','port','split','capacity','context','batch','span','threads','device','arena-gib','slots-gib','vram-margin-gib','timeout','speculation','draft-max','draft-confidence','draft-noise-id','engram-cache','engram-cache-mib','engram-io']:
        if key in cfg: cmd += ['--'+key,str(cfg[key])]
    def relative(value):
        q=Path(value); return str(q if q.is_absolute() else base/q)
    for directory in cfg.get('engram',[]): cmd+=['--engram',relative(directory)]
    if cfg.get('ranked'): cmd+=['--ranked',relative(cfg['ranked'])]
    if cfg.get('prefix-dir'): cmd+=['--prefix-dir',relative(cfg['prefix-dir'])]
    if cfg.get('draft-sidecar'): cmd+=['--draft-sidecar',relative(cfg['draft-sidecar'])]
    if cfg.get('async-copy',False): cmd+=['--async-copy']
    for name in [a.save_prefix,a.load_prefix]:
        if name and not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',name): raise ValueError('prefix name: 1..80 letters, digits, _ or -')
    if not cfg.get('enc-skip',True): cmd+=['--no-enc-skip']
    if a.cpu: cmd+=['--cpu']
    if (a.save_prefix or a.load_prefix) and cfg['role']=='back':
        raise ValueError('select save/load on the front client; it coordinates both stages')
    if a.save_prefix and a.prompt is None and a.prompt_file is None and not a.load_prefix:
        raise ValueError('--save-prefix requires --prompt, --prompt-file or --load-prefix; native mode uses save-prefix NAME')
    if cfg['role']=='back' or (a.prompt is None and a.prompt_file is None and not a.load_prefix):
        return subprocess.call(cmd)
    prompt=a.prompt_file.read_text(encoding='utf-8') if a.prompt_file else a.prompt
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(path('tokenizer')),local_files_only=True,trust_remote_code=False)
    tokens=[] if prompt is None else tokenizer.encode(prompt,add_special_tokens=True) if a.raw else tokenizer.apply_chat_template(
        [dict(role='user',content=prompt)],tokenize=True,add_generation_prompt=True,return_dict=False)
    if not tokens and not a.load_prefix: raise ValueError('prompt produced no tokens')
    if len(tokens)+a.max_new_tokens>cfg.get('context',32768): raise ValueError('prompt + generation exceeds configured context')
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf-8',creationflags=flags)
    try:
        def event():
            while True:
                line=proc.stdout.readline()
                if not line: raise RuntimeError(f'engine closed (exit={proc.poll()}); see stderr')
                if line.startswith('{'): return json.loads(line)
        if event()['event']!='ready': raise RuntimeError('engine not ready')
        def command(text):
            proc.stdin.write(text+'\n');proc.stdin.flush()
            reply=event()
            if reply['event']!='done': raise RuntimeError('command failed: '+text.split()[0])
            return reply
        if a.load_prefix: command('load-prefix '+a.load_prefix)
        if tokens: command(('append' if a.load_prefix else 'prompt')+' '+str(len(tokens))+' '+' '.join(map(str,tokens)))
        if a.save_prefix: command('save-prefix '+a.save_prefix)
        proc.stdin.write(f'generate {a.max_new_tokens}\n'); proc.stdin.flush()
        generated=[]; printed=''
        while True:
            e=event()
            if e['event']=='done': break
            if e['event']!='token': raise RuntimeError('unexpected engine event')
            generated.append(e['id'])
            text=tokenizer.decode(generated,skip_special_tokens=True).rstrip('\ufffd')
            if text.startswith(printed): print(text[len(printed):],end='',flush=True); printed=text
        text=tokenizer.decode(generated,skip_special_tokens=True)
        if text.startswith(printed): print(text[len(printed):],end='',flush=True)
        print()
        proc.stdin.write('quit\n'); proc.stdin.flush(); proc.stdin.close()
        return proc.wait(timeout=30)
    finally:
        # An invalid event or broken console must not leave our native child waiting
        # forever for another stdin command. This affects only the child we created.
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
        if not proc.stdin.closed: proc.stdin.close()
        proc.stdout.close()

if __name__=='__main__':
    try: sys.exit(main())
    except (OSError,ValueError,RuntimeError,ImportError) as e: print(f'cluster: {e}',file=sys.stderr); sys.exit(1)
