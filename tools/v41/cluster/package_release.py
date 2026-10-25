"""Assemble the locally built engine; preserve the source checkout and test data."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

repo=Path(__file__).resolve().parents[3]
out=repo/'dist'
cuda=Path(r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2')
def copy(src,rel):
    dst=out/rel; dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,dst)
copy(repo/'build-cluster-cuda'/'ds41_cluster.exe','engine/ds41_cluster.exe')
copy(repo/'build-cluster-cpu'/'ds41_cluster.exe','cpu/ds41_cluster.exe')
for name in ['cublas64_13.dll','cublasLt64_13.dll']: copy(cuda/'bin'/'x64'/name,'engine/'+name)
copy(cuda/'EULA.txt','licenses/NVIDIA-CUDA-EULA.txt')
copy(repo/'LICENSE','licenses/Xolotl-LICENSE')
copy(repo/'deps'/'llama.cpp-3cf03257f219afbe7334045ff7c6a06ac68c627d'/'LICENSE','licenses/llama.cpp-LICENSE')
src=repo/'tools'/'v41'/'cluster'
for name in ['run_cluster.py','pc_connect.py','pc_start.py','stage_weights.py','requirements-client.txt']: copy(src/name,'client/'+name)
copy(src/'README.md','ENGINE-DETAILS.md')
launcher = repo/'관리도구'/'Start-PC-Connect.cmd'
(out/'Start-PC-Connect.cmd').write_text(launcher.read_text(encoding='utf-8').replace('cd /d \"%~dp0..\"', 'cd /d \"%~dp0\"'), encoding='utf-8')
copy(src/'PC-CONNECTIONS.ko.md','PC-CONNECTIONS.ko.md')
for f in (src/'pc_web').iterdir():
    if f.is_file() and f.suffix in ('.html','.js','.css'): copy(f,'client/pc_web/'+f.name)
for f in (src/'profiles').glob('*.json'):
    cfg=json.loads(f.read_text()); cfg['engine']='../engine/ds41_cluster.exe'
    p=out/'profiles'/f.name; p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf-8')
for label in ['cpu','cpu-mixed','cuda-mixed','cuda-mixed-tiers','client','upgrade-cpu','upgrade-cuda','pc-connect-cpu','pc-connect-cuda','compact-stage-cpu','compact-stage-cuda','compact-pc-cpu','compact-pc-cuda','full-pc-current-cpu']:
    copy(repo/'test-output'/label/'report.json','validation/'+label+'.json')
copy(repo/'test-output'/'components.json','validation/components.json')
copy(repo/'test-output'/'dspark-commit-cuda.json','validation/dspark-commit-cuda.json')
copy(repo/'test-output'/'mini-mixed.gguf','validation/mini-untrained.gguf')
copy(repo/'test-output'/'upgrade-cpu'/'mini-draft.gguf','validation/mini-draft-untrained.gguf')
(out/'validation'/'smoke-input.txt').write_text('prompt 5 1 2 3 4 5\ngenerate 3\ncontext 512\nquit\n',encoding='ascii')
for backend in ['CPU','CUDA']:
    executable='cpu' if backend=='CPU' else 'engine'
    args=' --cpu' if backend=='CPU' else ''
    text='@echo off\nsetlocal\ncd /d "%~dp0"\n'
    text+=f'{executable}\\ds41_cluster.exe{args} --role solo --model validation\\mini-untrained.gguf --capacity 1024 --context 256 --batch 8 --span 4 --threads 2 --arena-gib 0 --slots-gib 0 < validation\\smoke-input.txt\n'
    text+='exit /b %ERRORLEVEL%\n'
    (out/f'Test-Local-{backend}.cmd').write_text(text,encoding='ascii')
    text=text.replace(' < validation', ' --speculation dspark --draft-sidecar validation\\mini-draft-untrained.gguf --draft-noise-id 0 --draft-confidence 0 < validation')
    (out/f'Test-Local-DSpark-{backend}.cmd').write_text(text,encoding='ascii')
changed=['관리도구/Start-PC-Connect.cmd','illama 실행.cmd','README.md','README.xolotl.md','.gitignore','tools/v41/engine/ds41_geometry.hpp','tools/v41/engine/ds41_moe.cpp','tools/v41/engine/ds41_dense.cpp','tools/v41/engine/ds41_dense.hpp',
         'tools/v41/engine/ds41_engram.cpp','tools/v41/engine/ds41_engram.hpp','tools/v41/engine/ds41_dspark.cpp','tools/v41/engine/v41_engine.cmake',
         'tools/v41/engine/ds41_row_cache.hpp','tools/v41/engine/ds41_ioring.hpp','tools/v41/engine/ds41_checksum.hpp',
         'tools/v41/engine/ds41_cluster_prefix.hpp','tools/v41/engine/ds41_cluster_transfer.hpp','tools/v41/engine/test_ds41_cluster_features.cpp',
         'tools/v41/engine/ds41_cluster.cpp','tools/v41/engine/ds41_net.cpp','tools/v41/engine/ds41_net.hpp']
changed += [str(p.relative_to(repo)).replace('\\','/') for p in src.rglob('*')
            if p.is_file() and p.suffix in ('.py','.md','.cmd','.txt','.json','.html','.js','.css') and '__pycache__' not in p.parts and 'state' not in p.parts]
with zipfile.ZipFile(out/'source-changes.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for f in changed: z.write(repo/f,f)
    z.writestr('UPSTREAM-REVISION.txt','Xolotl cd965e3c4d1d9309576213e8c6da680c94df3dd0\nllama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d + tools/xolotl/ggml/xolotl-ggml.patch\n')
copy(src/"README.ko.md","README.md")
files=[]
for p in sorted(out.rglob('*')):
    if p.is_file() and p.name!='manifest.json' and 'connection-data' not in p.relative_to(out).parts and 'state' not in p.relative_to(out).parts:
        h=hashlib.sha256()
        with p.open('rb') as f:
            while b:=f.read(8<<20): h.update(b)
        files.append(dict(path=p.relative_to(out).as_posix(),bytes=p.stat().st_size,sha256=h.hexdigest()))
(out/'manifest.json').write_text(json.dumps(dict(project='illama',version='0.4-compact-stage-local-validated',upstream='cd965e3c4d1d9309576213e8c6da680c94df3dd0',files=files),indent=2),encoding='utf-8')
print(json.dumps(dict(output=str(out),files=len(files),bytes=sum(f['bytes'] for f in files)),indent=2))
