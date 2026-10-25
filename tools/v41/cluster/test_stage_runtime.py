"""Real native front/back stages from compact files vs a complete mixed-quant fixture."""
import argparse
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import numpy as np
import stage_weights as S

REPO=Path(r'C:\Users\yy200\AI\illama')
sys.path.insert(0,str(REPO/'tools/v41/cluster'))
from test_cluster import Worker, port
from run_cluster import model_id

def main():
    p=argparse.ArgumentParser(); p.add_argument('--backend',choices=['cpu','cuda'],required=True)
    p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    source=REPO/'test-output/mini-mixed.gguf'
    info=dict(local=str(source),bytes=source.stat().st_size,sha256=S.file_sha(source))
    front_plan=S.make_plan(info,0,3); back_plan=S.make_plan(info,3,6)
    S.download(front_plan,out/'front'); S.download(back_plan,out/'back')
    front=out/'front'/front_plan['output_name']; back=out/'back'/back_plan['output_name']
    ids=[model_id(path,out/(label+'-hash.json')) for path,label in [(source,'source'),(front,'front'),(back,'back')]]
    assert ids==[info['sha256']]*3
    assert S.file_sha(front)!=S.file_sha(back)!=ids[0]
    exe=REPO/f'build-cluster-{a.backend}/ds41_cluster.exe'
    env=dict(os.environ,DS41_CLUSTER_KEY=secrets.token_hex(32))
    if a.backend=='cuda':
        env['PATH']=str(REPO/'dist/engine')+os.pathsep+env['PATH']
    args=[str(exe),'--model-id',info['sha256'],'--capacity','1024','--context','256','--batch','8',
          '--span','4','--threads','2','--arena-gib','0','--slots-gib','0','--timeout','15','--split','3']
    if a.backend=='cpu': args+=['--cpu']
    receipts=[]
    for skip in (False,True):
        for speculative in ('off','lookup'):
            tag=f'{skip}-{speculative}'; extra=[] if skip else ['--no-enc-skip']
            extra+=['--speculation',speculative,'--draft-max','3']
            commands='prompt 7 1 2 3 1 2 3 4\ngenerate 7\ncontext 512\nappend 3 4 5 6\ngenerate 4\nquit\n'
            full=subprocess.run(args+['--model',str(source),'--role','solo','--dump-last',str(out/(tag+'-full.f32'))]+extra,
                                input=commands,text=True,capture_output=True,env=env,timeout=120)
            (out/(tag+'-full.log')).write_text(full.stdout+full.stderr,encoding='utf-8')
            assert full.returncode==0,full.stderr
            q=port()
            with Worker(args+['--model',str(back),'--role','back','--port',str(q),'--dump-last',str(out/(tag+'-part.f32'))]+extra,
                        out/(tag+'-back.log'),env=env) as worker:
                part=subprocess.run(args+['--model',str(front),'--role','front','--port',str(q)]+extra,
                                    input=commands,text=True,capture_output=True,env=env,timeout=120)
                (out/(tag+'-front.log')).write_text(part.stdout+part.stderr,encoding='utf-8')
                assert part.returncode==0,part.stderr+'\n'+worker.log.read_text(errors='replace')
                assert worker.proc.wait(timeout=20)==0,worker.log.read_text(errors='replace')
            def tokens(r): return [e['id'] for line in r.stdout.splitlines() if line.startswith('{') and (e:=json.loads(line)).get('event')=='token']
            assert tokens(full)==tokens(part),(tokens(full),tokens(part))
            x=np.fromfile(out/(tag+'-full.f32'),dtype=np.float32); y=np.fromfile(out/(tag+'-part.f32'),dtype=np.float32)
            np.testing.assert_allclose(x,y,rtol=2e-5,atol=2e-5)
            receipts.append(dict(test=tag,token_match=True,tokens=len(tokens(part)),max_abs_logit_diff=float(np.max(np.abs(x-y)))))
    for role,split,path in [('solo',3,front),('back',3,front),('front',2,front),('front',3,back)]:
        cmd=[x for x in args]; cmd[cmd.index('--split')+1]=str(split)
        bad=subprocess.run(cmd+['--model',str(path),'--role',role,'--no-enc-skip'],input='quit\n',text=True,capture_output=True,env=env,timeout=20)
        assert bad.returncode!=0 and 'compact stage' in bad.stderr,bad.stderr
        receipts.append(dict(test=f'reject-{role}-{split}-{path.parent.name}',rejected=True))
    broken=out/'front'/'tampered.gguf'; shutil.copyfile(front,broken)
    shutil.copyfile(front.with_suffix('.gguf.stage.json'),broken.with_suffix('.gguf.stage.json'))
    with broken.open('r+b') as f: f.seek(-1,2); byte=f.read(1); f.seek(-1,2); f.write(bytes([byte[0]^1]))
    try: model_id(broken,out/'tampered-hash.json')
    except ValueError as e: assert 'checksum' in str(e)
    else: raise AssertionError('corruption was accepted')
    receipts.append(dict(test='corruption-rejected',rejected=True))
    report=dict(backend=a.backend,fixture_trained=False,source_sha256=info['sha256'],tests=receipts,
                verified_real_model=False,verified_physical_remote=False)
    S.atomic_json(out/'report.json',report); print(json.dumps(report,indent=2))

if __name__=='__main__': main()
