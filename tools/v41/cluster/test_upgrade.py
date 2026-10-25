"""Two-process feature gates. Synthetic real kernels, not language-quality tests."""
import argparse,hashlib,json,subprocess,uuid,shutil
from pathlib import Path
import numpy as np
from test_cluster import ROOT,ENV,Worker,port
from make_draft_fixture import build as build_draft

def events(r):return [json.loads(x) for x in r.stdout.splitlines() if x.startswith('{')]
def tokens(r):return [e['id'] for e in events(r) if e['event']=='token']
def run(a):
    out=ROOT/'test-output'/('upgrade-'+a.backend);out.mkdir(parents=True,exist_ok=True)
    model=ROOT/'test-output'/'mini-mixed.gguf';identity=hashlib.sha256(model.read_bytes()).hexdigest()
    prefix=out/('selected-'+uuid.uuid4().hex)
    common=[str(Path(a.exe).resolve()),'--model',str(model),'--model-id',identity,'--capacity','1024','--context','512','--batch','8','--span','4','--threads','2','--arena-gib','0','--slots-gib','0','--timeout','15','--prefix-dir',str(prefix)]
    if a.backend=='cpu':common+=['--cpu']
    checks=[]
    def execute(name,commands,extra=(),split=3,success=True):
        args=common+list(extra)+['--split',str(split)];p=port()
        with Worker(args+['--role','back','--port',str(p),'--dump-last',str(out/(name+'.f32'))],out/(name+'-back.log')) as w:
            r=subprocess.run(args+['--role','front','--port',str(p)],input=commands,text=True,capture_output=True,env=ENV,timeout=120)
            (out/(name+'.log')).write_text(r.stdout+r.stderr,encoding='utf-8')
            if success:
                assert r.returncode==0,(name,r.stderr,w.log.read_text())
                assert w.proc.wait(timeout=15)==0,w.log.read_text()
            else:
                assert r.returncode!=0,(name,'invalid command accepted')
                errors=[e for e in events(r) if e['event']=='error']
                assert errors and all(e.get('recoverable') for e in errors),(name,r.stdout,r.stderr)
                assert w.proc.wait(timeout=15)==0,w.log.read_text()
        return r
    pre='prompt 103 '+' '.join(str(i%63) for i in range(103))+'\n'
    baseline=execute('baseline',pre+'generate 18\nquit\n');expected=tokens(baseline)
    assert len(expected)==18 and not prefix.exists()
    checks.append(dict(test='no-automatic-prefix-writes',passed=True))
    for split in [1,3,4]:
        r=execute(f'async-{split}',pre+'generate 18\nquit\n',['--no-enc-skip','--async-copy'],split)
        assert tokens(r)==expected
        np.testing.assert_allclose(np.fromfile(out/f'async-{split}.f32',dtype='<f4'),np.fromfile(out/'baseline.f32',dtype='<f4'),rtol=2e-5,atol=2e-5)
        checks.append(dict(test='async-copy-parity',split=split,passed=True))
    r=execute('save',pre+'save-prefix selected\ngenerate 18\nquit\n');assert tokens(r)==expected
    assert sorted(p.name for p in prefix.iterdir())==['selected.back.dsp','selected.front.dsp']
    for f in prefix.iterdir():
        b=f.read_bytes();assert hashlib.sha256(b[:-32]).digest()==b[-32:]
    r=execute('restart','load-prefix selected\ngenerate 18\nquit\n');assert tokens(r)==expected
    r=execute('disturbed','prompt 5 7 8 9 10 11\ngenerate 2\nload-prefix selected\ngenerate 18\nquit\n');assert tokens(r)[2:]==expected
    checks.append(dict(test='selected-prefix-restart-and-reuse',sha256_verified=True,passed=True))
    r=execute('overwrite',pre+'save-prefix selected\ngenerate 18\nquit\n',success=False)
    assert tokens(r)==expected
    checks.append(dict(test='prefix-rejection-retains-model-and-kv',passed=True))
    b=bytearray((prefix/'selected.front.dsp').read_bytes());b[-50]^=1;(prefix/'corrupt.front.dsp').write_bytes(b)
    r=execute('corrupt','load-prefix corrupt\n',success=False);assert 'SHA-256 mismatch' in r.stderr
    execute('path',pre+'save-prefix ../escape\n',success=False)
    checks.append(dict(test='reject-prefix-corruption-overwrite-path',passed=True))
    execute('save-other',pre+'save-prefix other\nquit\n')
    shutil.copy2(prefix/'selected.front.dsp',prefix/'mismatched.front.dsp')
    shutil.copy2(prefix/'other.back.dsp',prefix/'mismatched.back.dsp')
    execute('mismatched','load-prefix mismatched\n',success=False)
    r=execute('wrong-configuration','load-prefix selected\n',['--no-enc-skip'],success=False)
    assert 'configuration/stage mismatch' in r.stderr
    checks.append(dict(test='reject-prefix-pair-and-config-mismatch',passed=True))
    cases={'accept-all':(5,expected[1:6]),'reject-all':(0,[(expected[1]+1)%64]+expected[2:6]),'accept-two':(2,expected[1:3]+[(expected[3]+1)%64]+expected[4:6])}
    for name,(accepted,proposed) in cases.items():
        commands=pre+'verify 5 '+' '.join(map(str,proposed))+f'\ngenerate {17-accepted}\nquit\n'
        r=execute(name,commands,['--async-copy']);assert tokens(r)==expected,(name,tokens(r),expected)
        done=[e for e in events(r) if e['event']=='done'][-1];assert done['draft_accepted']==accepted,done
        checks.append(dict(test='speculation-'+name,accepted=accepted,passed=True))
    even='prompt 104 '+' '.join(str(i%63) for i in range(104))+'\n'
    ref=execute('even-base',even+'generate 12\nquit\n');known=tokens(ref)
    r=execute('even-rollback',even+f'verify 3 {(known[1]+1)%64} 1 2\ngenerate 11\nquit\n',['--async-copy']);assert tokens(r)==known
    checks.append(dict(test='speculation-even-rollback',passed=True))
    for split in [1,4]:
        reference=execute(f'split-{split}-base',pre+'generate 18\nquit\n',['--no-enc-skip'],split)
        known=tokens(reference)
        r=execute(f'split-{split}-rollback',pre+f'verify 3 {(known[1]+1)%64} 1 2\ngenerate 17\nquit\n',['--no-enc-skip','--async-copy'],split)
        assert tokens(r)==known
        checks.append(dict(test='speculation-split-rollback',split=split,passed=True))
    execute('verify-save',pre+f'verify 3 {(expected[1]+1)%64} 1 2\nsave-prefix afterreject\nquit\n',['--async-copy'])
    r=execute('verify-load','load-prefix afterreject\ngenerate 17\nquit\n',['--async-copy']);assert tokens(r)==expected[1:]
    checks.append(dict(test='prefix-after-speculative-rejection',passed=True))
    paths=[];trajectory=''.join(f'append 1 {t}\n' for t in expected[:12])
    for compact in [False,True]:
        file=out/f'yoco-{compact}.rows';file.unlink(missing_ok=True)
        execute(f'yoco-{compact}',pre+trajectory+'quit\n',['--dump-all',str(file)]+([] if compact else ['--no-enc-skip']))
        arr=np.fromfile(file,dtype=np.dtype([('pos','<i4'),('logits','<f4',(64,))]));paths.append({int(x['pos']):x['logits'] for x in arr})
    errors=[]
    for pos,x in paths[1].items():
        # Compact replay's initial suffix rows warm the sliding windows. Only
        # the completed prompt endpoint and subsequent teacher-forced positions
        # are prediction-equivalent to full prefill.
        if pos<102:continue
        np.testing.assert_allclose(x,paths[0][pos],rtol=2e-5,atol=2e-5)
        assert set(np.argsort(x)[-8:])==set(np.argsort(paths[0][pos])[-8:]);errors.append(float(np.max(np.abs(x-paths[0][pos]))))
    checks.append(dict(test='yoco-teacher-forced-logits-top8',positions=len(errors),max_abs_error=max(errors),passed=True))
    r=execute('lookup',pre+'generate 50\nquit\n',['--speculation','lookup','--async-copy'])
    plain=execute('lookup-reference',pre+'generate 50\nquit\n');assert tokens(r)==tokens(plain)
    done=[e for e in events(r) if e['event']=='done'][-1]
    checks.append(dict(test='adaptive-lookup-parity',rounds=done['spec_rounds'],proposed=done['draft_proposed'],accepted=done['draft_accepted'],passed=True))
    sidecar=build_draft(out/'mini-draft.gguf')
    draft=['--speculation','dspark','--draft-sidecar',str(sidecar),'--draft-noise-id','0','--draft-confidence','0','--async-copy']
    r=execute('dspark',pre+'generate 50\nquit\n',draft)
    assert tokens(r)==tokens(plain)
    done=[e for e in events(r) if e['event']=='done'][-1];assert done['spec_rounds']>0
    checks.append(dict(test='dspark-trunk-parity',rounds=done['spec_rounds'],proposed=done['draft_proposed'],accepted=done['draft_accepted'],passed=True))
    execute('dspark-save',pre+'save-prefix draftprefix\nquit\n',draft)
    r=execute('dspark-restart','load-prefix draftprefix\ngenerate 18\nquit\n',draft)
    assert tokens(r)==expected
    checks.append(dict(test='dspark-selected-prefix-reseed',passed=True))
    r=execute('dspark-forced-commit',pre+'verify 5 '+' '.join(map(str,expected[1:6]))+'\ngenerate 12\nquit\n',draft)
    assert tokens(r)==expected
    assert [e for e in events(r) if e['event']=='done'][-1]['draft_accepted']>=5
    checks.append(dict(test='dspark-accepted-hidden-commit',passed=True))
    r=execute('dspark-low-confidence',pre+'generate 18\nquit\n',draft+['--draft-confidence','1'])
    assert tokens(r)==expected
    assert [e for e in events(r) if e['event']=='done'][-1]['spec_rounds']==0
    checks.append(dict(test='dspark-confidence-filter',passed=True))
    invalid=subprocess.run(common+['--role','solo','--speculation','dspark','--draft-sidecar',str(model),'--draft-noise-id','0'],
                           input='quit\n',text=True,capture_output=True,env=ENV,timeout=30)
    assert invalid.returncode==1 and 'DSpark sidecar' in invalid.stderr
    checks.append(dict(test='reject-incompatible-draft-sidecar',passed=True))
    report=dict(backend=a.backend,tests=checks,physical_remote_pc=False,real_model=False,full_1m_prompt=False)
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--exe',required=True);p.add_argument('--backend',choices=['cpu','cuda'],default='cpu');run(p.parse_args())
