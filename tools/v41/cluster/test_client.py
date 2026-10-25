"""Local tokenizer -> Python launcher -> native TCP engine integration, no downloads."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import uuid
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from test_cluster import ROOT, ENV, Worker, port
from run_cluster import model_id

out=ROOT/'test-output'/'client'; out.mkdir(parents=True,exist_ok=True)
tokdir=out/'tokenizer'
vocab={'[UNK]':0,'좋은':1,'아침':2,**{f'w{i}':i for i in range(3,64)}}
t=Tokenizer(models.WordLevel(vocab,unk_token='[UNK]')); t.pre_tokenizer=pre_tokenizers.Whitespace()
fast=PreTrainedTokenizerFast(tokenizer_object=t,unk_token='[UNK]')
fast.chat_template="{{ messages[0]['content'] }}"
fast.save_pretrained(tokdir)
model=ROOT/'test-output'/'mini-mixed.gguf'
exe=ROOT/'build-cluster-cpu'/'ds41_cluster.exe'
identity=hashlib.sha256(model.read_bytes()).hexdigest()
receipt=out/'hash.json'
assert model_id(model,receipt)==identity
mtime=receipt.stat().st_mtime_ns
assert model_id(model,receipt)==identity and receipt.stat().st_mtime_ns==mtime
probe=out/'probe.bin'; probe.write_bytes(b'first')
before=model_id(probe,out/'probe-hash.json')
probe.write_bytes(b'second-version')
assert model_id(probe,out/'probe-hash.json')!=before
p=port()
profile=out/'front.json'
cfg=dict(role='front',engine=str(exe),model=str(model),tokenizer=str(tokdir),peer='127.0.0.1',port=p,
         split=3,capacity=1024,context=256,batch=8,span=4,threads=2,**{'arena-gib':0,'slots-gib':0,'timeout':10})
prefix=out/('selected-'+uuid.uuid4().hex)
cfg['prefix-dir']=str(prefix)
profile.write_text(json.dumps(cfg),encoding='utf-8')
cmd=[str(exe),'--cpu','--role','back','--model',str(model),'--model-id',identity,'--port',str(p),'--split','3',
     '--capacity','1024','--context','256','--batch','8','--span','4','--threads','2','--arena-gib','0','--slots-gib','0','--timeout','10','--prefix-dir',str(prefix)]
with Worker(cmd,out/'worker.log') as worker:
    result=subprocess.run([sys.executable,str(Path(__file__).with_name('run_cluster.py')),str(profile),'--cpu',
                           '--prompt','좋은 아침','--max-new-tokens','3'],text=True,encoding='utf-8',capture_output=True,env=ENV,timeout=60)
    assert result.returncode==0,result.stderr
    assert result.stdout.strip(),result.stdout
    assert worker.proc.wait(timeout=15)==0
(out/'client.log').write_text(result.stdout+result.stderr,encoding='utf-8')
assert not prefix.exists(), 'client automatically persisted a prefix'
baseline=result.stdout.strip()
for label,selection in [('save',['--prompt','좋은 아침','--save-prefix','chosen']),('load',['--load-prefix','chosen'])]:
    cfg['port']=port();profile.write_text(json.dumps(cfg),encoding='utf-8')
    worker_cmd=cmd.copy();worker_cmd[worker_cmd.index('--port')+1]=str(cfg['port'])
    with Worker(worker_cmd,out/(label+'-worker.log')) as worker:
        r=subprocess.run([sys.executable,str(Path(__file__).with_name('run_cluster.py')),str(profile),'--cpu',
                          '--max-new-tokens','3']+selection,text=True,encoding='utf-8',capture_output=True,env=ENV,timeout=60)
        assert r.returncode==0,r.stderr
        assert r.stdout.strip()==baseline,(label,r.stdout,baseline)
        assert worker.proc.wait(timeout=15)==0
assert sorted(p.name for p in prefix.iterdir())==['chosen.back.dsp','chosen.front.dsp']
r=subprocess.run([sys.executable,str(Path(__file__).with_name('run_cluster.py')),str(profile),'--cpu','--save-prefix','missing'],
                 text=True,encoding='utf-8',capture_output=True,env=ENV,timeout=30)
assert r.returncode==1 and '--save-prefix requires' in r.stderr
report=dict(native_tcp_text_client=True,local_korean_prompt=True,hash_cache_reused=True,hash_change_detected=True,
            no_automatic_prefix=True,selected_prefix_save_load=True,invalid_selection_rejected=True,
            fixture_trained=False,real_model_tokenizer_tested=False,output=result.stdout.strip())
(out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
