"""Actual subprocess/TCP parity and failure tests, with a small untrained GGUF.

No mock backend: uses Ds41Dense + Ds41MoeTier and real Q8 state on CPU/CUDA.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import secrets
import socket
import struct
import subprocess
import time
import numpy as np
from make_fixture import build

ROOT = Path(__file__).resolve().parents[3]
KEY = secrets.token_hex(32)
ENV = dict(os.environ, DS41_CLUSTER_KEY=KEY)
MAGIC=0x3150435431345344

def port():
    with socket.socket() as s:
        s.bind(('127.0.0.1',0)); return s.getsockname()[1]

def frame(s,k,b=b''):
    s.sendall(struct.pack('<QQQ',MAGIC,k,len(b))+b)

def string(s):
    b=s.encode(); return struct.pack('<Q',len(b))+b

def recv_exact(s,n):
    b=b''
    while len(b)<n:
        data=s.recv(n-len(b))
        if not data: raise EOFError('peer closed')
        b+=data
    return b

def recv(s):
    magic,k,n=struct.unpack('<QQQ',recv_exact(s,24)); assert magic==MAGIC
    return k,recv_exact(s,n)

class ResumePeer:
    def __init__(self, s, key=KEY):
        self.s=s;self.seq=0;self.received=0
        frame(s,18,string('illama-resume-v1')+string(key)+string(secrets.token_hex(16))+struct.pack('<Q',0))
        assert recv(s)[0]==18
    def send(self,k,b=b''):
        self.seq+=1;frame(self.s,19,struct.pack('<QQ',self.seq,k)+b)
    def receive(self):
        while True:
            k,b=recv(self.s)
            if k==20: continue
            assert k==19
            seq,kind=struct.unpack_from('<QQ',b)
            assert seq==self.received+1
            self.received=seq;frame(self.s,20,struct.pack('<Q',seq))
            return kind,b[16:]

class Worker:
    def __init__(self,cmd,log,env=ENV):
        self.log=log
        self.stream=log.open('w',encoding='utf-8')
        self.proc=subprocess.Popen(cmd,stdout=self.stream,stderr=self.stream,env=env,
                                   creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        deadline=time.monotonic()+60
        while time.monotonic()<deadline:
            text=log.read_text(encoding='utf-8',errors='replace')
            if 'listening on' in text: break
            if self.proc.poll() is not None: raise AssertionError(text)
            time.sleep(.02)
        else: self.close(); raise TimeoutError('worker startup')
    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
        self.proc.wait(timeout=10); self.stream.close()
    def __enter__(self): return self
    def __exit__(self,*_): self.close()

def run(args):
    label=args.backend+('-mixed' if args.mixed else '')+('-tiers' if args.tiers else '')
    out=ROOT/'test-output'/label; out.mkdir(parents=True,exist_ok=True)
    model=ROOT/'test-output'/('mini-mixed.gguf' if args.mixed else 'mini.gguf'); build(model,args.mixed)
    identity=hashlib.sha256(model.read_bytes()).hexdigest()
    binary=Path(args.exe).resolve()
    common=[str(binary),'--model',str(model),'--model-id',identity,'--capacity','1024','--context','256',
            '--batch','8','--span','4','--threads','2','--arena-gib','0','--slots-gib','0','--timeout','10']
    if args.backend=='cpu': common+=['--cpu']
    if args.tiers:
        assert args.backend=='cuda'
        # Partial resident GPU + RAM sets, remaining experts from file; both stores
        # fit a tiny fixture. Do not reserve real-model-sized arenas in tests.
        common[common.index('--arena-gib')+1]='0.0008'
        common[common.index('--slots-gib')+1]='0.0008'
    receipts=[]
    def parity(name,tokens,split=3,skip=False,append=True):
        commands='prompt '+str(len(tokens))+' '+' '.join(map(str,tokens))+'\n'
        commands+='generate 4\ncontext 512\n'
        if append: commands+='append 3 9 5 3\ngenerate 3\n'
        commands+='quit\n'
        extra=[] if skip else ['--no-enc-skip']
        baseline='reference' if args.tiers else 'solo'
        solo=subprocess.run(common+['--role',baseline,'--split',str(split),'--dump-last',str(out/(name+'-solo.f32'))]+extra,
                            input=commands,text=True,capture_output=True,env=ENV,timeout=120)
        (out/(name+'-solo.log')).write_text(solo.stdout+solo.stderr,encoding='utf-8')
        assert solo.returncode==0,solo.stderr
        p=port()
        with Worker(common+['--role','back','--port',str(p),'--split',str(split),
                            '--dump-last',str(out/(name+'-back.f32'))]+extra,out/(name+'-back.log')) as w:
            front=subprocess.run(common+['--role','front','--port',str(p),'--split',str(split)]+extra,
                                 input=commands,text=True,capture_output=True,env=ENV,timeout=120)
            (out/(name+'-front.log')).write_text(front.stdout+front.stderr,encoding='utf-8')
            assert front.returncode==0,front.stderr+'\n'+w.log.read_text(errors='replace')
            assert w.proc.wait(timeout=15)==0,w.log.read_text(errors='replace')
        events=lambda p:[json.loads(x) for x in p.stdout.splitlines() if x.startswith('{')]
        se,fe=events(solo),events(front)
        st=[e['id'] for e in se if e['event']=='token']; ft=[e['id'] for e in fe if e['event']=='token']
        assert st==ft,(name,st,ft)
        a=np.fromfile(out/(name+'-solo.f32'),dtype=np.float32)
        b=np.fromfile(out/(name+'-back.f32'),dtype=np.float32)
        np.testing.assert_allclose(a,b,rtol=2e-5,atol=2e-5)
        done=[e for e in fe if e['event']=='done']; wire=done[-1]['wire_bytes']
        receipt=dict(test=name,split=split,baseline=baseline,token_match=True,max_abs_logit_diff=float(np.max(np.abs(a-b))),wire_bytes=wire)
        if args.tiers:
            counts=[list(map(int,m)) for m in re.findall(r'cluster tiers: hits=(\d+) cpu=(\d+) pcie=(\d+) file=(\d+) arena_swaps=(\d+) vram_swaps=(\d+)',front.stderr+w.log.read_text())]
            total=np.array(counts).sum(axis=0).tolist()
            receipt['observed_tiers']=dict(zip(['vram_hits','cpu_experts','pcie_experts','file_experts','arena_swaps','vram_swaps'],total))
            if name=='ratio2-odd-rings': assert all(x>0 for x in total[:4]),receipt
        receipts.append(receipt)
        return a,wire
    parity('ratio2-odd-rings',[i%63 for i in range(67)],split=1)
    parity('candidate-boundary',[i%63 for i in range(67)],split=3)
    parity('shared-indexer',[i%63 for i in range(67)],split=4)
    full,full_bytes=parity('full-prefill',[i%63 for i in range(103)],append=False)
    skip,skip_bytes=parity('encoder-prefill',[i%63 for i in range(103)],skip=True,append=False)
    np.testing.assert_allclose(full,skip,rtol=2e-5,atol=2e-5)
    assert skip_bytes<full_bytes
    receipts.append(dict(test='encoder-equivalence',max_abs_logit_diff=float(np.max(np.abs(full-skip))),full_wire_bytes=full_bytes,skip_wire_bytes=skip_bytes))
    # Reset must not leave stale history; changing the logical limit must not reload.
    commands='prompt 5 1 2 3 4 5\ngenerate 2\nreset\ncontext 64\nprompt 5 1 2 3 4 5\ngenerate 2\nquit\n'
    p=port()
    with Worker(common+['--role','back','--port',str(p),'--split','3'],out/'reset-back.log') as w:
        r=subprocess.run(common+['--role','front','--port',str(p),'--split','3'],input=commands,
                         text=True,capture_output=True,env=ENV,timeout=120)
        assert r.returncode==0,r.stderr
        ids=[json.loads(x)['id'] for x in r.stdout.splitlines() if '"event":"token"' in x]
        assert ids[:2]==ids[2:],ids
        assert r.stderr.count('cluster: front layers')==1
        assert w.proc.wait(timeout=15)==0
    receipts.append(dict(test='reset-and-context-without-reload',passed=True))
    # Auth, mismatched model, oversized header and an incomplete committed step.
    signature=f'{identity}:3:1024:8:4:256:6:8:64:4:q8:1:v2:off'
    for case in ['auth','model','span','oversize','incomplete','wrong-position']:
        p=port()
        with Worker(common+['--role','back','--port',str(p),'--split','3'],out/(case+'.log')) as w:
            with socket.create_connection(('127.0.0.1',p),timeout=10) as s:
                s.settimeout(10)
                peer=None
                try:
                    if case=='oversize': s.sendall(struct.pack('<QQQ',MAGIC,18,2**32))
                    else:
                        peer=ResumePeer(s,'X'*32 if case=='auth' else KEY)
                        sig=signature+'bad' if case=='model' else signature.replace(':1024:8:4:',':1024:8:2:') if case=='span' else signature
                        peer.send(1,string(KEY)+string(sig)+struct.pack('<Q',256))
                        if case not in ('model','span'):
                            assert peer.receive()==(2,b'')
                            peer.send(3,struct.pack('<QQQQQ',9 if case=='wrong-position' else 0,1,0,0,1))
                            if case=='incomplete': peer.send(6)
                    rejected=(peer.receive() if peer else recv(s))
                    assert rejected[0]==11 and struct.unpack_from('<Q',rejected[1])[0]==0,rejected
                    if case=='incomplete': assert b'step incomplete' in rejected[1]
                    if case=='wrong-position': assert b'step position/size rejected' in rejected[1]
                except (EOFError,ConnectionResetError):
                    assert case in ('auth','oversize'),case
            assert w.proc.wait(timeout=15)!=0
        receipts.append(dict(test='reject-'+case,passed=True))
    # One million positions reserved, short prompt only. This is NOT a 1M-token prefill.
    cap=common.copy(); cap[cap.index('--capacity')+1]='1048576'
    r=subprocess.run(cap+['--role','solo'],input='context 1048576\nprompt 3 1 2 3\ngenerate 1\nquit\n',
                     text=True,capture_output=True,env=ENV,timeout=120)
    assert r.returncode==0,r.stderr
    receipts.append(dict(test='1m-capacity-short-prompt',passed=True,full_1m_prefill_tested=False))
    report=dict(backend=args.backend,mixed_xq_formats=args.mixed,expert_tiers=args.tiers,fixture_sha256=identity,fixture_trained=False,tests=receipts,
                physical_remote_pc_tested=False,real_xq_model_tested=False)
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--exe',required=True); p.add_argument('--backend',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--mixed',action='store_true'); p.add_argument('--tiers',action='store_true')
    run(p.parse_args())
