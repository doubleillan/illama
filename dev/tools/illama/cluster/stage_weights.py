"""Opt-in compact stage GGUFs; pinned HTTP ranges, bounded reads and resumable jobs.

Only selected tensor payloads are fetched. Source whole-file SHA is provenance,
NOT a claim that unrequested source bytes were independently verified.
"""
import argparse
import base64
import contextlib
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import time
import urllib.request

REPO = 'IndrasMirror/DeepSeek-V4.1-Flash-1017-XQ-Uncensored'
REV = '9d3c01d86709261e51d566b02e1dda75f40d009a'
SOURCE_SHA = '73df1934302f867601dd27f7fca59109d9b11674f50cc60526ec2a1cd4f3d389'
BASE_NAME = 'V41-XQ-1017-v3.gguf'
BLOCKS = {0:(1,4), 1:(1,2), 8:(32,34), 11:(256,110), 24:(1,1),
          26:(1,4), 42:(64,18), 143:(128,28)}
SCALARS = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(data): return hashlib.sha256(data).hexdigest()
def atomic_json(path, value):
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while b:=f.read(8<<20): h.update(b)
    return h.hexdigest()

def small_url(url, limit=16<<20):
    with urllib.request.urlopen(url,timeout=40) as r:
        b=r.read(limit+1)
    if len(b)>limit: raise ValueError('metadata exceeds bounded read')
    return b

class Source:
    def __init__(self, info):
        self.info=info; self.size=info['bytes']
    def pieces(self, offset, length):
        if offset<0 or length<0 or offset+length>self.size: raise ValueError('source range outside file')
        if 'local' in self.info:
            with open(self.info['local'],'rb') as f:
                f.seek(offset)
                while length:
                    b=f.read(min(length,4<<20))
                    if not b: raise IOError('short local range')
                    length-=len(b); yield b
            return
        for part in self.info['parts']:
            a=max(offset,part['start']); z=min(offset+length,part['start']+part['size'])
            if a>=z: continue
            lo=a-part['start']; hi=z-part['start']-1
            url=f"https://huggingface.co/{self.info['repo']}/resolve/{self.info['revision']}/{part['path']}"
            # Vary the resolver query by range; intermediary caches must not reuse a prior 206 body.
            url+=f'?illama_range={lo}-{hi}'
            req=urllib.request.Request(url,headers={'Range':f'bytes={lo}-{hi}','Accept-Encoding':'identity'})
            with urllib.request.urlopen(req,timeout=60) as r:
                expected=f"bytes {lo}-{hi}/{part['size']}"
                if r.status!=206 or r.headers.get('Content-Range')!=expected:
                    raise ValueError('server ignored or changed the requested range')
                if r.headers.get('Content-Encoding','identity')!='identity': raise ValueError('encoded range')
                remaining=z-a
                while remaining:
                    b=r.read(min(remaining,4<<20))
                    if not b: raise IOError('short HTTP range')
                    remaining-=len(b); yield b
    def read(self, offset, length): return b''.join(self.pieces(offset,length))

class Reader:
    def __init__(self, source): self.s=source; self.pos=0; self.cache=b''; self.at=0
    def take(self,n):
        if n<0 or n>64<<20 or self.pos+n>self.s.size: raise ValueError('invalid GGUF length')
        if not self.at<=self.pos<=self.pos+n<=self.at+len(self.cache):
            self.at=self.pos; self.cache=self.s.read(self.pos,min(self.s.size-self.pos,max(n,1<<20)))
        b=self.cache[self.pos-self.at:self.pos-self.at+n]; self.pos+=n; return b
    def unpack(self,fmt): return struct.unpack('<'+fmt,self.take(struct.calcsize('<'+fmt)))
    def string(self): return self.take(self.unpack('Q')[0]).decode('utf-8')
    def value(self,t,depth=0):
        if depth>1: raise ValueError('nested GGUF arrays unsupported')
        if t in SCALARS: return self.unpack(SCALARS[t])[0]
        if t==8: return self.string()
        if t==9:
            st,n=self.unpack('IQ')
            if n>2000000: raise ValueError('oversized GGUF array')
            if st in SCALARS:
                return list(self.unpack(str(n)+SCALARS[st]))
            return [self.value(st,depth+1) for _ in range(n)]
        raise ValueError('unsupported metadata type '+str(t))

def parse(source):
    r=Reader(source); magic,version,nt,nk=r.unpack('4sIQQ')
    if magic!=b'GGUF' or version!=3 or nt>100000 or nk>100000: raise ValueError('unsupported GGUF header')
    records=[]; meta={}
    for _ in range(nk):
        start=r.pos; name=r.string(); typ=r.unpack('I')[0]; value=r.value(typ)
        if name in meta: raise ValueError('duplicate metadata')
        # Header is small; preserve every original record byte exactly.
        records.append((name,start,r.pos-start)); meta[name]=value
    tensors=[]; names=set()
    for _ in range(nt):
        name=r.string(); ndim=r.unpack('I')[0]
        if not 1<=ndim<=4 or name in names: raise ValueError('invalid tensor')
        names.add(name); shape=list(r.unpack('Q'*ndim)); typ,off=r.unpack('IQ')
        if typ not in BLOCKS: raise ValueError('unsupported tensor type '+str(typ))
        block,nb=BLOCKS[typ]; count=math.prod(shape)
        if not all(shape) or shape[0]%block: raise ValueError('invalid tensor shape')
        tensors.append(dict(name=name,shape=shape,type=typ,offset=off,bytes=count//block*nb))
    alignment=meta.get('general.alignment',32)
    if alignment<1 or alignment>65536 or alignment&(alignment-1): raise ValueError('invalid alignment')
    data_start=(r.pos+alignment-1)//alignment*alignment
    header=source.read(0,data_start)
    for t in tensors:
        if data_start+t['offset']+t['bytes']>source.size: raise ValueError('tensor exceeds source')
    last=0
    for t in sorted(tensors,key=lambda x:x['offset']):
        if t['offset']<last: raise ValueError('overlapping tensors')
        last=t['offset']+t['bytes']
    return meta,[(name,header[start:start+n]) for name,start,n in records],tensors,data_start

def string(s):
    b=s.encode('utf-8'); return struct.pack('<Q',len(b))+b
def kv(name,t,v):
    raw=string(v) if t==8 else (struct.pack('<IQ',4,len(v))+struct.pack('<'+'I'*len(v),*v) if t==9 else struct.pack('<'+SCALARS[t],v))
    return string(name)+struct.pack('<I',t)+raw

def remote_info():
    root=f'https://huggingface.co/{REPO}/resolve/{REV}/'
    sums=small_url(root+'v3/SHA256SUMS').decode()
    expected={line.split()[1]:line.split()[0] for line in sums.splitlines() if line.strip()}
    if expected.get(BASE_NAME)!=SOURCE_SHA: raise ValueError('pinned source checksum changed')
    listing=json.loads(small_url(f'https://huggingface.co/api/models/{REPO}/tree/{REV}/v3?recursive=false&expand=false'))
    parts=[]; offset=0
    for i in range(1,17):
        path=f'v3/{BASE_NAME}.part-{i:02d}-of-16'
        item=next(x for x in listing if x['path']==path)
        digest=item['lfs']['oid']
        if expected.get(path.split('/')[-1])!=digest: raise ValueError('part checksum mismatch')
        parts.append(dict(path=path,size=item['size'],sha256=digest,start=offset)); offset+=item['size']
    return dict(repo=REPO,revision=REV,sha256=SOURCE_SHA,bytes=offset,parts=parts)

def make_plan(info,lo,hi,chunk_bytes=64<<20):
    source=Source(info); meta,records,tensors,start=parse(source)
    nl=meta['deepseek41.num_hidden_layers']
    if not 0<=lo<hi<=nl or (lo!=0 and hi!=nl) or (lo==0 and hi==nl): raise ValueError('choose one front/back stage')
    if meta.get('general.architecture')!='deepseek41': raise ValueError('unsupported architecture')
    selected=[]
    for t in tensors:
        match=re.fullmatch(r'blk\.(\d+)\..+',t['name'])
        if match: keep=lo<=int(match[1])<hi
        elif t['name']=='token_embd.weight': keep=lo==0
        elif t['name'] in ('output.weight','output_norm.weight'): keep=hi==nl
        else: raise ValueError('unknown global tensor '+t['name'])
        if keep: selected.append(dict(t,source_offset=start+t['offset']))
    present={int(re.match(r'blk\.(\d+)\.',t['name'])[1]) for t in selected if t['name'].startswith('blk.')}
    if present!=set(range(lo,hi)): raise ValueError('missing stage layers')
    selected.sort(key=lambda t:t['source_offset'])
    records=[b for k,b in records if k!='illama.v41.partial_layers' and not k.startswith('illama.stage.')]
    records += [kv('illama.v41.partial_layers',9,list(range(lo,hi))),kv('illama.stage.version',4,1),
                kv('illama.stage.lo',4,lo),kv('illama.stage.hi',4,hi),kv('illama.stage.source_sha256',8,info['sha256']),
                kv('illama.stage.source_revision',8,info.get('revision','local-fixture'))]
    align=meta.get('general.alignment',32); offset=0; tis=[]
    for t in selected:
        t['offset']=offset
        tis.append(string(t['name'])+struct.pack('<I',len(t['shape']))+struct.pack('<'+'Q'*len(t['shape']),*t['shape'])+struct.pack('<IQ',t['type'],offset))
        offset=(offset+t['bytes']+align-1)//align*align
    header=struct.pack('<4sIQQ',b'GGUF',3,len(tis),len(records))+b''.join(records)+b''.join(tis)
    header+=bytes((-len(header))%align)
    jobs=[]
    for t in selected:
        for pos in range(0,t['bytes'],chunk_bytes):
            jobs.append(dict(source_offset=t['source_offset']+pos,offset=len(header)+t['offset']+pos,
                             bytes=min(chunk_bytes,t['bytes']-pos)))
    plan=dict(version=1,source=info,lo=lo,hi=hi,n_layers=nl,role='front' if lo==0 else 'back',
              output_name=f'{BASE_NAME[:-5]}.{lo:02d}-{hi-1:02d}.gguf',header=base64.b64encode(header).decode(),
              output_bytes=len(header)+offset,payload_bytes=sum(t['bytes'] for t in selected),tensors=selected,jobs=jobs)
    plan['plan_sha256']=sha(json.dumps(plan,sort_keys=True,separators=(',',':')).encode())
    return plan

@contextlib.contextmanager
def lock_file(path):
    f=Path(path).open('a+b'); f.seek(0); f.write(b'0'); f.flush(); f.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield
    finally: f.close()

def download(plan, dest, max_jobs=None):
    dest=Path(dest); dest.mkdir(parents=True,exist_ok=True)
    test=dict(plan); expected=test.pop('plan_sha256')
    if sha(json.dumps(test,sort_keys=True,separators=(',',':')).encode())!=expected: raise ValueError('plan changed')
    output=dest/plan['output_name']; partial=output.with_suffix(output.suffix+'.partial')
    receipt=output.with_suffix(output.suffix+'.stage.json'); journal=dest/'chunks.jsonl'; status=dest/'download-status.json'
    header=base64.b64decode(plan['header']); source=Source(plan['source']); jobs=plan['jobs']
    state=dict(state='preparing',pid=os.getpid(),source_revision=plan['source'].get('revision'),host=os.environ.get('COMPUTERNAME'),
               output=str(output),lo=plan['lo'],hi=plan['hi'],total_bytes=plan['payload_bytes'],completed_bytes=0,updated_utc=now())
    def update(**values): state.update(values,updated_utc=now()); atomic_json(status,state)
    with lock_file(dest/'download.lock'):
        saved=dest/'download-plan.json'
        if saved.exists() and json.loads(saved.read_text())['plan_sha256']!=expected: raise ValueError('destination belongs to another plan')
        if not saved.exists(): atomic_json(saved,plan)
        if output.exists():
            manifest=json.loads(receipt.read_text())
            if manifest['plan_sha256']!=expected or file_sha(output)!=manifest['file_sha256']: raise ValueError('existing final file mismatch')
            update(state='complete',completed_bytes=plan['payload_bytes']); return
        if not partial.exists():
            if journal.exists() and journal.stat().st_size: raise ValueError('chunk journal has no partial file')
            with partial.open('xb') as f: f.write(header); f.flush(); os.fsync(f.fileno())
        entries=[]
        if journal.exists():
            raw=journal.read_bytes(); valid=0
            for line in raw.splitlines(keepends=True):
                if not line.endswith(b'\n'): break
                entries.append(json.loads(line)); valid+=len(line)
            if valid!=len(raw):
                with journal.open('r+b') as f: f.truncate(valid)
        if len(entries)>len(jobs): raise ValueError('too many completed jobs')
        update(state='checking_resume')
        with partial.open('r+b') as f:
            if f.read(len(header))!=header: raise ValueError('partial header mismatch')
            for i,entry in enumerate(entries):
                j=jobs[i]
                if entry['index']!=i: raise ValueError('invalid chunk order')
                f.seek(j['offset']); b=f.read(j['bytes'])
                if len(b)!=j['bytes'] or sha(b)!=entry['sha256']: raise ValueError('saved chunk checksum failed')
            completed=sum(j['bytes'] for j in jobs[:len(entries)])
            if shutil.disk_usage(dest).free < plan['payload_bytes']-completed+(1<<30): raise ValueError('insufficient free disk')
            start_time=time.monotonic(); start_completed=completed; last_update=0; retries=0
            update(state='downloading',completed_bytes=completed)
            with journal.open('ab') as log:
                for i in range(len(entries),len(jobs)):
                    j=jobs[i]
                    if max_jobs is not None and i>=max_jobs: update(state='paused_test',completed_bytes=completed); return
                    while True:
                        h=hashlib.sha256(); received=0; f.seek(j['offset'])
                        try:
                            for b in source.pieces(j['source_offset'],j['bytes']):
                                f.write(b); h.update(b); received+=len(b)
                                if time.monotonic()-last_update>3:
                                    elapsed=max(.01,time.monotonic()-start_time)
                                    update(completed_bytes=completed,received_bytes=completed+received,
                                           bytes_per_second=(completed+received-start_completed)/elapsed,job=i,retries=retries)
                                    last_update=time.monotonic()
                            if received!=j['bytes']: raise IOError('short selected tensor range')
                            f.flush(); os.fsync(f.fileno())
                            log.write((json.dumps(dict(index=i,sha256=h.hexdigest()))+'\n').encode()); log.flush(); os.fsync(log.fileno())
                            completed+=received; break
                        except (OSError,TimeoutError) as e:
                            retries+=1; update(state='retrying',error=type(e).__name__,retries=retries,completed_bytes=completed)
                            # Only this uncommitted job is retried; committed payloads stay untouched.
                            time.sleep(min(60,2**min(retries,6))); update(state='downloading')
                f.truncate(plan['output_bytes']); f.flush(); os.fsync(f.fileno())
        update(state='verifying',completed_bytes=completed,received_bytes=completed)
        digest=file_sha(partial)
        manifest=dict(version=1,complete=True,source_sha256=plan['source']['sha256'],source=plan['source'],
                      lo=plan['lo'],hi=plan['hi'],role=plan['role'],plan_sha256=expected,file_sha256=digest,
                      file_bytes=plan['output_bytes'],tensor_count=len(plan['tensors']),completed_utc=now(),
                      verification='pinned HTTPS ranges; per-chunk and compact-file SHA-256; original whole-file hash not recomputed')
        atomic_json(receipt,manifest)
        os.replace(partial,output)
        update(state='complete',file_sha256=digest,completed_utc=now())

def inspect_stage(path):
    p=Path(path)
    source=Source(dict(local=str(p),bytes=p.stat().st_size))
    # Identity detection must not restrict the tensor types of an ordinary full model.
    r=Reader(source); magic,version,nt,nk=r.unpack('4sIQQ')
    if magic!=b'GGUF' or version!=3 or nk>100000: raise ValueError('unsupported GGUF header')
    meta={}
    for _ in range(nk):
        name=r.string(); typ=r.unpack('I')[0]; value=r.value(typ)
        if name in meta: raise ValueError('duplicate metadata')
        meta[name]=value
    if 'illama.stage.version' not in meta: return None
    if meta['illama.stage.version']!=1: raise ValueError('unknown stage format')
    return meta

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('plan'); q.add_argument('--lo',type=int,required=True); q.add_argument('--hi',type=int,required=True)
    q.add_argument('--out',type=Path,required=True); q.add_argument('--local-source',type=Path)
    q=sub.add_parser('download'); q.add_argument('--plan',type=Path,required=True); q.add_argument('--dest',type=Path,required=True)
    a=p.parse_args()
    if a.command=='plan':
        info=dict(local=str(a.local_source.resolve()),bytes=a.local_source.stat().st_size,sha256=file_sha(a.local_source)) if a.local_source else remote_info()
        plan=make_plan(info,a.lo,a.hi); a.out.parent.mkdir(parents=True,exist_ok=True); atomic_json(a.out,plan)
        print(json.dumps({k:plan[k] for k in ('role','lo','hi','output_name','output_bytes','payload_bytes')},indent=2))
    else:
        try: download(json.loads(a.plan.read_text()),a.dest)
        except Exception as e:
            state=a.dest/'download-status.json'
            if state.exists():
                old=json.loads(state.read_text()); old.update(state='failed',error=str(e),updated_utc=now()); atomic_json(state,old)
            raise

if __name__=='__main__': main()
