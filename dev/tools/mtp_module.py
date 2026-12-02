"""Single-file native MTP module packaging and derived-cache preparation.

The input is Illama's Qwen Flash Next Q2_0 GGUF, not a general llama.cpp draft.
No GPU or third-party GGUF reader is needed. Existing source files are never removed.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, shutil, struct, tempfile, time
from pathlib import Path
from types import SimpleNamespace

VOCAB_KEY = 'illama.mtp.draft_vocab'
VERSION = 1
FILES = ('dense.bin', 'dense.txt', 'experts.bin', 'draft_vocab.bin')
SCALARS = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda:f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()

class GGUFReader:
    """Bounded little-endian GGUF v3 reader for this explicitly supported format."""
    def __init__(self, path, *, map_data=True):
        self.path = Path(path)
        size = self.path.stat().st_size
        self.metadata = {}; self.tensors = []
        with self.path.open('rb') as f:
            def read(n):
                if n < 0 or n > (16 << 20): raise ValueError('GGUF field exceeds limit')
                b=f.read(n)
                if len(b)!=n: raise ValueError('Truncated GGUF')
                return b
            def u(fmt): return struct.unpack('<'+fmt,read(struct.calcsize('<'+fmt)))[0]
            def string(): return read(u('Q')).decode('utf-8')
            def value(t, depth=0):
                if t in SCALARS: return u(SCALARS[t])
                if t==8: return string()
                if t==9 and depth==0:
                    st,n=u('I'),u('Q')
                    if n>1_000_000 or st not in SCALARS: raise ValueError('Unsupported GGUF array')
                    return list(struct.unpack('<'+str(n)+SCALARS[st],read(n*struct.calcsize(SCALARS[st]))))
                raise ValueError('Unsupported GGUF metadata type')
            if read(4)!=b'GGUF' or u('I')!=3: raise ValueError('Expected little-endian GGUF v3')
            nt,nk=u('Q'),u('Q')
            if nt>128 or nk>4096: raise ValueError('Not a bounded MTP module')
            for _ in range(nk):
                k=string()
                if k in self.metadata: raise ValueError('Duplicate GGUF metadata')
                self.metadata[k]=value(u('I'))
            self.kv_end=f.tell()
            seen=set()
            for _ in range(nt):
                name=string(); nd=u('I')
                if name in seen or not 1<=nd<=4: raise ValueError('Invalid tensor descriptor')
                seen.add(name); dims=tuple(u('Q') for _ in range(nd)); typ=u('I'); offset=u('Q')
                if any(d<=0 or d>1_000_000 for d in dims): raise ValueError('Invalid tensor dimensions')
                n=math.prod(dims)
                if typ==0: dtype='<f4'; shape=tuple(reversed(dims)); nb=n*4
                elif typ==30: dtype='<u2'; shape=tuple(reversed(dims)); nb=n*2
                elif typ==42 and dims[0]%64==0:
                    dtype='u1'; shape=tuple(reversed(dims[1:]))+(dims[0]//64*18,); nb=n//64*18
                else: raise ValueError('Unsupported MTP tensor type')
                self.tensors.append(SimpleNamespace(name=name,shape=dims,tensor_type=typ,offset=offset,nbytes=nb,dtype=dtype,data_shape=shape))
            self.descriptor_end=f.tell()
            align=self.metadata.get('general.alignment',32)
            if not isinstance(align,int) or align<1 or align>4096 or align&(align-1): raise ValueError('Invalid GGUF alignment')
            self.alignment=align; self.data_offset=(f.tell()+align-1)//align*align
        spans=[]
        for t in self.tensors:
            start=self.data_offset+t.offset; end=start+t.nbytes
            if t.offset%self.alignment or end>size: raise ValueError('Truncated or unaligned tensor')
            spans.append((start,end))
            if map_data:
                import numpy as np
                t.data=np.memmap(self.path,dtype=t.dtype,mode='r',offset=start,shape=t.data_shape)
        spans.sort()
        if any(a[1]>b[0] for a,b in zip(spans,spans[1:])): raise ValueError('Overlapping tensors')


def validate(reader, *, for_overlay=False):
    if reader.metadata.get('general.architecture')!='qwen4exp-mtp': raise ValueError('Not qwen4exp-mtp')
    if len(reader.tensors)!=31: raise ValueError('Expected 31 MTP tensors')
    specs={
      'fc_embedding.weight':(2560,2560), 'fc_hidden.weight':(2560,2560),
      'hyper_connection_mixer.hc_norm.weight':(10240,),
      'hyper_connection_mixer.input_mix_weight_down.weight':(320,10240),
      'hyper_connection_mixer.input_mix_weight_up.weight':(10240,320),
      'pre_fc_norm_embedding.weight':(2560,), 'pre_fc_norm_hidden.weight':(10240,),
    }
    layer={'mlp.gate.weight':(512,2560),'mlp.shared_expert_gate.weight':(1,2560),
      'mlp.shared_expert.down_proj.weight':(2560,640),'mlp.shared_expert.gate_proj.weight':(640,2560),
      'mlp.shared_expert.up_proj.weight':(640,2560), 'self_attn.indexer.index_qk_proj.weight':(640,2560),
      'self_attn.indexer.k_layernorm.weight':(128,), 'self_attn.indexer.q_layernorm.weight':(128,),
      'self_attn.k_norm.weight':(256,), 'self_attn.q_norm.weight':(256,),
      'self_attn.k_proj.weight':(512,2560), 'self_attn.v_proj.weight':(512,2560),
      'self_attn.o_proj.weight':(2560,6144), 'self_attn.q_proj.weight':(12288,2560)}
    for p in ('attn_hyper_connection','mlp_hyper_connection'):
        for n,shape in [('block_inject_weight.weight',(4,10240)),('hc_norm.weight',(10240,)),('input_mix_weight_down.weight',(320,10240)),('input_mix_weight_up.weight',(10240,320))]: layer[p+'.'+n]=shape
    expected={'mtp.'+k:v for k,v in specs.items()}
    expected.update({'mtp.layers.0.'+k:v for k,v in layer.items()})
    expected.update({'mtp.layers.0.mlp.experts.gate_up_proj':(512,1280,2560),'mtp.layers.0.mlp.experts.down_proj':(512,2560,640)})
    for t in reader.tensors:
        shape=expected.get(t.name)
        typ=42 if '.experts.' in t.name else 0 if shape and len(shape)==1 else 30
        types=(typ,30) if for_overlay else (typ,)
        if shape!=tuple(reversed(t.shape)) or t.tensor_type not in types: raise ValueError('Incompatible tensor: '+t.name)
    return reader


def vocab_bytes(reader):
    values=reader.metadata.get(VOCAB_KEY)
    if not isinstance(values,list) or not values or len(values)>1_000_000 or any(type(x)!=int or x<0 or x>=248320 for x in values) or len(set(values))!=len(values):
        raise ValueError('Module needs an embedded, valid draft vocabulary; package it first')
    return struct.pack('<'+str(len(values))+'i',*values)


def inspect_module(path):
    r=validate(GGUFReader(path)); vocab=vocab_bytes(r)
    return {'architecture':r.metadata['general.architecture'],'tensor_count':len(r.tensors),'vocab_count':len(vocab)//4,'base_sha256':r.metadata.get('illama.mtp.base_sha256'), 'bytes':Path(path).stat().st_size}


def package_module(source, vocab_path, output, base_sha256=None):
    source,output=Path(source),Path(output)
    if source.resolve()==output.resolve() or output.exists(): raise ValueError('Output must be a new file')
    r=validate(GGUFReader(source))
    if VOCAB_KEY in r.metadata: raise ValueError('Module already contains vocabulary')
    raw=Path(vocab_path).read_bytes()
    if not raw or len(raw)%4 or len(raw)>4_000_000: raise ValueError('Invalid vocabulary file')
    vals=list(struct.unpack('<'+str(len(raw)//4)+'i',raw)); r.metadata[VOCAB_KEY]=vals; vocab_bytes(r)
    def s(text):
        b=text.encode('utf-8'); return struct.pack('<Q',len(b))+b
    extra=s(VOCAB_KEY)+struct.pack('<IIQ',9,5,len(vals))+raw
    if base_sha256:
        if len(base_sha256)!=64 or any(c not in '0123456789abcdef' for c in base_sha256): raise ValueError('Invalid base SHA256')
        extra+=s('illama.mtp.base_sha256')+struct.pack('<I',8)+s(base_sha256)
    output.parent.mkdir(parents=True,exist_ok=True)
    # Exclusive output protects originals, even if another caller races this package.
    with source.open('rb') as src, output.open('xb') as dst:
        header=bytearray(src.read(24)); struct.pack_into('<Q',header,16,struct.unpack_from('<Q',header,16)[0]+1+bool(base_sha256))
        dst.write(header); dst.write(src.read(r.kv_end-24)); dst.write(extra)
        dst.write(src.read(r.descriptor_end-r.kv_end)); dst.write(b'\0'*((-dst.tell())%r.alignment))
        src.seek(r.data_offset); shutil.copyfileobj(src,dst,8<<20)
    inspect_module(output)
    return output


def ensure_cache(path, cache_root):
    path=Path(path); info=inspect_module(path); key=sha256(path)
    root=Path(cache_root); root.mkdir(parents=True,exist_ok=True)
    target=root/('mtp-v'+str(VERSION)+'-'+key)
    def valid():
        try:
            manifest=json.loads((target/'manifest.json').read_text())
            return manifest['source_sha256']==key and manifest['version']==VERSION and all(sha256(target/n)==manifest['files'][n] for n in FILES)
        except (OSError,KeyError,ValueError): return False
    if valid(): return target
    lock=root/(target.name+'.lock')
    try: fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError: raise RuntimeError('MTP cache is being prepared (or stale lock needs review): '+str(lock))
    os.close(fd)
    try:
        staging=Path(tempfile.mkdtemp(prefix=target.name+'.building-',dir=root))
        import mtp_rt
        mtp_rt.convert(path,staging)
        r=validate(GGUFReader(path)); (staging/'draft_vocab.bin').write_bytes(vocab_bytes(r))
        if sha256(path)!=key: raise ValueError('MTP module changed during conversion')
        manifest={'version':VERSION,'source_sha256':key,'info':info,'files':{n:sha256(staging/n) for n in FILES}}
        (staging/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        if target.exists():
            # Preserve an invalid old cache for diagnosis; never delete user's data.
            target.rename(root/(target.name+'.invalid-'+str(time.time_ns())))
        staging.rename(target)
        return target
    finally:
        lock.unlink(missing_ok=True)
        # Partial staging is retained for diagnosis on failure.

inspect=inspect_module
prepare=ensure_cache

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('pack'); a.add_argument('--gguf',required=True); a.add_argument('--vocab',required=True); a.add_argument('--out',required=True); a.add_argument('--base-sha256')
    a=sub.add_parser('prepare'); a.add_argument('--gguf',required=True); a.add_argument('--cache',required=True)
    a=sub.add_parser('inspect'); a.add_argument('--gguf',required=True)
    a=p.parse_args()
    if a.command=='pack': print(package_module(a.gguf,a.vocab,a.out,a.base_sha256))
    elif a.command=='prepare': print(ensure_cache(a.gguf,a.cache))
    else: print(json.dumps(inspect_module(a.gguf),indent=2))
