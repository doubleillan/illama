"""Untrained DSpark fixture, only for native integration and rollback tests."""
import struct
from pathlib import Path
import numpy as np
from make_fixture import F,M

def build(path):
    tensors=[]
    def add(name,shape,norm=False,zero=False):tensors.append((name,shape,norm,zero))
    for b in range(3):
        base=f'mtp.{b}.'
        for site in ['attn','ffn']:
            add(base+f'hc_{site}_fn',[1024,24]);add(base+f'hc_{site}_scale',[3]);add(base+f'hc_{site}_base',[24],zero=True)
            add(base+site+'_norm.weight',[256],norm=True)
        for name,shape,norm,zero in [
            ('attn.wq_a.weight',[256,32],False,False),('attn.q_norm.weight',[32],True,False),
            ('attn.wq_b.weight',[32,128],False,False),('attn.wkv.weight',[256,64],False,False),
            ('attn.kv_norm.weight',[64],True,False),('attn.wo_a.weight',[64,64],False,False),
            ('attn.wo_b.weight',[64,256],False,False),('attn.attn_sink',[2],False,True),
            ('ffn.gate.weight',[256,8],False,False),('ffn.gate.bias',[8],False,True)]:add(base+name,shape,norm,zero)
        for kind in ['experts','shared_experts']:
            for role in ['w1','w2','w3']:add(base+f'ffn.{kind}.{role}.weight',[256,256]+([8] if kind=='experts' else []))
    add('mtp.0.main_proj.weight',[768,256]);add('mtp.0.main_norm.weight',[256],norm=True)
    add('mtp.2.norm.weight',[256],norm=True);add('mtp.2.markov_head.embed.weight',[256,64]);add('mtp.2.markov_head.head.weight',[256,64]);add('mtp.2.confidence_head.proj.weight',[512,1],zero=True)
    rng=np.random.default_rng(20261021);infos=[];blobs=[];offset=0
    for name,shape,norm,zero in tensors:
        # Use F32 for norm/mixing scales/biases; matrices are F16.
        typ=F.F32 if len(shape)==1 else F.F16
        w=rng.normal(0,.015,size=tuple(reversed(shape)))
        if norm:w.fill(1)
        if zero:w.fill(0)
        if 'hc_' in name and name.endswith('_scale'):w.fill(.1)
        blob=w.astype('<f4' if typ==F.F32 else '<f2').tobytes();blobs.append(blob)
        infos.append(M.pack_string(name)+struct.pack('<I',len(shape))+struct.pack('<'+'Q'*len(shape),*shape)+struct.pack('<IQ',typ,offset));offset=(offset+len(blob)+31)//32*32
    records=[M.kv_string('general.architecture','deepseek41'),M.kv_u32('general.alignment',32),M.kv_string('general.name','untrained DSpark test fixture')]
    header=struct.pack('<4sIQQ',b'GGUF',3,len(infos),len(records))+b''.join(records)+b''.join(infos)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('wb') as f:
        f.write(header);f.write(bytes((-f.tell())%32))
        for b in blobs:f.write(b);f.write(bytes((-f.tell())%32))
    return path

if __name__=='__main__':
    import sys
    print(build(sys.argv[1]))
