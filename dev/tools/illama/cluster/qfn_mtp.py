"""Lossless Qwen Flash Next MTP relayout for the distributed NextN graph.

The source Q2_0 expert blocks and BF16 projection values are preserved. Gemma
RMSNorm offsets become ordinary RMSNorm scales (+1), exactly as mtp_rt does.
Only module weights are cached; body, embedding and output weights stay separate.
"""
from pathlib import Path
import json,os,struct,sys,tempfile
import standalone_layout as layout

VERSION=1

def convert(source,target):
    packaged=Path(__file__).resolve().parents[2]
    folder=str(packaged if (packaged/'mtp_module.py').is_file() else layout.ROOT/'dev/tools')
    if folder not in sys.path:sys.path.insert(0,folder)
    from mtp_module import GGUFReader,validate
    reader=validate(GGUFReader(source, map_data=False), for_overlay=True)
    tensors={t.name:t for t in reader.tensors}
    # The full-vocabulary output head is used by the standard NextN sampler.
    # It verifies every draft against the distributed target's logits.
    mapping={
      'pre_fc_norm_embedding.weight':'nextn.enorm.weight',
      'pre_fc_norm_hidden.weight':'nextn.hnorm.weight',
      'hyper_connection_mixer.hc_norm.weight':'nextn.hc_head_norm.weight',
      'hyper_connection_mixer.input_mix_weight_down.weight':'nextn.hc_head_down.weight',
      'hyper_connection_mixer.input_mix_weight_up.weight':'nextn.hc_head_up.weight',
      'mlp.gate.weight':'ffn_gate_inp.weight','mlp.shared_expert_gate.weight':'ffn_gate_inp_shexp.weight',
      'mlp.shared_expert.gate_proj.weight':'ffn_gate_shexp.weight',
      'mlp.shared_expert.up_proj.weight':'ffn_up_shexp.weight',
      'mlp.shared_expert.down_proj.weight':'ffn_down_shexp.weight',
      'self_attn.q_proj.weight':'attn_q.weight','self_attn.k_proj.weight':'attn_k.weight',
      'self_attn.v_proj.weight':'attn_v.weight','self_attn.o_proj.weight':'attn_output.weight',
      'self_attn.q_norm.weight':'attn_q_norm.weight','self_attn.k_norm.weight':'attn_k_norm.weight',
      'self_attn.indexer.q_layernorm.weight':'indexer.q_norm.weight',
      'self_attn.indexer.k_layernorm.weight':'indexer.k_norm.weight'}
    for prefix,dest in [('attn_hyper_connection','hc_attn'),('mlp_hyper_connection','hc_ffn')]:
        for src,suffix in [('hc_norm','norm'),('input_mix_weight_down','down'),('input_mix_weight_up','up'),('block_inject_weight','inject')]:
            mapping[prefix+'.'+src+'.weight']=dest+'_'+suffix+'.weight'
    def get(short):
        return tensors[('mtp.' if short in mapping and not short.startswith(('mlp.','self_attn.','attn_hyper','mlp_hyper')) else 'mtp.layers.0.')+short]
    # Each recipe describes source byte ranges. Even the largest expert tensor
    # is copied in bounded chunks with the CPython standard library.
    entries=[]
    def span(t, offset=0, size=None):
        size=t.nbytes-offset if size is None else size
        if offset<0 or size<0 or offset+size>t.nbytes:raise ValueError(f'Invalid source range in {t.name}')
        return reader.data_offset+t.offset+offset,size
    def add(name,shape,kind,parts,norm_type=None):
        entries.append(('blk.48.'+name,shape,kind,parts,norm_type))
    for short,name in mapping.items():
        t=get(short)
        norm=len(t.shape)==1
        add(name,t.shape,0 if norm else t.tensor_type,[span(t)],t.tensor_type if norm else None)
    fc=[tensors['mtp.fc_embedding.weight'],tensors['mtp.fc_hidden.weight']]
    row=2560*2
    add('nextn.eh_proj.weight',[5120,2560],30,[span(t,i*row,row) for i in range(2560) for t in fc])
    qk=tensors['mtp.layers.0.self_attn.indexer.index_qk_proj.weight']
    add('indexer.q_proj.weight',[2560,512],30,[span(qk,0,512*row)])
    add('indexer.k_proj.weight',[2560,128],30,[span(qk,512*row)])
    fused=tensors['mtp.layers.0.mlp.experts.gate_up_proj']
    half=fused.nbytes//(2*512)
    for part,name in enumerate(('ffn_gate_exps.weight','ffn_up_exps.weight')):
        add(name,[2560,640,512],fused.tensor_type,[span(fused,(2*i+part)*half,half) for i in range(512)])
    down=tensors['mtp.layers.0.mlp.experts.down_proj']
    add('ffn_down_exps.weight',down.shape,down.tensor_type,[span(down)])
    def string(value):
        raw=value.encode('utf8');return struct.pack('<Q',len(raw))+raw
    meta=[('general.architecture',8,string('qwen4exp-mtp-overlay')),('illama.mtp.version',4,struct.pack('<I',VERSION)),
          ('illama.mtp.trunk_layers',4,struct.pack('<I',48)),('illama.mtp.hnorm_global',7,b'\x01')]
    header=b'GGUF'+struct.pack('<IQQ',3,len(entries),len(meta))
    header+=b''.join(string(k)+struct.pack('<I',typ)+data for k,typ,data in meta)
    offset=0
    for name,shape,kind,parts,norm in entries:
        header+=string(name)+struct.pack('<I',len(shape))+struct.pack('<'+'Q'*len(shape),*shape)+struct.pack('<IQ',kind,offset)
        size=shape[0]*4 if norm is not None else sum(size for _,size in parts)
        offset=(offset+size+31)//32*32
    with open(source,'rb') as src,open(target,'wb') as dst:
        dst.write(header)
        for _,_,_,parts,norm in entries:
            dst.write(bytes(-dst.tell()%32))
            for pos,size in parts:
                src.seek(pos)
                while size:
                    block=src.read(min(size,4<<20))
                    if not block:raise ValueError('Truncated MTP source')
                    size-=len(block)
                    if norm is not None:
                        if norm==30:
                            block=b''.join(b'\x00\x00'+pair for pair, in struct.iter_unpack('2s',block))
                        block=b''.join(struct.pack('<f',x+1) for x, in struct.iter_unpack('<f',block))
                    dst.write(block)
    return {'source':str(source),'target':str(target),'tensor_count':len(entries),'version':VERSION}

def prepare(source):
    source=Path(source)
    def identity():
        st=source.stat()
        return '-'.join(format(x,'x') for x in (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns))
    key=identity()
    root=layout.ROOT/'connection-data/cache/mtp-distributed';root.mkdir(parents=True,exist_ok=True)
    target=root/(key+'-graph'+str(VERSION)+'.gguf')
    receipt=target.with_suffix('.json')
    if target.is_file() and receipt.is_file():
        saved=json.loads(receipt.read_text(encoding='utf-8'))
        if saved.get('identity')==key and saved.get('bytes')==target.stat().st_size:return str(target)
    fd,tmp=tempfile.mkstemp(dir=root,suffix='.tmp');os.close(fd);temp=Path(tmp)
    note=temp.with_suffix('.json.tmp')
    try:
        saved=convert(source,temp)
        if identity()!=key:raise RuntimeError('MTP 파일이 변환 중에 변경되었습니다.')
        saved.update(target=str(target),identity=key,bytes=temp.stat().st_size)
        note.write_text(json.dumps(saved,ensure_ascii=False,indent=2),encoding='utf-8')
        os.replace(temp,target);os.replace(note,receipt)
    finally:
        temp.unlink(missing_ok=True)
        note.unlink(missing_ok=True)
    return str(target)

