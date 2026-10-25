"""Small, deterministic deepseek41 model for transport/numerical tests. Not a language model.

Exercises ratio-2 groups, shared ratio-1 KV, changing indexer sources,
candidate selection, mHC, real routed experts and Q8 caches. No model download.
"""
import json
from pathlib import Path
import struct
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import v41_formats as F
import v41_gguf_meta as M

def build(path, mixed=False):
    # The upstream CUDA lightning indexer specializes 128 dimensions / 32 heads.
    # Keep that real kernel shape even in this otherwise miniature model.
    D, L, NH, DH, DR, RQ, OG, OL, HC, FF, NE, NU, V, IH, ID = 256, 6, 2, 64, 16, 32, 2, 32, 4, 256, 8, 2, 64, 32, 128
    ints = dict(hidden_size=D, num_hidden_layers=L, num_attention_heads=NH, head_dim=DH,
                qk_rope_head_dim=DR, q_lora_rank=RQ, o_lora_rank=OL, o_groups=OG,
                sliding_window=8, n_routed_experts=NE, num_experts_per_tok=NU,
                moe_intermediate_size=FF, n_shared_experts=1, hc_mult=HC, hc_sinkhorn_iters=5,
                index_n_heads=IH, index_head_dim=ID, index_topk=4, candidate_source_layer_id=2,
                candidate_topk_blocks=8, candidate_block_size=2, vocab_size=V, max_position_embeddings=1048576)
    floats = {"routed_scaling_factor":1., "hc_eps":1e-6, "rms_norm_eps":1e-6,
              "rope_theta":10000., "compress_rope_theta":10000., "rope_scaling.factor":1.,
              "rope_scaling.beta_fast":32., "rope_scaling.beta_slow":1.,
              "rope_scaling.original_max_position_embeddings":4096., "swiglu_limit":10.}
    records = [M.kv_string("general.architecture", "deepseek41"), M.kv_u32("general.alignment", 32),
               M.kv_string("general.name", "synthetic cluster parity fixture - NOT trained")]
    records += [M.kv_u32("deepseek41."+k,v) for k,v in ints.items()]
    records += [M.kv_f32("deepseek41."+k,v) for k,v in floats.items()]
    records += [M.kv_bool("deepseek41.norm_topk_prob", True), M.kv_string("deepseek41.scoring_func","sqrtsoftplus")]
    arrays = {"compress_ratios":[2,2,1,1,1,1], "kv_source_layer_ids":[0,2], "index_source_layer_ids":[0,2,3,5],
              "engram.layer_ids":[], "engram.rows":[], "engram.token_map":list(range(V)),
              "engram.primes":[], "engram.multipliers":[]}
    records += [M.kv_u32_array("deepseek41."+k,v) for k,v in arrays.items()]
    records += [M.kv_u32("deepseek41.engram.pad_id",0), M.kv_u32("deepseek41.engram.compressed_vocab_size",V),
                M.kv_string("deepseek41.config",json.dumps(dict(engram_n_heads=1,engram_head_dim=32,engram_max_ngram_size=4)))]
    tensors=[]
    def add(name, shape, typ): tensors.append((name,shape,typ))
    add("token_embd.weight",[D,V],F.F16); add("output_norm.weight",[D],F.F32); add("output.weight",[D,V],F.Q8_0)
    mix=(2+HC)*HC
    for l in range(L):
        b=f"blk.{l}."
        for site in ["attn","ffn"]:
            add(b+f"hc_{site}_fn.weight",[HC*D,mix],F.F16)
            add(b+f"hc_{site}_base.weight",[mix],F.F32)
            add(b+f"hc_{site}_scale.weight",[3],F.F32)
            add(b+site+"_norm.weight",[D],F.F32)
        for name,sh,typ in [
            ("attn_sinks.weight",[NH],F.F32), ("attn_q_a.weight",[D,RQ],F.Q8_0),
            ("attn_q_b.weight",[RQ,NH*DH],F.Q8_0), ("attn_q_a_norm.weight",[RQ],F.F32),
            ("attn_kv.weight",[D,DH],F.Q8_0), ("attn_kv_a_norm.weight",[DH],F.F32),
            ("attn_output_a.weight",[NH*DH//OG,OG*OL],F.Q8_0), ("attn_output_b.weight",[OG*OL,D],F.Q8_0),
            ("ffn_gate_inp.weight",[D,NE],F.F32), ("exp_probs_b.bias",[NE],F.F32), ("exp_probs_b_vl.bias",[NE],F.F32),
            ("ffn_gate_shexp.weight",[D,FF],F.Q8_0), ("ffn_up_shexp.weight",[D,FF],F.Q8_0), ("ffn_down_shexp.weight",[FF,D],F.Q8_0),
            ("ffn_gate_exps.weight",[D,FF,NE],F.Q2_0), ("ffn_up_exps.weight",[D,FF,NE],F.Q2_0), ("ffn_down_exps.weight",[FF,D,NE],F.Q2_0)]: add(b+name,sh,typ)
        if l in [0,2]:
            add(b+"attn_compressor_kv.weight",[D,DH],F.F16)
            add(b+"attn_compressor_norm.weight",[DH],F.F32)
            add(b+"indexer.attn_k.weight",[DH,ID],F.F16); add(b+"indexer.k_norm.weight",[ID],F.F32)
            if l==0: add(b+"attn_compressor_gate.weight",[D,DH],F.F16)
        if l in [0,2,3,5]:
            add(b+"indexer.attn_q_b.weight",[RQ,IH*ID],F.F16); add(b+"indexer.proj.weight",[D,IH],F.F16)
    maps={}
    if mixed:
        tensors=[t for t in tensors if '_exps.weight' not in t[0]]
        gu=[F.PTQ1_0,F.PTQ1_0,F.PTQ1_0,F.Q2_0,F.Q2_0,F.Q2_0,F.Q3_K,F.Q3_K]
        down=[F.PTQ1_0,F.Q2_0,F.Q3_K,F.PTQ1_0,F.Q2_0,F.Q3_K,F.Q2_0,F.Q3_K]
        for l in range(L):
            b=f'blk.{l}.'
            for role,types in [('gu',gu),('down',down)]:
                name=b+'ffn_exps_'+role+'_type'; maps[name]=types
                add(name,[NE],F.I32)
            for role,types in [('gate',gu),('up',gu),('down',down)]:
                for typ in sorted(set(types)):
                    sh=[FF,D,types.count(typ)] if role=='down' else [D,FF,types.count(typ)]
                    add(b+'ffn_'+role+'_exps.'+F.TYPE_NAME[typ].lower()+'.weight',sh,typ)
    rng=np.random.default_rng(1701)
    blobs=[]
    for name,sh,typ in tensors:
        w=rng.normal(0,.025,size=tuple(reversed(sh))).astype(np.float32)
        if "norm.weight" in name: w.fill(1)
        elif name.endswith("bias") or "_base.weight" in name or "sinks" in name: w.fill(0)
        elif "_scale.weight" in name: w.fill(.1)
        if typ==F.I32: data=np.array(maps[name],dtype='<i4').tobytes()
        elif typ==F.F32: data=w.astype('<f4').tobytes()
        elif typ==F.F16: data=w.astype('<f2').tobytes()
        elif typ==F.Q8_0: data=F.encode_q8_0(w.reshape(-1,sh[0])).tobytes()
        elif typ==F.Q2_0:
            blocks=w.reshape(-1,sh[0]//64,64)
            scale=np.maximum(-blocks.min(-1),blocks.max(-1)/2).astype(np.float16).astype(np.float32)
            codes=np.clip(np.rint(blocks/scale[...,None]),-1,2).astype(np.int8)
            data=F.pack_q2_0(codes.reshape(-1,sh[0]),scale).tobytes()
        elif typ==F.PTQ1_0:
            blocks=w.reshape(-1,sh[0]//128,128)
            scale=np.abs(blocks).max(-1).astype(np.float16).astype(np.float32)
            codes=np.clip(np.rint(blocks/scale[...,None]),-1,1).astype(np.int8)
            data=F.pack_ptq1_0(codes.reshape(-1,sh[0]),scale).tobytes()
        elif typ==F.Q3_K:
            blocks=w.reshape(-1,sh[0]//256,256)
            scale=(np.abs(blocks).max(-1)/3).astype(np.float16).astype(np.float32)
            codes=np.clip(np.rint(blocks/scale[...,None]),-4,3).astype(np.int8)
            sc=np.ones((blocks.shape[0],sh[0]//16),np.int16)
            data=F.pack_q3_k(codes.reshape(-1,sh[0]),scale,sc).tobytes()
        blobs.append(data)
    infos=[]; offset=0
    for (name,sh,typ),data in zip(tensors,blobs):
        infos.append(M.pack_string(name)+struct.pack('<I',len(sh))+struct.pack('<'+'Q'*len(sh),*sh)+struct.pack('<IQ',typ,offset))
        offset=(offset+len(data)+31)//32*32
    header=struct.pack('<4sIQQ',b'GGUF',3,len(tensors),len(records))+b''.join(records)+b''.join(infos)
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('wb') as f:
        f.write(header); f.write(bytes((-f.tell())%32))
        for data in blobs: f.write(data); f.write(bytes((-f.tell())%32))
    print(json.dumps({"fixture":str(path),"bytes":path.stat().st_size,"trained":False}))

if __name__=='__main__': build(sys.argv[1], '--mixed' in sys.argv)
