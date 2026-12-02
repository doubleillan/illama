"""Fixtures for mixing files of one model across stages (`illama stage --mix`, `illama serve --stage-mix`), from a
test-llama-archs fixture A (no real weights):

  tuned  - A with every layer weight (blk.*) changed, as a fine-tune (an abliteration, say) changes them, and the
           two-dimensional layer weights stored as Q8_0: another file, another precision, the same vocabulary
  merged - A's input layer and layers [0, k), tuned's layers [k, n) and A's output layer, in one file: what a chain of
           A's stages before k and tuned's from k computes, run whole as the reference

  python tools/illama/cluster/make_mix_fixture.py A.gguf K OUT_DIR [NOISE]   (the change's standard deviation, 0.02)
"""
from standalone_layout import ROOT as INSTALL_ROOT
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(INSTALL_ROOT / 'engine/deps' / 'illama' / 'gguf-py'))
import gguf  # noqa: E402


def copy_metadata(reader, writer):
    for key, field in reader.fields.items():
        if key.startswith('GGUF.') or key == 'general.architecture': continue
        vtype = field.types[0]
        if vtype == gguf.GGUFValueType.ARRAY:
            value = field.contents()
            if not value: continue   # an empty array (the writer refuses them; the loader reads them as absent)
            writer.add_key_value(key, value, vtype, sub_type=field.types[-1])
        else:
            writer.add_key_value(key, field.contents(), vtype)


def layer(name):
    return int(name.split('.')[1]) if name.startswith('blk.') else None


def write(src, dst, pick):
    """dst: src's metadata, each tensor as pick(name, array, type) returns (array, type)"""
    reader = gguf.GGUFReader(src)
    arch = reader.fields['general.architecture'].contents()
    writer = gguf.GGUFWriter(dst, arch)
    copy_metadata(reader, writer)
    for t in reader.tensors:
        data = np.array(t.data, copy=True)
        if t.tensor_type == gguf.GGMLQuantizationType.F16: data = data.view(np.float16).astype(np.float32)
        shape = [int(x) for x in reversed(t.shape.tolist())]   # numpy order
        data = data.reshape(shape) if t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16) else data
        arr, qtype = pick(t.name, data, t.tensor_type)
        if qtype == gguf.GGMLQuantizationType.Q8_0:
            writer.add_tensor(t.name, gguf.quants.quantize(arr, qtype), raw_shape=gguf.quants.quant_shape_to_byte_shape(arr.shape, qtype), raw_dtype=qtype)
        elif qtype == gguf.GGMLQuantizationType.F16:
            writer.add_tensor(t.name, arr.astype(np.float16))
        else:
            writer.add_tensor(t.name, arr.astype(np.float32))
    writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_tensors_to_file(); writer.close()


NOISE = float(sys.argv[4]) if len(sys.argv) > 4 else 0.02


def tuned_value(name, arr):
    rng = np.random.default_rng(abs(hash(name)) % (2 ** 32))
    return arr + rng.normal(0, NOISE, arr.shape).astype(np.float32)


def main():
    a, k, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    tuned, merged = out / 'tuned-q8_0.gguf', out / f'merged-{k}.gguf'

    def tune(name, arr, qtype):
        if layer(name) is None: return arr, qtype
        arr = tuned_value(name, arr)
        return arr, gguf.GGMLQuantizationType.Q8_0 if arr.ndim == 2 and arr.shape[-1] % 32 == 0 else gguf.GGMLQuantizationType.F32
    write(a, tuned, tune)

    # the reference: tuned's late layers, read back from the Q8_0 file exactly as stored
    late = {t.name: t for t in gguf.GGUFReader(tuned).tensors if layer(t.name) is not None and layer(t.name) >= k}
    gguf_writer_tensors = []
    reader = gguf.GGUFReader(a)
    writer = gguf.GGUFWriter(merged, reader.fields['general.architecture'].contents())
    copy_metadata(reader, writer)
    for t in reader.tensors:
        src = late.get(t.name, t)
        if src.tensor_type == gguf.GGMLQuantizationType.Q8_0:
            writer.add_tensor(t.name, np.array(src.data, copy=True), raw_shape=np.array(src.data).shape, raw_dtype=src.tensor_type)
        else:
            shape = [int(x) for x in reversed(src.shape.tolist())]
            writer.add_tensor(t.name, np.array(src.data, copy=True).reshape(shape))
    writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_tensors_to_file(); writer.close()
    print(tuned, merged)


if __name__ == '__main__':
    main()
