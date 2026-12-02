"""dev/tools/mtp_rt.py - build the MTP draft layer's runtime files from a packed MTP GGUF.

    python dev/tools/mtp_rt.py --gguf <path/to/mtp-q2_0-module.gguf> --out <cache/dir>

Writes:
  experts.bin   512 routed experts in the engine's blob layout (gate/up rows
                interleaved, then down rows; Q2_0 codes plane then fp16 scales).
  dense.bin     every other tensor (large projections quantized to Q8_0,
                hyper-connection/router weights kept BF16, RMSNorm weights as
                F32 with the Gemma "+1" offset applied).
  dense.txt     one line per tensor: name kind rows cols offset bytes
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

H, FF, NE = 2560, 640, 512
BLOB = 3 * (H * FF * 18 // 64)
Q8 = {
    "fc_embedding.weight",
    "fc_hidden.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.indexer.index_qk_proj.weight",
    "mlp.shared_expert.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight",
    "mlp.shared_expert.down_proj.weight",
}


def q8_0(x: np.ndarray) -> bytes:
    """ggml quantize_row_q8_0_ref over rows of a 2-D float32 array: 32-value blocks, fp16 d = amax / 127."""
    b = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def blob_of(gu: np.ndarray, dn: np.ndarray) -> bytes:
    """gu: (1280, 720) Q2_0 rows (gate rows 0..639, up rows 640..1279); dn: (2560, 180)."""
    gub = gu.reshape(2 * FF, H // 64, 18)
    inter = np.empty_like(gub)
    inter[0::2] = gub[:FF]
    inter[1::2] = gub[FF:]
    dnb = dn.reshape(H, FF // 64, 18)
    parts = [
        inter[:, :, 2:].tobytes(),
        dnb[:, :, 2:].tobytes(),
        inter[:, :, :2].tobytes(),
        dnb[:, :, :2].tobytes(),
    ]
    out = b"".join(parts)
    assert len(out) == BLOB, len(out)
    return out


def convert(gguf_path: str | Path, out_dir: str | Path) -> Path:
    """Convert a validated Qwen Flash Next MTP GGUF into runtime cache files."""
    folder = str(Path(__file__).resolve().parent)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import mtp_module

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    reader = mtp_module.validate(mtp_module.GGUFReader(gguf_path))
    tens = {t.name: t for t in reader.tensors}
    gu = np.asarray(tens["mtp.layers.0.mlp.experts.gate_up_proj"].data)
    dn = np.asarray(tens["mtp.layers.0.mlp.experts.down_proj"].data)
    assert gu.shape == (NE, 2 * FF, 720) and dn.shape == (NE, H, 180), (gu.shape, dn.shape)
    with open(out / "experts.bin", "wb") as f:
        for e in range(NE):
            f.write(blob_of(gu[e], dn[e]))
    lines = []
    off = 0
    with open(out / "dense.bin", "wb") as f:
        for name, t in tens.items():
            if "experts." in name:
                continue
            short = name[len("mtp."):]
            short = short[len("layers.0."):] if short.startswith("layers.0.") else short
            data = np.asarray(t.data)
            if int(t.tensor_type) == 0:        # F32 norm weights: raw GemmaRMSNorm w -> 1 + w
                arr = data.astype(np.float32) + 1.0
                raw, kind, rows, cols = arr.tobytes(), "f32", 1, arr.size
            else:                              # BF16
                u16 = data.view(np.uint16) if data.dtype != np.uint16 else data
                u16 = u16.reshape(data.shape[0], -1)
                rows, cols = u16.shape
                if short in Q8:
                    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
                    raw, kind = q8_0(f32), "q8_0"
                else:
                    raw, kind = u16.tobytes(), "bf16"
            pad = (-off) % 256
            f.write(b"\0" * pad)
            off += pad
            f.write(raw)
            lines.append(f"{short} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = convert(a.gguf, a.out)
    print(f"experts.bin {NE * BLOB} B -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
