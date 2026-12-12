"""Check GPU assignment in a uniform MoE stage's reserved decode graph.

Example: python scripts/check_stage_moe_graph.py MODEL --layers 4 --engram-file TABLE
Loads the first layers with bounded expert caches. No network or generation.
"""
import argparse
import os
from pathlib import Path
import re
import secrets
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--engine", type=Path, default=Path(__file__).resolve().parents[1] / "bin/illama.exe")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--engram-file", type=Path)
    parser.add_argument("--expert-rank", type=Path)
    args = parser.parse_args()
    cmd = [
        str(args.engine.resolve()), "stage", "--kind", "llama", "--model", str(args.model),
        "--layers", f"0:{args.layers}", "--hidden-out", "--capacity", "512", "--context", "512",
        "--batch", "6", "--span", "1", "--gpu-layers", "99", "--gpu", str(args.gpu),
        "--expert-placement", "on", "--slots-gib", "2.1", "--arena-gib", "3.5",
    ]
    if args.engram_file:
        cmd.extend(["--engram-file", str(args.engram_file)])
    if args.expert_rank:
        cmd.extend(["--expert-rank", str(args.expert_rank)])
    env = dict(os.environ, MOE_CLUSTER_KEY=secrets.token_hex(32),
               ILLAMA_STAGE_LOG="1", GGML_SCHED_DEBUG="2")
    result = subprocess.run(cmd, input=b"quit\n", capture_output=True, env=env)
    log = result.stderr.decode("utf-8", errors="replace")
    if result.returncode or "attached 3-tier IllamaMoeTier for uniform-quant" not in log:
        raise SystemExit(f"Uniform MoE stage load failed ({result.returncode})\n{log[-1600:]}")
    graphs = {}
    for block in log.split("graph_reserve: reserving")[1:]:
        size = re.search(r"n_tokens\s*=\s*(\d+)", block)
        if size:
            graphs[int(size[1])] = block
    for n in (1, 6):
        block = graphs.get(n, "")
        placements = re.findall(r"CUSTOM\):\s*ffn_moe_out-(\d+) .*?\[\s*(\w+)", block)
        cuda_splits = len(re.findall(r"## SPLIT #\d+: CUDA", block))
        gpu_count = sum(dev.startswith("CUDA") for _, dev in placements)
        print(f"tokens={n} GPU_MoE={gpu_count}/{len(placements)} CUDA_splits={cuda_splits}")
        # Verify is reserved before expert placement is known. At execution the
        # layer's actual residency determines whether it can use the GPU path.
        if not placements:
            raise SystemExit(f"Missing MoE nodes for {n} token(s)")
        if n == 1 and gpu_count != len(placements):
            raise SystemExit(f"Expected GPU MoE nodes, got {placements}")


if __name__ == "__main__":
    main()
