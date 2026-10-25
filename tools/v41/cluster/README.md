# illama — DeepSeek V4.1 two-PC inference engine

illama is an opt-in native Xolotl-based engine, `ds41_cluster`, built from Xolotl commit
`cd965e3c4d1d9309576213e8c6da680c94df3dd0`. It executes real `Ds41Dense` and
`Ds41MoeTier` operations. The existing `ds41_generate` entry point is unchanged.

## Intended machines

| Stage | Layers | GPU | System RAM | Engram |
| --- | --- | --- | --- | --- |
| Front | 0–20 | RTX 5090, 32 GB | 64 GB DDR5 | Both tables, local SSD |
| Back | 21–39 and output head | RTX 5070 Ti, 16 GB | 64 GB DDR4 | None |

The profiles set Q8_0 KV, capacity and active maximum of 1,048,576 positions.
Each stage has its own RAM expert arena (initial budget 48 GiB), VRAM expert cache,
CPU pool and SSD reads. VRAM cache size is calculated after dense weights and KV
allocation, leaving the profile's workspace margin. These are conservative starting
budgets, not a measured optimum on the two target machines. The OS and scratch
allocations still need memory. Some experts can remain on SSD.

`--vram-dynamic on` (the default) lets the expert cache take every byte of VRAM except
the margin and the graph buffers the next pass will need. Before each pass the stage
predicts how far the pass/decode graph buffers grow (`span_graph_bytes`) and, if that
does not fit, re-opens the cache that much smaller; after a prompt's first pass it
records what the prompt's expert buffers took and reserves that for later prompts.
This happens before the allocation because Windows CUDA spills an allocation that does
not fit into system memory instead of failing it. A re-open re-seeds the cache from
the RAM arena and the model file. With `--vram-dynamic on` the margin is extra room
beyond those predictions and may be any value above 0. `--vram-dynamic off` keeps the
cache at its start size. Measured only on the miniature fixture (RTX 5090): resizing
keeps the tokens of a run with the same free VRAM; not yet measured on the real model.

Host RAM works the same way. `--ram-margin-gib` (default 2, any value above 0) is the RAM
left after the arena. An arena larger than the RAM available at start minus that margin
starts smaller instead of refusing. `--ram-dynamic on` (the default) also leaves the first
prompt's pinned host buffers at start and, before a pass that would need more and after
any pass that finds less than the margin available, gives the arena's tail (its
lowest-ranked experts, then read from the model file) back to the OS: unregister,
decommit the tail, register the kept head again. Shrinks only; only for an arena pinned
as one registration on normal pages. A prompt's pinned bounce buffers are sized from the
RAM available and halved when the allocation is refused, instead of ending the process.
Measured only on the miniature fixture.

## Implemented

- Two native processes over one ordered TCP connection, with length-delimited frames.
- Front computes its layers; back computes its layers and greedy output token.
- Shared KV source, indexer and candidate dependencies are obtained from model geometry.
- Each source layer queues its changed cache ranges as soon as that layer's attention
  finishes. A bounded background sender overlaps transfer with subsequent computation.
- Compressed KV/indexer rows are appended by position. Ratio-2 spare rows, compressor
  state, wrapped raw-ring slices, selections and candidate columns are included.
  The old compressed history is not sent again per token.
- Back reconstructs the allowed write list locally. Missing/duplicate/unexpected writes
  or a missing activation handoff fail the step. `StepEnd` fences the stream, then the
  GPU writes are synchronized before the back starts. No cache version counter.
- Fresh long prompts can use encoder-only prefix processing. The distant prefix only
  fills front-side cache sources; the back runs the required replay suffix. Cut points
  preserve original batch boundaries. This is enabled only when the split immediately
  follows the final KV source. Other boundaries require `--no-enc-skip`.
- Text-only, one conversation, ordered append, reset, greedy generation, streaming token IDs.
- Local-tokenizer Python client for a text prompt; local files only, no remote model code.
- Shared-secret authentication and model/config handshake. The launcher computes the
  model's SHA-256 and caches it against file identity, size and modification time.
- Both nodes must use the same `batch` and `span` sizes. Shared index selections depend
  on the attention pass layout; mismatches are rejected during the handshake. The
  initial profiles use batch 128 / span 16 on both nodes. Expert budgets and CPU
  thread counts are independent of those sizes.
- Failure closes the session; an incomplete cache cannot be reused silently.

## Optional cache, I/O and speculation features

The supplied two-PC profiles opt into these features. Native executable defaults
remain `legacy`, `pread`, synchronous copies and `speculation=off`.

- `--engram-cache adaptive --engram-cache-mib 512`: a bounded, four-way Engram row
  cache uses frequency admission, frequency ageing and recency to replace old rows.
  The budget includes rows, metadata and frequency counters, shared across the local
  Engram tables. Hits are copied to batch-owned memory before asynchronous reads.
- `--engram-io ring`: Windows I/O Ring submits groups of up to 32 reads through
  existing file handles and drains completions before reusing buffers. Unsupported
  Windows versions use the existing read path. This is buffered I/O; FLARE's full
  direct-I/O/alignment implementation is not imported.
- `--async-copy`: a separate CUDA copy stream and events overlap cache downloads
  with computation and TCP sending. Eight reusable 4 MiB pinned buffers and the
  64 MiB sender queue bound buffering; a slow network applies backpressure.
- `--speculation lookup`: propose continuations from repeated token sequences in
  the conversation, without an extra model. Draft width adjusts to acceptance, up
  to `--draft-max 5`; full rejection pauses proposals for eight ordinary steps.
- `--speculation dspark --draft-sidecar FILE`: use Xolotl's native DSpark decoder
  on the head node, which must own the final three trunk layers. Both profiles select
  `dspark`; only the back needs the compatible DSpark GGUF. Confidence below
  `--draft-confidence 0.5` stops proposals. The head is shared with the trunk and
  draft memory is allocated before the VRAM expert budget is computed. Default
  noise ID 128799 must match the model.

Verification keeps the normal **one-token trunk graph**. Multi-token verification
changed CUDA quantization/attention numerics in the fixture. Instead, the front
queues one-token steps without waiting for each result so both stages can overlap.
The back verifies each candidate. Rejection restores raw/compressor snapshots and
changed compressed/indexer rows, then replays only accepted tokens. This targets
pipeline occupancy and round trips; no batched-matmul or measured TPS gain is claimed.
Expert placement can still change CPU/GPU quantization numerics, as described below.

## Selected prefix persistence (never automatic)

Providing `--prefix-dir` alone creates no files. Prompts, generation, reset and
normal exit do not save prefixes. Only explicit commands persist a checkpoint:

```text
save-prefix project_context
load-prefix project_context
```

The text client provides corresponding choices:

```powershell
python run_cluster.py profiles/5090-front.json --prompt-file context.txt --save-prefix project_context --max-new-tokens 128
python run_cluster.py profiles/5090-front.json --load-prefix project_context --max-new-tokens 128
```

`--save-prefix` saves the prepared prompt before generation. Native `save-prefix`
saves the accepted conversation at the current command boundary. Combining
`--load-prefix` with `--prompt` appends text using the usual client chat template;
use the token-ID interface when you need a specific multi-turn template.

Each PC stores its own `.front.dsp` or `.back.dsp` in its prefix directory. Files
include a shared save identity, model/configuration identity, token history, active
context limit, next token, attention/compressor state and SHA-256. Complete contents
and layouts are checked before restoring. Both files must belong to the same save.
Names are 1–80 ASCII letters, digits, `_` or `-`; Windows device names are rejected.
Existing names are never overwritten. Native use must supply `--model-id`; the
Python launcher computes the SHA-256 identity.

Writes use `.partial` files. A failed local/second-node save can leave an orphan or
partial file; it cannot be silently loaded as a complete pair. Saving uses a 4 MiB
streaming buffer instead of a full second host copy of the cache. DSpark's auxiliary
draft window is not stored: newly accepted tokens reseed it after restore. Trunk
state and ordinary predictions are retained. There is no automatic reconnect or
automatic checkpoint selection.

## Context changes

`capacity` is physical cache capacity allocated at startup. `context` is the active
maximum, and can be changed within capacity while the model remains loaded:

```text
context 32768
context 1048576
```

Shrinking below the current token position is rejected. This implementation reserves
the 1M cache up front. It does **not** grow physical KV allocation on demand, and it
does not reduce physical KV memory when the logical maximum is reduced.

## Build on this Windows workspace

```powershell
.\tools\v41\cluster\build-local.cmd cpu
.\tools\v41\cluster\build-local.cmd cuda
```

The helper uses installed VS 2022 BuildTools, CUDA 13.2 and the project-local dependency
directory. CUDA architecture is SM120 (RTX 50 series), with the optional MMQ target
built for SM120a to support its block-scaled MMA instructions; the CPU baseline is AVX2.
`build-cluster-cuda/ds41_cluster.exe` is the GPU executable.

Dependency: llama.cpp `3cf03257f219afbe7334045ff7c6a06ac68c627d` plus the repository's
`tools/xolotl/ggml/xolotl-ggml.patch`. The checkout in `deps/` was downloaded
as a source archive. On Windows, apply the patch with `git apply --ignore-space-change
--ignore-whitespace` because the parent checkout can have CRLF patch text. The CMake
reverse check does not ignore whitespace, so it can warn despite a successful patch.
The build enables and checks for the fused V4.1 ops.

For another build host, adjust the compiler/dependency locations in the helper.
No global compiler, CUDA, firewall, model server or environment configuration is changed.
An upstream Engram hot-pack reader in this pin used POSIX functions directly;
it is corrected to the existing portable `ds41_sys` wrappers for Windows compilation
and 64-bit file offsets.

## Start on the target PCs after model files are available

1. Edit `profiles/5090-front.json` and `profiles/5070ti-back.json`: engine executable,
   model file, front tokenizer directory, front Engram directories, worker LAN/VPN IP.
   Change the worker `bind` from loopback to its specific LAN/VPN address when ready.
2. Set the same random `DS41_CLUSTER_KEY` on both consoles (at least 32 characters).
   It is read from the environment, not a command-line argument or log entry.
3. Start the back first, then the front. The worker is single-session; restart it for
   a new connection after the client exits or loses its connection.
4. The text client requires Python and `pip install -r requirements-client.txt`
   (this file is next to `run_cluster.py`). PyTorch is not required. The local build's
   `.venv-client/Scripts/python.exe` already has the tokenizer dependencies.

```powershell
# Back PC
python tools/v41/cluster/run_cluster.py tools/v41/cluster/profiles/5070ti-back.json

# Front PC: tokenizer + chat template are read only from the supplied local directory.
python tools/v41/cluster/run_cluster.py tools/v41/cluster/profiles/5090-front.json `
  --prompt "간단히 자기소개해 주십시오." --max-new-tokens 128
```

The native process also accepts a persistent token-ID interface on stdin when the
launcher is invoked without `--prompt`. Commands and JSON events:

```text
prompt 4 1 2 3 4
generate 32
append 3 5 6 7
generate 32
context 262144
save-prefix selected_context
load-prefix selected_context
reset
quit
```

`prompt` resets the conversation; `append` continues it. The final emitted token is
consumed before `done`, so append starts at the correct next position. `token` events
are flushed immediately. `done` includes the token position, logical context limit,
elapsed milliseconds and cumulative cache/activation wire bytes. Wire bytes exclude
small control/result frames. It also reports cumulative `spec_rounds`, `draft_proposed`
and `draft_accepted`. A command error terminates the session.

`--model-id` in the native executable is an identity supplied by its caller; the native
binary does not hash the full model itself. Use `run_cluster.py` for checked identity.
The loader accepts a full **single-file** Xolotl-compatible GGUF or a compact front/back
GGUF produced by `stage_weights.py`. Only stage-owned weights are loaded into dense
VRAM/expert arenas. Arbitrary split GGUF shards remain unsupported.
DSX's Hadamard-rotated quant (`dsx.expert_rot`) is not supported by this engine.
Combining its shards into one file does not make the model compatible: the expert
input/hidden rotations must also be implemented and validated first.
`stage_weights.py plan --lo 0 --hi 21 --out front-plan.json` selects layers 0..20
and the embedding from pinned XQ V3 byte-split source parts. `download --plan
front-plan.json --dest PATH` requests only selected HTTP ranges and resumes committed
chunks. The output is about 93.30 GB rather than the 162.95 GB original. Keep its
`.gguf.stage.json` receipt next to the completed GGUF. Global layer indices and model
geometry remain unchanged; back-stage layers are not renumbered.

The Python launcher validates each compact file's SHA-256, completion receipt and
metadata before using the common source SHA-256 as model identity. Native stage
role and split must match the embedded range; solo mode rejects compact files.
The source whole-file hash is provenance: unrequested source bytes are not hashed.
Validation uses small untrained mixed-quant fixtures, not the downloaded large model.

The TCP link is **not encrypted**. Use it only on a trusted LAN or an encrypted VPN.
Do not expose port 19441 on the public Internet. The supplied profiles bind only to
loopback until explicitly configured for the second PC.

## Validation and limits

Run the actual native engine in two local processes, and compare against a solo run:

```powershell
python tools/v41/cluster/test_cluster.py --exe build-cluster-cpu/ds41_cluster.exe
python tools/v41/cluster/test_cluster.py --exe build-cluster-cpu/ds41_cluster.exe --mixed
python tools/v41/cluster/test_cluster.py --exe build-cluster-cuda/ds41_cluster.exe --backend cuda --mixed
python tools/v41/cluster/test_cluster.py --exe build-cluster-cuda/ds41_cluster.exe --backend cuda --mixed --tiers
python tools/v41/cluster/test_client.py
python tools/v41/cluster/test_upgrade.py --exe build-cluster-cpu/ds41_cluster.exe --backend cpu
python tools/v41/cluster/test_upgrade.py --exe build-cluster-cuda/ds41_cluster.exe --backend cuda
build-cluster-cpu/test_ds41_cluster_features.exe test-output/feature-components
```

`make_fixture.py` creates a small, untrained, deterministic DeepSeek V4.1 GGUF with
real attention, mHC and routed experts. The mixed fixture includes PTQ1_0, Q2_0 and
Q3_K expert classes. These tests check transport/numerics, not language quality.
Reports are in `test-output/<backend>/report.json` and corresponding mixed/tier folders.
Upgrade reports are in `test-output/upgrade-<backend>/report.json`. They check explicit
save/restart, absence of automatic prefix writes, corrupt/mismatched save rejection,
speculative accept/reject/partial rollback, alternate splits, teacher-forced YOCO
logits/top-8 agreement, lookup and synthetic DSpark integration. YOCO comparisons
start at the completed prompt endpoint after suffix replay has warmed the windows;
the initial replay suffix's intermediate outputs are not claimed equal. Component
tests exercise cache ageing, Windows I/O Ring short reads/recovery and Engram row
equality against ordinary reads.

The no-cache tests compare TCP against one unsplit engine. The mixed-tier tests compare
against `--role reference`: two stages in one process with identical ownership/budgets,
using upstream whole-cache copies instead of the new dirty-range wire protocol. This
controls the CPU/GPU expert placement. CPU expert activations use Q8_K/native packing
while GPU activations use Q8_1, so changing residency can change logits and even greedy
tokens; bit identity across different tier placements is not promised. `reference` is
a small-model test mode, not a way to fit both real-model stages on one GPU.

Tests cover ratio-2 boundaries, shared KV/indexer/candidate dependencies, ring wrap,
decode after prefill, append, reset, maximum-context changes, rejected handshakes,
oversized frames, span mismatches, incomplete steps and out-of-order positions. The 1M-capacity test
reserves 1M positions but feeds only a short prompt; it is **not** a full 1M prefill.

Not established by local fixture tests: real 152 GB XQ V2 generation, Engram disk
performance, the physical 5070 Ti worker, measured 100 Mbps latency/TPS, full 1M
prefill, production memory headroom or language quality. No real model was downloaded
by this implementation task. No OpenAI HTTP API, concurrent requests, automatic
reconnect, physical-cache growth, TLS, model conversion or partial download is
included. Saved prefixes allow explicit recovery in a fresh process. Production
DSpark weights and language quality are not validated by synthetic fixtures.

## Provenance

- Xolotl: https://github.com/Indras-Mirror/Xolotl/tree/cd965e3c4d1d9309576213e8c6da680c94df3dd0
- llama.cpp: https://github.com/ggml-org/llama.cpp/tree/3cf03257f219afbe7334045ff7c6a06ac68c627d
- NVIDIA FLARE Local Inference: https://github.com/NVIDIA/flare-local-inference/tree/47581ccac82660953a5b59cb04b2750d64edc97d
- DeepInfer: https://github.com/deepseek-ai/DeepInfer/tree/9bd9cf243fc53ef9afbf8f04d391d989117d6ab9
- Existing `ds41_dense`, `ds41_moe`, geometry and encoder-skip semantics are reused.
  TCP framing, node orchestration, dirty-range serialization, tests and local launcher
  are additions. DeepInfer source is not linked or copied; only its explicit completion
  fence, YOCO comparison and confidence/acceptance control principles informed this
  design. FLARE's cache and asynchronous I/O design informed independent C++
  implementations; its Rust runtime is not linked. DSpark graphs use the Xolotl
  implementation with sidecar checks and cluster integration added here.

See the repository `LICENSE` and the dependency's licenses for upstream code.
