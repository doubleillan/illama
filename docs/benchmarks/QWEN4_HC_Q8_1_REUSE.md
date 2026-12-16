# Qwen4 Q8_1 decode activation reuse

A single FP32 HC activation can feed several projections. Q8_1 is a transient
activation format, not a new model or KV format. Reuse the result of the
existing row conversion within one decode step.

ILLAMA_HC_Q8_1_REUSE=0 disables this path. It is enabled only after the checks below.
The eligible path is a complete single-row Qwen4 graph on NVIDIA Blackwell
with the CUDA VMM pool, 40 routed blocks, 2048-wide FP32 HC payloads, and
the Q8_0 output head. The source tensor identity is the key; recycled FP32
device addresses are not cache keys. The conversion is enqueued on the
producer stream before downstream forks. VMM keeps the staging addresses
mapped for replay, and no value is carried from one token into the next.
This reserves 184,320 logical scratch bytes per eligible evaluation, not
model files. No new CUDA waits are added.

The original conversion remains the fallback for nonmatching graphs,
multi-row paths, MTP/DFlash verification-state export, unsupported devices and
other expert paths. The routed expert intermediate has distinct values
and is still converted. The patch does not change the sampler, KV/SSM
state, expert placement, routing, serialization, or speculative policy.

## Follow-up work in order

1. Improve the existing Q8_0 single-row projection kernel and group Q/K/V
   and recurrent parallel projections into a single launch. Reuse raw weight
   layout and accumulation order first. Compare logits, not just selected
   tokens. Keep all outputs and the original function on other shapes,
   backends, and placements.
2. Try producer/consumer fusion in HC and GDN where intermediate tensors
   have no other readers. Preserve the FP32 rounding points and recurrent
   state update order; the multi-row speculative verification, DFlash
   hidden-state taps, and mixed CPU/GPU graph contracts are separate tests.
   Do not change the KV representation or MoE expert behavior to obtain
   a better decode score.
3. Profile the server-side gap by slot scheduling, result handling,
   sampling/synchronization and I/O. Optimize token-only cases separately.
   Keep full logits for requests and verifiers that need them, plus RNG,
   grammar, logprobs, UTF-8 streaming and stop sequences. Avoid unconditional
   vocabulary candidate pruning or changing the sampling path for all users.

Verify against the same binary with the switch off and on. Use a GPU-only
trace for conversion counts, and uninstrumented runs for token/s. Cover
short/long contexts, repeated requests and graph replay, stop/grammar
and logprobs, plus MTP and DFlash against their own baselines. Do not
enable the path in distributed execution from single-device results.




## Count and fusion candidates

In the matched Qwen4-35B single-token CUDA graph, 453 standalone row
conversion launches break down to 373 for Q8_0 projections and 80 for
the routed experts. The observed 90-launch saving consists of 30 linear
attention, 20 Q/K/V, and 40 shared/routed-input redundancies. The remaining
standalone conversions account for 363 launches:

| Count | Remaining conversion group | Exact optimization candidate |
|---:|---|---|
| 162 | HC projection inputs (81 norm outputs plus 81 low-rank nonlinear outputs) | Quantize beside the producer, preserving FP32 intermediates for other readers; for normalization, preserve the complete-stream reduction before per-32 quantization. |
| 80 | Attention projection inputs (40 incoming HC mixes, 40 attention/GDN output-side inputs) | Write the additional Q8_1 view at the producer; keep existing attention masks, KV, and GDN state updates. |
| 80 | Shared expert projection inputs (40 incoming HC mixes shared with routed experts, 40 post-SwiGLU) | Co-produce Q8_1 with the HC and the already-fused gate/up + SwiGLU stages, sharing it with the same consumers. |
| 40 | Routed expert down-projection inputs after gate/up + SwiGLU | Optional MMVQ epilogue, only with a verified warp/block ownership of complete 32-value groups. Keep pointer gathering, routing, scaling, and statistics unchanged. |
| 1 | Final LM head input | Quantize beside the final mixer, retain the original embedding and full-vocabulary score calculation. |

First implement the 80 matching HC mix producers: their 256-thread
launch maps consecutive columns to lanes, like the existing row quantizer.
Use the same 32-value warp max/sum, round/clamp/cast and Q8_1 packing;
emit both FP32 and Q8_1 without changing FP32 values. Test raw block-byte
identity and end-to-end logits before enabling. Nothing justifies
treating all 363 standalone launches as guaranteed latency savings.



## HC mixed-output fusion: measured follow-up

The NVIDIA HC producer can write the unchanged FP32 output and the
bit-identical Q8_1 blocks in the same kernel. ILLAMA_HC_Q8_1_FUSE=0
restores separate conversion; ILLAMA_HC_Q8_1_REUSE=0 disables both.
ILLAMA_HC_Q8_1_FUSE_VERIFY=1 is a diagnostic only: re-run the unfused
producer and quantizer for a byte-by-byte device comparison.

On the RTX 5090 with the existing NVFP4 Qwen4-35B GGUF, the repeated CUDA
graphs used 80 fused HC kernels and 283 standalone Q8_1 conversions,
down from 363. The 9059-token fallback retained 453. The short greedy
tokens matched in ABBA runs; all 248,320 returned vocabulary log
probabilities matched at three generation positions, and grammar and
stop behavior matched. Median uninstrumented decode was 173.22 to
174.69 tok/s across eight timed runs per variant. This result does not
apply to long, speculative, or distributed decode.


## HC low-rank SiLU epilogue: measured follow-up

The selected 256-wide HC SiLU producer retains FP32 and writes Q8_1,
including the canonical zero padding to 512. It publishes the cached
row only when this producer actually executed. The reference runs
before a potentially in-place rewrite of its input. Disable separately
with ILLAMA_HC_SILU_Q8_1_FUSE=0.

The short trace measured 81 additional fusions, reducing standalone
conversion kernels from 283 to 202. An in-flight generation crossing
the 1,024 active-KV limit used the old kernel path without aborting;
the 9,059-token prompt remained entirely on that path. Those cases
are not part of the parity/speed estimate. On a short, baseline-stable
prompt, repeated greedy output, returned log probabilities for all
248,320 vocabulary entries at three positions, and grammar/stop
matched the first fusion build. In ABBA, short median decode was
176.88 to 178.02 tok/s (+0.64%). The 5090 binary was updated locally.


## Long single-token decode

The 1,024 active-KV cutoff has been removed; no other gate changed.
The 9,059-token CUDA trace measured 202 standalone conversions with
the optimization on. Device byte validation passed with 9,059 and 32,768
input tokens. The 9,059-token benchmark was excluded from parity and
speed because the disabled baseline itself produced different answers.
A 12,000-token archive test matched all 256 generated tokens in two
runs per setting and all 248,320 returned vocabulary log probabilities
at three positions. Mean decode was 162.44 to 166.60 tok/s for this
single stable fixture. This does not change the multi-row prefill,
MTP/DFlash state-export or distributed paths.


## Q/K/V grouped launch experiment (not deployed)

A same-device single-row Q8_0 candidate grouped the three contiguous
projections without copying weights or changing the reduction. It
removed 20 graph kernel launches per decode token on this model.
Intermediate output bytes, full vocabulary log probabilities, grammar,
stop behavior, and a baseline-stable 12,000-token fixture all matched.
Reported CUDA0 weight, compute and KV allocations were unchanged.

Despite fewer launches, ABBA short decode median moved from 177.87
to 176.12 tok/s (-0.98%); mean on the matched 12,000-token fixture
moved from 160.48 to 158.11 tok/s (-1.48%). The kernel-traced GPU span
also increased from 4.535 to 4.591 ms. The candidate was not deployed.
The previous long-decode update remains installed. Preserve the
independent Q projection when testing a smaller K/V-only group, or
optimize the existing MMVQ tiles without changing reductions.


## Benchmark protocol for CUDA optimizations

Always record the exact target kernels in addition to full CUDA graph
and uninstrumented end-to-end times. Annotate actual graph node IDs
at capture; account for executable-graph ID changes by validating
a unique ordinal mapping and each expected kernel signature. Report
target kernel duration sum, union, and first-start-to-last-end span
separately. The span may include launch or scheduling intervals and
cannot be added to other subgraph spans. Use the full graph span to
show whether a local saving reaches the critical path, and repeated
warm off/on runs without profiling to decide deployment. Exclude
fixtures with unstable disabled baselines from output/speed comparisons.
Compare intermediate bytes, final tokens, probabilities and memory
placement. A neutral end-to-end result is acceptable when these checks
find no regression; a real slowdown is not.


## K/V-only grouped launch

Default on eligible single-device RTX Blackwell Qwen4 decode: retain
the original Q kernel and group only K/V, using the same reduction
and no copied weights. ILLAMA_QWEN4_QKV_GROUP=0 restores all three
separate launches; =1 is the non-default full grouping experiment.
Speculative state exports, other matrix shapes and split graphs use
the previous path. Matched trace medians for the 10 relevant layers
combined per output token (short input):

| Mode | target kernel sum | target span sum | full GPU graph | clean short median | clean 12K mean |
|---|---:|---:|---:|---:|---:|
| separate | 162.936 us | 184.6045 us | 4.5313 ms | 177.54 tok/s | 158.78 tok/s |
| all QKV | 190.298 us | 190.298 us | 4.5910 ms | 176.56 tok/s | 158.02 tok/s |
| group K/V | 150.0135 us | 148.5245 us | 4.5314 ms | 178.48 tok/s | 158.46 tok/s |

The short K/V kernel duration was 47.30 to 34.69 us while Q stayed
about 115 us. After 12K input the target spans were 184.44, 190.33,
148.16 us respectively; graph spans were 4.807, 4.864, 4.803 ms.
K/V intermediate bytes, sampled tokens, all 248,320 vocabulary
log probabilities at three positions, grammar/stop behavior and
CUDA allocation categories were unchanged. The 12K speed difference
was within run-to-run spread. The K/V-only variant was installed on
the local RTX 5090 after validating the actual default, not pushed.


## Q8_0 dense single-token tiling trial

RTX 5090, same model/Engram/F16 cache/K-V-only graph. The experimental
kernels preserve the original FP32 accumulation and reduction order.
The 81 substituted launches were matched to the same CUDA graph node
ordinals across both runs (41 operations with K=2048 and 40 with
K=4096). The rest of the graph was unchanged in the trace.

| Work per CTA | Matched short kernel sum | Matched 12K kernel sum | Short GPU graph | 12K GPU graph |
|---|---:|---:|---:|---:|
| Stock | 1207.06 us | 1216.66 us | 4527.63 us | 4802.06 us |
| One row, fixed width | 1186.49 us | 1195.83 us | 4509.01 us | 4781.55 us |
| Two rows | 1191.59 us | 1201.15 us | 4512.40 us | 4788.03 us |
| Four rows | 1202.92 us | 1215.10 us | 4529.44 us | 4808.03 us |

The vocabulary projection stayed approximately 297 us. Removing its
arithmetic or weight reads is out of scope; the small improvement is
in the other dense projections. The one-row candidate passed the
runtime bitwise comparison of intermediate outputs on 59-token,
53-token and 12,000-token inputs. CUDA trace times are not used as
decode throughput. The clean run records the first setup-sensitive
12K repeat separately from the second and records a 248,320-entry
probability digest at each of three output positions plus a stop and
grammar test.


Clean ABBA results (0,1,1,0; eight short repeats per setting): stock
178.628 and fixed width 179.240 tok/s. Warm second pass at 12K:
167.603 and 168.410 tok/s (two per setting). First 12K passes:
151.628 and 151.611 tok/s. Outputs, logits digests, grammar/stop,
weight placement, and reported CUDA0 weights/KV/compute allocation
categories match. This is a small improvement, not a solution to the
much larger Basalt gap.


## Grouped HC RMSNorm and activation packing

The 8192-value activation is four independent 2048-value streams.
The fused form keeps FP32 results for all existing readers and also
packs the same Q8_1 row for the low-rank projection on its producer
stream. The optimized form packs from float4 registers using the
original XOR reduction order without a shared-memory staging barrier.
The debug path compares every FP32 and packed Q8_1 bit against the
unfused implementation before selecting the default.

| Candidate | 81-site kernel sum, short / 12K | 81-site span sum, short / 12K | GPU graph, short / 12K |
|---|---:|---:|---:|
| Separate RMS and quantize | 343.23 / 343.70 us | 219.61 / 220.01 us | 4513.08 / 4783.38 us |
| Fused, shared staging | 193.40 / 192.99 us | 193.40 / 192.99 us | 4497.35 / 4769.87 us |
| Fused, warp-local | 173.02 / 172.89 us | 173.02 / 172.89 us | 4474.90 / 4742.26 us |

There are 81 fewer quantize_q8_1 launches (202 to 121). The sum
of durations is not a wall-time reduction because the baseline pairs
overlap. The 81 adjacent, same-stream baseline RMS/quantize pairs
were identified by graph ordinals. The warp-local variant is the
candidate for clean decode comparison.


Clean fusion comparison with dense fixed-width enabled in both cases:
179.524 to 180.931 tok/s in the short fixture; 167.612 to 168.459
tok/s on the warm 12K pass (first passes: 152.172 vs 154.974).
Intermediate F32 and Q8_1 byte checks passed; stable short and long
tokens and the full vocabulary probability digests matched, along
with grammar and stop. The tracked CUDA weights, KV and compute
allocation classes did not change. The packed rows occupy an extra
746,496 bytes of temporary CUDA pool storage in the eligible graph.


Installed: the fixed-width one-row dense kernel and warp-local HC
packing are enabled by default on the already scoped Qwen4 RTX
Blackwell single-device ordinary-decode path. Both are independently
disabled with ILLAMA_Q8_DENSE_TILE=0 and ILLAMA_HC_NORM_Q8_1_FUSE=0.
Final default trace without overrides: 81 specialized dense launches,
81 fused HC launches, 121 standalone Q8_1 conversions, and GPU
graph medians 4.473 ms / 4.743 ms (short / 12K). The tested local
binary was installed by renaming the previous binary to
illama.pre-dense-norm.exe; Git was not pushed.

Post-install GPU graph/runtime API trace, 252 selected cycles each:
the inter-graph gap is 1.331 ms (59 tokens) and 1.296 ms (12K).
CUDA calls account for 0.723 / 0.721 ms; the rest is unclassified.
For the 12K run, stream synchronization accounts for 0.295 ms,
graph launch for 0.290 ms, and async copy for 0.124 ms. These are
wall-time intersections, not kernel durations and not necessarily
work to remove. Next: pin down the unclassified 0.575 ms and split
the stream waits by reason, keeping logits and sampler semantics
intact. Evidence: runtime-gaps-post-dense-norm.txt and
illama-runtime-post-dense-norm.tsv.

### CPU scopes between CUDA graphs

CUPTI CPU timestamp scopes on a diagnostics-only binary attributed
the 12K inter-graph interval across 250 steady token cycles:
0.331 ms CPU outside CUDA APIs during batch render/decode, 0.140 ms
for sampler candidate construction, 0.123 ms for sampler application,
~0.022 ms for the remaining server CPU scopes, and ~0.735 ms for
CUDA APIs. The scoped run totals 1.351 ms/token; the previous
API-only run measured 1.296 ms/token, so the measured scope timings
are diagnostic, not throughput. More than 98% of the measured gap was
classified into these scopes. The repeated context synchronize calls
were counted independently; only about 5 us/token of CUDA API time
landed inside the sampler scopes. Most measured CUDA waiting is
inside batch submission, not inside logits getter synchronization.


The sampler single-sync experiment changed 8 context synchronizations
to 3 per steady token (one sampler wait plus two other calls). It
passed the stable short/12K tokens, full-vocabulary probability, seeded
stochastic, grammar and stop comparisons. The clean ABBA short median
was 178.874 to 178.109 tok/s; warm 12K was 165.858 to 166.665 tok/s.
Direct 12K profiling gave Q8_0 dense 2064.930 vs 2064.705 us and
GPU graph 4745.776 vs 4745.824 us. The effect was noisy and not a
consistent improvement; the deployment stayed on the prior binary.

A second diagnostics build split the 12K batch-submission CPU time:
162.88 us in the remaining backend scheduling scope, 39.97 us in
CUDA graph compatibility, 0.128 us in graph property reuse checking,
57.26 us in graph input setup, 27.55 us in memory batch initialization,
and 56.17 us in the remaining decode/render scope. These are exclusive
CPU intervals after removing measured CUDA API time. In addition, the
backend scheduling scope contained 610.31 us of CUDA API intersections.


The graph-check topology-index experiment retains every dynamic check
for the indexed node kinds and rebuilds the index whenever the
scheduler graph UID/node count changes. In a verification run its
decision was compared with the full scan across short and 12K requests.
The instrumented check took 49.020 to 9.506 us/token (short) and
39.969 to 12.432 us/token (12K). GPU graphs in the CPU-bound runtime
trace were essentially unchanged (12K: 4634.707 to 4634.339 us).
These are paired phase times, not a direct speedup claim.


Clean 0/1/0: short median 178.550 vs 178.494 tok/s, warm 12K
167.996 vs 168.368 tok/s. Outputs, full-vocabulary digests, seeded
stochastic sample, grammar and stop checks matched. The direct 12K
kernel run measured Q8_0 dense 2065.642 vs 2064.303 us, HC pack
172.585 vs 172.539 us, and GPU graph 4746.032 vs 4744.095 us.
A net end-to-end speedup is not established.

Deployment is limited to the RTX Blackwell full Qwen4 HC ordinary
decode topology. In the actual default build the full comparator
confirmed 140 indexed nodes in each 4382-node tested graph (both
short and 12K). ILLAMA_CUDA_COMPAT_INDEX=0 restores full scans.
The diagnostics and sampler experiment were removed from production;
the previous binary was retained as illama.pre-compat-index.exe.
No Git push. The next measured host target is the remaining backend
scheduler work (about 163 us/token exclusive CPU time before this
optimization), then graph input preparation (~57 us/token).


## Long same-prompt replay without speculative decoding

On the 5090, the reconstructed 84-token chat prompt had the same rendered
SHA-256 in Basalt and both illama versions. Reused the existing Qwen4
NVFP4 GGUF and Q8_0 Engram. The test used context 16384, FP16 KV,
one request, temperature 2, top-k 40, top-p .95, min-p .05, and a
16000-token output limit. MTP and lookup drafting were off throughout.

| Engine | Decode tok/s | Generated tokens | Finish |
|---|---:|---:|---|
| Basalt reference | 286.32 | 15382 | stop |
| illama before changes | 164.97 | 15575 | stop |
| illama current | 170.47 | 16000 | length |

These are one long stochastic request per engine, not an exact sampled
sequence or a confidence interval. The rendered input and numerical
settings match, but server scheduling, kernel implementation and
sampling algorithms can differ. Basalt used the same source weights
via its reference adapter, not a separately downloaded pack.
