# Native JSON token grammar (experimental)

The Qwen IQ3 native adapter can use `llguidance==1.9.1` to exclude tokens that
violate `response_format`. This is not a prompt-only JSON repair.

## Activation

- Install `개발/tools/v41/cluster/requirements-native-grammar.txt` in the Python
  environment that runs illama. Use the official PyPI distribution.
- Build the modified native engine. Its `READY` line must advertise
  `token_mask=2`, `mask_rows=1`, and the matching `mask_vocab` size.
- Set `ILLAMA_NATIVE_JSON_GRAMMAR=1` in the native profile's `env` or the server
  environment before creating a new model session.
- Existing sessions must not be changed while a request is running. This source
  change does not replace any running process or active executable.

The default path is unchanged when the environment flag is absent. When the flag
is set, a structured request fails explicitly if the library, engine capability,
tokenizer, or schema is unsupported. It never silently changes to prompt-only
generation. Ordinary text requests use the original decode path.

## Protocol and correctness

`GEN ... mask=1` makes the engine request `MQ` before decoding. The Python adapter
replies with little-endian uint32 token masks in base64 (`MKN`). Disallowed logits
become negative infinity before candidate filtering and sampling. The sampled
token is checked again in the engine and committed to the matcher by `T` events.

The initial CUDA baseline uses one token per decode window. MTP, suffix, and
lookup draft acceptance are disabled for these requests. Prefill setup remains
unchanged. MTP state-maintenance computation still runs as in the original
one-token round, but its proposed tokens are not used. This preserves existing
RAM/VRAM snapshots and live-session state while trading decode speed for a
simpler correctness baseline. Multirow transport and isolated draft-lookahead tests are
not a claim that speculative structured generation is enabled or validated.

Thinking is unconstrained until the tokenizer's single special `</think>` token.
The native free-window response includes that boundary so no answer token may
cross it without a mask. Tools plus JSON format are explicitly unsupported in
this first adapter. Only the existing Qwen IQ3 native JSON route is enabled;
NVFP4 file/distributed kllama routes are separate and unchanged.

The compiler uses `lenient=false` and `coerce_one_of=false`, rejects compiler
warnings, and rejects non-local schema references. JSON/schema validation after
generation remains in place. Grammar cannot guarantee factual correctness,
character attendance, evidence identity, or other application semantics. A token
budget or user stop can still end incomplete JSON, which remains an error.

## Tests and limitations

Run `test_native_grammar`, `test_native_response_format`, and
`test_native_vision_adapter` from the cluster Python directory with the dependency
installed. The grammar tests cover required keys, types, ranges, string lengths,
patterns, enums, extra properties, UTF-8, EOS, reasoning boundaries, fail-closed
protocol errors, and draft state isolation. Real-vocabulary probes use all
248,320 Qwen tokens and the actual CharacterChat schema with anonymous IDs.

CPU/Python probes are not model inference tests. CUDA build, synthetic GPU
sampler tests, and full model tests must be reported separately. HIP, Metal, and
SYCL structured decoding are not enabled by this implementation.

## Sources and licenses

Transport design reference: Strata pull request
<https://github.com/Niko1221/Strata/pull/3800> (draft, not merged), by ncphri.
Strata code is MIT licensed; the repository's existing license is retained.
This adapter deliberately does not copy that PR's fallback-to-prompt behavior.

llguidance is MIT licensed: <https://github.com/guidance-ai/llguidance>.
The verified Windows ABI3 wheel is `llguidance-1.9.1-cp39-abi3-win_amd64.whl`,
SHA256 `8aaa55958adb4871016700e9140543ccbd9d6b5136d0a1756a114af706cc50c1`.

## Native-only deployment

The deployed opt-in profile also sets `ILLAMA_NATIVE_GRAMMAR_EXE` to the verified
candidate under `runtime/native-json-grammar`. `native_command` honors this only
when the same profile has `ILLAMA_NATIVE_JSON_GRAMMAR=1`. The existing shared
`direct-cuda/illama.exe` remains unchanged for Gemma and other kllama routes.
The server uses Python 3.11 with llguidance 1.9.1 installed. Static `/v1/models`
capability text still describes the default prompt-and-validate route; actual
constraint activation is negotiated per native session and request.
