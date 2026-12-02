# Flash Next MTP GGUF module (2026-11-07)

## Implemented

illama manager can select an explicitly registered self-contained native MTP GGUF. Registration is in `connection-data/mtp-modules.json`; the module is bound to the exact native base file path, not inferred from its filename. Model setting: `mtp-module=gguf:qwen38-flash-next-q2_0`.

The chat model-settings selector already renders these manager-provided choices. No additional harness code change is required for the new option. The running manager must reload the changed Python code before it can expose the option.

New artifact:
`models/attachments/mtp/qwen3.8-flash-next/mtp-q2_0-module.gguf`

- 889,442,464 bytes
- SHA256 `a0460ed7c376b927ed7f78d76c83d38771a7718f48db62b21a96462f58e60c48`
- 31 tensors, 106,299 embedded draft token IDs
- All 31 tensor payloads hash-identical to the original `mtp-q2_0.gguf`
- All four derived RT files hash-identical to the original runtime directory

## Runtime and safety

`tools/mtp_module.py` validates the supported architecture, tensor names/shapes/types, bounds and embedded vocabulary. It creates an atomic, content-addressed cache under `connection-data/cache/mtp/`. Cache files are checked against a manifest; conversion is CPU-only and occurs before the existing engine is unloaded. Cache locks reject concurrent preparation. Invalid caches are retained for diagnosis, not deleted.

Native C++ still consumes an RT directory. A single GGUF is the distribution/input artifact, NOT a promise of no runtime cache or reduced VRAM. The GGUF is not passed directly to native `--mtp`.

Default settings are unchanged. The original profile still points to the original `rt` directory until the new GGUF module is selected. `none` removes only `--mtp`, retaining lookup/spec settings. Native mmproj is still unsupported; no image encoder was added.

Original `rt`, `tensors`, original GGUF and model settings were not deleted or changed. Do not remove the original RT while the default profile still uses it. Even after switching, retain originals until an actual GPU generation is verified.

## Validation

- `python tools/test_native_gguf_modules.py`: 6 passed
- Existing integration `test_model_modules.py`: 9 passed
- Existing integration `test_model_settings.py`: 4 passed
- Existing harness `node --test *.test.js`: 28 passed
- Packaging/cache tests: 11 passed
- Python compilation passed
- Actual module inspected, cache generated/reused, native launch arguments checked without starting a model

Not performed: manager restart, changing user's saved module selection, GPU generation with the new cache, visual browser QA. Services were left running; inference idle state could not be reliably established. No source C++ changes/build are required for this adapter path.
