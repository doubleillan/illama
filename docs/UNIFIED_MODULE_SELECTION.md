# Unified attachment selection (2026-11-08 KST)

MTP is the shared UI/library category for MTP, DFlash and DSpark. Runtime method names are preserved; renaming the category does not make these formats interchangeable.

The model settings API lists all local MTP/mmproj/Engram candidates independent of the selected body. Candidates show compatible (same body registered), incompatible (different body or backend), or unknown. A compatible badge is registration evidence, not a successful inference benchmark. Unknown and incompatible choices can be saved. Execution validates them before releasing a running model and reports a specific error rather than silently switching modules.

Saved donor IDs and the Flash Next registered GGUF ID remain stable. Candidate deduplication is by resolved path and accepts older donor aliases. Files missing after a move must be refreshed; arbitrary unlisted paths are not accepted.

## Storage changes
- Flash Next self-contained module: `models/attachments/mtp/qwen3.8-flash-next-mtp-q2_0-module.gguf`
- Muse and Raon DFlash files now reside directly under `models/attachments/mtp`.
- `connection-data/model-locations.json` maps prior file paths; existing blob aliases now point at new paths.
- `connection-data/mtp-modules.json` retains `gguf:qwen38-flash-next-q2_0`.
- Existing original Flash Next GGUF, rt and tensors are retained.
- DSpark is shown under MTP, but its 4.92 GB checkpoint-side file on E: was not physically moved.

## Backend limits
- Flash Next native mmproj is selectable but rejected at launch: its image encoder is not wired.
- External Engram is selectable on all models; only registered DS41 profile resources are applied. Other backends reject these selections.
- DS41 profile DSpark selection maps to the existing sidecar and hybrid speculation, preserving the engine distinction.
- Layer presets continue to manage attachments in their components/rows; this UI does not silently rewrite them.
- No model was restarted, unloaded or queried to verify inference during this change. The earlier GPU test blocked by external telemetry was not retried.

## Verification
CPU-only Python: `tools/test_unified_modules.py` (12), `tools/test_native_gguf_modules.py` (6), `tools/test_mtp_module.py` (11). Python syntax checks passed.
Harness JavaScript: 30 tests and 1 SSE test passed; node syntax check passed. Three client-next.js copies synchronized with backups.
Real files were listed and the migrated GGUF registry was resolved without generating tokens. Browser visual QA and post-restart API/real inference remain unverified.

Source backups use `.before-unified-library`; migration metadata backup and receipt are in connection-data. Harness backups use `.before-all-modules`.

## Folder-only base discovery (follow-up)
Base identity and display name now come from the immediate child folder under `models/`, regardless of GGUF filename or metadata name. Root files, `.registry`, `attachments`, outside registrations, auxiliary architectures and non-first GGUF shards cannot introduce a base-model row. Existing managed directory junctions remain supported. Existing archive/source/original subdirectories remain excluded from automatic base scanning.

Aliases for MTP/vision/DFlash on the same body collapse to the folder identity. Their module donor registrations remain internally available. Separate real folders stay separate. A folder containing several unrelated body files requires an explicit native/manifest registration; if ambiguous it is omitted with a diagnostic, not selected randomly. Contiguous DeepSeek front/back stages form one visible folder entry while exact stage IDs remain internally resolvable for saved layouts.

Observed base count: 25 before, 17 after, matching 17 ordinary model folders. No weight files changed in this follow-up. 25 old aliases connect to folder IDs and three existing saved model setting entries were copied to their folder keys, retaining original entries. Native Flash Next keeps its existing ID and split first-shard path.

Added `tools/test_folder_models.py`: 13 CPU-only tests passed. Combined Python regression total: 42 passed. No restart, GPU inference, or browser verification performed. Migration receipt: `connection-data/folder-discovery-receipt.json`. Aliases/settings backups: `.before-folder-discovery`.

## Simplified module UI (next follow-up)
All module selectors now show concrete module names or None, with no model-default sentinel, compatibility badges, or explanatory blocks. Safety validation remains at launch. API supplies default_mtp/default_mmproj/default_engram IDs so an unchanged selection does not overwrite saved settings. Archive mmproj GGUFs and nested Engram resources are now included.

Verified on-disk inventory: MTP 9 GGUF files plus 1 registered external DSpark file and 1 native RT profile choice (11 options); mmproj 5 GGUF files including archive; Engram folder itself empty, with 1 existing external DeepSeek profile resource listed. Running manager still reports its old 2 MTP options and 0 mmproj/Engram, proving restart is pending. Read-only settings response contains native KV types fp16/int8/q4_0/k8v4 and saved int8; controls were not deleted, and UI now removes long module text that displaced them.

Both native JSON profiles still reference the old RT directory by default. Saved Flash Next GGUF selection uses the generated content-addressed cache (confirmed in last engine log), but that does not make RT safe to delete for profile/default fallback. No deletion performed. Tensors are conversion originals and not required by the self-contained module path; real generation of that path remains unverified after the earlier blocked test.

Clean UI regression tests: 37 passed; Python total: 45 passed. No restart or new inference performed.

## Folder scope correction
mmproj and Engram pickers now list only resources inside their respective managed attachment folders. Existing external registrations remain in the internal resolver solely to preserve saved settings/profile behavior, not as menu options. Explicit None still disables a selected module; merely opening or saving unrelated settings does not rewrite omitted module overrides. Final visible counts: MTP 11, mmproj 5, Engram 0 (folder empty).

Final Python regression total: 47 passed, including external-resource filtering and preservation tests. Manager shutdown explicitly calls Controller.close -> llama.stop -> NativeSession.close (QUIT/termination), and the native engine uses manager-owned stdin/stdout pipes. There is no verified unload-free manager restart/reattach path; do not claim that backend activation can preserve the loaded native model. UI asset refresh itself does not unload it.
