# AGENTS.md

`illama` is a unified Windows local and multi-PC distributed LLM inference system combining a C++/CUDA engine (`engine/`, `dev/tools/illama/engine/`, `dev/tools/vision/`), a Python cluster manager and OpenAI-compatible API server (`dev/tools/illama/cluster/`, `app/`), and a single integrated binary (`bin/illama.exe`).

## Project Naming & Core Rules

- Always name the unified engine **`illama`** (never `strata`, `kllama`, `ds41`, or `ds4_` in new code, logs, UI, or docs).
- Do **not** add `strata.*` GGUF metadata fallback keys in code; legacy models are migrated in place with `patch_illama_models.py`.
- Preserve backward-compatible on-disk format identifiers that existing user models/checkpoints depend on (`illama.v41.partial_layers`, `illama.v41.expert_tiers`, `DS41PFX2`, `DS41CONV1`, vendored `ggml_dsv41_*` ops, and upstream `llama.cpp` C APIs in `engine/deps/illama/`).
- **Never kill a user-running `illama.exe` process without explicit permission.** Replace `bin/illama.exe` via NTFS rename hot-swap (`os.rename(dst, bak)` then `os.rename(tmp, dst)`).

## Repository Layout

- `engine/include/`, `engine/src/`: Core C++/CUDA runtime (`PinnedArena`, `ExpertCache`, kernels, prefill, native driver).
- `engine/deps/illama/`: Vendored `llama.cpp` + `ggml` tree (compiled into `illama.exe` when `-DILLAMA_WITH_LLAMA=ON`).
- `dev/tools/illama/engine/`: Unified entrypoint (`illama_main.cpp`), 3-tier MoE engine (`illama_moe_tier.{hpp,cpp}`), distributed stage runner (`illama_stage*.cpp`, `moe_cluster_stage.hpp`), and CMake definitions (`illama_engine.cmake`).
- `dev/tools/vision/illama_vision.cpp`: Built-in `illama vision` multimodal encoder.
- `dev/tools/illama/cluster/`: Multi-PC manager (`pc_connect.py`), engine launcher (`engines.py`), preset/sampler config (`preset_sampler.py`, `illama_engine.py`), vision lifecycle.
- `app/`: Local web chat UI and serve utilities.
- `scripts/`: Setup, build, diagnostics, Git updater (`UPDATE-GIT.bat`, `update_from_git.py`), and binary release packager (`publish_release_zip.py`).
- Gitignored local directories: `bin/`, `build/`, `dist/`, `models/`, `connection-data/`, `runtime/`, `.venv-client/`, `experiments/`, `update_binary_source.txt`.

## Build & Verification

- **Engine build** (Windows x64, MSVC 2022 + CUDA 13.2 + Ninja): see `README.md` for the exact CMake configure command, then run:
  ```cmd
  cmake --build build --target illama illama_stage -j 8
  ```
- **Binary release zip**: `python scripts/publish_release_zip.py` writes `dist/illama-bin-win-x64.zip` with `SHA256SUMS.txt`.
- **Python syntax check**: `python -m py_compile <modified .py files>`.
- **Keep docs and claims factual**: report measured numbers and actual verified test results only.
