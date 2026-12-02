# Native image adapter verification

The cluster native adapter now reuses `serve.server.Vision` as a library, without starting another HTTP service. It sends SVE1 embeddings through the existing native `GENI` protocol. Selecting `none` keeps the original text path.

The selected projector is structurally checked against the actual GGUF architecture, embedding dimension and image token IDs. The current supported native combination is qwen4exp plus clip/qwen3vl_merger. Filenames are not compatibility evidence. The API reports native image support only after the encoder has started for the loaded model.

The encoder is copied byte-for-byte from the user's existing Strata installation into `runtime/vision/strata-vision.exe`. See `connection-data/vision-encoder-verification.json` for the SHA256 and standalone CPU probe. This did not require a fresh Visual Studio build. Default encoder execution is CPU, two threads; it does not allocate the projector on the GPU.

Verified: actual selected projector and text vocab load; synthetic 56x56 PPM encoding; output READY 2560 and OK 9 3 3; normal exit. The small token cap was only for the probe, not production settings.

Not yet verified: native model end-to-end answer from an image, GPU encoding, large-image performance, live browser after activation. No existing server or model was stopped/restarted for this change. Applying the new adapter requires a manager restart and model reload at an approved idle point.

Update: native mmproj settings now expose CPU/GPU via mmproj-device=cpu/cuda. Existing unset settings remain CPU; explicit cuda selects --gpu. Standalone GPU probe succeeded on RTX 5090: idle 487 MiB, encoder ready 1947 MiB, after exit 487 MiB. This +1460 MiB is a small 56x56 image probe, not a general maximum. See connection-data/vision-gpu-verification.json. Live native end-to-end image answer remains unverified.

The separate image-thread UI has been removed at the user’s request. A single CPU-thread setting controls text CPU work and image encoder CPU work. Legacy mmproj-threads data is preserved for migration; explicit general threads take priority. No independent C++ flag or binary rebuild was deployed. Applying manager code still requires restart/reload at an approved idle point.

Clarification: image capability remains false until the native model and encoder are actually loaded. The active encoder configuration must match the saved projector, device and thread count. A configured-but-unloaded model is not advertised as image ready. This follows the user's explicit loaded-only requirement.

Image send preparation: /v1/illama/prepare-image validates the selected image configuration before any model switch, uses the existing serialized ensure path, then verifies live encoder readiness. It is intended for explicit image sends only, never settings saves. The Harness static provider metadata must be refreshed from this actual ready result before its normal attachment validation. This path has only mock tests so far; no live model load was initiated during implementation.
