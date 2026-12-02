# One-time native output capture

Inactive by default. For a single explicitly authorized initial-state diagnostic,
provide `illama_capture_output` (a 16..128-character nonce) in the request and a
matching `connection-data/native-output-capture/arm.json` with `nonce`,
`expires_at` (Unix seconds), and `max_tokens` (1..1048576). The application must
only attach this option to the authorized initial request. The arm is atomically
consumed on that request, immediately before GEN; retries do not silently record.

Output is kept locally in `capture-<random>/raw-output.txt` and `tokens.jsonl`.
Each accepted T token is written with unbuffered I/O before grammar/schema
validation or HTTP delivery. This preserves incomplete output on token-budget,
validation, timeout, or transport failure. It records no prompt, schema, message,
or authorization header. Raw output includes generated reasoning/special tokens.
Limit: the armed token count and 8 MiB raw bytes. A diagnostic capture failure
raises explicitly, preserving the prefix rather than claiming capture succeeded.
`engine_done` and final status are journaled; abrupt process death can leave only
the token prefix, still readable. Existing pre-capture output is not recoverable.

This source change needs an illama Python server restart. Do not restart during
user generation. Do not arm unless the intended request is coordinated. Files
are temporary diagnostics, not normal conversation retention; arrange removal
once the user has reviewed the result, preserving it until then.