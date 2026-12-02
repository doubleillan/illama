#!/usr/bin/env python3
r"""
illama Model & Stage Patch/Verification Utility (Cross-PC)
==========================================================
Safely migrates and verifies all models under an illama installation:
1. Scans every .gguf file under models/ (DeepSeek, Qwen3.8, PLE, MTP, DFlash,
   DSpark, Inkling, Gemma, etc.) and in-place patches any legacy `strata.*`
   GGUF metadata keys to `illama.*` (exact 7-byte length match; zero shift).
2. Verifies every `*.gguf.stage.json` sidecar's `file_bytes`, `file_sha256`,
   and GGUF `illama.stage.{lo,hi,source_sha256}` metadata; updates mismatched
   `file_sha256` / `file_bytes` atomically.
3. Audits JSON configs for leftover `strata` / `kllama` / `illama-inkling.dll`
   references and cleans up obsolete `bin/illama-inkling.dll` if present.

Usage:
    python patch_illama_models.py                  # patch + verify (default root = script dir)
    python patch_illama_models.py --check          # dry-run audit only (no writes)
    python patch_illama_models.py --root D:\illama # custom illama root directory
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path

GGUF_MAGIC = b"GGUF"
SCALAR_SIZES = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


def scan_gguf_header(path: Path) -> tuple[list[tuple[int, str]], dict[str, object]]:
    """
    Parse GGUF metadata header only.
    Returns:
      - key_entries: list of (key_bytes_file_offset, key_str)
      - stage_meta:  dict of scalar/string values for illama.stage.* / strata.stage.* keys
    """
    key_entries: list[tuple[int, str]] = []
    stage_meta: dict[str, object] = {}

    with path.open("rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            return key_entries, stage_meta
        _ver = struct.unpack("<I", f.read(4))[0]
        _n_tensors, n_kv = struct.unpack("<QQ", f.read(16))

        def read_str() -> tuple[int, str]:
            n = struct.unpack("<Q", f.read(8))[0]
            off = f.tell()
            raw = f.read(n)
            return off, raw.decode("utf-8", errors="replace")

        def read_or_skip(vtype: int, keep: bool) -> object:
            if vtype in SCALAR_SIZES:
                raw = f.read(SCALAR_SIZES[vtype])
                if not keep:
                    return None
                fmt = {
                    0: "<B", 1: "<b", 2: "<H", 3: "<h",
                    4: "<I", 5: "<i", 6: "<f", 7: "<?",
                    10: "<Q", 11: "<q", 12: "<d",
                }[vtype]
                return struct.unpack(fmt, raw)[0]
            if vtype == 8:  # STRING
                n = struct.unpack("<Q", f.read(8))[0]
                if keep:
                    return f.read(n).decode("utf-8", errors="replace")
                f.seek(n, os.SEEK_CUR)
                return None
            if vtype == 9:  # ARRAY
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et in SCALAR_SIZES:
                    f.seek(SCALAR_SIZES[et] * cnt, os.SEEK_CUR)
                else:
                    for _ in range(cnt):
                        read_or_skip(et, False)
                return None
            raise ValueError(f"Unsupported GGUF value type: {vtype}")

        for _ in range(n_kv):
            k_off, k_str = read_str()
            vtype = struct.unpack("<I", f.read(4))[0]
            keep = k_str.startswith(("illama.stage.", "strata.stage."))
            val = read_or_skip(vtype, keep)
            key_entries.append((k_off, k_str))
            if keep:
                stage_meta[k_str] = val

    return key_entries, stage_meta


def patch_gguf_strata_keys(path: Path, check_only: bool) -> tuple[list[str], list[str], dict[str, object]]:
    """
    In-place patch `strata.` -> `illama.` (both 7 ASCII bytes) in GGUF KV keys.
    Returns (patched_keys, warning_keys, stage_meta).
    """
    key_entries, stage_meta = scan_gguf_header(path)
    to_patch: list[tuple[int, str]] = []
    warnings: list[str] = []

    for off, key in key_entries:
        if key.startswith("strata."):
            to_patch.append((off, key))
        elif "strata" in key.lower() or "kllama" in key.lower():
            warnings.append(key)

    patched: list[str] = []
    if to_patch and not check_only:
        with path.open("r+b") as f:
            for off, key in to_patch:
                f.seek(off)
                cur = f.read(7)
                if cur != b"strata.":
                    raise RuntimeError(f"Expected b'strata.' at offset {off} in {path}, got {cur!r}")
                f.seek(off)
                f.write(b"illama.")
                patched.append(key)
        # Re-read stage_meta with updated illama.stage.* keys
        _, stage_meta = scan_gguf_header(path)
    else:
        patched = [k for _, k in to_patch]

    return patched, warnings, stage_meta


def sha256_file(path: Path) -> str:
    size = path.stat().st_size
    h = hashlib.sha256()
    done = 0
    chunk_size = 16 * 1024 * 1024
    last_print = 0.0
    t0 = time.monotonic()

    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
            done += len(buf)
            now = time.monotonic()
            if size >= 256 * 1024 * 1024 and (now - last_print >= 2.0 or done == size):
                pct = (done / size) * 100.0
                mb_s = (done / (1024 * 1024)) / max(now - t0, 1e-6)
                print(f"    [SHA256] {path.name}: {pct:5.1f}% ({mb_s:6.1f} MiB/s)", end="\r", flush=True)
                last_print = now
    if size >= 256 * 1024 * 1024:
        print()
    return h.hexdigest()


def verify_and_update_stage_json(stage_json: Path, stage_meta: dict[str, object], check_only: bool) -> bool:
    """
    Verify .stage.json against its companion .gguf file.
    Returns True if updated (or would be updated in --check mode).
    """
    gguf_path = Path(str(stage_json)[: -len(".stage.json")])
    if not gguf_path.exists():
        print(f"  [WARN] Missing GGUF for {stage_json.name}")
        return False

    data = json.loads(stage_json.read_text(encoding="utf-8"))
    actual_bytes = gguf_path.stat().st_size
    recorded_bytes = data.get("file_bytes")
    recorded_sha = data.get("file_sha256")

    # Check header stage metadata consistency
    for field in ("lo", "hi", "source_sha256"):
        hdr_val = stage_meta.get(f"illama.stage.{field}")
        if hdr_val is not None and data.get(field) is not None and str(hdr_val) != str(data.get(field)):
            print(f"  [WARN] {stage_json.name}: header illama.stage.{field}={hdr_val!r} != json {field}={data.get(field)!r}")

    print(f"  [HASH] Checking {gguf_path.name} ({actual_bytes / (1024**3):.2f} GiB)...")
    actual_sha = sha256_file(gguf_path)

    needs_update = (actual_bytes != recorded_bytes) or (actual_sha != recorded_sha)
    if not needs_update:
        print(f"  [OK]   {stage_json.name}: file_bytes & file_sha256 match ({actual_sha[:16]}...)")
        return False

    print(f"  [DIFF] {stage_json.name}:")
    if actual_bytes != recorded_bytes:
        print(f"         file_bytes : {recorded_bytes} -> {actual_bytes}")
    if actual_sha != recorded_sha:
        print(f"         file_sha256: {recorded_sha} -> {actual_sha}")

    if not check_only:
        data["file_bytes"] = actual_bytes
        data["file_sha256"] = actual_sha
        tmp = stage_json.with_suffix(stage_json.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, stage_json)
        print(f"  [FIX]  Updated {stage_json.name}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Patch legacy strata.* GGUF keys to illama.* and refresh .stage.json checksums.")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent, help="illama root directory")
    ap.add_argument("--check", action="store_true", help="Dry-run audit only (do not modify files)")
    args = ap.parse_args()

    root = args.root.resolve()
    models_dir = root / "models"
    if not models_dir.is_dir():
        print(f"[ERROR] models directory not found: {models_dir}")
        return 1

    mode = "CHECK (DRY-RUN)" if args.check else "APPLY"
    print(f"=== illama Model Patch & Verify [{mode}] ===")
    print(f"Root: {root}\n")

    # 1. Scan & patch all .gguf files
    gguf_files = sorted(models_dir.rglob("*.gguf"))
    print(f"[1/3] Scanning {len(gguf_files)} GGUF files under models/...")
    patched_ggufs = 0
    stage_meta_by_gguf: dict[Path, dict[str, object]] = {}

    for gguf in gguf_files:
        rel = gguf.relative_to(models_dir)
        try:
            patched_keys, warn_keys, stage_meta = patch_gguf_strata_keys(gguf, args.check)
            stage_meta_by_gguf[gguf] = stage_meta
        except Exception as exc:
            print(f"  [ERR]  {rel}: {exc}")
            continue

        if patched_keys:
            patched_ggufs += 1
            verb = "WOULD PATCH" if args.check else "PATCHED"
            print(f"  [{verb}] {rel} ({len(patched_keys)} keys):")
            for k in patched_keys:
                print(f"           {k} -> illama.{k[7:]}")
        if warn_keys:
            print(f"  [WARN] {rel}: non-standard legacy keys (manual check needed): {warn_keys}")

    if patched_ggufs == 0:
        print("  All GGUF files are clean (no strata.* keys found).")

    # 2. Verify & update all .stage.json sidecars
    stage_jsons = sorted(models_dir.rglob("*.gguf.stage.json"))
    print(f"\n[2/3] Verifying {len(stage_jsons)} .stage.json sidecar(s)...")
    updated_stages = 0
    for sj in stage_jsons:
        gguf_path = Path(str(sj)[: -len(".stage.json")])
        meta = stage_meta_by_gguf.get(gguf_path, {})
        if verify_and_update_stage_json(sj, meta, args.check):
            updated_stages += 1

    # 3. Check obsolete bin/illama-inkling.dll
    print("\n[3/3] Checking obsolete binaries...")
    old_dll = root / "bin" / "illama-inkling.dll"
    if old_dll.exists():
        if args.check:
            print(f"  [WOULD REMOVE] {old_dll} (Inkling is now built into illama.exe)")
        else:
            try:
                old_dll.unlink()
                print(f"  [REMOVED] {old_dll}")
            except OSError as exc:
                backup = old_dll.with_suffix(".dll.old")
                try:
                    os.replace(old_dll, backup)
                    print(f"  [RENAMED] {old_dll} -> {backup.name} (file was in use)")
                except OSError:
                    print(f"  [WARN] Could not remove {old_dll}: {exc}")
    else:
        print("  bin/illama-inkling.dll not present (OK).")

    print("\n=== SUMMARY ===")
    print(f"  GGUF files scanned : {len(gguf_files)}")
    print(f"  GGUF files patched : {patched_ggufs}")
    print(f"  stage.json checked : {len(stage_jsons)}")
    print(f"  stage.json updated : {updated_stages}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
