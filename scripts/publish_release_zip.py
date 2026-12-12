#!/usr/bin/env python3
"""Package bin/illama.exe + bin/illama_stage.exe + SHA256SUMS.txt into dist/illama-bin-win-x64.zip."""
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = ROOT / "bin"
DIST_DIR = ROOT / "dist"
OUT_ZIP = DIST_DIR / "illama-bin-win-x64.zip"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest().upper()


def main() -> int:
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    targets = [BIN_DIR / "illama.exe", BIN_DIR / "illama_stage.exe"]
    missing = [p.name for p in targets if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing binaries in {BIN_DIR}: {missing}")

    sums_lines = []
    tmp = OUT_ZIP.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in targets:
            digest = sha256_file(p)
            sums_lines.append(f"{digest}  bin/{p.name}")
            zf.write(p, arcname=f"bin/{p.name}")
        # A retry with the same binaries must find the same GitHub draft.
        sums = zipfile.ZipInfo("SHA256SUMS.txt", date_time=max(i.date_time for i in zf.infolist()))
        zf.writestr(sums, "\n".join(sums_lines) + "\n", compress_type=zipfile.ZIP_DEFLATED)
    tmp.replace(OUT_ZIP)

    print(f"OK: {OUT_ZIP} ({OUT_ZIP.stat().st_size / 1048576:.2f} MiB)")
    for ln in sums_lines:
        print(f"  {ln}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
