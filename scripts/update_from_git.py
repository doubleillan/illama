#!/usr/bin/env python3
"""Update an illama installation from Git + optional binary release source.

Usage:
  python scripts/update_from_git.py
  python scripts/update_from_git.py --bin-source "\\\\MAIN-PC\\illama-bin"
  python scripts/update_from_git.py --bin-source "gh:owner/repo"
  python scripts/update_from_git.py --bin-source "https://github.com/owner/repo/releases/latest/download/illama-bin-win-x64.zip"
  python scripts/update_from_git.py --no-pull --cleanup-only

PC-local binary source can also be saved in `<illama-root>/update_binary_source.txt`
(gitignored) on a single line.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = ROOT / "bin"
SOURCE_CFG = ROOT / "update_binary_source.txt"

# Known legacy untracked remnants that git pull cannot delete automatically.
# Never includes connection-data/, models/, .venv*, or runtime/cuda/.
LEGACY_UNTRACKED_FILES = [
    "runtime/vision/strata-vision.exe",
    "bin/illama-inkling.dll",
    "scripts/START-HERE.bat",
    "scripts/BENCH.bat",
    "scripts/UPDATE.bat",
    "dev/tools/strata_tokenizer.py",
]
LEGACY_EMPTY_DIRS = [
    "runtime/vision",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest().upper()


def run_git(args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(ROOT),
        text=True,
        capture_output=True,
        check=check,
    )


def step_git_pull(remote: str, branch: str | None) -> None:
    print("[1/3] Pulling latest source from Git...")
    if not (ROOT / ".git").exists():
        print("  [SKIP] Not a git repository.")
        return
    r_fetch = run_git(["fetch", "--prune", remote], check=False)
    if r_fetch.returncode != 0:
        raise RuntimeError(f"git fetch failed:\n{r_fetch.stderr.strip()}")

    pull_args = ["pull", "--ff-only", remote]
    if branch:
        pull_args.append(branch)
    r_pull = run_git(pull_args, check=False)
    if r_pull.returncode != 0:
        raise RuntimeError(
            "git pull --ff-only failed (local uncommitted/diverged changes?):\n"
            + (r_pull.stderr or r_pull.stdout).strip()
        )
    out = (r_pull.stdout or "").strip()
    print("  " + (out.splitlines()[-1] if out else "Up to date."))


def step_cleanup_legacy() -> None:
    print("[2/3] Cleaning legacy untracked remnants...")
    removed = 0
    for rel in LEGACY_UNTRACKED_FILES:
        p = ROOT / rel
        if p.is_file():
            try:
                p.unlink()
                print(f"  [DEL] {rel}")
                removed += 1
            except OSError as exc:
                print(f"  [WARN] Could not remove {rel}: {exc}")
    for rel in LEGACY_EMPTY_DIRS:
        d = ROOT / rel
        if d.is_dir() and not any(d.iterdir()):
            try:
                d.rmdir()
                print(f"  [RMDIR] {rel}")
            except OSError:
                pass
    if removed == 0:
        print("  Clean (no legacy remnants found).")


def hotswap_binary(src: Path, dst: Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    new_sha = sha256_file(src)
    if dst.is_file() and sha256_file(dst) == new_sha:
        print(f"  [SAME] {dst.name} ({new_sha[:12]}...)")
        return False

    tmp = dst.with_suffix(dst.suffix + ".new")
    shutil.copy2(src, tmp)
    bak = dst.with_suffix(dst.suffix + ".old_swap")
    if dst.is_file():
        if bak.exists():
            try:
                bak.unlink()
            except OSError:
                bak = dst.with_suffix(f"{dst.suffix}.old_{os.getpid()}")
        os.rename(dst, bak)
    os.rename(tmp, dst)
    if bak.exists():
        try:
            bak.unlink()
        except OSError:
            print(f"  [NOTE] Previous {dst.name} is in use; kept at {bak.name} until restart.")
    print(f"  [UPDATED] {dst.name} ({dst.stat().st_size:,} B, SHA-256={new_sha[:16]}...)")
    return True


def verify_and_install_zip(zip_path: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="illama-bin-") as td:
        tdir = Path(td)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tdir)
        sums_file = tdir / "SHA256SUMS.txt"
        expected: dict[str, str] = {}
        if sums_file.is_file():
            for line in sums_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.strip().split()
                if len(parts) >= 2:
                    expected[parts[1].lstrip("*").replace("\\", "/")] = parts[0].upper()

        found_any = False
        for exe_name in ("illama.exe", "illama_stage.exe"):
            cands = [tdir / exe_name, tdir / "bin" / exe_name]
            src = next((c for c in cands if c.is_file()), None)
            if src is None:
                continue
            found_any = True
            rel_key = str(src.relative_to(tdir)).replace("\\", "/")
            exp = expected.get(rel_key) or expected.get(exe_name)
            if exp:
                got = sha256_file(src)
                if got != exp:
                    raise RuntimeError(f"SHA-256 mismatch for {exe_name}: expected {exp}, got {got}")
            hotswap_binary(src, BIN_DIR / exe_name)
        if not found_any:
            raise RuntimeError(f"No illama.exe found inside {zip_path}")


def step_update_binaries(bin_source: str | None) -> None:
    print("[3/3] Checking engine binaries...")
    src_spec = (bin_source or "").strip()
    if not src_spec and SOURCE_CFG.is_file():
        for line in SOURCE_CFG.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                src_spec = s
                break
    if not src_spec:
        print("  [SKIP] No binary source configured (create update_binary_source.txt or pass --bin-source).")
        return

    if src_spec.startswith("gh:"):
        repo = src_spec[3:].strip()
        with tempfile.TemporaryDirectory(prefix="illama-gh-") as td:
            r = subprocess.run(
                ["gh", "release", "download", "--repo", repo, "--pattern", "illama-bin-win-x64.zip", "--dir", td],
                text=True,
                capture_output=True,
            )
            if r.returncode != 0:
                raise RuntimeError(f"gh release download failed:\n{(r.stderr or r.stdout).strip()}")
            verify_and_install_zip(Path(td) / "illama-bin-win-x64.zip")
        return

    if src_spec.startswith(("http://", "https://")):
        with tempfile.TemporaryDirectory(prefix="illama-dl-") as td:
            zpath = Path(td) / "illama-bin-win-x64.zip"
            print(f"  Downloading {src_spec} ...")
            urllib.request.urlretrieve(src_spec, zpath)
            verify_and_install_zip(zpath)
        return

    local = Path(src_spec)
    if local.is_file() and local.suffix.lower() == ".zip":
        verify_and_install_zip(local)
    elif local.is_dir():
        z = local / "illama-bin-win-x64.zip"
        if z.is_file():
            verify_and_install_zip(z)
        else:
            found = False
            for exe_name in ("illama.exe", "illama_stage.exe"):
                p = local / exe_name
                if p.is_file():
                    hotswap_binary(p, BIN_DIR / exe_name)
                    found = True
            if not found:
                raise RuntimeError(f"No illama.exe or illama-bin-win-x64.zip in {local}")
    else:
        raise RuntimeError(f"Binary source not found: {src_spec}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Update illama from Git + optional binary release source")
    ap.add_argument("--remote", default="origin", help="Git remote name (default: origin)")
    ap.add_argument("--branch", default=None, help="Git branch to pull (default: current tracking branch)")
    ap.add_argument("--no-pull", action="store_true", help="Skip git pull")
    ap.add_argument("--cleanup-only", action="store_true", help="Run legacy cleanup only")
    ap.add_argument("--bin-source", default=None, help="Binary source (gh:owner/repo, https://...zip, or local/LAN path)")
    args = ap.parse_args()

    try:
        if not args.no_pull and not args.cleanup_only:
            step_git_pull(args.remote, args.branch)
        step_cleanup_legacy()
        if not args.cleanup_only:
            step_update_binaries(args.bin_source)
        print("Done.")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
