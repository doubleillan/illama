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
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent if _HERE.name.lower() == "scripts" else Path.cwd().resolve()
BIN_DIR = ROOT / "bin"
SOURCE_CFG = ROOT / "update_binary_source.txt"
DEFAULT_REPO_URL = "https://github.com/doubleillan/illama.git"
DEFAULT_RELEASE_ZIP_URL = "https://github.com/doubleillan/illama/releases/latest/download/illama-bin-win-x64.zip"

# Protected local/runtime directories that --reset-clean MUST NEVER delete.
PROTECTED_CLEAN_EXCLUDES = [
    "/models/",
    "/runtime/",
    "/connection-data/",
    "/.venv-client/",
    "/.venv/",
    "/bin/",
    "/logs/",
    "/build/",
    "/dist/",
    "/experiments/",
    "/update_binary_source.txt",
]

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


def step_git_reset_clean(remote: str, branch: str, repo_url: str, dry_run: bool) -> None:
    print(f"[1/3] Clean-syncing {ROOT} to {remote}/{branch} (preserving models/runtime/connection-data/.venv-client/bin)...")
    markers = ("models", "runtime", "connection-data", "bin", "illama.py", "CMakeLists.txt")
    if ROOT.name.lower() != "illama" and not any((ROOT / m).exists() for m in markers):
        raise RuntimeError(f"Refusing --reset-clean outside an illama folder: {ROOT}")
    if not (ROOT / ".git").exists():
        if dry_run:
            print(f"  [DRY-RUN] Would initialize git and link {remote} -> {repo_url}")
            return
        run_git(["init"])
        run_git(["remote", "add", remote, repo_url])
    else:
        r_url = run_git(["remote", "get-url", remote], check=False)
        if r_url.returncode != 0:
            if not dry_run:
                run_git(["remote", "add", remote, repo_url])
        elif r_url.stdout.strip() != repo_url and repo_url:
            print(f"  Updating remote {remote}: {r_url.stdout.strip()} -> {repo_url}")
            if not dry_run:
                run_git(["remote", "set-url", remote, repo_url])

    r_fetch = run_git(["fetch", "--prune", remote, branch], check=False)
    if r_fetch.returncode != 0:
        raise RuntimeError(f"git fetch failed:\n{(r_fetch.stderr or r_fetch.stdout).strip()}")

    clean_args = ["clean", "-fdn" if dry_run else "-fd"]
    for ex in PROTECTED_CLEAN_EXCLUDES:
        clean_args.extend(["-e", ex])

    if dry_run:
        r_stat = run_git(["diff", "--stat", f"{remote}/{branch}"], check=False)
        print("  [DRY-RUN] Diff vs remote:")
        for ln in (r_stat.stdout or "").splitlines()[-15:]:
            print("    " + ln)
        r_clean = run_git(clean_args, check=False)
        clean_out = (r_clean.stdout or "").strip()
        print("  [DRY-RUN] Untracked items that would be removed:")
        print("    " + (clean_out.replace("\n", "\n    ") if clean_out else "(none)"))
        return

    r_co = run_git(["checkout", "-f", "-B", branch, f"{remote}/{branch}"], check=False)
    if r_co.returncode != 0:
        raise RuntimeError(f"git checkout -f -B {branch} failed:\n{(r_co.stderr or r_co.stdout).strip()}")
    run_git(["reset", "--hard", f"{remote}/{branch}"])
    run_git(["branch", f"--set-upstream-to={remote}/{branch}", branch], check=False)

    r_clean = run_git(clean_args, check=False)
    if r_clean.returncode != 0:
        raise RuntimeError(f"git clean failed:\n{(r_clean.stderr or r_clean.stdout).strip()}")
    removed = [ln for ln in (r_clean.stdout or "").splitlines() if ln.strip()]
    print(f"  Synced to {remote}/{branch}; removed {len(removed)} stale untracked item(s).")


def step_cleanup_legacy(dry_run: bool = False) -> None:
    print("[2/3] Cleaning legacy untracked remnants...")
    removed = 0
    for rel in LEGACY_UNTRACKED_FILES:
        p = ROOT / rel
        if p.is_file():
            if dry_run:
                print(f"  [DRY-RUN DEL] {rel}")
                removed += 1
                continue
            try:
                p.unlink()
                print(f"  [DEL] {rel}")
                removed += 1
            except OSError as exc:
                print(f"  [WARN] Could not remove {rel}: {exc}")
    for rel in LEGACY_EMPTY_DIRS:
        d = ROOT / rel
        if d.is_dir() and not any(d.iterdir()):
            if dry_run:
                print(f"  [DRY-RUN RMDIR] {rel}")
                continue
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


def _github_token_from_git() -> str | None:
    """Read the existing GitHub HTTPS credential from Git's credential helper (same auth as git pull)."""
    for env_key in ("GITHUB_TOKEN", "GH_TOKEN"):
        tok = (os.environ.get(env_key) or "").strip()
        if tok:
            return tok
    try:
        r = subprocess.run(
            ["git", "credential", "fill"],
            input="protocol=https\nhost=github.com\n\n",
            text=True,
            capture_output=True,
            cwd=str(ROOT),
            timeout=15,
        )
        if r.returncode == 0:
            for line in (r.stdout or "").splitlines():
                if line.startswith("password="):
                    pw = line.split("=", 1)[1].strip()
                    if pw:
                        return pw
    except Exception:
        pass
    return None


def _download_github_release_asset(owner: str, repo: str, asset_name: str, dst: Path) -> bool:
    """Download a release asset via GitHub REST API (supports both public and private repos)."""
    token = _github_token_from_git()
    headers = {"User-Agent": "illama-updater", "Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    api_url = f"https://api.github.com/repos/{owner}/{repo}/releases/latest"
    req = urllib.request.Request(api_url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        rel = json.loads(resp.read().decode("utf-8"))

    asset = next((a for a in rel.get("assets", []) if a.get("name") == asset_name), None)
    if asset is None:
        raise RuntimeError(f"Release '{rel.get('tag_name')}' does not contain asset '{asset_name}'")

    dl_url = asset["url"] if token else asset["browser_download_url"]
    dl_headers = {"User-Agent": "illama-updater", "Accept": "application/octet-stream"}
    if token:
        dl_headers["Authorization"] = f"Bearer {token}"

    print(f"  Downloading {asset_name} from release '{rel.get('tag_name')}' ({asset.get('size', 0) / 1048576:.2f} MiB)...")
    class _StripAuthOnRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
            if new_req is not None:
                new_req.remove_header("Authorization")
                new_req.remove_header("Accept")
            return new_req

    opener = urllib.request.build_opener(_StripAuthOnRedirect())
    dl_req = urllib.request.Request(dl_url, headers=dl_headers)
    with opener.open(dl_req, timeout=300) as resp, dst.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    return True


def step_update_binaries(bin_source: str | None) -> None:
    print("[3/3] Checking engine binaries...")
    src_spec = (bin_source or "").strip()
    if not src_spec and SOURCE_CFG.is_file():
        for line in SOURCE_CFG.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                src_spec = s
                break
    used_default = False
    if not src_spec:
        src_spec = DEFAULT_RELEASE_ZIP_URL
        used_default = True

    if src_spec.startswith("gh:"):
        repo = src_spec[3:].strip()
        if "/" not in repo:
            raise RuntimeError(f"Invalid gh: spec (expected gh:owner/repo): {src_spec}")
        owner, name = repo.split("/", 1)
        with tempfile.TemporaryDirectory(prefix="illama-gh-") as td:
            zpath = Path(td) / "illama-bin-win-x64.zip"
            _download_github_release_asset(owner, name, "illama-bin-win-x64.zip", zpath)
            verify_and_install_zip(zpath)
        return

    if src_spec.startswith(("http://", "https://")):
        m = re.match(r"^https?://github\.com/([^/]+)/([^/]+)/releases/(?:latest/download|download/[^/]+)/([^/?#]+)", src_spec)
        with tempfile.TemporaryDirectory(prefix="illama-dl-") as td:
            zpath = Path(td) / (m.group(3) if m else "illama-bin-win-x64.zip")
            try:
                if m:
                    _download_github_release_asset(m.group(1), m.group(2), m.group(3), zpath)
                else:
                    print(f"  Downloading {src_spec} ...")
                    urllib.request.urlretrieve(src_spec, zpath)
            except Exception as exc:
                if used_default and "404" in str(exc):
                    print("  [SKIP] GitHub Release(latest)에 아직 바이너리 ZIP이 없습니다 (소스만 업데이트됨).")
                    return
                raise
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
    ap.add_argument("--branch", default=None, help="Git branch to pull (default: current tracking branch or main)")
    ap.add_argument("--repo-url", default=DEFAULT_REPO_URL, help=f"Git repo URL for --reset-clean (default: {DEFAULT_REPO_URL})")
    ap.add_argument("--reset-clean", action="store_true",
                    help="Hard-sync all tracked/untracked source files to remote/branch while preserving models, runtime, connection-data, .venv-client, and bin")
    ap.add_argument("--dry-run", action="store_true", help="Preview --reset-clean changes without deleting or modifying files")
    ap.add_argument("--no-pull", action="store_true", help="Skip git pull")
    ap.add_argument("--cleanup-only", action="store_true", help="Run legacy cleanup only")
    ap.add_argument("--bin-source", default=None, help="Binary source (gh:owner/repo, https://...zip, or local/LAN path)")
    args = ap.parse_args()

    try:
        if args.reset_clean:
            step_git_reset_clean(args.remote, args.branch or "main", args.repo_url, args.dry_run)
            step_cleanup_legacy(dry_run=args.dry_run)
            if not args.dry_run and not args.cleanup_only:
                step_update_binaries(args.bin_source)
        else:
            if not args.no_pull and not args.cleanup_only:
                step_git_pull(args.remote, args.branch)
            step_cleanup_legacy(dry_run=args.dry_run)
            if not args.cleanup_only and not args.dry_run:
                step_update_binaries(args.bin_source)
        print("Done.")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
