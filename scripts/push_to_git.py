"""Build and publish the main PC's source and CUDA engines for UPDATE-GIT.bat."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile

import publish_release_zip as package
import update_from_git as updater

ROOT = updater.ROOT
REPO = "doubleillan/illama"
ASSET = package.OUT_ZIP.name
ENGINES = ("illama.exe", "illama_stage.exe")
LAUNCHER = {"PUSH-GIT.bat", "scripts/push_to_git.py"}


def git(*args):
    result = subprocess.run(
        ["git", "-c", "core.quotePath=false", *args], cwd=ROOT,
        encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL, capture_output=True,
    )
    if result.stderr:
        print(result.stderr.rstrip("\n"), file=sys.stderr)
    result.check_returncode()
    return result.stdout.rstrip("\n")


def check_remote():
    if git("branch", "--show-current") != "main":
        raise RuntimeError("main 브랜치에서 실행하세요.")
    urls = git("remote", "get-url", "--push", "--all", "origin").splitlines()
    if len(urls) != 1 or urls[0].removesuffix(".git") != f"https://github.com/{REPO}":
        raise RuntimeError(f"origin의 푸시 대상이 https://github.com/{REPO}.git 한 곳이어야 합니다.")
    if git("ls-files", "-u"):
        raise RuntimeError("Git 충돌을 먼저 해결하세요.")
    for state in ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "rebase-merge", "rebase-apply"):
        if (ROOT / git("rev-parse", "--git-path", state)).exists():
            raise RuntimeError("진행 중인 Git 작업을 먼저 마무리하세요.")


def show_changes():
    print(f"배포 대상  {REPO}  →  main + GitHub Releases")
    status = git("status", "--short", "--untracked-files=no")
    print(status or "추적 파일 변경 없음")
    new = set(git("ls-files", "--others", "--exclude-standard", "-z").split("\0")) - {""}
    selected = sorted(new & LAUNCHER)
    for name in selected:
        print(f" A {name}")
    optional = new - LAUNCHER
    if optional:
        print(f"스테이징하지 않은 새 파일 {len(optional)}개를 제외합니다.")
    ahead = git("log", "--oneline", "origin/main..HEAD")
    if ahead:
        print("아직 푸시하지 않은 커밋\n" + ahead)
    return selected


class LoggedStream:
    def __init__(self, stream, log):
        self.stream = stream
        self.log = log

    def write(self, text):
        self.log.write(text)
        return self.stream.write(text)

    def flush(self):
        self.log.flush()
        self.stream.flush()


@contextmanager
def deployment_output():
    import msvcrt

    build_dir = ROOT / "build"
    build_dir.mkdir(exist_ok=True)
    with (build_dir / "push-git.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("이미 PUSH-GIT 배포가 실행 중입니다.") from exc
        log_path = build_dir / "push-git.log"
        with log_path.open("w", encoding="utf-8", buffering=1) as log:
            with redirect_stdout(LoggedStream(sys.stdout, log)), redirect_stderr(LoggedStream(sys.stderr, log)):
                print(f"[illama] 배포 로그 {log_path}")
                yield


def build_engine_targets(command, build_dir):
    log_path = build_dir / "push-git-build.log"
    with log_path.open("wb") as log:
        for attempt in range(2):
            blocked = set()
            with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
                for line in proc.stdout:
                    log.write(line)
                    try:
                        text = line.decode("utf-8")
                    except UnicodeDecodeError:
                        text = line.decode("mbcs", errors="replace")
                    print(text.rstrip("\r\n"), flush=True)
                    if match := re.search(rb"""\bLNK1104:\s*['"]([^'"]+)['"]""", line):
                        name = match[1].replace(b"\\", b"/").rsplit(b"/", 1)[-1].lower()
                        blocked.update(exe for exe in ENGINES if exe.encode("ascii") == name)
                code = proc.wait()
            if code == 0:
                return
            if attempt or not blocked:
                raise RuntimeError(f"CUDA 엔진 빌드가 실패했습니다 (종료 코드 {code}). 빌드 로그 {log_path}")

            # A running build-tree executable can prevent MSVC from replacing it.
            # Preserve that image under a different NTFS name without stopping it.
            for exe in sorted(blocked):
                output = build_dir / exe
                if output.is_file():
                    backup = output.with_suffix(f".link-backup-{time.time_ns()}.exe")
                    try:
                        os.rename(output, backup)
                    except OSError as exc:
                        raise RuntimeError(f"빌드 출력 파일의 이름을 바꾸지 못했습니다. {output} · {exc} · 빌드 로그 {log_path}") from exc
            message = f"[illama] 빌드 출력 파일을 열지 못했습니다. 한 번 다시 빌드합니다 ({', '.join(sorted(blocked))})."
            print(message, flush=True)
            log.write((message + "\n").encode("utf-8"))
            log.flush()
            time.sleep(1)


def build():
    cache = ROOT / "build/CMakeCache.txt"
    if not cache.exists():
        raise RuntimeError("README.md의 Windows 소스 빌드 절차로 build 폴더를 먼저 구성하세요.")
    settings = {}
    for line in cache.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.startswith(("#", "//")):
            key, value = line.split("=", 1)
            settings[key.partition(":")[0]] = value
    if (settings.get("CMAKE_BUILD_TYPE") != "Release" or
            Path(settings.get("CMAKE_HOME_DIRECTORY", "")) != ROOT or
            any(settings.get(k) != "ON" for k in ("ILLAMA_WITH_LLAMA", "GGML_CUDA", "ILLAMA_ENABLE_CUDA"))):
        raise RuntimeError("현재 프로젝트의 CUDA Release 빌드 설정을 확인하세요.")
    command = ["cmake", "--build", "build", "--target", "illama", "illama_stage", "-j", "8"]
    if not (os.environ.get("VSCMD_ARG_TGT_ARCH") == "x64" and shutil.which("cl")):
        vs = Path(os.environ["ProgramFiles"]) / "Microsoft Visual Studio/2022"
        vcvars = next(vs.glob("*/VC/Auxiliary/Build/vcvars64.bat"), None)
        if not vcvars:
            raise RuntimeError("Visual Studio 2022의 x64 Native Tools 명령 프롬프트에서 실행하세요.")
        command = f'cmd.exe /d /c call "{vcvars}" >nul && {" ".join(command)}'
    build_engine_targets(command, cache.parent)
    for exe in ENGINES:
        updater.hotswap_binary(ROOT / "build" / exe, package.BIN_DIR / exe)
    package.main()
    with zipfile.ZipFile(package.OUT_ZIP) as archive:
        for exe in ENGINES:
            if archive.read("bin/" + exe) != (ROOT / "build" / exe).read_bytes():
                raise RuntimeError(f"빌드와 ZIP 내용이 다릅니다. {exe}")
    return package.sha256_file(package.OUT_ZIP).lower()


def api(path, data=None, method=None):
    token = updater._github_token_from_git()
    if not token:
        raise RuntimeError("GitHub 인증이 필요합니다. Git 자격 증명 관리자 또는 GH_TOKEN을 확인하세요.")
    headers = {"Authorization": "Bearer " + token, "User-Agent": "illama-publisher",
               "Accept": "application/vnd.github+json"}
    if isinstance(data, bytes):
        url = f"https://uploads.github.com/repos/{REPO}{path}"
        headers["Content-Type"] = "application/zip"
    else:
        url = f"https://api.github.com/repos/{REPO}{path}"
        headers["Content-Type"] = "application/json"
        if data is not None:
            data = json.dumps(data).encode()
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=300) as response:
        return json.load(response)


def publish(commit, digest):
    # Reuse a matching draft if publication was interrupted after the upload.
    releases = api("/releases?per_page=100")
    suffix = f".{commit[:10]}.{digest[:10]}"
    release = next((r for r in releases if r["tag_name"].endswith(suffix)
                    and r["target_commitish"] == commit), None)
    if release is None:
        tag = f"v{datetime.date.today():%Y.%m.%d}{suffix}"
        release = api("/releases", dict(tag_name=tag, target_commitish=commit, draft=True,
                      name=f"illama Windows CUDA {tag}",
                      body=f"Windows x64 CUDA build from {commit}.\n\nRun UPDATE-GIT.bat and restart illama.\n\n{ASSET} SHA-256 `{digest}`"))
    path = f"/releases/{release['id']}"
    asset = next((a for a in release["assets"] if a["name"] == ASSET), None)
    if asset is None and release["draft"]:
        data = package.OUT_ZIP.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError("배포 중 ZIP이 변경되었습니다.")
        asset = api(f"{path}/assets?name={ASSET}", data)
    if (not asset or asset["state"] != "uploaded" or asset.get("digest") != "sha256:" + digest
            or asset["size"] != package.OUT_ZIP.stat().st_size):
        raise RuntimeError(f"GitHub ZIP 검증 실패. 릴리스 {release['tag_name']}의 첨부 파일을 확인하세요.")
    if api("/commits/main")["sha"] != commit:
        raise RuntimeError("GitHub main이 변경되어 최신 릴리스 전환을 중지했습니다.")
    if release["draft"]:
        release = api(path, dict(draft=False, make_latest="true"), "PATCH")
    print(release["html_url"])
    return release["tag_name"]


def verify(tag=None, digest=None):
    latest = api("/releases/latest")
    if tag and latest["tag_name"] != tag:
        raise RuntimeError(f"최신 릴리스가 {tag}와 다릅니다. GitHub Releases를 확인하세요.")
    with tempfile.TemporaryDirectory(prefix="illama-verify-") as tmp:
        path = Path(tmp) / ASSET
        updater._download_github_release_asset(*REPO.split("/"), ASSET, path)
        if digest and package.sha256_file(path).lower() != digest:
            raise RuntimeError("다시 받은 ZIP의 SHA-256이 다릅니다.")
        with zipfile.ZipFile(path) as archive:
            for exe in ENGINES:
                local = package.BIN_DIR / exe
                if archive.read("bin/" + exe) != local.read_bytes():
                    raise RuntimeError(f"GitHub와 로컬 실행 파일이 다릅니다. {exe}")
                print(f"  [OK] {exe}  {package.sha256_file(local)[:16]}")
    print(f"[OK] {latest['tag_name']} 다운로드 및 실행 파일 일치 확인")


def deploy():
    check_remote()
    before = git("status", "--porcelain", "-z", "--untracked-files=no")
    selected = show_changes()
    head = git("rev-parse", "HEAD")
    remote = api("/commits/main")["sha"]
    if subprocess.run(["git", "merge-base", "--is-ancestor", remote, head], cwd=ROOT).returncode:
        raise RuntimeError("GitHub main에 새 커밋이 있습니다. 먼저 동기화하세요.")
    if git("status", "--porcelain", "-z", "--untracked-files=no") != before:
        raise RuntimeError("표시한 변경 목록이 달라졌습니다. 다시 실행하세요.")
    git("add", "-u")
    if selected:
        git("--literal-pathspecs", "add", "--", *selected)
    tree = git("write-tree")
    changed = tree != git("rev-parse", "HEAD^{tree}")
    print("[1/4] CUDA 엔진 빌드 및 ZIP 생성")
    digest = build()
    check_remote()
    if git("diff", "--name-only") or git("write-tree") != tree or git("rev-parse", "HEAD") != head:
        raise RuntimeError("빌드 중 파일이나 커밋이 변경되었습니다. 변경 내역을 확인하고 다시 실행하세요.")
    print("[2/4] 소스 푸시")
    if changed:
        message = f"Update illama {datetime.datetime.now():%Y-%m-%d %H:%M}"
        print(git("commit", "-m", message))
    commit = git("rev-parse", "HEAD")
    if git("rev-parse", "HEAD^{tree}") != tree:
        raise RuntimeError("커밋 내용이 빌드 시점과 다릅니다.")
    if commit != remote:
        git("push", "--no-follow-tags", "origin", f"{commit}:refs/heads/main")
    print("[3/4] GitHub 릴리스 게시")
    tag = publish(commit, digest)
    print("[4/4] 원격 PC 업데이트 경로 검증")
    verify(tag, digest)
    print("[OK] 배포 완료. 원격 PC에서 UPDATE-GIT.bat을 실행하세요.")


def report_errors(action):
    try:
        return action() or 0
    except KeyboardInterrupt:
        print("작업이 중단되었습니다.", file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError, zipfile.BadZipFile) as exc:
        print(f"[illama] {exc}", file=sys.stderr)
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="배포 대상만 표시")
    modes.add_argument("--verify", action="store_true", help="최신 GitHub 실행 파일을 로컬과 비교")
    args = parser.parse_args(argv)
    os.environ["GIT_TERMINAL_PROMPT"] = "0"
    os.environ["GCM_INTERACTIVE"] = "never"
    if args.verify:
        verify()
        return 0
    if args.dry_run:
        check_remote()
        show_changes()
        return 0
    with deployment_output():
        return report_errors(deploy)


if __name__ == "__main__":
    sys.exit(report_errors(main))
