"""Narrow process control for installed local inference servers (no shell input)."""
import ctypes
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import time
from urllib.parse import urlsplit


LOG_LIMIT_BYTES = 5 * 1024 * 1024


def residency_options(options):
    """Only engine allocation settings affect model residency; sampling does not."""
    fields = {"num_ctx", "num_batch", "num_gpu", "main_gpu", "num_thread", "use_mmap", "use_mlock", "numa"}
    return {key: value for key, value in (options or {}).items() if key in fields}


def rotate_log(path, limit=LOG_LIMIT_BYTES):
    """Keep one previous log (name.1) instead of appending to a log forever."""
    path = Path(path)
    try:
        if path.stat().st_size > limit:
            os.replace(path, path.with_name(path.name + ".1"))
    except OSError:
        pass  # Missing log, or still open by a running server: keep appending.


def local_url(base):
    url = urlsplit(base)
    if (url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost", "::1")
            or url.username or url.password or url.query or url.fragment or url.path.rstrip("/")):
        raise ValueError("실행 제어는 이 PC의 HTTP 루프백 주소에서만 가능합니다.")
    return url


def listening(base):
    url = local_url(base)
    present = local_listener_present(base)
    if present is not None:
        return present
    try:
        with socket.create_connection((url.hostname, url.port or 80), timeout=3):
            return True
    except ConnectionRefusedError:
        return False
    except OSError as exc:
        # A timeout or permission error is not proof that the server stopped.
        raise ValueError("서버 포트 상태를 확인할 수 없습니다.") from exc


def local_listener_present(base):
    """Read Windows' TCP table; a failed table read is unknown, never offline."""
    url = urlsplit(base)
    if os.name != "nt" or url.hostname not in ("127.0.0.1", "localhost", "::1"):
        return None
    try:
        from ctypes import wintypes
        query = ctypes.WinDLL("iphlpapi").GetExtendedTcpTable
        query.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD), wintypes.BOOL,
                          wintypes.ULONG, ctypes.c_int, wintypes.ULONG]
        query.restype = wintypes.DWORD
        for family, row_size, port_offset in ((2, 24, 8), (23, 56, 20)):
            size = wintypes.DWORD()
            result = query(None, ctypes.byref(size), False, family, 3, 0)
            if result not in (0, 122):
                return None
            buffer = ctypes.create_string_buffer(size.value)
            if query(buffer, ctypes.byref(size), False, family, 3, 0):
                return None
            count = struct.unpack_from("=I", buffer, 0)[0]
            for index in range(count):
                offset = 4 + index * row_size
                port = socket.ntohs(struct.unpack_from("=I", buffer, offset + port_offset)[0] & 65535)
                if port != (url.port or 80):
                    continue
                # A wildcard IPv6 listener can also accept IPv4. Treat any
                # matching port as potentially online; HTTP verifies identity.
                return True
        return False
    except (OSError, ValueError, struct.error):
        return None


def reject_closed_local_port(base):
    if local_listener_present(base) is False:
        raise ConnectionRefusedError("로컬 모델 서버가 실행 중이 아닙니다.")


def gpu_memory_used():
    """Aggregate NVIDIA dedicated memory in bytes, or unknown if unavailable."""
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        values = [float(row.strip()) for row in result.stdout.splitlines() if row.strip()]
        return int(sum(values) * 1024 * 1024) if result.returncode == 0 and values else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def wait_gpu_release(before, model_bytes, timeout=20):
    """Do not launch another engine while the old allocation is still resident.

    Do not require zero VRAM: desktop/other apps keep their own allocations.
    Allow accounting differences between Ollama and the driver (10% + 256 MiB).
    Unsupported GPU telemetry leaves residency verification to the runtime.
    """
    if before is None or not isinstance(model_bytes, (int, float)) or model_bytes <= 0:
        return False
    required = max(0, min(before, model_bytes) * .9 - 256 * 1024 * 1024)
    if not required:
        return False
    deadline = time.monotonic() + timeout
    while True:
        current = gpu_memory_used()
        if current is None:
            return False
        if current <= before - required:
            return True
        if time.monotonic() >= deadline:
            raise ValueError("기존 모델의 GPU 메모리 반환을 확인하지 못했습니다. 다음 모델을 로드하지 않았습니다.")
        time.sleep(.15)


def powershell(script, **values):
    executable = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    result = subprocess.run([str(executable), "-NoProfile", "-NonInteractive", "-Command", script],
                            env={**os.environ, **values}, capture_output=True, encoding="utf-8", errors="replace",
                            creationflags=subprocess.CREATE_NO_WINDOW, timeout=20)
    if result.returncode:
        raise ValueError("서버 프로세스를 확인하거나 종료할 권한이 없습니다. 해당 PC의 작업기 권한과 로그를 확인하십시오.")
    return result.stdout.strip().lstrip("\ufeff")


def command_args(command):
    if os.name != "nt":
        return []
    count = ctypes.c_int()
    parse = ctypes.windll.shell32.CommandLineToArgvW
    parse.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_int)]
    parse.restype = ctypes.POINTER(ctypes.c_wchar_p)
    pointer = parse(command, ctypes.byref(count))
    if not pointer:
        return []
    try:
        return [pointer[i] for i in range(count.value)]
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.cast(pointer, ctypes.c_void_p))


def same_path(first, second):
    return bool(first and second) and os.path.normcase(os.path.abspath(first)) == os.path.normcase(os.path.abspath(second))


def external_target(base, executable, script=None, required_args=None):
    """Resolve only the listener, validate its executable/script, and remember its birth time."""
    if os.name != "nt":
        raise ValueError("외부에서 실행한 서버 종료는 Windows 작업기에서 지원합니다.")
    url = local_url(base)
    addresses = (["::1", "::"] if url.hostname == "::1" else
                 ["127.0.0.1", "0.0.0.0", "::"] if url.hostname == "127.0.0.1" else
                 ["127.0.0.1", "0.0.0.0", "::1", "::"])
    raw = powershell(r'''
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new()
$portNumber=[int]$env:ROOM_RUNTIME_PORT
$addresses=ConvertFrom-Json $env:ROOM_RUNTIME_ADDRESSES
$owners=@(Get-NetTCPConnection -State Listen -LocalPort $portNumber | Where-Object { $_.LocalAddress -in $addresses } | Select-Object -ExpandProperty OwningProcess -Unique)
$rows=@(Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -in $owners -or $_.Name -eq 'ollama app.exe' } | ForEach-Object {
    @{pid=[int]$_.ProcessId;parent=[int]$_.ParentProcessId;exe=$_.ExecutablePath;command=$_.CommandLine;born=$_.CreationDate.ToUniversalTime().ToString('o');listener=($_.ProcessId -in $owners)}
})
ConvertTo-Json -InputObject $rows -Compress
''', ROOM_RUNTIME_PORT=str(url.port or 80), ROOM_RUNTIME_ADDRESSES=json.dumps(addresses))
    rows = json.loads(raw or "[]")
    listeners = [r for r in rows if r["listener"]]
    if len(listeners) != 1:
        raise ValueError("종료할 서버 프로세스를 하나로 확인하지 못했습니다.")
    target = listeners[0]
    args = command_args(target.get("command") or "")
    if script:
        valid = (Path(target.get("exe") or "").name.lower() in ("python.exe", "pythonw.exe")
                 and any(same_path(arg, script) for arg in args[1:]))
    elif required_args:
        valid = same_path(target.get("exe"), executable)
        for flag, expected in required_args.items():
            # Exactly one occurrence prevents accepting conflicting command flags.
            valid = valid and args.count(flag) == 1 and flag in args[:-1]
            if valid:
                actual = args[args.index(flag) + 1]
                valid = same_path(actual, expected) if flag in ("--model", "--model-draft") else actual == str(expected)
    else:
        valid = same_path(target.get("exe"), executable) and args[1:2] == ["serve"]
    if not valid:
        raise ValueError("해당 포트의 프로세스가 설치된 모델 서버와 일치하지 않아 종료하지 않았습니다.")
    # The Windows tray can restart its child. Stop only the verified listener's tray parent.
    parent = next((r for r in rows if r["pid"] == target["parent"]
                   and same_path(r.get("exe"), Path(executable).parent / "ollama app.exe")), None) if not script and not required_args else None
    return parent or target


def terminate_server(process, base, executable, script=None, target=None):
    if process is not None and process.poll() is None:
        if os.name == "nt":
            result = subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                                    capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW, timeout=20)
            if result.returncode and process.poll() is None:
                raise ValueError("모델 서버 프로세스를 종료하지 못했습니다.")
        else:
            process.terminate()
        process.wait(timeout=20)
    else:
        target = target or external_target(base, executable, script)
        powershell(r'''
$ErrorActionPreference='Stop'
$expected=ConvertFrom-Json $env:ROOM_RUNTIME_TARGET
$current=Get-CimInstance Win32_Process -Filter ("ProcessId="+[int]$expected.pid)
if (!$current) { exit 0 }
if ($current.ExecutablePath -ne $expected.exe -or $current.CreationDate.ToUniversalTime().ToString('o') -ne $expected.born) { throw 'Process identity changed' }
& "$env:SystemRoot\System32\taskkill.exe" /PID $expected.pid /T /F | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Process termination failed' }
''', ROOM_RUNTIME_TARGET=json.dumps(target))
    deadline = time.monotonic() + 6
    while listening(base):
        if time.monotonic() >= deadline:
            raise ValueError("서버 포트가 계속 열려 있습니다. 해당 PC의 자동 재시작 서비스 또는 트레이 앱을 확인하십시오.")
        time.sleep(.2)
    # Detect the usual tray/service respawn instead of reporting a transient closed port as success.
    time.sleep(.8)
    if listening(base):
        raise ValueError("서버가 자동으로 다시 실행되었습니다. 해당 PC의 자동 재시작 설정을 확인하십시오.")
