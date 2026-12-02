"""Start/reuse the loopback manager; optional per-user Windows login standby."""
from standalone_layout import ROOT as INSTALL_ROOT
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
MARKER = "' illama per-user remote standby; managed by pc_start.py"


def state(port=19440):
    try:
        with OPENER.open(f'http://127.0.0.1:{port}/api/state', timeout=2) as response:
            value = json.load(response)
        if not isinstance(value, dict) or 'worker' not in value or 'csrf' not in value:
            raise RuntimeError('관리 포트를 다른 프로그램이 사용 중입니다.')
        return value
    except OSError:
        return None


def post(port, route, body, current):
    request = urllib.request.Request(f'http://127.0.0.1:{port}' + route,
        data=json.dumps(body).encode(), headers={'Content-Type': 'application/json', 'X-Illama-Token': current['csrf']})
    with OPENER.open(request, timeout=8) as response:
        return json.load(response)


def startup_file():
    if os.name != 'nt':
        raise RuntimeError('로그인 자동 시작은 Windows에서 지원합니다.')
    return Path(os.environ['APPDATA']) / 'Microsoft/Windows/Start Menu/Programs/Startup/illama-standby.vbs'


def autostart_installed():
    if os.name != 'nt':
        return False
    path = startup_file()
    try: return path.is_file() and path.read_text(encoding='utf-16').startswith(MARKER)
    except UnicodeError: return False


def install_autostart(script=None, python=None):
    path = startup_file()
    if path.exists() and not autostart_installed():
        raise RuntimeError('동명 시작프로그램을 덮어쓰지 않았습니다: ' + str(path))
    script = Path(script or __file__).resolve()
    python = Path(python or sys.executable).resolve()
    pythonw = python.with_name('pythonw.exe')
    if pythonw.is_file():
        python = pythonw
    command = subprocess.list2cmdline([str(python), '-B', str(script), '--background', '--remote-control'])
    content = MARKER + '\r\nCreateObject("WScript.Shell").Run "' + command.replace('"', '""') + '", 0, False\r\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode('utf-16'))
    return str(path)


def remove_autostart():
    path = startup_file()
    if path.exists():
        if not autostart_installed():
            raise RuntimeError('illama가 만든 시작프로그램만 제거할 수 있습니다.')
        path.unlink()


def root_dir():
    here = Path(__file__).resolve().parent
    return INSTALL_ROOT if (here / 'profiles').is_dir() else here.parent


def launch(port=19440, remote_control=False):
    root = root_dir()
    here = Path(__file__).resolve().parent
    data = root / 'connection-data'
    data.mkdir(parents=True, exist_ok=True)
    current = state(port)
    if current is None:
        # Preserve the installed tokenizer adapter when it is available.
        adapter = root.parent / 'illama-app-bridge/manager_host.py'
        script = adapter if adapter.is_file() and (here / 'profiles').is_dir() else here / 'pc_connect.py'
        args = [sys.executable, '-B', str(script), '--port', str(port), '--no-browser']
        if script == adapter:
            args += ['--repo', str(root)]
        if remote_control:
            args += ['--remote-control']
        logs = data / 'logs'
        logs.mkdir(exist_ok=True)
        with (logs / 'manager.stdout.log').open('ab') as out, (logs / 'manager.stderr.log').open('ab') as err:
            proc = subprocess.Popen(args, cwd=root, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        for _ in range(80):
            current = state(port)
            if current:
                break
            if proc.poll() is not None:
                # A concurrent launcher may already own the registry.
                current = state(port)
                if current:
                    break
                raise RuntimeError('관리자를 시작하지 못했습니다. connection-data/logs를 확인하십시오.')
            time.sleep(.25)
        if current is None:
            raise RuntimeError('관리자 시작 시간이 초과되었습니다. 로그를 확인하십시오.')
    if remote_control:
        if 'remote_control' not in current:
            raise RuntimeError('이전 관리자가 실행 중입니다. 모델 실행을 종료하고 관리자를 한 번 다시 여십시오.')
        if not current['remote_control']['online']:
            post(port, '/api/control/enable', {}, current)
    return current


def main():
    parser = argparse.ArgumentParser(description='illama 관리자 열기 / 로그인 원격 대기')
    parser.add_argument('--background', action='store_true')
    parser.add_argument('--remote-control', action='store_true')
    parser.add_argument('--install', action='store_true')
    parser.add_argument('--port', type=int, default=19440)
    args = parser.parse_args()
    launch(args.port, args.remote_control or args.install)
    if args.install:
        install_autostart()
    if not args.background:
        webbrowser.open(f'http://127.0.0.1:{args.port}/')
    print('illama 관리자가 대기 중입니다. 모델은 적재하지 않았습니다.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
