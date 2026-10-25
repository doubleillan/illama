"""Launch installed Strata profiles without shell commands or changing their source configs."""
import copy
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from urllib.parse import urlsplit

from inference_nodes import request_json
from runtime_process import external_target, listening, local_url, rotate_log, terminate_server


class StrataRuntime:
    def __init__(self, data_dir, root=None, base_url="http://127.0.0.1:8080"):
        self.root = Path(root or os.environ.get("STRATA_HOME") or Path(__file__).resolve().parents[2] / "Strata").resolve()
        self.data_dir = Path(data_dir) / "strata-runtime"
        self.base = base_url.rstrip("/").removesuffix("/v1")
        self.process = None
        self.operation = None
        self.error = ""
        self.lock = threading.RLock()
        self.key = os.environ.get("STRATA_API_KEY", "")
        self.active_profile = ""

    def profiles(self):
        result = []
        if self.root.is_dir():
            for path in sorted(self.root.glob("strata-*.json")):
                if path.name.endswith(".shared-settings.json"):
                    continue
                try:
                    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
                    if cfg.get("exe") and cfg.get("model_name"):
                        result.append({"id": path.name, "model": cfg["model_name"],
                                       "context": self.arg(cfg, "--max-context"), "kv": self.arg(cfg, "--kv")})
                except (OSError, ValueError, AttributeError):
                    continue
        return result

    @staticmethod
    def arg(config, flag):
        args = config.get("args", [])
        return args[args.index(flag) + 1] if flag in args[:-1] else None

    def health(self):
        return request_json(self.base, "/health", self.key, timeout=2)

    def status(self):
        profiles = self.profiles()
        result = {"managed": True, "root": str(self.root), "base_url": self.base, "profiles": profiles,
                  "configured": (self.root / ".venv/Scripts/python.exe").is_file() and (self.root / "serve/server.py").is_file() and bool(profiles),
                  "operation": self.operation, "error": self.error, "profile": self.active_profile,
                  "actions": ["start", "stop", "load", "unload", "switch"],
                  "log": str(self.data_dir / "server.log")}
        try:
            h = self.health()
            if h.get("service") != "strata":
                raise ValueError("해당 포트는 Strata 서버가 아닙니다.")
            result.update(online=True, loaded=h.get("loaded", False), model=h.get("model", ""),
                          max_context=h.get("max_context"), state="ready" if h.get("loaded") else "unloaded")
        except Exception as exc:
            try:
                online = None if listening(self.base) else False
            except ValueError:
                online = None
            result.update(online=online, loaded=False, state="stopping" if self.operation == "stop" else "starting" if self.operation else "offline")
            if online is None and self.operation != "stop":
                result["error"] = "Strata 모델 상태를 확인하지 못했습니다: " + str(exc)
            if self.operation != "stop" and self.process and self.process.poll() is not None:
                result.update(state="error", error=f"Strata 프로세스 종료 코드 {self.process.returncode}. 로그: {self.data_dir / 'server.log'}")
            elif isinstance(exc, ValueError):
                result["error"] = str(exc)
        return result

    def prepare(self, profile):
        if profile not in {p["id"] for p in self.profiles()}:
            raise ValueError("등록된 Strata 실행 설정을 선택해 주세요.")
        source = self.root / profile
        cfg = json.loads(source.read_text(encoding="utf-8-sig"))
        python = self.root / ".venv/Scripts/python.exe"
        server = self.root / "serve/server.py"
        url = urlsplit(self.base)
        if url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost", "::1") or url.username or url.password:
            raise ValueError("로컬 실행 제어는 이 PC의 HTTP 루프백 주소에서만 가능합니다.")
        cwd = Path(cfg.get("cwd", self.root))
        exe = Path(cfg["exe"])
        if not exe.is_absolute():
            exe = cwd / exe
        for path in (python, server, exe):
            if not path.is_file():
                raise ValueError(f"Strata 실행 파일을 찾을 수 없습니다: {path}")
        for flag in ("--pack", "--native", "--ple-gguf", "--mtp"):
            value = self.arg(cfg, flag)
            if value:
                path = Path(value)
                if not path.is_absolute():
                    path = cwd / path
                if not path.exists():
                    raise ValueError(f"Strata 모델 파일을 찾을 수 없습니다: {path}")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        launch = copy.deepcopy(cfg)
        launch.update(log=str((self.data_dir / "engine.log").resolve()), open_browser=False,
                      host="127.0.0.1", lazy_load=True)
        launch_path = self.data_dir / "launch.json"
        command = [str(python), "-u", str(server), "--engine", "strata", "--config", str(launch_path.resolve()),
                   "--host", url.hostname, "--port", str(url.port or 8080), "--lazy"]
        return command, cfg, launch

    def request(self, action, profile=""):
        local_url(self.base)
        if action not in ("start", "stop", "load", "unload", "switch"):
            raise ValueError("지원하지 않는 Strata 실행 명령입니다.")
        with self.lock:
            if self.operation:
                raise ValueError("Strata 실행 작업이 이미 진행 중입니다.")
            # Validate before accepting an asynchronous launch; only known profile files can execute.
            prepared = self.prepare(profile) if action in ("start", "switch") else None
            self.operation, self.error = action, ""
            threading.Thread(target=self.perform, args=(action, profile, prepared), daemon=True).start()
        return {"accepted": True, "operation": action}

    def perform(self, action, profile, prepared):
        try:
            self._perform(action, profile, prepared)
        except Exception as exc:
            self.error = str(exc)
        finally:
            with self.lock:
                self.operation = None

    def _perform(self, action, profile="", prepared=None):
        # A switch keeps one operation reservation across unload, stop, start and load.
        # prepare() has already checked the new model before the old server is touched.
        if action == "switch":
            expected = prepared[1]["model_name"]
            try:
                health = self.health()
            except Exception:
                health = None
            if health:
                if health.get("service") != "strata":
                    raise ValueError("해당 포트는 Strata 서버가 아닙니다.")
                if health.get("model") != expected:
                    self._perform("stop")
            self._perform("start", profile, prepared)
            if not self.health().get("loaded"):
                self._perform("load")
            after = self.health()
            if after.get("model") != expected or not after.get("loaded"):
                raise ValueError("선택한 Strata 모델의 준비 상태를 확인하지 못했습니다.")
            return
        if action == "start":
            command, cfg, launch = prepared
            self.key = os.environ.get("STRATA_API_KEY") or cfg.get("api_key", "")
            try:
                health = self.health()
            except Exception:
                health = None
            if health:
                if health.get("service") != "strata" or health.get("model") != cfg["model_name"]:
                    raise ValueError("다른 서버 또는 모델이 이미 실행 중입니다. 기존 서버를 변경하지 않았습니다.")
            else:
                if listening(self.base):
                    raise ValueError("해당 포트를 사용 중인 서버를 확인하지 못했습니다. 기존 프로세스는 변경하지 않았습니다.")
                (self.data_dir / "launch.json").write_text(json.dumps(launch, ensure_ascii=False, indent=2), encoding="utf-8")
                temp_dir = (self.data_dir / "temp").resolve()
                temp_dir.mkdir(parents=True, exist_ok=True)
                environment = {**os.environ, "TEMP": str(temp_dir), "TMP": str(temp_dir)}
                rotate_log(self.data_dir / "server.log")
                rotate_log(self.data_dir / "engine.log")
                with (self.data_dir / "server.log").open("ab") as log:
                    self.process = subprocess.Popen(command, cwd=str(self.root), stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT, env=environment,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                deadline = time.monotonic() + 90
                while time.monotonic() < deadline:
                    if self.process.poll() is not None:
                        raise ValueError(f"Strata가 종료되었습니다. 로그: {self.data_dir / 'server.log'}")
                    try:
                        health = self.health()
                        if health.get("service") == "strata":
                            break
                    except Exception:
                        pass
                    time.sleep(.5)
                else:
                    raise ValueError("Strata 시작 확인 시간이 초과되었습니다. 상태를 다시 확인해 주세요.")
            self.active_profile = profile
        elif action == "stop":
            own = self.process is not None and self.process.poll() is None
            if not listening(self.base) and not own:
                return
            python = self.root / ".venv/Scripts/python.exe"
            script = self.root / "serve/server.py"
            target = None if own else external_target(self.base, python, script)
            if listening(self.base):
                health = self.health()
                if health.get("service") != "strata":
                    raise ValueError("해당 포트는 Strata 서버가 아닙니다.")
                # Strata refuses unload while its FIFO has pending inference.
                request_json(self.base, "/v1/unload", self.key, {}, timeout=90)
                if self.health().get("loaded"):
                    raise ValueError("Strata 모델 해제에 실패하여 서버를 종료하지 않았습니다.")
            terminate_server(self.process, self.base, python, script, target)
            self.process = None
            self.active_profile = ""
        else:
            health = self.health()
            if health.get("service") != "strata":
                raise ValueError("Strata 서버를 먼저 실행해 주세요.")
            request_json(self.base, "/v1/" + action, self.key, {}, timeout=900 if action == "load" else 60)
            after = self.health()
            if after.get("loaded") is not (action == "load"):
                raise ValueError("Strata 모델 상태가 요청한 상태로 바뀌지 않았습니다.")
