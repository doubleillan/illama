"""Installed Ollama lifecycle and explicit model residency controls."""
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

from inference_nodes import request_json
from runtime_process import external_target, listening, local_url, rotate_log, terminate_server, gpu_memory_used, wait_gpu_release, residency_options


class OllamaRuntime:
    def __init__(self, data_dir, executable=None, base_url="http://127.0.0.1:11434"):
        self.data_dir = Path(data_dir) / "ollama-runtime"
        candidate = executable or os.environ.get("OLLAMA_EXE") or shutil.which("ollama")
        self.executable = Path(candidate or Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Ollama/ollama.exe").resolve()
        self.base = base_url.rstrip("/")
        self.process = None
        self.operation = None
        self.error = ""
        self.lock = threading.RLock()
        self.prepared_options = {}
        self._catalog = None
        self._catalog_at = 0
        self._formats = {}

    def validate_load(self, model):
        """Detect a missing native runtime before evicting the current model."""
        if os.name != "nt":
            return
        if model not in self._formats:
            info = request_json(self.base, "/api/show", payload={"model": model}, timeout=10)
            self._formats[model] = (info.get("details") or {}).get("format", "")
        if self._formats[model] == "safetensors":
            library = self.executable.parent / "lib/ollama"
            if not any(library.glob("**/mlxc.dll")):
                raise ValueError("Ollama MLX 실행 파일(mlxc.dll)이 없습니다. 현재 Ollama와 같은 버전의 Windows MLX 패키지를 설치하십시오. 기존 모델은 유지했습니다.")

    def health(self):
        value = request_json(self.base, "/api/version", timeout=2)
        if not value.get("version"):
            raise ValueError("해당 포트는 Ollama 서버가 아닙니다.")
        return value

    def models(self, loaded=False):
        return request_json(self.base, "/api/ps" if loaded else "/api/tags", timeout=3).get("models", [])

    def status(self):
        result = {"managed": True, "configured": self.executable.is_file(), "executable": str(self.executable),
                  "base_url": self.base, "operation": self.operation, "error": self.error,
                  "actions": ["start", "stop", "load", "unload"], "log": str(self.data_dir / "server.log")}
        try:
            local_url(self.base)
            health = self.health()
            if not self.operation or self._catalog is None or time.monotonic() - self._catalog_at > 3:
                self._catalog, self._catalog_at = self.models(), time.monotonic()
            models, loaded = self._catalog, self.models(True)
            resident = {m["name"] for m in loaded}
            result.update(online=True, version=health["version"], models=[m["name"] for m in models],
                          loaded_models=[m["name"] for m in loaded], loaded=bool(loaded),
                          prepared_options={name: value for name, value in self.prepared_options.items() if name in resident})
        except Exception as exc:
            result.update(online=None if listening_safe(self.base) else False, models=[], loaded_models=[], loaded=False)
            if result["online"] is None or isinstance(exc, ValueError):
                result["error"] = str(exc)
        return result

    def request(self, action, model="", options=None):
        local_url(self.base)
        if action not in ("start", "stop", "load", "unload"):
            raise ValueError("지원하지 않는 Ollama 실행 명령입니다.")
        if action in ("load", "unload") and (not isinstance(model, str) or not model.strip() or len(model) > 300):
            raise ValueError("Ollama 모델을 선택하십시오.")
        if options is not None and (not isinstance(options, dict) or len(options) > 64):
            raise ValueError("Ollama 생성 설정이 올바르지 않습니다.")
        with self.lock:
            if self.operation:
                raise ValueError("Ollama 실행 작업이 이미 진행 중입니다.")
            if action == "start" and not self.executable.is_file():
                raise ValueError("Ollama 실행 파일이 없습니다. 해당 PC에 설치하거나 OLLAMA_EXE를 지정하십시오.")
            self.operation, self.error = action, ""
            threading.Thread(target=self.perform, args=(action, model, options), daemon=True).start()
        return {"accepted": True, "operation": action}

    def change_model(self, model, load, options=None):
        candidates = self.models(not load)
        if model not in {m.get("name") for m in candidates}:
            raise ValueError("설치된 모델을 선택하십시오." if load else "현재 로드된 모델을 선택하십시오.")
        model_bytes = sum(m.get("size_vram", 0) or 0 for m in candidates) if not load and len(candidates) == 1 else 0
        before = gpu_memory_used() if model_bytes else None
        payload = {"model": model, "stream": False, "keep_alive": -1 if load else 0}
        if load and options is not None:
            payload["options"] = dict(options)
        request_json(self.base, "/api/generate", payload=payload, timeout=900 if load else 90)
        deadline = time.monotonic() + 10
        while (model in {m.get("name") for m in self.models(True)}) != load:
            if time.monotonic() >= deadline:
                raise ValueError("Ollama 모델 상태가 요청한 상태로 바뀌지 않았습니다.")
            time.sleep(.2)
        if load:
            self.prepared_options[model] = residency_options(options)
        else:
            self.prepared_options.pop(model, None)
            wait_gpu_release(before, model_bytes)

    def perform(self, action, model, options=None):
        try:
            if action == "start":
                if listening(self.base):
                    self.health()  # Reuse only a genuine Ollama server.
                    return
                self.data_dir.mkdir(parents=True, exist_ok=True)
                environment = {**os.environ, "OLLAMA_HOST": self.base}
                rotate_log(self.data_dir / "server.log")
                with (self.data_dir / "server.log").open("ab") as log:
                    self.process = subprocess.Popen([str(self.executable), "serve"], stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT, env=environment,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                deadline = time.monotonic() + 60
                while time.monotonic() < deadline:
                    if self.process.poll() is not None:
                        raise ValueError(f"Ollama가 종료되었습니다. 로그: {self.data_dir / 'server.log'}")
                    try:
                        self.health()
                        return
                    except Exception:
                        time.sleep(.3)
                raise ValueError("Ollama 시작 확인 시간이 초과되었습니다.")
            elif action == "stop":
                own = self.process is not None and self.process.poll() is None
                if not listening(self.base) and not own:
                    return
                target = None if own else external_target(self.base, self.executable)
                if listening(self.base):
                    self.health()
                    for loaded in self.models(True):
                        self.change_model(loaded["name"], False)
                terminate_server(self.process, self.base, self.executable, target=target)
                self.process = None
            else:
                self.health()
                if options is not None and action == "load":
                    self.change_model(model, True, options)
                else:
                    self.change_model(model, action == "load")
        except Exception as exc:
            self.error = str(exc)
        finally:
            with self.lock:
                self.operation = None


def listening_safe(base):
    try:
        return listening(base)
    except ValueError:
        return True
