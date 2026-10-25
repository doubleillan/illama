"""Standalone-app adapter for the same local model routing and runtime controls."""
import threading

from api_providers import is_api_model
from inference_nodes import InferenceNodes
from kllama_runtime import KllamaRuntime, LocalKllamaProvider
from ollama_runtime import OllamaRuntime
from strata_runtime import StrataRuntime


class LocalInferenceError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


class LocalStore:
    """The standalone app exposes only this PC; chat/provider stores stay separate."""
    def all(self, kind):
        return []

    def get(self, kind, ident):
        raise LocalInferenceError("이 앱의 로컬 실행 관리에서는 이 PC만 지원합니다.", 404)


class LocalInference:
    def __init__(self, data_dir, provider, strata_url, ollama_url):
        self.kllama = KllamaRuntime(data_dir)
        self.provider = LocalKllamaProvider(self.kllama, provider)
        self.nodes = InferenceNodes(LocalStore(), self.provider, LocalInferenceError)
        self.nodes.runtime = StrataRuntime(data_dir, base_url=strata_url)
        self.nodes.ollama_runtime = OllamaRuntime(data_dir, base_url=ollama_url)
        self.nodes.kllama_runtime = self.kllama
        self._active_guard = threading.Lock()
        self.active = 0

    def request(self, path, payload=None, timeout=600):
        if path == "/api/chat" and payload:
            with self._active_guard:
                self.active += 1
            try:
                return self.nodes.call("local", payload, timeout)
            finally:
                with self._active_guard:
                    self.active -= 1
        if path == "/api/tags" and payload is None:
            result = self.nodes.models("local")
            return {**result, "models": [{"name": name} for name in result["models"]]}
        return self.provider(path, payload=payload, timeout=timeout)

    def stream(self, payload, fallback, timeout=600, progress=None):
        payload = {**payload, "model": self.nodes.resolve_model("local", payload.get("model", ""))}
        if is_api_model(payload.get("model")):
            with self._active_guard:
                self.active += 1
            try:
                yield from fallback(payload, timeout)
            finally:
                with self._active_guard:
                    self.active -= 1
            return
        self.nodes.report(progress, "waiting")
        # Keep the PC reservation until the generator closes, including cancel/error.
        while True:
            with self.nodes._locks_guard:
                job = self.nodes._selections.get("local")
            if job and not job["done"].is_set() and not job["done"].wait(1100):
                raise LocalInferenceError("모델 전환 대기 시간이 초과되었습니다.")
            with self.nodes.node_lock("local"):
                if self.nodes.selection_status("local").get("operation"):
                    continue
                with self._active_guard:
                    self.active += 1
                try:
                    prepared = self.nodes.ensure_model("local", payload["model"], progress, payload.get("options"))
                    self.nodes.report(progress, "inferencing", model_reused=prepared.get("reused", False))
                    if payload["model"].startswith("kllama/"):
                        yield from self.kllama.stream(payload, timeout)
                    else:
                        if not payload["model"].startswith("strata/"):
                            payload = {**payload, "keep_alive": -1}
                        yield from fallback(payload, timeout)
                finally:
                    with self._active_guard:
                        self.active -= 1
                return

    def dispatch(self, method, path, data=None):
        data = data or {}
        parts = path.strip("/").split("/")
        if method == "GET" and parts == ["api", "inference-nodes"]:
            return {"nodes": self.nodes.all()}
        if len(parts) < 4 or parts[:3] != ["api", "inference-nodes", "local"]:
            raise LocalInferenceError("요청한 로컬 실행 기능을 찾을 수 없습니다.", 404)
        action = parts[3]
        if len(parts) == 4 and action == "models" and method == "GET":
            return self.nodes.models("local")
        if len(parts) == 4 and action == "select":
            if method == "GET":
                return self.nodes.selection_status("local")
            if method == "POST":
                return self.nodes.select_model("local", data.get("model", ""), data.get("options"))
        if action in ("strata", "ollama", "kllama"):
            if len(parts) == 4 and method == "GET":
                return self.nodes.control("local", action)
            if len(parts) == 5 and method == "POST":
                field = "model" if action == "ollama" else "profile"
                value = data.get(field, "")
                if not isinstance(value, str) or len(value) > 300:
                    raise LocalInferenceError("모델 선택이 올바르지 않습니다.")
                return self.nodes.control("local", action, parts[4], value)
        raise LocalInferenceError("요청한 로컬 실행 기능을 찾을 수 없습니다.", 404)
