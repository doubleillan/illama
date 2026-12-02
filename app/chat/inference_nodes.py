"""Keyless worker connections; each worker restricts access to its hub IP."""
import json
import threading
import time
import re
from pathlib import Path
import urllib.request
import urllib.error
from urllib.parse import urlsplit
from runtime_metrics import openai_metrics
from api_providers import is_api_model
from runtime_process import residency_options


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("추론 작업기 리다이렉트는 허용하지 않습니다.")


TIMEOUT_HEADER = "X-Inference-Timeout"


def request_json(base, path, key="", payload=None, timeout=180):
    from runtime_process import reject_closed_local_port
    reject_closed_local_port(base)
    # The worker applies the same deadline to its own model-server request.
    request = urllib.request.Request(base.rstrip("/") + path,
        data=json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None,
        headers={"Content-Type": "application/json", TIMEOUT_HEADER: str(int(timeout)),
                 **({"Authorization": "Bearer " + key} if key else {})})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        with opener.open(request, timeout=timeout) as response:
            body = response.read(16 * 1024 * 1024 + 1)
            if len(body) > 16 * 1024 * 1024:
                raise ValueError("작업기 응답이 너무 큽니다.")
            return json.loads(body)
    except urllib.error.HTTPError as exc:
        detail = ""
        if exc.code not in (401, 403):
            try:
                value = json.loads(exc.read(8192)).get("error")
                if isinstance(value, dict):
                    value = value.get("message")
                if isinstance(value, str):
                    value = re.sub(r"(?i)(bearer\s+|(?:api[_-]?key|token|secret|password)[\s\"':=]+)[^\s\",;]+", r"\1[redacted]", value)
                    value = re.sub(r"\bsk-[A-Za-z0-9_-]+", "[redacted]", value)
                    detail = ": " + value[:2000]
            except (ValueError, OSError, AttributeError):
                pass
        raise RuntimeError(f"추론 작업기 HTTP {exc.code}{detail}") from exc


def openai_payload(payload):
    options = payload.get("options", {})
    result = {"model": payload["model"].removeprefix("illama/"), "messages": payload["messages"], "stream": False,
              "max_tokens": options.get("num_predict", 1024),
              "reasoning_effort": payload["think"] if payload.get("think") in ("low", "medium", "high") else "high" if payload.get("think") else "none"}
    for key in ("temperature", "seed"):
        if key in options:
            result[key] = options[key]
    if isinstance(payload.get("format"), dict):
        result["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "escape_room", "schema": payload["format"], "strict": True}}
    elif payload.get("format") == "json":
        result["response_format"] = {"type": "json_object"}
    return result


class InferenceNodes:
    def __init__(self, store, provider, error_class):
        self.store, self.provider, self.Error = store, provider, error_class
        self.runtime = None
        self.ollama_runtime = None
        self.llama_runtime = None
        self._locks = {}
        self._locks_guard = threading.Lock()
        self._selections = {}
        for node in self.store.all("escape_node"):
            if "api_key" in node:
                node.pop("api_key")
                self.store.put("escape_node", node)

    def get(self, node_id):
        if node_id == "local":
            return {"id": "local", "name": "이 PC", "base_url": ""}
        return self.store.get("escape_node", node_id)

    def public(self, node):
        return {k: node[k] for k in ("id", "name", "base_url")} | {"access_mode": "local" if node["id"] == "local" else "allowed_ip"}

    def all(self):
        return [self.public(self.get("local"))] + [self.public(n) for n in self.store.all("escape_node")]

    def save(self, data):
        import re
        node_id = data.get("id", "")
        name, base = data.get("name", ""), data.get("base_url", "")
        if not isinstance(node_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", node_id) or node_id == "local":
            raise self.Error("PC ID는 영문·숫자·밑줄·하이픈 1~60자이며 local은 예약되어 있습니다.")
        if not isinstance(name, str) or not name.strip() or len(name) > 100:
            raise self.Error("PC 이름을 입력해 주세요.")
        if not isinstance(base, str) or len(base) > 500:
            raise self.Error("작업기 주소가 올바르지 않습니다.")
        url = urlsplit(base)
        if (url.scheme not in ("http", "https") or not url.hostname or url.username or url.password
                or url.query or url.fragment or url.path.rstrip("/") not in ("", "/v1")):
            raise self.Error("작업기 주소는 http(s)://주소:포트 또는 /v1로 끝나야 합니다.")
        node = {"id": node_id, "name": name.strip(), "base_url": base.rstrip("/").removesuffix("/v1")}
        self.store.put("escape_node", node)
        return self.public(node)

    def import_war_lab(self, path):
        saved = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        imported = []
        for node_id, node in saved.items():
            if node_id != "local" and node.get("baseUrl"):
                if any(n["id"] == node_id for n in self.store.all("escape_node")):
                    continue
                imported.append(self.save({"id": node_id, "name": node.get("name", node_id),
                                           "base_url": node["baseUrl"]})["id"])
        return imported

    @staticmethod
    def worker_request(node, path, payload=None, timeout=180):
        try:
            return request_json(node["base_url"], path, payload=payload, timeout=timeout)
        except RuntimeError as exc:
            if "HTTP 401" in str(exc):
                raise RuntimeError("작업기가 인증 키를 요구합니다. 키 없는 1.9.0 이상 작업기를 실행하고 주소를 확인하십시오.") from exc
            if "HTTP 403" in str(exc):
                raise RuntimeError("작업기가 접속을 거부했습니다. 작업기의 허용 중앙 IP가 실제 접속 IP와 일치하는지 확인하십시오.") from exc
            raise

    def models(self, node_id):
        node = self.get(node_id)
        models, errors = [], []
        if node_id == "local":
            try:
                result = self.provider("/api/tags", timeout=4)
                models.extend(m["name"] for m in result.get("models", []) if m.get("name"))
            except Exception as exc:
                errors.append(str(exc))
        else:
            for engine, path in (("illama", "/v1/models"), ("ollama", "/ollama/api/tags")):
                try:
                    result = self.worker_request(node, path, timeout=5)
                    models.extend(("illama/" + m["id"]) if engine == "illama" else m["name"]
                                  for m in result.get("data" if engine == "illama" else "models", [])
                                  if m.get("id" if engine == "illama" else "name"))
                except Exception as exc:
                    errors.append(f"{engine}: {exc}")
        details = []
        try:
            state = self.control(node_id, "illama")
            for profile in state.get("profiles", []):
                name = "illama/" + profile["model"]
                models.append(name)
                details.append({"name": name, "profile": profile["id"],
                                "active": bool(state.get("online") and state.get("model") == profile["model"]),
                                "loaded": bool(state.get("loaded") and state.get("model") == profile["model"])})
            # An intentionally stopped Illama still has installed selectable models.
            if state.get("profiles") and state.get("online") is False:
                errors = [e for e in errors if not e.startswith("illama:")]
        except Exception as exc:
            errors.append(f"Illama 설치 목록: {exc}")
        llama_local = []
        if node_id == "local" and self.llama_runtime:
            state = self.control(node_id, "llama")
            for profile in state.get("profiles", []):
                name = "llama/" + profile["model"]
                models.append(name)
                llama_local.append({"name": name, "profile": profile["id"],
                               "loaded": bool(state.get("loaded") and state.get("model") == profile["model"]),
                               "context": profile["context"], "thinking_effort": profile.get("thinking_effort", False)})
        return {"models": sorted(set(models)), "errors": errors, "illama_profiles": details, "llama_profiles": llama_local}

    def node_lock(self, node_id):
        with self._locks_guard:
            return self._locks.setdefault(node_id, threading.RLock())

    def select_model(self, node_id, model, options=None):
        """Reserve this PC for an asynchronous, exclusive model selection."""
        model = self.resolve_model(node_id, model)
        self.validate_model(model)
        if options is not None and (not isinstance(options, dict) or len(options) > 64):
            raise self.Error("모델 생성 설정이 올바르지 않습니다.")
        self.get(node_id)
        if is_api_model(model):
            self.validate_api_route(node_id, model)
            return {"accepted": True, "operation": None, "model": model, "ready": True}
        guard = self.node_lock(node_id)
        if not guard.acquire(blocking=False):
            raise self.Error("이 PC가 응답을 생성 중입니다. 응답이 끝난 뒤 모델을 선택해 주세요.", 409)
        try:
            if self.selection_status(node_id).get("operation"):
                raise self.Error("이 PC의 모델 전환이 진행 중입니다.", 409)
            job = {"model": model, "operation": "switch", "ready": False, "error": "", "done": threading.Event(), "options": options}
            with self._locks_guard:
                self._selections[node_id] = job
            threading.Thread(target=self._select, args=(node_id, job), daemon=True).start()
            return {"accepted": True, "operation": "switch", "model": model, "ready": False}
        finally:
            guard.release()

    def selection_status(self, node_id):
        self.get(node_id)
        with self._locks_guard:
            job = self._selections.get(node_id)
            return {k: v for k, v in job.items() if k != "done"} if job else {
                "model": "", "operation": None, "ready": False, "error": ""}

    def _select(self, node_id, job):
        with self.node_lock(node_id):
            try:
                def progress(state):
                    with self._locks_guard:
                        job["progress"] = dict(state)
                self.ensure_model(node_id, job["model"], progress=progress, options=job.get("options"))
                job["ready"] = True
            except Exception as exc:
                job["error"] = str(exc)
            finally:
                job["operation"] = None
                job["done"].set()

    def validate_model(self, model):
        if not isinstance(model, str) or not model.strip() or len(model) > 300 or model in ("illama/", "llama/"):
            raise self.Error("설치된 모델을 선택해 주세요.")

    def resolve_model(self, node_id, model):
        if node_id == "local" and self.llama_runtime and hasattr(self.llama_runtime, "resolve_model"):
            return self.llama_runtime.resolve_model(model)
        return model

    @staticmethod
    def ollama_name(model):
        return model if ":" in model.rsplit("/", 1)[-1] else model + ":latest"

    @staticmethod
    def report(progress, phase, **details):
        if progress:
            progress({"phase": phase, **details})

    def wait_runtime(self, node_id, engine, deadline, progress=None, runtime_model=None):
        while True:
            state = self._control(node_id, engine)
            operation = state.get("operation")
            if operation:
                phase = {"unload": "unloading", "stop": "unloading", "load": "loading",
                         "start": "loading", "switch": "switching"}.get(operation, "preparing")
                self.report(progress, phase, engine=engine,
                            runtime_model=runtime_model if runtime_model is not None else state.get("model", ""))
            if not state.get("operation"):
                if not state.get("managed") or state.get("online") is None:
                    raise self.Error(state.get("error") or "모델 상태를 확인할 수 없습니다. 앱 또는 작업기를 갱신해 주세요.")
                return state
            if time.monotonic() >= deadline:
                raise self.Error("모델 전환 대기 시간이 초과되었습니다. 연결된 PC에서 상태를 확인해 주세요.")
            time.sleep(.2)

    def change_runtime(self, node_id, engine, action, selection, deadline, progress=None, runtime_model=None, options=None):
        phase = "switching" if action == "switch" else "unloading" if action in ("unload", "stop") else "loading"
        runtime_model = selection if runtime_model is None else runtime_model
        self.report(progress, phase, engine=engine, runtime_model=runtime_model)
        self._control(node_id, engine, action, selection, options) if options is not None else self._control(node_id, engine, action, selection)
        state = self.wait_runtime(node_id, engine, deadline, progress, runtime_model)
        if state.get("error"):
            raise self.Error(state["error"])
        return state

    def ensure_model(self, node_id, model, progress=None, options=None):
        started = time.monotonic()
        last = None
        def record(state, emit=True):
            nonlocal last
            key = (state.get("phase"), state.get("engine"), state.get("runtime_model"))
            if key != last or state.get("error"):
                last = key
                directory = getattr(self.runtime, "data_dir", None)
                if directory:
                    try:
                        from datetime import datetime, timezone
                        from runtime_process import rotate_log
                        path = Path(directory).parent / "runtime-transitions.jsonl"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        rotate_log(path)
                        with path.open("a", encoding="utf-8") as log:
                            log.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(), "node": node_id,
                                "model": model, "elapsed_seconds": round(time.monotonic() - started, 3), **state}, ensure_ascii=False) + "\n")
                    except OSError:
                        pass
            if emit:
                self.report(progress, **state)
        try:
            result = self._ensure_model(node_id, model, record, options)
            record({"phase": "prepared", "reused": result.get("reused", False)}, emit=False)
            return result
        except Exception as exc:
            record({"phase": "error", "error": str(exc)})
            raise

    def _ensure_model(self, node_id, model, progress=None, options=None):
        """Called under the PC reservation, held through the following inference."""
        model = self.resolve_model(node_id, model)
        self.validate_model(model)
        if is_api_model(model):
            self.validate_api_route(node_id, model)
            return {"reused": False}
        is_llama_local = model.startswith("llama/")
        if is_llama_local and (node_id != "local" or not self.llama_runtime):
            raise self.Error("illama 모델은 현재 이 PC에서만 실행할 수 있습니다.")
        self.report(progress, "preparing")
        deadline = time.monotonic() + 1100
        states = {engine: self.wait_runtime(node_id, engine, deadline, progress) for engine in ("illama", "ollama")}
        illama, ollama = states["illama"], states["ollama"]
        llama_local = self.wait_runtime(node_id, "llama", deadline, progress) if node_id == "local" and self.llama_runtime else None
        if is_llama_local:
            expected = model.removeprefix("llama/")
            profile = next((p for p in llama_local.get("profiles", []) if p["model"] == expected), None)
            if not profile:
                raise self.Error("설치된 illama 모델을 선택해 주세요.")
            self.llama_runtime.prepare(profile["id"])
            reused = bool(llama_local.get("loaded") and llama_local.get("model") == expected)
            if illama.get("loaded"):
                state = self.change_runtime(node_id, "illama", "unload", "", deadline, progress, illama.get("model", ""))
                if state.get("loaded"):
                    raise self.Error("기존 Illama 모델 해제를 확인하지 못했습니다.")
            for loaded in ollama.get("loaded_models", []):
                state = self.change_runtime(node_id, "ollama", "unload", loaded, deadline, progress)
                if loaded in state.get("loaded_models", []):
                    raise self.Error("기존 Ollama 모델 해제를 확인하지 못했습니다.")
            if not reused:
                llama_local = self.change_runtime(node_id, "llama", "switch" if llama_local.get("loaded") else "load",
                                             profile["id"], deadline, progress, expected)
            if not llama_local.get("loaded") or llama_local.get("model") != expected:
                raise self.Error("선택한 illama 모델의 로드를 확인하지 못했습니다.")
            return {"reused": reused}
        is_illama = model.startswith("illama/")
        expected = model.removeprefix("illama/") if is_illama else self.ollama_name(model)
        profile = None
        # Validate the destination before evicting the model currently in use.
        if is_illama:
            if not (illama.get("online") and illama.get("model") == expected):
                profiles = [p for p in illama.get("profiles", []) if p.get("model") == expected]
                if not profiles or "switch" not in illama.get("actions", []):
                    raise self.Error("등록된 Illama 모델과 전환 기능을 확인해 주세요. 앱 또는 작업기 갱신이 필요할 수 있습니다.")
                profile = next((p for p in profiles if p["id"] == illama.get("profile")), profiles[0])
                if node_id == "local":
                    self.runtime.prepare(profile["id"])
        else:
            if not ollama.get("online"):
                ollama = self.change_runtime(node_id, "ollama", "start", "", deadline, progress)
            if not ollama.get("online") or expected not in {self.ollama_name(m) for m in ollama.get("models", [])}:
                raise self.Error("이 PC에 설치된 Ollama 모델을 선택해 주세요.")
            if node_id == "local" and hasattr(self.ollama_runtime, "validate_load"):
                self.ollama_runtime.validate_load(expected)

        if llama_local and llama_local.get("loaded"):
            state = self.change_runtime(node_id, "llama", "unload", "", deadline, progress, llama_local.get("model", ""))
            if state.get("loaded") or state.get("online") is not False:
                raise self.Error("기존 illama 모델 해제를 확인하지 못했습니다.")

        # The current PC reservation already verified residency. Reuse it without
        # issuing another load or repeating preparation for the same model.
        loaded_ollama = {self.ollama_name(m) for m in ollama.get("loaded_models", [])}
        if ((is_illama and illama.get("online") and illama.get("loaded")
             and illama.get("model") == expected and not loaded_ollama)
                or (not is_illama and loaded_ollama == {expected} and not illama.get("loaded")
                    and (options is None or ollama.get("prepared_options", {}).get(expected) == residency_options(options)))):
            return {"reused": True}

        if not is_illama and illama.get("online") and illama.get("loaded"):
            illama = self.change_runtime(node_id, "illama", "unload", "", deadline, progress, illama.get("model", ""))
            if illama.get("loaded"):
                raise self.Error("기존 Illama 모델 해제를 확인하지 못하여 다음 모델을 로드하지 않았습니다.")
        for loaded in ollama.get("loaded_models", []):
            if is_illama or self.ollama_name(loaded) != expected:
                after = self.change_runtime(node_id, "ollama", "unload", loaded, deadline, progress)
                if self.ollama_name(loaded) in {self.ollama_name(m) for m in after.get("loaded_models", [])}:
                    raise self.Error("기존 Ollama 모델 해제를 확인하지 못하여 다음 모델을 로드하지 않았습니다.")
        if is_illama:
            if profile:
                illama = self.change_runtime(node_id, "illama", "switch", profile["id"], deadline, progress, expected)
            elif not illama.get("loaded"):
                illama = self.change_runtime(node_id, "illama", "load", "", deadline, progress, expected)
            if not (illama.get("online") and illama.get("loaded") and illama.get("model") == expected):
                raise self.Error("선택한 Illama 모델의 로드 완료를 확인하지 못했습니다.")
        else:
            ollama = self.wait_runtime(node_id, "ollama", deadline, progress)
            if (expected not in {self.ollama_name(m) for m in ollama.get("loaded_models", [])}
                    or (options is not None and ollama.get("prepared_options", {}).get(expected) != residency_options(options))):
                ollama = self.change_runtime(node_id, "ollama", "load", expected, deadline, progress, options=options)
            if not ollama.get("online") or expected not in {self.ollama_name(m) for m in ollama.get("loaded_models", [])}:
                raise self.Error("선택한 Ollama 모델의 로드 완료를 확인하지 못했습니다.")
        return {"reused": False}

    def validate_api_route(self, node_id, model):
        if node_id != "local":
            raise self.Error("API 모델은 ‘이 PC’를 선택해 사용하십시오. 연결 키는 중앙 앱에 저장됩니다.")
        if getattr(self, "api_providers", None):
            self.api_providers.route(model)

    def call(self, node_id, payload, timeout=180, progress=None):
        payload = {**payload, "model": self.resolve_model(node_id, payload.get("model", ""))}
        if is_api_model(payload.get("model")):
            self.validate_api_route(node_id, payload["model"])
            self.report(progress, "inferencing", model_reused=False)
            return self.provider("/api/chat", payload=payload, timeout=timeout)
        # The reservation covers both switching and inference. Another character
        # sharing this PC cannot change the model between verification and use.
        self.report(progress, "waiting")
        while True:
            with self._locks_guard:
                job = self._selections.get(node_id)
            if job and not job["done"].is_set():
                if not job["done"].wait(1100):
                    raise self.Error("모델 전환 대기 시간이 초과되었습니다.")
            with self.node_lock(node_id):
                if self.selection_status(node_id).get("operation"):
                    continue
                return self._call(node_id, payload, timeout, progress)

    def _call(self, node_id, payload, timeout, progress=None):
        node = self.get(node_id)
        prepared = self.ensure_model(node_id, payload["model"], progress, payload.get("options"))
        if not payload["model"].startswith(("illama/", "llama/")):
            payload = {**payload, "keep_alive": -1}
        self.report(progress, "inferencing", model_reused=bool(prepared and prepared.get("reused")))
        if node_id == "local":
            return self.provider("/api/chat", payload=payload, timeout=timeout)
        if payload["model"].startswith("illama/"):
            result = self.worker_request(node, "/v1/chat/completions", openai_payload(payload), timeout)
            choices = result.get("choices") or []
            if not choices or not isinstance(choices[0].get("message"), dict):
                raise self.Error("원격 Illama가 응답 본문을 반환하지 않았습니다.")
            message = choices[0]["message"]
            # Same shape as the local Illama transport.
            return {"message": {"role": "assistant", "content": message.get("content") or "",
                                "thinking": message.get("reasoning_content") or ""},
                    "model": payload["model"], "done": True, "backend": "illama", **openai_metrics(result)}
        return self.worker_request(node, "/ollama/api/chat", payload, timeout)

    def runtime_busy(self):
        with self._locks_guard:
            selecting = any(job["operation"] for job in self._selections.values())
        return selecting or any(r and r.operation for r in (self.runtime, self.ollama_runtime, self.llama_runtime))

    def illama(self, node_id, action="status", profile=""):
        return self.control(node_id, "illama", action, profile)

    def control(self, node_id, engine, action="status", selection=""):
        guard = self.node_lock(node_id)
        if action == "status":
            state = self._control(node_id, engine, action, selection)
            job = self.selection_status(node_id)
            if job.get("operation"):
                state = {**state, "operation": "switch", "target_model": job["model"]}
            return state
        if not guard.acquire(blocking=False):
            raise self.Error("이 PC가 응답을 생성 중입니다. 응답이 끝난 뒤 다시 시도해 주세요.", 409)
        try:
            if self.selection_status(node_id).get("operation"):
                raise self.Error("이 PC의 모델 전환이 진행 중입니다.", 409)
            if engine == "llama" and action in ("start", "load", "switch"):
                if node_id != "local" or not self.llama_runtime:
                    raise self.Error("illama 실행 제어는 이 PC에서만 지원합니다.")
                profile, _ = self.llama_runtime.prepare(selection)
                return self.select_model(node_id, "llama/" + profile["model"])
            return self._control(node_id, engine, action, selection)
        finally:
            guard.release()

    def _control(self, node_id, engine, action="status", selection="", options=None):
        if engine not in ("illama", "ollama", "llama") or action not in ("status", "start", "stop", "load", "unload", "switch") or (action == "switch" and engine == "ollama"):
            raise self.Error("지원하지 않는 실행 제어 요청입니다.")
        node = self.get(node_id)
        if node_id == "local":
            runtime = {"illama": self.runtime, "ollama": self.ollama_runtime, "llama": self.llama_runtime}[engine]
            if not runtime:
                raise self.Error("이 서버에는 해당 실행 관리자가 없습니다.")
            try:
                if action != "status" and any(r and r.operation for r in (self.runtime, self.ollama_runtime, self.llama_runtime)):
                    raise ValueError("실행 작업이 끝난 뒤 다시 시도하십시오.")
                if action == "status":
                    return runtime.status()
                return runtime.request(action, selection, options=options) if engine == "ollama" and options is not None else runtime.request(action, selection)
            except ValueError as exc:
                raise self.Error(str(exc)) from exc
        if engine == "llama":
            raise self.Error("illama 실행 제어는 이 PC에서만 지원합니다.")
        try:
            return self.worker_request(node, "/runtime/" + engine + ("" if action == "status" else "/" + action),
                                       None if action == "status" else {"profile" if engine == "illama" else "model": selection,
                                           **({"options": options} if engine == "ollama" and options is not None else {})}, timeout=12 if action == "status" else 5)
        except RuntimeError as exc:
            if action == "status" and "404" in str(exc):
                if engine == "ollama":
                    return {"managed": False, "online": None, "operation": None,
                            "error": "이 작업기는 Ollama 실행 제어를 지원하지 않습니다. 1.9.0 이상 작업기로 갱신하십시오."}
                try:
                    h = self.worker_request(node, "/health", timeout=5)
                    return {"managed": False, "online": True, "loaded": h.get("loaded", False),
                            "model": h.get("model", ""), "profiles": [], "operation": None,
                            "error": "이 작업기는 실행 제어를 지원하지 않습니다. 1.9.0 이상 escape_worker.py 작업기로 연결하십시오."}
                except Exception:
                    return {"managed": False, "online": False, "profiles": [], "operation": None,
                            "error": "Illama 실행 제어를 지원하는 escape_worker.py 작업기를 사용해 주세요."}
            raise
