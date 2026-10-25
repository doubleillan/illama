"""Local kllama.cpp lifecycle and chat adapter, independent of app/store/UI code.

The installed Raon GGUFs are local profiles, never API-provider credentials.
Transport stays on loopback. Reuse this module plus runtime_process/runtime_metrics
in another application; that application must reserve its GPU through inference.
"""
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import urllib.error
import urllib.request

from runtime_metrics import openai_metrics
from runtime_process import external_target, listening, local_url, rotate_log, terminate_server, reject_closed_local_port

PREFIX = "kllama/"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("로컬 모델 서버의 리다이렉트를 허용하지 않습니다.")


class KllamaRuntime:
    def __init__(self, data_dir, root=None, base_url=None):
        self.root = Path(root or os.environ.get("KLLAMA_HOME") or Path(__file__).resolve().parents[2] / "kllama.cpp").resolve()
        self.data_dir = Path(data_dir) / "kllama-runtime"
        port = 8032
        try:
            registered = json.loads((self.root / "raon-server.json").read_text(encoding="utf-8-sig"))
            if type(registered.get("port")) is int and 1 <= registered["port"] <= 65535:
                port = registered["port"]
        except (OSError, ValueError):
            pass
        self.base = (base_url or os.environ.get("KLLAMA_BASE_URL") or f"http://127.0.0.1:{port}").rstrip("/").removesuffix("/v1")
        local_url(self.base)
        self.executable = self.root / "build-cuda/bin/llama-server.exe"
        self.process = None
        self.operation = None
        self.error = ""
        self.lock = threading.RLock()

    def profiles(self):
        model = self.root / "models/raon/raon-1-mini-preview-Q4_K_M.gguf"
        draft = self.root / "models/raon/dflash-raon-1-mini-preview-Q8_0.gguf"
        if not self.executable.is_file() or not model.is_file():
            return []
        common = {"context": 262144, "kv": "q8_0", "model_path": str(model),
                  "thinking": True, "thinking_effort": False}
        rows = [{**common, "id": "base", "model": "raon-1-mini-q4", "draft_path": ""}]
        if draft.is_file():
            rows.append({**common, "id": "dflash", "model": "raon-1-mini-q4-dflash", "draft_path": str(draft)})
        return rows

    def resolve_model(self, model):
        """Keep saved/stale Raon Ollama aliases on their installed native route."""
        if isinstance(model, str):
            alias = model.removesuffix(":latest")
            if alias in {p["model"] for p in self.profiles()}:
                return PREFIX + alias
        return model

    def json(self, path, payload=None, timeout=3):
        local_url(self.base)
        reject_closed_local_port(self.base)
        request = urllib.request.Request(self.base + path,
            data=None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        try:
            with opener.open(request, timeout=timeout) as response:
                body = response.read(16 * 1024 * 1024 + 1)
                if len(body) > 16 * 1024 * 1024:
                    raise ValueError("kllama.cpp 응답이 너무 큽니다.")
                return json.loads(body)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"kllama.cpp HTTP {exc.code}. 로그: {self.data_dir / 'server.log'}") from exc

    def status(self):
        profiles = self.profiles()
        result = {"managed": True, "configured": bool(profiles), "profiles": profiles,
                  "base_url": self.base, "root": str(self.root), "operation": self.operation,
                  "error": self.error, "actions": ["start", "stop", "load", "unload", "switch"],
                  "log": str(self.data_dir / "server.log"), "model": "", "profile": "",
                  "loaded": False, "loaded_models": [], "models": [p["model"] for p in profiles]}
        try:
            if self.json("/health").get("status") != "ok":
                raise ValueError("kllama.cpp가 아직 준비되지 않았습니다.")
            models = self.json("/v1/models").get("data", [])
            if len(models) != 1 or models[0].get("id") not in result["models"]:
                raise ValueError("해당 포트의 모델이 등록된 kllama.cpp 모델과 다릅니다.")
            model = models[0]["id"]
            profile = next(p for p in profiles if p["model"] == model)
            result.update(online=True, loaded=True, model=model, profile=profile["id"],
                          loaded_models=[model], max_context=(models[0].get("meta") or {}).get("n_ctx", profile["context"]))
        except Exception as exc:
            try:
                online = None if listening(self.base) else False
            except ValueError:
                online = None
            result["online"] = online
            if online is None and not self.operation:
                result["error"] = "kllama.cpp 상태 확인 실패: " + str(exc)
        return result

    def prepare(self, profile):
        local_url(self.base)
        row = next((p for p in self.profiles() if p["id"] == profile), None)
        if row is None:
            raise ValueError("설치된 kllama.cpp 모델을 선택해 주세요.")
        url = local_url(self.base)
        args = [str(self.executable), "--model", row["model_path"], "--host", url.hostname,
                "--port", str(url.port or 80), "--alias", row["model"], "--ctx-size", str(row["context"]),
                "--parallel", "1", "--batch-size", "512", "--ubatch-size", "512",
                "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--flash-attn", "on",
                "--gpu-layers", "999", "--fit", "off", "--n-predict", "32768",
                "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0",
                "--repeat-penalty", "1.0", "--frequency-penalty", "0.0", "--presence-penalty", "1.5",
                "--reasoning", "on", "--log-verbosity", "3"]
        if row["draft_path"]:
            args += ["--model-draft", row["draft_path"], "--spec-type", "draft-dflash",
                     "--spec-draft-n-max", "7", "--spec-draft-sampling", "probabilistic",
                     "--cache-type-k-draft", "q8_0", "--cache-type-v-draft", "q8_0"]
        return row, args

    def request(self, action, profile=""):
        if action not in ("start", "stop", "load", "unload", "switch"):
            raise ValueError("지원하지 않는 kllama.cpp 실행 명령입니다.")
        with self.lock:
            if self.operation:
                raise ValueError("kllama.cpp 실행 작업이 진행 중입니다.")
            prepared = self.prepare(profile) if action in ("start", "load", "switch") else None
            self.operation, self.error = action, ""
            threading.Thread(target=self.perform, args=(action, prepared), daemon=True).start()
        return {"accepted": True, "operation": action}

    def perform(self, action, prepared):
        try:
            if action in ("stop", "unload"):
                self.stop()
            else:
                self.start(prepared)
        except Exception as exc:
            self.error = str(exc)
        finally:
            with self.lock:
                self.operation = None

    def stop(self):
        state = self.status()
        if state["online"] is False:
            return
        if not state["online"]:
            raise ValueError(state["error"] or "kllama.cpp 서버를 확인하지 못하여 종료하지 않았습니다.")
        slots = self.json("/slots")
        if not isinstance(slots, list) or not slots or any(s.get("is_processing") is not False for s in slots):
            raise ValueError("kllama.cpp가 추론 중이거나 작업 상태를 확인하지 못했습니다. 추론 후 다시 시도하십시오.")
        profile, _ = self.prepare(state["profile"])
        target = None
        if self.process is None or self.process.poll() is not None:
            target = external_target(self.base, self.executable, required_args={
                "--model": profile["model_path"], "--port": str(local_url(self.base).port or 80), "--alias": profile["model"]})
        terminate_server(self.process, self.base, self.executable, target=target)
        self.process = None

    def start(self, prepared):
        profile, args = prepared
        state = self.status()
        if state["online"] and state["model"] == profile["model"]:
            return  # Preserve model residency and KV cache across callers/turns.
        if state["online"] is not False:
            self.stop()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        temp = (self.data_dir / "temp").resolve()
        temp.mkdir(exist_ok=True)
        cuda = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin"
        env = {**os.environ, "TEMP": str(temp), "TMP": str(temp),
               "PATH": os.pathsep.join([str(cuda), str(cuda / "x64"), os.environ.get("PATH", "")])}
        rotate_log(self.data_dir / "server.log")
        with (self.data_dir / "server.log").open("ab") as log:
            self.process = subprocess.Popen(args, cwd=str(self.root), env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise ValueError(f"kllama.cpp 종료 코드 {self.process.returncode}. 로그: {self.data_dir / 'server.log'}")
            current = self.status()
            if current["online"] and current["model"] == profile["model"]:
                return
            time.sleep(.5)
        raise ValueError("kllama.cpp 로드 확인 시간이 초과되었습니다. 상태와 로그를 확인하십시오.")

    def chat_request(self, payload):
        model = payload.get("model", "")
        if not model.startswith(PREFIX) or model[len(PREFIX):] not in {p["model"] for p in self.profiles()}:
            raise ValueError("설치된 kllama.cpp 모델을 선택해 주세요.")
        messages = payload.get("messages", [])
        if any(m.get("images") for m in messages):
            raise ValueError("현재 kllama.cpp Raon 모델은 이미지 입력을 지원하지 않습니다.")
        options = payload.get("options") or {}
        request = {"model": model[len(PREFIX):],
                   "messages": [{k: v for k, v in m.items() if k in ("role", "content", "name", "tool_calls", "tool_call_id")} for m in messages],
                   "stream": False, "max_tokens": options.get("num_predict", 4096), "cache_prompt": True,
                   "chat_template_kwargs": {}}
        think = payload.get("think")
        if think is not None:
            request["chat_template_kwargs"]["enable_thinking"] = think is not False and think != "none"
            if isinstance(think, str) and think != "none":
                request["chat_template_kwargs"]["reasoning_effort"] = think
        for key in ("temperature", "top_p", "top_k", "min_p", "seed", "presence_penalty", "frequency_penalty", "repeat_penalty", "repeat_last_n"):
            if key in options:
                request[key] = options[key]
        if isinstance(payload.get("format"), dict):
            request["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "chat_response", "schema": payload["format"], "strict": True}}
        elif payload.get("format") == "json":
            request["response_format"] = {"type": "json_object"}
        return request

    def chat(self, payload, timeout=600):
        request = self.chat_request(payload)
        model = payload["model"]
        result = self.json("/v1/chat/completions", request, timeout)
        choices = result.get("choices") or []
        if not choices or not isinstance(choices[0].get("message"), dict):
            raise ValueError("kllama.cpp가 올바른 채팅 응답을 반환하지 않았습니다.")
        message = choices[0]["message"]
        return {"model": model, "backend": "kllama", "done": True, "done_reason": choices[0].get("finish_reason"),
                "message": {"role": "assistant", "content": message.get("content") or "",
                            "thinking": message.get("reasoning_content") or ""}, **openai_metrics(result)}

    def stream(self, payload, timeout=600):
        """Yield real token deltas and close the upstream socket on cancellation."""
        local_url(self.base)
        wire = {**self.chat_request(payload), "stream": True, "stream_options": {"include_usage": True}}
        request = urllib.request.Request(self.base + "/v1/chat/completions",
            data=json.dumps(wire, ensure_ascii=False).encode("utf-8"), headers={"Content-Type": "application/json"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        metadata, lines, finished = {}, [], False
        with opener.open(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode("utf-8").rstrip("\r\n")
                if line.startswith("data:"):
                    lines.append(line[5:].lstrip())
                elif line.startswith(":"):
                    yield {"message": {}, "done": False}
                elif not line and lines:
                    event, lines = "\n".join(lines), []
                    if event == "[DONE]":
                        if not finished:
                            raise RuntimeError("kllama.cpp 스트림이 완료 정보 없이 종료되었습니다.")
                        yield {"message": {}, "done": True, "backend": "kllama", **metadata}
                        return
                    chunk = json.loads(event)
                    if chunk.get("error"):
                        raise RuntimeError("kllama.cpp 응답 생성 오류가 발생했습니다.")
                    metadata.update(openai_metrics(chunk))
                    choices = chunk.get("choices") or []
                    choice = choices[0] if choices else {}
                    delta = choice.get("delta") or {}
                    if choice.get("finish_reason") is not None:
                        finished = True
                        metadata["done_reason"] = choice["finish_reason"]
                    yield {"message": {"content": delta.get("content") or "",
                                       "thinking": delta.get("reasoning_content") or ""},
                           "done": False, **metadata}
        raise RuntimeError("kllama.cpp 응답 스트림이 완료되기 전에 연결이 종료되었습니다.")


class LocalKllamaProvider:
    """Add local discovery/transport to an existing Ollama-shaped provider."""
    def __init__(self, runtime, fallback):
        self.runtime, self.fallback = runtime, fallback

    def __call__(self, path, payload=None, timeout=600, **kwargs):
        if path == "/api/chat" and payload:
            payload = {**payload, "model": self.runtime.resolve_model(payload.get("model", ""))}
        if path == "/api/chat" and payload and str(payload.get("model", "")).startswith(PREFIX):
            return self.runtime.chat(payload, timeout)
        if path not in ("/api/tags", "/api/ps") or payload is not None:
            return self.fallback(path, payload=payload, timeout=timeout, **kwargs)
        state = self.runtime.status()
        try:
            result = self.fallback(path, timeout=timeout, **kwargs)
        except (OSError, ValueError, RuntimeError):
            if not state["profiles"]:
                raise
            result = {"models": [], "backends": {}}
        rows = list(result.get("models", []))
        # The separately registered Ollama Raon aliases cannot load raon1 on this
        # install. Prefer their verified native kllama profiles in the picker.
        aliases = {p["model"] for p in state["profiles"]}
        if path == "/api/tags":
            rows = [r for r in rows if not (r.get("backend") == "ollama" and r.get("name", "").removesuffix(":latest") in aliases)]
        for profile in state["profiles"]:
            if path == "/api/tags" or (state["loaded"] and state["model"] == profile["model"]):
                rows.append({"name": PREFIX + profile["model"], "model": PREFIX + profile["model"],
                             "backend": "kllama", "context_length": state.get("max_context", profile["context"])})
        return {**result, "models": rows, "backends": {**result.get("backends", {}),
                "kllama": {"available": bool(state["online"]), "installed": bool(state["profiles"]), "url": self.runtime.base}}}
