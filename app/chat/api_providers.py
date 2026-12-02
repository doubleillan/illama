"""Server-side API profiles and Ollama-shaped chat transport (stdlib only).

Mirrors Local Historia's provider types, base URLs, ENV references and masked keys.
Profiles belong to each app; neither chat exports nor browser storage contain keys.
"""
import base64
import copy
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from api_catalog import CATALOG, LEGACY_PROFILES, PRESETS, public_catalog
from runtime_metrics import openai_metrics

MASK = "********"
PREFIX = "api/"
OPTION_VALUES = {
    "jsonMode": ("schema", "object", "prompt"),
    "reasoningEffort": ("default", "none", "minimal", "low", "medium", "high", "xhigh", "max"),
    "thinking": ("default", "enabled", "disabled"),
    "streamUsage": ("default", "on", "off"),
    "temperatureMode": ("default", "omit"),
}


def validate_options(options):
    if not isinstance(options, dict) or set(options) - (set(OPTION_VALUES) | {"maxOutputTokens"}):
        raise ProviderError("모델별 설정에는 JSON·생각·사용량·temperature·출력 한도 설정만 사용할 수 있습니다.")
    for key, value in options.items():
        if key == "maxOutputTokens":
            if type(value) is not int or not 1 <= value <= 10000000:
                raise ProviderError("maxOutputTokens는 1 이상의 정수여야 합니다.")
        elif value not in OPTION_VALUES[key]:
            raise ProviderError(f"{key} 설정값이 올바르지 않습니다.")
    return options


def protocol_for(row):
    return row.get("protocol") or PRESETS[row["type"]]["protocol"]


def effective_options(row, model):
    spec = PRESETS[row["type"]]
    values = {"jsonMode": spec["jsonMode"], "reasoningEffort": "default", "thinking": "default",
              "streamUsage": "default", "temperatureMode": "default"}
    values.update({key: row[key] for key in values if key in row})
    values.update(row.get("modelOptions", {}).get(model, {}))
    return values


class ProviderError(ValueError):
    pass


def is_api_model(model):
    return isinstance(model, str) and model.startswith(PREFIX)


ENV_REFERENCE = re.compile(r"\$\{ENV:([A-Za-z_][A-Za-z0-9_]*)\}")
# Extra hosts the PC owner trusts with ${ENV:...} keys (comma-separated host names).
ENV_HOSTS_VARIABLE = "CHARACTER_CHAT_ENV_KEY_HOSTS"


def resolve_secret(value):
    match = ENV_REFERENCE.fullmatch(value or "")
    return os.environ.get(match[1], "").strip() if match else (value or "").strip()


def _preset_host_pattern(base):
    """Official preset host; {placeholders} match one DNS label fragment."""
    scheme, _, rest = base.partition("://")
    host = rest.split("/", 1)[0].lower()
    pattern = "[a-z0-9-]+".join(re.escape(part) for part in re.split(r"\{[a-z_]+\}", host))
    return scheme.lower(), re.compile(pattern + r"\Z")


def env_reference_allowed(value, kind, base):
    """An ${ENV:...} key is resolved only for its preset variable at the preset's official host.

    Otherwise anyone able to save a profile could send any server environment
    variable to an address of their choice through model discovery or chat.
    """
    match = ENV_REFERENCE.fullmatch(value or "")
    if not match:
        return True
    target = urllib.parse.urlsplit(base)
    host = (target.hostname or "").lower()
    extra = {h.strip().lower() for h in os.environ.get(ENV_HOSTS_VARIABLE, "").split(",") if h.strip()}
    if host and host in extra:
        return True
    spec = PRESETS.get(kind)
    if not spec or not spec["env"] or match[1] != spec["env"]:
        return False
    scheme, pattern = _preset_host_pattern(spec["baseUrl"])
    return target.scheme == scheme and target.port in (None, 443 if scheme == "https" else 80) and bool(pattern.match(host))


def check_env_reference(value, kind, base):
    if not env_reference_allowed(value, kind, base):
        spec = PRESETS.get(kind) or {}
        expected = "${ENV:" + spec["env"] + "}" if spec.get("env") else "직접 입력한 키"
        raise ProviderError(f"환경변수 키 참조는 공식 API 주소에서 {expected}만 사용할 수 있습니다. "
                            f"다른 주소에는 키를 직접 입력하거나, 서버 PC의 {ENV_HOSTS_VARIABLE} 환경변수에 허용할 호스트를 지정하십시오.")


def clean_url(value, kind):
    value = str(value).strip().rstrip("/")
    parsed = urllib.parse.urlsplit(value)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ProviderError("API 주소는 인증 정보·쿼리 없는 http(s) 주소여야 합니다.")
    try:
        parsed.port
    except ValueError as exc:
        raise ProviderError("API 포트가 올바르지 않습니다.") from exc
    if not parsed.path or parsed.path == "/":
        if kind in ("openai", "openai-compatible"):
            value += "/v1"
        elif kind == "gemini":
            value += "/v1beta"
    return value


def destination(url):
    p = urllib.parse.urlsplit(url)
    return (p.scheme.lower(), (p.hostname or "").lower(), p.port or (443 if p.scheme == "https" else 80), p.path.rstrip("/"))


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ProviderError("API 주소가 리다이렉트되었습니다. 최종 API 주소를 직접 입력하십시오.")


def safe_error(error, secret=""):
    text = str(error)
    if secret:
        for value in (secret, urllib.parse.quote(secret, safe="")):
            text = text.replace(value, "[숨김]")
    text = re.sub(r"(?i)(bearer\s+|[?&]key=)[^\s\"'&]+", r"\1[숨김]", text)
    return text[:800]


def open_request(url, headers, body=None, timeout=600):
    request = urllib.request.Request(url, data=None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                     headers={"Content-Type": "application/json", **headers})
    secret = headers.get("Authorization", "").removeprefix("Bearer ") or headers.get("x-api-key", "") or headers.get("x-goog-api-key", "")
    try:
        return urllib.request.build_opener(NoRedirect()).open(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        with exc:
            detail = exc.read(8192).decode("utf-8", "replace")
        try:
            detail = json.loads(detail).get("error", detail)
            if isinstance(detail, dict):
                detail = detail.get("message", "API 요청 실패")
        except (ValueError, AttributeError):
            detail = "API 요청 실패"
        raise ProviderError(f"API HTTP {exc.code}: {safe_error(detail, secret)}") from None
    except (OSError, ValueError) as exc:
        raise ProviderError("API 연결 실패: " + safe_error(exc, secret)) from None


def request_json(url, headers, body=None, timeout=600, allow_list=False):
    with open_request(url, headers, body, timeout) as response:
        try:
            result = json.load(response)
        except (ValueError, UnicodeDecodeError):
            raise ProviderError("API가 JSON 응답을 반환하지 않았습니다.") from None
    if allow_list and isinstance(result, list):
        result = {"data": result}
    if not isinstance(result, dict):
        raise ProviderError("API 응답 형식이 올바르지 않습니다.")
    return result


def sse_events(response):
    lines = []
    for raw in response:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if lines:
                yield "\n".join(lines)
                lines = []
        elif line.startswith(":"):
            yield None
        elif line.startswith("data:"):
            lines.append(line[5:].lstrip(" "))
    if lines:
        yield "\n".join(lines)


def image_parts(message, kind):
    content = message.get("content")
    ordered = content if isinstance(content, list) else [
        {"type": "text", "text": str(content or "")},
        *({"type": "image_url", "image_url": {"url": data}} for data in message.get("images", [])),
    ]
    parts = []
    for part in ordered:
        if part["type"] == "text":
            parts.append({"text": part["text"]} if kind == "gemini" else part)
            continue
        encoded = part["image_url"]["url"]
        if encoded.startswith("data:"):
            header, encoded = encoded.split(",", 1)
            mime = header[5:].split(";")[0]
        else:
            try:
                magic = base64.b64decode(encoded[:32])
            except ValueError:
                raise ProviderError("이미지 데이터가 올바르지 않습니다.") from None
            mime = "image/jpeg" if magic.startswith(b"\xff\xd8") else "image/gif" if magic.startswith(b"GIF") else "image/webp" if magic.startswith(b"RIFF") else "image/png"
        if kind == "gemini":
            parts.append({"inlineData": {"mimeType": mime, "data": encoded}})
        elif kind == "anthropic":
            parts.append({"type": "image", "source": {"type": "base64", "media_type": mime, "data": encoded}})
        else:
            parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}})
    return parts


def usage_counts(data, kind):
    usage = data.get("usageMetadata" if kind == "gemini" else "usage") or {}
    pairs = (("promptTokenCount", "prompt_eval_count"), ("candidatesTokenCount", "eval_count")) if kind == "gemini" else (
        (("input_tokens", "prompt_eval_count"), ("output_tokens", "eval_count")) if kind in ("anthropic", "responses", "perplexity") else
        (("prompt_tokens", "prompt_eval_count"), ("completion_tokens", "eval_count")))
    result = {target: usage[source] for source, target in pairs if type(usage.get(source)) is int}
    if kind == "gemini" and "eval_count" in result:
        result["eval_count"] += int(usage.get("thoughtsTokenCount") or 0)
    if kind == 'gemini' and type(usage.get('totalTokenCount')) is int and usage['totalTokenCount'] >= 0:
        result['usage_total_tokens'] = usage['totalTokenCount']
    if kind == "anthropic" and "prompt_eval_count" in result:
        result["prompt_eval_count"] += int(usage.get("cache_read_input_tokens") or 0) + int(usage.get("cache_creation_input_tokens") or 0)
    if kind == 'gemini':
        cached = usage.get('cachedContentTokenCount')
    elif kind == 'anthropic':
        cached = usage.get('cache_read_input_tokens')
    else:
        cached = (usage.get('input_tokens_details' if kind in ('responses', 'perplexity') else 'prompt_tokens_details') or {}).get('cached_tokens')
    if type(cached) is int and cached >= 0:
        result['prompt_eval_cached_count'] = cached
    # Local OpenAI-compatible engines can also supply measured prompt/decode time.
    for key, value in openai_metrics(data).items():
        if key in ('prompt_eval_duration', 'eval_duration', 'eval_tokens_per_second', 'prompt_eval_tokens_per_second',
                   'load_duration', 'eval_count', 'prompt_eval_count', 'prompt_eval_cached_count',
                   'prompt_eval_processed_count', 'eval_timed_count', 'usage_total_tokens'):
            result[key] = value
    return result


class ProviderManager:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.RLock()

    def _read(self):
        if self.path.exists():
            return json.loads(self.path.read_text(encoding="utf-8-sig"))["providers"]
        return [{"id": kind, "type": kind, "name": name, "baseUrl": base,
                 "apiKey": "${ENV:" + env + "}" if env else "", "enabled": False,
                 "models": [], "manualModels": [], "jsonMode": "schema", "reasoningEffort": "default"}
                for kind in LEGACY_PROFILES for name, base, env in [CATALOG[kind]]]

    def _write(self, rows):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix="providers-", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump({"format": "chat-api-providers", "formatVersion": 1, "providers": rows}, file, ensure_ascii=False, indent=2)
            os.replace(temporary, self.path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def profiles(self):
        with self.lock:
            rows = copy.deepcopy(self._read())
        for row in rows:
            key = row.get("apiKey", "")
            row["hasApiKey"] = env_reference_allowed(key, row.get("type"), row.get("baseUrl", "")) and bool(resolve_secret(key))
            row["apiKey"] = key if key.startswith("${ENV:") else MASK if key else ""
        return rows

    def save(self, data):
        with self.lock:
            rows = self._read()
            identity = str(data.get("id", "")).strip()
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", identity):
                raise ProviderError("연결 ID는 영문·숫자·밑줄·하이픈 1~60자입니다.")
            old = next((p for p in rows if p["id"] == identity), {})
            kind = data.get("type", old.get("type", "openai-compatible"))
            if kind not in CATALOG:
                raise ProviderError("지원하지 않는 API 종류입니다.")
            spec = PRESETS[kind]
            settings = old if old.get("type") == kind else {}
            base = clean_url(data.get("baseUrl", old.get("baseUrl", CATALOG[kind][1])), kind)
            raw_key = str(data.get("apiKey", "")).strip()
            keep_key = not raw_key or raw_key == MASK
            key = old.get("apiKey", "") if keep_key else raw_key
            if data.get("clearApiKey"):
                key = ""
            if key and keep_key and old and (destination(base) != destination(old["baseUrl"]) or kind != old["type"]):
                raise ProviderError("API 주소·종류 변경 시 키를 다시 입력하거나 저장된 키 삭제를 선택하십시오.")
            if len(key) > 8192 or "\n" in key or "\r" in key:
                raise ProviderError("API 키 형식이 올바르지 않습니다.")
            check_env_reference(key, kind, base)
            manual = data.get("manualModels", old.get("manualModels", []))
            if isinstance(manual, str):
                manual = manual.splitlines()
            if not isinstance(manual, list) or len(manual) > 200 or any(not isinstance(m, str) or len(m) > 240 for m in manual):
                raise ProviderError("모델 ID를 한 줄에 하나씩 입력하십시오.")
            manual = list(dict.fromkeys(m.strip() for m in manual if m.strip()))
            opts = {key: data.get(key, settings.get(key, spec["jsonMode"] if key == "jsonMode" else "default")) for key in OPTION_VALUES}
            validate_options(opts)
            protocol = data.get("protocol", settings.get("protocol", spec["protocol"]))
            if protocol not in spec["protocols"]:
                raise ProviderError("이 업체에서 지원하는 요청 형식을 선택하십시오.")
            auth_mode = data.get("authMode", settings.get("authMode", "api-key"))
            if auth_mode not in ("api-key", "google-adc") or (auth_mode == "google-adc" and kind != "vertex"):
                raise ProviderError("인증 방식이 올바르지 않습니다.")
            overrides = data.get("modelOptions", settings.get("modelOptions", {}))
            if isinstance(overrides, str):
                try:
                    overrides = json.loads(overrides or "{}")
                except ValueError:
                    raise ProviderError("모델별 설정은 JSON 객체로 입력하십시오.") from None
            if not isinstance(overrides, dict) or len(overrides) > 200:
                raise ProviderError("모델별 설정은 모델 ID를 키로 하는 JSON 객체여야 합니다.")
            for model_id, values in overrides.items():
                if not isinstance(model_id, str) or not model_id.strip() or len(model_id) > 240:
                    raise ProviderError("모델별 설정의 모델 ID가 올바르지 않습니다.")
                validate_options(values)
            provider_order = data.get("providerOrder", settings.get("providerOrder", []))
            if isinstance(provider_order, str):
                provider_order = [part.strip() for part in provider_order.split(",") if part.strip()]
            if not isinstance(provider_order, list) or len(provider_order) > 30 or any(not isinstance(p, str) or len(p) > 120 for p in provider_order):
                raise ProviderError("실행 제공업체를 쉼표로 구분해 입력하십시오.")
            same_connection = old and base == old["baseUrl"] and kind == old["type"] and key == old.get("apiKey", "")
            row = {"id": identity, "type": kind, "name": str(data.get("name", old.get("name", identity))).strip()[:100] or identity,
                   "baseUrl": base, "apiKey": key, "enabled": data.get("enabled", old.get("enabled", False)) is True,
                   "models": old.get("models", []) if same_connection else [], "manualModels": manual,
                   "modelThinking": old.get("modelThinking", {}) if same_connection else {},
                   **opts, "protocol": protocol, "authMode": auth_mode, "modelOptions": overrides,
                   "providerOrder": provider_order, "webSearch": kind == "perplexity" and data.get("webSearch", settings.get("webSearch", False)) is True}
            self._write([p for p in rows if p["id"] != identity] + [row])
        return {"providers": self.profiles()}

    def profile(self, identity, require_enabled=True):
        with self.lock:
            row = next((p for p in self._read() if p["id"] == identity), None)
        if not row or (require_enabled and not row.get("enabled")):
            raise ProviderError("API 연결을 저장하고 ‘사용’을 켜십시오.")
        row = copy.deepcopy(row)
        row["baseUrl"] = clean_url(row["baseUrl"], row["type"])
        if re.search(r"[{}]", row["baseUrl"]):
            raise ProviderError("API 주소의 {resource}, {workspace}, {project}, {region}을 실제 값으로 바꾸십시오.")
        # Re-check at use: profiles saved by older versions were not restricted.
        check_env_reference(row.get("apiKey", ""), row["type"], row["baseUrl"])
        key = resolve_secret(row.get("apiKey", ""))
        if row.get("authMode") == "google-adc":
            key = self.google_token(row["baseUrl"])
        if row["type"] != "openai-compatible" and not key:
            raise ProviderError(f"{row['name']}: API 키가 없습니다. 키 또는 환경변수를 설정하십시오.")
        if "\r" in key or "\n" in key:
            raise ProviderError("API 키 또는 토큰에 줄바꿈을 넣을 수 없습니다.")
        row["resolvedKey"] = key
        return row

    @staticmethod
    def google_token(base):
        parsed = urllib.parse.urlsplit(base)
        host = parsed.hostname or ""
        if parsed.scheme != "https" or parsed.port not in (None, 443) or not (host == "aiplatform.googleapis.com" or re.fullmatch(r"[a-z0-9-]+-aiplatform\.googleapis\.com", host)):
            raise ProviderError("Google ADC 인증은 공식 HTTPS Vertex AI 주소에서만 사용할 수 있습니다.")
        try:
            import google.auth
            from google.auth.transport.requests import Request
        except ImportError:
            raise ProviderError("Google ADC에는 google-auth와 requests가 필요합니다. 설치하거나 OAuth 액세스 토큰 인증을 선택하십시오.") from None
        try:
            credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
            credentials.refresh(Request())
            return credentials.token
        except Exception:
            raise ProviderError("Google ADC 인증에 실패했습니다. 서버의 Application Default Credentials 설정을 확인하십시오.") from None

    @staticmethod
    def headers(row):
        key, kind = row["resolvedKey"], row["type"]
        if kind == "anthropic":
            return {"x-api-key": key, "anthropic-version": "2023-06-01"}
        if kind == "gemini":
            return {"x-goog-api-key": key}
        return {"Authorization": "Bearer " + key} if key else {}

    def discover(self, identity):
        # Manual discovery is not a connectivity check and needs no credential.
        with self.lock:
            saved = next((p for p in self._read() if p["id"] == identity), None)
        if saved and PRESETS[saved["type"]]["discovery"] == "manual":
            return {"models": saved.get("models", []), "providers": self.profiles(), "manual": True,
                    "message": "이 연결은 모델 ID를 직접 입력해 저장합니다. 목록 조회나 생성 요청은 보내지 않았습니다."}
        row = self.profile(identity, require_enabled=False)
        kind, base, headers = row["type"], row["baseUrl"], self.headers(row)
        endpoint = base + ("/v1/models" if kind == "anthropic" and not base.endswith("/v1") else "/models")
        from thinking_controls import api_metadata
        models, cursor, thinking = [], "", {}
        for _ in range(100):
            params = ({"pageToken": cursor} if kind == "gemini" else {"after_id": cursor}) if cursor else {}
            url = endpoint + ("?" + urllib.parse.urlencode(params) if params else "")
            result = request_json(url, headers, timeout=20, allow_list=True)
            for item in result.get("models" if kind == "gemini" else "data", []):
                if kind == "gemini" and "generateContent" not in item.get("supportedGenerationMethods", ["generateContent"]):
                    continue
                model = item.get("name" if kind == "gemini" else "id", "")
                if kind == "gemini":
                    model = model.removeprefix("models/")
                if model:
                    models.append(model)
                    capability = api_metadata(item)
                    if capability["known"]:
                        thinking[model] = capability
            next_cursor = result.get("nextPageToken", "") if kind == "gemini" else result.get("last_id", "") if result.get("has_more") else ""
            if not next_cursor or next_cursor == cursor:
                break
            cursor = next_cursor
        with self.lock:
            rows = self._read()
            current = next((p for p in rows if p["id"] == identity), None)
            if not current or any(current.get(k) != row.get(k) for k in ("baseUrl", "type", "apiKey")):
                raise ProviderError("조회 중 연결 설정이 바뀌었습니다. 다시 조회하십시오.")
            current["models"] = sorted(set(models))
            current["modelThinking"] = thinking
            self._write(rows)
        return {"models": sorted(set(models)), "providers": self.profiles()}

    def model_listing(self):
        models, backends = [], {}
        for row in self.profiles():
            if not row.get("enabled"):
                continue
            names = sorted(set(row.get("models", []) + row.get("manualModels", [])))
            ready = row["hasApiKey"] or row["type"] == "openai-compatible" or row.get("authMode") == "google-adc"
            ready = ready and not re.search(r"[{}]", row["baseUrl"])
            backends["api/" + row["id"]] = {"available": ready and bool(names), "url": row["baseUrl"], "name": row["name"], "cached": True}
            for model in names:
                name = f"api/{row['id']}/{model}"
                models.append({"name": name, "model": name, "backend": row["type"], "provider": row["name"]})
        return {"models": models, "backends": backends}

    def route(self, model):
        bits = str(model).split("/", 2)
        if len(bits) != 3 or bits[0] != "api" or not bits[2]:
            raise ProviderError("API 모델을 선택하십시오.")
        return self.profile(bits[1]), bits[2]

    def dispatch(self, method, path, data=None):
        data = data or {}
        if path == "/api/providers" and method == "GET":
            return {"providers": self.profiles(), "catalog": public_catalog()}
        if path == "/api/providers" and method == "POST":
            return self.save(data)
        if path == "/api/providers/discover" and method == "POST":
            return self.discover(str(data.get("id", "")))
        if path == "/api/providers/delete" and method == "POST":
            with self.lock:
                self._write([p for p in self._read() if p["id"] != data.get("id")])
            return {"providers": self.profiles()}
        raise ProviderError("지원하지 않는 API 설정 요청입니다.")

    def build_request(self, payload, stream=False):
        row, model = self.route(payload.get("model"))
        kind, base = protocol_for(row), row["baseUrl"]
        vendor, spec = row["type"], PRESETS[row["type"]]
        settings = effective_options(row, model)
        if "thinking_selection" in payload:
            from thinking_controls import controls, selected_value
            effort = selected_value(row.get("modelThinking", {}).get(model) or controls(), payload["thinking_selection"])
            if effort is not None:
                if kind not in ("chat", "responses", "perplexity"):
                    raise ProviderError("이 API 형식의 사고 단계 전달은 지원하지 않습니다.")
                settings = {**settings, "reasoningEffort": effort, "thinking": "default"}
        options = payload.get("options") or {}
        output = int(options.get("num_predict", 4096))
        # Cloud providers do not accept Ollama's unlimited sentinel.
        limit = output if output > 0 else 4096
        if settings.get("maxOutputTokens"):
            limit = min(limit, settings["maxOutputTokens"])
        messages = copy.deepcopy(payload.get("messages") or [])
        schema = payload.get("format")
        if schema:
            instruction = "Return only valid JSON, with no Markdown fences."
            if isinstance(schema, dict):
                instruction += " Follow this JSON schema: " + json.dumps(schema, ensure_ascii=False)
            # Some OpenAI-compatible chat templates accept only one leading
            # system turn. Add the format contract without creating a second one.
            if messages and messages[0].get("role") == "system":
                messages[0]["content"] = instruction + "\n\n" + str(messages[0].get("content") or "")
            else:
                messages.insert(0, {"role": "system", "content": instruction})
        headers = self.headers(row)
        if kind in ("chat", "responses", "perplexity"):
            wire_messages = []
            for m in messages:
                message = {"role": m["role"], "content": image_parts(m, kind) if m.get("images") or isinstance(m.get("content"), list) else str(m.get("content") or "")}
                if vendor == "minimax" and m.get("role") == "assistant" and m.get("thinking"):
                    message["reasoning_content"] = m["thinking"]
                wire_messages.append(message)
            body = {"model": model, "messages": wire_messages, "stream": stream,
                    "max_completion_tokens" if vendor in ("openai", "azure") else "max_tokens": limit}
            reasoning_model = bool(re.match(r"^(o[134](?:-|$)|gpt-[5-9](?:[.\-]|$))", model))
            omit_temperature = settings["temperatureMode"] == "omit" or vendor in ("moonshot", "minimax") or (vendor in ("openai", "azure") and reasoning_model)
            if not omit_temperature and "temperature" in options:
                body["temperature"] = options["temperature"]
            effort = settings["reasoningEffort"]
            if effort != "default":
                body["reasoning_effort"] = effort
            thinking = settings["thinking"]
            if thinking != "default":
                if spec["thinkingStyle"] == "thinking":
                    body["thinking"] = {"type": thinking}
                elif spec["thinkingStyle"] == "enable_thinking":
                    body["enable_thinking"] = thinking == "enabled"
                else:
                    raise ProviderError("이 업체는 생각 켜기/끄기를 지원하지 않습니다. 공급자 기본값과 생각 강도를 사용하십시오.")
            json_mode = settings["jsonMode"]
            if schema and json_mode != "prompt":
                body["response_format"] = {"type": "json_schema", "json_schema": {"name": "chat_response", "schema": schema, "strict": False}} if isinstance(schema, dict) and json_mode == "schema" else {"type": "json_object"}
            usage = spec["streamUsage"] if settings["streamUsage"] == "default" else settings["streamUsage"] == "on"
            if stream and usage and vendor != "naver":
                body["stream_options"] = {"include_usage": True}
            if vendor == "openrouter" and row.get("providerOrder"):
                body["provider"] = {"order": row["providerOrder"], "allow_fallbacks": False}
            if kind in ("responses", "perplexity"):
                body = {"model": model, "input": [], "stream": stream, "max_output_tokens": limit}
                if vendor in ("openai", "xai", "azure"):
                    body["store"] = False
                for message in wire_messages:
                    content = message["content"]
                    if isinstance(content, list):
                        content = [{"type": "input_image", "image_url": p["image_url"]["url"]} if p["type"] == "image_url" else
                                   {"type": "output_text" if message["role"] == "assistant" else "input_text", "text": p["text"]} for p in content]
                    body["input"].append({"role": message["role"], "content": content})
                if not omit_temperature and "temperature" in options:
                    body["temperature"] = options["temperature"]
                if effort != "default":
                    body["reasoning"] = {"effort": effort}
                if thinking != "default":
                    raise ProviderError("Responses API에서는 생각 켜기/끄기 대신 모델이 지원하는 생각 강도를 지정하십시오.")
                if schema and json_mode != "prompt":
                    fmt = {"type": "json_schema", "name": "chat_response", "schema": schema, "strict": False} if isinstance(schema, dict) and json_mode == "schema" else {"type": "json_object"}
                    body["text"] = {"format": fmt}
                if kind == "perplexity" and row.get("webSearch"):
                    body["tools"] = [{"type": "web_search"}]
                return row, base + ("/agent" if kind == "perplexity" else "/responses"), headers, body
            return row, base + "/chat/completions", headers, body
        system = "\n\n".join(str(m.get("content") or "") for m in messages if m.get("role") in ("system", "developer"))
        turns = [m for m in messages if m.get("role") not in ("system", "developer")]
        if settings["thinking"] != "default" or settings["reasoningEffort"] != "default":
            raise ProviderError("이 네이티브 API의 생각 옵션은 공급자 기본값으로 두십시오.")
        if kind == "anthropic":
            body = {"model": model, "max_tokens": limit, "stream": stream, "messages": []}
            if system:
                body["system"] = system
            for message in turns:
                role = "assistant" if message.get("role") == "assistant" else "user"
                parts = image_parts(message, kind)
                if body["messages"] and body["messages"][-1]["role"] == role:
                    body["messages"][-1]["content"].extend(parts)
                else:
                    body["messages"].append({"role": role, "content": parts})
            if "temperature" in options and settings["temperatureMode"] != "omit":
                body["temperature"] = min(1, max(0, options["temperature"]))
            return row, base + ("/messages" if base.endswith("/v1") else "/v1/messages"), headers, body
        config = {"maxOutputTokens": limit}
        if "temperature" in options and settings["temperatureMode"] != "omit":
            config["temperature"] = options["temperature"]
        if schema and settings["jsonMode"] != "prompt":
            config["responseMimeType"] = "application/json"
            if isinstance(schema, dict) and settings["jsonMode"] == "schema":
                config["responseJsonSchema"] = schema
        body = {"contents": [{"role": "model" if m.get("role") == "assistant" else "user", "parts": image_parts(m, kind)} for m in turns], "generationConfig": config}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        suffix = ":streamGenerateContent?alt=sse" if stream else ":generateContent"
        return row, base + "/models/" + urllib.parse.quote(model.removeprefix("models/"), safe="") + suffix, headers, body

    @staticmethod
    def normalize(data, kind):
        if data.get("error"):
            raise ProviderError("API가 응답 오류를 반환했습니다.")
        if kind in ("responses", "perplexity"):
            if data.get("status") in ("failed", "incomplete", "cancelled"):
                raise ProviderError("API 응답이 완료되지 않았습니다. 출력 한도와 모델 상태를 확인하십시오.")
            text, thinking = "", ""
            for item in data.get("output", []):
                if item.get("type") == "message":
                    text += "".join(p.get("text", p.get("refusal", "")) for p in item.get("content", []) if p.get("type") in ("output_text", "text", "refusal"))
                elif item.get("type") == "reasoning":
                    thinking += "".join(p.get("text", "") for p in item.get("summary", []))
        elif kind == "anthropic":
            parts = data.get("content") or []
            text = "".join(p.get("text", "") for p in parts if p.get("type") == "text")
            thinking = "".join(p.get("thinking", "") for p in parts if p.get("type") == "thinking")
        elif kind == "gemini":
            candidates = data.get("candidates") or []
            parts = (candidates[0].get("content") or {}).get("parts", []) if candidates else []
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            thinking = "".join(p.get("text", "") for p in parts if p.get("thought"))
        else:
            choices = data.get("choices") or []
            message = choices[0].get("message", {}) if choices else {}
            text = message.get("content") or ""
            if isinstance(text, list):
                text = "".join(p.get("text", "") for p in text)
            thinking = message.get("reasoning_content") or message.get("reasoning") or ""
        if not text:
            raise ProviderError("API가 답변 본문을 반환하지 않았습니다. 출력 토큰 한도와 모델 응답을 확인하십시오.")
        return {"message": {"role": "assistant", "content": text, "thinking": thinking}, "done": True, "backend": kind, **usage_counts(data, kind)}

    def chat(self, payload, timeout=600):
        row, url, headers, body = self.build_request(payload)
        data = request_json(url, headers, body, timeout)
        result = self.normalize(data, protocol_for(row))
        if protocol_for(row) in ("responses", "perplexity") and not payload.get("format"):
            result["message"]["content"] += source_suffix(data)
        return {**result, "backend": row["type"], "model": payload["model"]}

    def stream(self, payload, timeout=600):
        row, url, headers, body = self.build_request(payload, stream=True)
        kind, metadata, finished, has_text = protocol_for(row), {}, False, False
        with open_request(url, headers, body, timeout) as response:
            for event in sse_events(response):
                if event is None:
                    yield {"message": {}, "done": False}
                    continue
                if event == "[DONE]":
                    break
                data = json.loads(event)
                if data.get("error") or data.get("type") in ("error", "response.failed", "response.incomplete", "response.cancelled"):
                    raise ProviderError("API 스트림 오류: " + safe_error(data.get("error", "응답 오류"), row["resolvedKey"]))
                content, thinking = "", ""
                metadata.update(usage_counts(data, kind))
                if kind in ("responses", "perplexity"):
                    event_type = data.get("type", "")
                    if event_type in ("response.output_text.delta", "response.refusal.delta"):
                        content = data.get("delta", "")
                    elif event_type in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
                        thinking = data.get("delta", "")
                    elif event_type == "response.completed":
                        final = data.get("response") or {}
                        normalized = self.normalize(final, kind)
                        metadata.update(usage_counts(final, kind))
                        if not has_text:
                            content = normalized["message"]["content"]
                        if not payload.get("format"):
                            content += source_suffix(final)
                        finished = True
                elif kind == "anthropic":
                    if data.get("type") == "message_start":
                        metadata.update(usage_counts(data.get("message") or {}, kind))
                    delta = data.get("delta") or {}
                    content, thinking = delta.get("text", ""), delta.get("thinking", "")
                    finished = finished or data.get("type") == "message_stop"
                elif kind == "gemini":
                    candidates = data.get("candidates") or []
                    if candidates:
                        choice = candidates[0]
                        for part in (choice.get("content") or {}).get("parts", []):
                            if part.get("thought"):
                                thinking += part.get("text", "")
                            else:
                                content += part.get("text", "")
                        finished = finished or bool(choice.get("finishReason"))
                else:
                    choices = data.get("choices") or []
                    if choices:
                        choice = choices[0]
                        delta = choice.get("delta") or {}
                        content = delta.get("content") or ""
                        thinking = delta.get("reasoning_content") or delta.get("reasoning") or ""
                        finished = finished or choice.get("finish_reason") is not None
                has_text = has_text or bool(content)
                yield {"message": {"content": content, "thinking": thinking}, "done": False, **metadata}
        if not finished or not has_text:
            raise ProviderError("API 응답이 완료되지 않았거나 답변 본문이 없습니다.")
        yield {"message": {}, "done": True, "model": payload["model"], "backend": row["type"], **metadata}


def source_suffix(data):
    """Keep retrieved sources visible and persisted in the apps' text history."""
    sources = {}
    for item in data.get("output", []):
        candidates = list(item.get("results") or []) if item.get("type") == "search_results" else []
        for part in item.get("content", []):
            candidates.extend(part.get("annotations") or [])
        for source in candidates:
            source = source.get("url_citation", source)
            url = source.get("url", "")
            if isinstance(url, str) and urllib.parse.urlsplit(url).scheme in ("https", "http"):
                title = str(source.get("title") or url).replace("[", "(").replace("]", ")").replace("\n", " ")
                sources[url] = title
    return "\n\n출처:\n" + "\n".join(f"- [{title}](<{url.replace('>', '%3E').replace('<', '%3C')}>)" for url, title in sources.items()) if sources else ""
