"""Read model-declared thinking controls without loading a model or generating text."""
import json
from pathlib import Path
import re
import struct
import threading
import time


LABELS = {"default": "모델 기본값", "off": "사고 안 함", "on": "사고 켜기",
          "none": "사고 안 함", "minimal": "최소", "low": "낮음", "medium": "중간",
          "high": "높음", "xhigh": "매우 높음", "max": "최대"}
LEGACY_OLLAMA = {"low", "medium", "high", "max"}


def choice_id(value):
    if value is False:
        return "off"
    if value is True:
        return "on"
    return "level:" + value


def _numeric_range(value):
    if not isinstance(value, dict):
        return None
    lower, upper = value.get("min"), value.get("max")
    if type(lower) is not int or type(upper) is not int or not 0 <= lower <= upper <= 2**53 - 1:
        return None
    initial = value.get("initial")
    return {"min": lower, "max": upper,
            "initial": initial if type(initial) is int and lower <= initial <= upper else lower}


def controls(values=(), default=None, source="unknown", wires=None, numeric_range=None):
    result = [{"id": "default", "label": LABELS["default"], "value": None}]
    for value in values:
        if type(value) is not bool and not (isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", value)):
            continue
        identity = choice_id(value)
        if any(c["id"] == identity for c in result):
            continue
        label = LABELS.get(identity if type(value) is bool else value, value)
        result.append({"id": identity, "label": label, "value": (wires or {}).get(identity, value)})
    default_id = choice_id(default) if type(default) is bool or isinstance(default, str) else "default"
    default_label = next((c["label"] for c in result if c["id"] == default_id), "")
    if default_label and default_id != "default":
        result[0]["label"] += " · " + default_label
    known = source != "unknown"
    off = any(c["id"] in ("off", "level:none") for c in result)
    note = ("지원 정보를 확인하지 못했습니다. 모델 기본값을 사용합니다." if not known else
            "사고 끄기는 모델이 지원하지 않습니다." if not off else "")
    info = {"choices": result, "default": "default", "source": source, "known": known, "note": note}
    bounds = _numeric_range(numeric_range)
    if bounds is not None:
        info["numeric_range"] = bounds
    return info


def from_metadata(info, engine="ollama"):
    """Explicit values win; templates are a fallback, never inferred from names."""
    info = info if isinstance(info, dict) else {}
    declared = info.get("thinking")
    if isinstance(declared, dict) and isinstance(declared.get("values"), list):
        return controls(declared["values"], declared.get("default"), "metadata")
    template = info.get("template") or info.get("chat_template") or ""
    if not isinstance(template, str):
        return controls()
    # Do not execute Jinja from model files. Read only explicit declarations.
    allowed = re.search(r"\b(?:resolved_)?reasoning_effort\s+not\s+in\s*[\[(]([^\])]{1,1000})[\])]", template)
    default_match = re.search(r"\breasoning_effort\s*\|\s*default\(\s*['\"]([\w.-]+)['\"]", template)
    default = default_match.group(1) if default_match else None
    levels = re.findall(r"['\"]([\w.-]+)['\"]", allowed.group(1)) if allowed else []
    toggle = bool(re.search(r"\benable_thinking\b", template) or re.search(r"\.Think\b", template))
    values, wires = ([False] if toggle else []), {}
    order = {name: i for i, name in enumerate(("none", "minimal", "low", "medium", "high", "xhigh", "max"))}
    for level in sorted(set(levels), key=lambda s: order.get(s, 100)):
        if engine == "ollama" and level not in LEGACY_OLLAMA:
            # Legacy Ollama rejects xhigh before rendering. True selects the
            # template's declared default, without submitting an invalid string.
            if level == default:
                wires[choice_id(level)] = True
            else:
                continue
        values.append(level)
    if toggle and not levels:
        values.append(True)
    if values:
        return controls(values, default, "template", wires)
    capabilities = info.get("capabilities")
    if isinstance(capabilities, list) and capabilities and "thinking" not in capabilities:
        return controls([False], False, "metadata")
    return controls()


def api_metadata(item):
    """Read explicit OpenAI-compatible effort levels and numeric bounds."""
    declared = item.get("reasoning_effort")
    if isinstance(declared, dict):
        levels = declared.get("values")
        bounds = _numeric_range(declared.get("numeric_range"))
        if isinstance(levels, list) or bounds is not None:
            choices = [v for v in levels if isinstance(v, str)] if isinstance(levels, list) else []
            return controls(choices, declared.get("default"), "metadata", numeric_range=bounds)
    levels = item.get("supported_reasoning_efforts")
    if isinstance(levels, list):
        return controls([v for v in levels if isinstance(v, str)], source="metadata")
    return controls()


def selected_value(info, selection):
    if isinstance(selection, str) and selection.startswith("effort:"):
        bounds = _numeric_range(info.get("numeric_range"))
        if bounds is None:
            raise ValueError("이 모델은 사고 강도 직접 입력을 지원하지 않습니다.")
        raw = selection.removeprefix("effort:")
        if re.fullmatch(r"[0-9]{1,16}", raw):
            value = int(raw)
            if bounds["min"] <= value <= bounds["max"]:
                return value
        raise ValueError(f"사고 강도는 {bounds['min']}~{bounds['max']} 사이 정수로 입력하십시오.")
    for choice in info["choices"]:
        if choice["id"] == selection:
            return choice["value"]
    raise ValueError("선택한 모델이 지원하지 않는 사고 단계입니다. 모델 설정을 다시 선택하십시오.")


def reasoning_effort(value):
    if value is None:
        return {}
    return {"reasoning_effort": "high" if value is True else "none" if value is False else value}


def gguf_template(path):
    """Read bounded GGUF metadata only; never map tensors or allocate GPU memory."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with Path(path).open("rb") as file:
        def number(fmt):
            return struct.unpack("<" + fmt, file.read(struct.calcsize(fmt)))[0]

        def string(keep=False):
            size = number("Q")
            if size > 16 * 1024 * 1024:
                raise ValueError("GGUF metadata string too large")
            if keep:
                return file.read(size).decode("utf-8")
            file.seek(size, 1)

        def skip(kind, depth=0):
            if kind in sizes:
                file.seek(sizes[kind], 1)
            elif kind == 8:
                string()
            elif kind == 9 and depth < 2:
                element, count = number("I"), number("Q")
                if count > 2_000_000:
                    raise ValueError("GGUF metadata array too large")
                if element in sizes:
                    file.seek(count * sizes[element], 1)
                else:
                    for _ in range(count):
                        skip(element, depth + 1)
            else:
                raise ValueError("Unsupported GGUF metadata")

        if file.read(4) != b"GGUF" or number("I") not in (2, 3):
            return ""
        number("Q")
        count = number("Q")
        if count > 100_000:
            raise ValueError("Too many GGUF metadata entries")
        for _ in range(count):
            key, kind = string(True), number("I")
            if key == "tokenizer.chat_template" and kind == 8:
                return string(True)
            skip(kind)
    return ""


def tokenizer_template(folder):
    folder = Path(folder)
    template = folder / "chat_template.jinja"
    if template.is_file():
        return template.read_text(encoding="utf-8")
    config = json.loads((folder / "tokenizer_config.json").read_text(encoding="utf-8"))
    value = config.get("chat_template", "")
    if isinstance(value, list):
        value = next((c.get("template", "") for c in value if c.get("name") == "default"), "")
    return value if isinstance(value, str) else ""


class ThinkingRegistry:
    def __init__(self, local, describe, providers):
        self.local, self.describe, self.providers = local, describe, providers
        self.cache, self.lock = {}, threading.RLock()

    def get(self, model, refresh=False):
        with self.lock:
            previous = self.cache.get(model)
            if not refresh and previous and time.monotonic() - previous[0] < (60 if previous[1]["known"] else 5):
                return previous[1]
        try:
            info = self._discover(model)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, struct.error):
            info = controls()
        result = {**info, "model": model}
        with self.lock:
            self.cache[model] = (time.monotonic(), result)
        return result

    def _discover(self, model):
        if model.startswith("api/"):
            from api_providers import protocol_for
            row, name = self.providers.route(model)
            if protocol_for(row) in ("chat", "responses", "perplexity"):
                return row.get("modelThinking", {}).get(name) or controls()
            return controls()
        local = self.local()
        if model.startswith("illama/"):
            runtime, name = local.nodes.runtime, model[7:]
            for profile in runtime.profiles():
                if profile["model"] == name:
                    config = json.loads((runtime.root / profile["id"]).read_text(encoding="utf-8-sig"))
                    declared = config.get("thinking")
                    if isinstance(declared, dict):
                        return from_metadata({"thinking": declared}, "illama")
                    folder = Path(config.get("tokenizer", ""))
                    if not folder.is_absolute():
                        folder = runtime.root / folder
                    return from_metadata({"template": tokenizer_template(folder)}, "illama")
            return controls()
        if model.startswith("llama/"):
            for profile in local.illama.profiles():
                if profile["model"] == model[7:]:
                    template = gguf_template(profile["model_path"])
                    info = from_metadata({"template": template}, "illama")
                    if not info["known"] and profile.get("thinking") is True and profile.get("thinking_effort") is False:
                        return controls([False, True], source="profile")
                    return info
            return controls()
        return from_metadata(self.describe(model))
