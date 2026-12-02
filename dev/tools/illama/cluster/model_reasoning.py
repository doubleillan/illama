from pathlib import Path
from functools import lru_cache
import json,re,struct

MOE_EFFORT_RANGE = {'min': 1, 'max': 100, 'initial': 50}

@lru_cache(maxsize=64)
def _read(path,size,mtime):
    return gguf_template(path)

def capabilities(entry):
    if entry.get('engine') == 'moe':
        return {'values': ['none', 'low', 'high', 'max'], 'source': 'engine',
                'numeric_range': dict(MOE_EFFORT_RANGE)}
    try:
        path=Path(entry['path']);st=path.stat();template=_read(str(path),st.st_size,st.st_mtime_ns)
        if entry.get('native_config'):
            import standalone_layout as layout
            cfg=layout.load_native(entry['native_config']);template=tokenizer_template(cfg['tokenizer'])
        match=re.search(r"\b(?:resolved_)?reasoning_effort\s+not\s+in\s*[\[(]([^\])]{1,1000})[\])]",template)
        values=re.findall(r"['\"]([\w.-]+)['\"]",match.group(1)) if match else []
        toggle=bool(re.search(r'\benable_thinking\b|\.Think\b',template))
        if toggle:values=['none']+values+(['on'] if not values else [])
        return {'values':list(dict.fromkeys(values)),'source':'template' if values else 'unknown'}
    except (OSError,ValueError,KeyError,struct.error):return {'values':[],'source':'unknown'}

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

