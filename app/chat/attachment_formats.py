"""Read DOCX and self-contained HTML attachments as ordered text/image parts."""

import base64
import binascii
from html.parser import HTMLParser
from io import BytesIO
from pathlib import PurePosixPath
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile


_MAX_IMAGE_BYTES = 32 * 1024 * 1024
_MAX_XML_BYTES = 32 * 1024 * 1024
_MAX_EMBEDDED_BYTES = 128 * 1024 * 1024
_IMAGE_TYPES = {
    ".png": "png",
    ".jpg": "jpeg",
    ".jpeg": "jpeg",
    ".gif": "gif",
    ".bmp": "bmp",
    ".webp": "webp",
    ".tif": "tiff",
    ".tiff": "tiff",
}
_IMAGE_URL = re.compile(
    r"data:image/(png|jpe?g|gif|bmp|webp|tiff?);base64,(.*)", re.I | re.S
)
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_V = "{urn:schemas-microsoft-com:vml}"
_M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_SEGMENT = frozenset(
    "address article aside blockquote br caption dd details div dl dt figcaption figure "
    "footer h1 h2 h3 h4 h5 h6 header hr li main nav ol p pre section summary table tr ul".split()
)
_HIDDEN_TAGS = frozenset({"head", "script", "style", "template", "noscript"})


def _validate_image_bytes(kind, data):
    if not data or len(data) > _MAX_IMAGE_BYTES:
        raise ValueError("문서에 포함된 이미지 크기가 올바르지 않습니다.")
    signatures = {
        "png": (b"\x89PNG\r\n\x1a\n",),
        "jpeg": (b"\xff\xd8\xff",),
        "gif": (b"GIF87a", b"GIF89a"),
        "bmp": (b"BM",),
        "webp": (b"RIFF",),
        "tiff": (b"II*\x00", b"MM\x00*"),
    }
    if not data.startswith(signatures[kind]) or (kind == "webp" and data[8:12] != b"WEBP"):
        raise ValueError("문서에 포함된 이미지의 내용이 형식과 일치하지 않습니다.")


def _decode_data_image(url):
    match = _IMAGE_URL.fullmatch(url.strip()) if isinstance(url, str) else None
    if not match:
        raise ValueError(
            "그림은 지원되는 이미지 데이터가 파일 안에 포함되어 있어야 합니다. "
            "외부 주소나 별도 파일은 읽지 않습니다."
        )
    kind = match[1].lower()
    kind = {"jpg": "jpeg", "tif": "tiff"}.get(kind, kind)
    encoded = "".join(match[2].split())
    if len(encoded) > ((_MAX_IMAGE_BYTES + 2) // 3) * 4:
        raise ValueError("문서에 포함된 이미지 크기가 올바르지 않습니다.")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("문서에 포함된 이미지 데이터가 올바르지 않습니다.") from exc
    return kind, data


def validate_data_image(url: str) -> str:
    """Return a canonical validated raster data URL. Never fetch external sources."""
    kind, data = _decode_data_image(url)
    _validate_image_bytes(kind, data)
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:image/{kind};base64,{encoded}"

class _OrderedParts:
    def __init__(self):
        self.parts = []
        self._pending = []
        self._image_bytes = 0

    def text(self, value):
        if value:
            self._pending.append(value)

    def _flush(self):
        text = "".join(self._pending)
        self._pending.clear()
        if text.strip():
            self.parts.append({"type": "text", "text": text})

    def image(self, kind, data):
        _validate_image_bytes(kind, data)
        self._image_bytes += len(data)
        if self._image_bytes > _MAX_EMBEDDED_BYTES:
            raise ValueError("문서에 포함된 이미지의 전체 용량이 너무 큽니다.")
        self._flush()
        encoded = base64.b64encode(data).decode("ascii")
        self.parts.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/{kind};base64,{encoded}"},
        })

    def finish(self):
        self._flush()
        if not self.parts:
            raise ValueError("문서에서 읽을 수 있는 본문이나 이미지가 없습니다.")
        return self.parts


class _HTMLParts(HTMLParser):
    def __init__(self, output):
        super().__init__(convert_charrefs=True)
        self.output = output
        self.hidden_tags = []
        self.preformatted_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in _HIDDEN_TAGS:
            self.hidden_tags.append(tag)
        if self.hidden_tags:
            return
        if tag in _SEGMENT:
            self.output.text("\n")
        if tag == "pre":
            self.preformatted_depth += 1
        if tag == "li":
            self.output.text("• ")
        if tag == "img":
            kind, data = _decode_data_image(dict(attrs).get("src") or "")
            self.output.image(kind, data)

    def handle_endtag(self, tag):
        if self.hidden_tags:
            if tag == self.hidden_tags[-1]:
                self.hidden_tags.pop()
            return
        if tag in _SEGMENT:
            self.output.text("\n")
        if tag in {"td", "th"}:
            self.output.text("\t")
        if tag == "pre" and self.preformatted_depth:
            self.preformatted_depth -= 1

    def handle_data(self, data):
        if not self.hidden_tags:
            text = data if self.preformatted_depth else re.sub(r"[ \t\r\n\f]+", " ", data)
            self.output.text(text)


def _read_html(data, output):
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        decoded = data.decode("utf-16")
    else:
        try:
            decoded = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            decoded = data.decode("cp949")
    parser = _HTMLParts(output)
    parser.feed(decoded)
    parser.close()


def _read_part(archive, name, limit):
    info = archive.getinfo(name)
    if info.file_size > limit:
        raise ValueError("DOCX 내부 항목의 용량이 너무 큽니다.")
    return archive.read(info)


def _read_xml(archive, name):
    data = _read_part(archive, name, _MAX_XML_BYTES)
    # OOXML does not need DTDs or entity declarations, even with UTF-16/32 markup.
    markup = data.replace(b"\x00", b"").upper()
    if b"<!DOCTYPE" in markup or b"<!ENTITY" in markup:
        raise ValueError("DOCX에 허용되지 않는 XML 선언이 있습니다.")
    return ET.fromstring(data)


def _docx_image(archive, relationships, output, rel_id):
    relationship = relationships.get(rel_id)
    if relationship is None or not relationship.get("Type", "").endswith("/image"):
        raise ValueError("DOCX의 그림 연결 정보를 찾을 수 없습니다.")
    target = relationship.get("Target", "")
    if (
        relationship.get("TargetMode", "").lower() == "external"
        or not target or any(char in target for char in "\\:#?")
    ):
        raise ValueError("DOCX에 포함되지 않은 외부 그림은 읽지 않습니다.")
    name = posixpath.normpath(target.lstrip("/") if target.startswith("/") else "word/" + target)
    if name in {".", ".."} or name.startswith("../"):
        raise ValueError("DOCX 그림 경로가 올바르지 않습니다.")
    kind = _IMAGE_TYPES.get(PurePosixPath(name).suffix.lower())
    if not kind:
        raise ValueError(f"DOCX에 지원하지 않는 그림 형식이 있습니다: {PurePosixPath(name).suffix}")
    output.image(kind, _read_part(archive, name, _MAX_IMAGE_BYTES))


def _walk_docx(element, archive, relationships, output):
    tag = element.tag
    if tag in {_W + "t", _M + "t"}:
        output.text(element.text)
        return
    if tag in {_W + "br", _W + "cr"}:
        output.text("\n")
        return
    if tag == _W + "tab":
        output.text("\t")
        return
    if tag in {_A + "blip", _V + "imagedata"}:
        rel_id = element.get(_R + "embed") or element.get(_R + "id")
        if not rel_id:
            raise ValueError("DOCX에 포함되지 않은 외부 그림은 읽지 않습니다.")
        _docx_image(archive, relationships, output, rel_id)
        return
    if tag in {_W + "del", _W + "moveFrom"}:
        return
    if tag == _MC + "AlternateContent":
        # A fallback can hold the same drawing in a second representation.
        fallback = element.find(_MC + "Fallback")
        choice = fallback if fallback is not None and len(fallback) else element.find(_MC + "Choice")
        if choice is not None:
            _walk_docx(choice, archive, relationships, output)
        return
    for child in element:
        _walk_docx(child, archive, relationships, output)
    if tag in {_W + "p", _W + "tr"}:
        output.text("\n")
    if tag == _W + "tc":
        output.text("\t")


def _read_docx(data, output):
    with zipfile.ZipFile(BytesIO(data)) as archive:
        document = _read_xml(archive, "word/document.xml")
        try:
            relation_xml = _read_xml(archive, "word/_rels/document.xml.rels")
        except KeyError:
            relationships = {}
        else:
            relationships = {
                node.get("Id"): node.attrib
                for node in relation_xml.findall(_REL + "Relationship")
            }
        body = document.find(_W + "body")
        if body is None:
            raise ValueError("DOCX 본문이 없습니다.")
        _walk_docx(body, archive, relationships, output)


def parse_document(filename: str, data: bytes) -> list[dict]:
    """Extract text and embedded images without loading external files or URLs."""
    extension = PurePosixPath(filename).suffix.lower()
    output = _OrderedParts()
    try:
        if extension == ".docx":
            _read_docx(data, output)
        elif extension in {".html", ".htm"}:
            _read_html(data, output)
        else:
            raise ValueError("지원하지 않는 문서 형식입니다.")
    except (UnicodeError, zipfile.BadZipFile, ET.ParseError, KeyError,
            RuntimeError, NotImplementedError) as exc:
        raise ValueError(f"문서 내용을 읽을 수 없습니다: {filename}") from exc
    return output.finish()
