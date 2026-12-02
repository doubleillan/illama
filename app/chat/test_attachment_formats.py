import base64
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from attachment_formats import parse_document, validate_data_image


_PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+Hn1kAAAAASUVORK5CYII="
_URI = "data:image/png;base64," + _PNG
_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_A = "http://schemas.openxmlformats.org/drawingml/2006/main"


class AttachmentFormatsTest(unittest.TestCase):
    def test_html_visibly_ordered(self):
        html = f"""<html><head><title>exclude title</title></head><body>
          <p>첫 문항 &lt;보기&gt;<img src="{_URI}">그림 밑 지문</p>
          <style>exclude css</style><script>exclude js</script>
          <p>다음 문항<img src="{_URI}">마지막 문항</p></body></html>"""
        parts = parse_document("paper.HTML", html.encode())
        self.assertEqual(["text", "image_url", "text", "image_url", "text"],
                         [part["type"] for part in parts])
        self.assertEqual("첫 문항 <보기>", parts[0]["text"].strip())
        self.assertEqual(_URI, parts[1]["image_url"]["url"])
        self.assertEqual(["그림 밑 지문", "다음 문항"], [line.strip() for line in parts[2]["text"].splitlines() if line.strip()])
        self.assertEqual("마지막 문항", parts[4]["text"].strip())

    def test_docx_uses_body_occurrence_order_not_relationship_order(self):
        doc = f"""<w:document xmlns:w="{_W}" xmlns:r="{_R}" xmlns:a="{_A}">
          <w:body><w:p><w:r><w:t>before image</w:t><w:drawing><a:blip r:embed="r2"/></w:drawing>
          <w:t>between images</w:t><w:drawing><a:blip r:embed="r1"/></w:drawing>
          <w:t>last question</w:t></w:r></w:p></w:body></w:document>"""
        rels = f"""<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
          <Relationship Id="r1" Type="{_R}/image" Target="media/a.png"/>
          <Relationship Id="r2" Type="{_R}/image" Target="media/b.png"/>
          </Relationships>"""
        # Two valid raster payloads with distinguishable encodings.
        first = base64.b64decode(_PNG)
        second = first + b"\x00"
        with TemporaryDirectory() as temp:
            path = Path(temp) / "paper.docx"
            with ZipFile(path, "w") as archive:
                archive.writestr("word/document.xml", doc)
                archive.writestr("word/_rels/document.xml.rels", rels)
                archive.writestr("word/media/a.png", first)
                archive.writestr("word/media/b.png", second)
            parts = parse_document(path.name, path.read_bytes())
        sources = [part["image_url"]["url"] for part in parts if part["type"] == "image_url"]
        self.assertEqual([second, first], [base64.b64decode(source.split(",", 1)[1]) for source in sources])
        self.assertEqual(["before image", "between images", "last question"],
                         [part["text"].strip() for part in parts if part["type"] == "text"])

    def test_reject_external_and_active_content(self):
        for source in ("https://invalid.example/img.png", "file:///private.png",
                       "local.png", "data:image/svg+xml;base64,PHN2ZyAvPg==",
                       "data:image/png;base64,%broken", "data:image/png;base64,dGV4dA=="):
            with self.subTest(source=source), self.assertRaises(ValueError):
                parse_document("test.html", f"before<img src='{source}'>after".encode())

    def test_validate_returns_canonical_data_url(self):
        self.assertEqual(_URI, validate_data_image("DATA:IMAGE/PNG;BASE64,  " + _PNG + "\r\n"))

    def test_invalid_docx(self):
        with self.assertRaises(ValueError):
            parse_document("bad.docx", b"not a zip")


if __name__ == "__main__":
    unittest.main()
