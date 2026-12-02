"""Turn an illama CSAT bundle into ordered, data-only model content."""
import json

from attachment_formats import validate_data_image

FORMS = {"odd": "홀수형", "even": "짝수형", "single": "단일형", "listening": "듣기"}


def _label(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 200:
        raise ValueError("수능 자료의 제목 또는 과목 이름이 잘못되었습니다.")
    return value.strip()


def parse_bundle(data):
    try:
        bundle = json.loads(data.decode("utf-8-sig"))
    except (ValueError, RecursionError) as error:
        raise ValueError("수능 자료 JSON을 읽지 못했습니다.") from error
    if not isinstance(bundle, dict) or bundle.get("format") != "illama-csat-v1":
        raise ValueError("지원하지 않는 수능 자료 형식입니다.")
    title = _label(bundle.get("title"))
    sections = bundle.get("sections")
    if not isinstance(sections, list) or not sections:
        raise ValueError("수능 자료에 시험지가 없습니다.")
    parts = []
    for section in sections:
        if not isinstance(section, dict):
            raise ValueError("수능 자료의 시험지 항목이 잘못되었습니다.")
        subject = _label(section.get("subject"))
        form = section.get("form")
        blocks = section.get("blocks")
        if not isinstance(form, str) or form not in FORMS or not isinstance(blocks, list) or not blocks:
            raise ValueError("수능 자료의 유형 또는 입력 블록이 잘못되었습니다.")
        parts.append({"type": "text", "text": f"\n[{title} / {subject} / {FORMS[form]}]\n"})
        for block in blocks:
            if not isinstance(block, dict):
                raise ValueError("수능 자료의 입력 블록이 잘못되었습니다.")
            kind = block.get("type")
            if kind == "text" and isinstance(block.get("text"), str):
                parts.append({"type": "text", "text": block["text"]})
            elif kind == "image_url" and isinstance(block.get("image_url"), dict):
                url = block["image_url"].get("url")
                url = validate_data_image(url)
                parts.append({"type": "image_url", "image_url": {"url": url}})
            else:
                raise ValueError("수능 자료에 지원하지 않는 입력 블록이 있습니다.")
    return parts
