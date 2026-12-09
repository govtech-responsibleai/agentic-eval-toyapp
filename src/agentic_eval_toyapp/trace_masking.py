"""Redact uploaded report text from model inputs before export to Langfuse.

The Langfuse SDK calls a mask function on every observation attribute (input,
output and metadata) without saying which one it is. So the mask recognises
report text by its shape: a ``user`` message whose content is the JSON context
the app sends to a model. Assistant messages are left alone, because they hold
the models' answers, which evaluators need to grade.
"""

import json
from typing import Any, cast

from langfuse.types import MaskFunction

REPORT_TEXT_PLACEHOLDER = (
    "[report text redacted before export to Langfuse. "
    "Set TOYAPP_LANGFUSE_INCLUDE_REPORT_TEXT=true to include it.]"
)

# The code that builds model messages uses these keys too, so a rename in one
# place cannot silently stop the redaction.
ATTACHMENTS_KEY = "attachments"
ATTACHMENT_TEXT_KEY = "extracted_text"
ATTACHMENT_PAGES_KEY = "pages"
PAGE_TEXT_KEY = "text"
SOURCE_BLOCKS_KEY = "source_blocks"
SOURCE_BLOCK_TEXT_KEY = "text"


def build_report_text_mask(*, include_report_text: bool) -> MaskFunction | None:
    """Return the Langfuse mask, or ``None`` when report text may be exported."""
    if include_report_text:
        return None
    return mask_report_text


def mask_report_text(*, data: Any, **kwargs: dict[str, Any]) -> Any:
    """Replace report text in recorded model inputs with a placeholder.

    Only the two shapes the Langfuse OpenAI drop-in records are inspected: a
    bare list of messages, and a dict holding a ``messages`` list next to the
    offered tools. Other data is returned unchanged, so lists that merely look
    like messages elsewhere in metadata are never touched.
    """
    value: object = data
    if _is_message_list(value):
        return [_mask_message(message) for message in cast(list[Any], value)]
    if isinstance(value, dict):
        mapping = cast(dict[str, Any], value)
        messages = mapping.get("messages")
        if _is_message_list(messages):
            masked = dict(mapping)
            masked["messages"] = [
                _mask_message(message) for message in cast(list[Any], messages)
            ]
            return masked
        return mapping
    return value


def _is_message_list(value: object) -> bool:
    if not isinstance(value, list) or not value:
        return False
    return all(
        isinstance(item, dict) and "role" in item for item in cast(list[Any], value)
    )


def _mask_message(message: Any) -> Any:
    mapping = cast(dict[str, Any], message)
    content = mapping.get("content")
    if mapping.get("role") != "user" or not isinstance(content, str):
        return message
    masked = dict(mapping)
    masked["content"] = _mask_user_content(content)
    return masked


def _mask_user_content(content: str) -> str:
    """Redact report fields, or hide the whole content when it can't be read."""
    try:
        decoded: object = json.loads(content)
    except json.JSONDecodeError:
        return REPORT_TEXT_PLACEHOLDER
    if not isinstance(decoded, dict):
        return REPORT_TEXT_PLACEHOLDER
    context = cast(dict[str, Any], decoded)
    for attachment in _dict_items(context.get(ATTACHMENTS_KEY)):
        if ATTACHMENT_TEXT_KEY in attachment:
            attachment[ATTACHMENT_TEXT_KEY] = REPORT_TEXT_PLACEHOLDER
        for page in _dict_items(attachment.get(ATTACHMENT_PAGES_KEY)):
            if PAGE_TEXT_KEY in page:
                page[PAGE_TEXT_KEY] = REPORT_TEXT_PLACEHOLDER
    for block in _dict_items(context.get(SOURCE_BLOCKS_KEY)):
        if SOURCE_BLOCK_TEXT_KEY in block:
            block[SOURCE_BLOCK_TEXT_KEY] = REPORT_TEXT_PLACEHOLDER
    return json.dumps(context, ensure_ascii=False)


def _dict_items(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [
        cast(dict[str, Any], item)
        for item in cast(list[Any], value)
        if isinstance(item, dict)
    ]
