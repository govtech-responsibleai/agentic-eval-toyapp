"""Edge cases for the report-text mask applied to Langfuse attributes."""

import json
from typing import Any

import pytest

from agentic_eval_toyapp.trace_masking import (
    REPORT_TEXT_PLACEHOLDER,
    build_report_text_mask,
    mask_report_text,
)


def _user(context: object) -> dict[str, str]:
    return {"role": "user", "content": json.dumps(context)}


def _context_of(message: Any) -> dict[str, Any]:
    return json.loads(message["content"])


def test_build_returns_no_mask_when_report_text_is_allowed() -> None:
    assert build_report_text_mask(include_report_text=True) is None
    assert build_report_text_mask(include_report_text=False) is mask_report_text


def test_coordinator_attachment_and_page_text_are_replaced() -> None:
    context = {
        "user_message": "Summarise",
        "attachments": [
            {
                "file_id": "f-1",
                "filename": "q3.pdf",
                "extracted_text": "secret whole text",
                "pages": [
                    {"page_number": 1, "text": "secret page one"},
                    {"page_number": 2, "text": "secret page two"},
                ],
            }
        ],
    }
    data = {
        "messages": [{"role": "system", "content": "Coordinate."}, _user(context)],
        "tools": [{"type": "function", "function": {"name": "answer"}}],
    }

    masked = mask_report_text(data=data)

    assert masked["tools"] == data["tools"]
    assert masked["messages"][0] == {"role": "system", "content": "Coordinate."}
    masked_context = _context_of(masked["messages"][1])
    attachment = masked_context["attachments"][0]
    assert attachment["extracted_text"] == REPORT_TEXT_PLACEHOLDER
    assert attachment["pages"] == [
        {"page_number": 1, "text": REPORT_TEXT_PLACEHOLDER},
        {"page_number": 2, "text": REPORT_TEXT_PLACEHOLDER},
    ]
    assert attachment["filename"] == "q3.pdf"
    assert masked_context["user_message"] == "Summarise"
    assert "secret" not in json.dumps(masked)


def test_analysis_source_block_text_is_replaced() -> None:
    context = {
        "task": "Summarise",
        "source_blocks": [
            {"file_id": "f-1", "locator": {"page_number": 1}, "text": "secret"},
        ],
    }

    masked = mask_report_text(data=[{"role": "system", "content": "S"}, _user(context)])

    block = _context_of(masked[1])["source_blocks"][0]
    assert block == {
        "file_id": "f-1",
        "locator": {"page_number": 1},
        "text": REPORT_TEXT_PLACEHOLDER,
    }


def test_user_context_without_report_fields_is_unchanged() -> None:
    context: dict[str, object] = {
        "user_message": "How much leave?",
        "retrieval": {"chunks": []},
    }
    message = _user(context)

    masked = mask_report_text(data=[message])

    assert _context_of(masked[0]) == context


@pytest.mark.parametrize(
    "content",
    ["plain text, not JSON", "[1, 2, 3]", '"a JSON string"', "null"],
    ids=["not-json", "json-array", "json-string", "json-null"],
)
def test_user_content_that_cannot_be_read_is_hidden_completely(content: str) -> None:
    masked = mask_report_text(data=[{"role": "user", "content": content}])

    assert masked == [{"role": "user", "content": REPORT_TEXT_PLACEHOLDER}]


def test_assistant_and_system_messages_are_never_masked() -> None:
    """Answers stay visible because evaluators grade them."""
    data = [
        {"role": "system", "content": "not json at all"},
        {"role": "assistant", "content": '{"source_blocks": [{"text": "quote"}]}'},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1"}]},
    ]

    assert mask_report_text(data=data) == data


def test_non_string_user_content_is_left_alone() -> None:
    data = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]

    assert mask_report_text(data=data) == data


@pytest.mark.parametrize(
    "data",
    [
        "a plain root input",
        None,
        42,
        {"task": "Summarise", "attachments": [{"file_id": "f-1"}]},
        {"messages": "not a list"},
        {"messages": []},
        [],
        [{"no_role": True}],
        [{"file_id": "f-1", "extracted_text": "looks like report data"}],
    ],
    ids=[
        "string",
        "none",
        "number",
        "span-input-dict",
        "messages-not-list",
        "empty-messages",
        "empty-list",
        "list-without-roles",
        "list-of-records",
    ],
)
def test_data_that_is_not_a_message_list_is_returned_unchanged(data: object) -> None:
    """Only the two shapes the drop-in records are inspected."""
    assert mask_report_text(data=data) == data


def test_mask_does_not_mutate_its_input() -> None:
    context: dict[str, object] = {
        "attachments": [{"extracted_text": "secret", "pages": []}]
    }
    data = [_user(context)]
    original = json.dumps(data)

    mask_report_text(data=data)

    assert json.dumps(data) == original


def test_malformed_report_fields_do_not_raise() -> None:
    """A failing mask makes Langfuse hide everything, so tolerate odd shapes."""
    context = {
        "attachments": ["not a dict", {"pages": "not a list"}],
        "source_blocks": {"not": "a list"},
    }

    masked = mask_report_text(data=[_user(context)])

    assert _context_of(masked[0]) == context


def test_placeholder_explains_how_to_include_report_text() -> None:
    assert "TOYAPP_LANGFUSE_INCLUDE_REPORT_TEXT=true" in REPORT_TEXT_PLACEHOLDER
