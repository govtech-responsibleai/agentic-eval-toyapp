"""Stable report source spans for model input and reference validation."""

from dataclasses import dataclass, replace
from typing import Literal
from uuid import UUID

from agentic_eval_toyapp.models import (
    AttachmentLocator,
    AttachmentMediaType,
    PageLocator,
    SectionLocator,
)
from agentic_eval_toyapp.orchestration_models import CoordinatorAttachment


@dataclass(frozen=True, slots=True)
class SourceBlock:
    """Complete text for one report page, section, or plain-text document."""

    file_id: UUID
    locator: AttachmentLocator
    text: str
    # The review specialists show the model each block's file name and whether
    # its text was transcribed from an image. The defaults keep blocks built
    # without an attachment, such as test fixtures, valid.
    filename: str | None = None
    text_origin: Literal["extracted", "transcribed"] = "extracted"


def _source_sections(attachment: CoordinatorAttachment) -> tuple[SourceBlock, ...]:
    if attachment.media_type is AttachmentMediaType.PDF:
        return tuple(
            SourceBlock(
                file_id=attachment.file_id,
                locator=PageLocator(page_number=page.page_number),
                text=page.text,
            )
            for page in attachment.pages
            if page.text.strip()
        )
    if attachment.text_origin == "transcribed":
        # A transcription has no headings of its own to split on, so the whole
        # text is one section with a fixed name that a review can cite.
        return (
            SourceBlock(
                file_id=attachment.file_id,
                locator=SectionLocator(section="Transcription"),
                text=attachment.extracted_text,
            ),
        )
    if attachment.media_type is AttachmentMediaType.TEXT:
        return (
            SourceBlock(
                file_id=attachment.file_id,
                locator=SectionLocator(section="Document"),
                text=attachment.extracted_text,
            ),
        )

    sections: list[SourceBlock] = []
    current_name = "Document"
    current_lines: list[str] = []
    seen_names: dict[str, int] = {}

    def append_section() -> None:
        text = "\n".join(current_lines).strip()
        if not text:
            return
        count = seen_names.get(current_name, 0) + 1
        seen_names[current_name] = count
        name = current_name if count == 1 else f"{current_name} ({count})"
        sections.append(
            SourceBlock(
                file_id=attachment.file_id,
                locator=SectionLocator(section=name),
                text=text,
            )
        )

    for line in attachment.extracted_text.split("\n"):
        if line.startswith("#") and line.lstrip("#").startswith(" "):
            append_section()
            current_name = line.lstrip("# ").strip() or "Untitled"
            current_lines = [line]
        else:
            current_lines.append(line)
    append_section()
    return tuple(sections)


def source_blocks(
    attachments: tuple[CoordinatorAttachment, ...],
) -> tuple[SourceBlock, ...]:
    """Preserve all extracted report content with stable page/section locators."""
    return tuple(
        replace(
            block,
            filename=attachment.filename,
            text_origin=attachment.text_origin,
        )
        for attachment in attachments
        for block in _source_sections(attachment)
    )
