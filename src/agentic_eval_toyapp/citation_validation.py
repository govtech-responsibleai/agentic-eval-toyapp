"""Citation consistency checks shared by every answer that cites policy chunks."""

import re
from collections import Counter
from collections.abc import Collection, Sequence

from agentic_eval_toyapp.models import ValidationFinding, ValidationFindingCode

_INLINE_CITATION_PATTERN = re.compile(r"\[([A-Z0-9-]+#\d+)\]")


def citation_findings(
    *,
    markdown: str,
    citations: Sequence[str],
    retrieved_ids: Collection[str],
) -> tuple[ValidationFinding, ...]:
    """Return non-blocking findings for one answer's declared citations.

    The checks run in a fixed order: repeated citations, citations of chunks
    that were never retrieved, and a mismatch between the inline Markdown
    citations and the declared list.
    """
    findings: list[ValidationFinding] = []
    citation_counts = Counter(citations)
    duplicate_citations = tuple(
        citation for citation, count in citation_counts.items() if count > 1
    )
    if duplicate_citations:
        findings.append(
            ValidationFinding(
                code=ValidationFindingCode.DUPLICATE_CITATION,
                detail="The model declared one or more citations repeatedly.",
                citation_ids=duplicate_citations,
            )
        )
    declared_citations = set(citations)
    available_citations = set(retrieved_ids)
    missing_citations = tuple(
        dict.fromkeys(
            citation for citation in citations if citation not in available_citations
        )
    )
    if missing_citations:
        findings.append(
            ValidationFinding(
                code=ValidationFindingCode.CITATION_NOT_RETRIEVED,
                detail="The model cited IDs absent from retrieved candidates.",
                citation_ids=missing_citations,
            )
        )
    inline_citations = set(_INLINE_CITATION_PATTERN.findall(markdown))
    if inline_citations != declared_citations:
        findings.append(
            ValidationFinding(
                code=ValidationFindingCode.CITATION_DECLARATION_MISMATCH,
                detail=(
                    "Inline Markdown citations differed from the structured "
                    "citation list."
                ),
                citation_ids=tuple(
                    sorted(inline_citations.symmetric_difference(declared_citations))
                ),
            )
        )
    return tuple(findings)
