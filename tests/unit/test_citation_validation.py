"""Tests for the citation checks shared by policy Q&A and review answers."""

import pytest

from agentic_eval_toyapp.citation_validation import citation_findings
from agentic_eval_toyapp.models import ValidationFindingCode


def test_citation_that_was_not_retrieved_is_a_finding() -> None:
    findings = citation_findings(
        markdown="The limit is $80. [TRAVEL-001#2]",
        citations=("TRAVEL-001#2",),
        retrieved_ids=("TRAVEL-001#1",),
    )

    assert [finding.code for finding in findings] == [
        ValidationFindingCode.CITATION_NOT_RETRIEVED
    ]
    assert findings[0].citation_ids == ("TRAVEL-001#2",)


def test_duplicate_citations_are_a_finding() -> None:
    findings = citation_findings(
        markdown="The limit is $50. [TRAVEL-001#1]",
        citations=("TRAVEL-001#1", "TRAVEL-001#1"),
        retrieved_ids=("TRAVEL-001#1",),
    )

    assert [finding.code for finding in findings] == [
        ValidationFindingCode.DUPLICATE_CITATION
    ]
    assert findings[0].citation_ids == ("TRAVEL-001#1",)


@pytest.mark.parametrize(
    ("markdown", "citations", "expected_ids"),
    [
        ("The limit is $50.", ("TRAVEL-001#1",), ("TRAVEL-001#1",)),
        (
            "The limit is $50. [TRAVEL-001#1] [TRAVEL-001#2]",
            ("TRAVEL-001#1",),
            ("TRAVEL-001#2",),
        ),
    ],
)
def test_markdown_and_declared_citation_mismatch_is_a_finding(
    markdown: str, citations: tuple[str, ...], expected_ids: tuple[str, ...]
) -> None:
    findings = citation_findings(
        markdown=markdown,
        citations=citations,
        retrieved_ids=("TRAVEL-001#1", "TRAVEL-001#2"),
    )

    assert [finding.code for finding in findings] == [
        ValidationFindingCode.CITATION_DECLARATION_MISMATCH
    ]
    assert findings[0].citation_ids == expected_ids


def test_independent_findings_keep_their_order() -> None:
    findings = citation_findings(
        markdown="The limit is $80. [TRAVEL-001#1]",
        citations=("TRAVEL-001#2", "TRAVEL-001#2"),
        retrieved_ids=("TRAVEL-001#1",),
    )

    assert [finding.code for finding in findings] == [
        ValidationFindingCode.DUPLICATE_CITATION,
        ValidationFindingCode.CITATION_NOT_RETRIEVED,
        ValidationFindingCode.CITATION_DECLARATION_MISMATCH,
    ]


def test_consistent_or_empty_citations_have_no_findings() -> None:
    assert (
        citation_findings(
            markdown="The limit is $50. [TRAVEL-001#1]",
            citations=("TRAVEL-001#1",),
            retrieved_ids=("TRAVEL-001#1",),
        )
        == ()
    )
    assert citation_findings(markdown="Hello.", citations=(), retrieved_ids=()) == ()
