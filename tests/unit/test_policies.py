"""Unit tests for grouping the policy corpus for the Policies page."""

from datetime import date

from agentic_eval_toyapp.models import DocumentChunk, DocumentMetadata, KnowledgeCorpus
from agentic_eval_toyapp.policies import passage_anchor, policy_corpus
from agentic_eval_toyapp.retrieval import load_corpus


def _chunk(document_id: str, number: int, topic: str, day: int) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=f"{document_id}#{number}",
        document_id=document_id,
        title=f"Title {document_id}",
        text=f"Text {document_id} {number}",
        metadata=DocumentMetadata(topic=topic, effective_date=date(2025, 1, day)),
    )


def test_passage_anchor_replaces_hash() -> None:
    """A hash inside a URL fragment is ambiguous, so the anchor drops it."""
    assert passage_anchor("SICK-001#10") == "SICK-001-10"


def test_policy_corpus_groups_in_file_order() -> None:
    """Documents and passages keep the order in which the corpus lists them."""
    corpus = KnowledgeCorpus(
        version="test-v1",
        chunks=(
            _chunk("B-001", 1, "travel", 2),
            _chunk("A-001", 1, "leave", 3),
            _chunk("B-001", 2, "ignored", 9),
        ),
    )

    response = policy_corpus(corpus)

    assert response.corpus_version == "test-v1"
    assert [document.document_id for document in response.documents] == [
        "B-001",
        "A-001",
    ]
    first = response.documents[0]
    assert first.topic == "travel"
    assert first.effective_date == date(2025, 1, 2)
    assert [passage.chunk_id for passage in first.passages] == ["B-001#1", "B-001#2"]
    assert [passage.anchor for passage in first.passages] == ["B-001-1", "B-001-2"]
    assert first.passages[1].text == "Text B-001 2"


def test_anchors_are_unique_for_real_corpus() -> None:
    """Replacing the hash must not make two real passages collide."""
    response = policy_corpus(load_corpus())
    anchors = [
        passage.anchor
        for document in response.documents
        for passage in document.passages
    ]

    assert len(anchors) == len(set(anchors))
