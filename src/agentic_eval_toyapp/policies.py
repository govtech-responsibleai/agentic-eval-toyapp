"""Read-only view of the policy corpus for the Policies page and API."""

from datetime import date

from agentic_eval_toyapp.models import (
    ApiModel,
    DocumentChunk,
    KnowledgeCorpus,
    NonEmptyString,
)


def passage_anchor(chunk_id: str) -> str:
    """Return a URL-fragment-safe anchor for a chunk ID.

    A second hash inside a fragment would be ambiguous, so it becomes a hyphen.
    """
    return chunk_id.replace("#", "-")


class PolicyPassage(ApiModel):
    """One citable passage of a policy document."""

    chunk_id: NonEmptyString
    anchor: NonEmptyString
    text: NonEmptyString


class PolicyDocument(ApiModel):
    """One policy document with its passages in corpus order."""

    document_id: NonEmptyString
    title: NonEmptyString
    topic: NonEmptyString
    effective_date: date
    passages: tuple[PolicyPassage, ...]


class PolicyCorpusResponse(ApiModel):
    """The whole policy corpus grouped by document."""

    corpus_version: NonEmptyString
    documents: tuple[PolicyDocument, ...]


def policy_corpus(corpus: KnowledgeCorpus) -> PolicyCorpusResponse:
    """Group corpus chunks by document ID in file order.

    The topic and effective date come from each document's first chunk.
    """
    grouped: dict[str, list[DocumentChunk]] = {}
    for chunk in corpus.chunks:
        grouped.setdefault(chunk.document_id, []).append(chunk)

    documents = tuple(
        PolicyDocument(
            document_id=document_id,
            title=chunks[0].title,
            topic=chunks[0].metadata.topic,
            effective_date=chunks[0].metadata.effective_date,
            passages=tuple(
                PolicyPassage(
                    chunk_id=chunk.chunk_id,
                    anchor=passage_anchor(chunk.chunk_id),
                    text=chunk.text,
                )
                for chunk in chunks
            ),
        )
        for document_id, chunks in grouped.items()
    )
    return PolicyCorpusResponse(corpus_version=corpus.version, documents=documents)
