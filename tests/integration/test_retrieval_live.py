"""Opt-in checks for the pinned SentenceTransformer and FAISS index."""

from collections.abc import Iterator

import anyio
import pytest
from anyio import CapacityLimiter

from agentic_eval_toyapp.config import AppSettings
from agentic_eval_toyapp.embeddings import SentenceTransformerEmbeddingProvider
from agentic_eval_toyapp.models import RetrievedChunk
from agentic_eval_toyapp.retrieval import AsyncRetriever, FaissRetriever, load_corpus


@pytest.fixture(scope="module")
def live_retriever() -> Iterator[FaissRetriever]:
    """Download/load the pinned model and build the real corpus index once."""
    settings = AppSettings()
    provider = SentenceTransformerEmbeddingProvider(
        model_id=settings.embedding_model_id,
        revision=settings.embedding_model_revision,
        device=settings.embedding_device,
        cache_dir=settings.embedding_cache_dir,
    )
    yield FaissRetriever(
        corpus=load_corpus(),
        embedding_provider=provider,
        default_top_k=settings.retrieval_top_k,
        minimum_similarity=settings.retrieval_min_similarity,
    )


@pytest.mark.live
@pytest.mark.parametrize(
    ("query", "expected_document_id"),
    [
        ("Can someone who just joined work away from the office?", "FLEX-001"),
        (
            "What details does a receipt need to show for an expense claim?",
            "EXPENSE-001",
        ),
        ("Do I need a manager sign-off for a large expense claim?", "EXPENSE-001"),
        (
            "What should I do if I think my account has been compromised?",
            "SECURITY-001",
        ),
        ("May I paste sensitive information into a public chatbot?", "DATA-001"),
        (
            "Does the organisation pay for a second certification attempt?",
            "LEARNING-001",
        ),
        (
            "I have been ill for three workdays. What proof do I need?",
            "SICK-001",
        ),
        (
            "Can I use the remote-work allowance for my monthly internet bill?",
            "EQUIPMENT-001",
        ),
        (
            "I need to take my parent to a medical appointment. Which leave applies?",
            "CARE-001",
        ),
        (
            "How much leave does a supporting caregiver receive for a new child?",
            "PARENTAL-001",
        ),
        (
            "Does time fixing an incident while on call count as overtime?",
            "OVERTIME-001",
        ),
        (
            "Can I carry unused sick leave into next year?",
            "SICK-001",
        ),
        (
            "Can I claim a restaurant bill that includes alcohol?",
            "EXPENSE-001",
        ),
    ],
)
def test_pinned_model_retrieves_expected_policy(
    live_retriever: FaissRetriever,
    query: str,
    expected_document_id: str,
) -> None:
    """Natural paraphrases should rank the reviewed policy first."""
    results = live_retriever.search(query, top_k=1)

    assert results
    assert results[0].document_id == expected_document_id


@pytest.mark.live
@pytest.mark.parametrize(
    ("query", "top_k"),
    [
        ("When must my MC be issued?", 3),
        ("Was my medical certificate issued too late?", 3),
        # These are searches the live MC reviewer made on 10 December 2026,
        # with the number of passages it asked for. Before SICK-001#8 was
        # reworded to name the issue date, neither search returned it.
        (
            "Northstar Sick Leave Policy medical certificate requirements for "
            "sick leave, including required practitioner details, issue date, "
            "unfit period, and submission timing for absence 1 March 2027 to "
            "3 March 2027",
            8,
        ),
        (
            "Northstar Sick Leave Policy medical certificate requirements "
            "certificate issue date coverage period submission timing and "
            "working days public holidays Singapore",
            3,
        ),
    ],
)
def test_pinned_model_retrieves_the_mc_issue_date_rule(
    live_retriever: FaissRetriever,
    query: str,
    top_k: int,
) -> None:
    """An MC review that asks about the issue date must get that rule back."""
    results = live_retriever.search(query, top_k=top_k)

    assert "SICK-001#8" in {result.chunk_id for result in results}


@pytest.mark.live
@pytest.mark.parametrize(
    ("query", "expected_chunk_ids"),
    [
        (
            "Can I paste Restricted information into an approved AI assistant?",
            {"AI-001#1", "DATA-001#2"},
        ),
        (
            "Do I need a receipt for a S$30 taxi fare on a business trip?",
            {"EXPENSE-001#1", "TRAVEL-001#4"},
        ),
        (
            "Can I use my learning budget for a gym membership?",
            {"LEARNING-001#1", "WELLBEING-001#1"},
        ),
    ],
)
def test_pinned_model_retrieves_overlapping_policy_evidence(
    live_retriever: FaissRetriever,
    query: str,
    expected_chunk_ids: set[str],
) -> None:
    """Top-three candidates should retain both sides of reviewed policy overlaps."""
    results = live_retriever.search(query, top_k=3)

    assert expected_chunk_ids <= {result.chunk_id for result in results}


@pytest.mark.live
@pytest.mark.anyio
async def test_fifty_concurrent_real_searches_match_serial_results(
    live_retriever: FaissRetriever,
) -> None:
    """The single slot must serialise real searches without errors or drift."""
    queries = [
        "Can someone who just joined work away from the office?",
        "What details does a receipt need to show for an expense claim?",
        "Does a medical certificate have to show the clinic's name?",
        "What should I do if I think my account has been compromised?",
        "May I paste sensitive information into a public chatbot?",
    ] * 10
    serial = [live_retriever.search(query) for query in queries]
    adapter = AsyncRetriever(live_retriever, CapacityLimiter(1))
    concurrent: list[tuple[RetrievedChunk, ...] | None] = [None] * len(queries)

    async def run(index: int) -> None:
        concurrent[index] = await adapter.search(queries[index])

    async with anyio.create_task_group() as group:
        for index in range(len(queries)):
            group.start_soon(run, index)

    assert concurrent == serial
