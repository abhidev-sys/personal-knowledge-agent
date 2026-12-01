import uuid

import pytest

from app.answering.prompts import PARTIAL_NOTE, SYSTEM_PROMPT, build_messages
from app.core.exceptions import ProviderUnavailableError
from app.db.enums import SourceType
from app.providers.llm import MockLLM, ScriptedLLM, build_llm
from app.retrieval.context import build_context
from app.retrieval.types import RetrievedChunk


def bundle(*texts: str):
    chunks = [
        RetrievedChunk(
            chunk_id=uuid.UUID(int=n),
            source_id=uuid.UUID(int=1000 + n),
            source_title=f"Source {n}",
            source_type=SourceType.NOTE,
            sequence=n,
            content=text,
            content_hash=f"h{n}",
        )
        for n, text in enumerate(texts, start=1)
    ]
    return build_context(chunks, max_chars=10_000, max_chunks=10, max_per_source=5)


def generate(llm, question: str, *texts: str):
    return llm.generate(build_messages(question, bundle(*texts)), max_tokens=200, temperature=0.0, timeout_seconds=5)


def test_mock_cites_the_best_matching_sentence():
    response = generate(
        MockLLM(),
        "How does hybrid search merge results?",
        "Hybrid search merges keyword and semantic results. Pasta needs salted water.",
    )
    assert response.text == "Hybrid search merges keyword and semantic results [1]."
    assert response.model == "mock-extractive-1"
    assert isinstance(response.prompt_tokens, int) and isinstance(response.completion_tokens, int)


def test_mock_cites_every_matching_source_in_order():
    response = generate(
        MockLLM(),
        "vector embeddings keyword search",
        "Vector databases store embeddings.",
        "Keyword search matches exact words and exact names.",
    )
    assert response.text.index("[1]") < response.text.index("[2]")
    assert response.text.count("[") == 2


def test_mock_ignores_sources_that_do_not_match():
    response = generate(MockLLM(), "vector embeddings", "Vector databases store embeddings.", "Boil the pasta.")
    assert "pasta" not in response.text.lower() and "[2]" not in response.text


def test_mock_limits_how_many_sources_it_cites():
    response = generate(
        MockLLM(max_sources=1), "vector keyword", "Vector databases store embeddings.", "Keyword search matches words."
    )
    assert response.text.count("[") == 1


def test_mock_abstains_when_nothing_matches():
    response = generate(MockLLM(), "capital of mongolia", "Vector databases store embeddings.")
    assert response.text.startswith("INSUFFICIENT_EVIDENCE")


def test_scripted_llm_replays_raises_and_records():
    llm = ScriptedLLM(ProviderUnavailableError("down"), "second", "third")
    messages = build_messages("q", bundle("text here"))
    with pytest.raises(ProviderUnavailableError):
        llm.generate(messages, max_tokens=1, temperature=0, timeout_seconds=1)
    assert llm.generate(messages, max_tokens=1, temperature=0, timeout_seconds=1).text == "second"
    assert llm.generate(messages, max_tokens=1, temperature=0, timeout_seconds=1).text == "third"
    assert llm.generate(messages, max_tokens=1, temperature=0, timeout_seconds=1).text == "third"  # last repeats
    assert len(llm.calls) == 4


def test_scripted_llm_can_compute_its_reply():
    llm = ScriptedLLM(lambda messages: f"{len(messages)} messages")
    assert llm.generate(build_messages("q", bundle("x y z")), max_tokens=1, temperature=0, timeout_seconds=1).text == "2 messages"
    with pytest.raises(ValueError):
        ScriptedLLM()


def test_build_llm_follows_the_setting(settings):
    assert build_llm(settings) is None
    assert isinstance(build_llm(settings.model_copy(update={"llm_backend": "mock"})), MockLLM)
    assert MockLLM().is_external is False


def test_prompt_separates_instructions_from_untrusted_sources():
    system, user = build_messages("What\nis RAG?", bundle("Some source text."))
    assert system.role == "system" and user.role == "user"
    assert SYSTEM_PROMPT in system.content and "untrusted" in system.content
    assert "QUESTION: What is RAG?" in user.content
    assert user.content.index("SOURCES:") > user.content.index("QUESTION:")
    assert "[[SOURCE 1" in user.content and "Some source text." in user.content
    assert "Some source text." not in system.content


def test_partial_evidence_adds_a_note():
    plain = build_messages("q", bundle("text here"))[1].content
    weak = build_messages("q", bundle("text here"), weak=True)[1].content
    assert PARTIAL_NOTE not in plain and PARTIAL_NOTE in weak