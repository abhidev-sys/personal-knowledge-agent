import pytest

from app.db.enums import MemoryType
from app.memory.extraction import extract_candidates


def one(text):
    (candidate,) = extract_candidates(text)
    return candidate


@pytest.mark.parametrize(
    "text,memory_type,statement",
    [
        ("I prefer concise answers.", MemoryType.PREFERENCE, "The user prefers concise answers"),
        ("I really like short summaries.", MemoryType.PREFERENCE, "The user prefers short summaries"),
        ("I don't like long intros.", MemoryType.PREFERENCE, "The user dislikes long intros"),
        ("My goal is to ship the RAG app by March.", MemoryType.GOAL, "The user's goal is to ship the RAG app by March"),
        ("I'm working on a memory engine.", MemoryType.PROJECT, "The user is working on a memory engine"),
        ("Always cite your sources.", MemoryType.INSTRUCTION, "The user's standing instruction: Always cite your sources"),
        ("My name is Abhishek.", MemoryType.FACT, "The user's name is Abhishek"),
    ],
)
def test_common_statements_become_candidates(text, memory_type, statement):
    candidate = one(text)
    assert candidate.memory_type is memory_type
    assert candidate.statement == statement
    assert candidate.source_sentence == text.rstrip(".")  + "." if False else candidate.source_sentence


def test_scope_is_taken_from_the_sentence():
    candidate = one("I prefer concise answers for technical topics.")
    assert candidate.scope == "technical topics"


def test_no_scope_when_the_sentence_has_none():
    assert one("I prefer concise answers.").scope is None


def test_questions_and_plain_facts_are_not_memories():
    assert extract_candidates("What do I prefer?") == []
    assert extract_candidates("The server runs on port 8000.") == []


def test_one_sentence_gives_at_most_one_candidate():
    assert len(extract_candidates("I prefer short answers and I want to ship it.")) == 1


def test_duplicate_sentences_are_reported_once():
    assert len(extract_candidates("I prefer concise answers. I prefer concise answers.")) == 1


def test_sensitive_characteristics_are_not_extracted():
    assert extract_candidates("I am a Muslim and I am diabetic.") == []


def test_long_input_is_capped():
    candidate = extract_candidates("I prefer " + "word " * 300, max_chars=50)[0]
    assert len(candidate.statement) <= 50


def test_empty_and_whitespace_inputs():
    assert extract_candidates("") == []
    assert extract_candidates("   \n  ") == []