import pytest
from sqlalchemy import select

from app.answering.service import AnswerService
from app.db.enums import AnswerStatus, MemoryMode, MemoryStatus, MemoryType
from app.db.models import MessageMemory, UserSettings
from app.memory.retrieval import relevant_memories
from app.memory.service import MemoryService
from app.providers.embeddings import HashingEmbedder
from app.providers.llm import ScriptedLLM
from app.retrieval.service import SearchService

RAG = "Retrieval augmented generation (RAG) lets a model use your notes."
QUESTION = "What is retrieval augmented generation?"


@pytest.fixture
def answerer(db_session, settings):
    def build(llm):
        searcher = SearchService(db_session, settings, embedder=HashingEmbedder())
        return AnswerService(db_session, settings, searcher=searcher, llm=llm)

    return build


def active(memory_service, owner, statement, memory_type=MemoryType.PREFERENCE, scope=None):
    memory = memory_service.remember(
        owner.id, memory_type=memory_type, statement=statement, scope=scope
    ).memory
    return (
        memory_service.confirm(owner.id, memory.id)
        if memory.status is MemoryStatus.CANDIDATE
        else memory
    )


def test_only_active_memories_are_relevant(db_session, settings, owner):
    svc = MemoryService(db_session, settings)
    svc.remember(
        owner.id,
        memory_type=MemoryType.PREFERENCE,
        statement="The user prefers concise retrieval answers.",
    )
    assert relevant_memories(db_session, settings, owner.id, "retrieval answers") == []
    active(svc, owner, "The user prefers concise retrieval answers.", scope="retrieval")
    assert len(relevant_memories(db_session, settings, owner.id, "retrieval answers")) == 1


def test_unrelated_memories_are_not_used(db_session, settings, owner):
    svc = MemoryService(db_session, settings)
    active(svc, owner, "The user's city is Bhopal.", MemoryType.FACT)
    assert relevant_memories(db_session, settings, owner.id, "retrieval augmented generation") == []


def test_a_general_style_preference_is_used_for_style_questions(db_session, settings, owner):
    svc = MemoryService(db_session, settings)
    active(svc, owner, "The user prefers concise answers.")
    found = relevant_memories(
        db_session, settings, owner.id, "How should you answer this, concisely?"
    )
    assert len(found) == 1


def test_memory_limit_is_respected(db_session, settings, owner):
    svc = MemoryService(db_session, settings)
    statements = [
        "The user builds retrieval systems in Python.",
        "The user deploys retrieval services on Linux.",
        "The user benchmarks retrieval latency daily.",
        "The user documents retrieval pipelines clearly.",
    ]
    for stmt in statements:
        active(svc, owner, stmt, memory_type=MemoryType.FACT)
    found = relevant_memories(db_session, settings, owner.id, "retrieval", limit=2)
    assert len(found) == 2


def test_the_model_sees_memories_in_their_own_block_and_answer_lists_them(
    answerer, service, db_session, settings, owner
):
    service.create_note(owner.id, "RAG", RAG)
    active(
        MemoryService(db_session, settings),
        owner,
        "The user prefers concise retrieval augmented generation answers.",
        scope="retrieval augmented generation",
    )
    llm = ScriptedLLM("Retrieval augmented generation (RAG) lets a model use your notes [1].")
    result = answerer(llm).ask(owner.id, QUESTION)
    assert result.status is AnswerStatus.ANSWERED
    assert len(result.memories_used) == 1
    user_prompt = next(m.content for m in llm.calls[0] if m.role == "user")
    assert "REMEMBERED PREFERENCES" in user_prompt
    assert "concise retrieval augmented generation answers" in user_prompt
    assert user_prompt.index("REMEMBERED PREFERENCES") > user_prompt.index("SOURCES:")


def test_a_memory_is_never_cited_as_a_source(answerer, service, db_session, settings, owner):
    service.create_note(owner.id, "RAG", RAG)
    active(
        MemoryService(db_session, settings),
        owner,
        "The user prefers concise retrieval answers.",
        scope="retrieval",
    )
    result = answerer(ScriptedLLM("RAG lets a model use notes [1].")).ask(owner.id, QUESTION)
    assert all(c.source_title != "REMEMBERED PREFERENCES" for c in result.citations)
    assert len(result.citations) == 1


def test_memory_can_be_switched_off_per_question(answerer, service, db_session, settings, owner):
    service.create_note(owner.id, "RAG", RAG)
    active(
        MemoryService(db_session, settings),
        owner,
        "The user prefers concise retrieval answers.",
        scope="retrieval",
    )
    llm = ScriptedLLM("RAG lets a model use notes [1].")
    result = answerer(llm).ask(owner.id, QUESTION, use_memory=False)
    assert result.memories_used == []
    user_prompt = next(m.content for m in llm.calls[0] if m.role == "user")
    assert "REMEMBERED PREFERENCES" not in user_prompt


def test_memory_mode_off_means_no_memory_is_used(answerer, service, db_session, settings, owner):
    service.create_note(owner.id, "RAG", RAG)
    active(
        MemoryService(db_session, settings),
        owner,
        "The user prefers concise retrieval answers.",
        scope="retrieval",
    )
    db_session.add(UserSettings(user_id=owner.id, memory_mode=MemoryMode.OFF))
    db_session.commit()
    result = answerer(ScriptedLLM("RAG lets a model use notes [1].")).ask(owner.id, QUESTION)
    assert result.memories_used == []


def test_saved_message_records_which_memories_were_used(answerer, service, db_session, settings, owner):
    service.create_note(owner.id, "RAG", RAG)
    memory = active(
        MemoryService(db_session, settings),
        owner,
        "The user prefers concise retrieval augmented generation answers.",
        scope="retrieval augmented generation",
    )
    result = answerer(ScriptedLLM("RAG lets a model use notes [1].")).ask(owner.id, QUESTION)
    links = db_session.scalars(
        select(MessageMemory).where(MessageMemory.message_id == result.message_id)
    ).all()
    assert [link.memory_id for link in links] == [memory.id]