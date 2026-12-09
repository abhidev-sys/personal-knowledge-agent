import uuid
from collections.abc import Sequence

import pytest
from sqlalchemy import select

from app.answering.service import AnswerService
from app.db.enums import AnswerStatus, MemoryStatus, MemoryType
from app.db.models import MessageMemory, User
from app.ingestion.storage import FileStorage
from app.memory.retrieval import relevant_memories
from app.memory.service import MemoryService
from app.providers.embeddings import HashingEmbedder
from app.providers.llm import LLMMessage, LLMResponse
from app.retrieval.service import SearchService
from app.services.ingestion_service import IngestionService

RAG = (
    "Retrieval augmented generation (RAG) lets a model answer questions using "
    "retrieved passages from your saved notes instead of relying only on model weights."
)
QUESTION = "What is retrieval augmented generation?"


class ScriptedLLM:
    provider_name = "test"
    model_id = "scripted"
    is_external = False

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[list[LLMMessage]] = []

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        timeout_seconds: float = 30.0,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        return LLMResponse(text=self.reply, model=self.model_id)


@pytest.fixture
def owner(db_session):
    user = User(email=f"{uuid.uuid4().hex[:10]}@example.com")
    db_session.add(user)
    db_session.flush()
    return user


@pytest.fixture
def service(db_session, settings, tmp_path):
    return IngestionService(
        db_session,
        settings,
        storage=FileStorage(tmp_path),
        embedder=HashingEmbedder(),
    )


@pytest.fixture
def answerer(db_session, settings):
    def _make(llm: ScriptedLLM) -> AnswerService:
        retrieval = SearchService(db_session, settings, embedder=HashingEmbedder())
        return AnswerService(db_session, settings, searcher=retrieval, llm=llm)

    return _make


def active(
    memory_service: MemoryService,
    owner: User,
    statement: str,
    memory_type: MemoryType = MemoryType.PREFERENCE,
    scope: str | None = None,
):
    memory = memory_service.remember(
        owner.id, memory_type=memory_type, statement=statement, scope=scope
    ).memory
    return (
        memory_service.confirm(owner.id, memory.id)
        if memory.status is MemoryStatus.CANDIDATE
        else memory
    )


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


def test_insufficient_evidence_does_not_fabricate_from_memories(
    answerer, db_session, settings, owner
):
    active(
        MemoryService(db_session, settings),
        owner,
        "The user prefers concise retrieval augmented generation answers.",
        scope="retrieval augmented generation",
    )
    llm = ScriptedLLM("Should never be called.")
    result = answerer(llm).ask(owner.id, QUESTION)
    assert result.status is AnswerStatus.INSUFFICIENT_EVIDENCE
    assert llm.calls == []
    assert result.citations == []


def test_saved_message_records_which_memories_were_used(
    answerer, service, db_session, settings, owner
):
    service.create_note(owner.id, "RAG", RAG)
    memory = active(
        MemoryService(db_session, settings),
        owner,
        "The user prefers concise retrieval augmented generation answers.",
        scope="retrieval augmented generation",
    )
    llm = ScriptedLLM("Retrieval augmented generation (RAG) lets a model use your notes [1].")
    result = answerer(llm).ask(owner.id, QUESTION)
    assert result.message_id is not None
    links = db_session.scalars(
        select(MessageMemory).where(MessageMemory.message_id == result.message_id)
    ).all()
    assert [link.memory_id for link in links] == [memory.id]
