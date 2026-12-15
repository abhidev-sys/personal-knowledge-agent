from app.db.enums import AnswerStatus
from app.graph import service as graph
from app.graph.related import related_for_sources
from app.providers.embeddings import HashingEmbedder
from app.providers.llm import ScriptedLLM
from app.answering.service import AnswerService
from app.retrieval.service import SearchService

RAG = "Retrieval augmented generation combines search with language models. RAG reduces hallucination."
RAG2 = "A RAG pipeline uses retrieval to feed language models. Retrieval quality decides RAG answers."
PASTA = "Boil the pasta in salted water and add tomato sauce with fresh basil."
LOOSE = dict(threshold=0.1, min_shared_terms=2)


def test_related_sources_only_come_from_confirmed_relations(db_session, owner, service):
    a = service.create_note(owner.id, "RAG", RAG).source
    b = service.create_note(owner.id, "RAG pipeline", RAG2).source
    rid = graph.generate_for_source(db_session, owner.id, a.id, **LOOSE).created[0]
    assert related_for_sources(db_session, owner.id, [a.id]) == []
    graph.accept(db_session, owner.id, rid)
    found = related_for_sources(db_session, owner.id, [a.id])
    assert [r.source_id for r in found] == [b.id]


def test_cited_sources_are_not_repeated_as_related(db_session, owner, service):
    a = service.create_note(owner.id, "RAG", RAG).source
    service.create_note(owner.id, "RAG pipeline", RAG2)
    rid = graph.generate_for_source(db_session, owner.id, a.id, **LOOSE).created[0]
    graph.accept(db_session, owner.id, rid)
    found = related_for_sources(db_session, owner.id, [a.id], exclude={a.id})
    assert all(r.source_id != a.id for r in found)


def test_answer_carries_related_sources_separately_from_citations(db_session, settings, owner, service):
    a = service.create_note(owner.id, "RAG", RAG).source
    b = service.create_note(owner.id, "RAG pipeline", RAG2).source
    rid = graph.generate_for_source(db_session, owner.id, a.id, **LOOSE).created[0]
    graph.accept(db_session, owner.id, rid)
    answerer = AnswerService(
        db_session,
        settings,
        searcher=SearchService(db_session, settings, embedder=HashingEmbedder()),
        llm=ScriptedLLM("Retrieval augmented generation combines search with language models [1]."),
    )
    result = answerer.ask(owner.id, "What is retrieval augmented generation?")
    assert result.status is AnswerStatus.ANSWERED
    assert {c.source_id for c in result.citations} == {a.id}
    assert [r.source_id for r in result.related] == [b.id]