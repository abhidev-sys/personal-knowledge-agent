import pytest
from sqlalchemy import func, select

from app.core.exceptions import ConflictError, NotFoundError
from app.db.enums import RelationStatus
from app.db.models import KnowledgeRelation, RelationEvidence
from app.graph import service as graph

A = "Retrieval augmented generation combines search with language models. RAG reduces hallucination."
B = "A RAG pipeline uses retrieval to feed language models. Retrieval quality decides RAG answers."
PASTA = "Boil the pasta in salted water and add tomato sauce with fresh basil."
LOOSE = dict(threshold=0.1, min_shared_terms=2)


def count(session, model):
    return session.scalar(select(func.count()).select_from(model)) or 0


def test_generate_creates_a_suggestion_with_evidence(db_session, owner, service):
    a = service.create_note(owner.id, "A", A).source
    service.create_note(owner.id, "B", B)
    service.create_note(owner.id, "Pasta", PASTA)
    report = graph.generate_for_source(db_session, owner.id, a.id, **LOOSE)
    assert len(report.created) == 1
    (relation,) = db_session.scalars(select(KnowledgeRelation)).all()
    assert relation.status is RelationStatus.CANDIDATE
    (evidence,) = db_session.scalars(select(RelationEvidence)).all()
    assert "RAG reduces hallucination" not in evidence.excerpt


def test_generating_again_does_not_duplicate(db_session, owner, service):
    a = service.create_note(owner.id, "A", A).source
    service.create_note(owner.id, "B", B)
    graph.generate_for_source(db_session, owner.id, a.id, **LOOSE)
    again = graph.generate_for_source(db_session, owner.id, a.id, **LOOSE)
    assert again.created == [] and again.already_known == 1
    assert count(db_session, KnowledgeRelation) == 1


def test_accept_confirms_and_a_decision_is_final(db_session, owner, service):
    a = service.create_note(owner.id, "A", A).source
    service.create_note(owner.id, "B", B)
    relation_id = graph.generate_for_source(db_session, owner.id, a.id, **LOOSE).created[0]
    assert graph.accept(db_session, owner.id, relation_id).status is RelationStatus.CONFIRMED
    with pytest.raises(ConflictError):
        graph.accept(db_session, owner.id, relation_id)
    with pytest.raises(ConflictError):
        graph.reject(db_session, owner.id, relation_id)


def test_rejected_pairs_are_never_suggested_again(db_session, owner, service):
    a = service.create_note(owner.id, "A", A).source
    service.create_note(owner.id, "B", B)
    relation_id = graph.generate_for_source(db_session, owner.id, a.id, **LOOSE).created[0]
    graph.reject(db_session, owner.id, relation_id)
    again = graph.generate_for_source(db_session, owner.id, a.id, **LOOSE)
    assert again.created == []
    assert graph.list_relations(db_session, owner.id)[0][0].relation.status is RelationStatus.DISMISSED


def test_other_users_sources_and_relations_are_invisible(db_session, owner, other_user, service):
    theirs = service.create_note(other_user.id, "Theirs", A).source
    service.create_note(other_user.id, "Theirs2", B)
    with pytest.raises(NotFoundError):
        graph.generate_for_source(db_session, owner.id, theirs.id, **LOOSE)
    relation_id = graph.generate_for_source(db_session, other_user.id, theirs.id, **LOOSE).created[0]
    with pytest.raises(NotFoundError):
        graph.accept(db_session, owner.id, relation_id)
    assert graph.list_relations(db_session, owner.id) == ([], 0)


def test_listing_filters_by_status(db_session, owner, service):
    a = service.create_note(owner.id, "A", A).source
    service.create_note(owner.id, "B", B)
    relation_id = graph.generate_for_source(db_session, owner.id, a.id, **LOOSE).created[0]
    graph.accept(db_session, owner.id, relation_id)
    assert graph.list_relations(db_session, owner.id, status=RelationStatus.CANDIDATE) == ([], 0)
    views, total = graph.list_relations(db_session, owner.id, status=RelationStatus.CONFIRMED)
    assert total == 1 and views[0].title_a and views[0].title_b