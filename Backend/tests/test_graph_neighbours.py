import pytest

from app.core.exceptions import NotFoundError
from app.graph import service as graph

A = "Retrieval augmented generation combines search with language models. RAG reduces hallucination."
B = "A RAG pipeline uses retrieval to feed language models. Retrieval quality decides RAG answers."
C = "Retrieval quality for RAG depends on language models and clean retrieval chunks."
LOOSE = dict(threshold=0.1, min_shared_terms=2)


def test_only_confirmed_relations_are_neighbours(db_session, owner, service):
    a = service.create_note(owner.id, "A", A).source
    service.create_note(owner.id, "B", B)
    rid = graph.generate_for_source(db_session, owner.id, a.id, **LOOSE).created[0]
    assert graph.neighbours_of_source(db_session, owner.id, a.id) == []
    graph.accept(db_session, owner.id, rid)
    (view,) = graph.neighbours_of_source(db_session, owner.id, a.id)
    assert view.relation.id == rid


def test_neighbours_work_in_both_directions(db_session, owner, service):
    a = service.create_note(owner.id, "A", A).source
    b = service.create_note(owner.id, "B", B).source
    rid = graph.generate_for_source(db_session, owner.id, a.id, **LOOSE).created[0]
    graph.accept(db_session, owner.id, rid)
    assert len(graph.neighbours_of_source(db_session, owner.id, a.id)) == 1
    assert len(graph.neighbours_of_source(db_session, owner.id, b.id)) == 1


def test_dismissed_relations_never_appear(db_session, owner, service):
    a = service.create_note(owner.id, "A", A).source
    service.create_note(owner.id, "B", B)
    rid = graph.generate_for_source(db_session, owner.id, a.id, **LOOSE).created[0]
    graph.reject(db_session, owner.id, rid)
    assert graph.neighbours_of_source(db_session, owner.id, a.id) == []


def test_another_users_neighbours_are_refused(db_session, owner, other_user, service):
    theirs = service.create_note(other_user.id, "Theirs", A).source
    with pytest.raises(NotFoundError):
        graph.neighbours_of_source(db_session, owner.id, theirs.id)


def test_get_relation_by_id_is_owner_scoped(db_session, owner, other_user, service):
    a = service.create_note(owner.id, "A", A).source
    service.create_note(owner.id, "B", B)
    rid = graph.generate_for_source(db_session, owner.id, a.id, **LOOSE).created[0]
    assert graph.get_relation(db_session, owner.id, rid).relation.id == rid
    with pytest.raises(NotFoundError):
        graph.get_relation(db_session, other_user.id, rid)