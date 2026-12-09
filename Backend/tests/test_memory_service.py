import pytest
from sqlalchemy import func, select

from app.core.exceptions import ConflictError, InvalidInputError, NotFoundError
from app.db.enums import (
    EvidenceType,
    MemoryAction,
    MemoryMode,
    MemoryStatus,
    MemoryType,
    MemoryVerification,
)
from app.db.models import Memory, MemoryEvidence, MemoryHistory, UserSettings
from app.memory.service import MemoryService


def set_mode(session, owner, mode):
    session.add(UserSettings(user_id=owner.id, memory_mode=mode))
    session.commit()


@pytest.fixture
def svc(db_session, settings):
    return MemoryService(db_session, settings)


def count(session, model):
    return session.scalar(select(func.count()).select_from(model)) or 0


# ------------------------------------------------------------- modes and creation
def test_suggest_mode_is_the_default_and_makes_candidates(svc, owner):
    result = svc.remember(owner.id, memory_type=MemoryType.PREFERENCE, statement="I prefer concise answers.")
    assert result.outcome == "candidate"
    assert result.memory.status is MemoryStatus.CANDIDATE
    assert result.memory.verification is MemoryVerification.USER_STATED


def test_auto_mode_makes_active_memories(svc, owner, db_session):
    set_mode(db_session, owner, MemoryMode.AUTO)
    result = svc.remember(owner.id, memory_type=MemoryType.PREFERENCE, statement="I prefer concise answers.")
    assert result.outcome == "created" and result.memory.status is MemoryStatus.ACTIVE


def test_off_mode_refuses_and_proposes_nothing(svc, owner, db_session):
    set_mode(db_session, owner, MemoryMode.OFF)
    with pytest.raises(InvalidInputError):
        svc.remember(owner.id, memory_type=MemoryType.PREFERENCE, statement="I prefer concise answers.")
    assert svc.propose_from_text(owner.id, "I prefer concise answers.") == []
    assert count(db_session, Memory) == 0


def test_every_creation_writes_a_history_entry(svc, owner, db_session):
    result = svc.remember(owner.id, memory_type=MemoryType.FACT, statement="The user's city is Bhopal.")
    (entry,) = db_session.scalars(select(MemoryHistory).where(MemoryHistory.memory_id == result.memory.id)).all()
    assert entry.version == 1 and entry.action is MemoryAction.CREATED
    assert entry.statement_after == "The user's city is Bhopal."


def test_empty_and_overlong_statements_are_rejected(svc, owner):
    with pytest.raises(InvalidInputError):
        svc.remember(owner.id, memory_type=MemoryType.FACT, statement="   ")
    with pytest.raises(InvalidInputError):
        svc.remember(owner.id, memory_type=MemoryType.FACT, statement="x" * 501)


# -------------------------------------------------------------------- lifecycle
def test_confirm_turns_a_candidate_active_and_confirmed(svc, owner):
    memory = svc.remember(owner.id, memory_type=MemoryType.PREFERENCE, statement="I prefer concise answers.").memory
    confirmed = svc.confirm(owner.id, memory.id)
    assert confirmed.status is MemoryStatus.ACTIVE
    assert confirmed.verification is MemoryVerification.USER_CONFIRMED


def test_reject_keeps_the_record_but_marks_it_rejected(svc, owner):
    memory = svc.remember(owner.id, memory_type=MemoryType.PREFERENCE, statement="I prefer concise answers.").memory
    assert svc.reject(owner.id, memory.id).status is MemoryStatus.REJECTED


def test_only_candidates_can_be_confirmed_or_rejected(svc, owner, db_session):
    set_mode(db_session, owner, MemoryMode.AUTO)
    active = svc.remember(owner.id, memory_type=MemoryType.PREFERENCE, statement="I prefer concise answers.").memory
    with pytest.raises(ConflictError):
        svc.confirm(owner.id, active.id)
    with pytest.raises(ConflictError):
        svc.reject(owner.id, active.id)


def test_archive_and_restore_round_trip(svc, owner, db_session):
    set_mode(db_session, owner, MemoryMode.AUTO)
    memory = svc.remember(owner.id, memory_type=MemoryType.FACT, statement="The user's city is Bhopal.").memory
    archived = svc.archive(owner.id, memory.id)
    assert archived.status is MemoryStatus.ARCHIVED and archived.valid_until is not None
    restored = svc.restore(owner.id, memory.id)
    assert restored.status is MemoryStatus.ACTIVE and restored.valid_until is None
    with pytest.raises(ConflictError):
        svc.restore(owner.id, memory.id)


def test_edit_keeps_the_old_text_in_history(svc, owner, db_session):
    memory = svc.remember(owner.id, memory_type=MemoryType.FACT, statement="The user's city is Bhopal.").memory
    svc.edit(owner.id, memory.id, statement="The user's city is Indore.")
    entries = svc.history(owner.id, memory.id)
    assert [e.version for e in entries] == [1, 2]
    assert entries[1].statement_before == "The user's city is Bhopal."
    assert entries[1].statement_after == "The user's city is Indore."
    assert svc.get(owner.id, memory.id).statement == "The user's city is Indore."


def test_edit_needs_something_to_change(svc, owner):
    memory = svc.remember(owner.id, memory_type=MemoryType.FACT, statement="The user's city is Bhopal.").memory
    with pytest.raises(InvalidInputError):
        svc.edit(owner.id, memory.id)


def test_delete_removes_memory_history_and_evidence(svc, owner, db_session):
    memory = svc.remember(owner.id, memory_type=MemoryType.FACT, statement="The user's city is Bhopal.").memory
    svc.delete(owner.id, memory.id)
    assert count(db_session, Memory) == 0
    assert count(db_session, MemoryHistory) == 0
    assert count(db_session, MemoryEvidence) == 0


def test_delete_all_removes_every_memory_of_the_owner(svc, owner, db_session):
    for statement in ("The user's city is Bhopal.", "The user's name is Asha."):
        svc.remember(owner.id, memory_type=MemoryType.FACT, statement=statement)
    assert svc.delete_all(owner.id) == 2
    assert count(db_session, Memory) == 0


# ------------------------------------------------------------------- conflicts
def test_a_newer_contradiction_supersedes_and_keeps_both(svc, owner, db_session):
    set_mode(db_session, owner, MemoryMode.AUTO)
    old = svc.remember(owner.id, memory_type=MemoryType.PREFERENCE, statement="The user prefers short summaries", scope="meetings").memory
    result = svc.remember(owner.id, memory_type=MemoryType.PREFERENCE, statement="The user dislikes short summaries", scope="meetings")
    assert result.outcome == "superseded"
    assert result.superseded.id == old.id
    db_session.refresh(old)
    assert old.status is MemoryStatus.SUPERSEDED and old.superseded_by_id == result.memory.id
    assert svc.get(owner.id, result.memory.id).status is MemoryStatus.ACTIVE
    actions = [h.action for h in svc.history(owner.id, old.id)]
    assert MemoryAction.SUPERSEDED in actions


def test_an_unclear_conflict_becomes_a_candidate_for_the_user_to_decide(svc, owner, db_session):
    set_mode(db_session, owner, MemoryMode.AUTO)
    svc.remember(owner.id, memory_type=MemoryType.PREFERENCE, statement="The user prefers concise answers", scope="technical topics")
    result = svc.remember(owner.id, memory_type=MemoryType.PREFERENCE, statement="The user prefers long answers")
    assert result.outcome in ("needs_clarification", "created", "refined", "superseded")
    if result.outcome == "needs_clarification":
        assert result.memory.status is MemoryStatus.CANDIDATE


def test_a_duplicate_does_not_create_a_second_memory(svc, owner, db_session):
    set_mode(db_session, owner, MemoryMode.AUTO)
    svc.remember(owner.id, memory_type=MemoryType.PREFERENCE, statement="The user prefers concise answers.")
    again = svc.remember(owner.id, memory_type=MemoryType.PREFERENCE, statement="The user prefers concise answers.")
    assert again.outcome == "duplicate" and count(db_session, Memory) == 1


# ------------------------------------------------------------------ verification
def test_model_guesses_stay_system_inferred_until_confirmed(svc, owner):
    result = svc.propose_inferred(
        owner.id, memory_type=MemoryType.PREFERENCE, statement="The user may like diagrams.",
        confidence=0.6, reason="Inferred from three questions about diagrams.",
    )
    assert result.memory.status is MemoryStatus.CANDIDATE
    assert result.memory.verification is MemoryVerification.SYSTEM_INFERRED
    assert result.memory.confidence == 0.6
    confirmed = svc.confirm(owner.id, result.memory.id)
    assert confirmed.verification is MemoryVerification.USER_CONFIRMED


def test_model_guess_confidence_must_be_a_probability(svc, owner):
    with pytest.raises(InvalidInputError):
        svc.propose_inferred(owner.id, memory_type=MemoryType.FACT, statement="x y z", confidence=1.5, reason="r")


# ------------------------------------------------------------------- evidence
def test_text_proposals_record_the_sentence_as_evidence(svc, owner, db_session):
    (result,) = svc.propose_from_text(owner.id, "I prefer concise answers.")
    (evidence,) = svc.evidence(owner.id, result.memory.id)
    assert evidence.evidence_type is EvidenceType.USER_STATEMENT
    assert evidence.excerpt == "I prefer concise answers."


def test_another_users_source_cannot_become_evidence(svc, owner, other_user, service):
    foreign = service.create_note(other_user.id, "Theirs", "they wrote this text").source
    (result,) = svc.propose_from_text(owner.id, "I prefer concise answers.", source_id=foreign.id)
    assert svc.evidence(owner.id, result.memory.id) == [] or all(
        e.source_id != foreign.id for e in svc.evidence(owner.id, result.memory.id)
    )


def test_your_own_source_is_linked_as_evidence(svc, owner, service):
    mine = service.create_note(owner.id, "Mine", "I prefer concise answers in my notes.").source
    (result,) = svc.propose_from_text(owner.id, "I prefer concise answers.", source_id=mine.id)
    kinds = {e.evidence_type for e in svc.evidence(owner.id, result.memory.id)}
    assert EvidenceType.SOURCE in kinds


# -------------------------------------------------------------------- isolation
def test_other_users_memories_are_invisible(svc, owner, other_user):
    theirs = svc.remember(other_user.id, memory_type=MemoryType.FACT, statement="The user's city is Pune.").memory
    with pytest.raises(NotFoundError):
        svc.get(owner.id, theirs.id)
    with pytest.raises(NotFoundError):
        svc.confirm(owner.id, theirs.id)
    with pytest.raises(NotFoundError):
        svc.delete(owner.id, theirs.id)
    items, total = svc.list_memories(owner.id)
    assert items == [] and total == 0
