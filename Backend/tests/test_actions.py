import pytest

from app.agent import actions
from app.core.exceptions import ConflictError, InvalidInputError, NotFoundError
from app.db.models import AgentProposal
from app.memory.service import MemoryService
from app.db.enums import MemoryType


def test_propose_stores_but_does_not_run(db_session, settings, owner, service):
    proposal = actions.propose(db_session, settings, owner.id, "add_note", {"content": "hello world"})
    assert proposal.status == "pending"
    assert service.list_sources(owner.id)[0] == [] if hasattr(service, "list_sources") else True
    from sqlalchemy import func, select
    from app.db.models import Source

    assert db_session.scalar(select(func.count()).select_from(Source)) == 0


def test_unknown_action_is_refused(db_session, settings, owner):
    with pytest.raises(InvalidInputError):
        actions.propose(db_session, settings, owner.id, "delete_everything", {})


def test_extra_argument_is_refused(db_session, settings, owner):
    with pytest.raises(InvalidInputError):
        actions.propose(db_session, settings, owner.id, "add_note", {"content": "x", "owner_id": "other"})


def test_dangerous_bookmark_is_refused_at_proposal(db_session, settings, owner):
    with pytest.raises(Exception):
        actions.propose(db_session, settings, owner.id, "save_bookmark", {"url": "http://localhost/"})


def test_confirm_runs_once_and_second_confirm_is_refused(db_session, settings, owner):
    proposal = actions.propose(db_session, settings, owner.id, "add_note", {"content": "a note to save"})
    done = actions.confirm(db_session, settings, owner.id, proposal.id)
    assert done.status == "executed" and done.result["created"] is True
    with pytest.raises(ConflictError):
        actions.confirm(db_session, settings, owner.id, proposal.id)


def test_cancel_prevents_execution(db_session, settings, owner):
    proposal = actions.propose(db_session, settings, owner.id, "add_note", {"content": "nope"})
    actions.cancel(db_session, owner.id, proposal.id)
    with pytest.raises(ConflictError):
        actions.confirm(db_session, settings, owner.id, proposal.id)


def test_another_user_cannot_confirm_or_cancel(db_session, settings, owner, other_user):
    proposal = actions.propose(db_session, settings, owner.id, "add_note", {"content": "mine"})
    with pytest.raises(NotFoundError):
        actions.confirm(db_session, settings, other_user.id, proposal.id)
    with pytest.raises(NotFoundError):
        actions.cancel(db_session, other_user.id, proposal.id)


def test_expired_proposal_cannot_run(db_session, settings, owner):
    from datetime import timedelta

    from app.db.types import utcnow

    proposal = actions.propose(db_session, settings, owner.id, "add_note", {"content": "late"})
    proposal.expires_at = utcnow() - timedelta(minutes=1)
    db_session.commit()
    with pytest.raises(ConflictError):
        actions.confirm(db_session, settings, owner.id, proposal.id)


def test_update_memory_goes_through_versioning(db_session, settings, owner):
    memory = MemoryService(db_session, settings).remember(
        owner.id, memory_type=MemoryType.FACT, statement="The user's city is Bhopal."
    ).memory
    proposal = actions.propose(
        db_session, settings, owner.id, "update_memory",
        {"memory_id": str(memory.id), "statement": "The user's city is Indore."},
    )
    actions.confirm(db_session, settings, owner.id, proposal.id)
    history = MemoryService(db_session, settings).history(owner.id, memory.id)
    assert [h.version for h in history] == [1, 2]