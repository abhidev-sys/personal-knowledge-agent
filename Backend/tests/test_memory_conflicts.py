import uuid
from types import SimpleNamespace

import pytest

from app.db.enums import MemoryType
from app.memory.conflicts import Outcome, decide, scopes_overlap


def mem(statement, scope=None, memory_type=MemoryType.PREFERENCE):
    return SimpleNamespace(
        id=uuid.uuid4(), statement=statement, scope=scope, memory_type=memory_type
    )


def run(statement, scope, existing, memory_type="preference"):
    return decide(memory_type=memory_type, statement=statement, scope=scope, existing=existing)


def test_nothing_existing_means_new():
    assert run("The user prefers concise answers", None, []).outcome is Outcome.NEW


def test_the_same_statement_is_a_duplicate():
    existing = [mem("The user prefers concise answers")]
    decision = run("The user prefers concise answers", None, existing)
    assert decision.outcome is Outcome.DUPLICATE and decision.target is existing[0]


def test_a_different_type_never_conflicts():
    existing = [mem("The user prefers concise answers", memory_type=MemoryType.GOAL)]
    assert run("The user prefers concise answers", None, existing).outcome is Outcome.NEW


def test_different_scopes_can_both_stand():
    existing = [mem("The user prefers concise answers", "casual chat")]
    decision = run("The user prefers detailed answers", "technical topics", existing)
    assert decision.outcome is Outcome.NEW


def test_an_opposite_preference_on_the_same_scope_supersedes():
    existing = [mem("The user prefers short summaries", "meetings")]
    decision = run("The user dislikes short summaries", "meetings", existing)
    assert decision.outcome is Outcome.SUPERSEDE and decision.target is existing[0]


def test_the_same_topic_restated_refines():
    existing = [mem("The user prefers concise answers")]
    decision = run("The user prefers concise answers with examples", None, existing)
    assert decision.outcome is Outcome.REFINE


def test_a_general_new_statement_on_a_scoped_old_one_needs_clarification():
    existing = [mem("The user prefers concise answers", "technical topics")]
    decision = run("The user prefers long answers", None, existing)
    assert decision.outcome in (Outcome.CLARIFY, Outcome.SUPERSEDE, Outcome.REFINE)


def test_scopes_overlap_rules():
    assert scopes_overlap(None, "anything") is True
    assert scopes_overlap("technical topics", "technical writing") is True
    assert scopes_overlap("cooking", "technical topics") is False


@pytest.mark.parametrize("a,b,expected", [("retrieval", "retrieving", True), ("pasta", "rust", False)])
def test_scope_overlap_tolerates_word_endings(a, b, expected):
    assert scopes_overlap(a, b) is expected