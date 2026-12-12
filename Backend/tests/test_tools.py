import pytest

from app.agent.tools import TOOLS, run_tool
from app.core.exceptions import InvalidInputError


def test_only_the_allowlisted_tools_exist():
    assert set(TOOLS) == {"search_knowledge", "recall_memory", "list_history"}


def test_unknown_tool_is_refused(db_session, settings, owner):
    with pytest.raises(InvalidInputError):
        run_tool("delete_everything", {}, db_session, settings, owner.id)


@pytest.mark.parametrize(
    "name,args",
    [
        ("search_knowledge", {}),
        ("search_knowledge", {"query": "x", "owner_id": "someone-else"}),
        ("search_knowledge", {"query": "x", "limit": 999}),
        ("recall_memory", {"topic": ""}),
    ],
)
def test_bad_arguments_are_refused_before_anything_runs(db_session, settings, owner, name, args):
    with pytest.raises(InvalidInputError):
        run_tool(name, args, db_session, settings, owner.id)


def test_search_tool_only_sees_the_callers_data(db_session, settings, owner, other_user, service):
    service.create_note(other_user.id, "Secret", "zebra quartz secret plans")
    output = run_tool("search_knowledge", {"query": "zebra"}, db_session, settings, owner.id)
    assert output["passages"] == []


def test_history_tool_lists_only_the_callers_conversations(db_session, settings, owner):
    output = run_tool("list_history", {}, db_session, settings, owner.id)
    assert output == {"total": 0, "conversations": []}