"""The tool registry: a fixed allowlist of read-only operations the agent may perform.

Each tool has a name, an input model (validated before anything runs), and a function that
receives the caller's user id. Tools never accept a user id from the request: the owner always
comes from the authenticated session.
"""
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import InvalidInputError
from app.memory.retrieval import relevant_memories
from app.retrieval.service import SearchService
from app.retrieval.types import SearchMode
from app.services import history as history_service


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchInput(_Input):
    query: str = Field(min_length=1, max_length=500)
    limit: int = Field(default=5, ge=1, le=20)


class RecallInput(_Input):
    topic: str = Field(min_length=1, max_length=200)


class HistoryInput(_Input):
    limit: int = Field(default=10, ge=1, le=50)


class NoInput(_Input):
    pass


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    run: Callable[[Session, Settings, uuid.UUID, BaseModel], dict[str, Any]]


def _search(db: Session, settings: Settings, owner: uuid.UUID, args: BaseModel) -> dict[str, Any]:
    assert isinstance(args, SearchInput)
    result = SearchService(db, settings).search(owner, args.query, mode=SearchMode.HYBRID, limit=args.limit)
    return {
        "passages": [
            {
                "chunk_id": str(c.chunk_id),
                "source_id": str(c.source_id),
                "source_title": c.source_title,
                "excerpt": c.content[:300],
                "page_number": c.page_number,
            }
            for c in result.results
        ]
    }


def _recall(db: Session, settings: Settings, owner: uuid.UUID, args: BaseModel) -> dict[str, Any]:
    assert isinstance(args, RecallInput)
    found = relevant_memories(db, settings, owner, args.topic)
    return {
        "memories": [
            {"memory_id": str(m.memory_id), "statement": m.statement, "relevance": m.relevance}
            for m in found
        ]
    }


def _history(db: Session, settings: Settings, owner: uuid.UUID, args: BaseModel) -> dict[str, Any]:
    assert isinstance(args, HistoryInput)
    rows, total = history_service.list_conversations(db, owner, limit=args.limit)
    return {
        "total": total,
        "conversations": [
            {"id": str(c.id), "title": c.title, "messages": count} for c, count in rows
        ],
    }


TOOLS: dict[str, Tool] = {
    "search_knowledge": Tool(
        "search_knowledge", "Find saved passages matching a query.", SearchInput, _search
    ),
    "recall_memory": Tool(
        "recall_memory", "List active memories relevant to a topic.", RecallInput, _recall
    ),
    "list_history": Tool(
        "list_history", "List recent saved conversations.", HistoryInput, _history
    ),
}


def run_tool(
    name: str, raw_args: dict[str, Any], db: Session, settings: Settings, owner: uuid.UUID
) -> dict[str, Any]:
    tool = TOOLS.get(name)
    if tool is None:
        raise InvalidInputError(f"Unknown tool: {name}")
    try:
        args = tool.input_model.model_validate(raw_args or {})
    except ValidationError as exc:
        raise InvalidInputError(f"Invalid arguments for {name}.") from exc
    return tool.run(db, settings, owner, args)