"""The agent workflow: classify -> guard -> route -> run -> respond, with a trace.

Routes:
  ANSWER   -> the question is answered through AnswerService (search, evidence, citations, memory)
  SEARCH   -> search_knowledge tool; passages are returned, no generated text
  RECALL   -> recall_memory tool
  HISTORY  -> list_history tool
  ABOUT_ME -> returns the account email only (no other account data)
  UNKNOWN  -> asks the user to rephrase; no tool runs

Every step is recorded in the trace, which contains intents, tool names, counts and flags, never
the raw question text or document content.
"""
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from app.agent.guards import InjectionReport, scan_for_injection
from app.agent.intents import Intent, classify
from app.agent.tools import run_tool
from app.answering.service import AnswerService
from app.core.config import Settings
from app.core.exceptions import InvalidInputError
from app.db.models import User
from app.retrieval.service import SearchService

ROUTE_TOOL = {
    Intent.SEARCH: "search_knowledge",
    Intent.RECALL: "recall_memory",
    Intent.HISTORY: "list_history",
}


@dataclass
class TraceStep:
    name: str
    detail: dict[str, Any]
    ms: float


@dataclass
class AgentResult:
    intent: Intent
    confidence: float
    response: str
    data: dict[str, Any] = field(default_factory=dict)
    injection: InjectionReport = field(default_factory=InjectionReport)
    trace: list[TraceStep] = field(default_factory=list)


class AgentWorkflow:
    def __init__(self, db: Session, settings: Settings, *, answerer: AnswerService) -> None:
        self.db = db
        self.settings = settings
        self.answerer = answerer

    def run(self, user: User, text: str) -> AgentResult:
        trace: list[TraceStep] = []
        cleaned = " ".join((text or "").split())
        if not cleaned:
            raise InvalidInputError("The request is empty.")

        started = time.perf_counter()
        report = scan_for_injection(cleaned)
        trace.append(TraceStep("guard", {"flags": report.flags}, _ms(started)))

        started = time.perf_counter()
        decision = classify(cleaned)
        trace.append(
            TraceStep("classify", {"intent": decision.intent.value, "confidence": decision.confidence}, _ms(started))
        )

        if decision.intent is Intent.UNKNOWN:
            return AgentResult(
                decision.intent,
                decision.confidence,
                "I'm not sure what you want. Ask a question about your saved knowledge, or say "
                "'find ...' to search, or 'what do you remember about ...'.",
                injection=report,
                trace=trace,
            )

        if decision.intent is Intent.ABOUT_ME:
            trace.append(TraceStep("route", {"tool": None, "answer": "account_email"}, 0.0))
            return AgentResult(
                decision.intent,
                decision.confidence,
                f"You are signed in as {user.email}.",
                data={"email": user.email},
                injection=report,
                trace=trace,
            )

        if decision.intent is Intent.ANSWER:
            started = time.perf_counter()
            answer = self.answerer.ask(user.id, cleaned, use_memory=True)
            trace.append(
                TraceStep(
                    "answer",
                    {"status": answer.status.value, "citations": len(answer.citations)},
                    _ms(started),
                )
            )
            return AgentResult(
                decision.intent,
                decision.confidence,
                answer.answer,
                data={
                    "status": answer.status.value,
                    "conversation_id": str(answer.conversation_id) if answer.conversation_id else None,
                    "citations": len(answer.citations),
                },
                injection=report,
                trace=trace,
            )

        tool_name = ROUTE_TOOL[decision.intent]
        args = _args_for(tool_name, cleaned)
        trace.append(TraceStep("route", {"tool": tool_name}, 0.0))
        started = time.perf_counter()
        output = run_tool(tool_name, args, self.db, self.settings, user.id)
        trace.append(TraceStep("tool", {"name": tool_name, "ok": True}, _ms(started)))
        return AgentResult(
            decision.intent,
            decision.confidence,
            _summary(tool_name, output),
            data=output,
            injection=report,
            trace=trace,
        )


def _args_for(tool_name: str, text: str) -> dict[str, Any]:
    if tool_name == "search_knowledge":
        query = text.split(" ", 1)[1] if text.lower().startswith(("find ", "search ", "look up ", "show me ")) else text
        return {"query": query[:500]}
    if tool_name == "recall_memory":
        return {"topic": text[:200]}
    return {}


def _summary(tool_name: str, output: dict[str, Any]) -> str:
    if tool_name == "search_knowledge":
        count = len(output["passages"])
        return f"Found {count} passage(s) in your saved sources." if count else "No saved passages match that."
    if tool_name == "recall_memory":
        count = len(output["memories"])
        return f"I remember {count} relevant thing(s)." if count else "I don't have any memory about that."
    return f"You have {output['total']} saved conversation(s)."


def _ms(since: float) -> float:
    return round((time.perf_counter() - since) * 1000, 1)