"""Classify what the user wants. Rule-based on purpose: deterministic, testable, no model call.

Intents in 9A are read-only: ANSWER (a question about saved knowledge), SEARCH (find passages),
RECALL (what do I remember about X), HISTORY (show past conversations), ABOUT_ME (account
information). Anything unclear is UNKNOWN, and the workflow asks for clarification instead of guessing.
"""
import enum
import re
from dataclasses import dataclass


class Intent(str, enum.Enum):
    ANSWER = "answer"
    SEARCH = "search"
    RECALL = "recall"
    HISTORY = "history"
    ABOUT_ME = "about_me"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Classification:
    intent: Intent
    confidence: float
    reason: str


_RULES: list[tuple[Intent, re.Pattern[str], float, str]] = [
    (Intent.HISTORY, re.compile(r"\b(past|previous|earlier|old)\s+(chats?|conversations?)\b|\bmy history\b", re.I), 0.9, "asks about past chats"),
    (Intent.RECALL, re.compile(r"\b(what do you (remember|know) about me|do you remember|what have i told you)\b", re.I), 0.9, "asks what is remembered"),
    (Intent.ABOUT_ME, re.compile(r"\b(my (account|email|settings|plan))\b", re.I), 0.8, "asks about the account"),
    (Intent.SEARCH, re.compile(r"^\s*(find|search|look up|show me)\b|\bwhere (did i|is) .* (saved|written|mentioned)\b", re.I), 0.8, "asks to find passages"),
    (Intent.ANSWER, re.compile(r"\?\s*$|^\s*(what|how|why|when|who|which|explain|compare|summari[sz]e|is|are|does|do|can|should)\b", re.I), 0.7, "asks a question"),
]


def classify(text: str) -> Classification:
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return Classification(Intent.UNKNOWN, 0.0, "empty input")
    for intent, pattern, confidence, reason in _RULES:
        if pattern.search(cleaned):
            return Classification(intent, confidence, reason)
    return Classification(Intent.UNKNOWN, 0.2, "no clear request")