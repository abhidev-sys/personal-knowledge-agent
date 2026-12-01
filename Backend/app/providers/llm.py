"""Language-model provider interface, a deterministic mock, and a scripted test double.

Real providers (cloud, Ollama) arrive in Phase 16 and implement the same Protocol. Every provider
declares `is_external`: True when prompts leave this machine or deployment. The answer service
refuses to use an external provider unless the user allowed external processing.
"""
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from app.answering.terms import content_terms, terms_match
from app.core.config import Settings
from app.retrieval.repository import tokenize


@dataclass(frozen=True)
class LLMMessage:
    role: Literal["system", "user"]
    content: str


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class LLMProvider(Protocol):
    provider_name: str
    model_id: str
    is_external: bool

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        max_tokens: int,
        temperature: float,
        timeout_seconds: float,
    ) -> LLMResponse:
        """Raise ProviderUnavailableError for outages and timeouts (the caller may retry)."""
        ...


# --------------------------------------------------------------------------- mock model
_BLOCK = re.compile(
    r"\[\[SOURCE (\d+) id=([\w-]+)\]\][^\n]*\n(.*?)\n\[\[END SOURCE \1 id=\2\]\]", re.DOTALL
)
_QUESTION = re.compile(r"^QUESTION:[ \t]*(.+)$", re.MULTILINE)
_SENTENCE = re.compile(r"(?<=[.!?।])\s+")
ABSTAIN_REPLY = "INSUFFICIENT_EVIDENCE: the supplied sources do not mention the terms of the question."


class MockLLM:
    """Deterministic and free. For every SOURCE block it picks the sentence that shares the most
    words with the question and cites it as [n]. It is extractive: it copies, it does not reason,
    so it is NOT a stand-in for a real model's quality."""

    provider_name = "mock"
    model_id = "mock-extractive-1"
    is_external = False

    def __init__(self, max_sources: int = 3) -> None:
        self.max_sources = max_sources

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        max_tokens: int = 700,
        temperature: float = 0.0,
        timeout_seconds: float = 30.0,
    ) -> LLMResponse:
        prompt = "\n".join(m.content for m in messages if m.role == "user")
        found = _QUESTION.search(prompt)
        terms = content_terms(found.group(1) if found else "")
        picks: list[tuple[int, int, str]] = []
        for block in _BLOCK.finditer(prompt):
            label, text = int(block.group(1)), block.group(3)
            best_score, best_sentence = 0, ""
            for sentence in _SENTENCE.split(text.strip()):
                words = tokenize(sentence)
                score = sum(1 for term in terms if any(terms_match(term, w) for w in words))
                if score > best_score:
                    best_score, best_sentence = score, sentence
            if best_score >= 1:
                picks.append((best_score, label, best_sentence))
        picks.sort(key=lambda pick: (-pick[0], pick[1]))
        chosen = picks[: self.max_sources]
        if not chosen:
            reply = ABSTAIN_REPLY
        else:
            reply = " ".join(
                f"{sentence.strip().rstrip('.!?।').strip()} [{label}]." for _, label, sentence in chosen
            )
        return LLMResponse(
            text=reply,
            model=self.model_id,
            prompt_tokens=len(prompt) // 4,
            completion_tokens=len(reply) // 4,
        )


# ------------------------------------------------------------------------ test double
class ScriptedLLM:
    """Test-only. Each call returns (or raises) the next scripted item; the last item repeats.
    An item is a string, an Exception, or a function taking the messages and returning a string."""

    provider_name = "scripted"
    model_id = "scripted-1"

    def __init__(
        self,
        *replies: str | Exception | Callable[[Sequence[LLMMessage]], str],
        is_external: bool = False,
    ) -> None:
        if not replies:
            raise ValueError("ScriptedLLM needs at least one reply")
        self.replies = list(replies)
        self.is_external = is_external
        self.calls: list[list[LLMMessage]] = []

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        max_tokens: int = 700,
        temperature: float = 0.0,
        timeout_seconds: float = 30.0,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        item = self.replies[0] if len(self.replies) == 1 else self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        text = item(messages) if callable(item) else item
        return LLMResponse(text=text, model=self.model_id, prompt_tokens=10, completion_tokens=5)


def build_llm(settings: Settings) -> LLMProvider | None:
    if settings.llm_backend == "mock":
        return MockLLM()
    return None  # real providers arrive in Phase 16