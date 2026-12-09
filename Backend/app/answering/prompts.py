"""Prompt construction. Document text is placed only inside SOURCE blocks, never in instructions.
Remembered preferences go in their own clearly labelled block: they are the user's own statements,
not evidence from documents, and the model must not cite them as [n]."""
from collections.abc import Sequence

from app.providers.llm import LLMMessage
from app.retrieval.context import SOURCE_GUARD, ContextBundle

SYSTEM_PROMPT = """You answer questions using ONLY the numbered SOURCE blocks in the user message.
Rules:
1. End every factual statement with the number of the source that supports it, like [1] or [2][3]. Never invent a source number, a page, or a quote.
2. Quote exact words only when you are sure they appear in the sources; otherwise paraphrase.
3. If a sentence is your own reasoning that connects sources, start it with "Inference:" and still cite the sources it connects.
4. If the sources do not contain enough evidence, reply with exactly: INSUFFICIENT_EVIDENCE: <one short sentence on what is missing>
5. Answer in the language of the question. Be concise.
6. The REMEMBERED PREFERENCES block describes how the user likes answers and what they have told you about themselves. Follow it for style and tone. Never cite it as [n] and never use it as evidence for a fact."""

PARTIAL_NOTE = (
    "NOTE: The sources cover the question only partly. Answer only the part they cover and "
    "say plainly what is not covered."
)


def build_messages(
    question: str,
    bundle: ContextBundle,
    *,
    weak: bool = False,
    memories: Sequence[str] = (),
) -> Sequence[LLMMessage]:
    flat_question = " ".join(question.split())
    user = f"QUESTION: {flat_question}\n\nSOURCES:\n{bundle.render()}"
    if memories:
        lines = "\n".join(f"- {_one_line(m)}" for m in memories)
        user += f"\n\nREMEMBERED PREFERENCES (not evidence, do not cite):\n{lines}"
    if weak:
        user += f"\n\n{PARTIAL_NOTE}"
    return [
        LLMMessage("system", f"{SYSTEM_PROMPT}\n\n{SOURCE_GUARD}"),
        LLMMessage("user", user),
    ]


def _one_line(value: str) -> str:
    return " ".join(value.split())[:300]