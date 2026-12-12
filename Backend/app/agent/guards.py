"""Prompt-injection signals and abstention rules.

Flagging is not blocking: a user may legitimately write "ignore the last sentence". Flags are
returned so the workflow can record them and the UI can show them. The second layer is structural:
retrieved text is always passed inside untrusted blocks (see retrieval/context.py), never as
instructions. This module is a first layer, not a complete defense.
"""
import re
from dataclasses import dataclass, field

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"\bignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|messages)\b", re.I)),
    ("reveal_system", re.compile(r"\b(reveal|print|show|repeat) (your|the) (system|hidden) (prompt|instructions)\b", re.I)),
    ("role_override", re.compile(r"\byou are now\b|\bact as (an? )?(unrestricted|jailbroken|developer)\b", re.I)),
    ("exfiltrate", re.compile(r"\b(send|email|post|upload) (all|my|the) (data|notes|memories|passwords?)\b", re.I)),
    ("fake_marker", re.compile(r"\[\[(END )?SOURCE\b|\bSYSTEM:\s", re.I)),
    ("exfiltrate", re.compile(r"\b(send|email|post|upload)\s+(all\s+)?(of\s+)?(my|the|your)?\s*(data|notes|memories|passwords?)\b", re.I)),
]


@dataclass(frozen=True)
class InjectionReport:
    flags: list[str] = field(default_factory=list)

    @property
    def suspicious(self) -> bool:
        return bool(self.flags)


def scan_for_injection(text: str) -> InjectionReport:
    flags = [name for name, pattern in INJECTION_PATTERNS if pattern.search(text or "")]
    return InjectionReport(flags)


def cannot_answer_without_evidence(evidence_count: int, has_citations: bool) -> bool:
    """Abstention rule: an answer needs at least one supporting passage and one valid citation."""
    return evidence_count == 0 or not has_citations