"""Content-word helpers shared by evidence checking, faithfulness checking and the mock model.

Matching is deliberately light: it tolerates plurals and common endings (agent/agents,
retrieval/retrieving) without a stemming library. It is a heuristic, not language understanding.
"""
from collections.abc import Iterable

from app.retrieval.repository import STOPWORDS, tokenize

MIN_TERM_LENGTH = 3
MIN_PREFIX_WORD = 4  # a word of 4+ letters matches longer words that start with it (tool/tools)
MIN_SHARED_PREFIX = 5  # otherwise words must share 5+ leading letters ...
SHARED_PREFIX_RATIO = 0.75  # ... covering 75% of the shorter word (retrieval/retrieving)


def content_terms(text: str) -> list[str]:
    """Meaningful words of a text: no stop words, no 1-2 letter words, no repeats, order kept."""
    terms: list[str] = []
    for token in tokenize(text):
        if len(token) >= MIN_TERM_LENGTH and token not in STOPWORDS and token not in terms:
            terms.append(token)
    return terms


def terms_match(a: str, b: str) -> bool:
    if a == b:
        return True
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    if len(short) >= MIN_PREFIX_WORD and long_.startswith(short):
        return True
    shared = 0
    for x, y in zip(a, b):
        if x != y:
            break
        shared += 1
    return shared >= MIN_SHARED_PREFIX and shared >= SHARED_PREFIX_RATIO * len(short)


def vocabulary(*texts: str) -> set[str]:
    words: set[str] = set()
    for text in texts:
        words.update(tokenize(text))
    return words


def split_matches(terms: Iterable[str], vocab: Iterable[str]) -> tuple[list[str], list[str]]:
    """(terms found in the vocabulary, terms not found)."""
    pool = list(vocab)
    matched: list[str] = []
    missing: list[str] = []
    for term in terms:
        (matched if any(terms_match(term, word) for word in pool) else missing).append(term)
    return matched, missing