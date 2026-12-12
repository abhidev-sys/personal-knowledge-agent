import pytest

from app.agent.intents import Intent, classify


@pytest.mark.parametrize(
    "text,intent",
    [
        ("What is retrieval augmented generation?", Intent.ANSWER),
        ("how does hybrid search rank results", Intent.ANSWER),
        ("Find my notes about RAG", Intent.SEARCH),
        ("search pasta recipes", Intent.SEARCH),
        ("What do you remember about me?", Intent.RECALL),
        ("show my past chats", Intent.HISTORY),
        ("what is my email on my account", Intent.ABOUT_ME),
    ],
)
def test_clear_requests_are_classified(text, intent):
    assert classify(text).intent is intent


def test_unclear_input_is_unknown_not_guessed():
    result = classify("blah blah")
    assert result.intent is Intent.UNKNOWN and result.confidence < 0.5


def test_empty_input_is_unknown():
    assert classify("   ").intent is Intent.UNKNOWN