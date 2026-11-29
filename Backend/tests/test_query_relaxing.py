import pytest

from app.retrieval.repository import relax_query


@pytest.mark.parametrize(
    "query,expected",
    [
        ("What is the best way to boil pasta with tomato sauce?", "best or way or boil or pasta or tomato or sauce"),
        ("retrieval augmented generation", "retrieval or augmented or generation"),
        ("retrieval-augmented generation", "retrieval or augmented or generation"),
        ("zebra", "zebra"),
    ],
)
def test_plain_questions_become_or_queries(query, expected):
    assert relax_query(query) == expected


@pytest.mark.parametrize(
    "query",
    ['"augmented generation"', "retrieval -pasta", "pasta or rice", "the of and"],
)
def test_operators_and_all_stopword_queries_are_left_alone(query):
    assert relax_query(query) == query