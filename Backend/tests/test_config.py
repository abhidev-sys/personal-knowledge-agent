import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_missing_secret_key_fails():
    with pytest.raises(ValidationError):
        Settings(environment="test", database_url="sqlite://", secret_key="short")


def test_production_rejects_wildcard_origin():
    with pytest.raises(ValidationError):
        Settings(environment="production", database_url="postgresql+psycopg://u:p@h/db",
                 secret_key="x" * 40, allowed_origins=["*"])


def test_production_rejects_sqlite():
    with pytest.raises(ValidationError):
        Settings(environment="production", database_url="sqlite://", secret_key="x" * 40)
    
    
def test_chunk_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValidationError):
        Settings(
            environment="test",
            database_url="sqlite://",
            secret_key="x" * 40,
            chunk_size_chars=200,
            chunk_overlap_chars=200,
        )


def test_production_rejects_dev_auth():
    with pytest.raises(ValidationError):
        Settings(
            environment="production",
            database_url="postgresql+psycopg://u:p@h/db",
            secret_key="x" * 40,
            allowed_origins=["https://app.example.com"],
            dev_auth_enabled=True,
        )


def test_production_rejects_the_test_embedder():
    with pytest.raises(ValidationError):
        Settings(
            environment="production",
            database_url="postgresql+psycopg://u:p@h/db",
            secret_key="x" * 40,
            allowed_origins=["https://app.example.com"],
            embedding_backend="test-hashing",
        )


def test_production_rejects_the_mock_llm():
    with pytest.raises(ValidationError):
        Settings(
            environment="production",
            database_url="postgresql+psycopg://u:p@h/db",
            secret_key="x" * 40,
            allowed_origins=["https://app.example.com"],
            llm_backend="mock",
        )


def test_answer_coverage_thresholds_must_be_ordered():
    with pytest.raises(ValidationError):
        Settings(
            environment="test",
            database_url="sqlite://",
            secret_key="x" * 40,
            answer_min_coverage=0.8,
            answer_strong_coverage=0.5,
        )