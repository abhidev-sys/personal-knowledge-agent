"""User preferences: model choice, privacy, memory mode, history persistence and retention, digest."""
import uuid
from typing import Any

from sqlalchemy.orm import Session

from app.core.exceptions import InvalidInputError
from app.db.enums import MemoryMode
from app.db.models import UserSettings
from app.db.types import utcnow

PROVIDERS = frozenset({"ollama", "cloud", "none"})
NULLABLE = frozenset({"llm_model", "embedding_model", "conversation_retention_days"})
UPDATABLE = frozenset(
    {
        "llm_provider",
        "llm_model",
        "embedding_provider",
        "embedding_model",
        "allow_external_processing",
        "memory_mode",
        "persist_conversations",
        "conversation_retention_days",
        "weekly_digest_enabled",
        "digest_period_days",
    }
)
MAX_RETENTION_DAYS = 3650
MAX_DIGEST_DAYS = 90


def get_settings_row(session: Session, owner_id: uuid.UUID) -> UserSettings:
    """The user's settings, created with private defaults the first time they are needed."""
    row = session.get(UserSettings, owner_id)
    if row is None:
        row = UserSettings(user_id=owner_id)
        session.add(row)
        session.commit()
    return row


def update_settings(session: Session, owner_id: uuid.UUID, changes: dict[str, Any]) -> UserSettings:
    """Apply only the keys the caller sent. Unknown keys and bad values are refused."""
    row = get_settings_row(session, owner_id)
    for key, value in changes.items():
        if key not in UPDATABLE:
            raise InvalidInputError(f"Unknown setting: {key}")
        if value is None and key not in NULLABLE:
            raise InvalidInputError(f"Setting '{key}' cannot be empty.")
        if key in ("llm_provider", "embedding_provider") and value not in PROVIDERS:
            raise InvalidInputError(f"Unknown provider for '{key}'.")
        if key == "memory_mode":
            value = MemoryMode(value)
        if key == "conversation_retention_days" and value is not None:
            if not 1 <= value <= MAX_RETENTION_DAYS:
                raise InvalidInputError("Retention must be between 1 and 3650 days.")
        if key == "digest_period_days" and not 1 <= value <= MAX_DIGEST_DAYS:
            raise InvalidInputError("The digest period must be between 1 and 90 days.")
        setattr(row, key, value)
    row.updated_at = utcnow()
    session.commit()
    return row