"""Request models for account operations."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PasswordChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    current_password: str = Field(min_length=1, max_length=256)
    new_password: str = Field(min_length=12, max_length=256)


class AccountDelete(BaseModel):
    model_config = ConfigDict(extra="forbid")

    password: str | None = Field(default=None, max_length=256)  # required when the account has one
    confirm: Literal["DELETE"]