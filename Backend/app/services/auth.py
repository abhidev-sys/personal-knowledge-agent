"""Password login, sessions and lockout. Nothing here logs passwords or tokens."""
import hashlib
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import AppError
from app.db.models import LoginSession, User, UserCredential, UserSettings
from app.db.types import utcnow

SESSION_DAYS = 30
MAX_FAILED = 5
LOCK_MINUTES = 15
MIN_PASSWORD = 12
MAX_PASSWORD = 256
_hasher = PasswordHasher()


class AuthError(AppError):
    status_code = 401
    code = "invalid_credentials"


class LockedError(AppError):
    status_code = 429
    code = "account_locked"


class WeakPasswordError(AppError):
    status_code = 422
    code = "weak_password"


class EmailTakenError(AppError):
    status_code = 409
    code = "email_taken"


@dataclass(frozen=True)
class IssuedSession:
    token: str  # shown once, never stored
    expires_at: datetime
    user_id: uuid.UUID


def normalize_email(email: str) -> str:
    return email.strip().lower()


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def check_password_policy(password: str) -> None:
    if len(password) < MIN_PASSWORD:
        raise WeakPasswordError(f"The password must be at least {MIN_PASSWORD} characters.")
    if len(password) > MAX_PASSWORD:
        raise WeakPasswordError(f"The password must be at most {MAX_PASSWORD} characters.")
    if password.strip() == "" or len(set(password)) < 4:
        raise WeakPasswordError("The password is too simple.")


class AuthService:
    def __init__(self, session: Session, settings: Settings) -> None:
        self.session = session
        self.settings = settings

    def register(self, email: str, password: str) -> User:
        address = normalize_email(email)
        check_password_policy(password)
        if self.session.scalar(select(User.id).where(User.email == address)):
            raise EmailTakenError("An account with this email already exists.")
        try:
            user = User(email=address)
            self.session.add(user)
            self.session.flush()
            self.session.add(UserSettings(user_id=user.id))
            self.session.add(
                UserCredential(user_id=user.id, password_hash=_hasher.hash(password), password_changed_at=utcnow())
            )
            self.session.commit()
        except IntegrityError as exc:
            self.session.rollback()
            raise EmailTakenError("An account with this email already exists.") from exc
        return user

    def login(self, email: str, password: str) -> IssuedSession:
        address = normalize_email(email)
        user = self.session.scalar(select(User).where(User.email == address))
        credential = self.session.get(UserCredential, user.id) if user else None
        now = utcnow()

        if user is None or credential is None or not user.is_active:
            # Same work and same message whether or not the account exists.
            _hasher.hash(password)
            raise AuthError("Invalid email or password.")
        if credential.locked_until and _aware(credential.locked_until) > now:
            raise LockedError("Too many failed attempts. Try again in a few minutes.")

        try:
            _hasher.verify(credential.password_hash, password)
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            credential.failed_logins += 1
            if credential.failed_logins >= MAX_FAILED:
                credential.locked_until = now + timedelta(minutes=LOCK_MINUTES)
                credential.failed_logins = 0
            self.session.commit()
            raise AuthError("Invalid email or password.") from None

        if _hasher.check_needs_rehash(credential.password_hash):
            credential.password_hash = _hasher.hash(password)
        credential.failed_logins = 0
        credential.locked_until = None
        issued = self._issue(user.id, now)
        self.session.commit()
        return issued

    def logout(self, token: str) -> None:
        row = self.session.scalar(select(LoginSession).where(LoginSession.token_hash == hash_token(token)))
        if row and row.revoked_at is None:
            row.revoked_at = utcnow()
            self.session.commit()

    def user_for_token(self, token: str) -> User | None:
        if not token or len(token) > 200:
            return None
        row = self.session.scalar(select(LoginSession).where(LoginSession.token_hash == hash_token(token)))
        if row is None or row.revoked_at is not None or _aware(row.expires_at) <= utcnow():
            return None
        user = self.session.get(User, row.user_id)
        return user if user and user.is_active else None

    def revoke_all(self, user_id: uuid.UUID) -> int:
        rows = self.session.scalars(
            select(LoginSession).where(LoginSession.user_id == user_id, LoginSession.revoked_at.is_(None))
        ).all()
        for row in rows:
            row.revoked_at = utcnow()
        self.session.commit()
        return len(rows)

    def _issue(self, user_id: uuid.UUID, now: datetime) -> IssuedSession:
        token = secrets.token_urlsafe(32)
        expires = now + timedelta(days=SESSION_DAYS)
        self.session.add(
            LoginSession(user_id=user_id, token_hash=hash_token(token), expires_at=expires)
        )
        self.session.flush()
        return IssuedSession(token=token, expires_at=expires, user_id=user_id)


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=utcnow().tzinfo)