"""Delete conversations older than each user's retention setting.

    & $py scripts/purge_history.py

Run it once a day (Windows Task Scheduler, or cron on a server).
"""
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.session import build_engine, build_sessionmaker
from app.services.history import purge_expired


def main() -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    engine = build_engine(settings.database_url)
    with build_sessionmaker(engine)() as session:
        deleted = purge_expired(session)
    engine.dispose()
    print(f"deleted {deleted} expired conversation(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())