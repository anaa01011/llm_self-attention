"""Application configuration.

All secrets come from the environment. In development, if no secret key is
provided, one is generated once and persisted to a git-ignored file so that
issued tokens survive a server restart.
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
SITE_DIR = PROJECT_ROOT / "site"
_SECRET_FILE = BASE_DIR / ".secret_key"

#: Minimum password length accepted at signup.
MIN_PASSWORD_LENGTH = 8

#: Maximum password length. bcrypt silently truncates beyond 72 bytes, so we
#: reject longer inputs rather than let two different passwords collide.
MAX_PASSWORD_LENGTH = 72


def _load_secret_key() -> str:
    """Return the signing key, creating a persistent dev key if needed."""
    env_key = os.getenv("AUTH_SECRET_KEY")
    if env_key:
        if len(env_key) < 32:
            raise RuntimeError(
                "AUTH_SECRET_KEY must be at least 32 characters long."
            )
        return env_key

    if _SECRET_FILE.exists():
        return _SECRET_FILE.read_text(encoding="utf-8").strip()

    generated = secrets.token_urlsafe(48)
    _SECRET_FILE.write_text(generated, encoding="utf-8")
    try:
        _SECRET_FILE.chmod(0o600)
    except OSError:  # pragma: no cover - platform dependent
        pass
    return generated


class Settings:
    """Runtime settings resolved from the environment."""

    def __init__(self) -> None:
        self.database_url: str = os.getenv(
            "AUTH_DATABASE_URL", f"sqlite:///{BASE_DIR / 'auth.db'}"
        )
        self.secret_key: str = _load_secret_key()
        self.algorithm: str = "HS256"
        self.access_token_ttl_minutes: int = int(
            os.getenv("AUTH_TOKEN_TTL_MINUTES", "10080")  # 7 days
        )
        self.cookie_name: str = "drl_session"
        self.cookie_secure: bool = os.getenv("AUTH_COOKIE_SECURE", "0") == "1"
        self.cors_origins: list[str] = [
            origin.strip()
            for origin in os.getenv(
                "AUTH_CORS_ORIGINS",
                "https://preview.dunemachines.com,http://localhost:8000",
            ).split(",")
            if origin.strip()
        ]
        #: Login attempts allowed per (email, client) before a cool-down.
        self.max_login_attempts: int = int(os.getenv("AUTH_MAX_ATTEMPTS", "8"))
        self.attempt_window_seconds: int = int(
            os.getenv("AUTH_ATTEMPT_WINDOW", "300")
        )

    @property
    def is_dev_secret(self) -> bool:
        return os.getenv("AUTH_SECRET_KEY") is None


settings = Settings()