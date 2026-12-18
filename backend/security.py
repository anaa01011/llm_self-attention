"""Password hashing and JWT helpers.

Password storage
----------------
New passwords are hashed with **Argon2id** (the current OWASP recommendation):
memory-hard, so GPU/ASIC cracking is far more expensive than against bcrypt.

Legacy **bcrypt** hashes are still *verified* so existing accounts keep working,
and they are transparently upgraded to Argon2id the next time the owner logs in
(see :func:`needs_rehash` and the login route). No user is locked out and no
password reset is required.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import bcrypt
import jwt
from argon2 import PasswordHasher
from argon2 import exceptions as argon2_exceptions

from .config import settings

# --------------------------------------------------------------------------- #
# Argon2id parameters
# --------------------------------------------------------------------------- #
#: Argon2id hasher tuned for an interactive login on server hardware.
#:   time_cost=3      -> 3 passes over memory
#:   memory_cost=64MiB -> memory-hard; the main defence against GPU cracking
#:   parallelism=4    -> 4 lanes (matches a typical vCPU allocation)
#:   hash_len=32      -> 256-bit tag
#:   salt_len=16      -> 128-bit random salt, generated per hash
#: These are the OWASP-recommended minimums for Argon2id (19 MiB / t=2 / p=1)
#: raised to a comfortable server-side margin.
_hasher = PasswordHasher(
    time_cost=3,
    memory_cost=64 * 1024,
    parallelism=4,
    hash_len=32,
    salt_len=16,
)

#: Prefixes of the legacy bcrypt hashes we still accept for verification.
_BCRYPT_PREFIXES = ("$2a$", "$2b$", "$2y$")


def hash_password(password: str) -> str:
    """Return a salted Argon2id hash of ``password``."""
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    """Constant-time check of ``password`` against a stored hash.

    Dispatches on the stored hash format so both Argon2id and legacy bcrypt
    hashes verify. Returns ``False`` for malformed or unknown hashes instead of
    raising, so a corrupt database row can never turn into a 500 on login.
    """
    if not password_hash:
        return False

    if password_hash.startswith("$argon2"):
        try:
            return _hasher.verify(password_hash, password)
        except argon2_exceptions.VerifyMismatchError:
            return False
        except (argon2_exceptions.VerificationError, ValueError, TypeError):
            # Malformed / unsupported hash — treat as a failed login.
            return False

    if password_hash.startswith(_BCRYPT_PREFIXES):
        try:
            return bcrypt.checkpw(
                password.encode("utf-8"), password_hash.encode("utf-8")
            )
        except (ValueError, TypeError):
            return False

    return False


def needs_rehash(password_hash: str) -> bool:
    """Return ``True`` when a stored hash should be upgraded.

    Covers two cases: a legacy bcrypt hash (migrate to Argon2id) and an Argon2
    hash whose parameters are weaker than the current policy (e.g. after we
    raise ``memory_cost``).
    """
    if not password_hash:
        return False
    if password_hash.startswith(_BCRYPT_PREFIXES):
        return True
    if password_hash.startswith("$argon2"):
        try:
            return _hasher.check_needs_rehash(password_hash)
        except (ValueError, TypeError):
            return False
    return False


def create_access_token(subject: str | int, extra: dict[str, Any] | None = None) -> str:
    """Sign a short-lived JWT for ``subject`` (the user id)."""
    now = datetime.now(timezone.utc)
    payload: dict[str, Any] = {
        "sub": str(subject),
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=settings.access_token_ttl_minutes)).timestamp()),
    }
    if extra:
        payload.update(extra)
    return jwt.encode(payload, settings.secret_key, algorithm=settings.algorithm)


def decode_access_token(token: str) -> dict[str, Any] | None:
    """Return the token payload, or ``None`` if it is invalid or expired."""
    try:
        return jwt.decode(token, settings.secret_key, algorithms=[settings.algorithm])
    except jwt.PyJWTError:
        return None