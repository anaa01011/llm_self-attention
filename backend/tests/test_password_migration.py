"""Tests for the bcrypt -> Argon2id password migration.

Run with:  python -m pytest backend/tests -q
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import bcrypt
import pytest

# Point the app at a throwaway database *before* importing it.
_TMP_DB = Path(tempfile.mkdtemp()) / "test_migration.db"
os.environ["AUTH_DATABASE_URL"] = f"sqlite:///{_TMP_DB}"
os.environ["AUTH_SECRET_KEY"] = "test-secret-key-that-is-long-enough-for-hs256"
os.environ["AUTH_MAX_ATTEMPTS"] = "5"

from fastapi.testclient import TestClient  # noqa: E402

from backend.app import _limiter, app  # noqa: E402
from backend.database import Base, SessionLocal, engine  # noqa: E402
from backend.models import User  # noqa: E402
from backend.security import (  # noqa: E402
    hash_password,
    needs_rehash,
    verify_password,
)


@pytest.fixture(autouse=True)
def _fresh_db():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    _limiter.reset_all()
    yield
    _limiter.reset_all()
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def client() -> TestClient:
    with TestClient(app) as c:
        yield c


def _legacy_bcrypt(password: str) -> str:
    """A bcrypt hash exactly as the pre-migration backend produced it."""
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(rounds=12)).decode()


def _insert_user(email: str, password_hash: str, name: str = "Legacy User") -> None:
    with SessionLocal() as db:
        db.add(User(email=email, name=name, password_hash=password_hash))
        db.commit()


def _stored_hash(email: str) -> str:
    with SessionLocal() as db:
        return db.query(User).filter(User.email == email).one().password_hash


# --------------------------------------------------------------------------- #
# Hashing primitives
# --------------------------------------------------------------------------- #
def test_new_hashes_are_argon2id() -> None:
    h = hash_password("correcthorse1")
    assert h.startswith("$argon2id$"), h


def test_argon2_hash_verifies() -> None:
    h = hash_password("correcthorse1")
    assert verify_password("correcthorse1", h) is True
    assert verify_password("wrongpassword1", h) is False


def test_legacy_bcrypt_hash_still_verifies() -> None:
    """Backwards compatibility: old bcrypt hashes must keep working."""
    h = _legacy_bcrypt("correcthorse1")
    assert verify_password("correcthorse1", h) is True
    assert verify_password("wrongpassword1", h) is False


def test_needs_rehash_flags_bcrypt_and_accepts_argon2() -> None:
    assert needs_rehash(_legacy_bcrypt("x")) is True
    assert needs_rehash(hash_password("correcthorse1")) is False


def test_needs_rehash_handles_garbage() -> None:
    assert needs_rehash("") is False
    assert needs_rehash("not-a-hash") is False


def test_verify_password_handles_corrupt_argon2() -> None:
    assert verify_password("anything1", "$argon2id$broken") is False


# --------------------------------------------------------------------------- #
# End-to-end: signup stores Argon2id
# --------------------------------------------------------------------------- #
def test_signup_stores_argon2id(client: TestClient) -> None:
    r = client.post(
        "/api/auth/signup",
        json={"email": "new@example.com", "password": "correcthorse1", "name": "New"},
    )
    assert r.status_code == 201, r.text
    stored = _stored_hash("new@example.com")
    assert stored.startswith("$argon2id$"), stored
    assert "correcthorse1" not in stored


# --------------------------------------------------------------------------- #
# End-to-end: legacy account logs in and is upgraded in place
# --------------------------------------------------------------------------- #
def test_legacy_bcrypt_user_can_log_in(client: TestClient) -> None:
    _insert_user("legacy@example.com", _legacy_bcrypt("correcthorse1"))

    r = client.post(
        "/api/auth/login",
        json={"email": "legacy@example.com", "password": "correcthorse1"},
    )
    assert r.status_code == 200, r.text
    assert r.json()["user"]["email"] == "legacy@example.com"


def test_legacy_hash_is_upgraded_on_login(client: TestClient) -> None:
    _insert_user("upgrade@example.com", _legacy_bcrypt("correcthorse1"))
    assert _stored_hash("upgrade@example.com").startswith("$2b$")

    r = client.post(
        "/api/auth/login",
        json={"email": "upgrade@example.com", "password": "correcthorse1"},
    )
    assert r.status_code == 200, r.text

    upgraded = _stored_hash("upgrade@example.com")
    assert upgraded.startswith("$argon2id$"), upgraded
    # The upgraded hash must still verify the original password.
    assert verify_password("correcthorse1", upgraded) is True


def test_upgraded_account_logs_in_again(client: TestClient) -> None:
    """After the transparent upgrade, a second login must still succeed."""
    _insert_user("twice@example.com", _legacy_bcrypt("correcthorse1"))
    body = {"email": "twice@example.com", "password": "correcthorse1"}

    assert client.post("/api/auth/login", json=body).status_code == 200
    assert client.post("/api/auth/login", json=body).status_code == 200
    assert _stored_hash("twice@example.com").startswith("$argon2id$")


def test_wrong_password_does_not_upgrade_hash(client: TestClient) -> None:
    """A failed login must never rewrite the stored hash."""
    original = _legacy_bcrypt("correcthorse1")
    _insert_user("noupgrade@example.com", original)

    r = client.post(
        "/api/auth/login",
        json={"email": "noupgrade@example.com", "password": "wrongpassword1"},
    )
    assert r.status_code == 401
    assert _stored_hash("noupgrade@example.com") == original


def test_argon2_user_is_not_rehashed(client: TestClient) -> None:
    """An already-Argon2 account keeps its hash (no needless rewrite)."""
    original = hash_password("correcthorse1")
    _insert_user("argon@example.com", original)

    r = client.post(
        "/api/auth/login",
        json={"email": "argon@example.com", "password": "correcthorse1"},
    )
    assert r.status_code == 200, r.text
    assert _stored_hash("argon@example.com") == original