"""Tests for the authentication backend.

Run with:  python -m pytest backend/tests -q
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

# Point the app at a throwaway database *before* importing it.
_TMP_DB = Path(tempfile.mkdtemp()) / "test_auth.db"
os.environ["AUTH_DATABASE_URL"] = f"sqlite:///{_TMP_DB}"
os.environ["AUTH_SECRET_KEY"] = "test-secret-key-that-is-long-enough-for-hs256"
os.environ["AUTH_MAX_ATTEMPTS"] = "5"

from fastapi.testclient import TestClient  # noqa: E402

from backend.app import _limiter, app  # noqa: E402
from backend.database import Base, engine  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_db():
    """Give every test a clean database and a clean rate-limit window."""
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


VALID = {"email": "ada@example.com", "password": "correcthorse1", "name": "Ada Lovelace"}


# --------------------------------------------------------------------------- #
# Health
# --------------------------------------------------------------------------- #
def test_health(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["detail"] == "ok"


# --------------------------------------------------------------------------- #
# Signup
# --------------------------------------------------------------------------- #
def test_signup_creates_account(client: TestClient) -> None:
    r = client.post("/api/auth/signup", json=VALID)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["user"]["email"] == "ada@example.com"
    assert body["user"]["name"] == "Ada Lovelace"
    assert body["access_token"]
    assert body["token_type"] == "bearer"


def test_signup_never_leaks_password_hash(client: TestClient) -> None:
    r = client.post("/api/auth/signup", json=VALID)
    assert "password_hash" not in r.text
    assert "correcthorse1" not in r.text


def test_signup_normalises_email_case(client: TestClient) -> None:
    client.post("/api/auth/signup", json={**VALID, "email": "ADA@Example.COM"})
    r = client.post(
        "/api/auth/login", json={"email": "ada@example.com", "password": "correcthorse1"}
    )
    assert r.status_code == 200


def test_signup_duplicate_email_conflicts(client: TestClient) -> None:
    client.post("/api/auth/signup", json=VALID)
    r = client.post("/api/auth/signup", json=VALID)
    assert r.status_code == 409


def test_signup_rejects_short_password(client: TestClient) -> None:
    r = client.post("/api/auth/signup", json={**VALID, "password": "short1"})
    assert r.status_code == 422


def test_signup_rejects_password_without_digit(client: TestClient) -> None:
    r = client.post("/api/auth/signup", json={**VALID, "password": "onlyletters"})
    assert r.status_code == 422


def test_signup_rejects_password_without_letter(client: TestClient) -> None:
    r = client.post("/api/auth/signup", json={**VALID, "password": "12345678"})
    assert r.status_code == 422


def test_signup_rejects_bad_email(client: TestClient) -> None:
    r = client.post("/api/auth/signup", json={**VALID, "email": "not-an-email"})
    assert r.status_code == 422


def test_signup_defaults_name_from_email(client: TestClient) -> None:
    r = client.post("/api/auth/signup", json={"email": "solo@example.com", "password": "abcdefg1"})
    assert r.status_code == 201
    assert r.json()["user"]["name"] == "solo"


# --------------------------------------------------------------------------- #
# Login
# --------------------------------------------------------------------------- #
def test_login_succeeds(client: TestClient) -> None:
    client.post("/api/auth/signup", json=VALID)
    r = client.post(
        "/api/auth/login", json={"email": "ada@example.com", "password": "correcthorse1"}
    )
    assert r.status_code == 200
    assert r.json()["user"]["email"] == "ada@example.com"


def test_login_wrong_password_401(client: TestClient) -> None:
    client.post("/api/auth/signup", json=VALID)
    r = client.post("/api/auth/login", json={"email": "ada@example.com", "password": "wrongpass1"})
    assert r.status_code == 401


def test_login_unknown_email_401(client: TestClient) -> None:
    r = client.post("/api/auth/login", json={"email": "ghost@example.com", "password": "whatever1"})
    assert r.status_code == 401


def test_login_error_message_is_generic(client: TestClient) -> None:
    """Unknown email and wrong password must be indistinguishable."""
    client.post("/api/auth/signup", json=VALID)
    a = client.post("/api/auth/login", json={"email": "ada@example.com", "password": "wrongpass1"})
    b = client.post("/api/auth/login", json={"email": "ghost@example.com", "password": "wrongpass1"})
    assert a.json()["detail"] == b.json()["detail"]


def test_login_rate_limited(client: TestClient) -> None:
    client.post("/api/auth/signup", json=VALID)
    codes = [
        client.post(
            "/api/auth/login", json={"email": "ada@example.com", "password": "wrongpass1"}
        ).status_code
        for _ in range(7)
    ]
    assert 429 in codes


# --------------------------------------------------------------------------- #
# Session / me
# --------------------------------------------------------------------------- #
def test_me_requires_token(client: TestClient) -> None:
    assert client.get("/api/auth/me").status_code == 401


def test_me_with_bearer_token(client: TestClient) -> None:
    token = client.post("/api/auth/signup", json=VALID).json()["access_token"]
    r = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    assert r.json()["email"] == "ada@example.com"


def test_me_with_garbage_token(client: TestClient) -> None:
    r = client.get("/api/auth/me", headers={"Authorization": "Bearer not.a.jwt"})
    assert r.status_code == 401


def test_signup_sets_session_cookie(client: TestClient) -> None:
    r = client.post("/api/auth/signup", json=VALID)
    assert "drl_session" in r.cookies


def test_logout_clears_cookie(client: TestClient) -> None:
    client.post("/api/auth/signup", json=VALID)
    r = client.post("/api/auth/logout")
    assert r.status_code == 200
    assert r.cookies.get("drl_session") in (None, "")


# --------------------------------------------------------------------------- #
# Security unit tests
# --------------------------------------------------------------------------- #
def test_password_hash_is_salted() -> None:
    from backend.security import hash_password, verify_password

    h1, h2 = hash_password("samepassword1"), hash_password("samepassword1")
    assert h1 != h2
    assert verify_password("samepassword1", h1)
    assert not verify_password("different1", h1)


def test_verify_password_handles_corrupt_hash() -> None:
    from backend.security import verify_password

    assert verify_password("anything1", "not-a-bcrypt-hash") is False


def test_token_roundtrip() -> None:
    from backend.security import create_access_token, decode_access_token

    token = create_access_token(42, extra={"email": "a@b.com"})
    payload = decode_access_token(token)
    assert payload is not None
    assert payload["sub"] == "42"
    assert payload["email"] == "a@b.com"


def test_tampered_token_rejected() -> None:
    from backend.security import create_access_token, decode_access_token

    token = create_access_token(1)
    assert decode_access_token(token[:-3] + "abc") is None