"""FastAPI application exposing the authentication API.

Endpoints
---------
POST /api/auth/signup   create an account, returns a JWT
POST /api/auth/login    exchange credentials for a JWT
POST /api/auth/logout   clear the session cookie
GET  /api/auth/me       current user (requires a valid token)
GET  /api/health        liveness probe

The same process also serves the static site from ``site/`` so the front-end
and API share an origin in development.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .config import SITE_DIR, settings
from .database import get_db, init_db
from .models import User
from .schemas import AuthResponse, LoginRequest, MessageResponse, SignupRequest, UserResponse
from .security import (
    create_access_token,
    decode_access_token,
    hash_password,
    needs_rehash,
    verify_password,
)

logger = logging.getLogger("drl.auth")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Create tables on boot and warn about a missing production secret."""
    init_db()
    if settings.is_dev_secret:
        logger.warning(
            "AUTH_SECRET_KEY is not set — using a generated development key. "
            "Set AUTH_SECRET_KEY in production."
        )
    yield


app = FastAPI(
    title="Deep Reasoning LLM — Auth API",
    version="1.0.0",
    description="Account signup, login and session endpoints for the project site.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


# --------------------------------------------------------------------------- #
# Simple in-process rate limiter (per email + client address)
# --------------------------------------------------------------------------- #
class _RateLimiter:
    """Sliding-window limiter guarding the credential endpoints."""

    def __init__(self, max_events: int, window_seconds: int) -> None:
        self._max = max_events
        self._window = window_seconds
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> bool:
        """Record an attempt; return ``False`` when the limit is exceeded."""
        now = time.monotonic()
        with self._lock:
            bucket = self._events[key]
            while bucket and now - bucket[0] > self._window:
                bucket.popleft()
            if len(bucket) >= self._max:
                return False
            bucket.append(now)
            return True

    def reset(self, key: str) -> None:
        with self._lock:
            self._events.pop(key, None)

    def reset_all(self) -> None:
        """Forget every recorded attempt (used by tests and admin tooling)."""
        with self._lock:
            self._events.clear()


_limiter = _RateLimiter(settings.max_login_attempts, settings.attempt_window_seconds)


def _client_key(request: Request, email: str) -> str:
    host = request.client.host if request.client else "unknown"
    return f"{email.lower()}|{host}"


# --------------------------------------------------------------------------- #
# Auth dependency
# --------------------------------------------------------------------------- #
def _extract_token(request: Request) -> str | None:
    header = request.headers.get("Authorization", "")
    if header.lower().startswith("bearer "):
        return header[7:].strip() or None
    return request.cookies.get(settings.cookie_name)


def get_current_user(request: Request, db: Session = Depends(get_db)) -> User:
    """Resolve the authenticated user or raise 401."""
    token = _extract_token(request)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    payload = decode_access_token(token)
    if not payload or "sub" not in payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired session.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        user_id = int(payload["sub"])
    except (TypeError, ValueError):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid session.")

    user = db.get(User, user_id)
    if user is None or not user.is_active:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Account not found.")
    return user


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=settings.cookie_name,
        value=token,
        max_age=settings.access_token_ttl_minutes * 60,
        httponly=True,
        samesite="lax",
        secure=settings.cookie_secure,
        path="/",
    )


def _auth_payload(user: User) -> AuthResponse:
    token = create_access_token(user.id, extra={"email": user.email})
    return AuthResponse(
        user=UserResponse.model_validate(user),
        access_token=token,
        expires_in=settings.access_token_ttl_minutes * 60,
    )


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/api/health", response_model=MessageResponse, tags=["system"])
def health() -> MessageResponse:
    return MessageResponse(detail="ok")


@app.post(
    "/api/auth/signup",
    response_model=AuthResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["auth"],
)
def signup(
    payload: SignupRequest, request: Request, response: Response, db: Session = Depends(get_db)
) -> AuthResponse:
    email = payload.email.lower().strip()

    if not _limiter.check(_client_key(request, email)):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many attempts. Please wait a few minutes and try again.",
        )

    if db.scalar(select(User).where(User.email == email)) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    user = User(
        email=email,
        name=payload.name or email.split("@")[0],
        password_hash=hash_password(payload.password),
        last_login_at=datetime.now(timezone.utc),
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        # Lost a race against a concurrent signup for the same email.
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )
    db.refresh(user)

    result = _auth_payload(user)
    _set_session_cookie(response, result.access_token)
    return result


@app.post("/api/auth/login", response_model=AuthResponse, tags=["auth"])
def login(
    payload: LoginRequest, request: Request, response: Response, db: Session = Depends(get_db)
) -> AuthResponse:
    email = payload.email.lower().strip()
    key = _client_key(request, email)

    if not _limiter.check(key):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many attempts. Please wait a few minutes and try again.",
        )

    user = db.scalar(select(User).where(User.email == email))
    # Same message for unknown email and wrong password: no account enumeration.
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
        )
    if not user.is_active:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Account is disabled.")

    _limiter.reset(key)
    user.last_login_at = datetime.now(timezone.utc)
    # Transparent upgrade: a legacy bcrypt hash (or an Argon2 hash with weaker
    # parameters) is re-hashed with the current Argon2id policy on successful
    # login. The plaintext is available here, so no password reset is needed.
    if needs_rehash(user.password_hash):
        user.password_hash = hash_password(payload.password)
    db.commit()
    db.refresh(user)

    result = _auth_payload(user)
    _set_session_cookie(response, result.access_token)
    return result


@app.post("/api/auth/logout", response_model=MessageResponse, tags=["auth"])
def logout(response: Response) -> MessageResponse:
    response.delete_cookie(settings.cookie_name, path="/")
    return MessageResponse(detail="Signed out.")


@app.get("/api/auth/me", response_model=UserResponse, tags=["auth"])
def me(user: User = Depends(get_current_user)) -> UserResponse:
    return UserResponse.model_validate(user)


# --------------------------------------------------------------------------- #
# Static site (mounted last so /api/* wins)
# --------------------------------------------------------------------------- #
if SITE_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(SITE_DIR), html=True), name="site")
else:  # pragma: no cover - only when the site folder is missing
    @app.get("/")
    def _no_site() -> JSONResponse:
        return JSONResponse({"detail": "Site directory not found."}, status_code=404)