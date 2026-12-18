"""Pydantic request/response models."""

from __future__ import annotations

import re
from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from .config import MAX_PASSWORD_LENGTH, MIN_PASSWORD_LENGTH

_NAME_RE = re.compile(r"^[^\W\d_][\w'’\-\. ]*$", re.UNICODE)


class SignupRequest(BaseModel):
    """Payload for ``POST /api/auth/signup``."""

    email: EmailStr
    password: str = Field(min_length=MIN_PASSWORD_LENGTH, max_length=MAX_PASSWORD_LENGTH)
    name: str | None = Field(default=None, max_length=120)

    @field_validator("password")
    @classmethod
    def password_strength(cls, value: str) -> str:
        if not any(c.isalpha() for c in value):
            raise ValueError("Password must contain at least one letter.")
        if not any(c.isdigit() for c in value):
            raise ValueError("Password must contain at least one number.")
        return value

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            return None
        if len(value) > 120 or not _NAME_RE.match(value):
            raise ValueError("Name contains unsupported characters.")
        return value


class LoginRequest(BaseModel):
    """Payload for ``POST /api/auth/login``."""

    email: EmailStr
    password: str = Field(min_length=1, max_length=MAX_PASSWORD_LENGTH)


class UserResponse(BaseModel):
    """Public view of an account — never includes the password hash."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    email: EmailStr
    name: str
    created_at: datetime
    last_login_at: datetime | None = None


class AuthResponse(BaseModel):
    """Returned by signup and login."""

    user: UserResponse
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class MessageResponse(BaseModel):
    """Generic status message."""

    detail: str