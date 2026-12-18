# Auth backend

A small FastAPI service providing account signup, login and sessions for the
project site. It also serves the static site from `../site/`, so front-end and
API share one origin in development.

## Quick start

```bash
pip install -r backend/requirements.txt
python -m backend.run            # http://127.0.0.1:8000
python -m backend.run --reload   # auto-reload while developing
```

Open <http://127.0.0.1:8000/login.html> — the form now talks to the real API.

## API

| Method | Path | Body | Success | Errors |
|--------|------|------|---------|--------|
| `GET` | `/api/health` | — | `200 {"detail":"ok"}` | — |
| `POST` | `/api/auth/signup` | `{email, password, name?}` | `201` + user + token | `409` email taken · `422` invalid · `429` rate-limited |
| `POST` | `/api/auth/login` | `{email, password}` | `200` + user + token | `401` bad credentials · `429` rate-limited |
| `POST` | `/api/auth/logout` | — | `200` | — |
| `GET` | `/api/auth/me` | — | `200` + user | `401` no/invalid token |

Interactive docs are at `/docs` (Swagger UI) and `/redoc`.

### Example

```bash
curl -X POST http://127.0.0.1:8000/api/auth/signup \
  -H "Content-Type: application/json" \
  -d '{"email":"ada@example.com","password":"correcthorse1","name":"Ada Lovelace"}'
```

```json
{
  "user": {"id": 1, "email": "ada@example.com", "name": "Ada Lovelace",
           "created_at": "2026-12-18T10:38:25", "last_login_at": "2026-12-18T10:38:25"},
  "access_token": "eyJhbGciOiJIUzI1NiIs...",
  "token_type": "bearer",
  "expires_in": 604800
}
```

## Security notes

- **Passwords** are hashed with **Argon2id** (`t=3`, `m=64 MiB`, `p=4`,
  `hash_len=32`). Argon2id is memory-hard, so GPU/ASIC cracking is far more
  expensive than against bcrypt. Plaintext is never stored or logged;
  `password_hash` is excluded from every response schema.
- **Legacy bcrypt hashes still verify.** Existing accounts are not locked out:
  a bcrypt hash is accepted at login and **transparently re-hashed to Argon2id**
  on the next successful sign-in (see `needs_rehash`). A *failed* login never
  rewrites the stored hash.
- **Sessions** are signed **JWT** (HS256, 7-day default). The token is returned
  in the body *and* set as an `HttpOnly`, `SameSite=Lax` cookie.
- **No account enumeration:** unknown email and wrong password return the
  identical `401 Incorrect email or password.`
- **Rate limiting:** a sliding window (default 8 attempts / 5 min per
  email+IP) guards signup and login, returning `429`.
- **Input validation:** email format, 8–72 char passwords requiring a letter and
  a digit, and a character whitelist on names. The 72-char cap is retained for
  backwards compatibility with legacy bcrypt accounts (bcrypt truncates at 72
  bytes); Argon2id itself has no such limit.
- **Race safety:** a concurrent duplicate signup is caught via `IntegrityError`
  and returned as `409`, not a 500.

## Configuration

All settings come from the environment (see `backend/config.py`):

| Variable | Default | Purpose |
|----------|---------|---------|
| `AUTH_SECRET_KEY` | generated dev key | JWT signing key — **set this in production** (≥32 chars) |
| `AUTH_DATABASE_URL` | `sqlite:///backend/auth.db` | SQLAlchemy URL (Postgres/MySQL supported) |
| `AUTH_TOKEN_TTL_MINUTES` | `10080` (7 days) | Session lifetime |
| `AUTH_COOKIE_SECURE` | `0` | Set to `1` when serving over HTTPS |
| `AUTH_CORS_ORIGINS` | preview + localhost | Comma-separated allowed origins |
| `AUTH_MAX_ATTEMPTS` | `8` | Login attempts per window |
| `AUTH_ATTEMPT_WINDOW` | `300` | Window length in seconds |

> If `AUTH_SECRET_KEY` is unset, a random key is generated once and cached in
> `backend/.secret_key` (git-ignored) so tokens survive a restart. Production
> deployments must set the variable explicitly.

## Tests

```bash
python -m pytest backend/tests -q
```

24 tests cover signup, login, duplicate handling, password policy, token
verification, cookie behaviour, rate limiting and enumeration resistance.

## Production checklist

1. Set `AUTH_SECRET_KEY` to a long random value.
2. Point `AUTH_DATABASE_URL` at a real database (Postgres recommended).
3. Set `AUTH_COOKIE_SECURE=1` and serve behind HTTPS.
4. Restrict `AUTH_CORS_ORIGINS` to your real domain.
5. Run behind a process manager, e.g.
   `uvicorn backend.app:app --host 0.0.0.0 --port 8000 --workers 4`.
6. Put a reverse proxy (nginx/Caddy) in front for TLS termination.