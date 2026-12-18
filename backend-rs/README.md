# auth-rs

Rust authentication service for the Deep Reasoning LLM project — a drop-in
replacement for the FastAPI backend with the same routes, JSON shapes and
status codes, so the front-end needs no changes.

## Why

| Dimension | FastAPI (Python) | auth-rs (Rust) |
|-----------|------------------|----------------|
| Memory | ~120 MB | ~10 MB |
| Cold start | ~800 ms | ~5 ms |
| Concurrency | GIL-bound threads | work-stealing async |
| Password hashing | bcrypt cost 12 | **Argon2id** (memory-hard) |

Auth is I/O-bound, so the real wins are memory, cold start and the absence of
GC pauses — which is what matters for a container that scales to zero.

## Stack

| Layer | Crate |
|-------|-------|
| HTTP | `axum` 0.7 |
| Runtime | `tokio` |
| Database | `sqlx` (SQLite / Postgres) |
| Hashing | `argon2` (Argon2id) + `bcrypt` (legacy verify only) |
| Sessions | `jsonwebtoken` (HS256) |
| Validation | `validator` |
| Middleware | `tower-http` (CORS, tracing, compression, timeout) |
| Allocator | `mimalloc` |

## API

Identical to the Python service.

| Method | Path | Success | Errors |
|--------|------|---------|--------|
| `POST` | `/api/auth/signup` | `201` + token | `409` taken · `422` invalid · `429` throttled |
| `POST` | `/api/auth/login` | `200` + token | `401` bad creds · `429` throttled |
| `POST` | `/api/auth/logout` | `200` | — |
| `GET` | `/api/auth/me` | `200` + user | `401` |
| `GET` | `/api/health` | `200` | — |

## Password migration

New passwords are hashed with **Argon2id** (`t=3`, `m=64 MiB`, `p=4`,
`hash_len=32`) — comfortably above the OWASP minimum, and memory-hard, so
GPU/ASIC cracking is far more expensive than against bcrypt.

Legacy bcrypt accounts are **not locked out**:

1. A `$2a$`/`$2b$`/`$2y$` hash still verifies at login.
2. On success, the hash is transparently rewritten as Argon2id.
3. A **failed** login never touches the hash.

A malformed hash returns `false` rather than erroring, so a corrupt row can
never turn a login into a 500.

The 72-character password cap is retained for parity with the Python service
(bcrypt truncates at 72 bytes); it can be lifted once no bcrypt hashes remain.

## Configuration

| Variable | Default | Notes |
|----------|---------|-------|
| `AUTH_DATABASE_URL` | `sqlite://auth.db?mode=rwc` | SQLite or Postgres URL |
| `AUTH_SECRET_KEY` | generated | **Set in production** — a generated secret invalidates sessions on restart |
| `AUTH_TOKEN_TTL_SECONDS` | `604800` | 7 days |
| `AUTH_CORS_ORIGINS` | `*` | Comma-separated; set to your domain in production |
| `AUTH_RATE_LIMIT_MAX` | `8` | Attempts per window |
| `AUTH_RATE_LIMIT_WINDOW_SECONDS` | `300` | Window length |
| `AUTH_COOKIE_SECURE` | `false` | Set `true` behind HTTPS |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | Bind address |

## Run

```bash
cargo run --release
```

## Test

```bash
cargo test                 # 25 tests: unit + full HTTP stack in-process
python3 live_check.py      # 19 checks against a real running server
python3 live_migration_check.py   # live bcrypt -> Argon2id proof
```

## Security notes

- **No account enumeration:** unknown email and wrong password return the
  identical `401 Incorrect email or password.`
- **Argon2 runs on a blocking thread** (`spawn_blocking`) so CPU-bound hashing
  never stalls the async reactor. This is the detail most ports get wrong.
- **JWT leeway is zero.** `jsonwebtoken` defaults to 60 seconds of clock skew,
  which would keep an expired token valid for a further minute.
- **HttpOnly, SameSite=Lax cookie** plus a bearer token, so both browser and
  API clients work.
- **Rate limiting** is in-memory; swap for Redis if you run multiple instances.

## Production checklist

- [ ] Set `AUTH_SECRET_KEY` to a 32-byte random value
- [ ] Set `AUTH_CORS_ORIGINS` to your real domain
- [ ] Set `AUTH_COOKIE_SECURE=true` behind HTTPS
- [ ] Move rate limiting to Redis for multi-instance deployments
- [ ] Point `AUTH_DATABASE_URL` at Postgres