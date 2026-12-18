# Multi-stage build for the Rust auth service.
# Build:  docker build -t auth-rs backend-rs
# Run:    docker run -p 8000:8000 -e AUTH_SECRET_KEY=... auth-rs

# ---------- build ----------
FROM rust:1.83-slim AS builder

WORKDIR /build

# Cache dependencies separately from source for faster rebuilds.
COPY Cargo.toml Cargo.lock* ./
RUN mkdir src && echo "fn main() {}" > src/main.rs && \
    cargo build --release && \
    rm -rf src

COPY src ./src
COPY tests ./tests
RUN touch src/main.rs && cargo build --release

# ---------- runtime ----------
FROM debian:bookworm-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates curl && \
    rm -rf /var/lib/apt/lists/*

# Run as a non-root user.
RUN useradd --system --create-home --uid 10001 appuser

WORKDIR /app
COPY --from=builder /build/target/release/auth-rs /usr/local/bin/auth-rs

# Optional: serve the static site from /app/site.
RUN mkdir -p /app/site && chown -R appuser:appuser /app
USER appuser

ENV HOST=0.0.0.0 \
    PORT=8000 \
    AUTH_DATABASE_URL=sqlite:///app/data/auth.db?mode=rwc \
    AUTH_STATIC_DIR=/app/site

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

CMD ["auth-rs"]