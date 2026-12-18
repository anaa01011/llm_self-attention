# Production image for the Deep Reasoning LLM auth API + static site.
#
# Build from the repository root so the image can see both `backend/` and
# `site/`:
#
#   docker build -t drl-auth .
#   docker run -p 8000:8000 -e AUTH_SECRET_KEY=... drl-auth
#
FROM python:3.12-slim AS runtime

# Fail fast, log unbuffered, keep the image small.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8000 \
    WEB_CONCURRENCY=2

WORKDIR /app

# curl is used by the container healthcheck below.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Dependencies first so code edits do not invalidate the pip layer.
COPY backend/requirements.txt ./backend/requirements.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install -r backend/requirements.txt

# Application code and the static site it serves.
COPY backend ./backend
COPY site ./site

# Run as an unprivileged user; the app writes nothing except its SQLite file.
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Liveness probe: the platform restarts the container if this fails.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT}/api/health" || exit 1

# Uvicorn's own multi-process supervisor: no deprecated worker classes, and
# `--proxy-headers` makes the client IP correct behind a load balancer (the
# rate limiter keys on it).
CMD ["sh", "-c", "exec uvicorn backend.app:app \
    --host 0.0.0.0 \
    --port ${PORT} \
    --workers ${WEB_CONCURRENCY} \
    --proxy-headers \
    --forwarded-allow-ips='*' \
    --no-server-header"]