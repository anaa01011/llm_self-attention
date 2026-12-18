#!/usr/bin/env python3
"""Live end-to-end check against a real running auth-rs server."""
import json
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8099"
passed = 0
failed = 0


def header(headers, name):
    """Case-insensitive header lookup."""
    for k, v in headers.items():
        if k.lower() == name.lower():
            return v
    return ""


def check(label, expected, actual):
    global passed, failed
    if expected == actual:
        print(f"  PASS  {label} ({actual})")
        passed += 1
    else:
        print(f"  FAIL  {label} (expected {expected}, got {actual})")
        failed += 1


def call(method, path, payload=None, token=None, cookie=None):
    """Return (status, parsed_body, headers)."""
    url = BASE + path
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if payload is not None:
        req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    if cookie:
        req.add_header("Cookie", cookie)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode()
            try:
                body = json.loads(raw)
            except json.JSONDecodeError:
                body = raw
            return resp.status, body, dict(resp.headers)
    except urllib.error.HTTPError as e:
        raw = e.read().decode()
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = raw
        return e.code, body, dict(e.headers)


print("=== 1. health ===")
status, body, _ = call("GET", "/api/health")
check("GET /api/health", 200, status)
print(f"  body: {body}")

print("=== 2. signup ===")
status, body, headers = call(
    "POST",
    "/api/auth/signup",
    {"email": "live@example.com", "password": "hunter2pass", "name": "Live User"},
)
check("POST /api/auth/signup", 201, status)
token = body.get("access_token", "") if isinstance(body, dict) else ""
print(f"  token length: {len(token)}")
print(f"  user: {body.get('user') if isinstance(body, dict) else body}")
check("password_hash not leaked", True, "password_hash" not in json.dumps(body))

print("=== 3. duplicate signup ===")
status, _, _ = call(
    "POST", "/api/auth/signup", {"email": "live@example.com", "password": "hunter2pass"}
)
check("duplicate -> 409", 409, status)

print("=== 4. weak password ===")
status, _, _ = call(
    "POST", "/api/auth/signup", {"email": "weak@example.com", "password": "short"}
)
check("weak password -> 422", 422, status)

print("=== 5. login correct ===")
status, body, headers = call(
    "POST", "/api/auth/login", {"email": "live@example.com", "password": "hunter2pass"}
)
check("POST /api/auth/login", 200, status)
set_cookie = header(headers, "set-cookie")
check("Set-Cookie present", True, "access_token=" in set_cookie)
check("cookie is HttpOnly", True, "HttpOnly" in set_cookie)

print("=== 6. login wrong password ===")
status, body_wrong, _ = call(
    "POST", "/api/auth/login", {"email": "live@example.com", "password": "wrongpass1"}
)
check("wrong password -> 401", 401, status)

print("=== 7. login unknown email ===")
status, body_unknown, _ = call(
    "POST", "/api/auth/login", {"email": "ghost@example.com", "password": "wrongpass1"}
)
check("unknown email -> 401", 401, status)
check(
    "no account enumeration (identical detail)",
    body_wrong.get("detail"),
    body_unknown.get("detail"),
)

print("=== 8. /me with token ===")
status, body, _ = call("GET", "/api/auth/me", token=token)
check("GET /me with token", 200, status)
print(f"  body: {body}")

print("=== 9. /me without token ===")
status, _, _ = call("GET", "/api/auth/me")
check("GET /me without token -> 401", 401, status)

print("=== 10. /me with bad token ===")
status, _, _ = call("GET", "/api/auth/me", token="not.a.token")
check("GET /me bad token -> 401", 401, status)

print("=== 11. cookie-only auth (no bearer) ===")
status, _, _ = call("GET", "/api/auth/me", cookie=f"access_token={token}")
check("GET /me via cookie", 200, status)

print("=== 12. logout ===")
status, _, headers = call("POST", "/api/auth/logout")
check("POST /api/auth/logout", 200, status)
check("logout clears cookie", True, "Max-Age=0" in header(headers, "set-cookie"))

print("=== 13. email normalisation ===")
status, body, _ = call(
    "POST",
    "/api/auth/signup",
    {"email": "  MixedCase@Example.COM  ", "password": "hunter2pass"},
)
check("mixed-case signup accepted", 201, status)
check(
    "email stored lower-cased",
    "mixedcase@example.com",
    body.get("user", {}).get("email") if isinstance(body, dict) else None,
)

print()
print(f"=== RESULT: {passed} passed, {failed} failed ===")
raise SystemExit(1 if failed else 0)