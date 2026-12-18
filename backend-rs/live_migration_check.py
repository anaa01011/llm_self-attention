#!/usr/bin/env python3
"""Live proof that a legacy bcrypt account is upgraded to Argon2id on login.

Seeds a bcrypt hash directly into the running server's database, logs in over
real HTTP, then reads the row back to confirm the hash was rewritten.
"""
import json
import sqlite3
import urllib.error
import urllib.request

import bcrypt

BASE = "http://127.0.0.1:8099"
DB = "live.db"
EMAIL = "legacy-live@example.com"
PASSWORD = "hunter2pass"

# 1. Seed a legacy bcrypt account, exactly as the Python service would have.
legacy_hash = bcrypt.hashpw(PASSWORD.encode(), bcrypt.gensalt(rounds=4)).decode()
conn = sqlite3.connect(DB)
conn.execute(
    "INSERT OR REPLACE INTO users (email, name, password_hash, created_at) VALUES (?, ?, ?, ?)",
    (EMAIL, "Legacy Live", legacy_hash, "2026-01-01T00:00:00Z"),
)
conn.commit()
print(f"1. seeded legacy hash: {legacy_hash[:20]}...")
assert legacy_hash.startswith("$2"), "seed must be bcrypt"
conn.close()


def login(password):
    req = urllib.request.Request(
        BASE + "/api/auth/login",
        data=json.dumps({"email": EMAIL, "password": password}).encode(),
        method="POST",
    )
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status
    except urllib.error.HTTPError as e:
        return e.code


# 2. The legacy password must still authenticate.
status = login(PASSWORD)
print(f"2. legacy login status: {status}")
assert status == 200, f"legacy login failed with {status}"

# 3. The stored hash must now be Argon2id.
conn = sqlite3.connect(DB)
after = conn.execute(
    "SELECT password_hash FROM users WHERE email = ?", (EMAIL,)
).fetchone()[0]
conn.close()
print(f"3. hash after login: {after[:20]}...")
assert after.startswith("$argon2id$"), f"not upgraded: {after}"

# 4. The plaintext must not appear anywhere in the row.
conn = sqlite3.connect(DB)
row = conn.execute(
    "SELECT email, name, password_hash FROM users WHERE email = ?", (EMAIL,)
).fetchone()
conn.close()
assert PASSWORD not in json.dumps(row), "plaintext leaked into the database"
print("4. plaintext absent from the row: True")

# 5. A second login must still work after the upgrade.
status = login(PASSWORD)
print(f"5. login after upgrade: {status}")
assert status == 200

# 6. A wrong password must not rewrite the hash.
before = after
login("wrongpass1")
conn = sqlite3.connect(DB)
after_fail = conn.execute(
    "SELECT password_hash FROM users WHERE email = ?", (EMAIL,)
).fetchone()[0]
conn.close()
assert after_fail == before, "a failed login rewrote the hash"
print("6. failed login left the hash untouched: True")

print("\n=== LIVE MIGRATION VERIFIED: bcrypt -> Argon2id ===")