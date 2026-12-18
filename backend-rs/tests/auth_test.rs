//! Integration tests: the full HTTP stack, in-process.
//!
//! Each test builds the real router against a fresh temporary SQLite database
//! and drives it with `tower::ServiceExt::oneshot`, so routing, extraction,
//! validation, hashing, JWT and error mapping are all exercised end to end
//! without binding a port.

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

use auth_rs::config::Config;
use auth_rs::state::AppState;

/// A router plus the state behind it, so tests can inspect the database.
struct Harness {
    app: axum::Router,
    state: AppState,
}

/// Build a router backed by a unique temporary database.
async fn test_app() -> Harness {
    let dir = std::env::temp_dir().join(format!("auth-rs-test-{}", unique_suffix()));
    std::fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join("test.db");

    let mut config = Config::from_env().unwrap();
    config.database_url = format!("sqlite://{}?mode=rwc", db_path.display());
    config.secret_key = "integration-test-secret".to_string();
    config.rate_limit_max = 1000; // keep tests independent of the limiter
    config.cors_origins = vec!["*".to_string()];

    let pool = auth_rs::db::init_pool(&config.database_url).await.unwrap();
    let state = AppState::new(pool, config);
    let app = auth_rs::routes::app_router(state.clone());

    Harness { app, state }
}

/// Cheap unique suffix for temp paths.
fn unique_suffix() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    format!("{nanos}-{:?}", std::thread::current().id())
}

/// POST a JSON body and return (status, parsed body, set-cookie header).
async fn post_json(
    app: &axum::Router,
    path: &str,
    body: Value,
) -> (StatusCode, Value, Option<String>) {
    let request = Request::builder()
        .method("POST")
        .uri(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();

    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let cookie = response
        .headers()
        .get(header::SET_COOKIE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let parsed: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, parsed, cookie)
}

/// GET with an optional bearer token.
async fn get_with_token(
    app: &axum::Router,
    path: &str,
    token: Option<&str>,
) -> (StatusCode, Value) {
    let mut builder = Request::builder().method("GET").uri(path);
    if let Some(t) = token {
        builder = builder.header(header::AUTHORIZATION, format!("Bearer {t}"));
    }
    let response = app
        .clone()
        .oneshot(builder.body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let parsed: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, parsed)
}

#[tokio::test]
async fn signup_creates_account_and_returns_token() {
    let h = test_app().await;
    let (status, body, cookie) = post_json(
        &h.app,
        "/api/auth/signup",
        json!({"email": "alice@example.com", "password": "hunter2pass", "name": "Alice"}),
    )
    .await;

    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(body["user"]["email"], "alice@example.com");
    assert_eq!(body["user"]["name"], "Alice");
    assert_eq!(body["token_type"], "bearer");
    assert!(body["access_token"].as_str().unwrap().len() > 20);
    // The hash must never be serialised.
    assert!(body["user"].get("password_hash").is_none());
    // A session cookie must be set.
    let cookie = cookie.expect("Set-Cookie header");
    assert!(cookie.contains("access_token="));
    assert!(cookie.contains("HttpOnly"));
}

#[tokio::test]
async fn signup_rejects_duplicate_email() {
    let h = test_app().await;
    let payload = json!({"email": "dup@example.com", "password": "hunter2pass"});

    let (first, _, _) = post_json(&h.app, "/api/auth/signup", payload.clone()).await;
    assert_eq!(first, StatusCode::CREATED);

    let (second, body, _) = post_json(&h.app, "/api/auth/signup", payload).await;
    assert_eq!(second, StatusCode::CONFLICT);
    assert!(body["detail"].as_str().unwrap().contains("already exists"));
}

#[tokio::test]
async fn signup_rejects_weak_passwords() {
    let h = test_app().await;

    let (short, _, _) = post_json(
        &h.app,
        "/api/auth/signup",
        json!({"email": "a@example.com", "password": "Ab1"}),
    )
    .await;
    assert_eq!(short, StatusCode::UNPROCESSABLE_ENTITY);

    let (no_digit, _, _) = post_json(
        &h.app,
        "/api/auth/signup",
        json!({"email": "b@example.com", "password": "onlyletters"}),
    )
    .await;
    assert_eq!(no_digit, StatusCode::UNPROCESSABLE_ENTITY);

    let (bad_email, _, _) = post_json(
        &h.app,
        "/api/auth/signup",
        json!({"email": "not-an-email", "password": "hunter2pass"}),
    )
    .await;
    assert_eq!(bad_email, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn login_succeeds_and_fails_correctly() {
    let h = test_app().await;
    post_json(
        &h.app,
        "/api/auth/signup",
        json!({"email": "bob@example.com", "password": "hunter2pass"}),
    )
    .await;

    let (ok, body, _) = post_json(
        &h.app,
        "/api/auth/login",
        json!({"email": "bob@example.com", "password": "hunter2pass"}),
    )
    .await;
    assert_eq!(ok, StatusCode::OK);
    assert_eq!(body["user"]["email"], "bob@example.com");

    let (wrong, _, _) = post_json(
        &h.app,
        "/api/auth/login",
        json!({"email": "bob@example.com", "password": "wrongpass1"}),
    )
    .await;
    assert_eq!(wrong, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn unknown_email_and_wrong_password_are_indistinguishable() {
    let h = test_app().await;
    post_json(
        &h.app,
        "/api/auth/signup",
        json!({"email": "carol@example.com", "password": "hunter2pass"}),
    )
    .await;

    let (_, wrong_pw, _) = post_json(
        &h.app,
        "/api/auth/login",
        json!({"email": "carol@example.com", "password": "wrongpass1"}),
    )
    .await;
    let (_, unknown, _) = post_json(
        &h.app,
        "/api/auth/login",
        json!({"email": "nobody@example.com", "password": "wrongpass1"}),
    )
    .await;

    assert_eq!(wrong_pw["detail"], unknown["detail"]);
}

#[tokio::test]
async fn me_requires_a_valid_token() {
    let h = test_app().await;
    let (_, body, _) = post_json(
        &h.app,
        "/api/auth/signup",
        json!({"email": "dave@example.com", "password": "hunter2pass"}),
    )
    .await;
    let token = body["access_token"].as_str().unwrap().to_string();

    let (ok, me) = get_with_token(&h.app, "/api/auth/me", Some(&token)).await;
    assert_eq!(ok, StatusCode::OK);
    assert_eq!(me["email"], "dave@example.com");

    let (none, _) = get_with_token(&h.app, "/api/auth/me", None).await;
    assert_eq!(none, StatusCode::UNAUTHORIZED);

    let (bad, _) = get_with_token(&h.app, "/api/auth/me", Some("not.a.token")).await;
    assert_eq!(bad, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn logout_clears_the_cookie() {
    let h = test_app().await;
    let (status, _, cookie) = post_json(&h.app, "/api/auth/logout", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    let cookie = cookie.expect("Set-Cookie header");
    assert!(cookie.contains("Max-Age=0"));
}

#[tokio::test]
async fn health_reports_database_status() {
    let h = test_app().await;
    let (status, body) = get_with_token(&h.app, "/api/health", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["status"], "ok");
    assert_eq!(body["database"], "ok");
}

#[tokio::test]
async fn email_is_normalised_to_lowercase() {
    let h = test_app().await;
    let (status, body, _) = post_json(
        &h.app,
        "/api/auth/signup",
        json!({"email": "  MixedCase@Example.COM  ", "password": "hunter2pass"}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(body["user"]["email"], "mixedcase@example.com");

    // Logging in with different casing must work.
    let (ok, _, _) = post_json(
        &h.app,
        "/api/auth/login",
        json!({"email": "MIXEDCASE@example.com", "password": "hunter2pass"}),
    )
    .await;
    assert_eq!(ok, StatusCode::OK);
}

#[tokio::test]
async fn name_defaults_to_email_local_part() {
    let h = test_app().await;
    let (_, body, _) = post_json(
        &h.app,
        "/api/auth/signup",
        json!({"email": "noname@example.com", "password": "hunter2pass"}),
    )
    .await;
    assert_eq!(body["user"]["name"], "noname");
}

#[tokio::test]
async fn stored_hash_is_argon2id_and_not_plaintext() {
    let h = test_app().await;
    post_json(
        &h.app,
        "/api/auth/signup",
        json!({"email": "hash@example.com", "password": "hunter2pass"}),
    )
    .await;

    let hash: String = sqlx::query_scalar("SELECT password_hash FROM users WHERE email = ?")
        .bind("hash@example.com")
        .fetch_one(&h.state.pool)
        .await
        .unwrap();

    assert!(hash.starts_with("$argon2id$"), "got {hash}");
    assert!(!hash.contains("hunter2pass"));
}

#[tokio::test]
async fn legacy_bcrypt_hash_is_upgraded_on_login() {
    let h = test_app().await;

    // Seed a legacy bcrypt account directly, as the Python service would have.
    let legacy_hash = bcrypt::hash("hunter2pass", 4).unwrap();
    assert!(legacy_hash.starts_with("$2"), "got {legacy_hash}");
    sqlx::query(
        "INSERT INTO users (email, name, password_hash, created_at) VALUES (?, ?, ?, ?)",
    )
    .bind("legacy@example.com")
    .bind("Legacy")
    .bind(&legacy_hash)
    .bind("2026-01-01T00:00:00Z")
    .execute(&h.state.pool)
    .await
    .unwrap();

    // The legacy password must still work.
    let (ok, _, _) = post_json(
        &h.app,
        "/api/auth/login",
        json!({"email": "legacy@example.com", "password": "hunter2pass"}),
    )
    .await;
    assert_eq!(ok, StatusCode::OK);

    // ...and the stored hash must now be Argon2id.
    let upgraded: String = sqlx::query_scalar("SELECT password_hash FROM users WHERE email = ?")
        .bind("legacy@example.com")
        .fetch_one(&h.state.pool)
        .await
        .unwrap();
    assert!(upgraded.starts_with("$argon2id$"), "got {upgraded}");

    // A second login still works after the upgrade.
    let (again, _, _) = post_json(
        &h.app,
        "/api/auth/login",
        json!({"email": "legacy@example.com", "password": "hunter2pass"}),
    )
    .await;
    assert_eq!(again, StatusCode::OK);
}

#[tokio::test]
async fn failed_login_does_not_rewrite_the_hash() {
    let h = test_app().await;

    let legacy_hash = bcrypt::hash("hunter2pass", 4).unwrap();
    sqlx::query(
        "INSERT INTO users (email, name, password_hash, created_at) VALUES (?, ?, ?, ?)",
    )
    .bind("keep@example.com")
    .bind("Keep")
    .bind(&legacy_hash)
    .bind("2026-01-01T00:00:00Z")
    .execute(&h.state.pool)
    .await
    .unwrap();

    let (status, _, _) = post_json(
        &h.app,
        "/api/auth/login",
        json!({"email": "keep@example.com", "password": "wrongpass1"}),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    let after: String = sqlx::query_scalar("SELECT password_hash FROM users WHERE email = ?")
        .bind("keep@example.com")
        .fetch_one(&h.state.pool)
        .await
        .unwrap();
    assert_eq!(after, legacy_hash, "a failed login must not touch the hash");
}

#[tokio::test]
async fn rate_limiter_blocks_after_the_limit() {
    let dir = std::env::temp_dir().join(format!("auth-rs-rl-{}", unique_suffix()));
    std::fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join("test.db");

    let mut config = Config::from_env().unwrap();
    config.database_url = format!("sqlite://{}?mode=rwc", db_path.display());
    config.secret_key = "rl-test-secret".to_string();
    config.rate_limit_max = 3;
    config.rate_limit_window_seconds = 300;

    let pool = auth_rs::db::init_pool(&config.database_url).await.unwrap();
    let state = AppState::new(pool, config);
    let app = auth_rs::routes::app_router(state);

    let mut last = StatusCode::OK;
    for _ in 0..5 {
        let (status, _, _) = post_json(
            &app,
            "/api/auth/login",
            json!({"email": "rl@example.com", "password": "hunter2pass"}),
        )
        .await;
        last = status;
    }
    assert_eq!(last, StatusCode::TOO_MANY_REQUESTS);
}