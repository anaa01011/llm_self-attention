//! Authentication routes.

use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::Utc;
use validator::Validate;

use crate::error::{AppError, AppResult};
use crate::middleware::{AuthUser, SESSION_COOKIE};
use crate::models::{User, UserResponse};
use crate::schema::{AuthResponse, LoginRequest, MessageResponse, SignupRequest};
use crate::security::{encode_token, hash_password, needs_rehash, verify_password};
use crate::state::AppState;

/// Build the `/api/auth` router.
pub fn router() -> Router<AppState> {
    Router::new()
        .route("/signup", post(signup))
        .route("/login", post(login))
        .route("/logout", post(logout))
        .route("/me", get(me))
}

/// `POST /api/auth/signup` - create an account and return a session token.
async fn signup(
    State(state): State<AppState>,
    Json(payload): Json<SignupRequest>,
) -> AppResult<Response> {
    payload
        .validate()
        .map_err(|e| AppError::Validation(first_message(&e)))?;
    payload.validate_strength()?;

    let email = payload.normalized_email();
    let name = payload.normalized_name();

    if !state.limiter.check(&format!("signup:{email}")).await {
        return Err(AppError::RateLimited);
    }

    // Argon2 is CPU-bound: keep it off the async reactor.
    let password = payload.password.clone();
    let hash = tokio::task::spawn_blocking(move || hash_password(&password))
        .await
        .map_err(|e| AppError::Internal(e.into()))?
        .map_err(AppError::Internal)?;

    let created_at = Utc::now().to_rfc3339();

    let result = sqlx::query(
        "INSERT INTO users (email, name, password_hash, created_at) VALUES (?, ?, ?, ?)",
    )
    .bind(&email)
    .bind(&name)
    .bind(&hash)
    .bind(&created_at)
    .execute(&state.pool)
    .await;

    if let Err(sqlx::Error::Database(db_err)) = &result {
        if db_err.is_unique_violation() {
            return Err(AppError::EmailTaken);
        }
    }
    let outcome = result.map_err(|e| AppError::Internal(e.into()))?;

    let user = User {
        id: outcome.last_insert_rowid(),
        email,
        name,
        password_hash: hash,
        created_at,
    };

    Ok(auth_response(&state, user, StatusCode::CREATED))
}

/// `POST /api/auth/login` - exchange credentials for a session token.
async fn login(
    State(state): State<AppState>,
    Json(payload): Json<LoginRequest>,
) -> AppResult<Response> {
    payload
        .validate()
        .map_err(|e| AppError::Validation(first_message(&e)))?;

    let email = payload.normalized_email();

    if !state.limiter.check(&format!("login:{email}")).await {
        return Err(AppError::RateLimited);
    }

    let user = sqlx::query_as::<_, User>(
        "SELECT id, email, name, password_hash, created_at FROM users WHERE email = ?",
    )
    .bind(&email)
    .fetch_optional(&state.pool)
    .await
    .map_err(|e| AppError::Internal(e.into()))?;

    // Unknown email and wrong password must be indistinguishable.
    let Some(user) = user else {
        return Err(AppError::InvalidCredentials);
    };

    let password = payload.password.clone();
    let stored = user.password_hash.clone();
    let ok = tokio::task::spawn_blocking(move || verify_password(&password, &stored))
        .await
        .map_err(|e| AppError::Internal(e.into()))?;

    if !ok {
        return Err(AppError::InvalidCredentials);
    }

    // Transparent upgrade: a legacy bcrypt (or weak-parameter Argon2) hash is
    // replaced with a current Argon2id hash now that we hold the plaintext.
    let mut user = user;
    if needs_rehash(&user.password_hash) {
        let password = payload.password.clone();
        if let Ok(new_hash) =
            tokio::task::spawn_blocking(move || hash_password(&password)).await
        {
            if let Ok(new_hash) = new_hash {
                let _ = sqlx::query("UPDATE users SET password_hash = ? WHERE id = ?")
                    .bind(&new_hash)
                    .bind(user.id)
                    .execute(&state.pool)
                    .await;
                user.password_hash = new_hash;
            }
        }
    }

    Ok(auth_response(&state, user, StatusCode::OK))
}

/// `POST /api/auth/logout` - clear the session cookie.
async fn logout() -> impl IntoResponse {
    let cookie = format!(
        "{SESSION_COOKIE}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0"
    );
    (
        StatusCode::OK,
        [(header::SET_COOKIE, cookie)],
        Json(MessageResponse {
            detail: "Signed out.".into(),
        }),
    )
}

/// `GET /api/auth/me` - the current user.
async fn me(auth: AuthUser) -> Json<UserResponse> {
    Json(auth.0.into())
}

/// Build the auth response body and attach the session cookie.
fn auth_response(state: &AppState, user: User, status: StatusCode) -> Response {
    let token = match encode_token(user.id, &state.config.secret_key, state.config.token_ttl_seconds)
    {
        Ok(t) => t,
        Err(e) => return AppError::Internal(e).into_response(),
    };

    let body = AuthResponse {
        user: user.into(),
        access_token: token.clone(),
        token_type: "bearer".into(),
    };

    let mut cookie = format!(
        "{SESSION_COOKIE}={token}; Path=/; HttpOnly; SameSite=Lax; Max-Age={}",
        state.config.token_ttl_seconds
    );
    if state.config.cookie_secure {
        cookie.push_str("; Secure");
    }

    let mut response = (status, Json(body)).into_response();
    if let Ok(value) = HeaderValue::from_str(&cookie) {
        response.headers_mut().insert(header::SET_COOKIE, value);
    }
    response
}

/// Extract the first validation message, for parity with Pydantic's output.
fn first_message(errors: &validator::ValidationErrors) -> String {
    for (_field, field_errors) in errors.field_errors() {
        for error in field_errors {
            if let Some(message) = &error.message {
                return message.to_string();
            }
        }
    }
    "Invalid request.".to_string()
}