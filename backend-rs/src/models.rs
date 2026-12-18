//! Database row types.

use serde::Serialize;
use sqlx::FromRow;

/// A registered account.
///
/// `password_hash` is present on the row but never serialised into a response.
#[derive(Debug, Clone, FromRow)]
pub struct User {
    /// Primary key.
    pub id: i64,
    /// Lower-cased, unique email.
    pub email: String,
    /// Display name.
    pub name: String,
    /// Argon2id (or legacy bcrypt) hash. Never leaves the server.
    pub password_hash: String,
    /// Creation timestamp (RFC 3339).
    pub created_at: String,
}

/// The public projection of a [`User`], safe to return to clients.
#[derive(Debug, Clone, Serialize)]
pub struct UserResponse {
    /// Primary key.
    pub id: i64,
    /// Email address.
    pub email: String,
    /// Display name.
    pub name: String,
    /// Creation timestamp.
    pub created_at: String,
}

impl From<User> for UserResponse {
    fn from(u: User) -> Self {
        Self {
            id: u.id,
            email: u.email,
            name: u.name,
            created_at: u.created_at,
        }
    }
}