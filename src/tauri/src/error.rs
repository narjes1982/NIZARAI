use thiserror::Error;

#[derive(Error, Debug)]
pub enum NizaraiError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Database error: {0}")]
    Database(#[from] sqlx::Error),

    #[error("Tauri error: {0}")]
    Tauri(#[from] tauri::Error),

    #[error("RPC error: {0}")]
    Rpc(String),

    #[error("Process error: {0}")]
    Process(String),

    #[error("Model not found: {0}")]
    ModelNotFound(String),

    #[error("Generation failed: {0}")]
    GenerationFailed(String),

    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),

    #[error("Timeout: {0}")]
    Timeout(String),

    #[error("Not initialized")]
    NotInitialized,
}

impl From<NizaraiError> for String {
    fn from(err: NizaraiError) -> Self {
        err.to_string()
    }
}

#[allow(dead_code)]
pub type Result<T> = std::result::Result<T, NizaraiError>;