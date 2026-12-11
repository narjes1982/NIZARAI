use crate::models::{Asset, GenerationHistory, Settings};
use sqlx::{sqlite::SqlitePoolOptions, Row, SqlitePool};
use std::path::PathBuf;
use tauri::Manager;

#[allow(dead_code)]
pub const DB_VERSION: u32 = 1;

enum SqlArg {
    Int(i64),
    Text(String),
}

pub async fn init_db(app_handle: &tauri::AppHandle) -> Result<SqlitePool, crate::error::NizaraiError> {
    let app_data_dir = get_app_data_dir(app_handle)?;
    std::fs::create_dir_all(&app_data_dir)?;

    let db_path = app_data_dir.join("nizarai.db");
    let db_url = format!("sqlite://{}?mode=rwc", db_path.display());

    let pool = SqlitePoolOptions::new()
        .max_connections(5)
        .connect(&db_url)
        .await?;

    run_migrations(&pool).await?;
    Ok(pool)
}

fn get_app_data_dir(app_handle: &tauri::AppHandle) -> Result<PathBuf, crate::error::NizaraiError> {
    let path = app_handle
        .path()
        .app_data_dir()
        .map_err(|e| crate::error::NizaraiError::Process(e.to_string()))?;
    Ok(path)
}

async fn run_migrations(pool: &SqlitePool) -> Result<(), crate::error::NizaraiError> {
    sqlx::query(
        r#"
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        "#,
    )
    .execute(pool)
    .await?;

    sqlx::query(
        r#"
        CREATE TABLE IF NOT EXISTS assets (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            path TEXT NOT NULL UNIQUE,
            asset_type TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            seed INTEGER,
            width INTEGER,
            height INTEGER,
            num_inference_steps INTEGER,
            guidance_scale REAL,
            num_frames INTEGER,
            fps INTEGER,
            metadata_json TEXT
        );
        "#,
    )
    .execute(pool)
    .await?;

    sqlx::query(
        r#"
        CREATE INDEX IF NOT EXISTS idx_assets_created_at ON assets(created_at DESC);
        "#,
    )
    .execute(pool)
    .await?;

    sqlx::query(
        r#"
        CREATE INDEX IF NOT EXISTS idx_assets_type ON assets(asset_type);
        "#,
    )
    .execute(pool)
    .await?;

    sqlx::query(
        r#"
        CREATE INDEX IF NOT EXISTS idx_assets_seed ON assets(seed);
        "#,
    )
    .execute(pool)
    .await?;

    sqlx::query(
        r#"
        CREATE TABLE IF NOT EXISTS generation_history (
            id TEXT PRIMARY KEY,
            operation_type TEXT NOT NULL,
            prompt TEXT,
            seed INTEGER,
            width INTEGER,
            height INTEGER,
            steps INTEGER,
            guidance REAL,
            num_frames INTEGER,
            fps INTEGER,
            cpu_offload INTEGER NOT NULL,
            duration_ms INTEGER,
            success INTEGER NOT NULL,
            error_message TEXT,
            created_at TEXT NOT NULL
        );
        "#,
    )
    .execute(pool)
    .await?;

    sqlx::query(
        r#"
        CREATE INDEX IF NOT EXISTS idx_history_created_at ON generation_history(created_at DESC);
        "#,
    )
    .execute(pool)
    .await?;

    let default_settings = Settings::default();
    let settings_json = serde_json::to_string(&default_settings)?;
    sqlx::query(
        r#"
        INSERT OR IGNORE INTO settings (key, value) VALUES ('app_settings', ?)
        "#,
    )
    .bind(&settings_json)
    .execute(pool)
    .await?;

    Ok(())
}

pub async fn get_settings(pool: &SqlitePool) -> Result<Settings, crate::error::NizaraiError> {
    let row = sqlx::query("SELECT value FROM settings WHERE key = 'app_settings'")
        .fetch_one(pool)
        .await?;
    let value: String = row.get("value");
    let settings: Settings = serde_json::from_str(&value)?;
    Ok(settings)
}

pub async fn update_settings(pool: &SqlitePool, settings: &Settings) -> Result<(), crate::error::NizaraiError> {
    let value = serde_json::to_string(settings)?;
    sqlx::query("UPDATE settings SET value = ? WHERE key = 'app_settings'")
        .bind(&value)
        .execute(pool)
        .await?;
    Ok(())
}

pub async fn insert_asset(pool: &SqlitePool, asset: &Asset) -> Result<(), crate::error::NizaraiError> {
    sqlx::query(
        r#"
        INSERT INTO assets (id, name, path, asset_type, size_bytes, created_at, seed, width, height,
                           num_inference_steps, guidance_scale, num_frames, fps, metadata_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        "#,
    )
    .bind(asset.id.to_string())
    .bind(&asset.name)
    .bind(&asset.path)
    .bind(&asset.asset_type)
    .bind(asset.size_bytes)
    .bind(asset.created_at.to_rfc3339())
    .bind(asset.seed)
    .bind(asset.width.map(|v| v as i64))
    .bind(asset.height.map(|v| v as i64))
    .bind(asset.num_inference_steps.map(|v| v as i64))
    .bind(asset.guidance_scale)
    .bind(asset.num_frames.map(|v| v as i64))
    .bind(asset.fps.map(|v| v as i64))
    .bind(&asset.metadata_json)
    .execute(pool)
    .await?;
    Ok(())
}

pub async fn list_assets(
    pool: &SqlitePool,
    limit: Option<u32>,
    seed_filter: Option<i64>,
    asset_type: Option<&str>,
) -> Result<Vec<Asset>, crate::error::NizaraiError> {
    let mut query = "SELECT * FROM assets WHERE 1=1".to_string();
    let mut args: Vec<SqlArg> = Vec::new();

    if let Some(seed) = seed_filter {
        query.push_str(" AND seed = ?");
        args.push(SqlArg::Int(seed));
    }

    if let Some(t) = asset_type {
        if t != "all" {
            query.push_str(" AND asset_type = ?");
            args.push(SqlArg::Text(t.to_string()));
        }
    }

    query.push_str(" ORDER BY created_at DESC");

    if let Some(l) = limit {
        query.push_str(" LIMIT ?");
        args.push(SqlArg::Int(l as i64));
    }

    let mut q = sqlx::query_as::<_, Asset>(&query);
    for arg in args {
        q = match arg {
            SqlArg::Int(v) => q.bind(v),
            SqlArg::Text(v) => q.bind(v),
        };
    }

    let assets = q.fetch_all(pool).await?;
    Ok(assets)
}

pub async fn delete_asset(pool: &SqlitePool, path: &str) -> Result<(), crate::error::NizaraiError> {
    sqlx::query("DELETE FROM assets WHERE path = ?")
        .bind(path)
        .execute(pool)
        .await?;
    Ok(())
}

pub async fn insert_generation_history(
    pool: &SqlitePool,
    history: &GenerationHistory,
) -> Result<(), crate::error::NizaraiError> {
    sqlx::query(
        r#"
        INSERT INTO generation_history (id, operation_type, prompt, seed, width, height, steps, guidance,
                                       num_frames, fps, cpu_offload, duration_ms, success, error_message, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        "#,
    )
    .bind(history.id.to_string())
    .bind(&history.operation_type)
    .bind(&history.prompt)
    .bind(history.seed)
    .bind(history.width.map(|v| v as i64))
    .bind(history.height.map(|v| v as i64))
    .bind(history.steps.map(|v| v as i64))
    .bind(history.guidance)
    .bind(history.num_frames.map(|v| v as i64))
    .bind(history.fps.map(|v| v as i64))
    .bind(history.cpu_offload as i64)
    .bind(history.duration_ms)
    .bind(history.success as i64)
    .bind(&history.error_message)
    .bind(history.created_at.to_rfc3339())
    .execute(pool)
    .await?;
    Ok(())
}

#[allow(dead_code)]
pub async fn list_generation_history(
    pool: &SqlitePool,
    limit: Option<u32>,
) -> Result<Vec<GenerationHistory>, crate::error::NizaraiError> {
    let mut query_str = "SELECT * FROM generation_history ORDER BY created_at DESC".to_string();
    if let Some(l) = limit {
        query_str.push_str(&format!(" LIMIT {}", l));
    }

    let history = sqlx::query_as::<_, GenerationHistory>(&query_str)
        .fetch_all(pool)
        .await?;
    Ok(history)
}

#[allow(dead_code)]
pub async fn get_asset_by_path(pool: &SqlitePool, path: &str) -> Result<Option<Asset>, crate::error::NizaraiError> {
    let asset = sqlx::query_as::<_, Asset>("SELECT * FROM assets WHERE path = ?")
        .bind(path)
        .fetch_optional(pool)
        .await?;
    Ok(asset)
}