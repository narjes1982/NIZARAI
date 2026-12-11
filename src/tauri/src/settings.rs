use crate::database::{get_settings, update_settings};
use crate::models::Settings;
use crate::error::NizaraiError;
use tauri::AppHandle;

pub async fn load_settings(app_handle: &AppHandle) -> Result<Settings, NizaraiError> {
    let pool = crate::database::init_db(app_handle).await?;
    get_settings(&pool).await
}

pub async fn save_settings(app_handle: &AppHandle, settings: Settings) -> Result<(), NizaraiError> {
    let pool = crate::database::init_db(app_handle).await?;
    update_settings(&pool, &settings).await
}

pub fn get_model_dir(settings: &Settings, default: &str) -> String {
    settings.model_dir.clone().unwrap_or_else(|| default.to_string())
}

pub fn get_video_model_dir(settings: &Settings, default: &str) -> String {
    settings.video_model_dir.clone().unwrap_or_else(|| default.to_string())
}

pub fn get_i2v_model_dir(settings: &Settings, default: &str) -> String {
    settings.i2v_model_dir.clone().unwrap_or_else(|| default.to_string())
}