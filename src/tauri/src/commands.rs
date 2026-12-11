use crate::database::{delete_asset, init_db, insert_asset, insert_generation_history, list_assets};
use crate::models::{Asset, GenerateImageParams, GenerateResult, ModelStatus, Settings, VideoResult};
use crate::process_manager::ProcessManager;
use crate::settings::{load_settings, save_settings};
use chrono::Utc;
use std::path::PathBuf;
use std::sync::Arc;
use tauri::{AppHandle, State};
use tokio::sync::Mutex;
use uuid::Uuid;

pub struct AppState {
    pub process_manager: Arc<Mutex<Option<ProcessManager>>>,
}

impl AppState {
    pub fn new() -> Self {
        Self {
            process_manager: Arc::new(Mutex::new(None)),
        }
    }
}

fn extract_metadata_width(metadata: &serde_json::Value) -> Option<u32> {
    metadata.get("width").and_then(|v| v.as_u64()).map(|v| v as u32)
}

fn extract_metadata_height(metadata: &serde_json::Value) -> Option<u32> {
    metadata.get("height").and_then(|v| v.as_u64()).map(|v| v as u32)
}

#[tauri::command]
async fn scan_model_dirs(state: State<'_, AppState>) -> Result<ModelStatus, String> {
    let pm_guard = state.process_manager.lock().await;
    if let Some(pm) = pm_guard.as_ref() {
        pm.health_check().await.map_err(|e| e.to_string())
    } else {
        Err("Process manager not initialized".to_string())
    }
}

#[tauri::command]
async fn get_system_status(state: State<'_, AppState>) -> Result<ModelStatus, String> {
    let pm_guard = state.process_manager.lock().await;
    if let Some(pm) = pm_guard.as_ref() {
        pm.health_check().await.map_err(|e| e.to_string())
    } else {
        Err("Process manager not initialized".to_string())
    }
}

#[tauri::command]
async fn generate_image(
    state: State<'_, AppState>,
    app: AppHandle,
    params: GenerateImageParams,
) -> Result<GenerateResult, String> {
    let start = std::time::Instant::now();
    let pm_guard = state.process_manager.lock().await;

    if let Some(pm) = pm_guard.as_ref() {
        let result = pm
            .rpc_call("generate_image", serde_json::to_value(&params).unwrap(), 300)
            .await
            .map_err(|e| e.to_string())?;

        let generate_result: GenerateResult = serde_json::from_value(result).map_err(|e| e.to_string())?;

        let pool = init_db(&app).await.map_err(|e| e.to_string())?;
        let asset = Asset {
            id: Uuid::new_v4(),
            name: PathBuf::from(&generate_result.file_path)
                .file_name()
                .unwrap()
                .to_string_lossy()
                .to_string(),
            path: generate_result.file_path.clone(),
            asset_type: "image".to_string(),
            size_bytes: std::fs::metadata(&generate_result.file_path).map(|m| m.len() as i64).unwrap_or(0),
            created_at: Utc::now(),
            seed: Some(generate_result.seed as i64),
            width: Some(params.width),
            height: Some(params.height),
            num_inference_steps: Some(params.steps),
            guidance_scale: Some(params.guidance),
            num_frames: None,
            fps: None,
            metadata_json: Some(serde_json::to_string(&generate_result.metadata).unwrap()),
        };
        let _ = insert_asset(&pool, &asset).await;

        let history = crate::models::GenerationHistory {
            id: Uuid::new_v4(),
            operation_type: "generate_image".to_string(),
            prompt: Some(params.prompt),
            seed: Some(params.seed.unwrap_or(0) as i64),
            width: Some(params.width),
            height: Some(params.height),
            steps: Some(params.steps),
            guidance: Some(params.guidance),
            num_frames: None,
            fps: None,
            cpu_offload: params.cpu_offload,
            duration_ms: Some(start.elapsed().as_millis() as i64),
            success: true,
            error_message: None,
            created_at: Utc::now(),
        };
        let _ = insert_generation_history(&pool, &history).await;

        Ok(generate_result)
    } else {
        Err("Process manager not initialized".to_string())
    }
}

#[tauri::command]
async fn img2img_edit(
    state: State<'_, AppState>,
    app: AppHandle,
    params: crate::models::Img2ImgParams,
) -> Result<GenerateResult, String> {
    let start = std::time::Instant::now();
    let pm_guard = state.process_manager.lock().await;

    if let Some(pm) = pm_guard.as_ref() {
        let result = pm
            .rpc_call("img2img_edit", serde_json::to_value(&params).unwrap(), 300)
            .await
            .map_err(|e| e.to_string())?;

        let generate_result: GenerateResult = serde_json::from_value(result).map_err(|e| e.to_string())?;

        let pool = init_db(&app).await.map_err(|e| e.to_string())?;
        let asset = Asset {
            id: Uuid::new_v4(),
            name: PathBuf::from(&generate_result.file_path)
                .file_name()
                .unwrap()
                .to_string_lossy()
                .to_string(),
            path: generate_result.file_path.clone(),
            asset_type: "image".to_string(),
            size_bytes: std::fs::metadata(&generate_result.file_path).map(|m| m.len() as i64).unwrap_or(0),
            created_at: Utc::now(),
            seed: Some(generate_result.seed as i64),
            width: extract_metadata_width(&generate_result.metadata),
            height: extract_metadata_height(&generate_result.metadata),
            num_inference_steps: Some(params.steps),
            guidance_scale: Some(params.guidance),
            num_frames: None,
            fps: None,
            metadata_json: Some(serde_json::to_string(&generate_result.metadata).unwrap()),
        };
        let _ = insert_asset(&pool, &asset).await;

        let history = crate::models::GenerationHistory {
            id: Uuid::new_v4(),
            operation_type: "img2img_edit".to_string(),
            prompt: Some(params.prompt),
            seed: Some(params.seed.unwrap_or(0) as i64),
            width: asset.width,
            height: asset.height,
            steps: Some(params.steps),
            guidance: Some(params.guidance),
            num_frames: None,
            fps: None,
            cpu_offload: params.cpu_offload,
            duration_ms: Some(start.elapsed().as_millis() as i64),
            success: true,
            error_message: None,
            created_at: Utc::now(),
        };
        let _ = insert_generation_history(&pool, &history).await;

        Ok(generate_result)
    } else {
        Err("Process manager not initialized".to_string())
    }
}

#[tauri::command]
async fn upscale_image(
    state: State<'_, AppState>,
    app: AppHandle,
    params: crate::models::UpscaleParams,
) -> Result<GenerateResult, String> {
    let start = std::time::Instant::now();
    let pm_guard = state.process_manager.lock().await;

    if let Some(pm) = pm_guard.as_ref() {
        let result = pm
            .rpc_call("upscale", serde_json::to_value(&params).unwrap(), 120)
            .await
            .map_err(|e| e.to_string())?;

        let generate_result: GenerateResult = serde_json::from_value(result).map_err(|e| e.to_string())?;

        let pool = init_db(&app).await.map_err(|e| e.to_string())?;
        let asset = Asset {
            id: Uuid::new_v4(),
            name: PathBuf::from(&generate_result.file_path)
                .file_name()
                .unwrap()
                .to_string_lossy()
                .to_string(),
            path: generate_result.file_path.clone(),
            asset_type: "image".to_string(),
            size_bytes: std::fs::metadata(&generate_result.file_path).map(|m| m.len() as i64).unwrap_or(0),
            created_at: Utc::now(),
            seed: Some(generate_result.seed as i64),
            width: extract_metadata_width(&generate_result.metadata),
            height: extract_metadata_height(&generate_result.metadata),
            num_inference_steps: Some(1),
            guidance_scale: Some(1.0),
            num_frames: None,
            fps: None,
            metadata_json: Some(serde_json::to_string(&generate_result.metadata).unwrap()),
        };
        let _ = insert_asset(&pool, &asset).await;

        let history = crate::models::GenerationHistory {
            id: Uuid::new_v4(),
            operation_type: "upscale".to_string(),
            prompt: None,
            seed: Some(generate_result.seed as i64),
            width: asset.width,
            height: asset.height,
            steps: Some(1),
            guidance: Some(1.0),
            num_frames: None,
            fps: None,
            cpu_offload: false,
            duration_ms: Some(start.elapsed().as_millis() as i64),
            success: true,
            error_message: None,
            created_at: Utc::now(),
        };
        let _ = insert_generation_history(&pool, &history).await;

        Ok(generate_result)
    } else {
        Err("Process manager not initialized".to_string())
    }
}

#[tauri::command]
async fn restore_image(
    state: State<'_, AppState>,
    app: AppHandle,
    params: crate::models::RestoreParams,
) -> Result<GenerateResult, String> {
    let start = std::time::Instant::now();
    let pm_guard = state.process_manager.lock().await;

    if let Some(pm) = pm_guard.as_ref() {
        let result = pm
            .rpc_call("restore", serde_json::to_value(&params).unwrap(), 120)
            .await
            .map_err(|e| e.to_string())?;

        let generate_result: GenerateResult = serde_json::from_value(result).map_err(|e| e.to_string())?;

        let pool = init_db(&app).await.map_err(|e| e.to_string())?;
        let asset = Asset {
            id: Uuid::new_v4(),
            name: PathBuf::from(&generate_result.file_path)
                .file_name()
                .unwrap()
                .to_string_lossy()
                .to_string(),
            path: generate_result.file_path.clone(),
            asset_type: "image".to_string(),
            size_bytes: std::fs::metadata(&generate_result.file_path).map(|m| m.len() as i64).unwrap_or(0),
            created_at: Utc::now(),
            seed: Some(generate_result.seed as i64),
            width: extract_metadata_width(&generate_result.metadata),
            height: extract_metadata_height(&generate_result.metadata),
            num_inference_steps: Some(1),
            guidance_scale: Some(1.0),
            num_frames: None,
            fps: None,
            metadata_json: Some(serde_json::to_string(&generate_result.metadata).unwrap()),
        };
        let _ = insert_asset(&pool, &asset).await;

        let history = crate::models::GenerationHistory {
            id: Uuid::new_v4(),
            operation_type: "restore".to_string(),
            prompt: None,
            seed: Some(generate_result.seed as i64),
            width: asset.width,
            height: asset.height,
            steps: Some(1),
            guidance: Some(1.0),
            num_frames: None,
            fps: None,
            cpu_offload: false,
            duration_ms: Some(start.elapsed().as_millis() as i64),
            success: true,
            error_message: None,
            created_at: Utc::now(),
        };
        let _ = insert_generation_history(&pool, &history).await;

        Ok(generate_result)
    } else {
        Err("Process manager not initialized".to_string())
    }
}

#[tauri::command]
async fn edit_image(
    state: State<'_, AppState>,
    app: AppHandle,
    params: crate::models::EditParams,
) -> Result<GenerateResult, String> {
    let start = std::time::Instant::now();
    let pm_guard = state.process_manager.lock().await;

    if let Some(pm) = pm_guard.as_ref() {
        let result = pm
            .rpc_call("edit", serde_json::to_value(&params).unwrap(), 120)
            .await
            .map_err(|e| e.to_string())?;

        let generate_result: GenerateResult = serde_json::from_value(result).map_err(|e| e.to_string())?;

        let pool = init_db(&app).await.map_err(|e| e.to_string())?;
        let asset = Asset {
            id: Uuid::new_v4(),
            name: PathBuf::from(&generate_result.file_path)
                .file_name()
                .unwrap()
                .to_string_lossy()
                .to_string(),
            path: generate_result.file_path.clone(),
            asset_type: "image".to_string(),
            size_bytes: std::fs::metadata(&generate_result.file_path).map(|m| m.len() as i64).unwrap_or(0),
            created_at: Utc::now(),
            seed: Some(generate_result.seed as i64),
            width: extract_metadata_width(&generate_result.metadata),
            height: extract_metadata_height(&generate_result.metadata),
            num_inference_steps: Some(1),
            guidance_scale: Some(1.0),
            num_frames: None,
            fps: None,
            metadata_json: Some(serde_json::to_string(&generate_result.metadata).unwrap()),
        };
        let _ = insert_asset(&pool, &asset).await;

        let history = crate::models::GenerationHistory {
            id: Uuid::new_v4(),
            operation_type: "edit".to_string(),
            prompt: None,
            seed: Some(generate_result.seed as i64),
            width: asset.width,
            height: asset.height,
            steps: Some(1),
            guidance: Some(1.0),
            num_frames: None,
            fps: None,
            cpu_offload: false,
            duration_ms: Some(start.elapsed().as_millis() as i64),
            success: true,
            error_message: None,
            created_at: Utc::now(),
        };
        let _ = insert_generation_history(&pool, &history).await;

        Ok(generate_result)
    } else {
        Err("Process manager not initialized".to_string())
    }
}

#[tauri::command]
async fn smart_enhance(
    state: State<'_, AppState>,
    app: AppHandle,
    params: crate::models::SmartEnhanceParams,
) -> Result<GenerateResult, String> {
    let start = std::time::Instant::now();
    let pm_guard = state.process_manager.lock().await;

    if let Some(pm) = pm_guard.as_ref() {
        let result = pm
            .rpc_call("smart_enhance", serde_json::to_value(&params).unwrap(), 300)
            .await
            .map_err(|e| e.to_string())?;

        let generate_result: GenerateResult = serde_json::from_value(result).map_err(|e| e.to_string())?;

        let pool = init_db(&app).await.map_err(|e| e.to_string())?;
        let asset = Asset {
            id: Uuid::new_v4(),
            name: PathBuf::from(&generate_result.file_path)
                .file_name()
                .unwrap()
                .to_string_lossy()
                .to_string(),
            path: generate_result.file_path.clone(),
            asset_type: "image".to_string(),
            size_bytes: std::fs::metadata(&generate_result.file_path).map(|m| m.len() as i64).unwrap_or(0),
            created_at: Utc::now(),
            seed: Some(generate_result.seed as i64),
            width: extract_metadata_width(&generate_result.metadata),
            height: extract_metadata_height(&generate_result.metadata),
            num_inference_steps: Some(params.steps),
            guidance_scale: Some(params.guidance),
            num_frames: None,
            fps: None,
            metadata_json: Some(serde_json::to_string(&generate_result.metadata).unwrap()),
        };
        let _ = insert_asset(&pool, &asset).await;

        let history = crate::models::GenerationHistory {
            id: Uuid::new_v4(),
            operation_type: "smart_enhance".to_string(),
            prompt: params.prompt,
            seed: Some(params.seed.unwrap_or(0) as i64),
            width: asset.width,
            height: asset.height,
            steps: Some(params.steps),
            guidance: Some(params.guidance),
            num_frames: None,
            fps: None,
            cpu_offload: params.cpu_offload,
            duration_ms: Some(start.elapsed().as_millis() as i64),
            success: true,
            error_message: None,
            created_at: Utc::now(),
        };
        let _ = insert_generation_history(&pool, &history).await;

        Ok(generate_result)
    } else {
        Err("Process manager not initialized".to_string())
    }
}

#[tauri::command]
async fn generate_video(
    state: State<'_, AppState>,
    app: AppHandle,
    params: crate::models::GenerateVideoParams,
) -> Result<VideoResult, String> {
    let start = std::time::Instant::now();
    let pm_guard = state.process_manager.lock().await;

    if let Some(pm) = pm_guard.as_ref() {
        let result = pm
            .rpc_call("generate_video", serde_json::to_value(&params).unwrap(), 600)
            .await
            .map_err(|e| e.to_string())?;

        let video_result: VideoResult = serde_json::from_value(result).map_err(|e| e.to_string())?;

        let pool = init_db(&app).await.map_err(|e| e.to_string())?;
        let asset = Asset {
            id: Uuid::new_v4(),
            name: PathBuf::from(&video_result.file_path)
                .file_name()
                .unwrap()
                .to_string_lossy()
                .to_string(),
            path: video_result.file_path.clone(),
            asset_type: "video".to_string(),
            size_bytes: std::fs::metadata(&video_result.file_path).map(|m| m.len() as i64).unwrap_or(0),
            created_at: Utc::now(),
            seed: video_result.metadata.get("seed").and_then(|v| v.as_u64()).map(|v| v as i64),
            width: Some(params.width),
            height: Some(params.height),
            num_inference_steps: Some(params.steps),
            guidance_scale: Some(params.guidance),
            num_frames: Some(params.num_frames),
            fps: Some(params.fps),
            metadata_json: Some(serde_json::to_string(&video_result.metadata).unwrap()),
        };
        let _ = insert_asset(&pool, &asset).await;

        let history = crate::models::GenerationHistory {
            id: Uuid::new_v4(),
            operation_type: "generate_video".to_string(),
            prompt: Some(params.prompt),
            seed: Some(params.seed.unwrap_or(0) as i64),
            width: Some(params.width),
            height: Some(params.height),
            steps: Some(params.steps),
            guidance: Some(params.guidance),
            num_frames: Some(params.num_frames),
            fps: Some(params.fps),
            cpu_offload: params.cpu_offload,
            duration_ms: Some(start.elapsed().as_millis() as i64),
            success: true,
            error_message: None,
            created_at: Utc::now(),
        };
        let _ = insert_generation_history(&pool, &history).await;

        Ok(video_result)
    } else {
        Err("Process manager not initialized".to_string())
    }
}

#[tauri::command]
async fn animate_image(
    state: State<'_, AppState>,
    app: AppHandle,
    params: crate::models::AnimateImageParams,
) -> Result<VideoResult, String> {
    let start = std::time::Instant::now();
    let pm_guard = state.process_manager.lock().await;

    if let Some(pm) = pm_guard.as_ref() {
        let result = pm
            .rpc_call("animate_image", serde_json::to_value(&params).unwrap(), 600)
            .await
            .map_err(|e| e.to_string())?;

        let video_result: VideoResult = serde_json::from_value(result).map_err(|e| e.to_string())?;

        let pool = init_db(&app).await.map_err(|e| e.to_string())?;
        let asset = Asset {
            id: Uuid::new_v4(),
            name: PathBuf::from(&video_result.file_path)
                .file_name()
                .unwrap()
                .to_string_lossy()
                .to_string(),
            path: video_result.file_path.clone(),
            asset_type: "video".to_string(),
            size_bytes: std::fs::metadata(&video_result.file_path).map(|m| m.len() as i64).unwrap_or(0),
            created_at: Utc::now(),
            seed: video_result.metadata.get("seed").and_then(|v| v.as_u64()).map(|v| v as i64),
            width: extract_metadata_width(&video_result.metadata),
            height: extract_metadata_height(&video_result.metadata),
            num_inference_steps: Some(params.steps),
            guidance_scale: Some(params.guidance),
            num_frames: Some(params.num_frames),
            fps: Some(params.fps),
            metadata_json: Some(serde_json::to_string(&video_result.metadata).unwrap()),
        };
        let _ = insert_asset(&pool, &asset).await;

        let history = crate::models::GenerationHistory {
            id: Uuid::new_v4(),
            operation_type: "animate_image".to_string(),
            prompt: params.prompt,
            seed: Some(params.seed.unwrap_or(0) as i64),
            width: asset.width,
            height: asset.height,
            steps: Some(params.steps),
            guidance: Some(params.guidance),
            num_frames: Some(params.num_frames),
            fps: Some(params.fps),
            cpu_offload: params.cpu_offload,
            duration_ms: Some(start.elapsed().as_millis() as i64),
            success: true,
            error_message: None,
            created_at: Utc::now(),
        };
        let _ = insert_generation_history(&pool, &history).await;

        Ok(video_result)
    } else {
        Err("Process manager not initialized".to_string())
    }
}

#[tauri::command]
async fn stress_test_5min(
    state: State<'_, AppState>,
    app: AppHandle,
    params: crate::models::StressTestParams,
) -> Result<VideoResult, String> {
    let start = std::time::Instant::now();
    let pm_guard = state.process_manager.lock().await;

    if let Some(pm) = pm_guard.as_ref() {
        let result = pm
            .rpc_call("stress_test_5min", serde_json::to_value(&params).unwrap(), 1800)
            .await
            .map_err(|e| e.to_string())?;

        let video_result: VideoResult = serde_json::from_value(result).map_err(|e| e.to_string())?;

        let pool = init_db(&app).await.map_err(|e| e.to_string())?;
        let asset = Asset {
            id: Uuid::new_v4(),
            name: PathBuf::from(&video_result.file_path)
                .file_name()
                .unwrap()
                .to_string_lossy()
                .to_string(),
            path: video_result.file_path.clone(),
            asset_type: "video".to_string(),
            size_bytes: std::fs::metadata(&video_result.file_path).map(|m| m.len() as i64).unwrap_or(0),
            created_at: Utc::now(),
            seed: video_result.metadata.get("seed").and_then(|v| v.as_u64()).map(|v| v as i64),
            width: Some(params.width),
            height: Some(params.height),
            num_inference_steps: Some(params.steps),
            guidance_scale: Some(params.guidance),
            num_frames: Some(video_result.frame_count),
            fps: Some(params.fps),
            metadata_json: Some(serde_json::to_string(&video_result.metadata).unwrap()),
        };
        let _ = insert_asset(&pool, &asset).await;

        let history = crate::models::GenerationHistory {
            id: Uuid::new_v4(),
            operation_type: "stress_test_5min".to_string(),
            prompt: Some(params.prompt),
            seed: Some(params.seed.unwrap_or(0) as i64),
            width: Some(params.width),
            height: Some(params.height),
            steps: Some(params.steps),
            guidance: Some(params.guidance),
            num_frames: Some(video_result.frame_count),
            fps: Some(params.fps),
            cpu_offload: params.cpu_offload,
            duration_ms: Some(start.elapsed().as_millis() as i64),
            success: true,
            error_message: None,
            created_at: Utc::now(),
        };
        let _ = insert_generation_history(&pool, &history).await;

        Ok(video_result)
    } else {
        Err("Process manager not initialized".to_string())
    }
}

#[tauri::command]
async fn list_assets_cmd(
    app: AppHandle,
    limit: Option<u32>,
    seed_filter: Option<i64>,
    asset_type: Option<String>,
) -> Result<Vec<Asset>, String> {
    let pool = init_db(&app).await.map_err(|e| e.to_string())?;
    list_assets(&pool, limit, seed_filter, asset_type.as_deref()).await.map_err(|e| e.to_string())
}

#[tauri::command]
async fn delete_asset_cmd(app: AppHandle, path: String) -> Result<(), String> {
    let pool = init_db(&app).await.map_err(|e| e.to_string())?;
    delete_asset(&pool, &path).await.map_err(|e| e.to_string())
}

#[tauri::command]
async fn get_settings_cmd(app: AppHandle) -> Result<Settings, String> {
    load_settings(&app).await.map_err(|e| e.to_string())
}

#[tauri::command]
async fn update_settings_cmd(app: AppHandle, settings: Settings) -> Result<(), String> {
    save_settings(&app, settings).await.map_err(|e| e.to_string())
}

#[tauri::command]
async fn dialog_open_folder(app: AppHandle) -> Result<Option<String>, String> {
    use tauri_plugin_dialog::DialogExt;

    let (tx, rx) = tokio::sync::oneshot::channel();
    app.dialog().file().pick_folder(move |folder| {
        let _ = tx.send(folder.map(|p| p.to_string()));
    });

    let path = rx.await.map_err(|e| e.to_string())?;
    Ok(path)
}

pub fn register_commands(builder: tauri::Builder<tauri::Wry>) -> tauri::Builder<tauri::Wry> {
    builder.invoke_handler(tauri::generate_handler![
        scan_model_dirs,
        get_system_status,
        generate_image,
        img2img_edit,
        upscale_image,
        restore_image,
        edit_image,
        smart_enhance,
        generate_video,
        animate_image,
        stress_test_5min,
        list_assets_cmd,
        delete_asset_cmd,
        get_settings_cmd,
        update_settings_cmd,
        dialog_open_folder,
    ])
}