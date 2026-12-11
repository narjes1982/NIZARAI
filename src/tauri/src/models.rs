use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sqlx::FromRow;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub path: String,
    pub status: String,
    pub healthy: bool,
    pub has_index: bool,
    pub weight_files: usize,
    pub total_size_mb: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelStatus {
    pub image: ModelInfo,
    pub video: ModelInfo,
    pub i2v: ModelInfo,
    pub cuda_available: bool,
    pub cuda_device_name: Option<String>,
    pub output_image_count: usize,
    pub output_video_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Settings {
    pub model_dir: Option<String>,
    pub video_model_dir: Option<String>,
    pub i2v_model_dir: Option<String>,
    pub python_path: String,
    pub default_cpu_offload: bool,
    pub default_width: u32,
    pub default_height: u32,
    pub default_steps: u32,
    pub default_guidance: f32,
    pub default_video_steps: u32,
    pub default_video_guidance: f32,
    pub default_fps: u32,
    pub default_num_frames: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            model_dir: None,
            video_model_dir: None,
            i2v_model_dir: None,
            python_path: "python".to_string(),
            default_cpu_offload: true,
            default_width: 768,
            default_height: 768,
            default_steps: 28,
            default_guidance: 7.0,
            default_video_steps: 20,
            default_video_guidance: 6.0,
            default_fps: 10,
            default_num_frames: 300,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct Asset {
    pub id: Uuid,
    pub name: String,
    pub path: String,
    pub asset_type: String, // "image" or "video"
    pub size_bytes: i64,
    pub created_at: DateTime<Utc>,
    pub seed: Option<i64>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub num_inference_steps: Option<u32>,
    pub guidance_scale: Option<f32>,
    pub num_frames: Option<u32>,
    pub fps: Option<u32>,
    pub metadata_json: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct GenerationHistory {
    pub id: Uuid,
    pub operation_type: String,
    pub prompt: Option<String>,
    pub seed: Option<i64>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub steps: Option<u32>,
    pub guidance: Option<f32>,
    pub num_frames: Option<u32>,
    pub fps: Option<u32>,
    pub cpu_offload: bool,
    pub duration_ms: Option<i64>,
    pub success: bool,
    pub error_message: Option<String>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct SystemStatus {
    pub models: ModelStatus,
    pub python_process_alive: bool,
    pub memory_usage_mb: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateImageParams {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub guidance: f32,
    pub seed: Option<u32>,
    pub cpu_offload: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Img2ImgParams {
    pub source_image_path: String,
    pub prompt: String,
    pub strength: f32,
    pub steps: u32,
    pub guidance: f32,
    pub seed: Option<u32>,
    pub cpu_offload: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpscaleParams {
    pub source_image_path: String,
    pub scale_factor: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RestoreParams {
    pub source_image_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EditParams {
    pub source_image_path: String,
    pub brightness: f32,
    pub contrast: f32,
    pub color: f32,
    pub sharpness: f32,
    pub flip_horizontal: bool,
    pub rotate_deg: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SmartEnhanceParams {
    pub source_image_path: String,
    pub prompt: Option<String>,
    pub strength: f32,
    pub steps: u32,
    pub guidance: f32,
    pub seed: Option<u32>,
    pub cpu_offload: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateVideoParams {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub guidance: f32,
    pub seed: Option<u32>,
    pub cpu_offload: bool,
    pub num_frames: u32,
    pub fps: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnimateImageParams {
    pub source_image_path: String,
    pub prompt: Option<String>,
    pub steps: u32,
    pub guidance: f32,
    pub seed: Option<u32>,
    pub cpu_offload: bool,
    pub num_frames: u32,
    pub fps: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StressTestParams {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub guidance: f32,
    pub seed: Option<u32>,
    pub cpu_offload: bool,
    pub fps: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateResult {
    pub file_path: String,
    pub seed: u32,
    pub metadata: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoResult {
    pub file_path: String,
    pub frame_count: u32,
    pub duration_sec: f32,
    pub qa_report: serde_json::Value,
    pub metadata: serde_json::Value,
}