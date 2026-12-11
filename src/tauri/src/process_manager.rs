use crate::error::NizaraiError;
use crate::models::{ModelStatus, Settings};
use crate::rpc_client::RpcClient;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::time::timeout;
use tracing::{info, warn};

#[derive(Clone)]
pub struct ProcessManager {
    python_path: String,
    python_dir: std::path::PathBuf,
    outputs_dir: std::path::PathBuf,
    model_dir: String,
    video_model_dir: String,
    i2v_model_dir: String,
    default_cpu_offload: bool,
    child: Arc<Mutex<Option<tokio::process::Child>>>,
    rpc_client: Arc<Mutex<Option<RpcClient>>>,
    restart_count: Arc<Mutex<u32>>,
    max_restarts: u32,
}

impl ProcessManager {
    pub fn new(settings: &Settings, python_dir: std::path::PathBuf, outputs_dir: std::path::PathBuf) -> Self {
        let model_dir = crate::settings::get_model_dir(settings, "model");
        let video_model_dir = crate::settings::get_video_model_dir(settings, "video_model");
        let i2v_model_dir = crate::settings::get_i2v_model_dir(settings, "i2v_model");

        Self {
            python_path: settings.python_path.clone(),
            python_dir,
            outputs_dir,
            model_dir,
            video_model_dir,
            i2v_model_dir,
            default_cpu_offload: settings.default_cpu_offload,
            child: Arc::new(Mutex::new(None)),
            rpc_client: Arc::new(Mutex::new(None)),
            restart_count: Arc::new(Mutex::new(0)),
            max_restarts: 3,
        }
    }

    pub async fn spawn(&self) -> Result<(), NizaraiError> {
        let should_spawn = {
            let mut child_guard = self.child.lock().unwrap();

            let existing_status = match child_guard.as_mut() {
                Some(child) => Some(child.try_wait()?),
                None => None,
            };

            match existing_status {
                Some(None) => false,
                Some(Some(status)) => {
                    warn!("Previous Python process has exited: {:?}", status);
                    child_guard.take();
                    true
                }
                None => true,
            }
        };

        if !should_spawn {
            return Ok(());
        }

        *self.rpc_client.lock().unwrap() = None;

        info!("Spawning Python inference engine...");

        let mut cmd = Command::new(&self.python_path);
        cmd.arg("rpc_server.py")
            .current_dir(&self.python_dir)
            .env("PYTHONPATH", &self.python_dir)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .env("LOCAL_IMAGE_MODEL", &self.model_dir)
            .env("LOCAL_VIDEO_MODEL", &self.video_model_dir)
            .env("LOCAL_I2V_MODEL", &self.i2v_model_dir)
            .env("NIZARAI_OUTPUTS_DIR", &self.outputs_dir)
            .env("PYTHONUNBUFFERED", "1");

        let mut child = cmd.spawn()?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| NizaraiError::Process("Failed to get stdin".to_string()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| NizaraiError::Process("Failed to get stdout".to_string()))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| NizaraiError::Process("Failed to get stderr".to_string()))?;

        {
            let mut child_guard = self.child.lock().unwrap();
            *child_guard = Some(child);
        }

        // Start stderr logging
        let stderr_reader = BufReader::new(stderr).lines();
        tokio::spawn(async move {
            let mut lines = stderr_reader;
            while let Ok(Some(line)) = lines.next_line().await {
                info!("[PYTHON STDERR] {}", line);
            }
        });

        // Create RPC client
        let rpc_client = RpcClient::new(stdin, stdout);
        {
            *self.rpc_client.lock().unwrap() = Some(rpc_client);
        }

        // Wait a bit for server to start, then initialize
        tokio::time::sleep(Duration::from_millis(500)).await;

        // Initialize with model directories.
        // Clean up the child process and RPC client if initialization fails.
        if let Err(error) = self.initialize().await {
            warn!(
                "Python inference engine initialization failed: {}. Cleaning up process...",
                error
            );
            self.kill().await;
            return Err(error);
        }

        info!("Python inference engine started successfully");
        Ok(())
    }

    async fn initialize(&self) -> Result<ModelStatus, NizaraiError> {
        let client = self.get_client()?;
        let params = serde_json::json!({
            "model_dir": self.model_dir,
            "video_model_dir": self.video_model_dir,
            "i2v_model_dir": self.i2v_model_dir,
            "cpu_offload": self.default_cpu_offload,
        });

        let response = client.call("initialize", params).await?;
        let status: ModelStatus = serde_json::from_value(response)?;
        Ok(status)
    }

    pub async fn health_check(&self) -> Result<ModelStatus, NizaraiError> {
        let client = self.get_client()?;
        let response = client.call("health_check", serde_json::json!({})).await?;
        let status: ModelStatus = serde_json::from_value(response)?;
        Ok(status)
    }

    pub async fn rpc_call(
        &self,
        method: &str,
        params: serde_json::Value,
        timeout_secs: u64,
    ) -> Result<serde_json::Value, NizaraiError> {
        let client = self.get_client()?;

        let result = timeout(
            Duration::from_secs(timeout_secs),
            client.call(method, params.clone()),
        )
        .await;

        match result {
            Ok(Ok(value)) => Ok(value),
            Ok(Err(e)) => {
                // Check if process died
                if self.is_process_dead().await {
                    warn!("Python process died, attempting restart...");
                    self.restart().await?;
                    // Retry once
                    let client = self.get_client()?;
                    client.call(method, params).await
                } else {
                    Err(e)
                }
            }
            Err(_) => Err(NizaraiError::Timeout(format!(
                "RPC call '{}' timed out after {}s",
                method, timeout_secs
            ))),
        }
    }

    fn get_client(&self) -> Result<RpcClient, NizaraiError> {
        self.rpc_client
            .lock()
            .unwrap()
            .clone()
            .ok_or(NizaraiError::NotInitialized)
    }

    async fn is_process_dead(&self) -> bool {
        let mut child_guard = self.child.lock().unwrap();
        if let Some(child) = child_guard.as_mut() {
            match child.try_wait() {
                Ok(Some(_)) => true,
                Ok(None) => false,
                Err(_) => true,
            }
        } else {
            true
        }
    }

    async fn restart(&self) -> Result<(), NizaraiError> {
        {
            let mut count = self.restart_count.lock().unwrap();
            if *count >= self.max_restarts {
                return Err(NizaraiError::Process(format!(
                    "Max restarts ({}) exceeded",
                    self.max_restarts
                )));
            }
            *count += 1;
        }

        // Kill existing process
        self.kill().await;

        // Wait a bit
        tokio::time::sleep(Duration::from_secs(1)).await;

        // Spawn new
        self.spawn().await
    }

    pub async fn kill(&self) {
        let child_opt = {
            let mut child_guard = self.child.lock().unwrap();
            child_guard.take()
        };

        if let Some(mut child) = child_opt {
            let _ = child.kill().await;
            let _ = child.wait().await;
        }

        *self.rpc_client.lock().unwrap() = None;
    }

    pub async fn shutdown(&self) {
        self.kill().await;
        info!("Process manager shut down");
    }
}
