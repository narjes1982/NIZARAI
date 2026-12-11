mod commands;
mod database;
mod error;
mod models;
mod process_manager;
mod rpc_client;
mod settings;

use crate::commands::AppState;
use crate::process_manager::ProcessManager;
use crate::settings::load_settings;
use std::env;
use std::path::PathBuf;
use tauri::Manager;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let builder = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_process::init())
        .setup(|app| {
            let app_handle = app.handle().clone();

            // Initialize database and load settings
            let settings = tauri::async_runtime::block_on(async move {
                load_settings(&app_handle).await.unwrap_or_default()
            });

            // Resolve Python modules from bundled resources or development source.
            let resource_python_dir = app
                .path()
                .resource_dir()
                .ok()
                .map(|path| path.join("python"))
                .filter(|path| path.join("rpc_server.py").is_file());

            let python_dir = resource_python_dir.unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../python")
            });

            if !python_dir.join("rpc_server.py").is_file() {
                return Err(format!(
                    "Python RPC server not found in: {}",
                    python_dir.display()
                ).into());
            }

            // Prepare a writable per-user directory for generated files.
            let app_data_dir = app.path().app_data_dir()?;
            let outputs_dir = app_data_dir.join("outputs");
            std::fs::create_dir_all(&outputs_dir)?;

            // Create and spawn process manager WITH ALL REQUIRED ARGS
            let process_manager = ProcessManager::new(&settings, python_dir, outputs_dir);
            // Initialize Python backend before exposing the application window.
            tauri::async_runtime::block_on(process_manager.spawn())
                .map_err(|e| std::io::Error::new(
                    std::io::ErrorKind::Other,
                    format!("Failed to initialize Python backend: {}", e),
                ))?;

            // Store process manager in state
            let state = AppState::new();
            tauri::async_runtime::block_on(async {
                let mut pm_lock = state.process_manager.lock().await;
                *pm_lock = Some(process_manager);
            });
            app.manage(state);

            // Hide window initially, show when ready
            if let Some(window) = app.get_webview_window("main") {
                window.show().unwrap();
                window.set_title("NIZARAI - Local AI Studio").unwrap();
            }

            Ok(())
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                let _ = api;
                let state = window.state::<AppState>();
                tauri::async_runtime::block_on(async {
                    let mut pm_lock = state.process_manager.lock().await;
                    if let Some(pm) = pm_lock.take() {
                        pm.shutdown().await;
                    }
                });
            }
        });

    let builder = crate::commands::register_commands(builder);

    builder
        .build(tauri::generate_context!())
        .expect("error while building tauri application")
        .run(|_app_handle, event| match event {
            tauri::RunEvent::ExitRequested { api, .. } => {
                api.prevent_exit();
            }
            _ => {}
        });
}

fn main() {
    run();
}
