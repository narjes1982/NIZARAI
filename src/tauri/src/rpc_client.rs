use crate::error::NizaraiError;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, Mutex as StdMutex};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{oneshot, Mutex as TokioMutex};
use tokio::time::{timeout, Duration};
use tracing::{debug, error};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RpcRequest {
    pub jsonrpc: String,
    pub id: u64,
    pub method: String,
    pub params: Value,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RpcResponse {
    pub jsonrpc: String,
    pub id: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<RpcError>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RpcError {
    pub code: i32,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

#[derive(Clone)]
pub struct RpcClient {
    stdin: Arc<TokioMutex<tokio::process::ChildStdin>>,
    stdout: Arc<TokioMutex<BufReader<tokio::process::ChildStdout>>>,
    pending: Arc<StdMutex<HashMap<u64, oneshot::Sender<RpcResponse>>>>,
    next_id: Arc<StdMutex<u64>>,
    reader_started: Arc<StdMutex<bool>>,
}

impl RpcClient {
    pub fn new(stdin: tokio::process::ChildStdin, stdout: tokio::process::ChildStdout) -> Self {
        Self {
            stdin: Arc::new(TokioMutex::new(stdin)),
            stdout: Arc::new(TokioMutex::new(BufReader::new(stdout))),
            pending: Arc::new(StdMutex::new(HashMap::new())),
            next_id: Arc::new(StdMutex::new(1)),
            reader_started: Arc::new(StdMutex::new(false)),
        }
    }

    pub async fn call(&self, method: &str, params: Value) -> Result<Value, NizaraiError> {
        let id = {
            let mut next_id = self.next_id.lock().unwrap();
            let id = *next_id;
            *next_id += 1;
            id
        };

        let request = RpcRequest {
            jsonrpc: "2.0".to_string(),
            id,
            method: method.to_string(),
            params: if params.is_object() {
                Value::Array(vec![params])
            } else {
                params
            },
        };

        let (tx, rx) = oneshot::channel();
        {
            let mut pending = self.pending.lock().unwrap();
            pending.insert(id, tx);
        }

        // Ensure response reader is running
        self.ensure_reader_started().await;

        // Send request
        let request_json = serde_json::to_string(&request)?;
        {
            let mut stdin = self.stdin.lock().await;
            stdin.write_all(request_json.as_bytes()).await?;
            stdin.write_all(b"\n").await?;
            stdin.flush().await?;
        }

        // Wait for response with timeout
        let response = timeout(Duration::from_secs(300), rx).await;

        // Clean up pending
        {
            let mut pending = self.pending.lock().unwrap();
            pending.remove(&id);
        }

        match response {
            Ok(Ok(rpc_response)) => {
                if let Some(error) = rpc_response.error {
                    Err(NizaraiError::Rpc(format!(
                        "RPC error {}: {}",
                        error.code, error.message
                    )))
                } else {
                    rpc_response
                        .result
                        .ok_or_else(|| NizaraiError::Rpc("Empty response".to_string()))
                }
            }
            Ok(Err(_)) => Err(NizaraiError::Rpc("Response channel closed".to_string())),
            Err(_) => Err(NizaraiError::Timeout("RPC call timed out".to_string())),
        }
    }

    async fn ensure_reader_started(&self) {
        let should_spawn = {
            let mut started = self.reader_started.lock().unwrap();
            if *started {
                false
            } else {
                *started = true;
                true
            }
        };

        if !should_spawn {
            return;
        }

        let stdout = self.stdout.clone();
        let pending = self.pending.clone();

        tokio::spawn(async move {
            let mut reader_guard = stdout.lock().await;
            let mut line = String::new();

            loop {
                line.clear();
                match reader_guard.read_line(&mut line).await {
                    Ok(0) => break, // EOF
                    Ok(_) => {
                        let line = line.trim();
                        if line.is_empty() {
                            continue;
                        }

                        debug!("Received RPC response: {}", line);

                        match serde_json::from_str::<RpcResponse>(line) {
                            Ok(response) => {
                                let mut pending = pending.lock().unwrap();
                                if let Some(tx) = pending.remove(&response.id) {
                                    let _ = tx.send(response);
                                }
                            }
                            Err(e) => {
                                error!("Failed to parse RPC response: {}", e);
                            }
                        }
                    }
                    Err(e) => {
                        error!("Error reading RPC response: {}", e);
                        break;
                    }
                }
            }

            // Notify all pending RPC calls if Python closes stdout or
            // the response reader encounters an I/O error.
            let mut pending_guard = pending.lock().unwrap();

            for (id, tx) in pending_guard.drain() {
                let response = RpcResponse {
                    jsonrpc: "2.0".to_string(),
                    id,
                    result: None,
                    error: Some(RpcError {
                        code: -32000,
                        message: "Python RPC response stream closed".to_string(),
                        data: None,
                    }),
                };

                let _ = tx.send(response);
            }
        });
    }
}
