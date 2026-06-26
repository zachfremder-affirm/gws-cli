// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! MCP (Model Context Protocol) stdio server for gws.
//!
//! Exposes gws as a single `gws` tool over JSON-RPC/stdio so AI clients
//! (Claude Desktop, Cursor, Codex) can call it without direct binary access.
//! Auth, allow-listing, and audit logging remain in the Affirm policy wrapper
//! at /usr/local/bin/gws — this module always execs through that wrapper on
//! managed machines.
//!
//! Usage: gws mcp serve
//!
//! Protocol: MCP 2024-11-05, stdio transport, NDJSON (one JSON object per line).

use crate::error::GwsError;
use serde_json::{json, Value};
use std::path::PathBuf;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::time::{timeout, Duration};

const TOOL_CALL_TIMEOUT_SECS: u64 = 30;
const STDOUT_CAP_BYTES: usize = 32 * 1024;
const STDERR_CAP_BYTES: usize = 4 * 1024;

pub async fn handle_mcp_command(args: &[String]) -> Result<(), GwsError> {
    let subcommand = args.first().map(|s| s.as_str()).unwrap_or("help");
    match subcommand {
        "serve" => serve().await,
        _ => {
            eprintln!("Usage: gws mcp serve");
            eprintln!();
            eprintln!("Subcommands:");
            eprintln!(
                "  serve    Start an MCP stdio server (JSON-RPC over stdin/stdout, NDJSON)"
            );
            eprintln!();
            eprintln!("The server exposes a single `gws` tool that routes every call through");
            eprintln!("the policy wrapper at /usr/local/bin/gws (if present), preserving the");
            eprintln!("Affirm allow-list, auth, and audit-log chain.");
            Ok(())
        }
    }
}

async fn serve() -> Result<(), GwsError> {
    let stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();
    let mut reader = BufReader::new(stdin);
    let mut line = String::new();

    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .await
            .map_err(|e| GwsError::Other(anyhow::anyhow!("stdin read error: {e}")))?;

        if n == 0 {
            // EOF — client closed stdin; exit cleanly.
            break;
        }

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(_) => continue, // malformed line — ignore per MCP spec
        };

        let id = msg.get("id").cloned();
        let method = msg
            .get("method")
            .and_then(|m| m.as_str())
            .unwrap_or_default();
        let params = msg.get("params").cloned().unwrap_or(Value::Null);

        let response: Option<Value> = match method {
            "initialize" => {
                let version = params
                    .get("protocolVersion")
                    .and_then(|v| v.as_str())
                    .unwrap_or("2024-11-05");
                Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "protocolVersion": version,
                        "capabilities": { "tools": {} },
                        "serverInfo": { "name": "gws", "version": env!("CARGO_PKG_VERSION") }
                    }
                }))
            }
            // Notifications have no id and require no response.
            m if m.starts_with("notifications/") => None,
            "ping" => Some(json!({ "jsonrpc": "2.0", "id": id, "result": {} })),
            "tools/list" => Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "tools": [tool_definition()] }
            })),
            "tools/call" => {
                let name = params
                    .get("name")
                    .and_then(|n| n.as_str())
                    .unwrap_or_default();
                if name != "gws" {
                    Some(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{ "type": "text", "text": format!("Unknown tool: {name}") }],
                            "isError": true
                        }
                    }))
                } else {
                    // Extract args array — each element must be a string.
                    let call_args: Vec<String> = params
                        .get("arguments")
                        .and_then(|a| a.get("args"))
                        .and_then(|a| a.as_array())
                        .map(|arr| {
                            arr.iter()
                                .map(|v| {
                                    v.as_str()
                                        .map(|s| s.to_string())
                                        .unwrap_or_else(|| v.to_string())
                                })
                                .collect()
                        })
                        .unwrap_or_default();

                    match call_gws(&call_args).await {
                        Ok(text) => Some(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "content": [{ "type": "text", "text": text }]
                            }
                        })),
                        Err(text) => Some(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "content": [{ "type": "text", "text": text }],
                                "isError": true
                            }
                        })),
                    }
                }
            }
            _ => {
                // Only respond to requests (they have an id); drop unknown notifications.
                if id.is_some() {
                    Some(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32601, "message": format!("Method not found: {method}") }
                    }))
                } else {
                    None
                }
            }
        };

        if let Some(resp) = response {
            let bytes =
                serde_json::to_string(&resp).map_err(|e| GwsError::Other(anyhow::anyhow!(e)))?;
            stdout
                .write_all(bytes.as_bytes())
                .await
                .map_err(|e| GwsError::Other(anyhow::anyhow!("stdout write error: {e}")))?;
            stdout
                .write_all(b"\n")
                .await
                .map_err(|e| GwsError::Other(anyhow::anyhow!("stdout write error: {e}")))?;
            stdout
                .flush()
                .await
                .map_err(|e| GwsError::Other(anyhow::anyhow!("stdout flush error: {e}")))?;
        }
    }

    Ok(())
}

/// Exec gws (via the Affirm policy wrapper on managed machines) with a 30s timeout.
/// Returns Ok(stdout) on success or Err(stderr/error message) on failure.
async fn call_gws(args: &[String]) -> Result<String, String> {
    let gws = gws_path();

    let fut = tokio::process::Command::new(&gws).args(args).output();

    let output = timeout(Duration::from_secs(TOOL_CALL_TIMEOUT_SECS), fut)
        .await
        .map_err(|_| format!("gws command timed out after {TOOL_CALL_TIMEOUT_SECS}s"))?
        .map_err(|e| format!("failed to spawn {}: {e}", gws.display()))?;

    if output.status.success() {
        let raw = String::from_utf8_lossy(&output.stdout);
        let text = if raw.trim().is_empty() {
            "(no output)"
        } else {
            &raw
        };
        Ok(text
            .char_indices()
            .take_while(|(i, _)| *i < STDOUT_CAP_BYTES)
            .map(|(_, c)| c)
            .collect())
    } else {
        let raw = if !output.stderr.is_empty() {
            String::from_utf8_lossy(&output.stderr).to_string()
        } else {
            String::from_utf8_lossy(&output.stdout).to_string()
        };
        let text = if raw.trim().is_empty() {
            format!(
                "gws exited with status {}",
                output.status.code().unwrap_or(-1)
            )
        } else {
            raw
        };
        Err(text
            .char_indices()
            .take_while(|(i, _)| *i < STDERR_CAP_BYTES)
            .map(|(_, c)| c)
            .collect())
    }
}

/// On Affirm-managed machines /usr/local/bin/gws is the policy wrapper —
/// always route through it so the allow-list and audit log stay in chain.
/// On dev machines without the wrapper, fall back to the current executable.
fn gws_path() -> PathBuf {
    let wrapper = PathBuf::from("/usr/local/bin/gws");
    if wrapper.exists() {
        wrapper
    } else {
        std::env::current_exe().unwrap_or(wrapper)
    }
}

fn tool_definition() -> Value {
    json!({
        "name": "gws",
        "description": concat!(
            "Run a Google Workspace CLI command (drive, gmail, calendar, sheets, docs, slides). ",
            "Auth is handled automatically via System Keychain. ",
            "The IT policy wrapper enforces an allow-list — disallowed commands exit with an error. ",
            "Run with args [\"--help\"] or [\"schema\", \"drive.files.list\"] to discover available commands."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "args": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Arguments to pass to gws, e.g. [\"drive\", \"files\", \"list\", \"--params\", \"{\\\"q\\\":\\\"Q2 planning\\\",\\\"pageSize\\\":10}\"]"
                }
            },
            "required": ["args"]
        }
    })
}
